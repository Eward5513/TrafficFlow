"""Optional frozen NID interventions. They do not change the CPU labels.

The numeric check scores the full validation split. Every intervention after
that uses one frozen window list. ``override_identity`` does not apply when
``identity_axis`` is ``none``, so the swap restores ``node_embedding.weight``
on the temporary model and never writes a checkpoint.
"""

from __future__ import annotations

import json
import fcntl
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    N_NODES,
    NID_DIM,
    FOCUS_CANDIDATES,
    FREQUENCIES,
    FOUR_FREQUENCY_SCOPE,
    K_GRID,
    PREPROCESSES,
    REPO,
    array_sha256,
    canonical_sha,
    read_csv,
    atomic_json,
    file_sha256,
    read_json,
    write_csv,
)

BANDS = ((0, 72, "night"), (72, 120, "morning"), (120, 192, "midday"), (192, 240, "evening"), (240, 288, "late"))
RANDOM_SEEDS = (42, 43, 44)
RECONCILE_ATOL = 1e-3
REPLAY_ATOL = 1e-5
REPLAY_FILES = ("windows.json", "intervention_summary.csv", "intervention_windows.csv")


def schedule(namespace: Any) -> int:
    cache = Path(namespace.cache)
    report = Path(namespace.report)
    frequencies = list(namespace.frequencies)
    four = tuple(frequencies) == FREQUENCIES
    manifest = read_json(report / "manifest.json", {})
    if read_json(report / "QC.json", {}).get("status") != "pass" or manifest.get("frequencies") != frequencies:
        raise ValueError("GPU replay requires passing CPU QC for the same complete frequency list")
    if four and manifest.get("scope") != FOUR_FREQUENCY_SCOPE:
        raise ValueError("one-shot replay requires a four-frequency CPU manifest")
    wanted = {int(item) for item in namespace.gpus.split(",")} if namespace.gpus else None
    coverage = read_json(report / "coverage.json", {})
    states = {frequency: {"status": "pending"} for frequency in frequencies}
    coverage["gpu"] = states
    attempt_id = uuid4().hex
    if four:
        _dispatch_four(namespace, wanted, states, attempt_id)
    else:
        _dispatch_partial(namespace, wanted, states, attempt_id)
    summary = []
    completed = {frequency for frequency, state in states.items() if state["status"] == "complete"}
    for frequency in frequencies:
        if frequency in completed:
            summary.extend({"frequency": frequency, **row} for row in read_csv(cache / "gpu" / frequency / "intervention_summary.csv"))
    coverage["gpu_complete_frequencies"] = len(completed)
    write_csv(report / "tables" / "gpu_intervention_summary.csv", summary)
    atomic_json(report / "coverage.json", coverage)
    if namespace.recover_validation and completed:
        from .pipeline import refresh_validation

        coverage["validation_errors"] = refresh_validation(cache, report, frequencies, replay_frequencies=completed)
        atomic_json(report / "coverage.json", coverage)
    from .report import write_report

    write_report(report)
    return 0 if len(completed) == len(frequencies) else 2


def _dispatch_four(namespace, wanted, states, attempt_id) -> None:
    """Acquire and recheck all four leases before launching the batch."""
    from MSTT.run_temporal_mix_e_adaptive0 import GpuLease, query_gpus

    processes = {}
    try:
        with ExitStack() as stack:
            if _stop_requested():
                _mark_pending(states, "stopped", "audit STOP file present before GPU discovery")
                return
            cards = query_gpus()
            free = _free_cards(cards, wanted)
            locked = {}
            uuids = set()
            for gpu in free:
                uuid = cards[gpu]["uuid"]
                if uuid in uuids:
                    continue
                frequency = FREQUENCIES[len(locked)]
                try:
                    lease = GpuLease(uuid, {"owner": "adaptive0-nid-audit", "frequency": frequency, "pid": os.getpid()})
                except BlockingIOError:
                    continue
                # Closing our copy releases an unused lock and leaves an inherited
                # lock held by the child. Explicit LOCK_UN would unlock both copies.
                stack.callback(lease.handle.close)
                locked[frequency] = lease
                uuids.add(uuid)
                states[frequency].update(gpu=gpu, gpu_uuid=uuid)
                if len(locked) == len(FREQUENCIES):
                    break
            if len(locked) != len(FREQUENCIES):
                _mark_pending(
                    states, "not_dispatched",
                    f"required four free and unlocked GPUs; found {len(free)} visible free candidates and acquired {len(locked)} UUID locks",
                )
                return

            current = query_gpus()
            still_free = set(_free_cards(current, wanted))
            changed = [
                state["gpu"] for state in states.values()
                if state["gpu"] not in still_free or current[state["gpu"]]["uuid"] != state["gpu_uuid"]
            ]
            if changed:
                _mark_pending(states, "not_dispatched", f"GPU UUID, visibility or process state changed before dispatch: {changed}")
                return
            for frequency, lease in locked.items():
                if _stop_requested():
                    _mark_pending(states, "stopped", "audit STOP file present before worker spawn")
                    break
                state = states[frequency]
                try:
                    processes[frequency] = _spawn(namespace, frequency, state["gpu"], lease.handle.fileno(), attempt_id)
                except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                    lease.handle.close()
                    state.update(status="dispatch_failed", reason=str(exc))
                else:
                    state.update(status="dispatched")
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        _mark_pending(states, "not_dispatched", f"GPU discovery, locking or pre-dispatch check failed: {exc}")
    finally:
        for frequency, process in processes.items():
            states[frequency].update(_worker_status(namespace, frequency, process.wait(), attempt_id))


def _mark_pending(states, status, reason) -> None:
    for state in states.values():
        if state["status"] == "pending":
            state.update(status=status, reason=reason)


def _dispatch_partial(namespace, wanted, states, attempt_id) -> None:
    """Keep the historical wave and optional wait behavior for partial audits."""
    from MSTT.run_temporal_mix_e_adaptive0 import GpuLease, query_gpus

    pending = list(states)
    while pending:
        if _stop_requested():
            for frequency in pending:
                states[frequency] = {"status": "stopped", "reason": "audit STOP file present"}
            break
        processes = []
        try:
            cards = query_gpus()
            if wanted is not None and not wanted <= cards.keys():
                raise ValueError(f"requested GPU indices are absent: {sorted(wanted - cards.keys())}")
            if not _visible_cards(cards, wanted):
                raise ValueError("there are no visible requested GPUs")
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            for frequency in pending:
                states[frequency] = {"status": "gpu_probe_failed", "reason": str(exc)}
            break
        try:
            for gpu in _free_cards(cards, wanted):
                if not pending or len(processes) == namespace.gpu_parallel or _stop_requested():
                    break
                frequency = pending[0]
                uuid = cards[gpu]["uuid"]
                try:
                    lease = GpuLease(uuid, {"owner": "adaptive0-nid-audit", "frequency": frequency, "pid": os.getpid()})
                except BlockingIOError:
                    continue
                except OSError as exc:
                    for unavailable in pending:
                        states[unavailable] = {"status": "gpu_lock_failed", "reason": str(exc)}
                    pending.clear()
                    break
                try:
                    current = query_gpus()
                    if gpu not in _free_cards(current, wanted) or current[gpu]["uuid"] != uuid or _stop_requested():
                        lease.release()
                        continue
                    process = _spawn(namespace, frequency, gpu, lease.handle.fileno(), attempt_id)
                except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                    lease.release()
                    states[frequency] = {"status": "dispatch_failed", "gpu": gpu, "reason": str(exc)}
                else:
                    processes.append((frequency, gpu, process, lease))
                # Each spawn attempt consumes this frequency, including a failed Popen.
                pending.pop(0)
            for frequency, gpu, process, _lease in processes:
                code = process.wait()
                states[frequency] = {"gpu": gpu, **_worker_status(namespace, frequency, code, attempt_id)}
        finally:
            for _frequency, _gpu, process, lease in processes:
                if process.poll() is None:
                    # The child inherited the same open file description.
                    # Closing only the parent's copy preserves its lock.
                    lease.handle.close()
                else:
                    lease.release()
        if not processes and pending:
            if _stop_requested():
                continue
            if not namespace.gpu_wait:
                for frequency in pending:
                    states[frequency] = {"status": "skipped_no_gpu", "reason": "no free and unlocked requested card"}
                break
            time.sleep(max(5, int(namespace.poll_seconds)))


def _worker_status(namespace, frequency, code, attempt_id) -> dict:
    cache = Path(namespace.cache) / "gpu" / frequency
    done = read_status(cache / "status.json")
    if done.get("attempt_id") == attempt_id:
        if code == 0 and done.get("status") == "complete":
            if done.get("fingerprint") and _replay_files_match(cache, done):
                return {**done, "exit_code": code}
            return {"status": "failed", "exit_code": code, "reason": "incomplete replay files or hash mismatch"}
        if done.get("status") in {"blocked", "stopped", "failed", "invalid", "skipped"}:
            return {**done, "exit_code": code}
    return {"status": "failed", "exit_code": code, "reason": f"worker exit {code}; no valid status for this dispatch"}


def _replay_files_match(cache: Path, status: dict) -> bool:
    hashes = status.get("files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(REPLAY_FILES):
        return False
    try:
        return all((cache / name).stat().st_size > 0 and file_sha256(cache / name) == hashes[name] for name in REPLAY_FILES)
    except OSError:
        return False


def run_frequency(namespace: Any) -> int:
    from MSTT.run_temporal_mix_e_adaptive0 import GpuLease, query_gpus
    from task_runtime import gpu_lock_dir

    frequency = str(namespace.frequency)
    gpu = int(namespace.gpu)
    cache = Path(namespace.cache) / "gpu" / frequency
    cache.mkdir(parents=True, exist_ok=True)
    status_path = cache / "status.json"
    attempt = {"attempt_id": namespace.gpu_attempt_id}
    handoff = namespace.gpu_lease_fd
    lease = None
    try:
        cards = query_gpus()
        if gpu not in _free_cards(cards, {gpu}):
            atomic_json(status_path, {**attempt, "status": "blocked", "reason": f"GPU {gpu} is busy or absent"})
            return 2
        uuid = cards[gpu]["uuid"]
        if handoff is None:
            lease = GpuLease(uuid, {"owner": "adaptive0-nid-audit", "frequency": frequency, "pid": os.getpid()})
        else:
            if not os.path.samestat(os.fstat(handoff), (gpu_lock_dir() / f"{uuid}.lock").stat()):
                raise RuntimeError("inherited GPU lease does not match the selected UUID")
            fcntl.flock(handoff, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cards = query_gpus()
        if _stop_requested():
            atomic_json(status_path, {**attempt, "status": "stopped", "reason": "audit STOP file present before replay"})
            return 2
        if gpu not in _free_cards(cards, {gpu}) or cards[gpu]["uuid"] != uuid:
            raise RuntimeError(f"GPU {gpu} became unavailable before replay")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        code = _replay(namespace, frequency, cache)
        atomic_json(status_path, {**read_status(status_path), **attempt})
        return code
    except Exception as exc:
        atomic_json(status_path, {**attempt, "status": "failed", "reason": str(exc)})
        raise
    finally:
        if lease:
            lease.release()
        if handoff is not None:
            os.close(handoff)


def _open_bound_run(run_dir: Path, device: str, scratch: Path):
    from data_root import bind_runtime_config, parse_canonical_run
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches, assert_statistics_checkpoint
    from reimplementation.common.utils.checkpoint import load_checkpoint

    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    config.update({key: value for key, value in parse_canonical_run(run_dir).items() if value})
    config["device"] = device
    config.pop("official_output_root", None)
    # Remap saved input paths after restoring saved fields. Any capture must
    # have a local scratch path even if the run is mounted read-only.
    config["output_root"] = None
    bind_runtime_config(config)
    run = TaskRun(config, task=saved["task"], rate=saved["penetration"], output_root=scratch, splits=("validation",))
    checkpoint = load_checkpoint(run_dir / "best_checkpoint.pt", map_location=run.device)
    assert_conservation_checkpoint(checkpoint, config, normalization_sha256=run.package["state_normalization_sha256"])
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    assert_statistics_checkpoint(checkpoint, run)
    model = run.build_model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return run, model


def _candidates(namespace, recommendation, audit):
    pool = list(recommendation.get("gpu_candidates") or [])
    rows = {(row["preprocess"], row["k"]): row for row in recommendation.get("candidates", [])}
    keys = [(item["preprocess"], item["k"]) for item in pool]
    if audit.get("scope") == FOUR_FREQUENCY_SCOPE:
        keys = list(FOCUS_CANDIDATES[:2]) + (
            [FOCUS_CANDIDATES[2]] if rows.get(FOCUS_CANDIDATES[2], {}).get("screen_pass") else []
        ) + keys[:2]
    for value in namespace.gpu_candidate:
        preprocess, sep, k = value.partition(":")
        if not sep or preprocess not in PREPROCESSES or not k.isdigit() or int(k) not in K_GRID:
            raise ValueError(f"invalid --gpu-candidate {value!r}; expected raw:K or row_l2:K")
        keys.append((preprocess, int(k)))
    result = []
    for key in dict.fromkeys(keys):
        row = rows.get(key, {})
        if not row.get("published"):
            raise ValueError(f"GPU candidate {key} has no published map")
        result.append({"preprocess": key[0], "k": key[1], "screen_pass": row.get("screen_pass")})
    return result


def _replay(namespace: Any, frequency: str, cache: Path) -> int:
    identity = read_json(Path(namespace.cache) / "identity" / "adaptive0" / frequency / "manifest.json", {})
    if identity.get("status") != "ready":
        atomic_json(cache / "status.json", {"status": "blocked", "reason": "adaptive0 identity is not ready"})
        return 2
    recommendation = read_json(Path(namespace.report) / "provisional_recommendation.json", {})
    report = Path(namespace.report)
    audit = read_json(report / "manifest.json", {})
    candidates = _candidates(namespace, recommendation, audit)
    if not candidates:
        atomic_json(cache / "status.json", {"status": "skipped", "reason": "no CPU candidate was available"})
        return 0
    run_dir = Path(identity["run_dir"])
    labels_by_key = {}
    if audit.get("scope") == FOUR_FREQUENCY_SCOPE:
        from .delivery import verified_candidate, verified_report

        audit, roads = verified_report(report, namespace.audit_id)
        if audit["primary_sources"][frequency]["checkpoint_sha256"] != identity["inflow"]["checkpoint_sha256"]:
            raise ValueError("replay cache checkpoint does not match the CPU report")
        for candidate in candidates:
            preprocess, k = candidate["preprocess"], candidate["k"]
            path, _proof = verified_candidate(report, audit, roads, preprocess, k)
            labels_by_key[(preprocess, k)] = np.load(path / "road_class_ids.npy", allow_pickle=False)
    else:
        for item in candidates:
            preprocess, k = item["preprocess"], item["k"]
            labels_by_key[(preprocess, k)] = np.load(
                report / "candidates" / preprocess / f"k_{k}" / "road_class_ids.npy", allow_pickle=False,
            )
    checkpoint_hash = file_sha256(run_dir / "best_checkpoint.pt")
    if checkpoint_hash != identity["inflow"]["checkpoint_sha256"]:
        atomic_json(cache / "status.json", {"status": "blocked", "reason": "checkpoint hash changed after the CPU audit"})
        return 2
    signature = canonical_sha({
        "checkpoint_sha256": checkpoint_hash, "gpu_windows": namespace.gpu_windows,
        "candidates": [(key, array_sha256(labels)) for key, labels in labels_by_key.items()],
        "version": 2,
    })
    done = read_status(cache / "status.json")
    if (
        not namespace.recover_validation and done.get("status") == "complete" and done.get("fingerprint") == signature
        and _replay_files_match(cache, done)
    ):
        return 0
    atomic_json(cache / "status.json", {"status": "running", "fingerprint": signature})
    run, model = _open_bound_run(run_dir, "cuda:0", cache / "scratch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    weight = model.embedding.node_embedding.weight
    original = weight.detach().cpu().numpy().astype(np.float32).copy()
    if original.shape != (N_NODES, NID_DIM) or array_sha256(original) != identity["inflow"]["nid_sha256"]:
        raise RuntimeError(f"NID shape {original.shape}")
    windows = _freeze_windows(run, int(namespace.gpu_windows))
    atomic_json(cache / "windows.json", windows)
    stored = read_json(run_dir / "validation_sampling_metrics.json", {})
    expected = float(stored["mean"]["inflow_mae"])
    baseline = _score_full(run, model)
    with _swapped(weight, original):
        replay = _score_full(run, model)
    if (
        not np.isfinite([baseline, expected, replay]).all()
        or abs(baseline - expected) > RECONCILE_ATOL or abs(baseline - replay) > REPLAY_ATOL
    ):
        atomic_json(cache / "status.json", {
            "status": "invalid",
            "reason": "full validation inflow MAE does not match the saved run or the identity replay",
            "baseline_inflow_mae": baseline,
            "replay_inflow_mae": replay,
            "saved_inflow_mae": expected,
        })
        return 2
    recovered = {}
    if namespace.recover_validation:
        try:
            recovered["adaptive0"] = _recover_validation(run, model, identity, cache / "validation" / "adaptive0")
        except (OSError, ValueError, RuntimeError) as exc:
            recovered["adaptive0"] = {"status": "unavailable", "reason": str(exc)}
    subset_base = _score_windows(run, model, windows)
    rows = [_aggregate_row("baseline", None, None, subset_base, subset_base)]
    details = []
    for candidate in candidates:
        labels = labels_by_key[(candidate["preprocess"], candidate["k"])]
        conditions = _conditions(original, labels.astype(np.int64), candidate)
        for name, table, meta in conditions:
            with _swapped(weight, table):
                scored = _score_windows(run, model, windows)
            rows.append(_aggregate_row(name, candidate, meta, subset_base, scored))
            details.extend(_paired_rows(name, candidate, windows, subset_base, scored))
    rows.extend(_comparable_means(rows))
    after = weight.detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(after, original) or file_sha256(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise RuntimeError("intervention changed the in-memory table or the checkpoint file")
    if namespace.recover_validation:
        del run, model, weight
        e = read_json(Path(namespace.cache) / "identity" / "e" / frequency / "manifest.json", {})
        if e.get("status") == "ready" and e.get("metrics_comparable") and (
            e.get("road_ids_sha256") == identity.get("road_ids_sha256")
            and e["verified_identity"]["splits"]["validation"] == identity["verified_identity"]["splits"]["validation"]
        ):
            try:
                recovered["e"] = _recover_validation(None, None, e, cache / "validation" / "e")
            except (OSError, ValueError, RuntimeError) as exc:
                recovered["e"] = {"status": "unavailable", "reason": str(exc)}
        else:
            recovered["e"] = {"status": "unavailable", "reason": "comparable E identity is unavailable"}
    write_csv(cache / "intervention_summary.csv", rows)
    write_csv(cache / "intervention_windows.csv", details)
    atomic_json(cache / "status.json", {
        "status": "complete",
        "reason": None,
        "windows": len(windows["windows"]),
        "candidates": candidates,
        "saved_inflow_mae": expected,
        "baseline_inflow_mae": baseline,
        "fingerprint": signature,
        "validation_recovery": recovered,
        "files_sha256": {name: file_sha256(cache / name) for name in REPLAY_FILES},
        "note": "results do not change the CPU labels",
    })
    return 0


def _recover_validation(run, model, identity: dict, destination: Path) -> dict:
    """Re-create missing validation archives locally, one seed at a time."""
    from MSTT.prediction_archive import capture_path, install_capture
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    from .common import EVAL_SEEDS
    from .semantics import _open_validation_seed, _read_validation_archive

    source = Path(identity["run_dir"])
    sha = identity["inflow"]["checkpoint_sha256"]
    dates = identity["verified_identity"]["splits"]["validation"]
    checkpoint = source / "best_checkpoint.pt"
    if file_sha256(checkpoint) != sha:
        raise ValueError("recovery checkpoint hash changed after the CPU audit")
    missing = {seed for seed in EVAL_SEEDS if _open_validation_seed(
        source, sha, seed, dates, replay_root=destination,
    )["status"] != "ready"}
    if not missing:
        return {"status": "already_available"}
    if run is None:
        run, model = _open_bound_run(source, "cuda:0", destination / "scratch")
    if (
        run.graph_info["graph_sha256"] != identity["verified_identity"]["graph_sha256"]
        or file_sha256(run.data_root / "split_manifest.json") != identity["verified_identity"]["split_manifest_sha256"]
    ):
        raise ValueError("recovery inputs differ from the verified CPU audit")
    metrics = read_json(source / "validation_sampling_metrics.json", {})
    per_seed = metrics.get("per_seed") or {}
    recovered = []
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".validation-", dir=destination) as scratch:
        run.config["chunked_eval"] = True
        run.capture_predictions = True
        run.capture_root = scratch
        run.capture_role = "inflow"
        run.capture_sha = sha
        for seed, loader in iter_sampling_loaders(run.loaders["validation"]):
            if seed not in missing:
                continue
            with _no_grad():
                result, _packed = run._evaluate_single(model, "validation", loader, None)
            path = capture_path(Path(scratch), "inflow", sha, "validation", seed)
            checked = _read_validation_archive(path, source, sha, seed, dates)
            expected = per_seed.get(str(seed), {}).get("inflow_mae")
            if (
                checked["status"] != "ready" or expected is None
                or not np.isfinite(result["inflow_mae"])
                or abs(float(result["inflow_mae"]) - float(expected)) > RECONCILE_ATOL
            ):
                raise ValueError(f"validation recovery identity did not reconcile for seed {seed}: {checked.get('reason') or expected}")
            if file_sha256(checkpoint) != sha:
                raise ValueError("checkpoint hash changed during validation recovery")
            install_capture(
                path, capture_path(destination, "inflow", sha, "validation", seed),
                seed=seed, checkpoint_sha=sha, split="validation",
            )
            recovered.append(seed)
    return {"status": "complete" if set(recovered) == missing else "partial", "recovered_seeds": recovered}


def _freeze_windows(run, limit: int) -> dict[str, Any]:
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    strata: dict[tuple, list[dict[str, Any]]] = {}
    loader = run.loaders["validation"]
    for seed, seed_loader in iter_sampling_loaders(loader):
        dataset = seed_loader.dataset
        day_type = np.asarray(dataset.day_type, dtype=np.int64)
        target = np.asarray(dataset.target_slot, dtype=np.int64)
        day_index = np.asarray(dataset.day_index, dtype=np.int64)
        starts = np.asarray(dataset.window_start_slot, dtype=np.int64)
        positions = np.concatenate([[0], np.cumsum(starts[1:] <= starts[:-1])]).astype(np.int64)
        manifest = json.loads((Path(dataset.data_root) / "split_manifest.json").read_text(encoding="utf-8"))
        split_dates = [str(day) for day in manifest["validation"]]
        if int(positions.max()) >= len(split_dates):
            raise RuntimeError("validation window day position is outside split_manifest.json")
        for index in range(len(dataset)):
            band = _band(int(target[index]))
            date = split_dates[int(positions[index])]
            key = (int(seed), date, int(day_type[index]), band)
            bucket = strata.setdefault(key, [])
            bucket.append({
                "seed": int(seed),
                "index": int(index),
                "date": date,
                "day_type": int(day_type[index]),
                "target_slot": int(target[index]),
                "day_index": int(day_index[index]),
                "band": band,
            })
    for values in strata.values():
        values.sort(key=lambda item: (item["target_slot"], item["index"]))
    picked = []
    cursors = {key: 0 for key in strata}
    while len(picked) < limit and any(cursors[key] < len(strata[key]) for key in strata):
        for key in sorted(strata):
            cursor = cursors[key]
            if cursor >= len(strata[key]):
                continue
            picked.append(strata[key][cursor])
            cursors[key] = cursor + 1
            if len(picked) >= limit:
                break
    return {
        "limit": limit,
        "windows": picked,
        "strata": {f"{key[0]}|{key[1]}|{key[2]}|{key[3]}": len(value) for key, value in strata.items()},
        "picked_per_stratum": _picked_counts(picked),
        "rule": "round-robin over seed, split date, official day_type, and target-slot band; earliest target slot inside a stratum",
    }


def _score_full(run, model) -> float:
    from MSTT.trainer import move_batch, predict_with_aux
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    scores = []
    with _no_grad():
        for _seed, loader in iter_sampling_loaders(run.loaders["validation"]):
            absolute = 0.0
            count = 0
            for batch in loader:
                batch = move_batch(batch, run.device)
                outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
                physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()[:, 0, :, 0]
                truth = batch["y_raw"].detach().float().cpu().numpy()[:, 0, :, 0]
                absolute += float(np.abs(physical - truth).sum())
                count += int(physical.size)
            scores.append(absolute / count)
    return float(np.mean(scores))


def _score_windows(run, model, frozen: dict[str, Any]) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    from MSTT.trainer import move_batch, predict_with_aux
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
    from torch.utils.data import DataLoader, Subset

    wanted: dict[int, list[int]] = {}
    for item in frozen["windows"]:
        wanted.setdefault(int(item["seed"]), []).append(int(item["index"]))
    output = {}
    with _no_grad():
        for seed, loader in iter_sampling_loaders(run.loaders["validation"]):
            indices = wanted.get(int(seed))
            if not indices:
                continue
            subset = DataLoader(
                Subset(loader.dataset, indices),
                batch_size=int(run.config["eval_batch_size"]),
                shuffle=False,
                num_workers=0,
            )
            cursor = 0
            for batch in subset:
                batch = move_batch(batch, run.device)
                outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
                physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()[:, 0]
                truth = batch["y_raw"].detach().float().cpu().numpy()[:, 0]
                error = physical - truth
                for local in range(error.shape[0]):
                    output[(int(seed), int(indices[cursor]))] = {
                        "mae": np.abs(error[local]).mean(axis=0),
                        "signed": error[local].mean(axis=0),
                    }
                    cursor += 1
    if len(output) != len(frozen["windows"]):
        raise RuntimeError(f"scored {len(output)} windows, list has {len(frozen['windows'])}")
    return output


def _conditions(table: np.ndarray, labels: np.ndarray, candidate: dict[str, Any]) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    items = []
    class_perm, class_moved = _permute_within(table, labels, RANDOM_SEEDS[0])
    items.append((f"{candidate['preprocess']}_k{candidate['k']}_class_permutation", class_perm, {"kind": "class_permutation", "seed": RANDOM_SEEDS[0], "moved": class_moved}))
    for seed in RANDOM_SEEDS:
        random_labels = _same_size_partition(labels, seed)
        table_perm, moved = _permute_within(table, random_labels, seed)
        items.append((
            f"{candidate['preprocess']}_k{candidate['k']}_random_permutation_s{seed}",
            table_perm,
            {"kind": "random_permutation", "seed": seed, "moved": moved, "comparable": _comparable(class_moved, moved)},
        ))
    class_center, class_changed = _replace_center(table, labels)
    items.append((f"{candidate['preprocess']}_k{candidate['k']}_class_center", class_center, {"kind": "class_center", "seed": None, "changed": class_changed}))
    for seed in RANDOM_SEEDS:
        random_labels = _same_size_partition(labels, seed)
        center, changed = _replace_center(table, random_labels)
        items.append((
            f"{candidate['preprocess']}_k{candidate['k']}_random_center_s{seed}",
            center,
            {"kind": "random_center", "seed": seed, "changed": changed, "comparable": _comparable(class_changed, changed)},
        ))
    return items


def _permute_within(table: np.ndarray, labels: np.ndarray, seed: int) -> tuple[np.ndarray, int]:
    generator = np.random.default_rng(int(seed))
    output = table.copy()
    moved = 0
    for label in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == label)
        if members.size <= 1:
            continue
        order = generator.permutation(members.size)
        output[members] = table[members[order]]
        moved += int(np.count_nonzero(order != np.arange(members.size)))
    return output, moved


def _replace_center(table: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, int]:
    output = table.copy()
    changed = 0
    for label in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == label)
        center = table[members].mean(axis=0).astype(np.float32)
        output[members] = center
        changed += int(np.count_nonzero(np.any(table[members] != center, axis=1)))
    return output, changed


def _same_size_partition(labels: np.ndarray, seed: int) -> np.ndarray:
    generator = np.random.default_rng(int(seed))
    sizes = np.bincount(labels)
    order = generator.permutation(labels.shape[0])
    assigned = np.empty(labels.shape[0], dtype=np.int64)
    start = 0
    for label, size in enumerate(sizes):
        assigned[order[start:start + int(size)]] = label
        start += int(size)
    return assigned


def _aggregate_row(name: str, candidate: dict[str, Any] | None, meta: dict[str, Any] | None, baseline: dict, scored: dict) -> dict[str, Any]:
    base = _mean_metrics(baseline)
    value = _mean_metrics(scored)
    row = {
        "condition": name,
        "preprocess": None if candidate is None else candidate.get("preprocess"),
        "k": None if candidate is None else candidate.get("k"),
        "kind": None if meta is None else meta.get("kind"),
        "seed": None if meta is None else meta.get("seed"),
        "moved_or_changed": None if meta is None else meta.get("moved", meta.get("changed")),
        "comparable_to_class_condition": None if meta is None else meta.get("comparable"),
    }
    for index, channel in enumerate(("inflow", "outflow", "accumulation_start", "accumulation_end")):
        row[f"{channel}_mae"] = value["mae"][index]
        row[f"{channel}_mae_delta"] = value["mae"][index] - base["mae"][index]
        row[f"{channel}_signed"] = value["signed"][index]
        row[f"{channel}_signed_delta"] = value["signed"][index] - base["signed"][index]
    return row


def _paired_rows(name, candidate, frozen, baseline, scored) -> list[dict[str, Any]]:
    rows = []
    for item in frozen["windows"]:
        key = (int(item["seed"]), int(item["index"]))
        rows.append({
            "condition": name,
            "preprocess": candidate["preprocess"],
            "k": candidate["k"],
            "seed": item["seed"],
            "index": item["index"],
            "date": item["date"],
            "day_type": item["day_type"],
            "target_slot": item["target_slot"],
            "band": item["band"],
            "inflow_mae": float(scored[key]["mae"][0]),
            "inflow_mae_delta": float(scored[key]["mae"][0] - baseline[key]["mae"][0]),
            "inflow_signed": float(scored[key]["signed"][0]),
            "inflow_signed_delta": float(scored[key]["signed"][0] - baseline[key]["signed"][0]),
        })
    return rows


def _comparable_means(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean only the random draws marked comparable to the class condition. Each draw row stays in the table."""
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("kind") not in {"random_permutation", "random_center"}:
            continue
        key = (row.get("preprocess"), row.get("k"), row.get("kind"))
        grouped.setdefault(key, []).append(row)
    means = []
    channels = ("inflow", "outflow", "accumulation_start", "accumulation_end")
    for (preprocess, k, kind), group in grouped.items():
        used = [row for row in group if row.get("comparable_to_class_condition") is True]
        mean = {
            "condition": f"{preprocess}_k{k}_{kind}_comparable_mean",
            "preprocess": preprocess,
            "k": k,
            "kind": f"{kind}_mean",
            "seed": "mean",
            "n_draws": len(used),
            "n_random_draws": len(group),
            "comparable_to_class_condition": bool(used),
        }
        for channel in channels:
            if not used:
                mean[f"{channel}_mae_delta"] = None
                mean[f"{channel}_signed_delta"] = None
                continue
            mean[f"{channel}_mae_delta"] = float(np.mean([float(row[f"{channel}_mae_delta"]) for row in used]))
            mean[f"{channel}_signed_delta"] = float(np.mean([float(row[f"{channel}_signed_delta"]) for row in used]))
        means.append(mean)
    return means


def _mean_metrics(scored: dict[tuple[int, int], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    mae = np.mean([value["mae"] for value in scored.values()], axis=0)
    signed = np.mean([value["signed"] for value in scored.values()], axis=0)
    return {"mae": mae, "signed": signed}


def _comparable(left: int, right: int) -> bool:
    return abs(int(left) - int(right)) <= max(5, int(0.02 * N_NODES))


def _band(slot: int) -> str:
    for start, stop, name in BANDS:
        if start <= slot < stop:
            return name
    return "other"


def _picked_counts(windows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in windows:
        key = f"{item['seed']}|{item['date']}|{item['day_type']}|{item['band']}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _swapped(weight, table: np.ndarray):
    import torch

    class _Swap:
        def __enter__(self):
            self.previous = weight.detach().clone()
            with torch.no_grad():
                weight.copy_(torch.as_tensor(table, device=weight.device, dtype=weight.dtype))
            return self

        def __exit__(self, exc_type, exc, traceback):
            with torch.no_grad():
                weight.copy_(self.previous)
            return False

    return _Swap()


def _no_grad():
    import torch
    return torch.inference_mode()


def _visible_cards(cards: dict[int, dict], wanted: set[int] | None) -> list[int]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = {part.strip() for part in visible.split(",")} if visible is not None else None
    return [
        index for index in sorted(cards)
        if (wanted is None or index in wanted)
        and (allowed is None or str(index) in allowed or cards[index]["uuid"] in allowed)
    ]


def _free_cards(cards: dict[int, dict], wanted: set[int] | None) -> list[int]:
    return [index for index in _visible_cards(cards, wanted) if not cards[index]["pids"]]


def _spawn(namespace: Any, frequency: str, gpu: int, lease_fd: int, attempt_id: str) -> subprocess.Popen:
    command = [
        sys.executable, "-m", "analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run",
        "--stage", "gpu-frequency",
        "--audit-id", namespace.audit_id,
        "--frequency", frequency,
        "--frequencies", ",".join(namespace.frequencies),
        "--gpu", str(gpu),
        "--gpu-lease-fd", str(lease_fd),
        "--gpu-attempt-id", attempt_id,
        "--gpu-windows", str(namespace.gpu_windows),
        "--threads", str(namespace.threads),
        "--resolved-cache", str(namespace.cache),
        "--resolved-report", str(namespace.report),
    ]
    for candidate in namespace.gpu_candidate:
        command.extend(["--gpu-candidate", candidate])
    if namespace.recover_validation:
        command.append("--recover-validation")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    log_dir = Path(namespace.cache) / "gpu" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{frequency}.log").open("a", encoding="utf-8") as handle:
        return subprocess.Popen(
            command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, pass_fds=(lease_fd,),
            start_new_session=tuple(namespace.frequencies) == FREQUENCIES,
        )


def _stop_requested() -> bool:
    from data_root import tmp_root
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import OPS_NAME

    return (tmp_root() / "trafficflow" / "control" / OPS_NAME / "STOP").is_file()


def read_status(path: Path) -> dict[str, Any]:
    try:
        payload = read_json(path, {})
    except UnicodeDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}
