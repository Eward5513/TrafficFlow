"""Optional frozen NID interventions. They do not change the CPU labels.

The numeric check scores the full validation split. Every intervention after
that uses one frozen window list. ``override_identity`` does not apply when
``identity_axis`` is ``none``, so the swap restores ``node_embedding.weight``
on the temporary model and never writes a checkpoint.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    N_NODES,
    atomic_json,
    file_sha256,
    read_json,
    write_csv,
)

BANDS = ((0, 72, "night"), (72, 120, "morning"), (120, 192, "midday"), (192, 240, "evening"), (240, 288, "late"))
RANDOM_SEEDS = (42, 43, 44)
RECONCILE_ATOL = 1e-3
REPLAY_ATOL = 1e-5


def schedule(namespace: Any) -> int:
    """Start at most two frequency workers on free cards. CPU artifacts stay either way."""
    from MSTT.run_temporal_mix_e_adaptive0 import query_gpus

    cache = Path(namespace.cache)
    report = Path(namespace.report)
    frequencies = list(namespace.frequencies)
    wanted = [int(item) for item in str(namespace.gpus).split(",") if item.strip()] if namespace.gpus else None
    pending = list(frequencies)
    failures = []
    coverage = read_json(report / "coverage.json", {})
    coverage["gpu"] = coverage.get("gpu") or {}
    while pending:
        free = _free_cards(query_gpus(), wanted)
        if not free:
            if not namespace.gpu_wait:
                for frequency in pending:
                    coverage["gpu"][frequency] = {"status": "skipped_no_gpu", "reason": "no free card and --gpu-wait was not set"}
                pending.clear()
                break
            _stop_if_requested()
            time.sleep(max(5, int(namespace.poll_seconds)))
            continue
        wave = pending[: min(2, len(free))]
        del pending[: len(wave)]
        processes = []
        for frequency, gpu in zip(wave, free):
            processes.append((frequency, gpu, _spawn(namespace, frequency, gpu)))
        for frequency, gpu, process in processes:
            code = process.wait()
            if code != 0:
                failures.append(frequency)
                coverage["gpu"][frequency] = {"status": "failed", "reason": f"worker exit {code}", "gpu": gpu}
            else:
                done = read_json(cache / "gpu" / frequency / "status.json", {})
                coverage["gpu"][frequency] = done or {"status": "complete", "gpu": gpu}
    atomic_json(report / "coverage.json", coverage)
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.report import write_report

    write_report(report)
    return 2 if failures else 0


def run_frequency(namespace: Any) -> int:
    from MSTT.run_temporal_mix_e_adaptive0 import GpuLease, query_gpus

    frequency = str(namespace.frequency)
    gpu = int(namespace.gpu)
    cards = query_gpus()
    if gpu not in cards or cards[gpu]["pids"]:
        raise SystemExit(f"gpu {gpu} is not free")
    cache = Path(namespace.cache) / "gpu" / frequency
    cache.mkdir(parents=True, exist_ok=True)
    lease = GpuLease(cards[gpu]["uuid"], {"owner": "mstt_temporal_mix_e_adaptive0_nid_audit", "frequency": frequency, "pid": os.getpid()})
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return _replay(namespace, frequency, cache)
    finally:
        lease.release()


def _replay(namespace: Any, frequency: str, cache: Path) -> int:
    from analysis.mstt_id_pretrain.intervene import _open

    identity = read_json(Path(namespace.cache) / "identity" / "adaptive0" / frequency / "manifest.json", {})
    if identity.get("status") != "ready":
        atomic_json(cache / "status.json", {"status": "blocked", "reason": "adaptive0 identity is not ready"})
        return 2
    recommendation = read_json(Path(namespace.report) / "provisional_recommendation.json", {})
    candidates = list(recommendation.get("gpu_candidates") or [])[:3]
    if not candidates:
        atomic_json(cache / "status.json", {"status": "skipped", "reason": "no CPU candidate was available"})
        return 0
    run_dir = Path(identity["run_dir"])
    checkpoint_hash = file_sha256(run_dir / "best_checkpoint.pt")
    if checkpoint_hash != identity["inflow"]["checkpoint_sha256"]:
        atomic_json(cache / "status.json", {"status": "blocked", "reason": "checkpoint hash changed after the CPU audit"})
        return 2
    run, model = _open(run_dir, "cuda:0")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    weight = model.embedding.node_embedding.weight
    original = weight.detach().cpu().numpy().astype(np.float32).copy()
    if original.shape != (N_NODES, original.shape[1]):
        raise RuntimeError(f"NID shape {original.shape}")
    windows = _freeze_windows(run, int(namespace.gpu_windows))
    atomic_json(cache / "windows.json", windows)
    stored = read_json(run_dir / "validation_sampling_metrics.json", {})
    expected = float(stored["mean"]["inflow_mae"])
    baseline = _score_full(run, model)
    with _swapped(weight, original):
        replay = _score_full(run, model)
    if abs(baseline - expected) > RECONCILE_ATOL or abs(baseline - replay) > REPLAY_ATOL:
        atomic_json(cache / "status.json", {
            "status": "invalid",
            "reason": "full validation inflow MAE does not match the saved run or the identity replay",
            "baseline_inflow_mae": baseline,
            "replay_inflow_mae": replay,
            "saved_inflow_mae": expected,
        })
        return 2
    subset_base = _score_windows(run, model, windows)
    rows = [_aggregate_row("baseline", None, None, subset_base, subset_base)]
    details = []
    for candidate in candidates:
        labels = np.load(Path(namespace.report) / "candidates" / candidate["preprocess"] / f"k_{candidate['k']}" / "road_class_ids.npy")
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
    write_csv(cache / "intervention_summary.csv", rows)
    write_csv(cache / "intervention_windows.csv", details)
    atomic_json(cache / "status.json", {
        "status": "complete",
        "reason": None,
        "windows": len(windows["windows"]),
        "candidates": candidates,
        "saved_inflow_mae": expected,
        "baseline_inflow_mae": baseline,
        "note": "results do not change the CPU labels",
    })
    return 0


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


def _score_windows(run, model, frozen: dict[str, Any]) -> dict[int, dict[str, np.ndarray]]:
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


def _mean_metrics(scored: dict[int, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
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
    return torch.no_grad()


def _free_cards(cards: dict[int, dict], wanted: list[int] | None) -> list[int]:
    free = []
    for index in sorted(cards):
        if wanted is not None and index not in wanted:
            continue
        if cards[index]["pids"]:
            continue
        free.append(index)
    return free


def _spawn(namespace: Any, frequency: str, gpu: int) -> subprocess.Popen:
    command = [
        sys.executable, "-m", "analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run",
        "--stage", "gpu-frequency",
        "--audit-id", namespace.audit_id,
        "--frequency", frequency,
        "--gpu", str(gpu),
        "--gpu-windows", str(namespace.gpu_windows),
        "--threads", str(namespace.threads),
        "--resolved-cache", str(namespace.cache),
        "--resolved-report", str(namespace.report),
    ]
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONUNBUFFERED"] = "1"
    log_dir = Path(namespace.cache) / "gpu" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handle = (log_dir / f"{frequency}.log").open("a", encoding="utf-8")
    return subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def _stop_if_requested() -> None:
    from task_runtime import scheduler_dir
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import OPS_NAME

    if (scheduler_dir(OPS_NAME) / "STOP").is_file():
        raise SystemExit("STOP file is present; GPU wait ended")


def read_status(path: Path) -> dict[str, Any]:
    payload = read_json(path, {})
    return payload if isinstance(payload, dict) else {}
