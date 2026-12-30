"""One acceptance contract for a time-decomposition training run.

The controller, ``MSTT.finish_run``, and the end of ``train_task`` all read this module.
It looks at files only. A run is complete when training reached its real end and every
final artifact is present and consistent: both winners, root and by_loss metrics,
``checkpoint_comparison.json``, five-seed archives for both splits, and completed
monitoring. Nothing here relaxes a check to turn a missing artifact into a pass.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from MSTT.prediction_archive import ARCHIVE_PROTOCOL, ArchiveError, monitor_archives_ok, verify_npz

BEST = "best_checkpoint.pt"
LOSS = "best_by_loss_checkpoint.pt"
LAST = "last_checkpoint.pt"
PENDING = ("best_checkpoint.pending.pt", "best_by_loss_checkpoint.pending.pt")
FINISHED = "training_finished.json"
SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("validation", "test")
METRIC_FILES = (
    "validation_metrics.json", "test_metrics.json",
    "validation_sampling_metrics.json", "test_sampling_metrics.json",
)
UNRECOVERABLE = {"inflow_checkpoint", "loss_checkpoint", "winner_epochs", "history"}


def read_object(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return body if isinstance(body, dict) else {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def history_rows(directory: Path) -> list[dict]:
    path = Path(directory) / "training_history.json"
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and "epoch" in row]


def continuous(rows: list[Mapping]) -> bool:
    return bool(rows) and [int(row["epoch"]) for row in rows] == list(range(len(rows)))


def earliest_minimum(rows: list[Mapping], key: str) -> Mapping | None:
    finite = []
    for row in rows:
        value = row.get(key)
        try:
            ok = value is not None and math.isfinite(float(value))
        except (TypeError, ValueError):
            ok = False
        if ok:
            finite.append(row)
    if not finite:
        return None
    return min(finite, key=lambda row: (float(row[key]), int(row["epoch"])))


def _torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return None


def checkpoint_epoch(path: Path) -> int | None:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    payload = _torch_load(path)
    if not isinstance(payload, dict) or "epoch" not in payload:
        return None
    return int(payload["epoch"])


def read_last(directory: Path, run_id: str | None) -> dict | None:
    """The committed last checkpoint, or None when it is absent, unreadable, or from another run."""
    path = Path(directory) / LAST
    if not path.is_file() or path.stat().st_size == 0:
        return None
    payload = _torch_load(path)
    if not isinstance(payload, dict):
        return None
    if not {"model_state_dict", "optimizer_state_dict", "epoch"} <= set(payload):
        return None
    saved = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    if run_id and saved.get("run_id") and str(saved["run_id"]) != str(run_id):
        return None
    history = payload.get("history")
    history = list(history) if isinstance(history, list) else []
    epoch = int(payload["epoch"])
    if history and (len(history) != epoch + 1 or not continuous(history)):
        return None
    return {"epoch": epoch, "history": history, "wait": int(payload.get("wait") or 0)}


def monitor_enabled(config: Mapping) -> bool:
    return bool(config.get("monitor_enabled", int(config.get("monitor_level", 0) or 0) > 0))


def uses_chunked_protocol(config: Mapping) -> bool:
    return bool(config.get("chunked_eval")) and monitor_enabled(config)


def write_training_finished(
    run_dir: Path, *, run_id: str, committed_epoch: int, epochs: int, early_stopped: bool, history_epochs: int,
) -> None:
    """Training-end evidence. It is written only after the last epoch's checkpoints are committed."""
    from reimplementation.common.utils.atomic_io import atomic_write_json

    atomic_write_json(Path(run_dir) / FINISHED, {
        "status": "training_finished",
        "run_id": str(run_id or ""),
        "committed_epoch": int(committed_epoch),
        "epochs_required": int(epochs),
        "early_stopped": bool(early_stopped),
        "history_epochs": int(history_epochs),
    })


def _counts(meta: Mapping, directory: Path) -> dict[str, int] | None:
    raw = meta.get("sample_counts")
    if isinstance(raw, Mapping) and all(split in raw for split in SPLITS):
        return {split: int(raw[split]) for split in SPLITS}
    found = {}
    for split in SPLITS:
        value = read_object(Path(directory) / f"{split}_metrics.json").get("sample_count")
        if value is not None:
            found[split] = int(value)
    return found if len(found) == len(SPLITS) else None


def _softmix_monitoring(base: Path, config: Mapping, run_id: str | None) -> tuple[bool, str]:
    epochs = {int(n) - 1 for n in config["monitor_mechanism_epochs"] if int(n) <= int(config["epochs"])}
    for name in ("expert_gradient_statistics.csv", "expert_routing.jsonl", "ffn_capacity.jsonl"):
        if not (base / name).is_file() or not (base / name).stat().st_size:
            return False, f"missing road FFN monitoring/{name}"
    required = {(epoch, c, e) for epoch in epochs for c in range(4) for e in range(4)}
    phases = {("init", None), ("best", None)} | {("epoch", epoch) for epoch in epochs}
    try:
        v2 = config.get("softmix_record_version") == 2
        if v2:
            from MSTT.softmix_evidence import verify
            verify(base / "softmix_v2", config, config["epochs"])
            probe = read_object(base / "manifest.json")["probes"]["train"][0]
            if probe["sampling_seed"] != 42 or (run_id and config["run_id"] != run_id):
                return False, "incorrect softmix v2 identity"
        with (base / "cross_class_expert_gradient_matrix.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                epoch, c, e = (int(row[key]) for key in ("epoch_index", "loss_class", "excluded_class"))
                required.remove((epoch, c, e))
                if v2:
                    total, missing = int(row["parameters"]), int(row["missing"])
                    if (row["expert"] != f"expert:ffn.{e}" or row["allowed"] != str(c != e)
                            or row["nonfinite"] != "False" or total != 3 or not 0 <= missing <= total
                            or (c != e and missing) or any(row[k] != str(probe[k]) for k in
                                ("probe_id", "date", "target_slot", "sampling_seed", "sample_index"))):
                        return False, f"invalid v2 gradient metadata {epoch,c,e}"
                    for key in ("grad_l2", "grad_rms"):
                        if missing == total and not row[key]:
                            continue
                        value = float(row[key])
                        if not math.isfinite(value) or value < 0 or (c == e and value):
                            return False, f"invalid v2 {key} {epoch,c,e}"
                    continue
                norm = float(row["grad_l2"] or 0)
                if not math.isfinite(norm) or (c == e and norm != 0):
                    return False, "invalid road FFN gradient matrix"
        with (base / "mechanisms.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                phases.remove((row["phase"], row["epoch_index"]))
                if ((run_id and row["run_id"] != run_id)
                        or {p["split"] for p in row["probes"]} != {"train", "validation"}
                        or any(len(p["road_softmix"]["classes"]) != 4 for p in row["probes"])):
                    return False, "incomplete road FFN probe"
    except (KeyError, IndexError, OSError, TypeError, ValueError, csv.Error) as exc:
        return False, f"invalid road FFN monitoring record: {exc}"
    if phases or required:
        return False, "missing road FFN mechanism epochs or gradient matrix entries"
    return True, "road FFN monitoring completed"


def monitoring_ok(directory: Path, config: Mapping, run_id: str | None) -> tuple[bool, str]:
    if not monitor_enabled(config):
        return True, "monitoring disabled in the run config"
    base = Path(directory) / "monitoring"
    summary = read_object(base / "summary.json")
    if not summary:
        return False, "monitoring/summary.json is missing"
    if summary.get("status") != "completed":
        return False, f"monitoring status is {summary.get('status')!r}"
    if summary.get("associations_written") is not True:
        return False, "monitoring associations were not written"
    if not (base / "associations" / "summary.json").is_file():
        return False, "monitoring/associations/summary.json is missing"
    if run_id and summary.get("run_id") and str(summary["run_id"]) != str(run_id):
        return False, f"monitoring belongs to run {summary['run_id']}"
    if config.get("loo_role"):
        from MSTT.loo_training import verify
        verify(base / "loo_v3", config, config["epochs"])
        for name in ("health", "mechanisms", "ffn_capacity", "module_stats"):
            file = base / f"{name}.jsonl"
            if not file.is_file() or not file.stat().st_size:
                return False, f"missing {name}"
        phases = {("init",None),("best",None)} | {("epoch",i-1) for i in config["monitor_mechanism_epochs"]}
        with (base/"mechanisms.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["phase"],row["epoch_index"]
                if (key not in phases or row["run_id"] != config["run_id"] or
                        {p["split"] for p in row["probes"]} != {"train","validation"}):
                    return False, f"invalid LOO probe {key}"
                phases.remove(key)
                for probe in row["probes"]:
                    routed = config["loo_role"] in ("S2","R")
                    if (routed != ("road_softmix" in probe)
                            or (routed and len(probe["road_softmix"]["classes"]) != 4)
                            or (config["loo_role"] != "R" and len(probe.get("branches",[])) != 4)):
                        return False, f"wrong branch evidence at {key}"
        if phases:
            return False, f"missing LOO probe phases {phases}"
        return True, "LOO evidence verified"
    if config.get("road_class_ffn_fusion") == "loo_softmax_v1":
        return _softmix_monitoring(base, config, run_id)
    return True, "monitoring completed"


def _metrics_ok(base: Path, seeds: list[int]) -> tuple[bool, str]:
    for name in METRIC_FILES:
        body = read_object(Path(base) / name)
        if not body:
            return False, f"{base.name}/{name} is missing or empty"
        if name.endswith("_sampling_metrics.json"):
            per_seed = body.get("per_seed")
            if not isinstance(per_seed, Mapping) or sorted(int(key) for key in per_seed) != sorted(int(s) for s in seeds):
                return False, f"{base.name}/{name} does not cover seeds {seeds}"
    return True, "ok"


def _comparison_ok(directory: Path, same_epoch: bool, inflow_epoch: int, loss_epoch: int, applicable: bool) -> tuple[bool, str]:
    body = read_object(Path(directory) / "checkpoint_comparison.json")
    if body.get("status") != "complete":
        return False, f"checkpoint_comparison status is {body.get('status')!r}"
    if not (Path(directory) / "checkpoint_comparison.csv").is_file():
        return False, "checkpoint_comparison.csv is missing"
    if bool(body.get("same_epoch")) != bool(same_epoch):
        return False, "checkpoint_comparison same_epoch disagrees with the winners"
    saved_loss = (body.get("best_by_loss") or {}).get("epoch_index")
    if saved_loss is None or int(saved_loss) != int(loss_epoch):
        return False, "checkpoint_comparison best_by_loss epoch disagrees with the winner"
    if applicable:
        saved_inflow = (body.get("best_by_inflow") or {}).get("epoch_index")
        if saved_inflow is None or int(saved_inflow) != int(inflow_epoch):
            return False, "checkpoint_comparison best_by_inflow epoch disagrees with the winner"
    return True, "ok"


def installable_captures(
    directory: Path, *, role: str, checkpoint_sha: str, seeds: list[int], counts: Mapping[str, int] | None,
) -> tuple[dict[tuple[str, int], Path], str]:
    """Same-weight captures that can be installed without a model. Empty when any seed is unusable."""
    base = Path(directory) / "_capture" / role / checkpoint_sha
    found: dict[tuple[str, int], Path] = {}
    for split in SPLITS:
        for seed in seeds:
            path = base / split / f"seed_{int(seed)}" / f"{split}.npz"
            sidecar = path.with_suffix(".identity.json")
            if not path.is_file() or not sidecar.is_file():
                return {}, f"{split} seed {seed} has no capture for this checkpoint"
            identity = read_object(sidecar)
            if (
                str(identity.get("checkpoint_sha256")) != str(checkpoint_sha)
                or str(identity.get("split")) != split
                or identity.get("seed") is None
                or int(identity["seed"]) != int(seed)
            ):
                return {}, f"{split} seed {seed} capture identity does not match"
            try:
                count = int(identity["sample_count"])
                if counts is not None and int(counts[split]) != count:
                    return {}, f"{split} seed {seed} capture has {count} rows, expected {counts[split]}"
                verify_npz(path, seed=int(seed), count=count)
            except (ArchiveError, KeyError, TypeError, ValueError, OSError) as exc:
                return {}, f"{split} seed {seed} capture is invalid: {exc}"
            found[(split, int(seed))] = path
    return found, "ok"


def final_status(
    directory: Path,
    *,
    config: Mapping,
    meta: Mapping,
    rows: list[Mapping],
    epochs: int,
    run_id: str | None,
    include_acceptance: bool = True,
    loo_run=None,
) -> dict[str, Any]:
    """Missing final artifacts for a run whose training has reached its end."""
    directory = Path(directory)
    missing: dict[str, str] = {}
    stages: dict[str, str] = {}
    seeds = [int(item) for item in (meta.get("evaluation_sampling_seeds") or config.get("evaluation_sampling_seeds") or SEEDS)]
    chunked = uses_chunked_protocol(config)
    if config.get("loo_role"):
        from MSTT.loo_contract import check_captures, evaluation_counts, metadata_counts, verify_parameters
        counts = evaluation_counts(directory, config, meta, seeds, run_id)
    else:
        counts = _counts(meta, directory)
    result: dict[str, Any] = {
        "missing": missing, "stages": stages, "seeds": seeds, "counts": counts,
        "checkpoint_sha": None, "loss_sha": None, "same_epoch": None, "chunked": chunked,
    }
    if not rows or not continuous(rows):
        missing["history"] = "training_history.json is absent or its epochs are not continuous"
        stages["training"] = "missing"
        return result
    stages["training"] = "complete"
    best, loss = directory / BEST, directory / LOSS
    if not best.is_file() or best.stat().st_size == 0:
        missing["inflow_checkpoint"] = f"{BEST} is missing"
    if not loss.is_file() or loss.stat().st_size == 0:
        missing["loss_checkpoint"] = f"{LOSS} is missing"
    if "inflow_checkpoint" in missing or "loss_checkpoint" in missing:
        stages["weights"] = "missing"
        return result
    inflow_epoch, loss_epoch = checkpoint_epoch(best), checkpoint_epoch(loss)
    applicable = str(rows[0].get("inflow_rule") or "applicable") == "applicable"
    expected_loss = earliest_minimum(rows, "val_objective_loss")
    expected_inflow = earliest_minimum(rows, "selection_value") if applicable else expected_loss
    if inflow_epoch is None or loss_epoch is None or expected_loss is None or expected_inflow is None:
        missing["winner_epochs"] = "a winner checkpoint is unreadable or the history has no finite selection value"
    elif int(inflow_epoch) != int(expected_inflow["epoch"]) or int(loss_epoch) != int(expected_loss["epoch"]):
        missing["winner_epochs"] = (
            f"winners are epochs {inflow_epoch}/{loss_epoch} but the history selects "
            f"{expected_inflow['epoch']}/{expected_loss['epoch']}"
        )
    if "winner_epochs" in missing:
        stages["weights"] = "inconsistent"
        return result
    stages["weights"] = "ok"
    same_epoch = int(inflow_epoch) == int(loss_epoch)
    sha = sha256_file(best)
    loss_sha = sha256_file(loss)
    result.update(checkpoint_sha=sha, loss_sha=loss_sha, same_epoch=same_epoch, inflow_epoch=inflow_epoch, loss_epoch=loss_epoch)
    ok, detail = _metrics_ok(directory, seeds)
    stages["root_metrics"] = "ok" if ok else "missing"
    if not ok:
        missing["root_metrics"] = detail
    ok, detail = _metrics_ok(directory / "by_loss", seeds)
    stages["loss_metrics"] = "ok" if ok else "missing"
    if not ok:
        missing["loss_metrics"] = detail
    ok, detail = _comparison_ok(directory, same_epoch, int(inflow_epoch), int(loss_epoch), applicable)
    stages["comparison"] = "ok" if ok else "missing"
    if not ok:
        missing["comparison"] = detail
    ok, detail = monitor_archives_ok(directory, seeds=seeds, checkpoint_sha=sha, counts=counts, allow_legacy=not chunked)
    stages["archives_root"] = "ok" if ok else "missing"
    if not ok:
        missing["archives_root"] = detail
    if chunked and not same_epoch:
        ok, detail = monitor_archives_ok(directory / "by_loss", seeds=seeds, checkpoint_sha=loss_sha, counts=counts)
        stages["archives_loss"] = "ok" if ok else "missing"
        if not ok:
            missing["archives_loss"] = detail
    if config.get("loo_role"):
        check_captures(directory, config["loo_identity"], result)
    ok, detail = monitoring_ok(directory, config, run_id)
    stages["monitoring"] = "ok" if ok else "missing"
    if not ok:
        missing["monitoring"] = detail
    if config.get("loo_role") and not missing:
        from MSTT.prediction_archive import verify_loo
        verify_loo(directory, config, rows, result)
        result["metadata_counts"] = metadata_counts(directory, config, meta, counts, loo_run)
        verify_parameters(directory, config["loo_identity"])
        stages["loo"] = "ok"
    if include_acceptance:
        problems = []
        if "metadata_counts" in result and meta.get("sample_counts") != result["metadata_counts"]:
            problems.append(f"{directory}/run_metadata.json sample_counts needs verified train/validation/test")
        if str(meta.get("status")) != "completed":
            problems.append(f"run_metadata status is {meta.get('status')!r}")
        if chunked:
            accepted = read_object(directory / "archive_acceptance.json")
            if accepted.get("status") != "ok" or accepted.get("checkpoint_sha256") != sha:
                problems.append("archive_acceptance.json is absent or names another checkpoint")
        stages["acceptance"] = "ok" if not problems else "missing"
        if problems:
            missing["acceptance"] = "; ".join(problems)
    return result


def plan_steps(directory: Path, status: Mapping[str, Any]) -> dict[str, bool]:
    """Which missing pieces can be repaired without a model, and which need weights on a device.

    Same-weight captures install on CPU. A same-epoch run reuses the root predictions for by_loss.
    The comparison file is rebuilt from the saved per-role metrics when both roles are intact.
    """
    need = set(status["missing"])
    steps = {
        "install_root": False, "install_loss": False, "eval_inflow": False, "eval_loss": False,
        "copy_loss": False, "comparison": "comparison" in need, "monitoring": "monitoring" in need,
        "accept": True,
    }
    same_epoch = bool(status.get("same_epoch"))
    if "archives_root" in need:
        found, _detail = installable_captures(
            directory, role="inflow", checkpoint_sha=str(status["checkpoint_sha"]),
            seeds=status["seeds"], counts=status["counts"],
        )
        steps["install_root"] = bool(found)
    if "archives_loss" in need:
        found, _detail = installable_captures(
            directory, role="by_loss", checkpoint_sha=str(status["loss_sha"]),
            seeds=status["seeds"], counts=status["counts"],
        )
        steps["install_loss"] = bool(found)
    steps["eval_inflow"] = "root_metrics" in need or ("archives_root" in need and not steps["install_root"])
    if same_epoch:
        steps["copy_loss"] = "loss_metrics" in need and not steps["eval_inflow"]
    else:
        steps["eval_loss"] = "loss_metrics" in need or ("archives_loss" in need and not steps["install_loss"])
    steps["needs_model"] = bool(steps["eval_inflow"] or steps["eval_loss"] or steps["monitoring"])
    return steps


def training_evidence(directory: Path, rows: list[Mapping], epochs: int, run_id: str | None) -> tuple[bool, str]:
    """Training reached its end, judged without a last checkpoint."""
    directory = Path(directory)
    if not rows or not continuous(rows):
        return False, "training_history.json is absent or not continuous"
    count = len(rows)
    finished = read_object(directory / FINISHED)
    if finished.get("status") == "training_finished":
        same_run = not run_id or not finished.get("run_id") or str(finished["run_id"]) == str(run_id)
        if (
            same_run
            and int(finished.get("committed_epoch", -1)) == count - 1
            and (count == int(epochs) or bool(finished.get("early_stopped")))
        ):
            return True, "training_finished.json matches the committed history"
    meta = read_object(directory / "run_metadata.json")
    if (
        meta.get("status") == "completed"
        and int(meta.get("epochs_in_history") or 0) == count
        and (count == int(epochs) or bool(meta.get("early_stopped")))
    ):
        return True, "completed metadata matches the history"
    if count == int(epochs):
        best, loss = directory / BEST, directory / LOSS
        if best.is_file() and loss.is_file():
            applicable = str(rows[0].get("inflow_rule") or "applicable") == "applicable"
            expected_loss = earliest_minimum(rows, "val_objective_loss")
            expected_inflow = earliest_minimum(rows, "selection_value") if applicable else expected_loss
            inflow_epoch, loss_epoch = checkpoint_epoch(best), checkpoint_epoch(loss)
            if (
                expected_loss is not None and expected_inflow is not None
                and inflow_epoch == int(expected_inflow["epoch"]) and loss_epoch == int(expected_loss["epoch"])
            ):
                return True, "full history with winners that match its selection"
    return False, "no training-finished record, and the history and winners do not prove the end"


def _has_progress(directory: Path) -> bool:
    directory = Path(directory)
    names = (
        "training_history.json", BEST, LOSS, LAST, FINISHED, "run_metadata.json",
        "checkpoint_comparison.json", "monitoring", "predictions", "by_loss",
    )
    return any((directory / name).exists() for name in names)


def assess_run(
    directory: Path | None,
    *,
    run_id: str | None = None,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Phase of one run directory.

    ``fresh``: no usable progress. ``resume``: continue the same run from its committed last
    checkpoint, ``next_epoch == epochs`` meaning zero extra epochs and only the formal final phase.
    ``finish``: committed training ended and missing final artifacts can be repaired separately.
    ``complete``: every artifact passes. ``blocked``: progress exists that cannot be trusted.
    """
    if directory is None or not Path(directory).exists():
        return {"phase": "absent", "reason": "run directory is absent", "missing": {}, "stages": {}}
    directory = Path(directory)
    config = read_object(directory / "resolved_config.json")
    if config.get("reconstruction"):
        from MSTT.reconstruction.protocol import check_native_result
        check_native_result(directory, config)
    meta = read_object(directory / "run_metadata.json")
    run_id = run_id or config.get("run_id") or meta.get("run_id")
    required = int(epochs or config.get("epochs") or meta.get("max_epochs") or 0)
    base: dict[str, Any] = {"missing": {}, "stages": {}, "run_id": run_id, "epochs": required}
    if required <= 0:
        if not _has_progress(directory):
            return {**base, "phase": "fresh", "reason": "no usable progress in the run directory"}
        return {**base, "phase": "blocked", "reason": "the required epoch count is unknown"}
    last = read_last(directory, run_id)
    last_file = (directory / LAST).is_file()
    if last is not None:
        next_epoch = int(last["epoch"]) + 1
        base.update(last_epoch=int(last["epoch"]), next_epoch=next_epoch, checkpoint_id=f"{directory.name}:{last['epoch']}")
        if next_epoch < required:
            base["stages"] = {"training": "running"}
            return {**base, "phase": "resume", "reason": f"last checkpoint is epoch {last['epoch']} of {required}"}
        rows = last["history"] or history_rows(directory)
        status = final_status(directory, config=config, meta=meta, rows=rows, epochs=required, run_id=run_id)
        base.update(stages=status["stages"], checkpoint_sha=status.get("checkpoint_sha"))
        if not status["missing"]:
            return {**base, "phase": "complete", "reason": "every final artifact passes"}
        if config.get("reconstruction"):
            return {**base, "phase": "finish", "next_epoch": required, "missing": status["missing"],
                    "reason": "committed prior ready for formal finalization"}
        softmix = config.get("road_class_ffn_fusion", "none") != "none"
        if ((softmix or config.get("result_write_mode") == "direct_final") and next_epoch == required
                and meta.get("split_manifest_sha256") and not (set(status["missing"]) & UNRECOVERABLE)
                and not any((directory / name).exists() for name in PENDING)
                and len(history_rows(directory)) == required and (directory / FINISHED).is_file()):
            if softmix:
                ok, why = training_evidence(directory, history_rows(directory), required, run_id)
                if not ok:
                    return {**base, "phase": "blocked", "reason": why}
            steps = plan_steps(directory, status)
            return {**base, "phase": "finish", "missing": status["missing"], "steps": steps,
                    "needs_model": steps["needs_model"], "reason": "committed road FFN training, repair final artifacts"
                    if softmix else "committed AFR training, repair final artifacts"}
        return {
            **base, "phase": "resume", "next_epoch": required, "missing": status["missing"],
            "reason": "last checkpoint is at the final epoch; the formal final phase must run",
        }
    rows = history_rows(directory)
    ok, why = training_evidence(directory, rows, required, run_id)
    if not ok:
        if _has_progress(directory):
            suffix = "; last_checkpoint.pt is unreadable or belongs to another run" if last_file else ""
            return {**base, "phase": "blocked", "reason": why + suffix}
        return {**base, "phase": "fresh", "reason": "no usable progress in the run directory"}
    status = final_status(directory, config=config, meta=meta, rows=rows, epochs=required, run_id=run_id)
    base.update(stages=status["stages"], checkpoint_sha=status.get("checkpoint_sha"), missing=status["missing"])
    if not status["missing"]:
        return {**base, "phase": "complete", "reason": "every final artifact passes"}
    if set(status["missing"]) & UNRECOVERABLE:
        first = sorted(set(status["missing"]) & UNRECOVERABLE)[0]
        return {**base, "phase": "blocked", "reason": f"{first}: {status['missing'][first]}"}
    steps = plan_steps(directory, status)
    return {
        **base, "phase": "finish", "needs_model": steps["needs_model"], "steps": steps,
        "reason": "training ended; missing " + ", ".join(sorted(status["missing"])),
    }


def accept_run(directory: Path, *, config: Mapping, rows: list[Mapping], status: Mapping[str, Any]) -> None:
    """Write acceptance after every stage passed. Acceptance is the last write; ``completed`` follows it."""
    from reimplementation.common.utils.atomic_io import atomic_write_json

    directory = Path(directory)
    meta = read_object(directory / "run_metadata.json")
    sha = str(status["checkpoint_sha"])
    seeds = list(status["seeds"])
    counts = status.get("counts")
    if config.get("loo_role"):
        from MSTT.loo_contract import expect, metadata_counts
        counts = metadata_counts(directory, config, meta, counts)
        expect(directory / "run_metadata.json", "sample_counts", counts, status["metadata_counts"])
    if status.get("chunked"):
        atomic_write_json(directory / "archive_acceptance.json", {
            "status": "ok", "protocol": ARCHIVE_PROTOCOL, "checkpoint_sha256": sha, "seeds": seeds,
        })
        meta["archive_protocol"] = ARCHIVE_PROTOCOL
    meta.update({
        "checkpoint_format": 2,
        "epochs_in_history": len(rows),
        "evaluation_sampling_seeds": seeds,
        "run_id": config.get("run_id") or meta.get("run_id"),
        "task": config.get("task") or meta.get("task"),
        "status": "completed",
    })
    meta.pop("reason", None)
    meta.pop("stage", None)
    if counts is not None:
        meta["sample_counts"] = dict(counts)
    atomic_write_json(directory / "run_metadata.json", meta)
