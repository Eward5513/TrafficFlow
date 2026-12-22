"""Archive finished Xuancheng baseline runs and delete their heavy artifacts.

``plan`` only reads. ``apply`` keeps final metrics and identity files, then
deletes predictions, weights, training curves, and road or slot detail.
MSTT runs, training data, and scheduler queues are left untouched.

A modern five-seed run receives ``archive_complete.json`` and stays reusable
to ``grouped_baselines.classify_run``. An older single-seed or legacy run
receives ``historical_archive.json`` only. That file does not relax the
current campaign's reuse rules, and this command does not invent five-seed
metrics or a training-sample seed from a ``seed_42`` directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import xuancheng26_training_results_3s_root  # noqa: E402
from dataset.xuancheng26.baseline_archive import (  # noqa: E402
    ARCHIVE_NAME,
    CHANNEL_NAMES,
    _atomic_write_json,
    _read_json,
    archive_matches,
    delete_large_files,
    five_seed_metrics_ready,
    prepare_archive,
)
from dataset.xuancheng26.grouped_baselines import classify_run  # noqa: E402

BASELINE_MODELS = {
    "RF",
    "stgcn",
    "dcrnn",
    "graph_wavenet",
    "stsgcn",
    "stfgnn",
    "stid",
    "staeformer",
    "s2s_gcn_lstm",
    "tlast",
    "asttn",
    "stjgcn",
    "pdformer",
}
FIXED_RATES = ("p05", "p10", "p20", "p30", "p40", "p50", "p70")
HISTORICAL_NAME = "historical_archive.json"
HISTORICAL_FORMAT = 1
MARKERS = {"resolved_config.json", "run_manifest.json", "test_sampling_metrics.json", "test_metrics.json"}
KEEP_ROOT = {
    "resolved_config.json",
    "run_manifest.json",
    "run_metadata.json",
    "run_validation.json",
    "config.json",
    "status.json",
    "model_discarded.json",
    "validation_sampling_metrics.json",
    "test_sampling_metrics.json",
    "validation_metrics.json",
    "test_metrics.json",
    "test_channel_metrics.json",
    "final_scalars.json",
    "archive_complete.json",
    "historical_archive.json",
    "overall_summary.json",
    "experiment_manifest.json",
    "active_edge_mask.npy",
}
SCALAR_KEYS = (
    "mae",
    "rmse",
    "mape_nonzero",
    "wape",
    "inflow_mae",
    "outflow_mae",
    "accumulation_start_mae",
    "accumulation_end_mae",
)
SCALAR_FIELDS = (
    "best_epoch",
    "best_metric",
    "epochs_executed",
    "total_epochs_executed",
    "selection_metric",
    "total_experiment_wall_time_sec",
    "train_wall_time_sec",
    "average_epoch_time_sec",
    "early_stopped",
    "status",
)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _text(value: object, default: str = "unknown") -> str:
    if value is None or value == "":
        return default
    return str(value)


def live_commands() -> list[str]:
    lines = []
    proc = Path("/proc")
    if not proc.is_dir():
        return lines
    ignored = {str(os.getpid()), str(os.getppid())}
    for entry in proc.iterdir():
        if not entry.name.isdigit() or entry.name in ignored:
            continue
        try:
            raw = (entry / "cmdline").read_bytes().replace(b"\x00", b" ")
        except OSError:
            continue
        text = raw.decode("utf-8", "replace").strip()
        if not text or "archive_historical_baselines.py" in text:
            continue
        lines.append(text)
    return lines


def discover_runs(results_root: Path, *, model: str | None = None, dataset: str | None = None) -> tuple[list[Path], int]:
    """Return baseline run leaves under datasets/, and how many MSTT directories were skipped."""
    datasets = Path(results_root) / "datasets"
    runs: list[Path] = []
    skipped_mstt = 0
    if not datasets.is_dir():
        return runs, skipped_mstt
    for dirpath, dirnames, filenames in os.walk(datasets, followlinks=False):
        current = Path(dirpath)
        kept = []
        for name in dirnames:
            child = current / name
            if name == "MSTT":
                skipped_mstt += 1
                continue
            if child.is_symlink():
                continue
            if name in {"predictions", "logs"}:
                continue
            kept.append(name)
        dirnames[:] = kept
        if dataset and dataset not in current.parts:
            continue
        if model and model not in current.parts:
            continue
        names = set(filenames)
        metrics = current / "metrics" / "test_metrics.json"
        if names & MARKERS or metrics.is_file():
            runs.append(current)
            dirnames[:] = []
    unique = []
    seen = set()
    for run in runs:
        key = str(run.resolve()) if not run.is_symlink() else str(run)
        if key in seen:
            continue
        seen.add(key)
        unique.append(run)
    return unique, skipped_mstt


def path_identity(run: Path, results_root: Path) -> dict:
    relative = run.resolve().relative_to(Path(results_root).resolve())
    parts = relative.parts
    info = {
        "relative_path": relative.as_posix(),
        "dataset_id": "unknown",
        "physical_definition_version": "unknown",
        "model": "unknown",
        "input_type": "unknown",
        "target_type": "unknown",
        "observation_key": "unknown",
        "experiment_id": "unknown",
        "run_id": run.name,
        "model_seed": "unknown",
        "train_sampling_seed": "unknown",
        "evaluation_sampling_seeds": "unknown",
    }
    from data_root import parse_canonical_run
    if parse_canonical_run(run) and parts[0] == "datasets":
        info["dataset_id"] = parts[1]
        physical = parts[2]
        info["physical_definition_version"] = physical[len("physical_") :] if physical.startswith("physical_") else physical
        info["model"] = parts[3]
        task = parts[4]
        if task.startswith("in_") and "__out_" in task:
            info["input_type"], info["target_type"] = task[len("in_") :].split("__out_", 1)
        info["observation_key"] = parts[5]
        info["experiment_id"] = parts[6]
        seed_dir = parts[-2]
        if seed_dir.startswith("seed_") and seed_dir[len("seed_") :].isdigit():
            info["model_seed"] = seed_dir[len("seed_") :]
        info["run_id"] = parts[-1]
    resolved = _read_json(run / "resolved_config.json") or {}
    manifest = _read_json(run / "run_manifest.json") or {}
    for key in ("dataset_id", "physical_definition_version", "model", "input_type", "target_type", "experiment_id", "run_id"):
        for source in (resolved, manifest):
            value = source.get(key)
            if value not in (None, ""):
                info[key] = str(value)
                break
    observation = resolved.get("rates")
    if isinstance(observation, list) and len(observation) == 1:
        info["observation_key"] = str(observation[0])
    elif manifest.get("observation_key") not in (None, ""):
        info["observation_key"] = str(manifest["observation_key"])
    if resolved.get("train_sampling_seed") not in (None, ""):
        info["train_sampling_seed"] = str(resolved["train_sampling_seed"])
    elif manifest.get("train_sampling_seed") not in (None, ""):
        info["train_sampling_seed"] = str(manifest["train_sampling_seed"])
    if resolved.get("model_seed") not in (None, ""):
        info["model_seed"] = str(resolved["model_seed"])
    elif resolved.get("seed") not in (None, "") and info["model"] != "unknown":
        info["model_seed"] = str(resolved["seed"])
    elif isinstance(manifest.get("model_seed"), str) and manifest["model_seed"].startswith("seed_"):
        info["model_seed"] = manifest["model_seed"][len("seed_") :]
    seeds = resolved.get("evaluation_sampling_seeds")
    if isinstance(seeds, list) and seeds:
        info["evaluation_sampling_seeds"] = ",".join(str(seed) for seed in seeds)
    else:
        sampling = _read_json(run / "test_sampling_metrics.json") or {}
        recorded = sampling.get("sampling_seeds")
        if isinstance(recorded, list) and recorded:
            info["evaluation_sampling_seeds"] = ",".join(str(seed) for seed in recorded)
        elif manifest.get("evaluation_sampling_seeds") not in (None, ""):
            info["evaluation_sampling_seeds"] = str(manifest["evaluation_sampling_seeds"])
    return info


def band_of(info: dict) -> str:
    dataset = str(info.get("dataset_id") or "")
    observation = str(info.get("observation_key") or "")
    if dataset == "fixed_uniform":
        return "standard_fixed"
    if dataset == "legacy_unknown" or observation in FIXED_RATES:
        return "historical_fixed"
    if dataset.startswith("variable_"):
        return "variable"
    return "other"


def period_of(info: dict) -> str:
    dataset = str(info.get("dataset_id") or "")
    observation = str(info.get("observation_key") or "")
    prefix = "variable_"
    suffix = f"_{observation}" if observation and observation != "unknown" else ""
    if dataset.startswith(prefix) and suffix and dataset.endswith(suffix):
        return dataset[len(prefix) : -len(suffix)]
    return ""


def explicit_failure(run: Path) -> str | None:
    for name in ("status.json", "run_metadata.json", "run_manifest.json"):
        payload = _read_json(run / name)
        if not payload:
            continue
        status = str(payload.get("status") or "").lower()
        if status in {"failed", "fail", "interrupted", "error"}:
            return f"{name} status={payload.get('status')}"
    return None


def _metric_source(run: Path) -> tuple[dict | None, dict | None]:
    sampling = _read_json(run / "test_sampling_metrics.json")
    flat = _read_json(run / "test_metrics.json") or _read_json(run / "metrics" / "test_metrics.json")
    return sampling, flat


def _numbers_from(payload: dict | None) -> tuple[dict[str, float], dict[str, float]]:
    if not isinstance(payload, dict):
        return {}, {}
    body = payload.get("mean") if isinstance(payload.get("mean"), dict) else payload
    std_body = payload.get("std") if isinstance(payload.get("std"), dict) else {}
    values, spread = {}, {}
    if not isinstance(body, dict):
        return values, spread
    for key in SCALAR_KEYS:
        number = _finite(body.get(key))
        if number is not None:
            values[key] = number
        deviation = _finite(std_body.get(key)) if isinstance(std_body, dict) else None
        if deviation is not None:
            spread[key] = deviation
    return values, spread


def _prediction_files(run: Path, split: str) -> list[tuple[str, Path]]:
    found = []
    root_file = run / f"{split}_predictions.npz"
    if root_file.is_file() and not root_file.is_symlink():
        found.append(("pooled", root_file))
    predictions = run / "predictions"
    if not predictions.is_dir() or predictions.is_symlink():
        return found
    for seed_dir in sorted(predictions.iterdir()):
        if not seed_dir.is_dir() or seed_dir.is_symlink() or not seed_dir.name.startswith("seed_"):
            continue
        direct = seed_dir / f"{split}.npz"
        if direct.is_file() and not direct.is_symlink():
            found.append((seed_dir.name[len("seed_") :], direct))
        day_dir = seed_dir / split
        if day_dir.is_dir() and not day_dir.is_symlink():
            for day in sorted(day_dir.glob("*.npz")):
                if day.is_file() and not day.is_symlink():
                    found.append((seed_dir.name[len("seed_") :], day))
    return found


def _score_arrays(prediction, truth) -> dict[str, tuple[float, int]]:
    import numpy as np

    pred = np.asarray(prediction, dtype=np.float64)
    true = np.asarray(truth, dtype=np.float64)
    if pred.shape != true.shape or pred.size == 0:
        raise ValueError(f"prediction shape {pred.shape} != target shape {true.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(true).all():
        raise ValueError("prediction or target is not finite")
    err = np.abs(pred - true)
    scores = {"mae": (float(err.sum()), int(err.size))}
    if err.ndim >= 2 and int(err.shape[-1]) == 4:
        for index, name in enumerate(CHANNEL_NAMES):
            channel = err[..., index]
            scores[f"{name}_mae"] = (float(channel.sum()), int(channel.size))
    return scores


def _load_prediction_pair(path: Path):
    import numpy as np

    try:
        with np.load(path) as payload:
            files = set(payload.files)
            pred_key = next((key for key in ("pred_raw", "y_pred_raw", "prediction") if key in files), "")
            true_key = next((key for key in ("y_raw", "y_true_raw", "ground_truth") if key in files), "")
            if not pred_key or not true_key:
                raise ValueError(f"{path} has no raw prediction pair")
            return np.array(payload[pred_key]), np.array(payload[true_key])
    except (EOFError, OSError, ValueError) as exc:
        raise ValueError(f"{path} is unreadable: {exc}") from exc


def _pool_scores(paths: list[Path]) -> dict[str, float]:
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for path in paths:
        prediction, truth = _load_prediction_pair(path)
        for key, (total, count) in _score_arrays(prediction, truth).items():
            totals[key] = totals.get(key, 0.0) + total
            counts[key] = counts.get(key, 0) + count
    if not counts.get("mae"):
        raise ValueError("no prediction elements")
    return {key: totals[key] / counts[key] for key in totals}


def recover_test_metrics(run: Path, info: dict) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Return mean, std, and names that could not be recovered. Do not invent values."""
    sampling, flat = _metric_source(run)
    values, spread = _numbers_from(sampling)
    flat_values, _flat_std = _numbers_from(flat)
    for key, value in flat_values.items():
        values.setdefault(key, value)
    missing = []
    target = str(info.get("target_type") or "unknown")
    if "mae" not in values:
        missing.append("test_mae")
    if target == "all":
        for name in CHANNEL_NAMES:
            if f"{name}_mae" not in values:
                missing.append(f"test_{name}_mae")
    elif target in CHANNEL_NAMES and "mae" not in values:
        missing.append(f"test_{target}_mae")
    if not missing:
        return values, spread, []
    grouped: dict[str, list[Path]] = {}
    for seed, path in _prediction_files(run, "test"):
        grouped.setdefault(seed, []).append(path)
    if not grouped:
        return values, spread, missing
    per_seed = {}
    for seed, paths in grouped.items():
        per_seed[seed] = _pool_scores(paths)
    if set(per_seed) >= {str(seed) for seed in (42, 43, 44, 45, 46)} and sampling is not None:
        seeds = [str(seed) for seed in (42, 43, 44, 45, 46)]
        for key in sorted({key for row in per_seed.values() for key in row}):
            series = [per_seed[seed][key] for seed in seeds if key in per_seed[seed]]
            if len(series) != 5:
                continue
            center = sum(series) / 5.0
            deviation = math.sqrt(sum((item - center) ** 2 for item in series) / 4.0)
            values.setdefault(key, center)
            spread.setdefault(key, deviation)
    else:
        only = next(iter(per_seed.values()))
        if len(per_seed) == 1:
            for key, value in only.items():
                values.setdefault(key, value)
        else:
            # Different evaluation seeds exist, but they are not the five-seed protocol.
            # Pool by the same sum-and-count rule inside each seed, then average seeds equally.
            for key in sorted({key for row in per_seed.values() for key in row}):
                series = [row[key] for row in per_seed.values() if key in row]
                if series:
                    values.setdefault(key, sum(series) / len(series))
    still = []
    if "mae" not in values:
        still.append("test_mae")
    if target == "all":
        for name in CHANNEL_NAMES:
            if f"{name}_mae" not in values:
                still.append(f"test_{name}_mae")
    return values, spread, still


def final_scalars(run: Path) -> dict:
    payload = {}
    meta = _read_json(run / "run_metadata.json") or {}
    for key in SCALAR_FIELDS:
        if key in meta and meta[key] is not None:
            payload[key] = meta[key]
    if "best_epoch" in payload and "best_metric" in payload:
        payload["source"] = "run_metadata.json"
        return payload
    history = _read_json(run / "training_history.json")
    if isinstance(history, list):
        chosen = None
        for row in history:
            if not isinstance(row, dict):
                continue
            metric = row.get("selection_value", row.get("val_mae", row.get("mean_validation_mae")))
            number = _finite(metric)
            epoch = row.get("epoch", row.get("best_epoch"))
            if number is None:
                continue
            if chosen is None or number < chosen[0]:
                chosen = (number, epoch)
        if chosen is not None:
            payload.setdefault("best_metric", chosen[0])
            if chosen[1] is not None:
                payload.setdefault("best_epoch", chosen[1])
            payload.setdefault("epochs_executed", len(history))
            payload["source"] = "training_history.json"
    return payload


def modern_eligible(run: Path) -> tuple[bool, dict]:
    record = classify_run(run)
    if record.get("status") == "reusable":
        return True, record
    if record.get("status") != "incomplete":
        return False, record
    if not five_seed_metrics_ready(run):
        return False, record
    if record.get("train_sampling_seed") is None:
        return False, record
    return True, record


def _kept(run: Path, path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        relative = path.resolve().relative_to(run.resolve())
    except (OSError, ValueError):
        return True
    text = relative.as_posix()
    if text in {"metrics/test_metrics.json", "metrics/validation_metrics.json", "model/model_config.json"}:
        return True
    if len(relative.parts) >= 3 and relative.parts[0] == "model" and relative.name == "model_config.json":
        return True
    return len(relative.parts) == 1 and relative.name in KEEP_ROOT


def deletable_files(run: Path) -> list[Path]:
    found = []
    if not run.is_dir() or run.is_symlink():
        return found
    for dirpath, dirnames, filenames in os.walk(run, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = [name for name in dirnames if not (current / name).is_symlink()]
        for name in filenames:
            path = current / name
            if path.is_symlink() or not path.is_file():
                continue
            if _kept(run, path):
                continue
            try:
                path.resolve().relative_to(run.resolve())
            except (OSError, ValueError):
                continue
            found.append(path)
    return found


def _directory_bytes(run: Path) -> int:
    return sum(path.stat().st_size for path in deletable_files(run) if path.is_file())


def _write_or_make_room(run: Path, path: Path, payload: dict) -> int:
    """Write JSON. If the disk is full, drop one weight file and retry.

    Predictions stay until the certificate is in place. Final metrics are already
    on disk and were read before this write.
    """
    try:
        _atomic_write_json(path, payload)
        return 0
    except OSError as exc:
        if getattr(exc, "errno", None) != 28:
            raise
    candidates = [
        item
        for item in deletable_files(run)
        if item.suffix in {".pt", ".pth", ".joblib"} and item.is_file()
    ]
    candidates.sort(key=lambda item: item.stat().st_size, reverse=True)
    if not candidates:
        raise OSError(28, "No space left and this run has no weight file to remove")
    largest = candidates[0]
    freed = int(largest.stat().st_size)
    largest.unlink()
    _atomic_write_json(path, payload)
    return freed


def _refresh_modern_certificate(run: Path, record: dict) -> int:
    payload = _read_json(run / ARCHIVE_NAME)
    if payload is None:
        prepare_archive(run, record, group_metrics=False)
        payload = _read_json(run / ARCHIVE_NAME)
    if not isinstance(payload, dict):
        raise ValueError("archive_complete.json is missing")
    names = []
    for name in list(payload.get("metric_files") or []) + ["final_scalars.json"]:
        text = str(name)
        path = run / text
        if Path(text).is_absolute() or ".." in Path(text).parts:
            continue
        if text in KEEP_ROOT and path.is_file() and not path.is_symlink() and text not in names:
            names.append(text)
    for required in ("resolved_config.json", "validation_sampling_metrics.json", "test_sampling_metrics.json"):
        if required not in names:
            raise ValueError(f"modern archive is missing {required}")
    payload["metric_files"] = names
    payload["planned_deletions"] = [
        {"path": path.relative_to(run).as_posix(), "bytes": int(path.stat().st_size)}
        for path in deletable_files(run)
    ]
    freed = _write_or_make_room(run, run / ARCHIVE_NAME, payload)
    ok, reason = archive_matches(run, record)
    if not ok:
        raise ValueError(f"archive_complete.json {reason}")
    return freed


def _historical_payload(run: Path, info: dict, values: dict, spread: dict, missing: list[str], scalars: dict) -> dict:
    return {
        "format_version": HISTORICAL_FORMAT,
        "protocol": "historical",
        "archived_at": _now(),
        "reusable_for_current_campaign": False,
        "run_id": info["run_id"],
        "experiment_id": info["experiment_id"],
        "model": info["model"],
        "dataset_id": info["dataset_id"],
        "physical_definition_version": info["physical_definition_version"],
        "observation_key": info["observation_key"],
        "input_type": info["input_type"],
        "target_type": info["target_type"],
        "train_sampling_seed": info["train_sampling_seed"],
        "model_seed": info["model_seed"],
        "evaluation_sampling_seeds": info["evaluation_sampling_seeds"],
        "test_metrics": values,
        "test_std": spread,
        "missing": missing,
        "final_scalars": scalars,
        "metric_files": [
            name
            for name in (
                "resolved_config.json",
                "run_manifest.json",
                "run_metadata.json",
                "test_metrics.json",
                "metrics/test_metrics.json",
                "validation_metrics.json",
                "metrics/validation_metrics.json",
                "final_scalars.json",
                "model_discarded.json",
            )
            if (run / name).is_file()
        ],
    }


def _ensure_rf_discard(run: Path, info: dict) -> None:
    if info.get("model") != "RF":
        return
    from reimplementation.RF.pipeline import _any_fitted, _discard_fitted_models, _read_discard_record

    target = str(info.get("target_type") or "")
    multi = target == "all"
    heads = list(CHANNEL_NAMES) if multi else [target]
    if _read_discard_record(run) is not None:
        return
    if target not in {"all", *CHANNEL_NAMES}:
        return
    if _any_fitted(run, multi):
        _discard_fitted_models(
            run,
            multi,
            heads,
            input_type=str(info.get("input_type") or ""),
            target_type=target,
        )


def _remove_unkept(run: Path) -> tuple[list[str], int]:
    removed, total = delete_large_files(run)
    seen = set(removed)
    for path in deletable_files(run):
        relative = path.relative_to(run).as_posix()
        if relative in seen:
            continue
        try:
            size = int(path.stat().st_size)
        except OSError:
            size = 0
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        removed.append(relative)
        total += size
        seen.add(relative)
    for dirpath, dirnames, filenames in os.walk(run, topdown=False, followlinks=False):
        current = Path(dirpath)
        if current == run or current.is_symlink():
            continue
        try:
            current.resolve().relative_to(run.resolve())
        except (OSError, ValueError):
            continue
        if filenames or dirnames:
            try:
                if not any(current.iterdir()):
                    current.rmdir()
            except OSError:
                continue
            continue
        try:
            current.rmdir()
        except OSError:
            continue
    return removed, total


def _running(info: dict, commands: list[str]) -> bool:
    run_id = str(info.get("run_id") or "")
    if not run_id or run_id == "unknown":
        return False
    return any(run_id in command for command in commands)


def inspect_run(run: Path, results_root: Path, commands: list[str]) -> dict:
    info = path_identity(run, results_root)
    info["band"] = band_of(info)
    info["period"] = period_of(info)
    info["run_dir"] = str(run)
    if info["model"] == "MSTT" or "MSTT" in run.parts:
        return {**info, "action": "skip", "reason": "MSTT"}
    if info["model"] not in BASELINE_MODELS and info["model"] != "unknown":
        return {**info, "action": "skip", "reason": f"model {info['model']} is outside the baseline set"}
    if info["model"] == "unknown":
        return {**info, "action": "skip", "reason": "model identity is unknown"}
    failure = explicit_failure(run)
    if failure:
        return {**info, "action": "skip", "reason": failure, "bytes": _directory_bytes(run)}
    if _running(info, commands):
        return {**info, "action": "skip", "reason": "process still contains this run id", "bytes": _directory_bytes(run)}
    sampling, flat = _metric_source(run)
    values, _spread = _numbers_from(sampling)
    flat_values, _flat_std = _numbers_from(flat)
    values = {**flat_values, **values}
    predictions = _prediction_files(run, "test")
    if "mae" not in values and not predictions:
        return {**info, "action": "skip", "reason": "no final test metric and no test prediction", "bytes": _directory_bytes(run)}
    deletable = _directory_bytes(run)
    modern, _record = modern_eligible(run)
    certificate = (run / ARCHIVE_NAME).is_file() if modern else (run / HISTORICAL_NAME).is_file()
    if certificate and deletable == 0:
        return {**info, "action": "already", "reason": "", "bytes": 0, "protocol": "five_seed" if modern else "historical"}
    return {
        **info,
        "action": "archive",
        "reason": "",
        "bytes": deletable,
        "protocol": "five_seed" if modern else "historical",
    }


def apply_run(run: Path, results_root: Path, commands: list[str]) -> dict:
    info = path_identity(run, results_root)
    info["band"] = band_of(info)
    info["period"] = period_of(info)
    inspected = inspect_run(run, results_root, commands)
    if inspected["action"] != "archive":
        inspected["deleted_bytes"] = 0
        return inspected
    try:
        values, spread, missing = recover_test_metrics(run, info)
        if "mae" not in values:
            raise ValueError("final test MAE is absent and could not be read from predictions: " + ",".join(missing))
        if missing and _prediction_files(run, "test"):
            raise ValueError("channel metrics are still missing after reading predictions: " + ",".join(missing))
        scalars = final_scalars(run)
        freed = 0
        if scalars:
            freed += _write_or_make_room(run, run / "final_scalars.json", scalars)
        modern, record = modern_eligible(run)
        protocol = "five_seed" if modern else "historical"
        if modern:
            _ensure_rf_discard(run, info)
            if not (run / ARCHIVE_NAME).is_file():
                try:
                    prepare_archive(run, record, group_metrics=False)
                except OSError as exc:
                    if getattr(exc, "errno", None) != 28:
                        raise
                    freed += _write_or_make_room(run, run / "final_scalars.json", scalars or {"source": "disk-full"})
                    prepare_archive(run, record, group_metrics=False)
            freed += _refresh_modern_certificate(run, record)
        else:
            _ensure_rf_discard(run, info)
            payload = _historical_payload(run, info, values, spread, missing, scalars)
            freed += _write_or_make_room(run, run / HISTORICAL_NAME, payload)
            reread = _read_json(run / HISTORICAL_NAME)
            if not reread or reread.get("format_version") != HISTORICAL_FORMAT:
                raise ValueError("historical_archive.json did not reread")
            reread_mae = _finite(reread.get("test_metrics", {}).get("mae"))
            if reread_mae is None or abs(reread_mae - values["mae"]) > 1e-8:
                raise ValueError("historical test MAE changed while writing the certificate")
        removed, total = _remove_unkept(run)
        total += freed
        if modern:
            checked = classify_run(run)
            if checked.get("status") != "reusable" or not checked.get("archived"):
                raise ValueError(f"classify_run after archive returned {checked.get('status')}: {checked.get('reason')}")
        else:
            if (run / ARCHIVE_NAME).is_file():
                raise ValueError("historical run received archive_complete.json")
        return {
            **info,
            "action": "archived",
            "protocol": protocol,
            "deleted_bytes": total,
            "removed": len(removed),
            "test_mae": values.get("mae"),
            "missing": missing,
            "reason": "",
        }
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        return {**info, "action": "failed", "reason": f"{type(exc).__name__}: {exc}", "deleted_bytes": 0, "bytes": _directory_bytes(run)}


def _csv_row(run: Path, results_root: Path) -> dict | None:
    info = path_identity(run, results_root)
    modern = (run / ARCHIVE_NAME).is_file() and not (run / ARCHIVE_NAME).is_symlink()
    historical = (run / HISTORICAL_NAME).is_file() and not (run / HISTORICAL_NAME).is_symlink()
    if not modern and not historical:
        return None
    values, spread, missing = recover_test_metrics(run, info)
    target = str(info["target_type"])
    row = {
        "relative_path": info["relative_path"],
        "protocol": "five_seed" if modern else "historical",
        "reusable_for_current_campaign": "yes" if modern else "no",
        "band": band_of(info),
        "period": period_of(info),
        "model": info["model"],
        "dataset_id": info["dataset_id"],
        "physical_definition_version": info["physical_definition_version"],
        "observation_key": info["observation_key"],
        "input_type": info["input_type"],
        "target_type": target,
        "experiment_id": info["experiment_id"],
        "run_id": info["run_id"],
        "train_sampling_seed": info["train_sampling_seed"],
        "model_seed": info["model_seed"],
        "evaluation_sampling_seeds": info["evaluation_sampling_seeds"],
        "test_mae": values.get("mae", ""),
        "test_mae_std": spread.get("mae", ""),
        "test_rmse": values.get("rmse", ""),
        "test_mape_nonzero": values.get("mape_nonzero", ""),
        "test_wape": values.get("wape", ""),
        "recoverable": "yes" if "mae" in values else "no",
        "missing": ",".join(missing),
    }
    validation, _validation_std = _numbers_from(_read_json(run / "validation_sampling_metrics.json") or _read_json(run / "validation_metrics.json") or _read_json(run / "metrics" / "validation_metrics.json"))
    row["validation_mae"] = validation.get("mae", "")
    row["validation_mae_std"] = _numbers_from(_read_json(run / "validation_sampling_metrics.json"))[1].get("mae", "")
    for name in CHANNEL_NAMES:
        key = f"{name}_mae"
        if target == "all":
            row[f"test_{key}"] = values.get(key, "")
            row[f"test_{key}_std"] = spread.get(key, "")
        elif target == name:
            row[f"test_{key}"] = values.get("mae", "")
            row[f"test_{key}_std"] = spread.get("mae", "")
        else:
            row[f"test_{key}"] = ""
            row[f"test_{key}_std"] = ""
    scalars = _read_json(run / "final_scalars.json") or _read_json(run / "run_metadata.json") or {}
    row["best_epoch"] = scalars.get("best_epoch", "")
    row["best_metric"] = scalars.get("best_metric", "")
    row["epochs_executed"] = scalars.get("epochs_executed", scalars.get("total_epochs_executed", ""))
    return row


def write_reports(output: Path, results_root: Path, runs: list[Path], outcomes: list[dict], skipped_mstt: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        row = _csv_row(run, results_root)
        if row is not None:
            rows.append(row)
    fieldnames = list(rows[0]) if rows else ["relative_path"]
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, action in (("skipped.jsonl", "skip"), ("failed.jsonl", "failed")):
        with (output / name).open("w", encoding="utf-8") as handle:
            for item in outcomes:
                if item.get("action") == action:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = _summarize(outcomes, skipped_mstt, rows)
    _atomic_write_json(output / "summary.json", summary)
    return summary


def _summarize(outcomes: list[dict], skipped_mstt: int, rows: list[dict]) -> dict:
    counts: dict[str, int] = {}
    deleted = 0
    by_model: dict[str, dict[str, int]] = {}
    by_band: dict[str, dict[str, int]] = {}
    fixed_rates = {rate: 0 for rate in FIXED_RATES}
    for item in outcomes:
        action = str(item.get("action") or "")
        counts[action] = counts.get(action, 0) + 1
        deleted += int(item.get("deleted_bytes") or 0)
        model = str(item.get("model") or "unknown")
        band = str(item.get("band") or "other")
        by_model.setdefault(model, {})
        by_model[model][action] = by_model[model].get(action, 0) + 1
        by_band.setdefault(band, {})
        by_band[band][action] = by_band[band].get(action, 0) + 1
        if band == "historical_fixed" and item.get("observation_key") in fixed_rates and action in {"archived", "already"}:
            fixed_rates[str(item["observation_key"])] += 1
    return {
        "finished_at": _now(),
        "runs_seen": len(outcomes),
        "csv_rows": len(rows),
        "mstt_directories_skipped": skipped_mstt,
        "counts": counts,
        "deleted_bytes": deleted,
        "by_model": by_model,
        "by_band": by_band,
        "historical_fixed_rate_counts": fixed_rates,
    }


def plan_runs(runs: list[Path], results_root: Path) -> dict:
    commands = live_commands()
    outcomes = [inspect_run(run, results_root, commands) for run in runs]
    deleted = sum(int(item.get("bytes") or 0) for item in outcomes if item.get("action") == "archive")
    counts: dict[str, int] = {}
    by_band: dict[str, dict[str, int]] = {}
    by_model: dict[str, dict[str, int]] = {}
    for item in outcomes:
        action = str(item["action"])
        counts[action] = counts.get(action, 0) + 1
        band = str(item.get("band") or "other")
        model = str(item.get("model") or "unknown")
        by_band.setdefault(band, {})
        by_band[band][action] = by_band[band].get(action, 0) + 1
        by_model.setdefault(model, {})
        by_model[model][action] = by_model[model].get(action, 0) + 1
    return {"counts": counts, "releasable_bytes": deleted, "by_band": by_band, "by_model": by_model, "outcomes": outcomes}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Archive finished Xuancheng baseline runs and drop their heavy files.")
    parser.add_argument("command", choices=("plan", "apply"))
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--run-dir", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    results_root = args.results_root or xuancheng26_training_results_3s_root()
    output = args.output or (results_root / "operations" / "historical_baseline_archive")
    if args.run_dir:
        runs = [Path(path) for path in args.run_dir]
        skipped_mstt = 0
    else:
        runs, skipped_mstt = discover_runs(results_root, model=args.model, dataset=args.dataset)
    if args.limit is not None:
        runs = runs[: args.limit]
    if args.command == "plan":
        report = plan_runs(runs, results_root)
        printable = {key: value for key, value in report.items() if key != "outcomes"}
        printable["runs_seen"] = len(runs)
        printable["mstt_directories_skipped"] = skipped_mstt
        text = json.dumps(printable, indent=2, ensure_ascii=False)
        print(text)
        try:
            output.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(output / "plan.json", printable)
        except OSError as exc:
            fallback = Path("/tmp/historical_baseline_archive_plan.json")
            fallback.write_text(text + "\n", encoding="utf-8")
            print(f"plan.json fallback {fallback} ({exc})", file=sys.stderr)
        return 0
    commands = live_commands()
    outcomes = []
    for index, run in enumerate(runs, start=1):
        outcome = apply_run(run, results_root, commands)
        outcomes.append(outcome)
        if index % 25 == 0 or outcome.get("action") in {"failed", "archived"}:
            print(f"{index}/{len(runs)} {outcome.get('action')} {outcome.get('relative_path', run)} {outcome.get('reason', '')}", flush=True)
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError:
        output = Path("/tmp/historical_baseline_archive")
        output.mkdir(parents=True, exist_ok=True)
    summary = write_reports(output, results_root, runs, outcomes, skipped_mstt)
    print(json.dumps(summary, indent=2))
    print(f"reports {output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
