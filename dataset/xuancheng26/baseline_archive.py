"""Drop large artifacts for one grouped-baseline run after its metrics are stored.

The campaign calls this only for a run id it launched. Historical results and
MSTT runs are not archived here. A valid ``archive_complete.json`` plus the
kept metric files is what a later scan accepts in place of weights and
predictions.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

ARCHIVE_NAME = "archive_complete.json"
ARCHIVE_FORMAT = 1
EVAL_SEEDS = (42, 43, 44, 45, 46)
CHANNEL_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
CHANNEL_MAE_KEYS = ("mae",) + tuple(f"{name}_mae" for name in CHANNEL_NAMES)
FITTED_FILENAMES = (
    "scaler.joblib",
    "kmeans.joblib",
    "random_forest.joblib",
    "regression_coefficients.npz",
)
ROOT_PREDICTION_NAMES = ("test_predictions.npz", "validation_predictions.npz")
GROUP_ENV = "TRAFFICFLOW_BASELINE_GROUP_METRICS"


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _finite_mae(payload: dict | None) -> bool:
    """Five finite per-seed MAEs whose mean and sample std match the stored aggregate."""
    if not isinstance(payload, dict):
        return False
    per_seed = payload.get("per_seed")
    if not isinstance(per_seed, dict):
        return False
    values: list[float] = []
    for seed in EVAL_SEEDS:
        row = per_seed.get(str(seed))
        if not isinstance(row, dict) or "mae" not in row:
            return False
        try:
            value = float(row["mae"])
        except (TypeError, ValueError):
            return False
        if not math.isfinite(value):
            return False
        values.append(value)
    mean = payload.get("mean")
    std = payload.get("std")
    if not isinstance(mean, dict) or not isinstance(std, dict):
        return False
    try:
        recorded_mean = float(mean["mae"])
        recorded_std = float(std["mae"])
    except (KeyError, TypeError, ValueError):
        return False
    if not math.isfinite(recorded_mean) or not math.isfinite(recorded_std):
        return False
    computed_mean = sum(values) / float(len(values))
    computed_std = math.sqrt(sum((value - computed_mean) ** 2 for value in values) / float(len(values) - 1))
    tolerance = max(1e-5, 1e-4 * max(1.0, abs(computed_mean)))
    return abs(recorded_mean - computed_mean) <= tolerance and abs(recorded_std - computed_std) <= tolerance


def _channels_present(payload: dict | None) -> bool:
    if not _finite_mae(payload):
        return False
    mean = payload.get("mean") if isinstance(payload, dict) else None
    std = payload.get("std") if isinstance(payload, dict) else None
    per_seed = payload.get("per_seed") if isinstance(payload, dict) else None
    if not isinstance(mean, dict) or not isinstance(std, dict) or not isinstance(per_seed, dict):
        return False
    for key in CHANNEL_MAE_KEYS:
        if key == "mae":
            continue
        try:
            if not math.isfinite(float(mean[key])) or not math.isfinite(float(std[key])):
                return False
        except (KeyError, TypeError, ValueError):
            return False
        for seed in EVAL_SEEDS:
            row = per_seed.get(str(seed))
            if not isinstance(row, dict):
                return False
            try:
                if not math.isfinite(float(row[key])):
                    return False
            except (KeyError, TypeError, ValueError):
                return False
    return True


def _inside(run_dir: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return False
    return True


def iter_large_files(run_dir: Path) -> list[Path]:
    """Weights, optimizer checkpoints, and prediction arrays that belong to this run."""
    root = Path(run_dir)
    found: list[Path] = []
    if not root.is_dir() or root.is_symlink():
        return found
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        kept_dirs = []
        for name in dirnames:
            child = Path(dirpath) / name
            if child.is_symlink() or not _inside(root, child):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file() or not _inside(root, path):
                continue
            relative = path.relative_to(root)
            under_predictions = bool(relative.parts) and relative.parts[0] == "predictions"
            under_model = "model" in relative.parts
            if under_predictions and path.suffix == ".npz":
                found.append(path)
            elif path.suffix in {".pt", ".pth"}:
                found.append(path)
            elif path.parent == root and (
                path.name in ROOT_PREDICTION_NAMES or path.name.endswith("_predictions.npz")
            ):
                found.append(path)
            elif under_model and path.name in FITTED_FILENAMES:
                found.append(path)
    return found


def _remove_empty_prediction_dirs(run_dir: Path) -> None:
    predictions = Path(run_dir) / "predictions"
    if not predictions.is_dir() or predictions.is_symlink() or not _inside(run_dir, predictions):
        return
    for dirpath, _dirnames, _filenames in os.walk(predictions, topdown=False, followlinks=False):
        current = Path(dirpath)
        if current.is_symlink() or not _inside(run_dir, current):
            continue
        try:
            current.rmdir()
        except OSError:
            continue


def delete_large_files(run_dir: Path) -> tuple[list[str], int]:
    """Delete this run's large files. Missing files count as already removed."""
    removed: list[str] = []
    total = 0
    for path in iter_large_files(run_dir):
        relative = path.relative_to(run_dir).as_posix()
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
    _remove_empty_prediction_dirs(run_dir)
    return removed, total


def _planned(run_dir: Path) -> list[dict]:
    rows = []
    for path in iter_large_files(run_dir):
        try:
            size = int(path.stat().st_size)
        except OSError:
            size = 0
        rows.append({"path": path.relative_to(run_dir).as_posix(), "bytes": size})
    return rows


def _prediction_arrays(path: Path):
    import numpy as np

    with np.load(path) as payload:
        files = set(payload.files)
        pred_key = "pred_raw" if "pred_raw" in files else "y_pred_raw" if "y_pred_raw" in files else ""
        true_key = "y_raw" if "y_raw" in files else "y_true_raw" if "y_true_raw" in files else ""
        if not pred_key or not true_key:
            raise ValueError(f"{path} is missing raw prediction arrays")
        prediction = np.array(payload[pred_key])
        truth = np.array(payload[true_key])
        slots = np.array(payload["target_slot"]) if "target_slot" in files else None
    return prediction, truth, slots


def _ensure_test_channels(run_dir: Path, target_type: str) -> list[str]:
    """Keep per-seed test channel MAE. Single-output MAE is already the inflow MAE."""
    if str(target_type) != "all":
        return []
    existing = _read_json(run_dir / "test_sampling_metrics.json")
    if _channels_present(existing):
        return []
    supplemental = run_dir / "test_channel_metrics.json"
    if _channels_present(_read_json(supplemental)):
        return [supplemental.name]
    from reimplementation.common.metrics.traffic_metrics import traffic_metrics

    per_seed = {}
    for seed in EVAL_SEEDS:
        path = run_dir / "predictions" / f"seed_{seed}" / "test.npz"
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing test predictions for seed {seed}")
        prediction, truth, _slots = _prediction_arrays(path)
        metrics = traffic_metrics(prediction, truth)
        per_seed[str(seed)] = {key: float(metrics[key]) for key in CHANNEL_MAE_KEYS}
    keys = list(CHANNEL_MAE_KEYS)
    mean = {}
    std = {}
    for key in keys:
        values = [per_seed[str(seed)][key] for seed in EVAL_SEEDS]
        center = sum(values) / float(len(values))
        spread = math.sqrt(sum((value - center) ** 2 for value in values) / float(len(values) - 1))
        mean[key] = center
        std[key] = spread
    payload = {
        "sampling_seeds": list(EVAL_SEEDS),
        "aggregation": "unweighted_mean_of_per_seed_metrics",
        "std_ddof": 1,
        "per_seed": per_seed,
        "mean": mean,
        "std": std,
        "source": "raw test predictions, channels in label order",
    }
    _atomic_write_json(supplemental, payload)
    if not _channels_present(_read_json(supplemental)):
        raise ValueError("test_channel_metrics.json is not readable")
    return [supplemental.name]


def _group_metrics_requested() -> bool:
    return os.environ.get(GROUP_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _write_group_metrics(run_dir: Path, node_ids: list[str] | None) -> str:
    """Pool test absolute error by road and by target slot. Not a road-by-slot table."""
    import numpy as np

    road_sums: dict[str, np.ndarray] = {}
    road_counts: dict[str, int] = {}
    slot_sums: dict[str, np.ndarray] = {}
    slot_counts: dict[str, int] = {}
    channels: tuple[str, ...] = ()
    for seed in EVAL_SEEDS:
        path = run_dir / "predictions" / f"seed_{seed}" / "test.npz"
        prediction, truth, slots = _prediction_arrays(path)
        if prediction.shape != truth.shape or prediction.ndim < 2:
            raise ValueError(f"{path.name} shape {prediction.shape} is not a channeled prediction")
        error = np.abs(prediction.astype(np.float64) - truth.astype(np.float64))
        channel_count = int(error.shape[-1])
        if channel_count == 4:
            names = CHANNEL_NAMES
        elif channel_count == 1:
            names = ("inflow",)
        else:
            names = tuple(f"channel_{index}" for index in range(channel_count))
        if channels and channels != names:
            raise ValueError("channel count differs across evaluation seeds")
        channels = names
        if slots is None:
            slots = np.zeros(error.shape[0], dtype=np.int64)
        slot_values = np.asarray(slots).reshape(-1)
        if slot_values.shape[0] != error.shape[0]:
            raise ValueError(f"{path.name} target_slot does not match the sample axis")
        if error.ndim == 2:
            per_sample = error
            node_totals = None
            node_count = 1
            samples_per_node = 1
        else:
            # Sample, optional time, node, channel. Collapse everything before the node.
            collapsed = error.reshape(error.shape[0], -1, error.shape[-2], channel_count).sum(axis=1)
            per_sample = collapsed.sum(axis=1)
            node_totals = collapsed.sum(axis=0)
            node_count = int(error.shape[-2])
            samples_per_node = int(np.prod(error.shape[:-2]))
        ids = list(node_ids) if node_ids and len(node_ids) == node_count else [str(index) for index in range(node_count)]
        if node_totals is None:
            for road_id in ids:
                road_sums.setdefault(road_id, np.zeros(channel_count, dtype=np.float64))
                road_sums[road_id] = road_sums[road_id] + per_sample.sum(axis=0)
                road_counts[road_id] = road_counts.get(road_id, 0) + int(error.shape[0])
        else:
            for index, road_id in enumerate(ids):
                road_sums.setdefault(road_id, np.zeros(channel_count, dtype=np.float64))
                road_sums[road_id] = road_sums[road_id] + node_totals[index]
                road_counts[road_id] = road_counts.get(road_id, 0) + samples_per_node
        for sample, slot in enumerate(slot_values):
            key = str(int(slot))
            slot_sums.setdefault(key, np.zeros(channel_count, dtype=np.float64))
            slot_sums[key] = slot_sums[key] + per_sample[sample]
            width = int(np.prod(error.shape[1:-1])) if error.ndim >= 3 else 1
            slot_counts[key] = slot_counts.get(key, 0) + width
    if not road_sums:
        raise ValueError("no test predictions to group")
    payload = {
        "split": "test",
        "aggregation": "sum of absolute error and count, pooled across evaluation seeds 42-46",
        "channels": list(channels),
        "roads": [
            {
                "id": road_id,
                "abs_error_sum": [float(value) for value in road_sums[road_id]],
                "count": int(road_counts[road_id]),
            }
            for road_id in road_sums
        ],
        "slots": [
            {
                "slot": int(slot),
                "abs_error_sum": [float(value) for value in slot_sums[slot]],
                "count": int(slot_counts[slot]),
            }
            for slot in sorted(slot_sums, key=lambda item: int(item))
        ],
    }
    _atomic_write_json(run_dir / "test_group_metrics.json", payload)
    if _read_json(run_dir / "test_group_metrics.json") is None:
        raise ValueError("test_group_metrics.json is not readable")
    return "test_group_metrics.json"


def _metric_files(run_dir: Path, extra: list[str]) -> list[str]:
    required = ["resolved_config.json", "validation_sampling_metrics.json", "test_sampling_metrics.json"]
    optional = ["test_channel_metrics.json", "test_group_metrics.json", "model_discarded.json"]
    names = []
    for name in required + extra + optional:
        path = run_dir / name
        if path.is_file() and not path.is_symlink() and path.stat().st_size > 0 and name not in names:
            names.append(name)
    return names


def _rf_discarded(run_dir: Path) -> bool:
    payload = _read_json(run_dir / "model_discarded.json")
    return bool(payload and payload.get("discarded"))


def archive_matches(run_dir: Path, record: dict) -> tuple[bool, str]:
    """True when the certificate and the kept metric files describe this run."""
    certificate = Path(run_dir) / ARCHIVE_NAME
    if certificate.is_symlink():
        return False, "symlink"
    payload = _read_json(certificate)
    if payload is None:
        return False, "missing"
    if int(payload.get("format_version") or 0) != ARCHIVE_FORMAT:
        return False, "format_version"
    compared = {
        "run_id": str(record.get("run_id") or ""),
        "experiment_id": str(record.get("experiment_id") or ""),
        "model": str(record.get("model") or ""),
        "dataset_id": str(record.get("dataset_id") or ""),
        "observation_key": str(record.get("observation_key") or ""),
        "physical_definition_version": str(record.get("physical_definition_version") or ""),
        "input_type": str(record.get("input_type") or ""),
        "target_type": str(record.get("target_type") or ""),
        "train_sampling_seed": int(record["train_sampling_seed"]) if record.get("train_sampling_seed") is not None else None,
        "model_seed": int(record["model_seed"]) if record.get("model_seed") is not None else None,
    }
    for key, expected in compared.items():
        actual = payload.get(key)
        if key in {"train_sampling_seed", "model_seed"}:
            try:
                actual = int(actual)
            except (TypeError, ValueError):
                return False, key
        else:
            actual = str(actual or "")
            expected = str(expected or "")
        if actual != expected:
            return False, key
    try:
        seeds = [int(seed) for seed in payload.get("evaluation_sampling_seeds") or []]
    except (TypeError, ValueError):
        return False, "evaluation_sampling_seeds"
    if seeds != list(EVAL_SEEDS):
        return False, "evaluation_sampling_seeds"
    if not payload.get("archived_at"):
        return False, "archived_at"
    for name in payload.get("metric_files") or []:
        text = str(name)
        if not text or Path(text).is_absolute() or ".." in Path(text).parts:
            return False, "metric_files"
        path = Path(run_dir) / text
        if not path.is_file() or path.is_symlink() or not _inside(run_dir, path):
            return False, f"missing {text}"
    validation = _read_json(Path(run_dir) / "validation_sampling_metrics.json")
    test = _read_json(Path(run_dir) / "test_sampling_metrics.json")
    if not _finite_mae(validation) or not _finite_mae(test):
        return False, "sampling metrics"
    if str(record.get("target_type") or "") == "all":
        channels = test if _channels_present(test) else _read_json(Path(run_dir) / "test_channel_metrics.json")
        if not _channels_present(channels):
            return False, "test channel mae"
    if str(record.get("model") or "") == "RF" and not _rf_discarded(Path(run_dir)):
        return False, "model_discarded.json"
    return True, ""


def _summary_number(payload: dict | None, key: str) -> tuple[str, str]:
    if not isinstance(payload, dict):
        return "", ""
    mean = payload.get("mean")
    std = payload.get("std")
    if not isinstance(mean, dict) or not isinstance(std, dict):
        return "", ""
    if key not in mean or key not in std:
        return "", ""
    try:
        mean_value = float(mean[key])
        std_value = float(std[key])
    except (TypeError, ValueError):
        return "", ""
    if not math.isfinite(mean_value) or not math.isfinite(std_value):
        return "", ""
    return f"{mean_value:.10g}", f"{std_value:.10g}"


def metric_summary(run_dir: Path, target_type: str) -> dict[str, str]:
    """Overall and test inflow MAE from the small JSON files. Predictions stay unread."""
    validation = _read_json(Path(run_dir) / "validation_sampling_metrics.json")
    test = _read_json(Path(run_dir) / "test_sampling_metrics.json")
    val_mean, val_std = _summary_number(validation, "mae")
    test_mean, test_std = _summary_number(test, "mae")
    if str(target_type) == "all":
        inflow_mean, inflow_std = _summary_number(test, "inflow_mae")
        if not inflow_mean:
            inflow_mean, inflow_std = _summary_number(_read_json(Path(run_dir) / "test_channel_metrics.json"), "inflow_mae")
    else:
        inflow_mean, inflow_std = test_mean, test_std
    return {
        "val_mae_mean": val_mean,
        "val_mae_std": val_std,
        "test_mae_mean": test_mean,
        "test_mae_std": test_std,
        "test_inflow_mae_mean": inflow_mean,
        "test_inflow_mae_std": inflow_std,
    }


def _write_archive(run_dir: Path, record: dict, metric_names: list[str], planned: list[dict]) -> None:
    payload = {
        "format_version": ARCHIVE_FORMAT,
        "archived_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_id": str(record.get("run_id") or ""),
        "experiment_id": str(record.get("experiment_id") or ""),
        "model": str(record.get("model") or ""),
        "dataset_id": str(record.get("dataset_id") or ""),
        "observation_key": str(record.get("observation_key") or ""),
        "physical_definition_version": str(record.get("physical_definition_version") or ""),
        "input_type": str(record.get("input_type") or ""),
        "target_type": str(record.get("target_type") or ""),
        "train_sampling_seed": int(record["train_sampling_seed"]),
        "model_seed": int(record["model_seed"]),
        "evaluation_sampling_seeds": list(EVAL_SEEDS),
        "metric_files": metric_names,
        "planned_deletions": planned,
    }
    _atomic_write_json(Path(run_dir) / ARCHIVE_NAME, payload)


def five_seed_metrics_ready(run_dir: Path) -> bool:
    root = Path(run_dir)
    return _finite_mae(_read_json(root / "validation_sampling_metrics.json")) and _finite_mae(
        _read_json(root / "test_sampling_metrics.json")
    )


def prepare_archive(run_dir: Path, record: dict, *, group_metrics: bool | None = None) -> dict[str, str]:
    """Write supplemental metrics and the certificate. Does not delete artifacts.

    ``group_metrics=False`` keeps road and slot summaries off even when
    ``TRAFFICFLOW_BASELINE_GROUP_METRICS`` is set. The historical archiver uses that.
    """
    root = Path(run_dir)
    extra = _ensure_test_channels(root, str(record.get("target_type") or ""))
    requested = _group_metrics_requested() if group_metrics is None else bool(group_metrics)
    if requested:
        node_ids = record.get("node_ids")
        extra.append(_write_group_metrics(root, list(node_ids) if isinstance(node_ids, list) else None))
    names = _metric_files(root, extra)
    for required in ("resolved_config.json", "validation_sampling_metrics.json", "test_sampling_metrics.json"):
        if required not in names:
            raise ValueError(f"missing {required}")
    planned = _planned(root)
    _write_archive(root, record, names, planned)
    ok, reason = archive_matches(root, record)
    if not ok:
        certificate = root / ARCHIVE_NAME
        if certificate.is_file() and not certificate.is_symlink():
            certificate.unlink()
        raise ValueError(f"archive_complete.json {reason}")
    return metric_summary(root, str(record.get("target_type") or ""))

