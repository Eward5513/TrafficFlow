"""Train-only daily and hourly inflow statistics for the heterogeneity embedding.

The tables are historical labels. They are not recomputed from the current
window, and validation or test days never enter the fit. Model code receives
the normalized arrays from the trainer; it does not open these files.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from data_root import xuancheng26_training_3s_root

SCHEMA_VERSION = "daily_hourly_inflow_stats_v1"
STATISTICS_DIRNAME = "inflow_statistics"
NPZ_NAME = "daily_hourly_inflow_stats_v1.npz"
MANIFEST_NAME = "daily_hourly_inflow_stats_v1_manifest.json"
FEATURE_NAMES = ("mean", "std")
INFLOW_CHANNEL = "inflow"
STEPS_PER_DAY = 288
HOURS_PER_DAY = 24
STEPS_PER_HOUR = 12
EXPECTED_NODES = 1406
EXPECTED_TRAIN_DAYS = 20
DAILY_SAMPLE_COUNT = EXPECTED_TRAIN_DAYS * STEPS_PER_DAY
HOURLY_SAMPLE_COUNT = EXPECTED_TRAIN_DAYS * STEPS_PER_HOUR
SCALE_EPSILON = 1e-8
VARIANCE_ATOL = 1e-8
FREQUENCY_DATASETS = (
    "variable_30min_p5_p15",
    "variable_1h_p5_p15",
    "variable_2h_p5_p15",
    "variable_day_p5_p15",
)


def statistics_directory(training_root: Path | None = None) -> Path:
    root = Path(training_root) if training_root is not None else xuancheng26_training_3s_root()
    return root / "shared" / STATISTICS_DIRNAME


def default_statistics_path(training_root: Path | None = None) -> Path:
    return statistics_directory(training_root) / NPZ_NAME


def default_manifest_path(training_root: Path | None = None) -> Path:
    return statistics_directory(training_root) / MANIFEST_NAME


def hour_of_slot(slot: int, *, steps_per_hour: int = STEPS_PER_HOUR, steps_per_day: int = STEPS_PER_DAY) -> int:
    """Map one 5-minute slot in ``0 .. steps_per_day-1`` to its natural hour."""
    index = int(slot)
    if index < 0 or index >= int(steps_per_day):
        raise ValueError(f"time slot {index} is outside [0, {steps_per_day})")
    if int(steps_per_day) % int(steps_per_hour) != 0:
        raise ValueError("steps_per_day must be a multiple of steps_per_hour")
    return index // int(steps_per_hour)


def compute_raw_statistics(train_inflow: np.ndarray) -> dict[str, np.ndarray]:
    """Daily and hourly mean/std of a ``[days, 288, nodes]`` inflow cube.

    Both reductions pool the 5-minute values. They are not standard deviations
    of daily or hourly sums. ``ddof`` is 0.
    """
    values = np.asarray(train_inflow, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"train inflow must be [days, slots, nodes], got {values.shape}")
    days, slots, nodes = values.shape
    if slots != STEPS_PER_DAY:
        raise ValueError(f"expected {STEPS_PER_DAY} slots, got {slots}")
    if days < 1 or nodes < 1:
        raise ValueError("train inflow needs at least one day and one road")
    if not np.isfinite(values).all():
        raise ValueError("train inflow contains NaN or Inf")
    if np.any(values < 0):
        raise ValueError("train inflow contains a negative count")
    daily_mean = values.mean(axis=(0, 1))
    daily_std = values.std(axis=(0, 1), ddof=0)
    hourly = values.reshape(days, HOURS_PER_DAY, STEPS_PER_HOUR, nodes)
    hourly_mean = hourly.mean(axis=(0, 2))
    hourly_std = hourly.std(axis=(0, 2), ddof=0)
    _assert_variance_identity(daily_mean, values.var(axis=(0, 1), ddof=0), hourly_mean, hourly.var(axis=(0, 2), ddof=0))
    reference_mean, reference_std = _reference_daily(values)
    if not np.allclose(daily_mean, reference_mean, atol=VARIANCE_ATOL, rtol=0.0):
        raise ValueError("daily mean does not match the independent accumulation")
    if not np.allclose(daily_std, reference_std, atol=VARIANCE_ATOL, rtol=0.0):
        raise ValueError("daily std does not match the independent accumulation")
    hourly_reference_mean, hourly_reference_std = _reference_hourly(values)
    if not np.allclose(hourly_mean, hourly_reference_mean, atol=VARIANCE_ATOL, rtol=0.0):
        raise ValueError("hourly mean does not match the independent accumulation")
    if not np.allclose(hourly_std, hourly_reference_std, atol=VARIANCE_ATOL, rtol=0.0):
        raise ValueError("hourly std does not match the independent accumulation")
    daily_raw = np.stack([daily_mean, daily_std], axis=-1)
    hourly_raw = np.stack([hourly_mean, hourly_std], axis=-1).transpose(1, 0, 2)
    return {
        "daily_raw": daily_raw,
        "hourly_raw": hourly_raw,
        "daily_sample_count": np.int64(days * slots),
        "hourly_sample_count": np.int64(days * STEPS_PER_HOUR),
    }


def _reference_daily(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(values.shape[-1], dtype=np.float64)
    total_sq = np.zeros(values.shape[-1], dtype=np.float64)
    count = 0
    for day in range(values.shape[0]):
        slab = values[day]
        total += slab.sum(axis=0)
        total_sq += np.square(slab).sum(axis=0)
        count += int(slab.shape[0])
    mean = total / count
    variance = total_sq / count - np.square(mean)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def _reference_hourly(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hours = HOURS_PER_DAY
    nodes = values.shape[-1]
    total = np.zeros((hours, nodes), dtype=np.float64)
    total_sq = np.zeros((hours, nodes), dtype=np.float64)
    count = np.zeros(hours, dtype=np.int64)
    for day in range(values.shape[0]):
        cube = values[day].reshape(hours, STEPS_PER_HOUR, nodes)
        total += cube.sum(axis=1)
        total_sq += np.square(cube).sum(axis=1)
        count += STEPS_PER_HOUR
    mean = total / count[:, None]
    variance = total_sq / count[:, None] - np.square(mean)
    return mean, np.sqrt(np.maximum(variance, 0.0))


def _assert_variance_identity(
    daily_mean: np.ndarray,
    daily_var: np.ndarray,
    hourly_mean: np.ndarray,
    hourly_var: np.ndarray,
) -> None:
    """Equal-sized hours make the law of total variance exact."""
    pooled_mean = hourly_mean.mean(axis=0)
    pooled_var = (hourly_var + np.square(hourly_mean - daily_mean.reshape(1, -1))).mean(axis=0)
    if not np.allclose(daily_mean, pooled_mean, atol=VARIANCE_ATOL, rtol=0.0):
        gap = float(np.max(np.abs(daily_mean - pooled_mean)))
        raise ValueError(f"daily mean is not the mean of the hourly means (max abs {gap})")
    if not np.allclose(daily_var, pooled_var, atol=VARIANCE_ATOL, rtol=0.0):
        gap = float(np.max(np.abs(daily_var - pooled_var)))
        raise ValueError(f"daily variance is not the pooled hourly variance (max abs {gap})")


def normalize_feature_table(values: np.ndarray, *, eps: float = SCALE_EPSILON) -> dict[str, Any]:
    """Z-score the last axis across every preceding element. No per-road rescale."""
    table = np.asarray(values, dtype=np.float64)
    if table.shape[-1] != 2:
        raise ValueError(f"expected two features on the last axis, got {table.shape}")
    flat = table.reshape(-1, 2)
    center = flat.mean(axis=0)
    raw_scale = flat.std(axis=0, ddof=0)
    fallback = raw_scale < float(eps)
    scale = np.where(fallback, 1.0, raw_scale)
    normalized = (table - center.reshape((1,) * (table.ndim - 1) + (2,))) / scale.reshape((1,) * (table.ndim - 1) + (2,))
    return {
        "normalized": normalized,
        "center": center,
        "scale": scale,
        "raw_scale": raw_scale,
        "scale_fallback": fallback,
        "population": int(flat.shape[0]),
    }


def normalize_statistics(daily_raw: np.ndarray, hourly_raw: np.ndarray) -> dict[str, Any]:
    daily = normalize_feature_table(daily_raw)
    hourly = normalize_feature_table(hourly_raw)
    return {
        "daily_normalized": daily["normalized"].astype(np.float32),
        "hourly_normalized": hourly["normalized"].astype(np.float32),
        "daily_feature_center": daily["center"].astype(np.float32),
        "daily_feature_scale": daily["scale"].astype(np.float32),
        "hourly_feature_center": hourly["center"].astype(np.float32),
        "hourly_feature_scale": hourly["scale"].astype(np.float32),
        "daily_raw_scale": daily["raw_scale"],
        "hourly_raw_scale": hourly["raw_scale"],
        "daily_scale_fallback": [bool(item) for item in daily["scale_fallback"].tolist()],
        "hourly_scale_fallback": [bool(item) for item in hourly["scale_fallback"].tolist()],
        "daily_population": daily["population"],
        "hourly_population": hourly["population"],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_edge_ids(path: Path) -> list[str]:
    import csv

    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "edge_id" not in rows[0]:
        raise ValueError(f"{path} has no edge_id column")
    return [str(row["edge_id"]) for row in rows]


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_train_inflow(
    training_root: Path | None = None,
    *,
    expected_nodes: int = EXPECTED_NODES,
    expected_train_days: int = EXPECTED_TRAIN_DAYS,
    datasets: tuple[str, ...] = FREQUENCY_DATASETS,
) -> dict[str, Any]:
    """Load the shared train sequence and reject every non-train day."""
    root = Path(training_root) if training_root is not None else xuancheng26_training_3s_root()
    shared = root / "shared"
    manifest_path = shared / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_days = [str(day) for day in manifest["train"]]
    validation_days = {str(day) for day in manifest["validation"]}
    test_days = {str(day) for day in manifest["test"]}
    if len(train_days) != int(expected_train_days):
        raise ValueError(f"expected {expected_train_days} train days, got {len(train_days)}")
    if set(train_days) & validation_days or set(train_days) & test_days:
        raise ValueError("train dates overlap validation or test")
    sequence_root = shared / "sequence_targets_12step"
    with np.load(root / "graph" / "r_graph.npz", allow_pickle=False) as graph_payload:
        graph_ids = [str(item) for item in graph_payload["edge_ids"].tolist()]
    mapping_ids = _read_edge_ids(shared / "node_mapping.csv")
    if graph_ids != mapping_ids:
        raise ValueError("shared node_mapping.csv does not match r_graph.npz edge_ids")
    if len(graph_ids) != int(expected_nodes):
        raise ValueError(f"expected {expected_nodes} roads, got {len(graph_ids)}")
    cubes = []
    file_hashes = []
    inflow_index = None
    for day in train_days:
        path = sequence_root / "train" / f"{day}.npz"
        if not path.is_file():
            raise ValueError(f"missing train sequence {path}")
        file_hashes.append({"date": day, "sha256": _sha256_file(path)})
        with np.load(path, allow_pickle=True) as payload:
            channels = [str(item) for item in payload["channels"].tolist()]
            if channels != ["inflow", "outflow", "accumulation_start", "accumulation_end"]:
                raise ValueError(f"{day} channels {channels}")
            index = channels.index(INFLOW_CHANNEL)
            if inflow_index is None:
                inflow_index = index
            elif index != inflow_index:
                raise ValueError(f"{day} inflow channel moved")
            time_bin = np.asarray(payload["time_bin"])
            if not np.array_equal(time_bin, np.arange(STEPS_PER_DAY)):
                raise ValueError(f"{day} time_bin is not 0..287 in order")
            edge_ids = [str(item) for item in payload["edge_ids"].tolist()]
            if edge_ids != graph_ids:
                raise ValueError(f"{day} edge_ids differ from r_graph.npz")
            if str(payload["split"]) != "train" or str(payload["date"]) != day:
                raise ValueError(f"{day} sequence split/date metadata is {payload['split']} {payload['date']}")
            cube = np.asarray(payload["full_raw"], dtype=np.float64)
        if cube.shape != (STEPS_PER_DAY, int(expected_nodes), 4):
            raise ValueError(f"{day} full_raw shape {cube.shape}")
        inflow = cube[:, :, inflow_index]
        if not np.isfinite(inflow).all() or np.any(inflow < 0):
            raise ValueError(f"{day} inflow is not a finite non-negative count")
        cubes.append(inflow)
    forbidden = []
    for split, days in (("validation", validation_days), ("test", test_days)):
        for day in days:
            path = sequence_root / split / f"{day}.npz"
            if path.is_file():
                forbidden.append(str(path))
    # Presence of those files is expected on disk. This loader must not open them.
    train = np.stack(cubes, axis=0)
    dataset_maps = {}
    for dataset_id in datasets:
        mapping = root / "datasets" / dataset_id / "shared" / "node_mapping.csv"
        ids = _read_edge_ids(mapping)
        if ids != graph_ids:
            raise ValueError(f"{dataset_id} node_mapping.csv differs from the shared road order")
        dataset_maps[dataset_id] = _sha256_file(mapping)
    return {
        "train_inflow": train,
        "road_ids": graph_ids,
        "train_days": train_days,
        "validation_days": sorted(validation_days),
        "test_days": sorted(test_days),
        "inflow_channel_index": int(inflow_index),
        "file_hashes": file_hashes,
        "split_manifest_sha256": _sha256_file(manifest_path),
        "road_mapping_sha256": _sha256_text("\n".join(graph_ids) + "\n"),
        "sequence_manifest_sha256": _sha256_file(sequence_root / "sequence_manifest.json"),
        "dataset_node_mapping_sha256": dataset_maps,
        "forbidden_sequence_files_present": len(forbidden),
        "physical_definition_version": json.loads((shared / "physical_definition.json").read_text(encoding="utf-8")).get(
            "physical_definition_version", "independent_fcd_v1"
        ),
    }


def build_statistics_arrays(train_inflow: np.ndarray) -> dict[str, Any]:
    raw = compute_raw_statistics(train_inflow)
    normalized = normalize_statistics(raw["daily_raw"], raw["hourly_raw"])
    raw["daily_raw"] = raw["daily_raw"].astype(np.float32)
    raw["hourly_raw"] = raw["hourly_raw"].astype(np.float32)
    return {**raw, **normalized}


def save_statistics(payload: Mapping[str, Any], manifest: Mapping[str, Any], directory: Path) -> dict[str, str]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / NPZ_NAME
    temporary = directory / f".{NPZ_NAME}.{os.getpid()}.tmp.npz"
    arrays = {
        "daily_raw": np.asarray(payload["daily_raw"], dtype=np.float32),
        "hourly_raw": np.asarray(payload["hourly_raw"], dtype=np.float32),
        "daily_normalized": np.asarray(payload["daily_normalized"], dtype=np.float32),
        "hourly_normalized": np.asarray(payload["hourly_normalized"], dtype=np.float32),
        "daily_feature_center": np.asarray(payload["daily_feature_center"], dtype=np.float32),
        "daily_feature_scale": np.asarray(payload["daily_feature_scale"], dtype=np.float32),
        "hourly_feature_center": np.asarray(payload["hourly_feature_center"], dtype=np.float32),
        "hourly_feature_scale": np.asarray(payload["hourly_feature_scale"], dtype=np.float32),
        "road_ids": np.asarray(list(payload["road_ids"]), dtype=str),
    }
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, npz_path)
    digest = _sha256_file(npz_path)
    body = dict(manifest)
    body["npz_sha256"] = digest
    body["npz_path"] = npz_path.as_posix()
    manifest_path = directory / MANIFEST_NAME
    temporary_manifest = directory / f".{MANIFEST_NAME}.{os.getpid()}.tmp"
    temporary_manifest.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    return {"npz": npz_path.as_posix(), "manifest": manifest_path.as_posix(), "sha256": digest}


def generate_statistics(training_root: Path | None = None) -> dict[str, Any]:
    """Fit the shared train-only tables and write them under ``shared/inflow_statistics``."""
    loaded = load_train_inflow(training_root)
    arrays = build_statistics_arrays(loaded["train_inflow"])
    days = int(loaded["train_inflow"].shape[0])
    if int(arrays["daily_sample_count"]) != days * STEPS_PER_DAY or int(arrays["hourly_sample_count"]) != days * STEPS_PER_HOUR:
        raise ValueError("sample counts do not match the train days that were read")
    if days == EXPECTED_TRAIN_DAYS and (
        int(arrays["daily_sample_count"]) != DAILY_SAMPLE_COUNT or int(arrays["hourly_sample_count"]) != HOURLY_SAMPLE_COUNT
    ):
        raise ValueError("sample counts are not 5760 daily and 240 hourly")
    if np.any(np.asarray(arrays["daily_raw"])[:, 1] < 0) or np.any(np.asarray(arrays["hourly_raw"])[:, :, 1] < 0):
        raise ValueError("a raw standard deviation is negative")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_data_version": "training_data_3s",
        "physical_definition_version": loaded["physical_definition_version"],
        "source_split": "train",
        "train_dates": loaded["train_days"],
        "validation_dates_excluded": loaded["validation_days"],
        "test_dates_excluded": loaded["test_days"],
        "source_file_sha256": loaded["file_hashes"],
        "split_manifest_sha256": loaded["split_manifest_sha256"],
        "sequence_manifest_sha256": loaded["sequence_manifest_sha256"],
        "road_mapping_sha256": loaded["road_mapping_sha256"],
        "dataset_node_mapping_sha256": loaded["dataset_node_mapping_sha256"],
        "statistics_channel": INFLOW_CHANNEL,
        "inflow_channel_index": loaded["inflow_channel_index"],
        "channel_order": ["inflow", "outflow", "accumulation_start", "accumulation_end"],
        "statistics_axes": {
            "daily": "mean and population std over train days and all 288 slots",
            "hourly": "mean and population std over train days and the 12 slots of each natural hour",
        },
        "ddof": 0,
        "daily_sample_count": DAILY_SAMPLE_COUNT,
        "hourly_sample_count": HOURLY_SAMPLE_COUNT,
        "tod_mapping": "slot t in 0..287 is hour t // 12; sequence time_bin is arange(288)",
        "normalization": {
            "method": "feature z-score across roads, not within a road",
            "daily_population": arrays["daily_population"],
            "hourly_population": arrays["hourly_population"],
            "daily_feature_center": [float(item) for item in arrays["daily_feature_center"].tolist()],
            "daily_feature_scale": [float(item) for item in arrays["daily_feature_scale"].tolist()],
            "hourly_feature_center": [float(item) for item in arrays["hourly_feature_center"].tolist()],
            "hourly_feature_scale": [float(item) for item in arrays["hourly_feature_scale"].tolist()],
            "daily_raw_scale": [float(item) for item in arrays["daily_raw_scale"].tolist()],
            "hourly_raw_scale": [float(item) for item in arrays["hourly_raw_scale"].tolist()],
            "daily_scale_fallback": arrays["daily_scale_fallback"],
            "hourly_scale_fallback": arrays["hourly_scale_fallback"],
            "epsilon": SCALE_EPSILON,
            "fallback": "scale 1 when the population std is below epsilon",
        },
        "compute_dtype": "float64",
        "storage_dtype": "float32",
        "generator_file": Path(__file__).resolve().as_posix(),
        "generator_file_sha256": _sha256_file(Path(__file__).resolve()),
        "generator_git_commit": _git_head(),
        "shared_by_frequencies": list(FREQUENCY_DATASETS),
        "sampling_seed": None,
        "note": "One table is shared by every frequency. It is not fit per sampling seed.",
    }
    written = save_statistics({**arrays, "road_ids": loaded["road_ids"]}, manifest, statistics_directory(training_root))
    checked = load_statistics(written["npz"], expected_sha256=written["sha256"])
    if checked["road_ids"] != loaded["road_ids"]:
        raise ValueError("saved road ids do not reload")
    return {"manifest": json.loads(Path(written["manifest"]).read_text(encoding="utf-8")), **written, "qc": manifest}


def load_statistics(path: Path | str, *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load one saved table and require the manifest, road ids, and digest."""
    npz_path = Path(path)
    manifest_path = npz_path.with_name(MANIFEST_NAME)
    if not npz_path.is_file() or not manifest_path.is_file():
        raise ValueError(f"inflow statistics file or manifest is missing: {npz_path}")
    digest = _sha256_file(npz_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"inflow statistics schema {manifest.get('schema_version')!r} != {SCHEMA_VERSION}")
    if manifest.get("npz_sha256") != digest:
        raise ValueError("inflow statistics manifest digest does not match the npz bytes")
    if expected_sha256 is not None and str(expected_sha256) != digest:
        raise ValueError("inflow statistics sha256 does not match the requested identity")
    if manifest.get("source_split") != "train":
        raise ValueError("inflow statistics were not fit on the train split")
    with np.load(npz_path, allow_pickle=False) as payload:
        arrays = {key: np.array(payload[key]) for key in payload.files}
    road_ids = [str(item) for item in arrays["road_ids"].tolist()]
    daily = arrays["daily_normalized"]
    hourly = arrays["hourly_normalized"]
    if daily.shape != (len(road_ids), 2) or hourly.shape != (len(road_ids), HOURS_PER_DAY, 2):
        raise ValueError(f"statistics shapes daily={daily.shape} hourly={hourly.shape} roads={len(road_ids)}")
    for key in (
        "daily_raw",
        "hourly_raw",
        "daily_normalized",
        "hourly_normalized",
        "daily_feature_center",
        "daily_feature_scale",
        "hourly_feature_center",
        "hourly_feature_scale",
    ):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} contains NaN or Inf")
    if np.any(arrays["daily_raw"][:, 1] < 0) or np.any(arrays["hourly_raw"][:, :, 1] < 0):
        raise ValueError("saved raw standard deviation is negative")
    return {
        "path": npz_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "sha256": digest,
        "manifest": manifest,
        "road_ids": road_ids,
        "daily_normalized": daily.astype(np.float32, copy=False),
        "hourly_normalized": hourly.astype(np.float32, copy=False),
        "daily_raw": arrays["daily_raw"].astype(np.float32, copy=False),
        "hourly_raw": arrays["hourly_raw"].astype(np.float32, copy=False),
    }


def verify_configured_statistics(config: Mapping[str, Any]) -> None:
    """Config-time identity check. An enabled module must name a matching file."""
    enabled = bool(config.get("use_inflow_statistics_embedding", False))
    path = str(config.get("inflow_statistics_path") or "")
    digest = str(config.get("inflow_statistics_sha256") or "")
    if not enabled:
        return
    if not path or not digest:
        raise ValueError("inflow statistics embedding requires inflow_statistics_path and inflow_statistics_sha256")
    load_statistics(path, expected_sha256=digest)


def main() -> None:
    written = generate_statistics()
    print(json.dumps({"path": written["npz"], "sha256": written["sha256"], "manifest": written["manifest"]}, indent=2))


if __name__ == "__main__":
    main()
