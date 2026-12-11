"""Q7. Train-set road profiles and, when they exist, validation error profiles.

Full-state train targets are read once. A date that repeats across sampling
seeds is not in those files. Official ``arranged_rest`` is the day type.
Test predictions are never opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    CHANNELS,
    EVAL_SEEDS,
    N_NODES,
    atomic_json,
    atomic_npz,
    done_matches,
    file_sha256,
    mark_done,
    read_json,
    canonical_sha,
)


SLOTS = 288
MORNING = (7 * 12, 9 * 12)
EVENING = (17 * 12, 19 * 12)


def train_cache(destination: Path, roads: dict[str, Any], *, rerun: bool = False) -> dict[str, Any]:
    fingerprint = canonical_sha({"roads": roads["road_ids_sha256"], "channels": CHANNELS, "day_type": "arranged_rest"})
    marker = destination / "done.json"
    if not rerun and done_matches(marker, fingerprint) and (destination / "roads.npz").is_file() and (destination / "adjacency.npy").is_file():
        return {"status": "complete", "cached": True, "fingerprint": fingerprint}
    from MSTT.time_calendar import load_calendar

    calendar = load_calendar()
    train_dates = [date for date, row in sorted(calendar.items()) if row.get("split") == "train"]
    root = _target_root()
    files = {path.stem: path for path in sorted(root.glob("*.npz"))} if root.is_dir() else {}
    missing = [date for date in train_dates if date not in files]
    skipped = [name for name in files if name not in set(train_dates)]
    if not train_dates or len(missing) == len(train_dates):
        payload = {"status": "missing", "reason": f"train targets missing under {root}", "missing_dates": missing}
        atomic_json(destination / "coverage.json", payload)
        return payload
    sum_state = np.zeros((N_NODES, 4), dtype=np.float64)
    sumsq = np.zeros((N_NODES, 4), dtype=np.float64)
    count = np.zeros(N_NODES, dtype=np.int64)
    curve = np.zeros((2, SLOTS, N_NODES, 4), dtype=np.float64)
    curve_days = np.zeros(2, dtype=np.int64)
    used = []
    for date in train_dates:
        path = files.get(date)
        if path is None:
            continue
        with np.load(path) as payload:
            if "edge_ids" not in payload.files or "full_raw" not in payload.files:
                raise RuntimeError(f"{path.name} has no edge_ids/full_raw")
            edge_ids = [str(item) for item in payload["edge_ids"].tolist()]
            if edge_ids != [str(item) for item in roads["road_ids"]]:
                raise RuntimeError(f"{path.name} edge order differs from the proven node order")
            values = np.asarray(payload["full_raw"], dtype=np.float64)
        if values.shape != (SLOTS, N_NODES, 4) or not np.isfinite(values).all():
            raise RuntimeError(f"{path.name} full_raw shape or values are unusable")
        day_type = int(calendar[date]["arranged_rest"])
        if day_type not in (0, 1):
            raise RuntimeError(f"{date} arranged_rest={day_type}")
        sum_state += values.sum(axis=0)
        sumsq += np.square(values).sum(axis=0)
        count += SLOTS
        curve[day_type] += values
        curve_days[day_type] += 1
        used.append(date)
    mean = sum_state / np.maximum(count[:, None], 1)
    variance = sumsq / np.maximum(count[:, None], 1) - np.square(mean)
    variance = np.maximum(variance, 0.0)
    std = np.sqrt(variance)
    destination.mkdir(parents=True, exist_ok=True)
    attributes = _static_attributes(roads)
    atomic_npz(
        destination / "roads.npz",
        mean=mean, std=std, count=count, curve=curve, curve_days=curve_days,
        length=attributes["length"], static_speed=attributes["static_speed"],
        in_degree=attributes["in_degree"], out_degree=attributes["out_degree"],
    )
    store_adjacency(destination, roads)
    coverage = {
        "status": "complete",
        "fingerprint": fingerprint,
        "target_root": root.as_posix(),
        "train_dates": used,
        "missing_dates": missing,
        "skipped_non_train_files": skipped,
        "work_days": int(curve_days[0]),
        "rest_days": int(curve_days[1]),
        "day_type": "calendar arranged_rest; 0 work, 1 rest; weekend was not used",
        "count_policy": "one full-state file per train date; sampling seeds are not repeated",
        "cv_definition": "population std/mean; null when the mean is 0",
        "observed_speed": "unavailable; sequence targets have no speed channel",
        "static_speed": "r_nodes.speed, the static attribute, not an observed speed",
        "graph_direction": roads.get("adjacency_definition"),
        "zero_norm_dates": missing,
    }
    atomic_json(destination / "coverage.json", coverage)
    mark_done(marker, fingerprint, {"dates": len(used)})
    return coverage


def class_profiles(cache: Path, labels: np.ndarray, *, preprocess: str, k: int, frequency_scope: str) -> list[dict[str, Any]]:
    with np.load(cache / "roads.npz") as payload:
        mean = np.asarray(payload["mean"])
        std = np.asarray(payload["std"])
        curve = np.asarray(payload["curve"])
        curve_days = np.asarray(payload["curve_days"])
        length = np.asarray(payload["length"])
        speed = np.asarray(payload["static_speed"])
        in_degree = np.asarray(payload["in_degree"])
        out_degree = np.asarray(payload["out_degree"])
    graph = _adjacency(cache)
    rows = []
    inflow = mean[:, 0]
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        size = int(members.size)
        row: dict[str, Any] = {
            "preprocess": preprocess,
            "k": int(k),
            "label_source": frequency_scope,
            "class_id": int(label),
            "size": size,
            "fraction": size / N_NODES,
            "small_class": int(size < max(1, round(0.01 * N_NODES))),
        }
        for channel_index, channel in enumerate(CHANNELS):
            values = mean[members, channel_index]
            row[f"{channel}_mean"] = float(values.mean()) if size else None
            row[f"{channel}_variance_across_roads"] = float(values.var()) if size else None
            row[f"{channel}_p10"] = float(np.quantile(values, 0.10)) if size else None
            row[f"{channel}_p50"] = float(np.quantile(values, 0.50)) if size else None
            row[f"{channel}_p90"] = float(np.quantile(values, 0.90)) if size else None
            row[f"{channel}_mean_within_road_std"] = float(std[members, channel_index].mean()) if size else None
            row[f"{channel}_cv"] = _cv(float(values.mean()), float(values.std())) if size else None
        work = _curve(curve, curve_days, 0, members, 0)
        rest = _curve(curve, curve_days, 1, members, 0)
        row.update(_shape("work", work))
        row.update(_shape("rest", rest))
        row["length_mean"] = float(length[members].mean()) if size else None
        row["static_speed_mean"] = float(speed[members].mean()) if size else None
        row["in_degree_mean"] = float(in_degree[members].mean()) if size else None
        row["out_degree_mean"] = float(out_degree[members].mean()) if size else None
        same, cross, outgoing = _edge_mix(graph, labels, members)
        row["outgoing_edges"] = outgoing
        row["same_class_outgoing_fraction"] = same
        row["cross_class_outgoing_fraction"] = cross
        row["shape_dispersion_work_inflow"] = _shape_dispersion(curve, curve_days, members)
        row["zero_mean_inflow_roads"] = int(np.count_nonzero(inflow[members] == 0.0))
        rows.append(row)
    return rows


def flow_quantile_labels(cache: Path, k: int) -> np.ndarray:
    """Equal-count bins of train mean inflow. Ties keep the smaller node index."""
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import renumber_by_min_index

    with np.load(cache / "roads.npz") as payload:
        inflow = np.asarray(payload["mean"][:, 0], dtype=np.float64)
    order = np.argsort(inflow, kind="mergesort")
    labels = np.empty(N_NODES, dtype=np.int64)
    labels[order] = np.minimum((np.arange(N_NODES) * int(k)) // N_NODES, int(k) - 1)
    return renumber_by_min_index(labels)


def pooled_validation(run_dir: Path, checkpoint_sha: str, frequency: str) -> dict[str, Any]:
    """One pass over the five validation seeds. Missing or foreign archives stay missing."""
    archives = []
    for seed in EVAL_SEEDS:
        path = Path(run_dir) / "predictions" / f"seed_{seed}" / "validation.npz"
        identity = path.with_suffix(".identity.json")
        if not path.is_file() or not identity.is_file():
            return {"status": "missing", "reason": f"validation archive for seed {seed} is absent", "frequency": frequency}
        meta = read_json(identity, {})
        if str(meta.get("checkpoint_sha256") or "") != checkpoint_sha or str(meta.get("split") or "") != "validation":
            return {
                "status": "missing",
                "reason": f"seed {seed} archive is not the inflow checkpoint validation split",
                "frequency": frequency,
            }
        archives.append((seed, path))
    pooled_abs = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_signed = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_under = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_over = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_count = np.zeros((N_NODES, 4), dtype=np.float64)
    per_seed = []
    for seed, path in archives:
        with np.load(path) as payload:
            pred = _squeeze_time(np.asarray(payload["pred_raw"], dtype=np.float64))
            truth = _squeeze_time(np.asarray(payload["y_raw"], dtype=np.float64))
        if pred.shape != truth.shape or pred.shape[1:] != (N_NODES, 4):
            return {"status": "missing", "reason": f"seed {seed} prediction shape {pred.shape}", "frequency": frequency}
        error = pred - truth
        pooled_abs += np.abs(error).sum(axis=0)
        pooled_signed += error.sum(axis=0)
        pooled_under += (error < 0).sum(axis=0)
        pooled_over += (error > 0).sum(axis=0)
        pooled_count += float(error.shape[0])
        per_seed.append({"seed": int(seed), "windows": int(error.shape[0]), "mae": float(np.abs(error).mean())})
    return {
        "status": "ready",
        "frequency": frequency,
        "checkpoint_sha256": checkpoint_sha,
        "denominator": "validation windows x roads; under is pred<truth, over is pred>truth",
        "per_seed": per_seed,
        "absolute": pooled_abs,
        "signed": pooled_signed,
        "under": pooled_under,
        "over": pooled_over,
        "count": pooled_count,
        "used_test": False,
    }


def validation_error_profiles(
    run_dir: Path,
    checkpoint_sha: str,
    labels: np.ndarray,
    *,
    preprocess: str,
    k: int,
    frequency: str,
) -> dict[str, Any]:
    archives = []
    for seed in EVAL_SEEDS:
        path = Path(run_dir) / "predictions" / f"seed_{seed}" / "validation.npz"
        identity = path.with_suffix(".identity.json")
        if not path.is_file() or not identity.is_file():
            return {"status": "missing", "reason": f"validation archive for seed {seed} is absent", "frequency": frequency}
        meta = read_json(identity, {})
        if str(meta.get("checkpoint_sha256") or "") != checkpoint_sha or str(meta.get("split") or "") != "validation":
            return {"status": "missing", "reason": f"seed {seed} archive is not the inflow checkpoint validation split", "frequency": frequency}
        archives.append((seed, path))
    pooled_abs = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_signed = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_under = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_over = np.zeros((N_NODES, 4), dtype=np.float64)
    pooled_count = np.zeros((N_NODES, 4), dtype=np.float64)
    per_seed_rows = []
    for seed, path in archives:
        with np.load(path) as payload:
            pred = _squeeze_time(np.asarray(payload["pred_raw"], dtype=np.float64))
            truth = _squeeze_time(np.asarray(payload["y_raw"], dtype=np.float64))
        if pred.shape != truth.shape or pred.shape[1:] != (N_NODES, 4):
            return {"status": "missing", "reason": f"seed {seed} prediction shape {pred.shape}", "frequency": frequency}
        error = pred - truth
        pooled_abs += np.abs(error).sum(axis=0)
        pooled_signed += error.sum(axis=0)
        pooled_under += (error < 0).sum(axis=0)
        pooled_over += (error > 0).sum(axis=0)
        pooled_count += error.shape[0]
        per_seed_rows.append({"seed": int(seed), "windows": int(error.shape[0]), "mae": float(np.abs(error).mean())})
    rows = _error_rows(labels, pooled_abs, pooled_signed, pooled_under, pooled_over, pooled_count, preprocess, k, frequency)
    return {
        "status": "ready",
        "frequency": frequency,
        "checkpoint_sha256": checkpoint_sha,
        "denominator": "validation windows x roads; under is pred<truth, over is pred>truth",
        "per_seed": per_seed_rows,
        "rows": rows,
        "used_test": False,
    }


def _error_rows(labels, absolute, signed, under, over, count, preprocess, k, frequency) -> list[dict[str, Any]]:
    rows = []
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        row: dict[str, Any] = {
            "preprocess": preprocess, "k": int(k), "frequency": frequency,
            "class_id": int(label), "size": int(members.size), "split": "validation",
        }
        for channel_index, channel in enumerate(CHANNELS):
            total = float(count[members, channel_index].sum())
            row[f"{channel}_count"] = total
            row[f"{channel}_mae"] = float(absolute[members, channel_index].sum() / total) if total else None
            row[f"{channel}_signed_error"] = float(signed[members, channel_index].sum() / total) if total else None
            row[f"{channel}_under_fraction"] = float(under[members, channel_index].sum() / total) if total else None
            row[f"{channel}_over_fraction"] = float(over[members, channel_index].sum() / total) if total else None
        rows.append(row)
    return rows


def _target_root() -> Path:
    from data_root import data_root

    return data_root() / "xuancheng26" / "training_data_3s" / "shared" / "sequence_targets_12step" / "train"


def _static_attributes(roads: dict[str, Any]) -> dict[str, np.ndarray]:
    import csv

    ids = [str(item) for item in roads["road_ids"]]
    length = np.full(N_NODES, np.nan)
    speed = np.full(N_NODES, np.nan)
    with Path(roads["r_nodes"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["edge_id"] for row in rows] != ids:
        raise RuntimeError("r_nodes.csv order differs from the proven node order")
    if "length" not in rows[0] or "speed" not in rows[0]:
        raise RuntimeError("r_nodes.csv has no length/speed columns")
    for index, row in enumerate(rows):
        length[index] = float(row["length"])
        speed[index] = float(row["speed"])
    graph_path = Path(roads["graph_path"])
    with np.load(graph_path) as payload:
        edge_ids = [str(item) for item in payload["edge_ids"].tolist()]
        if edge_ids != ids:
            raise RuntimeError("r_graph edge order differs from the proven node order")
        adjacency = np.asarray(payload["adjacency"], dtype=np.float64)
    if adjacency.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"adjacency shape {adjacency.shape}")
    np.fill_diagonal(adjacency, 0.0)
    roads["_adjacency"] = adjacency
    return {
        "length": length,
        "static_speed": speed,
        "in_degree": adjacency.sum(axis=0),
        "out_degree": adjacency.sum(axis=1),
    }


def _adjacency(cache: Path) -> np.ndarray:
    path = cache / "adjacency.npy"
    if not path.is_file():
        raise RuntimeError("train cache has no adjacency.npy")
    adjacency = np.load(path)
    if adjacency.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"cached adjacency shape {adjacency.shape}")
    return adjacency


def _curve(curve: np.ndarray, days: np.ndarray, day_type: int, members: np.ndarray, channel: int) -> np.ndarray:
    if int(days[day_type]) <= 0 or members.size == 0:
        return np.full(SLOTS, np.nan)
    return curve[day_type, :, members, channel].sum(axis=1) / (float(days[day_type]) * float(members.size))


def _shape(name: str, curve: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(curve).all():
        return {f"{name}_peak_slot": None, f"{name}_peak_trough": None, f"{name}_morning": None, f"{name}_evening": None, f"{name}_normalized_peak_slot": None}
    peak = int(np.argmax(curve))
    scale = float(curve.mean())
    normalized_peak = None if scale == 0.0 else int(np.argmax(curve / scale))
    return {
        f"{name}_peak_slot": peak,
        f"{name}_peak_trough": float(curve.max() - curve.min()),
        f"{name}_morning": float(curve[MORNING[0]:MORNING[1]].mean()),
        f"{name}_evening": float(curve[EVENING[0]:EVENING[1]].mean()),
        f"{name}_normalized_peak_slot": normalized_peak,
    }


def _shape_dispersion(curve: np.ndarray, days: np.ndarray, members: np.ndarray) -> float | None:
    if int(days[0]) <= 0 or members.size < 2:
        return None
    roads = curve[0, :, members, 0].T / float(days[0])
    scale = roads.mean(axis=1)
    keep = scale > 0
    if int(keep.sum()) < 2:
        return None
    normalized = roads[keep] / scale[keep, None]
    return float(normalized.std(axis=0).mean())


def _edge_mix(adjacency: np.ndarray, labels: np.ndarray, members: np.ndarray) -> tuple[float | None, float | None, int]:
    outgoing = int(adjacency[members].sum())
    if outgoing == 0:
        return None, None, 0
    same = 0.0
    for node in members.tolist():
        targets = np.flatnonzero(adjacency[node] > 0)
        if targets.size == 0:
            continue
        same += float(np.count_nonzero(labels[targets] == labels[node]) )
    return same / outgoing, 1.0 - same / outgoing, outgoing


def _cv(mean: float, std: float) -> float | None:
    if mean == 0.0:
        return None
    return std / abs(mean)


def _squeeze_time(values: np.ndarray) -> np.ndarray:
    if values.ndim == 4 and values.shape[1] == 1:
        return values[:, 0]
    if values.ndim == 3:
        return values
    raise RuntimeError(f"prediction array rank {values.ndim} shape {values.shape}")


def store_adjacency(cache: Path, roads: dict[str, Any]) -> None:
    adjacency = roads.get("_adjacency")
    if adjacency is None:
        return
    path = cache / "adjacency.npy"
    temporary = path.with_name(f".adjacency.{Path(cache).stat().st_ino}.tmp.npy")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(adjacency))
    temporary.replace(path)
    roads.pop("_adjacency", None)


def archive_sha(path: Path) -> str:
    return file_sha256(path)
