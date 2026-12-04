"""Train-only road statistics, graph topology, and static SUMO attributes.

Quantiles and zero fractions come from the shared 12-step full-state targets.
The published daily/hourly inflow file is checked against that stream. Length,
lanes, and speed come from ``r_nodes.csv``. Coordinates and a functional class
beyond the empty ``edge_type`` column are marked unavailable.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from analysis.mstt_nid_deep_audit.common import cache_dir, data_root

CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def _ids(values) -> list[str]:
    return [str(item) for item in np.asarray(values).tolist()]


def build_features() -> dict[str, np.ndarray]:
    cache = cache_dir() / "road_features.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=True) as payload:
            return {key: payload[key] for key in payload.files}
    root = data_root() / "xuancheng26/training_data_3s"
    class_path = root / "shared/road_classes/road_inflow_decile4_v1.npz"
    stats_path = root / "shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
    with np.load(class_path, allow_pickle=True) as payload:
        road_ids = _ids(payload["road_ids"])
        classes = np.asarray(payload["road_class_id"], dtype=np.int16)
        deciles = np.asarray(payload["flow_decile"], dtype=np.int16)
        class_mean = np.asarray(payload["train_mean_inflow"], dtype=np.float64)
    with np.load(stats_path, allow_pickle=True) as payload:
        if _ids(payload["road_ids"]) != road_ids:
            raise RuntimeError("inflow statistics road order differs from the class file")
        daily = np.asarray(payload["daily_raw"], dtype=np.float64)
        hourly = np.asarray(payload["hourly_raw"], dtype=np.float64)
    graph_path = root / "graph/r_graph.npz"
    nodes_path = root / "graph/r_nodes.csv"
    with np.load(graph_path) as payload:
        if _ids(payload["edge_ids"]) != road_ids:
            raise RuntimeError("r_graph edge order differs from the class file")
        adjacency = np.asarray(payload["adjacency"], dtype=np.float64)
    import csv

    with nodes_path.open(encoding="utf-8", newline="") as handle:
        node_rows = list(csv.DictReader(handle))
    if [row["edge_id"] for row in node_rows] != road_ids:
        raise RuntimeError("r_nodes.csv edge order differs from the class file")
    length = np.asarray([float(row["length"]) for row in node_rows], dtype=np.float64)
    lanes = np.asarray([float(row["num_lanes"]) for row in node_rows], dtype=np.float64)
    speed = np.asarray([float(row["speed"]) for row in node_rows], dtype=np.float64)
    edge_type = [row.get("edge_type") or "" for row in node_rows]
    days = sorted((root / "shared/sequence_targets_12step/train").glob("*.npz"))
    if len(days) < 2:
        raise RuntimeError("train full-state targets are missing")
    blocks = []
    weekend = []
    for path in days:
        with np.load(path) as payload:
            if _ids(payload["edge_ids"]) != road_ids:
                raise RuntimeError(f"{path.name} edge order differs from the class file")
            blocks.append(np.asarray(payload["full_raw"], dtype=np.float32))
            date = dt.date.fromisoformat(str(payload["date"]).replace("_", "-"))
            weekend.append(date.weekday() >= 5)
    cube = np.concatenate(blocks, axis=0)
    weekend_mask = np.repeat(np.asarray(weekend, dtype=bool), blocks[0].shape[0])
    mean = cube.mean(axis=0).astype(np.float64)
    std = cube.std(axis=0).astype(np.float64)
    median = np.median(cube, axis=0).astype(np.float64)
    p90 = np.quantile(cube, 0.90, axis=0).astype(np.float64)
    p95 = np.quantile(cube, 0.95, axis=0).astype(np.float64)
    inflow = cube[:, :, 0]
    zero = (inflow <= 0).mean(axis=0).astype(np.float64)
    road_p10 = np.quantile(inflow, 0.10, axis=0)
    road_p90 = np.quantile(inflow, 0.90, axis=0)
    low = (inflow <= road_p10.reshape(1, -1)).mean(axis=0).astype(np.float64)
    high = (inflow >= road_p90.reshape(1, -1)).mean(axis=0).astype(np.float64)
    profile_288 = inflow.reshape(len(days), 288, -1).mean(axis=0).astype(np.float64)
    weekday_mean = inflow[~weekend_mask].mean(axis=0).astype(np.float64)
    weekend_mean = inflow[weekend_mask].mean(axis=0).astype(np.float64)
    hour = np.tile(np.arange(288) // 12, len(days))
    hourly_from_raw = np.stack([inflow[hour == slot].mean(axis=0) for slot in range(24)], axis=1)
    if not np.allclose(hourly_from_raw, hourly[:, :, 0], rtol=1e-4, atol=1e-3):
        raise RuntimeError("hourly inflow in the published stats file does not match train targets")
    if not np.allclose(mean[:, 0], daily[:, 0], rtol=1e-4, atol=1e-3):
        raise RuntimeError("daily inflow mean in the published stats file does not match train targets")
    np.fill_diagonal(adjacency, 0.0)
    out_degree = adjacency.sum(axis=1)
    in_degree = adjacency.sum(axis=0)
    inflow_mean = mean[:, 0]
    downstream = adjacency @ inflow_mean / np.maximum(out_degree, 1.0)
    upstream = adjacency.T @ inflow_mean / np.maximum(in_degree, 1.0)
    am = hourly[:, [7, 8, 9], 0].mean(axis=1)
    pm = hourly[:, [17, 18, 19], 0].mean(axis=1)
    peak_slot = profile_288.argmax(axis=0).astype(np.int16)
    scale = np.maximum(inflow_mean, 1e-6)
    normalized_24 = (hourly[:, :, 0] / scale.reshape(-1, 1)).astype(np.float64)
    normalized_288 = (profile_288 / scale.reshape(1, -1)).T.astype(np.float64)
    payload = {
        "road_ids": np.asarray(road_ids),
        "road_class_id": classes,
        "flow_decile": deciles,
        "class_file_mean": class_mean,
        "mean": mean,
        "std": std,
        "median": median,
        "p90": p90,
        "p95": p95,
        "zero_fraction": zero,
        "low_fraction": low,
        "high_fraction": high,
        "hourly_mean": hourly[:, :, 0],
        "hourly_std": hourly[:, :, 1],
        "profile_288": profile_288.T,
        "normalized_24": normalized_24,
        "normalized_288": normalized_288,
        "weekday_mean": weekday_mean,
        "weekend_mean": weekend_mean,
        "am_mean": am,
        "pm_mean": pm,
        "peak_slot": peak_slot,
        "length": length,
        "num_lanes": lanes,
        "speed_mps": speed,
        "edge_type_nonempty": np.asarray([1 if item else 0 for item in edge_type], dtype=np.int8),
        "in_degree": in_degree,
        "out_degree": out_degree,
        "upstream_mean_inflow": upstream,
        "downstream_mean_inflow": downstream,
        "train_days": np.asarray([path.stem for path in days]),
        "weekend_days": np.asarray(sum(weekend)),
    }
    np.savez_compressed(cache, **payload)
    return payload


def scalar_targets(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    mean = features["mean"]
    std = features["std"]
    cv = std[:, 0] / np.maximum(mean[:, 0], 1e-6)
    peak = features["hourly_mean"].max(axis=1)
    return {
        "inflow_mean": mean[:, 0],
        "inflow_std": std[:, 0],
        "inflow_median": features["median"][:, 0],
        "inflow_p90": features["p90"][:, 0],
        "inflow_p95": features["p95"][:, 0],
        "outflow_mean": mean[:, 1],
        "outflow_std": std[:, 1],
        "outflow_median": features["median"][:, 1],
        "outflow_p90": features["p90"][:, 1],
        "outflow_p95": features["p95"][:, 1],
        "accumulation_start_mean": mean[:, 2],
        "accumulation_start_std": std[:, 2],
        "accumulation_end_mean": mean[:, 3],
        "accumulation_end_std": std[:, 3],
        "inflow_cv": cv,
        "zero_inflow_fraction": features["zero_fraction"],
        "low_inflow_fraction": features["low_fraction"],
        "high_inflow_fraction": features["high_fraction"],
        "stock_per_flow": (mean[:, 2] + mean[:, 3]) / np.maximum(mean[:, 0], 1e-6),
        "am_pm_ratio": features["am_mean"] / np.maximum(features["pm_mean"], 1e-6),
        "peak_to_mean": peak / np.maximum(mean[:, 0], 1e-6),
        "weekend_weekday_ratio": features["weekend_mean"] / np.maximum(features["weekday_mean"], 1e-6),
        "peak_slot": features["peak_slot"].astype(np.float64),
        "length": features["length"],
        "num_lanes": features["num_lanes"],
        "speed_mps": features["speed_mps"],
        "in_degree": features["in_degree"],
        "out_degree": features["out_degree"],
        "upstream_mean_inflow": features["upstream_mean_inflow"],
        "downstream_mean_inflow": features["downstream_mean_inflow"],
    }


UNAVAILABLE = {
    "average_observed_speed": "full-state targets have no speed channel; observed speed is a partial FCD measurement, not a road attribute",
    "road_coordinates": "r_nodes.csv has junction ids, not coordinates",
    "edge_type": "edge_type is empty for every road in r_nodes.csv",
}
