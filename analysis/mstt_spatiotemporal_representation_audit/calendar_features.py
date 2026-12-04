"""Train-only calendar statistics for TOD and DOW probes.

Every aggregate uses the 20 shared training dates in
``sequence_targets_12step/train``. Validation and test days are not read.
Slot 0 is 00:00 because the published hourly file matches ``slot // 12``.
``day_index`` in the loader is Monday=0, which is also ``date.weekday()``.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from analysis.mstt_nid_deep_audit.features import build_features, scalar_targets
from analysis.mstt_spatiotemporal_representation_audit.common import cache_dir, data_root


def _ids(values) -> list[str]:
    return [str(item) for item in np.asarray(values).tolist()]


def _row_corr(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = left - left.mean(axis=1, keepdims=True)
    b = right - right.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    return np.divide(np.sum(a * b, axis=1), denom, out=np.zeros(left.shape[0]), where=denom > 0)


def build_calendar() -> dict[str, np.ndarray]:
    cache = cache_dir() / "calendar_features.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=True) as payload:
            return {key: payload[key] for key in payload.files}
    root = data_root() / "xuancheng26/training_data_3s"
    class_path = root / "shared/road_classes/road_inflow_decile4_v1.npz"
    with np.load(class_path, allow_pickle=True) as payload:
        road_ids = _ids(payload["road_ids"])
        classes = np.asarray(payload["road_class_id"], dtype=np.int16)
    days = sorted((root / "shared/sequence_targets_12step/train").glob("*.npz"))
    blocks = []
    weekdays = []
    for path in days:
        with np.load(path) as payload:
            if _ids(payload["edge_ids"]) != road_ids:
                raise RuntimeError(f"{path.name} edge order differs from the class file")
            blocks.append(np.asarray(payload["full_raw"], dtype=np.float32))
            date = dt.date.fromisoformat(str(payload["date"]).replace("_", "-"))
            if date.weekday() != dt.date.fromisoformat(path.stem.replace("_", "-")).weekday():
                raise RuntimeError(f"{path.name} weekday does not match its date")
            weekdays.append(date.weekday())
    cube = np.stack(blocks, axis=0)
    if cube.shape[1] != 288 or cube.shape[2] != len(road_ids) or cube.shape[3] != 4:
        raise RuntimeError(f"unexpected train cube {cube.shape}")
    weekday = np.asarray(weekdays, dtype=np.int16)
    tod_road = cube.mean(axis=0)
    net = cube.mean(axis=(0, 2))
    road_std = tod_road.std(axis=1)
    day_net = cube.mean(axis=2)
    day_std = day_net.std(axis=0)
    inflow = cube[:, :, :, 0]
    flat = inflow.transpose(1, 0, 2).reshape(288, -1)
    previous = np.roll(net[:, 0], 1)
    delta = net[:, 0] - previous
    trend30 = np.asarray([delta[np.arange(slot - 5, slot + 1) % 288].mean() for slot in range(288)])
    trend60 = np.asarray([delta[np.arange(slot - 11, slot + 1) % 288].mean() for slot in range(288)])
    daily_level = float(net[:, 0].mean())
    class_mean = np.stack([tod_road[:, classes == label, 0].mean(axis=1) for label in range(4)], axis=1)
    profile = tod_road[:, :, 0]
    road_delta = profile - np.roll(profile, 1, axis=0)
    graph_path = root / "graph/r_graph.npz"
    with np.load(graph_path) as payload:
        if _ids(payload["edge_ids"]) != road_ids:
            raise RuntimeError("r_graph edge order differs from the class file")
        adjacency = np.asarray(payload["adjacency"], dtype=np.float64)
    np.fill_diagonal(adjacency, 0.0)
    in_degree = adjacency.sum(axis=0)
    upstream = adjacency.T @ profile.T
    upstream = upstream / np.maximum(in_degree.reshape(-1, 1), 1.0)
    features = build_features()
    road_profile = np.asarray(features["profile_288"], dtype=np.float64)
    if road_profile.shape != (len(road_ids), 288):
        raise RuntimeError(f"road profile shape {road_profile.shape}")
    payload = {
        "road_ids": np.asarray(road_ids),
        "train_dates": np.asarray([path.stem for path in days]),
        "train_weekday": weekday,
        "net_mean": net.astype(np.float64),
        "road_std": road_std.astype(np.float64),
        "day_std": day_std.astype(np.float64),
        "active_fraction": (inflow > 0).mean(axis=(0, 2)).astype(np.float64),
        "zero_fraction": (inflow <= 0).mean(axis=(0, 2)).astype(np.float64),
        "inflow_p50": np.quantile(flat, 0.50, axis=1).astype(np.float64),
        "inflow_p90": np.quantile(flat, 0.90, axis=1).astype(np.float64),
        "delta_inflow": delta.astype(np.float64),
        "trend_30min": trend30.astype(np.float64),
        "trend_60min": trend60.astype(np.float64),
        "deviation_from_daily": (net[:, 0] - daily_level).astype(np.float64),
        "class_inflow": class_mean.astype(np.float64),
        "road_rising_fraction": (road_delta > 0).mean(axis=1).astype(np.float64),
        "autocorr_1slot": _row_corr(road_profile[:, :-1], road_profile[:, 1:]),
        "autocorr_1h": _row_corr(road_profile[:, :-12], road_profile[:, 12:]),
        "autocorr_3h": _row_corr(road_profile[:, :-36], road_profile[:, 36:]),
        "change_speed": np.abs(np.diff(road_profile, axis=1)).mean(axis=1).astype(np.float64),
        "upstream_profile_corr": _row_corr(road_profile, upstream),
        "weekday_day_count": np.bincount(weekday, minlength=7).astype(np.int16),
    }
    for index, name in enumerate(("inflow", "outflow", "accumulation_start", "accumulation_end")):
        by_day = []
        peaks = []
        peak_slots = []
        ratios = []
        curves = []
        for label in range(7):
            chosen = cube[weekday == label]
            if chosen.size == 0:
                by_day.append(np.zeros(4))
                peaks.append(0.0)
                peak_slots.append(-1)
                ratios.append(float("nan"))
                curves.append(np.zeros(288))
                continue
            state_mean = chosen.mean(axis=(0, 1, 2))
            inflow_curve = chosen[:, :, :, 0].mean(axis=(0, 2))
            offpeak = np.concatenate([inflow_curve[:72], inflow_curve[120:192], inflow_curve[240:]])
            peak = float(inflow_curve.max())
            offpeak_mean = float(offpeak.mean())
            by_day.append(state_mean)
            peaks.append(peak)
            peak_slots.append(int(inflow_curve.argmax()))
            ratios.append(peak / offpeak_mean if offpeak_mean else float("nan"))
            curves.append(inflow_curve / max(float(inflow_curve.mean()), 1e-6))
        payload[f"dow_{name}"] = np.stack(by_day, axis=0)[:, index].astype(np.float64)
        if name == "inflow":
            payload["dow_peak_inflow"] = np.asarray(peaks, dtype=np.float64)
            payload["dow_peak_slot"] = np.asarray(peak_slots, dtype=np.int16)
            payload["dow_peak_offpeak"] = np.asarray(ratios, dtype=np.float64)
            payload["dow_normalized_curve"] = np.stack(curves, axis=0).astype(np.float64)
    np.savez_compressed(cache, **payload)
    return payload


def tod_targets(calendar: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    net = calendar["net_mean"]
    out = {
        "net_inflow": net[:, 0],
        "net_outflow": net[:, 1],
        "net_accumulation_start": net[:, 2],
        "net_accumulation_end": net[:, 3],
        "road_std_inflow": calendar["road_std"][:, 0],
        "road_std_outflow": calendar["road_std"][:, 1],
        "day_std_inflow": calendar["day_std"][:, 0],
        "active_fraction": calendar["active_fraction"],
        "zero_fraction": calendar["zero_fraction"],
        "inflow_p50": calendar["inflow_p50"],
        "inflow_p90": calendar["inflow_p90"],
        "delta_inflow": calendar["delta_inflow"],
        "trend_30min": calendar["trend_30min"],
        "trend_60min": calendar["trend_60min"],
        "deviation_from_daily": calendar["deviation_from_daily"],
        "road_rising_fraction": calendar["road_rising_fraction"],
        "abs_delta_inflow": np.abs(calendar["delta_inflow"]),
    }
    for label in range(4):
        out[f"class{label}_inflow"] = calendar["class_inflow"][:, label]
    out["class_range"] = calendar["class_inflow"].max(axis=1) - calendar["class_inflow"].min(axis=1)
    return out


def phase_labels(calendar: dict[str, np.ndarray]) -> np.ndarray:
    """Tertiles of the train network inflow change. 0 falling, 1 flat, 2 rising."""
    delta = np.asarray(calendar["delta_inflow"], dtype=np.float64)
    low, high = np.quantile(delta, [1.0 / 3.0, 2.0 / 3.0])
    labels = np.ones(delta.shape[0], dtype=np.int16)
    labels[delta <= low] = 0
    labels[delta >= high] = 2
    return labels


def road_targets() -> dict[str, np.ndarray]:
    features = build_features()
    targets = scalar_targets(features)
    calendar = build_calendar()
    targets["autocorr_1slot"] = calendar["autocorr_1slot"]
    targets["autocorr_1h"] = calendar["autocorr_1h"]
    targets["autocorr_3h"] = calendar["autocorr_3h"]
    targets["change_speed"] = calendar["change_speed"]
    targets["upstream_profile_corr"] = calendar["upstream_profile_corr"]
    targets["normalized_24"] = np.asarray(features["normalized_24"], dtype=np.float64)
    targets["road_class_id"] = np.asarray(features["road_class_id"])
    targets["flow_decile"] = np.asarray(features["flow_decile"])
    return targets


def sincos_time(steps: int = 288, harmonics: int = 4) -> np.ndarray:
    slot = np.arange(steps, dtype=np.float64)
    columns = []
    for harmonic in range(1, harmonics + 1):
        angle = 2.0 * np.pi * harmonic * slot / steps
        columns.append(np.sin(angle))
        columns.append(np.cos(angle))
    return np.column_stack(columns)


def block_folds(n_rows: int = 288, folds: int = 5, purge: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous leave-block-out folds. ``purge`` slots on each side stay out of train."""
    sizes = [n_rows // folds] * folds
    for index in range(n_rows % folds):
        sizes[index] += 1
    bounds = np.cumsum([0, *sizes])
    pairs = []
    for fold in range(folds):
        test = np.arange(bounds[fold], bounds[fold + 1])
        banned = set()
        for slot in range(int(bounds[fold]) - purge, int(bounds[fold + 1]) + purge):
            banned.add(slot % n_rows)
        train = np.asarray([slot for slot in range(n_rows) if slot not in banned], dtype=np.int64)
        pairs.append((train, test))
    return pairs
