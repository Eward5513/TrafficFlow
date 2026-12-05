"""Train-split truth used only to describe identity rows after they are learned.

Week statistics are built from the published full-state train targets (20 days x 288 slots),
so every one of the 2016 week slots has a truth value. Road statistics reuse the NID deep audit
feature builder (same train days, same definitions) so the two audits stay comparable.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from analysis.mstt_id_pretrain.multik import atomic_npy  # noqa: F401  (re-export for callers)

SLOTS = 288
MORNING = (7 * 12, 9 * 12)
EVENING = (17 * 12, 19 * 12)
SMOOTH_HALF_WINDOW = 6  # +/- 30 minutes for the trend direction


def _data_root() -> Path:
    from analysis.mstt_nid_deep_audit.common import data_root

    return data_root()


def _cache(name: str) -> Path:
    from analysis.mstt_nid_deep_audit.common import cache_dir

    return cache_dir().parent / "mstt_id_pretrain_ffn96" / name


def week_time_stats() -> dict[str, np.ndarray]:
    """Per week slot (Monday 00:00 = 0) train-truth statistics. NaN means the weekday has no train day."""
    cache = _cache("week_time_stats.npz")
    if cache.is_file():
        with np.load(cache, allow_pickle=True) as payload:
            return {key: payload[key] for key in payload.files}
    root = _data_root() / "xuancheng26/training_data_3s/shared/sequence_targets_12step/train"
    days = sorted(root.glob("*.npz"))
    if len(days) < 7:
        raise RuntimeError("train full-state targets are missing")
    network_mean, network_std_roads, dates, weekdays = [], [], [], []
    for path in days:
        with np.load(path) as payload:
            inflow = np.asarray(payload["full_raw"][:, :, 0], dtype=np.float64)
            date = dt.date.fromisoformat(str(payload["date"]).replace("_", "-"))
        if inflow.shape[0] != SLOTS:
            raise RuntimeError(f"{path.name} has {inflow.shape[0]} slots, expected {SLOTS}")
        network_mean.append(inflow.mean(axis=1))
        network_std_roads.append(inflow.std(axis=1))
        dates.append(date.isoformat())
        weekdays.append(date.weekday())
    network_mean = np.asarray(network_mean)
    network_std_roads = np.asarray(network_std_roads)
    weekdays = np.asarray(weekdays)
    mean = np.full(7 * SLOTS, np.nan)
    std_roads = np.full(7 * SLOTS, np.nan)
    std_dates = np.full(7 * SLOTS, np.nan)
    day_count = np.zeros(7 * SLOTS, dtype=np.int64)
    for weekday in range(7):
        chosen = np.flatnonzero(weekdays == weekday)
        if chosen.size == 0:
            continue
        block = slice(weekday * SLOTS, (weekday + 1) * SLOTS)
        mean[block] = network_mean[chosen].mean(axis=0)
        std_roads[block] = network_std_roads[chosen].mean(axis=0)
        std_dates[block] = network_mean[chosen].std(axis=0) if chosen.size > 1 else np.nan
        day_count[block] = chosen.size
    trend = np.full(7 * SLOTS, np.nan)
    smooth = np.full(7 * SLOTS, np.nan)
    quantile = np.full(7 * SLOTS, np.nan)
    for weekday in range(7):
        block = slice(weekday * SLOTS, (weekday + 1) * SLOTS)
        curve = mean[block]
        if not np.isfinite(curve).all():
            continue
        padded = np.pad(curve, SMOOTH_HALF_WINDOW, mode="edge")
        kernel = np.ones(2 * SMOOTH_HALF_WINDOW + 1) / (2 * SMOOTH_HALF_WINDOW + 1)
        smoothed = np.convolve(padded, kernel, mode="valid")
        smooth[block] = smoothed
        # centered growth per 5-minute slot across the smoothing window
        trend[block] = np.gradient(smoothed)
        ranks = np.argsort(np.argsort(curve, kind="mergesort"), kind="mergesort")
        quantile[block] = ranks / (SLOTS - 1)
    slot = np.arange(7 * SLOTS)
    dow = slot // SLOTS
    tod = slot % SLOTS
    payload = {
        "network_mean_inflow": mean,
        "network_inflow_std_across_roads": std_roads,
        "network_inflow_std_across_dates": std_dates,
        "train_days_for_slot": day_count,
        "smoothed_network_inflow": smooth,
        "growth_per_slot": trend,
        "rising": np.where(np.isfinite(trend), (trend > 0).astype(np.float64), np.nan),
        "day_quantile": quantile,
        "weekend": (dow >= 5).astype(np.float64),
        "morning_peak": ((tod >= MORNING[0]) & (tod < MORNING[1])).astype(np.float64),
        "evening_peak": ((tod >= EVENING[0]) & (tod < EVENING[1])).astype(np.float64),
        "dow": dow.astype(np.int64),
        "tod": tod.astype(np.int64),
        "train_dates": np.asarray(dates),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **payload)
    return payload


def road_features(nodes: list[str]) -> dict[str, np.ndarray]:
    """NID-audit road features, checked against the run's node order."""
    from analysis.mstt_nid_deep_audit.features import build_features

    features = build_features()
    road_ids = [str(item) for item in np.asarray(features["road_ids"]).tolist()]
    if road_ids != [str(item) for item in nodes]:
        raise RuntimeError("run node order differs from the road feature order")
    return features
