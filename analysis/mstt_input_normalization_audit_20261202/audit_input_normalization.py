#!/usr/bin/env python3
"""Offline distribution audit of the six MSTT all_sp_c input channels.

The script only reads training windows and the published scaler JSON files.
It does not train a model, write NPZ files, or edit normalization parameters.
Temporary memmaps live under /tmp and are deleted before exit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_root import (  # noqa: E402
    traffic_observation_feature_path,
    xuancheng26_training_3s_root,
)

SCRIPT_VERSION = "20261202.1"
N_BINS_EXPECTED = 288
N_HIS_EXPECTED = 12
N_WINDOWS_EXPECTED = 277
N_NODES_EXPECTED = 1406
QUANTILE_PROBS = (
    0.0, 0.0001, 0.001, 0.01, 0.05, 0.10, 0.25, 0.50,
    0.75, 0.90, 0.95, 0.99, 0.995, 0.999, 0.9999, 1.0,
)
QUANTILE_NAMES = (
    "p0", "p0_01", "p0_1", "p1", "p5", "p10", "p25", "p50",
    "p75", "p90", "p95", "p99", "p99_5", "p99_9", "p99_99", "p100",
)
ABS_THRESHOLDS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0)
TAIL_FRACTIONS = (0.10, 0.05, 0.01, 0.005, 0.001, 0.0001)
RAW_TAIL_FRACTIONS = (0.01, 0.001, 0.0001)
VERIFY_THRESHOLDS = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
PLOT_PROBS = np.linspace(0.0, 1.0, 401)
SKEW_DEFINITION = (
    "population standardized third moment g1 = m3 / m2^(3/2), "
    "mk = sum((x-mean)^k)/n, ddof=0; not the bias-corrected sample skewness"
)
KURTOSIS_DEFINITION = (
    "excess kurtosis g2 = m4 / m2^2 - 3 with the same population central moments; "
    "Fisher excess kurtosis, not Pearson kurtosis"
)
STD_DEFINITION = "population standard deviation sqrt(sum((x-mean)^2)/n), ddof=0"
QUANTILE_DEFINITION = "Hyndman-Fan type 7 / NumPy method='linear': position p*(n-1), linear interpolation"
TIE_RULE = (
    "k = floor(q*n + 0.5) samples, half rounds away from zero for positive q*n; "
    "ties in the ranking key are split so the included count is exactly k; "
    "tied keys have identical squared deviations, so the variance share does not depend on which tied rows are kept"
)
STATE_REFS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 30, 50, 100)
COUNT_REFS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 600, 1000, 2000, 5000, 10000)
SPEED_REFS = (0, 5, 10, 20, 30, 40, 50, 60, 80, 100)
CHANNELS = (
    {"name": "inflow", "index": 0, "storage": "integer", "unit": "vehicles per 5-minute bin",
     "fit_scope": "all_history_steps", "family": "state"},
    {"name": "outflow", "index": 1, "storage": "integer", "unit": "vehicles per 5-minute bin",
     "fit_scope": "all_history_steps", "family": "state"},
    {"name": "accumulation_start", "index": 2, "storage": "integer", "unit": "vehicles at boundary snapshot",
     "fit_scope": "all_history_steps", "family": "state"},
    {"name": "accumulation_end", "index": 3, "storage": "integer", "unit": "vehicles at boundary snapshot",
     "fit_scope": "all_history_steps", "family": "state"},
    {"name": "average_speed_raw", "index": 4, "storage": "continuous", "unit": "km/h",
     "fit_scope": "unique_road_time_bins", "family": "auxiliary"},
    {"name": "speed_observation_count", "index": 5, "storage": "integer", "unit": "fcd_snapshot",
     "fit_scope": "unique_road_time_bins", "family": "auxiliary"},
)
CHANNEL_BY_NAME = {item["name"]: item for item in CHANNELS}
METHODS = (
    ("M0_raw", "原始值"),
    ("M1_existing_zscore", "现有Z-score"),
    ("M2_minmax", "Min-Max"),
    ("M3_log1p_zscore", "Log1p+Z-score"),
    ("M4_sqrt_zscore", "Sqrt+Z-score"),
    ("M5_robust", "Robust"),
    ("M6_log1p_minmax", "Log1p+Min-Max"),
)
METHOD_LABEL = dict(METHODS)
AFFINE_METHODS = {"M0_raw", "M1_existing_zscore", "M2_minmax", "M5_robust"}
DIAGNOSTIC_METHODS = {"M0_raw", "M2_minmax", "M5_robust", "M6_log1p_minmax"}
SCOPES = ("all_history_steps", "last_observed_step", "unique_road_time_bins")
CHANNEL_NAMES = tuple(item["name"] for item in CHANNELS)


def round_half_away(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def blank_float(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        return format(number, ".16g")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: blank_float(row.get(key)) for key in fields})


def mean_std_formula(total: float, total_sq: float, count: int) -> tuple[float, float, float, bool]:
    """Same cancellation formula as generate_r_level_windows._mean_std."""
    if count <= 0:
        raise RuntimeError("empty scaler sample")
    mean = total / count
    variance = total_sq / count - mean * mean
    clamped = False
    if -1e-8 < variance < 0.0:
        variance = 0.0
        clamped = True
    std = math.sqrt(variance) if variance >= 0.0 else float("nan")
    return float(mean), float(std), float(variance), clamped


def population_shape(m2: float, m3: float, m4: float) -> tuple[float | None, float | None]:
    if m2 is None or not math.isfinite(m2) or m2 <= 0.0:
        return None, None
    skew = m3 / (m2 ** 1.5)
    excess = m4 / (m2 * m2) - 3.0
    if not math.isfinite(skew):
        skew = None
    if not math.isfinite(excess):
        excess = None
    return skew, excess


def value_at_rank(values: np.ndarray, cdf_end: np.ndarray, rank: int) -> float:
    index = int(np.searchsorted(cdf_end, rank + 1, side="left"))
    return float(values[index])


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs=QUANTILE_PROBS) -> dict[float, float | None]:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.int64)
    keep = weights > 0
    values = values[keep]
    weights = weights[keep]
    n = int(weights.sum()) if weights.size else 0
    if n <= 0:
        return {float(p): None for p in probs}
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    weights = weights[order]
    if n == 1:
        return {float(p): float(values[0]) for p in probs}
    cdf_end = np.cumsum(weights, dtype=np.int64)
    out: dict[float, float | None] = {}
    for prob in probs:
        probability = float(prob)
        if probability <= 0.0:
            out[probability] = float(values[0])
            continue
        if probability >= 1.0:
            out[probability] = float(values[-1])
            continue
        position = probability * (n - 1)
        low = int(math.floor(position))
        high = int(math.ceil(position))
        weight = position - low
        left = value_at_rank(values, cdf_end, low)
        right = value_at_rank(values, cdf_end, high)
        out[probability] = float((1.0 - weight) * left + weight * right)
    return out


def array_quantiles(values: np.ndarray, probs=QUANTILE_PROBS) -> dict[float, float | None]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {float(p): None for p in probs}
    if finite.size == 1:
        return {float(p): float(finite[0]) for p in probs}
    estimated = np.quantile(finite, probs, method="linear")
    return {float(prob): float(item) for prob, item in zip(probs, estimated)}


def weighted_moments(values: np.ndarray, weights: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.int64)
    keep = weights > 0
    values = values[keep]
    weight = weights[keep].astype(np.float64)
    count = float(weight.sum()) if weight.size else 0.0
    if count <= 0:
        return {"n": 0, "mean": None, "m2": None, "m3": None, "m4": None, "rms": None, "minimum": None, "maximum": None}
    mean = float(np.dot(weight, values) / count)
    delta = values - mean
    m2 = float(np.dot(weight, delta * delta) / count)
    m3 = float(np.dot(weight, delta ** 3) / count)
    m4 = float(np.dot(weight, delta ** 4) / count)
    rms = float(math.sqrt(np.dot(weight, values * values) / count))
    return {
        "n": int(count),
        "mean": mean,
        "m2": m2,
        "m3": m3,
        "m4": m4,
        "rms": rms,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def array_moments(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    count = int(finite.size)
    if count == 0:
        return {"n": 0, "mean": None, "m2": None, "m3": None, "m4": None, "rms": None, "minimum": None, "maximum": None}
    mean = float(finite.mean())
    delta = finite - mean
    m2 = float(np.dot(delta, delta) / count)
    m3 = float(np.dot(delta * delta, delta) / count)
    m4 = float(np.dot(delta * delta, delta * delta) / count)
    rms = float(math.sqrt(np.dot(finite, finite) / count))
    return {
        "n": count,
        "mean": mean,
        "m2": m2,
        "m3": m3,
        "m4": m4,
        "rms": rms,
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
    }


def weighted_variance_shares(rank_key: np.ndarray, dev2: np.ndarray, weights: np.ndarray, fractions) -> list[dict]:
    rank_key = np.asarray(rank_key, dtype=np.float64)
    dev2 = np.asarray(dev2, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.int64)
    keep = weights > 0
    rank_key = rank_key[keep]
    dev2 = dev2[keep]
    weights = weights[keep]
    n = int(weights.sum()) if weights.size else 0
    total = float(np.dot(weights.astype(np.float64), dev2)) if n else 0.0
    rows = []
    if n <= 0 or not math.isfinite(total) or total <= 0.0:
        for fraction in fractions:
            rows.append({
                "nominal_fraction": float(fraction), "k": None, "actual_fraction": None,
                "tie_group_size": None, "taken_from_tie": None, "variance_share": None,
                "total_sum_squares": total, "status": "undefined_zero_variance",
            })
        return rows
    order = np.argsort(-rank_key, kind="mergesort")
    rank_key = rank_key[order]
    dev2 = dev2[order]
    weights = weights[order]
    group_key = []
    group_dev = []
    group_w = []
    for key, deviation, weight in zip(rank_key, dev2, weights):
        weight = int(weight)
        if group_key and key == group_key[-1]:
            group_w[-1] += weight
        else:
            group_key.append(float(key))
            group_dev.append(float(deviation))
            group_w.append(weight)
    cumulative_w = np.cumsum(group_w, dtype=np.int64)
    cumulative_ss = np.cumsum(np.asarray(group_dev) * np.asarray(group_w, dtype=np.float64))
    for fraction in fractions:
        k = min(n, round_half_away(float(fraction) * n))
        if k <= 0:
            rows.append({
                "nominal_fraction": float(fraction), "k": 0, "actual_fraction": 0.0,
                "tie_group_size": None, "taken_from_tie": 0, "variance_share": 0.0,
                "total_sum_squares": total, "status": "ok",
            })
            continue
        position = int(np.searchsorted(cumulative_w, k, side="left"))
        previous_w = int(cumulative_w[position - 1]) if position else 0
        previous_ss = float(cumulative_ss[position - 1]) if position else 0.0
        need = k - previous_w
        share = (previous_ss + group_dev[position] * need) / total
        rows.append({
            "nominal_fraction": float(fraction),
            "k": k,
            "actual_fraction": k / n,
            "tie_group_size": int(group_w[position]),
            "taken_from_tie": int(need),
            "variance_share": float(share),
            "total_sum_squares": total,
            "status": "ok",
        })
    return rows


def array_top_share(rank_key: np.ndarray, dev2: np.ndarray, fraction: float, total: float) -> dict:
    n = int(rank_key.size)
    if n <= 0 or not math.isfinite(total) or total <= 0.0:
        return {
            "nominal_fraction": float(fraction), "k": None, "actual_fraction": None,
            "tie_group_size": None, "taken_from_tie": None, "variance_share": None,
            "total_sum_squares": total, "status": "undefined_zero_variance",
        }
    k = min(n, round_half_away(float(fraction) * n))
    if k <= 0:
        return {
            "nominal_fraction": float(fraction), "k": 0, "actual_fraction": 0.0,
            "tie_group_size": None, "taken_from_tie": 0, "variance_share": 0.0,
            "total_sum_squares": total, "status": "ok",
        }
    selected = np.argpartition(rank_key, -k)[-k:]
    chosen = dev2[selected]
    threshold = float(chosen.min())
    strictly = int(np.count_nonzero(rank_key > threshold))
    tie_group = int(np.count_nonzero(rank_key == threshold))
    share = float(chosen.sum() / total)
    return {
        "nominal_fraction": float(fraction),
        "k": k,
        "actual_fraction": k / n,
        "tie_group_size": tie_group,
        "taken_from_tie": int(k - strictly),
        "variance_share": share,
        "total_sum_squares": float(total),
        "status": "ok",
    }


def array_variance_shares(values: np.ndarray, mean: float, fractions, raw: np.ndarray | None = None) -> tuple[list[dict], list[dict]]:
    delta = values - mean
    dev2 = delta * delta
    total = float(dev2.sum())
    central = [array_top_share(dev2, dev2, fraction, total) for fraction in fractions]
    raw_rows = []
    if raw is not None:
        for fraction in RAW_TAIL_FRACTIONS:
            raw_rows.append(array_top_share(raw, dev2, fraction, total))
    return central, raw_rows


def transform_values(values: np.ndarray, spec: dict | None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if spec is None or not spec.get("applicable", False):
        return np.full(array.shape, np.nan, dtype=np.float64)
    kind = spec["kind"]
    if kind == "raw":
        return array
    if kind == "affine":
        return (array - spec["offset"]) / spec["scale"]
    if kind == "log1p_affine":
        return (np.log1p(array) - spec["offset"]) / spec["scale"]
    if kind == "sqrt_affine":
        return (np.sqrt(array) - spec["offset"]) / spec["scale"]
    raise KeyError(kind)


def occupied_hist(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index = np.flatnonzero(hist)
    if index.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    return index.astype(np.float64), hist[index].astype(np.int64, copy=False)


def fit_location_scale(values: np.ndarray, weights: np.ndarray | None) -> tuple[float, float, bool]:
    if weights is None:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        total = float(flat.sum())
        total_sq = float(np.dot(flat, flat))
        count = int(flat.size)
    else:
        weight = np.asarray(weights, dtype=np.float64)
        total = float(np.dot(weight, values))
        total_sq = float(np.dot(weight, values * values))
        count = int(weight.sum())
    mean, std, _variance, clamped = mean_std_formula(total, total_sq, count)
    return mean, std, clamped


def monotone_ok(spec: dict, low: float, high: float, integers: bool) -> bool:
    if spec is None or not spec.get("applicable", False):
        return False
    if high < low:
        return False
    if integers:
        grid = np.arange(math.floor(low), math.floor(high) + 1, dtype=np.float64)
    else:
        grid = np.linspace(low, high, 2048)
        anchors = np.asarray(SPEED_REFS, dtype=np.float64)
        anchors = anchors[(anchors >= low) & (anchors <= high)]
        grid = np.unique(np.concatenate([grid, anchors]))
    if grid.size < 2:
        return True
    mapped = transform_values(grid, spec)
    if not np.isfinite(mapped).all():
        return False
    return bool(np.all(np.diff(mapped) >= -1e-12))


def overlap_profile(n_bins: int, n_his: int) -> dict:
    n_windows = n_bins - n_his + 1
    multiplicity = np.zeros(n_bins, dtype=np.int64)
    for slot in range(n_bins):
        low = max(0, slot - n_his + 1)
        high = min(slot, n_windows - 1)
        multiplicity[slot] = high - low + 1
    total = int(multiplicity.sum())
    full = int(multiplicity[multiplicity == n_his].sum())
    return {
        "n_bins": n_bins,
        "n_his": n_his,
        "n_windows": n_windows,
        "multiplicity_min": int(multiplicity.min()),
        "multiplicity_max": int(multiplicity.max()),
        "mean_multiplicity": total / n_bins,
        "all_history_weight_on_full_overlap_slots": full / total,
        "last_observed_slots": [n_his - 1, n_bins - 1],
        "slots_absent_from_last_observed_step": [0, n_his - 2],
        "multiplicity_head": multiplicity[:n_his].tolist(),
        "multiplicity_tail": multiplicity[-n_his:].tolist(),
    }


def self_test() -> None:
    sample = np.asarray([0, 0, 0, 1, 5], dtype=np.float64)
    direct = np.quantile(sample, [0.5, 0.9, 1.0], method="linear")
    weighted = weighted_quantiles(np.asarray([0, 1, 5], dtype=np.float64), np.asarray([3, 1, 1]), [0.5, 0.9, 1.0])
    if abs(weighted[0.5] - direct[0]) > 1e-12 or abs(weighted[0.9] - direct[1]) > 1e-12:
        raise RuntimeError(f"quantile mismatch {weighted} vs {direct}")
    expanded = np.repeat(np.asarray([0, 1, 5], dtype=np.float64), np.asarray([3, 1, 1]))
    moments = weighted_moments(np.asarray([0, 1, 5], dtype=np.float64), np.asarray([3, 1, 1]))
    reference = array_moments(expanded)
    for key in ("mean", "m2", "m3", "m4", "rms"):
        if abs(moments[key] - reference[key]) > 1e-10:
            raise RuntimeError(f"moment mismatch {key}")
    mean = reference["mean"]
    dev2 = (expanded - mean) ** 2
    weighted_share = weighted_variance_shares(
        dev2, dev2, np.ones(expanded.size, dtype=np.int64), [0.4],
    )[0]
    brute = array_top_share(dev2, dev2, 0.4, float(dev2.sum()))
    if abs(weighted_share["variance_share"] - brute["variance_share"]) > 1e-12:
        raise RuntimeError("tail share mismatch")
    if weighted_share["k"] != 2 or weighted_share["taken_from_tie"] != weighted_share["k"] - 1:
        # Top two absolute deviations: 5, then one of the three zeros. The zero tie group has size 3.
        if weighted_share["tie_group_size"] != 3:
            raise RuntimeError(f"unexpected tie split {weighted_share}")
    constant = weighted_variance_shares(np.zeros(3), np.zeros(3), np.ones(3, dtype=np.int64), [0.1])[0]
    if constant["status"] != "undefined_zero_variance" or constant["variance_share"] is not None:
        raise RuntimeError("zero variance was replaced with a number")
    raw = np.asarray([0, 1, 2, 10], dtype=np.float64)
    spec = {"kind": "affine", "offset": 0.0, "scale": 2.0, "applicable": True}
    mapped = transform_values(raw, spec)
    if not np.allclose(mapped, raw / 2.0):
        raise RuntimeError("affine transform failed")
    outside = transform_values(np.asarray([11.0]), {"kind": "affine", "offset": 0.0, "scale": 10.0, "applicable": True})
    if not outside[0] > 1.0:
        raise RuntimeError("minmax-style transform clipped an out-of-range value")
    robust = {"applicable": False, "kind": "affine", "reason": "iqr_zero"}
    if np.isfinite(transform_values(raw, robust)).any():
        raise RuntimeError("disabled robust transform produced a finite value")
    profile = overlap_profile(288, 12)
    if profile["n_windows"] != 277 or abs(profile["mean_multiplicity"] - (277 * 12 / 288)) > 1e-12:
        raise RuntimeError("overlap profile drifted")
    series = np.arange(288, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(series, 12)
    unique = np.concatenate([windows[:, 0], windows[-1, 1:]])
    if not np.array_equal(unique, series):
        raise RuntimeError("unique slot extraction drifted")
    mean, std, _variance, _clamped = mean_std_formula(float(sample.sum()), float(np.dot(sample, sample)), sample.size)
    z = (sample - mean) / std
    if abs(float(z.mean())) > 1e-12 or abs(float(z.std(ddof=0)) - 1.0) > 1e-12:
        raise RuntimeError("z-score on its fit sample is not standardized")
    skew, excess = population_shape(reference["m2"], reference["m3"], reference["m4"])
    if skew is None or excess is None:
        raise RuntimeError("shape statistics missing")
    print("self-test passed", flush=True)


def _bincount_integer(values: np.ndarray) -> tuple[np.ndarray, dict]:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    info = {
        "n": int(flat.size),
        "n_negative": int(np.count_nonzero(flat < 0)),
        "n_noninteger": int(np.count_nonzero(flat != np.trunc(flat))),
        "n_nan": int(np.count_nonzero(~np.isfinite(flat))),
    }
    if info["n_negative"] or info["n_noninteger"] or info["n_nan"]:
        return np.zeros(1, dtype=np.int64), info
    ints = flat.astype(np.int64)
    return np.bincount(ints), info


def _chunk_bounds(n_windows: int, chunk: int):
    for start in range(0, n_windows, chunk):
        yield start, min(n_windows, start + chunk)


def _scan_day(task: dict) -> dict:
    try:
        path = Path(task["path"])
        daily_path = Path(task["daily_path"])
        quantiles_thresholds = np.asarray(task["verify_thresholds"], dtype=np.float64)
        mean64 = np.asarray(task["mean64"], dtype=np.float64)
        std64 = np.asarray(task["std64"], dtype=np.float64)
        mean32 = mean64.astype(np.float32)
        std32 = std64.astype(np.float32)
        speed_mm = np.memmap(task["speed_path"], dtype=np.float32, mode="r+", shape=tuple(task["speed_shape"]))
        count_mm = np.memmap(task["count_path"], dtype=np.uint16, mode="r+", shape=tuple(task["count_shape"]))
        hists = {scope: [None, None, None, None, None] for scope in SCOPES}
        integer_info = []
        max_f32 = np.zeros(6, dtype=np.float64)
        sum_f32 = np.zeros(6, dtype=np.float64)
        max_f64 = np.zeros(6, dtype=np.float64)
        sum_f64 = np.zeros(6, dtype=np.float64)
        gt_f32 = np.zeros((6, len(quantiles_thresholds)), dtype=np.int64)
        gt_f64 = np.zeros((6, len(quantiles_thresholds)), dtype=np.int64)
        speed_hasher = hashlib.sha256()
        count_hasher = hashlib.sha256()
        raw_hasher = hashlib.sha256()
        n_seen = 0
        speed_negative = 0
        speed_nan = 0
        with np.load(path, mmap_mode="r", allow_pickle=False) as payload:
            channels = tuple(str(item) for item in payload["channels"].tolist())
            if channels != task["expected_channels"]:
                raise RuntimeError(f"channels {channels}")
            starts = np.asarray(payload["window_start_slot"])
            targets = np.asarray(payload["target_slot"])
            if not np.array_equal(starts, np.arange(task["n_windows"], dtype=starts.dtype)):
                raise RuntimeError("window_start_slot is not 0..n_windows-1")
            if not np.array_equal(targets, starts + (task["n_his"] - 1)):
                raise RuntimeError("target_slot is not the last history step")
            x_raw = payload["x_raw"]
            x = payload["x"]
            if tuple(x_raw.shape) != tuple(task["day_shape"]) or tuple(x.shape) != tuple(task["day_shape"]):
                raise RuntimeError(f"shape {x_raw.shape}")
            for start, stop in _chunk_bounds(task["n_windows"], task["chunk_windows"]):
                raw = np.array(x_raw[start:stop], dtype=np.float32, copy=True)
                stored = np.array(x[start:stop], dtype=np.float32, copy=True)
                raw_hasher.update(np.ascontiguousarray(raw).tobytes())
                speed = np.ascontiguousarray(raw[..., 4])
                count = np.rint(raw[..., 5]).astype(np.int64)
                speed_negative += int(np.count_nonzero(speed < 0))
                speed_nan += int(np.count_nonzero(~np.isfinite(speed)))
                if count.min() < 0 or count.max() > np.iinfo(np.uint16).max:
                    raise RuntimeError(f"count outside uint16: {int(count.min())} {int(count.max())}")
                speed_hasher.update(speed.tobytes())
                count_bytes = np.ascontiguousarray(count.astype(np.uint16))
                count_hasher.update(count_bytes.tobytes())
                speed_mm[task["day_index"], start:stop] = speed
                count_mm[task["day_index"], start:stop] = count_bytes
                repro = ((raw - mean32.reshape(1, 1, 1, 6)) / std32.reshape(1, 1, 1, 6)).astype(np.float32)
                diff32 = np.abs(repro.astype(np.float64) - stored.astype(np.float64))
                formula = (raw.astype(np.float64) - mean64.reshape(1, 1, 1, 6)) / std64.reshape(1, 1, 1, 6)
                diff64 = np.abs(formula - stored.astype(np.float64))
                for channel in range(6):
                    left = diff32[..., channel]
                    right = diff64[..., channel]
                    max_f32[channel] = max(max_f32[channel], float(left.max()))
                    max_f64[channel] = max(max_f64[channel], float(right.max()))
                    sum_f32[channel] += float(left.sum())
                    sum_f64[channel] += float(right.sum())
                    for index, threshold in enumerate(quantiles_thresholds):
                        gt_f32[channel, index] += int(np.count_nonzero(left > threshold))
                        gt_f64[channel, index] += int(np.count_nonzero(right > threshold))
                planes = {
                    "all_history_steps": raw,
                    "last_observed_step": raw[:, -1],
                    "unique_road_time_bins": raw[:, 0],
                }
                for scope, plane in planes.items():
                    for channel in (0, 1, 2, 3, 5):
                        hist, info = _bincount_integer(plane[..., channel])
                        info["channel"] = channel
                        info["scope"] = scope
                        integer_info.append(info)
                        if info["n_negative"] or info["n_noninteger"] or info["n_nan"]:
                            raise RuntimeError(f"non-integer input {scope} channel {channel} {info}")
                        current = hists[scope][channel if channel < 4 else 4]
                        hists[scope][channel if channel < 4 else 4] = hist if current is None else (
                            current + hist if len(current) == len(hist) else None
                        )
                        if hists[scope][channel if channel < 4 else 4] is None:
                            width = max(len(current), len(hist))
                            left = np.zeros(width, dtype=np.int64)
                            right = np.zeros(width, dtype=np.int64)
                            left[: len(current)] = current
                            right[: len(hist)] = hist
                            hists[scope][channel if channel < 4 else 4] = left + right
                if start <= task["n_windows"] - 1 < stop and task["n_his"] > 1:
                    tail = raw[task["n_windows"] - 1 - start, 1:]
                    for channel in (0, 1, 2, 3, 5):
                        hist, info = _bincount_integer(tail[..., channel])
                        if info["n_negative"] or info["n_noninteger"] or info["n_nan"]:
                            raise RuntimeError(f"non-integer unique tail channel {channel}")
                        slot = channel if channel < 4 else 4
                        current = hists["unique_road_time_bins"][slot]
                        width = max(len(current), len(hist))
                        left = np.zeros(width, dtype=np.int64)
                        right = np.zeros(width, dtype=np.int64)
                        left[: len(current)] = current
                        right[: len(hist)] = hist
                        hists["unique_road_time_bins"][slot] = left + right
                n_seen += int(raw.shape[0])
        speed_mm.flush()
        count_mm.flush()
        del speed_mm, count_mm
        with np.load(path, mmap_mode="r", allow_pickle=False) as payload, np.load(
            daily_path, mmap_mode="r", allow_pickle=False
        ) as daily:
            raw_view = payload["x_raw"]
            head_s = np.array(raw_view[:, 0, :, 4], dtype=np.float32)
            tail_s = np.array(raw_view[-1, 1:, :, 4], dtype=np.float32)
            head_c = np.rint(np.array(raw_view[:, 0, :, 5], dtype=np.float32)).astype(np.int64)
            tail_c = np.rint(np.array(raw_view[-1, 1:, :, 5], dtype=np.float32)).astype(np.int64)
            daily_speed = np.asarray(daily["average_speed_raw"], dtype=np.float32)
            daily_count = np.asarray(daily["speed_observation_count"])
        unique_speed = np.concatenate([head_s, tail_s], axis=0)
        unique_count = np.concatenate([head_c, tail_c], axis=0)
        daily_speed_mismatch = float(np.max(np.abs(unique_speed.astype(np.float64) - daily_speed.astype(np.float64))))
        daily_count_mismatch = int(np.count_nonzero(unique_count != daily_count.astype(np.int64)))
        daily_speed_max = float(daily_speed.max())
        daily_moment = None
        if task["collect_daily_moments"]:
            speed64 = daily_speed.astype(np.float64).reshape(-1)
            count64 = daily_count.astype(np.float64).reshape(-1)
            daily_moment = {
                "speed_sum": float(speed64.sum()),
                "speed_sumsq": float(np.dot(speed64, speed64)),
                "count_sum": float(count64.sum()),
                "count_sumsq": float(np.dot(count64, count64)),
                "n": int(speed64.size),
            }
        packed = {}
        for scope, columns in hists.items():
            packed[scope] = [None if item is None else item.astype(np.int64, copy=False) for item in columns]
        return {
            "ok": True,
            "date": task["date"],
            "day_index": task["day_index"],
            "n_windows": n_seen,
            "hists": packed,
            "max_f32": max_f32,
            "sum_f32": sum_f32,
            "max_f64": max_f64,
            "sum_f64": sum_f64,
            "gt_f32": gt_f32,
            "gt_f64": gt_f64,
            "n_compare": int(n_seen * task["n_his"] * task["n_nodes"]),
            "speed_sha256": speed_hasher.hexdigest(),
            "count_sha256": count_hasher.hexdigest(),
            "x_raw_sha256": raw_hasher.hexdigest(),
            "speed_negative": speed_negative,
            "speed_nan": speed_nan,
            "daily_speed_max_abs": daily_speed_mismatch,
            "daily_count_mismatch": daily_count_mismatch,
            "daily_speed_observed_max": daily_speed_max,
            "daily_moment": daily_moment,
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
    except Exception:
        return {"ok": False, "date": task.get("date"), "error": traceback.format_exc(limit=12)}


def merge_hists(parts: list[np.ndarray | None]) -> np.ndarray:
    width = max(len(item) for item in parts)
    out = np.zeros(width, dtype=np.int64)
    for item in parts:
        out[: len(item)] += item
    return out


def hash_memmap_day(path: str, dtype, shape, day: int) -> str:
    array = np.memmap(path, dtype=dtype, mode="r", shape=shape)
    digest = hashlib.sha256(np.ascontiguousarray(array[day]).tobytes()).hexdigest()
    del array
    return digest


if __name__ == "__main__":
    if "--self-test-only" in sys.argv:
        self_test()
    else:
        from audit_execute import main
        main()

