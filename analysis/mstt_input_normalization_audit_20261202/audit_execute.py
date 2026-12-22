#!/usr/bin/env python3
"""Run the MSTT input-normalization audit. Invoked by audit_input_normalization.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

import audit_input_normalization as core

CN = {
    "inflow": "流入量",
    "outflow": "流出量",
    "accumulation_start": "累积起点",
    "accumulation_end": "累积终点",
    "average_speed_raw": "平均速度",
    "speed_observation_count": "速度快照数",
}
SCOPE_CN = {
    "all_history_steps": "全部历史步",
    "last_observed_step": "最后观测步",
    "unique_road_time_bins": "不重复道路时间槽",
}
COLORS = {
    "M0_raw": "#4d4d4d",
    "M1_existing_zscore": "#0072b2",
    "M2_minmax": "#e69f00",
    "M3_log1p_zscore": "#009e73",
    "M4_sqrt_zscore": "#cc79a7",
    "M5_robust": "#d55e00",
    "M6_log1p_minmax": "#56b4e9",
}
HIST_INDEX = {
    "inflow": 0,
    "outflow": 1,
    "accumulation_start": 2,
    "accumulation_end": 3,
    "speed_observation_count": 4,
}
TAIL_FIELDS = (
    (0.10, "10pct"),
    (0.05, "5pct"),
    (0.01, "1pct"),
    (0.005, "0_5pct"),
    (0.001, "0_1pct"),
    (0.0001, "0_01pct"),
)
RAW_TAIL_FIELDS = ((0.01, "1pct"), (0.001, "0_1pct"), (0.0001, "0_01pct"))
COUNT_EDGES = np.asarray([0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800], dtype=np.float64)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Audit MSTT six-channel input normalization on CPU.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, help="Separate, unsealed CPU2 working directory")
    parser.add_argument("--penetration", default="p5_p15")
    parser.add_argument("--frequencies", nargs="+", default=["30min", "1h", "2h", "day"])
    parser.add_argument("--dataset-ids", nargs="*", default=None)
    parser.add_argument("--fit-seed", type=int, default=42)
    parser.add_argument("--analysis-seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--scopes", nargs="+", default=list(core.SCOPES))
    parser.add_argument("--methods", nargs="+", default=[item[0] for item in core.METHODS])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--analyze-workers", type=int, default=2)
    parser.add_argument("--chunk-windows", type=int, default=48)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    unknown_scopes = [item for item in args.scopes if item not in core.SCOPES]
    unknown_methods = [item for item in args.methods if item not in core.METHOD_LABEL]
    if unknown_scopes or unknown_methods:
        raise SystemExit(f"unknown scopes {unknown_scopes} or methods {unknown_methods}")
    if args.fit_seed not in args.analysis_seeds:
        args.analysis_seeds = [args.fit_seed, *args.analysis_seeds]
    return args


def git_state() -> dict:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=core.ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=core.ROOT, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit": "", "error": str(exc), "dirty_count": None, "dirty_paths": []}
    return {"commit": commit, "dirty_count": len(dirty), "dirty_paths": dirty[:80]}


def dataset_plan(args) -> list[dict]:
    from data_root import resolve_xuancheng_dataset

    training = Path(args.data_root).resolve() if args.data_root else None
    if args.dataset_ids:
        selected = [(dataset_id, None) for dataset_id in args.dataset_ids]
    else:
        selected = [(f"variable_{frequency}_{args.penetration}", frequency) for frequency in args.frequencies]
    plan = []
    for dataset_id, frequency in selected:
        resolved = resolve_xuancheng_dataset(dataset_id=dataset_id, training_root=training)
        dataset_root = Path(resolved["dataset_root"])
        keys = tuple(resolved["observation_keys"])
        if len(keys) != 1:
            raise RuntimeError(f"{dataset_id} has observation keys {keys}")
        key = keys[0]
        if frequency is None:
            suffix = f"_{key}"
            frequency = dataset_id[len("variable_"):-len(suffix)] if dataset_id.endswith(suffix) else dataset_id
        state_path = dataset_root / "shared" / "state_normalization.json"
        extra_path = dataset_root / "all_sp_c_normalization.json"
        state_norm = json.loads(state_path.read_text(encoding="utf-8"))
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        split_path = dataset_root / "shared" / "split_manifest.json"
        if not split_path.is_file():
            split_path = dataset_root / "sampling_seeds" / f"seed_{args.fit_seed}" / "flow" / "window_data" / "split_manifest.json"
        manifest = json.loads(split_path.read_text(encoding="utf-8"))
        train_days = [str(day) for day in state_norm["training_days"]]
        if train_days != [str(day) for day in manifest["train"]]:
            raise RuntimeError(f"{dataset_id} scaler training days differ from the split manifest")
        if int(state_norm.get("fit_sampling_seed", -1)) != 42 or state_norm.get("fit_split") != "train":
            raise RuntimeError(f"{dataset_id} state scaler was not fit on seed 42 train")
        if int(extra.get("fit_sampling_seed", -1)) != 42 or extra.get("fit_split") != "train":
            raise RuntimeError(f"{dataset_id} speed scaler was not fit on seed 42 train")
        if str(state_norm.get("input_source", "")).find("overlap retained") < 0:
            raise RuntimeError(f"{dataset_id} state input_source is not the overlapping-window fit")
        plan.append({
            "period": frequency,
            "dataset_id": dataset_id,
            "dataset_root": dataset_root,
            "training_root": Path(resolved["training_root"]),
            "observation_key": key,
            "state_path": state_path,
            "extra_path": extra_path,
            "state_norm": state_norm,
            "extra": extra,
            "train_days": train_days,
            "state_sha256": core.sha256_file(state_path),
            "extra_sha256": core.sha256_file(extra_path),
        })
    return plan


def window_path(dataset_root: Path, seed: int, key: str, day: str) -> Path:
    return dataset_root / "sampling_seeds" / f"seed_{seed}" / "flow" / "window_data" / key / "train" / day / "all_sp_c.npz"


def published_scaler(spec: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    means, stds, sources = [], [], []
    key = spec["observation_key"]
    for channel in core.CHANNELS:
        if channel["family"] == "state":
            item = spec["state_norm"]["input"][key][channel["name"]]
            sources.append("state_normalization.json input." + key)
        else:
            item = spec["extra"]["input"][channel["name"]]
            sources.append("all_sp_c_normalization.json")
        means.append(float(item["mean"]))
        stds.append(float(item["std"]))
        if not math.isfinite(means[-1]) or not math.isfinite(stds[-1]) or stds[-1] <= 0.0:
            raise RuntimeError(f"invalid published scaler for {channel['name']}")
    return np.asarray(means, dtype=np.float64), np.asarray(stds, dtype=np.float64), sources


def probe_shape(path: Path) -> tuple[tuple[int, int, int, int], tuple[str, ...]]:
    with np.load(path, mmap_mode="r", allow_pickle=False) as payload:
        shape = tuple(int(value) for value in payload["x_raw"].shape)
        channels = tuple(str(item) for item in payload["channels"].tolist())
    if channels != core.CHANNEL_NAMES:
        raise RuntimeError(f"{path} channels {channels}")
    if len(shape) != 4:
        raise RuntimeError(f"{path} shape {shape}")
    return shape, channels


def create_memmap(path: Path, dtype, shape) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
    array.flush()
    del array


def scan_seed(spec: dict, seed: int, args, tmp: Path, means: np.ndarray, stds: np.ndarray) -> dict:
    from data_root import traffic_observation_feature_path

    days = spec["train_days"]
    shape, channels = probe_shape(window_path(spec["dataset_root"], seed, spec["observation_key"], days[0]))
    n_windows, n_his, n_nodes, n_channels = shape
    speed_shape = (len(days), n_windows, n_his, n_nodes)
    speed_path = tmp / spec["period"] / f"seed_{seed}" / "speed.f32"
    count_path = tmp / spec["period"] / f"seed_{seed}" / "count.u16"
    create_memmap(speed_path, np.float32, speed_shape)
    create_memmap(count_path, np.uint16, speed_shape)
    tasks = []
    for index, day in enumerate(days):
        tasks.append({
            "path": str(window_path(spec["dataset_root"], seed, spec["observation_key"], day)),
            "daily_path": str(traffic_observation_feature_path(
                spec["training_root"], spec["dataset_id"], seed, spec["observation_key"], day,
            )),
            "date": day,
            "day_index": index,
            "speed_path": str(speed_path),
            "count_path": str(count_path),
            "speed_shape": speed_shape,
            "count_shape": speed_shape,
            "day_shape": shape,
            "n_windows": n_windows,
            "n_his": n_his,
            "n_nodes": n_nodes,
            "chunk_windows": int(args.chunk_windows),
            "mean64": means.tolist(),
            "std64": stds.tolist(),
            "verify_thresholds": list(core.VERIFY_THRESHOLDS),
            "expected_channels": channels,
            "collect_daily_moments": seed == args.fit_seed,
        })
    log(f"scan {spec['period']} seed {seed}: {len(tasks)} days, workers={args.workers}")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(core._scan_day, task): task["date"] for task in tasks}
        for future in as_completed(futures):
            item = future.result()
            if not item.get("ok"):
                raise RuntimeError(f"{spec['period']} seed {seed} {futures[future]} failed\n{item.get('error')}")
            results.append(item)
    results.sort(key=lambda item: item["day_index"])
    for item in results:
        speed_hash = hash_memmap(str(speed_path), np.float32, speed_shape, item["day_index"])
        count_hash = hash_memmap(str(count_path), np.uint16, speed_shape, item["day_index"])
        if speed_hash != item["speed_sha256"] or count_hash != item["count_sha256"]:
            raise RuntimeError(f"memmap hash mismatch {spec['period']} seed {seed} {item['date']}")
    merged = {scope: {} for scope in core.SCOPES}
    for scope in core.SCOPES:
        for name, slot in HIST_INDEX.items():
            merged[scope][name] = core.merge_hists([item["hists"][scope][slot] for item in results])
    return {
        "shape": shape,
        "speed_path": str(speed_path),
        "count_path": str(count_path),
        "speed_shape": speed_shape,
        "hists": merged,
        "days": results,
        "n_windows_total": sum(item["n_windows"] for item in results),
        "speed_negative": sum(item["speed_negative"] for item in results),
        "speed_nan": sum(item["speed_nan"] for item in results),
    }


def hash_memmap(path, dtype, shape, day) -> str:
    return core.hash_memmap_day(path, dtype, shape, day)


def expected_counts(n_days: int, n_windows: int, n_his: int, n_nodes: int) -> dict[str, int]:
    return {
        "all_history_steps": n_days * n_windows * n_his * n_nodes,
        "last_observed_step": n_days * n_windows * n_nodes,
        "unique_road_time_bins": n_days * (n_windows + n_his - 1) * n_nodes,
    }


def fit_from_population(values: np.ndarray, weights: np.ndarray | None, published_mean: float, published_std: float) -> dict:
    if weights is None:
        population = np.asarray(values, dtype=np.float64).reshape(-1)
        quant = core.array_quantiles(population)
        xmin = float(population.min())
        xmax = float(population.max())
        n = int(population.size)
        total = float(population.sum())
        total_sq = float(np.dot(population, population))
        log_values = np.log1p(population)
        sqrt_values = np.sqrt(population)
        log_mean, log_std, log_clamped = core.fit_location_scale(log_values, None)
        sqrt_mean, sqrt_std, sqrt_clamped = core.fit_location_scale(sqrt_values, None)
        nonzero = population[population > 0]
    else:
        raw, weight = core.occupied_hist(np.asarray(weights))
        quant = core.weighted_quantiles(raw, weight)
        xmin = float(raw.min())
        xmax = float(raw.max())
        n = int(weight.sum())
        total = float(np.dot(weight, raw))
        total_sq = float(np.dot(weight, raw * raw))
        log_values = np.log1p(raw)
        sqrt_values = np.sqrt(raw)
        log_mean, log_std, log_clamped = core.fit_location_scale(log_values, weight)
        sqrt_mean, sqrt_std, sqrt_clamped = core.fit_location_scale(sqrt_values, weight)
        nonzero_weight = weight[raw > 0]
        nonzero_raw = raw[raw > 0]
        nonzero = None
    mean, std, variance, clamped = core.mean_std_formula(total, total_sq, n)
    median = quant[0.5]
    q25 = quant[0.25]
    q75 = quant[0.75]
    iqr = None if q25 is None or q75 is None else float(q75 - q25)
    if weights is None:
        nonzero_quant = core.array_quantiles(nonzero) if nonzero.size else {p: None for p in core.QUANTILE_PROBS}
    else:
        nonzero_quant = core.weighted_quantiles(nonzero_raw, nonzero_weight) if nonzero_weight.size else {p: None for p in core.QUANTILE_PROBS}
    specs = {
        "M0_raw": {"method": "M0_raw", "kind": "raw", "applicable": True, "reason": ""},
        "M1_existing_zscore": {
            "method": "M1_existing_zscore", "kind": "affine", "applicable": published_std > 0.0,
            "offset": published_mean, "scale": published_std, "reason": "published input scaler",
        },
    }
    if xmax > xmin:
        specs["M2_minmax"] = {
            "method": "M2_minmax", "kind": "affine", "applicable": True,
            "offset": xmin, "scale": xmax - xmin, "reason": "",
        }
    else:
        specs["M2_minmax"] = {"method": "M2_minmax", "kind": "affine", "applicable": False, "reason": "minmax_span_zero"}
    specs["M3_log1p_zscore"] = _scale_spec("M3_log1p_zscore", "log1p_affine", log_mean, log_std, log_clamped)
    specs["M4_sqrt_zscore"] = _scale_spec("M4_sqrt_zscore", "sqrt_affine", sqrt_mean, sqrt_std, sqrt_clamped)
    if iqr is not None and iqr > 0.0 and median is not None:
        specs["M5_robust"] = {
            "method": "M5_robust", "kind": "affine", "applicable": True,
            "offset": float(median), "scale": float(iqr), "reason": "",
        }
    else:
        specs["M5_robust"] = {"method": "M5_robust", "kind": "affine", "applicable": False, "reason": "iqr_zero"}
    log_min = float(np.log1p(xmin))
    log_max = float(np.log1p(xmax))
    if log_max > log_min:
        specs["M6_log1p_minmax"] = {
            "method": "M6_log1p_minmax", "kind": "log1p_affine", "applicable": True,
            "offset": log_min, "scale": log_max - log_min, "reason": "",
        }
    else:
        specs["M6_log1p_minmax"] = {
            "method": "M6_log1p_minmax", "kind": "log1p_affine", "applicable": False, "reason": "log1p_span_zero",
        }
    for spec in specs.values():
        low = xmin
        high = xmax
        integers = weights is not None
        spec["monotone"] = core.monotone_ok(spec, low, high, integers) if spec.get("applicable") else False
        spec["fit_min"] = xmin
        spec["fit_max"] = xmax
        spec["fit_n"] = n
        spec["fit_mean"] = mean
        spec["fit_std"] = std
        spec["fit_variance"] = variance
        spec["fit_variance_clamped"] = clamped
        spec["fit_median"] = median
        spec["fit_q25"] = q25
        spec["fit_q75"] = q75
        spec["fit_iqr"] = iqr
    alternative = {
        "note": "recorded only when robust scaling is unavailable; not used as a divisor",
        "p90_minus_p10": None if quant[0.9] is None or quant[0.1] is None else float(quant[0.9] - quant[0.1]),
        "nonzero_p75_minus_nonzero_p25": None,
    }
    if nonzero_quant[0.75] is not None and nonzero_quant[0.25] is not None:
        alternative["nonzero_p75_minus_nonzero_p25"] = float(nonzero_quant[0.75] - nonzero_quant[0.25])
    return {
        "n": n,
        "min": xmin,
        "max": xmax,
        "mean": mean,
        "std": std,
        "variance": variance,
        "variance_clamped": clamped,
        "median": median,
        "q25": q25,
        "q75": q75,
        "iqr": iqr,
        "published_mean": published_mean,
        "published_std": published_std,
        "recompute_mean_minus_published": mean - published_mean,
        "recompute_std_minus_published": std - published_std,
        "alternative_ranges_not_used_as_scale": alternative,
        "methods": specs,
    }


def _scale_spec(method: str, kind: str, mean: float, std: float, clamped: bool) -> dict:
    applicable = math.isfinite(mean) and math.isfinite(std) and std > 0.0
    return {
        "method": method,
        "kind": kind,
        "applicable": applicable,
        "offset": mean,
        "scale": std,
        "variance_clamped": clamped,
        "reason": "" if applicable else "nonpositive_std",
    }


def fit_period(spec: dict, scanned: dict, means: np.ndarray, stds: np.ndarray, fit_seed: int) -> dict:
    fit = scanned[fit_seed]
    n_windows, n_his, n_nodes, _channels = fit["shape"]
    fitted = {}
    for channel in core.CHANNELS:
        name = channel["name"]
        if name == "average_speed_raw":
            values = unique_speed(fit)
            weights = None
            moments = daily_speed_moments(fit)
            recomputed_mean, recomputed_std, _variance, _clamped = core.mean_std_formula(
                moments["speed_sum"], moments["speed_sumsq"], moments["n"],
            )
        elif channel["fit_scope"] == "unique_road_time_bins":
            values = fit["hists"]["unique_road_time_bins"][name]
            weights = values
            moments = daily_speed_moments(fit)
            recomputed_mean, recomputed_std, _variance, _clamped = core.mean_std_formula(
                moments["count_sum"], moments["count_sumsq"], moments["n"],
            )
        else:
            values = fit["hists"]["all_history_steps"][name]
            weights = values
            raw, weight = core.occupied_hist(values)
            recomputed_mean, recomputed_std, _variance, _clamped = core.mean_std_formula(
                float(np.dot(weight, raw)), float(np.dot(weight, raw * raw)), int(weight.sum()),
            )
        index = channel["index"]
        payload = fit_from_population(values, weights, float(means[index]), float(stds[index]))
        payload["recomputed_from_daily_or_hist_mean"] = recomputed_mean
        payload["recomputed_from_daily_or_hist_std"] = recomputed_std
        payload["fit_scope"] = channel["fit_scope"]
        payload["channel"] = name
        fitted[name] = payload
        mean_gap = abs(recomputed_mean - float(means[index]))
        std_gap = abs(recomputed_std - float(stds[index]))
        limit = 1e-6 if name == "average_speed_raw" else 1e-8
        if mean_gap > limit or std_gap > limit:
            raise RuntimeError(
                f"{spec['period']} {name} recomputed scaler mean/std gap {mean_gap} {std_gap} exceeds {limit}"
            )
    return fitted


def daily_speed_moments(fit: dict) -> dict:
    ordered = sorted(fit["days"], key=lambda item: item["day_index"])
    speed_sum = speed_sq = count_sum = count_sq = 0.0
    n = 0
    for item in ordered:
        moment = item["daily_moment"]
        if moment is None:
            raise RuntimeError("missing daily moments on the fit seed")
        speed_sum += moment["speed_sum"]
        speed_sq += moment["speed_sumsq"]
        count_sum += moment["count_sum"]
        count_sq += moment["count_sumsq"]
        n += moment["n"]
    return {"speed_sum": speed_sum, "speed_sumsq": speed_sq, "count_sum": count_sum, "count_sumsq": count_sq, "n": n}


def unique_speed(fit: dict) -> np.ndarray:
    array = np.memmap(fit["speed_path"], dtype=np.float32, mode="r", shape=tuple(fit["speed_shape"]))
    head = np.asarray(array[:, :, 0, :], dtype=np.float64)
    tail = np.asarray(array[:, -1, 1:, :], dtype=np.float64)
    del array
    return np.concatenate([head, tail], axis=1).reshape(-1)


def empty_numeric_row() -> dict:
    row = {
        "n": None, "n_finite": None, "n_nan": None, "n_inf": None, "n_negative_raw": None,
        "minimum": None, "maximum": None, "mean": None, "std": None, "variance": None, "rms": None,
        "median": None, "iqr": None, "skewness": None, "excess_kurtosis": None,
        "n_at_min": None, "n_at_max": None,
        "frac_lt_0": None, "frac_gt_1": None, "frac_lowest_5pct_range": None,
        "zero_mapped": None, "dist_0_1": None, "dist_1_2": None, "dist_2_5": None,
        "zero_n": None, "zero_fraction": None, "nonzero_n": None, "nonzero_fraction": None,
        "nonzero_mean": None, "nonzero_std": None, "nonzero_rms": None,
        "nonzero_min": None, "nonzero_max": None,
        "nonzero_p50": None, "nonzero_p90": None, "nonzero_p95": None, "nonzero_p99": None,
        "frac_nonzero_lt_0_05": None,
    }
    for name in core.QUANTILE_NAMES:
        row[name] = None
    for threshold in core.ABS_THRESHOLDS:
        token = str(threshold).replace(".", "_")
        row[f"abs_gt_{token}_n"] = None
        row[f"abs_gt_{token}_fraction"] = None
        row[f"diagnostic_abs_gt_{token}_n"] = None
        row[f"diagnostic_abs_gt_{token}_fraction"] = None
    for _fraction, token in TAIL_FIELDS:
        row[f"var_share_abs_top_{token}"] = None
    for _fraction, token in RAW_TAIL_FIELDS:
        row[f"var_share_raw_top_{token}"] = None
    return row


def _assign_quantiles(row: dict, quant: dict, prefix: str = "") -> None:
    for name, prob in zip(core.QUANTILE_NAMES, core.QUANTILE_PROBS):
        row[f"{prefix}{name}"] = quant.get(float(prob))


def _assign_thresholds(row: dict, counts: dict | None, prefix: str) -> None:
    if counts is None:
        return
    for threshold, (number, fraction) in counts.items():
        token = threshold_token(float(threshold))
        row[f"{prefix}{token}_n"] = number
        row[f"{prefix}{token}_fraction"] = fraction


def threshold_token(threshold: float) -> str:
    token = format(float(threshold), "g").replace(".", "_")
    return token


def weighted_abs_counts(values: np.ndarray, weights: np.ndarray, thresholds) -> dict:
    n = int(weights.sum())
    magnitude = np.abs(values)
    out = {}
    for threshold in thresholds:
        number = int(weights[magnitude > threshold].sum())
        out[float(threshold)] = (number, number / n if n else None)
    return out


def weighted_diagnostic(values: np.ndarray, weights: np.ndarray, mean: float, std: float | None) -> dict | None:
    if std is None or not math.isfinite(std) or std <= 0.0:
        return None
    n = int(weights.sum())
    deviation = np.abs(values - mean)
    out = {}
    for threshold in core.ABS_THRESHOLDS:
        number = int(weights[deviation > threshold * std].sum())
        out[float(threshold)] = (number, number / n if n else None)
    return out


def share_map(rows: list[dict], fields) -> dict[str, float | None]:
    found = {float(item["nominal_fraction"]): item.get("variance_share") for item in rows}
    return {token: found.get(float(fraction)) for fraction, token in fields}


def summarize_weighted(raw: np.ndarray, weight: np.ndarray, spec: dict, meta: dict) -> tuple[dict, list, list, list]:
    row = empty_numeric_row()
    row.update(meta)
    row["status"] = "ok" if spec.get("applicable") else "not_applicable"
    row["status_reason"] = spec.get("reason", "")
    row["diagnostic_status"] = "not_applicable" if not spec.get("applicable") else "not_requested"
    row["computation"] = "exact_integer_histogram"
    n_raw = int(weight.sum())
    row["n"] = n_raw
    row["n_negative_raw"] = 0
    row["n_nan"] = 0
    row["n_inf"] = 0
    if not spec.get("applicable"):
        return row, [], [], []
    z = core.transform_values(raw, spec)
    finite = np.isfinite(z)
    row["n_nan"] = int(weight[~finite].sum()) if np.any(~finite) else 0
    row["n_inf"] = 0
    if not finite.all():
        raw = raw[finite]
        z = z[finite]
        weight = weight[finite]
        row["status"] = "partial_nonfinite"
    if weight.sum() == 0:
        row["status"] = "no_finite_values"
        return row, [], [], []
    moments = core.weighted_moments(z, weight)
    quant = core.weighted_quantiles(z, weight)
    skew, excess = core.population_shape(moments["m2"], moments["m3"], moments["m4"])
    row.update({
        "n_finite": moments["n"],
        "minimum": moments["minimum"],
        "maximum": moments["maximum"],
        "mean": moments["mean"],
        "std": None if moments["m2"] is None else math.sqrt(moments["m2"]) if moments["m2"] >= 0 else None,
        "variance": moments["m2"],
        "rms": moments["rms"],
        "skewness": skew,
        "excess_kurtosis": excess,
        "n_at_min": int(weight[z == moments["minimum"]].sum()),
        "n_at_max": int(weight[z == moments["maximum"]].sum()),
    })
    _assign_quantiles(row, quant)
    row["median"] = quant[0.5]
    row["iqr"] = None if quant[0.25] is None or quant[0.75] is None else quant[0.75] - quant[0.25]
    _assign_thresholds(row, weighted_abs_counts(z, weight, core.ABS_THRESHOLDS), "abs_gt_")
    diagnostic = weighted_diagnostic(z, weight, moments["mean"], row["std"]) if meta["method"] in core.DIAGNOSTIC_METHODS else None
    row["diagnostic_status"] = "ok" if diagnostic is not None else (
        "undefined_zero_variance" if meta["method"] in core.DIAGNOSTIC_METHODS else "not_requested"
    )
    _assign_thresholds(row, diagnostic, "diagnostic_abs_gt_")
    n = int(weight.sum())
    row["frac_lt_0"] = int(weight[z < 0].sum()) / n
    row["frac_gt_1"] = int(weight[z > 1].sum()) / n
    span = moments["maximum"] - moments["minimum"]
    if span > 0:
        row["frac_lowest_5pct_range"] = int(weight[((z - moments["minimum"]) / span) < 0.05].sum()) / n
    dev2 = (z - moments["mean"]) ** 2
    central = core.weighted_variance_shares(dev2, dev2, weight, core.TAIL_FRACTIONS)
    raw_top = core.weighted_variance_shares(raw, dev2, weight, core.RAW_TAIL_FRACTIONS)
    for token, value in share_map(central, TAIL_FIELDS).items():
        row[f"var_share_abs_top_{token}"] = value
    for token, value in share_map(raw_top, RAW_TAIL_FIELDS).items():
        row[f"var_share_raw_top_{token}"] = value
    mapped = {float(point): float(core.transform_values(np.asarray([point], dtype=np.float64), spec)[0]) for point in (0, 1, 2, 5)}
    row["zero_mapped"] = mapped[0.0]
    row["dist_0_1"] = abs(mapped[1.0] - mapped[0.0])
    row["dist_1_2"] = abs(mapped[2.0] - mapped[1.0])
    row["dist_2_5"] = abs(mapped[5.0] - mapped[2.0])
    zero = weight[raw == 0]
    positive = raw > 0
    row["zero_n"] = int(zero.sum()) if zero.size else 0
    row["zero_fraction"] = row["zero_n"] / n_raw if n_raw else None
    row["nonzero_n"] = int(weight[positive].sum()) if np.any(positive) else 0
    row["nonzero_fraction"] = row["nonzero_n"] / n_raw if n_raw else None
    if row["nonzero_n"]:
        nz_moments = core.weighted_moments(z[positive], weight[positive])
        nz_quant = core.weighted_quantiles(z[positive], weight[positive])
        row["nonzero_mean"] = nz_moments["mean"]
        row["nonzero_std"] = None if not nz_moments["m2"] and nz_moments["m2"] != 0 else (
            None if nz_moments["m2"] is None or nz_moments["m2"] < 0 else math.sqrt(nz_moments["m2"])
        )
        row["nonzero_rms"] = nz_moments["rms"]
        row["nonzero_min"] = nz_moments["minimum"]
        row["nonzero_max"] = nz_moments["maximum"]
        row["nonzero_p50"] = nz_quant[0.5]
        row["nonzero_p90"] = nz_quant[0.9]
        row["nonzero_p95"] = nz_quant[0.95]
        row["nonzero_p99"] = nz_quant[0.99]
        row["frac_nonzero_lt_0_05"] = int(weight[positive][z[positive] < 0.05].sum()) / row["nonzero_n"]
    groups = group_rows_weighted(meta, raw, z, weight, n_raw)
    extremes = extreme_rows_from_summary(row)
    tails = tail_rows(meta, central, raw_top)
    return row, groups, extremes, tails


def group_rows_weighted(meta, raw, z, weight, n_raw) -> list[dict]:
    rows = []
    masks = {
        "raw_eq_0": raw == 0,
        "raw_gt_0": raw > 0,
        "raw_lt_0": raw < 0,
    }
    for label, mask in masks.items():
        if not np.any(mask):
            rows.append({**meta, "group": label, "status": "empty", "n": 0, "fraction": 0.0})
            continue
        moments = core.weighted_moments(z[mask], weight[mask])
        quant = core.weighted_quantiles(z[mask], weight[mask])
        skew, excess = core.population_shape(moments["m2"], moments["m3"], moments["m4"])
        item = {
            **meta,
            "group": label,
            "status": "ok" if moments["m2"] not in (0, 0.0) else "zero_variance",
            "n": moments["n"],
            "fraction": moments["n"] / n_raw if n_raw else None,
            "mean": moments["mean"],
            "std": None if moments["m2"] in (None, 0, 0.0) else math.sqrt(moments["m2"]),
            "rms": moments["rms"],
            "minimum": moments["minimum"],
            "maximum": moments["maximum"],
            "skewness": skew,
            "excess_kurtosis": excess,
            "zero_mapped_value": float(z[raw == 0][0]) if np.any(raw == 0) else None,
        }
        if moments["m2"] in (0, 0.0):
            item["std"] = 0.0
            item["skewness"] = None
            item["excess_kurtosis"] = None
            item["status"] = "zero_variance"
        _assign_quantiles(item, quant)
        rows.append(item)
    return rows


def extreme_rows_from_summary(row: dict) -> list[dict]:
    rows = []
    for basis, prefix, status_key in (
        ("transformed_value", "abs_gt_", None),
        ("diagnostic_standardized", "diagnostic_abs_gt_", "diagnostic_status"),
    ):
        status = row.get("status")
        if status_key:
            status = row.get(status_key)
        for threshold in core.ABS_THRESHOLDS:
            token = threshold_token(threshold)
            rows.append({
                "period": row["period"], "sampling_seed": row["sampling_seed"], "scope": row["scope"],
                "channel": row["channel"], "method": row["method"], "subset": "all",
                "basis": basis, "threshold": threshold,
                "n_exceed": row.get(f"{prefix}{token}_n"),
                "fraction": row.get(f"{prefix}{token}_fraction"),
                "n": row.get("n_finite"),
                "status": status,
            })
    return rows


def tail_rows(meta: dict, central: list[dict], raw_top: list[dict]) -> list[dict]:
    rows = []
    for criterion, items in (("abs_central_deviation", central), ("highest_raw_value", raw_top)):
        for item in items:
            rows.append({**meta, "criterion": criterion, **item})
    return rows


def summarize_discrete(period, seed, scope, channel, hist, spec, parameter_id) -> tuple[dict, list, list, list]:
    raw, weight = core.occupied_hist(hist)
    meta = {
        "period": period,
        "sampling_seed": seed,
        "scope": scope,
        "channel": channel,
        "method": spec["method"],
        "fit_scope": spec.get("fit_scope"),
        "fit_seed": spec.get("fit_seed"),
        "parameter_id": parameter_id,
        "method_label": core.METHOD_LABEL[spec["method"]],
    }
    return summarize_weighted(raw, weight, spec, meta)


def array_abs_counts(values: np.ndarray) -> dict:
    n = int(values.size)
    magnitude = np.abs(values)
    out = {}
    for threshold in core.ABS_THRESHOLDS:
        number = int(np.count_nonzero(magnitude > threshold))
        out[float(threshold)] = (number, number / n if n else None)
    return out


def array_diagnostic(values: np.ndarray, mean: float, std: float | None) -> dict | None:
    if std is None or not math.isfinite(std) or std <= 0.0:
        return None
    n = int(values.size)
    deviation = np.abs(values - mean)
    out = {}
    for threshold in core.ABS_THRESHOLDS:
        number = int(np.count_nonzero(deviation > threshold * std))
        out[float(threshold)] = (number, number / n if n else None)
    return out


def summarize_array(raw: np.ndarray, spec: dict, meta: dict) -> tuple[dict, list, list, list]:
    row = empty_numeric_row()
    row.update(meta)
    row["computation"] = "exact_float64_full_array"
    row["n"] = int(raw.size)
    row["n_negative_raw"] = int(np.count_nonzero(raw < 0))
    row["n_inf"] = int(np.count_nonzero(np.isinf(raw)))
    row["status"] = "ok" if spec.get("applicable") else "not_applicable"
    row["status_reason"] = spec.get("reason", "")
    row["diagnostic_status"] = "not_applicable" if not spec.get("applicable") else "not_requested"
    if not spec.get("applicable"):
        return row, [], [], []
    z = core.transform_values(raw, spec)
    finite = np.isfinite(z)
    row["n_nan"] = int(np.count_nonzero(~finite))
    row["n_finite"] = int(np.count_nonzero(finite))
    if not finite.all():
        raw = raw[finite]
        z = z[finite]
        row["status"] = "partial_nonfinite"
    if z.size == 0:
        row["status"] = "no_finite_values"
        return row, [], [], []
    moments = core.array_moments(z)
    probs = np.unique(np.concatenate([np.asarray(core.QUANTILE_PROBS), core.PLOT_PROBS]))
    estimated = np.quantile(z, probs, method="linear")
    quant = {float(prob): float(value) for prob, value in zip(probs, estimated)}
    skew, excess = core.population_shape(moments["m2"], moments["m3"], moments["m4"])
    std = None if moments["m2"] is None or moments["m2"] < 0 else math.sqrt(moments["m2"])
    row.update({
        "minimum": moments["minimum"], "maximum": moments["maximum"], "mean": moments["mean"],
        "std": std, "variance": moments["m2"], "rms": moments["rms"],
        "skewness": skew, "excess_kurtosis": excess,
        "n_at_min": int(np.count_nonzero(z == moments["minimum"])),
        "n_at_max": int(np.count_nonzero(z == moments["maximum"])),
    })
    _assign_quantiles(row, quant)
    row["median"] = quant[0.5]
    row["iqr"] = quant[0.75] - quant[0.25]
    _assign_thresholds(row, array_abs_counts(z), "abs_gt_")
    diagnostic = array_diagnostic(z, moments["mean"], std) if meta["method"] in core.DIAGNOSTIC_METHODS else None
    row["diagnostic_status"] = "ok" if diagnostic is not None else (
        "undefined_zero_variance" if meta["method"] in core.DIAGNOSTIC_METHODS else "not_requested"
    )
    _assign_thresholds(row, diagnostic, "diagnostic_abs_gt_")
    row["frac_lt_0"] = float(np.mean(z < 0))
    row["frac_gt_1"] = float(np.mean(z > 1))
    span = moments["maximum"] - moments["minimum"]
    if span > 0:
        row["frac_lowest_5pct_range"] = float(np.mean(((z - moments["minimum"]) / span) < 0.05))
    central, raw_top = core.array_variance_shares(z, moments["mean"], core.TAIL_FRACTIONS, raw)
    for token, value in share_map(central, TAIL_FIELDS).items():
        row[f"var_share_abs_top_{token}"] = value
    for token, value in share_map(raw_top, RAW_TAIL_FIELDS).items():
        row[f"var_share_raw_top_{token}"] = value
    mapped = core.transform_values(np.asarray([0.0, 1.0, 2.0, 5.0]), spec)
    row["zero_mapped"] = float(mapped[0])
    row["dist_0_1"] = abs(float(mapped[1] - mapped[0]))
    row["dist_1_2"] = abs(float(mapped[2] - mapped[1]))
    row["dist_2_5"] = abs(float(mapped[3] - mapped[2]))
    zero = raw == 0
    positive = raw > 0
    row["zero_n"] = int(np.count_nonzero(zero))
    row["zero_fraction"] = row["zero_n"] / row["n"]
    row["nonzero_n"] = int(np.count_nonzero(positive))
    row["nonzero_fraction"] = row["nonzero_n"] / row["n"]
    curve = (probs, estimated)
    nz_curve = None
    if row["nonzero_n"]:
        nz = z[positive]
        nz_moments = core.array_moments(nz)
        nz_quant = core.array_quantiles(nz)
        row["nonzero_mean"] = nz_moments["mean"]
        row["nonzero_std"] = 0.0 if nz_moments["m2"] == 0 else (
            None if nz_moments["m2"] is None or nz_moments["m2"] < 0 else math.sqrt(nz_moments["m2"])
        )
        row["nonzero_rms"] = nz_moments["rms"]
        row["nonzero_min"] = nz_moments["minimum"]
        row["nonzero_max"] = nz_moments["maximum"]
        row["nonzero_p50"] = nz_quant[0.5]
        row["nonzero_p90"] = nz_quant[0.9]
        row["nonzero_p95"] = nz_quant[0.95]
        row["nonzero_p99"] = nz_quant[0.99]
        row["frac_nonzero_lt_0_05"] = float(np.mean(nz < 0.05))
        nz_curve = np.quantile(nz, core.PLOT_PROBS, method="linear")
    groups = [
        array_group_labeled(meta, "raw_eq_0", z, zero, row["n"]),
        array_group_labeled(meta, "raw_gt_0", z, positive, row["n"]),
        array_group_labeled(meta, "raw_lt_0", z, raw < 0, row["n"]),
    ]
    return row, groups, extreme_rows_from_summary(row), tail_rows(meta, central, raw_top), curve, nz_curve


def array_group_labeled(meta, label, z, mask, n_raw) -> dict:
    number = int(np.count_nonzero(mask))
    if number == 0:
        return {**meta, "group": label, "status": "empty", "n": 0, "fraction": 0.0}
    values = z[mask]
    moments = core.array_moments(values)
    quant = core.array_quantiles(values)
    skew, excess = core.population_shape(moments["m2"], moments["m3"], moments["m4"])
    std = 0.0 if moments["m2"] == 0 else (None if moments["m2"] is None or moments["m2"] < 0 else math.sqrt(moments["m2"]))
    item = {
        **meta, "group": label,
        "status": "zero_variance" if std == 0 else "ok",
        "n": number, "fraction": number / n_raw if n_raw else None,
        "mean": moments["mean"], "std": std, "rms": moments["rms"],
        "minimum": moments["minimum"], "maximum": moments["maximum"],
        "skewness": None if std == 0 else skew,
        "excess_kurtosis": None if std == 0 else excess,
    }
    _assign_quantiles(item, quant)
    return item


def load_scope(speed_path, count_path, shape, scope: str) -> tuple[np.ndarray, np.ndarray]:
    speed = np.memmap(speed_path, dtype=np.float32, mode="r", shape=tuple(shape))
    count = np.memmap(count_path, dtype=np.uint16, mode="r", shape=tuple(shape))
    if scope == "all_history_steps":
        speed_out = np.asarray(speed, dtype=np.float64).reshape(-1)
        count_out = np.asarray(count, dtype=np.float64).reshape(-1)
    elif scope == "last_observed_step":
        speed_out = np.asarray(speed[:, :, -1, :], dtype=np.float64).reshape(-1)
        count_out = np.asarray(count[:, :, -1, :], dtype=np.float64).reshape(-1)
    elif scope == "unique_road_time_bins":
        speed_out = np.concatenate([
            np.asarray(speed[:, :, 0, :], dtype=np.float64),
            np.asarray(speed[:, -1, 1:, :], dtype=np.float64),
        ], axis=1).reshape(-1)
        count_out = np.concatenate([
            np.asarray(count[:, :, 0, :], dtype=np.float64),
            np.asarray(count[:, -1, 1:, :], dtype=np.float64),
        ], axis=1).reshape(-1)
    else:
        raise KeyError(scope)
    del speed, count
    return speed_out, count_out


def average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="quicksort")
    ordered = values[order]
    change = np.empty(ordered.size, dtype=bool)
    change[0] = True
    change[1:] = ordered[1:] != ordered[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty(starts.size, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = ordered.size
    average = 0.5 * (starts + ends - 1)
    sorted_ranks = average[np.cumsum(change) - 1]
    out = np.empty(ordered.size, dtype=np.float64)
    out[order] = sorted_ranks
    return out


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    x = x - x.mean()
    y = y - y.mean()
    denom = math.sqrt(float(np.dot(x, x) * np.dot(y, y)))
    if not math.isfinite(denom) or denom == 0.0:
        return None
    return float(np.dot(x, y) / denom)


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or np.min(x) == np.max(x) or np.min(y) == np.max(y):
        return None
    return pearson(average_rank(x), average_rank(y))


def display_hist(values: np.ndarray, lo: float | None, hi: float | None) -> dict:
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or lo is None or hi is None:
        return {"edges": [0.0, 1.0], "counts": [0], "overflow": 0, "underflow": 0, "n": int(finite.size)}
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(float(lo), float(hi), 81)
    counts, edges = np.histogram(finite, bins=edges)
    return {
        "edges": edges.tolist(),
        "counts": counts.astype(np.int64).tolist(),
        "overflow": int(np.count_nonzero(finite > hi)),
        "underflow": int(np.count_nonzero(finite < lo)),
        "n": int(finite.size),
    }


def joint_record(meta: dict, subset: str, zs, zc, spearman_value, count_threshold) -> dict:
    n = int(zs.size)
    den = zs * zs + zc * zc
    valid = den > 0.0
    n_valid = int(np.count_nonzero(valid))
    row = {
        **meta,
        "subset": subset,
        "count_threshold": count_threshold,
        "n": n,
        "n_denominator_zero": n - n_valid,
        "status": "ok",
        "rms_speed": float(math.sqrt(np.mean(zs * zs))) if n else None,
        "rms_count": float(math.sqrt(np.mean(zc * zc))) if n else None,
        "pearson": None if np.min(zs) == np.max(zs) or np.min(zc) == np.max(zc) else pearson(zs, zc),
        "spearman": None if np.min(zs) == np.max(zs) or np.min(zc) == np.max(zc) else spearman_value,
        "spearman_note": "invariant under strictly increasing marginal transforms; computed on the raw pair and copied",
    }
    if n == 0:
        row["status"] = "empty"
        return row
    abs_s = np.abs(zs)
    abs_c = np.abs(zc)
    for label, values in (("speed", abs_s), ("count", abs_c)):
        quant = core.array_quantiles(values, (0.5, 0.9, 0.95, 0.99, 0.999))
        row[f"abs_{label}_p50"] = quant[0.5]
        row[f"abs_{label}_p90"] = quant[0.9]
        row[f"abs_{label}_p95"] = quant[0.95]
        row[f"abs_{label}_p99"] = quant[0.99]
        row[f"abs_{label}_p99_9"] = quant[0.999]
    gap = np.abs(abs_s - abs_c)
    gap_q = core.array_quantiles(gap, (0.5, 0.9, 0.99))
    row["abs_diff_mean"] = float(gap.mean())
    row["abs_diff_p50"] = gap_q[0.5]
    row["abs_diff_p90"] = gap_q[0.9]
    row["abs_diff_p99"] = gap_q[0.99]
    larger = np.maximum(abs_s, abs_c)
    smaller = np.minimum(abs_s, abs_c)
    for factor in (2.0, 5.0, 10.0):
        exceed = valid & (larger > factor * smaller)
        token = str(int(factor))
        row[f"ratio_gt_{token}_n"] = int(np.count_nonzero(exceed))
        row[f"ratio_gt_{token}_fraction_of_defined"] = (
            row[f"ratio_gt_{token}_n"] / n_valid if n_valid else None
        )
        row[f"ratio_gt_{token}_fraction_of_all"] = row[f"ratio_gt_{token}_n"] / n
    if n_valid:
        rc = (zc[valid] ** 2) / den[valid]
        row["power_share_count_mean"] = float(rc.mean())
        row["power_share_count_p50"] = float(np.quantile(rc, 0.5, method="linear"))
        row["global_energy_share_count"] = float((zc[valid] ** 2).sum() / den[valid].sum())
        row["power_share_status"] = "ok"
    else:
        row["power_share_count_mean"] = None
        row["power_share_count_p50"] = None
        row["global_energy_share_count"] = None
        row["power_share_status"] = "undefined_all_denominators_zero"
    return row


def missing_record(meta, label, mask, zs, zc, n_raw) -> dict:
    number = int(np.count_nonzero(mask))
    row = {**meta, "category": label, "n": number, "fraction": number / n_raw if n_raw else None, "status": "empty" if number == 0 else "ok"}
    if number == 0:
        return row
    for prefix, values in (("speed", zs[mask]), ("count", zc[mask])):
        moments = core.array_moments(values)
        std = 0.0 if moments["m2"] == 0 else (None if moments["m2"] is None or moments["m2"] < 0 else math.sqrt(moments["m2"]))
        row[f"{prefix}_mean"] = moments["mean"]
        row[f"{prefix}_std"] = std
        row[f"{prefix}_rms"] = moments["rms"]
        row[f"{prefix}_min"] = moments["minimum"]
        row[f"{prefix}_max"] = moments["maximum"]
        row[f"{prefix}_status"] = "zero_variance" if std == 0 else "ok"
    return row


def analyze_seed(task: dict) -> dict:
    try:
        started = time.perf_counter()
        summaries, groups, extremes, tails = [], [], [], []
        joints, missing, plots = [], [], {"hist": {}, "curve": {}, "joint": {}}
        unobserved_speed_violations = 0
        for scope in task["scopes"]:
            speed, count = load_scope(task["speed_path"], task["count_path"], task["speed_shape"], scope)
            if np.count_nonzero((count == 0) & (speed != 0)):
                unobserved_speed_violations += int(np.count_nonzero((count == 0) & (speed != 0)))
            count_hist = np.bincount(count.astype(np.int64))
            count_raw, count_weight = core.occupied_hist(count_hist)
            count_quant = core.weighted_quantiles(count_raw, count_weight, (0.9, 0.99))
            p90 = float(count_quant[0.9])
            p99 = float(count_quant[0.99])
            subset_masks = {
                "all": np.ones(speed.size, dtype=bool),
                "count_eq_0": count == 0,
                "count_gt_0": count > 0,
                "count_ge_p90": count >= p90,
                "count_ge_p99": count >= p99,
            }
            spearman_cache = {}
            for subset, mask in subset_masks.items():
                if int(np.count_nonzero(mask)) == 0:
                    spearman_cache[subset] = None
                    continue
                spearman_cache[subset] = spearman(speed[mask], count[mask])
            meta_base = {
                "period": task["period"], "sampling_seed": task["seed"], "scope": scope,
                "fit_seed": task["fit_seed"], "parameter_id": task["parameter_id"],
            }
            speed_spec_list = task["methods"]["average_speed_raw"]
            count_spec_list = task["methods"]["speed_observation_count"]
            for method in task["method_order"]:
                speed_spec = speed_spec_list[method]
                count_spec = count_spec_list[method]
                meta = {**meta_base, "channel": "average_speed_raw", "method": method,
                        "fit_scope": speed_spec.get("fit_scope"), "method_label": core.METHOD_LABEL[method]}
                if speed_spec.get("applicable"):
                    summary, group_rows, extreme_rows, tail_detail, curve, nz_curve = summarize_array(speed, speed_spec, meta)
                    plots["curve"][(scope, method, "all")] = (curve[0].tolist(), curve[1].tolist())
                    if nz_curve is not None:
                        plots["curve"][(scope, method, "nonzero")] = (core.PLOT_PROBS.tolist(), np.asarray(nz_curve).tolist())
                    zs = core.transform_values(speed, speed_spec)
                    plots["hist"][(scope, method, "all")] = display_hist(zs, summary.get("p0_1"), summary.get("p99_5"))
                    plots["hist"][(scope, method, "nonzero")] = display_hist(
                        zs[speed > 0] if np.any(speed > 0) else zs[:0], summary.get("nonzero_min"), summary.get("nonzero_p99"),
                    )
                else:
                    summary, group_rows, extreme_rows, tail_detail = summarize_array(speed, speed_spec, meta)[:4]
                    zs = np.full(speed.shape, np.nan)
                summaries.append(summary)
                groups.extend(group_rows)
                extremes.extend(extreme_rows)
                tails.extend(tail_detail)
                zc = core.transform_values(count, count_spec) if count_spec.get("applicable") else np.full(count.shape, np.nan)
                joint_meta = {**meta_base, "method": method, "method_label": core.METHOD_LABEL[method]}
                if speed_spec.get("applicable") and count_spec.get("applicable"):
                    for subset, mask in subset_masks.items():
                        threshold = {"count_ge_p90": p90, "count_ge_p99": p99}.get(subset)
                        joints.append(joint_record(
                            joint_meta, subset, zs[mask], zc[mask], spearman_cache[subset], threshold,
                        ))
                    if method in {"M0_raw", "M1_existing_zscore", "M3_log1p_zscore", "M4_sqrt_zscore"} and scope in {"all_history_steps", "last_observed_step"}:
                        count_z_grid = core.transform_values(count_raw, count_spec)
                        count_z_quant = core.weighted_quantiles(count_z_grid, count_weight, (0.001, 0.995))
                        speed_edges = np.linspace(float(summary.get("p0_1")), float(summary.get("p99_5")), 61)
                        count_edges = np.linspace(float(count_z_quant[0.001]), float(count_z_quant[0.995]), 61)
                        if speed_edges[-1] <= speed_edges[0]:
                            speed_edges = np.asarray([float(zs.min()), float(zs.max()) + 1.0])
                        if count_edges[-1] <= count_edges[0]:
                            count_edges = np.asarray([float(zc.min()), float(zc.max()) + 1.0])
                        counts, xedges, yedges = np.histogram2d(zs, zc, bins=[speed_edges, count_edges])
                        plots["joint"][(scope, method)] = {
                            "xedges": xedges.tolist(), "yedges": yedges.tolist(), "counts": counts.astype(np.int64).tolist(),
                        }
                if speed_spec.get("applicable") and count_spec.get("applicable"):
                    for label, mask in (
                        ("count_eq_0_unobserved", count == 0),
                        ("count_gt_0_speed_eq_0", (count > 0) & (speed == 0)),
                        ("count_gt_0_speed_gt_0", (count > 0) & (speed > 0)),
                    ):
                        missing.append(missing_record(joint_meta, label, mask, zs, zc, speed.size))
            expected = np.asarray(task["count_hists"][scope], dtype=np.int64)
            width = max(expected.size, count_hist.size)
            left = np.zeros(width, dtype=np.int64)
            right = np.zeros(width, dtype=np.int64)
            left[: expected.size] = expected
            right[: count_hist.size] = count_hist
            if not np.array_equal(left, right):
                raise RuntimeError(f"count histogram mismatch {task['period']} seed {task['seed']} {scope}")
            del speed, count
        log(f"analyzed {task['period']} seed {task['seed']} in {time.perf_counter() - started:.1f}s")
        return {
            "ok": True, "summaries": summaries, "groups": groups, "extremes": extremes, "tails": tails,
            "joints": joints, "missing": missing, "plots": plots,
            "unobserved_speed_violations": unobserved_speed_violations,
        }
    except Exception:
        return {"ok": False, "period": task.get("period"), "seed": task.get("seed"), "error": traceback.format_exc(limit=20)}


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def attach_fit_metadata(fitted: dict, fit_seed: int) -> tuple[str, dict]:
    serializable = {}
    for channel, payload in fitted.items():
        for spec in payload["methods"].values():
            spec["fit_scope"] = payload["fit_scope"]
            spec["fit_seed"] = fit_seed
            spec["channel"] = channel
        serializable[channel] = {
            "fit_scope": payload["fit_scope"],
            "fit_n": payload["n"],
            "fit_min": payload["min"],
            "fit_max": payload["max"],
            "recomputed_mean": payload["recomputed_from_daily_or_hist_mean"],
            "recomputed_std": payload["recomputed_from_daily_or_hist_std"],
            "published_mean": payload["published_mean"],
            "published_std": payload["published_std"],
            "methods": payload["methods"],
            "alternative_ranges_not_used_as_scale": payload["alternative_ranges_not_used_as_scale"],
        }
    serializable = to_builtin(serializable)
    return core.sha256_json(serializable), serializable


def verification_rows(period: str, seed: int, scanned: dict, means: np.ndarray, stds: np.ndarray, sources: list[str]) -> list[dict]:
    days = scanned["days"]
    n = sum(int(item["n_compare"]) for item in days)
    rows = []
    for index, channel in enumerate(core.CHANNELS):
        max32 = max(float(item["max_f32"][index]) for item in days)
        sum32 = sum(float(item["sum_f32"][index]) for item in days)
        max64 = max(float(item["max_f64"][index]) for item in days)
        sum64 = sum(float(item["sum_f64"][index]) for item in days)
        gt32 = np.sum([item["gt_f32"][index] for item in days], axis=0)
        gt64 = np.sum([item["gt_f64"][index] for item in days], axis=0)
        row = {
            "period": period,
            "sampling_seed": seed,
            "channel": channel["name"],
            "n": n,
            "scaler_mean": float(means[index]),
            "scaler_std": float(stds[index]),
            "scaler_source": sources[index],
            "max_abs_float32_reproduction": max32,
            "mean_abs_float32_reproduction": sum32 / n,
            "max_abs_float64_formula": max64,
            "mean_abs_float64_formula": sum64 / n,
            "inconsistent_definition": "float32 reproduction abs(stored x - generator formula) > 0",
        }
        for offset, threshold in enumerate(core.VERIFY_THRESHOLDS):
            token = format(float(threshold), ".0e").replace("+", "").replace("-", "m")
            row[f"float32_fraction_gt_{token}"] = float(gt32[offset]) / n
            row[f"float64_fraction_gt_{token}"] = float(gt64[offset]) / n
        rows.append(row)
    return rows


def reference_values(channel: str) -> tuple[int, ...]:
    if channel == "average_speed_raw":
        return core.SPEED_REFS
    if channel == "speed_observation_count":
        return core.COUNT_REFS
    return core.STATE_REFS


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    core.self_test()
    ranks = average_rank(np.asarray([0.0, 0.0, 0.0, 1.0, 5.0]))
    if not np.allclose(np.sort(ranks), [1, 1, 1, 3, 4]):
        raise RuntimeError(f"average rank self-check failed: {ranks}")
    if args.self_test_only:
        return
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiment_archive import RESULTS, cpu_root, scratch, require
    output = Path(args.output_dir).absolute() if args.output_dir else scratch(Path(__file__).resolve().parent.name)
    require(output.resolve() == output and output.is_relative_to(cpu_root() / RESULTS / ".audit-work"), output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    tmp = scratch("mstt_input_normalization_audit_tmp") / f"worker-{os.getpid()}-{time.time_ns()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        plan = dataset_plan(args)
        periods = [item["period"] for item in plan]
        log(f"periods={periods} seeds={args.analysis_seeds} workers={args.workers}")
        scanned = {}
        fitted = {}
        serial = {}
        parameter_ids = {}
        means_stds = {}
        verify = []
        summaries = []
        groups = []
        extremes = []
        tails = []
        joints = []
        missing = []
        plots = {}
        hists = {}
        violations = {}
        for spec in plan:
            period = spec["period"]
            means, stds, sources = published_scaler(spec)
            means_stds[period] = {"means": means, "stds": stds, "sources": sources}
            scanned[period] = {}
            for seed in args.analysis_seeds:
                scanned[period][seed] = scan_seed(spec, seed, args, tmp, means, stds)
                for day in scanned[period][seed]["days"]:
                    if float(day["daily_speed_max_abs"]) != 0.0 or int(day["daily_count_mismatch"]) != 0:
                        raise RuntimeError(
                            f"{period} seed {seed} {day['date']} window unique bins differ from daily "
                            f"speed_abs={day['daily_speed_max_abs']} count_mismatch={day['daily_count_mismatch']}"
                        )
                verify.extend(verification_rows(period, seed, scanned[period][seed], means, stds, sources))
                if max(row["max_abs_float32_reproduction"] for row in verify if row["period"] == period and row["sampling_seed"] == seed) > 1e-5:
                    raise RuntimeError(f"{period} seed {seed} float32 z-score does not reproduce stored x")
            fitted[period] = fit_period(spec, scanned[period], means, stds, args.fit_seed)
            parameter_ids[period], serial[period] = attach_fit_metadata(fitted[period], args.fit_seed)
            shape = scanned[period][args.fit_seed]["shape"]
            expected = expected_counts(len(spec["train_days"]), shape[0], shape[1], shape[2])
            hists[period] = {}
            for seed in args.analysis_seeds:
                hists[period][seed] = scanned[period][seed]["hists"]
                for scope, count in expected.items():
                    for name in HIST_INDEX:
                        got = int(scanned[period][seed]["hists"][scope][name].sum())
                        if got != count:
                            raise RuntimeError(f"{period} seed {seed} {scope} {name} n={got} expected {count}")
                for scope in args.scopes:
                    for channel in core.CHANNELS:
                        if channel["storage"] != "integer":
                            continue
                        if channel["name"] not in args.methods and False:
                            continue
                        for method in args.methods:
                            spec_method = fitted[period][channel["name"]]["methods"][method]
                            row, group_rows, extreme_rows, tail_rows_ = summarize_discrete(
                                period, seed, scope, channel["name"],
                                scanned[period][seed]["hists"][scope][channel["name"]],
                                spec_method, parameter_ids[period],
                            )
                            summaries.append(row)
                            groups.extend(group_rows)
                            extremes.extend(extreme_rows)
                            tails.extend(tail_rows_)
        tasks = []
        for spec in plan:
            period = spec["period"]
            for seed in args.analysis_seeds:
                tasks.append({
                    "period": period,
                    "seed": seed,
                    "fit_seed": args.fit_seed,
                    "scopes": list(args.scopes),
                    "method_order": list(args.methods),
                    "methods": {name: fitted[period][name]["methods"] for name in ("average_speed_raw", "speed_observation_count")},
                    "parameter_id": parameter_ids[period],
                    "speed_path": scanned[period][seed]["speed_path"],
                    "count_path": scanned[period][seed]["count_path"],
                    "speed_shape": scanned[period][seed]["speed_shape"],
                    "count_hists": {
                        scope: scanned[period][seed]["hists"][scope]["speed_observation_count"].tolist()
                        for scope in args.scopes
                    },
                })
        log(f"analyze {len(tasks)} seed-period jobs with {args.analyze_workers} workers")
        with ProcessPoolExecutor(max_workers=args.analyze_workers) as pool:
            futures = [pool.submit(analyze_seed, task) for task in tasks]
            for future in as_completed(futures):
                item = future.result()
                if not item.get("ok"):
                    raise RuntimeError(item.get("error"))
                summaries.extend(item["summaries"])
                groups.extend(item["groups"])
                extremes.extend(item["extremes"])
                tails.extend(item["tails"])
                joints.extend(item["joints"])
                missing.extend(item["missing"])
                plots.setdefault(item["summaries"][0]["period"], {})[item["summaries"][0]["sampling_seed"]] = item["plots"]
                violations[(item["summaries"][0]["period"], item["summaries"][0]["sampling_seed"])] = item["unobserved_speed_violations"]
        import audit_output
        audit_output.finalize(
            args=args, output=output, plan=plan, periods=periods, scanned=scanned, fitted=fitted,
            serial=serial, parameter_ids=parameter_ids, means_stds=means_stds, verify=verify,
            summaries=summaries, groups=groups, extremes=extremes, tails=tails, joints=joints,
            missing=missing, plots=plots, hists=hists, violations=violations, started=started,
            git_info=git_state(),
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
