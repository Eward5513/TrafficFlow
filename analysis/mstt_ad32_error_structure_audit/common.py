"""Shared definitions for the Adaptive32 error-structure audit.

Numbers stay in physical vehicle counts. Official WAPE is the repository
percent: 100 * sum(|error|) / sum(|truth|). A zero denominator is undefined.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

CODE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_error_structure_audit")
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
CHANNEL_INDEX = {name: index for index, name in enumerate(CHANNELS)}
FREQUENCIES = ("30min", "1h", "2h", "day")
SEEDS = (42, 43, 44, 45, 46)
CHECKPOINTS = ("best_by_inflow", "best_by_loss")
GROUPS = ("D", "A", "B")
EXPERIMENT = {
    "D": "state_aux_gate_adaptive32_projected_all_monitor",
    "A": "ad32_tsf_io_gate",
    "B": "ad32_joint_obs_lower_projection",
}
D_RUNS = {
    "variable_30min_p5_p15": "20261203T051221_6051f452",
    "variable_1h_p5_p15": "20261203T051221_2afe5701",
    "variable_2h_p5_p15": "20261203T051221_2e04b5d5",
    "variable_day_p5_p15": "20261203T051221_8b7a9dc1",
}
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
ATOL = 1e-4
SERIOUS_NEGATIVE = 1e-3
STD_FLOOR = 1e-8
LOW_SUPPORT = 2000
WAPE_SCALE = 100.0
EXACT_ATOL = 1e-4
PHYSICAL_FLAT = 1.0
PHYSICAL_MOVE = 5.0
CONCENTRATION_FRACTIONS = (0.001, 0.01, 0.05, 0.10, 0.20, 0.30, 0.50)
OBS_INFLOW_BINS = ("0", "1", "2", "3-4", "5-9", "10-19", ">=20")
PENETRATION_BINS = ("5-7.5%", "7.5-10%", "10-12.5%", "12.5-15%")
CORE_FIELDS = (
    "model_group", "experiment_id", "dataset_id", "frequency", "checkpoint_type",
    "channel", "split", "sampling_seed", "aggregation", "slice_type", "slice_name",
    "count", "sample_fraction", "mae", "rmse", "wape", "signed_error",
    "median_signed_error", "underestimate_ratio", "overestimate_ratio",
    "exact_match_ratio", "abs_error_contribution", "squared_error_contribution",
    "flow_contribution", "status", "low_support", "note",
)


def data_disk() -> Path:
    import sys

    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from data_root import data_root

    return data_root()


def audit_cache() -> Path:
    path = data_disk() / "xuancheng26" / "training_results_3s" / "audits" / "mstt_ad32_error_structure_audit"
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_root() -> Path:
    return data_disk() / "xuancheng26" / "training_results_3s" / "datasets"


def training_root() -> Path:
    return data_disk() / "xuancheng26" / "training_data_3s"


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return ""
        return format(number, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_float(value: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def base_row(**kwargs: Any) -> dict[str, Any]:
    row = {key: "" for key in CORE_FIELDS}
    row.update(kwargs)
    return row


def safe_wape(abs_error: np.ndarray, truth: np.ndarray) -> float | None:
    denom = float(np.abs(truth).sum())
    if denom <= 0.0:
        return None
    return WAPE_SCALE * float(abs_error.sum()) / denom


def metrics_from_flat(pred: np.ndarray, truth: np.ndarray) -> dict[str, float | None]:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    error = pred - truth
    absolute = np.abs(error)
    squared = error * error
    denom = float(np.abs(truth).sum())
    return {
        "count": int(truth.size),
        "mae": float(absolute.mean()) if truth.size else None,
        "rmse": float(np.sqrt(squared.mean())) if truth.size else None,
        "wape": (WAPE_SCALE * float(absolute.sum()) / denom) if denom > 0.0 else None,
        "signed_error": float(error.mean()) if truth.size else None,
        "median_signed_error": float(np.median(error)) if truth.size else None,
        "underestimate_ratio": float((error < -EXACT_ATOL).mean()) if truth.size else None,
        "overestimate_ratio": float((error > EXACT_ATOL).mean()) if truth.size else None,
        "exact_match_ratio": float((np.abs(error) <= EXACT_ATOL).mean()) if truth.size else None,
        "abs_sum": float(absolute.sum()),
        "sq_sum": float(squared.sum()),
        "flow_abs_sum": denom,
        "truth_sum": float(truth.sum()),
        "truth_sq_sum": float((truth * truth).sum()),
        "pred_sum": float(pred.sum()),
        "pred_sq_sum": float((pred * pred).sum()),
    }


def grouped_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    codes: np.ndarray,
    n_codes: int,
) -> list[dict[str, float | None]]:
    """One pass of bincount reductions. ``codes`` is flat and in ``0 .. n_codes-1``."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    error = pred - truth
    absolute = np.abs(error)
    total_abs = float(absolute.sum())
    total_sq = float((error * error).sum())
    total_flow = float(np.abs(truth).sum())
    count = np.bincount(codes, minlength=n_codes).astype(np.float64)
    sum_abs = np.bincount(codes, weights=absolute, minlength=n_codes)
    sum_sq = np.bincount(codes, weights=error * error, minlength=n_codes)
    sum_err = np.bincount(codes, weights=error, minlength=n_codes)
    sum_abs_truth = np.bincount(codes, weights=np.abs(truth), minlength=n_codes)
    sum_truth = np.bincount(codes, weights=truth, minlength=n_codes)
    under = np.bincount(codes, weights=(error < -EXACT_ATOL).astype(np.float64), minlength=n_codes)
    over = np.bincount(codes, weights=(error > EXACT_ATOL).astype(np.float64), minlength=n_codes)
    exact = np.bincount(codes, weights=(np.abs(error) <= EXACT_ATOL).astype(np.float64), minlength=n_codes)
    rows = []
    for index in range(n_codes):
        n = int(count[index])
        if n == 0:
            rows.append({"count": 0})
            continue
        denom = float(sum_abs_truth[index])
        rows.append(
            {
                "count": n,
                "mae": float(sum_abs[index] / n),
                "rmse": float(np.sqrt(sum_sq[index] / n)),
                "wape": (WAPE_SCALE * float(sum_abs[index]) / denom) if denom > 0.0 else None,
                "signed_error": float(sum_err[index] / n),
                "underestimate_ratio": float(under[index] / n),
                "overestimate_ratio": float(over[index] / n),
                "exact_match_ratio": float(exact[index] / n),
                "abs_error_contribution": float(sum_abs[index] / total_abs) if total_abs else None,
                "squared_error_contribution": float(sum_sq[index] / total_sq) if total_sq else None,
                "flow_contribution": float(sum_abs_truth[index] / total_flow) if total_flow else None,
                "abs_sum": float(sum_abs[index]),
                "sq_sum": float(sum_sq[index]),
                "flow_abs_sum": denom,
                "truth_sum": float(sum_truth[index]),
                "sample_fraction": n / int(truth.size),
            }
        )
    return rows


def fill_metric_row(row: dict[str, Any], stats: Mapping[str, Any], *, total: int | None = None) -> dict[str, Any]:
    if not stats or int(stats.get("count") or 0) == 0:
        row["count"] = 0
        row["status"] = row.get("status") or "empty"
        return row
    for key in (
        "mae", "rmse", "wape", "signed_error", "median_signed_error",
        "underestimate_ratio", "overestimate_ratio", "exact_match_ratio",
        "abs_error_contribution", "squared_error_contribution", "flow_contribution",
        "sample_fraction",
    ):
        if key in stats and stats[key] is not None:
            row[key] = stats[key]
    row["count"] = int(stats["count"])
    if total:
        row["sample_fraction"] = int(stats["count"]) / int(total)
    row["low_support"] = bool(int(stats["count"]) < LOW_SUPPORT)
    row["status"] = row.get("status") or "complete"
    return row


def beta_from(delta_true: np.ndarray, delta_pred: np.ndarray) -> dict[str, float | None]:
    left = np.asarray(delta_true, dtype=np.float64).reshape(-1)
    right = np.asarray(delta_pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(left) & np.isfinite(right)
    left = left[mask]
    right = right[mask]
    if left.size < 2:
        return {"count": int(left.size), "beta": None}
    denom = float(np.dot(left, left))
    beta = float(np.dot(left, right) / denom) if denom > 0.0 else None
    var = float(left.var())
    slope = None
    intercept = None
    if var > 0.0:
        slope = float(np.cov(left, right, ddof=0)[0, 1] / var)
        intercept = float(right.mean() - slope * left.mean())
    pearson = float(np.corrcoef(left, right)[0, 1]) if left.std() > 0 and right.std() > 0 else None
    return {
        "count": int(left.size),
        "beta": beta,
        "regression_slope": slope,
        "regression_intercept": intercept,
        "pearson": pearson,
        "std_ratio": float(right.std(ddof=0) / left.std(ddof=0)) if left.std(ddof=0) > 0 else None,
        "rms_ratio": float(np.sqrt(np.mean(right * right)) / np.sqrt(np.mean(left * left))) if denom > 0 else None,
        "same_direction_ratio": float(((left * right) > 0).mean()),
    }


def spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    from scipy.stats import spearmanr

    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3:
        return None
    coef = spearmanr(a[mask], b[mask]).statistic
    return None if coef is None or not np.isfinite(coef) else float(coef)


def concentration(abs_error: np.ndarray, squared: np.ndarray) -> list[dict[str, float]]:
    order = np.argsort(-np.asarray(abs_error, dtype=np.float64).reshape(-1), kind="mergesort")
    absolute = np.asarray(abs_error, dtype=np.float64).reshape(-1)[order]
    square = np.asarray(squared, dtype=np.float64).reshape(-1)[order]
    total_abs = float(absolute.sum())
    total_sq = float(square.sum())
    cum_abs = np.cumsum(absolute)
    cum_sq = np.cumsum(square)
    rows = []
    n = int(absolute.size)
    for fraction in CONCENTRATION_FRACTIONS:
        k = max(1, int(round(fraction * n)))
        k = min(k, n)
        rows.append(
            {
                "fraction": fraction,
                "count": k,
                "abs_error_share": float(cum_abs[k - 1] / total_abs) if total_abs else None,
                "squared_error_share": float(cum_sq[k - 1] / total_sq) if total_sq else None,
            }
        )
    return rows


def lorenz_curve(abs_error: np.ndarray, points: int = 101) -> tuple[np.ndarray, np.ndarray]:
    absolute = np.sort(np.asarray(abs_error, dtype=np.float64).reshape(-1))
    total = float(absolute.sum())
    if absolute.size == 0 or total <= 0:
        grid = np.linspace(0, 1, points)
        return grid, np.zeros(points)
    cum = np.concatenate(([0.0], np.cumsum(absolute) / total))
    grid = np.linspace(0, 1, points)
    index = np.linspace(0, absolute.size, points)
    values = np.interp(index, np.arange(cum.size), cum)
    return grid, values


def obs_inflow_code(values: np.ndarray) -> np.ndarray:
    """Bins 0, 1, 2, 3-4, 5-9, 10-19, >=20. Non-integers use floor thresholds."""
    raw = np.asarray(values, dtype=np.float64)
    code = np.full(raw.shape, 6, dtype=np.int16)
    code[raw < 1] = 0
    code[(raw >= 1) & (raw < 2)] = 1
    code[(raw >= 2) & (raw < 3)] = 2
    code[(raw >= 3) & (raw < 5)] = 3
    code[(raw >= 5) & (raw < 10)] = 4
    code[(raw >= 10) & (raw < 20)] = 5
    code[raw >= 20] = 6
    return code


def penetration_code(values: np.ndarray) -> np.ndarray:
    """Left-closed bins, with 15% included in the last bin. Outside is -1."""
    raw = np.asarray(values, dtype=np.float64)
    code = np.full(raw.shape, -1, dtype=np.int16)
    code[(raw >= 0.05) & (raw < 0.075)] = 0
    code[(raw >= 0.075) & (raw < 0.10)] = 1
    code[(raw >= 0.10) & (raw < 0.125)] = 2
    code[(raw >= 0.125) & (raw <= 0.15 + 1e-9)] = 3
    return code


def quantile_code(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """``edges`` are interior cut points. Code 0 is ``<= edges[0]``."""
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(values, dtype=np.float64), side="right").astype(np.int16)


def road_deciles(daily_mean: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(daily_mean, dtype=np.float64), kind="mergesort")
    labels = np.empty(order.shape[0], dtype=np.int16)
    count = int(order.shape[0])
    for decile in range(10):
        labels[order[decile * count // 10:(decile + 1) * count // 10]] = decile + 1
    return labels


def stack_seeds(array: np.ndarray) -> np.ndarray:
    return np.asarray(array)


def flatten_seed(array: np.ndarray, seed: int | None = None) -> np.ndarray:
    if seed is None:
        return np.asarray(array).reshape(-1)
    return np.asarray(array)[seed].reshape(-1)


def mean_std(values: Iterable[float | None]) -> tuple[float | None, float | None]:
    chosen = [float(item) for item in values if item is not None and np.isfinite(item)]
    if not chosen:
        return None, None
    arr = np.asarray(chosen, dtype=np.float64)
    std = float(arr.std(ddof=1)) if arr.size > 1 else None
    return float(arr.mean()), std


def slice_rows(
    *,
    model_group: str,
    experiment_id: str,
    dataset_id: str,
    frequency: str,
    checkpoint_type: str,
    channel: str,
    split: str,
    slice_type: str,
    names: Sequence[str],
    pred: np.ndarray,
    truth: np.ndarray,
    codes: np.ndarray,
    note: str = "",
    extra: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Per-seed, pooled, and unweighted seed-mean rows for one mutually exclusive coding.

    ``pred`` and ``truth`` are ``(seeds, windows, roads)`` or ``(seeds, flat)``.
    ``codes`` is ``(windows, roads)`` or flat over windows and roads, shared by seeds.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    codes = np.asarray(codes)
    if pred.ndim == 3:
        seeds, windows, roads = pred.shape
        pred = pred.reshape(seeds, windows * roads)
        truth = truth.reshape(seeds, windows * roads)
        flat_codes = np.asarray(codes, dtype=np.int64).reshape(windows * roads)
        codes = np.broadcast_to(flat_codes, (seeds, flat_codes.size))
    elif pred.ndim == 2 and codes.ndim == 1:
        codes = np.broadcast_to(np.asarray(codes, dtype=np.int64), pred.shape)
    else:
        raise ValueError(f"unexpected pred {pred.shape} codes {codes.shape}")
    n_codes = len(names)
    per_seed: list[list[dict[str, Any]]] = []
    rows: list[dict[str, Any]] = []
    total_flat = int(pred.shape[1])
    for seed_pos in range(pred.shape[0]):
        grouped = grouped_metrics(pred[seed_pos], truth[seed_pos], codes[seed_pos], n_codes)
        per_seed.append(grouped)
        for index, name in enumerate(names):
            if int(grouped[index].get("count") or 0) == 0:
                continue
            row = base_row(
                model_group=model_group, experiment_id=experiment_id, dataset_id=dataset_id,
                frequency=frequency, checkpoint_type=checkpoint_type, channel=channel, split=split,
                sampling_seed=SEEDS[seed_pos], aggregation="sampling_seed", slice_type=slice_type,
                slice_name=name, note=note,
            )
            rows.append(fill_metric_row(row, grouped[index], total=total_flat))
    pooled_codes = codes.reshape(-1)
    pooled = grouped_metrics(pred.reshape(-1), truth.reshape(-1), pooled_codes, n_codes)
    for index, name in enumerate(names):
        if int(pooled[index].get("count") or 0) == 0:
            continue
        row = base_row(
            model_group=model_group, experiment_id=experiment_id, dataset_id=dataset_id,
            frequency=frequency, checkpoint_type=checkpoint_type, channel=channel, split=split,
            sampling_seed="42-46", aggregation="pooled_samples", slice_type=slice_type,
            slice_name=name, note=note,
        )
        if extra and name in extra:
            row.update(extra[name])
        rows.append(fill_metric_row(row, pooled[index], total=int(pred.size)))
        maes = [item[index].get("mae") for item in per_seed if int(item[index].get("count") or 0)]
        wapes = [item[index].get("wape") for item in per_seed if int(item[index].get("count") or 0)]
        signed = [item[index].get("signed_error") for item in per_seed if int(item[index].get("count") or 0)]
        mean_mae, std_mae = mean_std(maes)
        mean_wape, std_wape = mean_std(wapes)
        mean_signed, std_signed = mean_std(signed)
        summary = base_row(
            model_group=model_group, experiment_id=experiment_id, dataset_id=dataset_id,
            frequency=frequency, checkpoint_type=checkpoint_type, channel=channel, split=split,
            sampling_seed="42-46", aggregation="unweighted_mean_of_seed_metrics",
            slice_type=slice_type, slice_name=name, count=int(pooled[index].get("count") or 0),
            mae=mean_mae, wape=mean_wape, signed_error=mean_signed, status="complete",
            note="std uses ddof=1 across five sampling seeds, not across independent training runs. " + note,
        )
        summary["mae_std"] = std_mae
        summary["wape_std"] = std_wape
        summary["signed_error_std"] = std_signed
        summary["std_ddof"] = 1
        rows.append(summary)
    return rows


def cpu_threads() -> int:
    forced = os.environ.get("AUDIT_THREADS")
    if forced:
        return max(1, int(forced))
    cores = os.cpu_count() or 8
    return max(4, min(16, cores // 4))
