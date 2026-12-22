"""Shared paths, model table, and small numeric helpers for the CPU audit."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from data_root import xuancheng26_training_results_3s_root

CODE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_temporal_dominant_channel_deep_audit")
CACHE = OUT / "cache"
D_MODEL = 128
HEADS = 4
HEAD_DIM = 32
GROUPS = (
    ("inflow_value", 0, 8),
    ("outflow_value", 8, 16),
    ("accumulation_start_value", 16, 24),
    ("accumulation_end_value", 24, 32),
    ("node", 32, 48),
    ("tod", 48, 56),
    ("dow", 56, 64),
    ("adaptive", 64, 128),
)
FIXED_DIVISORS = (1.0, 1.0, 1.0, 1.0, 2.0, 300.0)
CONTROL_CHANNELS = (95, 28)
RUNS = (
    {"input": "zscore", "period": "30min", "experiment": "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor", "run_id": "20261202T200950_ac7cc312", "mode": "zscore"},
    {"input": "zscore", "period": "1h", "experiment": "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor", "run_id": "20261202T200950_f48640b8", "mode": "zscore"},
    {"input": "zscore", "period": "2h", "experiment": "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor", "run_id": "20261202T200950_ccb0c0f9", "mode": "zscore"},
    {"input": "zscore", "period": "day", "experiment": "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor", "run_id": "20261202T200950_898c20e8", "mode": "zscore"},
    {"input": "fixed_divisor", "period": "30min", "experiment": "state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor", "run_id": "20261203T015103_c042916d", "mode": "fixed_divisor"},
    {"input": "fixed_divisor", "period": "1h", "experiment": "state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor", "run_id": "20261203T015104_51792868", "mode": "fixed_divisor"},
    {"input": "fixed_divisor", "period": "2h", "experiment": "state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor", "run_id": "20261203T015105_878d1414", "mode": "fixed_divisor"},
    {"input": "fixed_divisor", "period": "day", "experiment": "state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor", "run_id": "20261203T015106_4787c4ce", "mode": "fixed_divisor"},
)


def model_key(spec: dict[str, str]) -> str:
    return f"{spec['input']}_{spec['period']}"


def run_directory(spec: dict[str, str]) -> Path:
    root = xuancheng26_training_results_3s_root() / "datasets"
    period = spec["period"]
    return (
        root
        / f"variable_{period}_p5_p15"
        / "physical_independent_fcd_v1"
        / "MSTT"
        / "in_all_sp_c__out_all"
        / "p5_p15"
        / spec["experiment"]
        / "seed_42"
        / spec["run_id"]
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return str(number)
        return format(number, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (list, tuple)):
        return "|".join(str(item) for item in value)
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if type(value).__name__ == "Tensor" and hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def spectrum_from_scatter(xx: np.ndarray, sum_vec: np.ndarray, count: int) -> dict[str, Any]:
    """Population covariance eigenvalues from sum and uncentered second moment."""
    count = int(count)
    if count < 2:
        return {"status": "too_few", "count": count}
    mean = sum_vec / count
    cov = xx / count - np.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    negative = eigenvalues < -1e-8
    eigenvalues = np.where(eigenvalues < 0.0, 0.0, eigenvalues)
    order = np.argsort(eigenvalues)[::-1]
    values = eigenvalues[order]
    total = float(values.sum())
    if total <= 0.0:
        shares = np.zeros_like(values)
    else:
        shares = values / total
    cumulative = np.cumsum(shares)
    k95 = int(np.searchsorted(cumulative, 0.95) + 1) if total > 0 else 0

    def top(k: int) -> float:
        return float(shares[:k].sum()) if total > 0 else 0.0

    positive = values[values > 0]
    if positive.size == 0 or total <= 0:
        participation = 0.0
        effective = 0.0
    else:
        participation = float(total * total / np.square(values).sum())
        probability = positive / positive.sum()
        entropy = float(-(probability * np.log(probability)).sum())
        effective = float(np.exp(entropy))
    return {
        "status": "complete",
        "count": count,
        "negative_eigenvalues_clipped": int(negative.sum()),
        "most_negative_before_clip": float(eigenvalues.min()) if eigenvalues.size else 0.0,
        "top1_share": top(1),
        "top2_share": top(2),
        "top5_share": top(5),
        "participation_ratio": participation,
        "effective_rank": effective,
        "components_for_95": k95,
        "eigenvalues": values,
        "mean": mean,
        "covariance": cov,
    }


def channel_variance(sum_vec: np.ndarray, sumsq: np.ndarray, count: int) -> np.ndarray:
    count = float(count)
    mean = sum_vec / count
    return np.maximum(sumsq / count - np.square(mean), 0.0)


def concentration(variance: np.ndarray) -> dict[str, Any]:
    total = float(variance.sum())
    order = np.argsort(variance)[::-1]
    shares = variance / total if total > 0 else np.zeros_like(variance)

    def rank_of(index: int) -> int:
        return int(np.where(order == index)[0][0]) + 1

    return {
        "total_variance": total,
        "order": order,
        "shares": shares,
        "top1_share": float(shares[order[:1]].sum()) if total else 0.0,
        "top2_share": float(shares[order[:2]].sum()) if total else 0.0,
        "top5_share": float(shares[order[:5]].sum()) if total else 0.0,
        "top1_index": int(order[0]) if order.size else -1,
        "top2_index": int(order[1]) if order.size > 1 else -1,
        "rank_95": rank_of(95) if variance.size > 95 else "",
        "rank_28": rank_of(28) if variance.size > 28 else "",
    }


def select_hourly_centers(target_slot: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """One window per date and hour: nearest legal target to the hour center.

    Hour ``h`` covers slots ``12h .. 12h+11``. The center is 5.5 slots into
    the hour. Ties take the earlier slot. Hour 0 has no legal center (a
    12-step window cannot end before slot 11), so that hour uses its earliest
    legal window.
    """
    chosen = []
    for date in list(dict.fromkeys(dates.tolist())):
        member = np.flatnonzero(dates == date)
        slots = target_slot[member]
        for hour in range(24):
            low = hour * 12
            high = low + 11
            inside = member[(slots >= max(low, 11)) & (slots <= high)]
            if inside.size == 0:
                continue
            center = low + 5.5
            distance = np.abs(target_slot[inside].astype(np.float64) - center)
            best = np.flatnonzero(distance == distance.min())
            pick = inside[best[np.argmin(target_slot[inside[best]])]]
            chosen.append(int(pick))
    return np.asarray(chosen, dtype=np.int64)


def select_tier2(target_slot: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Four validation dates, six named clock times, nearest legal window."""
    wanted = (11, 7 * 12 + 6, 12 * 12, 15 * 12, 17 * 12 + 6, 21 * 12)
    chosen = []
    for date in list(dict.fromkeys(dates.tolist())):
        member = np.flatnonzero(dates == date)
        slots = target_slot[member]
        for slot in wanted:
            legal = member[slots >= 11]
            if legal.size == 0:
                continue
            distance = np.abs(target_slot[legal].astype(np.int64) - int(slot))
            best = np.flatnonzero(distance == distance.min())
            pick = legal[best[np.argmin(target_slot[legal[best]])]]
            chosen.append(int(pick))
    return np.asarray(chosen, dtype=np.int64)


def date_labels(data_root: Path, split: str, rate: str = "p5_p15") -> np.ndarray:
    manifest = json.loads((data_root / "split_manifest.json").read_text(encoding="utf-8"))
    labels = []
    for day in manifest[split]:
        path = data_root / rate / split / str(day) / "all_sp_c.npz"
        with np.load(path) as payload:
            count = int(payload["x"].shape[0])
        labels.extend([str(day)] * count)
    return np.asarray(labels)
