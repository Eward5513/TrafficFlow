"""Paths, thread caps and the frozen TOD-table interventions.

``cap_threads`` runs before numpy or torch. Checkpoints and window files are read only. Heavy shards go to
the data disk; the git tree keeps code, the light tables, the figures and the Chinese report.
"""

from __future__ import annotations

import os as _os

_os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS", "NUMBA_NUM_THREADS",
              "OMP_THREAD_LIMIT"):
    _os.environ[_name] = "1"
_os.environ["TOKENIZERS_PARALLELISM"] = "false"
_os.environ["PYTHONHASHSEED"] = "0"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as P  # noqa: E402
from analysis.mstt_workday_holiday_cpu_audit import common as H  # noqa: E402

read_json, write_json, read_csv, write_csv = P.read_json, P.write_json, P.read_csv, P.write_csv
sha256_file, now, thread_snapshot = P.sha256_file, P.now, P.thread_snapshot
FREQS, BANDS, BAND_LABEL, SAMPLING_SEEDS = P.FREQS, P.BANDS, P.BAND_LABEL, P.SAMPLING_SEEDS
STATE_NAMES = P.STATE_NAMES
split_dates, weekday_of, WEEKDAY_NAMES = P.split_dates, P.weekday_of, P.WEEKDAY_NAMES
run_dir, window_root, dataset_id = P.run_dir, P.window_root, P.dataset_id
DATASETS = P.DATASETS
calendar_row, centroids = H.calendar_row, H.centroids
HOLIDAY_NOTICE = H.HOLIDAY_NOTICE

OUT = Path(__file__).resolve().parent
AUDIT_NAME = "mstt_tod_hourly_cpu_audit"
AUDIT_DATA = P.data_root() / "xuancheng26/training_results_3s/audits" / AUDIT_NAME
CODE_VERSION = "tod_hourly_v1"
TASKS_MAX = 90
RECONCILE_MAE = 1e-3
DECILES = 10
PERIODS = (("morning_peak_07_09", 84, 108), ("evening_peak_17_19", 204, 228))

# k consecutive 5-minute slots, aligned at local 00:00. 288 is divisible by every k.
BLOCKS = (("Block10", 2), ("Block15", 3), ("Block30", 6), ("Block60", 12), ("Block120", 24), ("Block240", 48))
# O forwards every distinct table. Residual60(0) and Residual60(1) are Block60 and Native5.
O_FORWARD = ("Native5", "Block10", "Block15", "Block30", "Block60", "Block120", "Block240",
             "DayMean", "Interp60", "Residual60_0.25", "Residual60_0.50", "Residual60_0.75")
H_FORWARD = ("Native5", "Block30", "Block60", "Block120", "Interp60")
O_REPORT = O_FORWARD + ("Residual60_0", "Residual60_1")
ALIAS = {"Residual60_0": "Block60", "Residual60_1": "Native5"}


def period_of(slot: int) -> str:
    for name, lo, hi in PERIODS:
        if lo <= int(slot) < hi:
            return name
    return "off_peak"


def clock(slot: int) -> str:
    slot = int(slot)
    return f"{slot // 12:02d}:{(slot % 12) * 5:02d}"


def build_tod_tables(weight):
    """Map the saved [288, D] table. Arithmetic is float64; the returned tables match the model dtype."""
    import numpy as np

    dtype = weight.dtype
    original = np.asarray(weight)
    base = original.astype(np.float64)
    if base.shape[0] != 288:
        raise SystemExit(f"TOD table has {base.shape[0]} rows, expected 288")
    tables = {"Native5": base.copy()}
    for name, k in BLOCKS:
        out = np.empty_like(base)
        for start in range(0, 288, k):
            out[start:start + k] = base[start:start + k].mean(axis=0)
        tables[name] = out
    tables["DayMean"] = np.broadcast_to(base.mean(axis=0), base.shape).copy()
    hour = tables["Block60"][::12]
    anchor = 12 * np.arange(24) + 5.5
    interp = np.empty_like(base)
    for slot in range(288):
        rel = (slot - 5.5) / 12.0
        h0 = int(np.floor(rel))
        frac = rel - h0
        interp[slot] = (1.0 - frac) * hour[h0 % 24] + frac * hour[(h0 + 1) % 24]
    tables["Interp60"] = interp
    resid = base - tables["Block60"]
    for lam, name in ((0.25, "Residual60_0.25"), (0.50, "Residual60_0.50"), (0.75, "Residual60_0.75")):
        tables[name] = tables["Block60"] + lam * resid
    checks = {
        "native_roundtrip_max_abs": float(np.max(np.abs(base.astype(original.dtype).astype(np.float64) - original.astype(np.float64)))),
        "lambda0_equals_block60": float(np.max(np.abs((tables["Block60"] + 0.0 * resid) - tables["Block60"]))),
        "lambda1_equals_native": float(np.max(np.abs((tables["Block60"] + resid) - base))),
        "hour_mean_min_l2": float(np.min(np.linalg.norm(hour - np.roll(hour, -1, axis=0), axis=1))),
    }
    return {name: arr.astype(dtype, copy=False) for name, arr in tables.items()}, checks


def condition_key(calendar: str, name: str) -> str:
    return f"{calendar}__{name}"
