"""Paths, sample lock, and gradient geometry for the flow/stock TSF audit.

Importing this module caps implicit numeric threads and hides CUDA before numpy or torch.
Heavy shards stay on the data disk. The git tree keeps code and the light tables.
"""

from __future__ import annotations

import os as _os

_os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS", "NUMBA_NUM_THREADS",
    "OMP_THREAD_LIMIT",
):
    _os.environ[_name] = "1"
_os.environ["TOKENIZERS_PARALLELISM"] = "false"

import importlib.util  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

_SPEC = importlib.util.spec_from_file_location(
    "mstt_day_dow_common",
    CODE / "analysis/mstt_ad32_p5_p35_day_dow_audit/common.py",
)
P = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = P
_SPEC.loader.exec_module(P)

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent
AUDIT_DATA = P.data_root() / "xuancheng26/training_results_3s/audits/mstt_flow_stock_tsf_cpu_audit"
CODE_VERSION = "flow_stock_tsf_v1"
TASKS_MAX = 90
RECONCILE_MAE = 1e-3
GRAD_ATOL = 1e-3
SCALAR_ATOL = 1e-5
PROJ_ATOL = 1e-4
SQ_EPS = 1e-12

CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
# Locked before any gradient is read. Target slot is the 12th history step.
# low 03:00, morning peak 08:00, midday off-peak 12:00, evening peak 18:00.
SLOTS = (("low_03", 36), ("morning_08", 96), ("midday_12", 144), ("evening_18", 216))
PERIODS = (("morning_peak_07_09", 84, 108), ("evening_peak_17_19", 204, 228))
# Primary groups partition every trainable parameter. w_out is a subset of ffn.
# tsf and shared are unions and are not extra parameters.
GROUP_PREFIXES = (
    ("road", ("embedding.node_embedding.",)),
    ("tod", ("embedding.tod_embedding.",)),
    ("dow", ("embedding.dow_embedding.",)),
    ("adaptive", ("adaptive.",)),
    ("value_gate", ("embedding.value_mlps.", "embedding.auxiliary_gate.", "embedding.value_experts.")),
    ("temporal", ("blocks.0.temporal_norm.", "blocks.0.temporal.")),
    ("spatial", ("blocks.0.spatial_norm.", "blocks.0.spatial.")),
    ("ffn", ("blocks.0.ffn_norm.", "blocks.0.ffn.")),
    ("head", ("head.",)),
    ("projection", ("projection.",)),
    ("io_gate", ("io_gate.",)),
)
W_OUT_PREFIX = "blocks.0.ffn.w_out."
TSF_GROUPS = ("temporal", "spatial", "ffn")
SHARED_GROUPS = ("road", "tod", "dow", "adaptive", "value_gate", "temporal", "spatial", "ffn", "io_gate")
DECISION_GROUPS = ("temporal", "spatial", "ffn", "tsf", "shared", "projection")
PAIRINGS = (
    ("flow_stock", (0, 1), (2, 3)),
    ("in_start__out_end", (0, 2), (1, 3)),
    ("in_end__out_start", (0, 3), (1, 2)),
)


def read_json(path):
    return P.read_json(path)


def write_json(path, payload) -> None:
    P.write_json(path, payload)


def sha256_file(path) -> str:
    return P.sha256_file(path)


def now() -> str:
    return P.now()


def thread_snapshot() -> dict:
    return P.thread_snapshot()


def run_dir(freq: str, band: str) -> Path:
    return P.run_dir(freq, band)


def window_root(freq: str, band: str, seed: int = 42) -> Path:
    return P.window_root(freq, band, seed)


def split_dates(freq: str, band: str) -> dict:
    return P.split_dates(freq, band)


def period_of(slot: int) -> str:
    for name, lo, hi in PERIODS:
        if lo <= int(slot) < hi:
            return name
    return "offpeak"


def classify(name: str) -> str:
    for group, prefixes in GROUP_PREFIXES:
        if name.startswith(prefixes):
            return group
    return "other"


def write_csv(path, rows: list[dict]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    tmp = path.with_suffix(path.suffix + f".{_os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in (keys or ["empty"])})
    _os.replace(tmp, path)


def read_csv(path) -> list[dict]:
    import csv

    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _block_dot(gram: np.ndarray, left, right) -> float:
    return float(gram[np.ix_(list(left), list(right))].sum())


def geometry(gram, gc_dot, gc_sq) -> dict:
    """Geometry of L_F=(l_I+l_O)/4, L_A=(l_N0+l_N1)/4, L_C from one Gram.

    ``gram[i,j]`` is the dot product of the gradients of l_i and l_j, where
    l_i = mean(final channel i) + raw_weight * mean(raw channel i). The factor
    1/4 is applied here, so the result is the training-objective grouping and
    not the average of the two channel gradients.
    """
    matrix = np.asarray(gram, dtype=np.float64)
    cross = np.asarray(gc_dot, dtype=np.float64)
    out = {
        "cos_IO": _cosine(matrix, 0, 1),
        "cos_IN0": _cosine(matrix, 0, 2),
        "cos_IN1": _cosine(matrix, 0, 3),
        "cos_ON0": _cosine(matrix, 1, 2),
        "cos_ON1": _cosine(matrix, 1, 3),
        "cos_N0N1": _cosine(matrix, 2, 3),
    }
    for index, name in enumerate(CHANNELS):
        diag = float(matrix[index, index])
        out[f"norm_{name}"] = None if diag < 0 else float(np.sqrt(diag))
    sq_c = float(gc_sq)
    out["norm_C"] = float(np.sqrt(sq_c)) if sq_c >= 0 else None
    for label, left, right in PAIRINGS:
        dot = _block_dot(matrix, left, right) / 16.0
        sq_l = _block_dot(matrix, left, left) / 16.0
        sq_r = _block_dot(matrix, right, right) / 16.0
        dot_lc = float(sum(cross[i] for i in left)) / 4.0
        dot_rc = float(sum(cross[i] for i in right)) / 4.0
        sq_g = sq_l + sq_r + sq_c + 2.0 * dot + 2.0 * dot_lc + 2.0 * dot_rc
        out[f"{label}_dot"] = dot
        out[f"{label}_norm_left"] = float(np.sqrt(sq_l)) if sq_l >= 0 else None
        out[f"{label}_norm_right"] = float(np.sqrt(sq_r)) if sq_r >= 0 else None
        out[f"{label}_norm_ratio_left_over_right"] = _ratio(np.sqrt(sq_l), np.sqrt(sq_r)) if sq_l >= 0 and sq_r >= 0 else None
        out[f"{label}_cos"] = _ratio(dot, np.sqrt(sq_l) * np.sqrt(sq_r)) if sq_l > SQ_EPS and sq_r > SQ_EPS else None
        out[f"{label}_R_right"] = _ratio(dot + sq_r + dot_rc, sq_r)
        out[f"{label}_R_left"] = _ratio(dot + sq_l + dot_lc, sq_l)
        out[f"{label}_from_left"] = _ratio(dot, sq_r)
        out[f"{label}_from_C"] = _ratio(dot_rc, sq_r)
        out[f"{label}_sq_g"] = sq_g
        out[f"{label}_valid_right"] = bool(sq_r > SQ_EPS)
    return out


def _cosine(matrix: np.ndarray, i: int, j: int):
    denom = np.sqrt(matrix[i, i] * matrix[j, j])
    if not np.isfinite(denom) or denom <= SQ_EPS:
        return None
    return float(matrix[i, j] / denom)


def _ratio(num, den):
    if den is None or not np.isfinite(den) or abs(float(den)) <= SQ_EPS:
        return None
    value = float(num) / float(den)
    return value if np.isfinite(value) else None


def rss_gb() -> float:
    text = Path("/proc/self/status").read_text()
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1048576.0
    return 0.0
