"""Pure ranking, binning, and aggregation for the temporal-channel audit.

No model, checkpoint, or data-disk access. The GPU runner and the report
writer both import these definitions so the tables and the checks use one
implementation.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

STATE_CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
INFLOW_INDEX = 0
D_MODEL = 128
CONTROL_CHANNEL = 95
ORDINARY_RANK = 64
STEPS_PER_DAY = 288
SLOTS_PER_HOUR = 12
INFLOW_BIN_LABELS = ("0", "1-4", "5-9", "10-19", ">=20", "other")
ROLE_ORDER = ("top1", "top2", "ordinary", "channel_95")

# Fixed before any scored forward. alpha=1 must reproduce the no-hook
# denormalized prediction inside these bounds. They are not fit to a result.
IDENTITY_MAX_ABS_PRED = 1e-3
IDENTITY_MAX_ABS_INFLOW_MAE = 1e-5
STORED_REPLAY_MAX_ABS_INFLOW_MAE = 1e-4
SLICE_SUM_ATOL = 1e-3


def merge_moments(
    n_a: float,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    n_b: float,
    mean_b: np.ndarray,
    m2_b: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Chan merge of two population moment triples. Means and M2 are float64."""
    n_a = float(n_a)
    n_b = float(n_b)
    mean_a = np.asarray(mean_a, dtype=np.float64)
    mean_b = np.asarray(mean_b, dtype=np.float64)
    m2_a = np.asarray(m2_a, dtype=np.float64)
    m2_b = np.asarray(m2_b, dtype=np.float64)
    if n_b == 0.0:
        return n_a, mean_a, m2_a
    if n_a == 0.0:
        return n_b, mean_b.copy(), m2_b.copy()
    delta = mean_b - mean_a
    n = n_a + n_b
    mean = mean_a + delta * (n_b / n)
    m2 = m2_a + m2_b + np.square(delta) * (n_a * n_b / n)
    return float(n), mean, m2


def population_variance(m2: np.ndarray, n: float) -> np.ndarray:
    if not n or n < 0:
        raise ValueError(f"population variance needs a positive count, got {n}")
    return np.asarray(m2, dtype=np.float64) / float(n)


def rank_channels(variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-based ranks. Higher variance ranks first. Equal variance keeps the smaller index ahead.

    Returns ``(order, rank)`` where ``order[0]`` is rank 1 and ``rank[i]`` is the
    1-based rank of channel ``i``.
    """
    values = np.asarray(variance, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] < 1:
        raise ValueError(f"variance must be a non-empty vector, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("variance has a non-finite value")
    index = np.arange(values.shape[0], dtype=np.int64)
    order = np.lexsort((index, -values))
    rank = np.empty(values.shape[0], dtype=np.int64)
    rank[order] = np.arange(1, values.shape[0] + 1, dtype=np.int64)
    return order, rank


def ordinary_channel(rank: np.ndarray, *, target: int = ORDINARY_RANK) -> int:
    """Channel whose rank is closest to ``target``. Equal distance keeps the smaller index."""
    ranks = np.asarray(rank)
    if ranks.ndim != 1 or int(ranks.shape[0]) < int(target):
        raise ValueError(f"need at least {target} ranked channels, got {ranks.shape}")
    distance = np.abs(ranks.astype(np.int64) - int(target))
    index = np.arange(ranks.shape[0], dtype=np.int64)
    choice = np.lexsort((index, distance))[0]
    return int(choice)


def select_channels(variance: np.ndarray, *, control: int = CONTROL_CHANNEL) -> dict[str, int]:
    order, rank = rank_channels(variance)
    if control < 0 or control >= int(variance.shape[0]):
        raise ValueError(f"control channel {control} is outside 0..{variance.shape[0] - 1}")
    return {
        "top1": int(order[0]),
        "top2": int(order[1]),
        "ordinary": ordinary_channel(rank),
        "channel_95": int(control),
        "order": order,
        "rank": rank,
    }


def unique_channels(selection: Mapping[str, int]) -> list[dict[str, object]]:
    """Intervention order is the first time each index appears in ``ROLE_ORDER``."""
    grouped: dict[int, list[str]] = {}
    ordered: list[int] = []
    for role in ROLE_ORDER:
        channel = int(selection[role])
        if channel not in grouped:
            grouped[channel] = []
            ordered.append(channel)
        grouped[channel].append(role)
    return [{"channel_index": channel, "roles": tuple(grouped[channel])} for channel in ordered]


def variance_share(variance: np.ndarray) -> np.ndarray:
    values = np.asarray(variance, dtype=np.float64)
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("variance share needs a positive finite sum")
    return values / total


def hours_from_target_slot(
    slots: np.ndarray,
    *,
    steps_per_day: int = STEPS_PER_DAY,
    slots_per_hour: int = SLOTS_PER_HOUR,
) -> np.ndarray:
    values = np.asarray(slots).reshape(-1)
    if values.size and (np.any(values < 0) or np.any(values >= int(steps_per_day))):
        raise ValueError("target_slot leaves the day")
    if int(steps_per_day) % int(slots_per_hour) != 0:
        raise ValueError("steps_per_day must divide into equal hours")
    return (values.astype(np.int64) // int(slots_per_hour)).astype(np.int64)


def inflow_bin_codes(values: np.ndarray) -> np.ndarray:
    """Integer codes into ``INFLOW_BIN_LABELS``. Non-integers that miss the edges land in ``other``."""
    y = np.asarray(values, dtype=np.float64)
    codes = np.full(y.shape, INFLOW_BIN_LABELS.index("other"), dtype=np.int64)
    codes[y == 0.0] = 0
    codes[(y >= 1.0) & (y <= 4.0)] = 1
    codes[(y >= 5.0) & (y <= 9.0)] = 2
    codes[(y >= 10.0) & (y <= 19.0)] = 3
    codes[y >= 20.0] = 4
    return codes


def accumulate_codes(
    codes: np.ndarray,
    abs_error: np.ndarray,
    signed_error: np.ndarray,
    truth: np.ndarray,
    n_codes: int,
) -> dict[str, np.ndarray]:
    flat_codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    if flat_codes.size and (int(flat_codes.min()) < 0 or int(flat_codes.max()) >= int(n_codes)):
        raise ValueError("bin code is outside the declared labels")
    weights_abs = np.asarray(abs_error, dtype=np.float64).reshape(-1)
    weights_signed = np.asarray(signed_error, dtype=np.float64).reshape(-1)
    weights_truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if not (flat_codes.shape == weights_abs.shape == weights_signed.shape == weights_truth.shape):
        raise ValueError("bin accumulators differ in length")
    count = int(n_codes)
    return {
        "n": np.bincount(flat_codes, minlength=count).astype(np.int64),
        "sum_abs": np.bincount(flat_codes, weights=weights_abs, minlength=count),
        "sum_signed": np.bincount(flat_codes, weights=weights_signed, minlength=count),
        "sum_truth": np.bincount(flat_codes, weights=weights_truth, minlength=count),
    }


def scale_channel(values: np.ndarray, mu: float, alpha: float) -> np.ndarray:
    """``mu + alpha * (h - mu)`` in float64. The model hook casts ``mu`` to float32."""
    data = np.asarray(values, dtype=np.float64)
    center = float(mu)
    return center + float(alpha) * (data - center)


def equal_weight_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("equal-weight mean needs finite values")
    return float(array.mean())


def sample_std(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size < 2 or not np.isfinite(array).all():
        raise ValueError("sample std needs at least two finite values")
    return float(array.std(ddof=1))


def rows_reconstruct_total(
    grouped_n: Sequence[float],
    grouped_sum_abs: Sequence[float],
    *,
    total_n: float,
    total_sum_abs: float,
    atol: float = SLICE_SUM_ATOL,
) -> bool:
    n_gap = abs(float(np.sum(np.asarray(grouped_n, dtype=np.float64))) - float(total_n))
    abs_gap = abs(float(np.sum(np.asarray(grouped_sum_abs, dtype=np.float64))) - float(total_sum_abs))
    return n_gap == 0.0 and abs_gap <= float(atol)


def paired_difference(intervention: float, baseline: float) -> float:
    """Intervention minus the no-hook baseline. Positive means the error grew."""
    return float(intervention) - float(baseline)
