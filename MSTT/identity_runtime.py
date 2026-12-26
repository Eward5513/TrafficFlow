"""Spectrum reader retained for analysis/mstt_id_pretrain."""
from typing import Any

import numpy as np


def centered_spectrum(matrix: np.ndarray) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = np.square(singular)
    total = float(energy.sum())
    shares = energy / total if total else np.zeros_like(energy)
    positive = shares[shares > 0]
    effective = float(np.exp(-(positive * np.log(positive)).sum())) if positive.size else 0.0
    cumulative = np.cumsum(shares) if shares.size else np.zeros(0)
    explained = {}
    for rank in (1, 2, 4, 8):
        if cumulative.size == 0:
            explained[f"pc{rank}"] = 0.0
        else:
            explained[f"pc{rank}"] = float(cumulative[min(rank, cumulative.size) - 1])
    return {
        "centered": True,
        "effective_rank": effective,
        "singular_values": [float(item) for item in singular],
        "explained_variance": explained,
        "mean_row_l2_from_init_not_included": True,
    }
