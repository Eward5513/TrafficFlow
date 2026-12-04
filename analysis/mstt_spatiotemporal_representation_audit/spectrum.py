"""Rank, reconstruction, and representation-similarity helpers.

Effective rank is the exponential entropy of the squared singular-value
shares. Stable rank is the squared Frobenius norm divided by the squared
spectral norm. Neither quantity is a prediction contribution.
"""

from __future__ import annotations

import numpy as np


def _shares(singular: np.ndarray) -> np.ndarray:
    energy = np.square(singular)
    total = float(energy.sum())
    if total <= 0.0:
        return np.zeros_like(energy)
    return energy / total


def effective_rank(singular: np.ndarray) -> float:
    shares = _shares(singular)
    positive = shares[shares > 0]
    if positive.size == 0:
        return 0.0
    return float(np.exp(-np.sum(positive * np.log(positive))))


def stable_rank(singular: np.ndarray) -> float:
    energy = np.square(singular)
    top = float(energy[0]) if energy.size else 0.0
    if top <= 0.0:
        return 0.0
    return float(energy.sum() / top)


def participation_ratio(singular: np.ndarray) -> float:
    energy = np.square(singular)
    denom = float(np.square(energy).sum())
    if denom <= 0.0:
        return 0.0
    return float((energy.sum() ** 2) / denom)


def variance_dims(singular: np.ndarray) -> dict[str, int]:
    shares = _shares(singular)
    cumulative = np.cumsum(shares) if shares.size else np.asarray([0.0])
    out = {}
    for threshold in (0.80, 0.90, 0.95, 0.99):
        if shares.size == 0 or float(cumulative[-1]) <= 0.0:
            out[f"dim_{int(threshold * 100)}"] = 0
        else:
            out[f"dim_{int(threshold * 100)}"] = int(np.searchsorted(cumulative, threshold) + 1)
    return out


def svd_metrics(matrix: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a matrix, got {values.shape}")
    _left, singular, _right = np.linalg.svd(values, full_matrices=False)
    metrics: dict[str, float | int] = {
        "n_rows": int(values.shape[0]),
        "n_cols": int(values.shape[1]),
        "effective_rank": effective_rank(singular),
        "stable_rank": stable_rank(singular),
        "participation_ratio": participation_ratio(singular),
        "spectral_norm": float(singular[0]) if singular.size else 0.0,
        "frobenius_norm": float(np.linalg.norm(singular)),
    }
    metrics.update(variance_dims(singular))
    return metrics


def center_columns(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    return values - values.mean(axis=0, keepdims=True)


def standardize_columns(matrix: np.ndarray) -> np.ndarray:
    values = center_columns(matrix)
    scale = values.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return values / scale


def relative_reconstruction(matrix: np.ndarray, ranks: tuple[int, ...]) -> dict[str, float]:
    """Centered PCA relative Frobenius error, ``sqrt(unexplained / total)``."""
    centered = center_columns(matrix)
    _left, singular, _right = np.linalg.svd(centered, full_matrices=False)
    energy = np.square(singular)
    total = float(energy.sum())
    out = {}
    for rank in ranks:
        width = min(int(rank), int(singular.size))
        kept = float(energy[:width].sum()) if total else 0.0
        unexplained = max(total - kept, 0.0)
        out[f"recon_rel_{rank}"] = float(np.sqrt(unexplained / total)) if total else 0.0
        out[f"explained_{rank}"] = float(kept / total) if total else 0.0
    return out


def local_reconstruction(matrix: np.ndarray, rank: int) -> np.ndarray:
    centered = center_columns(matrix)
    left, singular, right = np.linalg.svd(centered, full_matrices=False)
    width = min(int(rank), int(singular.size))
    reconstructed = (left[:, :width] * singular[:width]) @ right[:width, :]
    return np.linalg.norm(centered - reconstructed, axis=1)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    left = center_columns(x)
    right = center_columns(y)
    xtx = left.T @ left
    yty = right.T @ right
    xty = left.T @ right
    denom = float(np.linalg.norm(xtx) * np.linalg.norm(yty))
    if denom <= 0.0:
        return float("nan")
    return float((np.linalg.norm(xty) ** 2) / denom)


def orthogonal_procrustes(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Align equal-width centered matrices. Disparity is the residual Frobenius norm."""
    left = center_columns(x)
    right = center_columns(y)
    if left.shape != right.shape:
        raise ValueError(f"Procrustes needs equal shapes, got {left.shape} and {right.shape}")
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return {"procrustes_disparity": float("nan"), "procrustes_trace": float("nan")}
    left = left / left_norm
    right = right / right_norm
    _u, singular, vt = np.linalg.svd(left.T @ right, full_matrices=False)
    trace = float(singular.sum())
    rotation = _u @ vt
    residual = float(np.linalg.norm(left @ rotation - right))
    return {"procrustes_disparity": residual, "procrustes_trace": trace}


def distance_correlation(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.spatial.distance import pdist

    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    left = pdist(np.asarray(x, dtype=np.float64), metric="euclidean")
    right = pdist(np.asarray(y, dtype=np.float64), metric="euclidean")
    if float(left.std()) == 0.0 or float(right.std()) == 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def knn_jaccard(x: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    def neighbors(values: np.ndarray) -> np.ndarray:
        squared = np.sum((values[:, None, :] - values[None, :, :]) ** 2, axis=-1)
        np.fill_diagonal(squared, np.inf)
        width = min(int(k), values.shape[0] - 1)
        return np.argpartition(squared, width, axis=1)[:, :width]

    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    left = neighbors(np.asarray(x, dtype=np.float64))
    right = neighbors(np.asarray(y, dtype=np.float64))
    scores = []
    for row_left, row_right in zip(left, right):
        a = set(row_left.tolist())
        b = set(row_right.tolist())
        union = a | b
        scores.append(len(a & b) / len(union) if union else 0.0)
    return float(np.mean(scores))


def self_check() -> None:
    eye = np.diag(np.ones(4))
    metrics = svd_metrics(eye)
    if abs(float(metrics["effective_rank"]) - 4.0) > 1e-6:
        raise RuntimeError("effective rank of an orthonormal basis is not its dimension")
    rank1 = np.ones((6, 1)) @ np.asarray([[1.0, 2.0, 3.0]])
    narrowed = svd_metrics(center_columns(rank1))
    if float(narrowed["effective_rank"]) > 1.01:
        raise RuntimeError("a rank-1 matrix was not recognized")
    recon = relative_reconstruction(rank1, (1, 2))
    if float(recon["recon_rel_1"]) > 1e-8:
        raise RuntimeError("rank-1 PCA reconstruction failed")
