"""Singular spectrum analysis of the identity curves (diagnostic, not a deployable compressor).

The table is centered per dimension first and the mean is added back. A Hankel rank is not a
parameter count: nothing here stores factors, initial states, or recurrences that would
regenerate the curve, so ``n_float`` is ``None`` and these candidates stay out of the
parameter-budget Pareto fronts. They are scored on representation error and in the frozen
replay as a structure check.

Univariate SSA decomposes each dimension's Hankel matrix on its own. Multivariate SSA (MSSA)
stacks the D Hankel matrices side by side and uses one set of left singular vectors for every
dimension, which tests for latent cycles and trends shared across dimensions.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from analysis.mstt_temporal_identity_compression_audit.candidate_core import Candidate

TOD_WINDOWS = (24, 48, 72, 96, 144)
TOD_RANKS = (2, 4, 8, 16)
TID_WINDOWS = (48, 96, 144, 288, 576)
TID_RANKS = (2, 4, 8, 16, 32)


def _counts(length: int, window: int) -> np.ndarray:
    k = length - window + 1
    n = np.arange(length)
    return np.minimum.reduce([n + 1, np.full(length, window), np.full(length, k), length - n]).astype(np.float64)


def _legal(length: int, window: int, rank: int) -> bool:
    k = length - window + 1
    return window >= 2 and k >= window and rank <= min(window, k)


def univariate_components(series: np.ndarray, window: int, max_rank: int) -> np.ndarray:
    """Elementary reconstructed components ``[max_rank, L]`` of one series (diagonal averaging)."""
    length = series.shape[0]
    traj = np.lib.stride_tricks.sliding_window_view(series, window).T  # [w, K]
    left, singular, right_t = np.linalg.svd(traj, full_matrices=False)
    counts = _counts(length, window)
    rank = min(max_rank, singular.size)
    out = np.zeros((rank, length))
    for i in range(rank):
        out[i] = singular[i] * fftconvolve(left[:, i], right_t[i], mode="full")[:length] / counts
    return out


def univariate_ssa(table: np.ndarray, window: int, ranks: tuple[int, ...]) -> dict[int, np.ndarray]:
    values = np.asarray(table, dtype=np.float64)
    mean = values.mean(axis=0)
    centered = values - mean
    top = max(ranks)
    cumulative = {r: np.zeros_like(values) for r in ranks}
    for dim in range(values.shape[1]):
        components = univariate_components(centered[:, dim], window, top)
        running = np.cumsum(components, axis=0)
        for r in ranks:
            cumulative[r][:, dim] = running[min(r, running.shape[0]) - 1]
    return {r: cumulative[r] + mean for r in ranks}


def _hankelize(matrix: np.ndarray, length: int) -> np.ndarray:
    window, k = matrix.shape
    out = np.zeros(length)
    for i in range(window):
        out[i:i + k] += matrix[i]
    return out / _counts(length, window)


def multivariate_ssa(table: np.ndarray, window: int, ranks: tuple[int, ...]) -> dict[int, np.ndarray]:
    values = np.asarray(table, dtype=np.float64)
    length, dim = values.shape
    mean = values.mean(axis=0)
    centered = values - mean
    k = length - window + 1
    trajectories = [np.lib.stride_tricks.sliding_window_view(centered[:, d], window).T for d in range(dim)]  # each [w, K]
    covariance = sum(t @ t.T for t in trajectories)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    left = eigenvectors[:, order]
    out: dict[int, np.ndarray] = {}
    for r in ranks:
        basis = left[:, :min(r, window)]
        recon = np.empty_like(values)
        for d in range(dim):
            projected = basis @ (basis.T @ trajectories[d])
            recon[:, d] = _hankelize(projected, length)
        out[r] = recon + mean
    return out


def ssa_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    windows = TOD_WINDOWS if kind == "tod" else TID_WINDOWS
    ranks = TOD_RANKS if kind == "tod" else TID_RANKS
    out = []
    for window in windows:
        legal = tuple(r for r in ranks if _legal(length, window, r))
        if not legal:
            continue
        for family, method, function in (("ssa_univariate", "SSA (per dimension)", univariate_ssa),
                                         ("ssa_multivariate", "MSSA (joint)", multivariate_ssa)):
            reconstructed = function(table, window, legal)
            for r in legal:
                out.append(Candidate(
                    cid=f"{family}|w={window}|r={r}", family=family, method=method, sig={"window": window, "rank": r},
                    table=reconstructed[r].astype(np.float32), n_float=None, deployable=False, role="diagnostic",
                    overhead="Hankel rank is not a storage budget; no regenerating state is stored",
                    meta={"hankel_rank": r, "window": window, "trajectory_columns": length - window + 1,
                          "centered_per_dimension": True},
                ))
    return out
