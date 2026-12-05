"""Periodic cubic B-spline, piecewise-linear, and shared-day spline candidates.

Knots are fixed and uniform. Control values are fitted by least squares. The periodic wrap makes
the curve continuous in value and in its first two derivatives across the table boundary
(TOD: 23:55 to 00:00; TID: Sunday 23:55 to Monday 00:00).
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.basis import (
    DAY,
    day_basis,
    fit_least_squares,
    periodic_bspline_basis,
)
from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    linear_candidate,
)

TOD_BSPLINE_M = (4, 8, 12, 16, 24, 32, 48, 64, 96)
TID_BSPLINE_M = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
DAILY_BSPLINE_M = (8, 12, 16, 24, 32, 48, 64)
DAILY_LOWRANK = (1, 2, 3)
PLA_N = (8, 16, 24, 32, 48, 64, 96, 128)


def bspline_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    grid = TOD_BSPLINE_M if kind == "tod" else TID_BSPLINE_M
    length = table.shape[0]
    out = []
    for m in grid:
        spec = {"type": "bspline", "length": int(length), "count": int(m)}
        out.append(linear_candidate(f"bspline|M={m}", "bspline", "B-Spline", {"M": m}, table, spec))
    return out


def pla_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    out = []
    for n in PLA_N:
        spec = {"type": "pla", "length": int(length), "count": int(n)}
        out.append(linear_candidate(f"pla|N={n}", "pla", "PLA", {"N": n}, table, spec))
    if kind == "tid":
        for n in PLA_N:
            spec = {"type": "daytype", "length": int(length), "scheme": "shared", "kind": "pla", "order": int(n)}
            out.append(linear_candidate(f"pla_daily|shared|N={n}", "pla_daily_shared", "PLA daily shared", {"N": n, "scheme": "shared"}, table, spec))
    return out


def daily_lowrank_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    """TID: shared day spline + a low-rank weekday-specific correction in spline-coefficient space."""
    if kind != "tid":
        return []
    out = []
    values = np.asarray(table, dtype=np.float64).reshape(7, DAY, -1)
    d = values.shape[2]
    for m in DAILY_BSPLINE_M:
        psi = day_basis("bspline", m)
        per_day = np.stack([fit_least_squares(psi, values[day])[0] for day in range(7)], axis=0)  # [7, M, D]
        shared = per_day.mean(axis=0)
        residual = (per_day - shared).reshape(7, -1)
        left, singular, right = np.linalg.svd(residual, full_matrices=False)
        design_rank = int(np.linalg.matrix_rank(psi))
        for r in DAILY_LOWRANK:
            scores = (left[:, :r] * singular[:r]).astype(np.float32)  # [7, r]
            loading = right[:r].astype(np.float32)  # [r, M*D]
            shared32 = shared.astype(np.float32)
            recon = rebuild_daily_lowrank(m, shared32, scores, loading)
            n_float = design_rank * d + 7 * r + r * design_rank * d
            candidate = Candidate(
                cid=f"bspline_daily_lowrank|M={m}|r={r}", family="bspline_daily_lowrank", method="B-Spline daily shared + low-rank DOW",
                sig={"M": m, "r": r}, table=recon, n_float=n_float,
                meta={"design_rank": design_rank, "latent_rank": r, "independent_coefficients": n_float},
                recipe={"kind": "daily_lowrank", "count": int(m)},
                coef={"shared": shared32, "scores": scores, "loading": loading},
            )
            out.append(candidate)
    return out


def rebuild_daily_lowrank(count: int, shared: np.ndarray, scores: np.ndarray, loading: np.ndarray) -> np.ndarray:
    psi = periodic_bspline_basis(DAY, int(count))
    d = shared.shape[1]
    days = []
    for day in range(7):
        coef = shared.astype(np.float64) + (scores[day].astype(np.float64) @ loading.astype(np.float64)).reshape(int(count), d)
        days.append(psi @ coef)
    return np.concatenate(days, axis=0).astype(np.float32)
