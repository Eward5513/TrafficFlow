"""Joint time-basis and low-rank compression ``E_hat = mu + Phi C W``.

* ``Fourier+PCA``: centered SVD first, then a Fourier basis fitted to the rank-r latent curves.
* ``Fourier-first reduced rank``: project the centered table onto the orthonormalised Fourier
  span first, then take a rank-r factorisation of the coefficients. Not assumed equal to the
  PCA-first order; both are scored separately.
* ``B-Spline+PCA``: periodic cubic B-spline on the latent curves.

Fourier columns: DC plus ``K`` frequencies from ``basis.ladder_freqs``. TOD uses 1..K. TID uses
the nested ladder that alternates day harmonics and low week frequencies, so the day cycle is
present from the smallest budget on.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.basis import ladder_freqs
from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    two_stage_candidate,
)

JOINT_RANKS = (1, 2, 4, 6, 8)
FOURIER_M = (9, 17, 33, 65, 129)
SPLINE_M = (8, 16, 24, 32, 48, 64)


def _fourier_spec(kind: str, length: int, columns: int) -> dict:
    k = (columns - 1) // 2
    return {"type": "fourier", "length": int(length), "freqs": [0] + ladder_freqs(kind, k)}


def fourier_pca_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    out = []
    length, dim = table.shape
    for m in FOURIER_M:
        if (m - 1) // 2 * 2 > length:
            continue
        spec = _fourier_spec(kind, length, m)
        for rank in JOINT_RANKS:
            if rank > dim:
                continue
            out.append(two_stage_candidate(
                f"fourier_pca|M={m}|r={rank}", "fourier_pca", "Fourier+PCA", {"M": m, "rank": rank}, table, spec, rank,
                fit_first="pca",
            ))
    return out


def fourier_first_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    out = []
    length, dim = table.shape
    for m in FOURIER_M:
        if (m - 1) // 2 * 2 > length:
            continue
        spec = _fourier_spec(kind, length, m)
        for rank in JOINT_RANKS:
            if rank > dim:
                continue
            out.append(two_stage_candidate(
                f"fourier_first_rr|M={m}|r={rank}", "fourier_first_rr", "Fourier-first reduced rank",
                {"M": m, "rank": rank}, table, spec, rank, fit_first="basis",
            ))
    return out


def bspline_pca_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    out = []
    length, dim = table.shape
    for m in SPLINE_M:
        spec = {"type": "bspline", "length": int(length), "count": int(m)}
        for rank in JOINT_RANKS:
            if rank > dim:
                continue
            out.append(two_stage_candidate(
                f"bspline_pca|M={m}|r={rank}", "bspline_pca", "B-Spline+PCA", {"M": m, "rank": rank}, table, spec, rank,
                fit_first="pca",
            ))
    return out
