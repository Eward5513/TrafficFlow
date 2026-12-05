"""One compression candidate, its honest storage budget, and shared fitting helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.basis import (
    fit_least_squares,
    make_basis,
    rebuild_linear,
)

FLOAT_BYTES = 4
NOMINAL_BUDGETS = (64, 128, 256, 512, 1024, 2048, 4096)


@dataclass
class Candidate:
    """A reconstructed identity table and what it costs to store.

    ``n_float`` counts independent stored float32 values (coefficients, factor matrices, mean
    vectors, class representatives). ``n_index`` counts stored integers (frequency indices,
    class labels, sparse positions) and ``index_bytes`` their packed size. ``None`` for
    ``n_float`` means the method has no deployable storage scheme and is a diagnostic only.
    """

    cid: str
    family: str
    method: str
    sig: dict[str, Any]
    table: np.ndarray
    n_float: int | None
    n_index: int = 0
    index_bytes: int = 0
    deployable: bool = True
    overhead: str = "fixed basis defined by (family, length, count); zero stored parameters"
    meta: dict[str, Any] = field(default_factory=dict)
    recipe: dict[str, Any] | None = None
    coef: dict[str, np.ndarray] = field(default_factory=dict)
    role: str = "compression"  # compression | control | intervention | diagnostic

    @property
    def storage_bytes(self) -> float:
        return float("nan") if self.n_float is None else FLOAT_BYTES * self.n_float + self.index_bytes

    @property
    def effective_params(self) -> float:
        """Float parameters plus indices counted as one parameter each (for the x axis of budget plots)."""
        return float("nan") if self.n_float is None else float(self.n_float + self.n_index)


def index_bits_bytes(count: int, cardinality: int) -> int:
    """Packed size in bytes of ``count`` integers each below ``cardinality``."""
    if cardinality <= 1 or count <= 0:
        return 0
    return int(math.ceil(count * math.ceil(math.log2(cardinality)) / 8.0))


def linear_candidate(cid: str, family: str, method: str, sig: dict[str, Any], target: np.ndarray,
                     basis_spec: dict[str, Any], *, deployable: bool = True, role: str = "compression",
                     n_index: int = 0, index_bytes: int = 0, overhead: str | None = None,
                     extra_meta: dict[str, Any] | None = None) -> Candidate:
    """Least-squares fit of ``target`` onto one fixed basis. Stored coefficients are float32."""
    phi = make_basis(basis_spec)
    solution, rank, cond = fit_least_squares(phi, target)
    coef = solution.astype(np.float32)
    table = rebuild_linear(basis_spec, coef)
    meta = {"basis_columns": int(phi.shape[1]), "design_rank": rank, "condition_number": cond,
            "independent_coefficients": rank * int(target.shape[1])}
    meta.update(extra_meta or {})
    candidate = Candidate(
        cid=cid, family=family, method=method, sig=sig, table=table,
        n_float=rank * int(target.shape[1]), n_index=n_index, index_bytes=index_bytes,
        deployable=deployable, meta=meta, recipe={"kind": "linear", "basis": basis_spec},
        coef={"coef": coef}, role=role,
    )
    if overhead:
        candidate.overhead = overhead
    return candidate


def centered_svd(table: np.ndarray):
    values = np.asarray(table, dtype=np.float64)
    mean = values.mean(axis=0)
    left, singular, right = np.linalg.svd(values - mean, full_matrices=False)
    return mean, left, singular, right


def pca_latent(table: np.ndarray, rank: int):
    """Centered SVD factors for rank ``rank``: mean [D], latent Z [L,r] = U_r S_r, loading W [r,D]."""
    mean, left, singular, right = centered_svd(table)
    r = min(int(rank), int(singular.size))
    return mean, left[:, :r] * singular[:r], right[:r], singular


def rebuild_two_stage(spec: dict[str, Any], coef: np.ndarray, factor: np.ndarray, mean: np.ndarray) -> np.ndarray:
    return rebuild_linear(spec, coef, factor, mean)


def two_stage_candidate(cid: str, family: str, method: str, sig: dict[str, Any], table: np.ndarray,
                        basis_spec: dict[str, Any], rank: int, *, role: str = "compression",
                        fit_first: str = "pca", overhead: str | None = None) -> Candidate:
    """``mu + Phi C W``: PCA to ``rank`` latent curves, then a fixed basis on those curves.

    ``fit_first='pca'`` fits C by least squares to the PCA latent curves. ``fit_first='basis'``
    projects onto the orthonormalised basis first and takes the low-rank factorisation of the
    coefficient matrix (Fourier-first / spline-first reduced rank).
    """
    values = np.asarray(table, dtype=np.float64)
    phi = make_basis(basis_spec)
    mean = values.mean(axis=0)
    centered = values - mean
    if fit_first == "pca":
        left, singular, right = np.linalg.svd(centered, full_matrices=False)
        r = min(int(rank), int(singular.size))
        latent = left[:, :r] * singular[:r]
        coef, design_rank, cond = fit_least_squares(phi, latent)
        factor = right[:r]
        used_rank = r
    else:
        # Orthonormalise the (possibly non-orthogonal) basis, project, then reduce the rank of the
        # coefficient matrix. Frobenius-optimal inside the basis span. The stored coefficients are
        # expressed in the original columns of Phi so the rebuild rule stays ``Phi C W``.
        u_phi, s_phi, vt_phi = np.linalg.svd(phi, full_matrices=False)
        design_rank = int(np.sum(s_phi > s_phi[0] * max(phi.shape) * np.finfo(float).eps))
        cond = float(s_phi[0] / s_phi[design_rank - 1])
        orthonormal = u_phi[:, :design_rank]
        projected = orthonormal.T @ centered
        left, singular, right = np.linalg.svd(projected, full_matrices=False)
        r = min(int(rank), int(singular.size))
        coordinate_latent = left[:, :r] * singular[:r]
        coef = vt_phi[:design_rank].T @ (coordinate_latent / s_phi[:design_rank, None])
        factor = right[:r]
        used_rank = r
    coef32 = coef.astype(np.float32)
    factor32 = factor.astype(np.float32)
    mean32 = mean.astype(np.float32)
    recon = rebuild_linear(basis_spec, coef32, factor32, mean32)
    n_float = int(design_rank) * used_rank + used_rank * int(values.shape[1]) + int(values.shape[1])
    candidate = Candidate(
        cid=cid, family=family, method=method, sig=sig, table=recon, n_float=n_float,
        meta={"basis_columns": int(phi.shape[1]), "design_rank": int(design_rank), "condition_number": cond,
              "latent_rank": used_rank, "fit_first": fit_first},
        recipe={"kind": "two_stage", "basis": basis_spec}, coef={"coef": coef32, "factor": factor32, "mean": mean32},
        role=role,
    )
    if overhead:
        candidate.overhead = overhead
    return candidate


def cluster_candidate(cid: str, family: str, method: str, sig: dict[str, Any], table: np.ndarray, labels: np.ndarray,
                      representatives: np.ndarray, *, role: str = "compression", overhead: str = "") -> Candidate:
    labels = np.asarray(labels, dtype=np.int64)
    reps = np.asarray(representatives, dtype=np.float32)
    k = int(reps.shape[0])
    recon = reps[labels].astype(np.float32)
    return Candidate(
        cid=cid, family=family, method=method, sig=sig, table=recon,
        n_float=k * int(reps.shape[1]), n_index=int(labels.size), index_bytes=index_bits_bytes(int(labels.size), k),
        overhead=overhead or "one class label per time slot stored with ceil(log2 K) bits",
        meta={"classes": k, "min_class_size": int(np.bincount(labels).min()), "max_class_size": int(np.bincount(labels).max())},
        recipe={"kind": "cluster"}, coef={"labels": labels.astype(np.int32), "representatives": reps}, role=role,
    )


def table_only(cid: str, family: str, method: str, sig: dict[str, Any], table: np.ndarray, *, role: str,
               n_float: int | None, deployable: bool = False, overhead: str = "", meta: dict[str, Any] | None = None) -> Candidate:
    """Intervention or diagnostic table with no claim of a deployable storage scheme unless ``n_float`` is given."""
    return Candidate(
        cid=cid, family=family, method=method, sig=sig, table=np.asarray(table, dtype=np.float32), n_float=n_float,
        deployable=deployable, overhead=overhead, meta=dict(meta or {}), recipe={"kind": "table"}, role=role,
    )


def rebuild_candidate(candidate: Candidate) -> np.ndarray | None:
    """Reproduce the evaluated table from stored coefficients and the deterministic rule. ``None`` when not applicable."""
    recipe = candidate.recipe or {}
    kind = recipe.get("kind")
    if kind == "linear":
        return rebuild_linear(recipe["basis"], candidate.coef["coef"])
    if kind == "two_stage":
        return rebuild_linear(recipe["basis"], candidate.coef["coef"], candidate.coef["factor"], candidate.coef["mean"])
    if kind == "cluster":
        return candidate.coef["representatives"][candidate.coef["labels"].astype(np.int64)].astype(np.float32)
    if kind == "mean_loading":
        return (candidate.coef["scores"].astype(np.float64) @ candidate.coef["loading"].astype(np.float64)
                + candidate.coef["mean"].astype(np.float64).reshape(1, -1)).astype(np.float32)
    if kind == "daily_lowrank":
        from analysis.mstt_temporal_identity_compression_audit.spline import rebuild_daily_lowrank

        return rebuild_daily_lowrank(int(recipe["count"]), candidate.coef["shared"], candidate.coef["scores"],
                                     candidate.coef["loading"])
    if kind == "fft_perdim":
        from analysis.mstt_temporal_identity_compression_audit.fourier import rebuild_fft_perdim

        return rebuild_fft_perdim(candidate.coef["keep_index"], candidate.coef["values"], int(recipe["length"]))
    if kind == "haar":
        from analysis.mstt_temporal_identity_compression_audit.wavelet import rebuild_haar

        return rebuild_haar(candidate.coef, recipe)
    return None
