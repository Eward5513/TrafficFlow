"""Centered-SVD (PCA) compression and PCA-direction interventions.

``E = mu + U S V^T``. A rank-r candidate stores the L x r score matrix, the r x D loading
matrix and the D-vector mean, so ``P = L r + r D + D``. It never claims r numbers.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    centered_svd,
    table_only,
)

PCA_RANKS = (1, 2, 3, 4, 6, 8, 10, 12, 16)


def pca_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length, dim = table.shape
    mean, left, singular, right = centered_svd(table)
    out = []
    for rank in PCA_RANKS:
        if rank > dim:
            continue
        scores = (left[:, :rank] * singular[:rank]).astype(np.float32)
        loading = right[:rank].astype(np.float32)
        mean32 = mean.astype(np.float32)
        recon = (scores.astype(np.float64) @ loading.astype(np.float64) + mean32.astype(np.float64)).astype(np.float32)
        explained = float((singular[:rank] ** 2).sum() / max((singular ** 2).sum(), 1e-30))
        candidate = Candidate(
            cid=f"pca|r={rank}", family="pca", method="PCA", sig={"rank": rank}, table=recon,
            n_float=length * rank + rank * dim + dim,
            meta={"latent_rank": rank, "cumulative_explained_variance": explained,
                  "factor_note": "L x r scores + r x D loadings + D mean; not r parameters"},
            recipe={"kind": "mean_loading"}, coef={"scores": scores, "loading": loading, "mean": mean32},
        )
        out.append(candidate)
    return out


def pca_interventions(kind: str, table: np.ndarray) -> list[Candidate]:
    """Keep or remove individual principal directions of the original table (PC1-PC4 and the rest)."""
    mean, left, singular, right = centered_svd(table)
    scores = left * singular  # [L, D]
    out = []

    def compose(use: list[int]) -> np.ndarray:
        if not use:
            return np.tile(mean, (table.shape[0], 1))
        return scores[:, use] @ right[use] + mean

    count = int(singular.size)
    rest = list(range(4, count))
    for pc in range(min(4, count)):
        out.append(table_only(f"pc|keep_only|{pc + 1}", "pca_intervention", f"keep only PC{pc + 1}", {"pc": pc + 1, "mode": "keep_only"},
                              compose([pc]), role="intervention", n_float=None, overhead="out-of-distribution probe"))
        out.append(table_only(f"pc|remove|{pc + 1}", "pca_intervention", f"remove PC{pc + 1}", {"pc": pc + 1, "mode": "remove"},
                              compose([i for i in range(count) if i != pc]), role="intervention", n_float=None,
                              overhead="out-of-distribution probe"))
    if rest:
        out.append(table_only("pc|keep_only|rest", "pca_intervention", "keep only PC5 and beyond", {"pc": "rest", "mode": "keep_only"},
                              compose(rest), role="intervention", n_float=None, overhead="out-of-distribution probe"))
        out.append(table_only("pc|remove|top4", "pca_intervention", "remove PC1-PC4", {"pc": "top4", "mode": "remove"},
                              compose(rest), role="intervention", n_float=None, overhead="out-of-distribution probe"))
        out.append(table_only("pc|keep_only|top4", "pca_intervention", "keep only PC1-PC4", {"pc": "top4", "mode": "keep_only"},
                              compose(list(range(4))), role="intervention", n_float=None, overhead="out-of-distribution probe"))
    return out
