"""Compression candidates of the NID table (1406 x 16) with an honest storage cost for each.

Families (A-F in the report):
  A ``pca_rank``           mean + rank-r centered PCA, stored scores N*r + loading r*D + mean D
  B ``kmeans_centroid``    class centroid for K in the K grid, stored K*D floats + one label per road
  C ``kmeans_representative`` the road nearest the centroid, same storage as B
  D ``kmeans_pca_residual`` class centroid + rank-r PCA of the within-class residual
  E ``pca95_kmeans``       K-means in the 95% centered PCA subspace, replaced by the members' mean in the full space
  F ``quantize``           uniform scalar quantization per dimension, b bits per value, scale/offset per dimension
Controls: original, zero, global mean, three row shuffles. Which of these deserve replay is decided by the
screening stage, never here. A road keeps its own index; a shuffle destroys only the road-to-row pairing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from analysis.mstt_id_joint_audit.common import K_GRID, array_sha256
from analysis.mstt_id_pretrain import multik
from analysis.mstt_temporal_identity_compression_audit.compression_metrics import linear_cka

FLOAT_BYTES = 4
PCA_RANKS = (1, 2, 3, 4, 6, 8, 10, 12)
RESIDUAL_RANKS = (1, 2, 4)
RESIDUAL_KS = (4, 8, 16, 32, 64)
QUANT_BITS = (2, 3, 4, 6, 8)
SHUFFLE_SEEDS = (42, 43, 44)
NOMINAL_BUDGETS = (256, 512, 1024, 2048, 4096, 8192, 16384)


def index_bytes(count: int, cardinality: int) -> int:
    if cardinality <= 1 or count <= 0:
        return 0
    return int(math.ceil(count * math.ceil(math.log2(cardinality)) / 8.0))


def static_metrics(original: np.ndarray, recon: np.ndarray) -> dict[str, Any]:
    e = np.asarray(original, dtype=np.float64)
    r = np.asarray(recon, dtype=np.float64)
    if r.shape != e.shape or not np.isfinite(r).all():
        raise RuntimeError("candidate has the wrong shape or a non-finite value")
    diff = r - e
    ec, rc = e - e.mean(axis=0), r - r.mean(axis=0)
    fe, fc = float(np.linalg.norm(e)), float(np.linalg.norm(ec))
    row_error = np.linalg.norm(diff, axis=1)
    dot = np.sum(e * r, axis=1)
    norms = np.linalg.norm(e, axis=1) * np.linalg.norm(r, axis=1)
    cosine = np.divide(dot, norms, out=np.full(e.shape[0], np.nan), where=norms > 0)
    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))), "mae": float(np.mean(np.abs(diff))),
        "rel_frobenius": float(np.linalg.norm(diff) / fe) if fe > 0 else float("nan"),
        "centered_rel_frobenius": float(np.linalg.norm(rc - ec) / fc) if fc > 0 else float("nan"),
        "explained_variance_centered": float(1.0 - np.sum((rc - ec) ** 2) / np.sum(ec ** 2)) if fc > 0 else float("nan"),
        "linear_cka": linear_cka(e, r),
        "row_cosine_mean": float(np.nanmean(cosine)) if np.isfinite(cosine).any() else float("nan"),
        "row_cosine_p05": float(np.nanquantile(cosine, 0.05)) if np.isfinite(cosine).any() else float("nan"),
        "row_error_mean": float(row_error.mean()), "row_error_p95": float(np.quantile(row_error, 0.95)),
        "row_error_max": float(row_error.max()), "row_norm_ratio_mean": float(np.mean(np.linalg.norm(r, axis=1) / np.maximum(np.linalg.norm(e, axis=1), 1e-12))),
    }


def _candidate(cid: str, family: str, method: str, sig: dict, table: np.ndarray, *, role: str = "compression", n_float: int | None,
               n_index: int = 0, idx_bytes: int = 0, deployable: bool = True, overhead: str = "") -> dict[str, Any]:
    table = np.asarray(table, dtype=np.float32)
    effective = None if n_float is None else float(n_float + n_index)
    return {"cid": cid, "family": family, "method": method, "sig": sig, "role": role, "table": table, "deployable": deployable,
            "n_float": n_float, "n_index": n_index, "index_bytes": idx_bytes,
            "storage_bytes": None if n_float is None else float(FLOAT_BYTES * n_float + idx_bytes),
            "effective_params": effective, "overhead": overhead}


def pca_parts(table: np.ndarray):
    values = np.asarray(table, dtype=np.float64)
    mean = values.mean(axis=0)
    left, singular, right = np.linalg.svd(values - mean, full_matrices=False)
    return mean, left, singular, right


def pca_reconstruction(table: np.ndarray, rank: int) -> np.ndarray:
    mean, left, singular, right = pca_parts(table)
    r = min(int(rank), singular.size)
    return (left[:, :r] * singular[:r]) @ right[:r] + mean


def class_centroids(values: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    centers = np.zeros((k, values.shape[1]), dtype=np.float64)
    for label in range(k):
        members = labels == label
        centers[label] = values[members].mean(axis=0) if members.any() else values.mean(axis=0)
    return centers


def quantize(table: np.ndarray, bits: int) -> np.ndarray:
    values = np.asarray(table, dtype=np.float64)
    low, high = values.min(axis=0), values.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    levels = (1 << int(bits)) - 1
    code = np.rint((values - low) / span * levels)
    return code / levels * span + low


def build(table: np.ndarray, fits: dict[int, dict[str, Any]], pca95: dict[int, dict[str, Any]] | None) -> list[dict[str, Any]]:
    """``fits[k]`` holds ``labels``, ``reps`` (row indices), ``centers`` of the winning raw-16 K-means fit."""
    values = np.asarray(table, dtype=np.float64)
    n, d = values.shape
    out: list[dict[str, Any]] = [
        _candidate("original", "control", "Original", {}, table, role="control", n_float=int(table.size)),
        _candidate("zero", "control", "Zero", {}, np.zeros_like(table), role="control", n_float=0, deployable=False),
        _candidate("global_mean", "control", "Global mean row", {}, np.tile(values.mean(axis=0), (n, 1)), role="control", n_float=d),
    ]
    for seed in SHUFFLE_SEEDS:
        permutation = np.random.default_rng(seed).permutation(n)
        out.append(_candidate(f"shuffle|seed={seed}", "control", f"Row shuffle {seed}", {"seed": seed}, table[permutation],
                              role="control", n_float=int(table.size), deployable=False,
                              overhead="same rows assigned to the wrong roads; keeps the marginal distribution"))
    for rank in PCA_RANKS:
        out.append(_candidate(f"A|pca_rank|r={rank}", "A_pca_rank", "PCA rank", {"rank": rank}, pca_reconstruction(table, rank),
                              n_float=rank * (n + d) + d, overhead="scores N*r, loading r*D, mean D"))
    mean, left, singular, right = pca_parts(table)
    for k in K_GRID:
        fit = fits[k]
        labels, reps = np.asarray(fit["labels"], dtype=np.int64), np.asarray(fit["reps"], dtype=np.int64)
        centers = class_centroids(values, labels, k)
        idx = index_bytes(n, k)
        out.append(_candidate(f"B|kmeans_centroid|k={k}", "B_kmeans_centroid", "K-means centroid", {"k": k}, centers[labels],
                              n_float=k * d, n_index=n, idx_bytes=idx, overhead="K centroids + one label per road"))
        out.append(_candidate(f"C|kmeans_representative|k={k}", "C_kmeans_representative", "K-means representative road", {"k": k},
                              np.asarray(table)[reps][labels], n_float=k * d, n_index=n, idx_bytes=idx,
                              overhead="one real road per class + one label per road"))
        if k in RESIDUAL_KS:
            residual = values - centers[labels]
            r_mean = residual.mean(axis=0)
            u, s, vt = np.linalg.svd(residual - r_mean, full_matrices=False)
            for rank in RESIDUAL_RANKS:
                recon = centers[labels] + r_mean + (u[:, :rank] * s[:rank]) @ vt[:rank]
                out.append(_candidate(f"D|kmeans_pca_residual|k={k}|r={rank}", "D_kmeans_pca_residual", "K-means centroid + low-rank residual",
                                      {"k": k, "rank": rank}, recon, n_float=k * d + rank * (n + d) + d, n_index=n, idx_bytes=idx,
                                      overhead="centroids + labels + rank-r residual scores/loading/mean"))
        if pca95 is not None and k in pca95:
            labels95 = np.asarray(pca95[k]["labels"], dtype=np.int64)
            centers95 = class_centroids(values, labels95, k)
            out.append(_candidate(f"E|pca95_kmeans|k={k}", "E_pca95_kmeans", "K-means in the 95% PCA subspace", {"k": k},
                                  centers95[labels95], n_float=k * d, n_index=n, idx_bytes=index_bytes(n, k),
                                  overhead="clusters from PCA95 coordinates; stored values are the members' mean in the full space"))
    for bits in QUANT_BITS:
        out.append(_candidate(f"F|quantize|b={bits}", "F_quantize", "Uniform scalar quantization", {"bits": bits}, quantize(table, bits),
                              n_float=2 * d, n_index=n * d, idx_bytes=int(math.ceil(n * d * bits / 8.0)),
                              overhead="per-dimension scale and offset + b-bit code per value"))
    ids = [row["cid"] for row in out]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate NID candidate ids")
    return out


def describe(candidates: list[dict[str, Any]], table: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for index, candidate in enumerate(candidates):
        rows.append({
            "index": index, "lib": "lib_nid.npz", **{key: candidate[key] for key in (
                "cid", "family", "method", "sig", "role", "deployable", "n_float", "n_index", "index_bytes", "storage_bytes",
                "effective_params", "overhead")},
            "table_sha256": array_sha256(candidate["table"]), "metrics": static_metrics(table, candidate["table"]),
        })
    return rows


def select_for_replay(rows: list[dict]) -> list[dict]:
    """Controls plus, per family and nominal budget, the lowest static relative error within the budget."""
    chosen: dict[str, dict] = {}
    for row in rows:
        if row["role"] == "control":
            chosen[row["cid"]] = {"cid": row["cid"], "index": row["index"], "lib": row["lib"], "family": row["family"],
                                  "role": row["role"], "budget_tag": None}
    compression = [row for row in rows if row["role"] == "compression" and row["deployable"] and row["n_float"] is not None]
    for family in sorted({row["family"] for row in compression}):
        members = [row for row in compression if row["family"] == family]
        for budget in NOMINAL_BUDGETS:
            fit = [row for row in members if row["effective_params"] <= budget]
            if not fit:
                continue
            best = min(fit, key=lambda row: (row["metrics"]["rel_frobenius"], row["effective_params"], row["cid"]))
            entry = chosen.setdefault(best["cid"], {"cid": best["cid"], "index": best["index"], "lib": best["lib"], "family": family,
                                                    "role": "compression", "budget_tag": []})
            entry["budget_tag"] = (entry["budget_tag"] or []) + [budget]
    # every K of the two plain K-means families and every PCA rank is cheap enough to screen on 192 windows
    for row in compression:
        if row["family"] in ("A_pca_rank", "B_kmeans_centroid", "C_kmeans_representative") and row["cid"] not in chosen:
            chosen[row["cid"]] = {"cid": row["cid"], "index": row["index"], "lib": row["lib"], "family": row["family"],
                                  "role": "compression", "budget_tag": None}
    return list(chosen.values())
