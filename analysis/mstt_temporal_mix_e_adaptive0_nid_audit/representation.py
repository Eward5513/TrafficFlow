"""Q2–Q3 and the checkpoint-only part of Q6.

Comparisons require the same proven road order. Tables are never averaged
elementwise. Effective rank is the exponential entropy of the centered
squared singular-value shares.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_spatiotemporal_representation_audit.spectrum import (
    effective_rank,
    linear_cka,
    orthogonal_procrustes,
    participation_ratio,
    stable_rank,
    variance_dims,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    N_NODES,
    atomic_json,
    finite_float,
)


def spectrum_row(source: str, frequency: str, role: str, table: np.ndarray) -> dict[str, Any]:
    values = np.asarray(table, dtype=np.float64)
    if values.shape != (N_NODES, values.shape[1]):
        raise ValueError(f"{source} {frequency} NID shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{source} {frequency} NID is non-finite")
    norms = np.linalg.norm(values, axis=1)
    centered = values - values.mean(axis=0, keepdims=True)
    _left, singular, _right = np.linalg.svd(centered, full_matrices=False)
    energy = np.square(singular)
    total = float(energy.sum())
    shares = energy / total if total else np.zeros_like(energy)
    row: dict[str, Any] = {
        "source": source,
        "frequency": frequency,
        "role": role,
        "n_rows": int(values.shape[0]),
        "n_cols": int(values.shape[1]),
        "zero_norm_rows": int(np.count_nonzero(norms == 0.0)),
        "norm_min": float(norms.min()),
        "norm_p10": float(np.quantile(norms, 0.10)),
        "norm_p50": float(np.quantile(norms, 0.50)),
        "norm_p90": float(np.quantile(norms, 0.90)),
        "norm_max": float(norms.max()),
        "norm_mean": float(norms.mean()),
        "effective_rank": effective_rank(singular),
        "effective_rank_definition": "exp entropy of centered squared singular-value shares",
        "stable_rank": stable_rank(singular),
        "participation_ratio": participation_ratio(singular),
        "spectral_norm": float(singular[0]) if singular.size else 0.0,
        "frobenius_centered": float(np.linalg.norm(singular)),
    }
    row.update({f"explained_{index + 1}": float(shares[: index + 1].sum()) if total else 0.0 for index in range(min(8, shares.size))})
    row.update(variance_dims(singular))
    variances = centered.var(axis=0)
    for index, value in enumerate(variances.tolist()):
        row[f"dim_variance_{index}"] = float(value)
    return row


def similarity_row(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if left["road_ids_sha256"] != right["road_ids_sha256"]:
        return {
            "left": left["name"], "right": right["name"], "status": "blocked",
            "reason": "road order hashes differ; rows were not compared",
        }
    x = np.asarray(left["table"], dtype=np.float64)
    y = np.asarray(right["table"], dtype=np.float64)
    row = {
        "left": left["name"],
        "right": right["name"],
        "left_source": left["source"],
        "right_source": right["source"],
        "left_frequency": left["frequency"],
        "right_frequency": right["frequency"],
        "status": "ready",
        "linear_cka": linear_cka(x, y),
        "distance_spearman": _distance_spearman(x, y),
        "knn10_jaccard": _knn_jaccard(x, y, 10),
        "knn30_jaccard": _knn_jaccard(x, y, 30),
        "same_width": x.shape[1] == y.shape[1],
    }
    if x.shape == y.shape:
        row.update(orthogonal_procrustes(x, y))
    else:
        row["procrustes_disparity"] = None
        row["procrustes_note"] = "skipped because the tables have different widths"
    return row


def snapshot_rows(final_table: np.ndarray, final_labels: dict[int, np.ndarray], snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """CKA and raw-partition ARI against the inflow table, for files that actually exist."""
    from sklearn.metrics import adjusted_rand_score

    rows = []
    if not snapshots:
        return rows
    for item in snapshots:
        path = Path(item["path"])
        table = np.load(path, allow_pickle=False).astype(np.float64)
        if table.shape != final_table.shape or not np.isfinite(table).all():
            rows.append({"epoch": item["epoch"], "path": path.as_posix(), "status": "skipped", "reason": "shape or finite check failed"})
            continue
        spectrum = spectrum_row("snapshot", path.parent.name, path.name, table)
        row = {
            "epoch": item["epoch"],
            "sha256": item["sha256"],
            "path": path.as_posix(),
            "status": "ready",
            "linear_cka_to_inflow_checkpoint": linear_cka(table, final_table),
            "effective_rank": spectrum["effective_rank"],
        }
        for k, labels in final_labels.items():
            # One deterministic fit at seed 42 describes the saved table. It is not a new selection.
            fitted = _one_kmeans(table, int(k), 42)
            row[f"ari_k{k}"] = None if fitted is None else float(adjusted_rand_score(labels, fitted))
        rows.append(row)
    return rows


def write_representation(directory: Path, spectrum: list[dict[str, Any]], similarity: list[dict[str, Any]], snapshots: list[dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "spectrum.json", spectrum)
    atomic_json(directory / "similarity.json", similarity)
    atomic_json(directory / "snapshots.json", snapshots)


def _distance_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr

    left = pdist(x, metric="euclidean")
    right = pdist(y, metric="euclidean")
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return None
    coefficient = spearmanr(left, right).statistic
    return finite_float(coefficient)


def _knn_jaccard(x: np.ndarray, y: np.ndarray, k: int) -> float | None:
    if len(x) != len(y) or len(x) <= k:
        return None
    left = _neighbors(x, k)
    right = _neighbors(y, k)
    scores = []
    for a_row, b_row in zip(left, right):
        a = set(a_row.tolist())
        b = set(b_row.tolist())
        union = a | b
        scores.append(len(a & b) / len(union) if union else 0.0)
    return float(np.mean(scores))


def _neighbors(values: np.ndarray, k: int) -> np.ndarray:
    squared = np.sum((values[:, None, :] - values[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(squared, np.inf)
    return np.argpartition(squared, k, axis=1)[:, :k]


def _one_kmeans(table: np.ndarray, k: int, seed: int) -> np.ndarray | None:
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=seed, algorithm=_algorithm())
    labels = model.fit_predict(np.asarray(table, dtype=np.float64))
    if len(set(int(item) for item in labels.tolist())) != k:
        return None
    return labels.astype(np.int64)


_ALGORITHM: str | None = None


def _algorithm() -> str:
    global _ALGORITHM
    if _ALGORITHM is not None:
        return _ALGORITHM
    from sklearn.cluster import KMeans

    try:
        KMeans(n_clusters=2, n_init=1, random_state=0, algorithm="lloyd")
    except (TypeError, ValueError):
        _ALGORITHM = "auto"
        return _ALGORITHM
    _ALGORITHM = "lloyd"
    return _ALGORITHM
