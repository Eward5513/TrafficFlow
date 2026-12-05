"""Discrete controls: Euclidean K-means classes, random equal-size classes, time-ordered
segments, and train-flow quantile classes.

K-means is run on the table rows alone (same rule as the earlier identity audit: sklearn,
Euclidean, ``n_init=10``, ``random_state=0``). Quantile classes use only the training-period
network inflow per identity row (``load_identity.slot_mean_flow``); validation and test labels
never form a class. Every hard class scheme stores one label per time slot, and that mapping is
counted in the byte budget.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_id_pretrain.multik import nearest_member, random_partition
from analysis.mstt_temporal_identity_compression_audit.basis import paa_basis
from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    cluster_candidate,
    linear_candidate,
)

K_GRID = (1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64)
KMEANS_SEED = 0
KMEANS_N_INIT = 10
RANDOM_SEED = 43


def kmeans_labels(table: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(table, dtype=np.float64)
    if k == 1:
        return np.zeros(values.shape[0], dtype=np.int64)
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=int(k), n_init=KMEANS_N_INIT, random_state=KMEANS_SEED)
    return model.fit_predict(values).astype(np.int64)


def _relabel_by_first_member(labels: np.ndarray) -> np.ndarray:
    order = {}
    out = np.empty_like(labels)
    for index, label in enumerate(labels):
        if label not in order:
            order[label] = len(order)
        out[index] = order[label]
    return out


def centroids(table: np.ndarray, labels: np.ndarray) -> np.ndarray:
    values = np.asarray(table, dtype=np.float64)
    return np.stack([values[labels == c].mean(axis=0) for c in range(int(labels.max()) + 1)]).astype(np.float32)


def member_representatives(table: np.ndarray, labels: np.ndarray) -> np.ndarray:
    values = np.asarray(table, dtype=np.float64)
    reps = []
    for c in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == c)
        reps.append(int(nearest_member(values, members, values[members].mean(axis=0))))
    return np.asarray(table, dtype=np.float32)[np.asarray(reps)]


def quantile_labels(flow: np.ndarray, k: int) -> np.ndarray:
    """``k`` equal-count classes by rank of the train mean flow; ties keep table order."""
    order = np.lexsort((np.arange(flow.size), flow))
    ranks = np.empty(flow.size, dtype=np.int64)
    ranks[order] = np.arange(flow.size)
    return np.minimum(ranks * int(k) // flow.size, int(k) - 1)


def cluster_candidates(kind: str, table: np.ndarray, train_flow: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    out = []
    for k in K_GRID:
        if k > length:
            continue
        labels = _relabel_by_first_member(kmeans_labels(table, k))
        out.append(cluster_candidate(f"kmeans_rep|K={k}", "kmeans_rep", "K-means real-member representative", {"K": k},
                                     table, labels, member_representatives(table, labels)))
        out.append(cluster_candidate(f"kmeans_centroid|K={k}", "kmeans_centroid", "K-means centroid", {"K": k},
                                     table, labels, centroids(table, labels)))
        random_labels = _relabel_by_first_member(random_partition(labels, RANDOM_SEED)) if k > 1 else labels
        out.append(cluster_candidate(f"random_group|K={k}", "random_group", "Random equal-size classes (class mean)", {"K": k, "seed": RANDOM_SEED},
                                     table, random_labels, centroids(table, random_labels)))
        spec = {"type": "paa", "length": int(length), "count": int(k)}
        out.append(linear_candidate(f"paa|K={k}", "paa", "Time-ordered uniform segments (PAA)", {"K": k}, table, spec,
                                    overhead="segment boundaries are the fixed even split; no labels stored"))
        quantile = quantile_labels(train_flow, k)
        out.append(cluster_candidate(f"flow_quantile|K={k}", "flow_quantile", "Train-flow quantile classes (class mean)", {"K": k},
                                     table, quantile, centroids(table, quantile)))
    return out
