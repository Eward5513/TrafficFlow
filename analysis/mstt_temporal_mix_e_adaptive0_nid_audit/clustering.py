"""KMeans over K=2..16 for raw rows and row-L2 rows.

Draws stay inside one process. BLAS threads are the process limit set by the
CLI; KMeans itself does not start extra jobs. A draw that loses a class is
kept as a failed draw and is not treated as a zero co-association.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    CLUSTER_SEEDS,
    N_NODES,
    array_sha256,
    atomic_json,
    atomic_npz,
    canonical_sha,
    done_matches,
    file_sha256,
    mark_done,
    mark_failed,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.representation import _algorithm


def prepare_matrix(table: np.ndarray, preprocess: str) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(table, dtype=np.float64)
    if values.shape[0] != N_NODES:
        raise ValueError(f"expected {N_NODES} roads, got {values.shape}")
    norms = np.linalg.norm(values, axis=1)
    zero_rows = np.flatnonzero(norms == 0.0)
    if preprocess == "raw":
        transformed = values
    elif preprocess == "row_l2":
        transformed = np.zeros_like(values)
        keep = norms > 0.0
        transformed[keep] = values[keep] / norms[keep, None]
    else:
        raise ValueError(f"unknown preprocess {preprocess}")
    info = {
        "preprocess": preprocess,
        "zero_norm_rows": int(zero_rows.size),
        "zero_norm_indices": [int(item) for item in zero_rows.tolist()],
        "zero_norm_policy": "kept at the origin; not dropped and not imputed",
        "scaling": "none" if preprocess == "raw" else "divide each nonzero row by its L2 norm",
        "excluded": "no per-dimension z-score",
    }
    return transformed, info


def shard_fingerprint(spec: dict[str, Any]) -> str:
    import sklearn

    return canonical_sha({
        **{key: spec[key] for key in (
            "source", "frequency", "preprocess", "k", "nid_sha256", "checkpoint_sha256", "seeds", "role",
        )},
        "algorithm": _algorithm(),
        "implementation": "kmeans-plus-plus-n-init-1-euclidean-v2",
        "sklearn": sklearn.__version__,
    })


def cluster_shard(spec: dict[str, Any]) -> dict[str, Any]:
    """Cluster one source, frequency, preprocess, and K. Safe to run in a forked worker."""
    destination = Path(spec["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    fingerprint = shard_fingerprint(spec)
    marker = destination / "done.json"
    if not spec.get("rerun") and done_matches(marker, fingerprint):
        try:
            cached = load_draws(destination)
            if (
                _valid_draws(cached, spec["seeds"], int(spec["k"]))
                and cached["summary"]["fingerprint"] == fingerprint
                and cached["summary"]["draws_sha256"] == file_sha256(destination / "draws.npz")
            ):
                return cached["summary"]
        except (OSError, ValueError, KeyError, RuntimeError):
            pass
    marker.unlink(missing_ok=True)
    try:
        stored = np.load(spec["table_path"], allow_pickle=False)
        if array_sha256(stored) != spec["nid_sha256"]:
            raise RuntimeError("NID cache hash does not match the identity manifest")
        matrix, prep = prepare_matrix(stored, spec["preprocess"])
        draws = [_fit_draw(matrix, int(spec["k"]), int(seed)) for seed in spec["seeds"]]
        usable = [draw for draw in draws if draw["status"] == "ok"]
        if not usable:
            raise RuntimeError("every KMeans draw failed")
        winner = min(usable, key=lambda draw: (float(draw["inertia"]), int(draw["seed"])))
        labels = np.stack([
            np.asarray(draw["labels"], dtype=np.int16) if draw["labels"] is not None else np.full(N_NODES, -1, dtype=np.int16)
            for draw in draws
        ])
        atomic_npz(
            destination / "draws.npz",
            labels=labels,
            inertia=np.asarray([draw["inertia"] if draw["inertia"] is not None else np.nan for draw in draws], dtype=np.float64),
            seeds=np.asarray([int(draw["seed"]) for draw in draws], dtype=np.int64),
            ok=np.asarray([draw["status"] == "ok" for draw in draws]),
        )
        summary = {
            "status": "complete" if len(usable) == len(draws) else "partial",
            "fingerprint": fingerprint,
            "draws_sha256": file_sha256(destination / "draws.npz"),
            "source": spec["source"],
            "frequency": spec["frequency"],
            "role": spec["role"],
            "preprocess": spec["preprocess"],
            "k": int(spec["k"]),
            "seeds": [int(seed) for seed in spec["seeds"]],
            "n_init": 1,
            "algorithm": _algorithm(),
            "init": "k-means++",
            "distance": "euclidean",
            "preprocess_detail": prep,
            "expected_draws": len(draws),
            "usable_draws": len(usable),
            "winner_seed": int(winner["seed"]),
            "winner_rule": "minimum inertia, then smaller seed",
            "winner_inertia": winner["inertia"],
            **_draw_agreement([draw["labels"] for draw in usable]),
            "draws": [{key: value for key, value in draw.items() if key != "labels"} for draw in draws],
        }
        atomic_json(destination / "summary.json", summary)
        if summary["status"] != "complete":
            mark_failed(destination / "failed.json", "one or more draws did not produce K nonempty classes", summary)
            return summary
        mark_done(marker, fingerprint, {"k": int(spec["k"]), "winner_seed": int(winner["seed"])})
        return summary
    except Exception as exc:
        mark_failed(destination / "failed.json", str(exc), {"fingerprint": fingerprint})
        return {"status": "failed", "reason": str(exc), **{
            key: spec[key] for key in ("source", "frequency", "preprocess", "k", "role")
        }}


def _fit_draw(matrix: np.ndarray, k: int, seed: int) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    try:
        model = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=seed, algorithm=_algorithm())
        labels = model.fit_predict(matrix).astype(np.int64)
        found = set(int(item) for item in labels.tolist())
        if found != set(range(k)):
            raise RuntimeError(f"classes present {sorted(found)}")
        sizes = np.bincount(labels, minlength=k)
        geometry = _geometry(matrix, labels, k)
        return {
            "status": "ok",
            "seed": seed,
            "inertia": float(model.inertia_),
            "silhouette": float(silhouette_score(matrix, labels, metric="euclidean")),
            "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
            "min_size": int(sizes.min()),
            "max_size": int(sizes.max()),
            "min_fraction": float(sizes.min() / labels.shape[0]),
            "labels": labels,
            **geometry,
        }
    except Exception as exc:
        return {
            "status": "failed", "seed": seed, "reason": str(exc), "inertia": None, "labels": None,
            "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
            "min_size": None, "max_size": None, "min_fraction": None,
        }


def _geometry(matrix: np.ndarray, labels: np.ndarray, k: int) -> dict[str, float]:
    from scipy.spatial.distance import pdist

    centroids = np.stack([matrix[labels == label].mean(axis=0) for label in range(k)])
    within = []
    for label in range(k):
        members = matrix[labels == label]
        if members.shape[0] < 2:
            continue
        within.append(float(pdist(members).mean()))
    between = float(pdist(centroids).mean()) if k > 1 else None
    return {
        "mean_within_pairwise_distance": float(np.mean(within)) if within else None,
        "mean_between_centroid_distance": between,
    }


def _draw_agreement(groups: list[np.ndarray]) -> dict[str, float | None]:
    from itertools import combinations

    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    pairs = list(combinations(groups, 2))
    return {
        f"mean_pairwise_{name}": float(np.mean([metric(left, right) for left, right in pairs])) if pairs else None
        for name, metric in (("ari", adjusted_rand_score), ("nmi", normalized_mutual_info_score))
    }


def load_draws(directory: Path) -> dict[str, Any]:
    summary = atomic_json_read(directory / "summary.json")
    with np.load(directory / "draws.npz", allow_pickle=False) as payload:
        labels = np.asarray(payload["labels"])
        seeds = np.asarray(payload["seeds"])
        ok = np.asarray(payload["ok"]).astype(bool)
    return {"summary": summary, "labels": labels, "seeds": seeds, "ok": ok}


def _valid_draws(draws: dict[str, Any], seeds, k: int) -> bool:
    labels, ok = draws["labels"], draws["ok"]
    return (
        draws["summary"].get("status") == "complete" and draws["summary"].get("winner_seed") in seeds
        and draws["summary"].get("usable_draws") == len(seeds)
        and np.array_equal(draws["seeds"], seeds) and ok.shape == (len(seeds),) and bool(ok.all())
        and labels.shape == (len(seeds), N_NODES) and labels.dtype.kind in "iu"
        and all(np.array_equal(np.unique(row), np.arange(k)) for row in labels)
    )


def atomic_json_read(path: Path) -> dict:
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import read_json

    payload = read_json(path, {})
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} is not a JSON object")
    return payload


def default_seeds() -> tuple[int, ...]:
    return CLUSTER_SEEDS
