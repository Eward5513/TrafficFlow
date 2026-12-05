"""Shared pieces for the multi-K identity audit: K-means scan, real-member representatives, spectra.

Everything here is pure numpy/scikit-learn on the learned 16-d rows. Flow, weekday,
and road attributes never enter a clustering; they only describe the classes afterwards.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

K_GRID = (1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32)
CLUSTER_SEEDS = (0, 1, 2, 3, 4)
N_INIT = 10
SILHOUETTE_TIE = 0.01


# ---------------------------------------------------------------- hashing and io

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode())
    digest.update(str(values.dtype).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp.npy"
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(temporary, path)


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"not JSON serializable: {type(value)}")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return "" if not np.isfinite(value) else float(value)
    if value is None:
        return ""
    return value


def read_json(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


# ---------------------------------------------------------------- run and table access

def identity_axis(run_dir: Path) -> str:
    resolved = read_json(Path(run_dir) / "resolved_config.json")
    model = resolved.get("model_config") if isinstance(resolved.get("model_config"), dict) else {}
    axis = str(model.get("pretrain_id_axis") or resolved.get("pretrain_id_axis") or "")
    if axis not in {"week", "road"}:
        raise SystemExit(f"{run_dir} is not a week/road pretraining run ({axis!r})")
    return axis


def checkpoint_table(run_dir: Path, name: str = "best_checkpoint.pt") -> tuple[str, np.ndarray, dict]:
    from reimplementation.common.utils.checkpoint import load_checkpoint

    axis = identity_axis(run_dir)
    checkpoint = load_checkpoint(Path(run_dir) / name, map_location="cpu")
    key = "embedding.week_embedding.weight" if axis == "week" else "embedding.node_embedding.weight"
    weight = checkpoint["model_state_dict"][key].detach().cpu().numpy().astype(np.float32)
    return axis, weight, checkpoint


def read_nodes(run_dir: Path) -> list[str]:
    with (Path(run_dir) / "monitoring/identity/nodes.csv").open(encoding="utf-8", newline="") as handle:
        return [row["edge_id"] for row in csv.DictReader(handle)]


# ---------------------------------------------------------------- spectra

def spectrum_report(table: np.ndarray, init: np.ndarray | None = None) -> dict[str, Any]:
    """PCA spectrum of the centered rows and the three rank definitions, kept separate.

    entropy_effective_rank = exp(H(p)), p = lambda / sum(lambda);
    participation_ratio    = (sum lambda)^2 / sum(lambda^2).
    """
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = np.square(singular) / max(values.shape[0] - 1, 1)
    total = float(eigenvalues.sum())
    share = eigenvalues / total if total > 0 else np.zeros_like(eigenvalues)
    positive = share[share > 0]
    entropy_rank = float(np.exp(-(positive * np.log(positive)).sum())) if positive.size else 0.0
    denominator = float(np.square(eigenvalues).sum())
    participation = float(total * total / denominator) if denominator > 0 else 0.0
    cumulative = np.cumsum(share)
    payload: dict[str, Any] = {
        "rows": int(values.shape[0]),
        "dims": int(values.shape[1]),
        "total_variance": total,
        "entropy_effective_rank": entropy_rank,
        "participation_ratio": participation,
        "dims_for_90pct": int(np.searchsorted(cumulative, 0.90 - 1e-12) + 1) if total > 0 else 0,
        "dims_for_95pct": int(np.searchsorted(cumulative, 0.95 - 1e-12) + 1) if total > 0 else 0,
        "dims_for_99pct": int(np.searchsorted(cumulative, 0.99 - 1e-12) + 1) if total > 0 else 0,
        "mean_row_norm": float(np.linalg.norm(values, axis=1).mean()),
        "eigenvalues": eigenvalues.tolist(),
        "cumulative_explained": cumulative.tolist(),
    }
    for rank in (1, 2, 3, 4, 8):
        payload[f"pc{rank}_cumulative"] = float(cumulative[min(rank, cumulative.size) - 1]) if cumulative.size else 0.0
    if init is not None:
        delta = np.linalg.norm(values - np.asarray(init, dtype=np.float64), axis=1)
        init_norm = np.linalg.norm(np.asarray(init, dtype=np.float64), axis=1)
        payload.update({
            "init_distance_mean": float(delta.mean()),
            "init_distance_p05": float(np.quantile(delta, 0.05)),
            "init_distance_p50": float(np.quantile(delta, 0.50)),
            "init_distance_p95": float(np.quantile(delta, 0.95)),
            "init_distance_max": float(delta.max()),
            "init_distance_over_init_norm_p50": float(np.quantile(delta / np.maximum(init_norm, 1e-12), 0.5)),
        })
    return payload


# ---------------------------------------------------------------- clustering

def nearest_member(values: np.ndarray, members: np.ndarray, center: np.ndarray) -> int:
    distance = np.linalg.norm(values[members] - center, axis=1)
    best = float(distance.min())
    tied = members[np.flatnonzero(np.abs(distance - best) <= 1e-12)]
    return int(tied.min())


def materialize(table: np.ndarray, raw: np.ndarray, k: int):
    """Relabel by increasing representative row. Representative = real member nearest the class mean."""
    values = np.asarray(table, dtype=np.float64)
    if k == 1:
        center = values.mean(axis=0, keepdims=True)
        labels = np.zeros(values.shape[0], dtype=np.int64)
        return labels, [nearest_member(values, np.arange(values.shape[0]), center[0])], center
    reps = []
    for label in range(k):
        members = np.flatnonzero(raw == label)
        if members.size == 0:
            raise SystemExit(f"fit has an empty class {label} at K={k}")
        reps.append(nearest_member(values, members, values[members].mean(axis=0)))
    order = sorted(range(k), key=lambda label: (reps[label], label))
    remap = {old: new for new, old in enumerate(order)}
    labels = np.asarray([remap[int(label)] for label in raw], dtype=np.int64)
    centers = np.vstack([values[labels == label].mean(axis=0) for label in range(k)])
    return labels, [reps[old] for old in order], centers


def within_between(values: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    grand = values.mean(axis=0)
    total = float(np.square(values - grand).sum())
    within = float(np.square(values - centers[labels]).sum())
    counts = np.bincount(labels, minlength=centers.shape[0]).astype(np.float64)
    between = float((counts[:, None] * np.square(centers - grand)).sum())
    return {
        "total_ss": total,
        "within_ss": within,
        "between_ss": between,
        "within_fraction": within / total if total > 0 else float("nan"),
        "between_fraction": between / total if total > 0 else float("nan"),
        "within_variance_per_row": within / values.shape[0],
        "between_variance_per_row": between / values.shape[0],
    }


def scan(table: np.ndarray) -> dict[int, dict[str, Any]]:
    """Fit every K over every cluster seed. Returns per-K fits, summary, and the winning fit."""
    import sklearn
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score

    values = np.asarray(table, dtype=np.float64)
    unique_rows = int(np.unique(values, axis=0).shape[0])
    result: dict[int, dict[str, Any]] = {}
    for k in K_GRID:
        fits: list[dict[str, Any]] = []
        label_sets: dict[int, np.ndarray] = {}
        if k == 1:
            center = values.mean(axis=0, keepdims=True)
            inertia = float(np.square(values - center).sum())
            fits.append({
                "k": 1, "seed": 0, "n_init": 0, "status": "reference", "inertia": inertia,
                "silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
                "min_size": int(values.shape[0]), "max_size": int(values.shape[0]),
            })
            label_sets[0] = np.zeros(values.shape[0], dtype=np.int64)
        else:
            for seed in CLUSTER_SEEDS:
                row: dict[str, Any] = {"k": int(k), "seed": int(seed), "n_init": N_INIT, "status": "ok"}
                if unique_rows < k:
                    row.update(status="fewer_unique_rows_than_k")
                    fits.append(row)
                    continue
                try:
                    model = KMeans(n_clusters=int(k), n_init=N_INIT, random_state=int(seed), algorithm="lloyd")
                    labels = model.fit_predict(values).astype(np.int64)
                    sizes = np.bincount(labels, minlength=k)
                    row.update(inertia=float(model.inertia_), min_size=int(sizes.min()), max_size=int(sizes.max()))
                    present = int(np.count_nonzero(sizes))
                    if present < 2 or present >= int(values.shape[0]):
                        row["status"] = "metrics_undefined"
                    else:
                        row["silhouette"] = float(silhouette_score(values, labels, metric="euclidean"))
                        row["davies_bouldin"] = float(davies_bouldin_score(values, labels))
                        row["calinski_harabasz"] = float(calinski_harabasz_score(values, labels))
                    label_sets[int(seed)] = labels
                except Exception as exc:  # recorded, never silently dropped
                    row["status"] = f"failed:{type(exc).__name__}"
                fits.append(row)
        pair_ari = []
        seeds = sorted(label_sets)
        if k > 1:
            for left in range(len(seeds)):
                for right in range(left + 1, len(seeds)):
                    pair_ari.append(float(adjusted_rand_score(label_sets[seeds[left]], label_sets[seeds[right]])))
        usable = [row for row in fits if row.get("inertia") is not None and int(row["seed"]) in label_sets]
        usable.sort(key=lambda row: (float(row["inertia"]), int(row["seed"])))
        winner = usable[0] if usable else None
        result[k] = {
            "fits": fits,
            "labels": label_sets,
            "winner": winner,
            "pair_ari": pair_ari,
            "sklearn": sklearn.__version__,
        }
    return result


def summarize_k(k: int, entry: dict[str, Any]) -> dict[str, Any]:
    fits = [row for row in entry["fits"] if row.get("inertia") is not None]

    def stats(name: str):
        series = [float(row[name]) for row in fits if row.get(name) is not None]
        if not series:
            return None, None
        return float(np.mean(series)), float(np.std(series, ddof=1)) if len(series) > 1 else 0.0

    sil, sil_std = stats("silhouette")
    db, db_std = stats("davies_bouldin")
    ch, ch_std = stats("calinski_harabasz")
    inertia, inertia_std = stats("inertia")
    sizes_min = [int(row["min_size"]) for row in fits]
    sizes_max = [int(row["max_size"]) for row in fits]
    ari = entry["pair_ari"]
    return {
        "k": int(k),
        "fits": len(fits),
        "mean_inertia": inertia,
        "std_inertia": inertia_std,
        "mean_silhouette": sil,
        "std_silhouette": sil_std,
        "mean_davies_bouldin": db,
        "std_davies_bouldin": db_std,
        "mean_calinski_harabasz": ch,
        "std_calinski_harabasz": ch_std,
        "mean_pairwise_ari": float(np.mean(ari)) if ari else None,
        "min_pairwise_ari": float(np.min(ari)) if ari else None,
        "min_class_size_over_fits": min(sizes_min) if sizes_min else None,
        "max_class_size_over_fits": max(sizes_max) if sizes_max else None,
        "winner_seed": None if entry["winner"] is None else int(entry["winner"]["seed"]),
    }


def geometric_optimum(summaries: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Unsupervised geometric K: mean silhouette, then mean ARI, then the smaller K."""
    rows = [row for row in summaries if row["k"] != 1 and row.get("mean_silhouette") is not None]
    if not rows:
        return {"k": 1, "note": "no multi-cluster fit was defined; K=1 is only the compression reference"}
    ranked = sorted(rows, key=lambda row: (-float(row["mean_silhouette"]), -(row["mean_pairwise_ari"] or -1.0), int(row["k"])))
    best = float(ranked[0]["mean_silhouette"])
    ties = [int(row["k"]) for row in ranked if abs(float(row["mean_silhouette"]) - best) <= SILHOUETTE_TIE]
    db_rows = [row for row in rows if row.get("mean_davies_bouldin") is not None]
    ch_rows = [row for row in rows if row.get("mean_calinski_harabasz") is not None]
    return {
        "k": int(ranked[0]["k"]),
        "silhouette": best,
        "silhouette_ties": ties,
        "best_k_by_davies_bouldin": int(min(db_rows, key=lambda row: (row["mean_davies_bouldin"], row["k"]))["k"]) if db_rows else None,
        "best_k_by_calinski_harabasz": int(max(ch_rows, key=lambda row: (row["mean_calinski_harabasz"], -row["k"]))["k"]) if ch_rows else None,
        "rule": "mean silhouette over cluster seeds, then mean pairwise ARI, then smaller K",
        "weak": bool(best < 0.1),
    }


# ---------------------------------------------------------------- frozen replacement tables

def representative_table(table: np.ndarray, labels: np.ndarray, representatives: np.ndarray) -> np.ndarray:
    replaced = table.copy()
    for label in range(int(representatives.shape[0])):
        members = np.flatnonzero(labels == label)
        if members.size == 0 or not np.any(np.all(table[members] == representatives[label], axis=1)):
            raise SystemExit(f"class {label} representative is not one of its members")
        replaced[members] = representatives[label]
    return replaced


def centroid_table(table: np.ndarray, labels: np.ndarray) -> np.ndarray:
    values = table.astype(np.float64)
    replaced = np.empty_like(values)
    for label in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == label)
        replaced[members] = values[members].mean(axis=0)
    return replaced.astype(np.float32)


def random_partition(labels: np.ndarray, seed: int) -> np.ndarray:
    """Same class count and class sizes, members reassigned at random."""
    generator = np.random.default_rng(seed)
    sizes = np.bincount(labels)
    order = generator.permutation(labels.shape[0])
    assigned = np.empty(labels.shape[0], dtype=np.int64)
    start = 0
    for label, size in enumerate(sizes):
        assigned[order[start:start + int(size)]] = label
        start += int(size)
    return assigned


def representative_by_rule(table: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Real nearest-to-mean member of every class of an arbitrary partition (used for random groups)."""
    values = table.astype(np.float64)
    reps = []
    for label in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == label)
        reps.append(nearest_member(values, members, values[members].mean(axis=0)))
    return table[np.asarray(reps, dtype=np.int64)].astype(np.float32, copy=True)
