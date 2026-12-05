"""CPU road-table (NID) structure of stage A, plus comparison with the independent road table.

Clustering coordinates are stated, not implied: the primary K-means runs on the raw 16-d table rows
(`coordinates=raw16`, Euclidean, no centering, same fitter as the single-axis audits). A secondary run uses
the centered PCA subspace that keeps 95% of the variance (`coordinates=pca95`). Rotation-insensitive
comparisons only: ARI of memberships joined by edge_id, linear CKA, and the Spearman correlation of pairwise
row distances. Representatives are real roads, named by edge_id.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from analysis.mstt_id_pretrain import multik
from analysis.mstt_id_pretrain.multik import K_GRID
from analysis.mstt_staged_nid_tid_d80_ffn160 import common


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64) - np.mean(left, axis=0, keepdims=True)
    right = np.asarray(right, dtype=np.float64) - np.mean(right, axis=0, keepdims=True)
    cross = np.linalg.norm(left.T @ right, "fro") ** 2
    denominator = np.linalg.norm(left.T @ left, "fro") * np.linalg.norm(right.T @ right, "fro")
    return float(cross / denominator) if denominator > 0 else float("nan")


def distance_correlation(left: np.ndarray, right: np.ndarray, pairs: int = 400_000, seed: int = 0) -> float:
    """Spearman correlation of pairwise row distances over a fixed random pair sample."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    n = left.shape[0]
    first = rng.integers(0, n, size=pairs)
    second = rng.integers(0, n, size=pairs)
    keep = first != second
    first, second = first[keep], second[keep]
    a = np.linalg.norm(left[first] - left[second], axis=1)
    b = np.linalg.norm(right[first] - right[second], axis=1)
    return float(spearmanr(a, b).statistic)


def cluster_all(table: np.ndarray) -> dict:
    """Per-K winning fit plus summaries, for one table."""
    scanned = multik.scan(table)
    summaries = [multik.summarize_k(k, scanned[k]) for k in K_GRID]
    fits = {}
    for k in K_GRID:
        entry = scanned[k]
        if entry["winner"] is None:
            raise SystemExit(f"K={k} has no usable fit; refusing to skip a granularity")
        labels, reps, centers = multik.materialize(table, entry["labels"][int(entry["winner"]["seed"])], k)
        fits[k] = {"labels": labels, "reps": reps, "centers": centers, "winner_seed": int(entry["winner"]["seed"]),
                   "inertia": float(entry["winner"]["inertia"])}
    return {"scanned": scanned, "summaries": summaries, "fits": fits,
            "optimum": multik.geometric_optimum(summaries)}


def cached_cluster(table: np.ndarray, directory: Path, tag: str) -> dict:
    """Reference tables are clustered once per content hash; the labels are all that later steps need."""
    key = common.array_sha256(table)
    path = directory / f"{tag}_{key[:16]}.npz"
    if path.is_file():
        payload = np.load(path)
        return {"fits": {k: {"labels": payload[f"labels_{k}"]} for k in K_GRID}, "cached": True}
    result = cluster_all(table)
    common.atomic_npz(path, **{f"labels_{k}": result["fits"][k]["labels"] for k in K_GRID})
    return {"fits": result["fits"], "cached": False}


def pca_subspace(table: np.ndarray, energy: float = 0.95) -> tuple[np.ndarray, int]:
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    share = np.cumsum(singular ** 2) / np.sum(singular ** 2)
    dims = int(np.searchsorted(share, energy - 1e-12) + 1)
    return (left[:, :dims] * singular[:dims]).astype(np.float64), dims


def run(frequency: str, a_dir: Path, b_dir: Path | None, output_root: Path) -> dict:
    from sklearn.metrics import adjusted_rand_score

    from analysis.mstt_temporal_identity_compression_audit import temporal_statistics as stats

    a_dir = Path(a_dir)
    out = output_root / "road" / frequency
    out.mkdir(parents=True, exist_ok=True)
    table = common.road_table(a_dir)
    init = np.load(a_dir / "monitoring/identity/tables/road_init.npy")
    edges = common.road_edge_ids(a_dir)
    if len(edges) != table.shape[0] or len(set(edges)) != len(edges):
        raise SystemExit("road table rows and edge ids disagree")
    checkpoint_hash = common.file_sha256(a_dir / "best_checkpoint.pt")

    rank = stats.rank_report(table)
    rank.pop("singular_values", None)
    rank.pop("cumulative_explained", None)

    raw = cluster_all(table)
    subspace, dims = pca_subspace(table)
    pca = cluster_all(subspace)

    sweep, ari_rows = [], []
    references = {}
    for batch in ("ffn96", "ffn64"):
        directory, status = common.reference_run(batch, "road", frequency)
        references[batch] = {"status": status, "run_dir": None if directory is None else directory.as_posix()}
        if directory is None:
            continue
        ref_table = common.road_table(directory)
        ref_edges = common.road_edge_ids(directory)
        index = {edge: row for row, edge in enumerate(ref_edges)}
        if set(index) != set(edges):
            references[batch]["status"] = "edge sets differ; comparison skipped"
            continue
        order = np.asarray([index[edge] for edge in edges], dtype=np.int64)
        aligned = ref_table[order]
        references[batch].update({
            "checkpoint_sha256": common.file_sha256(directory / "best_checkpoint.pt"),
            "linear_cka": linear_cka(table, aligned),
            "distance_spearman": distance_correlation(table, aligned),
            "rows": len(edges), "aligned_by": "edge_id",
        })
        reference_cluster = cached_cluster(aligned, output_root / "_reference_cluster", f"{batch}_{frequency}_road")
        for k in K_GRID:
            ari_rows.append({
                "frequency": frequency, "reference": batch, "k": k,
                "ari_raw16": float(adjusted_rand_score(raw["fits"][k]["labels"], reference_cluster["fits"][k]["labels"])) if k > 1 else None,
                "ari_pca95": float(adjusted_rand_score(pca["fits"][k]["labels"], reference_cluster["fits"][k]["labels"])) if k > 1 else None,
            })

    for coordinates, result in (("raw16", raw), ("pca95", pca)):
        for summary in result["summaries"]:
            k = int(summary["k"])
            fit = result["fits"][k]
            sizes = np.bincount(fit["labels"], minlength=k)
            sweep.append({
                "frequency": frequency, "coordinates": coordinates,
                "coordinate_dims": int(table.shape[1]) if coordinates == "raw16" else dims,
                **summary, "winner_inertia": fit["inertia"], "class_sizes": " ".join(str(int(item)) for item in sizes),
                "representative_edge_ids": " ".join(edges[row] for row in fit["reps"]),
                "geometric_k": result["optimum"]["k"],
            })

    # Raw-coordinate K-means is the deliverable and the replacement source; PCA95 is a recorded alternative.
    for k in K_GRID:
        fit = raw["fits"][k]
        directory = out / f"k_{k}"
        reps = np.asarray(fit["reps"], dtype=np.int64)
        common.atomic_npy(directory / "assignments.npy", fit["labels"])
        common.atomic_npy(directory / "representatives.npy", table[reps].astype(np.float32))
        common.atomic_npy(directory / "centroids.npy", fit["centers"].astype(np.float32))
        distance = np.linalg.norm(table.astype(np.float64) - table[reps][fit["labels"]].astype(np.float64), axis=1)
        common.write_csv(directory / "assignments.csv", [
            {"row": row, "edge_id": edges[row], "class_id": int(fit["labels"][row]),
             "distance_to_representative": float(distance[row]), "is_representative": int(row in set(reps.tolist()))}
            for row in range(len(edges))])
        common.write_csv(directory / "representatives.csv", [
            {"class_id": label, "row": int(row), "edge_id": edges[int(row)],
             "class_size": int((fit["labels"] == label).sum())} for label, row in enumerate(reps)])

    common.atomic_npy(out / "embedding.npy", table)
    common.atomic_npy(out / "init_embedding.npy", init)
    common.write_csv(out / "cluster_k_sweep.csv", sweep)
    common.write_csv(out / "ari_vs_independent_road.csv", ari_rows)
    equality = None
    if b_dir and (Path(b_dir) / "best_checkpoint.pt").is_file():
        b_table = common.road_table(Path(b_dir))
        equality = {"b_run_dir": Path(b_dir).as_posix(), "max_abs_delta": float(np.abs(b_table - table).max()),
                    "equal": bool(np.array_equal(b_table, table)), "b_table_sha256": common.array_sha256(b_table)}
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "run_dir": a_dir.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "table_sha256": common.array_sha256(table), "init_sha256": common.array_sha256(init), "rows": len(edges),
        "edge_id_sha256": hashlib.sha256("\n".join(edges).encode("utf-8")).hexdigest(),
        "structure": {"rank": rank, "frobenius_norm": float(np.linalg.norm(table)),
                      "mean_row_norm": float(np.linalg.norm(table, axis=1).mean()),
                      "init_frobenius_norm": float(np.linalg.norm(init)),
                      "mean_row_displacement": float(np.linalg.norm(table.astype(np.float64) - init, axis=1).mean())},
        "clustering": {"primary_coordinates": "raw16", "secondary_coordinates": "pca95", "pca95_dims": dims,
                       "k_grid": list(K_GRID), "cluster_seeds": list(multik.CLUSTER_SEEDS), "n_init": multik.N_INIT,
                       "raw16_geometric_optimum": raw["optimum"], "pca95_geometric_optimum": pca["optimum"]},
        "references": references,
        "road_equality_with_stage_b": equality,
        "rotation_note": "ARI joins memberships by edge_id; CKA and distance correlation are rotation-invariant; no basis alignment is attempted",
    })
    return {"status": "complete", "out": out.as_posix()}
