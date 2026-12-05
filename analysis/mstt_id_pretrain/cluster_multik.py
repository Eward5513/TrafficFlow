"""Multi-K clustering of one trained identity table (CPU only).

For every K in `multik.K_GRID` the winning K-means fit is turned into a full delivery:
assignments, real-member representatives, per-K metrics, class descriptions, and a manifest.
K-means sees only the learned 16-d rows. Validation and test labels never choose anything.

Layout: <output-dir>/k_<K>/{assignments,representatives}.{csv,npy}, cluster_metrics.csv,
class_semantics.csv, manifest.json; <output-dir>/manifest.json carries the checkpoint hash.
"""

from __future__ import annotations

import os as _os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_name, "4")

import argparse
import os
import platform
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from analysis.mstt_id_pretrain import multik
from analysis.mstt_id_pretrain.multik import K_GRID


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-K clustering of one MSTT identity table.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best_checkpoint.pt")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir)
    checkpoint_path = run_dir / args.checkpoint
    checkpoint_hash = multik.file_sha256(checkpoint_path)
    existing = multik.read_json(output_dir / "manifest.json")
    if existing.get("frozen") and existing.get("checkpoint_sha256") == checkpoint_hash and existing.get("multik"):
        print(f"[id-cluster-multik] frozen {output_dir}", flush=True)
        return
    axis, table, checkpoint = multik.checkpoint_table(run_dir, args.checkpoint)
    init = np.load(run_dir / "monitoring/identity/tables/init.npy")
    if init.shape != table.shape:
        raise SystemExit(f"init shape {init.shape} != checkpoint table {table.shape}")
    nodes = multik.read_nodes(run_dir)
    if axis == "road" and len(nodes) != int(table.shape[0]):
        raise SystemExit(f"road table {table.shape[0]} != node map {len(nodes)}")
    if axis == "week" and int(table.shape[0]) != 2016:
        raise SystemExit(f"week table has {table.shape[0]} rows, expected 2016")
    support = dict(np.load(run_dir / "monitoring/identity/support_counts.npz"))
    if "identity_axis" in support and str(support["identity_axis"]) != axis:
        raise SystemExit("support_counts.npz belongs to the other identity axis")
    if support["history_hits"].shape[0] != table.shape[0]:
        raise SystemExit(
            f"support history_hits {support['history_hits'].shape} does not match the {axis} table {table.shape}"
        )
    scanned = multik.scan(table)
    summaries = [multik.summarize_k(k, scanned[k]) for k in K_GRID]
    optimum = multik.geometric_optimum(summaries)
    context = _context(axis, run_dir, nodes)
    output_dir.mkdir(parents=True, exist_ok=True)
    multik.atomic_npy(output_dir / "embedding.npy", table)
    multik.atomic_npy(output_dir / "init_embedding.npy", init)
    k_rows = []
    delivered = []
    for summary in summaries:
        k = int(summary["k"])
        entry = scanned[k]
        if entry["winner"] is None:
            raise SystemExit(f"K={k} has no usable fit; refusing to skip a granularity")
        winner = entry["winner"]
        labels, reps, centers = multik.materialize(table, entry["labels"][int(winner["seed"])], k)
        _validate(table, labels, reps)
        stats = multik.within_between(table, labels, centers)
        row = _deliver(
            output_dir / f"k_{k}", axis, run_dir, checkpoint_hash, table, labels, reps, centers,
            nodes, support, entry, summary, winner, stats, context,
        )
        k_rows.append(row)
        delivered.append(k)
    multik.write_csv(output_dir / "cluster_k_sweep.csv", k_rows)
    fit_rows = [fit for k in K_GRID for fit in scanned[k]["fits"]]
    multik.write_csv(output_dir / "cluster_fits.csv", fit_rows)
    multik.atomic_json(output_dir / "manifest.json", {
        "frozen": True,
        "multik": True,
        "axis": axis,
        "run_dir": run_dir.as_posix(),
        "checkpoint": checkpoint_path.as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "embedding_sha256": multik.array_sha256(table),
        "init_sha256": multik.array_sha256(init),
        "row_order_sha256": multik.array_sha256(np.asarray(nodes if axis == "road" else np.arange(2016))),
        "row_order": "node_index/edge_id order of monitoring/identity/nodes.csv" if axis == "road" else "week_slot = day_of_week * 288 + time_of_day, Monday=0",
        "k_grid": list(K_GRID),
        "delivered_k": delivered,
        "cluster_seeds": list(multik.CLUSTER_SEEDS),
        "n_init": multik.N_INIT,
        "distance": "euclidean",
        "preprocessing": "raw float32 rows; no centering and no flow, coordinate, weekday, or road-type features",
        "geometric_optimum": optimum,
        "representative_rule": "real class member nearest the class mean; smallest row index breaks ties; class ids by increasing representative row",
        "winning_fit_rule": "lowest K-means inertia over cluster seeds; smaller seed breaks ties",
        "sklearn": scanned[K_GRID[1]]["sklearn"],
        "numpy": np.__version__,
        "python": platform.python_version(),
    })
    print(
        f"[id-cluster-multik] axis={axis} geometric_k={optimum['k']} "
        f"silhouette={optimum.get('silhouette')} out={output_dir}",
        flush=True,
    )


def _validate(table, labels, reps) -> None:
    k = len(reps)
    if labels.shape != (table.shape[0],) or set(labels.tolist()) != set(range(k)):
        raise SystemExit("assignments do not cover every row exactly once across classes")
    for label, row in enumerate(reps):
        if int(labels[row]) != label:
            raise SystemExit(f"representative {label} is not its own class member")


def _context(axis: str, run_dir: Path, nodes: list[str]) -> dict:
    from analysis.mstt_id_pretrain import semantics

    if axis == "week":
        return {"week": semantics.week_time_stats()}
    features = semantics.road_features(nodes)
    return {"road": features, "road_scalars": _road_scalars(features)}


def _road_scalars(features) -> dict[str, np.ndarray]:
    from analysis.mstt_nid_deep_audit.features import scalar_targets

    return scalar_targets(features)


def _deliver(directory, axis, run_dir, checkpoint_hash, table, labels, reps, centers, nodes, support, entry, summary, winner, stats, context) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    k = len(reps)
    representatives = table[np.asarray(reps, dtype=np.int64)].astype(np.float32, copy=True)
    if not all(np.array_equal(representatives[label], table[row]) for label, row in enumerate(reps)):
        raise SystemExit("representative differs from its identity row")
    multik.atomic_npy(directory / "assignments.npy", labels)
    multik.atomic_npy(directory / "representatives.npy", representatives)
    multik.atomic_npy(directory / "centroids.npy", centers.astype(np.float32))
    distance_center = np.linalg.norm(table.astype(np.float64) - centers[labels], axis=1)
    distance_rep = np.linalg.norm(table.astype(np.float64) - representatives[labels].astype(np.float64), axis=1)
    id_name = "week_slot" if axis == "week" else "edge_id"
    rep_set = set(int(row) for row in reps)
    assign_rows = []
    for row in range(int(table.shape[0])):
        assign_rows.append({
            "row": row,
            id_name: row if axis == "week" else nodes[row],
            "class_id": int(labels[row]),
            "distance_to_centroid": float(distance_center[row]),
            "distance_to_representative": float(distance_rep[row]),
            "is_representative": int(row in rep_set and reps[int(labels[row])] == row),
        })
    multik.write_csv(directory / "assignments.csv", assign_rows)
    rep_rows = []
    for label, row in enumerate(reps):
        rep_rows.append({
            "class_id": label,
            "row": int(row),
            id_name: int(row) if axis == "week" else nodes[int(row)],
            "class_size": int((labels == label).sum()),
            "distance_to_centroid": float(np.linalg.norm(table[row].astype(np.float64) - centers[label])),
            "float32_sha256": multik.array_sha256(representatives[label]),
        })
    multik.write_csv(directory / "representatives.csv", rep_rows)
    sizes = np.bincount(labels, minlength=k)
    metric_rows = []
    for fit in entry["fits"]:
        metric_rows.append({**{key: fit.get(key) for key in (
            "k", "seed", "n_init", "status", "inertia", "silhouette", "davies_bouldin", "calinski_harabasz", "min_size", "max_size",
        )}, "selected_fit": int(winner is not None and int(fit["seed"]) == int(winner["seed"]))})
    metric_rows.append({
        "k": k, "seed": "summary", "status": "summary",
        "inertia": summary["mean_inertia"], "silhouette": summary["mean_silhouette"],
        "davies_bouldin": summary["mean_davies_bouldin"], "calinski_harabasz": summary["mean_calinski_harabasz"],
        "min_size": int(sizes.min()), "max_size": int(sizes.max()), "selected_fit": "",
        "mean_pairwise_ari": summary["mean_pairwise_ari"],
        "within_variance_per_row": stats["within_variance_per_row"],
        "between_variance_per_row": stats["between_variance_per_row"],
        "within_fraction": stats["within_fraction"], "between_fraction": stats["between_fraction"],
        "member_to_representative_mean": float(distance_rep.mean()),
        "member_to_representative_p50": float(np.quantile(distance_rep, 0.5)),
        "member_to_representative_p95": float(np.quantile(distance_rep, 0.95)),
        "member_to_representative_max": float(distance_rep.max()),
        "member_to_centroid_mean": float(distance_center.mean()),
        "member_to_centroid_p95": float(np.quantile(distance_center, 0.95)),
    })
    multik.write_csv(directory / "cluster_metrics.csv", metric_rows, fields=[
        "k", "seed", "n_init", "status", "selected_fit", "inertia", "silhouette", "davies_bouldin", "calinski_harabasz",
        "min_size", "max_size", "mean_pairwise_ari", "within_variance_per_row", "between_variance_per_row",
        "within_fraction", "between_fraction", "member_to_representative_mean", "member_to_representative_p50",
        "member_to_representative_p95", "member_to_representative_max", "member_to_centroid_mean", "member_to_centroid_p95",
    ])
    semantic_rows = _class_semantics(axis, labels, reps, nodes, support, context)
    multik.write_csv(directory / "class_semantics.csv", semantic_rows)
    multik.atomic_json(directory / "manifest.json", {
        "axis": axis,
        "k": k,
        "checkpoint_sha256": checkpoint_hash,
        "run_dir": Path(run_dir).as_posix(),
        "winner_seed": int(winner["seed"]),
        "winner_inertia": float(winner["inertia"]),
        "assignment_sha256": multik.array_sha256(labels),
        "representative_sha256": multik.array_sha256(representatives),
        "representative_rows": [int(row) for row in reps],
        "representative_ids": [int(row) if axis == "week" else nodes[int(row)] for row in reps],
        "class_sizes": [int(item) for item in sizes],
        "dtype": "float32",
        "embedding_sha256": multik.array_sha256(table),
    })
    return {
        **summary,
        "winner_inertia": float(winner["inertia"]),
        "min_class_size": int(sizes.min()),
        "max_class_size": int(sizes.max()),
        "class_sizes": " ".join(str(int(item)) for item in sizes),
        **{key: stats[key] for key in ("within_variance_per_row", "between_variance_per_row", "within_fraction", "between_fraction")},
        "member_to_representative_mean": float(distance_rep.mean()),
        "member_to_representative_p95": float(np.quantile(distance_rep, 0.95)),
        "member_to_centroid_mean": float(distance_center.mean()),
        "representative_parameters": int(k * table.shape[1]),
        "original_parameters": int(table.shape[0] * table.shape[1]),
        "parameter_compression_ratio": float(k * table.shape[1] / (table.shape[0] * table.shape[1])),
    }


def _class_semantics(axis, labels, reps, nodes, support, context) -> list[dict]:
    if axis == "week":
        return _week_semantics(labels, reps, support, context["week"])
    return _road_semantics(labels, reps, nodes, support, context["road"], context["road_scalars"])


def _week_semantics(labels, reps, support, stats) -> list[dict]:
    mean = stats["network_mean_inflow"]
    global_mean = float(np.nanmean(mean))
    dow, tod = stats["dow"], stats["tod"]
    rows = []
    hits = support["history_hits"]
    target_hits = support.get("week_target_hits", support.get("target_hits"))
    for label, rep in enumerate(reps):
        members = np.flatnonzero(labels == label)
        values = mean[members]
        growth = stats["growth_per_slot"][members]
        level = float(np.nanmean(values)) if np.isfinite(values).any() else None
        rows.append({
            "class_id": label,
            "size": int(members.size),
            "representative_row": int(rep),
            "representative_week_slot": int(rep),
            "representative_weekday": int(dow[rep]),
            "representative_tod_slot": int(tod[rep]),
            "weekend_fraction": float(np.mean(dow[members] >= 5)),
            "morning_peak_fraction": float(np.mean(stats["morning_peak"][members])),
            "evening_peak_fraction": float(np.mean(stats["evening_peak"][members])),
            "night_fraction_00_05": float(np.mean(tod[members] < 5 * 12)),
            "mean_network_inflow": level,
            "inflow_ratio_to_global": None if level is None or not global_mean else level / global_mean,
            "rising_fraction": float(np.nanmean(growth > 0)) if np.isfinite(growth).any() else None,
            "mean_growth_per_slot": float(np.nanmean(growth)) if np.isfinite(growth).any() else None,
            "mean_day_quantile": float(np.nanmean(stats["day_quantile"][members])) if np.isfinite(stats["day_quantile"][members]).any() else None,
            "weekday_slots": int(np.sum(dow[members] < 5)),
            "weekend_slots": int(np.sum(dow[members] >= 5)),
            "train_history_lookups_per_epoch": int(hits[members].sum()),
            "mean_history_hits_per_slot": float(hits[members].mean()),
            "train_target_hits_per_epoch": None if target_hits is None else int(target_hits[members].sum()),
            "slots_without_truth": int(np.sum(~np.isfinite(values))),
        })
    return rows


def _road_semantics(labels, reps, nodes, support, features, scalars) -> list[dict]:
    normalized = features["normalized_288"]
    mean = scalars["inflow_mean"]
    global_mean = float(np.mean(mean))
    rows = []
    hits = support["history_hits"]
    for label, rep in enumerate(reps):
        members = np.flatnonzero(labels == label)
        positive = members[mean[members] > 0]
        shape = np.nanmean(normalized[positive], axis=0) if positive.size else np.full(288, np.nan)

        def block(lo, hi):
            return float(np.nanmean(shape[lo:hi])) if np.isfinite(shape).any() else None

        midday = block(11 * 12, 14 * 12)
        morning = block(7 * 12, 9 * 12)
        evening = block(17 * 12, 19 * 12)
        composition = np.bincount(features["road_class_id"][members].astype(np.int64), minlength=4)
        rows.append({
            "class_id": label,
            "size": int(members.size),
            "representative_row": int(rep),
            "representative_edge_id": nodes[int(rep)],
            "mean_inflow": float(mean[members].mean()),
            "median_inflow": float(np.median(mean[members])),
            "std_of_road_means": float(mean[members].std()),
            "inflow_ratio_to_global": float(mean[members].mean() / global_mean) if global_mean else None,
            "zero_flow_fraction": float(np.mean(mean[members] <= 0)),
            "within_road_temporal_cv_mean": float(np.mean(scalars["inflow_cv"][members][mean[members] > 0])) if positive.size else None,
            "morning_over_midday": None if not midday else (None if morning is None else morning / midday),
            "evening_over_midday": None if not midday else (None if evening is None else evening / midday),
            "weekend_weekday_ratio_mean": float(np.mean(scalars["weekend_weekday_ratio"][positive])) if positive.size else None,
            "mean_length": float(np.mean(scalars["length"][members])),
            "mean_lanes": float(np.mean(scalars["num_lanes"][members])),
            "mean_in_degree": float(np.mean(scalars["in_degree"][members])),
            "mean_out_degree": float(np.mean(scalars["out_degree"][members])),
            "flow_class0_count": int(composition[0]),
            "flow_class1_count": int(composition[1]),
            "flow_class2_count": int(composition[2]),
            "flow_class3_count": int(composition[3]),
            "train_history_lookups_per_epoch": int(hits[members].sum()),
            "mean_positive_speed_count_steps": float(np.mean(support["road_positive_speed_count_steps"][members])),
            "mostly_zero_class": bool(np.mean(mean[members] <= 0) >= 0.5),
        })
    return rows


if __name__ == "__main__":
    main()
