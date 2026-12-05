"""Stage ``static`` (CPU, no forward pass): structure of the NID and TOW tables and the candidate libraries.

* NID (1406 x 16): spectrum / PCA, K-means over the K grid on the raw 16-d rows and on the 95% PCA subspace,
  within-class residual structure, road-level cross-validated semantic probes, and rotation-invariant
  comparison with other models (linear CKA, pairwise-distance Spearman, ARI of memberships joined by edge id).
* TOW (2016 x 16 = 7 x 288 x 16): double-centered ANOVA, adjacent-slot continuity, spectra, time-block probes,
  and the same comparisons.
* Candidate libraries for both tables with storage cost, and the screening plan: controls plus, for every
  family and nominal budget, the candidate with the lowest static error within the budget. Labels of the
  validation split play no role here.
Nothing in this file selects a K, rank, or frequency count for the final verdict.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.mstt_id_joint_audit import common, nid_candidates
from analysis.mstt_id_pretrain import multik
from analysis.mstt_staged_nid_tid_d80_ffn160 import road_task, week_task

multik.K_GRID = common.K_GRID  # `multik.scan` reads the module global at call time
PROBE_K = (2, 3, 4, 6, 8)


def cluster_all(table: np.ndarray) -> dict:
    scanned = multik.scan(table)
    summaries = [multik.summarize_k(k, scanned[k]) for k in common.K_GRID]
    fits = {}
    for k in common.K_GRID:
        entry = scanned[k]
        if entry["winner"] is None:
            raise SystemExit(f"K={k} has no usable fit; refusing to skip a granularity")
        labels, reps, centers = multik.materialize(table, entry["labels"][int(entry["winner"]["seed"])], k)
        fits[k] = {"labels": labels, "reps": reps, "centers": centers, "winner_seed": int(entry["winner"]["seed"]),
                   "inertia": float(entry["winner"]["inertia"])}
    return {"summaries": summaries, "fits": fits, "optimum": multik.geometric_optimum(summaries)}


def cached_cluster(table: np.ndarray, directory: Path, tag: str) -> dict:
    """Reference tables are clustered once per content hash; only the labels are needed later."""
    key = common.array_sha256(table)
    path = Path(directory) / f"{tag}_{key[:16]}.npz"
    if path.is_file():
        payload = np.load(path)
        return {"fits": {k: {"labels": payload[f"labels_{k}"]} for k in common.K_GRID}}
    result = cluster_all(table)
    common.atomic_npz(path, **{f"labels_{k}": result["fits"][k]["labels"] for k in common.K_GRID})
    return {"fits": result["fits"]}


def low_rank_rows(frequency: str, table: np.ndarray, init: np.ndarray) -> list[dict]:
    rows = []
    for label, values in (("trained", table), ("init", init)):
        mean, left, singular, right = nid_candidates.pca_parts(values)
        energy = singular ** 2
        share = energy / energy.sum()
        for rank in range(1, int(singular.size) + 1):
            recon = (left[:, :rank] * singular[:rank]) @ right[:rank] + mean
            rows.append({
                "frequency": frequency, "table": label, "rank": rank, "energy_share": float(share[rank - 1]),
                "cumulative_energy": float(share[:rank].sum()), "singular_value": float(singular[rank - 1]),
                "rel_frobenius_error": float(np.linalg.norm(recon - values) / np.linalg.norm(values)),
                "centered_rel_error": float(np.sqrt(energy[rank:].sum() / energy.sum())),
                "effective_rank": float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())),
            })
    return rows


def residual_rows(frequency: str, table: np.ndarray, fits: dict) -> list[dict]:
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0)
    total = float((centered ** 2).sum())
    rows = []
    for k in common.K_GRID:
        labels = fits[k]["labels"]
        centers = nid_candidates.class_centroids(values, labels, k)
        residual = values - centers[labels]
        within = float((residual ** 2).sum())
        u, s, _ = np.linalg.svd(residual - residual.mean(axis=0), full_matrices=False)
        energy = s ** 2
        share = energy / max(energy.sum(), 1e-300)
        row = {"frequency": frequency, "k": k, "within_class_energy_fraction": within / total, "between_class_energy_fraction": 1 - within / total,
               "residual_effective_rank": float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())),
               "min_class_size": int(np.bincount(labels, minlength=k).min()), "max_class_size": int(np.bincount(labels, minlength=k).max())}
        for rank in (1, 2, 4, 8):
            row[f"residual_energy_in_top{rank}_pc"] = float(share[:rank].sum())
            row[f"rel_error_centroid_plus_rank{rank}"] = float(np.sqrt(max(energy[rank:].sum(), 0.0) / total))
        rows.append(row)
    return rows


def sweep_rows(frequency: str, table: np.ndarray, edges: list[str], raw: dict, pca: dict, dims: int) -> list[dict]:
    rows = []
    for coordinates, result in (("raw16", raw), ("pca95", pca)):
        for summary in result["summaries"]:
            k = int(summary["k"])
            fit = result["fits"][k]
            sizes = np.bincount(fit["labels"], minlength=k)
            rows.append({
                "frequency": frequency, "coordinates": coordinates, "coordinate_dims": int(table.shape[1]) if coordinates == "raw16" else dims,
                **summary, "winner_inertia": fit["inertia"], "class_sizes": " ".join(str(int(item)) for item in sizes),
                "representative_edge_ids": " ".join(edges[row] for row in fit["reps"]), "geometric_k": result["optimum"]["k"],
            })
    return rows


def other_models(frequency: str, run_dir: Path) -> dict[str, dict]:
    """Same-frequency tables of the reference models. Missing ones are listed with their status."""
    found: dict[str, dict] = {}
    for key, experiment in (("adaptive0", common.ADAPTIVE0), ("adaptive32", common.ADAPTIVE32)):
        directory, status = common.find_run(frequency, experiment)
        entry = {"status": status, "run_dir": directory}
        if directory is not None:
            state = common.checkpoint_state(directory)["model_state_dict"]
            entry["road"] = state.get(common.ROAD_KEY)
            tod, dow = state.get("embedding.tod_embedding.weight"), state.get("embedding.dow_embedding.weight")
            if tod is not None and dow is not None:
                tod, dow = tod.numpy(), dow.numpy()
                implicit = np.concatenate([np.tile(tod, (7, 1)), np.repeat(dow, tod.shape[0], axis=0)], axis=1)
                entry["implicit_week"] = implicit.astype(np.float32)
            if entry.get("road") is not None:
                entry["road"] = entry["road"].numpy().astype(np.float32)
        found[key] = entry
    for key, axis, batch in (("standalone_nid_ffn96", "road", "ffn96"), ("standalone_tow_ffn96", "week", "ffn96")):
        directory, status = common.reference_run(batch, axis, frequency)
        entry = {"status": status, "run_dir": directory}
        if directory is not None:
            table = common.table_of(directory, common.ROAD_KEY if axis == "road" else common.WEEK_KEY)
            entry["road" if axis == "road" else "week"] = table
        found[key] = entry
    return found


def comparison_rows(frequency: str, table_road: np.ndarray, table_week: np.ndarray, edges: list[str], raw: dict,
                    models: dict[str, dict]) -> tuple[list[dict], dict]:
    from sklearn.metrics import adjusted_rand_score

    rows = []
    labels_ref = {}
    for key, entry in models.items():
        row = {"frequency": frequency, "reference": key, "status": entry["status"],
               "run_dir": None if entry["run_dir"] is None else Path(entry["run_dir"]).as_posix()}
        rows.append(row)
        if entry["run_dir"] is None:
            continue
        reference_edges = None
        for axis, table, mine in (("nid", entry.get("road"), table_road), ("tow", entry.get("week") if entry.get("week") is not None
                                                                           else entry.get("implicit_week"), table_week)):
            if table is None or table.shape[0] != mine.shape[0]:
                continue
            prefix = f"{axis}_"
            row[prefix + "linear_cka"] = road_task.linear_cka(mine, table)
            row[prefix + "distance_spearman"] = road_task.distance_correlation(mine, table)
            row[prefix + "reference_shape"] = list(table.shape)
            if axis == "nid":
                try:
                    reference_edges = common.road_edge_ids(entry["run_dir"])
                except FileNotFoundError:
                    reference_edges = None
                aligned = table
                if reference_edges is not None and reference_edges != edges:
                    index = {edge: position for position, edge in enumerate(reference_edges)}
                    aligned = table[np.asarray([index[edge] for edge in edges])] if set(index) == set(edges) else None
                if aligned is not None:
                    reference_cluster = cached_cluster(aligned, common.audit_data_root() / "_reference_cluster",
                                                                 f"{key}_{frequency}_road")
                    labels_ref[key] = {k: float(adjusted_rand_score(raw["fits"][k]["labels"], reference_cluster["fits"][k]["labels"]))
                                       for k in common.K_GRID}
                    row["nid_ari_k8"] = labels_ref[key][8]
                    row["nid_ari_k32"] = labels_ref[key][32]
    return rows, labels_ref


def probe_rows(frequency: str, run_dir: Path, table_road: np.ndarray, init_road: np.ndarray, table_week: np.ndarray,
               init_week: np.ndarray, edges: list[str]) -> tuple[list[dict], list[dict], list[str]]:
    from analysis.mstt_id_pretrain import probes, semantics

    notes: list[str] = []
    tag = {"frequency": frequency, "model": common.EXPERIMENT}
    road_rows: list[dict] = []
    try:
        from analysis.mstt_nid_deep_audit.features import scalar_targets

        features = semantics.road_features(edges)
        road_rows = probes.road_probe_rows(table_road, init_road, features, scalar_targets(features), {**tag, "axis": "nid"})
    except Exception as error:  # noqa: BLE001 - reported, never silent
        notes.append(f"NID semantic probes unavailable: {type(error).__name__}: {error}")
    week_rows: list[dict] = []
    try:
        stats = semantics.week_time_stats()
        labels = {}
        from sklearn.cluster import KMeans

        for k in PROBE_K:
            labels[k] = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(np.asarray(table_week, dtype=np.float64)).astype(np.int64)
        week_rows = probes.time_probe_rows(table_week, init_week, stats, labels, {**tag, "axis": "tow"})
    except Exception as error:  # noqa: BLE001
        notes.append(f"TOW time-block probes unavailable: {type(error).__name__}: {error}")
    return road_rows, week_rows, notes


def run(frequency: str, run_dir: Path, root: Path, device: str = "cpu") -> dict:
    from analysis.mstt_temporal_identity_compression_audit.candidates import build_group
    from analysis.mstt_temporal_identity_compression_audit.static_stage import _meta
    from analysis.mstt_temporal_identity_compression_audit import temporal_statistics as stats

    run_dir = Path(run_dir)
    out = common.stage_dir(root, "static", frequency)
    checkpoint_hash = common.file_sha256(run_dir / "best_checkpoint.pt")
    road = common.table_of(run_dir, common.ROAD_KEY)
    week = common.table_of(run_dir, common.WEEK_KEY)
    if road.shape != (1406, 16) or week.shape != (2016, 16) or not (np.isfinite(road).all() and np.isfinite(week).all()):
        raise SystemExit(f"tables are {road.shape} / {week.shape} or non-finite")
    init_road = np.load(run_dir / "monitoring/identity/road/tables/road_init.npy")
    init_week = np.load(run_dir / "monitoring/identity/week/tables/week_init.npy")
    saved = {"road": np.load(run_dir / "monitoring/identity/road/tables/road_best_by_inflow.npy"),
             "week": np.load(run_dir / "monitoring/identity/week/tables/week_best_by_inflow.npy")}
    if not (np.array_equal(saved["road"], road) and np.array_equal(saved["week"], week)):
        raise SystemExit("best_by_inflow tables saved during training differ from the checkpoint tables")
    edges = common.road_edge_ids(run_dir)
    if len(edges) != road.shape[0] or len(set(edges)) != len(edges):
        raise SystemExit("NID rows and edge ids disagree")
    common.atomic_npy(out / "nid_table.npy", road)
    common.atomic_npy(out / "tow_table.npy", week)
    common.atomic_npy(out / "tow_7x288x16.npy", week.reshape(7, 288, 16))

    raw = cluster_all(road)
    subspace, dims = road_task.pca_subspace(road)
    pca = cluster_all(subspace)
    fits = raw["fits"]
    common.write_csv(out / "nid_cluster_sweep.csv", sweep_rows(frequency, road, edges, raw, pca, dims))
    common.write_csv(out / "nid_low_rank_metrics.csv", low_rank_rows(frequency, road, init_road))
    common.write_csv(out / "nid_residual_decomposition.csv", residual_rows(frequency, road, fits))
    rank = stats.rank_report(road)
    rank.pop("singular_values", None)
    rank.pop("cumulative_explained", None)

    models = other_models(frequency, run_dir)
    comparison, ari = comparison_rows(frequency, road, week, edges, raw, models)
    common.write_csv(out / "cross_model_identity_comparison.csv", comparison)
    road_probe, week_probe, notes = probe_rows(frequency, run_dir, road, init_road, week, init_week, edges)
    common.write_csv(out / "nid_semantic_probe.csv", road_probe)
    common.write_csv(out / "tow_semantic_probe.csv", week_probe)

    tow = week_task.structure(f"joint_tow_{frequency}", week)
    common.write_csv(out / "tow_anova.csv", tow["anova"])
    common.write_csv(out / "tow_continuity.csv", tow["continuity"])
    common.write_csv(out / "tow_spectrum.csv", tow["spectrum"])
    common.atomic_json(out / "tow_identity.json", tow["identity"])

    # candidate libraries -------------------------------------------------------------------
    pca_fits = {k: {"labels": pca["fits"][k]["labels"]} for k in common.K_GRID}
    nid = nid_candidates.build(road, fits, pca_fits)
    nid_rows = nid_candidates.describe(nid, road)
    common.atomic_npz(out / "lib_nid.npz", **{f"t{index}": candidate["table"] for index, candidate in enumerate(nid)})
    nid_plan = nid_candidates.select_for_replay(nid_rows)
    common.atomic_json(out / "candidates_nid.json", {"checkpoint_sha256": checkpoint_hash, "candidates": nid_rows})
    common.atomic_json(out / "replay_plan_nid.json", {"checkpoint_sha256": checkpoint_hash, "nominal_budgets": list(nid_candidates.NOMINAL_BUDGETS),
                                                      "rule": "controls; every PCA rank and K of families A-C; per family and budget the lowest rel_frobenius within it",
                                                      "plan": nid_plan})
    ctx = {"train_flow": week_task.train_flow(run_dir)}
    support = week_task.support(run_dir)
    tow_rows, skipped = [], []
    for group in week_task.GROUPS + ("wavelet", "joint", "ssa"):
        candidates, skip = build_group(group, "tid", week, ctx)
        skipped.extend(skip)
        arrays = {}
        for index, candidate in enumerate(candidates):
            meta = _meta(candidate, index, week, support, "tid")
            meta["lib"] = f"lib_tow_{group}.npz"
            meta["group_name"] = group
            tow_rows.append(meta)
            arrays[f"t{index}"] = np.asarray(candidate.table, dtype=np.float32)
            for name, value in candidate.coef.items():
                arrays[f"c{index}__{name}"] = np.asarray(value)
        common.atomic_npz(out / f"lib_tow_{group}.npz", **arrays)
    ids = [row["cid"] for row in tow_rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate TOW candidate ids")
    tow_plan = week_task.select_for_replay(tow_rows)
    common.atomic_json(out / "candidates_tow.json", {"checkpoint_sha256": checkpoint_hash, "candidates": tow_rows, "skipped": skipped})
    common.atomic_json(out / "replay_plan_tow.json", {"checkpoint_sha256": checkpoint_hash, "rule": "controls and component probes; per family and "
                                                      "budget the lowest rel_frobenius with effective_params <= budget", "plan": tow_plan})
    metric_keys = lambda row: {key: value for key, value in row["metrics"].items() if not isinstance(value, (list, dict))}  # noqa: E731
    common.write_csv(out / "compression_static_metrics.csv", [
        {"frequency": frequency, "table": table_name, "cid": row["cid"], "family": row["family"], "method": row["method"], "role": row["role"],
         "deployable": row["deployable"], "n_float": row["n_float"], "n_index": row["n_index"], "index_bytes": row["index_bytes"],
         "storage_bytes": row["storage_bytes"], "effective_params": row["effective_params"],
         "compression_ratio": None if row["effective_params"] is None else row["effective_params"] / (road.size if table_name == "nid" else week.size),
         **metric_keys(row)}
        for table_name, rows in (("nid", nid_rows), ("tow", tow_rows)) for row in rows])
    common.write_csv(out / "compression_storage_budget.csv", [
        {"frequency": frequency, "table": table_name, "cid": row["cid"], "family": row["family"], "n_float": row["n_float"],
         "n_index": row["n_index"], "index_bytes": row["index_bytes"], "storage_bytes": row["storage_bytes"],
         "effective_params": row["effective_params"], "original_parameters": int(road.size if table_name == "nid" else week.size),
         "overhead": row["overhead"]}
        for table_name, rows in (("nid", nid_rows), ("tow", tow_rows)) for row in rows])
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "run_dir": run_dir.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "nid_table_sha256": common.array_sha256(road), "tow_table_sha256": common.array_sha256(week),
        "nid_init_sha256": common.array_sha256(init_road), "tow_init_sha256": common.array_sha256(init_week),
        "nid_rank": rank, "nid_k_grid": list(common.K_GRID), "cluster_seeds": list(multik.CLUSTER_SEEDS), "n_init": multik.N_INIT,
        "nid_raw16_geometric_optimum": raw["optimum"], "nid_pca95_geometric_optimum": pca["optimum"], "pca95_dims": dims,
        "nid_candidates": len(nid_rows), "nid_replay_candidates": len(nid_plan), "tow_candidates": len(tow_rows),
        "tow_replay_candidates": len(tow_plan), "tow_skipped": skipped, "probe_notes": notes,
        "ari_vs_reference": {key: value for key, value in ari.items()},
        "references": {key: {"status": value["status"], "run_dir": None if value["run_dir"] is None else Path(value["run_dir"]).as_posix()}
                       for key, value in models.items()},
        "edge_id_count": len(edges), "tow_slot_encoding": "dow * 288 + tod; Monday 00:00 = 0, Sunday 23:55 = 2015",
    })
    return {"status": "complete", "out": out.as_posix(), "nid_candidates": len(nid_rows), "tow_candidates": len(tow_rows)}
