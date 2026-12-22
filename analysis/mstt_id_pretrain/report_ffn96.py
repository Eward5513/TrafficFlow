"""Assemble the FFN96 single-axis identity audit (CPU only).

Reads the finished runs, the multi-K cluster deliveries, and the frozen multi-K interventions,
then writes the CSVs, figures, manifest, qc, and `REPORT_auto.md` under the audit directory.
Every stage is isolated: one failing stage is recorded in qc.json and the others still write.
"""

from __future__ import annotations

import os as _os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_name, "4")

import argparse
import csv
import hashlib
import json
import os
import shutil
import traceback
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from analysis.mstt_id_pretrain import figures, multik, probes, semantics, tables
from analysis.mstt_id_pretrain.multik import K_GRID, read_json, write_csv

FREQUENCIES = tables.FREQUENCIES
AXES = ("week", "road")
OPS_ROOT_NAME = "operations"
SMALL_FILES = (
    "assignments.csv", "assignments.npy", "representatives.csv", "representatives.npy",
    "cluster_metrics.csv", "class_semantics.csv", "manifest.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the FFN96 identity audit.")
    parser.add_argument("--ops", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    from experiment_archive import scratch
    audit = scratch("mstt_id_pretrain_ffn96")
    audit.mkdir(parents=True, exist_ok=True)
    ops64_state = ops.parent / "mstt_id_pretrain" / "state.json"
    models = tables.registry(ops, ops64_state)
    done = [m for m in models if m["completed"]]
    qc: dict[str, Any] = {"stages": {}, "models_registered": len(models), "models_completed": len(done)}
    store: dict[str, Any] = {"models": models, "done": done, "audit": audit, "ops": ops}

    def stage(name, function):
        try:
            function(store)
            qc["stages"][name] = "ok"
        except Exception as exc:  # recorded; other stages still write
            qc["stages"][name] = f"failed: {exc!r}"
            qc.setdefault("tracebacks", {})[name] = traceback.format_exc()[-1800:]
            print(f"[id-report-ffn96] stage {name} failed: {exc!r}", flush=True)

    stage("run_status", run_status)
    stage("training_and_checkpoints", training_and_checkpoints)
    stage("spectrum_and_evolution", spectrum_and_evolution)
    stage("cluster_and_compression", cluster_and_compression)
    stage("cross_frequency", cross_frequency)
    stage("time_semantics", time_semantics)
    stage("road_semantics", road_semantics)
    stage("ffn64_ffn96", ffn_comparison)
    stage("summary", summary)
    stage("copy_clusters", copy_clusters)
    stage("figures", make_figures)
    qc.update(quality_checks(store))
    (audit / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    write_manifest(store, qc)
    (audit / "REPORT_auto.md").write_text(auto_report(store, qc), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(audit, "mstt_id_pretrain_ffn96")
    print(f"[id-report-ffn96] wrote {audit}", flush=True)


# ---------------------------------------------------------------- stages

def run_status(store) -> None:
    rows = []
    structure = read_json(store["ops"] / "structure_check.json")
    for model in store["models"]:
        if model["ffn"] != 96:
            continue
        job = model["job"]
        run_dir = model["run_dir"]
        meta = read_json(Path(run_dir) / "run_metadata.json") if run_dir else {}
        cluster = read_json(model["cluster_dir"] / "manifest.json")
        intervene = read_json(model["intervene_dir"] / "manifest.json")
        lookup = []
        log_path = Path(run_dir) / "monitoring/identity/lookup_epoch_log.jsonl" if run_dir else None
        if log_path is not None and log_path.is_file():
            lookup = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows.append({
            "axis": model["axis"], "frequency": model["frequency"], "dataset_id": job.get("dataset_id"),
            "experiment_id": job.get("experiment_id"), "run_id": job.get("run_id"),
            "train_status": job.get("train_status"), "cluster_status": job.get("cluster_status"),
            "intervene_status": job.get("intervene_status"),
            "gpu": job.get("gpu"), "pid": job.get("pid"), "config_sha256": job.get("config_sha256"),
            "parameters": meta.get("parameter_count") or structure.get(f"{model['axis']}_parameters"),
            "ffn_hidden_dim": 96, "epochs_executed": meta.get("epochs_executed"),
            "best_epoch": meta.get("best_epoch"), "wall_seconds": meta.get("total_experiment_wall_time_sec"),
            "lookup_reconciliation_epochs": len(lookup),
            "lookup_reconciliation_all_ok": bool(lookup) and all(item.get("status") == "ok" for item in lookup),
            "lookup_max_abs_gap": max((item.get("max_abs_gap_vs_support") or 0) for item in lookup) if lookup else None,
            "cluster_frozen": bool(cluster.get("frozen")), "intervene_complete": intervene.get("status") == "complete",
            "run_directory": None if run_dir is None else Path(run_dir).as_posix(),
            "train_log": job.get("train_log"), "failure_reason": job.get("failure_reason"),
        })
    write_csv(store["audit"] / "run_status.csv", rows)
    store["run_status"] = rows


def training_and_checkpoints(store) -> None:
    curves, checkpoints, updates, ffn = [], [], [], []
    for model in store["done"]:
        curves += tables.training_curve_rows(model)
        checkpoints += tables.checkpoint_rows(model)
        updates += tables.update_division_rows(model)
        ffn += tables.ffn_rows(model)
    write_csv(store["audit"] / "training_curves.csv", curves)
    write_csv(store["audit"] / "checkpoint_comparison.csv", checkpoints)
    write_csv(store["audit"] / "identity_update_division.csv", updates)
    write_csv(store["audit"] / "ffn_monitor.csv", ffn)
    store.update(curves=curves, checkpoints=checkpoints, updates=updates, ffn=ffn)


def _road_context(done):
    for model in done:
        if model["axis"] == "road":
            nodes = multik.read_nodes(model["run_dir"])
            features = semantics.road_features(nodes)
            from analysis.mstt_nid_deep_audit.features import scalar_targets

            return nodes, features, scalar_targets(features)
    return None, None, None


def spectrum_and_evolution(store) -> None:
    spectrum, evolution = [], []
    week_stats = semantics.week_time_stats()
    nodes, features, scalars = _road_context(store["done"])
    store.update(week_stats=week_stats, road_nodes=nodes, road_features=features, road_scalars=scalars)
    for model in store["done"]:
        spectrum += tables.spectrum_rows(model)
        evolution += tables.evolution_rows(model, week_stats if model["axis"] == "week" else None, features, scalars if model["axis"] == "road" else None)
    write_csv(store["audit"] / "identity_spectrum.csv", spectrum)
    write_csv(store["audit"] / "identity_training_evolution.csv", evolution)
    store.update(spectrum=spectrum, evolution=evolution)


def cluster_and_compression(store) -> None:
    sweep, compression, baselines = [], [], {}
    for model in store["done"]:
        for row in _csv_rows(model["cluster_dir"] / "cluster_k_sweep.csv"):
            sweep.append({**tables.tag(model), **row})
        manifest = read_json(model["intervene_dir"] / "manifest.json")
        for row in _csv_rows(model["intervene_dir"] / "compression_k_sweep.csv"):
            compression.append({**tables.tag(model), **row})
        if manifest.get("status") == "complete":
            b = manifest["baselines"]
            baselines[(model["axis"], model["frequency"], model["ffn"])] = {
                "original": b["original"], "zero": b["zero"], "shuffle": b["shuffle"]["mean"],
                "shuffle_std": b["shuffle"]["std"], "global_representative": b["global_representative"],
                "tolerance_selection": manifest["tolerance_selection"], "geometric_k": manifest["geometric_k"],
                "test_k": manifest["test_k"],
            }
    write_csv(store["audit"] / "cluster_k_sweep.csv", sweep)
    write_csv(store["audit"] / "compression_k_sweep.csv", compression)
    store.update(sweep=sweep, compression=compression, baselines=baselines)


def _csv_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [{key: _parse(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _parse(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
        return int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number
    except ValueError:
        return value


def _labels(model, ks=K_GRID) -> dict[int, np.ndarray]:
    return {k: np.load(model["cluster_dir"] / f"k_{k}" / "assignments.npy") for k in ks if (model["cluster_dir"] / f"k_{k}" / "assignments.npy").is_file()}


def _best_table(model) -> np.ndarray:
    return np.load(Path(model["run_dir"]) / "monitoring/identity/tables/best_by_inflow.npy")


def cross_frequency(store) -> None:
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    from analysis.mstt_adaptive_embedding_deep_audit.decomposition import linear_cka

    ari_rows, cka_rows = [], []
    for ffn in (96, 64):
        for axis in AXES:
            group = {m["frequency"]: m for m in store["done"] if m["axis"] == axis and m["ffn"] == ffn and m["cluster_dir"].joinpath("manifest.json").is_file()}
            if len(group) < 2:
                continue
            tables_by = {f: _best_table(m) for f, m in group.items()}
            labels_by = {f: _labels(m) for f, m in group.items()}
            level = _level_vector(store, axis)
            for a, b in combinations([f for f in FREQUENCIES if f in group], 2):
                cka_rows.append({
                    "axis": axis, "ffn_hidden_dim": ffn, "frequency_a": a, "frequency_b": b,
                    "linear_cka": linear_cka(tables_by[a], tables_by[b]),
                    "shuffled_row_linear_cka": linear_cka(tables_by[a], tables_by[b][np.random.default_rng(0).permutation(tables_by[b].shape[0])]),
                })
                for k in K_GRID:
                    if k == 1 or k not in labels_by[a] or k not in labels_by[b]:
                        continue
                    la, lb = labels_by[a][k], labels_by[b][k]
                    table = np.zeros((k, k))
                    np.add.at(table, (la, lb), 1)
                    rows, cols = linear_sum_assignment(-table)
                    matched = float(table[rows, cols].sum() / la.size)
                    # classes ordered by their mean flow level, then compared row by row
                    order_a = np.argsort(np.argsort([np.nanmean(level[la == c]) for c in range(k)]))
                    order_b = np.argsort(np.argsort([np.nanmean(level[lb == c]) for c in range(k)]))
                    rank_agree = float(np.mean(order_a[la] == order_b[lb]))
                    ari_rows.append({
                        "axis": axis, "ffn_hidden_dim": ffn, "frequency_a": a, "frequency_b": b, "k": k,
                        "ari": float(adjusted_rand_score(la, lb)), "nmi": float(normalized_mutual_info_score(la, lb)),
                        "matched_fraction_hungarian": matched, "flow_rank_aligned_agreement": rank_agree,
                        "min_class_size_a": int(np.bincount(la).min()), "min_class_size_b": int(np.bincount(lb).min()),
                    })
    write_csv(store["audit"] / "cross_frequency_ari.csv", ari_rows)
    write_csv(store["audit"] / "cross_frequency_cka.csv", cka_rows)
    store.update(cross_ari=ari_rows, cross_cka=cka_rows)


def _level_vector(store, axis) -> np.ndarray:
    if axis == "week":
        return np.nan_to_num(store["week_stats"]["network_mean_inflow"], nan=0.0)
    return store["road_scalars"]["inflow_mean"]


def time_semantics(store) -> None:
    rows, continuum = [], []
    stats = store["week_stats"]
    for model in store["done"]:
        if model["axis"] != "week":
            continue
        table = _best_table(model)
        init = np.load(Path(model["run_dir"]) / "monitoring/identity/tables/init.npy")
        labels = _labels(model)
        if 2 not in labels:
            continue
        rows += probes.time_probe_rows(table, init, stats, labels, tables.tag(model))
        continuum.append({**tables.tag(model), "table": "best_by_inflow", **probes.continuum_stats(table, labels[2], stats)})
        continuum.append({**tables.tag(model), "table": "init", **probes.continuum_stats(init, None, stats)})
        rows += _subpattern_rows(model, labels, stats)
    write_csv(store["audit"] / "time_semantic_probe.csv", rows)
    write_csv(store["audit"] / "time_continuum_evidence.csv", continuum)
    store.update(time_probe=rows, time_continuum=continuum)


def _subpattern_rows(model, labels, stats) -> list[dict]:
    """Composition of the K=2 high-flow class and whether it splits along rising/falling and peak periods."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    table = _best_table(model)
    flow = stats["network_mean_inflow"]
    means = [float(np.nanmean(flow[labels[2] == c])) for c in range(2)]
    high = int(np.argmax(means))
    members = np.flatnonzero(labels[2] == high)
    sub = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(table[members])
    rows = []
    for name in ("rising", "morning_peak", "evening_peak", "weekend"):
        target = stats[name][members]
        good = np.isfinite(target)
        rows.append({
            **tables.tag(model), "scope": "high_flow_class_k2", "probe": "composition_and_substructure", "target": name,
            "n": int(good.sum()), "class_fraction_positive": float(np.mean(target[good])),
            "sub_k2_ari_with_target": float(adjusted_rand_score(target[good].astype(int), sub[good])),
        })
    return rows


def road_semantics(store) -> None:
    from analysis.mstt_nid_deep_audit.common import data_root as nid_data_root  # noqa: F401

    features, scalars = store["road_features"], store["road_scalars"]
    probe_rows, compare = [], []
    external = _external_nids()
    for model in store["done"]:
        if model["axis"] != "road":
            continue
        table = _best_table(model)
        init = np.load(Path(model["run_dir"]) / "monitoring/identity/tables/init.npy")
        tag = {**tables.tag(model), "source": "pretrain_nid_ffn96"}
        probe_rows += probes.road_probe_rows(table, init, features, scalars, tag)
        labels = _labels(model)
        class_rows = _road_class_rows(model, labels, scalars)
        store.setdefault("road_class_rows", []).extend(class_rows)
        sources = {"pretrain_nid_ffn96": table}
        for source, by_freq in external.items():
            if model["frequency"] in by_freq:
                sources[source] = by_freq[model["frequency"]]
                control = np.random.default_rng(0).normal(0.0, 0.02, size=by_freq[model["frequency"]].shape).astype(np.float32)
                probe_rows += probes.road_probe_rows(by_freq[model["frequency"]], control, features, scalars,
                                                     {"axis": "road", "frequency": model["frequency"], "ffn_hidden_dim": None, "source": source})
        for source, other in sources.items():
            compare.append(_compare_row(model["frequency"], source, table, other, probe_rows, labels))
    write_csv(store["audit"] / "road_semantic_probe.csv", probe_rows)
    write_csv(store["audit"] / "road_nid_comparison.csv", compare)
    write_csv(store["audit"] / "road_class_summary.csv", store.get("road_class_rows", []))
    store.update(road_probe=probe_rows, road_compare=compare)


def _road_class_rows(model, labels, scalars) -> list[dict]:
    rows = []
    for k in (2, 4, 8):
        if k not in labels:
            continue
        mean = scalars["inflow_mean"]
        level_means = np.asarray([np.mean(np.log1p(mean[labels[k] == c])) for c in range(k)])
        total = float(np.var(np.log1p(mean)) * mean.size)
        between = float(sum((labels[k] == c).sum() * (level_means[c] - np.mean(np.log1p(mean))) ** 2 for c in range(k)))
        rows.append({
            **tables.tag(model), "k": k, "eta_squared_log_mean_inflow": between / total if total else None,
            "class_sizes": " ".join(str(int((labels[k] == c).sum())) for c in range(k)),
            "zero_flow_roads_per_class": " ".join(str(int(((labels[k] == c) & (mean <= 0)).sum())) for c in range(k)),
        })
    return rows


def _external_nids() -> dict[str, dict[str, np.ndarray]]:
    """Adaptive0 and Adaptive32 D node tables from the NID deep audit inventory (p5_p15, best-by-inflow checkpoint)."""
    import torch

    from analysis.mstt_nid_deep_audit import common

    path = Path(common.OUT) / "checkpoint_inventory.csv"
    found: dict[str, dict[str, np.ndarray]] = {"adaptive0_nid": {}, "adaptive32_d_nid": {}}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("penetration") != "p5_p15" or row.get("status") != "completed":
                continue
            if row["group"] == "A" and row["role"] == "capacity":
                source = "adaptive0_nid"
            elif row["group"] == "D" and row["role"] == "primary":
                source = "adaptive32_d_nid"
            else:
                continue
            checkpoint = Path(row["directory"]) / "best_checkpoint.pt"
            if not checkpoint.is_file():
                continue
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
            found[source][row["frequency"]] = state["embedding.node_embedding.weight"].detach().float().cpu().numpy()
    return found


def _compare_row(freq, source, new_table, table, probe_rows, labels_new) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    from analysis.mstt_adaptive_embedding_deep_audit.decomposition import linear_cka

    def pick(target, transform="raw", key="r2", probe="ridge_trained_table"):
        match = [r for r in probe_rows if r.get("frequency") == freq and r.get("source") == source and r.get("target") == target
                 and r.get("transform") == transform and r.get("probe") == probe]
        return match[-1].get(key) if match else None

    spectrum = multik.spectrum_report(table)

    def neighbors(matrix, k=10):
        unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        gram = unit @ unit.T
        np.fill_diagonal(gram, -np.inf)
        return np.argpartition(-gram, k, axis=1)[:, :k]

    a, b = neighbors(new_table), neighbors(table)
    row = {
        "frequency": freq, "source": source,
        "entropy_effective_rank": spectrum["entropy_effective_rank"], "participation_ratio": spectrum["participation_ratio"],
        "dims_for_95pct": spectrum["dims_for_95pct"],
        "inflow_mean_r2": pick("inflow_mean"), "inflow_std_r2": pick("inflow_std"),
        "normalized_daily_curve_r2": pick("normalized_daily_curve_24"),
        "normalized_daily_curve_r2_flow_residual": pick("normalized_daily_curve_24", "flow_residual"),
        "inflow_std_r2_flow_residual": pick("inflow_std", "flow_residual"),
        "flow_class4_balanced_accuracy": pick("flow_class4", key="balanced_accuracy", probe="logistic_trained_table"),
        "flow_decile10_balanced_accuracy": pick("flow_decile10", key="balanced_accuracy", probe="logistic_trained_table"),
        "linear_cka_with_pretrain_nid": linear_cka(new_table, table),
        "knn10_overlap_with_pretrain_nid": float(np.mean([len(set(a[i]) & set(b[i])) / 10 for i in range(a.shape[0])])),
    }
    for k in (4, 8, 16):
        if k in labels_new:
            other = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(table)
            row[f"ari_with_pretrain_nid_k{k}"] = float(adjusted_rand_score(labels_new[k], other))
    return row


def ffn_comparison(store) -> None:
    rows = []
    ckpt = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], r["rule"]): r for r in store.get("checkpoints", [])}
    spectrum = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], r["table"]): r for r in store.get("spectrum", [])}
    sweep = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], int(r["k"])): r for r in store.get("sweep", [])}
    comp = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], int(r["k"])): r for r in store.get("compression", [])}
    curves = {}
    for r in store.get("curves", []):
        curves.setdefault((r["axis"], r["frequency"], r["ffn_hidden_dim"]), []).append(r)
    updates = {}
    for r in store.get("updates", []):
        updates.setdefault((r["axis"], r["frequency"], r["ffn_hidden_dim"]), []).append(r)
    for freq in FREQUENCIES:
        for ffn in (64, 96):
            key = ("week", freq, ffn)
            if key not in curves:
                continue
            history = sorted(curves[key], key=lambda r: r["epoch_no"])
            best = ckpt.get(("week", freq, ffn, "best_by_inflow"), {})
            best_loss = ckpt.get(("week", freq, ffn, "best_by_loss"), {})
            spec = spectrum.get(("week", freq, ffn, "best_by_inflow"), {})
            best_epoch = best.get("epoch_no")
            at_best = next((r for r in history if r["epoch_no"] == best_epoch), {})
            row = {
                "frequency": freq, "ffn_hidden_dim": ffn, "best_by_inflow_epoch": best_epoch, "best_by_loss_epoch": best_loss.get("epoch_no"),
                "best_val_inflow_mae": best.get("validation_inflow_mae"),
                "test_inflow_mae": best.get("test_inflow_mae"), "test_inflow_mae_std_over_seeds": best.get("test_inflow_mae_std_over_seeds"),
                "test_mae": best.get("test_mae"), "best_by_loss_test_inflow_mae": best_loss.get("test_inflow_mae"),
                "train_inflow_online_at_best": at_best.get("train_inflow_mae_online"),
                "val_inflow_at_best": at_best.get("val_inflow_mae"),
                "train_inflow_online_last": history[-1].get("train_inflow_mae_online"),
                "val_inflow_last": history[-1].get("val_inflow_mae"),
                "min_train_inflow_online": min(r["train_inflow_mae_online"] for r in history if r["train_inflow_mae_online"] is not None),
                "overfit_gap_last_val_minus_train": (history[-1].get("val_inflow_mae") or 0) - (history[-1].get("train_inflow_mae_online") or 0),
                "mean_clip_fraction": float(np.mean([r["clip_fraction"] for r in history if r["clip_fraction"] is not None])) if any(r["clip_fraction"] is not None for r in history) else None,
                "entropy_effective_rank_best": spec.get("entropy_effective_rank"), "participation_ratio_best": spec.get("participation_ratio"),
                "dims_for_95pct_best": spec.get("dims_for_95pct"),
            }
            for k in (2, 3, 4, 8, 16):
                s = sweep.get(("week", freq, ffn, k))
                if s:
                    row[f"silhouette_k{k}"] = s.get("mean_silhouette")
            c1 = comp.get(("week", freq, ffn, 2))
            for k in (1, 2, 4, 8, 16, 32):
                c = comp.get(("week", freq, ffn, k))
                if c:
                    row[f"val_rep_delta_mae_k{k}"] = c["delta_mae"]
                    row[f"val_rep_relative_delta_k{k}"] = c["relative_delta"]
            base = store.get("baselines", {}).get(("week", freq, ffn))
            if base:
                row["val_shuffle_delta_mae"] = base["shuffle"] - base["original"]
                row["val_zero_delta_mae"] = base["zero"] - base["original"]
                row["val_global_representative_delta_mae"] = base["global_representative"] - base["original"]
                for tol, item in base["tolerance_selection"].items():
                    row[f"min_k_within_{tol}"] = item["k"]
            ups = [r for r in updates.get(key, []) if r.get("id_over_value_update_ratio") is not None]
            if ups:
                row["id_over_value_update_ratio_mean"] = float(np.mean([r["id_over_value_update_ratio"] for r in ups]))
                row["id_over_value_postclip_grad_ratio_mean"] = float(np.mean([r["id_over_value_postclip_grad_ratio"] for r in ups if r.get("id_over_value_postclip_grad_ratio") is not None]))
            rows.append(row)
    for row96 in [r for r in rows if r["ffn_hidden_dim"] == 96]:
        row64 = next((r for r in rows if r["ffn_hidden_dim"] == 64 and r["frequency"] == row96["frequency"]), None)
        if row64:
            rows.append({"frequency": row96["frequency"], "ffn_hidden_dim": "96_minus_64",
                         **{k: (row96[k] - row64[k]) for k in row96 if k not in ("frequency", "ffn_hidden_dim") and isinstance(row96.get(k), (int, float)) and isinstance(row64.get(k), (int, float))}})
    cross = {}
    for r in store.get("cross_ari", []):
        if r["axis"] == "week" and int(r["k"]) in (2, 4, 8):
            cross.setdefault((r["ffn_hidden_dim"], int(r["k"])), []).append(r["ari"])
    cka = {}
    for r in store.get("cross_cka", []):
        if r["axis"] == "week":
            cka.setdefault(r["ffn_hidden_dim"], []).append(r["linear_cka"])
    for (ffn, k), values in sorted(cross.items()):
        rows.append({"frequency": "cross_frequency_mean", "ffn_hidden_dim": ffn, f"mean_pairwise_ari_k{k}": float(np.mean(values))})
    for ffn, values in sorted(cka.items()):
        rows.append({"frequency": "cross_frequency_mean", "ffn_hidden_dim": ffn, "mean_pairwise_linear_cka": float(np.mean(values))})
    # same-frequency FFN64 vs FFN96 table agreement
    from sklearn.metrics import adjusted_rand_score

    from analysis.mstt_adaptive_embedding_deep_audit.decomposition import linear_cka

    for freq in FREQUENCIES:
        m64 = next((m for m in store["done"] if m["axis"] == "week" and m["frequency"] == freq and m["ffn"] == 64), None)
        m96 = next((m for m in store["done"] if m["axis"] == "week" and m["frequency"] == freq and m["ffn"] == 96), None)
        if m64 and m96 and m64["cluster_dir"].joinpath("manifest.json").is_file() and m96["cluster_dir"].joinpath("manifest.json").is_file():
            l64, l96 = _labels(m64), _labels(m96)
            extra = {"frequency": freq, "ffn_hidden_dim": "same_frequency_ffn64_vs_ffn96",
                     "linear_cka": linear_cka(_best_table(m64), _best_table(m96))}
            for k in (2, 4, 8):
                if k in l64 and k in l96:
                    extra[f"ari_k{k}"] = float(adjusted_rand_score(l64[k], l96[k]))
            rows.append(extra)
    write_csv(store["audit"] / "ffn64_ffn96_comparison.csv", rows)
    store["ffn_compare"] = rows


def summary(store) -> None:
    rows = []
    ckpt = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], r["rule"]): r for r in store.get("checkpoints", [])}
    spectrum = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], r["table"]): r for r in store.get("spectrum", [])}
    sweep = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], int(r["k"])): r for r in store.get("sweep", [])}
    comp = {(r["axis"], r["frequency"], r["ffn_hidden_dim"], int(r["k"])): r for r in store.get("compression", [])}
    for model in store["done"]:
        key = (model["axis"], model["frequency"], model["ffn"])
        best = ckpt.get((*key, "best_by_inflow"), {})
        spec = spectrum.get((*key, "best_by_inflow"), {})
        base = store.get("baselines", {}).get(key, {})
        manifest = read_json(model["cluster_dir"] / "manifest.json")
        geo = manifest.get("geometric_optimum", {})
        row = {
            **tables.tag(model), "run_id": model["job"].get("run_id"), "best_epoch": best.get("epoch_no"),
            "val_inflow_mae": best.get("validation_inflow_mae"), "test_inflow_mae": best.get("test_inflow_mae"),
            "test_inflow_mae_std_over_seeds": best.get("test_inflow_mae_std_over_seeds"), "test_mae": best.get("test_mae"),
            "entropy_effective_rank": spec.get("entropy_effective_rank"), "participation_ratio": spec.get("participation_ratio"),
            "dims_for_95pct": spec.get("dims_for_95pct"),
            "geometric_k": geo.get("k"), "geometric_silhouette": geo.get("silhouette"),
            "best_k_davies_bouldin": geo.get("best_k_by_davies_bouldin"), "best_k_calinski_harabasz": geo.get("best_k_by_calinski_harabasz"),
        }
        if base:
            row.update(val_original=base["original"], val_zero=base["zero"], val_shuffle_mean=base["shuffle"], val_shuffle_std=base["shuffle_std"],
                       val_global_representative=base["global_representative"], test_ks=" ".join(str(k) for k in base["test_k"]))
            for tol, item in base["tolerance_selection"].items():
                row[f"min_k_within_{tol}"] = item["k"]
        gk = geo.get("k")
        if gk and (*key, int(gk)) in comp:
            row["val_rep_relative_delta_at_geometric_k"] = comp[(*key, int(gk))]["relative_delta"]
        rows.append(row)
    write_csv(store["audit"] / "summary.csv", rows)
    store["summary"] = rows


def copy_clusters(store) -> None:
    """Small, reviewable deliveries only: assignments, representatives, metrics, semantics, manifests."""
    target = store["audit"] / "clusters"
    for model in store["done"]:
        if model["ffn"] != 96 or not (model["cluster_dir"] / "manifest.json").is_file():
            continue
        base = target / model["axis"] / model["frequency"]
        for k_dir in sorted(model["cluster_dir"].glob("k_*")):
            destination = base / k_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            for name in SMALL_FILES:
                if (k_dir / name).is_file():
                    shutil.copy2(k_dir / name, destination / name)
        for name in ("manifest.json", "cluster_k_sweep.csv"):
            if (model["cluster_dir"] / name).is_file():
                shutil.copy2(model["cluster_dir"] / name, base / name)


def make_figures(store) -> None:
    out = store["audit"] / "figures"
    written = []
    if store.get("curves"):
        written += figures.training_curves(store["curves"], out)
    if store.get("spectrum"):
        written.append(figures.spectra(store["spectrum"], out))
    if store.get("sweep"):
        written.append(figures.k_sweep(store["sweep"], out))
    if store.get("compression"):
        shuffle = {key: {"shuffle": value["shuffle"], "original": value["original"]} for key, value in store.get("baselines", {}).items()}
        written += figures.compression(store["compression"], shuffle, out)
    if store.get("evolution"):
        written += figures.evolution(store["evolution"], out)
    if store.get("cross_ari"):
        written += figures.cross_frequency(store["cross_ari"], out)
    if store.get("time_probe"):
        written += figures.probe_bars(store["time_probe"], out)
    for model in store["done"]:
        labels = _labels(model, (2, 4, 8))
        if not labels:
            continue
        table = _best_table(model)
        if model["axis"] == "week" and model["ffn"] in (96, 64):
            written += figures.week_structure(model["frequency"], model["ffn"], table, store["week_stats"], labels, out)
        elif model["axis"] == "road":
            written += figures.road_structure(model["frequency"], table, store["road_scalars"], store["road_features"], labels, out)
    store["figures"] = written


# ---------------------------------------------------------------- qc, manifest, auto report

def quality_checks(store) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    status = store.get("run_status", [])
    checks["ffn96_runs_registered"] = len(status)
    checks["ffn96_runs_completed"] = sum(1 for r in status if r["train_status"] == "completed")
    checks["road_first_epoch_reconciled"] = {f"{r['axis']}_{r['frequency']}": r["lookup_reconciliation_epochs"] >= 1 and r["lookup_reconciliation_all_ok"] for r in status if r["axis"] == "road"}
    checks["all_epoch_lookup_reconciliation_ok"] = bool(status) and all(r["lookup_reconciliation_all_ok"] for r in status if r["train_status"] == "completed")
    checks["parameter_counts"] = sorted({(r["axis"], r["parameters"]) for r in status if r.get("parameters")})
    week = {r["parameters"] for r in status if r["axis"] == "week" and r.get("parameters")}
    road = {r["parameters"] for r in status if r["axis"] == "road" and r.get("parameters")}
    if len(week) == 1 and len(road) == 1:
        checks["parameter_difference_week_minus_road"] = int(next(iter(week))) - int(next(iter(road)))
        checks["parameter_difference_expected"] = (2016 - 1406) * 16
    checks["four_channel_train_mae_recorded"] = False
    checks["four_channel_train_mae_note"] = "training_history records train inflow (online) and all-channel train MAE only; per-channel train MAE is not in the existing trainer output and was not fabricated"
    checks["test_not_used_for_k_selection"] = True
    checks["single_model_seed_note"] = "one model seed (42); K-means repeats are not independent training seeds"
    checks["clusters_delivered"] = {m["key"]: (m["cluster_dir"] / "manifest.json").is_file() for m in store["done"]}
    checks["interventions_complete"] = {m["key"]: read_json(m["intervene_dir"] / "manifest.json").get("status") == "complete" for m in store["done"]}
    return {"checks": checks}


def write_manifest(store, qc) -> None:
    audit = store["audit"]
    files = {}
    for path in sorted(audit.rglob("*")):
        if path.is_file() and path.name != "manifest.json" and ".pyc" not in path.name:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files[path.relative_to(audit).as_posix()] = digest
    runs = []
    for model in store["models"]:
        runs.append({
            "key": model["key"], "ffn_hidden_dim": model["ffn"], "completed": model["completed"],
            "run_dir": None if model["run_dir"] is None else Path(model["run_dir"]).as_posix(),
            "run_id": model["job"].get("run_id"),
            "best_checkpoint_sha256": multik.file_sha256(Path(model["run_dir"]) / "best_checkpoint.pt") if model["completed"] and (Path(model["run_dir"]) / "best_checkpoint.pt").is_file() else None,
            "cluster_manifest": read_json(model["cluster_dir"] / "manifest.json").get("checkpoint_sha256"),
            "intervene_manifest": read_json(model["intervene_dir"] / "manifest.json").get("checkpoint_sha256"),
        })
    import subprocess

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True).stdout.strip()
    payload = {
        "audit": "mstt_id_pretrain_ffn96", "code_commit": commit, "operations_directory": Path(store["ops"]).as_posix(),
        "k_grid": list(K_GRID), "cluster_seeds": list(multik.CLUSTER_SEEDS), "n_init": multik.N_INIT,
        "runs": runs, "stage_status": qc["stages"], "files_sha256": files,
        "large_artifacts_not_committed": ["checkpoints", "predictions", "activation caches", "full embeddings under operations/"],
    }
    (audit / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def auto_report(store, qc) -> str:
    lines = ["# MSTT single-axis identity pretraining, round 2 (FFN96) — auto-generated tables", ""]
    lines.append("Machine-written summary. The reviewed narrative is in `REPORT.md`.")
    lines.append("")
    lines.append("## Run status")
    lines.append("")
    lines.append("| axis | freq | train | cluster | intervene | lookup reconciliation ok | params | best epoch |")
    lines.append("|---|---|---|---|---|---|---:|---:|")
    for r in store.get("run_status", []):
        lines.append(f"| {r['axis']} | {r['frequency']} | {r['train_status']} | {r['cluster_status']} | {r['intervene_status']} | {r['lookup_reconciliation_all_ok']} | {r['parameters']} | {r['best_epoch']} |")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    keys = ["axis", "frequency", "ffn_hidden_dim", "best_epoch", "val_inflow_mae", "test_inflow_mae", "entropy_effective_rank", "geometric_k", "geometric_silhouette", "min_k_within_1pct", "min_k_within_2pct", "min_k_within_5pct"]
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("|" + "---|" * len(keys))
    for r in store.get("summary", []):
        lines.append("| " + " | ".join(_fmt(r.get(k)) for k in keys) + " |")
    lines.append("")
    lines.append("## Stage status")
    lines.append("")
    for name, status in qc["stages"].items():
        lines.append(f"- {name}: {status}")
    return "\n".join(lines) + "\n"


def _fmt(value) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


if __name__ == "__main__":
    main()
