"""Per-model tables for the FFN96 identity audit: curves, spectra, evolution, update split, FFN stats."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_id_pretrain import multik

FREQUENCIES = ("30min", "1h", "2h", "day")


# ---------------------------------------------------------------- registry

def registry(ops96: Path, ops64_state: Path) -> list[dict[str, Any]]:
    """Every identity run the audit may read. A model needs a finished, matching training directory."""
    models: list[dict[str, Any]] = []
    state96 = multik.read_json(ops96 / "state.json")
    for job in state96.get("jobs") or []:
        models.append(_entry(job, 96, ops96 / "clusters", ops96 / "interventions"))
    state64 = multik.read_json(ops64_state)
    ref = ops96 / "ffn64_reference"
    for job in state64.get("jobs") or []:
        if job.get("axis") == "week" and job.get("train_status") == "completed":
            models.append(_entry(job, 64, ref / "clusters", ref / "interventions"))
    return models


def _entry(job: dict, ffn: int, cluster_root: Path, intervene_root: Path) -> dict[str, Any]:
    run_dir = Path(job["run_directory"]) if job.get("run_directory") else None
    completed = job.get("train_status") == "completed" and run_dir is not None and run_dir.is_dir()
    axis, freq = job["axis"], job["frequency"]
    return {
        "key": f"{axis}_{freq}_ffn{ffn}",
        "axis": axis,
        "frequency": freq,
        "ffn": ffn,
        "run_dir": run_dir,
        "completed": bool(completed),
        "job": job,
        "cluster_dir": Path(cluster_root) / axis / freq,
        "intervene_dir": Path(intervene_root) / axis / freq,
    }


def tag(model: dict) -> dict[str, Any]:
    return {"axis": model["axis"], "frequency": model["frequency"], "ffn_hidden_dim": model["ffn"]}


# ---------------------------------------------------------------- training history

def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def clip_frequency(run_dir: Path) -> dict[int, dict[str, float]]:
    path = Path(run_dir) / "monitoring/steps.jsonl"
    stats: dict[int, list[int]] = {}
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if '"train_step"' not in line:
                continue
            row = json.loads(line)
            bucket = stats.setdefault(int(row["epoch_no"]), [0, 0])
            bucket[0] += 1
            bucket[1] += int(bool(row.get("clip_triggered")))
    return {epoch: {"steps": total, "clipped": clipped, "clip_fraction": clipped / total} for epoch, (total, clipped) in stats.items() if total}


def training_curve_rows(model: dict) -> list[dict[str, Any]]:
    run_dir = Path(model["run_dir"])
    clip = clip_frequency(run_dir)
    rows = []
    with (run_dir / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            epoch_no = int(raw["epoch"]) + 1
            rows.append({
                **tag(model),
                "epoch_no": epoch_no,
                "learning_rate": _float(raw.get("learning_rate")),
                "train_loss": _float(raw.get("train_loss")),
                "train_supervised_mae": _float(raw.get("train_supervised_mae")),
                "train_raw_mae": _float(raw.get("train_raw_mae")),
                "train_inflow_mae_online": _float(raw.get("train_inflow_mae_online")),
                "val_inflow_mae": _float(raw.get("val_inflow_mae")),
                "val_outflow_mae": _float(raw.get("val_outflow_mae")),
                "val_accumulation_start_mae": _float(raw.get("val_accumulation_start_mae")),
                "val_accumulation_end_mae": _float(raw.get("val_accumulation_end_mae")),
                "val_mae": _float(raw.get("val_mae")),
                "val_objective_loss": _float(raw.get("val_objective_loss")),
                "mean_validation_mae": _float(raw.get("mean_validation_mae")),
                "std_validation_mae": _float(raw.get("std_validation_mae")),
                "grad_norm_max": _float(raw.get("grad_norm_max")),
                "clip_fraction": clip.get(epoch_no, {}).get("clip_fraction"),
                "epoch_train_seconds": _float(raw.get("epoch_train_seconds")),
                "epoch_total_seconds": _float(raw.get("epoch_total_seconds")),
                "peak_gpu_memory_allocated_mb": _float(raw.get("peak_gpu_memory_allocated_mb")),
                "peak_gpu_memory_reserved_mb": _float(raw.get("peak_gpu_memory_reserved_mb")),
                "best_by_inflow_epoch_so_far": int(raw["best_by_inflow_epoch"]) + 1 if raw.get("best_by_inflow_epoch") not in (None, "") else None,
            })
    return rows


def checkpoint_rows(model: dict) -> list[dict[str, Any]]:
    run_dir = Path(model["run_dir"])
    comparison = multik.read_json(run_dir / "checkpoint_comparison.json")
    rows = []
    for rule in ("best_by_inflow", "best_by_loss"):
        entry = comparison.get(rule)
        if not entry:
            continue
        mean = entry["test"]["mean"]
        seeds = entry["test"]["per_seed"]
        inflow = [float(seeds[s]["inflow_mae"]) for s in seeds]
        rows.append({
            **tag(model), "rule": rule, "epoch_no": entry.get("epoch_no"),
            "validation_inflow_mae": entry.get("validation_inflow_mae"),
            "validation_objective_loss": entry.get("validation_objective_loss"),
            "test_inflow_mae": mean["inflow_mae"],
            "test_inflow_mae_std_over_seeds": float(np.std(inflow, ddof=1)) if len(inflow) > 1 else None,
            "test_mae": mean["mae"], "test_outflow_mae": mean["outflow_mae"],
            "test_accumulation_start_mae": mean["accumulation_start_mae"],
            "test_accumulation_end_mae": mean["accumulation_end_mae"],
            "test_rmse": mean["rmse"], "test_wape": mean["wape"],
            "same_epoch": comparison.get("same_epoch"),
            "primary_audit_checkpoint": int(rule == "best_by_inflow"),
        })
    return rows


# ---------------------------------------------------------------- saved identity tables

def saved_tables(run_dir: Path) -> list[tuple[str, int | None, Path]]:
    """(stem, epoch_no or None, path) for init, every saved epoch, and the two best tables."""
    root = Path(run_dir) / "monitoring/identity/tables"
    items: list[tuple[str, int | None, Path]] = []
    if (root / "init.npy").is_file():
        items.append(("init", 0, root / "init.npy"))
    for path in sorted(root.glob("epoch_*.npy")):
        items.append((path.stem, int(path.stem.split("_")[1]), path))
    for stem in ("best_by_inflow", "best_by_loss"):
        if (root / f"{stem}.npy").is_file():
            meta = multik.read_json(root / f"{stem}.json")
            epoch = meta.get("epoch")
            items.append((stem, None if epoch is None else int(epoch) + 1, root / f"{stem}.npy"))
    return items


def spectrum_rows(model: dict) -> list[dict[str, Any]]:
    run_dir = Path(model["run_dir"])
    init = np.load(run_dir / "monitoring/identity/tables/init.npy")
    rows = []
    for stem, epoch, path in saved_tables(run_dir):
        table = np.load(path)
        report = multik.spectrum_report(table, None if stem == "init" else init)
        eig = report.pop("eigenvalues")
        cum = report.pop("cumulative_explained")
        row = {**tag(model), "table": stem, "epoch_no": epoch, **report}
        for index in range(16):
            row[f"eigenvalue_{index + 1}"] = eig[index] if index < len(eig) else None
            row[f"cumulative_explained_{index + 1}"] = cum[index] if index < len(cum) else None
        rows.append(row)
    return rows


def evolution_rows(model: dict, stats: dict | None, features: dict | None, scalars: dict | None) -> list[dict[str, Any]]:
    """Cluster formation, stability, rank, and decodability along the saved training epochs."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    run_dir = Path(model["run_dir"])
    tables = [(stem, epoch, np.load(path)) for stem, epoch, path in saved_tables(run_dir)]
    final = next((table for stem, _e, table in tables if stem == "best_by_inflow"), tables[-1][2])
    init = tables[0][2]
    history = {int(row["epoch_no"]): row for row in training_curve_rows(model)}
    best_epoch = next((epoch for stem, epoch, _t in tables if stem == "best_by_inflow"), None)
    ks = (2, 4, 8)
    final_labels = {k: KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(final) for k in ks}
    rows = []
    previous_labels: dict[int, np.ndarray] = {}
    ordered = sorted([t for t in tables if t[0].startswith("epoch_") or t[0] == "init"], key=lambda item: item[1])
    ordered += [t for t in tables if t[0].startswith("best_")]
    for stem, epoch, table in ordered:
        spectrum = multik.spectrum_report(table, init)
        row: dict[str, Any] = {
            **tag(model), "table": stem, "epoch_no": epoch,
            "entropy_effective_rank": spectrum["entropy_effective_rank"],
            "participation_ratio": spectrum["participation_ratio"],
            "dims_for_95pct": spectrum["dims_for_95pct"],
            "pc1_cumulative": spectrum["pc1_cumulative"],
            "init_distance_p50": spectrum.get("init_distance_p50"),
            "init_distance_over_init_norm_p50": spectrum.get("init_distance_over_init_norm_p50"),
            "mean_row_norm": spectrum["mean_row_norm"],
            "val_inflow_mae_at_epoch": history.get(epoch, {}).get("val_inflow_mae") if stem.startswith("epoch_") else None,
            "is_best_by_inflow_epoch": int(best_epoch is not None and epoch == best_epoch),
        }
        if stem != "init" and float(np.linalg.norm(table - init)) > 0.0:
            for k in ks:
                labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(table)
                row[f"silhouette_k{k}"] = float(silhouette_score(table, labels))
                row[f"ari_vs_final_k{k}"] = float(adjusted_rand_score(final_labels[k], labels))
                row[f"ari_vs_previous_saved_k{k}"] = float(adjusted_rand_score(previous_labels[k], labels)) if k in previous_labels and stem.startswith("epoch_") else None
                centers = np.vstack([table[labels == c].mean(axis=0) for c in range(k)])
                parts = multik.within_between(table, labels, centers)
                row[f"within_fraction_k{k}"] = parts["within_fraction"]
                row[f"within_ss_k{k}"] = parts["within_ss"]
                row[f"between_ss_k{k}"] = parts["between_ss"]
                if stem.startswith("epoch_"):
                    previous_labels[k] = labels
        if stats is not None and model["axis"] == "week":
            from analysis.mstt_id_pretrain import probes

            flow = stats["network_mean_inflow"]
            pred = probes.blocked_predict(table, flow, np.arange(table.shape[0]))
            row["blocked_r2_network_inflow"] = probes._score(flow, pred, False)["r2"]
        if scalars is not None and model["axis"] == "road":
            from analysis.mstt_nid_deep_audit import cv_probes

            folds = cv_probes.fold_indices(table.shape[0])
            score, _p = cv_probes.regress(table, np.log1p(scalars["inflow_mean"]), folds, kind="ridge")
            row["cv_r2_log_inflow_mean"] = score["r2"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- update split and FFN monitor

def update_division_rows(model: dict) -> list[dict[str, Any]]:
    """Identity versus Value: per-epoch mean of sampled step norms, and per-parameter-RMS from module rows."""
    run_dir = Path(model["run_dir"])
    path = run_dir / "monitoring/identity/update_samples.jsonl"
    per_epoch: dict[int, list[dict]] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("skipped"):
                    continue
                per_epoch.setdefault(int(row["epoch_no"]), []).append(row)
    # (epoch, group, step) -> [(grad_norm_used, update_norm, relative_update, numel)] over that group's modules
    modules: dict[tuple[int, str, int], list[tuple[float, float, float, int]]] = {}
    mod_path = run_dir / "monitoring/update_modules.csv"
    if mod_path.is_file():
        with mod_path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                name = raw["module"]
                group = ("identity" if name in {"embedding.week_embedding", "embedding.node_embedding"}
                         else "value" if name.startswith(("embedding.value_mlps", "embedding.auxiliary_gate"))
                         else "ffn" if name == "blocks.0.ffn" else None)
                if group is None:
                    continue
                modules.setdefault((int(raw["epoch_no"]), group, int(raw["step_index"])), []).append((
                    float(raw["grad_norm_used"]), float(raw["update_norm"]), float(raw["relative_update"]), int(float(raw["param_numel"])),
                ))
    per_param: dict[tuple[int, str], list[tuple[float, float, float]]] = {}
    for (epoch, group, _step), items in modules.items():
        numel = sum(item[3] for item in items)
        grad = float(np.sqrt(sum(item[0] ** 2 for item in items)))
        update = float(np.sqrt(sum(item[1] ** 2 for item in items)))
        per_param.setdefault((epoch, group), []).append((grad / np.sqrt(numel), update / np.sqrt(numel), float(np.mean([item[2] for item in items]))))
    rows = []
    for epoch in sorted(per_epoch):
        samples = per_epoch[epoch]

        def mean(key, group=None):
            values = [(item[group] if group else item).get(key) for item in samples if (item[group] if group else item) is not None]
            values = [float(v) for v in values if v is not None]
            return float(np.mean(values)) if values else None

        row = {
            **tag(model), "epoch_no": epoch, "sampled_steps": len(samples),
            "id_preclip_norm": mean("id_preclip_norm"), "id_postclip_norm": mean("id_postclip_norm"),
            "id_update_norm": mean("id_update_norm"),
            "value_preclip_norm": mean("value_preclip_norm"), "value_postclip_norm": mean("value_postclip_norm"),
            "value_update_norm": mean("value_update_norm"),
            "hit_relative_update": mean("relative_update", "hit"),
            "hit_near_zero_grad_fraction": mean("near_zero_grad_fraction", "hit"),
            "unhit_rows_mean": mean("unhit_rows"),
            "hit_update_norm": mean("update_norm", "hit"),
        }
        if row["value_update_norm"]:
            row["id_over_value_update_ratio"] = row["id_update_norm"] / row["value_update_norm"]
        if row["value_postclip_norm"]:
            row["id_over_value_postclip_grad_ratio"] = row["id_postclip_norm"] / row["value_postclip_norm"]
        for group in ("identity", "value", "ffn"):
            items = per_param.get((epoch, group))
            if items:
                row[f"{group}_grad_rms_per_param"] = float(np.mean([item[0] for item in items]))
                row[f"{group}_update_rms_per_param"] = float(np.mean([item[1] for item in items]))
                row[f"{group}_relative_update_mean"] = float(np.mean([item[2] for item in items]))
        rows.append(row)
    return rows


def ffn_rows(model: dict) -> list[dict[str, Any]]:
    """FFN probe summary per probed epoch (validation probes, averaged over the probe batches)."""
    run_dir = Path(model["run_dir"])
    path = run_dir / "monitoring/ffn_capacity.jsonl"
    if not path.is_file():
        return []
    groups: dict[int, list[dict]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") != "validation" or not row.get("applicable"):
                continue
            groups.setdefault(int(row["epoch_no"]), []).append(row)
    out = []
    for epoch in sorted(groups):
        items = groups[epoch]

        def mean(getter):
            values = []
            for item in items:
                try:
                    value = getter(item)
                except (KeyError, TypeError):
                    value = None
                if value is not None and np.isfinite(value):
                    values.append(float(value))
            return float(np.mean(values)) if values else None

        out.append({
            **tag(model), "epoch_no": epoch, "probes": len(items), "hidden_dim": items[0]["hidden_dim"],
            "hidden_effective_rank": mean(lambda r: r["hidden_units"]["effective_rank"]),
            "hidden_energy_max_share": mean(lambda r: r["hidden_units"]["energy_max_share"]),
            "hidden_low_energy_fraction": mean(lambda r: r["hidden_units"]["low_energy_fraction"]),
            "hidden_mean_abs_offdiag_correlation": mean(lambda r: r["hidden_units"]["mean_abs_offdiag_correlation"]),
            "ffn_output_rms": mean(lambda r: r["residual"]["output_rms"]),
            "ffn_output_over_input_rms": mean(lambda r: r["residual"]["output_over_input_rms"]),
            "ffn_output_input_cosine": mean(lambda r: r["residual"]["cosine_output_input"]),
            "gate_pre_rms": mean(lambda r: r["tensors"]["gate_pre"]["rms"]),
            "gate_silu_rms": mean(lambda r: r["tensors"]["gate_silu"]["rms"]),
            "value_proj_rms": mean(lambda r: r["tensors"]["value"]["rms"]),
            "hidden_product_rms": mean(lambda r: r["tensors"]["hidden_product"]["rms"]),
            "hidden_product_near_zero_fraction": mean(lambda r: r["tensors"]["hidden_product"]["near_zero_fraction"]),
        })
    return out
