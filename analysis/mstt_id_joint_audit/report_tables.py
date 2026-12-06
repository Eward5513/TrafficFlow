"""CSV tables of the joint NID16 + TOW16 audit: training evidence, cross-model comparison, offline stage results.

Reads only finished artifacts (run directories named by the scheduler state, reference runs, audit-data stage
outputs). Whatever is missing is written as NA with its reason; nothing is estimated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_id_joint_audit import common
from analysis.mstt_id_joint_audit.common import FREQUENCIES, REPORT_DIR, STATES

SEEDS = (42, 43, 44, 45, 46)
RULES = (("best_by_inflow", ""), ("best_by_loss", "by_loss"))
MONITOR_CSVS = (
    ("identity_gradient_statistics.csv", "gradient_epoch.csv"),
    ("identity_optimizer_updates.csv", "optimizer_epoch.csv"),
    ("identity_state_gradient_conflict.csv", "gradient_conflict.csv"),
    ("identity_activation_statistics.csv", "activation_epoch.csv"),
    ("attention_identity_contribution.csv", "attention_contribution.csv"),
    ("attention_pattern_intervention.csv", "attention_pattern.csv"),
    ("hidden_spatiotemporal_anova.csv", "hidden_anova.csv"),
)
STAGE_CSVS = {
    "static": ("nid_semantic_probe.csv", "nid_cluster_sweep.csv", "nid_low_rank_metrics.csv", "nid_residual_decomposition.csv",
               "tow_semantic_probe.csv", "tow_spectrum.csv", "tow_continuity.csv", "tow_anova.csv", "cross_model_identity_comparison.csv",
               "compression_static_metrics.csv", "compression_storage_budget.csv"),
    "screen": ("frozen_replay_screening.csv", "temporal_frequency_intervention.csv", "pca_direction_sensitivity.csv",
               "residual_recovery_curves.csv"),
    "full": ("frozen_replay_validation.csv", "scenario_error_comparison.csv", "identity_nonadditivity.csv",
             "joint_compression_intervention.csv", "compression_pareto_frontier.csv", "compression_thresholds.csv",
             "adaptive0_nid_intervention.csv", "standalone_nid_intervention.csv"),
    "test": ("frozen_replay_test.csv", "locked_pick_verdicts.csv"),
}


def read_json(path: Path, default: Any = None) -> Any:
    return common.read_json(path, default)


def joint_runs() -> dict[str, tuple[Path | None, str]]:
    state = read_json(common.ops_dir() / "state.json", {})
    out: dict[str, tuple[Path | None, str]] = {}
    for job in state.get("jobs", []):
        status = str(job.get("train_status"))
        directory = Path(job["run_directory"]) if job.get("run_directory") else None
        if directory is None and job.get("run_id"):
            from analysis.mstt_staged_nid_tid_d80_ffn160.common import locate_run

            directory = locate_run(common.DATASET[job["frequency"]], common.EXPERIMENT, str(job["run_id"]))
        out[job["frequency"]] = (directory if status == "completed" else None, status if status != "completed" or directory else "completed but run directory not found")
    for frequency in FREQUENCIES:
        out.setdefault(frequency, (None, "no job record"))
    return out


def model_runs(frequency: str, joint: Path | None, joint_status: str) -> dict[str, tuple[Path | None, str]]:
    return {
        "E_joint": (joint, joint_status),
        "A_adaptive0": common.find_run(frequency, common.ADAPTIVE0),
        "B_standalone_nid_ffn96": common.reference_run("ffn96", "road", frequency),
        "C_standalone_tow_ffn96": common.reference_run("ffn96", "week", frequency),
        "D_adaptive32": common.find_run(frequency, common.ADAPTIVE32),
    }


def concat_monitor(joint: dict, name: str) -> list[dict]:
    rows = []
    for frequency, (directory, status) in joint.items():
        if directory is None:
            continue
        for row in common.read_csv(common.joint_dir(directory) / name):
            rows.append({"frequency": frequency, **row})
    return rows


def lookup_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, _) in joint.items():
        if directory is None:
            continue
        path = common.joint_dir(directory) / "lookup_epoch_log.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            for axis, payload in (entry.get("axes") or {}).items():
                rows.append({"frequency": frequency, "epoch_no": entry.get("epoch_no"), "axis": axis,
                             **{key: value for key, value in payload.items() if not isinstance(value, (dict, list))}})
    return rows


def _table_stats(table: np.ndarray, init: np.ndarray, previous: np.ndarray | None) -> dict:
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular ** 2
    total = energy.sum()
    share = energy / total if total > 0 else energy
    p = share[share > 0]
    flat, flat0 = values.ravel(), np.asarray(init, dtype=np.float64).ravel()
    return {
        "rms": float(np.sqrt(np.mean(values ** 2))), "row_norm_mean": float(np.linalg.norm(values, axis=1).mean()),
        "relative_change_from_init": float(np.linalg.norm(flat - flat0) / max(np.linalg.norm(flat0), 1e-12)),
        "cosine_with_init": float(flat @ flat0 / max(np.linalg.norm(flat) * np.linalg.norm(flat0), 1e-12)),
        "relative_step_from_previous_epoch": None if previous is None else float(
            np.linalg.norm(flat - np.asarray(previous, dtype=np.float64).ravel()) / max(np.linalg.norm(flat), 1e-12)),
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())) if p.size else 0.0,
        "pc1_share": float(share[0]) if share.size else 0.0, "top4_share": float(share[:4].sum()), "top8_share": float(share[:8].sum()),
    }


def _tow_anova(table: np.ndarray) -> dict:
    cube = np.asarray(table, dtype=np.float64).reshape(7, 288, -1)
    mu = cube.mean(axis=(0, 1))
    dow = cube.mean(axis=1) - mu
    tod = cube.mean(axis=0) - mu
    interaction = cube - mu - dow[:, None] - tod[None]
    energies = {"dow_main": float(288 * np.sum(dow ** 2)), "tod_main": float(7 * np.sum(tod ** 2)),
                "interaction": float(np.sum(interaction ** 2))}
    total = sum(energies.values())
    return {f"anova_{key}_share": value / total if total > 0 else None for key, value in energies.items()}


def evolution_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, _) in joint.items():
        if directory is None:
            continue
        history = {int(float(row["epoch"])): row for row in common.read_csv(Path(directory) / "training_history.csv") if row.get("epoch")}
        for axis in ("road", "week"):
            root = Path(directory) / "monitoring/identity" / axis / "tables"
            init_path = root / f"{axis}_init.npy"
            if not init_path.is_file():
                continue
            init = np.load(init_path)
            previous = None
            for path in sorted(root.glob(f"{axis}_epoch_*.npy")):
                epoch_no = int(path.stem.rsplit("_", 1)[1])
                table = np.load(path)
                row = {"frequency": frequency, "axis": "NID" if axis == "road" else "TOW", "epoch_no": epoch_no,
                       **_table_stats(table, init, previous)}
                if axis == "week":
                    row.update(_tow_anova(table))
                hist = history.get(epoch_no - 1) or {}
                row["train_loss"], row["val_inflow_mae"] = hist.get("train_loss"), hist.get("val_inflow_mae")
                rows.append(row)
                previous = table
    return rows


def parameter_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, status) in joint.items():
        path = None if directory is None else common.joint_dir(directory) / "structure.json"
        structure = read_json(path, {}) if path is not None else {}
        parameters = structure.get("parameters") or read_json(REPORT_DIR / "manifest.json", {}).get("parameters", {})
        total = (parameters.get("all") or {}).get("total")
        for group, entry in parameters.items():
            if isinstance(entry, dict):
                rows.append({"frequency": frequency, "group": group, "total": entry.get("total"), "trainable": entry.get("trainable"),
                             "fraction_of_total": None if not total else entry.get("total", 0) / total, "source": "run structure.json" if structure else "launch manifest"})
    return rows


def run_metrics(directory: Path | None, rule_dir: str, rule: str) -> dict:
    if directory is None:
        return {}
    base = Path(directory) / rule_dir if rule_dir else Path(directory)
    comparison = read_json(Path(directory) / "checkpoint_comparison.json", {})
    out: dict[str, Any] = {"best_epoch": (comparison.get(rule) or {}).get("epoch_no")}
    for split in ("validation", "test"):
        payload = read_json(base / f"{split}_sampling_metrics.json", {})
        if not payload:
            return {}
        out[f"{split}_mean"] = payload["mean"]
        out[f"{split}_per_seed"] = payload["per_seed"]
    return out


def performance_rows(joint: dict) -> tuple[list[dict], list[dict]]:
    rows, deltas = [], []
    keys = ["inflow_mae", "inflow_rmse", "inflow_wape", "mae", "rmse", "wape", *(f"{s}_mae" for s in STATES[1:])]
    for frequency in FREQUENCIES:
        runs = model_runs(frequency, *joint[frequency])
        for rule, rule_dir in RULES:
            cache = {}
            for label, (directory, status) in runs.items():
                metrics = run_metrics(directory, rule_dir, rule)
                cache[label] = metrics
                if not metrics:
                    rows.append({"frequency": frequency, "rule": rule, "model": label, "split": "NA", "seed": "NA",
                                 "na_reason": status if directory is None else "metric files missing"})
                    continue
                for split in ("validation", "test"):
                    for seed in (*SEEDS, "mean"):
                        source = metrics[f"{split}_mean"] if seed == "mean" else metrics[f"{split}_per_seed"].get(str(seed), {})
                        rows.append({"frequency": frequency, "rule": rule, "model": label, "split": split, "seed": seed,
                                     "run_dir": Path(directory).as_posix(), "best_epoch": metrics["best_epoch"],
                                     **{key: source.get(key) for key in keys}})
            joint_metrics = cache.get("E_joint")
            for label, metrics in cache.items():
                if label == "E_joint":
                    continue
                row = {"frequency": frequency, "rule": rule, "comparison": f"E_joint_minus_{label}", "positive_means": "joint is worse",
                       "reference_only": label != "A_adaptive0"}
                if not joint_metrics or not metrics:
                    row["na_reason"] = "joint or reference missing"
                    deltas.append(row)
                    continue
                for split in ("validation", "test"):
                    for key in ("inflow_mae", "inflow_rmse", "inflow_wape", "mae"):
                        row[f"{split}_delta_{key}"] = float(joint_metrics[f"{split}_mean"][key]) - float(metrics[f"{split}_mean"][key])
                    paired = [float(joint_metrics[f"{split}_per_seed"][str(s)]["inflow_mae"]) - float(metrics[f"{split}_per_seed"][str(s)]["inflow_mae"])
                              for s in SEEDS]
                    row[f"{split}_seeds_joint_better"] = int(sum(item < 0 for item in paired))
                    row[f"{split}_paired_delta_std"] = float(np.std(paired, ddof=1))
                    for state in STATES:
                        row[f"{split}_delta_{state}_mae"] = float(joint_metrics[f"{split}_mean"][f"{state}_mae"]) - float(metrics[f"{split}_mean"][f"{state}_mae"])
                row["note"] = ("single model seed: the five scored sampling seeds share one trained model, so the paired spread reflects data sampling, "
                               "not training variance" + ("" if label == "A_adaptive0" else "; d_model/FFN differ from the joint model, reference only"))
                deltas.append(row)
    return rows, deltas


def config_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, status) in joint.items():
        reference, ref_status = common.find_run(frequency, common.ADAPTIVE0)
        if directory is None or reference is None:
            rows.append({"frequency": frequency, "key": "NA", "note": f"joint: {status}; adaptive0: {ref_status}"})
            continue
        new = read_json(Path(directory) / "resolved_config.json", {})
        old = read_json(Path(reference) / "resolved_config.json", {})
        for key in sorted(set(new) | set(old)):
            if key in {"run_id", "output_root", "run_directory", "experiment_id", "log_path"} or new.get(key) == old.get(key):
                continue
            rows.append({"frequency": frequency, "key": key, "adaptive0": json.dumps(old.get(key), ensure_ascii=False, default=str)[:300],
                         "joint": json.dumps(new.get(key), ensure_ascii=False, default=str)[:300]})
    return rows


def training_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, status) in joint.items():
        if directory is None:
            rows.append({"frequency": frequency, "train_status": status})
            continue
        history = common.read_csv(Path(directory) / "training_history.csv")
        comparison = read_json(Path(directory) / "checkpoint_comparison.json", {})
        last = history[-1] if history else {}
        rows.append({"frequency": frequency, "train_status": status, "run_dir": Path(directory).as_posix(), "epochs": len(history),
                     "best_by_inflow_epoch": (comparison.get("best_by_inflow") or {}).get("epoch_no"),
                     "best_by_loss_epoch": (comparison.get("best_by_loss") or {}).get("epoch_no"),
                     "final_train_loss": last.get("train_loss"), "final_val_inflow_mae": last.get("val_inflow_mae"),
                     "best_by_inflow_value": last.get("best_by_inflow_value"), "best_by_loss_value": last.get("best_by_loss_value")})
    return rows


def checkpoint_rows(joint: dict) -> list[dict]:
    rows = []
    for frequency, (directory, status) in joint.items():
        comparison = {} if directory is None else read_json(Path(directory) / "checkpoint_comparison.json", {})
        if not comparison:
            rows.append({"frequency": frequency, "rule": "NA", "note": status})
            continue
        for rule in ("best_by_inflow", "best_by_loss"):
            entry = comparison.get(rule) or {}
            row = {"frequency": frequency, "rule": rule, "epoch_no": entry.get("epoch_no"),
                   "reloaded_validation_inflow_mae": entry.get("reloaded_validation_inflow_mae")}
            for split in ("validation", "test"):
                mean = ((entry.get(split) or {}).get("mean")) or {}
                row.update({f"{split}_{key}": mean.get(key) for key in ("inflow_mae", "mae", "rmse", "wape")})
            rows.append(row)
    return rows


def concat_stage(audit: Path, stage: str, name: str) -> list[dict]:
    rows = []
    for frequency in FREQUENCIES:
        for row in common.read_csv(audit / stage / frequency / name):
            rows.append({"frequency": frequency, **{key: value for key, value in row.items() if key != "frequency"}})
    return rows


def _f(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def failure_rows(tables: dict[str, list[dict]]) -> list[dict]:
    """Per frequency and table, the quantities that explain where a structured decomposition stops being lossless."""
    out = []
    for frequency in FREQUENCIES:
        screen = [row for row in tables["frozen_replay_screening.csv"] if row["frequency"] == frequency and row.get("seed") == "mean"]
        for which in ("nid", "tow"):
            for base in sorted({row["base"] for row in screen if row.get("kind") == "residual_recovery" and row.get("table") == which}):
                curve = sorted((int(row["rank"]), _f(row["relative_delta_inflow_mae"])) for row in screen
                               if row.get("kind") == "residual_recovery" and row.get("table") == which and row.get("base") == base)
                reach = next((rank for rank, delta in curve if delta is not None and delta <= 0.01), None)
                out.append({"frequency": frequency, "table": which, "analysis": "residual_recovery", "key": base,
                            "value": reach, "detail": " ".join(f"r{rank}:{delta:.4f}" for rank, delta in curve if delta is not None),
                            "note": "value = smallest residual rank whose screening relative MAE increase is <= 1%; empty = not reached up to the largest scored rank"})
            directions = [row for row in screen if row.get("kind") == "pca_direction" and row.get("table") == which and row.get("variant") == "removed"]
            if directions:
                worst = max(directions, key=lambda row: _f(row["relative_delta_inflow_mae"]) or -1)
                out.append({"frequency": frequency, "table": which, "analysis": "pca_direction_removal", "key": f"pc{worst['pc']}",
                            "value": _f(worst["relative_delta_inflow_mae"]),
                            "detail": f"energy_share={_f(worst['energy_share'])}; removal cost by direction (energy share:relative MAE increase) "
                                      + " ".join(f"pc{row['pc']}({_f(row['energy_share']):.3f}):{_f(row['relative_delta_inflow_mae']):+.4f}"
                                                 for row in sorted(directions, key=lambda r: int(r["pc"]))
                                                 if _f(row.get("energy_share")) is not None and _f(row.get("relative_delta_inflow_mae")) is not None),
                            "note": "largest screening relative MAE increase from removing a single principal direction"})
                smallest = [row for row in directions if (_f(row["relative_delta_inflow_mae"]) or 0) > 0.01 and (_f(row["energy_share"]) or 1) < 0.02]
                out.append({"frequency": frequency, "table": which, "analysis": "low_variance_but_load_bearing",
                            "key": " ".join(f"pc{row['pc']}" for row in smallest) or "none", "value": len(smallest),
                            "detail": "directions with < 2% centered energy whose removal costs > 1%", "note": "screening, 192 windows of seed 42"})
        for row in tables["temporal_frequency_intervention.csv"]:
            if row["frequency"] == frequency and row.get("seed") == "mean" and str(row.get("family", "")).startswith("band"):
                out.append({"frequency": frequency, "table": "tow", "analysis": "frequency_band_intervention", "key": row["condition"],
                            "value": _f(row["relative_delta_inflow_mae"]), "detail": "", "note": "screening relative MAE change"})
        for row in tables["identity_nonadditivity.csv"]:
            if row["frequency"] == frequency and row.get("seed") == "mean":
                out.append({"frequency": frequency, "table": "joint", "analysis": "nid_tow_nonadditivity", "key": row["label"],
                            "value": _f(row["J"]), "detail": f"delta_nid={_f(row['delta_nid'])} delta_tow={_f(row['delta_tow'])} delta_joint={_f(row['delta_joint'])}",
                            "note": "J = joint delta - NID delta - TOW delta (full validation, inflow MAE)"})
        for row in tables["compression_thresholds.csv"]:
            if row["frequency"] == frequency and row.get("family") == "all" and row.get("tolerance_kind") == "relative" and row.get("tolerance") in ("0.01", "0.02", "0.05"):
                out.append({"frequency": frequency, "table": row.get("table"), "analysis": "smallest_within_tolerance", "key": f"rel<={row['tolerance']}",
                            "value": _f(row.get("effective_params")), "detail": row.get("cid") or "", "note": row.get("note", "")})
    return out


def write_all(audit: Path, ops: Path) -> tuple[dict[str, list[dict]], dict]:
    joint = joint_runs()
    tables: dict[str, list[dict]] = {}
    tables["identity_lookup_reconciliation.csv"] = lookup_rows(joint)
    tables["identity_training_evolution.csv"] = evolution_rows(joint)
    for output, source in MONITOR_CSVS:
        tables[output] = concat_monitor(joint, source)
    tables["model_parameter_breakdown.csv"] = parameter_rows(joint)
    tables["training_summary.csv"] = training_rows(joint)
    tables["checkpoint_comparison.csv"] = checkpoint_rows(joint)
    tables["config_comparison.csv"] = config_rows(joint)
    performance, delta = performance_rows(joint)
    tables["cross_model_performance.csv"], tables["cross_model_performance_delta.csv"] = performance, delta
    for stage, names in STAGE_CSVS.items():
        for name in names:
            tables[name] = concat_stage(audit, stage, name)
    tables["decomposition_failure_analysis.csv"] = failure_rows(tables)
    for name, rows in tables.items():
        common.write_csv(REPORT_DIR / name, rows)
    return tables, joint
