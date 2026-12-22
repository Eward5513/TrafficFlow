"""Audit finished adaptive-capacity runs without touching live training.

Completed groups are scored from saved metrics, monitors, checkpoints, and
test predictions. Unfinished groups stay pending. Frozen interventions are
not launched by this script.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "analysis" / "mstt_adaptive_embedding_deep_audit"))

from data_root import data_root  # noqa: E402
from MSTT.adaptive_capacity import GROUPS, REFERENCE_EXPERIMENT, REFERENCE_RUNS  # noqa: E402
from MSTT.model.adaptive_spectrum import summarize_adaptive_table  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_adaptive_capacity_heterogeneity_audit")
RESULTS = data_root() / "xuancheng26" / "training_results_3s" / "datasets"
OPS = data_root() / "xuancheng26" / "training_results_3s" / "operations" / "mstt_adaptive_capacity_heterogeneity"
STATS = data_root() / "xuancheng26/training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
FREQUENCIES = ("30min", "1h", "2h", "day")
METRIC_KEYS = (
    "inflow_mae", "inflow_rmse", "inflow_wape",
    "outflow_mae", "outflow_rmse", "outflow_wape",
    "accumulation_start_mae", "accumulation_end_mae",
    "mae", "rmse", "wape", "conservation_mae", "inflow_negative_prediction_fraction",
)
FOCUS = ("A", "B", "C", "D", "E", "F", "reference64")
DISPLAY = ("A", "B", "C", "D", "reference64", "E", "F")
CAPACITY = (("A", 0), ("B", 8), ("C", 16), ("D", 32), ("reference64", 64), ("E", 128))
LABELS = {
    "A": "A 0 维",
    "B": "B 8 维",
    "C": "C 16 维",
    "D": "D 32 维",
    "reference64": "64 维参考",
    "E": "E 128 维",
    "F": "F 统计表征",
}
SHORT = {"A": "A", "B": "B", "C": "C", "D": "D", "reference64": "64", "E": "E", "F": "F"}
COLORS = {
    "A": "#e45756",
    "B": "#72b7b2",
    "C": "#ff9da6",
    "D": "#f58518",
    "E": "#b279a2",
    "F": "#54a24b",
    "reference64": "#4c78a8",
}
WORKERS = min(24, os.cpu_count() or 8)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "" if not np.isfinite(number) else format(number, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def _read_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_directory(group: str, frequency: str, run_id: str) -> Path:
    dataset = f"variable_{frequency}_p5_p15"
    experiment = REFERENCE_EXPERIMENT if group == "reference64" else GROUPS[group]["experiment_id"]
    from data_root import resolve_training
    return resolve_training(
        RESULTS / dataset / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
        / experiment / "seed_42" / run_id
    )


def jobs() -> list[dict]:
    state = json.loads((OPS / "state.json").read_text(encoding="utf-8"))
    rows = []
    for job in state["jobs"]:
        if job.get("status") != "completed":
            continue
        rows.append(
            {
                "group": job["group"],
                "frequency": job["frequency"],
                "dataset_id": job["dataset_id"],
                "experiment_id": job["experiment_id"],
                "run_id": job["run_id"],
                "scheduler_status": job["status"],
                "directory": run_directory(job["group"], job["frequency"], job["run_id"]).as_posix(),
            }
        )
    for frequency, run_id in REFERENCE_RUNS.items():
        rows.append(
            {
                "group": "reference64",
                "frequency": frequency,
                "dataset_id": f"variable_{frequency}_p5_p15",
                "experiment_id": REFERENCE_EXPERIMENT,
                "run_id": run_id,
                "scheduler_status": "historical",
                "directory": run_directory("reference64", frequency, run_id).as_posix(),
            }
        )
    return rows


def _identity(job: dict, meta: dict, resolved: dict) -> dict:
    spec = None if job["group"] == "reference64" else GROUPS[job["group"]]
    return {
        "group": job["group"],
        "experiment_id": job["experiment_id"],
        "dataset_id": job["dataset_id"],
        "frequency": job["frequency"],
        "run_id": job["run_id"],
        "model_seed": int(meta.get("model_seed", resolved.get("model_seed", 42))),
        "train_sampling_seed": int(meta.get("train_sampling_seed", resolved.get("train_sampling_seed", 42))),
        "adaptive_dim": 64 if job["group"] == "reference64" else (0 if spec["adaptive_dim"] is None else int(spec["adaptive_dim"])),
        "d_model": 128 if job["group"] == "reference64" else int(spec["d_model"]),
        "statistics_enabled": job["group"] == "F",
        "checkpoint_type": "best_by_inflow",
        "source": job["directory"],
    }


def _metric_rows(base: dict, report: dict | None, checkpoint: str) -> tuple[dict, list[dict]]:
    summary = dict(base)
    summary["checkpoint_type"] = checkpoint
    summary["status"] = "missing" if report is None else "complete"
    mean = {} if report is None else report.get("mean", {})
    std = {} if report is None else report.get("std", {})
    for key in METRIC_KEYS:
        summary[f"{key}_mean"] = mean.get(key, "")
        summary[f"{key}_std"] = std.get(key, "")
    summary["sample_count"] = mean.get("sample_count", "")
    summary["std_ddof"] = "" if report is None else report.get("std_ddof", "")
    summary["std_note"] = "sample standard deviation across five test sampling seeds, not independent training runs"
    per_seed = []
    if report is not None:
        for seed, metrics in report.get("per_seed", {}).items():
            row = dict(base)
            row["checkpoint_type"] = checkpoint
            row["sampling_seed"] = int(seed)
            row["status"] = "complete"
            for key in METRIC_KEYS:
                row[key] = metrics.get(key, "")
            row["sample_count"] = metrics.get("sample_count", "")
            per_seed.append(row)
    return summary, per_seed


def _curve(history: list[dict]) -> dict:
    val = [float(row["val_inflow_mae"]) for row in history if "val_inflow_mae" in row]
    train = [float(row.get("train_total_loss", row.get("train_loss"))) for row in history]
    best = int(np.argmin(val)) if val else -1
    late = val[-10:] if len(val) >= 10 else val
    rebound = float(np.mean(late) - val[best]) if val else None
    return {
        "epochs": len(history),
        "best_val_epoch_no": best + 1 if best >= 0 else "",
        "best_val_inflow_mae": val[best] if val else "",
        "final_val_inflow_mae": val[-1] if val else "",
        "final_train_objective": train[-1] if train else "",
        "late_minus_best_val_inflow": rebound,
        "val_rebounded": bool(rebound is not None and rebound > 0.02),
        "curve_val_inflow": val,
        "curve_train_objective": train,
    }


def _stream_health(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _stream_steps(path: Path) -> dict:
    if not path.is_file():
        return {"status": "missing"}
    total = early = late = 0
    clip = early_clip = late_clip = nonfinite = 0
    norms = []
    early_norms = []
    late_norms = []
    maximum = 0.0
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "train_step":
            continue
        total += 1
        epoch = int(row.get("epoch_no") or 0)
        triggered = bool(row.get("clip_triggered"))
        clip += int(triggered)
        value = row.get("grad_norm_pre")
        finite = value is not None and np.isfinite(float(value))
        nonfinite += int(bool(row.get("nonfinite")))
        if finite:
            number = float(value)
            maximum = max(maximum, number)
            if len(norms) < 200000:
                norms.append(number)
            if epoch <= 20:
                early += 1
                early_clip += int(triggered)
                early_norms.append(number)
            elif epoch >= 81:
                late += 1
                late_clip += int(triggered)
                late_norms.append(number)
    def pct(values, q):
        return float(np.quantile(values, q)) if values else ""
    return {
        "status": "complete",
        "train_steps": total,
        "clip_triggered_fraction": clip / total if total else "",
        "early_clip_fraction": early_clip / early if early else "",
        "late_clip_fraction": late_clip / late if late else "",
        "grad_norm_p50": pct(norms, 0.5),
        "grad_norm_p95": pct(norms, 0.95),
        "grad_norm_max": maximum if total else "",
        "nonfinite_steps": nonfinite,
    }


def _stream_modules(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    buckets: dict[tuple[str, str], list[float]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            module = row["module"]
            epoch = int(float(row["epoch_no"]))
            phase = "early" if epoch <= 20 else "late" if epoch >= 81 else "middle"
            numel = max(int(float(row["param_numel"])), 1)
            grad = float(row["grad_norm_used"]) / np.sqrt(numel) if row["grad_norm_used"] else 0.0
            update = float(row["update_norm"]) / np.sqrt(numel) if row["update_norm"] else 0.0
            weight = float(row["weight_norm_before"]) / np.sqrt(numel) if row["weight_norm_before"] else 0.0
            relative = float(row["relative_update"]) if row["relative_update"] else 0.0
            key = (module, phase)
            slot = buckets.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0])
            slot[0] += 1
            slot[1] += grad
            slot[2] += update
            slot[3] += weight
            slot[4] += relative
    rows = []
    for (module, phase), (count, grad, update, weight, relative) in sorted(buckets.items()):
        rows.append(
            {
                "module": module,
                "phase": phase,
                "samples": int(count),
                "grad_rms": grad / count,
                "update_rms": update / count,
                "weight_rms": weight / count,
                "relative_update": relative / count,
            }
        )
    return rows


def _mechanisms(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    if not path.is_file():
        return [], [], []
    records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    conflicts = []
    scales = []
    attention = []
    for record in records:
        label = record.get("phase")
        epoch = record.get("epoch_no")
        gradient = record.get("task_gradient") or {}
        if gradient.get("applicable"):
            for pair in gradient.get("cosines") or []:
                conflicts.append(
                    {
                        "phase": label,
                        "epoch_no": epoch,
                        "parameter": gradient.get("parameter"),
                        "left": pair["states"][0],
                        "right": pair["states"][1],
                        "cosine": pair.get("cosine"),
                    }
                )
            stats = gradient.get("statistics_mlp") or {}
            for module, block in stats.items():
                if not isinstance(block, dict):
                    continue
                for pair in block.get("cosines") or []:
                    conflicts.append(
                        {
                            "phase": label,
                            "epoch_no": epoch,
                            "parameter": module,
                            "left": pair["states"][0],
                            "right": pair["states"][1],
                            "cosine": pair.get("cosine"),
                        }
                    )
                for state, value in (block.get("grad_rms") or {}).items():
                    conflicts.append(
                        {
                            "phase": label,
                            "epoch_no": epoch,
                            "parameter": module,
                            "left": state,
                            "right": "grad_rms",
                            "cosine": value,
                        }
                    )
        for probe in record.get("probes") or []:
            parts = ((probe.get("embedding_parts") or {}).get("parts") or {})
            for name, summary in parts.items():
                scales.append(
                    {
                        "phase": label,
                        "epoch_no": epoch,
                        "probe_id": probe.get("probe_id"),
                        "split": probe.get("split"),
                        "part": name,
                        "width": summary.get("width"),
                        "rms": summary.get("rms"),
                        "mean": summary.get("mean"),
                        "near_zero_fraction": summary.get("near_zero_fraction"),
                    }
                )
            for kind in ("temporal", "spatial"):
                block = probe.get(kind) or {}
                if block.get("applicable") is False:
                    continue
                attention.append(
                    {
                        "phase": label,
                        "epoch_no": epoch,
                        "probe_id": probe.get("probe_id"),
                        "kind": kind,
                        "entropy_mean": block.get("entropy_mean"),
                        "normalized_entropy_mean": block.get("normalized_entropy_mean"),
                        "head_dim": block.get("head_dim"),
                    }
                )
    return conflicts, scales, attention


def _spectrum_rows(base: dict, table: np.ndarray, phase: str) -> tuple[dict, list[dict]]:
    summary = summarize_adaptive_table(table)
    row = dict(base)
    row.update(
        {
            "phase": phase,
            "status": "complete",
            "parameter_count": summary["parameter_count"],
            "parameter_rms": summary["parameter_rms"],
            "G_share": summary["energy_share"]["G"],
            "A_share": summary["energy_share"]["A"],
            "B_share": summary["energy_share"]["B"],
            "C_share": summary["energy_share"]["C"],
            "static_share": summary["static_share"],
            "residual_share": summary["residual_share"],
            "energy_gap_anova": summary["energy_gap_anova"],
            "full_effective_rank": summary["spectra"]["full_feature"]["effective_rank"],
            "full_effective_rank_ratio": summary["spectra"]["full_feature"]["effective_rank_over_dimension"],
            "full_stable_rank": summary["spectra"]["full_feature"]["stable_rank"],
            "A_effective_rank": summary["spectra"]["road_component_A"]["effective_rank"],
            "A_effective_rank_ratio": summary["spectra"]["road_component_A"]["effective_rank_over_dimension"],
            "C_effective_rank": summary["spectra"]["interaction_C"]["effective_rank"],
            "C_effective_rank_ratio": summary["spectra"]["interaction_C"]["effective_rank_over_dimension"],
            "time_effective_rank": summary["spectra"]["time_axis"]["effective_rank"],
            "time_effective_rank_ratio": summary["spectra"]["time_axis"]["effective_rank_over_dimension"],
        }
    )
    singular = []
    for name, block in summary["spectra"].items():
        for index, value in enumerate(block["singular_values"], start=1):
            singular.append({**base, "phase": phase, "matrix": name, "component": index, "singular_value": value})
        for level, rank in block["thresholds"].items():
            singular.append({**base, "phase": phase, "matrix": name, "component": f"threshold_{level}", "singular_value": rank})
    return row, singular


def _mlp(values: np.ndarray, state: dict, prefix: str) -> np.ndarray:
    import torch

    weight_0 = state[f"{prefix}.0.weight"].float()
    bias_0 = state[f"{prefix}.0.bias"].float()
    weight_2 = state[f"{prefix}.2.weight"].float()
    bias_2 = state[f"{prefix}.2.bias"].float()
    hidden = torch.nn.functional.silu(torch.as_tensor(values).float() @ weight_0.T + bias_0)
    output = hidden @ weight_2.T + bias_2
    return output.detach().cpu().numpy()


def _probe_rows(base: dict, state: dict) -> list[dict]:
    import probes
    from decomposition import two_factor

    with np.load(STATS) as payload:
        daily = np.asarray(payload["daily_raw"], dtype=np.float64)
        hourly = np.asarray(payload["hourly_raw"], dtype=np.float64)
    targets = {
        "daily_inflow_mean": daily[:, 0],
        "daily_inflow_std": daily[:, 1],
    }
    node = state["embedding.node_embedding.weight"].detach().float().cpu().numpy()
    features = {"NID": node}
    notes = {"NID": "learned road embedding"}
    if "adaptive.adaptive_embedding" in state:
        table = state["adaptive.adaptive_embedding"].detach().float().cpu().numpy()
        parts = two_factor(table)
        features["adaptive_time_mean"] = table.mean(axis=0)
        features["A"] = parts["A"]
        features["C_per_road"] = parts["C"].transpose(1, 0, 2).reshape(table.shape[1], -1)
        notes["adaptive_time_mean"] = "mean of the adaptive table over the 12 window positions"
        notes["A"] = "ANOVA road main effect"
        notes["C_per_road"] = "road-by-position interaction flattened over time"
        shuffled = features["adaptive_time_mean"][np.random.default_rng(0).permutation(table.shape[1])]
        features["adaptive_time_mean_shuffled_roads"] = shuffled
        notes["adaptive_time_mean_shuffled_roads"] = "road-shuffled control, seed 0"
    if "inflow_statistics.daily_stats" in state:
        daily_embed = _mlp(state["inflow_statistics.daily_stats"].detach().cpu().numpy(), state, "inflow_statistics.daily_mlp")
        hourly_embed = _mlp(state["inflow_statistics.hourly_stats"].detach().cpu().numpy(), state, "inflow_statistics.hourly_mlp")
        features["daily_statistics_embedding"] = daily_embed
        features["hourly_statistics_embedding_flat"] = hourly_embed.reshape(hourly_embed.shape[0], -1)
        notes["daily_statistics_embedding"] = "not an independent discovery: this embedding is an MLP of the daily mean and std"
        notes["hourly_statistics_embedding_flat"] = "not an independent discovery: this embedding is an MLP of the hourly mean and std"
    rows = []
    for name, matrix in features.items():
        for target_name, target in targets.items():
            scores = probes.cross_validate_regression(matrix, target, kind="ridge", seed=0)
            rows.append({**base, "representation": name, "target": target_name, "scope": "road", "note": notes[name], **scores})
        hour_scores = []
        for hour in range(24):
            scores = probes.cross_validate_regression(matrix, hourly[:, hour, 0], kind="ridge", seed=0)
            hour_scores.append(scores["r2"])
            rows.append({**base, "representation": name, "target": "hourly_inflow_mean", "scope": f"hour_{hour:02d}", "note": notes[name], **scores})
        rows.append(
            {
                **base,
                "representation": name,
                "target": "hourly_inflow_mean",
                "scope": "mean_over_24_hours",
                "note": notes[name],
                "r2": float(np.nanmean(hour_scores)),
                "mae": "",
                "rmse": "",
                "spearman": "",
            }
        )
    return rows


def audit_one(job: dict) -> dict:
    directory = Path(job["directory"])
    meta = _read_json(directory / "run_metadata.json") or {}
    resolved = _read_json(directory / "resolved_config.json") or {}
    base = _identity(job, meta, resolved)
    history = _read_json(directory / "training_history.json") or []
    inflow_report = _read_json(directory / "test_sampling_metrics.json")
    loss_report = _read_json(directory / "by_loss" / "test_sampling_metrics.json")
    comparison = _read_json(directory / "checkpoint_comparison.json")
    summary, per_seed = _metric_rows(base, inflow_report, "best_by_inflow")
    loss_summary, loss_seeds = _metric_rows(base, loss_report, "best_by_loss")
    if job["group"] == "reference64" and loss_report is None:
        loss_summary["status"] = "not_available"
    curve = _curve(history)
    health = _stream_health(directory / "monitoring" / "health.jsonl")
    steps = _stream_steps(directory / "monitoring" / "steps.jsonl")
    modules = _stream_modules(directory / "monitoring" / "update_modules.csv")
    conflicts, scales, attention = _mechanisms(directory / "monitoring" / "mechanisms.jsonl")
    for row in (summary, loss_summary, *per_seed, *loss_seeds):
        row["best_epoch_no"] = int(meta.get("best_epoch", -1)) + 1 if meta.get("best_epoch") is not None else ""
        row["parameter_count"] = meta.get("trainable_parameter_count", "")
    checkpoint_rows = []
    if comparison and comparison.get("status") == "complete":
        for rule, block in (("best_by_inflow", comparison["best_by_inflow"]), ("best_by_loss", comparison["best_by_loss"])):
            checkpoint_rows.append(
                {
                    **base,
                    "checkpoint_type": rule,
                    "epoch_no": block.get("epoch_no"),
                    "validation_inflow_mae": block.get("validation_inflow_mae"),
                    "validation_objective_loss": block.get("validation_objective_loss"),
                    "test_inflow_mae": (block.get("test") or {}).get("mean", {}).get("inflow_mae", ""),
                    "test_mae": (block.get("test") or {}).get("mean", {}).get("mae", ""),
                    "same_epoch": comparison.get("same_epoch"),
                }
            )
    elif job["group"] == "reference64":
        checkpoint_rows.append({**base, "checkpoint_type": "best_by_loss", "status": "not_available", "epoch_no": ""})
    initial = _read_json(directory / "adaptive_initial_spectrum.json")
    spectrum_rows = []
    singular_rows = []
    probe_rows = []
    import torch

    checkpoint = directory / "best_checkpoint.pt"
    if checkpoint.is_file():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["model_state_dict"]
        if "adaptive.adaptive_embedding" in state:
            table = state["adaptive.adaptive_embedding"].detach().float().cpu().numpy()
            spectrum, singular = _spectrum_rows(base, table, "best_by_inflow")
            spectrum_rows.append(spectrum)
            singular_rows.extend(singular)
        else:
            spectrum_rows.append({**base, "phase": "best_by_inflow", "status": "not_applicable"})
        probe_rows = _probe_rows(base, state)
        del payload
    efficiency = {
        **base,
        "epochs": meta.get("epochs_executed", len(history)),
        "best_epoch_no": int(meta.get("best_epoch", -1)) + 1 if meta.get("best_epoch") is not None else "",
        "average_epoch_seconds": meta.get("average_epoch_time_sec", ""),
        "train_wall_seconds": meta.get("train_wall_time_sec", ""),
        "total_wall_seconds": meta.get("total_experiment_wall_time_sec", ""),
        "peak_gpu_memory_allocated_mb": meta.get("peak_gpu_memory_allocated_mb", ""),
        "gpu_name": meta.get("gpu_name", ""),
        "parameter_count": meta.get("trainable_parameter_count", ""),
        "gpu_note": "wall time includes monitoring and the host load; it is not attributed to width alone",
    }
    finite = True
    if inflow_report is not None:
        finite = all(np.isfinite(float(value)) for value in inflow_report["mean"].values() if isinstance(value, (int, float)))
    qc = {
        **base,
        "completed": meta.get("status") == "completed" and int(meta.get("epochs_executed") or 0) == 100,
        "epochs": meta.get("epochs_executed"),
        "two_checkpoints": (directory / "best_checkpoint.pt").is_file() and (directory / "best_by_loss_checkpoint.pt").is_file(),
        "comparison_complete": bool(comparison and comparison.get("status") == "complete"),
        "test_seeds": list((inflow_report or {}).get("sampling_seeds") or []),
        "metrics_finite": finite,
        "smoke": bool(resolved.get("smoke")),
        "statistics_sha256": resolved.get("inflow_statistics_sha256", ""),
        "monitoring": (directory / "monitoring" / "steps.jsonl").is_file(),
    }
    return {
        "summary": [summary, loss_summary],
        "per_seed": per_seed + loss_seeds,
        "checkpoints": checkpoint_rows,
        "curve": {**base, **{key: value for key, value in curve.items() if not key.startswith("curve_")}},
        "curve_series": {"val_inflow": curve["curve_val_inflow"], "train_objective": curve["curve_train_objective"], **base},
        "efficiency": efficiency,
        "clip": {**base, **steps, "health_epochs": len(health), "health_clip_mean": float(np.mean([row["grad_norm_over_clip_fraction"] for row in health])) if health else ""},
        "health": [{**base, "epoch_no": row.get("epoch_no"), "clip_fraction": row.get("grad_norm_over_clip_fraction"), "grad_norm_p50": row.get("grad_norm_p50"), "grad_norm_mean": row.get("grad_norm_mean")} for row in health],
        "modules": [{**base, **row} for row in modules],
        "conflicts": [{**base, **row} for row in conflicts],
        "scales": [{**base, **row} for row in scales],
        "attention": [{**base, **row} for row in attention],
        "spectrum": spectrum_rows,
        "singular": singular_rows,
        "initial": initial,
        "probes": probe_rows,
        "qc": qc,
    }


def _deciles(daily_mean: np.ndarray) -> np.ndarray:
    order = np.argsort(daily_mean, kind="mergesort")
    labels = np.empty(daily_mean.shape[0], dtype=np.int64)
    count = daily_mean.shape[0]
    for decile in range(10):
        start = decile * count // 10
        stop = (decile + 1) * count // 10
        labels[order[start:stop]] = decile + 1
    return labels


def error_one(job: dict) -> dict:
    directory = Path(job["directory"])
    with np.load(STATS) as payload:
        daily = np.asarray(payload["daily_raw"], dtype=np.float64)
        hourly = np.asarray(payload["hourly_raw"], dtype=np.float64)
    decile = _deciles(daily[:, 0])
    base = {
        "group": job["group"],
        "experiment_id": job["experiment_id"],
        "dataset_id": job["dataset_id"],
        "frequency": job["frequency"],
        "run_id": job["run_id"],
        "checkpoint_type": "best_by_inflow",
        "channel": "inflow",
    }
    decile_seed = []
    hour_seed = []
    deviation_seed = []
    for seed in range(42, 47):
        path = directory / "predictions" / f"seed_{seed}" / "test.npz"
        with np.load(path) as prediction:
            pred = np.asarray(prediction["pred_raw"][:, 0, :, 0], dtype=np.float64)
            truth = np.asarray(prediction["y_raw"][:, 0, :, 0], dtype=np.float64)
            hour = np.asarray(prediction["target_slot"] // 12, dtype=np.int64)
        error = pred - truth
        absolute = np.abs(error)
        for label in range(1, 11):
            chosen = decile == label
            decile_seed.append(_slice_metrics(base, seed, "decile", label, absolute[:, chosen], error[:, chosen], truth[:, chosen], absolute, truth))
        for label in range(24):
            chosen = hour == label
            hour_seed.append(_slice_metrics(base, seed, "hour", label, absolute[chosen], error[chosen], truth[chosen], absolute, truth))
        mean = hourly[:, hour, 0].T
        std = hourly[:, hour, 1].T
        groups = {
            "below_history": truth < mean - std,
            "typical": np.abs(truth - mean) <= std,
            "above_history": truth > mean + std,
        }
        for name, chosen in groups.items():
            deviation_seed.append(_slice_metrics(base, seed, "historical_deviation", name, absolute[chosen], error[chosen], truth[chosen], absolute, truth))
    return {
        "decile": _average_slices(decile_seed),
        "hour": _average_slices(hour_seed),
        "deviation": _average_slices(deviation_seed),
    }


def _slice_metrics(base, seed, kind, label, absolute, signed, truth, all_absolute, all_truth) -> dict:
    denom = float(np.abs(truth).sum())
    total_error = float(all_absolute.sum())
    total_flow = float(np.abs(all_truth).sum())
    return {
        **base,
        "sampling_seed": seed,
        "slice_kind": kind,
        "slice": label,
        "count": int(truth.size),
        "mae": float(absolute.mean()) if truth.size else "",
        "rmse": float(np.sqrt(np.square(signed).mean())) if truth.size else "",
        "wape": float(absolute.sum() / denom) if denom else "",
        "signed_error": float(signed.mean()) if truth.size else "",
        "underestimate_ratio": float((signed < 0).mean()) if truth.size else "",
        "overestimate_ratio": float((signed > 0).mean()) if truth.size else "",
        "error_contribution": float(absolute.sum() / total_error) if total_error else "",
        "flow_contribution": float(np.abs(truth).sum() / total_flow) if total_flow else "",
    }


def _average_slices(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["slice_kind"], row["slice"]), []).append(row)
    averaged = []
    keys = ("mae", "rmse", "wape", "signed_error", "underestimate_ratio", "overestimate_ratio", "error_contribution", "flow_contribution")
    for pair, members in grouped.items():
        base = {key: value for key, value in members[0].items() if key not in {"sampling_seed", *keys}}
        base["n_seeds"] = len(members)
        base["aggregation"] = "unweighted mean of per-seed slice metrics"
        for key in keys:
            values = np.asarray([float(item[key]) for item in members if item[key] != ""], dtype=np.float64)
            base[f"{key}_mean"] = float(values.mean()) if values.size else ""
            base[f"{key}_std"] = float(values.std(ddof=1)) if values.size > 1 else ""
        averaged.append(base)
    return averaged


def _pair_rows(summaries: list[dict]) -> list[dict]:
    index = {
        (row["group"], row["frequency"], row["checkpoint_type"]): row
        for row in summaries
        if row.get("status") == "complete"
    }
    rows = []

    def add(name: str, first: dict | None, second: dict | None, frequency: str) -> None:
        if not first or not second:
            return
        base_mae = float(second["inflow_mae_mean"])
        delta = float(first["inflow_mae_mean"]) - base_mae
        rows.append(
            {
                "comparison": name,
                "frequency": frequency,
                "checkpoint_type": "best_by_inflow",
                "left_inflow_mae": first["inflow_mae_mean"],
                "right_inflow_mae": second["inflow_mae_mean"],
                "delta_inflow_mae": delta,
                "relative_percent": 100.0 * delta / base_mae if base_mae else "",
                "left_parameters": first.get("parameter_count", ""),
                "right_parameters": second.get("parameter_count", ""),
                "note": "negative delta means the left model has lower inflow MAE",
            }
        )

    groups = sorted({row["group"] for row in summaries if row.get("group") not in {None, "reference64"}})
    for frequency in FREQUENCIES:
        reference = index.get(("reference64", frequency, "best_by_inflow"))
        for group in groups:
            add(f"{group}_minus_reference64", index.get((group, frequency, "best_by_inflow")), reference, frequency)
        add(
            "F_minus_D",
            index.get(("F", frequency, "best_by_inflow")),
            index.get(("D", frequency, "best_by_inflow")),
            frequency,
        )
    return rows


def _complete_groups(summaries: list[dict]) -> list[str]:
    present = []
    for group in DISPLAY:
        if any(row["group"] == group and row.get("status") == "complete" and row.get("checkpoint_type") == "best_by_inflow" for row in summaries):
            present.append(group)
    return present


def _figures(curves, summaries, spectra, modules, health, deciles, hours) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plotted = _complete_groups(summaries)

    def series(group, frequency):
        return next(
            (
                row for row in summaries
                if row["group"] == group and row["frequency"] == frequency and row["checkpoint_type"] == "best_by_inflow" and row["status"] == "complete"
            ),
            None,
        )

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for frequency in FREQUENCIES:
        xs, ys = [], []
        for group, dim in CAPACITY:
            row = series(group, frequency)
            if row is None:
                continue
            xs.append(dim)
            ys.append(float(row["inflow_mae_mean"]))
        ax.plot(xs, ys, "o-", label=frequency)
    ax.set_xlabel("Adaptive dimension")
    ax.set_ylabel("Test inflow MAE")
    ax.set_title("Adaptive width 0, 8, 16, 32, 64, 128")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "capacity_inflow_mae.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for group in plotted:
        xs, ys = [], []
        for frequency in FREQUENCIES:
            row = series(group, frequency)
            if row is None or row.get("parameter_count") in ("", None):
                continue
            xs.append(float(row["parameter_count"]))
            ys.append(float(row["inflow_mae_mean"]))
        ax.scatter(xs, ys, label=group, color=COLORS[group])
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Test inflow MAE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "parameter_inflow_mae.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, frequency in zip(axes, FREQUENCIES):
        keys = [group for group in plotted if series(group, frequency) is not None]
        vals = [float(series(key, frequency)["inflow_mae_mean"]) for key in keys]
        ax.bar([SHORT[key] for key in keys], vals, color=[COLORS[key] for key in keys])
        ax.set_title(frequency)
    axes[0].set_ylabel("Test inflow MAE")
    fig.tight_layout()
    fig.savefig(figure_dir / "heterogeneity_comparison.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, frequency in zip(axes.ravel(), FREQUENCIES):
        for group in plotted:
            match = next((row for row in curves if row["group"] == group and row["frequency"] == frequency and row.get("val_inflow")), None)
            if match is None:
                continue
            ax.plot(match["val_inflow"], label=group, color=COLORS[group], lw=1.1)
        ax.set_title(frequency)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation inflow MAE")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "training_curves.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, frequency in zip(axes.ravel(), FREQUENCIES):
        for group in plotted:
            if group == "reference64":
                continue
            rows = [row for row in health if row["group"] == group and row["frequency"] == frequency and row.get("clip_fraction") not in ("", None)]
            if not rows:
                continue
            rows.sort(key=lambda item: int(item["epoch_no"]))
            ax.plot([int(row["epoch_no"]) for row in rows], [float(row["clip_fraction"]) for row in rows], label=group, color=COLORS[group])
        ax.set_title(frequency)
        ax.set_ylabel("Clip fraction")
        ax.set_xlabel("Epoch")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "gradient_clip.png", dpi=140)
    plt.close(fig)

    wanted = [
        "adaptive", "blocks.0.ffn", "blocks.0.temporal", "blocks.0.spatial", "head",
        "inflow_statistics.daily_mlp", "inflow_statistics.hourly_mlp",
    ]
    monitored = [group for group in plotted if group != "reference64"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    width = 0.8 / max(len(monitored), 1)
    positions = np.arange(len(wanted))
    for index, group in enumerate(monitored):
        values = []
        for module in wanted:
            chosen = [float(row["grad_rms"]) for row in modules if row["group"] == group and row["module"] == module and row["phase"] == "late"]
            values.append(float(np.mean(chosen)) if chosen else np.nan)
        ax.bar(positions + (index - (len(monitored) - 1) / 2) * width, values, width=width, label=group, color=COLORS[group])
    ax.set_xticks(positions, wanted, rotation=30, ha="right")
    ax.set_ylabel("Late-epoch gradient RMS")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "module_grad_rms.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4))
    for group in plotted:
        ratios = [
            float(row["full_effective_rank_ratio"])
            for row in spectra
            if row["group"] == group and row.get("phase") == "best_by_inflow" and row.get("status") == "complete" and row.get("full_effective_rank_ratio") not in ("", None)
        ]
        if len(ratios) != len(FREQUENCIES):
            continue
        ax.plot(FREQUENCIES, ratios, "o-", label=group, color=COLORS[group])
    ax.set_ylabel("Effective rank / feature dimension")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "effective_rank.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    components = ("G_share", "A_share", "B_share", "C_share")
    ranked = [
        group for group in plotted
        if any(row["group"] == group and row.get("phase") == "best_by_inflow" and row.get("status") == "complete" and row.get("G_share") not in ("", None) for row in spectra)
    ]
    x = np.arange(len(components))
    width = 0.8 / max(len(ranked), 1)
    for index, group in enumerate(ranked):
        values = []
        for key in components:
            chosen = [float(row[key]) for row in spectra if row["group"] == group and row.get("phase") == "best_by_inflow" and row.get("status") == "complete"]
            values.append(float(np.mean(chosen)) if chosen else np.nan)
        ax.bar(x + (index - (len(ranked) - 1) / 2) * width, values, width=width, label=group, color=COLORS[group])
    ax.set_xticks(x, ["G", "A", "B", "C"])
    ax.set_ylabel("Mean energy share")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "energy_decomposition.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, frequency in zip(axes, FREQUENCIES):
        for group in plotted:
            rows = [row for row in deciles if row["group"] == group and row["frequency"] == frequency]
            rows.sort(key=lambda item: int(item["slice"]))
            if not rows:
                continue
            ax.plot([int(row["slice"]) for row in rows], [float(row["mae_mean"]) for row in rows], label=group, color=COLORS[group])
        ax.set_title(frequency)
        ax.set_xlabel("Train-flow decile")
    axes[0].set_ylabel("Inflow MAE")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "decile_error.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, frequency in zip(axes, FREQUENCIES):
        for group in plotted:
            rows = [row for row in hours if row["group"] == group and row["frequency"] == frequency]
            rows.sort(key=lambda item: int(item["slice"]))
            if not rows:
                continue
            ax.plot([int(row["slice"]) for row in rows], [float(row["mae_mean"]) for row in rows], label=group, color=COLORS[group], lw=1)
        ax.set_title(frequency)
        ax.set_xlabel("Hour")
    axes[0].set_ylabel("Inflow MAE")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "hour_error.png", dpi=140)
    plt.close(fig)


def _fmt(value) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def write_report(summaries, pairs, curves, spectra, probes, deciles, deviations, qc_rows, clips) -> None:
    def get(group, frequency):
        return next(row for row in summaries if row["group"] == group and row["frequency"] == frequency and row["checkpoint_type"] == "best_by_inflow" and row.get("status") == "complete")

    groups = _complete_groups(summaries)
    state = json.loads((OPS / "state.json").read_text(encoding="utf-8"))
    pending = [job for job in state["jobs"] if job.get("status") != "completed"]
    pending_text = "无" if not pending else "、".join(f"{job['group']} {job['frequency']}" for job in pending)
    compared = [group for group in groups if group != "reference64"]
    width_bits = [f"{group} {dim} 维" for group, dim in CAPACITY if group in groups]
    lines = [
        "# 自适应容量与 inflow 异质性审计",
        "",
        "本报告写入调度器状态为 completed、并且测试指标已经落盘的组，外加 11 月 17 日的 64 维参考。未完成任务保持 pending，不补造。",
        "",
        f"已写入的组：{', '.join(groups)}。调度器未完成任务：{pending_text}。",
        "",
        "主结果是五个测试采样种子的 inflow MAE 均值。标准差是这五个采样种子的样本标准差（ddof=1），不是五次独立训练的标准差。选模使用验证集 inflow MAE，测试集没有参与选模。",
        "",
        "A–E 同时改变 Adaptive 宽度和 d_model：A 是 0/64，B 是 8/72，C 是 16/80，D 是 32/96，参考是 64/128，E 是 128/192。F 与参考的 d_model 同为 128，比较的是 32 维自由 Adaptive 加 32 维 inflow 历史统计，对 64 维自由 Adaptive。",
        "",
        "## 测试 inflow MAE",
        "",
        "| 频率 | " + " | ".join(LABELS[group] for group in groups) + " |",
        "|" + "|".join(["---"] + ["---:" for _ in groups]) + "|",
    ]
    for frequency in FREQUENCIES:
        cells = [frequency] + [_fmt(get(group, frequency)["inflow_mae_mean"]) for group in groups]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "四频率等权平均：", ""])
    for group in groups:
        values = [float(get(group, frequency)["inflow_mae_mean"]) for frequency in FREQUENCIES]
        lines.append(f"- {group}: {_fmt(float(np.mean(values)))}")
    lines.extend(
        [
            "",
            "## 相对 64 维参考的 inflow MAE",
            "",
            "负值表示该组更低。",
            "",
            "| 频率 | " + " | ".join(compared) + " |",
            "|" + "|".join(["---"] + ["---:" for _ in compared]) + "|",
        ]
    )
    for frequency in FREQUENCIES:
        cells = [frequency]
        for group in compared:
            pair = next(row for row in pairs if row["comparison"] == f"{group}_minus_reference64" and row["frequency"] == frequency)
            cells.append(f"{_fmt(pair['delta_inflow_mae'])} ({_fmt(pair['relative_percent'])}%)")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## 监控与训练曲线", ""])
    lines.append("裁剪比例来自本轮 `monitoring/steps.jsonl`。64 维参考没有这套监控目录。正的 late-best 是最后 10 个 epoch 的验证 inflow MAE 均值减去最佳 epoch。")
    lines.append("")
    lines.append("| 组 | 频率 | 参数量 | best epoch | 后期验证抬升 | 全程裁剪比例 | 前 20 epoch | 后 20 epoch | 非有限步 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for group in groups:
        for frequency in FREQUENCIES:
            summary = get(group, frequency)
            curve = next(row for row in curves if row["group"] == group and row["frequency"] == frequency)
            clip = next((row for row in clips if row["group"] == group and row["frequency"] == frequency), {})
            lines.append(
                "| "
                + " | ".join(
                    [
                        group,
                        frequency,
                        str(summary.get("parameter_count", "")),
                        str(summary.get("best_epoch_no", "")),
                        _fmt(curve.get("late_minus_best_val_inflow")),
                        _fmt(clip.get("clip_triggered_fraction", "")),
                        _fmt(clip.get("early_clip_fraction", "")),
                        _fmt(clip.get("late_clip_fraction", "")),
                        str(clip.get("nonfinite_steps", "")),
                    ]
                )
                + " |"
            )
    lines.extend(["", "## 从这些完成组能读到的差别", ""])
    lines.append("容量点是 " + "、".join(width_bits) + "。A–E 的 d_model 随 Adaptive 宽度一起变，这不是只改 Adaptive 宽度的对照。")
    lines.append("")
    delta_bits = []
    always_lower = []
    for group in compared:
        deltas = [float(row["delta_inflow_mae"]) for row in pairs if row["comparison"] == f"{group}_minus_reference64"]
        if not deltas:
            continue
        delta_bits.append(f"{group} 是 {_fmt(min(deltas))} 到 {_fmt(max(deltas))}")
        if len(deltas) == len(FREQUENCIES) and all(item < 0 for item in deltas):
            always_lower.append(group)
    if delta_bits:
        lower_text = "、".join(always_lower) if always_lower else "没有组"
        lines.append("相对 64 维参考，" + "。".join(delta_bits) + f"。四个频率都更低的组：{lower_text}。")
        lines.append("")
    lines.append("Adaptive 能量份额和有效秩比来自各模型自己的最佳 inflow checkpoint。A 组没有 Adaptive 表，谱记为 not_applicable。比较用的是 effective rank / dimension，不是把绝对秩当成同一尺度。")
    lines.append("")
    if "F" in groups:
        lines.append("F 的统计嵌入能够解码训练日 inflow 的 mean/std。这是构造结果，不是独立发现，`statistical_probe_results.csv` 已注明。统计 MLP 出现在更新监控里，只说明训练中有尺度和更新。")
    lines.append("置零、道路打乱和错位小时的冻结干预没有跑。这次审计只读已保存的指标、监控、checkpoint 和测试预测，不新开评估，所以 `heterogeneity_intervention_results.csv` 仍是 pending，没有填入估计值。")
    lines.append("")
    high = [row for row in deciles if str(row["slice"]) == "10"]
    low = [row for row in deciles if str(row["slice"]) == "1"]
    lines.append("道路规模使用训练集全天 inflow 均值的十分位，1 为最低、10 为最高。分组不使用测试集。")
    if high:
        lines.append("最高流量组 inflow MAE：" + ", ".join(f"{row['group']} {row['frequency']}={_fmt(row['mae_mean'])}" for row in high))
    if low:
        lines.append("最低流量组 inflow MAE：" + ", ".join(f"{row['group']} {row['frequency']}={_fmt(row['mae_mean'])}" for row in low))
    lines.append("非典型状态按测试 inflow 相对训练集同一道路—小时均值加减一个训练集标准差划分。阈值来自训练统计。")
    for kind in ("below_history", "typical", "above_history"):
        chosen = [row for row in deviations if row["slice"] == kind]
        if chosen:
            lines.append(kind + "：" + ", ".join(f"{row['group']} {row['frequency']}={_fmt(row['mae_mean'])}" for row in chosen))
    lines.extend(["", "## 完整性", ""])
    order = {group: index for index, group in enumerate(DISPLAY)}
    for row in sorted(qc_rows, key=lambda item: (order.get(item["group"], 99), FREQUENCIES.index(item["frequency"]) if item["frequency"] in FREQUENCIES else 99)):
        lines.append(
            f"- {row['group']} {row['frequency']}: epochs={row['epochs']}, checkpoints={row['two_checkpoints']}, finite={row['metrics_finite']}, monitoring={row['monitoring']}"
        )
    lines.append("")
    lines.append("64 维参考保留了 best_checkpoint.pt，没有 best_by_loss_checkpoint.pt，也没有本轮监控目录。")
    lines.append("冻结干预文件 `heterogeneity_intervention_results.csv` 仍是 pending，没有填入估计值。")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_adaptive_capacity_heterogeneity_audit")


def main() -> None:
    selected = jobs()
    results = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(audit_one, job): job for job in selected}
        for future in as_completed(futures):
            job = futures[future]
            results.append(future.result())
            print(f"[audit] metrics {job['group']} {job['frequency']}", flush=True)
    errors = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(error_one, job): job for job in selected}
        for future in as_completed(futures):
            job = futures[future]
            errors.append(future.result())
            print(f"[audit] errors {job['group']} {job['frequency']}", flush=True)
    summaries, per_seed, checkpoints, curves, series, efficiency = [], [], [], [], [], []
    clips, health, modules, conflicts, scales, attention = [], [], [], [], [], []
    spectra, singular, probes, qc_rows, initials = [], [], [], [], []
    for result in results:
        summaries.extend(result["summary"])
        per_seed.extend(result["per_seed"])
        checkpoints.extend(result["checkpoints"])
        curves.append(result["curve"])
        series.append(result["curve_series"])
        efficiency.append(result["efficiency"])
        clips.append(result["clip"])
        health.extend(result["health"])
        modules.extend(result["modules"])
        conflicts.extend(result["conflicts"])
        scales.extend(result["scales"])
        attention.extend(result["attention"])
        spectra.extend(result["spectrum"])
        singular.extend(result["singular"])
        probes.extend(result["probes"])
        qc_rows.append(result["qc"])
        if result["initial"]:
            initials.append({**result["qc"], "initial_status": result["initial"].get("status"), "initial_effective_rank": ((result["initial"].get("spectra") or {}).get("full_feature") or {}).get("effective_rank", "")})
    decile_rows, hour_rows, deviation_rows = [], [], []
    for result in errors:
        decile_rows.extend(result["decile"])
        hour_rows.extend(result["hour"])
        deviation_rows.extend(result["deviation"])
    pairs = _pair_rows(summaries)
    state = json.loads((OPS / "state.json").read_text(encoding="utf-8"))
    pending = [job for job in state["jobs"] if job.get("status") != "completed"]
    for job in pending:
        summaries.append(
            {
                "group": job["group"],
                "experiment_id": job["experiment_id"],
                "dataset_id": job["dataset_id"],
                "frequency": job["frequency"],
                "run_id": job["run_id"],
                "status": job["status"],
                "checkpoint_type": "best_by_inflow",
                "adaptive_dim": GROUPS[job["group"]]["adaptive_dim"] or 0,
                "d_model": GROUPS[job["group"]]["d_model"],
                "statistics_enabled": job["group"] == "F",
            }
        )
    write_csv(OUT / "experiment_summary.csv", summaries)
    write_csv(OUT / "test_metrics_summary.csv", [row for row in summaries if row.get("status") in {"complete", "not_available", "missing"} or row["group"] in FOCUS])
    write_csv(OUT / "test_metrics_by_seed.csv", per_seed)
    write_csv(OUT / "checkpoint_comparison.csv", checkpoints)
    write_csv(OUT / "heterogeneity_comparison.csv", pairs)
    write_csv(OUT / "capacity_performance.csv", [row for row in summaries if row["group"] in {"A", "B", "C", "D", "E", "reference64"} and row.get("checkpoint_type") == "best_by_inflow" and row.get("status") == "complete"])
    write_csv(OUT / "training_curve_summary.csv", curves)
    write_csv(OUT / "training_efficiency.csv", efficiency)
    write_csv(OUT / "gradient_clipping_summary.csv", clips)
    write_csv(OUT / "module_update_summary.csv", modules)
    write_csv(OUT / "module_gradient_summary.csv", modules)
    write_csv(OUT / "gradient_conflict_summary.csv", [row for row in conflicts if row.get("phase") in {"best", "epoch"} and row.get("right") != "grad_rms"])
    write_csv(OUT / "embedding_scale_summary.csv", scales)
    write_csv(OUT / "attention_summary.csv", attention)
    write_csv(OUT / "adaptive_energy_decomposition.csv", spectra)
    write_csv(OUT / "adaptive_effective_rank.csv", spectra)
    write_csv(OUT / "adaptive_singular_value_spectrum.csv", singular)
    write_csv(OUT / "adaptive_initial_spectrum_summary.csv", initials)
    write_csv(OUT / "statistical_probe_results.csv", probes)
    write_csv(OUT / "error_by_road_flow_decile.csv", decile_rows)
    write_csv(OUT / "error_by_hour.csv", hour_rows)
    write_csv(OUT / "error_by_historical_deviation.csv", deviation_rows)
    write_csv(
        OUT / "heterogeneity_intervention_results.csv",
        [{
            "group": "F",
            "status": "pending",
            "reason": "audit reads saved metrics, monitors, checkpoints, and predictions; frozen interventions were not launched",
        }],
    )
    write_csv(OUT / "reference_baseline_summary.csv", [row for row in summaries if row["group"] == "reference64"])
    preflight = _read_json(OUT / "preflight_manifest.json") or {}
    write_csv(OUT / "parameter_summary.csv", list(preflight.get("groups") or []))
    _figures(series, summaries, spectra, modules, health, decile_rows, hour_rows)
    write_report(summaries, pairs, curves, spectra, probes, decile_rows, deviation_rows, qc_rows, clips)
    qc = {
        "audited_groups": sorted({row["group"] for row in qc_rows}),
        "completed_runs": len(qc_rows),
        "all_completed_epochs_100": all(row["completed"] for row in qc_rows if row["group"] != "reference64"),
        "metrics_finite": all(row["metrics_finite"] for row in qc_rows),
        "smoke_included": any(row["smoke"] for row in qc_rows),
        "interventions": "pending_not_launched",
        "pending_jobs": len(pending),
        "statistics_sha_consistent": len({row["statistics_sha256"] for row in qc_rows if row["group"] == "F"}) == 1,
    }
    (OUT / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({"runs": [{key: row[key] for key in ("group", "frequency", "run_id", "source")} for row in qc_rows], "pending": pending}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
