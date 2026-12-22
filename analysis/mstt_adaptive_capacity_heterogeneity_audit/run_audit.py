"""Incremental audit for the adaptive-capacity runs.

Missing runs stay pending. Numbers are copied from result files and are not
filled in from another experiment.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import data_root  # noqa: E402
from MSTT.adaptive_capacity import DATASETS, GROUPS, REFERENCE_EXPERIMENT, REFERENCE_RUNS  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_adaptive_capacity_heterogeneity_audit")
OPS = data_root() / "xuancheng26" / "training_results_3s" / "operations" / "mstt_adaptive_capacity_heterogeneity"
RESULTS = data_root() / "xuancheng26" / "training_results_3s" / "datasets"
METRIC_KEYS = (
    "inflow_mae",
    "inflow_rmse",
    "inflow_wape",
    "outflow_mae",
    "outflow_rmse",
    "outflow_wape",
    "accumulation_start_mae",
    "accumulation_end_mae",
    "mae",
    "conservation_mae",
    "inflow_negative_prediction_fraction",
)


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
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_dir_for(dataset_id: str, experiment_id: str, run_id: str) -> Path | None:
    matches = [
        path
        for path in (RESULTS / dataset_id).glob(
            f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{experiment_id}/seed_42/{run_id}"
        )
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def reference_dir(frequency: str) -> Path:
    dataset = f"variable_{frequency}_p5_p15"
    return (
        RESULTS
        / dataset
        / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
        / REFERENCE_EXPERIMENT
        / "seed_42"
        / REFERENCE_RUNS[frequency]
    )


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metric_row(base: dict, report: dict | None, *, checkpoint: str) -> dict:
    row = dict(base)
    row["checkpoint_type"] = checkpoint
    row["status"] = "pending" if report is None else "complete"
    mean = {} if report is None else report.get("mean", {})
    std = {} if report is None else report.get("std", {})
    for key in METRIC_KEYS:
        row[f"{key}_mean"] = mean.get(key, "")
        row[f"{key}_std"] = std.get(key, "")
    row["std_definition"] = "" if report is None else report.get("std_ddof", "")
    row["std_note"] = "sample standard deviation across five test sampling seeds, not across independent training runs"
    return row


def load_state_jobs() -> list[dict]:
    path = OPS / "state.json"
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")).get("jobs", []))


def reference_rows() -> list[dict]:
    rows = []
    for frequency, _dataset in DATASETS:
        directory = reference_dir(frequency)
        report = _read_json(directory / "test_sampling_metrics.json")
        base = {
            "group": "reference64",
            "experiment_id": REFERENCE_EXPERIMENT,
            "dataset_id": f"variable_{frequency}_p5_p15",
            "frequency": frequency,
            "run_id": REFERENCE_RUNS[frequency],
            "model_seed": 42,
            "train_sampling_seed": 42,
            "adaptive_dim": 64,
            "d_model": 128,
            "statistics_enabled": False,
            "source": directory.as_posix(),
        }
        rows.append(metric_row(base, report, checkpoint="best_by_inflow"))
        loss = dict(base)
        loss_report = None
        if (directory / "best_by_loss_checkpoint.pt").is_file() and (directory / "by_loss" / "test_sampling_metrics.json").is_file():
            loss_report = _read_json(directory / "by_loss" / "test_sampling_metrics.json")
        loss_row = metric_row(loss, loss_report, checkpoint="best_by_loss")
        if loss_report is None:
            loss_row["status"] = "not_available"
        rows.append(loss_row)
    return rows


def experiment_rows(jobs: list[dict]) -> list[dict]:
    rows = []
    for job in jobs:
        spec = GROUPS[job["group"]]
        directory = run_dir_for(job["dataset_id"], job["experiment_id"], job["run_id"])
        report = None if directory is None else _read_json(directory / "test_sampling_metrics.json")
        base = {
            "group": job["group"],
            "experiment_id": job["experiment_id"],
            "dataset_id": job["dataset_id"],
            "frequency": job["frequency"],
            "run_id": job["run_id"],
            "model_seed": 42,
            "train_sampling_seed": 42,
            "adaptive_dim": 0 if spec["adaptive_dim"] is None else spec["adaptive_dim"],
            "d_model": spec["d_model"],
            "statistics_enabled": bool(spec["daily_dim"]),
            "scheduler_status": job.get("status"),
            "source": "" if directory is None else directory.as_posix(),
        }
        row = metric_row(base, report, checkpoint="best_by_inflow")
        if job.get("status") != "completed":
            row["status"] = job.get("status") or "pending"
        comparison = None if directory is None else _read_json(directory / "checkpoint_comparison.json")
        row["best_epoch"] = ""
        row["loss_best_epoch"] = ""
        if comparison and comparison.get("status") == "complete":
            row["best_epoch"] = comparison["best_by_inflow"].get("epoch_no", "")
            row["loss_best_epoch"] = comparison["best_by_loss"].get("epoch_no", "")
        rows.append(row)
    return rows


def monitoring_rows(jobs: list[dict]) -> list[dict]:
    rows = []
    for job in jobs:
        directory = run_dir_for(job["dataset_id"], job["experiment_id"], job["run_id"])
        health = None if directory is None else directory / "monitoring" / "health.jsonl"
        triggered = total = nonfinite = 0
        if health is not None and health.is_file():
            fractions = []
            for line in health.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                value = record.get("grad_norm_over_clip_fraction")
                if value is not None:
                    fractions.append(float(value))
            clip_mean = float(np.mean(fractions)) if fractions else ""
        else:
            clip_mean = ""
        steps = None if directory is None else directory / "monitoring" / "steps.jsonl"
        if steps is not None and steps.is_file():
            for line in steps.open(encoding="utf-8"):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("kind") != "train_step":
                    continue
                total += 1
                triggered += int(bool(record.get("clip_triggered")))
                nonfinite += int(bool(record.get("nonfinite")))
        rows.append(
            {
                "group": job["group"],
                "dataset_id": job["dataset_id"],
                "run_id": job["run_id"],
                "status": job.get("status"),
                "clip_fraction_from_health_mean": clip_mean,
                "train_steps": total,
                "clip_triggered_steps": triggered,
                "clip_triggered_fraction": "" if total == 0 else triggered / total,
                "nonfinite_steps": nonfinite,
            }
        )
    return rows


def spectrum_rows(jobs: list[dict]) -> list[dict]:
    from MSTT.model.adaptive_spectrum import summarize_adaptive_table

    rows = []
    for job in jobs:
        spec = GROUPS[job["group"]]
        directory = run_dir_for(job["dataset_id"], job["experiment_id"], job["run_id"])
        if not spec["use_adaptive_embedding"]:
            rows.append({"group": job["group"], "dataset_id": job["dataset_id"], "run_id": job["run_id"], "status": "not_applicable"})
            continue
        checkpoint = None if directory is None else directory / "best_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file() or job.get("status") != "completed":
            rows.append({"group": job["group"], "dataset_id": job["dataset_id"], "run_id": job["run_id"], "status": "pending"})
            continue
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        table = payload["model_state_dict"]["adaptive.adaptive_embedding"].detach().float().cpu().numpy()
        summary = summarize_adaptive_table(table)
        rows.append(
            {
                "group": job["group"],
                "dataset_id": job["dataset_id"],
                "frequency": job["frequency"],
                "run_id": job["run_id"],
                "status": "complete",
                "adaptive_dim": spec["adaptive_dim"],
                "parameter_rms": summary["parameter_rms"],
                **{f"{name}_share": summary["energy_share"][name] for name in ("G", "A", "B", "C")},
                "static_share": summary["static_share"],
                "residual_share": summary["residual_share"],
                "full_effective_rank": summary["spectra"]["full_feature"]["effective_rank"],
                "full_effective_rank_ratio": summary["spectra"]["full_feature"]["effective_rank_over_dimension"],
                "A_effective_rank": summary["spectra"]["road_component_A"]["effective_rank"],
                "A_effective_rank_ratio": summary["spectra"]["road_component_A"]["effective_rank_over_dimension"],
                "C_effective_rank": summary["spectra"]["interaction_C"]["effective_rank"],
                "C_effective_rank_ratio": summary["spectra"]["interaction_C"]["effective_rank_over_dimension"],
                "time_effective_rank": summary["spectra"]["time_axis"]["effective_rank"],
                "time_effective_rank_ratio": summary["spectra"]["time_axis"]["effective_rank_over_dimension"],
            }
        )
        del payload
    return rows


def write_report(jobs: list[dict], experiments: list[dict], references: list[dict], destination: Path) -> None:
    finished = [job for job in jobs if job.get("status") == "completed"]
    lines = [
        "# MSTT Adaptive 容量与 inflow 异质性实验",
        "",
        f"正式任务 {len(finished)}/{len(jobs) or 24} 已完成。未完成任务的测试指标保持 pending，不补造。",
        "",
        "五个测试采样种子的标准差是采样实现之间的样本标准差（ddof=1），不是五次独立训练的标准差。",
        "",
        "A–E 同时改变 Adaptive 宽度和 Backbone 宽度。F 与 64 维参考模型的 d_model 同为 128，是显式统计表征和自由 Adaptive 的主要比较。",
        "",
        "## 已知结构事实",
        "",
        "统计表只使用 20 个训练日的 inflow，全天样本数 5760，每个道路—小时样本数 240。四种频率共用同一节点顺序和同一张表。",
        "",
        "64 维参考实验不重新训练。它没有 loss-selected checkpoint，对应比较记为 not_available。",
        "",
        "## 参考 inflow MAE",
        "",
    ]
    for row in references:
        if row["checkpoint_type"] != "best_by_inflow":
            continue
        lines.append(f"- {row['frequency']}: {row['inflow_mae_mean']} (std {row['inflow_mae_std']})")
    lines.extend(["", "## 新实验", ""])
    if not experiments:
        lines.append("调度状态尚未生成。")
    for row in experiments:
        value = row["inflow_mae_mean"] if row["status"] == "complete" else row["status"]
        lines.append(f"- {row['group']} {row['frequency']}: {value}")
    lines.extend(
        [
            "",
            "## 还不能从训练结果回答的问题",
            "",
            "这一页只转写调度器看到的测试 inflow MAE。已完成组的监控、误差切片和谱在目录根部的 REPORT.md。未完成组保持 pending，不补造。",
            "",
        ]
    )
    (destination / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    jobs = load_state_jobs()
    references = reference_rows()
    experiments = experiment_rows(jobs)
    # Live refreshes stay beside the finished-group audit so a completing
    # B or C run does not replace REPORT.md or the published tables.
    dest = OUT / "incremental"
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "reference_baseline_summary.csv", references)
    write_csv(dest / "test_metrics_summary.csv", experiments)
    write_csv(dest / "experiment_summary.csv", experiments)
    preflight = _read_json(OUT / "preflight_manifest.json") or {}
    write_csv(dest / "parameter_summary.csv", list(preflight.get("groups", [])))
    if args.finalize or args.incremental:
        write_csv(dest / "gradient_clipping_summary.csv", monitoring_rows(jobs))
    if args.finalize:
        write_csv(dest / "adaptive_energy_decomposition.csv", spectrum_rows(jobs))
    write_report(jobs, experiments, references, dest)
    qc = {
        "jobs": len(jobs),
        "completed": sum(1 for job in jobs if job.get("status") == "completed"),
        "pending_or_running": sum(1 for job in jobs if job.get("status") in {"pending", "running", "retry_pending"}),
        "failed": sum(1 for job in jobs if job.get("status") in {"failed", "blocked"}),
        "smoke_runs_included": False,
        "metrics_invented": False,
    }
    (dest / "qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    (dest / "manifest.json").write_text(
        json.dumps({"reference_runs": REFERENCE_RUNS, "groups": {key: value["experiment_id"] for key, value in GROUPS.items()}}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(qc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
