"""Pair finished IO-gate and joint-projection runs with historical D per seed.

The rounded D means in the capacity report are not used as the paired baseline.
Missing per-seed files stay missing. Metrics that are not on disk yet stay pending.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import data_root  # noqa: E402

OPS = data_root() / "xuancheng26" / "training_results_3s" / "operations" / "mstt_ad32_io_gate_joint_projection"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_io_gate_joint_projection_audit")
D_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
D_RUNS = {
    "variable_30min_p5_p15": "20261203T051221_6051f452",
    "variable_1h_p5_p15": "20261203T051221_2afe5701",
    "variable_2h_p5_p15": "20261203T051221_2e04b5d5",
    "variable_day_p5_p15": "20261203T051221_8b7a9dc1",
}
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
METRIC_KEYS = (
    "inflow_mae", "inflow_rmse", "inflow_wape",
    "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae",
)
CHECKPOINTS = (
    ("best_by_inflow", ""),
    ("best_by_loss", "by_loss"),
)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


from data_root import training_glob


def _run_dir(dataset_id: str, experiment_id: str, run_id: str) -> Path | None:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / dataset_id
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{experiment_id}/seed_42/{run_id}")
        if path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def _metrics(directory: Path | None, checkpoint: str) -> dict | None:
    if directory is None:
        return None
    leaf = "test_sampling_metrics.json" if checkpoint == "" else str(Path(checkpoint) / "test_sampling_metrics.json")
    return _read_json(directory / leaf)


def _seed_rows(report: dict | None) -> dict[str, dict]:
    if not isinstance(report, dict) or not isinstance(report.get("per_seed"), dict):
        return {}
    return {str(seed): metrics for seed, metrics in report["per_seed"].items() if isinstance(metrics, dict)}


def _diff_table(group: str, frequency: str, dataset_id: str, checkpoint: str, new_dir: Path | None, d_dir: Path | None) -> list[dict]:
    new_report = _metrics(new_dir, "" if checkpoint == "best_by_inflow" else "by_loss")
    d_report = _metrics(d_dir, "" if checkpoint == "best_by_inflow" else "by_loss")
    new_seeds = _seed_rows(new_report)
    d_seeds = _seed_rows(d_report)
    rows = []
    for seed in ("42", "43", "44", "45", "46"):
        row = {
            "group": group,
            "frequency": frequency,
            "dataset_id": dataset_id,
            "checkpoint": checkpoint,
            "sampling_seed": int(seed),
            "new_status": "complete" if seed in new_seeds else "missing",
            "reference_status": "complete" if seed in d_seeds else "missing",
        }
        for key in METRIC_KEYS:
            new_value = None if seed not in new_seeds else new_seeds[seed].get(key)
            reference = None if seed not in d_seeds else d_seeds[seed].get(key)
            row[f"new_{key}"] = new_value if new_value is not None else ""
            row[f"reference_{key}"] = reference if reference is not None else ""
            if isinstance(new_value, (int, float)) and isinstance(reference, (int, float)):
                row[f"delta_{key}"] = float(new_value) - float(reference)
            else:
                row[f"delta_{key}"] = ""
        rows.append(row)
    return rows


def _summary(rows: list[dict], key: str) -> dict:
    values = [float(row[key]) for row in rows if row.get(key) not in ("", None)]
    if len(values) != 5:
        return {"status": "pending" if not values else "incomplete", "count": len(values), "mean": "", "std": ""}
    array = np.asarray(values, dtype=np.float64)
    return {"status": "complete", "count": 5, "mean": float(array.mean()), "std": float(array.std(ddof=1))}


def _csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _epoch_time(history: list[dict] | None) -> str | float:
    if not history:
        return ""
    times = [float(row["epoch_total_seconds"]) for row in history if "epoch_total_seconds" in row]
    if not times:
        return ""
    return float(np.mean(times))


def _jsonl_first(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                return json.loads(line)
    return None


def _nonfinite_steps(directory: Path | None) -> tuple[str | int, str | int]:
    if directory is None:
        return "", ""
    steps = directory / "monitoring" / "steps.jsonl"
    if not steps.is_file():
        return "", ""
    total = 0
    bad = 0
    with steps.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            if json.loads(line).get("nonfinite"):
                bad += 1
    return bad, total


def _gate_rows(directory: Path | None, job: dict) -> list[dict]:
    payload = None if directory is None else _jsonl_first(directory / "monitoring" / "tsf_io_gate_interventions.jsonl")
    if not payload or not payload.get("applicable"):
        return []
    rows = []
    for seed, item in sorted(payload.get("per_seed", {}).items()):
        for mode in ("learned", "g0", "g05", "g1", "channel_mean"):
            block = item.get(mode) or {}
            per_state = block.get("per_state_mae") or {}
            rows.append(
                {
                    "group": job["group"],
                    "frequency": job["frequency"],
                    "sampling_seed": int(seed),
                    "mode": mode,
                    "fit": item.get("channel_mean_fit"),
                    "roads": block.get("roads", ""),
                    "inflow_mae": block.get("inflow_mae", ""),
                    "mae": block.get("mae", ""),
                    **{f"{name}_mae": per_state.get(name, "") for name in CHANNELS},
                    "paired_inflow_learned_minus_mode": (item.get("paired_inflow_learned_minus_fixed") or {}).get(mode, ""),
                }
            )
    return rows


def _gate_bins(directory: Path | None, job: dict) -> list[dict]:
    payload = None if directory is None else _jsonl_first(directory / "monitoring" / "tsf_io_gate_interventions.jsonl")
    if not payload:
        return []
    rows = []
    for name, block in (payload.get("gate_bins_g0_vs_g1") or {}).items():
        rows.append(
            {
                "group": job["group"],
                "frequency": job["frequency"],
                "bin": name,
                "roads": block.get("roads", ""),
                "g0_inflow_mae": block.get("g0_inflow_mae", ""),
                "g1_inflow_mae": block.get("g1_inflow_mae", ""),
                "g1_minus_g0": block.get("g1_minus_g0", ""),
            }
        )
    return rows


def _replay_joint(spec: dict) -> dict:
    import os

    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    import torch
    torch.set_num_threads(8)
    from MSTT.config import load_config
    from MSTT.trainer import TaskRun
    from reimplementation.common.utils.checkpoint import load_checkpoint
    from MSTT.monitor_io_joint import replay_joint_stages

    cfg = load_config(spec["config"])
    cfg["dataset_id"] = spec["dataset_id"]
    cfg["explicit_path_keys"] = ["dataset_id"]
    cfg["sampling_root"] = None
    cfg["device"] = "cpu"
    cfg["run_id"] = "audit_joint_replay"
    run = TaskRun(cfg, task="AllSpC2All", rate="p5_p15", output_root=Path("/tmp/mstt_joint_audit"), splits=("validation",))
    model = run.build_model()
    model.load_state_dict(load_checkpoint(Path(spec["checkpoint_path"]), map_location="cpu")["model_state_dict"])
    report = replay_joint_stages(model, run.loaders["validation"], run, checkpoint=spec["checkpoint"])
    rows = []
    for seed, item in sorted(report["per_seed"].items()):
        stages = item.get("stages") or {}
        row = {
            "group": spec["group"],
            "frequency": spec["frequency"],
            "checkpoint": spec["checkpoint"],
            "sampling_seed": int(seed),
            "roads": item.get("roads", ""),
            "source": "offline_cpu_replay_of_saved_checkpoint",
            "equality_already_feasible_fraction": item.get("equality_already_feasible_fraction", ""),
            "solver_recomputed_roads": item.get("solver_recomputed_roads", ""),
            "weight_floor_candidate_hits": item.get("solver_weight_floor_candidate_hits", ""),
        }
        for stage in ("head", "equality", "joint"):
            block = stages.get(stage) or {}
            per_state = block.get("per_state") or {}
            row[f"{stage}_mae"] = block.get("mae", "")
            row[f"{stage}_below_observation_fraction"] = (item.get("below_observation_fraction") or {}).get(stage, "")
            row[f"{stage}_conservation_abs_mean"] = (item.get("conservation_abs_mean") or {}).get(stage, "")
            for name in CHANNELS:
                row[f"{stage}_{name}_mae"] = (per_state.get(name) or {}).get("mae", "")
                row[f"{stage}_{name}_negative_fraction"] = (per_state.get(name) or {}).get("negative_fraction", "")
        rows.append(row)
    return {"rows": rows, "checkpoint": spec["checkpoint"], "frequency": spec["frequency"]}


def _monitor_counts(directory: Path | None) -> dict:
    if directory is None:
        return {"nonfinite_steps": "", "joint_recomputed_roads": "", "weight_floor_hits": "", "status": "pending"}
    steps = directory / "monitoring" / "steps.jsonl"
    nonfinite = 0
    seen = False
    if steps.is_file():
        seen = True
        for line in steps.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("nonfinite"):
                nonfinite += 1
    stages = directory / "monitoring" / "joint_projection_stages.jsonl"
    recomputed = ""
    floor_hits = ""
    if stages.is_file():
        recomputed = 0
        floor_hits = 0
        for line in stages.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for seed_row in (row.get("per_seed") or {}).values():
                recomputed += int(seed_row.get("solver_recomputed_roads") or 0)
                floor_hits += int(seed_row.get("solver_weight_floor_candidate_hits") or 0)
    return {
        "nonfinite_steps": nonfinite if seen else "",
        "joint_recomputed_roads": recomputed,
        "weight_floor_hits": floor_hits,
        "status": "complete" if seen else "pending",
    }


def _fmt(value, digits: int = 4) -> str:
    if value in ("", None):
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _markdown(jobs: list[dict], summaries: list[dict], gate_rows: list[dict], joint_rows: list[dict]) -> str:
    lines = [
        "# Adaptive32 TSF 输入输出门控与联合下界投影",
        "",
        "已完成的任务按提示词和历史 D 组逐采样种子明细配对。差值是新实验减 D，样本标准差用 ddof=1。",
        "D 的数字来自 `test_sampling_metrics.json` 的 `per_seed`，不用容量审计表里四舍五入后的均值。",
        "四个频率没有全部完成时，四频率等权均值保持 pending。正在训练的任务不读半成品指标。",
        "",
        "## 任务状态",
        "",
        "| 组 | 频率 | 审计 | 参数量 | inflow 最佳 epoch | loss 最佳 epoch | 每 epoch 秒 | 峰值显存 MB | 非有限 step | 测试 inflow MAE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for job in jobs:
        lines.append(
            "| {group} | {frequency} | {audit_status} | {params} | {inflow_epoch} | {loss_epoch} | {epoch_s} | {peak} | {nonfinite} | {inflow} |".format(
                group=job["group"],
                frequency=job["frequency"],
                audit_status=job.get("audit_status"),
                params=job.get("parameter_count") if job.get("parameter_count") not in (None, "") else "",
                inflow_epoch=job.get("inflow_best_epoch_no") if job.get("inflow_best_epoch_no") not in (None, "") else "",
                loss_epoch=job.get("loss_best_epoch_no") if job.get("loss_best_epoch_no") not in (None, "") else "",
                epoch_s=_fmt(job.get("mean_epoch_seconds"), 1),
                peak=_fmt(job.get("peak_gpu_memory_allocated_mb"), 0),
                nonfinite=job.get("nonfinite_steps") if job.get("nonfinite_steps") not in (None, "") else "",
                inflow=_fmt(job.get("test_inflow_mae")),
            )
        )
    lines.extend(["", "## A−D 与 B−D 的 inflow MAE", ""])
    lines.append("| 对比 | checkpoint | 频率 | 五种子差值均值 | 样本标准差 | 状态 |")
    lines.append("|---|---|---|---:|---:|---|")
    for row in summaries:
        if row["scope"] != "frequency" or row["metric"] != "inflow_mae":
            continue
        lines.append(
            f"| {row['comparison']} | {row['checkpoint']} | {row['frequency']} | {_fmt(row['mean'])} | {_fmt(row['std'])} | {row['status']} |"
        )
    lines.extend(["", "## 四频率等权", ""])
    lines.append("| 对比 | checkpoint | 指标 | 等权均值 | 状态 |")
    lines.append("|---|---|---|---:|---|")
    for row in summaries:
        if row["scope"] != "frequency_mean":
            continue
        lines.append(f"| {row['comparison']} | {row['checkpoint']} | {row['metric']} | {_fmt(row['mean'])} | {row['status']} |")
    lines.extend(["", "## A 组门控干预", ""])
    if not gate_rows:
        lines.append("已完成的 A 组没有 `tsf_io_gate_interventions.jsonl`。")
    else:
        lines.append("同一冻结 inflow checkpoint、同一次 H0/H1。G=1 是这组自己的纯 TSF 路径，不是单独训练的 D。")
        lines.append("seed 42 的通道平均门是在本种子上拟合的；43–46 用 seed 42 的通道平均。")
        lines.append("")
        lines.append("| 频率 | 种子 | learned | G=0 | G=0.5 | G=1 | 通道均值门 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        by_key: dict[tuple, dict] = {}
        for row in gate_rows:
            by_key.setdefault((row["frequency"], row["sampling_seed"]), {})[row["mode"]] = row["inflow_mae"]
        for frequency, seed in sorted(by_key):
            item = by_key[(frequency, seed)]
            lines.append(
                f"| {frequency} | {seed} | {_fmt(item.get('learned'))} | {_fmt(item.get('g0'))} | {_fmt(item.get('g05'))} | {_fmt(item.get('g1'))} | {_fmt(item.get('channel_mean'))} |"
            )
    lines.extend(["", "## B 组三阶段投影", ""])
    lines.append("训练监控里的联合投影探针因 `quantile` 的 q 张量留在 CPU 而失败，运行目录里没有三阶段文件。")
    lines.append("下表是审计对已完成 B 的两个 checkpoint 做的 CPU 重放，验证集五个采样种子，单位是车辆数。正在训练的 B 保持 pending。")
    lines.append("")
    if not joint_rows:
        lines.append("没有已完成且可重放的 B checkpoint。")
    else:
        lines.append("| 频率 | checkpoint | 种子 | head MAE | 等式投影 MAE | 联合投影 MAE | 道路样本 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in joint_rows:
            lines.append(
                f"| {row['frequency']} | {row['checkpoint']} | {row['sampling_seed']} | {_fmt(row.get('head_mae'))} | {_fmt(row.get('equality_mae'))} | {_fmt(row.get('joint_mae'))} | {row.get('roads')} |"
            )
    pending = [job for job in jobs if job.get("audit_status") != "complete"]
    lines.extend(["", "## 未完成", ""])
    if pending:
        for job in pending:
            lines.append(f"- {job['group']} {job['frequency']}：{job.get('audit_status')}。{job.get('audit_note') or ''}")
    else:
        lines.append("八个任务的测试配对和本组要求的监控都已齐。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    state_path = OPS / "state.json"
    state = _read_json(state_path) or {"jobs": []}
    jobs = []
    seed_rows = []
    run_rows = []
    for job in state.get("jobs", []):
        directory = Path(job["run_directory"]) if job.get("run_directory") else None
        if directory is None and job.get("status") == "completed":
            directory = _run_dir(job["dataset_id"], job["experiment_id"], job["run_id"])
        reference = _run_dir(job["dataset_id"], D_EXPERIMENT, job["reference_run_id"])
        meta = _read_json(directory / "run_metadata.json") if directory else None
        history = _read_json(directory / "training_history.json") if directory else None
        comparison = _read_json(directory / "checkpoint_comparison.json") if directory else None
        test = _read_json(directory / "test_metrics.json") if directory else None
        finished = job.get("status") == "completed" and directory is not None
        nonfinite, step_count = ("", "") if not finished else _nonfinite_steps(directory)
        inflow_block = {} if not isinstance(comparison, dict) else comparison.get("best_by_inflow") or {}
        loss_block = {} if not isinstance(comparison, dict) else comparison.get("best_by_loss") or {}
        monitor = _read_json(directory / "monitoring" / "summary.json") if finished else None
        both_checkpoints = bool(
            finished
            and (directory / "best_checkpoint.pt").is_file()
            and (directory / "best_by_loss_checkpoint.pt").is_file()
            and (directory / "test_sampling_metrics.json").is_file()
            and (directory / "by_loss" / "test_sampling_metrics.json").is_file()
        )
        if not finished:
            audit_status, audit_note = "pending", "训练尚未结束，测试指标保持 pending"
        elif not both_checkpoints or (monitor or {}).get("status") != "completed" or reference is None:
            audit_status, audit_note = "incomplete", "两份 checkpoint、五种子测试或 D 组明细尚未齐"
        elif job["group"] == "A" and not (directory / "monitoring" / "tsf_io_gate_interventions.jsonl").is_file():
            audit_status, audit_note = "incomplete", "缺少 inflow checkpoint 的门控干预文件"
        else:
            audit_status, audit_note = "complete", ""
            if job["group"] == "B":
                audit_note = "训练中的联合投影探针失败；三阶段表由审计对两个 checkpoint 离线重放"
        record = {
            "group": job["group"],
            "frequency": job["frequency"],
            "dataset_id": job["dataset_id"],
            "status": job.get("status"),
            "audit_status": audit_status,
            "audit_note": audit_note,
            "run_id": job.get("run_id"),
            "run_directory": None if directory is None else directory.as_posix(),
            "reference_run_id": job.get("reference_run_id"),
            "reference_directory": None if reference is None else reference.as_posix(),
            "reference_status": "complete" if reference is not None else "missing",
            "parameter_count": None if meta is None else meta.get("parameter_count"),
            "best_epoch": None if meta is None else meta.get("best_epoch"),
            "inflow_best_epoch_no": inflow_block.get("epoch_no", ""),
            "loss_best_epoch_no": loss_block.get("epoch_no", ""),
            "mean_epoch_seconds": _epoch_time(history if isinstance(history, list) else None),
            "peak_gpu_memory_allocated_mb": None if meta is None else meta.get("peak_gpu_memory_allocated_mb"),
            "test_inflow_mae": None if test is None or not finished else test.get("inflow_mae"),
            "checkpoint_comparison": None if comparison is None else comparison.get("status"),
            "failure_reason": job.get("failure_reason"),
            "nonfinite_steps": nonfinite,
            "logged_steps": step_count,
            "config": job.get("config"),
        }
        jobs.append(record)
        run_rows.append(record)
        if audit_status == "pending":
            continue
        for checkpoint, _leaf in CHECKPOINTS:
            seed_rows.extend(_diff_table(job["group"], job["frequency"], job["dataset_id"], checkpoint, directory, reference))
    summaries = []
    for group, comparison in (("A", "A-D"), ("B", "B-D")):
        for checkpoint, _leaf in CHECKPOINTS:
            frequency_means = []
            for frequency, dataset_id in (
                ("30min", "variable_30min_p5_p15"),
                ("1h", "variable_1h_p5_p15"),
                ("2h", "variable_2h_p5_p15"),
                ("day", "variable_day_p5_p15"),
            ):
                chosen = [
                    row for row in seed_rows
                    if row["group"] == group and row["frequency"] == frequency and row["checkpoint"] == checkpoint
                ]
                for metric in METRIC_KEYS:
                    summary = _summary(chosen, f"delta_{metric}")
                    if metric == "inflow_mae":
                        summaries.append({
                            "scope": "frequency",
                            "comparison": comparison,
                            "group": group,
                            "checkpoint": checkpoint,
                            "frequency": frequency,
                            "metric": metric,
                            **summary,
                        })
                        if summary["status"] == "complete":
                            frequency_means.append(summary["mean"])
                    else:
                        summaries.append({
                            "scope": "frequency_metric",
                            "comparison": comparison,
                            "group": group,
                            "checkpoint": checkpoint,
                            "frequency": frequency,
                            "metric": metric,
                            **summary,
                        })
            complete = len(frequency_means) == 4 and all(math.isfinite(float(item)) for item in frequency_means)
            summaries.append({
                "scope": "frequency_mean",
                "comparison": comparison,
                "group": group,
                "checkpoint": checkpoint,
                "frequency": "unweighted_mean",
                "metric": "inflow_mae",
                "status": "complete" if complete else "pending",
                "mean": float(np.mean(frequency_means)) if complete else "",
                "std": "",
                "count": len(frequency_means),
            })
    gate_rows = []
    gate_bins = []
    replay_specs = []
    for job, record in zip(state.get("jobs", []), jobs):
        directory = Path(record["run_directory"]) if record.get("run_directory") else None
        if record["audit_status"] == "pending" or directory is None:
            continue
        if job["group"] == "A":
            gate_rows.extend(_gate_rows(directory, job))
            gate_bins.extend(_gate_bins(directory, job))
        elif job["group"] == "B" and record["audit_status"] == "complete":
            for checkpoint, filename in (("best_by_inflow", "best_checkpoint.pt"), ("best_by_loss", "best_by_loss_checkpoint.pt")):
                replay_specs.append(
                    {
                        "group": "B",
                        "frequency": job["frequency"],
                        "dataset_id": job["dataset_id"],
                        "config": job["config"],
                        "checkpoint": checkpoint,
                        "checkpoint_path": (directory / filename).as_posix(),
                    }
                )
    joint_rows = []
    if replay_specs:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=len(replay_specs)) as pool:
            for result in pool.map(_replay_joint, replay_specs):
                joint_rows.extend(result["rows"])
    OUT.mkdir(parents=True, exist_ok=True)
    _csv(OUT / "per_seed_deltas.csv", seed_rows)
    _csv(OUT / "run_status.csv", run_rows)
    _csv(OUT / "comparison_summary.csv", summaries)
    _csv(OUT / "gate_interventions.csv", gate_rows)
    _csv(OUT / "gate_bins.csv", gate_bins)
    _csv(OUT / "joint_stages.csv", joint_rows)
    (OUT / "REPORT.md").write_text(_markdown(jobs, summaries, gate_rows, joint_rows), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_io_gate_joint_projection_audit")
    (OUT / "audit_status.json").write_text(
        json.dumps(
            {
                "jobs": len(jobs),
                "completed_training": sum(job["status"] == "completed" for job in jobs),
                "audit_complete": sum(job["audit_status"] == "complete" for job in jobs),
                "seed_rows": len(seed_rows),
                "joint_rows": len(joint_rows),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
