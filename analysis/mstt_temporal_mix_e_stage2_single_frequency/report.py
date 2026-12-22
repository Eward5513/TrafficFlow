"""验收并汇总 MSTT 第二阶段的正式结果。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from MSTT.class_time_data import (
    AUDIT_ID, CODE, EVAL_SEEDS, INPUT_REL, PHYSICAL, RATE, TASK, canonical_parent, jobs, load_package, require,
)
from MSTT.class_time_runtime import CLASS_ERRORS
from MSTT.config import STATE_CHANNELS
from MSTT.run_contract import assess_run, read_object
from MSTT.run_temporal_mix_e_stage2 import OPS, canonical_result, require_run
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    E_EXPERIMENT, PRIMARY_EXPERIMENT, atomic_json, file_sha256, read_json, safe_id, write_csv,
)
from data_root import data_root, output_root
from task_runtime import scheduler_dir


ROLES = {"best_by_inflow": ".", "best_by_loss": "by_loss"}
SPLITS = ("validation", "test")
OUTPUT = CODE / "analysis/mstt_temporal_mix_e_stage2_single_frequency/report"
METRICS = ("mae", "wape", *(f"{name}_{metric}" for name in STATE_CHANNELS for metric in ("mae", "wape", "signed_bias")))


def scores(directory):
    result = {}
    for split in SPLITS:
        metrics = read_object(directory / f"{split}_sampling_metrics.json")
        require(metrics["sampling_seeds"], list(EVAL_SEEDS), f"{directory}/{split} evaluation seeds")
        require(set(metrics["per_seed"]), set(map(str, EVAL_SEEDS)), f"{directory}/{split} metric rows")
        for key in METRICS:
            if key not in metrics["mean"] or any(key not in row for row in metrics["per_seed"].values()):
                raise ValueError(f"{directory}/{split} missing {key}")
        result[split] = {key: metrics[key] for key in ("aggregation", "mean", "per_seed", "std", "std_ddof")}
    return result


def comparison_original(job, root, lookup, identity, source):
    frequency = job["frequency"]
    experiment = {"e": E_EXPERIMENT, "adaptive0": PRIMARY_EXPERIMENT}[source]
    row = lookup.get((frequency, source))
    if not row or row.get("status") != "ready" or row.get("metrics_comparable") is not True:
        return {"status": "不可比", "reason": (row or {}).get("reason") or "缺少通过身份核验的历史记录"}
    try:
        run_id = safe_id(row["run_id"])
        from data_root import resolve_training
        directory = resolve_training(canonical_parent(root, job, experiment) / run_id)
        verdict = assess_run(directory, run_id=run_id, epochs=100)
        require(verdict["phase"], "complete", f"{directory} run contract")
        config = read_object(directory / "resolved_config.json")
        meta = read_object(directory / "run_metadata.json")
        for field, value in {
            "task": TASK, "dataset_id": job["dataset_id"], "experiment_id": experiment, "run_id": run_id,
            "physical_definition_version": PHYSICAL, "penetration": RATE, "model_seed": 42, "train_sampling_seed": 42,
            "evaluation_sampling_seeds": list(EVAL_SEEDS), "schedule_sha256": identity["schedule_sha256"],
            "calendar_sha256": identity["calendar_sha256"], "target_mode": "last-observed-step", "input_window": 12,
            "input_normalization_mode": "zscore",
        }.items():
            require(config.get(field), value, f"{directory} {field}")
        require(meta["graph"]["graph_sha256"], identity["graph_sha256"], "historical graph")
        require(meta["state_normalization_sha256"], identity["state_normalization_sha256"], "historical scaler")
        require(meta["data_file_sha256"], identity["data_file_sha256"], "historical training windows")
        require(meta["split_manifest_sha256"], identity["split_manifest_sha256"], "historical split")
        require(meta["effective_selection_metric"], "val_inflow_mae", "historical selection metric")
        require(row["selection_rule"], "best_by_inflow", "source coverage selection rule")
        require(file_sha256(directory / "best_checkpoint.pt"), row["checkpoint_sha256"], "historical checkpoint")
        return {"status": "可比", "canonical_run": str(directory), "run_id": run_id, "epoch": row["epoch"], "checkpoint_sha256": row["checkpoint_sha256"],
                "splits": scores(directory)}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
        return {"status": "不可比", "reason": str(exc)}


def deltas(current, original):
    return {
        split: {metric: {
            "absolute": current[split]["mean"][metric] - original[split]["mean"][metric],
            "relative": (current[split]["mean"][metric] / original[split]["mean"][metric] - 1
                         if original[split]["mean"][metric] else None),
        } for metric in METRICS}
        for split in SPLITS
    }


def metric_rows(result):
    for role, splits in result["scores"].items():
        for split, payload in splits.items():
            for label, values in [("mean_42_46", payload["mean"]), *payload["per_seed"].items()]:
                for metric, value in sorted(values.items()):
                    if isinstance(value, (float, int)) and not isinstance(value, bool):
                        yield {"job": result["key"], "run_id": result["run_id"], "role": role, "split": split,
                               "sampling_seed_or_mean": label, "metric": metric, "value": value}


def build_report(plan, state, root, history_root, source_report, out, archive_status=None, class_archive_status=None):
    plan_by_key = {entry["key"]: entry for entry in plan.get("jobs", [])}
    by_key = {entry["key"]: entry for entry in state.get("jobs", [])}
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import audited_file
    from experiment_archive import scratch
    from experiment_delivery import handoff
    destination = out
    out = scratch(OPS, destination.name)/"reports"/destination.name
    try:
        source_manifest = read_json(audited_file(source_report, "manifest.json"), {})
        source_coverage = read_json(audited_file(source_report, "coverage.json"), {})
    except (OSError, ValueError, RuntimeError) as exc:
        source_manifest, source_coverage = {}, {}
        atomic_json(out/"source_failure.json", {"reason":str(exc)})
    historical = {(row["frequency"], row["source"]): row for row in source_coverage.get("sources", [])
                  if row.get("source") in {"e", "adaptive0"}} if source_manifest.get("audit_id") == AUDIT_ID else {}
    history_results = {}
    statuses, all_metrics, all_deltas = [], [], []
    archive = read_json(archive_status, {}) if archive_status else {}
    verified_packages = {}
    for spec in jobs():
        key = spec["key"]
        plan_job = plan_by_key.get(key, {})
        state_job = by_key.get(key, {})
        job = {**spec, "binding": plan_job.get("binding")}
        result = {**job, "status": state_job.get("status", "missing"), "reason": state_job.get("reason"),
                  "run_id": state_job.get("run_id")}
        statuses.append(result)
        binding = job["binding"]
        label_dir = data_root() / INPUT_REL / key
        try:
            manifest, _, _, sha = load_package(
                label_dir, frequency=spec["frequency"], preprocess=spec["preprocess"], k=spec["k"],
                manifest_sha=binding["manifest_sha256"] if binding else None,
            )
            verified_packages[key] = {"status": "ready", "manifest_sha256": sha, "source": manifest["source"],
                                      "class_sizes": manifest["class_sizes"]}
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            verified_packages[key] = {"status": "unavailable", "reason": str(exc)}
        if binding is None:
            if result["status"] not in {"failed", "blocked"}:
                result["status"] = "missing"
            continue
        try:
            path = canonical_result(job, root, result["run_id"])
            if path is None:
                if result["status"] not in {"failed", "blocked"}:
                    result.update(status="missing", reason=result["reason"] or "canonical published run is absent")
                continue
            require_run(job, path)
            metadata = read_object(path / "run_metadata.json")
            selected = read_object(path / "checkpoint_comparison.json")
            result.update(
                status="completed", reason="正式验收通过", run_id=path.name, canonical_run=str(path),
                model=metadata["architecture"], parameter_count=metadata["parameter_count"],
                epochs=metadata["total_epochs_executed"], scores={role: scores(path / rel) for role, rel in ROLES.items()},
                winners={role: selected[role]["epoch_index"] for role in ROLES},
                checkpoints={name: file_sha256(path / name) for name in ("best_checkpoint.pt", "best_by_loss_checkpoint.pt")},
                git_revision=read_object(path / "monitoring/manifest.json").get("git_revision"),
                class_errors=read_object(path / CLASS_ERRORS), archive=archive.get(key, {"status": "unverified"}),
            )
            if result["archive"].get("run_id") != path.name or (
                result["archive"].get("status") == "archived"
                and result["archive"].get("identity", {}).get("class_time_config_sha256") != binding["config_sha256"]
            ):
                result["archive"] = {"status": "unverified"}
            identity = {**binding["identity"],
                        **{name: metadata[name] for name in ("state_normalization_sha256", "data_file_sha256")}}
            result["historical_comparison"] = {}
            current = result["scores"]["best_by_inflow"]
            for source in ("e", "adaptive0"):
                ref_key = (spec["frequency"], source)
                if ref_key not in history_results:
                    history_results[ref_key] = comparison_original(job, history_root, historical, identity, source)
                old = history_results[ref_key]
                result["historical_comparison"][source] = {name: val for name, val in old.items() if name != "splits"}
                if old["status"] == "可比":
                    delta = deltas(current, old["splits"])
                    result["historical_comparison"][source]["delta"] = delta
                    result["historical_comparison"][source]["validation_mae_improved"] = delta["validation"]["mae"]["absolute"] < 0
                    for split, metrics in delta.items():
                        all_deltas.extend({"job": key, "reference": source, "split": split, "metric": metric, **value}
                                          for metric, value in metrics.items())
            all_metrics.extend(metric_rows(result))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            result.update(status="blocked", reason=str(exc))
    done = sum(row["status"] == "completed" for row in statuses)
    ready = sum(value["status"] == "ready" for value in verified_packages.values())
    coverage = {"expected": 20, "completed": done, "verified_independent_label_packages": ready,
                "expected_label_entries": 28120, "verified_label_entries": ready * 1406, "packages": verified_packages}
    qc = {"status": "pass" if done == ready == 20 else "partial",
          "canonical_run_contract": done, "single_frequency_labels": ready, "evaluation_sampling_seeds": list(EVAL_SEEDS),
          "test_used_for_selection": False}
    class_archive = read_json(class_archive_status, {}) if class_archive_status else {}
    if class_archive.get("status") == "archived":
        local_index = data_root() / INPUT_REL / "manifest.json"
        if (ready != 20 or class_archive.get("packages") != 20 or not local_index.is_file()
                or file_sha256(local_index) != class_archive.get("manifest_sha256")):
            class_archive = {"status": "unverified", "reason": "CPU2 receipt differs from the verified local class index"}
    summary = {"jobs": statuses, "references": {f"{f}/{s}": v for (f, s), v in history_results.items()},
               "class_archive": class_archive or {"status": "unverified"}}
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "coverage.json", coverage)
    atomic_json(out / "QC.json", qc)
    write_csv(out / "metrics.csv", all_metrics,
              ["job", "run_id", "role", "split", "sampling_seed_or_mean", "metric", "value"])
    write_csv(out / "deltas.csv", all_deltas, ["job", "reference", "split", "metric", "absolute", "relative"])
    write_csv(out / "jobs.csv", [
        {"job": row["key"], "run_id": row["run_id"], "status": row["status"], "reason": row["reason"],
         "config_sha256": (row["binding"] or {}).get("config_sha256"),
         "manifest_sha256": (row["binding"] or {}).get("manifest_sha256"),
         "label_sha256": (row["binding"] or {}).get("label_sha256")} for row in statuses
    ])
    write_markdown(out, statuses, done, ready, summary["class_archive"])
    files = ("summary.json", "coverage.json", "QC.json", "metrics.csv", "deltas.csv", "jobs.csv", "REPORT.md")
    atomic_json(out / "manifest.json", {
        "batch_id": out.name, "mode": "single_frequency_stage2", "completion": qc,
        "report_git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip(),
        "files_sha256": {file: file_sha256(out / file) for file in files},
        "jobs": [{field: row.get(field) for field in ("key", "run_id", "status", "git_revision", "binding")} for row in statuses],
    })
    runs = [row["canonical_run"] for row in [*statuses, *history_results.values()] if "canonical_run" in row]
    handoff(out, destination, batch=destination.name, runs=runs, reports=["REPORT.md"],
            scope=f"Stage2 完成 {done}/20，标签验收 {ready}/20，{qc['status']}")
    return done == ready == 20


def write_markdown(out, rows, done, ready, class_archive):
    from reimplementation.common.utils.atomic_io import atomic_write_text

    lines = [
        "# MSTT 第二阶段单频 ST24 + PE8", "",
        f"正式验收 {done}/20，独立道路分类包核验 {ready}/20。每个频率使用本频率 Adaptive0 的 20 次聚类共识。",
        "训练采样与模型种子为 42。下表是五个评估采样种子的等权 MAE，按验证 inflow MAE 选取 checkpoint。",
        "测试仅汇报。负的差值表示同频第二阶段 MAE 较小。", "",
        "| 候选 / 频率 | 阶段 | 整体 | 流入 | 流出 | 起点存量 | 终点存量 | Δ 原 E | Δ Adaptive0 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["status"] != "completed":
            lines.append(f"| {row['key']} | {row['status']} | — | — | — | — | — | — | — |")
            continue
        for split in SPLITS:
            values = row["scores"]["best_by_inflow"][split]["mean"]
            cells = [f"{values[key]:.5f}" for key in ("mae", *(f"{name}_mae" for name in STATE_CHANNELS))]
            for source in ("e", "adaptive0"):
                delta = row["historical_comparison"][source].get("delta")
                if delta is None:
                    cells.append("不可比")
                else:
                    overall = delta[split]["mae"]
                    relative = f" ({overall['relative']:+.1%})" if overall["relative"] is not None else ""
                    cells.append(f"{overall['absolute']:+.5f}{relative}")
            lines.append(f"| {row['key']} | {split} | " + " | ".join(cells) + " |")
    lines += ["", "## 未完成、历史比较及归档状态", "", f"CPU2 分类包归档状态 {class_archive['status']}。", ""]
    for row in rows:
        if row["status"] != "completed":
            lines.append(f"- {row['key']} · {row['status']} · {row['reason'] or '无正式运行记录'}")
            continue
        for source, reference in row["historical_comparison"].items():
            if reference["status"] == "不可比":
                lines.append(f"- {row['key']} · {source} 不可比 · {reference['reason']}")
        lines.append(f"- {row['key']} · CPU2 运行归档 {row['archive'].get('status', 'unverified')}")
    lines += [
        "", "metrics.csv 提供两类 checkpoint 的逐 seed、协议均值、WAPE、signed bias 和守恒项。"
        "deltas.csv 提供同频整体与四状态对照。summary.json 同时保留每个固定类别的逐 seed 和 pooled MAE、分母及误差和。"
        "类别编号的解释限于单个训练任务。", "",
    ]
    atomic_write_text(out / "REPORT.md", "\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--history-root", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--archive-status", type=Path)
    parser.add_argument("--class-archive-status", type=Path)
    args = parser.parse_args(argv)
    batch = safe_id(args.batch_id)
    ops = scheduler_dir(OPS)
    source = args.audit_report or CODE / "analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report" / AUDIT_ID
    return 0 if build_report(read_json(args.plan or ops / "plan.json", {}), read_json(args.state or ops / "state.json", {}),
                             args.results_root or output_root(), args.history_root, source, OUTPUT / batch,
                             args.archive_status, args.class_archive_status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
