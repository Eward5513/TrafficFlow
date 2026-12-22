"""Collect the staged NID -> TID results into CSV tables, per-chain manifests, and the Chinese REPORT.md.

Reads only finished artifacts: the eight training run directories named in the scheduler state, the reference
single-axis runs, and the offline outputs under the audit data root. Anything not finished is written as NA with
its reason; nothing is estimated. Output goes to this directory (reports and tables only).
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from analysis.mstt_staged_nid_tid_d80_ffn160 import common
from analysis.mstt_staged_nid_tid_d80_ffn160.common import FREQUENCIES, SEEDS, REPORT_DIR

STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
RULES = (("best_by_inflow", "验证流入 MAE 最优", ""), ("best_by_loss", "验证目标损失最优", "by_loss"))
HISTORICAL_NOTE = "历史 d48/FFN96 参照；FFN64 单独列出，不与 FFN96 混合"


def fmt(value, digits: int = 4) -> str:
    if value is None or value == "":
        return "NA"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "NA" if number != number else f"{number:.{digits}f}"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


# ------------------------------------------------------------------ run metrics
def run_metrics(run_dir: Path | None, rule_dir: str, rule: str) -> dict:
    if run_dir is None:
        return {}
    base = Path(run_dir) / rule_dir if rule_dir else Path(run_dir)
    comparison = common.read_json(Path(run_dir) / "checkpoint_comparison.json", {})
    out = {"best_epoch": comparison.get(rule, {}).get("epoch_no")}
    for split in ("validation", "test"):
        payload = common.read_json(base / f"{split}_sampling_metrics.json", {})
        if not payload:
            return {}
        mean = payload["mean"]
        for key in ("inflow_mae", "inflow_rmse", "inflow_wape", "mae"):
            out[f"{split}_{key}"] = mean.get(key)
        for seed in SEEDS:
            row = payload["per_seed"].get(str(seed), {})
            for state in STATES:
                out[f"{split}_seed{seed}_{state}_mae"] = row.get(f"{state}_mae")
    return out


def collect_runs(jobs: dict) -> dict:
    """Every (frequency, model label) -> {dir, status, batch, role}."""
    runs: dict = {}
    for frequency in FREQUENCIES:
        for stage, label in (("A", "staged_A"), ("B", "staged_B")):
            job = jobs.get((stage, frequency))
            directory = None
            status = "no job record"
            if job:
                status = str(job.get("train_status"))
                if status == "completed" and job.get("run_directory"):
                    directory = Path(job["run_directory"])
                else:
                    status = f"train_status={status}"
            runs[(frequency, label)] = {"dir": directory, "status": status, "batch": "staged", "role": stage}
        for batch in ("ffn96", "ffn64"):
            for axis, label in (("road", f"independent_road_{batch}"), ("week", f"independent_week_{batch}")):
                directory, status = common.reference_run(batch, axis, frequency)
                runs[(frequency, label)] = {"dir": directory, "status": status, "batch": batch, "role": axis}
    return runs


def paired_tables(runs: dict) -> tuple[list[dict], list[dict]]:
    metric_rows, delta_rows = [], []
    cache = {}
    for frequency in FREQUENCIES:
        for rule, rule_name, rule_dir in RULES:
            for label in ("independent_road_ffn96", "staged_A", "independent_week_ffn96", "staged_B",
                          "independent_road_ffn64", "independent_week_ffn64"):
                info = runs[(frequency, label)]
                metrics = run_metrics(info["dir"], rule_dir, rule)
                cache[(frequency, rule, label)] = metrics
                row = {"frequency": frequency, "rule": rule, "model": label, "reference_batch": info["batch"],
                       "run_dir": None if info["dir"] is None else info["dir"].as_posix(), "status": info["status"], **metrics}
                if not metrics:
                    row["na_reason"] = info["status"] if info["dir"] is None else "metric files missing"
                metric_rows.append(row)
            comparisons = (
                ("B_minus_A", "staged_B", "staged_A"),
                ("A_minus_independent_road_ffn96", "staged_A", "independent_road_ffn96"),
                ("B_minus_independent_week_ffn96", "staged_B", "independent_week_ffn96"),
                ("A_minus_independent_road_ffn64", "staged_A", "independent_road_ffn64"),
                ("B_minus_independent_week_ffn64", "staged_B", "independent_week_ffn64"),
            )
            for name, left, right in comparisons:
                first, second = cache[(frequency, rule, left)], cache[(frequency, rule, right)]
                row = {"frequency": frequency, "rule": rule, "comparison": name, "positive_means": f"{left} is worse"}
                if not first or not second:
                    row["na_reason"] = "; ".join(
                        f"{label}: {runs[(frequency, label)]['status']}" for label, data in ((left, first), (right, second)) if not data)
                else:
                    for split in ("validation", "test"):
                        for key in ("inflow_mae", "inflow_rmse", "inflow_wape"):
                            row[f"{split}_delta_{key}"] = float(first[f"{split}_{key}"]) - float(second[f"{split}_{key}"])
                        for seed in SEEDS:
                            for state in STATES:
                                column = f"{split}_seed{seed}_{state}_mae"
                                row[f"{split}_delta_seed{seed}_{state}_mae"] = float(first[column]) - float(second[column])
                delta_rows.append(row)
    return metric_rows, delta_rows


# ------------------------------------------------------------------ inheritance evidence
def inheritance_rows(runs: dict) -> list[dict]:
    rows = []
    for frequency in FREQUENCIES:
        a, b = runs[(frequency, "staged_A")]["dir"], runs[(frequency, "staged_B")]["dir"]
        row = {"frequency": frequency, "a_run_dir": None if a is None else a.as_posix(), "b_run_dir": None if b is None else b.as_posix()}
        if b is None:
            row["na_reason"] = f"stage B {runs[(frequency, 'staged_B')]['status']}"
        else:
            root = Path(b) / "monitoring/identity"
            handoff = common.read_json(root / "handoff.json", {})
            final = common.read_json(root / "final_stage_check.json", {})
            lineage = common.read_json(root / "staged_lineage.json", {})
            first = common.read_json(root / "first_batch.json", {})
            gaps = handoff.get("max_abs_diff", {})
            row.update({
                "parent_epoch": handoff.get("parent", {}).get("epoch") if isinstance(handoff.get("parent"), dict) else None,
                "handoff_max_abs_diff": gaps, "handoff_equal_before_first_update": bool(gaps) and all(float(v) == 0.0 for v in gaps.values()),
                "final_check_status": final.get("status"), "parent_road_sha256": final.get("parent_road_sha256"),
                "parent_checkpoint_sha256": final.get("parent_checkpoint_sha256"),
                "checkpoints": final.get("checkpoints"), "first_batch": first, "lineage": lineage,
            })
            for name, entry in (final.get("checkpoints") or {}).items():
                row[f"{name}_road_max_abs_delta"] = entry.get("max_abs_delta")
                row[f"{name}_road_sha256_equals_parent"] = entry.get("road_sha256_equals_parent")
                row[f"{name}_week_moved"] = entry.get("week_moved")
        rows.append(row)
    return rows


# ------------------------------------------------------------------ offline outputs
def concat_csv(audit: Path, stage: str, name: str, extra: dict | None = None) -> list[dict]:
    rows = []
    for frequency in FREQUENCIES:
        for row in common.read_csv(audit / stage / frequency / name):
            rows.append({"frequency": frequency, **row, **(extra or {})})
    return rows


def structure_rows(audit: Path) -> tuple[list[dict], list[dict]]:
    road, week = [], []
    for frequency in FREQUENCIES:
        manifest = common.read_json(audit / "road" / frequency / "manifest.json")
        if manifest:
            rank = manifest["structure"]["rank"]
            clustering = manifest["clustering"]
            row = {"frequency": frequency, "rows": manifest["rows"], "entropy_effective_rank_var": rank["entropy_effective_rank_var"],
                   "participation_ratio": rank["participation_ratio"], "dims_90": rank["dims_90"], "dims_95": rank["dims_95"],
                   "dims_99": rank["dims_99"], "raw16_geometric_k": clustering["raw16_geometric_optimum"]["k"],
                   "pca95_dims": clustering["pca95_dims"], "pca95_geometric_k": clustering["pca95_geometric_optimum"]["k"],
                   "mean_row_displacement_from_init": manifest["structure"]["mean_row_displacement"],
                   "road_equals_stage_b": (manifest.get("road_equality_with_stage_b") or {}).get("equal")}
            for batch, ref in manifest.get("references", {}).items():
                row[f"{batch}_status"] = ref.get("status")
                row[f"{batch}_linear_cka"] = ref.get("linear_cka")
                row[f"{batch}_distance_spearman"] = ref.get("distance_spearman")
            road.append(row)
        else:
            road.append({"frequency": frequency, "na_reason": "road stage not complete"})
        structure = common.read_json(audit / "week" / frequency / "structure.json")
        if structure:
            entries = [("staged_B", structure["staged_B"])] + [(f"independent_week_{k}", v) for k, v in structure["references"].items()]
            for label, payload in entries:
                identity = payload["identity"]
                row = {"frequency": frequency, "model": label, **{key: identity.get(key) for key in (
                    "entropy_effective_rank_var", "participation_ratio", "dims_90", "dims_95", "dims_99", "adjacent_distance",
                    "adjacent_distance_shuffled_mean", "adjacent_over_shuffled", "centered_energy_share_day_fundamental",
                    "centered_energy_share_week_fundamental", "centered_energy_share_12h", "centered_energy_share_8h",
                    "centered_energy_share_6h")}}
                if label != "staged_B":
                    row["linear_cka_with_B"] = structure["comparisons"].get(label.split("_")[-1], {}).get("linear_cka")
                    row["distance_spearman_with_B"] = structure["comparisons"].get(label.split("_")[-1], {}).get("distance_spearman")
                week.append(row)
        else:
            week.append({"frequency": frequency, "na_reason": "week stage not complete"})
    return road, week


def week_detail_rows(audit: Path) -> tuple[list[dict], list[dict], list[dict]]:
    continuity, anova, spectrum = [], [], []
    for frequency in FREQUENCIES:
        structure = common.read_json(audit / "week" / frequency / "structure.json")
        if not structure:
            continue
        payloads = [structure["staged_B"], *structure["references"].values()]
        for payload in payloads:
            continuity.extend({"frequency": frequency, **row} for row in payload["continuity"])
            anova.extend({"frequency": frequency, **row} for row in payload["anova"])
            spectrum.extend({"frequency": frequency, **row} for row in payload["spectrum"])
    return continuity, anova, spectrum


def compression_rows(audit: Path) -> list[dict]:
    rows = []
    from experiment_archive import evidence
    historical = common.read_csv(evidence("analysis/mstt_temporal_identity_compression_audit/compression_thresholds.csv"))
    pending = bool(historical) and set(historical[0]).issuperset({"status"}) and all(r.get("status") == "pending" for r in historical)
    for frequency in FREQUENCIES:
        locked = common.read_json(audit / "frozen" / frequency / "locked_scheme.json")
        candidates = common.read_json(audit / "week" / frequency / "candidates.json")
        if not locked or not candidates:
            rows.append({"frequency": frequency, "na_reason": "frozen replay not complete"})
            continue
        static = {row["cid"]: row for row in candidates["candidates"]}
        validation = {(r["cid"]): r for r in common.read_csv(audit / "frozen" / frequency / "replay_validation.csv") if r["seed"] == "mean"}
        test = {(r["cid"]): r for r in common.read_csv(audit / "frozen" / frequency / "replay_test.csv") if r["seed"] == "mean"}
        for key, pick in locked["picks"].items():
            family, tolerance = key.split("|")
            row = {"frequency": frequency, "family": family, "tolerance": tolerance, "cid": pick.get("cid"),
                   "historical_reference": HISTORICAL_NOTE,
                   "historical_status": "FFN96 TID compression audit is pending; no historical threshold available" if pending else "see mstt_temporal_identity_compression_audit/compression_thresholds.csv"}
            if pick.get("cid"):
                cid = pick["cid"]
                params = static[cid]["effective_params"]
                row.update({"effective_params": params, "compression_ratio": params / 32256.0, "storage_bytes": static[cid]["storage_bytes"],
                            "validation_relative_delta": validation[cid]["relative_delta_inflow_mae"],
                            "test_relative_delta": test.get(cid, {}).get("relative_delta_inflow_mae"),
                            "test_delta_inflow_mae": test.get(cid, {}).get("delta_inflow_mae")})
            else:
                row["na_reason"] = pick.get("note")
            rows.append(row)
    return rows


def budget_winners(audit: Path) -> list[dict]:
    """Per frequency and nominal budget: the family with the lowest validation relative delta."""
    rows = []
    for frequency in FREQUENCIES:
        replay = [r for r in common.read_csv(audit / "frozen" / frequency / "replay_validation.csv")
                  if r["seed"] == "mean" and r["role"] == "compression"]
        for budget in (64, 128, 256, 512, 1024, 2048, 4096):
            fit = [r for r in replay if r["budget_tag"] and budget in common.json.loads(r["budget_tag"])] if replay else []
            if not fit:
                continue
            best = min(fit, key=lambda r: float(r["relative_delta_inflow_mae"]))
            rows.append({"frequency": frequency, "budget": budget, "best_family": best["family"], "cid": best["cid"],
                         "effective_params": best["effective_params"], "validation_relative_delta": best["relative_delta_inflow_mae"],
                         "ranking": " > ".join(f"{r['family']}:{float(r['relative_delta_inflow_mae']):+.4f}"
                                               for r in sorted(fit, key=lambda r: float(r["relative_delta_inflow_mae"])))})
    return rows


# ------------------------------------------------------------------ report text
def answers(delta_rows, intervention, buckets, budget, road_rows) -> list[str]:
    lines = []
    # 1. does B use the road prior
    by = {}
    for row in intervention:
        if row["seed"] == "mean":
            by.setdefault(row["frequency"], {})[row["condition"]] = row
    parts = []
    for frequency in FREQUENCIES:
        conditions = by.get(frequency)
        if not conditions:
            parts.append(f"- {frequency}: NA（冻结回放未完成）")
            continue
        zero = float(conditions["nid_zero"]["relative_delta_inflow_mae"])
        shuffles = [float(conditions[f"nid_shuffle_s{s}"]["relative_delta_inflow_mae"]) for s in (101, 102, 103)]
        verdict = "明显使用道路先验" if min(zero, statistics.mean(shuffles)) > 0.01 else "对道路先验的依赖不超过 1%"
        parts.append(f"- {frequency}: NID 置零 {zero:+.2%}，NID 打乱均值 {statistics.mean(shuffles):+.2%}（验证流入 MAE 相对变化，正为变差）→ {verdict}")
    lines.append("### B 是否使用道路先验\n\n" + "\n".join(parts))
    # 2. where / when TID helps
    parts = []
    for frequency in FREQUENCIES:
        conditions = by.get(frequency)
        if not conditions:
            parts.append(f"- {frequency}: NA（冻结回放未完成）")
            continue
        zero = float(conditions["tid_zero"]["relative_delta_inflow_mae"])
        shuffles = [float(conditions[f"tid_shuffle_s{s}"]["relative_delta_inflow_mae"]) for s in (101, 102, 103)]
        cut = [r for r in buckets if r["frequency"] == frequency and r["condition"] == "tid_zero"]
        text = f"- {frequency}: TID 置零 {zero:+.2%}，TID 打乱均值 {statistics.mean(shuffles):+.2%}"
        for family in ("hour", "train_flow_decile", "last_slice_observation"):
            subset = [r for r in cut if r["family"] == family and r["delta_inflow_mae"] not in ("", None)]
            if subset:
                top = max(subset, key=lambda r: float(r["delta_inflow_mae"]))
                text += f"；{family} 中 Δ 最大的是 {top['bin']}（Δ={float(top['delta_inflow_mae']):+.4f}，n={top['n']}）"
        peaks = {r["bin"]: r for r in cut if r["family"] == "peak"}
        for name, row in peaks.items():
            text += f"；{name} 有符号偏差变化 {float(row['delta_signed_bias']):+.4f}（n={row['n']}）"
        parts.append(text)
    lines.append("### TID 在哪些时段、样本上仍有帮助\n\n" + "\n".join(parts))
    # 3. budgets
    if budget:
        parts = [f"- {r['frequency']} 预算 ≤{r['budget']}: 最佳 {r['best_family']}（验证相对变化 {float(r['validation_relative_delta']):+.2%}）；排序 {r['ranking']}" for r in budget]
    else:
        parts = ["- NA（TID 候选回放未完成）"]
    lines.append("### 同等预算下哪种时间表示保留重建效果最好\n\n" + "\n".join(parts))
    lines.append("""### 哪些差异可能来自宽度或额外训练

- A 对独立 road 的差值（`A_minus_independent_road_*`）同时包含：d_model 80 / FFN 160 对 d_model 48 / FFN 96、Value32+NID16+TID16+STID16 的拼接宽度、以及 A 里 week 切片为显式零。不能全部归因于 NID 本身。
- B 对 A 的差值（`B_minus_A`）同时包含：新增 week 参数 32,256 个、共享层继续训练的额外 100 个 epoch，以及新的优化器/学习率周期。本队列没有"A 再续训 100 个 epoch、week 保持为零"的对照，因此该差值不能全部归因于 TID。
- B 对独立 week 的差值（`B_minus_independent_week_*`）还包含继承的 NID 先验与更大的宽度。
- 冻结回放（置零、打乱、替换）在同一 checkpoint、同一验证窗口上做配对比较，不受上述训练差异影响，是判断"是否使用该表"的直接证据。""")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", type=Path, default=None)
    parser.add_argument("--audit-data", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    ops = Path(args.ops) if args.ops else common.ops_dir()
    audit = Path(args.audit_data) if args.audit_data else common.audit_data_root()
    out = REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    state = common.read_json(ops / "state.json", {})
    jobs = {(job["stage"], job["frequency"]): job for job in state.get("jobs", [])}
    runs = collect_runs(jobs)

    metric_rows, delta_rows = paired_tables(runs)
    common.write_csv(out / "paired_metrics.csv", metric_rows)
    common.write_csv(out / "paired_deltas.csv", delta_rows)
    evidence = inheritance_rows(runs)
    common.write_csv(out / "frozen_inheritance_evidence.csv", evidence)
    common.atomic_json(out / "frozen_inheritance_evidence.json", evidence)
    road_summary, week_summary = structure_rows(audit)
    common.write_csv(out / "road_structure_summary.csv", road_summary)
    common.write_csv(out / "week_structure_summary.csv", week_summary)
    continuity, anova, spectrum = week_detail_rows(audit)
    common.write_csv(out / "week_continuity.csv", continuity)
    common.write_csv(out / "week_anova.csv", anova)
    common.write_csv(out / "week_spectrum.csv", spectrum)
    common.write_csv(out / "road_cluster_k_sweep.csv", concat_csv(audit, "road", "cluster_k_sweep.csv"))
    common.write_csv(out / "road_ari_vs_independent.csv", concat_csv(audit, "road", "ari_vs_independent_road.csv"))
    common.write_csv(out / "road_replace_k_sweep.csv", concat_csv(audit, "road_replace", "compression_k_sweep.csv"))
    common.write_csv(out / "road_replace_validation.csv", concat_csv(audit, "road_replace", "validation_metrics.csv"))
    common.write_csv(out / "road_replace_test.csv", concat_csv(audit, "road_replace", "test_metrics.csv"))
    intervention = concat_csv(audit, "frozen", "intervention_validation.csv")
    buckets = concat_csv(audit, "frozen", "intervention_buckets.csv")
    common.write_csv(out / "frozen_intervention_validation.csv", intervention)
    common.write_csv(out / "frozen_intervention_buckets.csv", buckets)
    common.write_csv(out / "tid_replay_validation.csv", concat_csv(audit, "frozen", "replay_validation.csv"))
    common.write_csv(out / "tid_replay_test.csv", concat_csv(audit, "frozen", "replay_test.csv"))
    common.write_csv(out / "tid_static_metrics.csv", concat_csv(audit, "week", "static_metrics.csv"))
    budget = budget_winners(audit)
    common.write_csv(out / "tid_budget_winners.csv", budget)
    compression = compression_rows(audit)
    common.write_csv(out / "compression_budget_comparison.csv", compression)

    manifests = {}
    for frequency in FREQUENCIES:
        manifests[frequency] = {
            "frequency": frequency,
            "runs": {label: {"status": runs[(frequency, label)]["status"],
                             "run_dir": None if runs[(frequency, label)]["dir"] is None else runs[(frequency, label)]["dir"].as_posix()}
                     for label in ("staged_A", "staged_B", "independent_road_ffn96", "independent_week_ffn96",
                                   "independent_road_ffn64", "independent_week_ffn64")},
            "offline": {stage: common.read_json(audit / stage / frequency / "manifest.json", {"status": "not complete"})
                        for stage in ("road", "road_replace", "week", "frozen")},
        }
        common.atomic_json(out / f"chain_manifest_{frequency}.json", manifests[frequency])
    done = sum(1 for (stage, frequency), job in jobs.items() if job.get("train_status") == "completed")
    common.atomic_json(out / "manifest.json", {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ops": ops.as_posix(), "audit_data": audit.as_posix(),
        "training_jobs": len(jobs), "training_completed": done,
        "offline_tasks": {task["task_key"]: task.get("status") for task in state.get("tasks", [])},
        "tables": sorted(path.name for path in out.glob("*.csv")),
        "reference_note": HISTORICAL_NOTE,
    })

    # ---------------- REPORT.md
    lines = ["# MSTT 分阶段 NID → TID（d_model 80，FFN 160）实验报告", "",
             f"自动生成于 {time.strftime('%Y-%m-%d %H:%M:%S')}。未完成的链路或参照一律写为 NA 并给出原因，不做估计。", "",
             "## 1. 完成状态", ""]
    status_rows = []
    for frequency in FREQUENCIES:
        status_rows.append([frequency] + [runs[(frequency, label)]["status"] for label in (
            "staged_A", "staged_B", "independent_road_ffn96", "independent_week_ffn96")] + [
            " / ".join(f"{stage}:{(common.read_json(audit / 'markers' / f'{stage}_{frequency}.done.json', {}) or {}).get('status', '未完成')}"
                       for stage in ("road", "road_replace", "week", "frozen"))])
    lines.append(table(["频率", "A", "B", "独立 road FFN96", "独立 week FFN96", "离线阶段"], status_rows))
    lines += ["", "## 2. 配对指标（流入 MAE，验证选择规则与测试）", "",
              "每行的测试集只用于最终评价；两种最优规则分别列出。B−A、A−独立 road、B−独立 week 为差值，正值表示前者更差。", ""]
    for rule, rule_name, _ in RULES:
        lines += [f"### {rule_name}（`{rule}`）", ""]
        rows = []
        for frequency in FREQUENCIES:
            cells = [frequency]
            for label in ("independent_road_ffn96", "staged_A", "independent_week_ffn96", "staged_B"):
                row = next(r for r in metric_rows if r["frequency"] == frequency and r["rule"] == rule and r["model"] == label)
                cells.append(f"{fmt(row.get('validation_inflow_mae'))} / {fmt(row.get('test_inflow_mae'))}" if row.get("validation_inflow_mae") is not None else f"NA（{row.get('na_reason')}）")
            for comparison in ("B_minus_A", "A_minus_independent_road_ffn96", "B_minus_independent_week_ffn96"):
                row = next(r for r in delta_rows if r["frequency"] == frequency and r["rule"] == rule and r["comparison"] == comparison)
                cells.append(f"{fmt(row.get('validation_delta_inflow_mae'))} / {fmt(row.get('test_delta_inflow_mae'))}" if "validation_delta_inflow_mae" in row else "NA")
            rows.append(cells)
        lines.append(table(["频率", "独立 road (验证/测试)", "A", "独立 week", "B", "B−A", "A−独立 road", "B−独立 week"], rows))
        lines.append("")
    lines += [f"完整的最佳轮次、RMSE、WAPE、五个采样种子的四状态 MAE、FFN64 参照见 `paired_metrics.csv` / `paired_deltas.csv`。{HISTORICAL_NOTE}。", "",
              "## 3. 冻结与继承证据", ""]
    rows = []
    for row in evidence:
        rows.append([row["frequency"], fmt(max((float(v) for v in (row.get("handoff_max_abs_diff") or {}).values()), default=None), 3) if row.get("handoff_max_abs_diff") else "NA",
                     row.get("final_check_status", "NA"),
                     row.get("best_checkpoint.pt_road_max_abs_delta", "NA"), row.get("best_by_loss_checkpoint.pt_road_max_abs_delta", "NA"),
                     row.get("na_reason", "")])
    lines.append(table(["频率", "A/B 首次更新前最大差", "最终检查", "best road max_abs_delta", "best_by_loss road max_abs_delta", "备注"], rows))
    lines += ["", "逐 epoch 的 road 与父表逐元素比较记录在各 B 运行的 `monitoring/identity/` 下；此处只汇总最终检查。", "",
              "## 4. 冻结回放（B，逐表干预）", ""]
    rows = []
    for row in intervention:
        if row["seed"] == "mean" and row["condition"] != "original":
            rows.append([row["frequency"], row["condition"], fmt(row["inflow_mae"]), fmt(row["delta_inflow_mae"]),
                         fmt(row["relative_delta_inflow_mae"], 4), fmt(row["delta_inflow_signed_bias"])])
    lines.append(table(["频率", "条件", "验证流入 MAE", "ΔMAE", "相对变化", "Δ有符号偏差"], rows) if rows else "NA（尚无冻结回放结果）")
    lines += ["", "按小时、训练日道路流量分位、末时间片观测为零/非零的配对 Δ 与样本数见 `frozen_intervention_buckets.csv`。", "",
              "## 5. 道路（NID）结构", ""]
    rows = [[r["frequency"], fmt(r.get("entropy_effective_rank_var"), 2), r.get("dims_95", "NA"), r.get("raw16_geometric_k", "NA"),
             r.get("pca95_geometric_k", "NA"), fmt(r.get("ffn96_linear_cka")), fmt(r.get("ffn96_distance_spearman")), r.get("na_reason", "")] for r in road_summary]
    lines.append(table(["频率", "有效秩", "95% 维数", "几何 K（原始16维）", "几何 K（PCA95 子空间）", "与独立 road CKA", "距离 Spearman", "备注"], rows))
    lines += ["", "聚类坐标：主结果在原始 16 维表行上；PCA95 子空间结果单独记录于 `road_cluster_k_sweep.csv`（`coordinates` 列）。ARI 按 edge_id 对齐，见 `road_ari_vs_independent.csv`。代表替换见 `road_replace_*.csv`。", "",
              "## 6. 周（TID）结构", ""]
    rows = [[r["frequency"], r.get("model", "NA"), fmt(r.get("entropy_effective_rank_var"), 2), fmt(r.get("adjacent_over_shuffled")),
             fmt(r.get("centered_energy_share_day_fundamental")), fmt(r.get("linear_cka_with_B")), r.get("na_reason", "")] for r in week_summary]
    lines.append(table(["频率", "表", "有效秩", "相邻/打乱距离", "日基频能量占比", "与 B 的 CKA", "备注"], rows))
    lines += ["", "B 的 week 自零初始化起步，零初始表没有结构，不把它的有效秩当成已学到的结构；只比较学习后的表，并只用旋转不敏感的统计量。", "",
              "## 7. 时间压缩预算", ""]
    rows = [[r["frequency"], r.get("family", "NA"), r.get("tolerance", "NA"), r.get("cid", "NA"), r.get("effective_params", "NA"),
             fmt(r.get("compression_ratio")), fmt(r.get("validation_relative_delta")), fmt(r.get("test_relative_delta")), r.get("na_reason", "")]
            for r in compression if r.get("family") == "overall" or "na_reason" in r and "family" not in r]
    lines.append(table(["频率", "范围", "容忍度", "锁定候选", "有效参数", "压缩比", "验证相对变化", "测试相对变化", "备注"], rows) if rows else "NA")
    lines += ["", f"完整的每族结果见 `compression_budget_comparison.csv`。{HISTORICAL_NOTE}；历史 FFN96 的 TID 压缩审计目前仍为 pending，对应列已标注。", "",
              "## 8. 回答", ""]
    lines += [block + "\n" for block in answers(delta_rows, intervention, buckets, budget, road_summary)]
    lines += ["## 9. 文件", "", "所有表格在本目录；检查点、表格数组、候选库与回放账本在数据盘 "
              f"`{audit.as_posix()}`。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(out, "mstt_staged_nid_tid_d80_ffn160")
    print(f"[staged-report] wrote {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
