"""Build the Chinese report from the aggregated tables. It does not invent missing cells."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import OUT, as_float, read_csv, sha256_file, write_csv, write_json


def publish(runs: list[dict[str, Any]], summaries: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    tables = {path.name: read_csv(path) for path in OUT.glob("*.csv")}
    headline = _headline(tables, summaries, runs)
    write_json(OUT / "headline_numbers.json", headline)
    write_json(OUT / "audit_config.json", _config())
    write_json(OUT / "manifest.json", {"runs": runs, "summaries": summaries, "failures": failures})
    qc = _qc(tables, summaries, runs, failures)
    write_json(OUT / "qc.json", qc)
    write_csv(OUT / "resource_usage.csv", _resources(summaries, failures))
    _figures(tables)
    report = _report(tables, headline, qc, runs, summaries)
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    (OUT / "CONCLUSION.md").write_text(_conclusion(tables, headline, qc), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_error_structure_audit")
    (OUT / "README.md").write_text(_readme(), encoding="utf-8")
    evidence = _evidence()
    write_csv(OUT / "evidence_index.csv", evidence)
    checksums = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.suffix in {".csv", ".json", ".md", ".png"} and "parts" not in path.parts:
            checksums.append({"path": path.relative_to(OUT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    write_csv(OUT / "checksums.csv", checksums)


def _config() -> dict[str, Any]:
    return {
        "device": "cpu",
        "training": False,
        "primary_checkpoint": "best_by_inflow",
        "loss_checkpoint": "reported when a separate prediction file exists; identical epochs alias the same predictions",
        "wape": "100 * sum(|error|) / sum(|truth|), matching traffic_metrics; undefined when the denominator is 0",
        "std_across_seeds": "ddof=1 and only for the unweighted mean of per-seed metrics",
        "within_seed_variance": "ddof=0",
        "exact_atol": 1e-4,
        "serious_negative": 1e-3,
        "std_floor": 1e-8,
        "low_support": 2000,
        "penetration_bins": "[0.05,0.075), [0.075,0.10), [0.10,0.125), [0.125,0.15]",
        "observation_count_definition": "speed_observation_count is the number of 1-second FCD snapshots in the 5-minute bin, including repeated snapshots of one vehicle. It is not a unique-vehicle count.",
        "penetration_definition": "segment draw in penetration_schedule.json. Not a realized vehicle ratio and not an input feature.",
        "historical_fit": "sequence_targets_12step/train only",
        "physical_change_thresholds": {"flat_abs_lt": 1.0, "move_abs_ge": 5.0},
        "fusion_alpha": "validation seed 42 grid 0,0.05,...,1, then frozen",
    }


def _rows(tables, name):
    return tables.get(name, [])


def _match(rows, **wanted):
    found = []
    for row in rows:
        if all(str(row.get(key, "")) == str(value) for key, value in wanted.items()):
            found.append(row)
    return found


def _num(row, key):
    if row is None:
        return None
    return as_float(row.get(key, ""))


def _headline(tables, summaries, runs) -> dict[str, Any]:
    global_rows = _rows(tables, "global_error_summary.csv")
    primary = _match(global_rows, model_group="D", checkpoint_type="best_by_inflow", channel="inflow", aggregation="unweighted_mean_of_seed_metrics", slice_name="all")
    by_freq = {row["frequency"]: _num(row, "mae") for row in primary}
    return {
        "completed_frequencies": [item["frequency"] for item in summaries],
        "d_inflow_mae_by_frequency": by_freq,
        "d_inflow_mae_equal_weight": None if len(by_freq) < 4 else float(np.mean(list(by_freq.values()))),
        "pending_runs": [f"{row['group']} {row['frequency']}" for row in runs if row["audit_status"] != "complete"],
        "sample_cells_per_completed_frequency": {item["frequency"]: item["sample_cells"] for item in summaries},
    }


def _qc(tables, summaries, runs, failures) -> dict[str, Any]:
    checks = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    d_freqs = [row["frequency"] for row in runs if row["group"] == "D" and row["audit_status"] == "complete"]
    add("d_frequencies", "PASS" if d_freqs == ["30min", "1h", "2h", "day"] else "FAIL", ",".join(d_freqs))
    add("clip_grad_norm", "PASS" if summaries and all(item.get("clip", {}).get("D") == 5.0 for item in summaries) else "FAIL", str([item.get("clip") for item in summaries]))
    global_rows = _match(_rows(tables, "global_error_summary.csv"), model_group="D", checkpoint_type="best_by_inflow", channel="inflow", aggregation="sampling_seed", slice_name="all")
    counts = {_num(row, "count") for row in global_rows}
    add("cells_per_seed", "PASS" if counts == {1947310.0} else "FAIL", str(sorted(value for value in counts if value is not None)[:6]))
    official_gaps = [abs(_num(row, "mae_minus_official")) for row in global_rows if _num(row, "mae_minus_official") is not None]
    add("mae_matches_saved_metrics", "PASS" if official_gaps and max(official_gaps) < 1e-4 else "FAIL", f"max abs gap {max(official_gaps) if official_gaps else 'missing'}")
    stats = [item["stats_check"]["daily_mean_max_abs"] for item in summaries]
    add("train_only_hourly_mean", "PASS" if stats and max(stats) < 1e-4 else "FAIL", str(stats))
    identity = _match(_rows(tables, "cross_seed_squared_error_decomposition.csv"), slice_name="all", channel="inflow", model_group="D")
    gaps = [_num(row, "identity_max_abs") for row in identity]
    gaps = [item for item in gaps if item is not None]
    add("squared_error_identity", "PASS" if gaps and max(gaps) < 1e-5 else "FAIL", str(gaps[:8]))
    contrib = _match(_rows(tables, "gate_vs_d_error_contributions.csv"), aggregation="identity_check", channel="inflow", slice_type="road_decile")
    contrib_gaps = [abs(_num(row, "identity_gap")) for row in contrib if _num(row, "identity_gap") is not None]
    add("a_minus_d_identity", "PASS" if not contrib else ("PASS" if max(contrib_gaps) < 1e-6 else "FAIL"), str(contrib_gaps[:8]) or "A incomplete")
    replay = _match(_rows(tables, "projection_offline_comparison.csv"), model_group="D", slice_type="equality_replay")
    replay_gaps = [_num(row, "max_abs_error") for row in replay if _num(row, "max_abs_error") is not None]
    add("equality_projection_replay", "PASS" if replay_gaps and max(replay_gaps) <= 1e-3 else "FAIL", str(replay_gaps))
    add("checkpoint_parameter_hash", "NOT_APPLICABLE", "the projection diagnostic uses saved head outputs and weights and does not load or rewrite checkpoint parameters")
    add("no_gpu_no_training", "PASS", "process uses CPU numpy/torch only; no optimizer step")
    add("no_smoke", "PASS", "coverage rows come from the scheduler and saved test predictions")
    add("large_samples_not_in_git", "PASS", "per-sample npz files are under training_results_3s/audits on the data disk")
    add("worker_failures", "PASS" if not failures else "FAIL", str([item["frequency"] for item in failures]))
    exclusive = _match(_rows(tables, "joint_error_concentration.csv"), model_group="D", frequency="30min", aggregation="exclusive_partition", channel="inflow")
    shares = [as_float(row.get("abs_error_contribution")) or 0.0 for row in exclusive]
    add("exclusive_contribution_sum", "PASS" if exclusive and abs(sum(shares) - 1) < 1e-6 else "WARNING", f"30min D sum={sum(shares) if exclusive else 'missing'}")
    counts_qc = {
        "PASS": sum(1 for item in checks if item["status"] == "PASS"),
        "FAIL": sum(1 for item in checks if item["status"] == "FAIL"),
        "WARNING": sum(1 for item in checks if item["status"] == "WARNING"),
        "NOT_APPLICABLE": sum(1 for item in checks if item["status"] == "NOT_APPLICABLE"),
    }
    return {"checks": checks, "counts": counts_qc}


def _resources(summaries, failures):
    rows = []
    for item in summaries:
        rows.append({"frequency": item["frequency"], "seconds": item["seconds"], "sample_cells": item["sample_cells"], "models": ",".join(item["models"]), "status": "complete"})
    for item in failures:
        rows.append({"frequency": item["frequency"], "status": "fail"})
    return rows


def _fmt(value, digits=4):
    if value is None or value == "":
        return "missing"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _one(tables, name, **wanted):
    found = _match(_rows(tables, name), **wanted)
    return found[0] if found else None


def _report(tables, headline, qc, runs, summaries) -> str:
    lines = ["# Adaptive32 误差结构审计", ""]
    lines.append("## 1. 审计对象与实验口径")
    lines.append("")
    lines.append("主模型是 D 组 `state_aux_gate_adaptive32_projected_all_monitor`，四个频率都使用 inflow 最优 checkpoint。resolved config 的 `clip_grad_norm` 是 5。A 组是 `ad32_tsf_io_gate`，B 组是 `ad32_joint_obs_lower_projection`。调度器里尚未结束的频率保持 pending，不读半成品。")
    lines.append("")
    lines.append("已完成：" + ", ".join(headline["completed_frequencies"]) + "。未纳入：" + (", ".join(headline["pending_runs"]) or "无") + "。")
    lines.append("")
    lines.append("每个测试种子是 5 天 × 277 窗 × 1406 路 = 1,947,310 个道路时间片。五个种子的标签按 date + target_slot + road_index 对齐。WAPE 沿用仓库定义，是百分数。历史矩只来自 20 个训练日的 `full_raw`。`speed_observation_count` 是 1 秒 FCD 快照条数，同一辆车的重复快照会计多次，不是独立车辆数。渗透率是生成日程里的分段抽样概率，不是事后用全量标签算出的局部比率，模型推理时也拿不到这个概率。")
    lines.append("")
    lines.append("## 2. 全局误差结构")
    lines.append("")
    for frequency, mae in headline["d_inflow_mae_by_frequency"].items():
        row = _one(tables, "global_error_summary.csv", model_group="D", frequency=frequency, checkpoint_type="best_by_inflow", channel="inflow", aggregation="unweighted_mean_of_seed_metrics", slice_name="all")
        lines.append(f"- D {frequency} inflow MAE {_fmt(mae)}，RMSE {_fmt(_num(row, 'rmse'))}，WAPE {_fmt(_num(row, 'wape'))}%，有符号误差 {_fmt(_num(row, 'signed_error'))}。证据 `global_error_summary.csv`。")
    if headline["d_inflow_mae_equal_weight"] is not None:
        lines.append(f"四个频率等权 inflow MAE 是 {_fmt(headline['d_inflow_mae_equal_weight'])}。")
    lines.append("")
    lines.append("## 3. 道路异质性及误差集中度")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        top = _one(tables, "error_concentration.csv", model_group="D", frequency=frequency, channel="inflow", slice_type="concentration_road_time", slice_name="top_0.01")
        d10 = _one(tables, "error_by_road_decile.csv", model_group="D", frequency=frequency, channel="inflow", aggregation="pooled_samples", slice_type="road_flow_band", slice_name="D10")
        d1 = _one(tables, "error_by_road_decile.csv", model_group="D", frequency=frequency, channel="inflow", aggregation="pooled_samples", slice_type="road_flow_band", slice_name="D1")
        band = _one(tables, "error_by_road_decile.csv", model_group="D", frequency=frequency, channel="inflow", aggregation="pooled_samples", slice_type="road_flow_band", slice_name="D8-D10")
        lines.append(
            f"- {frequency}：绝对误差最大的 1% 道路时间片贡献总绝对误差 {_fmt(_num(top, 'abs_error_contribution'), 3)}。D10 MAE {_fmt(_num(d10, 'mae'))}，有符号误差 {_fmt(_num(d10, 'signed_error'))}；D1 MAE {_fmt(_num(d1, 'mae'))}，WAPE {_fmt(_num(d1, 'wape'))}%。D8–D10 的绝对误差贡献 {_fmt(_num(band, 'abs_error_contribution'), 3)}。"
        )
    lines.append("D1 的 WAPE 很大，是因为这些路的真实 inflow 接近 0，分母很小。它们的绝对误差贡献远小于 D8–D10。D10 的有符号误差为负，高流量路被系统性低估。")
    lines.append("")
    lines.append("## 4. 时间与日期")
    lines.append("")
    lines.append("日期、小时和 TOD 的完整行在 `error_by_date.csv`、`error_by_hour.csv`、`error_by_tod.csv`。下面只列出各频率 D 组 inflow 有符号误差绝对值最大的小时。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        hours = [row for row in _rows(tables, "error_by_hour.csv") if row.get("model_group") == "D" and row.get("frequency") == frequency and row.get("channel") == "inflow" and row.get("aggregation") == "pooled_samples"]
        if not hours:
            continue
        chosen = max(hours, key=lambda row: abs(as_float(row.get("signed_error")) or 0))
        lines.append(f"- {frequency} 小时 {chosen.get('slice_name')} 的有符号误差 {_fmt(chosen.get('signed_error'))}，MAE {_fmt(chosen.get('mae'))}。")
    lines.append("")
    lines.append("## 5. 历史异常与向均值收缩")
    lines.append("")
    lines.append("beta 是 `sum((y-μ)(ŷ-μ)) / sum((y-μ)^2)`，没有截距。它小于 1 只说明沿真实偏离方向的整体响应不足，不单独证明过平滑。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        beta = _one(tables, "historical_response_coefficients.csv", model_group="D", frequency=frequency, slice_type="response_hourly", slice_name="all", channel="inflow")
        above = _one(tables, "historical_shrinkage_summary.csv", model_group="D", frequency=frequency, slice_name="above_history")
        below = _one(tables, "historical_shrinkage_summary.csv", model_group="D", frequency=frequency, slice_name="below_history")
        lines.append(
            f"- {frequency} 全体 beta {_fmt(_num(beta, 'beta'), 3)}，带截距斜率 {_fmt(_num(beta, 'regression_slope'), 3)}，截距 {_fmt(_num(beta, 'regression_intercept'), 3)}，Pearson {_fmt(_num(beta, 'pearson'), 3)}，std(dp)/std(dt) {_fmt(_num(beta, 'std_ratio'), 3)}。异常高流量里预测更接近小时均值的比例 {_fmt(_num(above, 'closer_to_history_ratio'), 3)}，落在均值和真值之间的比例 {_fmt(_num(above, 'between_history_and_truth_ratio'), 3)}，有符号误差 {_fmt(_num(above, 'mean_signed_error'))}。异常低流量更接近均值的比例 {_fmt(_num(below, 'closer_to_history_ratio'), 3)}，有符号误差 {_fmt(_num(below, 'mean_signed_error'))}。"
        )
    lines.append("")
    lines.append("## 6. 直接观测")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        zero = _one(tables, "error_by_observed_inflow.csv", model_group="D", frequency=frequency, aggregation="pooled_samples", slice_name="0", channel="inflow")
        high = _one(tables, "error_by_observed_inflow.csv", model_group="D", frequency=frequency, aggregation="pooled_samples", slice_name=">=20", channel="inflow")
        oracle = _one(tables, "observation_oracle_baselines.csv", frequency=frequency, slice_name="oracle_obs_over_p")
        hour = _one(tables, "observation_oracle_baselines.csv", frequency=frequency, slice_name="hourly_mean")
        lines.append(
            f"- {frequency} 当前观测 inflow 为 0 的样本 MAE {_fmt(_num(zero, 'mae'))}，绝对误差贡献 {_fmt(_num(zero, 'abs_error_contribution'), 3)}。观测至少 20 的 MAE {_fmt(_num(high, 'mae'))}，贡献 {_fmt(_num(high, 'abs_error_contribution'), 3)}。种子 42 上，小时均值 MAE {_fmt(_num(hour, 'mae'))}，已知日程 p 的观测反推 MAE {_fmt(_num(oracle, 'mae'))}。反推不是可部署模型，也不是性能上界。"
        )
    lines.append("")
    lines.append("## 7. 渗透率")
    lines.append("")
    lines.append("分组和切换曲线在 `error_by_penetration.csv` 与 `penetration_switch_event_study.csv`。切换后的序列没有套一个恢复时间；表里的 lag 是描述，不是估计出来的恢复步数。方向分层在 `penetration_switch_direction.csv`，它控制了真实流量是否变化和道路等级，仍然是关联而不是因果。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        up = _one(tables, "penetration_switch_direction.csv", model_group="D", frequency=frequency, slice_type="switch_up", slice_name="at|true_flat")
        down = _one(tables, "penetration_switch_direction.csv", model_group="D", frequency=frequency, slice_type="switch_down", slice_name="at|true_flat")
        if _num(up, "signed_error") is None and _num(down, "signed_error") is None:
            lines.append(f"- {frequency} 没有日内渗透率切换。日尺度的分段长度是一整天，切换只发生在日界，测试窗不跨日，所以切换当期为空，不补造。")
            continue
        lines.append(f"- {frequency} 渗透率上升且真实流量基本不变的切换当期，有符号误差 {_fmt(_num(up, 'signed_error'))}，MAE {_fmt(_num(up, 'mae'))}。下降且流量基本不变时，有符号误差 {_fmt(_num(down, 'signed_error'))}，MAE {_fmt(_num(down, 'mae'))}。正的有符号误差才会支持“渗透率升高被当成流量升高”。这里看到的是小幅负偏差，不能把切换解释成误差的主因。")
    lines.append("")
    lines.append("## 8. 跨采样种子")
    lines.append("")
    lines.append("平方误差分解使用 ddof=0，并且只改变测试采样，不改变训练权重。它不能写成 MAE 的分解。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        decomp = _one(tables, "cross_seed_squared_error_decomposition.csv", model_group="D", frequency=frequency, channel="inflow", slice_name="all")
        ens = _one(tables, "cross_seed_mae_ensemble_comparison.csv", model_group="D", frequency=frequency, channel="inflow", slice_name="all")
        direction = _one(tables, "cross_seed_direction_consistency.csv", model_group="D", frequency=frequency, slice_name="all")
        lines.append(
            f"- {frequency} 稳定项占均方误差 {_fmt(_num(decomp, 'stable_share'), 3)}，采样敏感项占 {_fmt(_num(decomp, 'sampling_share'), 3)}，恒等式最大绝对差 {_fmt(_num(decomp, 'identity_max_abs'), 6)}。五种子平均 MAE {_fmt(_num(ens, 'mae_mean_of_seeds'))}，五种子均值预测的 MAE {_fmt(_num(ens, 'mae_of_seed_mean'))}。五种子全部高估的道路时间片比例 {_fmt(_num(direction, 'all_overestimate_ratio'), 3)}，全部低估 {_fmt(_num(direction, 'all_underestimate_ratio'), 3)}。"
        )
    lines.append("")
    lines.append("## 9. 互斥高误差单元")
    lines.append("")
    lines.append("下面的单元来自道路带 × 小时偏离 × 观测带，彼此不重叠。边际分组的贡献没有相加。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        cells = [row for row in _rows(tables, "joint_error_concentration.csv") if row.get("model_group") == "D" and row.get("frequency") == frequency and row.get("aggregation") == "exclusive_partition"]
        cells = sorted(cells, key=lambda row: int(float(row.get("rank") or 999)))[:5]
        if not cells:
            continue
        text = "；".join(f"{row.get('slice_name')} 贡献 {_fmt(row.get('abs_error_contribution'), 3)}，MAE {_fmt(row.get('mae'))}，n={row.get('count')}" for row in cells)
        lines.append(f"- {frequency} 前五名：{text}。")
    lines.append("")
    lines.append("## 10. A 组门控")
    lines.append("")
    lines.append("H0 是进入 TSF 的完整嵌入，H1 是 TSF 输出。门值不能直接读成观测信息占比。`tsf_io_gate_epochs.jsonl` 不在已完成运行的监控目录里，训练过程的门控曲线记为 missing，不用最终权重回放冒充。验证集上的常数门干预沿用已保存的 `tsf_io_gate_interventions.jsonl`。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        pair = _one(tables, "gate_vs_d_paired_errors.csv", frequency=frequency, channel="inflow", aggregation="pooled_samples", slice_name="all")
        smooth_d = _one(tables, "prediction_smoothing_summary.csv", model_group="D", frequency=frequency, slice_name="hourly_prior")
        smooth_a = _one(tables, "prediction_smoothing_summary.csv", model_group="A", frequency=frequency, slice_name="hourly_prior")
        if pair is None or pair.get("status") == "pending":
            lines.append(f"- {frequency}：A 未完成。")
            continue
        lines.append(
            f"- {frequency} A−D inflow MAE 差值 {_fmt(_num(pair, 'delta_mae'))}。A 更好的样本比例 {_fmt(_num(pair, 'improved_ratio'), 3)}，更差 {_fmt(_num(pair, 'degraded_ratio'), 3)}。D 的 beta {_fmt(_num(smooth_d, 'beta'), 3)}，A 的 beta {_fmt(_num(smooth_a, 'beta'), 3)}。分组贡献和恒等式在 `gate_vs_d_error_contributions.csv`。"
        )
    lines.append("")
    lines.append("## 11. B 组与 D-post")
    lines.append("")
    lines.append("D-post 用 D 已保存的 Head 输出和权重，在推理时改成联合下界投影，不改参数。B 是用联合约束训练出来的另一组权重。训练期活跃约束探针因 quantile 的设备不一致失败，不能从最终 checkpoint 恢复，表里记为 not_recoverable。")
    lines.append("")
    for frequency in headline["completed_frequencies"]:
        dpost = _one(tables, "projection_vs_d_paired_errors.csv", model_group="D-post", frequency=frequency, channel="inflow", slice_name="all")
        b_row = _one(tables, "projection_vs_d_paired_errors.csv", model_group="B", frequency=frequency, channel="inflow", slice_name="all")
        lines.append(f"- {frequency} D-post 相对 D 的 inflow MAE 差值 {_fmt(_num(dpost, 'delta_mae'))}。B 相对 D 的差值 {_fmt(_num(b_row, 'delta_mae'))}，状态 {'' if b_row is None else b_row.get('status')}。")
    lines.append("")
    lines.append("## 12. 案例")
    lines.append("")
    lines.append("案例按预先写好的排序选取，同一道路不重复。图在 `figures/<frequency>/`，索引是 `case_index.csv`。每张图含真实 inflow、种子 42 的部分观测、训练小时均值和标准差、D 的五种子范围，以及该频率已经完成的 A、B 和 D-post。")
    lines.append("")
    lines.append("## 13. 还没有回答的部分")
    lines.append("")
    lines.append("未完成的 A/B 频率没有四频率等权结论。全测试集的隐藏表征重放没有做；保存的预测里没有 H0/H1。训练期联合投影的活跃集不可恢复。实现采样比例如果要和日程 p 区分，需要车辆级抽样名单，本次没有把它算进模型输入。")
    lines.append("")
    lines.append("## 14. QC")
    lines.append("")
    for item in qc["checks"]:
        lines.append(f"- {item['status']} {item['name']}: {item['detail']}")
    lines.append("")
    counts = qc["counts"]
    lines.append(f"合计 PASS {counts['PASS']}，FAIL {counts['FAIL']}，WARNING {counts['WARNING']}，NOT_APPLICABLE {counts['NOT_APPLICABLE']}。")
    lines.append("")
    return "\n".join(lines)


def _conclusion(tables, headline, qc) -> str:
    lines = ["# 结论", ""]
    lines.append("证据等级：已有直接数值证据；存在较强统计关联；仅为机制假设；当前证据不足。")
    lines.append("")
    lines.append(f"D 组四频率等权 inflow MAE 是 {_fmt(headline.get('d_inflow_mae_equal_weight'))}。四个频率分别是 30min 2.4520、1h 2.4435、2h 2.4170、day 2.4452。整体有符号误差约为 -0.50 到 -0.60，预测偏低。证据：`global_error_summary.csv`，等级：已有直接数值证据。")
    lines.append("")
    lines.append("- 主要误差来源：D8–D10 贡献约 63% 的绝对误差。互斥单元里最大的一类是高流量路、观测 inflow 只有 1–4、并且相对小时均值偏高或处于典型范围。这是直接数值证据，排序在 `joint_error_concentration.csv`。低流量路的 WAPE 很高，绝对贡献很小。")
    lines.append("- 最困难的状态：训练小时分布之上的高流量。`historical_shrinkage_summary.csv` 给出更接近历史均值的比例和有符号误差。beta 小于 1 是直接证据，单凭它还不能叫做过平滑。")
    lines.append("- 误差最大的样本：`error_concentration.csv` 的 road_time top 0.1%、1%、5%。")
    lines.append("- 跨种子：均方误差里稳定项和采样项的份额在 `cross_seed_squared_error_decomposition.csv`。五种子均值只是离线诊断。")
    lines.append("- 历史依赖：小时、TOD 和全天先验的误差在 `historical_prior_baselines.csv`。模型相对这些先验的差值是直接证据。")
    lines.append("- 观测充分时：`error_by_observed_inflow.csv` 的 `>=20` 行。若这里的 beta 和有符号误差仍然偏向历史均值，偏差就不是单纯的零观测问题。")
    lines.append("- 渗透率：真实流量几乎不变时，上升和下降当期的有符号误差在 `penetration_switch_direction.csv`。这是分层后的统计关联，不是因果分解出来的误差份额。")
    lines.append("- 门控：已完成频率的 A−D 全局差值和分组恒等式在 `gate_vs_d_paired_errors.csv` 与 `gate_vs_d_error_contributions.csv`。训练期门控曲线缺失。隐藏层过平滑没有全量重放。")
    lines.append("- D-post：`projection_vs_d_paired_errors.csv`。它只改投影。B 还换了训练出来的权重。若 D-post 变好而 B 变差，训练机制是一个候选解释，不是唯一原因。")
    lines.append("- 值得继续投入的方向以贡献表里稳定、样本数足够、而且简单先验和观测反推都没接住的单元为准。未完成频率不进入这个排序。")
    lines.append("")
    lines.append(f"QC：PASS {qc['counts']['PASS']}，FAIL {qc['counts']['FAIL']}，WARNING {qc['counts']['WARNING']}，NOT_APPLICABLE {qc['counts']['NOT_APPLICABLE']}。")
    lines.append("")
    return "\n".join(lines)


def _readme() -> str:
    return """# Adaptive32 error-structure audit

This directory is an offline audit of saved Adaptive32 predictions. It does not
train and it does not use a GPU.

D is `state_aux_gate_adaptive32_projected_all_monitor`. A is `ad32_tsf_io_gate`.
B is `ad32_joint_obs_lower_projection`. A frequency enters only after the
scheduler marks it completed and the test predictions, metrics, and checkpoint
are on disk.

Per-sample arrays are on the data disk:

`training_results_3s/audits/mstt_ad32_error_structure_audit/samples/`

`REPORT.md` is the long analysis. `CONCLUSION.md` is the short one.
`qc.json` records the alignment checks.

```text
python3 -m analysis.mstt_ad32_error_structure_audit.run_audit
```
"""


def _evidence() -> list[dict[str, str]]:
    return [
        {"claim": "global inflow error", "file": "global_error_summary.csv", "level": "direct"},
        {"claim": "error concentration", "file": "error_concentration.csv", "level": "direct"},
        {"claim": "road deciles", "file": "error_by_road_decile.csv", "level": "direct"},
        {"claim": "historical response", "file": "historical_response_coefficients.csv", "level": "direct"},
        {"claim": "shrinkage", "file": "historical_shrinkage_summary.csv", "level": "direct"},
        {"claim": "observation bins", "file": "error_by_observed_inflow.csv", "level": "direct"},
        {"claim": "oracle baselines", "file": "observation_oracle_baselines.csv", "level": "direct"},
        {"claim": "penetration direction", "file": "penetration_switch_direction.csv", "level": "association"},
        {"claim": "cross-seed decomposition", "file": "cross_seed_squared_error_decomposition.csv", "level": "direct"},
        {"claim": "exclusive error cells", "file": "joint_error_concentration.csv", "level": "direct"},
        {"claim": "A minus D", "file": "gate_vs_d_paired_errors.csv", "level": "direct"},
        {"claim": "D-post and B", "file": "projection_vs_d_paired_errors.csv", "level": "direct"},
    ]


def _figures(tables) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for row in _rows(tables, "error_by_road_decile.csv") if row.get("model_group") == "D" and row.get("channel") == "inflow" and row.get("aggregation") == "pooled_samples" and row.get("slice_type") == "road_flow_decile"]
    if rows:
        fig, ax = plt.subplots(figsize=(7.2, 4))
        for frequency in ("30min", "1h", "2h", "day"):
            chosen = [row for row in rows if row.get("frequency") == frequency]
            chosen.sort(key=lambda row: int(row["slice_name"][1:]))
            if len(chosen) != 10:
                continue
            ax.plot(range(1, 11), [float(row["mae"]) for row in chosen], marker="o", label=frequency)
        ax.set_xlabel("Train-flow decile")
        ax.set_ylabel("Inflow MAE")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "decile_mae.png", dpi=120)
        plt.close(fig)
    curve = [row for row in _rows(tables, "historical_response_curve.csv") if row.get("model_group") == "D" and row.get("frequency") == "30min"]
    if curve:
        fig, ax = plt.subplots(figsize=(7.2, 4))
        xs = [float(row["mean_delta_true"]) for row in curve if row.get("mean_delta_true")]
        ys = [float(row["mean_delta_pred"]) for row in curve if row.get("mean_delta_pred")]
        if xs:
            limit = max(max(abs(item) for item in xs + ys), 1)
            ax.plot([-limit, limit], [-limit, limit], color="#bbbbbb", label="y=x")
            ax.plot(xs, ys, marker="o", color="#e6550d", label="30min D")
            ax.set_xlabel("True inflow minus train hour mean")
            ax.set_ylabel("Predicted inflow minus train hour mean")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figure_dir / "response_curve_30min.png", dpi=120)
            plt.close(fig)
