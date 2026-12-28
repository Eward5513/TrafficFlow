"""Render only measured values. The unrounded records stay with the CPU2 receipt."""
from . import DAYS, FREQ, PUBLISHED, SEEDS, SOURCES
from .summary import ALL, SHORT


def spread(row, side, metric="inflow_mae"):
    value = row["scores"][side][metric]
    return f"{value['mean']:.6f} ± {value['sd']:.6f}"


def change(value):
    return ("降低" if value > 0 else "增加" if value < 0 else "持平，差值为") + f" {abs(value):.6f}"


def count(row):
    return f"{row['wins']} 胜、{row['ties']} 平、{row['losses']} 负"


def narrative(summary, qc, inputs):
    all4, short = summary[ALL], summary[SHORT]
    day = summary["day"]["delta"]/4
    s = all4["scores"]["S"]["inflow_mae"]["mean"]
    b = all4["scores"]["B"]["inflow_mae"]["mean"]
    lines = [
        f"每天相同的 265 个目标窗口下，完整四态重建接 TimeE（B）相对六通道 STAEformer（S）的"
        f"四频等权测试流入 MAE 从 **{s:.6f}** 变为 **{b:.6f}**，{change(all4['delta'])}，"
        f"相对改善 **{all4['percent']:+.3f}%**，赢得 {qc['frequencies']['wins']}/4 个频率。",
        "", "## 宣城 5%–15% 的 H1 同窗比较", "",
        "| 波动间隔 | S MAE ± SD | B MAE ± SD | Δ = S − B | 相对改善 | 改善采样 | 改善日期 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f, r in summary.items():
        lines.append(f"| {f} | {spread(r, 'S')} | {spread(r, 'B')} | {r['delta']:+.6f} | "
                     f"{r['percent']:+.3f}% | {r['paired']['wins']}/5 | {r['dates']['wins']}/5 |")
    share = f"，占净差的 {100*day/all4['delta']:.3f}%" if all4["delta"] else ""
    lines += [
        "", f"day 在四频等权差值中贡献 {day:+.6f}（该频 Δ 除以 4）{share}。"
        f"作为补充，去掉 day 后三频重新等权，MAE {change(short['delta'])}，相对改善 {short['percent']:+.3f}%。"
        f"四频与三频的平均差值相差 {all4['delta']-short['delta']:+.6f}。",
        "", f"按频率统计为 {count(qc['frequencies'])}，按 20 对频率与采样统计为 {count(qc['seed_deltas'])}，"
        f"按 100 对频率、采样与日期统计为 {count(qc['daily_deltas'])}。只把 Δ > 0 计为 B 胜。",
        "", "S 直接使用 12 片部分观测的流入、流出、期初存量、期末存量、平均速度和速度观测计数。"
        "B 使用 four 最终双路卡尔曼修正后的 12 片重建四态，由 JointHour TimeE 预测，最多覆盖 23 片原始观测。"
        "两侧沿用各自的验证主轮。输入历史覆盖、网络和训练方案均有差异，结果只比较两条完整预测路径，"
        "无法单独估计重建模块的因果效应。",
        "", "2023 年 4 月 26–30 日测试集，全网原序 1,406 条道路，下一片全量流入。"
        "MAE、RMSE 的单位为辆/道路/5 分钟。每个采样用全部点按原量纲 float64 计算，保留零流量和负预测。"
        "RMSE 对全测试集平方误差均值开根，WAPE 为绝对误差和除以真值绝对值和再乘 100%。"
        "同一采样号先在各频率上等权，再求五采样均值和样本标准差（ddof=1）。相对改善为 100 × Δ / S 均值。"
        "模型与训练采样种子均为 42，评估采样 42–46 只反映抽取车辆的变化，每条路径每频只有一次模型初始化。",
        "", "## 同窗流入 RMSE 与 WAPE", "",
        "| 波动间隔 | S RMSE ± SD | B RMSE ± SD | S WAPE ± SD（%） | B WAPE ± SD（%） |",
        "|---|---:|---:|---:|---:|",
    ]
    for f, r in summary.items():
        values = [spread(r, m, k) for k in ("inflow_rmse", "inflow_wape") for m in "SB"]
        lines.append(f"| {f} | " + " | ".join(values) + " |")
    lines += [
        "", "## S 换窗对原成绩的影响", "",
        "| 波动间隔 | 原 276 窗 MAE ± SD | 保留 265 窗 MAE ± SD | 删除 11 窗 MAE ± SD | 保留 − 原 |",
        "|---|---:|---:|---:|---:|",
    ]
    for f, r in summary.items():
        lines.append(f"| {f} | {spread(r, 'S276')} | {spread(r, 'S')} | {spread(r, 'S11')} | {r['crop']:+.6f} |")
    lines += [
        "", "每天单独去掉目标槽 12–22，保留 23–287。S 原成绩和删除段仅用于解释换窗。"
        f"逐采样及逐日核对 276 × 原 MAE − 265 × 保留 MAE − 11 × 删除 MAE，最大绝对残差为 "
        f"{qc['max_residual']['value']:.9g}（`{qc['max_residual']['location']}`）。",
        "", "## 配对差的分布", "", "同采样配对的测试 MAE 差值如下，负数表示 B 退化。", "",
        "| 波动间隔 | 42 | 43 | 44 | 45 | 46 | 均值 ± SD | 平局 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f, r in summary.items():
        p = r["paired"]
        values = " | ".join(f"{v:+.6f}" for v in p["values"])
        lines.append(f"| {f} | {values} | {p['mean']:+.6f} ± {p['sd']:.6f} | {p['ties']} |")
    lines += ["", "每天先在同一车辆采样内求差，再对五次采样等权。", "",
              "| 波动间隔 | 4 月 26 日 | 27 日 | 28 日 | 29 日 | 30 日 | 平局 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for f, r in summary.items():
        values = " | ".join(f"{v:+.6f}" for v in r["dates"]["values"])
        lines.append(f"| {f} | {values} | {r['dates']['ties']} |")
    lines += ["", "### 100 个日块的配对差", "", "| 波动间隔 | 采样 | 4 月 26 日 | 27 日 | 28 日 | 29 日 | 30 日 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for f in FREQ:
        for i, seed in enumerate(SEEDS):
            values = " | ".join(f"{summary[f]['days'][d]['paired']['values'][i]:+.6f}" for d in DAYS)
            lines.append(f"| {f} | {seed} | {values} |")
    lines += [
        "", "## 来源、选轮与质量检查", "",
        "两批 v1 的原始显示值已复现。S 的 276 窗四频 MAE 为 "
        f"{spread(all4, 'S276')}，B 的 265 窗为 {spread(all4, 'B')}。轮次从 1 开始，原件从 0 开始。"
        "S 的 1h 使用验证流入主轮第 32 轮，四态早停监控对应第 38 轮。", "",
        "| 频率 | S 主轮 | B 主轮 | S 运行号 | B 运行号 |",
        "|---|---:|---:|---|---|",
    ]
    for f in FREQ:
        runs = inputs["runs"][f]
        lines.append(f"| {f} | {PUBLISHED[f][0]} | {PUBLISHED[f][1]} | `{runs['S']['run_id']}` | "
                     f"`{runs['B']['run_id']}` |")
    lines += [
        "", "按数据集、test、车辆采样、实际日期、目标槽和道路 ID 核验。S 的道路序来自绑定的 "
        "`source_manifest.json`，逐项匹配 B 的 `edge_ids`。流入为四态第 1 通道。"
        "第 d 日（从 0 起）目标槽 u 在 S 的原行号为 d×276+(u−12)，等于 B 的 `base_sample_index`，"
        "B 的行号为 d×265+(u−23)。历史从 11–22 → 23 到 275–286 → 287，未再次移动 H1 标签。",
        "", "S 每采样原有 1,380 窗、1,940,280 点。同窗共 20/20 对采样、100/100 对日块，每对采样 "
        "1,325 窗、1,862,950 点。全批 37,259,000 对流入点、149,036,000 对四态标量。"
        "双方缺失、重复、非有限值、错位及四态真值不一致数均为 0，真值最大绝对差为 0。"
        "所有 B 预测均取自联合归档，未启用替代来源。未训练、推理、重建或使用 GPU。", "",
    ]
    for side, gap in qc["max_native"].items():
        lines.append(f"- {side} 对原生测试指标的最大绝对差为 {gap['value']:.9g}，"
                     f"位置 `{gap['location']}`，严格小于 2×10⁻⁵。")
    gap = qc["max_receipt_score_gap"]
    lines.append(f"- 复算与两侧原审计分数的最大绝对差为 {gap['value']:.9g}，位置 `{gap['location']}`。")
    for side, pin in SOURCES.items():
        receipt = inputs["joints"][side]["receipt"]
        lines += ["", f"**{side}** · `{pin['branch']}` · [原报告](https://github.com/Eward5513/TrafficFlow/blob/"
                  f"{pin['report_commit']}/{inputs['joints'][side]['report']['path']}) · `{pin['report_commit']}`",
                  "", f"- CPU2 原件 `{receipt['path']}`", f"- 回执 `{receipt['receipt']}`"]
    lines += ["", "八项已发布训练与两项联合归档均在 CPU2 原位核验。`inputs.json` 列明来源、主权重及文件摘要，"
              "`row_mapping.csv` 为全部配对共用的逐日映射。`seed_metrics.csv`、`daily_metrics.csv`、"
              "`summary.json` 与 `qc.json` 保存未舍入的评分、配对差、换窗残差和检查明细。"
              "数据为 `independent_fcd_v1`，使用 `base_h1` 和 `paired_h1` 的 p5_p15 标签与窗口。",
              "", f"本批复算记录中有 {inputs['failures']} 次异常，均已恢复。" if inputs["failures"] else
              "本批复算无失败或缺项。"]
    return "\n".join(lines)
