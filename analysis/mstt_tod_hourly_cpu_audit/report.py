"""Chinese report, figures and manifest. Every quoted number is read from ``tables/``."""

from __future__ import annotations

import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.mstt_tod_hourly_cpu_audit import common as C

TABLES = C.OUT / "tables"
FIGS = C.OUT / "figures"
ORDER = ["Native5", "Block10", "Block15", "Block30", "Block60", "Block120", "Block240", "DayMean"]
MINUTES = {"Native5": 5, "Block10": 10, "Block15": 15, "Block30": 30, "Block60": 60, "Block120": 120,
           "Block240": 240, "DayMean": 1440, "Interp60": 60}


def _read(name: str) -> pd.DataFrame:
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _num(value, digits=3, sign=False) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def _md(df: pd.DataFrame, digits=3, signed=()) -> str:
    if df.empty:
        return "(空)"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.astype(object).iterrows():
        cells = []
        for col in cols:
            value = row[col]
            if isinstance(value, (float, np.floating)) and not isinstance(value, (bool, np.bool_)):
                cells.append(_num(float(value), digits, sign=col in signed))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _judge(summary, freqs) -> str:
    """Validation decides the recommendation; test only confirms it."""
    labels = []
    for calendar in ("O", "H"):
        val = summary[(summary.frequency.isin(freqs)) & (summary.split == "validation") & (summary.calendar == calendar) & (summary.condition == "Block60")]
        test = summary[(summary.frequency.isin(freqs)) & (summary.split == "test") & (summary.calendar == calendar) & (summary.condition == "Block60")]
        if val.empty or test.empty:
            return "证据不足"
        val_better = bool((val["delta"] < -0.01).all())
        val_worse = bool((val["delta"] > 0.01).all())
        test_opposes = bool(((val["delta"].mean() < 0) and (test["delta"] > 0.01).any()) or ((val["delta"].mean() > 0) and (test["delta"] < -0.01).any()))
        if val_better and not test_opposes:
            labels.append("hour")
        elif val_worse and not test_opposes:
            labels.append("fine")
        else:
            labels.append("unclear")
    if labels == ["hour", "hour"]:
        return "建议重训小时级"
    if labels == ["fine", "fine"]:
        return "倾向保留更细粒度"
    return "证据不足"


def _figures(summary, stratum) -> list[str]:
    FIGS.mkdir(exist_ok=True)
    names = []
    if not summary.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for ax, split in zip(axes, ("validation", "test")):
            for freq in C.FREQS:
                rows = summary[(summary.split == split) & (summary.calendar == "O") & (summary.frequency == freq) & (summary.condition.isin(ORDER))]
                if rows.empty:
                    continue
                ys = [rows[rows.condition == name]["delta"].mean() if name in set(rows.condition) else np.nan for name in ORDER]
                ax.plot([MINUTES[n] for n in ORDER], ys, marker="o", label=freq)
            ax.set_xscale("log")
            ax.set_xlabel("shared block (minutes)")
            ax.set_title(f"O calendar, {split}")
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("MAE(block) − MAE(Native5)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGS / "fig1_granularity.png", dpi=130)
        plt.close(fig)
        names.append("fig1_granularity.png")
        fig, ax = plt.subplots(figsize=(7, 4))
        for split, style in (("validation", "-"), ("test", "--")):
            for calendar, color in (("O", "#2b6cb0"), ("H", "#c05621")):
                xs, ys = [], []
                for lam, cond in ((0, "Block60"), (0.25, "Residual60_0.25"), (0.5, "Residual60_0.50"), (0.75, "Residual60_0.75"), (1, "Native5")):
                    rows = summary[(summary.split == split) & (summary.calendar == calendar) & (summary.condition == cond)]
                    if rows.empty or calendar == "H":
                        continue
                    xs.append(lam)
                    ys.append(rows["delta"].mean())
                if xs:
                    ax.plot(xs, ys, style, color=color, marker="o", label=f"O {split}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("λ in hour mean + λ × within-hour residual")
        ax.set_ylabel("MAE − MAE(Native5), mean of 8 runs")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "fig2_residual_lambda.png", dpi=130)
        plt.close(fig)
        names.append("fig2_residual_lambda.png")
    if not stratum.empty:
        phase = stratum[(stratum.stratum == "phase") & (stratum.condition == "Block60") & (stratum.reference == "Native5") & (stratum.calendar == "O") & (stratum.split == "test")]
        if not phase.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            for freq in C.FREQS:
                rows = phase[phase.frequency == freq].sort_values("level")
                ax.plot(range(len(rows)), rows["delta"], marker="o", label=freq)
            ax.set_xticks(range(12))
            ax.set_xticklabels([f"{i * 5:02d}" for i in range(12)])
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("minute inside the hour of the target slot")
            ax.set_ylabel("Block60 − Native5, test, O")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(FIGS / "fig3_within_hour.png", dpi=130)
            plt.close(fig)
            names.append("fig3_within_hour.png")
    return names


def _answer(summary, data_date, full_res, partial) -> list[str]:
    lines = []
    if summary.empty:
        return ["回放表还没有生成。"]
    for calendar, title in (("O", "原始七天 DOW"), ("H", "官方工作日/休息日")):
        bits = []
        for split in ("validation", "test"):
            rows = summary[(summary.calendar == calendar) & (summary.split == split) & (summary.condition == "Block60")]
            bits.append(f"{split} 八个运行平均 {_num(rows['delta'].mean(), 3, True)}（范围 {_num(rows['delta'].min(), 3, True)} … {_num(rows['delta'].max(), 3, True)}，{int((rows['delta'] < 0).sum())}/8 为负）")
        lines.append(f"- **Block60 − Native5，{title}**：{'；'.join(bits)}。负值是小时共享比五分钟原表更好。")
    interp = summary[(summary.calendar == "O") & (summary.condition.isin(["Block60", "Interp60"]))]
    bits = []
    for split in ("validation", "test"):
        block = interp[(interp.split == split) & (interp.condition == "Block60")]["delta"].mean()
        smooth = interp[(interp.split == split) & (interp.condition == "Interp60")]["delta"].mean()
        bits.append(f"{split}：硬分箱 {_num(block, 3, True)}，插值 {_num(smooth, 3, True)}，插值减硬分箱 {_num(smooth - block, 3, True)}")
    lines.append("- **整点跳变**：O 日历八个运行平均，" + "；".join(bits) + "。插值使用和 Block60 相同的 24 个锚点；它比硬分箱更接近 Native5，说明损失里有整点不连续的成分，但没有单独证明存在稳定的小时内趋势。")
    lam = []
    for split in ("validation", "test"):
        vals = []
        for name in ("Block60", "Residual60_0.25", "Residual60_0.50", "Residual60_0.75", "Native5"):
            rows = summary[(summary.calendar == "O") & (summary.split == split) & (summary.condition == name)]
            vals.append(f"{name} {_num(rows['delta'].mean(), 3, True)}")
        lam.append(f"{split}：" + "，".join(vals))
    lines.append("- **小时内残差 λ**：O 日历相对 Native5（λ=1 为 0），" + "；".join(lam) + "。验证集上最接近 0 或为负的 λ 才是保留小时内残差的理由；只在测试集上挑 λ 不算。")
    if not data_date.empty:
        frozen = data_date[data_date.protocol == "frozen_train_template"]
        loo = data_date[data_date.protocol == "leave_one_train_date"]
        lines.append(f"- **全量标签**：冻结模板在验证集上小时均值比五分钟槽均值差 {_num(frozen[frozen.split=='validation']['delta_hour_minus_slot'].mean(), 3, True)}，"
                     f"测试集 {_num(frozen[frozen.split=='test']['delta_hour_minus_slot'].mean(), 3, True)}（正值表示小时模板更差）。"
                     f"训练留一日的差值为 {_num(loo['delta_hour_minus_slot'].mean(), 3, True)}，"
                     f"{int((loo['delta_hour_minus_slot'] > 0).sum())}/{len(loo)} 个训练日方向相同。")
    if not full_res.empty:
        held = full_res[full_res.split.isin(["validation", "test"])]
        lines.append(f"- **全量残差能否跨日重复**：验证+测试相对同日型训练模板的道路平均相关 {_num(held['mean_corr'].mean(), 3)}（有效道路见 `data_full_residual.csv`）。")
    if not partial.empty:
        part = partial[(partial.split == "test") & (partial.within_hour_p == "single")]
        lines.append(f"- **部分观测**：测试集、小时内渗透率不变的格子上，partial 残差和 full 残差的平均相关 {_num(part['mean_corr'].mean(), 3)}，零观测率 {_num(part['zero_rate'].mean(), 3)}。")
    day = _judge(summary, ["day"])
    fast = _judge(summary, ["30min", "1h", "2h"])
    lines.append(f"- **判断**：day 为「{day}」；30min/1h/2h 为「{fast}」。阈值是验证集每个运行的 Block60 差值都小于 −0.01（或都大于 +0.01），且测试集没有反向超过 0.01。冻结粗化只说明已训练网络对五分钟身份的依赖，不是把 TOD 重训成 24 行之后的 MAE。")
    return lines


def main() -> None:
    summary = _read("paired_summary.csv")
    stratum = _read("stratum_summary.csv")
    by_date = _read("by_date.csv")
    interaction = _read("interaction.csv")
    recon = _read("replay_reconcile.csv")
    data_date = _read("data_template_by_date.csv")
    full_res = _read("data_full_residual.csv")
    partial = _read("data_partial_residual.csv")
    without = _read("without_0426.csv")
    resource = C.read_json(TABLES / "resource.json") if (TABLES / "resource.json").exists() else {}
    figs = _figures(summary, stratum)
    lines = ["# MSTT 的 TOD 需要细到 5 分钟吗\n",
             "> CPU 冻结回放，不训练、不排 GPU。主指标是投影后的 inflow MAE（物理单位）。每个 sampling seed 先汇总，再对 seeds 42–46 等权；"
             "Δ = 候选 − 同一日历的 Native5，负数为改善。O 是原来的七天 DOW，H 是只按训练日官方工作/休息日算出的两个质心。"
             "H 加共享小时表是离线替换，不是重训出来的「日型 × 24 小时」联合表。同一天的五个 seed 不是五个独立日期。\n",
             "## 0. 直接回答\n"]
    lines.extend(_answer(summary, data_date, full_res, partial))
    done = int(recon.reconcile_ok.astype(str).str.lower().isin(["true", "1"]).sum()) if not recon.empty and "reconcile_ok" in recon.columns else 0
    lines.append(f"\n覆盖：回放分片 {len(recon)}/80，对账通过 {done}。数据画像表 {'在' if not data_date.empty else '不在'}。\n")
    lines.append("## 1. 小时化主表\n")
    if not summary.empty:
        show = summary[summary.condition.isin(["Native5", "Block30", "Block60", "Interp60"])][
            ["frequency", "band", "split", "calendar", "condition", "mae", "native_mae", "delta", "relative", "seeds"]]
        lines.append(_md(show, signed=("delta", "relative")))
    lines.append("\nO 与 H 的交互项 `(H/Block60 − H/Native5) − (O/Block60 − O/Native5)`：\n")
    if not interaction.empty:
        lines.append(_md(interaction[["frequency", "band", "split", "O_block60", "H_block60", "interaction", "seeds"]], signed=("O_block60", "H_block60", "interaction")))
    lines.append("\n## 2. 全粒度、残差和去掉 04-26\n")
    if not summary.empty:
        grain = summary[(summary.calendar == "O")][["frequency", "band", "split", "condition", "mae", "delta", "relative"]]
        lines.append(_md(grain, signed=("delta", "relative")))
    if not without.empty:
        lines.append("\nday 测试集去掉 2023-04-26 之后的 Block60：\n")
        lines.append(_md(without, signed=("delta",)))
    if not by_date.empty:
        focus = by_date[(by_date.frequency == "day") & (by_date.condition == "Block60") & (by_date.date.isin(
            ["2023_04_23", "2023_04_26", "2023_04_28", "2023_04_29", "2023_04_30"]))]
        lines.append("\nday、Block60，点名的日期（五 seed 均值）：\n")
        lines.append(_md(focus[["band", "split", "date", "weekday", "calendar", "delta", "mae", "native_mae"]], signed=("delta",)))
    for name in figs:
        lines.append(f"\n![{name}](figures/{name})\n")
    lines.append("## 3. 分层贡献\n")
    lines.append("Block60 − Native5。contribution 是该层格数占比乘以该层 MAE 差，五 seed 再平均，加总等于总差值。\n")
    if not stratum.empty:
        keep = stratum[(stratum.condition == "Block60") & (stratum.reference == "Native5") & (stratum.frequency.isin(["day", "30min"]))]
        lines.append(_md(keep[["frequency", "band", "split", "calendar", "stratum", "level", "cells", "delta", "bias_change", "contribution"]], signed=("delta", "bias_change", "contribution")))
    lines.append("\n## 4. 全量模板和部分观测\n")
    label = _read("data_label_check.csv")
    if not label.empty:
        lines.append("全量标签核对（最大绝对差，0 表示逐元素相同）：\n")
        lines.append(_md(label, digits=4))
    if not data_date.empty:
        lines.append("\n逐日，小时模板减五分钟模板：\n")
        lines.append(_md(data_date[["split", "protocol", "date", "daytype", "mae_slot", "mae_hour", "delta_hour_minus_slot", "cells"]], signed=("delta_hour_minus_slot",)))
    if not full_res.empty:
        lines.append("\n全量小时内残差和同日型训练模板的相关：\n")
        lines.append(_md(full_res[full_res.split != "train"][["split", "date", "daytype", "hours", "mean_corr", "valid_roads", "roads", "amp_template", "amp_date"]]))
    if not partial.empty:
        lines.append("\n部分观测残差。`within_hour_p=mixed` 只出现在 30 分钟渗透率（一个时钟小时里有两段 p）：\n")
        lines.append(_md(partial, digits=3))
    lines.append("\n## 5. 对账、资源和范围\n")
    if not recon.empty:
        lines.append(f"80 个基础分片里本表有 {len(recon)} 个。Native5 与已发布 inflow MAE 的最大差 {_num(recon.reconcile_abs_gap.max(), 6)}，"
                     f"首批预测与存档的最大差 {_num(recon.saved_pred_max_abs.max(), 6)}，Native5 hook 最大差 {_num(recon.native_hook_max_abs.max(), 6)}，"
                     f"λ 两端前向最大差 {_num(max(recon.lambda0_forward_max_abs.max(), recon.lambda1_forward_max_abs.max()), 6)}。")
        lines.append("\n" + _md(recon[["frequency", "band", "split", "seed", "cpu_native_mae", "stored_inflow_mae", "reconcile_abs_gap", "affinity_count"]], digits=5))
    if resource:
        lines.append(f"\n硬上限 TasksMax={resource.get('cap')}，绑定逻辑 CPU {resource.get('affinity_first')}–{resource.get('affinity_last')}（{resource.get('affinity_count')} 个）。"
                     f"观测峰值 pids={resource.get('peak', {}).get('pids_current')}，线程={resource.get('peak', {}).get('threads')}，RSS={resource.get('peak', {}).get('rss_gb')} GB，"
                     f"等效占用核数={resource.get('equivalent_cpus')}。cpuset 写入：{resource.get('cpuset', '未写')}。")
    lines.append("\n## 6. 复现\n")
    lines.append("```bash\ncd /home/tzhang174/TrafficFlow\npython -m analysis.mstt_tod_hourly_cpu_audit.run_all --max-cpus 90 --resume --publish\n```\n")
    text = "\n".join(lines) + "\n"
    (C.OUT / "REPORT.md").write_text(text, encoding="utf-8")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.CODE, capture_output=True, text=True).stdout.strip()
    manifest = {
        "head_at_report": head, "code_version": C.CODE_VERSION, "command": "python -m analysis.mstt_tod_hourly_cpu_audit.run_all --max-cpus 90 --resume --publish",
        "expected_shards": 80, "complete_shards": int(len(recon)), "reconcile_ok": done,
        "max_reconcile_gap": None if recon.empty else float(recon.reconcile_abs_gap.max()),
        "interventions_O": list(C.O_REPORT), "interventions_H": list(C.H_FORWARD),
        "aliases": C.ALIAS, "resource": resource, "figures": figs,
    }
    C.write_json(C.OUT / "manifest.json", manifest)
    print("[report] wrote REPORT.md", flush=True)


if __name__ == "__main__":
    import os
    main()
    if os.environ.get("TRAFFICFLOW_AUDIT_CONTROLLER") != "analysis.mstt_tod_hourly_cpu_audit":
        from experiment_delivery import deliver_package
        deliver_package(C.OUT, "mstt_tod_hourly_cpu_audit")
