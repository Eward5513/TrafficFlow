"""Chinese report. Numbers come from the tables written by analyze and history."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from analysis.mstt_flow_stock_tsf_cpu_audit import common as C


def _f(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _fmt(value, digits=3):
    number = _f(value)
    if number is None:
        return "缺失"
    return f"{number:.{digits}f}"


def _rows(name):
    path = C.OUT / "tables" / name
    if not path.is_file():
        return []
    return C.read_csv(path)


def _pick(rows, **wanted):
    found = []
    for row in rows:
        if all(str(row.get(key)) == str(value) for key, value in wanted.items()):
            found.append(row)
    return found


def _conflict(row) -> bool:
    cos = _f(row.get("cos_p50"))
    frac = _f(row.get("frac_dot_negative"))
    return cos is not None and cos < 0 and frac is not None and frac >= 0.6


def _hurt(row) -> bool:
    frac = _f(row.get("frac_R_negative"))
    return frac is not None and frac >= 0.2


def main() -> None:
    summary = _rows("grad_summary.csv")
    stock = _rows("stock_error.csv")
    edits = _rows("intervention.csv")
    identity = _rows("grad_identity.csv")
    runs = _rows("runs.csv")
    resource = {}
    resource_path = C.OUT / "tables" / "resource.json"
    if resource_path.is_file():
        resource = json.loads(resource_path.read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.CODE, capture_output=True, text=True).stdout.strip()

    def train_rows(group):
        return _pick(summary, band="p5_p15", split="train", group=group)

    lines = ["# 共享 TSF 的流量与存量梯度冲突", ""]
    lines.append("冻结回放只描述当前参数附近的一阶方向和现有投影的传导。它不是双 TSF 重训成绩，也不能当成重训后的 inflow 上界。")
    lines.append("")
    lines.append("训练目标按运行配置核对：`mae_raw`、`channel_balance=none`、`projection_raw_loss_weight=0.5`、`projection_consistency_weight=0`。")
    lines.append("因此 L_C 的系数是 0，gC 是零向量。L_F=(l_I+l_O)/4，L_A=(l_N0+l_N1)/4，L=L_F+L_A。")
    lines.append("下降方向是 θ←θ−ηg。R_A=<gA,g>/||gA||²。R_A=1 表示这步对存量的一阶作用和只走存量项相同；0 到 1 表示被削弱；小于 0 表示同一小步会一阶抬高存量损失。")
    lines.append("点积为负才是方向冲突。范数比大但余弦为正，只说明流量梯度更长，不说明方向相反。")
    lines.append("")
    lines.append("## 首屏")
    lines.append("")
    lines.append("主样本是 p5–p15、训练采样种子 42、best-by-inflow。每个训练日 4 个事先固定的目标 slot：03:00、08:00、12:00、18:00。日期是跨日单位。")
    lines.append("冲突判定（事先写定）：一个模块在某个频率上，窗口余弦中位数小于 0，且至少 60% 的窗口点积为负。四个频率里至少三个如此，才称跨频率成立。R_A<0 的窗口比例达到 0.20 才称一阶伤害。验证集中位数符号若相反，则不据此建议改结构。")
    lines.append("")
    lines.append("| 模块 | 四频率 cos 中位数 | 范数比 F/A 中位数 | R_A<0 | 0≤R_A<1 | R_A≥1 | 负点积比例 |")
    lines.append("|---|---|---|---|---|---|---|")
    verdict = {}
    for group in ("tsf", "temporal", "spatial", "ffn", "shared", "projection"):
        rows = train_rows(group)
        cos = ", ".join(f"{row['freq']} {_fmt(row['cos_p50'])}" for row in rows)
        ratio = ", ".join(_fmt(row["norm_ratio_p50"], 2) for row in rows)
        hurt = ", ".join(_fmt(row["frac_R_negative"], 2) for row in rows)
        mid = ", ".join(_fmt(row["frac_R_between_0_and_1"], 2) for row in rows)
        above = ", ".join(_fmt(row["frac_R_above_1"], 2) for row in rows)
        neg = ", ".join(_fmt(row["frac_dot_negative"], 2) for row in rows)
        lines.append(f"| {group} | {cos or '缺失'} | {ratio or '缺失'} | {hurt or '缺失'} | {mid or '缺失'} | {above or '缺失'} | {neg or '缺失'} |")
        verdict[group] = rows
    lines.append("")
    io = train_rows("tsf")
    lines.append("同组支持看 TSF 上的通道余弦中位数。I/O：" + ", ".join(f"{row['freq']} {_fmt(row['cos_IO_p50'])}" for row in io) + "。")
    lines.append("N0/N1：" + ", ".join(f"{row['freq']} {_fmt(row['cos_N0N1_p50'])}" for row in io) + "。")
    lines.append("表 `grad_summary.csv` 的 p5_p15 / train 行。head 的跨通道点积接近结构零，因为四个输出行互不共享，不拿来判断骨干冲突。")
    lines.append("")

    def sustained(group):
        rows = verdict.get(group) or []
        flags = [_conflict(row) for row in rows]
        val = _pick(summary, band="p5_p15", split="validation", group=group)
        val_flip = False
        for row in rows:
            match = [item for item in val if item["freq"] == row["freq"]]
            if not match:
                continue
            a, b = _f(row.get("cos_p50")), _f(match[0].get("cos_p50"))
            if a is not None and b is not None and (a < 0) != (b < 0) and abs(a) > 0.05 and abs(b) > 0.05:
                val_flip = True
        return sum(flags) >= 3 and not val_flip, sum(flags), val_flip

    tsf_ok, tsf_n, tsf_flip = sustained("tsf")
    ffn_ok, ffn_n, ffn_flip = sustained("ffn")
    temporal_ok, _, _ = sustained("temporal")
    spatial_ok, _, _ = sustained("spatial")
    hurt_ffn = sum(_hurt(row) for row in (verdict.get("ffn") or []))
    hurt_t = sum(_hurt(row) for row in (verdict.get("temporal") or []))
    hurt_s = sum(_hurt(row) for row in (verdict.get("spatial") or []))
    def _known_positive(value) -> bool:
        number = _f(value)
        return number is not None and number > 0.0

    def _known_below(value, limit: float) -> bool:
        number = _f(value)
        return number is not None and number < limit

    friendly = bool(verdict.get("tsf")) and all(
        _known_positive(row.get("cos_p50")) and _known_below(row.get("frac_R_negative"), 0.10)
        for row in verdict["tsf"]
    )

    if temporal_ok and spatial_ok and ffn_ok and hurt_t >= 3 and hurt_s >= 3 and hurt_ffn >= 3:
        decision = "建议做一次完整双 TSF 配对训练。"
        boundary = "共享嵌入（道路、TOD、DOW、adaptive、数值门控），两条独立 TSF（各自的 T、S、FFN 和 io_gate），head 分成 I/O 与 N0/N1 两支，投影 MLP 吃两条末步 hidden 的拼接和四维 raw。"
        why = "T、S、FFN 在多数频率上方向冲突，而且 R_A<0 达到事先定的伤害线。"
    elif ffn_ok and hurt_ffn >= 3 and not temporal_ok and not spatial_ok:
        decision = "不先拆整段 TSF。若占卡，只比较共享 T/S、分开 FFN 的一次配对。"
        boundary = "共享嵌入和 T/S，只复制 FFN。投影仍用拼接后的两支 hidden，这样后端分开后投影仍能跨任务传梯度。"
        why = "负方向集中在 FFN，T 和 S 没有达到跨频率冲突线。"
    elif friendly:
        decision = "不建议为了拆 TSF 占卡。当前证据是范数或强度差异，不是稳定的反向冲突。"
        boundary = "无。"
        why = "TSF 余弦中位数为正，且 R_A<0 的窗口比例低于 0.10。"
    else:
        decision = "证据不足，不开始 GPU 实验。"
        boundary = "无。"
        why = f"TSF 达到冲突频率数 {tsf_n}/4（验证符号翻转={tsf_flip}），FFN {ffn_n}/4（翻转={ffn_flip}），T 的伤害频率数 {hurt_t}，S {hurt_s}，FFN {hurt_ffn}。"
    lines.append(f"结构判断：{decision} {why}")
    extra = _pick(identity, band="p5_p15", freq="30min", split="train", seed="42", checkpoint="best_checkpoint.pt")
    if extra:
        lines.append(f"完整双 TSF 相对当前单块大约多 {extra[0].get('dual_tsf_extra_parameters')} 个参数；只拆 FFN 大约多 {extra[0].get('split_ffn_extra_parameters')} 个。")
        lines.append("这是把现有块再抄一份的计数，不是训练后的误差。验证仍用五种子 inflow MAE，和现在的选点一致。")
    lines.append(f"建议边界：{boundary}")
    lines.append("")
    lines.append("存量误差和投影传导见 `stock_error.csv`、`intervention.csv`。Δ 是干预减原始，负值表示 inflow MAE 下降。种子等权。")
    focus = _pick(edits, band="p5_p15", edit="alpha_both_a1_fixed")
    lines.append("p5–p15 同时把两个 raw 存量拉到真值、权重固定：")
    for row in focus:
        lines.append(f"- {row['freq']} {row['split']} Δinflow MAE 均值 {_fmt(row.get('delta_inflow_mae_mean'), 4)}，变好比例 {_fmt(row.get('better_fraction_mean'), 2)}")
    net_rows = _pick(edits, band="p5_p15", edit="net_both_a1_fixed", split="test")
    lines.append("只校正净存量、保持两存量均值，测试集 Δinflow：" + ", ".join(
        f"{row['freq']} {_fmt(row.get('delta_inflow_mae_mean'), 4)}" for row in net_rows))
    common_rows = _pick(edits, band="p5_p15", edit="common_both_a1_fixed", split="test")
    lines.append("只去掉共同偏差、保持预测 ΔN，测试集 Δinflow：" + ", ".join(
        f"{row['freq']} {_fmt(row.get('delta_inflow_mae_mean'), 4)}" for row in common_rows) + "。共同平移在固定权重下应接近零，用来核对 wI×δ(ΔN)。")
    stock_test = _pick(stock, band="p5_p15", split="test", seed="42")
    lines.append("测试集 seed 42 的 raw 存量：共同偏差 MAE / 净变化 MAE 为 " + ", ".join(
        f"{row['freq']} {_fmt(row.get('raw_common_mae'), 3)}/{_fmt(row.get('raw_net_mae'), 3)}" for row in stock_test) + "。")
    lines.append("若同时纠正两存量后 |Δinflow| 仍小于 0.01，就不能说现有投影会把存量改进送回 inflow。oracle 知道真值，仍然只描述这条已训练的投影，不是重训上界。")
    wide = _pick(edits, band="p5_p35", freq="day", edit="alpha_both_a1_fixed")
    if wide:
        lines.append("p5–p35 的 day 单独看：" + ", ".join(
            f"{row['split']} Δinflow {_fmt(row.get('delta_inflow_mae_mean'), 4)}" for row in wide) + "。")
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("命令：`python -m analysis.mstt_flow_stock_tsf_cpu_audit.run_all --max-cpus 90 --resume --publish`。")
    lines.append(f"报告生成时 HEAD `{head}`。数据盘分片在 `{C.AUDIT_DATA}`。")
    lines.append(f"资源：cap {resource.get('cap')}，并发上限 {resource.get('worker_limit')}，峰值 {resource.get('peak')}，墙钟 {resource.get('wall_seconds')} 秒，等效核 {resource.get('equivalent_cpus')}。")
    lines.append(f"探针 RSS {resource.get('probe_rss_gb')} GB，用时 {resource.get('probe_seconds')} 秒，线程 {resource.get('probe_threads')}。")
    lines.append("梯度分片对账见 `grad_identity.csv`（标量 L 与 conservation_objective，以及 gF+gA+gC 与总梯度的最大绝对差）。全量 inflow MAE 对账见 `replay_reconcile.csv`，容差 1e-3。α=0 应复现原投影。")
    lines.append("历史 mechanisms 是每个运行一条固定 probe 沿 epoch 的轨迹，见 `history_probe.csv`，不能把 6 个 epoch 当成 6 个独立样本。best 相位的 w_out 余弦重算见 `history_recompute.csv`。")
    lines.append("AdamW 的 `<gA, Δθ>` 没有算。`update_summary.csv` 只保留日志里总损失的梯度范数和位移范数。矩、步长、eps 和本审计窗口对不齐，也不把梯度范数比写成更新份额。")
    lines.append("全局 clip=5 乘在整个梯度上，不改变余弦和 R。分片里的范数是 batch=1 的梯度，不是训练时的 batch=16，所以超过 5 的窗口数不是训练裁剪率。")
    lines.append("小批对照是同一 slot 上各训练日梯度的平均，再算余弦；单窗口中位数在 `grad_summary.csv`，平均梯度在 `grad_minibatch.csv`。")
    lines.append("另外两种 2+2 分组（I+N0 对 O+N1，I+N1 对 O+N0）在同一 Gram 里，列名 `in_start__out_end` 和 `in_end__out_start`，写在逐窗口几何被汇总前的分片里；首屏只用流量对存量。")
    diff = [row for row in runs if str(row.get("same_epoch")).lower() == "false"]
    lines.append("best-by-loss 与 best-by-inflow 不是同一 epoch 的运行：" + (
        ", ".join(f"{row['band']} {row['freq']} inflow {row['best_epoch_index']} / loss {row['loss_epoch_index']}" for row in diff) or "无") + "。这些只在 4 个训练日上做了敏感性，不进入上面的结构判定。")
    lines.append("采样种子 43 只复核了 p5–p15 的 30min 和 day、4 个训练日。五个评估种子的存量误差是种子等权，模型种子仍是 42。")
    lines.append("")
    lines.append("嵌入在分支之后仍然共享，联合投影也仍会把一条支路的误差送回另一支路的 hidden。拆开 TSF 不能承诺冲突消失。")
    manifest = {
        "head_at_report": head,
        "baseline_requested": "44d9f9a68a167e5b040ba7f8a6f0d646eb4d8d89",
        "code_version": C.CODE_VERSION,
        "command": resource.get("command"),
        "decision": decision,
        "resource": {key: resource.get(key) for key in ("cap", "worker_limit", "peak", "wall_seconds", "equivalent_cpus", "probe_rss_gb", "failures")},
        "grad_shards": len(identity),
        "error_shards": len({(row["freq"], row["band"], row["split"], row["seed"]) for row in stock}),
    }
    (C.OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (C.OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[report] wrote REPORT.md", flush=True)


if __name__ == "__main__":
    import os
    main()
    if os.environ.get("TRAFFICFLOW_AUDIT_CONTROLLER") != "analysis.mstt_flow_stock_tsf_cpu_audit":
        from experiment_delivery import deliver_package
        deliver_package(C.OUT, "mstt_flow_stock_tsf_cpu_audit")
