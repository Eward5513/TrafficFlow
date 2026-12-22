"""Report observed paired changes only. Never select a candidate or role using test errors."""
from collections import Counter

from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, STATES, write


def fmt(x):
    return "NA" if x is None or x == "" else f"{float(x):.6g}"


def describe(study, coverage, tables, out):
    performance = {(r["key"], r["split"], r["state"]): r for r in tables["performance_deltas"]
                   if r["role"] == MAIN and r["sampling_seed"] == "mean"}
    energy = {(r["key"], r["snapshot"], r["weight"]): r for r in tables["st_decomposition"]}
    ranks = {(r["key"], r["weight"], r["component"]): r["effective_rank"] for r in tables["component_energy"]
             if r["snapshot"] == MAIN}
    effects = {}
    for r in tables["gpu_intervention_summary"]:
        tags = tuple(r[k] for k in ("key", "role", "split", "variant", "state", "condition"))
        effects[tags] = r["delta_baseline_mae"]
        if "_drop_" in r["condition"]:
            mode, component = r["condition"][3:].split("_drop_")
            part = energy[r["key"], r["role"], mode]
            tables["gpu_st_component_summary"].append(dict(r, weighting=mode, component=component,
                energy_share=part[component+"_share"]))
    costs = {r["key"]: r["seconds"] for r in tables["cost"]}
    counts = {(r["key"], r["role"]): r for r in tables["parameter_counts"]}
    for (key, role, split, variant, state, name), delta in effects.items():
        job = study.sources[key]
        if not job["gpu_audit"]:
            continue
        for ref in ("stage2_96", "width112", "adaptive0", "e"):
            other = job["frequency"]+"/"+ref
            if key == other:
                continue
            value = effects.get((other, role, split, variant, state, name))
            if value and delta:
                tables["paired_interventions"].append(dict(key=key, reference=other, role=role, split=split,
                    variant=variant, state=state, condition=name, delta=float(delta),
                    reference_delta=float(value), change=float(delta)-float(value)))
    lines = ["# Temporal Mix E 表征学习", "",
             "完整覆盖" if coverage["overall_complete"] else "部分结果。缺失和失败见 coverage.json 与 QC.json。",
             "", "主角色按验证流入 MAE 选优。各项误差差值为候选减参照，负值表示改善。"
             "表中为物理单位、投影后、五次观测抽样等权均值。抽样标准差采用 ddof=1。"
             "辅助角色、投影前、各 seed 和分层分母详见 tables。空值表示缺失、无支持或分母为零。"]
    wins = Counter()
    for freq in study.config["datasets"]:
        lines += ["", "## "+freq, "", "|模型|切分|对照|"+"|".join(STATES)+"|", "|---|---|---|---:|---:|---:|---:|"]
        for arm in ("width112", "frozen96"):
            key = freq+"/"+arm
            for split in ("validation", "test"):
                for ref in (("e", "stage2_96") if arm == "width112" else ("e", "stage2_96", "width112", "adaptive0")):
                    values = [performance.get((key, split, s), {}).get("delta_"+ref+"_mae") for s in STATES]
                    lines.append("|"+"|".join([arm, split, ref, *map(fmt, values)])+"|")
                    if values[0] is not None:
                        wins[arm, ref, split, "available"] += 1
                        wins[arm, ref, split, "better"] += int(values[0] < 0)
        lines.append("")
        for arm in ("stage2_96", "width112", "frozen96"):
            key = freq+"/"+arm
            record = counts.get((key, MAIN), {})
            cost = costs.get(key)
            prior = costs.get(freq+"/adaptive0") if arm == "frozen96" else 0
            cumulative = cost+prior if cost is not None and prior is not None else None
            lines += [f"### {arm}", "",
                      f"主角色 epoch {record.get('epoch','NA')}，总参数 / 可训练参数 "
                      f"{record.get('total','NA')} / {record.get('trainable','NA')}。"
                      f"本模型耗时 {fmt(cost)} 秒，计入继承预训练后 {fmt(cumulative)} 秒。跨机器耗时仅供参考。"]
            if arm == "frozen96":
                proof = [r for r in coverage["checks"] if r["key"] == key and r["stage"] == "freeze"]
                lines.append(f"冻结三表与同频 Adaptive0 源的逐字节及优化器核验通过 {sum(r['status']=='completed' for r in proof)}/3。")
            for mode in ("uniform", "train_product", "validation_product"):
                parts = energy.get((key, MAIN, mode), {})
                def component(name):
                    shift = effects.get((key, MAIN, "validation", "final", "inflow", f"st_{mode}_drop_{name}"))
                    return f"{name} {fmt(parts.get(name+'_share'))} / {fmt(ranks.get((key,mode,name)))} / {fmt(shift)}"
                lines.append(f"- {mode} 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 " +
                             "，".join(component(n) for n in ("space", "time", "interaction"))+"。")
            lines.append("- 验证流入置零 ΔMAE 为 " + "，".join(
                n+" "+fmt(effects.get((key, MAIN, "validation", "final", "inflow", "zero_"+n)))
                for n in ("nid", "tod", "jointhour", "st", "pe", "tod_jointhour", "st_pe"))+"。")
            for field in ("class", "hour", "period"):
                selected = [r for r in tables["group_extremes"] if r["key"] == key and r["role"] == MAIN
                            and r["reference"] == "e" and r["split"] == "test" and r["grouping"] == field]
                if selected:
                    lines.append(f"- 对 E 的测试流入 {field} 分层极值为 " +
                                 "，".join(f"{r['group']} 组 {fmt(r['delta'])}" for r in selected)+"。")
            lines.append("")
    lines += ["## 跨频率与解释边界", ""]
    for arm, ref, split, label in sorted(wins):
        if label == "available":
            lines.append(f"- {arm} 相对 {ref} 在 {split} 流入改善 "
                         f"{wins[arm, ref, split, 'better']}/{wins[arm, ref, split, label]} 个可比频率。")
    lines += ["", "A 同时扩宽 NID 与主干。B 同时改变初始化和冻结，减少可训练参数，保持 D96 推理宽度。"
              "B 与 A 也有多项差异。只有一个模型 seed，不能据此估计独立训练方差或拆分单因素因果效应。",
              "", "空间、时间、交互份额以 ST 去均值后的能量为分母。component_energy 的 total_share 含均值。"
              "训练与验证的道路及历史步使用频率构成乘积测度，未覆盖格无实测解释。"
              "validation_product 仅作结构分析。CKA 比较中心化线性核，跨宽度只在相同道路索引上比较。",
              "", "置零、均值、置换和移除分解项的响应不等价，非线性响应无需相加。"
              "能量和诊断梯度无法单独证明功能替代。冻结参数无训练梯度，诊断副本的局部导数仍可非零。"
              "比较联合和单表干预可评估依赖变化，现有证据不足以单独确认补偿机制或支持直接降维。",
              "", "逐条件四状态、输出偏移、日期与类别、逐窗口诊断梯度及冲突见 tables/functional。"
              "原始分片、哈希和覆盖见 manifest.json，CPU2 文件索引与核验信息见 tables/index.json、delivery.json。"]
    if performance:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        labels = [k for k, job in study.sources.items() if job["gpu_audit"]]
        fig, panels = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        for panel, ref in zip(panels, ("e", "stage2_96")):
            for i, state in enumerate(STATES):
                values = [performance.get((key, "test", state), {}).get("delta_"+ref+"_mae") for key in labels]
                panel.bar(np.arange(len(labels))+(i-1.5)*.2, np.array(values, dtype=float), .19, label=state)
            panel.axhline(0, color="black", lw=.7)
            panel.set_ylabel("Test MAE minus "+ref)
        panels[0].legend(ncol=4, fontsize=8)
        panels[1].set_xticks(range(len(labels)), labels, rotation=25)
        fig.tight_layout()
        fig.savefig(out/"changes.png", dpi=150)
        plt.close(fig)
        lines += ["", "![主角色四状态测试 MAE 变化](changes.png)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write(out/"summary.json", dict(complete=coverage["overall_complete"], primary=tables["performance_deltas"],
                                  improvements={"/".join(k): v for k, v in wins.items()}))
