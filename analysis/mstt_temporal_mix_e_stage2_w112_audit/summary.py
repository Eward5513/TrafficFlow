"""Chinese answers tied to measurements from this batch, including partial batches."""
import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, SPLITS, STATES
from analysis.mstt_temporal_mix_e_stage2_audit.summary import fmt, mean, shape_description

LABELS = dict(zip(STATES, ("流入", "流出", "期初存量", "期末存量")))


def percent(x):
    return "NA" if x is None else f"{100*x:.2f}%"


def describe(study, out, tables, coverage):
    counts = coverage["counts"]
    lines = ["# GPU3 单频固定标签下的 112 维表征实验", "",
             "本批" + ("全部完成。" if coverage["completion"]["overall_complete"] else "覆盖不完整，缺项见文末和 QC.json。"),
             "、".join(f"{k} {n}/{coverage['expected'][k]}" for k, n in counts.items()), "",
             "本轮同时扩大 NID 和主干，FFN 中间宽度保持 176。每频率只有一个模型种子 42。"
             "训练采样种子为 42，验证和测试按采样种子 42–46 等权。样本标准差只衡量采样波动。"
             "同一标签来自旧验证选择，测试不参与选择。下文的持平或改善只描述点估计，不能据此认定统计等效或归因于 NID 单项。",
             "", "## 四状态与原 E 的差距", "",
             "主表采用验证流入最优权重，单位为车辆数。Δ 为 112 减对照，负值表示误差下降。"
             "追回比例为 (96−112)/(96−E)，旧差距 ≤ 1e-8 或缺对照时记 NA。"
             "高流量列是最高非空训练均流分箱相对 E 的绝对误差和之差除以全体有效元素数，按五种采样合并。"
             "其余分箱及相对差见 flow_contributions.csv。空白和 NA 都表示缺项或分母无效。"]
    data = {(r["key"], r["split"], r["state"]): r for r in tables["performance_deltas"]
            if r["role"] == MAIN and r["sampling_seed"] == "mean"}
    high = {(r["key"], r["split"], r["state"]): r["contribution"] for r in tables["flow_contributions"]
            if r["role"] == MAIN and r["highest"] and r["reference"] == "e"}
    params = {r["key"]: r for r in tables["parameter_counts"] if r["role"] == MAIN}
    spectra = {r["key"]: r for r in tables["representation_spectrum"] if r["role"] == MAIN and r["table"] == "nid"}
    effects = {(r["key"], r["condition"]): r for r in tables["paired_interventions"]
               if r["sampling_seed"] == "mean" and r["state"] == "inflow" and r["variant"] == "final"}
    new_effect = {(r["key"], r["condition"]): r["delta_baseline_mae"] for r in tables["gpu_intervention_summary"]
                  if r["sampling_seed"] == "mean" and r["state"] == "inflow" and r["variant"] == "final"}
    keys = [k for k, j in study.sources.items() if j["gpu_audit"]]
    for key in keys:
        job = study.sources[key]
        paired = job["control_source_ids"]["stage2_96"]
        lines += ["", f"### {job['frequency']} · {job['preprocess']} K={job['k']}", "",
                  "|切分|状态|112 MAE|Δ96|ΔE|ΔA0|追回比例|高流量贡献 96 → 112|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        conclusions = []
        for split in SPLITS:
            better, worse, improved, missing, reduced = [], [], [], [], []
            for state, label in LABELS.items():
                row = data.get((key, split, state), {})
                scores = [fmt(row.get(k)) for k in ("mae", "delta_stage2_96_mae", "delta_e_mae", "delta_adaptive0_mae")]
                before, after = (high.get((k, split, state)) for k in (paired, key))
                if before is not None and after is not None and abs(after) < abs(before):
                    reduced.append(label)
                lines.append(f"|{split}|{label}|{'|'.join(scores)}|{percent(row.get('recovery'))}|"
                             f"{fmt(before)} → {fmt(after)}|")
                delta = row.get("delta_e_mae")
                (missing if delta is None else better if delta <= 0 else worse).append(label)
                change = row.get("delta_stage2_96_mae")
                if change is not None and change < 0:
                    improved.append(label)
            conclusions.append(f"- {split} 相对 E 持平或改善的状态为 {'、'.join(better) or '无'}，"
                               f"变差的为 {'、'.join(worse) or '无'}，缺项为 {'、'.join(missing) or '无'}。"
                               f"相对同标签 96 有改善的状态为 {'、'.join(improved) or '无可确认项'}。"
                               f"高流量道路对 E 差距的贡献绝对值缩小的状态为 {'、'.join(reduced) or '无可确认项'}。")
        lines += ["", *conclusions]
        sensitivity = [r for r in tables["checkpoint_sensitivity"] if r["key"] == key and r["split"] == "test"
                       and r["sampling_seed"] == "mean"]
        if sensitivity:
            r = sensitivity[0]
            changes = "、".join(LABELS[item["state"]]+" "+fmt(item["delta_main_mae"]) for item in sensitivity)
            lines.append(f"- 按流入和按损失选择的轮次（从 0 开始）分别为 {r['inflow_epoch']}、{r['loss_epoch']}，"
                         f"各自验证选择值 {fmt(r['inflow_selection'])}、{fmt(r['loss_selection'])}。"
                         f"改用损失最优权重后，测试 MAE 变化为 {changes}。")
        if key not in params:
            lines.append("- 新模型没有通过静态核验，表征结论留空。")
            continue
        current = spectra[key]
        previous = spectra.get(paired, {})
        delta = int(params[key]["total"])-int(params[paired]["total"]) if paired in params else "NA"
        static = coverage["jobs"][key]["static"]
        old_static = coverage["jobs"][paired]["static"]
        gpu = coverage["jobs"][key]["gpu"]
        history = [r for r in tables["training_dynamics"] if r["key"] == key]
        late = float(history[-1]["selection_value"])-float(params[key]["validation_value"])
        lines += [f"- 参数 {params[key]['total']}，相对 96 增量 {delta}。训练墙钟秒数（96 → 112）"
                  f"{fmt(old_static.get('elapsed_seconds'))} → {fmt(static['elapsed_seconds'])}，"
                  f"112 算子线程 {static['train_threads']}，训练峰值显存（96 → 112）"
                  f"{fmt(old_static.get('peak_allocated_mb'))} → {fmt(static['peak_allocated_mb'])} MB，"
                  f"审计峰值 {fmt(gpu.get('peak_allocated_bytes'))} 字节。末轮验证流入相对最佳变化 {fmt(late)}。",
                  "- NID 中心化有效秩、占维宽比例和 RMS（96 → 112）分别为 " +
                  "，".join(f"{fmt(previous.get(k))} → {fmt(current[k])}" for k in
                           ("effective_rank", "effective_rank_fraction", "rms")) + "。"]
        comparisons = [r for r in tables["representation_comparison"] if r["key"] == key]
        selected = {(r["table"], r["reference"]): r for r in comparisons if r["snapshot"] == MAIN}
        diagnostic = selected["nid", "diagnostic_consensus"]
        alignment = selected.get(("nid", "stage2_96"), {}).get("cka")
        lines.append(f"- NID 初始化至主权重位移 RMS {fmt(current.get('displacement_rms'))}，"
                     f"跨宽度道路结构 linear CKA {fmt(alignment)}。20 次诊断重聚类共识与原类别的 "
                     f"ARI / NMI 为 {fmt(diagnostic['ari'])} / {fmt(diagnostic['nmi'])}。")
        if current["effective_rank"] and previous.get("effective_rank"):
            change = float(current["effective_rank"])-float(previous["effective_rank"])
            lines.append(f"- 有效秩变化 {fmt(change)}，" +
                         ("谱能量分布在更多方向。" if change > 0 else "未见谱有效秩扩大。") +
                         "这项统计不能单独证明新增维度改善预测。")
        for day in ("work", "rest"):
            shape = next((r for r in comparisons if r.get("day_type") == day), None)
            lines.append(shape_description(day, shape, static["train_days"]))
        pe = {r["key"]: r for r in tables["pe_structure"] if r["snapshot"] == MAIN}
        lines.append("- PE 相邻位置平均距离、末步到其余位置平均距离（96 → 112）分别为 " +
                     "，".join(f"{fmt(pe.get(paired, {}).get(k))} → {fmt(pe[key][k])}"
                              for k in ("adjacent_mean", "last_to_previous")) + "。")
        lines.append("- 固定验证 probe 上流入 ΔMAE（96 → 112，分别减自身基线）为 " +
                     "，".join(f"{name} {fmt(effects.get((key,'zero_'+name),{}).get('delta_96'))} → "
                               f"{fmt(new_effect.get((key,'zero_'+name)))}"
                               for name in ("nid", "tod", "jointhour", "st", "pe", "st_pe")) + "。")
        for row in tables["st_decomposition"]:
            if row["key"] == key and row["snapshot"] == MAIN:
                mode = row["weight"]
                details = []
                for part in ("space", "time", "interaction"):
                    condition = "st_"+mode+"_drop_"+part
                    details.append(f"{fmt(row[part+'_share'])} / {fmt(new_effect.get((key,condition)))}")
                lines.append(f"- {mode} 的空间、时间、交互项能量份额 / 删除后流入 ΔMAE 依次为 {'，'.join(details)}。")
        grad = [r for r in tables["embedding_gradient_summary"] if r["key"] == key]
        lines.append("- 事后六对状态的负余弦比例均值为 " + "，".join(
            f"{n} {fmt(mean([r['negative_fraction'] for r in grad if r['table']==n]))}"
            for n in ("nid", "tod", "jointhour", "st", "pe")) + "。")
    lines += ["", "## 解释与复核", "",
              "全量重放按种子、状态和投影前后分别核对。干预只用固定的 128 条验证窗口。置零和置换反映冻结权重的依赖，"
              "不能推断重训消融。ST24 是完整联合查表，能量份额与删除影响分别衡量结构和功能。"
              "PE 编码窗口的 12 个位置，注意力另有 RoPE。按工作日与休息日分别排除均流为零的道路后分析日内形状。",
              "", "20 条事后梯度窗口逐状态使用 final 物理 MAE 加 0.5 倍 raw 物理 MAE。"
              "零梯度保留 0，零范数余弦和未连接项留空。跨宽度比较 RMS 和各自的状态关系。"
              "每十轮快照仅覆盖 ST 和 PE，其他表只报告存在的记录。不同硬件的耗时和峰值仅供参考。",
              "", "各分组边界见 probes 下的 data.json。区间右闭，观测数为零单列。联合类按目标步 48c+q 聚合，"
              "q=24×官方休息标记+slot//12。tables/index.json 列出分片及列名。WAPE 按百分数，偏差为预测减真实。"
              "mean、std 分别为等权均值和样本标准差，pooled 从误差和及分母重算。"]
    for heading, issues in (("新任务缺项", coverage["failures"]), ("历史比较缺项", coverage["historical_gaps"])):
        if issues:
            lines.extend(["", "## "+heading, "", *("- "+s for s in issues)])
    if data:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        folder = out / "figures"
        folder.mkdir()
        fig, panels = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for panel, ref in zip(panels, ("stage2_96", "e")):
            for i, state in enumerate(STATES):
                values = [data.get((k, "test", state), {}).get("delta_"+ref+"_mae") for k in keys]
                panel.bar(np.arange(len(keys))+(i-1.5)*.2, np.array(values, dtype=float), .19, label=state)
            panel.set_xticks(range(len(keys)), [k.split("/")[0] for k in keys])
            panel.axhline(0, color="black", lw=.7)
            panel.set_title("Test MAE: 112 minus "+ref)
        panels[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "changes.png", dpi=150)
        plt.close(fig)
        lines += ["", "![四状态测试误差变化](figures/changes.png)"]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
