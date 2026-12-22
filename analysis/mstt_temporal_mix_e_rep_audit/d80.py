"""Report only matched D80 estimates and explicitly identify unsupported comparisons."""
from MSTT.class_time_data import D80_ARM
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, LOSS, SPLITS, STATES, WEIGHTS, write
from .summary import fmt


def describe_d80(study, coverage, tables, out):
    counts = {(r["key"], r["role"]): r for r in tables["parameter_counts"]}
    means = {(r["key"], r["role"], r["split"], r["state"]): r
             for r in tables["performance_deltas"] if r["sampling_seed"] == "mean"}
    parts = {(r["key"], r["snapshot"], r["weight"]): r for r in tables["st_decomposition"]}
    old = {(r["key"], r["snapshot"], r["weight"]): r for r in tables["historical_st"]}
    lines = ["# Stage 2 D80 四频配对结果", "",
             "完整覆盖" if coverage["overall_complete"] else "部分结果，缺项及失败见文末与 QC.json。",
             "", "D80 同时移除独立 JointHour8、缩小 ST24 至 ST16、缩小主干 D96 至 D80。"
             "只能比较整体结构，不能将变化单独归因于任一因素。未冻结或继承参数，ST 保留官方日型与小时的 48 类。",
             "", "模型及训练采样种子均为 42。验证按 42–46 平均物理流入 MAE 和原目标损失分别选优，"
             "测试只作最终评价。五次观测抽样共享一次训练，标准差用 ddof=1。"
             "下表为投影后五种子均值，差值为 D80 减同频同角色参照，负的 MAE 差表示改善。"
             "相对差除以参照绝对值，分母为零或缺失时留空。epoch 从 0 开始。"]
    for freq, dataset in study.config["datasets"].items():
        key = freq+"/"+D80_ARM
        ref = freq+"/stage2_96"
        lines += ["", f"## {freq} · {dataset}", "", "固定分类包 " + study.sources[key]["package_key"], "",
                  "|来源|experiment_id|run_id|流入 / 损失 epoch|总量 / 可训练|", "|---|---|---|---|---|"]
        for source in (key, ref, freq+"/e", freq+"/adaptive0"):
            job = study.sources[source]
            a, b = [counts.get((source, r), {}) for r in (MAIN, LOSS)]
            lines.append(f"|{source}|{job['experiment_id']}|{job.get('run_id', 'NA')}|"
                         f"{a.get('epoch','NA')} / {b.get('epoch','NA')}|"
                         f"{a.get('total','NA')} / {a.get('trainable','NA')}|")
        lines += ["", "|角色|切分|流入 MAE|对 D96|对 E|对 Adaptive0|流出 MAE|期初积存 MAE|期末积存 MAE|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for role in (MAIN, LOSS):
            for split in SPLITS:
                values = [means.get((key, role, split, s), {}) for s in STATES]
                fields = ("mae", "delta_stage2_96_mae", "delta_e_mae", "delta_adaptive0_mae")
                numbers = [values[0].get(k) for k in fields] + [v.get("mae") for v in values[1:]]
                lines.append("|"+"|".join([role, split, *map(fmt, numbers)])+"|")
        lines += ["", "### 流入误差与低流量支持", ""]
        for row in tables["flow_bias"]:
            if (row["key"] != key or row["role"] != MAIN or row["output"] != "final"
                    or row["sampling_seed"] != "pooled"):
                continue
            if row.get("lowest_class"):
                label = f"训练均流最低的道路类别 {row['group']}"
            elif row["grouping"] == "target" and row["group"] in (0, 1):
                label = "零目标" if row["group"] == 0 else "最低正目标流量档"
            elif row["grouping"] == "inflow" and row["group"] == 0:
                label = "最低训练流量分位"
            else:
                continue
            lines.append(f"- {row['split']} {label}合并样本 {int(row['count'])}，"
                         f"MAE {fmt(row['mae'])}，偏差 {fmt(row['signed_bias'])}，"
                         f"相对 D96 的 MAE 差 {fmt(row.get('delta_stage2_96_mae'))}，"
                         f"偏差差值 {fmt(row.get('delta_stage2_96_signed_bias'))}。")
        lines += ["", "### ST 时间主效应", ""]
        for role in (MAIN, LOSS):
            for mode in WEIGHTS:
                now = parts.get((key, role, mode), {})
                previous = old.get((ref, role, mode), {})
                lines.append(f"- {role} {mode} 的绝对能量 / 中心化能量占比为 "
                             f"D80 {fmt(now.get('time'))} / {fmt(now.get('time_share'))}，"
                             f"D96 {fmt(previous.get('time'))} / {fmt(previous.get('time_share'))}。")
        effects = {r["condition"]: r["delta_baseline_mae"] for r in tables["gpu_intervention_summary"]
                   if r["key"] == key and r["role"] == MAIN and r["variant"] == "final"
                   and r["split"] == "validation" and r["state"] == "inflow"}
        names = ["zero_nid", "zero_tod", "zero_st", "zero_pe", "st_uniform_drop_time",
                 "mu_interaction_uniform", "pure_interaction_uniform", "st_svd_16", "st_svd_12", "st_svd_8", "st_svd_4"]
        lines += ["", "主角色验证 probe 流入 ΔMAE 为 " +
                  "，".join(n+" "+fmt(effects.get(n)) for n in names)+"。"]
    lines += ["", "## 统计口径与覆盖", "",
              "完整四状态 MAE、RMSE、WAPE（%）、偏差及分母见 performance、raw_performance、groups、raw_groups。"
              "偏差为预测减真值，flow_bias 分开报告零目标、正目标分位、类别、训练流量和观测数，"
              "正偏差表示平均高估。守恒残差和负预测见 physical_diagnostics。",
              "", "static_energy 的绝对能量为每表平均向量平方范数，等于宽度乘表 RMS 的平方。"
              "份额分母只含 D80 四表或 D96 五表，排除动态 Value32。分母变化、CKA 和谱不能直接证明功能迁移。"
              "uniform 为表项等权，train_product 为训练查表支持权重。ST 分解只作事后诊断，"
              "去均值占比见 st_decomposition，含均值占比见 component_energy。historical_st 复用已核验的 D96 结果。",
              "", "两角色、两切分均先做完整 replay，再以 26/26/26/25/25 个全道路窗口逐项干预。"
              "mu_interaction 保留均值，pure_interaction 删除均值。SVD 保留全局均值并重建到 16 维。"
              "历史模型未做本批干预，不报告未经配对的历史差值。D80 的 JointHour 与 Adaptive 均不存在。",
              "", "训练在线 MAE 包含参数更新和 dropout，不能与 eval MAE 直接相减解释泛化。"
              "cost 记录原训练与正式评价耗时，含数据读取和归档采集。replay_cost 另含回放核验，同轮只计一次。"
              "逐种子与功能明细见 tables/functional，CPU2 表格索引与文件清单见 tables/index.json 与 delivery.json。"]
    if coverage["failures"]:
        lines += ["", "## 失败和缺失", ""]
        for key, stage, reason in sorted({(r["key"], r["stage"], str(r.get("reason") or "缺少已验证分片"))
                                          for r in coverage["failures"]}):
            lines.append(f"- {key} {stage} — {reason}")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write(out/"summary.json", dict(batch=study.name, complete=coverage["overall_complete"],
          coverage=coverage["completion"], absent=["jointhour", "adaptive"],
          performance=[r for r in means.values() if study.sources[r["key"]]["gpu_audit"]],
          missing=tables["unavailable"]))
