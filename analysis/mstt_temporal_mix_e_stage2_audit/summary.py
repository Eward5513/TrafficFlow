"""Result-driven Chinese narrative and a compact set of diagnostic panels."""
from collections import defaultdict

import numpy as np

from .common import MAIN, LOSS, SEEDS, STATES, csv_table, rows


def fmt(v):
    return "NA" if v in (None, "") else f"{float(v):.5g}"


def mean(values):
    keep = [float(v) for v in values if v not in (None, "")]
    return np.mean(keep) if keep else None


def shape_description(day, row, train_days):
    title = f"- {day}（{'工作日' if day == 'work' else '休息日'}）非零流形状类内份额"
    if not row:
        reason = "无该日型训练日期" if train_days.get(day) == 0 else "缺少形状统计记录"
        return f"{title} NA（{reason}）。"
    if any(row.get(k) in (None, "") for k in ("eligible_roads", "excluded_zero_roads", "nonempty_eligible_classes")):
        return f"{title} NA（缺少道路或类别支持数）。"
    share = fmt(row.get("within_share"))
    if share == "NA":
        reason = {"no_eligible_roads": "无非零流道路", "single_road": "仅一条有效道路",
                  "zero_total_dispersion": "形状总离散为零"}.get(row.get("reason"), "缺少离散份额")
        share += f"（{reason}）"
    classes = row["nonempty_eligible_classes"]
    note = "仅一个有效类别，无法判断类间分离。" if int(classes) == 1 else ""
    return (f"{title} {share}，有效道路 {row['eligible_roads']} 条，零流道路 {row['excluded_zero_roads']} 条，"
            f"有效类别 {classes} 个。{note}")


def describe(audit, out, t, coverage):
    lines = ["# Stage 2 单频 ST24 与 PE8 训练后审计", "",
             f"CPU 预测统计完成 Stage 2 {coverage['completed_stage2']}/20、历史对照 {coverage['completed_controls']}/8，"
             f"共 {coverage['completed_roles']}/48 个 checkpoint 角色。GPU 完成 {coverage['completed_gpu_models']}/20 "
             f"个模型、{coverage['completed_conditions']}/620 个条件。"
             f"本次{'完整' if coverage['complete'] else '覆盖不足，缺项见 coverage.json 和 QC.json'}。"]
    if coverage["training_failed"]:
        lines.extend(["", "、".join(coverage["training_failed"]) + " 已知训练失败（training_failed / unavailable）。"
                      "这些任务保留在原矩阵中，未计入 GPU3 计算失败。"])
    lines += ["",
             "## 四状态性能与参数", "",
             "原物理单位，五个评估采样 seed 等权。正的 MAE 差表示变差。表中状态顺序为流入、流出、期初存量、期末存量。"
             "只按验证流入 MAE 排序。R 为 (A0−本轮)/(A0−E)，分母 ≤1e-8 时留空。"
             "每模型仅一次训练，未设置不劣界。E 与 A0 总宽分别为 96 和 64，差距不能全部归因于单一表。"]
    performance = {(r["key"], r["split"], r["state"]): r for r in t["performance_deltas"]
                   if r["role"] == MAIN and r["sampling_seed"] == "mean"}
    params = {r["key"]: r for r in t["parameter_counts"] if r["role"] == MAIN}
    for row in t["parameter_counts"]:
        ref = params.get(row["key"].split("/")[0] + "/e")
        if row.get("st") and ref:
            row["tail_reduction_vs_e"] = 1 - (int(row["st"]) + int(row["pe"])) / int(ref["adaptive"])
            row["total_reduction_vs_e"] = 1 - int(row["total"]) / int(ref["total"])
    csv_table(out / "tables/parameter_counts.csv", t["parameter_counts"])
    ranking, choices = [], []
    stages = [key for key, j in audit.sources.items() if j["kind"] == "stage2"]

    def score(key):
        return performance.get((key, "validation", "inflow"), {}).get("mae", np.inf)

    for f in audit.config["datasets"]:
        ordered = sorted((k for k in stages if k.startswith(f+"/")), key=score)
        lines.extend(["", f"### {f}", "", "|验证序|候选|总参数 / ST+PE|切分|流入 MAE|对 E 四差|对 A0 四差|R|",
                      "|---|---|---|---|---|---|---|---|"])
        for rank, key in enumerate(ordered, 1):
            item = params.get(key, {})
            cost = f"{item['total']} / {int(item['st'])+int(item['pe'])}" if item else "NA"
            for split in ("validation", "test"):
                data = [performance.get((key, split, state), {}) for state in STATES]
                first = data[0]
                deltas = [" / ".join(fmt(r.get("delta_"+ref+"_mae")) for r in data) for ref in ("e", "adaptive0")]
                if first:
                    ranking.append(dict(validation_rank=rank, **first))
                lines.append(f"|{rank if first else '—'}|{key.split('/',1)[1]}|{cost}|{split}|"
                             f"{fmt(first.get('mae'))}|{deltas[0]}|{deltas[1]}|{fmt(first.get('recovery'))}|")
        if np.isfinite(score(ordered[0])):
            key = ordered[0]
            choices.append(key)
            best = performance[key, "validation", "inflow"]
            available = sum(np.isfinite(score(k)) for k in ordered)
            lines.append(f"\n在有验证结果的 {available}/{len(ordered)} 个候选中，{key} 的验证流入误差最低，"
                         f"与 E 差 {fmt(best.get('delta_e_mae'))}。"
                         + ("可优先复核该候选的独立训练重复。" if available == len(ordered) else "排序仅覆盖已有结果。"))
            for ref in ("e", "adaptive0"):
                delta = "delta_"+ref+"_mae"
                comparable = [k for k in ordered if performance.get((k, "validation", "inflow"), {}).get(delta) is not None]
                if comparable:
                    better = [k for k in comparable if performance[k, "validation", "inflow"][delta] <= 0]
                    closest = min(comparable, key=lambda k: abs(performance[k, "validation", "inflow"][delta]))
                    consistent = [k for k in comparable if all(
                        performance[k, "validation", s][delta] <= 0 for s in STATES)]
                    lines.append(f"\n相对 {ref}，验证流入持平或改善的有 {'、'.join(better) or '无'}，"
                                 f"绝对差最小为 {closest}，四状态均未变差的有 {'、'.join(consistent) or '无'}。")
    csv_table(out / "tables/validation_ranking.csv", ranking)
    lines += ["", "## 结构、训练与冻结依赖", "",
              "ST+PE 替换 E 的 539904 个 Adaptive 参数，全模型参数另列。空间秩上界为 K−1。"
              "谱有效秩是归一化奇异值平方分布的熵指数。时间相邻只在各日型内循环。"
              "TOD 每小时平均 12 行再重复到两日型，NID 与按道路广播的空间项比较，CKA 衡量同索引结构。"
              "类号只在本任务内有意义。",
              "", "形状按官方工作日和休息日分别统计，仅纳入该日型训练均流大于零的道路。"
              "每条有效道路的 288 槽训练全量流入曲线除以本日型均值，各路等权。"
              "类内份额越低，原类别解释的有效道路形状离散越多。两日型的有效道路集合可能不同，不能直接按配对样本比较。"
              "区分零流道路的能力另看各类零流占比，即 class_zero_counts 除以对应类的有效与零流道路数之和。"
              "这些表征统计不能直接证明功能分类或预测贡献。",
              "", "训练记录保留在线误差、更新和裁剪。机制梯度对应记录中的 FFN 参数，首次 ST/PE 梯度对应总损失。"
              "每十轮只观察 ST/PE，不能还原其余三表的完整历史。硬件与峰值仅供核查。",
              "", "冻结依赖使用同频相同的 128 条验证窗口和全部道路，以下 Δ 均为投影后流入 MAE 相对本模型的差。"
              "置换报告三次的均值。置零或置换后增加表示模型依赖这项输入，接近零可能有冗余。"
              "强度不同，不能相加分摊。联合置零保留宽度 96，不能等同 A0。"]
    gpu = {(r["key"], r["condition"]): float(r["delta_baseline_mae"]) for r in t["gpu_intervention_summary"]
           if r["variant"] == "final" and r["state"] == "inflow" and r["sampling_seed"] == "mean"}
    energies = {(r["key"], r["snapshot"], r["weight"]): r for r in t["st_decomposition"]}
    pe = {(r["key"], r["snapshot"]): r for r in t["pe_structure"]}
    history = defaultdict(list)
    for row in t["training_dynamics"]:
        history[row["key"]].append(row)
    for key in stages:
        lines += ["", f"### {key}", ""]
        if key not in params:
            lines.append("已知训练失败，无可用模型。" if key in coverage["training_failed"] else "静态核验未通过或来源不足。")
            continue
        for mode in ("uniform", "train_product"):
            energy = energies[key, MAIN, mode]
            parts = ["space", "time", "interaction"]
            pairs = [fmt(energy[p+"_share"]) + " / " + fmt(gpu.get((key, f"st_{mode}_drop_{p}"))) for p in parts]
            init = energies.get((key, "init", mode), {})
            loss = energies[key, LOSS, mode]
            valid = [p for p in parts if energy[p+"_share"]]
            leader = max(valid, key=lambda p: float(energy[p+"_share"])) if valid else "NA"
            effect = [p for p in parts if (key, f"st_{mode}_drop_{p}") in gpu]
            strongest = max(effect, key=lambda p: abs(gpu[key, f"st_{mode}_drop_{p}"])) if effect else "NA"
            lines.append(f"- {mode} 的空间、时间、交互项（能量份额 / 删除 Δ）依次为 {'，'.join(pairs)}。"
                         f"能量最大项 {leader}，绝对影响最大项 {strongest}。交互份额在初始化和按损失选优时分别为 "
                         f"{fmt(init.get('interaction_share'))}、{fmt(loss['interaction_share'])}。")
        pos = pe[key, MAIN]
        after = pe[key, LOSS]
        sensitivity = [r for r in t["checkpoint_sensitivity"] if r["key"] == key
                       and r["state"] == "inflow" and r["sampling_seed"] == "mean"]
        lines.append("- 按损失选优时，流入 MAE 相对主 checkpoint 的变化为 " +
                     "，".join(f"{r['split']} {fmt(r['delta_main_mae'])}" for r in sensitivity)
                     + "。" if sensitivity else "- 未取得双 checkpoint 误差对照。")
        lines.append(f"- PE 相邻距离均值 {fmt(pos['adjacent_mean'])}，全对均值 {fmt(pos['all_pairs_mean'])}，"
                     f"末位置到其余位置均值 {fmt(pos['last_to_previous'])}，按损失选优时相邻均值 "
                     f"{fmt(after['adjacent_mean'])}。PE 描述窗口位置，与 RoPE 分开。")
        records = [r for r in t["representation_comparison"] if r["key"] == key and r["snapshot"] in (MAIN, "train")]
        comparisons = {(r["reference"], r["table"]): r for r in records if r["table"] != "inflow_shape"}
        shapes = {r.get("day_type"): r for r in records if r["table"] == "inflow_shape"
                  and r["snapshot"] == "train" and r["reference"] == "fixed_classes"}
        within = comparisons["fixed_classes", "nid"]["within_share"]
        ari = comparisons["diagnostic_consensus", "nid"]["ari"]
        scale = comparisons["fixed_classes", "inflow_scale"]["within_share"]
        lines.append(f"- 原类别内 NID 离散份额 {fmt(within)}，同协议重聚类 ARI {fmt(ari)}。"
                     f"全道路流入规模类内份额 {fmt(scale)}。")
        train_days = coverage["jobs"][key]["static"].get("train_days", {})
        for day in ("work", "rest"):
            lines.append(shape_description(day, shapes.get(day), train_days))
        lines.append("- 训练权重下 ST 与 NID（空间）、TOD 小时均值和 JH（时间）的 CKA 分别为 " +
                     "、".join(fmt(comparisons["st_train_product", name]["cka"])
                              for name in ("nid", "tod_hour", "jointhour")) + "。")
        if (key, "baseline") in gpu:
            parts = []
            for name in ("nid", "tod", "jointhour", "pe"):
                change = mean([gpu[key, f"permute_{name}_{s}"] for s in SEEDS[:3]])
                parts.append(f"{name} {fmt(gpu[key, 'zero_'+name])} / {fmt(change)}")
            lines.append("- 置零 / 置换 Δ 为 " + "，".join(parts) +
                         f"。ST 置零 {fmt(gpu[key,'zero_st'])}，ST+PE 置零 {fmt(gpu[key,'zero_st_pe'])}。")
            grad = [r for r in t["embedding_gradient_summary"] if r["key"] == key]
            lines.append("- 最终 checkpoint 事后四状态嵌入梯度诊断中，各状态对负余弦比例的均值为 " +
                         "，".join(f"{name} {fmt(mean([r['negative_fraction'] for r in grad if r['table']==name]))}"
                                  for name in ("nid", "tod", "jointhour", "st", "pe")) + "。")
        else:
            lines.append("- 无可解释的完整 GPU 结果，暂不能判断功能依赖。")
        best = int(params[key]["epoch"])
        hist = history[key]
        lines.append(f"- 训练时记录的验证流入最优轮次为 {best}（从 0 开始），"
                     f"到末轮变化 {fmt(float(hist[-1]['selection_value']) - float(hist[best]['selection_value']))}，"
                     f"逐轮裁剪率均值 {fmt(mean([r['clip_triggered_mean'] for r in hist]))}。")
        groups = [r for r in t["group_extremes"] if r["key"] == key and r["split"] == "validation"
                  and r["reference"] == "e" and r["grouping"] in ("class", "period", "count", "schedule")]
        if groups:
            lines.append("- 验证相对 E 的最大绝对流入差所在组及带符号差为 " +
                         "，".join(f"{r['grouping']}[{r['group']}] {fmt(r['delta'])}" for r in groups) +
                         "。组间差异及其与训练轨迹的伴随关系只作定位。")
    lines += ["", "## 证据口径与查询", "",
              "最终 checkpoint 事后四状态嵌入梯度诊断使用 20 条固定验证窗口，逐状态计算物理 MAE(final)"
              " + projection_raw_loss_weight × MAE(raw)，公共平均系数 1/4 不计入单状态梯度。"
              "权重见逐窗口表。零范数余弦留空。该测量不能推断训练全程冲突。冻结替换改善也不能推断重训效果。",
              "", "按 seed 分别累计绝对、平方、有符号误差与目标绝对值。WAPE 以百分数计，bias 为预测减真实。"
              "mean 和 std 为五 seed 等权均值及样本标准差，pooled 从总和重算。"
              "count 为目标步速度观测数，schedule 为目标步计划概率，两者均不代表道路实际渗透率。"
              "阈值来自 train，见 probes 各频率下 data.json，区间右闭，时段从 0 起为 00–06、06–10、10–16、16–20、20–24。",
              "", "按 node_index 取原空间类 c，按窗口历史位置取 q=24×官方休息标记+slot//12，联合类为 48c+q。"
              "目标步使用最后一个 q。classification 与 probes/index 对应各任务和各频率，查询命令见工具 README。"]
    if coverage["failures"]:
        lines.extend(["", "## 未通过的项目", "", *("- "+x for x in coverage["failures"])])
    figures(out, t, choices, stages, score, gpu, energies, lines)
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def figures(out, t, choices, stages, score, gpu, energies, lines):
    if not choices:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = out / "figures"
    directory.mkdir()

    def save(fig, name, label):
        fig.tight_layout()
        fig.savefig(directory / (name + ".png"), dpi=145)
        plt.close(fig)
        lines.extend(["", f"![{label}](figures/{name}.png)"])

    lines.extend(["", "## 图表", ""])
    fig, ax = plt.subplots(figsize=(9, 6))
    valid = sorted([k for k in stages if np.isfinite(score(k))])
    ax.barh(valid, [score(k) for k in valid], color=["#00766a" if k in choices else "#8699af" for k in valid])
    ax.set_xlabel("Validation inflow MAE")
    save(fig, "validation", "验证流入误差，绿色为同频验证首位")
    fig, axes = plt.subplots(len(choices), 5, figsize=(18, 3*len(choices)), squeeze=False)
    for key, panels in zip(choices, axes):
        curves = list(rows(out / "tables/details" / key / "class_curves.csv"))
        for index, ax in enumerate(panels[:4]):
            day = index % 2
            field = "raw" if index < 2 else "normalized"
            for label in sorted({r["class_id"] for r in curves}):
                vals = [r for r in curves if r["day_type"] == str(day) and r["class_id"] == label]
                ax.plot([float(r["slot"])/12 for r in vals], [float(r[field] or "nan") for r in vals], label=label)
            ax.set_title(key + (" work " if day == 0 else " rest ") + field, fontsize=9)
            ax.legend(ncol=3, fontsize=7)
        c = panels[-1]
        pairs = [float(r["distance"]) for r in t["pe_pairs"] if r["key"] == key and r["snapshot"] == MAIN]
        c.imshow(np.array(pairs).reshape(12, 12))
        c.set_title("PE distances")
    save(fig, "profiles", "同频验证首位的训练流入规模、形状和位置距离")
    if not gpu:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    for part in ("space", "time", "interaction"):
        keys = [k for k in stages if (k,"baseline") in gpu and energies[k, MAIN, "train_product"][part+"_share"]]
        a.scatter([float(energies[k, MAIN, "train_product"][part+"_share"]) for k in keys],
                  [gpu[k, "st_train_product_drop_"+part] for k in keys], label=part)
    a.set(xlabel="Train-weighted energy share", ylabel="Drop: inflow MAE change")
    a.legend()
    g = t["embedding_gradient_summary"]
    names = ["nid", "tod", "jointhour", "st", "pe"]
    pairs = sorted({(r["left"], r["right"]) for r in g})
    grid = [[mean([r["mean"] for r in g if r["table"] == name and (r["left"], r["right"]) == pair])
             for pair in pairs] for name in names]
    fig.colorbar(b.imshow(np.array(grid, dtype=float), vmin=-1, vmax=1, cmap="coolwarm"), ax=b)
    b.set_yticks(range(len(names)), names)
    b.set_xticks(range(len(pairs)), [f"{STATES.index(x)+1}/{STATES.index(y)+1}" for x, y in pairs])
    b.set_title("Post-hoc cosine by state pair")
    save(fig, "functional", "训练权重的能量与删除影响、按可用模型等权的平均逐窗口余弦")
