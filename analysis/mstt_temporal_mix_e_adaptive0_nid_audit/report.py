"""Write the Chinese report from artifacts already on disk. It does not invent metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import FOCUS_CANDIDATES, FOUR_FREQUENCY_SCOPE, atomic_json, read_csv, read_json


def write_report(report_dir: Path, *, qc_override: dict | None = None) -> None:
    report_dir = Path(report_dir)
    manifest = read_json(report_dir / "manifest.json", {})
    recommendation = read_json(report_dir / "provisional_recommendation.json", {})
    coverage = read_json(report_dir / "coverage.json", {})
    qc = qc_override if qc_override is not None else read_json(report_dir / "QC.json", {})
    four = manifest.get("scope") == FOUR_FREQUENCY_SCOPE
    blockers = (report_dir / "BLOCKERS.md").read_text(encoding="utf-8") if (report_dir / "BLOCKERS.md").is_file() else ""
    lines = [
        "# Adaptive0 NID 四频空间表征与道路硬分类审计" if four else "# Adaptive0 NID 阶段性审计",
        "",
        f"范围为 {manifest.get('scope') or 'unknown'}，频率为 " + "、".join(manifest.get("frequencies", [])) + "。",
        "完整候选供审阅。第二阶段交付以用户明确选择后生成的 selected_for_stage2 包为准。" if four
        else "阶段性共识仅覆盖列出的频率，可供四频审计回顾对照。",
        "ST24+PE8 的下游效果需要第二阶段实验来检验。",
        "",
        "## Q1 输入身份与性能",
        "",
    ]
    lines.extend(_q1(report_dir, coverage, qc))
    lines.extend(["", "## Q2 空间表征的谱", ""])
    lines.extend(_table_preview(report_dir / "tables" / "representation_spectrum.csv", "有效秩定义在 spectrum 表的 effective_rank_definition 列：中心化后奇异值能量份额的指数熵。"))
    if four:
        for row in read_csv(report_dir / "tables" / "representation_spectrum.csv"):
            if row.get("source") == "adaptive0":
                lines.append(f"- {row['frequency']} 有效秩 {_fmt(row.get('effective_rank'))}，"
                             f"stable rank {_fmt(row.get('stable_rank'))}，参与率 {_fmt(row.get('participation_ratio'))}。")
    lines.extend(["", "## Q3 表征相似性", ""])
    lines.extend(_table_preview(report_dir / "tables" / "representation_similarity.csv", "比较前核对了道路顺序哈希。顺序不同的来源不会逐元素比较。"))
    if four:
        for row in read_csv(report_dir / "tables" / "representation_similarity.csv"):
            if {row.get("left_source"), row.get("right_source")} == {"adaptive0", "adaptive0_by_loss"}:
                lines.append(f"- {row['left_frequency']} 的两种 checkpoint 选择口径 CKA "
                             f"{_fmt(row.get('linear_cka'))}，距离 Spearman {_fmt(row.get('distance_spearman'))}。")
    lines.extend(["", "## Q4–Q5 聚类、K 和稳定性", ""])
    lines.extend(_q45(recommendation, manifest, qc))
    if four:
        lines.extend(_four_frequency_evidence(report_dir, coverage, recommendation))
    lines.extend(["", "## Q6 训练过程", ""])
    snapshots = coverage.get("epoch_snapshots") or {}
    for source, epochs in (coverage.get("epoch_snapshot_indices") or {}).items():
        lines.append(f"- {source} 有 {len(epochs)}/100 个 epoch 的 NID 表。")
    if snapshots and any(snapshots.values()):
        lines.append("现存快照的 CKA 和划分 ARI 在 tables/snapshot_trajectory.csv。覆盖不足的频率无法判断完整训练轨迹。")
    else:
        lines.append("逐 epoch NID 没有可用覆盖。两个最优 checkpoint 的相似性仅衡量选择规则的敏感性。")
    lines.extend(["", "## Q7 交通语义和重建难度", ""])
    lines.extend(_q7(report_dir, coverage))
    lines.extend(["", "## Q8–Q10 逐道路标签、共识和交付", ""])
    lines.extend(_q810(report_dir, recommendation, manifest))
    lines.extend(["", "## GPU 干预", ""])
    lines.extend(_gpu(coverage, report_dir))
    lines.extend(["", "## 阻塞与限制", "", blockers.strip() or "没有阻塞项。", ""])
    lines.append("测试集指标只在 Q1 里描述，没有用来选 K、做预处理、选 checkpoint、挑干预窗口或改任何超参数。")
    destination = report_dir / "REPORT.md"
    temporary = destination.with_name(".REPORT.md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(destination)
    write_figures(report_dir)


def write_figures(report_dir: Path) -> None:
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        atomic_json(figure_dir / "unavailable.json", {"reason": repr(exc)})
        return
    spectrum = read_csv(report_dir / "tables" / "representation_spectrum.csv")
    adaptive = [row for row in spectrum if row.get("source") == "adaptive0" and row.get("role") == "inflow"]
    if adaptive:
        figure, axis = plt.subplots(figsize=(6, 4))
        for row in adaptive:
            shares = []
            ranks = []
            for rank in range(1, 9):
                value = row.get(f"explained_{rank}")
                if value == "":
                    continue
                ranks.append(rank)
                shares.append(float(value))
            if ranks:
                axis.plot(ranks, shares, marker="o", label=row.get("frequency"))
        axis.set_xlabel("component")
        axis.set_ylabel("cumulative explained variance")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figure_dir / "explained_variance.png", dpi=120)
        plt.close(figure)
    summary = read_csv(report_dir / "tables" / "candidate_summary.csv")
    if summary:
        figure, axis = plt.subplots(figsize=(6, 4))
        for preprocess in ("raw", "row_l2"):
            rows = [row for row in summary if row.get("preprocess") == preprocess and row.get("cross_frequency_ari")]
            if not rows:
                continue
            axis.plot([int(row["k"]) for row in rows], [float(row["cross_frequency_ari"]) for row in rows], marker="o", label=preprocess)
        axis.set_xlabel("K")
        axis.set_ylabel("cross-frequency ARI")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figure_dir / "cross_frequency_ari.png", dpi=120)
        plt.close(figure)


def _q1(report_dir: Path, coverage: dict[str, Any], qc: dict[str, Any]) -> list[str]:
    lines = [
        "主表征是 `best_checkpoint.pt`，选择规则是验证集流入 MAE。`best_by_loss_checkpoint.pt` 只做敏感性对照。",
        "NID 行顺序同时要求当前图文件彼此一致，以及 checkpoint 的 `graph_sha256` 等于这份图。`run_metadata.json` 里若有 `graph.graph_sha256`，也必须相同。",
        "split 用窗口目录的 `split_manifest.json`，哈希必须等于训练 metadata。评估种子来自配置、checkpoint 和 metadata 里实际写出的字段，彼此一致且为 42–46。对不上的历史参照只让该对照不可用。",
    ]
    for check in qc.get("checks") or []:
        lines.append(f"- {check.get('name')}: {check.get('status')}。{check.get('detail') or ''}")
    performance = read_csv(report_dir / "tables" / "performance.csv")
    if not performance:
        lines.append("性能对照表还没有生成。")
        return lines
    lines.append("")
    lines.append("下表是同频、model seed 42 的五种子无权重平均。Adaptive0 宽度是 64，E 是 96，独立 NID 的 FFN 也不同，差值不能单独归因于去掉 Adaptive32。")
    lines.append("")
    lines.append("| 频率 | 划分 | 参照 | 指标 | Adaptive0 | 参照值 | 差值 | 相对差 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in performance:
        if row.get("status") not in {"described", "reference_unavailable", "reference_not_comparable", "primary_metrics_missing", "primary_only"}:
            continue
        if row.get("status") not in {"described", "primary_only"}:
            lines.append(
                f"| {row.get('frequency')} | {row.get('split')} | {row.get('reference')} |  |  |  |  | "
                f"{row.get('status')} {row.get('reason') or ''} |"
            )
            continue
        if row.get("metric") not in {"mae", "inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "inflow_wape"}:
            continue
        lines.append(
            f"| {row.get('frequency')} | {row.get('split')} | {row.get('reference')} | {row.get('metric')} | "
            f"{_fmt(row.get('adaptive0'))} | {_fmt(row.get('reference_value'))} | {_fmt(row.get('delta'))} | {_fmt(row.get('relative_delta'))} |"
        )
    lines.append("")
    lines.append("测试划分的行只描述结果，不参与选择。")
    if coverage.get("sources"):
        lines.append("")
        for item in coverage["sources"]:
            lines.append(
                f"- {item.get('source')} {item.get('frequency')}: {item.get('status')}，"
                f"run `{item.get('run_id') or ''}`，epoch {item.get('epoch')}，"
                f"checkpoint `{item.get('checkpoint_sha256') or ''}`。"
            )
    return lines


def _q45(recommendation: dict[str, Any], manifest: dict, qc: dict) -> list[str]:
    detail = next((item.get("detail") for item in qc.get("checks", []) if item.get("name") == "consensus_maps"), "")
    n = len(manifest.get("frequencies", []))
    lines = [
        "每个可用 NID 都在原始 16 维上做了 K=2..16。raw 保留模长；row_l2 把非零行除以自身 L2，零范数行留在原点并单独计数，没有做逐维 z-score。",
        "每个候选是 20 次 KMeans（种子 42–61，`n_init=1`，`k-means++`）。代表划分是 inertia 最小的一次，相同 inertia 取较小种子。",
        f"主流程计划生成 30 份共识和 {30 * n} 个 Adaptive0 聚类分片，共 {600 * n} 次 KMeans。历史参照和 GPU replay 单独统计。",
        f"本轮发布情况：{detail or '见 QC.json'}。",
        "PCA 只出现在图里，不参与聚类。参照模型的划分只做同频 ARI/NMI，不进入共识矩阵。",
        "",
    ]
    if not recommendation:
        lines.append("候选汇总还没有生成。")
        return lines
    selected = recommendation.get("selected")
    if selected:
        lines.append(f"暂定推荐是 `{selected.get('preprocess')}` K={selected.get('k')}，路径 `{selected.get('path')}`。正式选择需要单独确认。")
    else:
        lines.append("没有唯一推荐：`selected=null`。候选覆盖见 QC。")
    lines.append(f"规则：{recommendation.get('rule')}")
    pareto = recommendation.get("pareto") or []
    lines.append("Pareto 候选（交叉频率 ARI、draw ARI、silhouette、最小类比例越高越好，Davies–Bouldin 越低越好）：" + ("、".join(pareto) if pareto else "无"))
    if recommendation.get("support"):
        lines.append("支持证据：" + "；".join(str(item) for item in recommendation["support"]))
    if recommendation.get("against"):
        lines.append("反对或保留证据：" + "；".join(str(item) for item in recommendation["against"][:12]))
    lines.append("过小类阈值只是筛查，不是证明这个 K 无效。完整排序在 `tables/candidate_summary.csv`。")
    return lines


def _q7(report_dir: Path, coverage: dict[str, Any]) -> list[str]:
    lines = [
        "训练集画像只使用各频 Adaptive0 已核验且彼此相同的 train 日期，每个目标文件只计一次。日历只提供这些日期的 `arranged_rest`，不用日历自己的 train 清单，也不从验证或测试补日期。",
        "类均值曲线先取该日型、该通道的 `[288, 1406]`，再取类内道路，得到 `[288]`。峰时、峰谷差和早晚峰都按这个 slot 轴。",
        "`tables/class_diurnal_curves.csv` 的 `raw_mean` 是原尺度类均值，`scale_free_mean` 是这条类均值曲线除以它自己的日内均值。这是流量规模被拿掉之后的类平均形状。",
        "`shape_dispersion_work_inflow` 是另一件事：每条路先除以自己的日内均值，再在每个 slot 上计算道路之间的标准差，最后对 slot 取平均。零均值的路不进入这个离散度。它回答类内形状是否整齐，不回答类之间谁的流量更大。",
        "训练流入等频分位在 `tables/flow_quantile_reference.csv` 和同一张日内曲线表里。ARI 高只说明学到的类和按流量分组很像，不是因果。",
        "CV 用总体标准差除以均值；均值为 0 时 CV 记为空。",
        "图是有向的：`adjacency[u, v] = 1` 表示从 u 到 v。同/跨类比例只统计出边。`r_nodes.speed` 是静态速度属性，不是观测速度；观测速度这次没有可用的全量通道。",
    ]
    train = coverage.get("train") or {}
    if train.get("status") == "complete":
        lines.append(
            f"核验训练日 {train.get('verified_train_dates')}，实际使用 {train.get('train_dates')}，"
            f"缺失 {train.get('missing_dates') or []}，工作日 {train.get('work_days')}，休息日 {train.get('rest_days')}。"
        )
    elif train:
        lines.append(f"训练画像没有生成：{train.get('reason')}。")
    else:
        lines.append("训练日覆盖还没有写入。")
    profiles = report_dir / "tables" / "class_traffic_profiles.csv"
    if profiles.is_file():
        lines.append(f"类别画像在 `{profiles.name}`，行里有类大小、分位数、实际工作日/休息日天数和类内形状离散，不只是均值。")
    else:
        lines.append("类别交通画像还没有生成。")
    quantile = report_dir / "tables" / "flow_quantile_reference.csv"
    if quantile.is_file():
        lines.append("同 K 的训练流入等频分位是固定规则参照。它和学到的分类的 ARI 高，只说明两者很像按流量分组，不是因果，也不保证下游有效。")
    errors = coverage.get("validation_errors") or {}
    if errors.get("status") == "ready":
        lines.append(
            "验证误差在 `tables/class_error_profiles.csv`：每个 seed 先按道路和状态累加绝对误差、有符号误差、低估/高估和分母，再按类汇总。"
            "pooled 行只在 42–46 全部可用时把这些和加起来再相除。全网口径在 `tables/class_error_network.csv`，不写进类别行。"
        )
        lines.append(
            "同频 E 的配对在 `tables/class_error_pairs.csv`。两边都要有验证归档，道路顺序一致，并用 `sample_index`、split 日期、`window_start_slot`、`target_slot` 对齐；日期来自验证 split 的日期顺序，不用 weekday 当唯一日期。对齐后的真值不一致就舍弃该 seed。没有用测试集补齐。"
        )
        if errors.get("notes"):
            lines.append("缺口：" + "；".join(str(item) for item in errors["notes"][:12]))
    else:
        lines.append(
            f"验证预测不足以做逐道路误差（{errors.get('reason') or errors.get('status') or 'missing'}）。"
            "没有用测试集代替。可选的 GPU replay 不改这张表，也不改 CPU 标签。"
        )
    return lines


def _q810(report_dir: Path, recommendation: dict[str, Any], manifest: dict[str, Any]) -> list[str]:
    lines = [
        "每个 K 和每种预处理单独累加共归属：频率内部对全部 draw 等权，然后频率之间等权。不同 K 的矩阵没有混合。",
        "距离是 `1-S` 的 average-linkage，切成正好 K 类，再按类内最小 node_index 重编号。",
        "每条道路都有一个确定的 `class_id`。没有未分类、软路由，也不会按样本重新随机分类。",
        "在后续训练里，这个 `class_id` 是道路的静态属性：同一个 node 在所有 batch、时间和渗透率上用同一个类。",
        "以后的时间 ID 仍是 E 的 `24*day_type+hour`。这一轮没有实现类别和时刻的交互参数。",
        "稳定性是经验一致率，不是校准概率。单例的类内共归属和 margin 是空值。",
        "`representative_frequencies_agree` 表示各频率代表划分在 Hungarian 对齐后的标签彼此相同，即使这个共同标签不是共识类。`representatives_match_consensus` 才表示每个频率的代表标签都等于共识类。",
    ]
    published = list((report_dir / "candidates").glob("*/*/manifest.json")) if (report_dir / "candidates").is_dir() else []
    count = manifest.get("published_candidates", len(published))
    lines.append(f"本轮已通过候选核验 {count} 份。每份完整地图覆盖节点 0..1405，类编号为 0..K−1。")
    if recommendation.get("selected"):
        lines.append(f"机器可读推荐指向 `{recommendation['selected'].get('path')}`。")
    else:
        lines.append("机器可读推荐是 `selected=null`。")
    unstable = manifest.get("unstable_note")
    if unstable:
        lines.append(str(unstable))
    if manifest.get("scope") == FOUR_FREQUENCY_SCOPE:
        lines.append("四频候选的每频权重为 1/4。选择阶段核对完整 QC、输入身份、节点映射及 CSV/NPY 哈希。")
    else:
        lines.append("重算四频需要新的 audit id，并同时提供 30min、1h、2h 和 day。")
    return lines


def _gpu(coverage: dict[str, Any], report_dir: Path) -> list[str]:
    gpu = coverage.get("gpu") or {}
    if not gpu or all(item.get("status") == "not_requested" for item in gpu.values()):
        return ["这次没有运行 GPU replay。共识标签不依赖它。窗口若运行，会按 seed、split 日期、day_type 和时段冻结，随机对照的均值只包含标记为可比的抽取。"]
    lines = []
    for frequency, item in gpu.items():
        card = f"（物理 GPU {item['gpu']}）" if "gpu" in item else ""
        lines.append(f"- {frequency}{card} 为 {item.get('status')}。{item.get('reason') or ''}")
    lines.append(f"完成 {coverage.get('gpu_complete_frequencies', 0)}/{len(gpu)} 个频率。随机对照均值只统计有效配对。")
    for row in read_csv(report_dir / "tables" / "gpu_intervention_summary.csv"):
        if (row["preprocess"], int(row["k"] or 0)) in FOCUS_CANDIDATES and row["kind"] in {
            "class_permutation", "class_center", "random_permutation_mean", "random_center_mean",
        }:
            lines.append(f"- {row['frequency']} {row['preprocess']} K={row['k']} {row['kind']} "
                         f"流入 MAE 变化 {_fmt(row.get('inflow_mae_delta'))}。")
    lines.append("中心替换是冻结 NID 的干预证据。第二阶段保留可训练的 NID16。")
    return lines


def _four_frequency_evidence(report: Path, coverage: dict, recommendation: dict) -> list[str]:
    lines = [
        "",
        "### 可进一步比较的候选",
        "",
        "重点候选为 raw K=4、row_l2 K=5 和 raw K=7。原筛查通过后的稳定性排名也用于展示候选。"
        "规模、形状、道路归属和验证误差是供审阅的证据。Stage2 分类由用户明确选择。",
        "",
        "### 跨频稳定性",
        "",
        "六组代表划分 ARI/NMI 见 tables/partition_agreement.csv。"
        "含 day 与其余三对的平均 ARI 用于检查 day 与其他频率的差异。NA 表示缺少可用值。",
        "",
        "| 候选 | 原筛查后排名 | 平均 ARI | 最差频率对 | 最差 ARI | 含 day | 其余 | draw ARI | 两频→四频变类比例 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    priority = recommendation.get("legacy_screened_priority")
    if priority is None:
        priority = sorted(
            (row for row in recommendation.get("candidates", []) if row.get("rank") is not None),
            key=lambda row: row["rank"],
        )[:4]
    order = [(row["preprocess"], row["k"]) for row in priority]
    keys = list(dict.fromkeys([*FOCUS_CANDIDATES, *order]))
    candidates = {
        (row["preprocess"], int(row["k"])): row
        for row in read_csv(report / "tables" / "shared_embedding_candidates.csv")
    }
    for key in keys:
        row = candidates.get(key, {})
        rank = row.get("legacy_screened_rank", row.get("legacy_rank"))
        fields = ("cross_frequency_ari", "worst_pair", "worst_ari", "mean_ari_with_day", "mean_ari_without_day",
                  "mean_draw_ari", "historical_changed_fraction")
        values = " | ".join(_fmt(row.get(name)) or "NA" for name in fields)
        lines.append(f"| {key[0]} K={key[1]} | {rank or 'NA'} | {values} |")
    lines.append("")
    historical = coverage.get("two_frequency_comparison", {})
    history_count = historical.get("candidates_compared")
    if history_count:
        lines.append(f"历史报告共核对 {history_count}/30 份节点顺序一致的地图。"
                     "对齐后的成员保留、流入、流出及曲线变化在 tables/two_vs_four_class_changes.csv。")
    else:
        lines.append("两频历史地图覆盖为 NA。")
    shape = read_csv(report / "tables" / "class_shape_pairs.csv")
    profiles = read_csv(report / "tables" / "class_traffic_profiles.csv")
    history_pairs = read_csv(report / "tables" / "two_vs_four_summary.csv")
    for preprocess, k in keys:
        row = candidates.get((preprocess, k), {})
        lines.extend(["", f"#### {preprocess} K={k}", ""])
        lines.append(
            f"- **规模分类证据**给出类规模 {row.get('class_sizes') or 'NA'}，"
            f"训练流入分位 ARI 为 {_fmt(row.get('flow_quantile_ari')) or 'NA'}。"
        )
        lines.append(
            f"- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 {_fmt(row.get('mean_road_stability')) or 'NA'}。"
            f"一致率 <0.5 有 {row.get('stability_lt_half_count') or 'NA'} 条，"
            f"等于 0.5 有 {row.get('stability_eq_half_count') or 'NA'} 条，"
            f"不超过 0.5 有 {row.get('stability_le_half_count') or 'NA'} 条，"
            f"全部 draw 一致有 {row.get('stability_all_draws_count') or 'NA'} 条，"
            f"全频代表均匹配共识有 {row.get('representatives_match_consensus_count') or 'NA'} 条。"
        )
        current = [pair for pair in shape if pair["preprocess"] == preprocess and int(pair["k"]) == k]
        measured = [pair for pair in current if pair.get("shape_status") == "ready"
                    and pair.get("opposite_peak_periods_within_20pct_mean") in {"True", "False"}]
        hits = [pair for pair in measured if pair["opposite_peak_periods_within_20pct_mean"] == "True"]
        if measured:
            lines.append(f"- **形状分类证据**在 {len(measured)} 对可比类/日型中，有 {len(hits)} 对均流相差至多 20%，且早晚峰排序相反。")
        else:
            lines.append("- **形状分类证据**中，同规模异峰比较为 NA。")
        for pair in hits[:3]:
            lines.append(
                f"  - {pair['day_type']} 类 {pair['left_class']}/{pair['right_class']} 的日均流量"
                f"为 {_fmt(pair['left_inflow_mean'])}/{_fmt(pair['right_inflow_mean'])}，"
                f"早晚峰比 {_fmt(pair['left_morning_evening_ratio']) or 'NA'}/{_fmt(pair['right_morning_evening_ratio']) or 'NA'}，"
                f"形状 Pearson {_fmt(pair['shape_pearson'])}。"
            )
        if not hits:
            valid = [pair for pair in current if pair.get("shape_pearson")]
            if valid:
                pair = min(valid, key=lambda item: float(item["shape_pearson"]))
                lines.append(f"  - 最低形状 Pearson 为 {_fmt(pair['shape_pearson'])}，这对类别的相对均流差为 {_fmt(pair['relative_mean_gap'])}。")
        same = [profile for profile in profiles if profile["preprocess"] == preprocess
                and int(profile["k"]) == k and profile.get("inflow_mean")]
        if same:
            low = min(same, key=lambda profile: float(profile["inflow_mean"]))
            lines.append(
                f"- **低流量类别**中，平均流入最低的类为 {low['class_id']}，{low['size']} 条道路，均流 {_fmt(low['inflow_mean'])}，"
                f"其中 {low['zero_mean_inflow_roads']} 条为零均流。零均流曲线的形状相关记为空。"
            )
        match = next((pair for pair in history_pairs if pair["preprocess"] == preprocess and int(pair["k"]) == k), {})
        if match.get("status") == "ready":
            lines.append(f"- **两频历史对照**的 ARI 为 {_fmt(match['ari'])}，NMI 为 {_fmt(match['nmi'])}，变类 {match['changed_roads']} 条。")
        else:
            lines.append("- **两频历史对照**为 NA。")
        paired = row.get("pooled_paired_validation_frequencies", "")
        if paired and paired != "[]":
            lines.append(f"- **五种子配对验证误差**覆盖 {paired}，每类误差及全网分母见 Q7。")
        else:
            lines.append("- **五种子配对验证误差**为 NA。")
    lines.extend(["", "与流量分位高度一致会限制对超出流量规模规律的解读。共享时空嵌入的候选资格沿用原筛查。"])
    return lines


def _table_preview(path: Path, note: str) -> list[str]:
    if not path.is_file():
        return [f"{path.name} 还没有生成。{note}"]
    rows = read_csv(path)
    return [f"{path.name} 有 {len(rows)} 行。{note}"]


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)
