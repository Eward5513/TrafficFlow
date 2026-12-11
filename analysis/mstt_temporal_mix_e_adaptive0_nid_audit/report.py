"""Write the Chinese report from artifacts already on disk. It does not invent metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import atomic_json, read_csv, read_json


def write_report(report_dir: Path) -> None:
    report_dir = Path(report_dir)
    manifest = read_json(report_dir / "manifest.json", {})
    recommendation = read_json(report_dir / "provisional_recommendation.json", {})
    coverage = read_json(report_dir / "coverage.json", {})
    qc = read_json(report_dir / "QC.json", {})
    blockers = (report_dir / "BLOCKERS.md").read_text(encoding="utf-8") if (report_dir / "BLOCKERS.md").is_file() else ""
    lines = [
        "# Adaptive0 NID 两频阶段性审计",
        "",
        f"范围：`{manifest.get('scope') or 'unknown'}`。这不是四频正式分类，文件里也不会出现 `final_four_frequency`。",
        "两频共识只描述 30min 和 1h 这两份独立 checkpoint。四频重算时应当把四个频率重新等权平均，不能把这份两频结果再当作第三个模型。",
        "分类对后续 ST24+PE8 是否有用，要等那次训练，本报告不回答。",
        "",
        "## Q1 输入身份与性能",
        "",
    ]
    lines.extend(_q1(report_dir, coverage, qc))
    lines.extend(["", "## Q2 空间表征的谱", ""])
    lines.extend(_table_preview(report_dir / "tables" / "representation_spectrum.csv", "有效秩定义在 spectrum 表的 effective_rank_definition 列：中心化后奇异值能量份额的指数熵。"))
    lines.extend(["", "## Q3 表征相似性", ""])
    lines.extend(_table_preview(report_dir / "tables" / "representation_similarity.csv", "比较前核对了道路顺序哈希。顺序不同的来源不会逐元素比较。"))
    lines.extend(["", "## Q4–Q5 聚类、K 和稳定性", ""])
    lines.extend(_q45(report_dir, recommendation))
    lines.extend(["", "## Q6 训练过程", ""])
    snapshots = coverage.get("epoch_snapshots") or {}
    if snapshots and any(snapshots.values()):
        lines.append("找到了真实保存的 NID 数组，轨迹见 `tables/snapshot_trajectory.csv`。没有补造缺失 epoch。")
    else:
        lines.append("Q6 的时序覆盖不足：运行目录里没有逐 epoch 的 NID 表，只有流入选择和损失选择这两份 checkpoint。两者的差异在相似性表里，不能当成训练曲线。")
    lines.extend(["", "## Q7 交通语义和重建难度", ""])
    lines.extend(_q7(report_dir, coverage))
    lines.extend(["", "## Q8–Q10 逐道路标签、共识和交付", ""])
    lines.extend(_q810(report_dir, recommendation, manifest))
    lines.extend(["", "## GPU 干预", ""])
    lines.extend(_gpu(coverage))
    lines.extend(["", "## 阻塞与限制", "", blockers.strip() or "没有阻塞项。", ""])
    lines.append("测试集指标只在 Q1 里描述，没有用来选 K、做预处理、选 checkpoint、挑干预窗口或改任何超参数。")
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
        if row.get("status") not in {"described", "reference_unavailable", "primary_metrics_missing"}:
            continue
        if row.get("status") != "described":
            lines.append(
                f"| {row.get('frequency')} | {row.get('split')} | {row.get('reference')} |  |  |  |  | "
                f"{row.get('status')} {row.get('reason') or ''} |"
            )
            continue
        if row.get("metric") not in {"mae", "inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae"}:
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


def _q45(report_dir: Path, recommendation: dict[str, Any]) -> list[str]:
    detail = next((item.get("detail") for item in (read_json(report_dir / "QC.json", {}).get("checks") or []) if item.get("name") == "consensus_maps"), "")
    lines = [
        "每个可用 NID 都在原始 16 维上做了 K=2..16。raw 保留模长；row_l2 把非零行除以自身 L2，零范数行留在原点并单独计数，没有做逐维 z-score。",
        "每个候选是 20 次 KMeans（种子 42–61，`n_init=1`，`k-means++`）。代表划分是 inertia 最小的一次，相同 inertia 取较小种子。",
        "两频主流程要发布 2 种预处理 × 15 个 K，共 30 份共识，对应 60 个 Adaptive0 聚类分片。历史参照和 GPU replay 不计入这个分母。缺任何一份，本轮 QC 和退出状态都是未完成，已经写出的候选仍然保留。",
        f"本轮发布情况：{detail or '见 QC.json'}。",
        "PCA 只出现在图里，不参与聚类。参照模型的划分只做同频 ARI/NMI，不进入共识矩阵。",
        "",
    ]
    if not recommendation:
        lines.append("候选汇总还没有生成。")
        return lines
    selected = recommendation.get("selected")
    if selected:
        lines.append(f"暂定推荐是 `{selected.get('preprocess')}` K={selected.get('k')}，路径 `{selected.get('path')}`。这是 provisional，不是四频定论。")
    else:
        lines.append("没有唯一推荐：`selected=null`。全部候选地图仍然保留。")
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
        "训练集画像只使用两份 Adaptive0 已核验且彼此相同的 train 日期，每个目标文件只计一次。日历只提供这些日期的 `arranged_rest`，不用日历自己的 train 清单，也不从验证或测试补日期。",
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
    lines.append(f"已发布候选地图 {len(published)} 份，索引覆盖 0..1405，类编号是连续的 0..K-1。")
    if recommendation.get("selected"):
        lines.append(f"机器可读推荐指向 `{recommendation['selected'].get('path')}`。")
    else:
        lines.append("机器可读推荐是 `selected=null`。")
    unstable = manifest.get("unstable_note")
    if unstable:
        lines.append(str(unstable))
    lines.append("GPU3 完成后可以用同一入口把频率改成 `30min,1h,2h,day` 并换一个新的 audit id 重算四频共识。")
    return lines


def _gpu(coverage: dict[str, Any]) -> list[str]:
    gpu = coverage.get("gpu") or {}
    if not gpu:
        return ["这次没有运行 GPU replay。共识标签不依赖它。窗口若运行，会按 seed、split 日期、day_type 和时段冻结，随机对照的均值只包含标记为可比的抽取。"]
    lines = []
    for frequency, item in gpu.items():
        lines.append(f"- {frequency}: {item.get('status')}。{item.get('reason') or ''}")
    lines.append("干预不改 checkpoint，也不改 CPU 已经写下的候选标签。单个随机 draw 不会被写成均值。")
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
