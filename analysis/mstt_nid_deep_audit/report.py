"""Chinese report assembled from the CSV files already written by the stages."""

from __future__ import annotations

import json
from pathlib import Path

from analysis.mstt_nid_deep_audit.common import OUT, read_csv

CLASS_NAMES = ("very_low", "low", "medium", "high")


def _num(text: str) -> float | None:
    if text in ("", None):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _pick(rows: list[dict], **match) -> list[dict]:
    chosen = []
    for row in rows:
        if all(str(row.get(key)) == str(value) for key, value in match.items()):
            chosen.append(row)
    return chosen


def _mean(rows: list[dict], field: str) -> float | None:
    values = [value for row in rows if (value := _num(row.get(field))) is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "数据不足"
    return f"{value:.{digits}f}"


def write_report() -> None:
    rank = read_csv(OUT / "nid_effective_rank.csv")
    recon = read_csv(OUT / "nid_pca_reconstruction.csv")
    regression = read_csv(OUT / "regression_probe_results.csv")
    classification = read_csv(OUT / "classification_probe_results.csv")
    dimension = read_csv(OUT / "dimension_probe_results.csv")
    residual = read_csv(OUT / "residual_representation_probes.csv")
    joint = read_csv(OUT / "joint_probe_results.csv")
    clusters = read_csv(OUT / "clustering_summary.csv")
    similarity = read_csv(OUT / "nid_adaptive_similarity.csv")
    capacity = read_csv(OUT / "capacity_comparison.csv")
    updates = read_csv(OUT / "nid_parameter_update_summary.csv")
    semantics = read_csv(OUT / "nid_component_semantics.csv")
    primary_rank = _pick(rank, role="primary", checkpoint="best_by_inflow", matrix="centered_pca")
    lines = [
        "# MSTT NID 道路身份嵌入审计",
        "",
        "主对象是 5%–15% 的 Adaptive32 D，`best_by_inflow`。辅助组的 d_model、Adaptive 宽度和渗透率区间不同，不能当成只改 NID 的因果对照。道路级探针说明的是已训练嵌入里的信息能不能被读出来，不是模型对没见过的道路的泛化。",
        "",
        "冻结干预、逐维梯度敏感性和按场景拆开的预测误差还没有跑。那些问题在下面标成尚未执行，不用静态探针代替。",
        "",
        "## 直接回答",
        "",
    ]
    eff = [_num(row["effective_rank"]) for row in primary_rank]
    dims90 = [_num(row["dimensions_for_0.9"]) for row in primary_rank]
    lines.append(f"1. NID 的16维表征实际有效秩是多少？四个频率中心化 PCA 的有效秩平均 {_fmt(_avg(eff))}，90% 方差所需维度平均 {_fmt(_avg(dims90), 1)}。定义是平方奇异值份额的熵指数。证据等级：直接实验证据。")
    recon4 = _pick(recon, role="primary", checkpoint="best_by_inflow", components="4")
    recon8 = _pick(recon, role="primary", checkpoint="best_by_inflow", components="8")
    lines.append(f"2. NID 是否存在明显容量冗余？PCA4 的相对 Frobenius 误差平均 {_fmt(_mean(recon4, 'relative_frobenius'))}，PCA8 平均 {_fmt(_mean(recon8, 'relative_frobenius'))}。参数空间有冗余，但这还不是预测贡献。证据等级：直接实验证据。")
    nid_mean = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="inflow_mean", probe="ridge")
    nid_std = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="inflow_std", probe="ridge")
    lines.append(f"3. NID 主要学习到了哪些交通统计信息？四个频率上，NID 对训练集 inflow 均值的 Ridge R² 平均 {_fmt(_mean(nid_mean, 'r2'))}，对 inflow 标准差平均 {_fmt(_mean(nid_std, 'r2'))}。证据等级：相关性或统计探针证据。")
    raw_curve = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="hourly_inflow_mean_curve", probe="ridge_per_hour")
    norm_curve = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="normalized_hourly_curve", probe="ridge_per_hour")
    lines.append(f"4. NID 是否学习到了流量规模之外的日内交通行为模式？原始 24 小时曲线的逐小时 R² 平均 {_fmt(_mean(raw_curve, 'r2'))}，除以道路均值之后的归一化曲线平均 {_fmt(_mean(norm_curve, 'r2'))}。归一化曲线明显更低时，日内形状大部分只是流量规模的附带信息。证据等级：相关性或统计探针证据。")
    length = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="length", probe="ridge")
    lanes = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="num_lanes", probe="ridge")
    degree = _pick(regression, role="primary", checkpoint="best_by_inflow", representation="nid", target="in_degree", probe="ridge")
    lines.append(f"5. NID 是否学习到了道路物理属性及空间拓扑属性？长度 R² {_fmt(_mean(length, 'r2'))}，车道数 R² {_fmt(_mean(lanes, 'r2'))}，入度 R² {_fmt(_mean(degree, 'r2'))}。坐标和道路类型列不可用。证据等级：相关性或统计探针证据。")
    class_probe = _pick(classification, role="primary", checkpoint="best_by_inflow", representation="nid", label="road_class_4", probe="logistic")
    decile_probe = _pick(classification, role="primary", checkpoint="best_by_inflow", representation="nid", label="flow_decile", probe="logistic")
    lines.append(f"6. NID 能否准确解码四分类和十分类？四分类 balanced accuracy 平均 {_fmt(_mean(class_probe, 'balanced_accuracy'))}，macro-F1 {_fmt(_mean(class_probe, 'macro_f1'))}，序数 MAE {_fmt(_mean(class_probe, 'ordinal_mae'))}。十分类 balanced accuracy 平均 {_fmt(_mean(decile_probe, 'balanced_accuracy'))}。流量统计特征本身可以重建四分类，因为四分类就是由训练 inflow 均值定义的。证据等级：相关性或统计探针证据。")
    cluster4 = _pick(clusters, role="primary", checkpoint="best_by_inflow", representation="nid", algorithm="kmeans", k="4")
    lines.append(f"7. NID 是否自发形成了自然的道路类别？K=4 的 K-Means 与既有四分类的 ARI 平均 {_fmt(_mean(cluster4, 'ari_class4'))}，NMI 平均 {_fmt(_mean(cluster4, 'nmi_class4'))}。K 没有按测试误差挑选。证据等级：相关性或统计探针证据。")
    residual_curve = _pick(residual, role="primary", checkpoint="best_by_inflow", target="normalized_hourly_curve")
    residual_length = _pick(residual, role="primary", checkpoint="best_by_inflow", target="length")
    lines.append(f"8. 去掉流量均值和标准差的线性方向之后，归一化日内曲线 R² 平均 {_fmt(_mean(residual_curve, 'r2'))}，道路长度 R² 平均 {_fmt(_mean(residual_length, 'r2'))}。证据等级：相关性或统计探针证据。")
    cka = _pick(similarity, role="primary", checkpoint="best_by_inflow", right="adaptive_road_main")
    lines.append(f"9. NID 与 Adaptive 道路主效应的 Linear CKA 在四个频率上平均 {_fmt(_mean(cka, 'linear_cka'))}，道路打乱后的 CKA 平均 {_fmt(_mean(cka, 'shuffled_linear_cka'))}。证据等级：相关性或统计探针证据。")
    joint_mean = _pick(joint, role="primary", checkpoint="best_by_inflow", nid="nid16", target="inflow_mean")
    lines.append(f"10. 给定 Adaptive 道路主效应后，NID 对 inflow 均值的边际 R² 平均 {_fmt(_mean(joint_mean, 'delta_nid_r2'))}。这是探针增益，不是互信息。证据等级：相关性或统计探针证据。")
    lines.append("11. NID 与 Adaptive 的分工是否随 Adaptive 容量变化？见 `capacity_comparison.csv`。各组 d_model 同时变化，不能单独归因于 Adaptive 宽度。证据等级：相关性或统计探针证据。")
    cross = [row for row in similarity if row.get("role") == "primary" and ":nid" in str(row.get("right", "")) and row.get("right") != "adaptive_road_main"]
    lines.append(f"12. 四个频率之间以及 5%–35% 同频率 NID 的对齐相似度见 `cross_model_nid_similarity.csv`，记录了 {len(cross)} 条跨模型比较。原始逐元素相关没有拿来当语义一致性。证据等级：相关性或统计探针证据。")
    for number, text in (
        (13, "当前模型是否真正依赖 NID？"),
        (14, "这种依赖主要来自道路类别还是道路个体？"),
        (15, "类别中心替代能否保留预测能力？"),
        (16, "同类别道路之间是否可以交换 NID？"),
        (17, "NID 是否主要帮助低观测量和低渗透率？"),
        (18, "哪些主成分对预测最重要？"),
        (19, "NID 是否强化历史先验、削弱异常状态响应？"),
    ):
        lines.append(f"{number}. {text}冻结干预尚未执行。证据等级：尚未验证的研究假设。")
    rank4 = _pick(dimension, role="primary", checkpoint="best_by_inflow", rank="4")
    rank8 = _pick(dimension, role="primary", checkpoint="best_by_inflow", rank="8")
    rank16 = _pick(dimension, role="primary", checkpoint="best_by_inflow", rank="16")
    lines.append(f"20. 当前证据是否支持优先尝试 NID8？折内 PCA8 的四分类 balanced accuracy 平均 {_fmt(_mean(rank8, 'class_balanced_accuracy'))}，PCA16 平均 {_fmt(_mean(rank16, 'class_balanced_accuracy'))}。这只说明 8 维子空间还能读出类别，不能证明重新训练的 8 维 NID 精度不变。证据等级：相关性或统计探针证据。")
    lines.append(f"21. 当前证据是否支持继续尝试 NID4 或 NID0？PCA4 的四分类 balanced accuracy 平均 {_fmt(_mean(rank4, 'class_balanced_accuracy'))}。NID0 没有冻结置零结果，不能判断预测会不会掉。证据等级：相关性或统计探针证据；NID0 为尚未验证的研究假设。")
    lines.append("22. 显式道路类别嵌入是否具有替代 NID 的潜力？四分类能从 NID 里读出来，但是类别中心替代还没有放进冻结模型。证据等级：尚未验证的研究假设。")
    lines.append("23. 缩减 NID 之后是否值得再做空间专家？上一轮专家网络在完整 NID 上降低了精度。本轮还没有 NID 缩减后的专家干预。证据等级：尚未验证的研究假设。")
    lines.append("24. 下一轮最有价值的正式训练是什么？先等冻结干预比较置零、PCA8、PCA4 和四分类中心。在那之前，不把探针里的低秩当成应该训练的结构。证据等级：尚未验证的研究假设。")
    lines.extend(["", "## 训练更新", ""])
    if updates:
        lines.append(f"D 组 NID 的监控更新汇总有 {len(updates)} 行，来自各运行的 `monitoring/update_modules.csv`，没有重放优化器。")
    else:
        lines.append("没有读到 NID 的参数更新记录。")
    if semantics:
        top = max(semantics, key=lambda row: abs(_num(row.get("pearson")) or 0))
        lines.append(f"与流量统计绝对相关最高的一条主成分记录是 {top['frequency']} PC{top['component']} 对 {top['target']}，Pearson {float(top['pearson']):.3f}。符号不作跨模型比较。")
    lines.extend(["", "## 图表", "", "奇异值、累计方差、维度相关、PCA/t-SNE、秩与分类、NID–Adaptive CKA 在 `figures/`。", ""])
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_nid_deep_audit")
    qc = {
        "cuda_visible_devices": "",
        "checkpoints_read_only": True,
        "shared_folds": "KFold shuffle random_state=42, five folds, reused for every representation",
        "ridge_alpha": 1.0,
        "class_counts": [421, 282, 281, 422],
        "intervention_stage": "not_run",
        "r2_above_one": [row["target"] for row in regression if (_num(row.get("r2")) or 0) > 1.0000001],
    }
    (OUT / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _avg(values: list[float | None]) -> float | None:
    chosen = [value for value in values if value is not None]
    if not chosen:
        return None
    return float(sum(chosen) / len(chosen))


if __name__ == "__main__":
    write_report()
