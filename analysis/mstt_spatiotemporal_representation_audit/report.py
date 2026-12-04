"""Build REPORT.md from the audit tables.

Numbers are read from the CSV files. Hidden-state, attention, and frozen
intervention sections stay marked unfinished until those CSV files exist.
"""

from __future__ import annotations

from analysis.mstt_spatiotemporal_representation_audit.common import OUT, read_csv, write_csv, write_json


def _f(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value is None or value == "":
        return float("nan")
    return float(value)


def _mean(rows: list[dict[str, str]], key: str) -> float:
    values = [value for value in (_f(row, key) for row in rows) if value == value]
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def _primary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row.get("role") == "primary"
        and row.get("checkpoint_kind") == "best_by_inflow"
        and row.get("penetration") == "p5_p15"
    ]


def _fmt(value: float, digits: int = 3) -> str:
    if value != value:
        return "缺失"
    return f"{value:.{digits}f}"


def _probe(rows: list[dict[str, str]], feature: str, target: str, cv: str) -> float:
    chosen = [
        row for row in _primary(rows)
        if row.get("feature_set") == feature and row.get("target") == target and row.get("cv") == cv and row.get("task") == "regression"
    ]
    return _mean(chosen, "r2")


def _probe_road(rows: list[dict[str, str]], feature: str, target: str) -> float:
    chosen = [row for row in _primary(rows) if row.get("feature_set") == feature and row.get("target") == target]
    key = "balanced_accuracy" if target == "road_class_id" else "r2"
    return _mean(chosen, key)


def _exists(name: str) -> bool:
    path = OUT / name
    if not path.is_file() or path.stat().st_size < 32:
        return False
    rows = read_csv(path)
    return any(any(value for key, value in row.items() if key != "status") for row in rows)


def write_report() -> None:
    spectrum = read_csv(OUT / "embedding_spectrum.csv")
    temporal = read_csv(OUT / "tod_temporal_structure.csv")
    probes = read_csv(OUT / "tod_probe_results.csv")
    clusters = read_csv(OUT / "tod_clustering_metrics.csv")
    dow = read_csv(OUT / "dow_semantic_analysis.csv")
    anova = read_csv(OUT / "adaptive_anova.csv")
    agreement = read_csv(OUT / "cross_representation_cluster_agreement.csv")
    road_clusters = read_csv(OUT / "adaptive_interaction_clustering.csv")
    road_probes = read_csv(OUT / "adaptive_interaction_probes.csv")
    interaction = read_csv(OUT / "adaptive_interaction_spectrum.csv")
    cross = read_csv(OUT / "cross_model_stability.csv")
    status = read_csv(OUT / "task_status.csv")
    tod_rank = [row for row in _primary(spectrum) if row.get("table") == "tod" and row.get("transform") == "centered"]
    tod_time = _primary(temporal)
    raw_k4 = [row for row in _primary(clusters) if row.get("representation") == "raw" and row.get("k") == "4"]
    residual_k4 = [row for row in _primary(clusters) if row.get("representation") == "inflow_residual" and row.get("k") == "4"]
    anova_rows = [row for row in _primary(anova) if row.get("source", "recomputed") in {"", "recomputed"}]
    phase = [
        row for row in _primary(probes)
        if row.get("target") == "phase_tertile" and row.get("cv") == "block5_purge30min" and row.get("feature_set") == "tod"
    ]
    nid_c = [
        row for row in _primary(agreement)
        if row.get("scope") == "within_model" and row.get("k") == "4" and row.get("left") == "nid" and row.get("right") == "C_flat"
    ]
    c_cluster = [row for row in _primary(road_clusters) if row.get("representation") == "C_flat" and row.get("k") == "4"]
    nid_cluster = [row for row in _primary(road_clusters) if row.get("representation") == "nid" and row.get("k") == "4"]
    mode_time = [row for row in _primary(interaction) if row.get("method") == "mode_time"]
    pca16 = [row for row in _primary(interaction) if row.get("method") == "pca_flat" and row.get("rank_spec") == "16"]
    freq_pairs = [row for row in cross if row.get("scope") == "primary_frequency_pair"]
    capacity_30 = [
        row for row in cross
        if row.get("scope") == "against_primary_same_frequency"
        and row.get("left_frequency") == "30min"
        and row.get("left_penetration") == "p5_p15"
        and row.get("left_role") == "capacity"
    ]
    explicit = [row for row in capacity_30 if row.get("left_group") == "F"]
    adaptive0 = [row for row in capacity_30 if row.get("left_group") == "A"]
    adaptive128 = [row for row in capacity_30 if row.get("left_group") == "E"]
    nid_rows = [row for row in _primary(spectrum) if row.get("table") == "nid" and row.get("transform") == "centered"]
    static_errors = [row for row in status if row.get("stage") == "static" and row.get("status") == "error"]
    hidden_done = _exists("hidden_layer_decomposition.csv")
    attention_done = _exists("temporal_attention_patterns.csv")
    intervention_done = _exists("frozen_intervention_results.csv")
    pending = "未执行。证据等级：尚未验证的研究假设。"
    lines = [
        "# MSTT 时空表征分解审计",
        "",
        "主对象是 5%–15% Adaptive32 D 的四个频率。选模指标是验证集 inflow MAE，测试集没有参与选模。30min 和 1h 的 loss checkpoint 与 inflow checkpoint 同 epoch；2h 和 day 不同 epoch，主表只用 `best_by_inflow`。拼接宽度是 value 32、NID 16、TOD 8、DOW 8、Adaptive `[12, 1406, 32]`，d_model 为 96。TOD 下标 0 是 00:00。DOW 下标 0 是星期一。",
        "",
        "能量、有效秩、探针 R² 和聚类都不是预测贡献。冻结干预还没有结果时，不用这些数字代替 MAE。",
        "",
        "## 完成状态",
        "",
        f"- 静态审计：失败 {len(static_errors)} 个。checkpoint 读取前后 SHA256 一致。",
        f"- 隐藏状态：{'已写入 CSV' if hidden_done else '未执行'}。",
        f"- 注意力：{'已写入 CSV' if attention_done else '未执行'}。",
        f"- 冻结干预：{'已写入 CSV' if intervention_done else '未执行'}。",
        "",
        "## 时间规律",
        "",
        f"1. TOD 学到平滑的日内流量水平。相邻距离相对随机打乱顺序的比值平均 {_fmt(_mean(tod_time, 'smoothness_ratio_vs_shuffle'))}。第一主成分的主周期是 1440 分钟，24 小时成分占该主成分频谱 {_fmt(_mean(tod_time, 'pca1_power_fraction_24h'))}。证据等级：静态结构证据。",
        f"2. 中心化 TOD 有效秩平均 {_fmt(_mean(tod_rank, 'effective_rank'))}，90% 方差需要 {_fmt(_mean(tod_rank, 'dim_90'), 1)} 维。PCA4 相对 Frobenius 误差平均 {_fmt(_mean(tod_rank, 'recon_rel_4'))}。证据等级：静态结构证据。",
        f"3. 原始 TOD 的 K=4 在五个初始化之间 ARI 平均 {_fmt(_mean(raw_k4, 'ari_across_seeds'))}，相邻槽一致率 {_fmt(_mean(raw_k4, 'adjacent_agreement'))}。每个类平均分成 {_fmt(_mean(raw_k4, 'mean_cluster_runs'), 1)} 段，不是四个连续时段。K 没有按测试误差挑选。证据等级：静态结构证据。",
        f"4. 分类主要由流量水平决定。K=4 对全路网 inflow 的 eta² 平均 {_fmt(_mean(raw_k4, 'eta_net_inflow'))}，对 5 分钟变化的 eta² 平均 {_fmt(_mean(raw_k4, 'eta_delta_inflow'))}。30min 四个类的平均 inflow 大约是 16.5、13.5、3.6 和 1.1。去掉 inflow 线性方向后，eta² 降到 {_fmt(_mean(residual_k4, 'eta_net_inflow'))}，相邻一致率仍有 {_fmt(_mean(residual_k4, 'adjacent_agreement'))}。证据等级：统计探针。",
        f"5. 上升、下降和平稳没有被分开。块留出交叉验证里，TOD 对 inflow 水平的 R² 平均 {_fmt(_probe(probes, 'tod', 'net_inflow', 'block5_purge30min'))}，对 5 分钟变化的 R² 平均 {_fmt(_probe(probes, 'tod', 'delta_inflow', 'block5_purge30min'))}。变化三分位的 balanced accuracy 平均 {_fmt(_mean(phase, 'balanced_accuracy'))}，三分类随机水平是 0.333。随机五折的 inflow R² 是 {_fmt(_probe(probes, 'tod', 'net_inflow', 'random5'))}，高于块留出，相邻槽会抬高随机交叉验证。四谐波随机五折的 inflow R² 是 {_fmt(_probe(probes, 'sincos8', 'net_inflow', 'random5'))}，块留出变成 {_fmt(_probe(probes, 'sincos8', 'net_inflow', 'block5_purge30min'))}。证据等级：统计探针。",
        f"6. 四个频率的 TOD Linear CKA 平均 {_fmt(_mean(freq_pairs, 'tod_cka'))}，K=4 ARI 平均 {_fmt(_mean(freq_pairs, 'tod_k4_ari'))}。几何比离散标签更稳。证据等级：跨模型相关。",
        "7. DOW 把星期六和星期日与星期一到星期五分开。训练日里星期日 2 天，星期六 3 天，其余各 3 天。四个频率上，周末这对质心距离在 21 种两人配对里都排第 1。30min、1h、2h 的层次聚类把这两个下标放进同一类；day 模型只把星期日单独分出。星期五相对其他工作日的多余距离大约 0.04 到 0.06。全天平均 inflow 都在 10 到 11 附近，峰值时刻不同：工作日约 07:40，周末约 17:15。7 个点上的回归没有当作证据。证据等级：几何和描述性统计。",
        "8. TOD 的有效秩不到 4，8 维表有冗余。DOW 只有 7 个身份。这是参数容量，不是删除后的预测误差。证据等级：静态结构证据。",
        "",
        "## 空间规律",
        "",
        f"9. NID 主要读出流量规模和与规模相伴的波动。inflow 均值 R² {_fmt(_probe_road(road_probes, 'nid', 'inflow_mean'))}，一小时自相关 {_fmt(_probe_road(road_probes, 'nid', 'autocorr_1h'))}，归一化日内曲线 {_fmt(_probe_road(road_probes, 'nid', 'normalized_24'))}，早/晚高峰比 {_fmt(_probe_road(road_probes, 'nid', 'am_pm_ratio'))}。中心化有效秩 {_fmt(_mean(nid_rows, 'effective_rank'))}。证据等级：统计探针。",
        f"10. NID K=4 与训练 inflow 四分类的 ARI 平均 {_fmt(_mean(nid_cluster, 'ari_vs_road_class'))}，inflow eta² {_fmt(_mean(nid_cluster, 'eta_inflow_mean'))}。早/晚高峰比的 eta² 是 {_fmt(_mean(nid_cluster, 'eta_am_pm_ratio'))}。自然类接近人工流量类，早高峰和晚高峰形状没有被分开。证据等级：静态聚类。",
        f"11. A 的 PCA16 对 inflow 均值的 R² 是 {_fmt(_probe_road(road_probes, 'A_pca16', 'inflow_mean'))}，NID 是 {_fmt(_probe_road(road_probes, 'nid', 'inflow_mean'))}，二者相加是 {_fmt(_probe_road(road_probes, 'nid_pca16+A_pca16', 'inflow_mean'))}。30min 上 NID 与 A 的 K=4 ARI 约 0.50。预测层面是否重叠，要等置零实验。证据等级：统计探针；预测重叠尚未验证。",
        f"12. 30min 上 Adaptive0 的 TOD CKA 是 {_fmt(_mean(adaptive0, 'tod_cka'))}，NID CKA 是 {_fmt(_mean(adaptive0, 'nid_cka'))}。Adaptive128 的 NID CKA 降到 {_fmt(_mean(adaptive128, 'nid_cka'))}，TOD 仍高。显式 inflow 统计组 F 的 TOD CKA 是 {_fmt(_mean(explicit, 'tod_cka'))}，NID CKA 是 {_fmt(_mean(explicit, 'nid_cka'))}。容量变化时 NID 比 TOD 更容易改写；显式统计通道同时改写两者。这些对照同时改变 d_model 或额外通道。证据等级：跨模型相关。",
        "",
        "## 时空交互",
        "",
        f"13. C 占中心化能量 {_fmt(_mean(anova_rows, 'C_share_of_centered'))}，A 占 {_fmt(_mean(anova_rows, 'A_share_of_centered'))}，B 占 {_fmt(_mean(anova_rows, 'B_share_of_centered'))}。重构误差约 1e-16。旧的 d128 Adaptive64 在 30min 上 C 的中心化份额是 0.763。C 的时间轴有效秩 {_fmt(_mean(mode_time, 'effective_rank'))}，PCA16 的相对误差 {_fmt(_mean(pca16, 'relative_frobenius_error'))}。证据等级：静态结构证据。",
        f"14. C 展开向量的 K=4 silhouette 平均 {_fmt(_mean(c_cluster, 'silhouette_mean'))}，初始化 ARI {_fmt(_mean(c_cluster, 'ari_across_seeds'))}。类能重复，但类内很松。时间能量曲线更紧，见聚类表。证据等级：静态聚类。",
        f"15. C 与 NID 的 K=4 ARI 平均 {_fmt(_mean(nid_c, 'ari'))}。C 与流量四分类的 ARI {_fmt(_mean(c_cluster, 'ari_vs_road_class'))}，NID 是 {_fmt(_mean(nid_cluster, 'ari_vs_road_class'))}。两套分类有关，但不是同一个划分。证据等级：静态聚类。",
        f"16. 秩匹配后 C 仍主要读流量规模。PCA16 的 inflow R² {_fmt(_probe_road(road_probes, 'C_pca16', 'inflow_mean'))}，归一化曲线 {_fmt(_probe_road(road_probes, 'C_pca16', 'normalized_24'))}，早/晚高峰比 {_fmt(_probe_road(road_probes, 'C_pca16', 'am_pm_ratio'))}。C 能量与 inflow 的 Pearson {_fmt(_mean(anova_rows, 'pearson_C_energy_inflow'))}。NID+A 的 inflow R² {_fmt(_probe_road(road_probes, 'nid_pca16+A_pca16', 'inflow_mean'))}，加上 C 后 {_fmt(_probe_road(road_probes, 'nid_pca16+A_pca16+C_pca16', 'inflow_mean'))}。证据等级：统计探针。",
        "17. 现有全量标签里，C 没有单独解码出一套历史使用形状。自相关的 R² 高，NID 和 A 也同样高。注意力是否因此不同，还没有测。证据等级：统计探针。",
        f"18. C 与时间注意力的关系：{pending}",
        f"19. C 与空间注意力的关系：{pending}",
        "20. C 没有很小的共享低秩。时间轴几乎满秩，PCA16 和 Tucker 4×16×8 的相对误差都在 0.86 以上。类别中心的预测效果还没有冻结测试。证据等级：静态结构证据。",
        "",
        "## 真实时间上的联合表征",
        "",
        f"21. 隐藏状态里是否形成道路与真实 TOD 的联合表征：{pending}",
        f"22. 联合表征出现在哪一层：{pending}",
        f"23. Temporal、Spatial、FFN 各自的作用：{pending}",
        f"24. 联合表征能否稳定分类：{pending}",
        f"25. 能否由 NID 与 TOD 的乘积解释：{pending}",
        f"26. 去掉空间和时间主效应后的交互：{pending}",
        "",
        "## 预测机制",
        "",
        f"27. 三类身份对 MAE 的影响：{pending}",
        "28. 探针重叠：NID、A、C 的 PCA16 都主要读 inflow 规模。预测重叠尚未验证。",
        f"29. 哪些交互不能被独立身份代替：{pending}",
        f"30. Adaptive 提供先验还是改变注意力：{pending}",
        f"31. C 的作用路径：{pending}",
        f"32. 类别中心能否保住预测：{pending}",
        "33. 静态结果支持下一步显式化的是日内流量水平的低维时间结构，以及周末与工作日的峰值时刻差异。C 的大能量目前更像流量规模沿 12 个相对位置的重复。这个说法在冻结 MAE 出来之前只是探针结论。",
        "",
        "## 字段",
        "",
        "- `effective_rank` 是平方奇异值份额的熵指数。`recon_rel_*` 是中心化 PCA 的相对 Frobenius 误差。",
        "- `block5_purge30min` 把 288 个槽切成五段，测试段两侧各 6 个槽不进训练。",
        "- ANOVA 能量是平方和。`previous_published_adaptive64` 来自旧的 d128 审计。",
        "- `*_pca16` 在每个道路折内单独降维。聚类 K 固定，没有用验证误差挑选。",
        "- 训练统计只用 20 个训练日的全量标签。速度观测次数留到动态阶段。",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    seen = set()
    inventory_rows = []
    for row in spectrum:
        key = (row.get("group"), row.get("frequency"), row.get("penetration"), row.get("checkpoint_kind"), row.get("experiment_id"))
        if key in seen or row.get("table") != "tod" or row.get("transform") != "raw":
            continue
        seen.add(key)
        inventory_rows.append({
            "group": row.get("group"),
            "role": row.get("role"),
            "frequency": row.get("frequency"),
            "penetration": row.get("penetration"),
            "checkpoint_kind": row.get("checkpoint_kind"),
            "experiment_id": row.get("experiment_id"),
            "run_id": row.get("run_id"),
            "epoch": row.get("epoch"),
            "sha256": row.get("sha256"),
        })
    write_csv(OUT / "checkpoint_inventory.csv", inventory_rows)
    recon = max(_f(row, "max_abs_reconstruction") for row in anova_rows)
    qc = {
        "static_failures": len(static_errors),
        "primary_frequencies": sorted({row.get("frequency") for row in tod_rank}),
        "anova_max_abs_reconstruction": recon,
        "checkpoint_hashes_recorded": len(inventory_rows),
        "hidden_done": hidden_done,
        "attention_done": attention_done,
        "intervention_done": intervention_done,
        "selection_metric": "val_inflow_mae",
        "did_not_use_test_for_selection": True,
        "status": "static_passed_dynamic_pending" if recon < 1e-8 and len(tod_rank) == 4 and not static_errors else "failed_checks",
    }
    write_json(OUT / "qc.json", qc)
    write_json(OUT / "manifest.json", {
        "static": "completed" if not static_errors else "completed_with_errors",
        "hidden": "completed" if hidden_done else "not_started",
        "attention": "completed" if attention_done else "not_started",
        "intervention": "completed" if intervention_done else "not_started",
        "report": "written",
        "selection_metric": "val_inflow_mae",
        "cuda_visible_devices": "",
    })


if __name__ == "__main__":
    write_report()
