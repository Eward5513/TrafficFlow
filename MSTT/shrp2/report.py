"""Readable, paired comparisons. Full numeric precision lives in the audit tables."""
from .inputs import FREQ
from .protocol import ARMS, REFERENCE, BATCH, GEN, audit_path


def narrative(stats, qc, states):
    values = {(r["frequency"],r["arm"],r["split"],r["scene"]):r for r in stats}
    frequencies = (*FREQ,"equal")
    labels = {"30min":"30min","day":"day","equal":"两频等权"}
    arms = REFERENCE[:1]+("TimeE-6",)+REFERENCE[1:]
    def score(f,a,split="test",scene="all"):
        return values[f,a,split,scene]
    def beats(r):
        return "降低" if r["difference"]>0 else "增加" if r["difference"]<0 else "持平"

    lines = ["# SHRP2 Chicago 末片重建与速度、计数的联合增益", "",
             "## 测试集全路网流入 MAE", "",
             "单位为每条有向路段每五分钟的经过次数。表中为车辆抽样 42–46 的均值 ± 样本标准差，越低越好。", "",
             "| 频率 | TimeE-4 | TimeE-6 | STAEformer | STID |","|---|---:|---:|---:|---:|"]
    for f in frequencies:
        cells = [f"{score(f,a)['mean']:.6f} ± {score(f,a)['sd']:.6f}" for a in arms]
        lines.append("| "+labels[f]+" | "+" | ".join(cells)+" |")
    for f in frequencies:
        rank = sorted(arms,key=lambda a:score(f,a)["mean"])
        lines.extend(["", f"{labels[f]} 的最低误差来自 {rank[0]}。"+ "。".join(
            f"相对 {a}，TimeE-6 的流入 MAE {beats(score(f,a))} {abs(score(f,a)['difference']):.6f}"
            f"（{abs(score(f,a)['percent']):.2f}%），配对改善 {score(f,a)['wins']}/5" for a in REFERENCE)+"。"])
    lines.extend(["", "## 试验范围与选轮", "",
        "使用 chicago_1000_v1/g01，物理量 shrp2_interval_v1，速度 shrp2_completed_speed_v1，日程 shrp2_chicago_variable_v1。"
        "按 AMS 原序保留 4,805 条有向路段及真实零值。每场景 1,000 分钟，200 片，每个 12 片窗口重建末片，目标为片号 11–199。"
        "30min 有 34 段，末段 10 分钟。day 整场景固定。两个频率范围均为 5%–15%。",
        "", "训练使用 A+C 的 01、03、06、08 共 756 窗，验证为 B 的 02、07，测试为 E 的 05、10，各 378 窗，排除 D。"
        "日程、拟合、模型及训练采样种子均为 42。仅使用已发布的抽样观测，速度按有效经过的退出片归属。"
        "日历未知，day_index 保留 −1。TimeE 按候选工作日 0 和逐片小时编码，两个基线使用同一星期占位 0 和整数片号。",
        "", "TimeE 使用投影后四态原量纲 MAE 加 0.5 倍投影前 MAE，按验证流入 MAE 选主轮，按训练目标另存副权重。"
        "STAEformer 训练损失为 Huber，最多 300 轮，耐心 20。STID 用 MAE。两个基线按四态 MAE 选轮。"
        "TimeE 与 STID 各 100 轮。均取五采样验证均值最小的最早轮。严格回载并复核后才开放测试。"
        "四模型统一以主权重的全路流入 MAE 比较。两频等权先在同一采样内平均，再对五次求均值和 ddof=1 标准差。",
        "", "## 五次抽样与验证到测试的变化", "",
        "| 频率 | 模型 | 划分 | 42 | 43 | 44 | 45 | 46 | 均值 | 样本标准差 | 测试减验证 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for f in frequencies:
        for a in arms:
            for split in ("validation","test"):
                r = score(f,a,split)
                cells = [f"{r['seed_'+str(s)]:.6f}" for s in range(42,47)]
                diff = r["mean"]-score(f,a,"validation")["mean"]
                change = f"{diff:+.6f}" if split == "test" else "—"
                lines.append(f"| {labels[f]} | {a} | {split} | "+" | ".join(cells)+
                             f" | {r['mean']:.6f} | {r['sd']:.6f} | {change} |")
    lines.extend(["","## 两个测试场景的配对比较", "",
        "差值为参照模型减 TimeE-6，正值表示改善。相对差以参照模型的均值为分母。改善次数只计严格正差。", "",
        "| 频率 | 场景 | 参照 | 参照 MAE | TimeE-6 MAE | 差值 | 相对差 | 改善 | 未改善采样 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|"])
    for f in frequencies:
        for day in ("all","day_05","day_10"):
            for a in REFERENCE:
                r = score(f,a,scene=day)
                miss = "、".join(str(s) for s in range(42,47) if r["diff_"+str(s)] <= 0) or "无"
                lines.append(f"| {labels[f]} | {day} | {a} | {r['mean']:.6f} | "
                             f"{score(f,'TimeE-6',scene=day)['mean']:.6f} | {r['difference']:+.6f} | "
                             f"{r['percent']:+.2f}% | {r['wins']}/5 | {miss} |")
    lines.extend(["","## 适用范围", "",
        "TimeE-4 与 TimeE-6 同频的公共参数初值和逐轮样本顺序一致。速度、计数和辅助门控同时变化，只能估计联合效应。"
        "每个条件仅有一个模型初始化。五次波动只反映车辆抽样，两个 E 组场景不足以推断长期泛化。"
        "验证和测试的需求组不同，跨划分误差变化还受流量水平影响。四态代数闭合也无法独立证明区间数据的物理准确度。",
        "", "## 运行和证据", "",
        f"GPU2 使用 {qc['gpu']} 串行执行。等待记录 {qc['wait_events']} 次，控制器失败记录 {len(qc['failures'])} 次。"
        "原始运行的 dispatch.json、logs 和审计 execution 目录保留派发、进程、恢复与退出证据。主轮从 1 起计。", "",
        "| 频率 | 模型 | 主轮/训练轮数 | 运行秒数 | 显存峰值 MiB | 重算误差上限 | run |",
        "|---|---|---:|---:|---:|---:|---|"])
    for r in qc["results"]:
        lines.append(f"| {r['frequency']} | {r['arm']} | {r['best']}/{r['epochs']} | {r['seconds']:.1f} | "
                     f"{r['peak_mib']:.1f} | {r['metric_max_delta']:.3g} | {r['run']} |")
    lines.extend(["", "每个采样每个评估划分有 1,816,290 个流入点。40 组验证和 40 组测试按原有道路和时间顺序核对。"
        "未裁剪负值或舍入。逐点输入和标签最大差为 0。TimeE 投影后最大绝对残差"
        f"为 {max(r['projected_residual_max'] for r in qc['results']):.6g}。"
        "独立使用 float64 计算流入 MAE、RMSE、WAPE 及各态 MAE。WAPE 为绝对误差和除以真值绝对值和的百分比，"
        "零分母单列。draws.csv 含逐场景及逐采样值，paired.csv 含配对差，runs.csv 给出权重摘要。", "",
        f"CPU2 路径均相对于正式输出根。批次 {BATCH}，代次 {GEN}。联合审计在 {audit_path()}，"
        "manifest.json 覆盖正文、运行日志、质检与分表。sources.json 关联下列训练原件及回执。逐点原件在各 run 的 predictions/seed_*/ 下。",""])
    for state in states:
        ref = state["receipt"]
        lines.append(f"- {ref['path']} （{ref['files']} 件，{ref['bytes']} 字节），回执 {ref['receipt']}")
    return "\n".join(lines)+"\n"
