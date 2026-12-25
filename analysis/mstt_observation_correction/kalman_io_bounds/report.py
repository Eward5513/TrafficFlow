"""The same audited cells feed a frequency report and the equal-frequency narrative."""
from . import ARMS, BASES, BATCH, BOUNDS, DATES, FREQ, STATES
from .reduce import CONTRASTS, ratio
from .science import CELLS, DIRECTION, STRATA


def num(v):
    if v is None:
        return "NA"
    if v != 0 and abs(v) < 1e-5:
        return f"{v:.4e}"
    return f"{v:.7f}"


def pct(v):
    if v is None:
        return "NA"
    return (f"{100*v:.4g}" if v and abs(v) < .0001 else f"{100*v:.5f}")+"%"


def join(values, fmt=num):
    return " / ".join(fmt(v) for v in values)


def table(doc, header, rows):
    titles = header.split()
    doc.extend(["| "+" | ".join(titles)+" |", "|"+"---|"*len(titles)])
    for row in rows:
        if len(row) != len(titles):
            raise ValueError((header, row))
        doc.append("| "+" | ".join(str(v) for v in row)+" |")
    doc.append("")


def results_table(doc, panel):
    m, t, n, sums = (panel[k] for k in ("mean", "tails", "n", "sums"))
    doc.extend([f"共 {n:,} 个点，{panel['pairs']:,} 对同日相邻槽。通道组按 I / O / N0 / N1。"
                "流量为辆/5 分钟，存量及残差为辆。平方指标取相应单位的平方。偏差为预测减真值。", ""])
    rows = []
    for a in ARMS:
        p = panel["panels"][a]
        r = t[a+".r"]
        rows.append([a, join(m[a+"."+k] for k in STATES), join(p[k+"rmse"]["mean"] for k in STATES),
                     join(m[a+".bias."+k] for k in STATES), num(m[a+".four"]), num(m[a+".mse"]),
                     join(p[k]["mean"] for k in ("M", "Mrmse")), join(r[k] for k in ("mean", "p99", "maximum")),
                     f"{int(sums[a+'.r.over']):,} / {pct(r['over'])}",
                     join((m[a+".negative."+k] for k in STATES), pct), join((m[a+".below."+k] for k in STATES), pct)])
    table(doc, "输出 四项MAE 四项RMSE 四项偏差 四态MAE 四态MSE M的MAE/RMSE 绝对残差均值/P99/最大 超1e−4数/率 严格负值率 低于各自观测率", rows)
    doc.extend(["严格计数保留极小负数。下表另按低于零或观测超过 1e−9 统计。存量尾部为绝对误差。", ""])
    table(doc, "输出 负值超差率 观测超差率 N0的P99/最大 N1的P99/最大", (
        [a, join((m[a+".negative_tol."+k] for k in STATES), pct), join((m[a+".below_tol."+k] for k in STATES), pct),
         *[join(t[a+".abs."+k][v] for v in ("p99", "maximum")) for k in STATES[2:]]] for a in ARMS))


def contrasts(doc, panel):
    c = panel["contrasts"]
    doc.extend(["### 同键对照", "", "参考减候选为收益，正数改善。括号内除以参考值。顺序为无下界、同下界、同行下界、端到端。", ""])
    metrics = ("I", "O", "Ormse", "four", "mse", "M", "Mrmse", "N0", "N1")

    def effect(item):
        return num(item["gain"])+" ("+pct(item["relative"])+")"

    table(doc, "参考→候选 I流入 O流出 O的RMSE 四态MAE 四态MSE M的MAE M的RMSE N0 N1",
          ([a+"→"+b, *[effect(c[a+">"+b][k]) for k in metrics]] for a, b in CONTRASTS))
    v = c["U>KIO"]
    doc.extend(["流出 MAE 损失占流入收益 "
                +pct(ratio(max(0., -v["O"]["gain"]), v["I"]["gain"]) if v["I"]["gain"] > 0 else None)
                +"。同列同步收益减无下界同步收益得到交互项。", ""])
    table(doc, "下界 I O O的RMSE 四态MAE 四态MSE M的MAE M的RMSE N0 N1",
          ([col[1:], *[num(panel["interaction"][col][k]) for k in metrics]] for col in BOUNDS))
    doc.extend(["相对同列 U，KIO 的实际移动。差为 ΔI−ΔO，与 ΔN1−ΔN0 逐点核对。严格非零可能含浮点尾差。", ""])
    m, t = panel["mean"], panel["tails"]
    table(doc, "下界 四项平均移动 差非零率 差超1e−9率 绝对差均值/P99/最大", (
        [col[1:], join(m["move"+col+"."+k] for k in STATES), pct(m["unequal"+col]),
         pct(t["spread"+col]["over_tol"]), join(t["spread"+col][v] for v in ("mean", "p99", "maximum"))]
        for col in BOUNDS))


def steps(doc, panel):
    m, t, sums = panel["mean"], panel["tails"], panel["sums"]
    doc.extend(["### 抬升与存量补偿", "",
                "b 是逐通道取最大值后的中间量。两列收益分别是 p 减 b、b 减终值。消耗比用补偿引起的误差增加除以第一步收益，负值代表继续改善。"
                "抬升率按至少一项 d>0 统计。末列是相对本行 p 四项绝对误差和增加的严格计数及超过 1e−9 的计数。", ""])
    lifted = [a+c for a in BASES for c in BOUNDS]
    rows = []
    for name in lifted:
        a = name.split("-")[0]
        row = [name, pct(m[name+".active"])]
        for k in ("four", "mse"):
            b = m[name+".b."+k]
            gain, cost = m[a+"."+k]-b, m[name+"."+k]-b
            row.extend([num(b), join([gain, -cost]), pct(ratio(cost, gain))])
        row.extend([join(m[name+".b."+st]-m[name+"."+st] for st in STATES[2:]),
                    f"{int(sums[name+'.worse_strict']):,} / {int(sums[name+'.worse']):,}"])
        rows.append(row)
    table(doc, "输出 抬升率 b四态MAE 两步MAE收益 消耗比 b四态MSE 两步MSE收益 消耗比 补偿N0/N1收益 严格/超差退化数", rows)
    doc.extend(["各行按全量点数给激活率和无条件平均缺口。右侧四项只取严格正幅度。ρ 行取绝对值。补期初与补期末分别为 ρ>0 和 ρ<0。"
                "末两行为补偿使对应存量绝对误差增加的点。", ""])
    rows = []
    fields = ["lift."+k for k in (*STATES, "rho", "start", "end")]+["harm.N0", "harm.N1"]
    for a in lifted:
        for field, label in zip(fields, (*STATES, "ρ", "补期初", "补期末", "期初损害", "期末损害")):
            v = t[a+"."+field]
            rows.append([a, label, v["n"], pct(v["n"]/panel["n"]), num(m[a+"."+field+".sum"]),
                         *[num(v[k]) for k in ("mean", "p95", "p99", "maximum")]])
    table(doc, "输出 移动 正值数 激活率 全量均值 条件均值 P95 P99 最大", rows)


def continuity(doc, panel):
    t = panel["tails"]
    doc.extend(["### 同路跨窗连续性", "",
                "每路每天配对 276 次。左列统计 N1(t)−N0(t+1) 的绝对值，右列先减同键真值差再取绝对值。"
                "每格为均值 / P99 / 最大 / 超 1e−4 率。触发对仅指左窗补期末或右窗补期初，同一掩码重算真值、p、b 和终值。", ""])
    rows = []

    def add(label, k):
        row = [label, t[k+".raw"]["n"]]
        for field in ("raw", "error"):
            v = t[k+"."+field]
            row.append(join(v[key] for key in ("mean", "p99", "maximum"))+" / "+pct(v["over"]))
        rows.append(row)

    for name in ("truth", *ARMS):
        add(name, name+".adj")
    for name in ARMS:
        if "-" in name:
            add(name+" 全量 b", name+".b.adj")
            for k in ("truth", "p", "b", "final"):
                add(name+" 触发 "+k, name+".hit."+k)
    table(doc, "范围 对数 原差绝对值 去真值差绝对误差", rows)


def mechanism(doc, panel):
    m, t, sums = panel["mean"], panel["tails"], panel["sums"]
    doc.extend(["### 无下界时，增量是否指向真值", "",
                f"δ 均值 {num(m['delta'])}，绝对值均值 / P95 / P99 / 最大 "
                +join(t["move"][k] for k in ("mean", "p95", "p99", "maximum"))
                +f"。非零且绝对值不超过 1e−4 的有 {int(sums['tiny']):,} 点。"
                "平方收益逐点分解为 −2eδ 减 δ²。共同流量 M 是进出均值。", ""])
    table(doc, "量 对齐项 移动代价 平方收益", ([k, num(m[k+".alignment"]), num(m[k+".penalty"]),
          num(m["U."+k+"2"]-m["KIO."+k+"2"])] for k in ("O", "M")))
    doc.extend(["前一符号为 I，后一符号为 O。+、=、− 按绝对误差严格改善、相同、恶化划分。"
                "各指标列为正收益总量 / 损害绝对总量 / 净贡献，净贡献除以全量点数。四态先除以四。", ""])

    def values(prefix, k):
        return join([sums[prefix+"."+k+".benefit"], sums[prefix+"."+k+".damage"], m[prefix+"."+k+".net"]])

    table(doc, "I和O 点数 占比 I O 四态 M", ([v, int(sums["joint."+v+".n"]), pct(m["joint."+v+".n"]),
          *[values("joint."+v, k) for k in ("I", "O", "four", "M")]] for v in CELLS))
    labels = ("同向未到", "恰好到达", "过冲改善", "过冲持平", "过冲变差", "反向", "原正确被移动", "零增量")
    table(doc, "流量 方向 点数 占比 正收益/损害/净贡献",
          ([k, label, int(sums[f"direction.{k}.{v}.n"]), pct(m[f"direction.{k}.{v}.n"]), values("direction."+k+"."+v, k)]
           for k in ("I", "O") for v, label in zip(DIRECTION, labels)))
    negative = sums["delta.-.n"]
    doc.extend([f"负增量共 {int(negative):,} 点。下表计算从合规变为违规的点，比例分母为全部负增量点。超差列在两端都按 1e−9 重新判定。", ""])
    table(doc, "通道 违规 新增数 负增量中占比 超差新增数", ([st, k, int(sums["new."+k+"."+st]),
          pct(ratio(sums["new."+k+"."+st], negative)), int(sums["new_tol."+k+"."+st])]
          for st in ("I", "O") for k in ("negative", "below")))


def strata(doc, panel):
    m, sums = panel["mean"], panel["sums"]
    doc.extend(["### 独立分层", "",
                "四套掩码分别按 δ、U 两流量误差同正/同负/异号/含零、末片观测流入和真实流入划分。"
                "真值分层只解释结果。各格依次为层内 U 误差 / 层内 U→KIO 收益 / 本层对全量 U 误差的贡献 / 对全量收益的贡献。"
                "贡献使用全量分母，各层可相加。末列为同好和入好出坏在层内的比例。", ""])
    rows = []
    for g, labels in STRATA.items():
        for label in labels:
            prefix = f"{g}.{label}."
            n = sums[prefix+"n"]
            row = [g+" "+label, int(n), pct(m[prefix+"n"])]
            for k in ("I", "O", "M", "four", "mse"):
                u, v = [prefix+a+"."+k for a in ("U", "KIO")]
                row.append(join([ratio(sums[u], n), ratio(sums[u]-sums[v], n), m[u], m[u]-m[v]]))
            row.append(join((ratio(sums[prefix+"joint."+c], n) for c in ("++", "+-")), pct))
            rows.append(row)
    table(doc, "分层 点数 占比 I O M 四态MAE 四态MSE 同好/入好出坏", rows)
    doc.extend(["各下界使用同一掩码。下表每格为层内 I / O / 四态 MAE / 四态 MSE 相对同列 U 的收益。"
                "用本层占比乘层内收益即对全量的贡献。全部十二列逐层误差总量保存在 summary.json 的 sums。", ""])
    rows = []
    for g, labels in STRATA.items():
        for label in labels:
            prefix = f"{g}.{label}."
            for a in ("KI", "KIO"):
                row = [g+" "+label, a]
                for col in ("", *BOUNDS):
                    row.append(join(ratio(sums[prefix+"U"+col+"."+k]-sums[prefix+a+col+"."+k], sums[prefix+"n"])
                                    for k in ("I", "O", "four", "mse")))
                rows.append(row)
    table(doc, "分层 候选 无 Z X1 X4", rows)


def stability(doc, panel):
    doc.extend(["### 采样与日期的稳定性", "",
                "采样 42–46 共享训练及交通真值。标准差按五次采样的样本标准差计算。留一天时同时去掉当天所有采样和道路。"
                "胜/平/负按严格符号，方括号为最小至最大。翻转只计与全量方向相反。", ""])
    table(doc, "输出 指标 五采样 采样标准差 逐日", (
        [a, k, join(p["seeds"]), num(p["sd"]), join(p["days"])] for a in ARMS for k in ("I", "O", "four")
        for p in [panel["panels"][a][k]]))

    def desc(r):
        return f"{r['wins']}/{r['ties']}/{r['losses']} [{num(r['low'])}, {num(r['high'])}]"

    rows = []
    for a, b in CONTRASTS:
        for k in ("I", "O", "Ormse", "four", "mse", "M", "Mrmse"):
            v = panel["contrasts"][a+">"+b][k]
            rows.append([a+"→"+b, k, num(v["gain"]), *[desc(v[j]) for j in ("seeds", "days", "matrix", "loo")],
                         v["loo"]["flips"]])
    table(doc, "对照 指标 收益 采样 日期 采样×日 留一日 翻转数", rows)


def examples(doc, panel):
    doc.extend(["### 同键实例与反例", "",
                "依次按四态 MAE 最大改善、最大损害、入好出坏中流出损害最大、高流入中四态损害最大、新负流出最低、"
                "KIO-X4 补偿量最大和补偿平方代价最大选点。有下界越真时另列各通道最大差。并列按固定频率、采样、日期、槽、原路序取首。"
                "向量均为 I / O / N0 / N1，r 为守恒残差。每个实例其余输出及中间量见原件。", ""])
    cases = panel["cases"]
    for k in ("best", "damage", "conflict", "high", "negative", "KIO-X4.extreme", "KIO-X4.square_cost",
              *("invalid."+st for st in STATES)):
        if k not in cases:
            continue
        r = cases[k]
        f, s, seed, date = r["key"]
        doc.extend([f"**{k}**　{f} · {s} · 采样 {seed} · {date} · 槽 {r['slot']} · 道路 \x60{r['road']}\x60。"
                    f"δ {num(r['delta'])}，选择量 {num(r['value'])}。", "",
                    f"H {join(r['H'])}，X {join(r['X'])}，y {join(r['y'])}。", ""])
        table(doc, "输出 四态 r", ([a, join(r["outputs"][a]["p"]), num(r["outputs"][a]["r"])]
                                 for a in ("U", "KI", "KIO", "KIO-X4")))
        b = r["outputs"]["KIO-X4"]
        doc.extend([f"KIO-X4 的 b 为 {join(b['b'])}，抬升量 {join(b['d'])}，ρ 为 {num(b['rho'])}。", ""])


def checks(doc, panel):
    qc, rec = panel["qc"], panel["reconciliation"]
    doc.extend(["### 验收", "",
                "各通道观测越过真值点数 "+join((int(panel["sums"]["invalid."+k]) for k in STATES), str)
                +f"。观测本身守恒差非零 {int(panel['sums']['X.residual']):,} 点，真值非零 {int(panel['sums']['y.residual']):,} 点。"
                f"外部对账 {rec['count']} 项，超差 {rec['over']}。未舍入最差项 {rec['worst']['key']}，差 {num(rec['worst']['error'])}。"
                "未舍入绝对容差 1e−9，平方恒等式另加 2e−13 倍对应能量，展示值容差半个末位。各项全键和差保存在原件。", ""])
    rows = []
    for mark in ("F_V", "replay", "KI", "KIO", "net", "mean", "joint_mse", "fourth", ".native", ".balance",
                 ".movement", ".floor", ".flow_gain", ".l1", ".spread"):
        key = max((k for k in qc if k == mark or (mark.startswith(".") and k.endswith(mark))), key=lambda k: qc[k]["max"])
        v = qc[key]
        rows.append([key, num(v["max"]), v["over"], " · ".join(map(str, [*v["key"], v["slot"], v["road"]]))])
    table(doc, "最大差所在项 绝对差 超差数 频率/划分/采样/日期/槽/道路", rows)


def description(doc):
    doc.extend(["## 计算与解释边界", "",
                "宣城 3 秒 independent_fcd_v1，variable_频率_p5_p15，观测键 p5_p15。波动周期与五分钟统计窗不同。"
                "MSTT AllSpC2All 用 12 片重建末片。模型与训练采样、日程种子均为 42。"
                "验证为 2023 年 4 月 22–25 日，测试为 26–30 日。每个采样日按槽 11–287 和 1,406 条原序道路取 389,462 点。"
                "采样等权，跨频等权。RMSE 逐频先合并点再开方，分位数用合并点线性插值。NA 表示空层或零分母。", "",
                "U 为投影后原生值，T=U_I。H 只看前 11 片。以 h=H_I、x=X_I 和封存参数复算 "
                "I_K=T+α(h−T)+β[x−(1−c)h]。c 来自训练采样 42 的充分统计，β=αK，验证五采样最小化流入 MAE。"
                "复算与 F、V 对账后取归档 F，δ=F−T。KI 只换流入，KIO 同时把 δ 加到流出。无新增训练、模型前向、拟合或 GPU。", "",
                "r=N1−N0−I+O。无下界时 KIO 净流入不变、M 移动 δ、r 保留 U 尾差，KI 则为 r(U)−δ。"
                "KI 到 KIO 的四态 MAE 收益等于流出收益的 1/4。U 到 KIO 的四态 MSE 收益等于 M 平方收益的一半。"
                "这些恒等式无法决定收益符号。", "",
                "Z、X1、X4 分别用全零、仅流入为 x 其余零、原始末片四通道 X，各自独立作用于原行 p。"
                "b=max(p,L)，d=b−p，ρ=r(d)。ρ 正时给期初加 ρ，负时给期末加 −ρ。终值保留原行残差，KI 系列仍有守恒缺口。"
                "仅当 y≥L 时，两流量绝对误差各减少自身抬升量，四态 MAE 收益介于 (Σd−|ρ|)/4 与 (Σd+|ρ|)/4。"
                "三角不等式保证前者非负。此界只针对本行无下界起点，不保证单项存量、MSE、跨窗或不同下界间的排序。", ""])


def render(review, base, plan, evidence, results):
    reports = {}
    for f in ("all", *FREQ):
        whole = f == "all"
        freqs = FREQ if whole else (f,)
        if whole:
            doc = [review.strip(), "", " · ".join(f"[{v} 详表]({v}/FULL_REPORT.md)" for v in freqs), ""]
        else:
            doc = [f"# {f} 的 TimeE 进出流量同步修正与四态下界", "", "[总报告](../REPORT.md)", ""]
            for a in ("U", "KI", "KIO", "KIO-X4"):
                m = results[f]["test"]["mean"]
                doc.extend([f"测试 {a} 流入 / 流出 / 四态 MAE "
                            +join(m[a+"."+k] for k in ("I", "O", "four"))+"，平均绝对残差 "+num(m[a+".r"])+"。", ""])
        description(doc)
        for s, title in zip(DATES, ("验证", "测试")):
            panel = results[f][s]
            doc.extend([f"## {title}", ""])
            for func in (results_table, contrasts, steps, continuity, mechanism, strata, stability, examples, checks):
                func(doc, panel)
        doc.extend(["## 证据、版本与恢复", "", f"批次 {BATCH}，代次 {base.name}，计算提交 {evidence['head']}。"
                    "下列正式位置相对 CPU2 输出根。逐个 verified.json 记录相对文件路径、字节数及 SHA-256。"
                    "终稿同名代次的 acceptance.json 与 execution 留存验收关系及执行现场，终稿回执见实验索引。", ""])
        for v in freqs:
            info = plan["frequencies"][v]
            cell = info["cell"]
            doc.extend([f"### {v}", "", f"c={info['c']}，α={cell['alpha']}，β={cell['beta']}，K={cell['K']}。"
                        f"验证目标 {cell['objective']}，锁 SHA-256 {info['fit']['sha']}。"
                        f"H 验证隔离面板 20 个，最大变化 {info['models']['H']['isolation']['max_change']}。", ""])
            for k, pin in info["models"].items():
                doc.append(f"- {k} 第 {pin['epoch']+1} 轮，主权重 {pin['sha']}。{pin['path']} · {pin['archive']['receipt']}")
            doc.append("")
            for label, obj in (("冻结", info["freeze"]), ("系数", info["fit"]["archive"]), ("评分", info["score"]),
                               ("逐点", evidence["points"][v]), ("分频", evidence["summaries"][v])):
                doc.append(f"- {label} {obj['path']} · {obj['receipt']}")
            doc.append("")
        for obj in (plan["signed"]["archive"], plan["previous"], evidence["input"], evidence["summaries"]["all"]):
            doc.append(f"- {obj['path']} · {obj['receipt']}")
        doc.extend(["", "在 CPU2 指定工作树和已配置环境下，先看 state.json 及进程身份，确认旧进程退出。"
                    "原命令会复用已核验分片。仅补报告用第二条，精确提交本批报告和索引后用第三条。", "",
                    "~~~bash", 'export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"',
                    f"export TRAFFICFLOW_BATCH_ID={BATCH} CUDA_VISIBLE_DEVICES=''",
                    'WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"',
                    f"RUN=(python -B -u -m {__package__}.controller)", '"\x24{RUN[@]}" --run',
                    '"\x24{RUN[@]}" --review "$WORK/review.md"', '"\x24{RUN[@]}" --confirm "$(git rev-parse HEAD)"', "~~~", ""])
        target = base/"REPORT.md" if whole else base/f/"FULL_REPORT.md"
        reports[str(target)] = "\n".join(doc).encode()
    return reports
