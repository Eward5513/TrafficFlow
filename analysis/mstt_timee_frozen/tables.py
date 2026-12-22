"""Read sealed scores and original receipts to render Markdown evidence. No model execution."""
from pathlib import Path

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.frozen.protocol import (BRANCH, DAYS, FREQ, KEYS, MODULE, SEEDS, control, read, require,
                                  sha, update)

G = "ABC"
FOCUS = ("F", "EQ", "FIX", "GROUP", "GATE")
MODE = ("直接", "原系数迁移", "重新校准")
SIDE = dict(oof="留一日", full="全验证", test="测试")
N = 277*1406


def fmt(v, p=6):
    return f"{v:.{p}f}"


def sign(v):
    return f"{v:+.6f}"


def pct(x):
    return f"{100*x:.3f}%"


def vec(xs, p=5):
    return " / ".join(fmt(v, p) for v in xs)


def interval(xs):
    return f"{sign(np.min(xs))} 至 {sign(np.max(xs))}"


def record3(xs):
    a = np.asarray(xs)
    return f"{(a>0).sum()}/{(a==0).sum()}/{(a<0).sum()}"


def comparisons():
    for method in FOCUS:
        for first, second in ("AB", "AC", "BC"):
            yield first, method, second, method
    for g in G:
        for k in FOCUS:
            yield g, "E", g, k
        for first, second in (("FIX", "GROUP"), ("GROUP", "GATE"), ("FIX", "GATE"),
                              ("GROUP", "MIX"), ("ROAD", "GATE"), ("TABLE", "GATE"),
                              ("FIX_J", "GATE"), ("GROUP_J", "GATE")):
            yield g, first, g, second


class Report:
    def __init__(self, root, state, freq=None):
        self.root, self.state, self.freq = root, state, freq
        self.schema = read(root/"schema.json")
        self.frozen = read(root/"freeze.json")
        self.rules = self.schema["rules"]
        self.ix = self.rules.index
        self.parts = self.schema["partitions"]
        self.axes = list(range(4)) if not freq else [FREQ.index(freq)]
        self.jobs = state["jobs"]
        with np.load(root/"paired.npz") as a:
            self.paired = {s: a[s][:, self.axes] for s in SIDE}
        self.lines = []
        self.proofs = {}

    def text(self, *lines):
        self.lines.extend([*lines, ""])

    def row(self, *args):
        self.lines.append("|" + "|".join(map(str, args)) + "|")

    def table(self, *args):
        self.row(*args)
        self.row(*(["---"]*len(args)))

    def open(self, title):
        self.text(f"<details><summary>{title}</summary>")

    def close(self):
        self.text("", "</details>")

    def mae(self, g, k, mode=0, lower=0, side="test"):
        return self.paired[side][G.index(g), ..., mode, self.ix(k), lower]

    def summary(self, g, k, mode=0, lower=0, side="test"):
        a = self.mae(g, k, mode, lower, side)
        r = self.mae(g, "E", mode, lower, side)
        return a.mean(), a.mean((0, 1)).std(ddof=1), r.mean()-a.mean(), 1-a.mean()/r.mean()

    def comparison(self, mode, lower, first, k, second, v):
        return self.mae(first, k, mode, lower)-self.mae(second, v, mode, lower)

    def scores(self):
        self.text("## 流入主表", "各列分别列出 MAE ± 抽样样本标准差、绝对收益、相对收益。"
                  "先在同一抽样内合并全部道路点，再按频率等权合并同号抽样。收益以同行口径 E 或 B_K 为参照。")
        for mode, title in enumerate(MODE):
            for lower in (0, 1):
                label = title+("加观测下界" if lower else "原值")
                if mode or lower:
                    self.open(label)
                else:
                    self.text("### "+label)
                self.table("组", "方案", *SIDE.values())
                for g in G:
                    for rule in self.rules:
                        cells = []
                        for side in SIDE:
                            m, sd, gain, ratio = self.summary(g, rule, mode, lower, side)
                            cells.append(f"{fmt(m)} ± {fmt(sd)} · {sign(gain)} · {pct(ratio)}")
                        self.row(g, rule, *cells)
                self.text("")
                if mode or lower:
                    self.close()
        self.text("## 专家数、门控与卡尔曼的配对差", "每行按左项误差减右项误差。表中最后一列是同规则重新校准相对直接迁移系数带来的收益变化。")
        self.table("对照→当前", *MODE, "直接加下界", "迁移加下界", "重校加下界", "重校减迁移")
        for a, k, b, v in comparisons():
            ds = [self.comparison(m, l, a, k, b, v).mean() for l in (0, 1) for m in range(3)]
            self.row(f"{a}.{k}→{b}.{v}", *map(sign, ds), sign(ds[2]-ds[1]))
        self.text("")

    def stability(self):
        self.text("## 测试稳定性", "正/平/负按有符号差的严格正、零、负计数。"
                  "日期与抽样共用真值，不把块数解释为独立复现数。删一范围为每次完整删除对应单位后的净收益。")
        for mode, title in enumerate(MODE):
            for floor in (0, 1):
                self.open(title+("加下界" if floor else "原值"))
                self.table("参照→当前", "平均", "频日", "频抽样", "块", "日抽样", "日",
                           "最差频率·日·抽样", "最差收益", "删一日", "删一频")
                for a, k, b, v in comparisons():
                    d = self.comparison(mode, floor, a, k, b, v)
                    f, t, s = np.unravel_index(d.argmin(), d.shape)
                    groups = [d.mean(2), d.mean(1), d, d.mean(0), d.mean((0, 2))]
                    bydate = (5*d.mean()-groups[-1])/4
                    byfreq = (4*d.mean()-d.mean((1, 2)))/3
                    self.row(f"{a}.{k}→{b}.{v}", sign(d.mean()), *map(record3, groups),
                             f"{FREQ[self.axes[f]]}·{t+26}·{s+42}", sign(d.min()), interval(bydate),
                             interval(byfreq) if not self.freq else "单频")
                self.close()

    def details(self, g, side):
        key = g+"-"+self.freq
        base = self.root/"scores"/key/side
        seeds = []
        for s in SEEDS:
            p = base/f"{s}.npz"
            require(sha(p) == read(p.with_suffix(".json"))["sha256"], p)
            with np.load(p) as a:
                seeds.append(dict(a))
        d = {k: np.stack([entry[k] for entry in seeds]) for k in seeds[0]}
        # Compare against the sealed four-dimensional grid of paired blocks again.
        daily = self.paired[side][G.index(g), 0].swapaxes(0, 1)
        require(np.array_equal(daily, d["totals"][..., 1]/N), key)
        require(np.max(abs(d["parts"][..., 0]-d["totals"][..., 1])) < 1e-6, key)
        require(np.max(abs(d["totals"][:, :, :, :, 0, 1]-d["totals"][:, :, :, :, 1, 1]
                           -d["totals"][:, :, :, :, 0, 5])) < 1e-6, key)
        return d

    def policy(self):
        self.text("## 校准结果", "前三列系数以投影后物理流入 I 为目标，ρ 位于 GROUP 与 GATE 之间。"
                  "J 列在直接四状态上另求。折按整日同步留出，每折 5,841,930 点，完整验证 7,789,240 点。"
                  "加权中位数取较低解再限制到 [0,1]。无增量时回到左端。")
        self.table("组", "留出日", "FIX", "GROUP", "ρ", "四频共享", "K 后 FIX", "K 后 GROUP", "K 后 ρ",
                   "K 后四频共享", "FIX_J", "GROUP_J")
        for g in G:
            key = g+"-"+self.freq
            for fold in ["full", *DAYS["validation"]]:
                cells = []
                for t in ("I", "K", "J"):
                    fit = self.frozen["fits"][t][key][fold]
                    cells += [fmt(fit["FIX"]["t"]), vec([v["t"] for v in fit["GROUP"]], 6)]
                    if t != "J":
                        cells += [fmt(fit["MIX"]["t"]), fmt(fit["POOL"]["t"])]
                self.row(g, "四天" if fold == "full" else fold[-2:], *cells)
        self.text("")
        self.open("分折目标与退化核对")
        self.table("组", "目标", "折", "系数", "拟合前/所选/右端", "零增量/其中零残差", "非零方向平局", "端点", "无支持回退")
        for t in ("I", "K", "J"):
            for g in G:
                for fold, fits in self.frozen["fits"][t][g+"-"+self.freq].items():
                    for name in ("FIX", "GROUP", "MIX", "POOL"):
                        if name not in fits:
                            continue
                        for i, item in enumerate(fits[name] if name == "GROUP" else [fits[name]]):
                            self.row(g, t, fold[-2:] if fold != "full" else "四天",
                                     name+(str(i) if name == "GROUP" else ""),
                                     vec([item["left"], item["mae"], item["right"]], 7),
                                     f"{item['zero']}/{item['zero_exact']}", item["ties"],
                                     "是" if item["endpoint"] else "否", "是" if item["fallback"] else "否")
        self.close()

    def by_seed(self, reports):
        self.text("## 观测抽样与四状态误差")
        for m in range(3):
            self.open(MODE[m]+"逐抽样流入 MAE，42 / 43 / 44 / 45 / 46")
            self.table("组", "方案", "下界", *SIDE.values())
            for g in G:
                for rule in self.rules:
                    for l in (0, 1):
                        self.row(g, rule, "有" if l else "无",
                                 *[vec(self.mae(g, rule, m, l, s).mean((0, 1)), 7) for s in SIDE])
            self.close()
        self.text("只对直接融合计算四状态。按流入、流出、期初、期末顺序列物理尺度误差。")
        self.table("组", "划分", "规则", "J ± 抽样标准差", "投影后", "投影前")
        for g in G:
            for side, cn in SIDE.items():
                data = np.mean([r.proofs[g][side]["channels"].mean(1) for r in reports], axis=0)/N
                for i, k in enumerate(self.rules):
                    v = data[:, i]
                    j = v[:, 0].mean(-1)+.5*v[:, 1].mean(-1)
                    self.row(g, cn, k, f"{fmt(j.mean())} ± {fmt(j.std(ddof=1))}",
                             vec(v[:, 0].mean(0)), vec(v[:, 1].mean(0)))
        self.text("")

    def assigned_gains(self, reports):
        self.text("## 各支在责任范围内的表现",
                  "下表是独立迁移诊断，每支覆盖全网。列出其在自己受监督范围内相对 E 的流入净收益。"
                  "与组外列比较时，用其他分支在同一范围的最低 MAE 减该支 MAE。正值表示该支领先所有其他支。"
                  "组外结果仅用于解释，不构成可部署选择。")
        self.table("组", "频率", "责任组", "路数", "验证 E→本支", "测试 E→本支", "验证相对组外",
                   "测试相对组外", "测试全网贡献", "测试共同低估率", "测试区间覆盖率")
        for g, partitions in (("A", [0]), ("B", [5, 6]), ("C", [1, 2, 3, 4])):
            for report in reports:
                for i, j in enumerate(partitions):
                    gains, leads = [], []
                    for side in ("full", "test"):
                        d = report.proofs[g][side]
                        n = d["counts"].sum((0, 1))
                        branches = d["migration"].sum((0, 1))[:, j]/n[j]
                        geom = d["geometry"].sum((0, 1))[:, j]/n[j]
                        gains.append(geom[11]-branches[i])
                        leads.append(sign(np.delete(branches, i).min()-branches[i]) if len(branches)>1 else "—")
                    self.row(g, report.freq, self.parts[j], round(1406*n[j]/n[0]), *map(sign, gains), *leads,
                             sign(gains[-1]*n[j]/n[0]), pct(geom[10]), pct(geom[7]))
        self.text("")

    def slices(self):
        self.text("## 责任路、当前观测与增益来源",
                  "份额和贡献按各频率全网点数归一。类、两半、观测箱各自加回全网。"
                  "C3 且 X<5 属于重叠诊断。组内误差按真实有效点数计算。"
                  "构成项为测试与验证占比差乘验证组内收益，效果项为测试占比乘组内收益差。")
        for g in G:
            data = self.proofs[g]
            n = {s: data[s]["counts"].sum((0, 1)) for s in ("full", "test")}
            table = {s: data[s]["parts"].sum((0, 1)) for s in n}
            for mode in (0, 1, 2):
                self.open(f"{g} · {MODE[mode]} · 原值分层和迁移")
                self.table("方案", "切片", "验证点/份额", "测试点/份额", "验证 MAE", "测试 MAE",
                           "验证组内收益", "测试组内收益", "验证贡献", "测试贡献", "构成项", "效果项")
                for rule in self.rules:
                    i = self.ix(rule)
                    for j, name in enumerate(self.parts):
                        pv, pt = [n[s][j]/n[s][0] for s in n]
                        mv, mt = [table[s][mode, i, 0, j]/n[s][j] for s in n]
                        gv, gt = [(table[s][mode, 0, 0, j]-table[s][mode, i, 0, j])/n[s][j] for s in n]
                        require(abs(pt*gt-pv*gv-(pt-pv)*gv-pt*(gt-gv)) < 1e-10, name)
                        self.row(rule, name, f"{int(n['full'][j])} / {pct(pv)}", f"{int(n['test'][j])} / {pct(pt)}",
                                 fmt(mv), fmt(mt), *map(sign, (gv, gt, pv*gv, pt*gt, (pt-pv)*gv, pt*(gt-gv))))
                self.close()

    def diversity(self):
        self.text("## 预测差异与组外迁移",
                  "偏差为预测减真值。区间覆盖含端点，同侧要求两残差乘积严格为正。"
                  "端点和区间两栏逐点看真值后取最小误差，只表示事后可达下界。")
        self.table("组", "划分", "偏差 E/F", "平均间距", "残差相关", "同侧", "共同低估", "覆盖", "端点", "区间")
        for g in G:
            for side in ("full", "test"):
                raw = self.proofs[g][side]
                v = raw["geometry"].sum((0, 1))[:, 0]/raw["counts"][..., 0].sum()
                a, b, aa, bb, ab = v[:5]
                corr = (ab-a*b)/np.sqrt((aa-a*a)*(bb-b*b))
                self.row(g, SIDE[side], vec(v[:2]), fmt(v[5]), fmt(corr), pct(v[6]), pct(v[10]),
                         pct(v[7]), fmt(v[8]), fmt(v[9]))
        self.text("", "各支在全路独立回放。星号表示受监督责任范围。其余道路只用于诊断迁移。")
        self.table("组", "划分", "分支", "低半", "高半", "C0", "C1", "C2", "C3", "FFN 相对移动", "头相对移动")
        for g in G:
            move = self.frozen["checkpoints"][g+"-"+self.freq]["expert"]["movement"]
            for side in ("full", "test"):
                raw = self.proofs[g][side]
                counts = raw["counts"].sum((0, 1))
                m = raw["migration"].sum((0, 1))/counts
                e = raw["geometry"].sum((0, 1))[11]/counts
                for i in range(-1, len(m)):
                    cells = []
                    for j in [5, 6, 1, 2, 3, 4]:
                        assigned = (g == "A" or (g == "B" and j-5 == i) or (g == "C" and j-1 == i))
                        cells.append(fmt(e[j] if i < 0 else m[i, j])+("★" if i >= 0 and assigned else ""))
                    r = [pct(move[i][k]["relative"]) for k in ("ffn", "head")] if i >= 0 else ["—", "—"]
                    self.row(g, SIDE[side], "E" if i < 0 else i, *cells, *r)
        self.text("")

    def gates(self):
        self.text("## 动态权重与静态替代",
                  "w 越大越偏向专家。低端为小于 0.05，高端为大于 0.95。"
                  "路间列对逐路均值求标准差，路内列对每条路的标准差取均值。")
        self.table("组", "划分", "类", "均值", "标准差", "1/10/25/50/75/90/99 分位", "低端", "高端", "路间", "路内")
        for g in G:
            rows = read(self.root/"scores"/(g+"-"+self.freq)/"weights.json")
            for side in ("validation", "test"):
                for c, r in rows[side].items():
                    self.row(g, "验证" if side == "validation" else "测试", "全路" if c == "-1" else "C"+c,
                             fmt(r["mean"]), fmt(r["std"]), vec(r["q"], 4), pct(r["low"]), pct(r["high"]),
                             fmt(r["road_means_sd"]), fmt(r["within_road_sd"]))
        self.text("")
        self.table("组", "日型", "测试各小时平均权重，00–23 时")
        for g in G:
            d = self.proofs[g]["test"]
            for rest in (0, 1):
                selected = d["whour"][d["rest"] == rest]
                self.row(g, "休息日" if rest else "工作日", vec(selected.mean((0, 2)), 4) if len(selected) else "无样本")
        self.text("")

    def tails(self):
        self.text("## 受损道路、方向、下界和尾部",
                  "道路正负按全测试期逐路累计净收益。方向错误为相对参照从真值同侧继续远离，"
                  "步长过大为起步方向正确却越过真值并增大误差。参照和当前都应用同行下界规则。"
                  "尾部分位为各抽样绝对误差分位数的均值。缺口取抬高前的平均正缺口。")
        for mode, title in enumerate(MODE):
            self.open(title+"全部规则的测试诊断")
            self.table("组", "方案", "下界", "越界率", "负值率", "偏差", "缺口", "P90/P99", "方向错", "步长过大",
                       "受益路", "受损路", "点收益/点损害总贡献", "最差点日·抽样·slot·路序号·收益")
            for g in G:
                d = self.proofs[g]["test"]
                for i, rule in enumerate(self.rules):
                    for lower in (0, 1):
                        idx = (slice(None), slice(None), mode, i, lower)
                        total = d["totals"][idx].sum((0, 1))
                        values = total / total[0]
                        tails = d["tails"][:, :, mode, i, lower].mean(0)
                        roads = d["roads"][idx].sum((0, 1))
                        bad = d["cases"][idx][:, :, 0]
                        s, day = np.unravel_index(bad[..., 2].argmin(), bad.shape[:2])
                        t, j, gain = bad[s, day, :3]
                        self.row(g, rule, "有" if lower else "无", pct(values[4]), pct(values[3]), sign(values[2]),
                                 fmt(values[5]), vec(tails), pct(values[12]), pct(values[13]),
                                 pct((roads > 0).mean()), pct((roads < 0).mean()), vec(values[6:8], 6),
                                 f"{day+26}·{s+42}·{int(t)}·{int(j)}·{sign(gain)}")
            self.close()

    def costs(self):
        self.text("## 训练与部署成本", "E 共 699,464 参数，FFN 每份 50,688，完整预测头 4,708，冻结投影 3,364。"
                  "每窗共享全网前缀一次，12×1,406 个位置。E 的 FFN 与所属专家的 FFN 各处理 16,872 个 token，"
                  "原始头和责任头各输出 1,406 组四状态，分支调用为 1+专家数，投影两次。"
                  "A 每窗专家 token 数 16,872，B 各 8,436，C 各 5,052、3,384、3,372、5,064。"
                  "门控多一次共享线性层与 sigmoid。推理时可训练参数为零，固定和动态参数总量"
                  "分别等于专家和门控阶段总量，固定方案的少量标量另计。"
                  "计时在每项同卡同批 32、FP32、无缓存，预热 5 次，逐次同步 20 次取中位数。"
                  "列出批时延和基于共同加载模型的增量显存，固定 0.5 与任意按路常数走同一部署代码。显存列按 PyTorch 分配量计，驱动保留量可能更高。"
                  "不含数据预处理、历史模型、组外回放及磁盘。")
        self.table("组", "频率", "专家阶段总量/可训", "门控阶段总量/可训", "训练峰值 GiB", "训练轮时合计 分",
                   "卡 UUID 前缀", "E/FIX/GATE 毫秒", "E/FIX/GATE 增量 MiB", "E/FIX/GATE 总峰值 MiB")
        for key, job in self.jobs.items():
            if self.freq and self.freq != job["freq"]:
                continue
            root = ar.cpu_root()/job["result_rel"]
            cost = read(ar.cpu_root()/job["audit_rel"]/"cost.json")
            require(cost["batch"] == 32 and cost["trials"] == 20 and cost["warmup"] == 5, key)
            params, peak, clock = [], [], []
            for stage in ("expert", "gate"):
                modules = read(root/stage/"modules.json")["modules"][""]
                params.append(f"{modules['total']:,}/{modules['trainable']:,}")
                rows = read(root/stage/"training_history.json")
                peak.append(max(r["peak"] for r in rows)/2**30)
                clock.append(sum(r["seconds"] for r in rows)/60)
            values = [cost["timings"][k] for k in ("E", "FIX", "GATE")]
            self.row(*key.split("-"), *params, vec(peak, 2), vec(clock, 2), cost["uuid"][4:12],
                     vec([v["median_ms"] for v in values], 3),
                     *[vec([v[name]/2**20 for v in values], 1) for name in ("incremental", "peak")])
        self.text("", "训练时间按专家/门控分别累计每轮训练和验证耗时，另需一次前缀缓存、主副重载、"
                  "独立回放及发布。E 仅用一套头，旧 S2 与 J1 则各执行两套主干。旧方法无此次同机计时。")

    def curves(self):
        self.text("## 训练轨迹和复核", "轮次从 1 开始。训练行的 I 和 J 使用当轮实际训练状态。"
                  "验证每轮均关闭 dropout。副最佳与主最佳同轮时共用预测。")
        self.table("组", "阶段", "I 轮", "J 轮", "主验证 I/J", "副验证 I/J", "主测试 I/J", "副测试 I/J",
                   "主文件 SHA 前 12 位")
        for g in G:
            key = g+"-"+self.freq
            base = ar.cpu_root()/self.jobs[key]["result_rel"]
            proof = self.frozen["checkpoints"][key]
            for stage in ("expert", "gate"):
                win = proof[stage]["winners"]
                cells = []
                for split in ("validation", "test"):
                    scores = read(base/(split+"_sampling_metrics.json"))
                    for metric in ("I", "J"):
                        cells.append(vec(scores[stage+"_"+metric]["mean"], 7))
                self.row(g, "专家" if stage == "expert" else "门控", win["I"]["epoch"], win["J"]["epoch"],
                         *cells, win["I"]["sha256"][:12])
        self.text("")
        self.open("首轮、预热末轮、20、50、100 轮及梯度证据")
        self.table("组", "阶段", "轮", "学习率", "训练 I/J", "验证 I/J", "各支裁剪前", "裁剪后",
                   "首步参数移动", "E 最大差", "F 最大差", "门控范围", "组外梯度最大值", "末步特征/原始头梯度最小值")
        for g in G:
            key = g+"-"+self.freq
            base = ar.cpu_root()/self.jobs[key]["result_rel"]
            for stage in ("expert", "gate"):
                rows = read(base/stage/"training_history.json")
                for no in (1, 5, 20, 50, 100):
                    r = rows[no-1]
                    p, = r["probes"]
                    outside, path = "—", "—"
                    if stage == "expert":
                        off = [v for item in p["matrix"] for j, m in enumerate(item["gradients"])
                               if j != item["owner"] for v in m.values()]
                        outside = max(off) if off else "无组外"
                        path = vec(np.array([item["final_via_last_and_raw"] for item in p["matrix"]]).min(0), 8)
                    self.row(g, "专家" if stage == "expert" else "门控", no, fmt(r["lr"], 8),
                             vec([r["train_I"], r["train_J"]]), vec([r["I"], r["J"]]),
                             vec(p["before_clip"]), vec(p["after_clip"]), vec(p["movement"], 8),
                             p["teacher"]["max"], p.get("expert", {}).get("max", "—"),
                             vec([p["min"], p["max"]], 7) if "min" in p else "—", outside, path)
        self.close()

    def headline(self, editorial):
        title = self.freq or "四频总报告"
        self.text("# 冻结 TimeE 后，专家数量和融合方式怎样影响流入恢复", "### "+title,
                  f"批次 `{self.state['batch']}` · 宣城 3 秒 · p5_p15 · 2023 年 4 月 · 误差单位为辆/路/5 分钟")
        if self.freq:
            self.text("[四频总报告](../REPORT.md)")
        else:
            self.text(" · ".join(f"[{f} 分析]({f}/REPORT.md)" for f in FREQ))
        self.text(editorial, "## 同样本测试概要",
                  "A 是一支全路专家，B 是高低各一支，C 是四支。每路只用原 E 和其责任专家。"
                  "下表是流入 MAE，越低越好。正收益等于参照 MAE 减当前 MAE。"
                  "直接结果以 E 作参照，两列卡尔曼结果各以 B_K 作参照。下界前后各自同口径比较。")
        self.table("组", "规则", "直接", "直接收益", "原系数迁移", "K 后重校", "重校收益",
                   "直接加下界", "迁移加下界", "重校加下界")
        for g in G:
            for k in ("E", *FOCUS, "MIX", "POOL"):
                if k == "E" and g != "A":
                    continue
                v = [self.summary(g, k, m, l) for l in range(2) for m in range(3)]
                self.row("共用" if k == "E" else g, k, fmt(v[0][0]), sign(v[0][2]), fmt(v[1][0]),
                         fmt(v[2][0]), sign(v[2][2]), *[fmt(x[0]) for x in v[3:]])
        self.text("")
        if not self.freq:
            self.text("### 四频拆分", "同一规则贯穿四频。列内依次是 30min、1h、2h、day 的测试 MAE。")
            self.table("组", "规则", "直接", "迁移", "重校", "重校加下界")
            for g in G:
                for k in self.rules:
                    self.row(g, k, *[vec(self.mae(g, k, m, l).mean((1, 2)), 6)
                                      for m, l in ((0, 0), (1, 0), (2, 0), (2, 1))])
            self.text("")
            self.table("组", "直接 FIX", "直接 GROUP 各频分支系数", "直接 ρ", "直接共享",
                       "K 后 FIX", "K 后 GROUP 各频分支系数", "K 后 ρ", "K 后共享")
            for g in G:
                cells = []
                for t in ("I", "K"):
                    fits = [self.frozen["fits"][t][g+"-"+f]["full"] for f in FREQ]
                    spans = [vec([r["t"] for r in row["GROUP"]], 4) for row in fits]
                    cells.extend([vec([r["FIX"]["t"] for r in fits]), " · ".join(spans),
                                  vec([r["MIX"]["t"] for r in fits]), fmt(fits[0]["POOL"]["t"])])
                self.row(g, *cells)
            self.text("")
        self.text("### 验证与测试是否同向", "每格按整日留出、完整验证、测试顺序列净收益。最后一列是五个测试日的直接收益。")
        self.table("参照→当前", "直接", "原系数迁移", "K 后重校", "直接 26–30 日")
        for a, k, b, v in comparisons():
            data = [vec([(self.mae(a, k, m, 0, s)-self.mae(b, v, m, 0, s)).mean() for s in SIDE], 6)
                    for m in range(3)]
            self.row(f"{a}.{k}→{b}.{v}", *data, vec(self.comparison(0, 0, a, k, b, v).mean((0, 2)), 6))
        self.text("")

    def methods(self):
        self.text("## 实验口径与读表方法",
                  "每频独立使用 variable_频率_p5_p15、physical_independent_fcd_v1、AllSpC2All。"
                  "12 片部分四状态、速度与计数包含当前片，用于恢复当片全量流入、流出、期初和期末存量。"
                  "保留零值。每个自然日 277 窗，目标片 11–287。训练 1–21 日去掉 9 日，5,540 窗。"
                  "验证 22–25 日，每抽样 1,108 窗，测试 26–30 日，每抽样 1,385 窗。"
                  "同频同规则五抽样分别有 7,789,240 和 9,736,550 个验证、测试道路点。"
                  "抽样 42 训练，42–46 评估。模型种子和排程种子也为 42。只有一个模型种子。"
                  "这些测试日已用于此前研究，本次比较没有新的独立外部测试期。",
                  "按训练日全量流入均值和既有路序稳定排序分组。C0、C1、C2、C3 对应 D1–3、D4–5、D6–7、"
                  "D8–10，分别 421、282、281、422 路。B 合并前两类和后两类，各 703 路。"
                  "每窗 1,406 路均唯一受监督。模型容量与划分一起变化，没有随机分组对照，不能归因为流量划分本身。",
                  "E 由 32 维速度计数门控值向量、16 维道路、8 维时刻、8 维官方日型联合小时、32 维自适应向量组成。"
                  "单层 4 头时空注意力计算全路残差 s 和 RMSNorm 后 z。在此处分路，复制每份 96→176 的 SwiGLU "
                  "和完整 Flatten 头。仅专家残差训练时有 0.1 dropout。用自己的末步特征和 raw 分别经过冻结的"
                  "隐藏宽 32 守恒投影，按原序回填。投影的两条输入梯度都保留。训练只缓存当前任务 FP32 前缀，"
                  "切到门控时原位换为按路排列的 z，并核对在线前向。验证与训练缓存分开。",
                  "I 是投影后物理流入 MAE。J 是四状态投影后 MAE 加 0.5 倍投影前 raw 四状态 MAE，"
                  "两项均为物理尺度，额外一致性系数为零。专家只用所属预测 F 训练，门控只用融合结果训练。"
                  "两阶段独立 AdamW，各 100 轮，批量 16/32，学习率 0.001，权重衰减 0.0001，"
                  "预热 5 轮后余弦衰减至 0.000001，梯度范数裁剪 5，FP32，关闭 TF32。"
                  "同频同阶段逐轮核对洗牌顺序。按五抽样验证 I、J 取最早最小轮作主、副最佳。"
                  "第二阶段仅依赖本任务专家主最佳，四状态共用一个 w，输入为每路 12×96 的 z，零初始化线性层再取 sigmoid。",
                  "### 同一批 E 和 F 如何融合",
                  "P(a) = E + a(F − E)。final 和 raw 各自混合。E、F、EQ 分别取 0、1、0.5。"
                  "FIX 按频率求一个验证常数，GROUP 按责任组分开求，GATE 使用验证选定的分类器输出。"
                  "MIX 取 GROUP + ρ(w − GROUP)。POOL 在组内四频等权共用一个常数。FIX_J、GROUP_J 在"
                  "直接物理四状态上按 J 求解。ROAD 和 TABLE 分别用训练期每路均值、每路×小时×官方日型均值"
                  "替代 w，空格回退至每路均值。后三类对照只作诊断。",
                  "对 y − p − a·d，取 (y − p)/d 按绝对增量加权的较低中位数并限到 [0,1]。"
                  "d 为零的点保留在分母。全零回退到左端。MIX 的左端是 GROUP。"
                  "留日将四频五抽样同步隔离，每折用其余三天重算系数。全验证四天解用于固定测试。"
                  "网络和历史修正参数已经用过验证期，留日只检验后处理的稳定性。",
                  "### 冻结后才引入的观测修正",
                  "X 是当片观测流入。H = A_hist + K[X − (1 − c)A_hist]。"
                  "B_K = (1 − λ)E + λH，P_K = B_K + (1 − λ)a(F − E)。"
                  "冻结历史先验和前三项参数，未沿用旧专家系数。迁移直接沿用 a，重校只在验证 P_K 上另解"
                  " FIX、GROUP、POOL 和 MIX。GATE 未再训练，J 系数沿用直接解。"
                  "所有数值下界只对流入取 max(X,预测)。逐点核实 X≤Y 及误差减少等于正缺口。"
                  "直接 final 保持四状态守恒。施加修正或下界后其余通道没有联动，不再保证守恒。")
        self.table("频率", "c", "K", "λ", "父 run", "主轮", "主检查点 SHA-256")
        for axis in self.axes:
            f = FREQ[axis]
            self.row(f, *self.frozen["kalman"][f], *self.state["plan"]["parents"][f])
        self.text("")

    def history(self):
        name = "mstt_timee_loo_decoupled/report/20261221T193721_67f2d743/FUSION_SEARCH_REVIEW.md"
        path = ar.dr.code_root()/"analysis"/name
        require(sha(path) == "dfa0b66f26af03759401e232e742b6354b37177e0c63f44c84bfe973886ff5a2", path)
        link = ("../" if self.freq else "")+"../../../"+name
        old = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            cols = line.split("|")
            if len(cols) < 6 or cols[3] != (self.freq or "四频"):
                continue
            # Only the two E-joint and two K-joint rows in the pinned comparison.
            variant = {("15/15", "R1"): "直接 S2", ("10/10", "J1"): "直接 J1",
                       ("10/10", "R1"): "修正 S2", ("13/13", "J1"): "修正 J1"}.get(tuple(cols[1:3]))
            if variant:
                require(variant not in old, variant)
                old[variant] = list(map(float, cols[4].split(" / ")))
        require(len(old) == 4 and all(len(row) == 3 for row in old.values()), "historical summary")
        self.text("## 两套主干的历史对照",
                  f"以下四行只读自[上轮融合报告第 2 节]({link})，用未抬高流入的同口径汇总值，未重放旧方法。"
                  "首列为旧方案，右侧的差值均为旧方案测试 MAE 减本轮测试 MAE。"
                  "直接比较使用本轮直接系数，修正比较使用本轮验证重校。只比较汇总，不推断旧方案的配对胜负。",
                  "旧 S2 即 R1，先由另一个主干上的四支按排除同号后的三支动态融合，再与 E 结合。"
                  "旧 J1 从该四支中每半选择一支，保留两支、每路计算一支。两者都要两套时空主干。"
                  "本轮 B 从起点就只训练两支，每支监督半网，E 与专家共用一套主干。")
        self.table("旧方案", "留一日", "全验证", "测试", "对 A.FIX", "对 B.FIX", "对 C.FIX",
                   "对 A.GROUP", "对 B.GROUP", "对 C.GROUP", "对 A.GATE", "对 B.GATE", "对 C.GATE")
        for k in ("直接 S2", "直接 J1", "修正 S2", "修正 J1"):
            mode = 0 if k.startswith("直接") else 2
            self.row(k, *[fmt(v, 9) for v in old[k]],
                     *[sign(old[k][2]-self.mae(g, r, mode).mean()) for r in ("FIX", "GROUP", "GATE") for g in G])
        self.text("")

    def qc(self):
        self.text("## 逐点复核与误差上限",
                  "初始化列为原生教师、共享前缀和初始责任专家的预测与投影系数最大差。"
                  "重载逐项核对教师正式档、责任路与全路迁移的回填、门控公式、权重和、四状态守恒和主副指标。"
                  "预测、权重和、I/J、守恒绝对容差分别为 2e−4、1e−6、2e−5、1e−3，真值及发布文件回读要求完全一致。"
                  "位置由抽样号及原数组零基下标给出，逐字段详见对应 validation.json 与 test.json。")
        self.table("组", "划分", "初始化", "教师正式档", "紧凑与全路 F", "门控", "权重和", "I/J",
                   "最大守恒残差", "守恒位置", "超界/非有限/缺块", "时表空格")
        for g in G:
            job = self.jobs[g+"-"+self.freq]
            base = ar.cpu_root()/job["result_rel"]
            init = read(base/"initialization.json")
            startup = max(x["max"] for x in ([init["native"], init["projection"], init["cache"], init["E"]] +
                          [v for b in init["initial"] for v in b.values()]))
            with np.load(base/"static.npz") as ref:
                missing = (ref["counts"] == 0).sum()
            for split in ("validation", "test"):
                data = read(ar.cpu_root()/job["audit_rel"]/(split+".json"))
                items = [(s, k, v) for s, d in zip(SEEDS, data["rows"]) for k, v in d["qc"].items()]
                def maximum(keys):
                    return f"{max(v['max'] for _, k, v in items if k in keys):.3g}"
                seed, kind, largest = max((entry for entry in items if entry[1].startswith("conservation_")),
                                          key=lambda r: r[2]["max"])
                errors = [sum(v[k] for _, _, v in items) for k in ("exceeded", "nonfinite")]
                require(errors == [0, 0] and not data["missing"], job["key"])
                self.row(g, "验证" if split == "validation" else "测试", f"{startup:.3g}",
                         maximum(["pred_raw", "raw_pred_physical", "correction_weights"]), maximum(["F", "Fc"]),
                         maximum(["formula"]), maximum(["gate", "Ec_sum", "Fc_sum", "J_Fc_sum"]),
                         maximum(["E_metrics", "expertI", "expertJ", "gateI", "gateJ"]),
                         f"{largest['max']:.3g}", f"{seed}·{kind[13:]}·{largest['at']}", "0/0/0", missing)
        self.text("", "测试的 I/J 栏仅列教师对正式档差。新模型测试分数按已发布主副预测重新计算，未参与最优轮选择。"
                  "时表空格按 48 个小时与官方日型组合计，每个组合覆盖所有道路。")

    def overview(self, reports):
        self.text("## 专家是否分化，门控是否增加信息",
                  "按四频全部配对测试点汇总残差。每路统计及分支跨组矩阵见各分频正文。"
                  "端点和区间仅表示事后可达的 MAE 下界。ROAD→GATE、TABLE→GATE 为正表示逐点门控胜过静态替代。")
        self.table("组", "偏差 E/F", "间距", "相关", "同侧", "共同低估", "覆盖", "端点", "区间",
                   "ROAD→GATE", "TABLE→GATE", "GROUP→MIX", "FIX_J→GATE")
        for g in G:
            geom = np.stack([r.proofs[g]["test"]["geometry"] for r in reports])
            v = geom[..., 0].mean((0, 1, 2))/N
            a, b, aa, bb, ab = v[:5]
            self.row(g, vec(v[:2]), fmt(v[5]), fmt((ab-a*b)/np.sqrt((aa-a*a)*(bb-b*b))),
                     pct(v[6]), pct(v[10]), pct(v[7]), fmt(v[8]), fmt(v[9]),
                     *[sign(self.comparison(0, 0, g, k, g, m).mean()) for k, m in
                       (("ROAD", "GATE"), ("TABLE", "GATE"), ("GROUP", "MIX"), ("FIX_J", "GATE"))])
        self.text("")
        self.table("组", "频率", "主轮专家/门控", "副轮专家/门控", "专家主验证 I", "门控主验证 I",
                   "测试 w 均值/标准差", "w<0.05 / w>0.95", "路间/路内标准差", "FFN/头相对移动范围")
        for g in G:
            for r in reports:
                key = g+"-"+r.freq
                stages = self.frozen["checkpoints"][key]
                w = read(self.root/"scores"/key/"weights.json")["test"]["-1"]
                def span(field):
                    z = [v[field]["relative"] for v in stages["expert"]["movement"]]
                    return pct(min(z))+"–"+pct(max(z))
                winners = [stages[t]["winners"] for t in ("expert", "gate")]
                self.row(g, r.freq, *["/".join(str(s[t]["epoch"]) for s in winners) for t in ("I", "J")],
                         *[fmt(s["I"]["validation"]["I"]) for s in winners], vec([w["mean"], w["std"]]),
                         pct(w["low"])+" / "+pct(w["high"]), vec([w["road_means_sd"], w["within_road_sd"]]),
                         span("ffn")+" / "+span("head"))
        self.text("", "## 指定切片对全网的贡献",
                  "每行列验证与测试的份额和测试点数。分解的是从全验证到测试的全网贡献变化。"
                  "各频 C3 且 X<5 与其他切片重叠，不参与互斥加总。")
        self.table("组", "频率", "切片", "规则", "验证/测试份额", "测试点", "测试 E/方案", "验证贡献",
                   "测试贡献", "构成变化", "组内效果变化", "K 后重校测试贡献")
        for g in G:
            for r in reports:
                tags = {"1h": ["C0"], "30min": ["low"]}.get(r.freq, [])+["C3_Xlt5"]
                for name in tags:
                    j = self.parts.index(name)
                    for rule in ("F", "FIX", "GROUP", "GATE"):
                        i = self.ix(rule)
                        vals = []
                        for side in ("full", "test"):
                            d = r.proofs[g][side]
                            counts = d["counts"].sum((0, 1))
                            errors = d["parts"].sum((0, 1))[:, :, 0, j]/counts[j]
                            gain = errors[:, 0]-errors[:, i]
                            vals.append((counts[j]/counts[0], gain[0]))
                        (v, vg), (t, tg) = vals
                        self.row(g, r.freq, name, rule, pct(v)+" / "+pct(t), int(counts[j]),
                                 vec(errors[0, [0, i]]), *map(sign, (v*vg, t*tg, (t-v)*vg, t*(tg-v), t*gain[2])))
        self.text("")

    def provenance(self):
        s = self.state
        opening = read(self.root/"opening.json")
        marker = read(control()/"receipts/joint.json")
        extra = read(control()/"receipts/acceptance.json")
        checks = read(ar.cpu_root()/extra["path"]/"checks.json")
        cells = [r for part in checks["jobs"].values() for r in part.values()]
        self.text("## 身份、时间和原件",
                  f"分支 `{BRANCH}`，基础 `{s['base']}`，初始实现 `{s['revision']}`。"
                  f"封存代码 `{self.frozen['code']}`，评分代码 `{read(self.root/'qc.json')['code']}`。"
                  f"启动 {s['started']}，最终控制器验收 {s['heartbeat']}。各时间均为 UTC。"
                  f"全批同时实测 {s['observed_peak']} 卡，最高预留 {s['reservations_peak']} 卡。"
                  "初次 CPU 预检发现路类解析会改动原生 E 配置。分离分组配置后在首轮训练前重做了预检，"
                  "未更换父模型、样本或训练设置。执行版本与资源变动见联合 resources.json，最终状态以控制目录 state.json 为准。",
                  "训练由 25fde385e1 执行。C-day 首次验证回放的抽样 46 有一处诊断超界，"
                  "样本 634、路序 174 的期初存量差为 0.000202179。对同一冻结前缀，"
                  "把单支从 422 路一次展开至 1,406 路后，该点末步特征相同，归一化头输出最大差 0.00001049。"
                  "776c734233 将迁移诊断按训练分组宽度分块，独立索引写回全路。"
                  "重做 C-day 验证回放后 F 及投影系数最大差均为零。保留其余有效验证回放，测试统一分块。"
                  "复现见 C-day 回放 rejected/fit-C-day-016/width.json。"
                  "第一轮校准的平局计数错误地扣除了全部零增量项，封存前停止并保留四份原表于联合 rejected，"
                  "ae11ee0ac3 单独计数零增量且零残差的点。原表与重算表去掉计数元数据后完全相同。未改变训练权重、目标和容差，未重训。",
                  f"完整验证解冻结 {self.frozen['utc']}，读回后开放测试 {opening['utc']}。"
                  f"冻结文件 SHA-256 为 `{opening['sha256']}`。"
                  "已核对完整 12 个主任务中每个阶段 100 轮的最早主副最佳和父子依赖，"
                  "从 CPU2 复算 540 份分片对应的各规则配对误差及 750 项完整与分折解的权重、端点和目标值。"
                  "直接 I、四状态 J、修正后 I 分别有 275、200、275 项，其中 52、21、61 项命中端点，没有全零回退。",
                  f"CPU2 输出根相对路径 `{s['joint_rel']}`。"
                  f"联合原件 {marker['files']} 件、{marker['bytes']:,} 字节。"
                  f"回执 `{marker['receipt']}`，SHA-256 为 `{marker['sha256']}`。",
                  f"发布后独立核验完成于 {checks['utc']}，共复算 {checks['paired_cells']:,} 格。"
                  f"门控主预测最大差 {max(r['gate_max'] for r in cells):.4g}，"
                  f"配对 MAE 最大差 {max(max(r['paired'].values()) for r in cells):.4g}。"
                  f"独立核验与控制器终态单独保存在 `{extra['path']}`，{extra['files']} 件、{extra['bytes']:,} 字节。"
                  f"回执 `{extra['receipt']}`，SHA-256 为 `{extra['sha256']}`。",
                  "每个主任务的两阶段位于同一正式训练目录的 expert 与 gate 子目录。"
                  "单任务审计用 assigned_replay。下表给出原始 run 和两个回执 SHA 前 12 位。"
                  "完整路径及 SHA-256 可从联合 manifest.json 的 runs 按主键取回。")
        self.table("任务", "实验", "run", "训练件数/字节", "回放件数/字节", "训练/回放回执")
        for key, rec in read(self.root/"manifest.json")["runs"].items():
            job = s["jobs"][key]
            if not self.freq or job["freq"] == self.freq:
                pair = [rec[k] for k in ("training", "replay")]
                self.row(key, job["experiment_id"], job["run_id"], *[f"{x['files']}/{x['bytes']:,}" for x in pair],
                         " / ".join(x["sha256"][:12] for x in pair))
        self.text("", "按 split/抽样/日期 读取回放分片，按 slot 与 network.npz 内字符串 road_id 对齐。"
                  "E、F 末两轴为 final/raw 与四状态，Ec、Fc 为投影系数。逐路静态权重见训练 static.npz，"
                  "历史 A_hist、H、B_K 见联合 prior/频率/split/抽样/日期。分折系数和端点见 freeze.json。"
                  "按 schema.json 可定位 paired.npz 和分日误差和、道路损益及极端样本。"
                  "每份原件以 CPU2 的 verified.json 核对相对文件集、字节数与 SHA-256。")

    def render(self, editorial, reports):
        self.headline(editorial)
        self.history()
        self.methods()
        self.costs()
        if self.freq:
            self.policy()
            self.curves()
            self.qc()
            self.diversity()
            self.gates()
        else:
            self.overview(reports)
        members = [self] if self.freq else reports
        self.assigned_gains(members)
        self.scores()
        self.by_seed(members)
        if self.freq:
            self.slices()
            self.tails()
        self.stability()
        self.provenance()
        return ("\n".join(self.lines).rstrip()+"\n").encode()


def deliver(state, reports):
    from experiment_delivery import training_event
    from .release import acceptance_index

    batch = state["batch"]
    prefix = Path("analysis")/MODULE/"report"/batch
    joint = read(control()/"receipts/joint.json")
    base = ar.cpu_root()
    for k, job in state["jobs"].items():
        f = job["freq"]
        payload = {str(prefix/f/"REPORT.md"): reports[f]}
        replay = read(control()/"receipts"/(k+"_replay.json"))
        training = read(control()/"receipts"/(k+"_training.json"))
        run = base/job["result_rel"]
        code = read(run/"run_metadata.json")["code"]
        info = []
        for stage in ("expert", "gate"):
            rows = read(run/stage/"training_history.json")
            s = read(run/stage/"accepted.json")
            info.append(f"{stage} {rows[0]['code']} 主副轮 {s['winners']['I']['epoch']}/{s['winners']['J']['epoch']}")
        detail = "。".join([*info, f"测试 {code}", f"报告 {index.head()}，独立复核与逐件验收通过"])
        update(state, k, detail, receipt=replay, reports=payload)
        item = training_event(job["result_rel"], batch)
        with ar.locked(index.control()/(item["key"]+".lock")):
            item = training_event(job["result_rel"], batch)
            require(item["archive"] == training, k)
            item["scope"] = f"正式发布已验收。{detail}。本批回放 {job['audit_rel']}"
            item["linked_audit_status"] = "本批独立回放与联合审计已验收"
            index.update(item, reports=payload, commit=False)
    general = {str(prefix/"REPORT.md"): reports["all"]}
    update(state, "joint", f"十二项训练及独立回放、联合审计和归档验收通过，执行 {state['code']}，"
           f"报告复核 {index.head()}，详见总报告", receipt=joint,
           reports=general)
    extra = read(control()/"receipts/acceptance.json")
    acceptance_index(state, extra["path"], extra, reports=general)


def confirm():
    """Bind the manually created Markdown commit only after repository acceptance."""
    from experiment_delivery import accepted

    state = read(control()/"state.json")
    batch = state["batch"]
    require(index.ref() == BRANCH and state["stage"] == "verified", batch)
    prefix = Path("analysis")/MODULE/"report"/batch
    paths = {index.INDEX, str(prefix/"REPORT.md"), *[str(prefix/f/"REPORT.md") for f in FREQ]}
    commit = index.head()
    files = index.git("diff-tree", "--no-commit-id", "-r", "--name-only", "-z", commit).decode().split("\0")[:-1]
    require(set(files) == paths and all(index.blob_at(commit, p) == (ar.dr.code_root()/p).read_bytes()
                                        for p in paths), "expected only this batch's Markdown commit")
    receipts = control()/"receipts"
    members = [name for k in KEYS for name in (k+"_training", k+"_replay")]+["joint", "acceptance"]
    saved = {}
    for name in members:
        receipt = read(receipts/(name+".json"))
        kind = "training" if name.endswith("_training") else "audit"
        item = index.event(kind, receipt["path"], batch)
        with ar.locked(index.control()/(item["key"]+".lock")):
            item = index.event(kind, receipt["path"], batch)
            require(index.head() == commit and item["archive"] == receipt and
                    item["commit"] in ("not requested", "pending", commit), name)
            item["commit"] = commit
            require(accepted(item, committed=True), name)
            index.save(item)
            saved[name] = item["key"]
            print(name, "verified", flush=True)
    ar.record(control()/"delivery.json", dict(batch=batch, commit=commit, rows=saved, verified=index.timestamp()))


def main():
    import argparse
    from .release import accept, inventory

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("review", "draft", "deliver", "confirm"))
    action = parser.parse_args().action
    if action == "confirm":
        return confirm()
    state, root = inventory()
    folder = control()/"narratives"
    accepted = folder/"verified.json"
    identity = dict(batch=state["batch"], manifest=sha(root/"manifest.json"), joint=sha(control()/"receipts/joint.json"),
                    review=sha(Path(__file__).with_name("release.py")))
    if action == "review":
        accept(state, root, identity)
        ar.record(accepted, identity)
        update(state, "joint", "回读 CPU2，独立复算全部配对表及验证解通过")
        return
    require(read(accepted) == identity, "review the published inputs first")
    receipt = read(control()/"receipts/acceptance.json")
    require(read(ar.verify(receipt)/"manifest.json")["identity"] == identity, "review receipt")
    reports = [Report(root, state, f) for f in FREQ]
    for r in reports:
        r.proofs = {g: {side: r.details(g, side) for side in SIDE} for g in G}
    outputs = {}
    for r in [Report(root, state), *reports]:
        key = r.freq or "all"
        placeholder = "编辑复核区"
        full = r.render(placeholder, reports)
        draft = folder/"draft"/(key+".md")
        text = index.report_bytes(full)
        require(text.count(placeholder) == 1, draft)
        if action == "draft":
            ar.atomic(draft, full)
            print(draft, len(full))
        else:
            require(draft.read_bytes() == full, draft)
            essay = (folder/"reviewed"/(key+".md")).read_text(encoding="utf-8").strip()
            require(essay and placeholder not in essay, key)
            data = text.replace(placeholder, essay).encode()
            index.report_bytes(data)
            outputs[key] = data
    if action == "deliver":
        deliver(state, outputs)


if __name__ == "__main__":
    main()
