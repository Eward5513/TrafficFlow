"""Create reviewable Chinese narratives from the verified archives. No automatic Git commit."""
import argparse
import os
from pathlib import Path

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.high703.delivery import receipt, verified
from MSTT.high703.protocol import (BRANCH, DAYS, FREQ, KEYS, MODULE, SEEDS, control, read, receipt_text,
                                   require, sha, update)
from .score import BASE, CROSS, DETAIL, GEOMETRY, N, PARTS, RULES, SIDES

ALL = "四频"
PRIMARY = [3, 7, 8]
LABELS = ["全网", "低半", "高半", *PARTS[3:]]
HOLDER = "编辑复核区"


def number(x):
    return f"{x:.7f}" if isinstance(x, (float, np.floating)) else str(x)


def vec(x, p=6):
    return " / ".join(f"{v:.{p}f}" for v in x)


def pct(v):
    return f"{100*v:.3f}%"


def interval(v):
    return vec([np.min(v), np.max(v)])


def benefit(values, i):
    return values[..., BASE[i]]-values[..., i]


class Report:
    def __init__(self, state, root, seal, checks, title):
        self.state, self.root, self.seal, self.checks = state, root, seal, checks
        self.title = title
        self.freqs = FREQ if title == ALL else (title,)
        self.data = {}
        self.freeze = read(seal/"freeze.json")
        self.lines = []
        for f in self.freqs:
            self.data[f] = {}
            for side in SIDES:
                with np.load(root/"tables"/("High703-"+f)/(side+".npz")) as z:
                    self.data[f][side] = dict(z)

    def array(self, f, name, side="test"):
        return np.stack([self.data[g][side][name] for g in (FREQ if f == ALL else [f])])

    def write(self, *lines):
        self.lines.extend([*lines, ""])

    def table(self, labels):
        self.write()
        self.row(*labels.split())
        self.row(*(["---"]*len(labels.split())))

    def row(self, *v):
        self.lines.append("|"+"|".join(map(number, v))+"|")

    def section(self, name):
        self.write("", "## "+name)

    def summary(self):
        batch = self.state["batch"]
        links = (" · ".join(f"[{f} 分报告]({f}/REPORT.md)" for f in FREQ) if self.title == ALL
                 else "[四频总报告](../REPORT.md)")
        self.write(f"# TimeE-High703 独立高流量专家 · {self.title}", "",
                   f"宣城 3 秒数据 · p5_p15 · {batch} · {links}", "", HOLDER)
        self.write("测试流入 MAE，单位为辆／路／5 分钟。收益为同口径参照减当前，正值为改善。"
                   "直接主方案用 FIX，修正后主方案用 FIX-transfer。下表为连续预测。")
        self.table("频率 E HIGH EQ FIX 收益 B_K HIGH-K EQ-K FIX-transfer 净收益 FIX-recal")
        for f in self.order:
            m = self.array(f, "error")[..., 0, 0].mean((0, 1, 2))/N
            self.row(f, *m[:4], m[0]-m[3], *m[4:8], m[4]-m[7], m[8])
        self.section("比较口径")
        self.write("每频从随机初始化训练一个 699,464 参数的完整 TimeE。所有 1,406 路都参与时空注意力，"
                   "仅训练期均值稳定排序的 C2 和 C3 共 703 路提供输出监督。四状态依次为流入、流出、期初、期末存量。"
                   "六通道观测含速度和计数，使用原训练期标准化、官方日型、TOD8 和联合小时8，连续 12 片重建末片，保留零值。",
                   "", "高半用 E+a(F−E)，其余直接取 E。HIGH 在高半即 F，EQ 为等权。"
                   "卡尔曼只改流入，H=A_hist+K[X−(1−c)A_hist]，B_K=(1−λ)E+λH。"
                   "HIGH-K、EQ-K 和 FIX-transfer 沿用各自比例，FIX-recal 仅作敏感性对照。"
                   "修正与下界不代表四状态联合守恒。低半逐点保持相应基准，所有块都验证全网绝对收益等于高半绝对收益一半。",
                   "", "模型、训练抽样及日程种子各为 42。4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。"
                   "每个自然日 277 窗，目标片 11–287。训练 5,540 窗，验证、测试每抽样各 1,108、1,385 窗。"
                   "五抽样共享真值，四频共享自然日。配对块并非独立重复训练。单模型种子，既有测试期已反复用于研究。"
                   "本轮没有重训通用对照，不能从差值识别解冻注意力、随机因素或专家分化的独立因果效应。")

    @property
    def order(self):
        return (*FREQ, ALL) if self.title == ALL else self.freqs

    def fits(self):
        self.section("验证锁定的比例和迁移")
        self.write("所有比例在 703 路、四日五抽样上合并求较低加权中位数，零方向只进误差分母。"
                   "I 是直接目标，K 是固定修正后的重校目标。误差列均为高半流入。")
        self.table("频率 目标 E占比 F占比 最优区间 触边 零方向 平局 a=0 a=0.5 a=1 最优 留日均值 测试")
        for f in self.freqs:
            for t, j in (("I", 3), ("K", 8)):
                fits = self.freeze["fits"][t]["High703-"+f]
                fit = fits["full"]
                self.row(f, t, *[f"{fit[k]:.17g}" for k in ("E", "F")], vec(fit["interval"], 15),
                         "是" if fit["endpoint"] else "否", fit["zero"], fit["ties"], fit["left"], fit["equal"],
                         fit["right"], fit["mae"], np.mean([fits[d]["held"] for d in DAYS["validation"]]),
                         self.array(f, "error")[..., j, 0, 2].mean()*2/N)
        self.table("频率 c K λ 迁移E 迁移F 迁移H 重校E 重校F 重校H")
        for f in self.freqs:
            c, k, lam = self.freeze["kalman"][f]
            weights = []
            for t in ("I", "K"):
                a = self.freeze["fits"][t]["High703-"+f]["full"]["t"]
                weights.extend([(1-lam)*(1-a), (1-lam)*a, lam])
            self.row(f, c, k, lam, *weights)
        self.write("", "同步留一验证日只检验融合比例的跨日稳定性。网络选模已用完整验证期。每折排除该日全部五抽样。")
        self.table("频率 留出日 直接a 重校a E FIX B_K 迁移 重校")
        for f in self.freqs:
            for i, day in enumerate(DAYS["validation"]):
                m = self.array(f, "error", "oof")[0, i, :, :, 0, 2].mean(0)*2/N
                self.row(f, day[-2:], *(format(self.freeze["fits"][t]["High703-"+f][day]["t"], ".17g")
                                        for t in ("I", "K")),
                         *m[[0, 3, 4, 7, 8]])
        self.write("", "完整验证误差曲线，共用高半 F 权重横轴。")
        self.table("频率 目标 "+" ".join(f"{x/10:.1f}" for x in range(11)))
        for f in self.freqs:
            for t in ("I", "K"):
                self.row(f, t, *self.freeze["fits"][t]["High703-"+f]["full"]["curve"])

    def main(self):
        self.section("测试全网、高半、低半与成对下界")
        self.write("每格为五抽样等权均值和样本标准差。四频先在同抽样内等权平均，再跨抽样汇总。"
                   "百分比为均值收益除以对应基准。下界对双方施加 max(X, 流入)，沿用原比例。"
                   "每点 X 不超过真值，平均正缺口与施加下界的 MAE 降幅一致。")
        self.table("频率 规则 下界 区域 点数 MAE 抽样SD 收益 收益SD 相对收益 平均正缺口")
        for f in self.order:
            sums = self.array(f, "error")
            for i, rule in enumerate(RULES):
                for floor in (0, 1):
                    for g in (0, 2, 1):
                        n = self.array(f, "n")[..., g]
                        values = sums[..., floor, g]/n[..., None]
                        means = values.mean((0, 1))
                        gains = benefit(means, i)
                        self.row(f, rule, "是" if floor else "否", LABELS[g], int(n.sum()),
                                 means[:, i].mean(), means[:, i].std(ddof=1), gains.mean(), gains.std(ddof=1),
                                 pct(gains.mean()/means[:, BASE[i]].mean()),
                                 ((sums[..., i, 0, g]-sums[..., i, 1, g])/n).mean())
        self.section("直接四状态误差与守恒")
        self.write("各向量按流入、流出、期初、期末排列。J 为四状态投影后 MAE 加 0.5 倍投影前 MAE。"
                   "负值率按全网所有状态元素统计，守恒检查针对投影后。")
        self.table("频率 规则 投影后MAE 投影前MAE J 高半J 守恒均值 守恒最大 负值率后 负值率前")
        for f in self.order:
            for i in range(4):
                v = self.array(f, "channels")[..., i, :, :, :].mean((0, 1, 2))/N
                res = self.array(f, "residual")[..., i, :]
                neg = self.array(f, "negative")[..., i, :, :].mean((0, 1, 2, 4))/N
                j = v.mean(-1)@[1., .5]
                self.row(f, RULES[i], vec(v[0, 0]), vec(v[0, 1]), j[0], 2*j[1],
                         res[..., 0].mean()/N, res[..., 1].max(), *map(pct, neg))

    def parts(self):
        self.section("难点切片和验证到测试的贡献变化")
        self.write("X 是当前片观测流入，不能直接解释为真实渗透率。X 五档只覆盖高半。"
                   "各组贡献均折算到全网，重叠切片不能求和。构成项为占比变化乘验证组内收益，效果项为测试占比乘组内收益变化。"
                   "下表同时给出留日折外贡献，和完整验证到测试的分解分开。")
        self.table("频率 规则 切片 点数 测试占比 组内MAE 组内收益 留日贡献 验证占比 验证贡献 测试贡献 构成项 效果项")
        for f in self.order:
            data = []
            for side in SIDES:
                n = self.array(f, "n", side).sum((0, 1, 2))
                err = self.array(f, "error", side)[..., 0, :].sum((0, 1, 2))
                data.append((n/n[0], err/n, n))
            (p, v, _), (po, o, _), (q, t, counts) = data
            for i in (1, 2, 3, 5, 6, 7, 8):
                a, b = v[BASE[i]]-v[i], t[BASE[i]]-t[i]
                composition, effect = (q-p)*a, q*(b-a)
                require(abs(q*b-p*a-composition-effect).max() < 1e-10, f)
                for g, name in enumerate(LABELS):
                    self.row(f, RULES[i], name, int(counts[g]), pct(q[g]), t[i, g], b[g],
                             po[g]*(o[BASE[i], g]-o[i, g]), pct(p[g]), p[g]*a[g], q[g]*b[g],
                             composition[g], effect[g])

    def geometry(self):
        self.section("专家精度和误差抵消")
        self.write("端点顺序为参照、完全替换，修正侧均使用 H 后的端点。偏差为预测减真值。"
                   "精度项等于 a 乘两端点 MAE 差，抵消项为两端误差的凸组合减融合误差。只在连续预测上分解。"
                   "共同低估和高估用严格不等，夹住真值含端点。方向错误包含从已命中点移开，过冲指方向正确却走得过远。"
                   "损害列为对组内 MAE 的增加。道路按组内累计净收益判胜负，剔除无该类点的道路。")
        self.table("频率 口径 组 偏差两端 相关 间距 同低 同高 夹住 精度项 抵消项 方向错占比 方向损害 过冲占比 过冲损害 点胜负% 路胜负%")
        tails = []
        for f in self.freqs:
            geo = self.array(f, "geometry").sum((0, 1, 2))
            roads = self.array(f, "roads").sum((0, 1, 2))
            for j, rule in enumerate(PRIMARY):
                for g, name in enumerate(DETAIL):
                    u = dict(zip(GEOMETRY, geo[j, g]/geo[j, g, 0]))
                    l, r = u["bias_E"], u["bias_F"]
                    corr = (u["product"]-l*r)/np.sqrt((u["square_E"]-l*l)*(u["square_F"]-r*r))
                    n, gain = roads[j, g]
                    gain = gain[n > 0]
                    require(abs(u["error_E"]-u["error_P"]-u["expert"]-u["cancellation"]) < 1e-10, name)
                    self.row(f, RULES[rule], name, vec([l, r]), corr, u["distance"], pct(u["under"]), pct(u["over"]),
                             pct(u["covered"]), u["expert"], u["cancellation"], pct(u["wrong"]), u["wrong_loss"],
                             pct(u["overshoot"]), u["overshoot_loss"], vec([100*u["better"], 100*u["worse"]], 2),
                             vec([100*(gain > 0).mean(), 100*(gain < 0).mean()], 2))
                    tails.append([f, RULES[rule], name, vec([u["error_E"], u["error_F"], u["error_P"]]),
                                  *map(vec, self.data[f]["test"]["tails"][j, g])])
        self.write("", "三元组依次为参照、完全替换、融合。尾部分位数汇集该频率全部测试点。")
        self.table("频率 口径 组 MAE P90绝对误差 P99绝对误差")
        for row in tails:
            self.row(*row)
        self.write("", "固定完整验证系数，比较验证与测试的组内收益。每个数对依次为完整验证、测试。"
                   "端点差为参照 MAE 减完全替换 MAE。精度项加抵消项等于融合收益。"
                   "四频按组内点数合并各频贡献，保留各自系数。")
        self.table("频率 口径 组 端点差 精度项 抵消项 融合收益")
        for f in self.order:
            full, test = (self.array(f, "geometry", side).sum((0, 1, 2)) for side in ("full", "test"))
            for j, rule in enumerate(PRIMARY):
                for g, name in enumerate(DETAIL):
                    pair = np.stack([full[j, g], test[j, g]])
                    u = dict(zip(GEOMETRY, (pair / pair[:, :1]).T))
                    gain = u["error_E"] - u["error_P"]
                    require(abs(gain-u["expert"]-u["cancellation"]).max() < 1e-10, (f, rule, name))
                    self.row(f, RULES[rule], name, vec(u["error_E"]-u["error_F"]),
                             vec(u["expert"]), vec(u["cancellation"]), vec(gain))
        self.section("修正与专家调整的相互作用")
        self.write("q=(1−λ)α(F−E)，低半为零。缩放差为同 q 对 E 的收益减直接收益，交互差为净收益减同 q 对 E 的收益。"
                   "回吐指修正先改善、专家再损害，补回指修正先损害、专家再改善，不要求跨回原 E。两列贡献均以全网为分母。")
        self.table("频率 组 E→FIX E→B_K B_K→迁移 E→迁移 保留率 同q对E 缩放差 交互差 回吐点 回吐贡献 补回点 补回贡献")
        for f in self.order:
            for g in (0, 2, 5, 6, 7):
                v = self.array(f, "cross").sum((0, 1, 2))
                u = dict(zip(CROSS, v[g]))
                n = u["n"]
                d, a, b, q = [(u[left]-u[right])/n for left, right in
                              (("E","direct"), ("E","B_K"), ("B_K","transfer"), ("E","same_q"))]
                self.row(f, LABELS[g], d, a, b, a+b, pct(b/d) if abs(d) > 1e-12 else "—", q, q-d, b-q,
                         int(u["erased_n"]), u["erased_gain"]/v[0, 0], int(u["recovered_n"]), u["recovered_gain"]/v[0, 0])

    def stability(self):
        self.section("测试配对块和同步删一")
        self.write("每个块为频率 × 日期 × 观测抽样。胜平负按未舍入全网收益判定。日期从 26 到 30 日，抽样从 42 到 46。"
                   "删一列为最小值和最大值，全程固定系数。")
        self.table("频率 规则 胜/平/负 最差频/日/抽样 最差收益 按日收益 按抽样收益 删一日 删一频")
        for f in self.order:
            vals = self.array(f, "error")[..., 0, 0]/N
            for i in (1, 2, 3, 5, 6, 7, 8):
                gain = benefit(vals, i)
                k, d, s = np.unravel_index(gain.argmin(), gain.shape)
                by_day, draws, freq = gain.mean((0, 2)), gain.mean((0, 1)), gain.mean((1, 2))
                self.row(f, RULES[i], f"{(gain>0).sum()}/{(gain==0).sum()}/{(gain<0).sum()}",
                         f"{FREQ[k] if f==ALL else f}/{26+d}/{42+s}", gain.min(), vec(by_day), vec(draws),
                         interval((by_day.sum()-by_day)/4), interval((freq.sum()-freq)/3) if f == ALL else "—")
        if self.title == ALL:
            return
        f = self.title
        self.write("", "按测试日和抽样拆开的全网 MAE。")
        self.table("日 抽样 "+" ".join(RULES))
        v = self.array(f, "error")[0, ..., 0, 0]/N
        for d, day in enumerate(DAYS["test"]):
            for s, seed in enumerate(SEEDS):
                self.row(day[-2:], seed, *v[d, s])
        self.write("", "按日和小时拆解贡献。各行以该频率全部测试点为分母，可沿同一时间维度累加。"
                   "小时为目标片起始时刻，零时仅含第 11 片。")
        self.table("区间 切片 点数 占比 E FIX 直接贡献 B_K 迁移 修正贡献 重校贡献")
        hours = self.array(f, "hourly").sum((0, 1, 2))
        sizes = self.array(f, "hourly_n").sum((0, 1, 2))
        daily = self.array(f, "error")[0, ..., 0, :].sum(1)
        counts = self.array(f, "n")[0].sum(1)
        for tag, errors, n in [("日", daily[:, [0,3,4,7,8]], counts),
                               ("时", np.moveaxis(hours, -1, 0), sizes.T)]:
            for i, row in enumerate(errors):
                for g in (2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14):
                    size = n[i, g]
                    if not size:
                        continue
                    e, p, b, t, u = row[:, g]
                    self.row(f"{i+26 if tag=='日' else i:02}{tag}", LABELS[g], int(size), pct(size/(25*N)),
                             e/size, p/size, (e-p)/(25*N), b/size, t/size, (b-t)/(25*N), (b-u)/(25*N))

    def history(self):
        old = read(self.root/"historical.json")
        self.section("历史方案的同口径距离")
        self.write("A 为冻结单支，B 为冻结高低双支。S2、J1 的旧主结果采用修正后重校，单独与本轮重校对齐。"
                   "同名规则指各自的拟合策略，权重与训练路径均可能不同。保留旧方案原全网值。"
                   "旧低贡献为全网收益减高半贡献，若低半均固定基准，只能从分组推导旧高贡献。"
                   "旧高半 MAE 由共同基准减两倍高贡献还原，差列为本轮收益减旧收益。"
                   "旧表仅作聚合比较，没有重训、重估或声称逐点配对胜负。S2、J1 仅列有依据的连续预测，不补造下界或等权数据。")
        self.table("频率 旧法 规则 下界 旧全网 旧高半 旧高贡献 旧低贡献 新全网 新高半 新高贡献 高贡献差 全网收益差")
        for f in self.order:
            m = self.array(f, "error").mean((0, 1, 2))/N
            for method in ("A", "B", "S2", "J1"):
                for i in (2, 3, 6, 7, 8):
                    for floor in (0, 1):
                        rows = [r for r in old["rows"] if r["method"] == method and r["matched"] == i
                                and r["floor"] == floor and (f == ALL or r["f"] == f)]
                        if not rows:
                            continue
                        require(len(rows) == (20 if f == ALL else 5), (f, method))
                        err, high, total = [np.mean([r[name] for r in rows]) for name in ("all", "contribution", "gain")]
                        base, v = m[[BASE[i], i], floor]
                        gain = base[0]-v[0]
                        self.row(f, method, RULES[i], "有" if floor else "无", err, 2*(base[2]-high), high,
                                 total-high, v[0], 2*v[2], gain, gain-high, gain-total)
        self.write("", "经回执和成员摘要核对的历史代次如下。", "", old["frozen"], "", old["old"])

    def evidence(self):
        self.section("选模、训练证据和成本")
        self.write("主副分别按五抽样高半 I、J 均值的最早最小值选择，轮次从 1 起。仅主检查点参与融合。"
                   "各模型 FP32，关闭 AMP、TF32，批量 16 / 32，原 AdamW、五轮预热、余弦退火和裁剪 5。"
                   "每轮训练 347 步。J 的两项分母均为批内样本数乘 703 乘 4。")
        rows, checks, cost, probes = {}, [], [], []
        self.table("频率 角色 轮 验证I 验证J 测试I 测试J 检查点SHA-256")
        for f in self.freqs:
            key = "High703-"+f
            job = self.state["jobs"][key]
            train, val, test = [ar.cpu_root()/job[k] for k in ("result_rel", "validation_rel", "audit_rel")]
            selected = read(train/"selection.json")
            a, b = read(val/"validation.json"), read(test/"test.json")
            meta = read(train/"run_metadata.json")
            rows[f] = read(train/"training_history.json")
            for role in ("I", "J"):
                self.row(f, role, selected["epochs"][role]+1, *a["stats"][role]["mean"],
                         *b["stats"][role]["mean"], selected["winners"][role])
            for side, rec in (("验证", a), ("测试", b)):
                data = [(v["max"], seed["seed"], name, v["at"], v["tolerance"]) for seed in rec["rows"]
                        for name, v in seed["qc"].items() if isinstance(v, dict)]
                for tol in sorted({r[-1] for r in data}):
                    checks.append([f, side, *max(r for r in data if r[-1] == tol)])
            cost_data = read(val/"cost.json")
            e, both = (cost_data["timings"][k] for k in ("E", "E+F"))
            cost.append([f, cost_data["device"], meta["train_wall_time_sec"]/3600, a["seconds"], b["seconds"],
                         meta["peak_gpu_memory_allocated_mb"], meta["peak_gpu_memory_reserved_mb"],
                         e["median"], both["median"], both["median"]/e["median"],
                         e["additional"]/2**20, both["additional"]/2**20])
            for p in sorted((train/"monitoring/high703").glob("epoch_*.json")):
                probes.append((f, read(p)))
        self.write("", "单 E 699,464 参数，部署 E+F 共 1,398,928 参数。时间取同卡同一验证批量 32，输入已在显存，"
                   "各预热 5 次、同步测量 20 次的中位数。包括完整前向、物理尺度输出和双模型高半等权运算，"
                   "无前缀缓存，不含读盘和历史先验。训练含逐轮验证。回放秒数含双角色与 E 核验，测试不含收尾发布。"
                   "显存为 MiB，训练为峰值，计时为相对驻留模型的额外分配。高半监督仍执行全路网注意力。")
        self.table("频率 设备 训练h 验证s 测试s 训练分配 训练预留 E毫秒 双毫秒 倍率 E额外 双额外")
        for row in cost:
            self.row(*row)
        self.write("", "真实更新第一批，最大差为物理量两项损失和合计的独立复算误差。输出梯度取绝对最大值。"
                   "允许低半表征通过注意力回传。位移含 AdamW 衰减，不能代替梯度。完整逐参数证据见训练目录 monitoring/high703。"
                   "通用监控的固定样本探针在全网做诊断，不参与优化、选模或系数拟合。")
        self.table("频率 轮 损失 分母 最大差 裁剪前范数 低final 低raw 高final 高raw")
        for f, probe in probes:
            self.row(f, probe["epoch"], probe["loss"], probe["n"], f'{max(probe["delta"]):.3g}', probe["pre_clip"],
                     *(f'{probe["outputs"][k][side+"_max"]:.5g}' for side in ("low", "high") for k in ("final_pred","raw_pred")))
        if self.title != ALL:
            self.write("", "模块 L2 范数。分半梯度仅对道路嵌入和自适应表统计。")
            self.table("轮 模块 梯度 更新 相对初始位移 高半梯度 低半梯度")
            for f, probe in probes:
                params = list(probe["parameters"].values())
                for g in sorted({v["group"] for v in params}):
                    group = [v for v in params if v["group"] == g]
                    def length(k):
                        return np.linalg.norm([r[k] for r in group])
                    self.row(probe["epoch"], g, *(f"{length(k):.6g}" for k in ("gradient", "update")),
                             pct(length("displacement")/length("initial_norm")) if length("initial_norm") else "初始为零",
                             *(f"{length(k):.6g}" if k in group[0] else "—" for k in ("high","low")))
            self.write("", "逐轮轨迹，抽样从 42 到 46。")
            self.table("轮 学习率 训练J 在线I 验证I 验证J 五抽样I 五抽样J 秒")
            for row in rows[self.title]:
                self.row(row["epoch"]+1, f'{row["learning_rate"]:.6g}', row["train_loss"], row["train_inflow_mae_online"],
                         row["selection_value"], row["val_objective_loss"],
                         *(vec(row[f"validation_seed_{s}_{field}"] for s in SEEDS)
                           for field in ("inflow_mae","objective_loss")), row["epoch_total_seconds"])
        self.section("回放与验收")
        self.write("按切分、容差列最差位置，坐标从零起，预测轴为窗、路、投影后或前、通道，指标轴为 I、J。"
                   "离散键、真值、路序和低半直通逐点一致。独立回读使用排序中位数复算 40 个解，并重建全部 100 个测试块。")
        self.table("频率 切分 最大差 抽样 检查 位置 容差")
        for f, side, maximum, seed, name, at, tol in checks:
            self.row(f, side, f"{maximum:.9g}", seed, name, at, tol)
        self.table("频率 E运行号 E轮 E主检查点SHA-256 CPU2重算最大差")
        for f in self.freqs:
            self.row(f, *self.state["plan"]["parents"][f], f'{self.checks["jobs"]["High703-"+f]["max_delta"]:.4g}')

    def provenance(self):
        s = self.state
        stamp = read(self.seal/"opening.json")
        self.write("", f"验证封存 {self.freeze['utc']}，测试开放 {stamp['utc']}，封存 SHA-256 为 {stamp['sha256']}。",
                   "", f"基线 {s['base']}，启动 {s['revision']}，联合评分 {s['code']}，方案摘要 {s['signature']['plan']}。",
                   "", f"最高同时占用 {s['observed_peak']} 张物理卡，租约峰值 {s['reservations_peak']}。"
                   "下表记录所有尝试，RSS 为控制器轮询到的进程峰值。运行版本和完整 UUID 见独立复核代次 state.json。")
        self.table("阶段 版本 PID GPU 开始UTC 结束UTC RSSGiB 状态 退出")
        for token, w in sorted(s["workers"].items(), key=lambda x:x[1]["started"]):
            if w["key"] not in ("joint", *self.freqs, *("High703-"+f for f in self.freqs)):
                continue
            self.row(token, w["code"][:12], w.get("pid","—"), w["gpu_uuid"][:12] or "CPU", w["started"][:19],
                     w.get("ended","")[:19], w.get("rss_peak",0)/2**30, w["status"], w.get("exit","—"))
        self.section("CPU2 原件和回执")
        self.write("下列位置相对 CPU2 正式输出根。回执 files 含相对文件名、字节和 SHA-256。"
                   "训练保留主、副及末轮检查点。验证代次含路序和成本。测试代次与验证代次按切分、抽样、日期分片。"
                   "封存代次含验证历史量，联合代次含测试历史量、paired.npz、各频 tables 和 schema.json，独立复核代次含 checks.json。")
        self.table("对象 文件数 字节 相对路径 回执 回执SHA-256")
        for key in members(self.freqs):
            item = receipt(key)
            self.row(key, item["files"], item["bytes"], item["path"], item["receipt"], item["sha256"])

    def render(self):
        self.summary()
        self.fits()
        self.main()
        self.stability()
        self.parts()
        self.geometry()
        self.history()
        self.evidence()
        self.provenance()
        return ("\n".join(self.lines).rstrip()+"\n").encode()


def members(freqs):
    return [f"High703-{f}_{stage}" for f in freqs for stage in ("training", "validation", "replay")]+[
        "seal", "joint", "acceptance"]


def deliver(state, reports):
    from experiment_delivery import training_event
    batch = state["batch"]
    prefix = Path("analysis")/MODULE/"report"/batch
    for key, job in state["jobs"].items():
        f = job["freq"]
        payload = {str(prefix/f/"REPORT.md"): reports[f]}
        run = ar.cpu_root()/job["result_rel"]
        sel = read(run/"selection.json")
        detail = (f"高半主副轮 {sel['epochs']['I']+1}/{sel['epochs']['J']+1}，训练 {sel['code']}，"
                  f"测试 {read(run/'run_metadata.json')['test_code']}，复核与报告 {index.head()}")
        update(state, key, detail, stage="validation", receipt=receipt(key+"_validation"), reports=payload)
        update(state, key, detail, receipt=receipt(key+"_replay"), reports=payload)
        item = training_event(job["result_rel"], batch)
        with ar.locked(index.control()/(item["key"]+".lock")):
            item = training_event(job["result_rel"], batch)
            require(item["archive"] == receipt(key+"_training"), key)
            item["scope"] = (f"正式发布通过。{detail}。训练抽样及日程 42，对照 E {state['inputs'][f]['run']}。"
                             f"回放 {job['audit_rel']}"+receipt_text(item["archive"]))
            item["linked_audit_status"] = "独立回放与联合审计已验收"
            index.update(item, reports=payload, commit=False)
    general = {str(prefix/"REPORT.md"): reports["all"]}
    for stage, name in (("seal","seal"), (None,"joint"), ("review","acceptance")):
        update(state, "joint", f"四项训练、五抽样、历史修正和独立复核均已验收，报告 {index.head()}",
               stage=stage, receipt=receipt(name), reports=general)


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
    saved = {}
    for name in members(FREQ):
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
    from .release import review, inventory
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("review", "draft", "deliver", "confirm"))
    action = parser.parse_args().action
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    if action == "confirm":
        return confirm()
    if action == "review":
        return review()
    state, root, sealed = inventory()
    folder = control()/"narratives"
    rec = receipt("acceptance")
    accepted = verified("acceptance", Path(state["joint_rel"]).with_name(state["generation"]+"_review"))
    checks = read(accepted/"checks.json")
    require(read(accepted/"manifest.json")["source"] == receipt("joint") and checks["passed"]
            and checks["fits"] == 40 and checks["test_blocks"] == 100 and rec["files"] > 0, "acceptance")
    outputs = {}
    for title in (ALL, *FREQ):
        r = Report(state, root, sealed, checks, title)
        key = "all" if title == ALL else title
        placeholder = HOLDER
        full = r.render()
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
