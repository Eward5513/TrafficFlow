"""Render the numeric sections of the Chinese review from one verified generation.

Run with GENERATION as the only argument. Writes Markdown to stdout, no mutations.
The decision narrative is written and reviewed separately.
"""
from itertools import product
import sys

import numpy as np
import experiment_archive as ar
import experiment_index as index

from ..compact_io import FREQ, N, need
from ..kalman_sources import BATCH
from ..kalman_effects import PARAMETERS
from .fit import FOLDS, JOINT, MAIN, SPLITS, TARGETS
from .inputs import EL, VALID
from .run import BASE
from .score import PART, SIDES
from .selection import pool

O, V, T = SIDES
ALL = "四频"
F = (*FREQ, ALL)
A = {}
OFF = {}
BEGIN = 1
for name, size in PART.items():
    OFF[name] = slice(BEGIN, BEGIN+size)
    BEGIN += size


def load(run):
    global PLAN, ID, QC, KEYS, RANK, FIT, PATH, REC, CLS, ROADS
    item = index.event("audit", str(BASE/run), BATCH)
    REC = item["archive"]
    PATH = ar.verify(REC)
    need(PATH == ar.cpu_root()/BASE/run, run)
    PLAN, ID, QC = (ar.read(PATH/(k+".json")) for k in ("freeze", "identity", "qc"))
    need(QC["passed"] and QC["freeze"] == ar.sha(PATH/"freeze.json"), "seal")
    RANK, FIT = PLAN["decisions"], PLAN["fits"]
    CLS, ROADS = np.array(ID["cls"]), ID["road"]
    KEYS = {}
    for side in SIDES:
        rows, cases = {}, []
        for f, seed in product(FREQ, range(42, 47)):
            with np.load(PATH/f"{side}_{f}_{seed}.npz") as z:
                lookup = {tuple(k): i for i, k in enumerate(z["keys"])}
                need(not KEYS or KEYS == lookup, "same grid")
                KEYS = lookup
                for k in z.files:
                    if k in ("keys", "cases") or (k == "road" and side != T):
                        continue
                    val = z[k]
                    if k not in rows:
                        rows[k] = np.empty((4, 5, *val.shape))
                    rows[k][FREQ.index(f), seed-42] = val
                if side == T:
                    cases.extend((f, seed, point) for point in z["cases"])
        A[side] = rows
        A[side]["cases"] = cases


def fl(x, precision=9):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{precision}f}"


def pc(a, b=1.):
    return f"{a/b:.3%}" if b > 0 else "—"


def vec(seq, precision=9):
    return " / ".join(fl(v, precision) for v in seq)


def ints(seq):
    return "/".join(str(int(i)) for i in seq)


def row(*x):
    print("|"+"|".join(fl(v) if isinstance(v, (float, np.floating)) else str(v) for v in x)+"|")


def table(headers):
    cols = headers.split()
    print()
    row(*cols)
    row(*(["---"]*len(cols)))


def prose(s):
    print("\n"+s+"\n")


def details(title):
    prose("<details><summary>"+title+"</summary>")


def close():
    prose("</details>")


def byf(x, f):
    return x if f == ALL else x[FREQ.index(f):FREQ.index(f)+1]


def data(t, k, side=T, f=ALL, field="sums"):
    return byf(A[side][field], f)[:, :, :, KEYS[t, k]]


def errors(t, k, side=T, f=ALL):
    return data(t, k, side, f)[..., 0]/N


def mae(t, k, side=T, f=ALL):
    return errors(t, k, side, f).mean()


def gains(t, k, side=T, f=ALL, ref=None):
    a = data(t, k, side, f)
    return (a[..., 1]-a[..., 0])/N if ref is None else errors(t, ref, side, f)-a[..., 0]/N


def gain(*args, **kwargs):
    return gains(*args, **kwargs).mean()


def winner(t):
    return RANK[t]["formal"][0]


def representatives(t):
    return list(dict.fromkeys(["R0", "R1", "R4", "A4", "A1", "A3", "L1", "L2", "L3", "G2", "D3",
                               winner(t), RANK[t]["ranking"][0], *RANK[t]["budgets"].values(),
                               "R5", "D4", "M",
                               *([] if t == "S" else [*JOINT, "R0h", "R0c", "R1h", "R1c", "A4c", "L3h",
                                                       "R1pool", "C3", "V1", "V2", "biasc"]+
                                 (["V3"] if t == "B" else []))]))


def group(t, k, side=T, f=ALL, key="main"):
    values = data(t, k, side, f, "cells")[..., OFF[key]]
    counts = byf(A[side]["count"], f)[..., OFF[key]]
    return values, counts


def average_group(*args):
    val, cnt = group(*args)
    return val.sum((0, 1, 2)), cnt.sum((0, 1, 2))


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def results():
    prose("## 2　如何选型与读表")
    prose("每块 277 × 1,406 点，所有零值和负预测保留。先加总一个频率和抽样下所有日期的绝对误差，"
          "除以实际点数，再对抽样和频率等权。单位为辆／道路／5 分钟。下文 O、V、T 依次为同步整日折外、"
          "四日全量拟合及冻结测试。收益一律为参照 MAE 减当前 MAE。S 和 P_E 的默认参照为 E，P_B 为 B。"
          "R0、R1、R4 分别为本目标的等权、动态、训练时表，各自估计外层系数。S 表示纯专家，E 表示 P_E，B 表示 P_B。"
          "分区和反事实表的 oof、full、test 分别对应 O、V、T。")
    prose("令 H=A+K[X−(1−c)A]，B=(1−λ)E+λH。P_E=E+α(S−E)，P_B=B+(1−λ)α(S−E)。"
          "每支先投影再融合，同点权重作用于完整向量。纯专家只在允许的三支内估计。再分别在 E、B 上重新估计 α。"
          "J 系列直接以最终误差确定 β。表中 h、c、pool 分别表示外层按两半、四类和四频共用。"
          "C3 是仅将最高类独立，V1 再按 X<5 切开。V2 看 R0−E 的符号，V3 看其与 H−E 的乘积符号。"
          "biasa、biash、biasc 为全局、两半、四类残差下中位数。meanR0、meanR1 用四类验证平均调整量替代同点调整。")
    table("目标 正式数 含探索数 已计分含诊断 正式首选 含探索首选 按预算首选 折外精度与成本前沿")
    for t in TARGETS:
        r = RANK[t]
        row(t, len(r["formal"]), len(r["ranking"]), sum(a == t for a, k in KEYS),
            winner(t), r["ranking"][0], " ".join(f"{k}={v}" for k, v in r["budgets"].items()),
            "、".join(r["frontier"]))
    prose("预算按完整验证解，retain 是单频最多保留的分支数，calls 是每路最多调用数。前沿同时比较折外误差、平均调用、"
          "平均保存、在线路由和连续参数量。相差不超过 5×10⁻⁸ 时按上述成本再按编号优先。"
          "D3、D4、V1 受旧测试启发，计入含探索排名，正式排名排除。所有排名按同一族覆盖四频。"
          "即使整日留出，历史训练选轮、历史超参数和比较族都曾受这些日期影响，最小折外值还有多方案择优偏差。")
    for t in TARGETS:
        details(f"{t} 逐项排名、每频三次 MAE 和配对收益")
        prose("一个三元格按 O / V / T 排列。名次为正式 / 含探索。最后两列按测试均值计算，"
              "保留率以 R1 对默认参照的正收益为分母。负保留率表示损害。")
        table("名次 方案 频率 MAE 对默认参照 对R0 对R1 测试相对改善 保留率")
        r = RANK[t]
        for rank, k in enumerate(r["ranking"], 1):
            number = r["formal"].index(k)+1 if k in r["formal"] else "探"
            for f in F:
                scores = [data(t, k, s, f).mean((0, 1, 2))[:4]/N for s in SIDES]
                err, base, r0, r1 = np.array(scores).T
                row(f"{number}/{rank}", k, f, vec(err), vec(base-err), vec(r0), vec(r1),
                    pc(base[-1]-err[-1], base[-1]), pc(base[-1]-err[-1], gain(t, "R1", T, f)))
        close()
    details("20 个主输出跨目标名次与统一比例对照")
    prose("名次按各目标含探索候选的 O 排序。后两列是把 R0 的同一全局 α 套给该输出后，对 R0 的增量。")
    table("方案 S/E/B名次 E统一α的O/V/T B统一α的O/V/T")
    for k in MAIN:
        row(k, ints(RANK[t]["ranking"].index(k)+1 for t in TARGETS),
            *(vec(gain(t, k+"@0", s, ALL, "R0") for s in SIDES) for t in ("E", "B")))
    close()
    details("固定四映射、十个全局集合、非相邻划分与互换比例")
    prose("L_ 后两位是低、高半所选的全局编号，G_ 后是全局保留集合。X 和 Z 对应 02｜13、03｜12。"
          "@0、@1 分别借 R0、R1 的 α。fromE 原封不动迁移本轮 E 侧的系数。每格是默认参照下的 O / V / T 收益。")
    table("方案 频率 S E B")
    for k in sorted({k for t, k in KEYS if k.startswith(("X", "Z", "G_", "L_")) or k.endswith(("@1", "fromE"))}):
        for f in F:
            row(k, f, *(vec(gain(t, k, s, f) for s in SIDES) if (t, k) in KEYS else "—" for t in TARGETS))
    close()
    details("逐项换比例和换内部输出的分账")
    prose("以 R0 为起点，先将其 α 换为当前方案逐点对应的 α，再在该 α 下换 S。两列相加等于对 R0 的增量。"
          "J 用 β 行和还原。每格 O / V / T。无专家校准没有内部输出，单独见主表。")
    table("目标 方案 改比例 换输出 对R4总增量")
    for t in ("E", "B"):
        for k in pool(t):
            if not k.startswith(("bias", "mean")):
                row(t, k, *(vec(data(t, k, s)[..., j].mean()/N for s in SIDES) for j in (14, 15)),
                    vec(gain(t, k, s, ALL, "R4") for s in SIDES))
    close()


def compact(v, digits=8):
    return ",".join(f"{x:.{digits}g}" for x in v)


def weight_string(w, digits=8):
    return " · ".join(compact(v, digits) for v in w)


def parameters():
    prose("## 3　权重、预算和可复算的系数")
    prose("C0 到 C3 分别是 D1–3、D4–5、D6–7、D8–10，路数 421 / 282 / 281 / 422。"
          "四行权重依次对应 C0、C1、C2、C3。每行的列号固定为 F123、F023、F013、F012，"
          "例如 C1 的第二列为 F2。禁止支从未参与预测。R5 使用训练时类内误差最低支。A1、A2、A3、A4 分别为"
          "按类选一支、选一对等权、选一对估比、三支非负和为一。L1–3 将相同选法限制在两半各自允许的交集。"
          "G2、G3 先全网选集合，再与允许集取交集并等权。M 选流入中位数对应的整支，同值优先小编号。"
          "D1、D2 从 R0、R4 向 R1 插值，D3 仅低半动态，D4 仅高半动态。")
    table("周期 c K λ 旧直接α₂ 直接α₁/α₂ 卡尔曼α₁/α₂")
    for f in FREQ:
        p = FIT[f]["full"]["methods"]
        row(f, *(str(x) for x in PARAMETERS[f]),
            *(compact([p[t][i]["a"][0] for i in ("R0", "R1")], 14) for t in ("E", "B")))
    details("每种方案的成本和实际权重")
    prose("依次列出四频完整验证冻结解。保存列的每串数字为需保留的全局编号，空集记 ∅。调用列是"
          "每路 0 / 1 / 2 / 3 支的路数，按当前解可直接跳过零系数。M 仍需算三支。"
          "路由给出在线 / 曾需训练期分类器。S 独立用专家主干，E、B 均需独立 TimeE，保存非空时还需专家主干，"
          "B 另需历史 A。自由度是单频内层 / 外层，pool 的外层四频合计 1。离散列不计连续解落到边界。"
          "最后两列为测试平均最大内权和 1/Σw²，含不能提前省掉的动态零权，无内权时空缺。均为理论开销。")
    table("目标 方案 保存 各频调用分布 平均调用 路由 自由度 离散 最大内权 有效支数")
    for t in TARGETS:
        for k in pool(t):
            v = RANK[t]["rows"][k]
            rs = v["resources"]
            r = rs[0]
            row(t, k, " ".join("".join(map(str, u["retain"])) or "∅" for u in rs),
                " · ".join(ints(u["calls"]) for u in rs), fl(v["cost"][0], 4),
                ints([any(u["router"] for u in rs), any(u["training_router"] for u in rs)]),
                ints([r["inner"], r["outer"]]), r["discrete"],
                *(fl(data(t, k)[..., j].mean()/N, 5) if r["retain"] else "—" for j in (26, 27)))
    close()
    details("验证全量内部解、训练类均与 4 次留日解的选支变化")
    prose("每格用圆点分隔四个类，类内按上述三个允许编号排列。留出日依次为 22、23、24、25。"
          "R3 按路固定，R4 按路、小时和官方日型查询，缺格退回 R3。R1 用该点 S2_w。"
          "以上三表读取后按行归一，R0 恒为各 1/3。")
    table("周期 方法 四日解 留22 留23 留24 留25")
    for f in FREQ:
        fp = FIT[f]
        row(f, "R2", weight_string(fp["full"]["R2"], 12), *["固定"]*4)
        for k in ("R5", "A1", "A2", "A3", "A4", "L1", "L2", "L3", "G2", "G3", "X1", "X3", "Z1", "Z3"):
            row(f, k, *(weight_string(fp[h]["weights"][k], 12 if h == "full" else 6) for h in FOLDS))
        for k in ("D1", "D2"):
            row(f, k+" t", *(fp[h]["shrink"][k]["t"] for h in FOLDS))
        for k in ("gap", "span", "peak"):
            row(f, k+" 四分位", *(compact(fp[h]["quantiles"][k]) for h in FOLDS))
    close()
    details("A1–A3 每类全部选项及训练期固定支")
    prose("四日全量验证纯专家 MAE。三单支按该类允许顺序，三对依次为本地列 12、13、23。"
          "比例是给每对前者的权重。各类可加，三选一共覆盖 81 个映射。")
    table("周期 类 可用F 训练固定F 单支 二支等权 二支最优 比例")
    for f, c in product(FREQ, range(4)):
        log = FIT[f]["full"]["log"]["inner"][f"C{c}"]
        row(f, c, ints(EL[c]), EL[c, ID["static"][f]["slots"]["slots"][c]],
            *(vec(r["mae"] for r in log[k]) for k in ("single", "pairs", "edges")),
            vec(r["t"] for r in log["edges"]))
    close()
    details("外层 α、偏置或同类调整量，含所有重估的固定诊断")
    prose("每行先四日全量，再依次留 22–25 日。α 为乘在 S−E 上的系数，B 侧还乘 1−λ。"
          "偏置或调整均值用原单位。h 按低、高，c 按 C0–3，C3 按其余、C3，V1 按其余、C3 低 X、高 X。"
          "V2 和 V3 依次是负、正、零，零时 V2 不调整，V3 退回 R0 全局。J1/J2 按半，J3–5 按类。"
          "J1、J3 分别允许每半或每类一支，J2、J4 放开两支，J5 每类三支。固定借用与迁移直接取来源行。")
    table("目标 周期 方法 全量 留22 留23 留24 留25")
    for t, f in product(("E", "B"), FREQ):
        fp = FIT[f]
        for k in sorted(fp["full"]["methods"][t]):
            if "@" in k or k.endswith(("lock", "fromE")) or k == "base":
                continue
            row(t, f, k, *(compact(fp[h]["methods"][t][k]["a"], 13 if h == "full" else 7) for h in FOLDS))
    close()
    details("联合 β 和实际终权")
    prose("下表含完整解的内部 w、β、E 和 H 终权、各 F 终权。类内三个 F 依上文排列。"
          "β=αw，α=Σβ。E 侧 d=1，B 侧 d=1−λ。各方案均可由 E 权 d(1−α)、各 F 权 dβ 和 H 权 1−d 还原。"
          "α 为零的联合解内部不可识别，三列以零占位。偏差校准无专家。完整精度及每个边界证书保存在冻结清单。")
    table("目标 周期 方案 类 w β E权 F终权 H权")
    for t, f, k in product(("E", "B"), FREQ, JOINT):
        p = FIT[f]["full"]
        m = p["methods"][t][k]
        d = 1 if t == "E" else 1-PARAMETERS[f][2]
        for c, b in enumerate(np.array(m["beta"])):
            row(t, f, k, c, compact(p["weights"][m["i"]][c], 11), compact(b, 12),
                d*(1-b.sum()), compact(d*b, 11), float(1-d))
    table("目标 周期 方法 留22的β 留23的β 留24的β 留25的β")
    for t, f, k in product(("E", "B"), FREQ, JOINT):
        row(t, f, k, *(weight_string(FIT[f][h]["methods"][t][k]["beta"], 7) for h in FOLDS[1:]))
    close()


def paired():
    prose("## 4　配对稳定性与损害")
    prose("先看每个目标相对自身起点，再看换权相对 R0、R1、时表和同支持对照的差。"
          "五次抽样共享同一日的真值，四个频率也共享自然日。以下改善数只描述方向，删日、删频均保持系数不变。")
    details("每个代表的逐频日向量、抽样向量、最差块及四频同步合并")
    prose("各行均为测试默认收益。日从 26 至 30，抽样从 42 至 46。四频行先对应日和抽样平均四频，再计 25 块。"
          "最差列为日 / 抽样及带符号收益。")
    table("目标 方案 频率 五日收益 五抽样收益 改善块/25 最差日/抽样 最差收益")
    for t in TARGETS:
        for k in representatives(t):
            for f in F:
                v = gains(t, k, T, f).mean(0)
                i, j = np.unravel_index(v.argmin(), v.shape)
                row(t, k, f, vec(v.mean(0)), vec(v.mean(1)), (v > 0).sum(), f"{j+26}/{i+42}", v.min())
    close()
    details("全部块、删日期与删频率，含对等权、动态、时表和同支持的净增量")
    prose("比较列 0 为默认起点，其余为指定方案。正数列依次统计 20 个频率日、20 个频率抽样、100 块、"
          "25 个合并块和 5 个合并日的改善数。删日和删频范围跨零即方向不稳。")
    table("目标 当前 比较 O/V/T 正数 最差频/日/抽样 最差收益 删日范围 删频范围 26–27/28–30")
    for t in TARGETS:
        for k in representatives(t):
            refs = [None, "R0", "R1", "R4"]
            refs += dict(J2=["L3h", "J1"], J5=["A4c", "J4", "J3", "J5fromE"] if t == "B" else ["A4c", "J4", "J3"],
                         J4=["J3"], V1=["C3"], A3=["A1"], A4=["A3"], L3=["L1", "L2"]).get(k, [])
            if t == "B" and k in JOINT[:-1]:
                refs.append(k+"fromE")
            for ref in refs:
                if k == ref:
                    continue
                a = gains(t, k, T, ALL, ref)
                byday, byfreq = a.mean((0, 1)), a.mean((1, 2))
                j, s, d = np.unravel_index(a.argmin(), a.shape)
                def span(v):
                    drop = (v.sum()-v)/(len(v)-1)
                    return vec([drop.min(), drop.max()])

                row(t, k, ref or 0, vec(gain(t, k, x, ALL, ref) for x in SIDES),
                    ints((v > 0).sum() for v in (a.mean(1), a.mean(2), a, a.mean(0), byday)),
                    f"{FREQ[j]}/{26+d}/{42+s}", a.min(), span(byday), span(byfreq),
                    vec([byday[:2].mean(), byday[2:].mean()]))
    close()
    details("按点正负闭合、按路集中度和删路敏感性")
    prose("测试 38,946,200 点。正、损均为绝对值和。按同一字符串道路 ID 先跨日、抽样和频率抵消，"
          "取正净额和负净额各前十。份额各除以同侧净额总和，删路均在剩余道路重新计算分母。")
    table("目标 方案 正和 损和 净和 改善/平/损 每点净额 改善路数 正/负前十份额 删正十/删负十/同时删/删C3")
    for t in TARGETS:
        for k in representatives(t):
            s = data(t, k).sum((0, 1, 2))
            road = data(t, k, T, ALL, "road")[..., 0].sum((0, 1, 2))
            plus, minus = [np.argsort(-u, kind="stable")[:10] for u in (road, -road)]
            need(abs(road.sum()-s[4]+s[5]) < 1e-4, "road concentration")
            def drop(idx):
                return np.delete(road, idx).mean()/(277*100)

            row(t, k, *[fl(a, 5) for a in (s[4], s[5], s[4]-s[5])], ints(s[6:9]),
                (s[4]-s[5])/(100*N), (road > 0).sum(),
                pc(road[plus].sum(), road[road > 0].sum())+" / "+pc(-road[minus].sum(), -road[road < 0].sum()),
                vec(drop(i) for i in (plus, minus, np.r_[plus, minus], np.flatnonzero(CLS == 3))))
    close()
    details("典型成功和失败点")
    prose("每个代表在所有测试块取默认收益最大、最小的各一点，平手按频率、种子、日期、slot 和道路顺序。"
          "这些是极端值，不能代表平均效果。F 和内部 w 按该类允许的三个全局编号排列。q 为相对起点的实际调整，"
          "纯专家以 E 为起点。偏置对照无内部权重。")
    table("目标 方案 频/日/抽样/slot 道路 类 X/Y E/B F w α或偏置 q 收益")
    record = {}
    for f, seed, pt in A[T]["cases"]:
        record.setdefault(int(pt[0]), []).append((f, seed, pt))
    for t in TARGETS:
        for k in representatives(t):
            ls = record[KEYS[t, k]]
            for func in (max, min):
                f, seed, v = func(ls, key=lambda r: r[2][3])
                i, day, pos, net, a, q, *rest = v
                w, ff = rest[:3], rest[3:6]
                y, x, _, e, _, _, b, c, slot, _ = rest[6:]
                row(t, k, f"{f}/{26+int(day)}/{seed}/{int(slot)}", ROADS[int(pos)%1406], int(c),
                    ints([x, y]), vec([e, b]), compact(ff, 10), compact(w, 9) if sum(w) else "—", a, q, net)
    close()


def branches():
    prose("## 5　分支、删减和路由")
    details("每频每类同一允许域的独立专家表现")
    prose("候选预测减真值为偏差。胜率含并列，独胜率扣除并列。明显胜出要求次优绝对误差减最优误差大于 1。"
          "领先幅度只在独胜点取均值。两两统计按本地 12、13、23 列出。")
    for side, split in [(V, VALID), (T, "test")]:
        groups = {(f, c): ar.read(PATH/f"candidates/{f}_{split}.json")[c] for f, c in product(FREQ, range(4))}
        table("划分 频率 C F n MAE 偏差 含并列胜率 独胜率 明显胜率 独胜领先")
        for (f, c), info in groups.items():
            for b in info["branches"]:
                row(side, f, c, b["global_id"], info["n"], b["mae"], b["bias"],
                    *(pc(b[k], info["n"]) for k in ("wins", "sole", "clear")),
                    b["lead"]/b["sole"] if b["sole"] else "—")
        table("划分 频率 C 并列点 平均绝对预测差 残差相关 异号率 跨度p10/50/90/99")
        for (f, c), info in groups.items():
            row(side, f, c, info["tie"], *(vec(b[k] for b in info["pairs"]) for k in
                ("distance", "correlation", "opposite")), vec(info["span"]))
    close()
    details("移除全局一支后相对原方案的收益，负数表示删支代价")
    prose("R0 剩余等权，R1 剩余权重归一，零质量退回剩余等权。原已禁用的点保持原内部输出。"
          "锁 α 时这些点不变，重新估计一个全局 α 后它们也会变化。允许分母仅计原可用道路。"
          "类列为锁 α 的各允许类组内变化，禁止类留空。")
    table("目标 参照 频率 删除 可用路数 允许点数 锁α全网 锁α允许域 重估全网 重估允许域 允许类内C0–3")
    for t, p, f, j in product(TARGETS, range(2), F, range(4)):
        base, key = f"R{p}", f"del{p}{j}"
        a, cnt = average_group(t, base, T, f)
        idx = np.arange(4) != j
        def four(x):
            return np.r_[x[:3], x[3:].sum()]

        n = four(cnt)
        columns = []
        for suffix in ([""] if t == "S" else ["", "lock"]):
            b = four(average_group(t, key+suffix, T, f)[0]-a)
            columns.append((b.sum()/n.sum(), b[idx].sum()/n[idx].sum()))
        row(t, base, f, j, (CLS != j).sum(), int(n[idx].sum()), *columns[-1], *columns[0],
            vec(np.where(idx, b/n, np.nan)))
    close()
    details("各支实际使用、权重集中和边界")
    prose("未监督类被排除，允许道路数按 F0–3 依次为 985、1,124、1,125、984。"
          "各向量按 F0–3。使用要求最终系数正，内部小于 10⁻⁶ 含零。零 α 联合内权不可识别。"
          "正支数给出实际正质量的点数分布，与部署前需调用的支数有区别。")
    table("目标 方案 正支数0–3 使用点 内权和 终权和 近零占允许点")
    for t in TARGETS:
        for k in pool(t):
            if k.startswith(("mean", "bias")):
                continue
            u = data(t, k, T, ALL, "use").sum((0, 1, 2))
            row(t, k, ints(data(t, k).sum((0, 1, 2))[22:26]), ints(u[:, 0]),
                vec(u[:, 1], 2), vec(u[:, 2], 2),
                " / ".join(pc(u[j, 3], (CLS != j).sum()*27700) for j in range(4)))
    close()
    details("三个两两划分的贡献和逐级边际")
    table("目标 划分 两侧路数 方法 O/V/T总收益 T两侧全网贡献 T两侧组内")
    for t, (prefix, sides), j in product(TARGETS, zip(("L", "X", "Z"), SPLITS), range(1, 4)):
        k = prefix+str(j)
        v, n = average_group(t, k)
        groups = [np.isin([0, 1, 2, 3, 3], side) for side in sides]
        row(t, "｜".join("".join(map(str, side)) for side in sides),
            ints(n[g].sum()/27700 for g in groups), k, vec(gain(t, k, s) for s in SIDES),
            vec(v[g].sum()/n.sum() for g in groups), vec(v[g].sum()/n[g].sum() for g in groups))
    table("目标 从 到 O/V/T增量")
    for t in TARGETS:
        for before, after in [("A1", "A2"), ("A2", "A3"), ("A3", "A4"), ("L1", "L2"), ("L2", "L3"),
                              ("G2", "G3"), ("G3", "R0"), ("R0", "R1"), ("R4", "R1"),
                              ("L3h", "J2"), ("A4c", "J5"), ("J1", "J2"), ("J2", "J5"),
                              ("J3", "J4"), ("J4", "J5")]:
            if (t, before) in KEYS:
                row(t, before, after, vec(gain(t, after, s, ALL, before) for s in SIDES))
    close()
    details("固定单支偏好与联合解的留日变化")
    prose("每个频率、留出日和类各算一次，共 64 次。相对该频四日全量解，比较正权集合、最大权重的全局编号，"
          "以及内权或联合 β 向量的最大 L1 变化。联合 α=0 记为没有首选支，平手取小编号。")
    table("目标 方案 换集合 换首支 最大向量变化")
    for t, methods in [("S", ["A1", "A2", "A3", "A4", "L1", "L3", "G2", "G3"]), ("E", JOINT), ("B", JOINT)]:
        for k in methods:
            def selection(f, h):
                p = FIT[f][h]
                return np.array(p["weights"][k] if t == "S" else p["methods"][t][k]["beta"])
            a, b = [np.vstack([selection(f, h if hold else "full") for f, h in product(FREQ, FOLDS[1:])])
                    for hold in (False, True)]
            def lead(v):
                return np.where(v.sum(1) > 0, v.argmax(1), -1)
            row(t, k, np.any((a > 0) != (b > 0), axis=1).sum(), (lead(a) != lead(b)).sum(),
                abs(a-b).sum(1).max())
    close()
    details("动态响应反事实，同一 α₂ 下 R1 相对各对照的优势")
    prose("固定当前种子的候选、X、E、B 和标签。换入相同频率、日、slot、道路的另一抽样权重，"
          "分别求四次绝对误差后取均值。正值是原种子权重更准。高分歧按本频训练折三支极差的 75% 分位切分。")
    table("目标 划分 范围 n 原权MAE 换种子 时表 A4 等权 D1 D2")
    for i, s in product(range(3), SIDES):
        for j, label in enumerate(["全部", "C3", "C3低X", "高分歧", "C3低X高分歧"]):
            v = A[s]["response"][..., i, j, :].sum((0, 1, 2))
            row(TARGETS[i], s, label, int(v[0]), v[1]/v[0], *((v[2:]-v[1])/v[0]))
    close()


def bounds():
    prose("## 6　选支错失和可达区间")
    prose("本节使用真实标签逐点选取，全部不可部署。只取当前方案实际正权支。S 在 F 上选顶点或取区间。"
          "融合的自由界在起点 O 和 O+d(F−E) 上选，固定界仅有 O+dα(F−E)，不额外加 O。"
          "区间误差为真值到区间的距离。下缺口表示真值低于全部端点，上缺口表示真值高于全部端点，均除以全部组内点。"
          "当前减顶点可为负，顶点减区间量化再插值的理论空间。宽度减少和下界抬高分别反映删支的几何及误差代价。")
    details("自由与固定幅度的假设上限，主比较和 C3 低 X")
    table("目标 方案 域 口径 当前 顶点 区间 当前距界 低于/内部/高于 下缺口 上缺口 区间宽 对R0少的宽度")
    for t in TARGETS:
        for k in dict.fromkeys(["R0", "R1", "L1", "L3", "G2", "A4", winner(t), *(JOINT if t != "S" else [])]):
            for g, fixed in product(("全部", "C3低X"), range(1 if t == "S" else 2)):
                def aggregate(i):
                    v = data(t, i, T, ALL, "oracle").sum((0, 1, 2))[fixed]
                    return v.sum(0) if g == "全部" else v[3]
                v = aggregate(k)
                need(v[0] > 0, k)
                a = v/v[0]
                row(t, k, g, "固定" if fixed else "自由", a[8], a[1], a[2], a[9],
                    vec([a[3], 1-a[3]-a[4], a[4]], 6), a[5], a[6], a[7], aggregate("R0")[7]/v[0]-a[7])
    close()
    details("C3 低 X 的收益缩水，按可达区间和选权差额分解")
    prose("全部以 C3 低 X 内部点数为分母。上限收益是起点误差减真实标签到区间的距离，"
          "选权差额为当前误差减区间距离。实际收益等于上限收益减选权差额。"
          "固定 α 只让内部权重变，自由界还让 α 逐点变。两种界都不能当成推理策略。")
    table("目标 方案 界 验/测起点MAE 验/测区间MAE 验/测可达收益 验/测选权差额 可达变化 差额变化 实际变化")
    for t, k in product(TARGETS, ("R0", "R1", "R4", "A4", "L1", "L3", "G2")):
        for fixed in range(1 if t == "S" else 2):
            rows = []
            for s in (V, T):
                v = data(t, k, s, ALL, "oracle").sum((0, 1, 2))[fixed, 3]
                actual = average_group(t, k, s)[0][3]
                base = (v[8]+actual)/v[0]
                rows.append([base, v[2]/v[0], base-v[2]/v[0], v[9]/v[0], actual/v[0]])
            change = np.subtract(rows[1], rows[0])
            need(abs(change[2]-change[3]-change[4]) < 1e-9, "hull closure")
            row(t, k, "固定" if fixed else "自由", *(vec(x) for x in np.asarray(rows).T[:4]), *change[2:])
    close()


def decompose(t, k, f=ALL, key="main"):
    (v, n), (u, l) = [average_group(t, k, side, f, key) for side in (V, T)]
    p, q = n/n.sum(), l/l.sum()
    a, b = ratio(v, n), ratio(u, l)
    both = (n > 0) & (l > 0)
    change = u/l.sum()-v/n.sum()
    mix = (q-p)*(a+b)/2
    within = (b-a)*(p+q)/2
    need(np.max(abs((mix+within-change)[both]), initial=0.) < 1e-11, "decomposition")
    return n, l, p, q, a, b, mix, within, change, both


def migration():
    prose("## 7　最高流量且当前流入低于 5")
    prose("主分区按 C0、C1、C2、C3 低 X、C3 高 X 排列。低 X 指 X<5。"
          "X 是可见的五分钟流入，速度观测计数另列。二者都不能代替局部真实渗透率。"
          "对相同四日冻结策略写 p 为点数占比，m 为组内平均收益，p×m 为全网贡献。"
          "构成项为 (p测−p验)(m测+m验)/2，组内项为 (m测−m验)(p测+p验)/2。"
          "两项之和是测减验，O 与 V 的差另列，不计入迁移。")
    reps = list(dict.fromkeys(["R0", "R1", "R0@1", "R1@0", "R4", "R4@1", "A4", "L1", "L3", "G2",
                               "J2", "J3", "J5", winner("B"), "C3", "V1", "V2", "V3"]))
    table("B侧方法 折外收益 全验收益 测试收益 测减验 C3低X贡献变化 占变化 构成合计 组内合计")
    for k in reps:
        *_, mix, within, delta, both = decompose("B", k)
        row(k, *(gain("B", k, s) for s in SIDES), delta.sum(), delta[3],
            pc(-delta[3], -delta.sum()), mix.sum(), within.sum())
    details("五格全量分解和折外对照，逐频及合并")
    prose("每个分区在 O 与 V 的支持一致。占比以该频或四频该划分所有点为分母。O、V、T 分别给出组内均值和全网贡献。")
    table("方法 频率 格 验/测点数 验/测占比 O/V/T组内 O/V/T贡献 构成 组内变化 合计")
    for k, f in product(reps, F):
        n, l, p, q, a, b, mix, within, delta, both = decompose("B", k, f)
        o = average_group("B", k, O, f)[0]/n
        for j, label in enumerate(["C0", "C1", "C2", "C3低", "C3高"]):
            row(k, f, label, ints([n[j], l[j]]), vec([p[j], q[j]], 6),
                vec([o[j], a[j], b[j]]), vec([o[j]*p[j], a[j]*p[j], b[j]*q[j]]),
                mix[j], within[j], delta[j])
    close()
    details("C3 低 X 内部再分 30 格，按共同支持标准化")
    prose("X 分 0、1–2、3–4，时段按 slot 72、120、192、240 分界，再交叉官方工作/休息日。"
          "仅在这个子集内归一，标准权重为两期占比均值在共同支持上的归一化。"
          "最后两列分别以各期的 C3 低 X 点数为分母。单侧为空的均值不填零。")
    table("方法 频率 共格/双空 原验/测 同权验/测 共同构成 共同组内 验独有占比/贡献 测独有占比/贡献")
    for k, f in product(reps, F):
        n, l, p, q, a, b, mix, within, delta, both = decompose("B", k, f, "low")
        w = (p+q)[both]
        w /= w.sum()
        row(k, f, ints([both.sum(), ((n+l) == 0).sum()]),
            vec([np.nansum(p*a), np.nansum(q*b)]), vec([w@a[both], w@b[both]]),
            mix[both].sum(), within[both].sum(),
            vec([p[l == 0].sum(), -delta[l == 0].sum()]), vec([q[n == 0].sum(), delta[n == 0].sum()]))
    close()
    details("逐频逐日核对与负块")
    prose("每日合并五种抽样。最后一列是当天最差抽样及收益，另逐项列出指定日期的每个抽样。")
    table("方法 频率 划分 日 低X点数 低X占比 低X组内 低X贡献 当日全网 最差抽样/收益")
    for k, f, side in product(["R0", "R1", "R0@1", "R4@1", "R4", "V2", "J5"], FREQ, SIDES):
        v, n = group("B", k, side, f)
        g = gains("B", k, side, f)[0]
        for j in range(g.shape[1]):
            u, l = v[0, :, j, 3].sum(), n[0, :, j, 3].sum()
            r = g[:, j]
            row(k, f, side, j+(26 if side == T else 22), int(l), pc(l, 5*N), u/l, u/(5*N),
                r.mean(), f"{r.argmin()+42} / {r.min():.9f}")
    table("方法 频率 日 全网收益42至46 C3低X贡献42至46")
    for k, (f, day) in product(["R0", "R1", "R4", "V2", "J5"], [("1h", 28), ("1h", 29), ("2h", 30)]):
        row(k, f, day, vec(gains("B", k, T, f)[0, :, day-26]),
            vec(group("B", k, T, f)[0][0, :, day-26, 3]/N))
    close()
    details("C3 与低半，动态相对等权或时表")
    prose("正值表示动态优。各自 α、同 α₂、同 α₁ 均以等权为参照，末列以同 α₂ 的时表为参照。S 无外层。")
    table("目标 划分 频率 域 各自 同α₂ 同α₁ 对时表")
    for t, s, f, g in product(TARGETS, (V, T), F, ["低半", "C3", "C3低"]):
        ix = {"低半": [0, 1], "C3": [3, 4], "C3低": [3]}[g]
        def m(k):
            v, n = average_group(t, k, s, f)
            return v[ix].sum()/n[ix].sum()
        r1 = m("R1")
        middle = [r1-m("R0@1"), m("R1@0")-m("R0")] if t != "S" else ["—", "—"]
        row(t, s, f, g, r1-m("R0"), *middle, r1-m("R4" if t == "S" else "R4@1"))
    close()
    details("三支同侧、预测跨度与方向错误")
    prose("共同低估和高估均严格排除等值。同 E、同 B 要求三支与相应基线全部同侧。")
    table("期 频率 域 n 三支低 三支高 同E 同B 均跨度 E低 B低 E/B/三支全低 X/Y均值")
    for side, f in product((V, T), F):
        z = byf(A[side]["mechanisms"], f).sum((0, 1, 2))
        for j in (3, 4):
            n = z[j, 0]
            a = z[j]/n
            row(side, f, "低X" if j == 3 else "高X", int(n), *(pc(a[h]) for h in (1, 2, 3, 14)),
                a[4], *(pc(a[h]) for h in (5, 6, 13)), vec([a[10], a[9]], 4))
    prose("下表仅 C3 低 X。方向错包括起点精确却移动。过头指方向正确但跨过真值后误差更大。"
          "损害占比以组内全部负损益的绝对额为分母。")
    table("期 方案 n 改善和 损害和 方向错点/损害占比 过头点/损害占比 跨后不差点")
    for side, k in product((V, T), reps):
        if "@" in k:
            continue
        v = data("B", k, side, ALL, "direction").sum((0, 1, 2))[3].reshape(3, 3, 3, 4)
        wrong = v[0, 2, 0]+v[2, 0, 0]+v[1, 0, 0]+v[1, 2, 0]
        over = v[:, :, 2].sum((0, 1))
        total = v.sum((0, 1, 2))
        need(abs(total[2]-wrong[2]-over[2]) < 1e-5, "direction closure")
        row(side, k, int(total[0]), total[1], total[2],
            f"{int(wrong[0])} / {pc(wrong[2], total[2])}", f"{int(over[0])} / {pc(over[2], total[2])}",
            int(v[:, :, 1, 0].sum()))
    table("期 方案 B起点 调整 未跨/跨不差/跨损点 正和 损和 全网贡献")
    for side, k in product((V, T), ["R0", "R1", "V2", "J5"]):
        v = data("B", k, side, ALL, "direction").sum((0, 1, 2))[3].reshape(3, 3, 3, 4)
        for i, j in product(range(3), repeat=2):
            a = v[i, j]
            row(side, k, ["低", "准", "高"][i], ["上", "平", "下"][j], ints(a[:, 0]),
                a[:, 1].sum(), a[:, 2].sum(), a[:, 3].sum()/(N*(80 if side == V else 100)))
    close()


def visible():
    details("从组内 MAE 到全网贡献，含两半、四类和主分区")
    prose("H0、H1 为低、高半，C0–3 为整类，末两行单拆 C3。各组独立成行，不能跨层相加。"
          "每行给出起点、等权、动态、时表和同一目标的折外第一名，依次用组内分母和全网分母。")
    table("目标 期 组 点数 占比 起点MAE R0/R1/R4/首选组内MAE 对应全网贡献")
    for t, s in product(TARGETS, SIDES):
        ks = ["R0", "R1", "R4", winner(t)]
        vals, counts = average_group(t, "R0", s)
        errs = np.stack([data(t, k, s, ALL, "oracle").sum((0, 1, 2))[0, :, 8] for k in ks])
        for name, idx in zip(("H0", "H1", "C0", "C1", "C2", "C3", "C3低", "C3高"),
                             ([0, 1], [2, 3, 4], [0], [1], [2], [3, 4], [3], [4])):
            n = counts[idx].sum()
            total = (errs[0]+vals)[idx].sum()
            group_err = errs[:, idx].sum(1)
            row(t, s, name, int(n), pc(n, counts.sum()), total/n, vec(group_err/n),
                vec((total-group_err)/counts.sum()))
    close()
    details("可见分组的支持和条件增量")
    prose("对照为相同目标的全局 R0。分组顺序见系数表，V3 零值退回全局。最差日按全网净收益选取。"
          "V1 与 C3 的差单独衡量阈值的额外作用。")
    table("目标 方案 期 分组点数 分组占比 分组对R0增量 相对R0全网 最差日及全网增量")
    for t, k, s in product(("E", "B"), ("C3", "V1", "V2", "V3"), SIDES):
        if (t, k) not in KEYS:
            continue
        key = k if k != "C3" else "main"
        a, n = group(t, k, s, ALL, key)
        diff = a-group(t, "R0", s, ALL, key)[0]
        n = n.sum((0, 1, 2))
        val = diff.sum((0, 1, 2))
        if k == "C3":
            val, n = [np.array([x[:3].sum(), x[3:].sum()]) for x in (val, n)]
        days = diff.sum((0, 1, 3))/(20*N)
        row(t, k, s, ints(n), vec(n/n.sum(), 6), vec(ratio(val, n)), val.sum()/n.sum(),
            f"{days.argmin()+(26 if s == T else 22)} / {days.min():.9f}")
    close()
    details("类与可见流入交叉、次级分区和真实值诊断")
    prose("下列每格按组内点数作分母。cx 为类 × X，X 或速度计数依次分 0、1–2、3–4、5–9、≥10。"
          "period 为五时段，rest 为工作、休息，truth 为 Y=0、1–29、≥30。仅事后看真实值。"
          "gap、span、peak 依次是绝对分歧、三支极差、最大 S2 权重的验证四分位组，同阈值归上组。"
          "各列先列 B 上的 R0 收益，其余为相对 R0 的额外改善。")
    table("期 分区 格 n 占比 R0 R1 M V1 V2 V3 J5")
    for s, key in product((V, T), ("cx", "speed", "period", "rest", "truth", "gap", "span", "peak")):
        v, n = average_group("B", "R0", s, ALL, key)
        other = [ratio(average_group("B", k, s, ALL, key)[0]-v, n)
                 for k in ("R1", "M", "V1", "V2", "V3", "J5")]
        for j in range(len(n)):
            label = f"C{j//5}档{j%5+1}" if key == "cx" else j+1
            row(s, key, label, int(n[j]), pc(n[j], n.sum()), ratio(v, n)[j], *(a[j] for a in other))
    prose("在同一类、相同 X 档内比较高低四分位，按两端均有支持的格子在本期的总点数加权，"
          "同一套格权用于两端。增量均相对 R0，第一行 R0 自身相对 B。有效格数最多 20。")
    table("划分 分组 方案 有效格 覆盖 标准化低四分位 高四分位 高减低")
    for s, key in product(SIDES, ("cxgap", "cxspan", "cxpeak")):
        v, n = average_group("B", "R0", s, ALL, key)
        n = n.reshape(20, 4)
        active = (n[:, 0] > 0) & (n[:, 3] > 0)
        w = n[active].sum(1)
        for k in ("R0", "M", "R1", "V1", "V2", "V3"):
            x = v if k == "R0" else average_group("B", k, s, ALL, key)[0]-v
            low, high = w@ratio(x.reshape(20, 4), n)[active][:, [0, 3]]/w.sum()
            row(s, key[2:], k, int(active.sum()), pc(w.sum(), n.sum()), low, high, high-low)
    close()


def effects():
    prose("## 8　同一调整在卡尔曼前后的作用与四状态")
    prose("固定从 B 侧求出的 q=(1−λ)Σβ(F−E)，比较 E+q 对 E、B+q 对 B。"
          "交叉第一步看 E→B，第二步看 B→联合。封顶补回=min(第一步损害, 第二步改善)，"
          "封顶侵蚀=min(第一步改善, 第二步损害)，各取非负部分。跨过 E 另计。")
    names = list(dict.fromkeys(["R0", "R1", "R4", winner("B"), "L1", "L3", "G2", "J1", "J2", "J3", "J5"]))
    table("方案 同q加E 同q加B 交互 补回贡献 侵蚀贡献 联合优于E点 联合劣于E点")
    for k in names:
        v = data("B", k, T, ALL, "cross").sum((0, 1, 2, 3))
        need(v[0] == N*100, k)
        row(k, *(v[i]/v[0] for i in (3, 2, 8, 5, 4)), int(v[6]), int(v[7]))
    details("逐格点数、贡献与相对 E 的最终结果")
    table("方案 E到B B到联合 n 卡尔曼贡献 增量贡献 总贡献 补回 侵蚀 最终胜/负E")
    for k in names:
        cross = data("B", k, T, ALL, "cross").sum((0, 1, 2))
        for j, v in enumerate(cross):
            a = v/(N*100)
            row(k, "好平损"[j//3], "好平损"[j%3], int(v[0]), a[1], a[2], a[1]+a[2], a[5], a[4],
                ints([v[6], v[7]]))
    close()
    details("各部署方案的流入辅助统计")
    prose("均为测试统计。低于 X 的平均缺口取 max(X−预测,0) 的全网均值。偏差为预测减真值。"
          "RMSE 以各频各抽样全期计算后等权。尾分位同样先合日期，再平均 20 个分位。")
    table("目标 方案 负值率 低于X 平均缺口 偏差 RMSE p90 p99")
    for t in TARGETS:
        for k in pool(t)+([] if t == "S" else ["base"]):
            v = data(t, k)
            s = v.mean((0, 1, 2))/N
            tails = A[T]["tails"][:, :, KEYS[t, k], :].mean((0, 1))
            row(t, k, s[11], s[12], s[13], s[9], np.sqrt(v[..., 10].mean(2)/N).mean(), *tails)
    close()
    details("完整状态的测试复核")
    prose("final 四列按流入、流出、期初、期末排列。J 为四通道平均 MAE 加半倍 raw 四通道平均 MAE。"
          "守恒差为 end−start−inflow+outflow。越界按绝对值超过 10⁻³。"
          "B 侧与偏置、同类均值校准只有流入证据，均不据此声称四状态守恒。")
    table("目标 方案 final四通道MAE J 守恒均值 平均绝对残差 最大绝对残差 越界率")
    for t in ("S", "E"):
        for k in pool(t)+(["base"] if t == "E" else []):
            if k.startswith(("bias", "mean")):
                continue
            a = data(t, k)
            z = a.mean((0, 1, 2))/N
            row(t, k, vec(z[31:35]), z[31:35].mean()+z[35:39].mean()*.5, f"{z[39]:.5g}",
                f"{z[42]:.5g}", f"{a[..., 40].max():.5g}", z[41])
    close()


def evidence():
    prose("## 9　数据、数值验收和复算")
    prose("参考提交 d68fb83a83ecfdfc03f2a5c1e09011e8321aa0d0 与起始 HEAD 一致。"
          "CPU2，exp/mstt-functional-routing。专家原审计 "+ID["expert"]["code"]+"，深度复核 "+ID["expert"]["review"]+
          "，批次 `"+BATCH+"`。观测来自 exp/mstt-observation-model 的 "+ID["observation"]["commit"]+
          "，批次 `"+ID["observation"]["batch"]+"`。按只读 restore 的分支、提交、批次和路径找到 T、A、X、Y、slot、edge_id。"
          "训练日 4 月 1–21 日去掉 9 日，训练抽样、计划、模型各 42。5%–15%，五分钟窗口、12 步末步重建，"
          "AllSpC2All，主最佳。验证 22–25，测试 26–30，五抽样 42–46。")
    prose("第一代 `20261222T165018Z_d86bfa468d` 在身份核验时因 SQLite 位置元组与 JSON 数组类型不同而中止，"
          "未打开逐点数据。实现 d86bfa468d19093ea5b24b87a459046df77a91b7。修正为比较统一序列化字节，"
          "保留摘要核验，重新审查后在 "+QC["code"]+" 运行。未改方案、阈值、原始材料或旧入口。")
    details("16 个主最佳与身份路径")
    prose("均位于 CPU2 输出根下的 `xuancheng26/training_results_3s/datasets/variable_<频率>_p5_p15/"
          "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<实验>/seed_42/<run>/`。"
          "通过 sampling_run_results_dir 与 parse_canonical_run 按记录解析历史层级，读取完成元数据、配置及检查点摘要，未重新发布。"
          "同频校验计划、图、输入缩放、目标归一、日历和分割身份。")
    table("频率 角色 实验 run 轮次从1 检查点SHA-256")
    for f, role in product(FREQ, ("E", "A", "S1", "S2")):
        r = ID["runs"][f][role]
        row(f, role, r["experiment"], r["run"], r["epoch_zero_based"]+1, r["checkpoint"])
    prose("专家原件 `"+ID["expert"]["path"]+"`，archive_meta 的 receipt.json 摘要 `"+ID["expert"]["receipt"]+
          "`，shards.json 摘要 `"+ID["expert"]["shards"]+"`。观测记录库 `"+ID["observation"]["database"]+
          "`，摘要 `"+ID["observation"]["database_sha256"]+"`。旧联合清单 `"+ID["prior"]["path"]+
          "/freeze.json`，摘要 `"+ID["prior_freeze"]["sha256"]+"`。复核后再验旧联合回执 `"+ID["prior"]["receipt"]+"`。")
    close()
    table("划分 块 点 专家片 专家组摘要 观测组摘要")
    for s in (VALID, "test"):
        q = QC[s]
        row(s, q["blocks"], q["points"], q["shards"], q["expert"], q["observations"])
    proofs = [ar.read(p) for p in sorted((PATH/"extract").glob("*.json"))]
    qcs = [ar.read(p) for p in sorted((PATH/"score").glob("*.json"))]
    diff = [r for q in qcs for r in q["closures"]]
    del_fb = sum(sum(r.values()) for q in qcs for r in q["fallbacks"])
    need(len(proofs) == 180 and sum(p["moved"] for p in proofs) == 0
         and all(d["max"] == 0 for p in proofs for d in p["diffs"].values()), "order")
    prose("合计 36 个频率日、180 块、70,103,160 点。所有分片逐件核对长度、摘要、schema、分片轴、offset 和首尾样本。"
          "同划分 sample 连续，每日 slot 11–287，道路字符串 1,406 个且无重复，重排 0。"
          "X、Y 和 T 对 E 的最大差、均差及非零点均为 0，同日跨抽样跨频率 Y 摘要一致。"
          "无缺块、非有限值或禁用支质量。S2 原权重删支后零质量回退 "+str(del_fb)+" 次，时表回退 "+
          str(sum(p["fallback_slots"] for p in proofs))+" 个抽样窗口。")
    details("逐项原存储重建核验和数值误差")
    prose("rebuild 为全部分量重建，range 为超出三支闭区间的幅度，mass 为 S2 原权重和误差，"
          "mass_模型 为原投影守恒残差。差值按绝对值汇总。")
    table("项目 数量 容差 最大差 均差 超界")
    for k in sorted(QC["test"]["qc"]):
        pair = [QC[s]["qc"][k] for s in (VALID, "test")]
        n = sum(v["n"] for v in pair)
        row(k, n, str(pair[0]["limit"]), "%.8g" % max(v["maximum"] for v in pair),
            "%.8g" % (sum(v["total"] for v in pair)/n), sum(v["exceed"] for v in pair))
    anchors = {(s, f): ar.read(PATH/f"anchors/{f}_{s}.json") for f, s in product(FREQ, (VALID, "test"))}
    delta = [x for r in anchors.values() for seed in r["delta"] for x in seed.values()]
    row("逐种子旧MAE", len(delta), "2e-5", "%.9g" % max(delta), "%.9g" % np.mean(delta), sum(v > 2e-5 for v in delta))
    table("旧存储 周期 B E S1 S2 旧直接S2 旧直接α迁移B B+S1 B+S2 同α₂时表 B侧改善块1/2")
    for s, f in product((VALID, "test"), F):
        group_rows = [anchors[s, j] for j in (FREQ if f == ALL else [f])]
        row(s, f, *(np.mean([r["means"][k] for r in group_rows]) for k in
                     ("B", "E", "S1", "S2", "direct", "transfer", "B1", "B2", "schedule")),
            ints(np.sum([r["wins"] for r in group_rows], axis=0)))
    prose("旧分数使用存储预测与原冻结 α，旧直接 α 为所给九位精度。新分数统一使用同三支、归一后的 float64 权重、"
          "重新求解的未舍入 α。两个版本均保留。下表展示同点重建并重估引起的测试 MAE 差，新减旧。")
    table("频率 S1 S2 直接S2 B+S1 B+S2 同α₂时表")
    for f in F:
        row(f, *["%.7g" % (mae(t, k, T, f)-np.mean([anchors["test", j]["means"][a]
                   for j in (FREQ if f == ALL else [f])])) for t, k, a in
                   [("S", "R0", "S1"), ("S", "R1", "S2"), ("E", "R1", "direct"),
                    ("B", "R0", "B1"), ("B", "R1", "B2"), ("B", "R4@1", "schedule")]])
    old = ar.read(ar.cpu_root()/ID["prior"]["path"]/"freeze.json")
    table("频率 旧B侧α₁/α₂ 新B侧α₁/α₂")
    for f in FREQ:
        row(f, compact([old["alpha"][f][k]["alpha"] for k in ("S1", "S2")], 16),
            compact([FIT[f]["full"]["methods"]["B"][k]["a"][0] for k in ("R0", "R1")], 16))
    close()
    gaps, fallback, endpoints, nested = [], [], [], []
    def walk(x):
        if isinstance(x, dict):
            if "cuts" in x:
                gaps.append(x["gap"])
            if "fallback" in x:
                fallback.append(x["fallback"])
                endpoints.append(x["mae"]-min(x["left"], x["right"]))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(FIT)
    for f, t in product(FREQ, ("E", "B")):
        for larger, smaller in [("J5", "J4"), ("J4", "J3"), ("J2", "J1"), ("J2", "L3h"), ("J5", "A4c")]:
            nested.append(mae(t, larger, V, f)-mae(t, smaller, V, f))
        nested.append(mae("S", "A4", V, f)-mae("S", "A3", V, f))
    need(max(nested) <= 2.1e-8, "nested MAE")
    prose("一维在全部非零 d 上按 |d| 对 (Y−p₀)/d 取下加权中位数并限于 [0,1]。两端都核对，"
          "全零按父层或全局零、内层等权回退。本次一维回退记录 "+str(sum(fallback))+"，端点最大劣化 "+
          "%.4g" % max(0., max(endpoints))+"。常量偏置取不限幅下中位数。")
    prose("A4 消去最后一个权重，J 直接使用非负且和不超过 1 的坐标。按支持分解，"
          "以原点、所有顶点、边上中位解、等权和同支持分步解保底。每次在全样本重新计算绝对误差和次梯度，"
          "只对当前仿射切面求低维线性规划。将非负归一的对偶质量混合各切面，在可行顶点取最小值形成下界。"
          "上界减下界不超过 2×10⁻⁸ 时停，另用矩阵乘法复算。"+str(len(gaps))+" 个凸解最大复算间隙 "+
          "%.7g" % max(gaps)+"，四日全量嵌套对照最大劣化 "+"%.5g" % max(0., max(nested))+
          "。留出日和测试不要求嵌套单调，接近数值界的差异不解释为实质优势。")
    prose("全部评分中展开式、α=1 端点、内权质量的最大绝对差依次为 "+
          " / ".join("%.6g" % max(A[s]["sums"][..., i].max() for s in SIDES) for i in (28, 29, 30))+
          "。α=0 按原式回到起点。各分组、逐路、正负和分账最大每点闭合差 "+
          "%.6g" % max(max(r.values()) for r in diff)+"。误差均未改变筛选阈值。")
    env = ar.read(next(PATH.glob("environment_*.json")))
    read_seconds = sum(v["seconds"] for v in QC["phases"] if v["stage"] == "extract")
    gb = sum(QC[k]["bytes"] for k in ("test", VALID))/1e9
    prose("### 原件位置与重现")
    prose(f"本代 `{PATH.name}`。计划 `{PLAN['plan']}`。冻结 {PLAN['utc']}，首次测试读取屏障 "
          f"{QC['opened']['utc']}，结束 {QC['finished']}。冻结回读与结束摘要均为 `{QC['freeze']}`。")
    prose(f"同机任务 `{env['session']}`，PID {env['pid']}。Python {env['python']}，NumPy {env['numpy']}，"
          f"SciPy {env['scipy']}。可见 {len(env['affinity'])} 个逻辑 CPU，隐藏 CUDA，数值库各 1 线程。"
          f"读取最多 12 进程，拟合、评分最多 24。科学阶段 {QC['wall_seconds']:.2f} 秒，读取 {gb:.3f} GB，"
          f"两段读入及核验 {read_seconds:.2f} 秒，等效 {gb/read_seconds:.3f} GB/s。"
          f"采样进程 RSS 峰值和 {QC['peak_sampled_sum_rss']/2**30:.2f} GiB，含共享页重复计数，"
          f"独立缓存 {QC['cache_bytes']/2**30:.2f} GiB，余盘 {QC['disk_free']/2**40:.2f} TiB。训练、推理、排队均零。")
    prose(f"CPU2 输出根下 `{REC['path']}/`，原位回读 {REC['files']} 件、{REC['bytes']:,} 字节。"
          f"逐件相对路径、长度、SHA-256 见 `{REC['receipt']}`，回执摘要 `{REC['sha256']}`。")
    prose("入口和恢复见[模块说明](../../README.md)，[计算程序](../../fusion/run.py)，"
          "[拟合](../../fusion/fit.py)，[归约](../../fusion/score.py)，[表格](../../fusion/tables.py)，"
          "[实验索引](../../../EXPERIMENT_INDEX.md)。原位可读 progress.log、identity.json、plan.json、"
          "freeze.json、qc.json。extract/ 保存各块来源和比对，coeff/、pool/ 保存证书，score/ 保存分块闭合和摘要，"
          "anchors/ 是旧分复算。oof、full、test 开头的频率抽样文件存全部方案的充分统计和道路表。"
          "原件未打入 Git。可在相同工作树按模块说明设置环境后只复算数表。")
    prose("```bash\npython -B -m analysis.mstt_timee_loo_decoupled.fusion.tables "+PATH.name+"\n```")


if __name__ == "__main__":
    load(sys.argv[1])
    for section in (results, parameters, paired, branches, bounds, migration, visible, effects, evidence):
        section()
