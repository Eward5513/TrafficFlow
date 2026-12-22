"""Offline extraction from a verified CPU2 copy. Run as a module. No training, inference or Git changes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import io
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np

import data_root
from .compact_io import Checks, DAYS, FREQ, MEAN, METRICS, N, Source, encoded, need, sha
from .compact_points import extract_day
from .compact_tables import Split, panel

PLAIN = {"main", "paired", "decomposition", "direction", "verdict", "winners", "reference",
         "road_summary", "cases", "model_seed", "rule", "conflict", "gradients"}
# All keys include frequency. 'split' is the data split or the fixed-panel split as appropriate.
TABLES = {
    "main": ("split model", "三套划分的 I/J、偏差和分通道误差"),
    "paired": ("split candidate reference", "全网配对、五种抽样及删日稳定性"),
    "day_seed": ("split group level candidate reference seed date", "评估集 G 内的同点原始和"),
    "strata": ("split group level candidate reference", "G 和 H 主比较、误差份额和全网贡献"),
    "model_seed": ("split seed scheme", "按种子核对主最佳与异轮归档"),
    "winners": ("split role", "两套最佳的轮次、摘要、异轮差和静态回退窗数"),
    "reference": ("role cls", "训练 42 的固定专家、规则、三支 I 总量和类平均权重"),
    "experts": ("split group level family expert", "单支能力、并列、显胜、领先和相对 E 收益"),
    "pairs": ("split group level seed family left right", "共同允许点的预测差、两两胜负与残差相关"),
    "utilization": ("split group level role expert", "显胜点命中、并列和漏选"),
    "joint_hits": ("split group level metric expert outcome", "旧候选显胜点的 Joint 减 R 与非显胜余项"),
    "s2_hits": ("split group level metric expert outcome ref", "新候选显胜点对应的等权或静态减 S2"),
    "transition": ("split cls expert metric state", "同号专家旧到新显胜迁移及两项实际收益"),
    "routing": ("split group level seed role expert", "允许机会上的权重、尾部和集中度"),
    "rule": ("split group level role", "路由最大权重与可用最高编号专家一致率"),
    "concentration": ("split group level seed role metric ref subset", "最大权重至少 0.95 和其余点的收益"),
    "changes": ("split axis left_seed right_seed cls role metric subset", "同路切换的单位计数、比率与转移收益"),
    "changes_mean": ("split axis cls role metric subset", "支持种子或种子对等权的均值、样本标准差与支持数"),
    "interventions": ("split group level role action expert scope", "真实干预相对原路由的配对收益和稳定性"),
    "oracle": ("split group level seed role", "单支界、凸组合界、集中点与事后可用空间"),
    "decomposition": ("split group level seed date ref", "全网、C3 高观测的投影顺序、候选、权重分解"),
    "decomposition_groups": ("split group level seed date ref", "其余核心组的三项分解"),
    "events": ("split group level family stage event", "共同低估、高估或覆盖时的方案误差"),
    "event_experts": ("split group level family stage event expert", "按同一事件掩码统计的合格单支误差"),
    "migration": ("split group level axis", "两族或投影前后的事件交叉计数"),
    "direction": ("split group level seed", "新候选 final 共同低估的两项缺口与同点对照"),
    "verdict": ("split", "C3 观测至少 5 的原冻结判断与五种子复核"),
    "road": ("split road_id", "全部道路按日和种子汇总的表现与反例"),
    "road_summary": ("split ref", "改善道路比例及正负贡献集中度"),
    "cases": ("split case example", "评估逐点事后案例，按相对路径回查"),
    "trajectory": ("role epoch", "100 轮在线训练与整体验证"),
    "updates": ("role epoch", "有记录的裁剪前后梯度及实际更新的轮均值"),
    "online": ("role epoch cls expert", "真实训练批次的类专家统计"),
    "curve": ("role split snapshot cls expert", "固定 eval 窗内专家误差和可用路由份额"),
    "panel": ("role split snapshot cls", "面板逐窗去重的跨度、融合 J 和路由集中度"),
    "dominance": ("role split epoch_no cls", "两种唯一主导的连续轮数与阈值持续时长"),
    "gradients": ("epoch cls branch", "S1 固定训练窗口内 FFN 和 head 的梯度范数"),
    "conflict": ("epoch block", "共享模块 C3 对 C0 梯度余弦与负值占比"),
}


def cell(x):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        need(math.isfinite(x), "nonfinite cell")
        if x == int(x):
            return str(int(x))
        return repr(float(x))
    return str(x)


def clean(data):
    need(not re.search(rb"/(?:mnt|data[0-9]*|home|tmp|root|var|opt|usr)/|ssh://|PRIVATE KEY|github_pat_", data),
         "machine-specific data")


def packed(raw):
    return gzip.compress(raw, compresslevel=7, mtime=0)


def encode_table(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    keys = ["frequency", *TABLES[name][0].split()]
    seen = set()
    lines = []
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    def line(values):
        stream.seek(0)
        stream.truncate()
        writer.writerow(values)
        return stream.getvalue().encode()
    header = line(fields)
    for record in rows:
        key = tuple(cell(record[k]) for k in keys)
        need(key not in seen, (name, key))
        seen.add(key)
        lines.append(line([cell(record.get(k)) for k in fields]))
    need(lines, name)
    def pieces(start, stop):
        raw = header+b"".join(lines[start:stop])
        blob = raw if name in PLAIN else packed(raw)
        if name not in PLAIN and len(blob) > 980_000 and stop > start+1:
            mid = (start+stop)//2
            yield from pieces(start, mid)
            yield from pieces(mid, stop)
        else:
            yield start, stop, raw, blob
    parts = list(pieces(0, len(lines)))
    outputs = {}
    for index, (start, stop, raw, data) in enumerate(parts):
        clean(raw)
        path = name + (f"_{index+1:02}" if len(parts)>1 else "") + (".csv" if name in PLAIN else ".csv.gz")
        outputs[path] = (data, stop-start, sha(raw))
    return name, outputs, dict(key=keys, fields=fields, rows=len(lines), files=list(outputs), topic=TABLES[name][1])


def info(data, rows=None):
    return dict(bytes=len(data), sha256=sha(data), rows=rows)


def save(path, data):
    need(0 < len(data) <= 90_000_000 and not path.is_symlink(), path)
    with path.open("xb") as handle:
        handle.write(data)
    need(path.read_bytes() == data, path)


def verify(directory, metadata, schema, raw_hash, qc):
    main, summary, totals, by_seed = {}, {}, defaultdict(float), defaultdict(list)
    for name, table in schema.items():
        rows = 0
        for file in table["files"]:
            b = (directory/file).read_bytes()
            raw = gzip.decompress(b) if file.endswith(".gz") else b
            need(sha(raw) == raw_hash[file] and sha(b) == metadata[file]["sha256"], file)
            data = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
            need(data.fieldnames == table["fields"], file)
            count = 0
            for r in data:
                need(None not in r and None not in r.values(), file)
                count += 1
                fs = r["frequency"], r.get("split")
                if name == "main":
                    for k in METRICS:
                        main[*fs,r["model"],k] = float(r[k])
                if name == "model_seed":
                    for k in METRICS:
                        by_seed[*fs,r["scheme"],k].append(float(r[k]))
                if name in ("day_seed","paired"):
                    for k in METRICS:
                        key = (*fs, r["candidate"], r["reference"], k)
                        if name == "paired":
                            summary[key] = float(r[k+"_mean"])
                        elif r["group"] == "all":
                            totals[key] += float(r[k+"_gain"])/int(r["N"])/len(DAYS[fs[1]])/5
            need(count == metadata[file]["rows"], file)
            rows += count
        need(rows == table["rows"], name)
    for key, x in main.items():
        qc.check("readback_main", np.mean(by_seed[key])-x, MEAN, key)
    for key, value in totals.items():
        qc.check("readback_pair", value-summary[key], 1e-10, key)
    need(schema["road"]["rows"] == 11248 and len({k[:2] for k in totals}) == 8, "readback coverage")


def report(tables, schema, src):
    lines = [f"# 四专家解耦审计 · {src.batch}", "",
             "## 测试结果", "",
             "每格依次为 I / J，误差越小越好。收益按参照减当前计算，正值改善。"
             "四频独立列出，五种子是同一训练结果在共享真值上的观测抽样。", "",
             "|频率|TimeE|Joint|R|S1 等权|S2|R 对 Joint|S2 对 Joint|S2 对 R|S2 对 E|S2 对 schedule|",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    def fmt(x):
        return "缺" if x is None else f"{x:.6f}"
    def two(row, suffix):
        return " / ".join(fmt(row.get(k+suffix)) for k in METRICS)
    def test(name, f):
        return [r for r in tables[name] if r["frequency"]==f and r.get("split")=="test"]
    for f in FREQ:
        main = {r["model"]:r for r in test("main", f)}
        gain = {(r["candidate"],r["reference"]):r for r in test("paired", f)}
        lines.append("|"+"|".join([f]+[two(main.get(m,{}),"") for m in ("E","Joint","R","S1","S2")]+
            [two(gain.get(p,{}),"_mean") for p in (("R","Joint"),("S2","Joint"),("S2","R"),
             ("S2","E"),("S2","S2_schedule"))])+"|")
    lines.extend(["", "## 改善的分布与反例", ""])
    for f in FREQ:
        p = next(r for r in test("paired", f) if r["candidate"]=="S2" and r["reference"]=="Joint")
        rr = next(r for r in test("road_summary", f) if r["ref"]=="Joint")
        verdict, = test("verdict", f)
        oracle = [r for r in test("oracle", f) if r["role"]=="S2" and r["group"]=="all"]
        gap = np.mean([r["I_missed_mean"] for r in oracle])
        hit = [r for r in test("joint_hits", f) if r["metric"]=="I" and r["group"]=="all" and r["outcome"]=="only_R"]
        high = [r for r in test("concentration", f) if r["metric"]=="I" and r["role"]=="S2" and r["ref"]=="schedule"
                and r["group"]=="all" and r["subset"]=="high"]
        lines.append(f"- **{f}**。S2 对 Joint 的 I / J 改善种子数为 {p['I_improved']} / {p['J_improved']}，"
            f"改善日数为 {p['I_better_days']} / {p['J_better_days']}。I 改善 {rr['better']} 条路，"
            f"前十条受益路占正收益 {rr['benefit_top10']:.1%}。S2 离事后 I 最优尚差 {gap:.5f}。"
            f"高集中点相对 schedule 的全网 I 收益为 {np.mean([r['gain_net'] for r in high]):+.6f}。"
            f"旧候选 I 显胜时仅 R 选对 {int(sum(r['n'] for r in hit))} 点，"
            f"这些点真实净收益折合全网 {sum(r['gain_net'] for r in hit):+.6f}，"
            f"同时有损害 {sum(r['harm'] for r in hit):.2f}。"
            f"C3 高观测验证冻结为 {verdict['frozen']}，测试五种子复核为 {verdict['observed']}。")
    lines.extend(["","## 显胜与路由利用", "",
        "按全局专家的有效机会统计。I 显胜率与条件漏选率均先在每个抽样种子内取比，再对有支持者等权。"
        "漏选率以对应专家自身显胜点为分母。最后两列在新候选显胜点上使用同点实际 I 收益，分母为整个测试集。", "",
        "|频率|专家|旧单支 I|新单支 I|旧显胜率|新显胜率|Joint 漏选率|R 漏选率|S2 漏选率|S2 命中对等权|S2 漏选对等权|",
        "|---|---|---|---|---|---|---|---|---|---|---|"])
    for f in FREQ:
        for e in (1,0,2,3):
            def relevant(name):
                return [r for r in test(name, f) if r["group"]=="all" and r["expert"]==e]
            ex = {r["family"]:r for r in relevant("experts")}
            use = {r["role"]:r for r in relevant("utilization")}
            hits = {r["outcome"]:r for r in relevant("s2_hits") if r["ref"]=="S1" and r["metric"]=="I"}
            values = [ex[x][k] for k in ("mean_I_sum","mean_I_gt1") for x in ("Joint","S1")]
            values += [use[x]["mean_I_miss_rate"] for x in ("Joint","R","S2")]
            values += [hits[x]["gain_net"] for x in ("hit","miss")]
            lines.append("|"+f+"|F"+str(e)+"|"+"|".join(map(fmt, values))+"|")
    lines.extend(["", "## S2 相对 Joint 的变化", "",
        "全网 I 收益由前三项相加得到，剩余舍入差见分解表。末三项按新候选 final 真值位置划分相同的收益。"
        "两种分解各自加回实际差值。", "",
        "|频率|顺序|候选界|距最优差距缩小|实际收益|共同低估|共同高估|覆盖|",
        "|---|---|---|---|---|---|---|---|"])
    for f in FREQ:
        z = [r for r in test("decomposition", f) if r["group"]=="all" and r["date"]=="all" and r["ref"]=="Joint"]
        terms = [np.mean([r["I_"+k]/r["n"] for r in z]) for k in ("order","candidate","weight","gain")]
        events = {r["event"]:r for r in test("events", f) if r["group"]=="all" and r["stage"]=="final"
                  and r["family"]=="S1"}
        terms += [events[k]["Joint_net"]-events[k]["S2_net"] for k in ("under","over","covered")]
        lines.append("|"+f+"|"+"|".join(map(fmt,terms))+"|")
    lines.extend(["", "## 动态权重对静态方案的测试收益", "",
        "表内为 I / J。末列固定后一点候选，比较沿用相邻前一时隙的 S2 权重和使用当前权重。", "",
        "|频率|等权|固定单支|按类|按路|按路、小时和日型|沿用前时隙|",
        "|---|---|---|---|---|---|---|"])
    for f in FREQ:
        p = {r["reference"]:r for r in test("paired", f) if r["candidate"]=="S2"}
        z = {r["metric"]:r["previous_weight_gain_mean"] for r in test("changes_mean", f)
             if r["cls"]=="all" and r["role"]=="S2" and r["subset"]=="all" and r["axis"]=="adjacent_slot"}
        values = [two(p[x],"_mean") for x in ("S1","S2_fixed","S2_class","S2_road","S2_schedule")]
        lines.append("|"+f+"|"+"|".join(values+[two(z,"")])+"|")
    lines.extend(["", "## 复算", "",
        "所有数值来自已交付审计。训练期仅用正式日表、汇总和固定面板。验证及测试新增诊断均为事后分析，"
        "不更新冻结建议。与旧结构对比同时涉及独立头、监督和投影顺序，R 还多了一段优化预算。"
        "误差恒等式无法隔离这些因素的因果效应，事后最优需要知道真值。", "",
        "在本目录运行以下命令可看首表头及一行数据。每份压缩表独立带表头，分件按编号纵向读取。", "",
        "```bash", "gzip -cd " + schema["day_seed"]["files"][0] + " | head -2", "```", "",
        "以下代码按频率复算测试集 C3 观测 inflow 至少 5 时 S2 对 Joint 的组内 I 收益和全网贡献。", "",
        "```python", "import json, pandas as pd",
        "paths = json.load(open('manifest.json', encoding='utf8'))['schema']['day_seed']['files']",
        "x = pd.concat(pd.read_csv(p) for p in paths)",
        "x = x.query(\"split == 'test' and group == 'C3_obs_ge5' and candidate == 'S2' and reference == 'Joint'\")",
        "s = x.groupby(['frequency','seed'])[['I_gain','n','N']].sum()",
        "print(pd.DataFrame(dict(within=s.I_gain/s.n, network=s.I_gain/s.N)).groupby(level=0).mean())",
        "```", "", "## 口径", "",
        "- I 为 final inflow 绝对误差，J 为四状态 final MAE 加半倍 raw MAE。量纲为车辆数，"
        "inflow、outflow、start、end 对应流入、流出、期初和期末存量。保留零值。signed 或 bias 为预测减真值。"
        "under 数低估点，gap 加总正低估缺口。S1_selection 先算三支各自误差再平均，S1 先平均预测。",
        "- n 为行内点、允许机会或可比对数，N 为对应全网点数。roads 和 windows 按并集去重。"
        "sum 为误差和，ref_sum 为参照误差和。benefit、harm 分别加总同点正收益和损害绝对值，gain 为两者之差。"
        "net 为收益或对应分子除以 N。pooled 或无 mean 前缀的比例由总量相除，mean 对有支持抽样等权，"
        "sd 是样本标准差。daily 从首日按自然日顺序用 | 分隔，训练跳过 9 日。"
        "drops 只计删日后保留同一支持种子集的次数。阈值分母 ≤1e-10 留空。"
        "masked 为结构禁用，empty 或零支持缺估计，数值 0 是实际零。缺配对见 qc.json。",
        "- 分组用 group 与 level。cls 为 C0–C3，排除同号专家。obs 和速度观测 count 分开，"
        "箱号 0–4 依次为 0、1–2、3–4、5–9、至少 10。cls_obs 为 10 倍类别加箱号。"
        "C3_obs_ge5 是额外重叠组。period 以 06、10、16、20 时划界。rest 为官方日型。"
        "zero_bin 以训练零比例 90%、99%、100% 划界。true_zero 取决于当点真值。互斥且完整的单个分区可加回全网。",
        "- 单支按候选族计一次。Joint、R 使用旧三支，S2 使用 S1 三支。equal 为等权，class、road、schedule"
        " 是训练 42 的按类、路、路×小时×日型均值，缺格回退路均值。fixed 按类取训练 I 最小单支，"
        "rule 取 F3 或未允许时取 F2。旧方案使用重投影的真实预测。有限干预含单选、移除和向单选移动 10% 或 25%，"
        "best_evaluated 在已算方案中逐点取最小。lt01 表示原权重 <0.01，gt95、gt99 为严格大于相应值。",
        "- gt1 用原精度判次优减最优严格大于 1。wins 和 top1 分摊并列，tie 指该支参与，group_tie 指组内并列。"
        "miss_share 分母为机会，miss_rate 分母为显胜。joint_hits 任一方最大权重并列优先归 tie。"
        "transition 只对齐全局编号，不能假定专家函数相同。pairs 按共同机会计算相关，零方差留空。"
        "评估集分位数按种子合并全部日期精确求取，训练缺逐点证据的分位数留空。熵用自然对数，effective 为逐点 exp(H) 的均值。",
        "- changes 按同日相邻时隙、同小时同日型相邻日期和同点种子对统计。跨种子改变完整窗口，十对共享观测。"
        "follow_n 限两端最佳和路由都唯一且最佳已变。rate_to_new_best 与 rate_simultaneous 同用此分母，"
        "训练缺交集时留空。S2 用前权重作用于后候选再减真实误差，跨日逐点算完按小时平均。"
        "previous_weight_gain、switch_gain、simultaneous_gain、to_new_best_gain、both_correct_gain 依次以 n、"
        "switches、simultaneous_switch、to_new_best、both_correct 为分母。",
        "- oracle 的 single、mix、extra、missed 是最佳单支、投影后凸组合、两者差及实际减 mix。"
        "J_mix 对八项共用权重，oracle_J_I 是该解的 I。I 的 kind 0–3 为唯一顶点、单选混合均可、必须混合、任意权重。"
        "最大权重 ≥0.95 时按主支最优区间分必要、可选、达不到。realized 是实际收益除以静态误差减 mix。"
        "分解表列原始和，date=all 表示整套划分。A 旧实际，B 旧同权先投影，C 与 D 是旧、新投影后混合界。"
        "order=A−B，candidate=C−D，weight=(B−C)−(S2−D)。三项加 residual 还原配对收益。C 仅是反事实界。",
        "- events 的 under、over、covered 依次是上端不足、下端过高和含端点覆盖。各方案共享同一事件掩码。"
        "migration 的 nij 从 i 到 j，0 高估、1 覆盖、2 低估。final/raw 轴从旧到新，族名轴从 raw 到 final。"
        "direction 在新族 final 共同低估点分解 y−hi 与 hi−S2，只有 C3_obs_ge5 参加原方向判断。"
        "发生率至少 1%，主项过半且全网贡献至少 0.001。upper 还要求同点 S2 raw、Joint final 低估均过半，"
        "weight 要求 equal、fixed 的 I 都低于 S2。五种子不一致则无法区分。",
        "- road 的方案列为 I 均值，upper、weight 分别为两项低估缺口之和，w 和 gt1 的尾号按 eligible 槽位。"
        "road_summary 的集中度按道路净收益正负分列。案例用 I 筛选，F1 漏选按显胜领先量，R 改选按实际变化量，"
        "高集中按 S2 对 schedule 的变化量，C3 高观测按较大缺口取例。极端取最大，典型取日种子内下中位数再取下中位数。"
        "平局取日期、seed、样本、原路序最早者。within 和 road 从 0 开始。案例不估计总体。",
        "- 轮次从 1 开始，trajectory 标记主次最佳。固定面板含 init、首轮九次更新和全部轮末，"
        "epoch_002 和 epoch_100 对应第二轮与末轮。online 为训练批次。dominance 并列打断连续期。"
        "梯度按固定训练窗，cosine 只计两侧有效的 C3 对 C0。", "",
        "## 表索引", "", "文件分件、字段顺序、主键、行数和摘要见 manifest.json。所有主键均含 frequency。", "",
        "|表名|行数|主题|", "|---|---:|---|"])
    lines.extend(f"|{k}|{schema[k]['rows']}|{TABLES[k][1]}|" for k in TABLES)
    return ("\n".join(lines)+"\n").encode()


def combine(task):
    f, split = task
    if split is None:
        return panel(ARCHIVE, f), {}, {}
    return Split(ARCHIVE, WORK, f, split).run()


def day_task(task):
    return extract_day((ARCHIVE, WORK, *task))


def run(args):
    global ARCHIVE, WORK
    start = time.monotonic()
    roots = data_root.runtime_roots()
    code = Path(roots["code_root"])
    module = Path(__file__).resolve().parent
    need(module == code/"analysis/mstt_timee_loo_decoupled", module)
    archived = args.source.absolute()
    work = args.work.absolute()
    dest = args.output.absolute()
    from experiment_archive import cpu_root, RESULTS, component
    cpu = cpu_root()
    component(args.batch)
    need(work == work.resolve() and work.is_relative_to(cpu/RESULTS/".compact-work") and
         not work.is_relative_to(code) and not work.is_relative_to(archived), work)
    need(0 < args.workers <= len(os.sched_getaffinity(0)), "CPU affinity")
    print("Checking sealed archive", archived, flush=True)
    src = ARCHIVE = Source(archived, args.batch)
    parent = cpu/RESULTS/"audits/mstt_timee_loo_decoupled"/args.batch/"extracts"
    need(dest == dest.resolve() and dest.parent == parent and not dest.exists() and
         not dest.is_relative_to(code) and not dest.is_relative_to(archived) and
         not archived.is_relative_to(dest) and not dest.is_relative_to(work) and
         not work.is_relative_to(dest) and not archived.is_relative_to(work), dest)
    component(dest.name)
    files_py = ("compact.py","compact_io.py","compact_points.py","compact_tables.py")
    version = subprocess.check_output(["git","log","-1","--format=%H","--",*(module/k for k in files_py)],
                                      cwd=code, text=True).strip()
    hashes = {k:sha((module/k).read_bytes()) for k in files_py}
    need(not subprocess.check_output(["git","status","--porcelain","--",*(module/k for k in hashes)], cwd=code),
         "uncommitted extractor")
    digest = sha(encoded([src.digest, hashes["compact_points.py"], hashes["compact_io.py"]]))
    WORK = work/digest
    need(WORK.resolve() == WORK, WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    need(shutil.disk_usage(work).free > 10*1024**3 and shutil.disk_usage(cpu).free > 100*1024**2, "capacity")
    print("Archive verified", src.total, "work", WORK, "workers", args.workers, flush=True)
    qc, tables = Checks(), defaultdict(list)
    tables["reference"] = src.reference
    date_tasks = [(f, split, d) for f in FREQ for split in ("validation","test") for d in DAYS[split]]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        jobs = [pool.submit(day_task, task) for task in date_tasks]
        for n, future in enumerate(as_completed(jobs),1):
            try:
                print(f"dates {n}/{len(jobs)}", *future.result(), flush=True)
            except Exception:
                for other in jobs:
                    other.cancel()
                raise
    truth = {}
    with ProcessPoolExecutor(min(6,args.workers), mp_context=context) as pool:
        tasks = [(f, split) for f in FREQ for split in (*DAYS,None)]
        for key, (data, checks, days) in zip(tasks, pool.map(combine,tasks)):
            print("Reduced", *key, sum(map(len,data.values())), flush=True)
            qc.merge(checks)
            for d, h in days.items():
                need(truth.setdefault(d,h) == h, (d, "cross-frequency truth"))
            for k, rows in data.items():
                tables[k].extend(rows)
    need(set(TABLES) == set(tables) and len(truth) == 9, set(TABLES)^set(tables))
    stage = work/(version+"-"+str(os.getpid()))
    stage.mkdir()
    files, schema, hashes_raw = {}, {}, {}
    with ProcessPoolExecutor(min(6,args.workers), mp_context=context) as pool:
        jobs = [pool.submit(encode_table, name, tables[name]) for name in TABLES]
        for job in jobs:
            name, parts, schema[name] = job.result()
            for file, (data, count, raw_hash) in parts.items():
                save(stage/file, data)
                files[file] = info(data, count)
                hashes_raw[file] = raw_hash
            print(name, schema[name]["rows"], sum(len(x[0]) for x in parts.values()), flush=True)
    verify(stage, files, schema, hashes_raw, qc)
    for name, data in (("README.md", report(tables, schema, src)),
                       ("qc.json", encoded(dict(passed=True, failures=0, independent=qc.items,
                           original_replay=src.history_qc.items, original_qc=src.qc["passed"],
                           original_checks=["forward", "frozen", "masked", "archived predictions"],
                           missing_TimeE=src.issues, eval_days=len(date_tasks), eval_seed_days=len(date_tasks)*5,
                           eval_points=180*N, train_day_tables=80, expert_opportunities=6*180*N,
                           routing_opportunities=9*180*N, truth_by_day=truth,
                           train_limitations=["no training points", "no pooled quantiles",
                                              "follow_n missing where ties obscure intersection"])))):
        clean(data)
        save(stage/name, data)
        files[name] = info(data)
    manifest = dict(batch=args.batch, source_code=src.m["code"], extractor=version, source_files=hashes,
                    archive_relative=src.path.as_posix(), archive_bytes=src.total, archive_files=len(src.files)+1,
                    shards_sha256=src.digest, frozen=src.m["frozen"], plan=src.m["signature"]["plan"],
                    identity=src.identities, days=DAYS, seeds=dict(train=[42], validation=list(range(42,47)),
                    test=list(range(42,47))), roads=1406, windows_per_day=277, schema=schema, files=files,
                    contributions=dict(gain="reference error minus candidate error", net="gain / N"))
    blob = encoded(manifest)
    clean(blob)
    save(stage/"manifest.json", blob)
    save(stage/"manifest.sha256", (sha(blob)+"  manifest.json\n").encode())
    payload = {p.name:info(p.read_bytes()) for p in stage.iterdir()}
    total = sum(r["bytes"] for r in payload.values())
    need(0 < total < 100_000_000 and shutil.disk_usage(cpu).free > total, ("unexpected compact size",total))
    # Publish only a fully read-back result, never overwrite an existing package.
    need(cpu_root() == cpu and dest == dest.resolve() and not dest.exists(), dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(".compact-"+str(os.getpid()))
    shutil.copytree(stage,tmp)
    need(payload == {p.name:info(p.read_bytes()) for p in tmp.iterdir()} and not dest.exists(), dest)
    need(cpu_root() == cpu and tmp.stat().st_dev == cpu.stat().st_dev and not dest.exists(), dest)
    tmp.rename(dest)
    from experiment_delivery import deliver
    deliver(dest, code/src.path/"compact", batch=args.batch, generation=dest.name,
            module="mstt_timee_loo_decoupled_extract", reports=[], scope="离线提取完整性已验收")
    print("VERIFIED", dest, "bytes", total, "files", len(payload), "compression", src.total/total,
          "seconds", round(time.monotonic()-start,2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("source","work","output"):
        parser.add_argument("--"+item, type=Path, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
