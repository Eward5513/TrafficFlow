"""Render only verified results. The full precision evidence stays on the archive."""
import datetime
from pathlib import Path

import numpy as np

from . import ARMS, BATCH, FREQ, GROUPS, MAIN, PROBE, ROLES, SPEC, SPLITS, check, read
from .compare import PAIRS, STEPS


PERIODS = ("morning", "evening", "other")
OBSERVATIONS = ("zero", "positive")
DISPLAY = {"band": tuple(range(4)), "peak": PERIODS, "observed": OBSERVATIONS}


def by_label(rows, labels):
    """Full-window moments and probe strata use different orders for the peak labels."""
    lookup = {r["group"]: r for r in rows}
    check(len(lookup) == len(rows) and set(lookup) == set(labels), "ambiguous stratum labels")
    return lookup


def contributions(effect, axis):
    labels = DISPLAY[axis]
    lookup = by_label(effect[axis], labels)
    return [lookup[label]["contribution"] for label in labels]


def cross_cells(effect, band, observed):
    cells = by_label(effect["cross"], [f"{b}/{o}/{p}" for b in DISPLAY["band"]
                                      for o in OBSERVATIONS for p in PERIODS])
    def cell(r):
        return f'{r["count"]} 点 {r["contribution"]:+.6f}'
    return " / ".join(cell(cells[f"{band}/{observed}/{p}"]) for p in PERIODS)


def signed(values):
    return " / ".join(f"{v:+.6f}" for v in values)


def fmt(x):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def markdown(study, results, effects, geometry, locked, repeat, qc):
    lines = ["# PosGen96 · 逐位置生成与按训练均流恢复独立表", ""]
    def paragraph(text):
        lines.extend([text, ""])
    def table(names, data):
        lines.extend(["|"+names+"|", "|"+("---|"*(names.count("|")+1))])
        lines.extend("|"+"|".join(map(fmt, row))+"|" for row in data)
        lines.append("")
    val, test = (MAIN+"/"+s for s in SPLITS)
    def mean(key, pair):
        return np.mean([effects[f][key][pair]["delta"] for f in FREQ])
    def segments(f, key):
        return effects[f][key]["segments"]
    def energy(f, a):
        e = geometry[f][a][MAIN]["energy"]
        return [e[k]/sum(e.values()) for k in ("mu","road","position","interaction")]
    def average_slice(key, pair, axis):
        return np.mean([contributions(effects[f][key][pair], axis) for f in FREQ], axis=0)
    def probe_delta(key, a, op):
        return np.mean([results[f][a][key]["probe"][op]["delta"] for f in FREQ])
    def interaction(a):
        return np.mean([energy(f,a)[3] for f in FREQ])
    def reversals(pair):
        return "、".join(f for f in FREQ if effects[f][val][pair]["delta"]*effects[f][test][pair]["delta"]<0) or "无"
    passed = [a for a in ARMS if locked[a]["passed"]]
    paragraph("**主角色验证筛查**　"+("按参数从小到大通过的结构为 "+"、".join(passed)+"。首选 "+passed[0]+"。"
                               if passed else "四组均未同时满足两个阈值。"))
    paragraph("宣城 independent_fcd_v1，p5_p15，AllSpC2All。12 步重建最后已观测时刻的四状态。"
              "模型与训练采样种子各为 42，固定 100 轮，验证主角色选投影后原车数流入 MAE，辅助角色选同轮验证 objective，"
              "并列取早。每次观测先在全部有效点评分，五次采样等权，标准差分母为 4，四频等权。"
              "差值为前项减后项，负值表示误差下降。仅主角色验证平均差 ≤ +0.010 且单频最大差 ≤ +0.020 才通过。"
              "测试只复核。五份观测共用权重，无法估计独立训练的不确定性或证明统计等价。")
    table("候选|参数|较 E 减少|验证 Δ|最大差频率|最大差|均值超额|超限频率与超额|通过|测试 Δ|测试最大差|测试同门槛|方向反转", [
        [a, n, f"{1-n/699464:.2%}", v["mean"], v["frequency"], v["worst"], max(v["mean"]-.010, 0.),
         "、".join(f"{f} {d-.020:+.6f}" for f in FREQ if (d:=effects[f][val][a+"E"]["delta"])>.020) or "无",
         "是" if v["passed"] else "否", repeat[a]["mean"], f'{repeat[a]["frequency"]} {repeat[a]["worst"]:+.6f}',
         "是" if repeat[a]["passed"] else "否",
         reversals(a+"E")]
        for a,v in locked.items() for n in [SPEC["arms"][a][3]]])
    paragraph("## 同窗同路配对")
    paragraph("E 699,464 参数，C0 322,760，B 185,608，D 230,600。B、D 一次生成 384 维，D 另有逐路均值。"
              "NR 与 NTR 通过 RPE8 逐位置生成 32 维。与 B、D 比较时输入、容量、输出结构同时变化。"
              "每个切分与采样使用完整的 1,108 个验证窗或 1,385 个测试窗，均为 1,406 路，含尾批。"
              "下表单频为均值 ± 采样标准差。相对差先逐采样除以后项，分母为零记 NA。")
    for role in ROLES:
        for sp in SPLITS:
            key = role+"/"+sp
            paragraph(f"### {role} · {sp}")
            table("模型|30min|1h|2h|day|四频平均|最高误差频率", [
                [a, *[f'{x["mean"][0][0]:.6f} ± {x["std"][0][0]:.6f}' for x in values],
                 np.mean(m), FREQ[np.argmax(m)]] for a in GROUPS
                for values in [[results[f][a][key]["final"] for f in FREQ]] for m in [[x["mean"][0][0] for x in values]]])
            table("配对|30min|1h|2h|day|平均 Δ|最差频率|改善频数|四频相对差（依次）", [
                [a+"−"+b, *[f'{x["delta"]:+.6f} ± {x["sd"]:.6f}' for x in values], np.mean(d),
                 FREQ[np.argmax(d)], sum(v<0 for v in d),
                 " / ".join(f'{v["relative"]:+.3%}' if v["relative"] is not None else "NA" for v in values)]
                for a,b in PAIRS for values in [[effects[f][key][a+b] for f in FREQ]]
                for d in [[v["delta"] for v in values]]])
            table("频率|组|轮次|采样 42 至 46|投影前流入|投影后四态平均|先均预测 MAE|两两绝对差|总体方差|偏差平方|MSE", [
                [f,a,r["roles"][role]["epoch"]+1," / ".join(map(fmt,m["final"]["seeds"])),
                 m["raw"]["mean"][0][0],np.mean([x[0] for x in m["final"]["mean"]]),s[0],s[2],s[3],s[4]-s[3],s[4]]
                for f in FREQ for a in GROUPS for r in [results[f][a]] for m in [r[key]] for s in [m["sensitivity"][0][0]]])
    paragraph("同窗真值逐点相同，MSE 已核对为偏差平方加总体方差。预测平均仅作敏感性诊断。"
              "逐种子及各态投影前后的 MAE、RMSE、WAPE（%）、有符号偏差和四态均值见独立原件 score/metrics.csv，"
              "守恒残差、负值与观测下界的数量、比例、最大和条件平均幅度见 score/diagnostics.json。")
    physical = []
    for a in GROUPS:
        details = [r for f in FREQ for r in read(study.part("score", a, f)/"diagnostics.json") if r["role"] == MAIN]
        for sp in SPLITS:
            for output in ("raw","final"):
                cases = [r for r in details if r["split"] == sp and r["output"] == output]
                row = [sp, a, output, f'{np.mean([r["conservation_mae"] for r in cases]):.3e}']
                for k in ("negative_inflow","below_observed_inflow"):
                    n = sum(r[k]["count"] for r in cases)
                    amount = sum(r[k]["count"]*(r[k]["mean_when_violated"] or 0) for r in cases)
                    row.extend([f'{np.mean([r[k]["fraction"] for r in cases]):.4%}', amount/n if n else None])
                physical.append(row)
    table("主角色|组|输出|守恒绝对残差|负流入|负值平均幅度|低于观测|违规平均缺口", physical)
    paragraph("## 收益落在哪里")
    paragraph("以下分段按原节点顺序打破训练目标末步流入均值并列。段 0 至 3 分别为 1–422、423–750、751–1078、"
              "1079–1406 名。贡献用段内绝对误差差之和除以全网点数，逐种子闭合。时段按末步，早峰 07–09、晚峰 17–19，"
              "均左闭右开。日期、官方日型、时段和观测属于不同切片，不跨轴加总。")
    table("频率|模型|前 750 训练流量 / 验证误差|前 1078 训练流量 / 验证误差|四段验证 MAE|四段 WAPE %|四段偏差", [
        [f,a,*[f'{r["train_flow"]:.2%} / {r["error"]:.2%}' for r in g["coverage"] if r["model"]==a],
         *[" / ".join(fmt(r[k]) for r in g["bands"] if r["model"]==a) for k in ("mae","wape","signed_bias")]]
        for f in FREQ for g in [segments(f,val)] for a in GROUPS])
    for key in (val,test):
        paragraph("### "+key)
        table("频率|比较|四段全网贡献|早、晚、其他贡献|零、非零贡献|四段改善 / 退化路数占比", [
            [f,a+"−"+b,*[signed(contributions(g, axis)) for axis in DISPLAY],
             " / ".join(f'{r["improved"]:.1%}、{r["worse"]:.1%}' for r in segments(f,key)["roads"] if r["pair"]==a+b)]
            for f in FREQ for a,b in PAIRS for g in [effects[f][key][a+b]]])
        table("频率|恢复|新增独立贡献|此前独立贡献|仍共享贡献|各段最大改善与退化道路 ID", [
            [f,a+"−"+b,*[r["contribution"] for r in g["restoration"] if r["pair"]==a+b],
             " / ".join(f'{r["best"]}、{r["worst"]}' for r in g["roads"] if r["pair"]==a+b)]
            for f in FREQ for g in [segments(f,key)] for a,b in STEPS])
        table("频率|候选|拼接估算|实际重训|实际减估算|四段偏差贡献", [
            [f,a,rows[0]["estimate"],rows[0]["actual"],rows[0]["gap"],
             " / ".join(fmt(r["contribution"]) for r in rows[1:])]
            for f in FREQ for a in ("C750","C1078") for rows in [[r for r in segments(f,key)["hybrid"] if r["model"]==a]]])
        table("频率|NTR−NR 各段|零观测早、晚、其他（点数 / 贡献）|非零早、晚、其他（点数 / 贡献）", [
            [f,b,*[cross_cells(effects[f][key]["NTRNR"], b, obs) for obs in OBSERVATIONS]]
            for f in FREQ for b in DISPLAY["band"]])
    paragraph("拼接估算取前 750 或 1,078 路的 E 绝对误差和其余 C0 绝对误差。它只描述离线反事实。"
              "三次恢复各增加 327 个净槽、125,568 个参数。全网重训使既有道路也发生变化，空集合记 NA。")
    paragraph("### 四频等权的贡献分解")
    paragraph("每行的道路、时段、观测三种拆法分别加回该行的 Δ。大段或长时段的贡献同时受点数和每点误差变化影响。")
    table("切分|比较|Δ|四段贡献|早、晚、其他贡献|零、非零贡献|验证与测试异号频率", [
        [sp,a+"−"+b,mean(key,a+b),*[signed(average_slice(key,a+b,axis)) for axis in DISPLAY],reversals(a+b)]
        for sp in SPLITS for key in [MAIN+"/"+sp]
        for a,b in (("NTR","NR"),("C750","E"),("C1078","E"),*STEPS)])
    marginal = []
    for sp in SPLITS:
        key = MAIN+"/"+sp
        for a,b in STEPS:
            rows = [r for f in FREQ for r in segments(f,key)["restoration"] if r["pair"]==a+b]
            cells = []
            for group in ("new","prior","remaining"):
                values = [r["contribution"] for r in rows if r["group"]==group and r["roads"]]
                cells.append(np.mean(values) if values else None)
            total = mean(key,a+b)
            check(abs(sum(v for v in cells if v is not None)-total)<1e-9, "restoration contributions")
            marginal.append([sp,a+"−"+b,total,*cells])
    table("切分|恢复|全网 Δ|新增独立的 328 路|此前已独立|仍然共享", marginal)
    paragraph("## 生成表和冻结干预")
    paragraph("道路与位置等权，C 按实际道路展开。能量占比之和与重构均已核验。NTR 使用训练日历每个位置的实际命中频率，"
              "逐槽生成后求 Fbar。下表 RMS 先按每路每位置相对条件均值求加权方差，再按段平均开方。")
    table("频率|模型|总均值|道路|位置|交互|重构最大误差", [
        [f,a,*[f"{v:.3%}" for v in energy(f,a)],f'{geometry[f][a][MAIN]["closure"]["reconstruction"]:.2e}']
        for f in FREQ for a in GROUPS])
    table("频率|段|最敏感位置|位置 0 至 11 的 TOD 条件 RMS", [
        [f,b,int(np.argmax(v))," / ".join(map(fmt,v))] for f in FREQ
        for b,v in enumerate(geometry[f]["NTR"][MAIN]["tod_rms"])])
    paragraph("主角色每频每切分固定 128 窗，配额 26/26/26/25/25。仅改末 32 维，前后复查无干预输出和权重。"
              "每格为干预前 MAE → 干预后 MAE（预测绝对变化）。NTR 后两项基于 Fbar。"
              "分段、峰时和观测条件见 score/best_by_inflow/切分/probe_strata.csv，缺支持项保留点数及 pooled 结果。")
    def change(p):
        return f'{p["baseline"]:.6f} → {p["mae"]:.6f}（{p["change"]:.6f}）' if p else "NA"
    table("切分|频率|组|换 Fbar|去交互|每路取位置均值", [
        [sp,f,a,*[change(p.get(op)) for op in ("Fbar","no_interaction","road_mean")]]
        for sp in SPLITS for f in FREQ for a in PROBE for p in [results[f][a][MAIN+"/"+sp]["probe"]]])
    paragraph("下表把同一组的道路与位置交互能量占比、去交互的探针变化分开列出。"
              "B、D 使用历史权重分解，不扩充本批冻结干预。NA 表示没有做该项干预。")
    table("组|四频平均交互占比|验证去交互 Δ|测试去交互 Δ|验证去位置 Δ|测试去位置 Δ", [
        [a, f'{interaction(a):.3%}',
         *[probe_delta(key,a,op) if a in PROBE else None
           for op in ("no_interaction","road_mean") for key in (val,test)]] for a in GROUPS])
    # Pool conditional variances over roads before taking the RMS, with each frequency equally weighted.
    by_band = np.asarray([geometry[f]["NTR"][MAIN]["tod_rms"] for f in FREQ])
    rms = np.sqrt(np.average(np.square(by_band).mean(0),axis=0,weights=[422,328,328,328]))
    paragraph("NTR 的时刻敏感度按段内路数合并方差、对四频等权、最后开方。位置 0 是窗口最早步，11 是当前步。"
              "全网 RMS 最高的三个位置依次为 "+"、".join(
                  f"{i}（{rms[i]:.6f}）" for i in np.argsort(-rms,kind="stable")[:3])+"。")
    paragraph("## 训练证据与成本")
    changed = [read(study.part("compare", "all", f)/"product/initial.json")["changed_roads"] for f in FREQ]
    paragraph("共同参数与同种子新建 E 逐张量核验。NR、NTR 的 RPE8 初值相同，线性层独立种子 42，宽度不同。"
              "两组 C 取同一 Xavier 张量前缀。C750 与 C1078 映射不同导致同一路初值改变的路数依次为 "
              +" / ".join(map(str,changed))+"。快照取初始、1、10、30、60、90、100 轮。"
              "首批用原始反传和 AdamW 更新，分支之和以及共享槽梯度均已核验。负余弦只说明局部梯度方向。")
    from MSTT.position_evidence import NID, TOD
    def grad(r):
        if "paths" in r:
            return " / ".join(f'{name} {p["direct"]:.3g}、{p["generated"]:.3g}、{p["cosine"]:.4f}'
                           for k,name in ((NID,"NID"),(TOD,"TOD")) if (p:=r["paths"].get(k)))
        return " / ".join(f'{b} 段 {fmt(p["negative"])}（{p["support"]} 路）' for b,p in r["shared"].items())
    table("频率|组|轮次|末段均值 / RMS / 标准差|直接与生成范数、余弦或共享负率|裁剪前范数|裁剪系数", [
        [f,a,r["epoch"]," / ".join(fmt(r["activation"][k]) for k in ("mean","rms","std")),grad(r),r["preclip"],r["clip"]]
        for f in FREQ for a in ARMS for r in results[f][a]["training"]["gradients"]])
    table("频率|组|主 / 辅轮次|末轮减最佳|墙钟小时|训练秒|监控秒|验证秒|收尾秒|训练窗每秒|峰值 MiB|参数字节|主 / 辅检查点字节", [
        [f,a," / ".join(str(s["roles"][r]["epoch"]+1) for r in ROLES),t["gap"],t["wall"]/3600,
         t["train_seconds"],t["monitor_seconds"],t["validation_seconds"],t["finalization_seconds"],t["throughput"],
         t["peak"],s["roles"][MAIN]["parameter_bytes"]," / ".join(str(t["bytes"][r]) for r in ROLES)]
        for f in FREQ for a in GROUPS for s in [results[f][a]] for t in [s["training"]]])
    def cost(a, field):
        return np.mean([results[f][a]["training"][field] for f in FREQ])
    def gpu_counts(a):
        return " / ".join(str(len(study.state["jobs"][f+"/"+a+"/train"]["attempts"][-1]["concurrent"])+1)
                          for f in FREQ) if a in ARMS else "历史"
    table("组|训练卡型|各频派发后本批租约数|平均耗时小时|较 E 耗时变化|平均训练窗每秒|平均峰值 MiB|较 E 峰值变化", [
        [a, "、".join(sorted({read(study.run(f+"/"+a)/"run_metadata.json")["gpu_name"] for f in FREQ})),
         gpu_counts(a),cost(a,"wall")/3600,f'{cost(a,"wall")/cost("E","wall")-1:+.2%}',
         cost(a,"throughput"),cost(a,"peak"),f'{cost(a,"peak")/cost("E","peak")-1:+.2%}'] for a in GROUPS])
    paragraph("监控与训练计时有重叠，收尾按总实验减训练墙钟估算，包含正式评价及写盘。"
              "派发后租约数依次为 30min、1h、2h、day 的本批占卡数，不含别批作业。"
              "并发与 I/O 条件不同，墙钟仅作描述。全曲线、零梯度支持、分层负率和各层更新见 score/。")
    paragraph("## 调度、失败与原件")
    paragraph("执行分支 exp/mstt-rep_learning。训练版本为 "+"、".join(sorted({
        study.state["jobs"][f+"/"+a+"/train"]["summary"]["code"] for f in FREQ for a in ARMS}))
        +"。联合报告版本为 "+study.state["code"]+"。各阶段的实际版本与进程记录见 manifest.json。")
    paragraph("全量分层原件的峰时标签顺序为 evening、morning、other，交叉表与干预原件则按 morning、evening、other 排列。"
              "联合报告在生成前统一按标签提取，表头按早、晚、其他展示。该修复仅影响报告呈现，未改训练、选轮或评分。")
    first, refill = qc["first_exit"], qc["refill"]
    stamp = datetime.datetime.fromtimestamp(first["time"],datetime.timezone.utc).isoformat()
    paragraph(f'批次 `{BATCH}`。首段峰值 {qc["initial"]}，首次运行 CUDA 并已退出的是 {first["key"]}，'
              f'{stamp}，{first["uuid"]}，PID {first["pid"]}。第 {first["cycle"]} 轮有 {len(refill["ready"])} 项就绪，'
              f'探测空卡 {len(refill["idle"])} 张，派发 {len(refill["issued"])} 项，后段峰值 {qc["post"]}。'
              f'锁竞争 {study.state["contention"]} 次，控制器接管 {len(study.state["resumes"])} 次。'
              '各 UUID 在批次内无租约重叠，已全部释放。实际锁目录为 TRAFFICFLOW_TMP_ROOT 下的 trafficflow/control/gpu_uuid_locks。'
              '物理设备、inode、授权和等待原因见 scheduler.json 与 dispatch.jsonl。')
    paragraph("首次补位任务为 "+("、".join(task for task,_ in refill["issued"]) or "无")
              +"。当轮等待原因包括 "+("、".join(sorted(set(refill["waiting"].values()))) or "无")
              +"。锁竞争不计为任务失败。入口为 `bash MSTT/run_posgen96.sh`，首次运行参数为 `all`，"
              "查询用 `status`，原批接管用 `resume`，本次排空后用 `resume --repair 原执行SHA` 迁移，"
              "仅重建指定审计及下游用 `resume --redo 任务键`，"
              "单独补交用 `retry 回执键`，总验收用 `verify`。控制目录为 TMP 下 trafficflow/control/批次，"
              "工作日志为 BULK 下 trafficflow/audits/批次/logs，各阶段通过 token 关联。")
    paragraph(f'共 {qc["units"]} 个逻辑评分单元，新算 {qc["methods"]["new"]}，历史复用 {qc["methods"]["reuse"]}，'
              f'历史缺预测重放 {qc["methods"]["replay"]}，缺失和未解决失败均为 0。新结果另做全量回放核对。'
              f'共 {qc["probes"]} 个模型探针窗。Share96 旧批 1h/Full 的问题不涉及已核验的 C0。'
              f'本批失败尝试 {len(qc["attempts_failed"])} 次，版本与原因见 manifest.json、QC.json 和 failures/。')
    paragraph("原件在 CPU2 输出根下 xuancheng26/training_results_3s。见[实验索引](../../../EXPERIMENT_INDEX.md)。"
              "每项训练按 dataset、物理版本、任务与实验定位，单模型审计在实验下 audit/posgen96/批次/代次。"
              "回执键对应 registry/experiment_delivery/objects/键/verified.json。联合 QC.json 列出逐项路径、大小与清单 SHA。")
    table("频率|组|运行号|训练回执键|审计代次|审计回执键", [
        [f,a,results[f][a]["source"]["run_id"],Path(qc["receipts"][f+"/"+a+"/publish"]["receipt"]).parent.name
         if a in ARMS else "历史只读",Path(ref["path"]).name,Path(ref["receipt"]).parent.name]
        for f in FREQ for a in GROUPS for ref in [qc["receipts"][f+"/"+a+"/archive"]]])
    table("频率|调度种子|分频代次|回执键", [
        [f,study.state["jobs"][f+"/data/prepare"]["summary"]["schedule_seed"],Path(ref["path"]).name,
         Path(ref["receipt"]).parent.name] for f in FREQ for ref in [qc["receipts"][f+"/all/compare"]]])
    paragraph("分频和联合原件位于 audits/posgen96/批次/products/report/all/代次。独立 replay 保留原车数预测、真值、末步观测与干预，"
              "lookup 按窗口及道路复查。分频 contributions.csv 和 strata.csv 可复算各段和交叉结果。")
    paragraph("## 两条路线的结论与限制")
    paragraph("按四频等权的交互能量占比，逐位置表的道路与位置差异"
              +("弱于两种历史整表。" if max(map(interaction,("NR","NTR")))<min(map(interaction,("B","D")))
                else "需按各组分别比较。")
              +"去交互后验证探针 MAE 改变量为 "
              +"、".join(f'{a} {probe_delta(val,a,"no_interaction"):+.6f}' for a in ("NR","NTR","E"))
              +"。NTR 的该项比较以 Fbar 为基准。旧 B、D 没有本批同条件的干预，能量差本身不能量化预测依赖。")
    def contrasts(a,b):
        v = [effects[f][val][a+b]["delta"] for f in FREQ]
        return f"{a}−{b} {np.mean(v):+.6f}（最差 {FREQ[np.argmax(v)]} {max(v):+.6f}，{sum(x<0 for x in v)} 频改善）"
    paragraph("逐位置生成的验证差为 "+"，".join(contrasts(a,b) for a in ("NR","NTR") for b in ("B","D"))+"。"
              "增加 512 个参数后 "+contrasts("NTR","NR")+f'，测试差 {mean(test,"NTRNR"):+.6f}。'
              f'验证与测试方向相反的频率为 {reversals("NTRNR")}。'
              f'冻结改用 Fbar 的验证、测试 Δ 分别为 {probe_delta(val,"NTR","Fbar"):+.6f}、{probe_delta(test,"NTR","Fbar"):+.6f}。'
              "冻结变化衡量已训练权重对条件的使用，重训差才衡量结构收益。")
    bands = average_slice(val,"NTRNR","band")
    periods = average_slice(val,"NTRNR","peak")
    def improvements(names, values):
        return "、".join(f"{names[i]}（{values[i]:+.6f}）" for i in np.argsort(values) if values[i]<0) or "无"
    paragraph("NTR 相对 NR，验证误差下降的道路段按贡献由大到小为 "
              +improvements(["1–422","423–750","751–1078","1079–1406"],bands)
              +"。收益时段为 "+improvements(["早峰","晚峰","其余"],periods)
              +"。两个口径覆盖同一批点。位置共享与整表生成同时改变输入和容量，无法单独辨认输出层结构的因果效应。")
    gains = [-mean(val,a+b) for a,b in STEPS]
    paragraph("恢复独立表的验证差为 "+"，".join(contrasts(a,b) for a,b in STEPS)+"。"
              +("三次收益严格递减。" if gains[0]>gains[1]>gains[2] else "三次收益未呈严格递减。")
              +"其他道路也参与联合训练。C750、C1078 相对 E 的验证末段贡献依次为 "
              +signed([average_slice(val,a+"E","band")[-1] for a in ("C750","C1078")])
              +"，头段贡献依次为 "+signed([average_slice(val,a+"E","band")[0] for a in ("C750","C1078")])+"。")
    paragraph("两条路线的工程筛查结论只适用于当前模型种子和输入。NTR 逐样本查询和计算，"
              f'较 NR 的权重多 2,048 字节，平均训练峰值差 {cost("NTR","peak")-cost("NR","peak"):+.2f} MiB，'
              f'平均墙钟差 {(cost("NTR","wall")-cost("NR","wall"))/60:+.2f} 分钟。'
              "参数压缩比例不能直接用于预测显存或耗时。")
    return "\n".join(lines)
