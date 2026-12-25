"""Chinese narrative from verified per-seed, per-frequency summaries."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, SPLITS
from . import ALIGNED, BATCH, DIAG, FREQ, GROUPS, LEGACY, PAIRS, ROLES, TIMEE
from .compare import key

AE, AC, CE = map(key, PAIRS)
NAMES = {ALIGNED:"C1078 对齐版", LEGACY:"旧 C1078", TIMEE:"TimeE", AE:"A−E", AC:"A−C", CE:"C−E"}
BANDS = {"band0":"1–422", "band1":"423–750", "band2":"751–1078", "band3":"1079–1406",
         "independent":"独立", "same":"独立原相同", "changed":"独立原错位"}


def num(x):
    return "NA" if x is None else f"{x:.6f}"


def change(x):
    return "NA" if x is None else f"{x:+.6f}"


def spread(x):
    return num(x["mean"])+" ± "+num(x["std"])


def vector(values, fmt=num):
    return " / ".join(fmt(x) for x in values)


def table(lines, header, data):
    lines.extend(["", "|"+header+"|", "|"+"---|"*(1+header.count("|"))])
    lines.extend("|"+"|".join(map(str,row))+"|" for row in data)
    lines.append("")


def part(r, label, model, metric):
    return r["strata"][label]["stats"][model][metric]["mean"]


def contribution(r, label, pair):
    return part(r,label,pair,"contribution")


def diff(r, p):
    return r["deltas"][p]["mean"]


def interpretation(result):
    rows = {f:result(f) for f in FREQ}
    main, valid = rows["2h"], result("2h", "validation")
    fixed = result("2h", "test", DIAG)

    def frequencies(metric):
        return "、".join(f for f,r in rows.items() if metric(r) < 0) or "无"

    def direction(x):
        return "低估" if x < 0 else ("高估" if x > 0 else "无偏")

    def tendency(r, model):
        value = part(r,"band0",model,"bias")
        return direction(value)+"（"+change(value)+"）"

    head = main["strata"]["band0"]
    better, _, worse = head["signs"][AC]
    fixed_better = fixed["strata"]["band0"]["signs"][AC][0]
    days = sorted(k for k in main["strata"] if k.startswith("head_positive/"))
    daily = "、".join(k.split("/")[1].replace("_","-")+" "+change(part(main,k,AC,"delta")) for k in days)
    improve = sum(v[AC] < 0 for v in main["seed_deltas"])
    fixed_improve = sum(v[AC] < 0 for v in fixed["seed_deltas"])
    tail = [r["strata"]["tail_positive"] for r in rows.values()]
    support = vector([v["points"] for v in tail], str)
    misses = vector([round(v["stats"][ALIGNED]["under_count"]["mean"]*5) for v in tail], str)
    nonzero = [part(r,"tail_positive",AE,"delta") for r in rows.values()]
    tail_note = ("四频在真实流入非零时的 MAE 均高于 TimeE，尾组总体均值掩盖了这一点。"
                 if all(x is not None and x > 0 for x in nonzero) else "应结合非零点的误差判断漏计情况。")
    independent, shared = [np.mean([contribution(r,g,AE) for r in rows.values()])
                           for g in ("independent","band3")]
    other = diff(main,AC)-contribution(main,"band0",AC)
    same_direction = np.sign(diff(main,AC)) == np.sign(diff(fixed,AC))
    selection_note = ("两种比较方向一致，仍须区分效应大小。" if same_direction else
                      "同轮与主选轮的方向相反，主选轮的差值包含了选轮不同带来的影响。")
    return [
        "## 主角色测试差值来自哪些道路", "",
        f"相对旧 C1078，测试 MAE 下降的频率为 {frequencies(lambda r:diff(r,AC))}。"
        f"四频中 30min 的验证 A−C 为 {change(diff(result('30min','validation'),AC))}，"
        f"测试为 {change(diff(rows['30min'],AC))}，其中前 422 路贡献 {change(contribution(rows['30min'],'band0',AC))}。"
        "主角色在验证集选定后保持不变。", "",
        f"相对 TimeE，独立路和共享路对四频平均测试差分别贡献 {change(independent)} 和 "
        f"{change(shared)}。共享组段内 MAE 下降的频率为 "
        f"{frequencies(lambda r:part(r,'band3',AE,'delta'))}。"
        f"在共享路上只看真实流入非零的点，按 30min、1h、2h、day 排列，A−E 为 {vector(nonzero, change)}。"
        f"五份观测的总点数为 {support}，其中 A 低估的点数为 {misses}。{tail_note}", "",
        f"**2h 的改善{'覆盖多数头部道路' if better > head['roads']/2 else '没有覆盖多数头部道路'}，且随日期变化。** "
        f"与旧 C1078 相比，头部 {better} 路改善、{worse} 路退化，"
        f"与 TimeE 相比仍有 {head['signs'][AE][2]} 路退化。头部 A−C 贡献为 {change(contribution(main,'band0',AC))}，"
        f"其余三段合计 {change(other)}，{'抵消部分头部改善' if other > 0 else '也有改善'}。"
        f"头部且末步观测非零时，逐日段内 A−C 依次为 {daily}。"
        "该交集按自身点数归一化，不能和头部贡献相加。", "",
        f"2h 验证集头部由旧 C 的{tendency(valid,LEGACY)}变为 A 的{tendency(valid,ALIGNED)}，"
        f"E 为{tendency(valid,TIMEE)}。测试集上，A、C、E 分别为"
        f"{'、'.join(tendency(main,a) for a in GROUPS)}。"
        f"验证集头部 MAE 的 A−C 贡献为 {change(contribution(valid,'band0',AC))}。"
        "偏差的符号与绝对误差的变化需分开看。", "",
        f"**2h 的选轮敏感性。** 各自按验证流入选轮时，5 份测试观测中有 {improve} 份 A−C 为负。"
        f"固定第 82 轮则有 {fixed_improve} 份，头部改善道路数变为 {fixed_better}，"
        f"头部 A−C 贡献为 {change(contribution(fixed,'band0',AC))}。"
        f"各自辅助选轮的全网 A−C 为 {change(diff(result('2h','test',ROLES[1]),AC))}。"
        f"{selection_note}", ""]


def markdown(study, summary, validation, test, qc):
    def result(f, split="test", role=MAIN):
        return summary[f]["results"][role+"/"+split]

    def average(fn, split="test", role=MAIN):
        return np.mean([fn(result(f,split,role)) for f in FREQ])

    def decision(v):
        return "通过" if v["passed"] else "未通过"

    def head(r, p):
        return contribution(r,"band0",p)

    def bias(r):
        return vector([part(r,"band0",a,"bias") for a in GROUPS], change)

    main, fixed = result("2h"), result("2h","test",DIAG)
    def shrink(r, value):
        return abs(value(r,AE)) < abs(value(r,CE))
    def statement(r):
        return "缩小" if shrink(r,diff) else "未缩小"
    lines = ["# C1078 按原道路对齐初始化的四频复验", "",
        "## 结论", "",
        "四频均在更新前逐元素核对了 1,078 条独立道路，和同随机状态新建的 TimeE 最大绝对差为 0。"
        "末尾 328 路沿用旧 C1078 共享槽初值。A 为 C1078 对齐版，C 为旧 C1078，E 为 TimeE。"
        "A−C 控制结构看初始化，A−E 衡量对齐后压缩的精度代价。正值表示误差增大。", "",
        f"主角色四频等权测试流入 MAE，A / C / E 为 {vector([average(lambda r:r['values'][a]['final']['mean']) for a in GROUPS])}。"
        f"A−C 为 {change(average(lambda r:diff(r,AC)))}，A−E 为 {change(test['mean'])}。"
        f"前 422 路对全网差值的贡献从 {change(average(lambda r:head(r,CE)))} 变为 {change(average(lambda r:head(r,AE)))}。"
        f"共享组段内 A−E 为 {change(average(lambda r:part(r,'band3',AE,'delta')))}，"
        f"{sum(part(result(f),'band3',AE,'delta') < 0 for f in FREQ)} 个频率改善。", "",
        f"2h 各自主选轮测试差从 {change(diff(main,CE))} 变为 {change(diff(main,AE))}，"
        f"头部贡献从 {change(head(main,CE))} 变为 {change(head(main,AE))}。"
        f"固定第 82 轮测试差从 {change(diff(fixed,CE))} 变为 {change(diff(fixed,AE))}。"
        f"按与 E 差距的绝对值，各自主选轮{statement(main)}，同轮{statement(fixed)}。"
        f"同轮与主选轮 A−C 分别为 {change(diff(fixed,AC))} 和 {change(diff(main,AC))}，"
        f"方向{'一致' if np.sign(diff(main,AC)) == np.sign(diff(fixed,AC)) else '不一致'}。", "",
        f"验证筛查**{decision(validation)}**，平均 {change(validation['mean'])}，最差 {validation['frequency']} "
        f"{change(validation['worst'])}。按同一阈值复核测试{decision(test)}，最差 {test['frequency']} "
        f"{change(test['worst'])}。规则只用主角色验证 A−E，均值 ≤ +0.010 且最大单频 ≤ +0.020。", "",
        "宣城 independent_fcd_v1，p5_p15，AllSpC2All。训练 20 天，验证 4 天，测试 5 天。"
        "模型、训练采样、调度种子分别固定为 42。12 步输入重建末步，100 轮联合训练全部参数。"
        "best_by_inflow 按验证集投影后流入 MAE 选轮，best_by_loss 按验证目标选轮，并列取早。"
        "每份观测按 1,406 路 × 验证 1,108 窗或测试 1,385 窗计算，含尾批。先同采样配对，"
        "逐种子核对 A−E = (A−C) + (C−E)，再对 42–46 等权，标准差分母为 4，最后四频等权。"
        "单位为原车数。表内各项独立四舍五入。"
        "工程阈值不代表统计等价。五次观测共用一组训练权重，不能据此估计跨训练种子的波动或推断注意力机制。",
        "", *interpretation(result), "## 初值与训练随机流", "",
        "仅用训练采样 42 的 5,540 个目标窗计算真实流入均值，稳定降序，同值按原节点升序。"
        "独立槽按原序连续编号。完整 Xavier 表取独立路原列，共享槽取零基列 1078。"
        "共同参数 159,560，紧凑表 414,336，AdamW 全部单次持有，共 573,896，比 E 少 125,568。"
        "四频的槽映射均与同频旧 C 一致。原节点 1078 在共享组时沿用自身列，因此该组只有 327 路与 E 初值不同。"
        "下表从左到右按 1–422、423–750、751–1078、1079–1406 和全网列出初值变化路数。"]
    table(lines, "频率|原节点 1078|A−E|A−C|C−E|映射 SHA-256", [
        [f,"独立" if s["init"]["shared_source_independent"] else "共享",
         *[vector([v[g]["changed"] for g in ("0","1","2","3","all")],str)
           for v in [s["init"]["differences"][p] for p in ("aligned_TimeE","aligned_C1078","C1078_TimeE")]],
         s["init"]["mapping"]] for f,s in summary.items()])
    lines += ["E 初值按准确构造前状态重建，精度使用真实历史权重与逐点预测。C 初值直接读取 initial.pt。"
              "核对完整 Xavier 摘要、全部共同参数、同输入前 64 维、实际嵌入展开、C 的共同参数和 CPU 随机摘要。"
              "逐轮记录实际顺序摘要与首尾批。与旧 C 的第 1、10、30、60、90、100 轮首批样本和 CPU、CUDA 状态完全一致，"
              "两个角色对应轮次的 Python、NumPy、Torch CPU、CUDA、loader 状态也相同。旧 C 未留存逐轮完整顺序。"
              "首批梯度按槽求和，绝对容差 1e-6，相对容差 1e-4，不除以 328。"]
    table(lines, "频率|槽梯度最大绝对残差|实际 GPU 与驱动|PyTorch / CUDA / cuDNN", [
        [f, f"{max(x['closure'] for x in s['rng']['snapshots'].values()):.4g}",s["device"]["gpu"],
         vector([s["device"][k] for k in ("pytorch","cuda","cudnn")],str)] for f,s in summary.items()])
    lines += ["沿用旧 C 的 cuDNN 确定性设置和内核选择，关闭 AMP 和 TF32。旧记录没有完整的逐算子内核轨迹，"
              "随机状态对齐无法保证不同设备上每次归约的末位一致。", "", "## 正式评分"]
    for role in ROLES:
        for split in SPLITS:
            rows = {f:result(f,split,role) for f in FREQ}
            lines.append(f"### {role} · {split}")
            table(lines, "频率|轮次 A/C/E|A|C|E|A−E|A−C|C−E|A−E 超过单频线", [
                [f,vector([r["epochs"][a] for a in GROUPS],str),*[spread(r["values"][a]["final"]) for a in GROUPS],
                 *[spread(r["deltas"][p]) for p in (AE,AC,CE)],num(max(0,diff(r,AE)-.02))]
                for f,r in rows.items()])
            table(lines, "配对|四频平均|最差频率|最差差值|改善频数|独立贡献|共享贡献", [
                [NAMES[p], change(average(lambda r:diff(r,p),split,role)),max(rows,key=lambda f:diff(rows[f],p)),
                 change(max(diff(r,p) for r in rows.values())),sum(diff(r,p)<0 for r in rows.values()),
                 *[change(average(lambda r:contribution(r,g,p),split,role)) for g in ("independent","band3")]]
                for p in (AE,AC,CE)])
            table(lines, "频率|组或配对|42|43|44|45|46", [
                [f,NAMES[a],*[num(v[a]["final"]) if a in GROUPS else change(v[a])
                              for v in r["seeds" if a in GROUPS else "seed_deltas"]]]
                for f,r in rows.items() for a in (*GROUPS,AE,AC,CE)])
            table(lines, "频率|组|投影前流入|投影后流入 / 流出 / 期初 / 期末|四态均值|四态有符号偏差", [
                [f,NAMES[a],spread(v["raw"]),vector(v["states"]["mean"]),spread(v["four"]),
                 vector(v["state_bias"]["mean"], change)] for f,r in rows.items() for a in GROUPS
                for v in [r["values"][a]]])
    lines += ["## 2h 头部和固定轮次", "",
              "第 82 轮为训练前指定的内部索引 81。C 用辅助权重，E 用主权重，A 取该轮状态。"
              "仅对 A 增加 10 个诊断单元，不参与验证选优。各向量均按标题顺序排列。偏差为预测减真值。"]
    table(lines,"切分|选轮|轮次 A/C/E|MAE A/C/E|A−E / A−C / C−E|头部偏差 A/C/E",[
        [s,role,vector([r["epochs"][a] for a in GROUPS],str),vector([r["values"][a]["final"]["mean"] for a in GROUPS]),
         vector([diff(r,p) for p in (AE,AC,CE)],change),bias(r)]
        for s in SPLITS for role in (*ROLES,DIAG) for r in [result("2h",s,role)]])
    table(lines,"切分|选轮|配对|1–422|423–750|751–1078|1079–1406",[
        [s,role,NAMES[p],*[change(contribution(r,"band"+str(i),p)) for i in range(4)]]
        for s in SPLITS for role in (*ROLES,DIAG) for r in [result("2h",s,role)] for p in (AE,AC,CE)])
    for split in SPLITS:
        r = result("2h",split)
        days = [k for k in r["strata"] if k.startswith("head_positive/")]
        lines += [f"主角色 {split} 头部贡献 A−C 为 {change(head(r,AC))}，其他三组共 "
                  f"{change(diff(r,AC)-head(r,AC))}。在头部且末步观测非零的 {len(days)} 天中，"
                  f"{sum(part(r,k,AC,'delta') < 0 for k in days)} 天对齐后 MAE 下降。"]
    lines += ["", "### 2h 主角色前 422 路且末步观测流入非零", "",
              "直接取逐点交集。过估和低估为同一交集内正误差和负误差绝对值分别除以交集点数，二者之和为 MAE。点数合计五份采样。"]
    table(lines,"切分|目标日|点数|组|MAE|偏差|过估|低估|过估 / 低估点数",[
        [s,k.split("/")[1],v["points"],NAMES[a],*[num(part(r,k,a,m)) for m in ("mae","bias","over","under")],
         vector([part(r,k,a,m)*5 for m in ("over_count","under_count")],lambda x:str(round(x)))]
        for s in SPLITS for r in [result("2h",s)] for k,v in r["strata"].items() if k.startswith("head_positive/")
        for a in GROUPS])
    evidence_tables(lines, result)
    provenance(lines, study, summary, qc)
    return "\n".join(lines)+"\n"


def evidence_tables(lines, result):
    lines.extend(["", "## 分段和时间分层", "",
        "点数合计五份采样。每组按 A / C / E 列示，三项贡献按 A−E / A−C / C−E 列示。"
        "贡献为组内绝对误差总和之差除以全网点数，每份采样独立检查四段闭合。"
        "独立组包含前三段，原相同和原错位按 C 与新建 E 的初值划分，和节点顺序有关，仅作描述。"
        "道路改善、持平和退化按该路五份采样平均 MAE 的差值判定。尾组仅在真值非零时另计低估，"
        "低估幅度为只在低估点上的平均缺口。空集记 NA。各分层彼此重叠。"])
    def signs(v,p):
        return " / ".join(f"{100*n/v['roads']:.2f}%" for n in v["signs"][p]) if v["roads"] else "NA"

    for role in ROLES:
        for split in SPLITS:
            lines.append(f"### 分层 · {role} · {split}")
            batch = {f:result(f,split,role) for f in FREQ}
            table(lines,"频率|段|路|点|段内 MAE|偏差|全网贡献|段内 A−C",[
                [f,name,v["roads"],v["points"],vector([part(r,g,a,"mae") for a in GROUPS]),
                 vector([part(r,g,a,"bias") for a in GROUPS],change),
                 vector([contribution(r,g,p) for p in (AE,AC,CE)],change),change(part(r,g,AC,"delta"))]
                for f,r in batch.items() for g,name in BANDS.items() for v in [r["strata"][g]]])
            table(lines,"频率|段|A−E 改善 / 平 / 退化|A−C 改善 / 平 / 退化|C−E 改善 / 平 / 退化",[
                [f,name,*[signs(r["strata"][g],p) for p in (AE,AC,CE)]]
                for f,r in batch.items() for g,name in BANDS.items()])
            table(lines,"频率|尾组真值非零点|MAE|低估贡献|低估幅度|低估点",[
                [f,r["strata"]["tail_positive"]["points"],
                 *[vector([part(r,"tail_positive",a,m) for a in GROUPS]) for m in ("mae","under","under_conditional")],
                 vector([part(r,"tail_positive",a,"under_count")*5 for a in GROUPS],lambda x:str(round(x)))]
                for f,r in batch.items()])
            names = {"zero":"观测零","positive":"观测非零","morning":"07–09","evening":"17–19","other":"其余"}
            table(lines,"频率|目标日或分层|点|MAE|偏差|全网贡献",[
                [f,names.get(g,g.removeprefix("day/")),v["points"],vector([part(r,g,a,"mae") for a in GROUPS]),
                 vector([part(r,g,a,"bias") for a in GROUPS],change),
                 vector([contribution(r,g,p) for p in (AE,AC,CE)],change)]
                for f,r in batch.items() for g,v in r["strata"].items() if g in names or g.startswith("day/")])


def provenance(lines, study, summary, qc):
    first = qc["first_exit"]
    when = datetime.fromtimestamp(first["time"], timezone.utc).isoformat()
    lines.extend(["## 成本、调度和复核", "",
        "耗时取训练记录中的实际训练及验证阶段和完整实验墙钟，峰值为监控的最大已分配显存。"])
    table(lines,"频率|组|参数|训练 / 验证 / 总计小时|峰值 MiB|PyTorch / CUDA|训练版本",[
        [f,NAMES[a],v["parameters"],vector([v[k]/3600 for k in ("train_seconds","validation_seconds","wall")]),
         num(v["peak"]),v["versions"]["pytorch_version"]+" / "+v["versions"]["cuda_version"],v["revision"]]
        for f,s in summary.items() for a,v in s["resources"].items()])
    lines += [f"执行分支 exp/mstt-rep_learning，批次 {BATCH}。首批峰值 {qc['initial']} 张，首次确认实际 CUDA 退出为 "
              f"{first['key']}，{when}，{first['uuid']}，PID {first['pid']}。当轮重扫全部授权卡，"
              f"就绪 {len(qc['refill']['ready'])}，派发 {len(qc['refill']['issued'])}，后段峰值 {qc['post']}。"
              f"争锁 {qc['contention']} 次，接管记录 {len(qc['resumes'])} 次，已处理失败尝试 {len(qc['attempts_failed'])} 次。"
              "已验收任务无未释放租约。共用锁位于 TMP 下 trafficflow/control/gpu_uuid_locks，按完整 UUID 命名。"
              "锁竞争与跨队列排他需结合调度记录判断。", "",
              "正式评分 240 单元，新算 80，历史复用 160，历史缺失回放 0，缺失 0。"
              f"A 的主辅角色同轮时共用权重，共 {sum(10 if s['sources'][ALIGNED]['same_epoch'] else 20 for s in summary.values())} 份正式预测，"
              "各角色独立登记并回放首尾批。2h 第 82 轮另做 10 个全窗诊断单元。"
              "回放绝对容差 1e-4、相对容差 1e-5，官方 MAE 绝对差不超过 1e-4。初值使用严格相等。", "",
              "从[实验索引](../../../EXPERIMENT_INDEX.md)查 CPU2 正式路径。以下回执键均位于 "
              "xuancheng26/training_results_3s/registry/experiment_delivery/objects/键/verified.json。"
              "历史行保留 PosGen96 原回执。分频和联合原件在 audits/c1078_aligned/批次/products/report/all/代次，"
              "新增单模型在实验根下 audit/c1078_aligned/批次/代次。"]
    for old in study.state.get("superseded", []):
        if old["key"] == study.key and old["job"]["status"] == "ok":
            lines.extend(["", f"联合报告在复审后补充逐日和分组解读。前一代 {old['job']['generation']} 保留在 CPU2。"
                          "仅重新生成联合报告，沿用已验收的四次训练、回放、评分和分频配对。", ""])

    def receipt(loc):
        return Path(loc["receipt"]).parent.name

    table(lines,"频率|组|run ID|训练回执|单模型审计回执",[
        [f,NAMES[a],j["run_id"],receipt(j["training_receipt"]),
         receipt(qc["receipts"][j["key"]+"/archive"] if a == ALIGNED else j["previous"])]
        for f,s in summary.items() for a in GROUPS for j in [s["sources"][a]]])
    table(lines,"频率|三组配对代次|回执",[
        [f,Path(loc["path"]).name,receipt(loc)] for f in FREQ for loc in [qc["receipts"][f+"/all/compare"]]])
    lines += ["分频 paired.json、draws.csv、strata.csv、roads.csv 和角色目录保存全精度配对及逐日交集。"
              "input/index.csv 绑定日期、采样、窗口和目标时刻。单模型 replay 按角色、切分、采样保留 final、raw、真值和末步观测。"
              "训练 monitoring/representation_v1 保留初值、逐路来源、顺序摘要和快照。联合原件含调度、版本、失败、来源及 QC。"
              "入口为 bash MSTT/run_c1078_aligned.sh，首次 all，查询 status，恢复 resume，补交 retry，验收 verify。"]
