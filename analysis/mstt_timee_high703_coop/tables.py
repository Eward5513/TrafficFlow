"""Deterministic report tables. The Chinese interpretation is reviewed separately."""
from pathlib import Path

import numpy as np

from MSTT.coop.protocol import DAYS, SEEDS, opened, product, read, receipt, require
from .metrics import ARMS, COMPARISONS


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x,float):
        return f"{x:.8f}" if abs(x)>=1e-7 or x==0 else f"{x:.3g}"
    if isinstance(x,(list,tuple)):
        return " / ".join(fmt(v) for v in x)
    return str(x)


def draft(s):
    z = opened(s)
    sections = {k:read(product(s,name)/"stats.json") for k,name in (("验证","seal"),("测试","score"))}
    matched = read(product(s,"seal")/"matched.json")
    qc = read(product(s,"score")/"qc.json")
    out = []
    def heading(title):
        out.extend(["","## "+title,""])
    def table(names,rows):
        out.extend(["","| "+" | ".join(names.split())+" |","|"+"---|"*len(names.split())])
        for row in rows:
            require(len(row)==len(names.split()),(names,row))
            out.append("| "+" | ".join(fmt(x) for x in row)+" |")
        out.append("")
    def key(a,b,path):
        return a+"."+path+"-"+b+"."+path
    heading("方案、选轮与验证封存")
    out.append("T 为通用 TimeE，S 为从头训练的 High703。0 为同一对未更新的父模型。流入 MAE 的单位为辆／路／5 分钟，保留真零。正收益表示参照减候选。")
    out.append("两端均输入 12 片、1,406 路的标准化四状态、速度和计数。投影后和投影前各在责任路与四状态上求物理 MAE，后者乘 0.5。F 是分别投影后按同字段等权融合的高半损失。")
    out.append("验证按直接 EQ 全网投影后流入 MAE 选更新轮中最早的最低值，副选按本组总目标。回退列为含原点的选择，0 表示续训未改善。主副都保存同轮整对模型。")
    labels = dict(A="全路 T + 高半 S",B="冻结 T，只优化 F",C="低半 T 与 F 各半",D="A + F",E="A + F，F 内仅截断 T 两字段")
    table("组 目标 主轮 副轮 回退 验证EQ 验证末轮 完整a 四折a 高半折外MAE",[
        [g,labels.get(g,"两个原始端点"),*([z["selected"][g]["epochs"][k] for k in ("I","J")] if g!="0" else [0,0]),
         z["selected"][g]["fallback"] if g!="0" else 0,z["means"][g+".EQ.direct"],
         read(product(s,g+"_validation")/"training_history.json")[-1]["I"] if g!="0" else None,
         z["fits"][g]["full"]["t"],[z["fits"][g][day]["t"] for day in DAYS["validation"]],
         float(np.mean([z["fits"][g][day]["held"] for day in DAYS["validation"]]))] for g in ARMS])
    out.append("封存顺序为 "+" → ".join(z["ranking"])+"。"+z["reason"]+"。留日折按 22 至 25 日同步删除五次抽样，仅重估高半标量。测试沿用完整验证解。")
    out.append("时段种子、模型种子和训练抽样均为 42。每组训练 20 日，排除 4 月 9 日，验证 22–25 日，测试 26–30 日。每块 277 个槽位 × 1,406 路，共 7,789,240 个验证点和 9,736,550 个测试点。")
    out.append("卡尔曼沿用 c、K、λ 为 "+", ".join(map(str,z["kalman"]))+"。低半仅在 X=0 时应用原系数 "+str(z["beta"])+"。下界只对最终流入取 max(X,p)。直接预测无修正、取整或下界。")
    for split,tab in sections.items():
        heading(split+"全网结果")
        m = tab["summary"]
        out.append("均值及样本标准差来自 42–46 五个抽样。T 和 S 两列策略的高半分别只用 T、只用 S，所有策略低半均沿用 T。R2 已含卡尔曼。")
        table("组 策略 直接均值 直接SD 卡尔曼 卡尔曼SD R2 R2标准差 下界",[
            [g,label,*[m[g+"."+label+"."+stage][f] for stage in ("direct","K","R2") for f in ("mean","std")],
             m[g+"."+label+".floor"]["mean"]] for g in ARMS for label in ("T","S","EQ","FIX")])
        table("组 T全路 T低半 T高半 S高半 EQ高半 EQ直接五抽样 EQ修正收缩五抽样",[
            [g,m[g+".T.direct"]["mean"],m[g+".T.direct"]["slices"]["L"]["mae"],
             *[m[g+"."+label+".direct"]["slices"]["H"]["mae"] for label in ("T","S","EQ")],
             m[g+".EQ.direct"]["draws"],m[g+".EQ.R2"]["draws"]] for g in ARMS])
        heading(split+"配对稳定性")
        pairs = tab["pairs"]
        out.append("左侧字母是参照，右侧是候选。每日从早到晚，抽样按 42–46。胜平负用 1e−10 容差。删日范围同步移除该日五块。共享日期和真值，无法据此推断独立训练的统计显著性。")
        for path in ("EQ.direct","EQ.R2"):
            out.append("**"+path+"**")
            table("比较 均差 SD 降幅% 胜平负 每日差 抽样差 最差日/种子/差 删日范围",[
                [a+"−"+b,p["mean"],p["std"],p["relative"]*100,p["wins"],p["daily"],p["draws"],p["worst"],p["range"]]
                for a,b in COMPARISONS for p in [pairs[key(a,b,path)]]])
        table("组 FIX直接对0 FIX直接对A FIX收缩对0 FIX收缩对A 新EQ对旧FIX直接 新EQ对旧FIX收缩",[
            [g,*[pairs[key(a,g,"FIX."+st)]["mean"] if a!=g else 0 for st in ("direct","R2") for a in "0A"],
             *[pairs[f"0.FIX.{st}-{g}.EQ.{st}"]["mean"] for st in ("direct","R2")]] for g in "ABCDE"])
        heading(split+"高半互补与交叉替换")
        out.append("直接与修正各自使用同阶段端点。精度项为 a 乘两端 MAE 差，抵消为端点加权 MAE 减融合 MAE。高半不受 R2 影响。")
        table("组 阶段 T偏差 S偏差 残差相关 预测间距 同高 同低 夹真值 等端点 T尾90/99 S尾90/99 EQ精度/抵消 FIX精度/抵消",[
            [g,st,*[r[k] for k in ("Tbias","Sbias","corr","gap","over","under","bracket","equal","T_tail","S_tail")],
             *[[r[k]["precision"],r[k]["cancel"]] for k in ("EQ","FIX")]]
            for g in ARMS for st in ("direct","K") for r in [tab["endpoints"][g+"."+st]]])
        out.append("每格依次是全网、高半、低半。依赖值是更换后 T 下的新专家收益减原始 T 下的新专家收益。")
        table("组 阶段 T0S0 T0Si TiS0 TiSi 高半条件收益0 高半条件收益i 高半依赖",[
            [g,st,*[[r[c][k] for c in ("all","H","L")] for k in ("origin","newS","newT","both")],
             *[r["H"][k] for k in ("gain0","gainI","dependence")]] for g in "ABCDE"
            for st in ("direct","K","R2") for r in [tab["swaps"][g+"."+st]]])
    heading("逐块测试差值")
    paths = ("EQ.direct","EQ.R2")
    show = ("DE","AE","AD","BC","0A","0B","0C","0D","0E")
    out.append("每格为直接 EQ／EQ 加卡尔曼与 R2。列名按参照减候选。")
    table("日期 抽样 "+" ".join(a+"−"+b for a,b in show),[
          [day,seed,*[[pairs[key(a,b,path)]["blocks"][i][j] for path in paths] for a,b in show]]
          for i,day in enumerate(DAYS["test"]) for j,seed in enumerate(SEEDS)])
    heading("测试切片、尾部与反例")
    out.append("C3 小／大按 X 小于 5 或至少 5 区分。低半分真零、漏观和已观测，另报低半正真值与全网正真值。严重低估和大误差分别取低估或绝对误差至少 10 辆。贡献按实际点数占比计算，交叠行不累加。")
    table("组 切片 点数 直接MAE 偏差 对0贡献 对A贡献 严重低估率 大误差率 R2的MAE R2对0贡献",[
        [g,c,r["n"],r["mae"],r["bias"],*[m[a+".EQ.direct"]["slices"][c]["contribution"]-r["contribution"] for a in "0A"],
         r["severe"],r["large"],m[g+".EQ.R2"]["slices"][c]["mae"],
         m["0.EQ.R2"]["slices"][c]["contribution"]-m[g+".EQ.R2"]["slices"][c]["contribution"]]
        for g in ARMS for c,r in m[g+".EQ.direct"]["slices"].items() if c!="all"])
    table("参照−候选 路径 改善道路数 退化道路数 最差道路/收益 改善小时数 最差小时/收益",[
        [a+"−"+b,path,r["roads"]["improved"],r["roads"]["worse"],r["roads"]["worst"][0],
         r["hours"]["improved"],r["hours"]["worst"][0]]
        for a,b in COMPARISONS for path in paths for r in [pairs[key(a,b,path)]]])
    heading("流入约束与四状态守恒")
    out.append("测试按连续值逐点统计，缺口为全网平均正部。投影仅保证直接输出守恒，后三步只改流入，其他状态沿用同一直接预测。")
    table("组 路径 阶段 负值率 低于X比例 平均缺口 平均绝对残差 最大绝对残差",[
          [g,path,st,*m[g+"."+path+"."+st]["constraints"]] for g in ARMS for path in ("EQ","FIX")
          for st in ("direct","K","R2","floor")])
    out.append(f"原点 EQ 叠加卡尔曼与 R2 的逐点结果与前次切片推算相差 {qc['inferred_difference']:+.10f}。历史发布数复核的最大绝对差为 {max(map(abs,qc['reference'].values())):.3g}。")
    heading("优化日程和同轮验证")
    out.append("两端独立 AdamW，矩阵权重衰减 1e−4，分支单独裁剪至 5。FP32，未启用 AMP、TF32。训练批量 16，末批 4，评估 32。调度按轮初零基步进，预热前缀启用，余弦周期 5。")
    rows = {g:read(product(s,g+"_training")/"training_history.json") for g in "ABCDE"}
    table("轮 LR 累计更新 顺序摘要 A验证 B验证 C验证 D验证 E验证",[
          [i+1,f"{r['lr']:.12g}",r["updates"],r["order"][:12],*[rows[g][i]["I"] for g in "ABCDE"]]
          for i,r in enumerate(rows["A"])])
    table("轮 T的MAE(A/D/E) T相对距离(AE/AD/DE) T预测距离(AE/AD/DE) A通用配E专家/原E/平均距离/最大距离均值",[
          [i,[v["T"][g] for g in "ADE"],[v["parameters"][k]["relative"] for k in ("AE","AD","DE")],
           v.get("distance"),v.get("splice")] for i in range(11) for v in [matched[str(i)]]])
    heading("真实训练步梯度")
    out.append("每次均取当轮第一批。范数和冲突使用加权分项，冲突为两项都非零的坐标中异号比例。断开或缺少一项记作空缺。总梯度按真实反传与分项求和比较。")
    probes = {(g,e):read(product(s,g+"_validation")/f"probe_{e}.json") for g in "ABCDE" for e in (1,5,10)}
    table("组 轮 分支 总损失 裁前 裁后 初始相对位移 分项和相对差 独立范数 融合范数 融合/独立 余弦 冲突率",[
          [g,e,k,p["loss"]["loss"],p[k]["pre"],p[k]["post"],p[k]["relative_before"],p[k]["sum_check"]["relative"],
           *[r[a] for a in ("independent","fusion","ratio","cosine","conflict")]]
          for (g,e),p in probes.items() for k in "TS" if k in p for r in [p["modules"][k]["all"]]])
    table("组 轮 分支 模块 独立范数 融合范数 点积 余弦 冲突率",[
          [g,e,k,module,*[r[a] for a in ("independent","fusion","dot","cosine","conflict")]]
          for (g,e),p in probes.items() if g in "DE" for k in "TS"
          for module,r in p["modules"][k].items() if module!="all"])
    heading("来源、运行与交付")
    out.append(f"批次 `{s['batch']}`，代次 `{s['generation']}`，GPU4，分支 exp/mstt-functional-routing。远端与本地起点 `{s['base']}`，实现 `{s['revision']}`，末次执行 `{s['code']}`。")
    out.append(f"预留峰值 {s['peak']}，驱动观察峰值 {s['observed']}，锁竞争 {s['contention']} 次，首个实际用卡退出 {s['first_exit']['token']} 于 {s['first_exit']['ended']}，上限始终为三张。")
    table("任务 PID UUID 使用方式 驱动峰值MiB 开始 结束 状态",[
          [w["token"],w.get("pid"),w["gpu_uuid"],w["budget"]["kind"],w.get("driver_peak"),w["started"],
           w.get("ended"),w["status"]] for w in s["workers"].values() if w["gpu_uuid"]])
    out.append("父模型与对应正式目录、内部零基轮次、SHA-256 如下。完整类表、窗口摘要和历史来源见封存代次 inputs.json、sources.json。")
    for k,v in z["parents"].items():
        out.append(f"- {k} 取 `{v['path']}` 第 {v['epoch_zero_based']+1} 轮，内部 {v['epoch_zero_based']}，`{v['checkpoint']}`。")
    out.append("CPU2 路径均相对正式输出根。每份回执的 files 保存逐文件字节数和摘要。分组验证、测试与训练路径见[实验索引](../../../../EXPERIMENT_INDEX.md)。")
    table("对象 文件数 字节数 verified.json的对象键 回执SHA-256",[
          [name,rec["files"],rec["bytes"],Path(rec["receipt"]).parent.name,rec["sha256"]]
          for name in sorted(s["paths"]) for rec in [receipt(name)]])
    for name in ("seal","score","review"):
        out.append(f"- {name} 位于 `{s['paths'][name]}`。")
    return "\n".join(out).strip()+"\n"
