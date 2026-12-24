"""Per-frequency tables, equal-frequency contrasts and archive acceptance."""
import json
from pathlib import Path
import shutil

import numpy as np

import experiment_archive as ar
from MSTT.signed_projection_protocol import (ARMS, BATCH, FREQ, OPS, NEW, PLAN, SEEDS, graph,
                                           joint, product, read, receipt, require, seal, write)

from .score import STATES, READOUTS, pairs


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x,(float,np.floating)):
        return f"{x:.7f}" if abs(x)>=.00001 or x==0 else f"{x:.4g}"
    if isinstance(x,(tuple,list,np.ndarray)):
        return " / ".join(map(fmt,x))
    return str(x)


def table(out,header,rows):
    out.extend(["","| "+" | ".join(header.split())+" |","|"+"---|"*len(header.split())])
    for row in rows:
        out.append("| "+" | ".join(map(fmt,row))+" |")
    out.append("")


def rate(x,n):
    return x/n if n else None


def grads(out,models):
    out += ["## 训练更新与探针","",
            "轮次从 1 计。早、中、晚分别是 1–10、11–90、91–100。各比值按同一步计算，分母为零记缺失。"
            "分位按最小、P05、P50、P95、最大排列。冲突率以两个梯度范数均非零的步为分母。",
            "A 关闭辅助监督。pre、main、aux 分别指 MLP 裁剪前主梯度、裁剪后主梯度和实际辅助梯度。"
            "更新量为这四个参数张量拼接后的 AdamW 位移范数。合成梯度不做二次裁剪。"]
    groups = [(a,k,v) for a in NEW for k,v in models[a]["training"]["stats"].items()]
    table(out,"组 分段 步数 裁剪率 合成全局>5 零pre 零main 零aux 零aux率 冲突步 冲突率",
          [(a,k,v["n"],rate(v["clipped"],v["n"]),v["over5"],v["zero_pre"],v["zero_main"],v.get("zero_aux"),
            rate(v["zero_aux"],v["n"]) if a!="A" else None,v.get("conflicts"),v.get("conflict_rate"))
           for a,k,v in groups])
    table(out,"组 分段 统计量 有效步 均值 分位 >1/>10/>20比例",
          [(a,k,name,s["n"],s["mean"],s["q"],s.get("over"))
           for a,k,v in groups for name,s in v.items()
           if name in ("ratio_pre","ratio_main","cosine","mlp_pre","mlp_main","mlp_aux","update","global_combined",
                       "mlp_combined","aux_loss","residual_mean","residual_max","wrong","weight_sd","allocation","clip")])
    table(out,"组 轮次 主损失 辅助 有效点 裁剪因子 主反传L2 裁后L2 w偏导L2 u偏导L2 注入差L2 合成差L2 非MLP最大差 位移",
          [(a,p["epoch"]+1,p["main"],p["aux"],p["valid"],p["scale"],p["backward"]["l2"],p["clipped"]["l2"],
            *[p.get("derivatives",{}).get(k,{}).get("l2") for k in ("weight","logits")],p["delta"]["l2"],
            p["combined"]["l2"],max(g["maximum"] for g in p["isolation"].values()),p["update"])
           for a in NEW for p in models[a]["training"]["probes"]])
    table(out,"组 训练权重和最大偏差 物理回放最大差 守恒最大偏差 守恒逐步P99最大值 每步错向项均值",
          [(a,*[v[k]["q"][-1] for k in ("sum_max","replay_max","post_max","post_p99")],v["wrong"]["mean"])
           for a,k,v in groups if k=="all"])
    out += ["每轮 347 次更新含 4 样本尾批，逐轮明细在冻结代次 gradients_组.json。"
            "同频四组初始参数、首批键、原始输出、均分权重、主损失和 100 轮采样顺序与随机状态摘要一致。"
            "每轮保留 4 月 3 日 12 个、17 日 2 个训练真值偏差，验证与测试真值残差均为零。",""]


def directions(out,models):
    rows = [(a,s,models[a]["channels"][s]) for s in STATES for a in ARMS]
    out += ["### 权重与实际车辆数","",
            "四通道依次为 I 流入、O 流出、N0 期初、N1 期末。比例用 0 到 1 表示，分位为 P05、P25、P50、P75、P95、P99。"
            "近零取绝对值不超过 0.0001。负交通量统计给出比例、条件平均幅度和最大幅度。"]
    table(out,"组 态 负权重率 >1率 近零率 均值 标准差 分位 最小 最大 raw负值 原生负值 平均绝对修正",
          [(a,s,*[v[k]/v["n"] for k in ("negative","above_one","near_zero")],
            *[v["weights"][k] for k in ("mean","sd","q","min","max")],
            *[[v[name][k] for k in ("rate","mean","max")] for name in ("raw_negative","native_negative")],
            v["allocation"]["mean"]) for a,s,v in rows])
    table(out,"组 四项非负率 量 均值 标准差 分位 最大 最大点采样/日期/槽/道路",
          [(a,d["nonnegative"],name,v["mean"],v["sd"],v["q"],v["max"],
            [v["case"][k] for k in ("seed","day","slot","road")])
           for a in ARMS for d in [models[a]["diagnostics"]]
           for name in ("L1","Linf","allocation","residual","negative_count_magnitude","cancellation") for v in [d[name]]])
    out += ["L1 为绝对权重和，Linf 为最大绝对权重。allocation 为实际四通道绝对修正量之和，residual 为投影前绝对残差。"
            "cancellation 为绝对修正量之和减去绝对残差。negative_count_magnitude 为单点最大负交通量幅度。",
            "### 方向与幅度","",
            "d 为真值减 raw，位移为原生预测减 raw。需修取 d 非零，移动分母限定在需修且位移非零的点。"
            "同反向由乘积严格正负判断。微移为 0 到 0.0001 辆，左开右闭，包含原对点。"]
    table(out,"组 态 需修 移动 同/反/未动数 需修中同/反/未动率 移动中同/反率 反向车辆总量 每点反向量 微移/同/反数 原对数 原对移动率 原对代价",
          [(a,s,v["needed"],v["moved"],[v[k] for k in ("same","opposite","still")],
            [rate(v[k],v["needed"]) for k in ("same","opposite","still")],
            [rate(v[k],v["moved"]) for k in ("same","opposite")],v["reverse_vehicles"],v["reverse_vehicles"]/v["n"],
            [v[k] for k in ("tiny_moved","tiny_same","tiny_reverse")],v["correct"],
            rate(v["ledger"]["correct_moved"]["n"],v["correct"]),v["ledger"]["correct_moved"]["damage"])
           for a,s,v in rows])
    out += ["### 非负区间的逐通道界","",
            "旧界为固定 raw 下真值到 [min(0,rs),max(0,rs)] 修正区间的距离均值。真值需求反向才算需要负权重。"
            "识别率分母为需要负权重的点，误用率分母为所有实际负权重。突破要求原生绝对误差至少比该界低 1e−8 辆，"
            "并分别要求方向相反且权重负、同向超预算且权重大于 1。四个单通道下界未必同时可达。"]
    table(out,"组 态 需负 实负 命中 识别率 误用率 旧界MAE 负权重突破数/辆 >1突破数/辆",
          [(a,s,v["need_negative"],v["negative"],v["detected"],rate(v["detected"],v["need_negative"]),
            rate(v["misused"],v["negative"]),v["old_bound"],
            *[[v[k]["n"],v[k]["vehicles"]] for k in ("beat_negative","beat_large")]) for a,s,v in rows])
    out += ["### 收益总账","",
            "真值与到达、过冲持平的相等容差为 1e−8 辆。收益始终用未舍入的 raw 绝对误差减原生绝对误差。"
            "正数代表改善，获益、损害均列正的车辆数。全量贡献之和等于 raw MAE 减原生 MAE。"]
    labels = ("同向未到","到达","越过仍改善","越过持平","过冲恶化","反向","需修未动","原对被改","原对未动")
    table(out,"组 态 类别 点数 占全量 条件平均收益 总获益 总损害 全量贡献",
          [(a,s,label,cell["n"],cell["fraction"],cell["mean"],cell["benefit"],cell["damage"],cell["contribution"])
           for a,s,v in rows for label,cell in zip(labels,v["ledger"].values())])
    table(out,"组 态 严格改善点 严格恶化点 总获益 总损害 净贡献",
          [(a,s,v["strict_positive"],v["strict_negative"],v["positive_vehicles"],v["negative_vehicles"],v["gain"])
           for a,s,v in rows])
    out += ["### 同键与自身分层","",
            "共同分层固定 E0 的 raw 和残差，自身分层使用各模型自己的值。残差分档用绝对值，非零档右闭。"
            "残差为零单列，其他点分为需求反向、同向超预算、可达。单元格为点数、原生 MAE、投影带来的全量净贡献。"]
    for group_name,desc in (("common","共同"),("own","自身")):
        for key,labels in (("reach",("反向","超预算","可达","零残差")),
                           ("bands",("≤1e−4","至1e−3","至1e−2","至0.1","至1",">1","零"))):
            table(out,desc+"分层 态 E0 A B C D",
                  [(label,s,*[[models[a]["channels"][s][group_name][key][i][k] for k in ("n","mae","contribution")]
                              for a in ARMS]) for s in STATES for i,label in enumerate(labels)])
    out += ["流入按 E0 固定类别与绝对残差交叉分层，其余通道交叉表及自身交叉表保存在评分代次。"]
    table(out,"E0需求 残差 E0 A B C D",
          [(c,b,*[[models[a]["channels"]["I"]["common"]["joint"][i*7+j][k] for k in ("n","mae","contribution")]
                   for a in ARMS]) for i,c in enumerate(("反向","超预算","可达","零残差"))
           for j,b in enumerate(("≤1e−4","至1e−3","至1e−2","至0.1","至1",">1","零"))
           if models["E0"]["channels"]["I"]["common"]["joint"][i*7+j]["n"]])


def appendix(result,pin):
    f = result["frequency"]
    locks = result["frozen"]["models"]
    fit = result["lock"]
    out = [f"# {f} 渗透率周期的配对结果","",f"[返回总报告](../REPORT.md) · {BATCH}","",
           "单位为辆/5 分钟。每个模型只训练一次。五个采样取等权均值。所有轮次从 1 计，主轮按验证原生流入 MAE 选取。"
           "A 自由分配，B 单侧线性，C 单侧车辆数平方，D 单侧权重平方乘绝对残差。H 仅提供前 11 片历史。",
           "",f"评分原件 `{pin['path']}`，回执 `{pin['receipt']}`。",
           "",f"冻结原件 `{result['frozen']['archive']['path']}`。"]
    table(out,"模型 主轮 副轮 主SHA256 副SHA256 末轮SHA256 训练秒 峰值MB",
          [(a,m["epoch"]+1,m["loss_epoch"]+1,m["sha"],m["loss_sha"],m["last"],m["seconds"],m["peak"])
           for a,m in locks.items()])
    out += [f"校准固定 c={fit['c']:.12f}，训练充分统计量 Y 与 X 为 {fit['train_totals_Y_X']}。"
            f"FP64 封存时间为 Unix 秒 {fit['timestamp']}。边界标志依次为 a=0、a=1、b=0、b=8a。"]
    table(out,"组 a b K 验证MAE 求解间隙 边界",
          [(a,v["alpha"],v["beta"],v["K"],v["objective"],v["gap"],v["boundary"]) for a,v in fit["cells"].items()])
    for split,label in (("validation","验证"),("test","测试")):
        panel = result[split]
        models = panel["models"]
        out += [f"## {label} · 每模型 {panel['n']:,} 点","",
                "U 原生，R 投影前，Q 均分，softmax 为同一 logits 回放。F 迁移 E0 系数，V 各自拟合，二者只改流入。"
                "流入 RMSE 取全点，副轮另列五采样 RMSE 均值。守恒统计为绝对残差，超差阈值 0.0001。"]
        table(out,"组 读出 流入/流出/期初/期末MAE 流入RMSE 四态MAE 流入采样SD 守恒均值/P99/最大/超差数",
              [(a,name,v["mae"],v["rmse"],v["four"],v["inflow"]["sd"],
                [v["residual"][k] for k in ("mean","p99","maximum","over")])
               for a,m in models.items() for name,v in m["readouts"].items()])
        table(out,"组 副轮流入/流出/期初/期末MAE 副轮四态MAE 副轮RMSE 副轮逐采样流入 末轮逐采样流入 末轮逐采样四态",
              [(a,[np.mean(v) for v in list(m["secondary"].values())[:4]],np.mean(m["secondary"]["mae"]),
                np.mean(m["secondary"]["inflow_rmse"]),m["secondary"]["inflow_mae"],
                *[m["readouts"]["last"][k]["seeds"] if "last" in m["readouts"] else None for k in ("inflow","states")])
               for a,m in models.items()])
        out += ["缺末轮原件的历史 E0 记为 —。采样按 42–46，日期依次为验证 4 月 22–25 日或测试 26–30 日。"
                "four 为 U 四态，F4 和 V4 是对应校准后四态。"]
        table(out,"组 读出 均值 采样SD 逐采样 逐日",
              [(a,k,v["mean"],v["sd"],v["seeds"],v["days"]) for a,m in models.items()
               for k,v in m["series"].items() if k in ("U","F","V","four","F4","V4")])
        out += ["候选减参考，负数表示改善。相对差以参考为分母，胜平负按未舍入差计算。"]
        table(out,"配对 读出 绝对差 相对差% 逐采样差 采样胜/平/负 逐日差 日期胜/平/负",
              [(k,t,v["mean"],v["mean_pct"],v["seeds"],v["seeds_wins"],v["days"],v["days_wins"])
               for k,pair in panel["pairs"].items() for t,v in pair.items() if t in ("U","F","V","four","F4","V4")])
        table(out,"组 F−U F−U% V−U V−U% 四态F−U 四态V−U",
              [(a,*[m["calibration"][v][k] for v in ("F","V") for k in ("mean","mean_pct")],
                *[m["series"][v]["mean"]-m["series"]["four"]["mean"] for v in ("F4","V4")])
               for a,m in models.items()])
        table(out,"配对 流入差R/差(Q−R)/差(U−Q)/差U 四态差R/差(Q−R)/差(U−Q)/差U",
              [(k,pair["decomp"],pair["decomp4"]) for k,pair in panel["pairs"].items()])
        directions(out,models)
        out += ["### 同键重建质检","","每行按 42–46 采样分别列出均值、P99、最大、超差数。"
                "sum、replay、native、algebra 依次检查权重和、FP32 回放、原生物理守恒与 FP64 等式。"]
        checks = {a:read(Path(folder)/"qc.json")["metrics"] for a,folder in panel["source"]["dirs"].items()}
        table(out,"组 量 42 43 44 45 46",
              [(a,k,*[[measures[f"{a}_{s}"]["qc"][k][v] for v in ("mean","p99","maximum","over")] for s in SEEDS])
               for a,measures in checks.items() for k in ("sum","replay","native","algebra")])
    grads(out,locks)
    return "\n".join(out)+"\n"


def aggregate(results,split):
    models = {}
    for a in ARMS:
        series = {}
        for k in READOUTS:
            values = [results[f][split]["models"][a]["series"][k] for f in FREQ]
            series[k] = {field:np.mean([v[field] for v in values],axis=0).tolist()
                         for field in ("mean","matrix","seeds","days")}
        models[a] = dict(series=series)
    return dict(models=models,pairs=pairs(models))


def summary(batch,key,req):
    path = joint(req)
    pins = {f:product("score",f)["archive"] for f in FREQ}
    results = {f:read(ar.verify(p)/"scores.json") for f,p in pins.items()}
    for f,r in results.items():
        require(r["frequency"]==f and len(r["lock"]["cells"])==5 and
                all(len(r[s]["pairs"])==10 for s in ("validation","test")),f)
        folder = path/f
        folder.mkdir()
        (folder/"FULL_REPORT.md").write_text(appendix(r,pins[f]),encoding="utf-8")
    result = {s:aggregate(results,s) for s in ("validation","test")}
    ref = result["test"]["models"]["E0"]["series"]
    require(abs(ref["U"]["mean"]-2.4118918)<1e-6 and abs(ref["V"]["mean"]-2.3757505)<1e-6,ref)
    write(path/"summary.json",dict(**result,pins=pins,request=req))
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    return dict(archive=seal(path,jobs,"四频等权和逐日逐采样配对完成，待人工复核正文"))


def acceptance():
    nodes = graph()
    records,objects = {},{}
    for n,parents in nodes.items():
        if n == ("deliver","all") and (not receipt(*n).exists() or (OPS/"active/deliver/all.json").exists()):
            continue
        row = read(receipt(*n))
        folder = Path(row["folder"])
        finish = read(folder/"exit.json")
        require(row["batch_sha"] == ar.sha(PLAN) and finish["exit_code"] == row["exit_code"] and
                (finish["exit_code"]==0 or (finish["adopted"] and finish["exit_code"] is None))
                and row["parents"] == {"/".join(p):records["/".join(p)]["sha256"] for p in parents}
                and read(folder/"handshake.json")["pid"] == row["pid"] and not (folder/"failure.json").exists(),n)
        records["/".join(n)] = row
        result = product(*n)
        checks = list(result.get("archives",[]))
        if "archive" in result:
            checks.append(result["archive"])
        if n[0]=="freeze":
            checks.extend(result["models"][a]["archive"] for a in ("E0","H"))
        for obj in checks:
            root = ar.verify(obj)
            files = read(ar.cpu_root()/obj["receipt"])["files"]
            require(len(files)==obj["files"] and sum(v["bytes"] for v in files.values())==obj["bytes"],root)
            objects[obj["path"]] = obj
    events = [json.loads(line) for line in (OPS/"dispatch.jsonl").read_text().splitlines()]
    peak = max(len(e.get("occupied",[])) for e in events)
    require(all(e["batch"] == BATCH for e in events),peak)
    return dict(records=records, objects=objects, peak=peak,
                contention=sum(e["event"]=="contention" for e in events),
                busy=sum(e["event"]=="busy" for e in events), events=len(events))


def deliver(batch,key,req):
    path = joint(req)
    write(path/"acceptance.json",acceptance())
    for name in ("batch.json","dispatch.jsonl","controller.log"):
        if (OPS/name).exists():
            shutil.copyfile(OPS/name,path/name)
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    return dict(archive=seal(path,jobs,"训练与分频原件逐文件回读通过，待人工研究结论"))
