"""Markdown only. Scientific interpretation is reviewed separately before publication."""
from datetime import datetime
import hashlib
import os
from pathlib import Path

import numpy as np
import experiment_archive as ar
import experiment_delivery as ed
import experiment_index as idx
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import DAYS, SEEDS, FREQ
from MSTT.fjs.protocol import GROUPS, JOBS, MODULE, checked, ctl, name, note, opened, product, receipt


def fmt(x):
    if isinstance(x,(list,tuple,np.ndarray)):
        return " / ".join(map(fmt,x))
    if isinstance(x,float):
        return f"{x:.12f}" if abs(x)>1e-10 or x==0 else f"{x:.4e}"
    return "—" if x is None else str(x)


def table(title,cols,rows):
    header = cols.split()
    def row(v):
        return "| "+" | ".join(map(fmt,v))+" |"
    return ["","## "+title,"",row(header),row(["---"]*len(header)),*map(row,rows)]


def early(s,freeze):
    by_stage = {}
    for f in FREQ:
        for g in GROUPS:
            info = checked(s,name(f,g)+"-validation","evidence.json")
            for target,data in info.items():
                by_stage.setdefault((g,target),{})[f] = data
    result = ["","## 验证排名在首轮内如何变化","",
              "每个位置按四频等权 MAE 从小到大排列。选轮列用各频事先锁定的更新轮。"
              "逐层法的 Q 起点已采用对应的 P 主轮，因此只在相同目标内比较。"]
    for target in ("P","Q"):
        groups = [g for g in GROUPS if (g,target) in by_stage]
        stages = []
        for i,label in enumerate([0,10,25,50,100,200,347,"选轮",3470]):
            scores = {}
            for g in groups:
                values = by_stage[g,target]
                def mae(f):
                    if label=="选轮":
                        return freeze["selected"][f]["training"][g][target]["mae"]
                    return values[f]["rows"][i if label!=3470 else -1]["val"]["mae"]
                scores[g] = np.mean([mae(f) for f in FREQ])
            stages.append([label,*scores.values(),"、".join(sorted(groups,key=scores.get))])
        result += table(target+" 的首轮诊断","步 "+" ".join(groups)+" 排名",stages)
    costs = []
    for (g,target),values in by_stage.items():
        roles = "HL" if g in JOBS and (target=="P" or g!="J3") else ""
        weak = [sum(epoch["weak"][k] for row in values.values() for epoch in row["logs"]) for k in "HL"]
        norms = [np.mean([e["norm"][k] for row in values.values() for e in row["logs"]]) for k in roles]
        secs = [values[f]["rows"][-1]["seconds"] for f in FREQ]
        costs.append([g,target,"GPU" if roles else "CPU",secs,sum(secs),weak,norms or None])
    result += table("四频阶段成本与有效权重","方法 目标 设备 各频秒数 合计秒数 权重低于0.01步数H/L 平均裁前范数H/L",costs)
    result += ["","秒数从阶段初始化完成计至第十轮验证，含首轮探针。选中后的固定回放和发布另计。"
               "有效权重在 P 阶段取 α，在 Q 阶段取 (1−λ)α。各阶段四频合计 13,880 步。"]
    return result


def attribution(path,review,label,core):
    """Report contributions to network MAE and check the hourly axis against that total."""
    metrics = review["metrics"]
    parts = ("zero","miss","seen")
    def change(l,r):
        a,b = metrics[l],metrics[r]
        delta = a["U"]["mae"]-b["U"]["mae"]
        contributions = [a[k]["contribution"]-b[k]["contribution"] for k in parts]
        require(abs(sum(contributions)-delta)<1e-10,(l,r))
        return [delta,*contributions,a["positive"]["contribution"]-b["positive"]["contribution"]]
    rows = []
    for pair in review["pairs"]:
        methods,kind = pair.rsplit("_",1)
        left,right = (m+"_"+kind for m in methods.split("-"))
        if left in metrics and right in metrics:
            rows.append([pair,*change(left,right)])
    for m in core:
        rows.append([m+" Q−R2",*change(m+"_Q",m+"_R2")])
    body = table(label+"全网误差的分区贡献","左减右 全网 真零 漏观有车 已观测有车 全部有车",rows)
    body += ["","每格为该分区的绝对误差差额除以全网点数。前三个分区互斥，全部有车为后两个分区之和。"
             "正值表示右侧改善。真值只用于诊断。"]
    body += table(label+"专家责任区的独立表现","专家 MAE 对原专家平均绝对漂移 预测均值 标准差 负值率",(
        [k,v["mae"],v["drift"],v["average"],v["std"],v["negative"]]
        for k,v in review["branches"].items()))
    for kind in ("Q","R2"):
        hours = {}
        for m in core:
            key = m+"_"+kind
            with np.load(path/"axes"/(key+".npz")) as axes:
                a = axes["hours"]
            require(a.shape==(24,7) and (a[:,0]>0).all() and a[:,0].sum()==review["n"] and
                    abs(a[:,2].sum()/review["n"]-metrics[key]["U"]["mae"])<1e-10,key)
            hours[m] = a[:,2]/a[:,0]
        body += table(label+"分小时 "+kind+" 条件 MAE","小时 "+" ".join(core),(
            [h,*[hours[m][h] for m in core]] for h in range(24)))
    body += ["","从每日第 11 槽开始，0 时只有一个目标槽。逐小时条件 MAE 需按实际点数加权。"]
    return body


def appendix(s,f,z,core):
    body = [f"# {f} · 四分支融合审计","",f"[四频报告](../REPORT.md) · 批次 {s['batch']}",
            "", "日期均为 2023 年 4 月。MAE 单位为辆／路／5 分钟，每格 389,462 点。按列等权计算五抽样均值。"]
    ref = z["ref"]
    ident = checked(s,name(f,"reuse"),"inputs.json")
    body += table("只读复用的原始主轮","分支 运行 轮 权重SHA256",(
        [k,v["run"],v["epoch_zero_based"]+1,v["checkpoint"]] for k,v in ident["parents"].items()))
    train = checked(s,name(f,"reuse"),"train.json")
    body += ["",f"训练期漏观比例为 {train['numerator']:.0f} / {train['denominator']:.0f} = {ref['c']:.16g}。"
             f"低半未观测点的 R2 系数为 {ref['historical']['beta']}。原 T 版本由配置和时间线推断。",
             "原始四态顺序为流入、流出、期初和期末。倒数第二轴的 0 为投影后 final，1 为投影前 raw。"]
    trajectories,choices,probes,drifts = [],[],[],[]
    for g in GROUPS:
        info = checked(s,name(f,g)+"-validation","evidence.json")
        for target in s["plan"]["methods"][g]:
            sel = z["training"][g][target]
            rows = info[target]["rows"]
            stage = g+" "+target
            choices.append([stage,sel["first"],sel["epoch"],sel["fallback"]//347,sel["mae"],
                            rows[0]["val"]["mae"]-sel["mae"],rows[6]["val"]["mae"]-sel["mae"],
                            rows[-1]["val"]["mae"],rows[-1]["seconds"]])
            for row in rows:
                h,l,k,a = row["coef"]
                p = target=="P"
                v = row["val"]
                train_eval = row["train_eval"]
                if sel["replay"] and row["step"]==sel["step"]:
                    train_eval = sel["train_mae"]
                trajectories.append([stage,row["step"],row["online"],train_eval,v["mae"],v["low"],v["high"],
                                     [h,l] if p else [h,l,k,a],[h,l] if p else [(1-a)*h,(1-a)*l,a*k],
                                     list(row["clips"].values()) or None,row["boundaries"],row["seconds"]])
                if "movement" in row:
                    for branch in "HL":
                        drifts.append([stage,row["step"],branch,row[branch]["mae"],row[branch]["drift"],
                                       *[row["movement"][branch][t] for t in ("all","head","attention","FFN","projection")]])
            for r in info[target]["probes"]:
                for branch,v in r["branches"].items():
                    proof = v["probe"]
                    probes.append([stage,r["step"],branch,r["check"]["max"],proof["input"]["max"],
                                   max(x["max"] for x in proof["points"].values()),proof["outside"],
                                   proof["zeros"],v.get("norm"),proof.get("post"),
                                   [proof["modules"][k] for k in ("head","attention","FFN","projection")]
                                   if proof.get("modules") else None])
    body += table("阶段选轮与增益","阶段 首轮最低步 主轮 含零回退轮 主轮验证 零步减主轮 首轮末减主轮 末轮验证 秒",choices)
    body += table("封存参数与有效权重","方法 αH αL K λ 有效H 有效L λK",(
        [m,h,l,k,a,(1-a)*h,(1-a)*l,a*k] for m in core for h,l,k,a in [z["params"][m]]))
    body += ["","两半各在自己的道路上混合。λ 为 0 时 K 不可辨识，λ 为 1 时两个 α 不可辨识。"]
    body += ["","第一层 P 与最终 Q 分别排序。在线训练为当轮至该步按实际样本数加权的批均值。"
             "固定回放关闭 dropout。参数按 αH、αL、K、λ 排列，P 阶段后两者不参与。"
             "裁剪按 H、L，触边按活跃标量次序统计当轮累计次数。"]
    body += table("首轮探针与十轮轨迹","阶段 步 在线训练 固定回放 验证 低半 高半 参数 有效H/L/λK 裁剪 触边 秒",trajectories)
    body += table("真实批次梯度复核","阶段 步 角色 标量累计差 输出梯度差 逐点差 区外非零 零残差 裁前范数 裁后范数 头/注意力/FFN/投影",probes)
    body += table("专家变化","阶段 步 角色 责任区MAE 预测绝对漂移 参数位移 头 注意力 FFN 投影",drifts)
    first = checked(s,name(f,"J1")+"-validation","evidence.json")["Q"]["probes"][0]
    body += table("J1 首批按旧 A 算式及旧参数旁路重放","分支 P摘要相等 Q摘要相等 旧A记录 旁路复算 中性实训",(
        [k,p["old_A_P"],p["old_A_Q"],p["old_A_recorded"],p["old_A_loss"],2*v["loss"]]
        for k,v in first["branches"].items() for p in [v["probe"]]))
    body += ["","此处为各责任半路的平均绝对误差。独立旁路不参与反传。旧 A 在训练批上算 T、R，"
             "本批复用 eval 缓存。摘要不等时只作历史参照。"]
    sol = checked(s,name(f,"solve"),"certified.json")
    body += table("全量及留日解的独立证书","拟合或留出 方法 αH/αL/K/λ P Q 下界 gap 参数还原误差 约束违反 秒",(
        [fold,m,v["coef"],v["review"].get("P",v.get("P")),v["mae"],v["review"]["lower"],v["review"]["gap"],
         v["review"]["identity"],v["review"]["violation"],v["seconds"]]
        for fold,r in sol["solutions"].items() for m in ("S1","S2","S3") for v in [r[m]]))
    body += table("验证标定的同步留日折外误差","方法 全验证拟合 留22 留23 留24 留25 折外均值",(
        [m,z["scores"][m+"_val"],*[np.mean(sol["held"][day][m]["blocks"]) for day in ("22","23","24","25")],
         z["oof"][m]] for m in ("S1","S2","S3")))
    body += table("冻结模型训练目标与直接解之差","方法 对照 首轮 末轮 所选轮",(
        [g,v["comparison"],v["full"]["347"],v["full"]["3470"],v["full"][str(v["selected"])]]
        for g,v in z["stats"].items()))
    v = z["stats"]["F3"]
    body += ["",f"F3 锁定本组 P 后，第二层训练最优值为 {fmt(v['fixed']['mae'])}，主轮差 {fmt(v['gap'][str(v['selected'])])}。"]
    body += table("逐层 F3 的训练集优化差","阶段 首轮 末轮 主轮",(
        [stage,a["347"],a["3470"],a[str(z["training"]["F3"][stage]["step"])]]
        for stage,a in (("P",v["P"]),("Q",v["gap"]))))
    body += table("第一层分半标定","拟合或留出 责任半 α P误差 左端点 右端点 零方向点 gap",(
        [key,k,v["t"],v["mae"],v["left"],v["right"],v["n"]-v["used"],v["gap"]]
        for key,r in sol["solutions"].items() for k,v in zip("HL",r["S2"]["halves"])))
    for split,label in (("validation","验证"),("test","测试")):
        path = product(s,name(f,"review"))/split
        review = read(path/"review.json")
        with np.load(path/"blocks.npz") as data:
            b = {k:data[k] for k in data.files}
        body += table(label+"的五抽样均值与样本标准差","方法 口径 42 43 44 45 46 均值 样本标准差",(
            [m,k,*a,a.mean(),a.std(ddof=1)] for m in core for k in ("Q","R2") for a in [b[m+"_"+k].mean(0)]))
        for k in ("Q","R2"):
            body += table(label+"逐块 "+("Q＋R2" if k=="R2" else "Q"),"日期 抽样 "+" ".join(core),(
                [date[-2:],seed,*[b[m+"_"+k][i,j] for m in core]]
                for i,date in enumerate(DAYS[split]) for j,seed in enumerate(SEEDS)))
        body += table(label+"主对照和道路变化","左减右 左 右 差 相对% 胜平负 最差日/抽样/差 道路改善/平/退化",(
            [k,v["left"],v["right"],v["mean"],100*v["relative"],v["count"],v["worst"],v.get("roads")]
            for k,v in review["pairs"].items()))
        body += attribution(path,review,label,core)
        body += table(label+"换回原专家及中性参数的代价","干预 干预减主轮P 干预减主轮Q 干预减主轮R2",(
            [m,*[b[m+"_"+k].mean()-b[m[:2]+"_"+k].mean() for k in ("P","Q","R2")]]
            for m in review["quality"] if m.startswith("J") and "_" in m))
        body += table(label+"尾部与累计偏差","方法 RMSE 累计偏差 P90/P99 绝对误差≥10 高估 低估",(
            [k,v["rmse"],v["volume"],v["tail"],v["big10"],v["over"],v["under"]]
            for k,r in review["metrics"].items() for v in [r["U"]]))
        body += table(label+"探索性分层","方法 分层 点数 MAE 偏差 全网贡献",(
            [k,t,v["n"],v["mae"],v["bias"],v["contribution"]] for k,r in review["metrics"].items()
            for t,v in r.items()))
        body += table(label+"低半抵消","专家与分层 点数 T均值 L均值 L负值率 异号率 等权抵消量",(
            [k,*[v[a] for a in ("n","T","L","negative","opposite","cancellation")]] for k,v in review["cancel"].items()))
        body += table(label+"守恒与下界","分支或方法 输出 负值率 低于观测 平均缺口 平均绝对残差 最大绝对残差",(
            [m,k,v["negative"],v["below"],v["gap"],v["mean"],v["maximum"]]
            for m,r in review["physics"].items() for k,v in r.items()))
    return body


def pages(s,review):
    freeze = opened(s)
    both = checked(s,"summary","summary.json")
    core = [*GROUPS,*s["plan"]["direct"]]
    controls = ["T","P_equal","3_old","3_alpha","0_cal","A","A_cal"]
    body = ["# 四频融合的训练与直接求解","",f"GPU1 · {s['batch']} · 测试 MAE，辆／路／5 分钟。各频等权，全部日期保留。"]
    for suffix in ("Q","R2"):
        body += table("连续 Q" if suffix=="Q" else "连续 Q＋R2","方法 30min 1h 2h day 平均",(
            [m,*row["values"],row["mean"]] for m in core+controls for row in [both["test"]["table"][m+"_"+suffix]]))
    body += ["",review,""," · ".join(f"[{f} 证据附表]({f}/REPORT.md)" for f in FREQ)]
    body += early(s,freeze)
    body += table("开测前的四频等权排名","方案 30min 1h 2h day 平均 验证标定折外",(
        [m,*[freeze["selected"][f]["scores"][m] for f in FREQ],freeze["means"][m],
         np.mean([v["oof"][m[:2]] for v in freeze["selected"].values()]) if m.endswith("_val") else None]
        for m in freeze["rank"]))
    for split,label in (("validation","验证"),("test","测试")):
        body += table(label+"主对照，正值表示右侧改善","比较 左 右 左减右 相对% 各频差 逐块胜平负 合频胜平负 最差块",(
            [k,v["left"],v["right"],v["mean"],100*v["relative"],v["freq"],v["all_blocks"],v["count"],v["worst_block"]]
            for k,v in both[split]["pairs"].items()))
        body += table(label+"同步删除和抽样敏感性","比较 每日差 抽样差 样本标准差 删一日范围 删一频范围 删28 删28和29",(
            [k,v["days"],v["draws"],v["delta_std"],v["span"],[min(v["omit"]),max(v["omit"])],
             v.get("drop28"),v.get("drop2829")] for k,v in both[split]["pairs"].items()))
    body += table("测试校正与约束诊断","方案 P Q Q＋R2 max(X,Q) max(X,R2) P减Q Q减R2",(
        [m,*v,v[0]-v[1],v[1]-v[2]] for m in core for v in [[both["test"]["table"][m+"_"+k]["mean"]
                                                              for k in s["plan"]["post"]]]))
    gpu,cpu = 0.,0.
    events = []
    for w in s["workers"].values():
        runtime = (datetime.fromisoformat(w["ended"])-datetime.fromisoformat(w["started"])).total_seconds()
        if w["gpu_uuid"]:
            gpu += runtime
        cpu += (w.get("receipt") or {}).get("cpu_seconds",0)
        if w["status"]!="done":
            events.append(w["token"]+" "+w["status"])
    body += ["","## 执行与原件","",f"启动基线 {s['base']}。实现 {s['revision']}。末次执行 {s['code']}。",
             f"任务 {len(s['done'])}/{len(s['graph'])}。12 个专家阶段共 41,640 步，20 个纯标量阶段共 69,400 步。"
             f"每阶段 10 轮，每轮 346 个满批和 4 窗尾批。GPU 工作者从启动到释放共 {gpu/3600:.4f} 卡时，"
             f"工作进程 CPU 时间 {cpu/3600:.4f} 小时，不含控制器与交付。实际峰值 {s['observed']} 卡，"
             f"预留峰值 {s['peak']} 卡，锁竞争 {s['contention']} 次。首退 {s['first_exit']['token']}。",
             "异常或撤回记录为 "+("、".join(events) or "无")+"。",
             "CPU2 正式路径、回执和每个运行号见[本分支实验索引](../../../EXPERIMENT_INDEX.md)。"
             "父代回放只读复用，完整参数与折外证书见 solve，封存决策见 seal，逐点和日期配对见 review。"]
    body += table("CPU2 联合原件","项目 相对路径 文件数 字节",(
        [k,p,receipt(k)["files"],receipt(k)["bytes"]] for k,p in s["paths"].items() if "/audits/" in p))
    body += ["","下表为实际控制器命令和用卡进程。时钟为 Linux 启动计数，派发轮和释放轮均指调度周期。"]
    body += table("控制器启动与恢复","UTC PID 启动时钟 提交 实际命令",(
        [a["time"],a["pid"],a["ticks"],a["code"]," ".join(a["argv"])] for a in s["attempts"]))
    body += table("用卡与释放","任务 PID 启动时钟 GPU UUID 派发轮 释放轮 启动UTC 释放UTC 驱动峰值MiB 退出码",(
        [w["token"],w["pid"],w["ticks"],s["grant"][u]["index"],u,w["cycle"],w["release_cycle"],
         w["started"],w["ended"],w.get("driver_peak"),w["exit"]]
        for w in sorted(s["workers"].values(),key=lambda x:x["started"]) if (u:=w["gpu_uuid"])))
    prefix = f"analysis/{MODULE}/report/{s['batch']}/"
    docs = {"REPORT.md":body,**{f+"/REPORT.md":appendix(s,f,freeze["selected"][f],core) for f in FREQ}}
    return {prefix+k:("\n".join(v).strip()+"\n").encode() for k,v in sorted(docs.items())}


def deliver(s,confirm):
    require(s["status"]=="verified" and set(s["done"])==set(s["graph"]) and not s["pending"] and
            all(w["status"] not in ("dispatch","running") for w in s["workers"].values()) and
            os.environ["CUDA_VISIBLE_DEVICES"]=="" and s["first_exit"] and 0<s["observed"]<=s["peak"]<=len(s["grant"]),
            "unfinished batch")
    review = idx.report_bytes((Path(s["scratch"])/"reviewed.md").read_bytes())
    require(s["batch"] in review,"wrong review")
    reports = pages(s,review)
    expected = {k:hashlib.sha256(v).hexdigest() for k,v in reports.items()}
    result = {}
    for k,p in s["paths"].items():
        rec = receipt(k)
        require(rec["path"]==p and s["batch"] in p,k)
        if confirm:
            item = idx.event("training" if k.endswith("-training") else "audit",p,s["batch"])
            item["commit"] = idx.head()
            require(item["reports"]==expected and item["archive"]==rec and ed.accepted(item,committed=True),k)
            idx.save(item)
        else:
            require(ar.verify(rec)==product(s,k),k)
            item = note(s,k,ticket=rec,reports=reports)
        result[k] = dict(key=item["key"],receipt=rec,commit=item["commit"])
        print(k,rec["files"],rec["bytes"],rec["sha256"],flush=True)
    record(ctl()/("delivery.json" if confirm else "reviewed.json"),result)
    print(sorted(reports),len(result),idx.head())
