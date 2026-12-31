"""Fixed paired comparisons for independent training draws and common evaluation draws."""
from __future__ import annotations

from collections import Counter
import statistics

import numpy as np

import experiment_archive as ar
from experiment_archive import read, require, sha
from . import transfer, workspace
from .protocol import control, immutable, matrix, product

METHODS = ("T","four_P","four")
PAIRS = ("four_P vs T","four vs four_P","four vs T")
SEEDS = list(range(42,47))


def fmt(x):
    return "未定义" if x is None else f"{x:.7f}"


def triplet(values):
    a = np.asarray(values)
    return "/".join(str(int(m.sum())) for m in (a>0,a==0,a<0))


def stats(values):
    return dict(mean=statistics.mean(values),std=statistics.stdev(values))


def describe(row):
    return fmt(row["mean"])+" ± "+fmt(row["std"])


def table(lines,columns):
    lines.extend(["","| "+" | ".join(columns)+" |","|"+"---|"*len(columns)])


def line(lines,*cells):
    lines.append("| "+" | ".join(map(str,cells))+" |")


def collect(plan):
    matrix(plan)
    seal = product(plan,"seal")
    cells,conditions,truth = {},{},{}
    for key,case in plan["cases"].items():
        info = read(product(plan,"validation")/key/"data.json")
        pack = seal/key
        method = read(pack/"manifest.json")
        params = method["params"]
        fit = read(product(plan,"validation")/key/"calibration.json")["proof"]
        ref = fit["reference"]
        require(ref["gap"]<=1e-9 and ref["converged"],key)
        row = dict(dataset=case.get("setting",case["dataset_id"]),interval=case["observation_key"],frequency=case["frequency"],
                   s=case["train_sampling_seed"],key=key,params=params,manifest=sha(pack/"manifest.json"),
                   bound=ref["boundary"],gap=ref["gap"],collinear=ref["collinear_directions"],
                   unique_K=ref["K_unique"],alpha_intervals={r:fit[r]["interval"] for r in "HL"},
                   epochs={},scores={})
        if "setting" in case:
            row.update({k:case[k] for k in ("dataset_id","observation_key","setting","kind")})
        for role in "THLR":
            body = read(pack/(role+".json"))
            require(body["job"]==case["jobs"][role] and body["selection"]["validation_source"]!="mean_only",key)
            row["epochs"][role] = [body["selection"]["winners"][r]["number"] for r in ("I","J")]
        for split in ("validation","test"):
            folder = product(plan,split)/key
            scored = read(folder/"scores.json")
            require(scored["case"]==key and scored["split"]==split and set(scored["per_seed"])==set(map(str,SEEDS))
                    and len(scored["daily"])==len(info["days"][split])*5 and set(scored["pairs"])==set(PAIRS), key)
            require(split!="test" or scored["native_primary_checked"],key)
            targets = read(folder/"targets.json")["blocks"]
            require(len(targets)==len(scored["daily"]) and
                    [b["binding"]["key"] for b in targets]==[d["key"] for d in scored["daily"]],key)
            for block in targets:
                day = block["binding"]["key"]["date"]
                require(truth.setdefault(day,block["Y"])==block["Y"],f"changed truth on {day}")
            ds = cells.setdefault(split,{}).setdefault(row["dataset"],{})
            require(str(row["s"]) not in ds, f"duplicate cell group {key}")
            panel = ds[str(row["s"])] = {}
            for e in SEEDS:
                values = scored["per_seed"][str(e)]
                require(all(values[m]["points"]==1406*info["counts"][split] for m in METHODS),key)
                t,p,q = (values[m]["I_mae"] for m in METHODS)
                panel[str(e)] = dict(T=t,P=p,Q=q,TP=t-p,PQ=p-q,TQ=t-q)
            means = {k:stats([x[k] for x in panel.values()]) for k in panel["42"]}
            for comparison,k in zip(PAIRS,("TP","PQ","TQ")):
                require(abs(means[k]["mean"]-scored["pairs"][comparison]["gain"])<1e-10,key)
            row["scores"][split] = means
            if split=="test":
                row["paired"] = scored["pairs"]
                row["diagnostics"] = {k:dict(scored["summary"][k],
                    maximum=max(v[k]["residual_max"] for v in scored["per_seed"].values()))
                    for k in ("T","H","L","H_supervised","L_supervised","R","four_P","four")}
        conditions[key] = row
    labels = {c.get("setting",c["dataset_id"]) for c in plan["cases"].values()}
    draws = set(map(str,SEEDS))
    require(len(truth)==9 and set(cells)=={"validation","test"} and len(labels)*len(draws)==len(conditions)
            and all(set(d)==labels and all(set(group)==draws and all(set(p)==draws for p in group.values())
                    for group in d.values()) for d in cells.values()), "incomplete 5×5 panels")
    return cells,conditions


def value(row,name="TQ",split="test"):
    return row["scores"][split][name]["mean"]


def aggregate(rows,n,split="test"):
    per_s = {}
    for s in SEEDS:
        group = [r for r in rows if r["s"]==s]
        require(len(group)==n and len({r["dataset"] for r in group})==n,"frequency coverage")
        per_s[s] = {k:statistics.mean(value(r,k,split) for r in group) for k in ("T","P","Q","TP","PQ","TQ")}
    means = {k:stats([r[k] for r in per_s.values()]) for k in per_s[42]}
    relative = {k:100*means[k]["mean"]/means[k[0]]["mean"] if means[k[0]]["mean"] else None
                for k in ("TP","PQ","TQ")}
    worst = min(rows,key=lambda r:value(r,split=split))
    return dict(means=means,relative=relative,per_s=per_s,sign=triplet([value(r,split=split) for r in rows]),
                s_sign=triplet([v["TQ"] for v in per_s.values()]),worst=worst["key"],minimum=value(worst,split=split),
                eval_sd=statistics.mean(r["scores"][split]["Q"]["std"] for r in rows))


def details(lines,rows):
    lines.extend(["","## 逐条件测试与验证","",
                  "每个 ± 为固定训练采样下五个评估采样的样本标准差。最后两列为 T→Q 配对改善。"])
    table(lines,["区间、频率、模型与训练采样","T","P","Q","验证改善","测试改善"])
    for r in rows:
        line(lines,r["key"],*(describe(r["scores"]["test"][k]) for k in "TPQ"),
             fmt(value(r,split="validation")),describe(r["scores"]["test"]["TQ"]))
    lines.extend(["","## 训练与验证标定","",
                  "主轮按责任区投影流入选取，副轮按同一轮验证的四态目标选取。轮数从 1 开始。"
                  "四个边界依次为 λ=0、λ=1、b=0、b=8λ。K 的空值表示 λ=0。目标间隙只证明最优值精度。"])
    table(lines,["条件","c","p","αH","αL","λ","K","b","边界","K 唯一性","方向共线","gap","T 主/副","H","L","R"])
    for r in rows:
        line(lines,r["key"],*(fmt(r["params"][k]) for k in ("c","p","alpha_H","alpha_L","lambda","K","b")),
             "".join(str(int(x)) for x in r["bound"]), "未证实" if r["unique_K"] is None else "不唯一或不可识别",
             "是" if r["collinear"] else "否",f'{r["gap"]:.3g}',
             *("/".join(map(str,r["epochs"][role])) for role in "THLR"))
    lines.extend(["","### 标定的训练采样波动","","每个数据集的五次独立标定按 s 汇总。K 仅统计有定义的值。"])
    table(lines,["数据集","c","αH","αL","λ","K","b"])
    for ds in sorted({r["dataset"] for r in rows}):
        output = []
        for name in ("c","alpha_H","alpha_L","lambda","K","b"):
            values = [r["params"][name] for r in rows if r["dataset"]==ds and r["params"][name] is not None]
            output.append(describe(stats(values)) if len(values)>1 else "不足两次")
        line(lines,ds,*output)
    lines.extend(["","## 测试四态与责任区诊断","",
                  "H、L 默认列全网，带 703 的行才是责任区。四态为等权 MAE。RMSE、非零 MAPE、WAPE、"
                  "偏差和负值率针对流入。最后两列为绝对守恒残差，最大值跨全部 e 取最大。"])
    table(lines,["条件","方法","I","O","N0","N1","四态","RMSE","MAPE %","WAPE %","偏差","负值率","残差均值","最大"])
    for r in rows:
        for method,result in r["diagnostics"].items():
            line(lines,r["key"],method.replace("_supervised","703").replace("four_P","P").replace("four","Q"),
                 *(fmt(result[k]["mean"]) for k in ("I_mae","O_mae","N0_mae","N1_mae","all_mae","I_rmse",
                   "I_mape_nonzero","I_wape","I_signed_bias","I_negative_prediction_fraction","residual_mae")),
                 fmt(result["maximum"]))


def strata(lines,groups):
    lines.extend(["","## 日期敏感性","",
                  "只删去指定日期的配对误差，再等权聚合其余四日。全部参数保持冻结。翻转按单条件改善的正负号反转计。"])
    table(lines,["范围","测试日期","T→P","P→Q","T→Q","当日胜/平/负","去日 T→Q","翻转数"])
    for label,rows in groups.items():
        dates = rows[0]["paired"][PAIRS[2]]["days"]
        for day in dates:
            daily = [[r["paired"][p]["days"][day] for r in rows] for p in PAIRS]
            dropped = [r["paired"][PAIRS[2]]["leave_one_out"][day] for r in rows]
            line(lines,label,day,*(fmt(statistics.mean(v)) for v in daily),triplet(daily[2]),
                 fmt(statistics.mean(dropped)),sum(value(r)*v<0 for r,v in zip(rows,dropped)))
    lines.extend(["","## 分层贡献","",
                  "每格依次为组内平均改善和对全网改善的贡献。分母是对应范围内全部评估点，含重复日期真值。"
                  "高低半、四类与三种观测状态分别构成完整划分。低半融合贡献只解释这条固定链路。"])
    table(lines,["范围","道路或观测层","点数","T→P","P→Q","T→Q"])
    for label,rows in groups.items():
        for region,layer in [("high","all"),("low","all"),*((f"C{i}","all") for i in range(4)),
                             ("network","zero"),("network","missed"),("network","observed")]:
            output = []
            for p in PAIRS:
                terms = [r["paired"][p]["layers"][region][layer] for r in rows]
                n = sum(v["n"] for v in terms)
                gain = sum(v["sum"] for v in terms)/n if n else None
                output.append(fmt(gain)+" / "+fmt(statistics.mean(v["contribution"] for v in terms)))
            line(lines,label,region if layer=="all" else {"zero":"真零","missed":"漏观","observed":"有观测"}[layer],n,*output)


def interpretation(lines,groups):
    lines.extend(["","### 改善来源与稳定性",""])
    for label,rows in groups.items():
        paired = [r["paired"][PAIRS[2]] for r in rows]
        def mean_gain(day,field):
            return statistics.mean(p[field][day] for p in paired)
        days = list(paired[0]["days"])
        best_day = max(days,key=lambda d:mean_gain(d,"days"))
        minimum = min(mean_gain(d,"leave_one_out") for d in days)
        maximum = max(mean_gain(d,"leave_one_out") for d in days)
        mean = statistics.mean(value(r) for r in rows)
        flips = sum(any(value(r)*g<0 for g in p["leave_one_out"].values()) for r,p in zip(rows,paired))
        def contribution(region,layer):
            return statistics.mean(p["layers"][region][layer]["contribution"] for p in paired)
        top = max(("C0","C1","C2","C3"),key=lambda r:contribution(r,"all"))
        layer = max(("zero","missed","observed"),key=lambda name:contribution("network",name))
        state = {"zero":"真零","missed":"漏观","observed":"有观测"}[layer]
        low = statistics.mean(r["paired"][PAIRS[0]]["layers"]["low"]["all"]["contribution"] for r in rows)
        limits = {k:sum(r["params"][k] in (0,1) for r in rows) for k in ("alpha_H","alpha_L")}
        boundary = sum(any(r["bound"]) for r in rows)
        lines.append(f"- {label} 的最大日改善出现在 {best_day}，为 {fmt(mean_gain(best_day,'days'))}。"
                     f"去掉单日后整体改善范围为 {fmt(minimum)} 至 {fmt(maximum)}，"
                     f"{'出现' if mean*minimum<0 or mean*maximum<0 else '未出现'}整体方向翻转。"
                     f"至少一次翻转的条件共 {flips} 个。贡献最大的道路类为 {top}（{fmt(contribution(top,'all'))}），"
                     f"观测层为{state}（{fmt(contribution('network',layer))}）。"
                     f"低半对 T→P 的全网贡献为 {fmt(low)}。αH 和 αL 触及端点各 {limits['alpha_H']}、"
                     f"{limits['alpha_L']} 次，联合解落在三角形边界 {boundary} 次。")


def resources(plan,lines):
    state = control(plan["batch"])
    dispatch = read(state/"dispatch.json")
    exits = dispatch["exits"]
    require(not dispatch["active"], "workers still active")
    workers = state/"workers"
    peaks = []
    for task in exits:
        folder = workers/task["attempt"]
        if (folder/"driver_peak.json").exists():
            peaks.append(read(folder/"driver_peak.json"))
        elif task.get("retreated") and (folder/"retreat.json").exists():
            recorded = read(folder/"retreat.json").get("peak")
            if isinstance(recorded,dict):
                peaks.append(recorded)
    released = []
    for case in plan["cases"].values():
        for job in case["jobs"].values():
            folder = transfer.receipt_dir(plan,job)
            ready = read(folder/"accepted.json")
            ack = read(folder/"released.json")
            published = read(folder/"published.json")
            require(published["receipt"]["path"]==job["result_rel"] and ack["run_id"]==job["run_id"],folder)
            released.append(dict(run_id=job["run_id"],selected=ready["finished"],verified=ready["verified"],
                                 released=ack["released"],seconds=ack["released"]-ready["finished"],
                                 bytes=ack["bytes"],published=published["time"],snapshot=ready["receipt"],
                                 archive=published["receipt"],interrupted_writes=ready.get("interrupted_writes",{})))
    root = product(plan,"test")
    immutable(root/"transfers.json",released)
    counts = Counter(t["stage"] for t in exits if t["exit"]==0)
    total = sum(t["ended"]-t["submitted"] for t in exits)
    events = sorted((at,d) for t in exits for at,d in [(t["submitted"],1),(t["ended"],-1)])
    concurrency = np.cumsum([d for _,d in events])
    wall = events[-1][0]-events[0][0]
    idle = sum(max(0,b[0]-a[0]) for a,b,n in zip(events,events[1:],concurrency) if not n)
    faults = sorted(p.name for p in (state/"failures").glob("*.json"))
    repairs = [read(p)["code"] for p in sorted((state/"repairs").glob("*.json"))]
    scratch = read(state/"space.json")["local"]
    remote = workspace.remote(plan).relative_to(ar.cpu_root())
    lines.extend(["","## 计算与归档","",
        f"CPU2 的联合证据根为 `{root.parent.relative_to(ar.cpu_root())}`。本代次的 "
        f"`{plan['generation']}_seal`、`{plan['generation']}_validation` 和 `{root.name}` 分别存储"
        "方法包、验证和测试。正式训练路径由 plan.json 的 result_rel 指定。"
        f"训练快照、回执和收尾控制记录位于 `{remote}`。","",
        f"GPU1 共记录 {len(exits)} 次派发，正常退出 {dict(counts)}。退避 {sum(bool(t.get('retreated')) for t in exits)} 次，"
        f"异常或失联 {sum(t['quarantined'] for t in exits)} 次。首个派发至最后退出 {wall/3600:.2f} 小时，"
        f"其中无活动 GPU 作业的阶段间隔与等待共 {idle/3600:.2f} 小时。按提交至退出累计占卡 {total/3600:.2f} 卡时，"
        f"峰值并行 {max(concurrency)}。驱动采样的单进程峰值 {max(p['driver_self'] for p in peaks)} MiB，"
        f"实际检测到外部进程的作业数 {sum(p['shared_samples']>0 for p in peaks)}。","",
        f"{len(released)} 次逐角色转存，训练选轮至本地释放中位 {statistics.median(r['seconds'] for r in released):.1f} 秒，"
        f"最长 {max(r['seconds'] for r in released):.1f} 秒。逐角色时间、字节与两份回执见同目录 transfers.json。"
        "按 attempt 查 dispatch.json 与 workers 下的峰值、日志和异常记录。","",
        f"本地工作区采样峰值 {scratch['peak']} 字节，最小可用 {scratch['minimum_free']} 字节。"
        f"失败记录 {len(faults)} 条，见 controller/control/failures。"
        f"关联修复提交为 {', '.join(repairs) or '无'}。"])
    for run in released:
        task = "train_" + run["run_id"].removeprefix(plan["batch"]+"_")
        blocked = [name for name in faults if name.startswith(task+"_")
                   and "live reader /proc/" in read(state/"failures"/name).get("error", "")]
        if blocked:
            attempts = sum(t["name"]==task for t in exits)
            lines.extend(["", f"作业 `{run['run_id']}` 的转存有 {len(blocked)} 次因检测到打开的文件或目录而暂停。"
                          f"训练派发 {attempts} 次，原选轮至本地释放用时 {run['seconds']:.1f} 秒，"
                          "含等待恢复时间。转存恢复后已从 CPU2 回读并核验原件，"
                          "对应故障记录为 " + "、".join(f"`{name}`" for name in blocked) + "。"])
        for name,entry in run["interrupted_writes"].items():
            lines.extend(["",f"作业 `{run['run_id']}` 的尝试 `{entry['attempt']}` 在写监控表时退避。"
                          f"转存检查隔离了临时文件 `{name}`。按进程、时刻及 {entry['rows']} 行监控键核实后，"
                          f"原样纳入训练快照，选轮至释放用时 {run['seconds']:.1f} 秒。"
                          "恢复后监控器的步计数从头记录，训练从已提交断点续接。"
                          "正式监控取恢复后的完整表，临时表只留作故障证据。"])


def generalization(plan):
    cells,conditions = collect(plan)
    rows = list(conditions.values())
    cfg = plan["config"]
    groups = {obs:[r for r in rows if r["interval"]==obs] for obs in cfg["observation_keys"]}
    groups["总体"] = rows
    summary = {}
    for obs in cfg["observation_keys"]:
        for f in cfg["frequencies"]:
            summary[obs+" "+f] = aggregate([r for r in groups[obs] if r["frequency"]==f],1)
    for name,group in groups.items():
        summary[name+(" 八格" if name=="总体" else " 四频")] = aggregate(group,len(group)//5)
    root = product(plan,"test")
    immutable(root/"generalization.json",dict(cells=cells,conditions=conditions,summary=summary))
    overall = summary["总体 八格"]
    worst = min(rows,key=value)
    reversals = [r["key"] for r in rows if value(r,split="validation")>0>value(r)]
    lines = ["# 宣城四模型全网流入重建泛化实验","",
             f"批次 {plan['batch']}，代次 {plan['generation']}，训练版本 {plan['code']}。"
             "主指标为含真零的物理流入 MAE，单位为辆/路/5 分钟。正增益表示误差降低。","",
             f"相对同条件新训 T，Q 的八格等权改善为 {describe(overall['means']['TQ'])}，"
             f"相对改善 {fmt(overall['relative']['TQ'])}%。40 条件胜/平/负为 {overall['sign']}。"
             f"最差条件 {worst['key']} 的改善为 {fmt(value(worst))}。"
             f"验证改善而测试退化的条件共 {len(reversals)} 个，{', '.join(reversals) or '未发现反例'}。","",
             "每个条件只用一种训练车辆抽样 s，独立训练 T、H、L、R 各 100 轮。"
             "T 为 TimeE，P 按两半的验证权重融合专家，Q 再同步修正流入和流出。"
             "模型种子、日程和 scaler 拟合种子均为 42。验证和测试各遍历五种抽样 e。"
             "每个训练条件 7,789,240 个训练流入点，验证和测试各为 7,789,240 和 9,736,550 点。"
             "共用日期、道路与真值，25 格不作独立训练解读。","",
             "## 测试主表","",
             "先对 e 等权平均，再对五个 s 求均值与样本标准差。跨频先平均相同 s 的各频。"
             "评估波动为固定 s 下 Q 的 e 间样本标准差均值。各差值均配对计算，百分比用对应起点总均值作分母。"
             "胜平负按条件统计，另列等权后五个 s 的胜平负。"]
    table(lines,["范围","T","P","Q","评估波动","T→P","P→Q","T→Q","三段改善 %","条件胜/平/负","s 胜/平/负","最差条件与改善"])
    for label,entry in summary.items():
        m = entry["means"]
        line(lines,label,*(describe(m[k]) for k in "TPQ"),fmt(entry["eval_sd"]),
             *(describe(m[k]) for k in ("TP","PQ","TQ")),
             " / ".join(fmt(entry["relative"][k]) for k in ("TP","PQ","TQ")),entry["sign"],entry["s_sign"],
             entry["worst"]+" "+fmt(entry["minimum"]))
    strata(lines,groups)
    interpretation(lines,groups)
    details(lines,rows)
    resources(plan,lines)
    lines.extend(["","## 证据与适用范围","",
        "同目录 generalization.json 的 cells 按划分、数据集、s、e 键控，含 T、P、Q 与三项配对差。"
        "conditions 保留逐条件训练及评估抽样、诊断与配对明细。各条件 scores.json 按日保存配对点数及分层，"
        "validation 下 calibration.json 保存中位区间、三角形求解轨迹、边界和方向退化证据。"
        "K 唯一性未证实时为 null。正式开测前仅使用训练与验证数值，验证回放逐采样核对选轮，"
        "测试先保存无标签联合预测，再独立对齐真值及原生主轮。","",
        "本实验只覆盖同城同划分下逐条件重训和标定的稳定性，初始化固定。"
        "不能据此估计初始化方差、跨城或跨区间零样本迁移能力，也不涉及未来预测。"
        "卡型、库版本和浮点执行顺序可能影响复现的末位。",""])
    return "\n".join(lines)
