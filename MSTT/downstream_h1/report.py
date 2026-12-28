"""Matched-draw aggregation, resource accounting, independent archives and index."""
from pathlib import Path
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from MSTT.data import base_h1 as base
from MSTT.four_forecast.audit import source_info
from MSTT.four_forecast.plan import member
from MSTT.h1_same_window import FREQ, SEEDS, dataset
from MSTT.reconstruction.protocol import immutable
from MSTT.reconstruction.scheduler import process
from .comparison import folder, locked
from .plan import MODULE, control, event, flag, joint, work

GROUPS = {"四频等权":FREQ, **{f:(f,) for f in FREQ},"去 day 三频等权":FREQ[:3]}
METHODS = (("STAEformer",None,"S","E"),("STID","O4","O6","Q"),
           ("TimeE 全网",None,"A","B"),("TimeE + 高低专家",None,"P","F"))
PAIRS = (("S","E"),("O6","Q"),("O4","Q"),("A","B"),("P","F"),("O4","O6"),("B","F"),("A","P"))
DAYS = base.DAYS["test"]


def resources(plan):
    state = read(control(plan["batch"])/"dispatch.json")
    require(state["plan"]==identifier(plan) and not state["active"] and not state["failed"],"active or failed")
    gpu = [x for x in state["exits"] if x["uuid"]]
    timeline,live = [],set()
    for x in gpu:
        uid = x["uuid"]
        require(uid in plan["devices"] and x["ended"]>=x["reserved"],uid)
        timeline.extend([(x["reserved"],1,uid,x["attempt"]),(x["ended"],-1,uid,x["attempt"])])
        if "cancel" in x:
            continue
        if x.get("process"):
            require(process(x["process"]["pid"])!=x["process"],x["attempt"])
        require(x["lock"]==str(Path(plan["lock_dir"])/(uid+".lock")) and x["policy"]["ok"]
                and x["policy"]["free"]>=x["policy"]["required"] and
                (not x["policy"]["shared"] or x["policy"]["calibrated"]),uid)
        if x["exit"]==0:
            require("peak" in x and x["peak"]["uuid"]==uid,x["attempt"])
    maximum = 0
    for _,op,uid,attempt in sorted(timeline):
        if op==1:
            require(uid not in live,attempt)
            live.add(uid)
            maximum = max(maximum,len(live))
        else:
            live.remove(uid)
    require(not live and maximum==state["max_cards"]<=4,"card count")
    for key in plan["jobs"]:
        for stage in ("train","open","finish"):
            require(any(x["key"]==key and x["stage"]==stage and x.get("exit")==0 for x in gpu),(key,stage))
    return dict(max_cards=maximum,retreats=sum(x.get("exit")==75 for x in gpu),
                cancelled=sum("cancel" in x for x in gpu),shared=sum(x.get("policy",{}).get("shared",False) for x in gpu),
                failures=[x["attempt"] for x in state["exits"] if "cancel" not in x and x["exit"] not in (0,75)],
                retries=state["retries"],driver=max(x.get("peak",{}).get("driver_self",0) for x in gpu))


def average(a):
    return float(np.mean(a))


def stats(a):
    return dict(mean=average(a),sd=float(np.std(a,ddof=1)),seeds=list(map(float,a)))


def signs(a):
    return [int(v.sum()) for v in (a>0,a==0,a<0)]


def summarize(panels):
    results = {}
    methods = panels[FREQ[0]]["test"][0]["full"]
    for label,fs in GROUPS.items():
        totals = {}
        for k in methods:
            totals[k] = {}
            for split,m in (("validation","inflow_mae"),("test","inflow_mae"),("test","inflow_rmse"),("test","inflow_wape")):
                values = [[panels[f][split][i]["full"][k][m] for i in range(5)] for f in fs]
                totals[k]["validation" if split=="validation" else m] = stats(np.mean(values,axis=0))
        pairs = {}
        for ref,other in PAIRS:
            a,b = [totals[k]["inflow_mae"] for k in (ref,other)]
            delta = a["mean"]-b["mean"]
            by_seed = np.asarray(a["seeds"])-b["seeds"]
            def days(f):
                return np.array([[r["days"][day][ref]-r["days"][day][other] for day in DAYS]
                                 for r in panels[f]["test"]])
            by_draw_day = np.mean([days(f) for f in fs],axis=0)
            daily = by_draw_day.mean(axis=0)
            require(abs(average(daily)-delta)<1e-12 and np.allclose(by_draw_day.mean(axis=1),by_seed,
                    atol=1e-12,rtol=0),label)
            leave = [(daily.sum()-v)/4 for v in daily]
            pairs[ref+"→"+other] = dict(delta=delta,percent=100*delta/a["mean"],seed=by_seed.tolist(),
                daily=daily.tolist(),draw_day=by_draw_day.tolist(),wins=signs(by_seed),dates=signs(daily),
                day_contribution=average(days("day"))/4 if len(fs)==4 else None,leave=list(map(float,leave)))
        results[label] = dict(totals=totals,pairs=pairs)
    require(tuple(f"{results['四频等权']['totals'][k]['inflow_mae']['mean']:.6f}" for k in "SAPB")
            ==("2.770625","2.670008","2.640262","2.626253"),"reference means")
    return results


def narrative(plan,results,panels,models,resource):
    lines = ["# 宣城 5%–15% 下一片全网流入预测",""]
    for label,summary in results.items():
        totals,pairs = summary["totals"],summary["pairs"]
        def metric(k):
            if not k:
                return "—"
            m = totals[k]["inflow_mae"]
            return f"{m['mean']:.6f} ± {m['sd']:.6f}"
        def pct(a,b):
            return f"{pairs[a+'→'+b]['percent']:+.3f}%" if a else "—"
        lines += ["## "+label+"测试流入 MAE ± 采样 SD","",
                  "| 下游方法 | 观测四态 O4 | 观测六通道 O6 | 重建四态 Q | 改善 / O6 | 改善 / O4 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for method,x,y,z in METHODS:
            lines.append(f"| {method} | {metric(x)} | {metric(y)} | {metric(z)} | {pct(y,z)} | {pct(x,z)} |")
        lines += ["",f"STID O6 相对 O4 为 {pct('O4','O6')}，重建输入增加专家为 {pct('B','F')}，"
                  f"原始输入增加专家为 {pct('A','P')}。",""]
    lines += ["## 输入与专家的配对变化","",
              "单位为辆/道路/5 分钟。S、E 为 STAEformer 的 O6、Q。O4、O6、Q 单独作代号时均指 STID。"
              "A、B 为 TimeE 的 O6、Q。P、F 分别为两者配套专家的融合。H、L 为 Q 的高、低专家。"
              "差值取左减右，相对改善用差值除以左侧均值，正值为改善。",""]
    for pair,v in results["四频等权"]["pairs"].items():
        deltas = {f:results[f]["pairs"][pair]["delta"] for f in FREQ}
        signs_text = "，".join(f"{f} {x:+.6f}" for f,x in deltas.items())
        lines += [f"- {pair} 四频 Δ {v['delta']:+.6f}（{v['percent']:+.3f}%），"
                  f"其中 day 贡献 {v['day_contribution']:+.6f}。{signs_text}。"]
    lines += ["","## 采样与日期敏感性","",
              "胜/平/负按配对差的符号计数。逐日先在采样内配对，再跨同号采样与频率等权。"
              "留一日范围逐次去掉 4 月 26–30 日中的一天。完整精度的逐日、逐采样及交叉明细见 summary.json。","",
              "| 频率 | 参照→方案 | Δ | 改善 | 采样胜/平/负 | 日期胜/平/负 | 留一日 Δ 范围 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for label,summary in results.items():
        for pair,v in summary["pairs"].items():
            counts = [" / ".join(map(str,v[k])) for k in ("wins","dates")]
            lines.append(f"| {label} | {pair} | {v['delta']:+.6f} | {v['percent']:+.3f}% | {counts[0]} | {counts[1]} | "
                         f"{min(v['leave']):+.6f} 至 {max(v['leave']):+.6f} |")
    lines += ["","## 重建输入的高低半区","",
              "按训练 20 日全部 288 槽平均流入与原道路序固定分组。两半各 703 路，验证各 3,725,900 点。"
              "系数为非零方向按绝对方向加权的下中位数，裁至 [0,1]，四态共用。贡献为半区 Δ 乘 703/1406。","",
              "| 频率 | 半区 | α | 边界 | 有效方向 | 划分 | B | 专家 | F | B→F 贡献 | P→F 贡献 | A→P 贡献 |",
              "|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for f in FREQ:
        for r,fit in locked(plan,f)["fits"].items():
            for split in ("validation","test"):
                panel = panels[f][split]
                a = [average([x["halves"][r][k]["inflow_mae"] for x in panel]) for k in ("B",r,"F")]
                c = [average([x["contributions"][k][r] for x in panel]) for k in ("BF","PF","AP")]
                lines.append(f"| {f} | {r} | {fit['weight']:.9f} | {'是' if fit['boundary'] else '否'} | "
                             f"{fit['votes']} | {split} | "+" | ".join(f"{v:.6f}" for v in a+c)+" |")
    lines += ["","## 全网指标与选轮","",
              "主轮、原生轮从 1 起计。H/L 的选轮按责任区，下面统一给全网评分。P、F 无新增可训练参数。"
              "每采样先在全部点上独立计分，包含零和负预测。WAPE 用绝对误差总和除以真值绝对值总和。","",
              "| 频率 | 方法 | 参数量 | 主轮 | 原生轮 | 总轮 | 验证 MAE | 测试 MAE | RMSE | WAPE |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,summary in results.items():
        for k,row in summary["totals"].items():
            m = models.get(label+"_"+k)
            fields = [m["parameters"],m["primary"]["epoch"]+1,m["native"]["epoch"]+1,m["epochs"]] if m else ["—"]*4
            lines.append(f"| {label} | {k} | "+" | ".join(map(str,fields))+f" | {row['validation']['mean']:.6f} | "
                         f"{row['inflow_mae']['mean']:.6f} | {row['inflow_rmse']['mean']:.6f} | {row['inflow_wape']['mean']:.5f}% |")
    lines += ["","## 来源与适用范围","",
              "训练日为 2023 年 4 月 1–21 日排除 9 日，验证 22–25 日，测试 26–30 日。固定训练采样、"
              "模型、日程和拟合种子 42。验证与测试各按采样 42–46 等权，跨频先对同号采样平均。"
              "样本标准差反映车辆抽样变化，无法衡量重复训练稳定性。","",
              "每天首窗 11–22 预测 23，末窗 275–286 预测 287。S、A、P 的原始训练及选轮按每天 276 窗，"
              "B 和新训按 265 窗。只对齐评分范围，沿用旧主轮及 P 系数。STID 的两组四通道模型同构，"
              "初始参数和所有批次顺序一致。Q 保留双路修正后的有符号四态。12 片 Q 最多覆盖 23 片原始观测，"
              "含上游从额外信号提取的信息。训练日重建未经折外处理，上游标定与下游选轮共用验证日期。"
              "这些流程间的差异无法单独识别重建的因果效应。","",
              "STAEformer 用四态 Huber 与原生 MAE 耐心 20，空间注意力保留随机状态重计算。STID 按发布的"
              "四态 MAE 固定训练 100 轮。TimeE 专家整网前向，责任区监督投影后 MAE 加 0.5 倍投影前 MAE。"
              "各取五采样验证流入 MAE 最低的最早轮，副轮按原生 MAE 或专家目标。","",
              "## 验收与恢复","",
              f"批次 {plan['batch']}。24 项新训练，主轮验证、测试各 120 份，四套融合各划分 20 份。"
              "所有身份、轴和真值逐点对齐，缺失、重复、非有限、错位均为 0。"
              "原生指标差小于 2e−5，历史 FP64 复算差小于 1e−12。各单模回执、差异最大项和位置见 native.json 所列原件。","",
              f"物理卡并发峰值 {resource['max_cards']}，共卡派发 {resource['shared']} 次，安全退让 {resource['retreats']} 次，"
              f"取消预留 {resource['cancelled']} 次，工作进程异常恢复 {len(resource['failures'])} 次。"
              "逐次准入与恢复见 admission.jsonl、dispatch.json、attempts 和 failures。原生产回执及旧运行见 plan.json，"
              "新训练及审计的完整路径和回执见 native.json。",""]
    return "\n".join(lines)


def deliver(plan):
    batch = plan["batch"]
    root,scratch = joint(plan),work(batch)
    resource = resources(plan)
    records,panels,runs,models = {},{},{},{}
    for key,job in plan["jobs"].items():
        training,audit = [read(flag(plan,key,n)) for n in ("published","audit")]
        runs[training["path"]] = source_info(training)
        records[key] = dict(training=training,audit=audit)
        models[key] = read(member(audit,"history.json"))
    for f,case in plan["cases"].items():
        require(models[f+"_Q"]["initialization"]==models[f+"_O4"]["initialization"] and
                len({models[f+"_"+k]["order"] for k in ("Q","O4","O6","H","L")})==1,"STID pairing")
        for tag,r in dict(S=case["S"],B=case["B"],A=case["direct"]["T"],PH=case["direct"]["H"],PL=case["direct"]["L"]).items():
            runs[r["path"]] = source_info(r)
            meta = read(member(r,"run_metadata.json"))
            if tag=="S":
                sel = read(member(r,"selection.json"))
                main,native = sel["mean_validation_inflow_mae"],sel["mean_validation_mae"]
            else:
                sel = read(member(r,"forecast_selection.json"))
                main,native = sel["best_checkpoint.pt"],sel["best_by_loss_checkpoint.pt"]
            models[f+"_"+tag] = dict(primary=main,native=native,parameters=meta["parameter_count"],
                                     epochs=len(read(member(r,"training_history.json"))))
        path = folder(plan,f)/"paired.json"
        require(sha(path)==read(flag(plan,f,"paired"))["sha256"],f)
        panels[f] = read(path)
        for split in ("validation","test"):
            scores = read(folder(plan,f)/split/"scores.json")
            require([r["seed"] for r in scores["rows"]]==SEEDS and all(
                    sha(folder(plan,f)/split/f"seed_{r['seed']}.npz")==r["sha256"] for r in scores["rows"]),f)
    originals = read(member(plan["references"]["B"],"inputs.json"))
    require(originals["upstream"]==plan["upstream"],"frozen origin")
    from MSTT.forecast_layer import read_receipt
    for path,source in read_receipt(plan["references"]["B"])["identity"]["runs"].items():
        if path not in runs:
            runs[path] = source
    require(len(records)==24 and len(runs)==60 and len(list((root/"data").glob("*.json")))==24,"coverage")
    results = summarize(panels)
    for name,value in (("summary",results),("plan",plan),("models",models),("native",records),("gpu",resource),
                       ("dispatch",read(control(batch)/"dispatch.json"))):
        immutable(root/(name+".json"),value)
    if not (root/"delivery.json").exists():
        for name in ("logs","attempts","failures","controllers"):
            if (scratch/name).exists():
                shutil.copytree(scratch/name,root/name,dirs_exist_ok=True)
        shutil.copyfile(scratch/"admission.jsonl",root/"admission.jsonl")
        ar.atomic(root/"REPORT.md",narrative(plan,results,panels,models,resource).encode())
        immutable(root/"delivery.json",dict(code=idx.head(),time=idx.timestamp()))
    rel = ar.RESULTS/"audits"/MODULE/batch/"products/report/all/v1"
    receipt = ar.archive(root,rel,dict(module=MODULE,batch=batch,generation="v1",runs=runs,
                         plan=identifier(plan),references=plan["references"]))
    item = idx.event("audit",[MODULE,"joint","v1"],batch)
    item.update(**read(root/"delivery.json"),archive=receipt,identity=MODULE+" / v1",
                destination=f"analysis/{MODULE}/report/{batch}/v1",generation="v1",module=MODULE,
                inputs=sorted(runs),source=str(root),conditions="四频 p5_p15 · independent_fcd_v1 · 265 窗 · 42 / 42–46",
                runs="24 新训、20 个对照预测模型及 16 上游来源见 identity.runs",
                scope="训练与单模审计各 24 份，260 个 Q 日块，主轮 240 份、融合 40 份预测及 8 个系数通过")
    item = delivery.report_delivery(item,["REPORT.md"])
    for key,r in records.items():
        event(plan,"progress",key,"新训与单模审计完成，联合交付 "+receipt["receipt"],r["audit"])
    for x in read(root/"dispatch.json")["exits"]:
        if "cancel" not in x and x["exit"] not in (0,75):
            event(plan,"failure_"+x["attempt"],x["key"],"已恢复 "+x["stage"]+" "+x.get("log",""),receipt)
    for path in (scratch/"failures").glob("*.json"):
        event(plan,"controller",path.stem,"故障已恢复 "+path.name,receipt)
    for f in FREQ:
        for stage in ("pair","fusion","seal"):
            event(plan,stage,f,"联合验收通过 "+dataset(f),receipt)
    event(plan,"plan","all","24/24 新训练与联合复算完成",receipt)
    return dict(key=item["key"],reports=item["reports"],archive=receipt,jobs=records,resources=resource)


def verify(plan,result):
    require(resources(plan)==result["resources"] and len(result["jobs"])==24,"GPU or job count")
    item = read(idx.control()/(result["key"]+".json"))
    require(delivery.accepted(item) and item["archive"]==result["archive"],"index/report")
    receipts = [r for group in result["jobs"].values() for r in group.values()]
    require(len(receipts)==len({r["path"] for r in receipts})==48,"single archives")
    for r in receipts:
        ar.verify(r)
        files = read(dr.output_root()/r["receipt"])["files"]
        require(len(files)==r["files"] and sum(v["bytes"] for v in files.values())==r["bytes"],r["path"])
        print("verified",r["path"],flush=True)
