"""Only validation decisions cross the test barrier. Workers own disjoint output folders."""
from MSTT.run_time_decomposition import write_json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from MSTT.loo_protocol import COUNTS, DAYS
from MSTT.run_contract import sha256_file
from MSTT.run_timee_loo_ffn_softmix import FREQUENCIES
from analysis.mstt_timee_loo_ffn_softmix.common import PROTOCOL, SEEDS
from .files import MODELS, PRODUCED, read, require, table, write, save, marker, emit
from .report import DIRECTION_RULE, describe, main_rows, merge
from .statistics import FAMILY_ROUTES, HIT_GROUPS, INTERVENTIONS

POLICY = dict(PROTOCOL, observed=["0","1-2","3-4","5-9","10+"], dominance=[.90,.95,.99],
              significant=1,feasibility=1e-10, denominator_floor=1e-10,
              direction=DIRECTION_RULE, family_routes=FAMILY_ROUTES, joint_hits=HIT_GROUPS,
              timee="all expected seeds per frequency and split",
              timee_validation_test_metrics=["inflow_mae","objective_loss"],
              rates="combine daily counts within seed, equal weight for supported seeds",
              network_contributions="all points of all expected seeds, empty groups contribute zero",
              interventions=INTERVENTIONS, cases="strictly negative minimum and positive maximum of reference minus candidate",
              comparable="unique best and unique top at both ends",
              hypotheses=["R vs Joint","S1 vs Joint singles","S2 vs equal, fixed and train means",
                          "S2 vs R, Joint, TimeE","C3 coverage and routing","F1 wins and missed gains"],
              groups=["all","cls","decile","obs","cls_obs","C3_obs_ge5","period","rest","count",
                      "zero_bin","true_zero"],single="train 42 class minimum I",rule="F3 else F2")


def worker(state,ticket):
    action,f = ticket["action"],ticket["frequency"]
    if marker(state,ticket):
        return
    start = time.monotonic()
    root = Path(state["audit"])/f
    split = ticket.get("split")
    if split=="test":
        require(sha256_file(root.parent/"frozen.json")==state["frozen"],"validation barrier")
    extra = []
    if action=="panel":
        from .panel import panel
        dest = root/"panel"
        panel(state,f,dest)
        points = (20+4)*5*1406*110*4
    elif action=="replay":
        from .replay import replay
        seed = ticket["seed"]
        dest = root/"main"/split/str(seed)
        scratch = Path(state["scratch"])/f/split/str(seed)
        replay(state,f,split,seed,dest,scratch)
        if split=="train":
            extra.append(scratch)
        points = COUNTS[split]*1406
    else:
        from .statistics import statistics
        date = ticket["date"]
        dest = root/"daily"/split/date
        statistics(state,f,split,date,dest)
        points = read(dest/"day.json")["points"]
    elapsed = time.monotonic()-start
    info = dest/"resource.json"
    if info.exists():
        PRODUCED[str(info)] = sha256_file(info)
    else:
        write(info,dict(seconds=elapsed,points=points,points_per_second=points/elapsed,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        gpu=ticket["gpu_uuid"],cpus=ticket["cpus"],threads=torch.get_num_threads(),
                        peak_gpu_bytes=torch.cuda.max_memory_allocated() if ticket["gpu_uuid"] else None))
    marker(state,ticket,completed=[dest,*extra])


def phase(queue,stage):
    queue.state.update(stage=stage)
    queue.save()


def run_phase(queue,stage,tasks):
    phase(queue,stage)
    for key,action,gpu,kw in tasks:
        queue.submit(key,action,gpu,**kw)
    queue.allowed = {key for key,*_ in tasks}
    queue.drain()
    for key,*_ in tasks:
        require(marker(queue.state,queue.work[key]),key)


def audit(queue,net):
    state = queue.state
    root = Path(state["audit"])
    for f in FREQUENCIES:
        save(root/f/"network.npz",net)
    run_phase(queue,"panels",[(f"panel_{f}","panel",True,dict(frequency=f)) for f in FREQUENCIES])
    decisions,coverage,main,reductions = {},{},[],{}
    for split,dates in DAYS.items():
        seeds = [42] if split=="train" else SEEDS
        if split=="test":
            freeze = dict(policy=POLICY,revision=state["revision"],validation=decisions["validation"],
                          sources=state["inputs"],winners={f:coverage[f]["train"][0]["winners"] for f in FREQUENCIES})
            write(root/"frozen.json",freeze)
            state["frozen"] = sha256_file(root/"frozen.json")
            queue.save()
        run_phase(queue,split+"_replay",[
            (f"replay_{f}_{split}_{s}","replay",True,dict(frequency=f,split=split,seed=s))
            for s in seeds for f in FREQUENCIES])
        for f in FREQUENCIES:
            items = [read(root/f/"main"/split/str(s)/"replay.json") for s in seeds]
            coverage.setdefault(f,{})[split] = items
            for s,item in zip(seeds,items):
                require(item["windows"]==COUNTS[split] and item["dates"]==dates and item["seed"]==s
                        and item["points"]==COUNTS[split]*1406 and item["split"]==split and
                        set(MODELS)<=item["metrics"].keys() and
                        item["winners"]==coverage[f]["train"][0]["winners"],(split,f,s))
                if split!="train" and item["E_issue"] is None:
                    delta = item["E_archive_delta"]
                    require(len(delta)==2 and all(0<=v<=PROTOCOL["metric_atol"] for v in delta),
                            (split,f,s,"TimeE I/J",delta))
        run_phase(queue,split+"_statistics",[
            (f"reduce_{f}_{split}_{d}","statistics",False,dict(frequency=f,split=split,date=d))
            for d in dates for f in FREQUENCIES])
        phase(queue,split+"_merge")
        decisions[split] = {}
        reports = []
        for f in FREQUENCIES:
            out = root/f
            summary_dir = out/"summary"/split
            ticket = dict(key=f"merge_{f}_{split}")
            if not marker(state,ticket):
                started = time.monotonic()
                result = merge(out,split,Path(state["scratch"])/f)
                paragraph,decision = describe(out,split,result)
                write(summary_dir/"decision.json",decision)
                write(summary_dir/"overview.json",dict(paragraph=paragraph,main=list(main_rows(f,split,result))))
                timing = summary_dir/"resource.json"
                if timing.exists():
                    PRODUCED[str(timing)] = sha256_file(timing)
                else:
                    write(timing,dict(seconds=time.monotonic()-started,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                marker(state,ticket,completed=[summary_dir])
            qc = read(summary_dir/"qc.json")
            require(qc["points"]==COUNTS[split]*1406*len(seeds),summary_dir)
            reductions.setdefault(f,{})[split] = qc
            record = read(summary_dir/"overview.json")
            decisions[split][f] = read(summary_dir/"decision.json")
            main.extend(record["main"])
            paragraph = record["paragraph"]
            reports.append(paragraph)
            if split=="validation":
                emit(out/"VALIDATION.md",paragraph.encode())
            elif split=="test":
                emit(out/"REPORT.md",((out/"VALIDATION.md").read_text(encoding="utf-8")+"\n\n"+paragraph).encode())
                write(out/"decision.json",{s:decisions[s][f] for s in DAYS})
        if split=="validation":
            emit(root/"VALIDATION.md",("# 验证判断\n\n"+"\n\n".join(reports)).encode())
    phase(queue,"report")
    missing = {f:[f"{s} seed {r['seed']} {r['E_issue']}" for s in DAYS for r in coverage[f][s]
                  if r["E_issue"] is not None] for f in FREQUENCIES}
    summary = ["# GPU1 四专家两阶段实验", "",
               "**TimeE 配对缺失** "+str(missing) if any(missing.values()) else "四频率 TimeE 均已配对。",
               "I 为物理尺度最终 inflow MAE。J 为四状态最终 MAE 加 0.5 倍投影前 MAE。"
               "正收益表示误差下降。S1 候选选模以每点三支为分母，单列等权预测。"]
    for a,b in (("R","Joint"),("S2","Joint"),("S2","R"),("S2","E")):
        records = [r[a+"_vs_"+b] for r in decisions["test"].values() if a+"_vs_"+b in r]
        if not records:
            summary.append(f"- {a} 相对 {b} 的测试结果无可比频率。")
            continue
        summary.append(f"- {a} 相对 {b} 的测试 I 改善 {sum(r['mean_I_gain']>0 for r in records)}/{len(records)} "
                       f"个可比频率，J 改善 {sum(r['mean_J_gain']>0 for r in records)}/{len(records)} 个。")
    summary.extend(["","五个观测种子共享真值。观测变化涉及整个 12 步输入。静态均值来自训练期，"
                    "只代表评估过的静态方案。Oracle 使用事后真值，旧模型的凸组合仅为改变投影位置的反事实。",
                    "R 对 Joint 固定旧候选和投影位置，同时改变了初始化和额外优化预算。"
                    "S2 同时改变专家监督、头的独立性和投影顺序，不能分别归因。测试不更新验证建议。",""])
    emit(root/"REPORT.md",("\n".join(summary)+"\n\n"+"\n\n".join(reports)).encode())
    table(root/"main.csv",main)
    write(root/"decision.json",decisions)
    receipts = {}
    for j in state["jobs"]:
        receipt = Path(j["receipt"])
        require(j["status"]=="published" and j["cpu2_backup"]=="verified"
                and sha256_file(receipt)==j["receipt_sha256"],receipt)
        receipts[j["key"]] = dict(path=str(receipt),sha256=j["receipt_sha256"],bytes=read(receipt)["bytes"])
    require(len(receipts)==12 and len(coverage)==4 and sha256_file(root/"frozen.json")==state["frozen"],root)
    write(root/"qc.json",dict(passed=True,coverage=coverage,reductions=reductions,missing_TimeE=missing,policy=POLICY))
    write(root/"manifest.json",dict(code=state["revision"],batch=root.name,signature=state["signature"],
          jobs=[dict(identity=j["identity"],spec=j["spec"],winner=j["winner"]) for j in state["jobs"]],
          receipts=receipts,inputs=state["inputs"],frozen=state["frozen"],policy=POLICY,
          capacity=state["capacity_audit"],peak_concurrency=state["peak_concurrency"],
          workers=state["workers"]))
    files = {Path(k).relative_to(root).as_posix():v for k,v in PRODUCED.items() if Path(k).is_relative_to(root)}
    inventory = Path(state["scratch"])/"delivery.json"
    write_json(inventory,files)
    state["delivery_sha256"] = sha256_file(inventory)
