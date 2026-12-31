"""Paired CPU2 tables and Markdown from verified primary checkpoints only."""
import csv
import io
import json
import shutil
import statistics as stats

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import read, record, require
from .acceptance import done
from .devices import empty
from .inputs import rows, verified
from .protocol import (BATCH, CAP, DATES, EXPECTED, FREQ, GEN, KEY, MODELS, MODULE, N, PHYSICAL, POINTS, RELEASE, SEEDS,
                       WIDE, audit_rel, final, package, report, scratch, weekday)

NAMES = {"shrp2":"芝加哥","tartu":"Tartu"} if WIDE else {"dongguan":"东莞横沥","tartu":"Tartu"}
LABEL = {"MSTT":"TimeE","staeformer":"STAEformer","stid":"STID"}
WEEK = "一二三四五六日"


def timeline():
    state = read(scratch()/"dispatch.json")
    plan = read(scratch()/"plan.json")
    runs = {j["number"]:j["run_id"] for j in plan["jobs"]}
    cards,peak,exits,attempts = {},0,[],{}
    require(state["cap"] == plan["cap"] == CAP and plan["permanent"] and state["batch"] == plan["batch"] == BATCH
            and state["closed"] and not state["active"] and not state["failed"] and
            state["plan"] == ar.identifier(plan), "dispatch")
    for e in state["events"]:
        if e["event"] == "reserve":
            uid = e["uuid"]
            require(uid not in cards and e["number"] not in cards.values() and e["token"] not in attempts
                    and e["lock"] == plan["locks"][uid] and e["run_id"] == runs[e["number"]], e)
            cards[uid] = e["number"]
            path = scratch()/"attempts"/e["number"]/e["token"]
            proof = read(path/"admission.json")
            identity = {k:e[k] for k in ("number","run_id","uuid","lock","token","code","reserved")}
            require(all(proof[k] == v for k,v in identity.items()),uid)
            if WIDE:
                from .sharing import decision, signature
                job = next(j for j in plan["jobs"] if j["number"]==e["number"])
                policy = e["policy"]
                scan, locked = proof["series"], proof["under_lock"]["samples"]
                require(policy == proof["policy"] == proof["under_lock"]["policy"] and policy["ok"] and
                        len(scan)==6 and len(locked)==4 and policy["signature"] == signature(job,policy["model"])
                        and all(r["valid"] and r["uuid"]==uid and r["index"] == plan["cards"][uid] for r in scan+locked),uid)
                from .sharing import budget
                refs = [read(scratch()/"peaks"/(t+".json")) for t in policy["references"]]
                bound = budget(job,policy["model"],refs)
                initial = decision(scan,bound)
                require(initial["ok"] and decision(locked,bound,initial)==policy, uid)
            else:
                require(len(proof["series"]) >= 2 and
                        all(empty(r) and r["uuid"] == uid for r in [*proof["series"],proof["under_lock"]]),uid)
            attempts[e["token"]] = identity
        if e["event"] == "release":
            identity = attempts[e["token"]]
            require(cards.pop(e["uuid"]) == e["number"] and all(e[k] == v for k,v in identity.items())
                    and e["after"]["valid"] and e["after"]["uuid"] == e["uuid"], e)
            path = scratch()/"attempts"/e["number"]/e["token"]
            if e["actual"]:
                start = read(path/"start.json")
                require(all(start[k] == v for k,v in identity.items()) and len(start["before"]) == (4 if WIDE else 2)
                        and all((r["valid"] if WIDE else empty(r)) and r["uuid"] == e["uuid"] for r in start["before"])
                        and start["worker"] == e["process"] == read(path/"worker.json")
                        and start["worker"]["pid"] not in e["after"]["pids"],e)
                if WIDE:
                    own = read(path/"mapping.json")
                    p = read(path/"worker_admission.json")
                    job = next(j for j in plan["jobs"] if j["number"]==e["number"])
                    refs = [read(scratch()/"peaks"/(t+".json")) for t in p["policy"]["references"]]
                    require(own["uuid"] == e["uuid"] and own["ticks"][str(e["process"]["pid"])]==e["process"]["ticks"]
                            and p["samples"]==start["before"] and p["policy"]["ok"] and
                            p["policy"] == decision(p["samples"],budget(job,own["model"],refs),e["policy"]),path)
            if e["exit_code"] == 0:
                compute = read(path/"compute.json")
                end = read(path/"exit.json")
                require(e["actual"] and e["compute"] and end["code"] == 0
                        and compute["process"] == end["process"] == e["process"]
                        and compute["physical"]["uuid"] == end["uuid"] == e["uuid"]
                        and e["process"]["pid"] in compute["physical"]["pids"]
                        and (WIDE or len(compute["physical"]["pids"])==1)
                        and e["reserved"] <= start["started"] <= compute["time"] <= end["time"] <= e["released"], e)
                if WIDE:
                    high = read(path/"peak.json")
                    require(high["token"]==e["token"] and high["signature"]==e["policy"]["signature"] and
                            high["driver_self"]>0 and high["samples"]>0 and high["reserved"]>=high["allocated"]>0 and
                            (path/"heartbeat.json").is_file(),path)
                exits.append(e["number"])
        peak = max(peak,len(cards))
        require(len(cards) == e["count"] <= CAP and {v:k for k,v in cards.items()} == e["active"], e)
    require(not cards and len(exits) == len(set(exits)) == 24 and set(exits) == set(runs), "GPU coverage")
    waits = scratch()/"waiting.jsonl"
    conflicts = 0
    if waits.exists():
        with waits.open(encoding="utf-8") as stream:
            conflicts = sum(reason == "contended" for line in stream for reason in json.loads(line)["reasons"].values())
    summary = dict(peak=peak,attempts=len(attempts),first_exit=state["first_exit"],events=state["events"],
                   contention_samples=conflicts)
    if WIDE:
        releases = [e for e in state["events"] if e["event"]=="release"]
        require(len(releases)==len(attempts) and next(e["token"] for e in releases if e["actual"])==state["first_exit"],
                "reservation reconciliation")
        summary.update(shared=sum(e["actual"] and e["policy"]["shared"] for e in releases),
                       retries=sum(e["exit_code"]==75 for e in releases),
                       retreats=sum((scratch()/"attempts"/e["number"]/e["token"]/"retreat.json").exists() for e in releases),
                       failures=sum(e["exit_code"] not in (0,75) for e in releases))
    return summary


def table(path,records):
    stream = io.StringIO()
    w = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    ar.atomic(path,stream.getvalue().encode())


def average(values):
    return f"{stats.mean(values):.6f} ± {stats.stdev(values):.6f}"


def wdl(values):
    return "/".join(str(sum(fn(v) for v in values)) for fn in (lambda v:v>0,lambda v:v==0,lambda v:v<0))


def rates(city):
    path = package(city,True)/"summary/by_seed_split.csv"
    selected = [r for r in rows(verified(city,path,True)) if r["key"]==KEY and r["split"]=="test"
                and r["dataset_id"] in {f"variable_{f}_{KEY}" for f in FREQ}]
    require(len(selected)==20, city)
    return selected


def make_report(city,jobs,ledger):
    title = NAMES[city]
    other = next(k for k in NAMES if k != city)
    rev = dr.CITY_VERSIONS[city]
    out = scratch()/"comparisons"/city
    out.mkdir(exist_ok=True,parents=True)
    evidence,run_rows,points = {},[],[]
    totals = {"test":0,"validation":0}
    counts = dict.fromkeys(totals,0)
    records,inputs = {},{}
    residuals = []
    for job in jobs:
        receipt = read(done(job))
        root = ar.verify(receipt["training"])
        audit = ar.verify(receipt["audit"])
        require(root == final(job) and audit == dr.output_root()/audit_rel(city,job),root)
        require(read(root/"resolved_config.json")==job and receipt["job"]==job["number"],job["run_id"])
        evidence[job["run_id"]] = receipt
        data = read(root/"qc.json")
        f,m = job["frequency"],job["model_name"]
        require(data["run_id"] == job["run_id"] and data["main"]["field"] == "selection_value"
                and not any(data["checks"].values()) and data == read(audit/"qc.json"), job["run_id"])
        require(inputs.setdefault(f,data["inputs"]) == data["inputs"],"unpaired observations")
        run_rows.append(dict(frequency=f,model=m,run=job["run_id"],epoch=data["main"]["epoch_no"],
                        epochs=data["epochs"],gpu_mib=data["peak"]["peak_mib"],max_gap=data["max_metric_gap"],
                        metric_at=data["max_metric_at"],reload_at=data["max_reload_at"],
                        loss_epoch=data["choices"].get("best_by_loss_checkpoint.pt",{}).get("epoch_no"),
                        reload_gap=data["max_reload_gap"],code=",".join(read(root/"run_metadata.json")["execution_commits"])))
        for result in data["scores"]:
            split,seed = result["split"],result["seed"]
            key = (f,m,split,seed)
            require(key not in records and result["points"]==POINTS[city]//60,key)
            records[key] = result
            counts[split] += 1
            totals[split] += result["points"]
            if m == "MSTT":
                residuals.append((result["residual"],f,split,seed,result["residual_index"]))
            for day,r in [("all",result),*result["by_day"].items()]:
                points.append(dict(frequency=f,model=m,split=split,seed=seed,date=day,run=job["run_id"],
                                   mae=r["inflow_mae"],rmse=r["inflow_rmse"],wape=r["inflow_wape"],
                                   points=r["points"],channel_mae=r["channel_mae"],mean_mae=r["mae"]))
    require(len(jobs)==len(evidence)==12 and all(v==60 for v in counts.values())
            and all(v==POINTS[city] for v in totals.values()),totals)
    for split in totals:
        require(len({v["target"] for k,v in records.items() if k[2]==split})==1,split)
    def vector(f,m,split="test",metric="inflow_mae",day=None):
        def get(freq,s):
            row = records[freq,m,split,s]
            return (row if day is None else row["by_day"][day])[metric]
        return [stats.mean(get(freq,s) for freq in FREQ) if f=="等权" else get(f,s) for s in SEEDS]

    if WIDE:
        from .wide_report import comparison
        return comparison(city,jobs,ledger,out,evidence,run_rows,records,vector,totals,counts,inputs,residuals)
    lines = [f"# {title} {rev} · 当前片流入重建", "",
        f"GPU4 · {BATCH} · {GEN} · [另一城 {NAMES[other]}](../../{other}/{BATCH}/report.md) · "
        f"[数据交付](../{RELEASE}/report.md) · [实验索引](../../EXPERIMENT_INDEX.md)", "",
        f"本城保留 {N[city]:,} 条建模道路，目标来自 SUMO 全量 FCD，重建第 12 个五分钟片的道路流入。每天 277 个窗口，"
        "覆盖目标槽 11–287，含零，保留负预测。TimeE 使用六输入四态监督，另两项仅用历史抽样流入及原生时间身份。"
        "三种方案的差异不能单独归因于网络结构。训练采样、模型、日程与拟合种子均为 42。"
        "每轮按采样 42–46 的验证流入 MAE 等权均值取最早最低轮，严格回载并复核后开放测试。", "",
        "## 测试流入 MAE", "",
        "单位为辆每路每五分钟片。先对每一采样的各道路和窗口求均值，再报五采样均值 ± 样本标准差（分母 4）。"
        "等权行先在同号采样内平均四频。标准差反映车辆抽样波动，五次抽样共用同一批日期和物理窗口。"
        "差值为基线减 TimeE，改善为差值除以基线均值，正数表示 TimeE 较好。", "",
        "| 频率 | TimeE | STAEformer | STID | 最低 | 相对 STAEformer 差值与改善 | 相对 STID 差值与改善 |",
        "|---|---:|---:|---:|---|---:|---:|"]
    pairs,main = [],[]
    for f in [*FREQ,"等权"]:
        vectors = [vector(f,m) for m in MODELS]
        means = list(map(stats.mean,vectors))
        winners = "、".join(LABEL[m] for m,v in zip(MODELS,means) if v==min(means))
        comparisons = [f"{v-means[0]:+.6f} / {100*(v-means[0])/v:+.2f}%" for v in means[1:]]
        lines.append("| "+" | ".join([f,*map(average,vectors),winners,*comparisons])+" |")
        main.append(dict(frequency=f,**{m:average(v) for m,v in zip(MODELS,vectors)},lowest=winners,
                         delta_stae=comparisons[0],delta_stid=comparisons[1]))
        for s,a,b,c in zip(SEEDS,*vectors):
            pairs.append(dict(frequency=f,seed=s,TimeE=a,STAEformer=b,STID=c,delta_stae=b-a,delta_stid=c-a))
    ranking = sorted(MODELS,key=lambda m:stats.mean(vector("等权",m)))
    lines.extend(["","四频等权由低到高为 "+"、".join(LABEL[m] for m in ranking)+"。",""])
    for k,m in (("delta_stae","staeformer"),("delta_stid","stid")):
        vals = [p for p in pairs if p["frequency"]!="等权"]
        losses = [f"{p['frequency']}×{p['seed']}" for p in vals if p[k]<0]
        freq = [stats.mean(vector(f,m))-stats.mean(vector(f,"MSTT")) for f in FREQ]
        lines.append(f"- 对 {LABEL[m]} 的胜/平/负，四频为 {wdl(freq)}，20 个配对为 {wdl([p[k] for p in vals])}。"
                     f"TimeE 失利组合为 {'、'.join(losses) or '无'}。")
    selections = rates(city)
    lines += ["","## 抽样和日期","",
              f"实际按趟入选率与道路流入比来自本城 audits/training_data/{RELEASE}/g01/summary/by_seed_split.csv。"
              "波动频率只表示每日分段的时长。两列比率为测试划分五采样均值。","",
              "| 频率 | 每日段数 | 按趟入选 | 道路流入比 |","|---|---:|---:|---:|"]
    for f,segments in FREQ.items():
        subset = [r for r in selections if r["dataset_id"]==f"variable_{f}_{KEY}"]
        require(sorted(int(r["seed"]) for r in subset)==list(SEEDS),f)
        vehicle,flow = [stats.mean(float(r[k]) for r in subset) for k in ("vehicle_rate","flow_ratio")]
        lines.append(f"| {f} | {segments} | {vehicle:.4%} | {flow:.4%} |")
    if city=="dongguan":
        lines += ["",f"按天波动的名义范围为 5%–15%，测试实际按趟入选率为 {vehicle:.2%}。该行与其他频率的差距也可能受观测量影响。"]
    else:
        lines += ["","6 月 11 日为周日，训练中没有周日。6 月 14 日为周三。星期索引分别保留 6、2。"
                  "两天不能视作相互重复，日期差异与观测条件均可能影响误差。"]
    lines += ["","| 测试日 | 频率 | TimeE | STAEformer | STID | 最低 |","|---|---|---:|---:|---:|---|"]
    for day in DATES[city]["test"]:
        for f in [*FREQ,"等权"]:
            daily = {m:vector(f,m,day=day) for m in MODELS}
            low = min(stats.mean(v) for v in daily.values())
            winners = "、".join(LABEL[m] for m,v in daily.items() if stats.mean(v) == low)
            lines.append(f"| {day} 周{WEEK[weekday(day)]} | {f} | "+" | ".join(map(average,daily.values()))+f" | {winners} |")
    lines += ["","按同日、同频率、同采样号配对，每个日期有 20 组。表中依次为 TimeE 的胜、平、负次数。","",
              "| 测试日 | 对 STAEformer | 对 STID |","|---|---:|---:|"]
    for day in DATES[city]["test"]:
        pairs_by_day = [wdl([b-a for f in FREQ for a,b in zip(vector(f,"MSTT",day=day), vector(f,m,day=day))])
                        for m in MODELS[1:]]
        lines.append(f"| {day} | "+" | ".join(pairs_by_day)+" |")
    batches = "、".join(f"{LABEL[m]} {steps}/{tail}" for m,(steps,tail) in zip(MODELS,EXPECTED[city]))
    lines += ["","## 训练与评分","",
              f"训练保留尾批。每轮更新次数与末批窗口数分别为 {batches}。"
              "TimeE 有效批量 16，评估批量 32 按 8 分块。STAEformer 按 3 窗微批累积到 6，"
              "验证连续 20 轮未改善时早停。STID 批量 64。三者均使用 FP32。","",
              "| 频率 | 模型 | 验证 MAE | 测试 RMSE | 测试 WAPE (%) | 主轮/实训 | 峰值 MiB | 运行号 |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in run_rows:
        f,m = r["frequency"],r["model"]
        numbers = [average(vector(f,m,"validation")),average(vector(f,m,metric="inflow_rmse")),
                   average(vector(f,m,metric="inflow_wape"))]
        lines.append(f"| {f} | {LABEL[m]} | "+" | ".join(numbers)+
                     f" | {r['epoch']}/{r['epochs']} | {r['gpu_mib']:.0f} | {r['run']} |")
    lines += ["","## 测试配对差","", "| 频率 | 采样 | STAEformer − TimeE | STID − TimeE |","|---|---:|---:|---:|"]
    for p in pairs:
        lines.append(f"| {p['frequency']} | {p['seed']} | {p['delta_stae']:+.6f} | {p['delta_stid']:+.6f} |")
    failures = [e for e in ledger["events"] if e["event"]=="failure"]
    peak,frequency,split,seed,position = max(residuals, key=lambda r:r[0])
    metric = max(run_rows,key=lambda r:r["max_gap"])
    reload = max(run_rows,key=lambda r:r["reload_gap"])
    lines += ["","## 验收与归档","",
              f"12 个主权重，最终验证和测试各 60 组，各 {POINTS[city]:,} 个模型流入评分点，"
              f"每划分 {len(DATES[city]['test'])*277} 个物理窗口。身份不符、非有限值、缺失、重复及权重错用均为 0。","",
              f"- 逐点复算与原生最大差 {metric['max_gap']:.3g}（限值 1e-8），见 `{metric['run']}` 的 `{metric['metric_at']}`。",
              f"- 主轮验证回载最大差 {reload['reload_gap']:.3g}（限值 1e-6），见 `{reload['run']}` 的 `{reload['reload_at']}`。",
              f"- 片末积存减片初积存、减流入再加流出，整数标签残差为 0。TimeE 投影后绝对残差最大 {peak:.6g}"
              f"（限值 1e-3），位于 {frequency}、{split}、采样 {seed}，零起点的窗口、步、道路列为 `{position}`。",
              "",f"全批 {ledger['attempts']} 次 GPU 预约，24 项各成功一次，并发峰值 {ledger['peak']} 张，硬上限 4。"
              f"所有准入均通过空卡复查，物理 UUID 预约无重叠。等待抽查记录中有 {ledger['contention_samples']} 次锁竞争。"
              f"调度记录含 {len(failures)} 条故障，详见 dispatch.json 与各训练 execution 目录。"
              "实际执行提交和 TimeE 同次验证的最低损失轮见 runs.csv。测试只使用按验证流入 MAE 选出的主权重。",
              "",f"CPU2 相对目录 `{audit_rel(city)}`。sources.json 列出每项训练和独立核对的文件清单回执。"
              "scores.csv 含逐日逐采样指标，TimeE 四态依次为流入、流出、片初积存和片末积存。pairs.csv 保留配对原值。"
              "训练、核对和公共比较均按相对路径、文件集合、长度与 SHA-256 验收。"]
    if failures:
        lines.extend(["","### 本批恢复记录",""])
        for e in failures:
            lines.append(f"- {e['time'][:19]} UTC，任务 `{e['task']}` 已恢复。原记录为 `{e['reason']}`。")
        for e in ledger["events"]:
            if e["event"] != "release" or e["exit_code"] == 0:
                continue
            path = scratch()/"attempts"/e["number"]/e["token"]
            if (path/"before_first_checkpoint").is_dir() and (path/"failure.json").exists():
                detail = read(path/"failure.json")["detail"]
                if "CUDA error: invalid configuration argument" in detail and "scaled_dot_product_attention" in detail:
                    lines.append(f"- 任务 {e['number']} 的时间注意力在首个断点前超过 CUDA 网格上限。"
                                 "修复将独立序列的注意力头成对排列，保持批量、头维度和时间范围。"
                                 "已核对初始参数摘要，从首轮重跑，失败现场保留在原尝试目录。")
    for name,data in (("runs",run_rows),("scores",points),("pairs",pairs),("main",main),("rates",selections)):
        table(out/(name+".csv"),data)
    record(out/"sources.json",evidence)
    record(out/"dispatch.json",ledger)
    record(out/"coverage.json",dict(counts=counts,totals=totals,inputs=inputs))
    for name in ("plan.json","waiting.jsonl","lock_observation.txt"):
        if (scratch()/name).exists():
            shutil.copyfile(scratch()/name,out/name)
    shutil.copytree(scratch()/"versions",out/"versions",dirs_exist_ok=True)
    body = ("\n".join(lines)+"\n").encode()
    ar.atomic(out/"report.md",body)
    identity = dict(city=city,revision=rev,physical_definition_version=PHYSICAL,runs=evidence,
                    generation=GEN,batch=BATCH,module=MODULE)
    archive = ar.archive(out,audit_rel(city),identity)
    ar.verify(archive)
    item = idx.event("audit",[MODULE,city,GEN],BATCH)
    item.update(identity=f"{title} {rev} · {MODULE}/{GEN}",archive=archive,
                runs="12 个训练与 12 份核对回执见 sources.json",conditions=f"{PHYSICAL} · {KEY} · 四频 · 42–46",
                scope=f"验证及测试各 60 组、各 {POINTS[city]:,} 点，已核验")
    idx.update(item,{report(city):body})
    require(delivery.accepted(item),city)
    for job in jobs:
        entry = delivery.training_event(job["result_rel"])
        entry.update(report_link=report(city).removeprefix("analysis/"))
        idx.update(entry)
        require(delivery.accepted(entry),job["run_id"])
    return archive


def recheck_city(city, jobs, ledger, receipt):
    """Verify previously accepted originals without regenerating a sealed comparison."""
    root = ar.verify(receipt)
    require(root == dr.output_root()/audit_rel(city) and read(root/"dispatch.json") == ledger
            and read(root/"plan.json") == read(scratch()/"plan.json"), city)
    sources = read(root/"sources.json")
    require(len(jobs) == len(sources) == 12 and
            sources == {j["run_id"]:read(done(j)) for j in jobs}, "comparison sources")
    item = idx.event("audit",[MODULE,city,GEN],BATCH)
    if not (dr.code_root()/report(city)).is_file() or not delivery.accepted(item):
        # Use the verified Markdown to repair missing checkout delivery.
        require(item.get("archive") == receipt, city)
        idx.update(item,{report(city):(root/"report.md").read_bytes()})
        require(delivery.accepted(item), city)
    require(item["archive"] == receipt and item["reports"][report(city)] == ar.sha(root/"report.md"), city)
    for job in jobs:
        source = sources[job["run_id"]]
        entry = delivery.training_event(job["result_rel"])
        require(entry.get("archive") == source["training"] and entry.get("audit_receipt") == source["audit"]
                and ar.verify(source["audit"]) == dr.output_root()/audit_rel(city,job), job["run_id"])
        if not delivery.accepted(entry):
            idx.update(entry)
            require(delivery.accepted(entry),job["run_id"])


def finish():
    ledger = timeline()
    jobs = read(scratch()/"plan.json")["jobs"]
    require(len(jobs)==24 and sum(POINTS.values())==(248518920 if WIDE else 172249680),"overall coverage")
    if WIDE:
        from . import span
        key = span.verify()
        require([j["number"] for j in jobs if j["test_schedule_sha256"]==key]==["22","23","24"],key)
    groups = {c:[j for j in jobs if j["city"]==c] for c in NAMES}
    path = scratch()/"accepted.json"
    totals = dict(batch=BATCH,peak=ledger["peak"],completed=24,validation=120,test=120,points_each=sum(POINTS.values()))
    if path.exists():
        accepted = read(path)
        receipts = accepted["receipts"]
        require(all(accepted[k] == v for k,v in totals.items()) and set(receipts) == set(groups), path)
        for city,subset in groups.items():
            recheck_city(city,subset,ledger,receipts[city])
    else:
        receipts = {c:make_report(c,subset,ledger) for c,subset in groups.items()}
        record(path,dict(**totals,receipts=receipts,time=idx.timestamp()))
    if WIDE:
        span.index(key,report("tartu").removeprefix("analysis/"))
        require(delivery.accepted(idx.event("audit",[span.MODULE,"observations",GEN],BATCH)),key)
    print("verified",receipts,flush=True)
