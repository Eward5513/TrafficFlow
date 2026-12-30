"""Paired CPU2 tables and Markdown from verified primary checkpoints only."""
import csv
import io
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
from .protocol import (BATCH, CAP, DATES, FREQ, GEN, KEY, MODELS, MODULE, PHYSICAL, POINTS, RELEASE, SEEDS,
                       audit_rel, final, package, report, scratch, weekday)

NAMES = {"dongguan":"东莞横沥","tartu":"Tartu"}
LABEL = {"MSTT":"TimeE","staeformer":"STAEformer","stid":"STID"}
WEEK = "一二三四五六日"


def timeline():
    state = read(scratch()/"dispatch.json")
    cards,peak,exits,attempts = {},0,[],[]
    require(state["cap"] == CAP and state["batch"] == BATCH and state["closed"] and not state["failed"],"dispatch")
    for e in state["events"]:
        if e["event"] == "reserve":
            uid = e["uuid"]
            require(uid not in cards and e["number"] not in cards.values(),"reservation overlap")
            cards[uid] = e["number"]
            path = scratch()/"attempts"/e["number"]/e["token"]
            proof = read(path/"admission.json")
            require(proof["uuid"] == uid and len(proof["series"]) >= 2 and
                    all(empty(r) and r["uuid"] == uid for r in [*proof["series"],proof["under_lock"]]),uid)
            attempts.append(e["token"])
        if e["event"] == "release":
            require(cards.pop(e["uuid"]) == e["number"],e)
            path = scratch()/"attempts"/e["number"]/e["token"]
            if e["actual"]:
                start = read(path/"start.json")
                require(all(empty(r) for r in start["before"]) and start["uuid"] == e["uuid"]
                        and start["worker"]["pid"] not in e["after"]["pids"],e)
            if e["exit_code"] == 0:
                require(e["actual"] and (path/"compute.json").is_file(),e)
                exits.append(e["number"])
        peak = max(peak,len(cards))
        require(len(cards) == e["count"] <= CAP and {v:k for k,v in cards.items()} == e["active"], e)
    require(not cards and set(exits) == {f"{i:02}" for i in range(1,25)}, "GPU coverage")
    return dict(peak=peak,attempts=len(attempts),first_exit=state["first_exit"],events=state["events"])


def table(path,records):
    stream = io.StringIO()
    w = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    ar.atomic(path,stream.getvalue().encode())


def average(values):
    return f"{stats.mean(values):.6f} ± {stats.stdev(values):.6f}"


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
    for job in jobs:
        receipt = read(done(job))
        root = ar.verify(receipt["training"])
        require(root == final(job) and ar.verify(receipt["audit"]) == dr.output_root()/audit_rel(city,job),root)
        require(read(root/"resolved_config.json")==job and receipt["job"]==job["number"],job["run_id"])
        evidence[job["run_id"]] = receipt
        data = read(root/"qc.json")
        f,m = job["frequency"],job["model_name"]
        require(inputs.setdefault(f,data["inputs"]) == data["inputs"],"unpaired observations")
        run_rows.append(dict(frequency=f,model=m,run=job["run_id"],epoch=data["main"]["epoch_no"],
                        epochs=data["epochs"],gpu_mib=data["peak"]["peak_mib"],max_gap=data["max_metric_gap"],
                        reload_gap=data["max_reload_gap"],code=",".join(read(root/"run_metadata.json")["execution_commits"])))
        for result in data["scores"]:
            split,seed = result["split"],result["seed"]
            key = (f,m,split,seed)
            require(key not in records and result["points"]==POINTS[city]//60,key)
            records[key] = result
            counts[split] += 1
            totals[split] += result["points"]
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

    lines = [f"# {title} {rev} · 当前片流入重建", "",
        f"GPU4 · {BATCH} · {GEN} · [另一城 {NAMES[other]}](../../{other}/{BATCH}/report.md) · "
        f"[数据交付](../{RELEASE}/report.md) · [实验索引](../../EXPERIMENT_INDEX.md)", "",
        "每个目标是本城 SUMO 全量 FCD 在第 12 个五分钟片的道路流入。每个自然日 277 个窗口，"
        "覆盖目标槽 11–287，含零，保留负预测。TimeE 使用六输入四态监督，另两项仅用历史抽样流入及原生时间身份。"
        "比较的是这三种完整方案，不能单独归因于网络结构。训练、模型、日程与拟合种子各为 42。"
        "每轮按五采样验证流入 MAE 等权均值取最早最低轮，严格回载并复核后开放测试。", "",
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
        def wdl(x):
            return "/".join(str(sum(fn(v) for v in x)) for fn in (lambda v:v>0,lambda v:v==0,lambda v:v<0))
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
    lines += ["","| 测试日 | 频率 | TimeE | STAEformer | STID |","|---|---|---:|---:|---:|"]
    for day in DATES[city]["test"]:
        for f in [*FREQ,"等权"]:
            lines.append(f"| {day} 周{WEEK[weekday(day)]} | {f} | "+" | ".join(average(vector(f,m,day=day)) for m in MODELS)+" |")
    lines += ["","## 训练与评分","",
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
    lines += ["","## 验收与归档","",
              f"12 个主权重，最终验证和测试各 60 组，各 {POINTS[city]:,} 个模型流入评分点，"
              f"每划分 {len(DATES[city]['test'])*277} 个物理窗口。复算与原生最大差 {max(r['max_gap'] for r in run_rows):.3g}"
              f"（限值 1e-8），回载最大差 {max(r['reload_gap'] for r in run_rows):.3g}（限值 1e-6）。",
              "",f"全批 GPU 峰值 {ledger['peak']} 张，硬上限 4。调度记录含 {len(failures)} 条故障，"
              "详见 dispatch.json 与各训练 execution 目录。运行代码逐项见 runs.csv。",
              "",f"CPU2 相对目录 `{audit_rel(city)}`。sources.json 列出每项训练和独立核对的文件清单回执。"
              "scores.csv 含逐日逐采样指标及 TimeE 四态，pairs.csv 保留配对原值。"
              "训练、核对和公共比较均按相对路径、文件集合、长度与 SHA-256 验收。"]
    for name,data in (("runs",run_rows),("scores",points),("pairs",pairs),("main",main),("rates",selections)):
        table(out/(name+".csv"),data)
    record(out/"sources.json",evidence)
    record(out/"dispatch.json",ledger)
    record(out/"coverage.json",dict(counts=counts,totals=totals,inputs=inputs))
    for name in ("plan.json","waiting.jsonl"):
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


def finish():
    ledger = timeline()
    jobs = read(scratch()/"plan.json")["jobs"]
    require(len(jobs)==24 and sum(POINTS.values())==172249680,"overall coverage")
    receipts = {c:make_report(c,[j for j in jobs if j["city"]==c],ledger) for c in NAMES}
    record(scratch()/"accepted.json",dict(batch=BATCH,peak=ledger["peak"],receipts=receipts,
           completed=24,validation=120,test=120,points_each=sum(POINTS.values()),time=idx.timestamp()))
    print("verified",receipts,flush=True)
