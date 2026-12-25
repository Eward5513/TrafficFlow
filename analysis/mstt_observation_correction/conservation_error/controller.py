"""CPU2 only. No model, training, calibration, GPU or automatic Git delivery entry points."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import psutil
from threadpoolctl import threadpool_info

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, record, require, sha
from . import BASE, BATCH, BRANCH, DATES, FREQ, MAIN, NAME, OLD, PROJECT, SEEDS, N
from . import sources, science, reduce

HERE = Path(__file__).resolve().parent
CTX = mp.get_context("fork")
GIB = 1024**3


def roots():
    global WORK, OUT, JOINT, ATTEMPT, CODE, HEAD, BULK
    require(socket.gethostname().split(".")[0] == "cpu2" and dr.code_root() == Path.cwd() == HERE.parents[2]
            and idx.ref() == BRANCH and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH, "CPU2 checkout/batch")
    idx.git("merge-base","--is-ancestor",BASE,"HEAD")
    OUT = ar.cpu_root()
    dr.assert_code_and_data_separated()
    WORK = dr.tmp_root()/"trafficflow/tasks"/BATCH
    JOINT = dr.xuancheng26_training_results_3s_root()/"audits"/NAME/BATCH/"products/report/all"
    for p in (OUT, dr.tmp_root()):
        dr.assert_not_code_root_output(p)
        require(p.is_dir() and p == p.resolve() and os.access(p, os.W_OK), p)
    require(OUT.stat().st_dev == dr.tmp_root().stat().st_dev and shutil.disk_usage(OUT).free > 300*GIB, OUT)
    WORK.mkdir(parents=True,exist_ok=True)
    lock = (WORK/"controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    HEAD = idx.head()
    paths = list(HERE.glob("*.py")) + [dr.code_root()/p for p in ("data_root.py","experiment_index.py",
            "experiment_archive.py","experiment_delivery.py")]
    CODE = {p.name:sha(p) for p in paths}
    require(not idx.git("status","--porcelain","--",*[str(p) for p in paths]), "commit source first")
    ATTEMPT = WORK/"attempts"/(str(time.time_ns())+"_"+str(os.getpid()))
    ATTEMPT.mkdir(parents=True)
    BULK = CTX.BoundedSemaphore(8)
    return lock


def command():
    return f"python -B -u -m {__package__}.controller "+ " ".join(sys.argv[1:])


def log(event, **details):
    line = dict(time=time.time(), utc=idx.timestamp(), event=event, **details)
    with (ATTEMPT/"events.jsonl").open("a") as stream:
        print(json.dumps(line,ensure_ascii=False,default=str),file=stream)
    print(line["utc"],event,str(details)[:380],flush=True)


def status(stage, **fields):
    record(WORK/"state.json",dict(pid=os.getpid(),started=psutil.Process().create_time(),stage=stage,
           heartbeat=time.time(),attempt=ATTEMPT.name,head=HEAD,**fields))


def capacity():
    available = len(os.sched_getaffinity(0))
    free = psutil.virtual_memory().available
    quotas = []
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if not row.startswith("0::"):
            continue
        base = Path("/sys/fs/cgroup")
        p = base/row[3:].lstrip("/")
        while p.is_relative_to(base):
            if (p/"cpu.max").exists():
                quota,period = (p/"cpu.max").read_text().split()
                quotas.append([str(p),quota,period])
                if quota != "max":
                    available = min(available, max(1,int(quota)//int(period)))
            if (p/"memory.max").exists():
                limit = (p/"memory.max").read_text().strip()
                if limit != "max":
                    free = min(free, int(limit)-int((p/"memory.current").read_text()))
            p = p.parent
    return available, free, quotas


class Monitor:
    def __init__(self):
        self.parent = psutil.Process()
        self.cores,self.free,self.quotas = capacity()
        self.max_workers = min(120,max(1,self.cores-8 if self.cores>12 else self.cores-1))
        self.last = self.counters()
        self.peak = 0
        self.limit = self.max_workers
        self.sample = {}
        self.tick("startup", 0, 0, 0, force=True)

    def counters(self):
        children = {}
        for child in self.parent.children():
            try:
                with child.oneshot():
                    cpu = child.cpu_times()
                    children[child.pid] = (cpu.user+cpu.system,child.memory_info().rss,child.num_threads())
            except psutil.NoSuchProcess:
                continue
        disk = psutil.disk_io_counters(perdisk=True).get(DEVICE)
        return time.monotonic(), children, psutil.cpu_times(), disk

    def tick(self, stage, done, running, queued, force=False):
        if not force and time.monotonic()-self.last[0]<1:
            return
        start, old, cpu, disk = self.last
        self.last = self.counters()
        now, children, current, io = self.last
        dt = max(.001, now-start)
        used = {p:max(0,t[0]-old.get(p,(0,))[0])/dt for p,t in children.items()}
        busy = sum(getattr(current,k)-getattr(cpu,k) for k in ("user","nice","system","irq","softirq"))/dt
        iowait = (current.iowait-cpu.iowait)/dt/(psutil.cpu_count() or 1)
        external = max(0.,busy-sum(used.values()))
        _, free, _ = capacity()
        reasons = []
        target = self.max_workers
        if dt>.4 and external > 8:
            target = min(target, max(0,self.cores-int(external)-4))
            reasons.append("external CPU")
        if iowait>.12:
            target = min(target,max(1,self.limit//2))
            reasons.append("I/O wait")
        if free < 32*GIB+max(0,target-running)*2*GIB:
            target = min(target,max(0,running+int((free-32*GIB)//(2*GIB))))
            reasons.append("memory reserve")
        if dt>.4:
            self.limit = target
        self.peak = max(self.peak, running)
        self.sample = dict(at=time.time(), stage=stage, done=done, dispatched=running, waiting=queued,
            host_busy=busy, external=external, iowait=iowait, limit=self.limit, reasons=reasons,
            cpu=sum(used.values()), computing=sum(x>.5 for x in used.values()), dt=dt,
            pids=list(children), threads=max((c[2] for c in children.values()),default=0),
            rss=sum(c[1] for c in children.values()), maxrss=max((c[1] for c in children.values()),default=0),
            available=free, read_MBps=(io.read_bytes-disk.read_bytes)/dt/1e6 if disk and io else None,
            write_MBps=(io.write_bytes-disk.write_bytes)/dt/1e6 if disk and io else None)
        with (ATTEMPT/"resources.jsonl").open("a") as stream:
            print(json.dumps(self.sample),file=stream)
        status(stage,done=done, running=running, queued=queued, resources=self.sample)


def schedule(stage, fn, jobs, cap, on_done=None):
    queue = collections.deque(jobs)
    pending, values = {}, {}
    require(len(queue) == len(set(queue)), stage)
    if not queue:
        return values
    limit = min(MON.max_workers, cap, len(queue))
    log("queue",stage=stage,total=len(queue),workers=limit)
    next_note = 0.
    with ProcessPoolExecutor(limit,mp_context=CTX) as pool:
        while queue or pending:
            while queue and len(pending)<min(MON.limit,limit):
                key = queue.popleft()
                pending[pool.submit(fn,key)] = key
            MON.tick(stage,len(values),len(pending),len(queue))
            if time.time() >= next_note:
                log("progress",stage=stage,done=len(values),pending=len(pending),waiting=len(queue),
                    cpu=round(MON.sample["cpu"],2),limit=MON.limit)
                next_note=time.time()+15
            if not pending:
                time.sleep(1)
                continue
            finished,_ = wait(pending,timeout=.5,return_when=FIRST_COMPLETED)
            for future in finished:
                key = pending.pop(future)
                try:
                    value = future.result()
                    values[key] = value
                    if on_done:
                        on_done(key,value)
                except BaseException:
                    log("failed",stage=stage,key=key)
                    for task in pending:
                        task.cancel()
                    raise
    MON.tick(stage,len(values),0,0,force=True)
    log("finished",stage=stage,count=len(values))
    return values


def register(key, text, archive=None, f=None, a=None, reports=None, failed=False):
    item = idx.event("audit",key,BATCH)
    item.update(identity=NAME+" / "+key, code=HEAD,time=idx.timestamp(),
                conditions=f"variable_{f or '{30min,1h,2h,day}'}_p5_p15 · p5_p15 · independent_fcd_v1 · "
                           "MSTT AllSpC2All · 模型及训练采样 42 · 评估 42–46",
                scope="CPU2 离线复用，新增训练及前向 0。"+text)
    if a:
        model = PLAN["frequencies"][f]["models"][a]
        item.update(identity=f"{key} · {a} {model['experiment']} · {model['run']}",runs=model["path"])
    else:
        item["runs"] = "来源与清单见本批复用行和 identity.runs"
    if archive:
        item["archive"] = archive
    if failed:
        item["failure"] = "保留现场 "+ATTEMPT.name
    else:
        item.pop("failure",None)
    return idx.update(item,reports,commit=False)


def seal(path, runs, kind, tag):
    rel = str(path.relative_to(OUT))
    ident = dict(module=NAME,batch=BATCH,generation=path.name,stage=kind,signature=tag,
                 runs={r["path"]:dict(checkpoint=r["sha"],epoch=r["epoch"],receipt=r.get("archive"))
                       for r in runs})
    marker = OUT/ar.REGISTRY/"objects"/identifier(rel)/"verified.json"
    if marker.exists():
        old = read(marker)
        require(old["identity"] == ident, rel)
        files = old["files"]
        result = dict(path=rel,receipt=str(marker.relative_to(OUT)),sha256=sha(marker),files=len(files),
                      bytes=sum(e["bytes"] for e in files.values()))
        sources.verify(result)
    else:
        result = ar.archive(path,rel,ident)
    record(WORK/"receipts"/(path.name+".json"),result)
    return result


def subset(f=None):
    return [pin for name,info in PLAN["frequencies"].items() if not f or f==name
            for pin in info["models"].values()]


def source_check(job):
    f,a = job
    info = PLAN["frequencies"][f]
    if a=="keys":
        return sources.shared(f,info)
    return sources.original(f,a,info)


def source_record(key,value):
    f,a=key
    path=WORK/"checked"/SOURCE_TAG/(f+"_"+a+".json")
    if path.exists():
        require(read(path)==value,path)
    else:
        record(path,value)
    if a!="keys":
        pin=PLAN["frequencies"][f]["models"][a]
        register("reuse_"+f+"_"+a,"已核对主轮和训练原件。"+("历史目录无独立旧权重侧车。" if a in OLD else
                 "原回执 "+pin["archive"]["receipt"]),f=f,a=a)


def immutable(path, body):
    if path.exists():
        require(read(path)==body, path)
    else:
        record(path,body)


def prepare():
    global PLAN, SOURCE_TAG, INPUT, COMPUTE_TAG, DIRS
    PLAN=sources.plan()
    SOURCE_TAG=identifier([PLAN,CODE["sources.py"],CODE["__init__.py"]])[:24]
    jobs=[(f,a) for f,info in PLAN["frequencies"].items() for a in ("keys",*info["models"])]
    immutable(WORK/"plans"/(SOURCE_TAG+".json"),PLAN)
    checked=schedule("sources",source_check,jobs,8,source_record)
    truth=checked[("30min","keys")]
    for f,info in PLAN["frequencies"].items():
        require(checked[(f,"keys")]==truth,f)
        info["truth"]=truth
        info["D128_config_diff"]=sources.differences(info)
        for a,pin in info["models"].items():
            pin.update(checked[(f,a)])
    INPUT=identifier(PLAN)
    root=JOINT/("reuse_"+INPUT[:24])
    immutable(root/"inputs.json",PLAN)
    receipt=seal(root,subset(),"reuse",INPUT)
    for f,info in PLAN["frequencies"].items():
        for a,pin in info["models"].items():
            proof=pin["archive"]["receipt"] if "archive" in pin else "旧档无预测侧车，逐文件双读清单见 inputs.json"
            register("reuse_"+f+"_"+a,f"主轮 {pin['epoch']+1}，核对 {pin['files_checked']} 件。"+proof,receipt,f,a)
    COMPUTE_TAG=identifier([INPUT,{k:CODE[k] for k in ("science.py","sources.py","__init__.py")},np.__version__])
    DIRS={}
    for f,info in PLAN["frequencies"].items():
        for a,pin in info["models"].items():
            exp=dr.training_candidates(OUT/pin["path"])[1].parents[1]
            DIRS[f,a]=dr.audit_generation_dir(exp,NAME,BATCH,f"points_{f}_{a}_{COMPUTE_TAG[:20]}")
    log("locked",inputs=receipt,signature=COMPUTE_TAG)


def folder(f,a,s,seed,day):
    return DIRS[f,a]/s/str(seed)/DATES[s][day]


def preserve_previous():
    """Keep the first review and its receipts. Only the coordinate and downstream stages changed."""
    global PREVIOUS
    PREVIOUS={}
    prior=WORK/"science.json"
    correction=WORK/"coordinate_review.json"
    if prior.exists() and read(prior)["signature"]!=COMPUTE_TAG:
        evidence=read(prior)
        require(evidence["input"]==read(WORK/"receipts"/f"reuse_{INPUT[:24]}.json"), "input change")
        immutable(correction,dict(prior=evidence,successor=COMPUTE_TAG,
            reason="BLAS 点积抵消尾差影响严格零值计数。改为先相加再归一化，补齐逐通道损益。"))
    if not correction.exists():
        return
    review=read(correction)
    require(review["successor"]==COMPUTE_TAG, "unexpected coordinate generation")
    immutable(ATTEMPT/"coordinate_review.json",review)
    for f,receipt in review["prior"]["summaries"].items():
        path=sources.verify(receipt)
        note="已替换，旧版点积抵消尾差影响严格零计数。有效分解签名 "+COMPUTE_TAG[:20]+"。"
        register(path.name,note,receipt,None if f=="all" else f)
        if f!="all":
            for a,item in read(path/"parents.json")[f].items():
                old=ar.safe(OUT,item["path"])
                PREVIOUS[f,a]=old
                register(old.name,note,item,f,a)
    require(PREVIOUS.keys()==DIRS.keys(),"prior coverage")


def compare_previous(old,worker,row):
    done=read(old/"done.json")
    require(done["key"]==row["key"],old)
    prior=read(old/"statistics.json")["sums"]
    for stage in "RQU":
        for metric in ("I","O","N0","N1","four","mse","r","r2"):
            k=stage+"."+metric
            require(prior[k]==row["sums"][k],(old,k))
    c=np.load(old/"coefficients.npy",mmap_mode="r")
    step=sources.members(old/"points.npz",["t"])["t"]
    results={}
    for label,first,second in (("R",c[:4],worker.points["R"]),("U",c[4:],worker.points["U"]),
                               ("t",step,worker.points["t"])):
        results[label]=dict(changed=int((first!=second).sum()),max=float(abs(first-second).max()),
                            zero_recovered=((first!=0)&(second==0)).sum(1).tolist(),
                            nonzero_recovered=((first==0)&(second!=0)).sum(1).tolist())
    return results


def row_key(f,a,s,seed,day):
    return dict(frequency=f,group=a,split=s,seed=seed,date=DATES[s][day])


def existing(target,key):
    done=target/"done.json"
    if not done.exists():
        return False
    saved=read(done)
    require(saved["key"]==key and saved["signature"]==COMPUTE_TAG and
            all((target/k).stat().st_size==v["bytes"] and sha(target/k)==v["sha256"]
                for k,v in saved["files"].items()),target)
    return True


def day_job(job):
    f,s,seed,day,arms=job
    started=time.time()
    info=PLAN["frequencies"][f]
    outputs=[]
    missing=[]
    for a in arms:
        target=folder(f,a,s,seed,day)
        if not existing(target,row_key(f,a,s,seed,day)):
            missing.append(a)
    if missing:
        shared,sl,y,x=sources.inputs(info,s,seed,day)
        bins=None
        for a in arms:
            if a not in missing and a!="E0":
                continue
            pred=sources.predictions(info,a,s,seed,shared,sl)
            if a=="E0":
                bins=science.masks(pred["z"],y)
            if a not in missing:
                continue
            key=row_key(f,a,s,seed,day)
            worker=science.Day(key,info["edges"],pred,y,x)
            row=worker.compute(info["scales"],bins)
            if PREVIOUS:
                old=PREVIOUS[f,a]/s/str(seed)/DATES[s][day]
                row["coordinate_review"]=compare_previous(old,worker,row)
            target=folder(f,a,s,seed,day)
            tmp=WORK/"staging"/uuid.uuid4().hex
            tmp.mkdir(parents=True)
            with BULK:
                np.save(tmp/"coefficients.npy",np.concatenate([worker.points.pop("R"),worker.points.pop("U")]))
                np.savez(tmp/"points.npz",**worker.points)
                record(tmp/"statistics.json",row)
                files=ar.snapshot(tmp)
                record(tmp/"done.json",dict(key=key,signature=COMPUTE_TAG,files=files,head=HEAD,
                       pid=os.getpid(),time=time.time()))
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp.rename(target)
            outputs.append(a)
            del worker
    return dict(pid=os.getpid(),start=started,end=time.time(),new=outputs,threads=psutil.Process().num_threads(),
                rss=psutil.Process().memory_info().rss)


def save_progress(job, result):
    require(result["threads"]==1, result)
    with (ATTEMPT/"workers.jsonl").open("a") as fp:
        print(json.dumps(dict(job=job,**result)),file=fp)


def jobs():
    return [(f,s,seed,j,arms) for s,dates in DATES.items() for seed in SEEDS for j in range(len(dates))
            for f in FREQ for arms in ((MAIN,OLD,PROJECT) if f=="30min" else (MAIN,OLD))]


def points():
    work=jobs()
    require(len(work)==405 and sum(j[-1]==MAIN for j in work)==180 and
            sum(len(j[-1]) for j in work)==1395, "matrix")
    record(ATTEMPT/"jobs.json",work)
    first=work[:4]
    sample=schedule("first",day_job,first,4,save_progress)
    log("first",sample=list(sample.values()))
    schedule("days",day_job,work[4:],120,save_progress)


def locations(f,a,s):
    return [folder(f,a,s,seed,j) for seed in SEEDS for j in range(len(DATES[s]))]


def point_seal(job):
    f,a=job
    path=DIRS[job]
    pin=PLAN["frequencies"][f]["models"][a]
    days=[p for s in DATES for p in locations(f,a,s)]
    require(len(days)==45 and set(path.glob("*/*/*"))==set(days),path)
    for p in days:
        done=read(p/"done.json")
        require(done["signature"]==COMPUTE_TAG and done["key"]==read(p/"statistics.json")["key"]
                and all(sha(p/k)==v["sha256"] and (p/k).stat().st_size==v["bytes"] for k,v in done["files"].items()),p)
    immutable(path/"source.json",dict(input=INPUT,model=pin["path"],sha=pin["sha"],signature=COMPUTE_TAG,
              keys={s:PLAN["frequencies"][f]["split"][s]["keys"] for s in DATES},
              masks="same-key E0" if a in MAIN else None))
    return seal(path,[pin],"points",COMPUTE_TAG)


def tail_job(job):
    f,a,s=job
    paths=[p/"coefficients.npy" for freq in (FREQ if f=="all" else [f]) for p in locations(freq,a,s)]
    return reduce.tails(paths)


def point_done(job, receipt):
    f,a=job
    register(receipt["path"].split("/")[-1],"45 个日期分片及逐点恒等式通过。",receipt,f,a)


def reduce_all():
    receipts=schedule("points_archive",point_seal,list(DIRS),6,point_done)
    tag=identifier([COMPUTE_TAG,CODE["reduce.py"]])
    summary={}
    inventory={f:{} for f in FREQ}
    for f,a in DIRS:
        inventory[f][a]={s:[read(p/"statistics.json") for p in locations(f,a,s)] for s in DATES}
    for f in (*FREQ,"all"):
        freqs=FREQ if f=="all" else [f]
        result=reduce.aggregate(freqs,inventory)
        reconciliation=reduce.reconcile(f,PLAN["frequencies"][f],result) if f!="all" else None
        path=JOINT/f"summary_{f}_{tag[:20]}"
        immutable(path/"summary.json",result)
        if reconciliation:
            immutable(path/"reconciliation.json",reconciliation)
        arms=list(result["test"]["models"])
        files=schedule("quantiles_"+f,tail_job,[(f,a,s) for a in arms for s in DATES],24)
        immutable(path/"tails.json",dict(levels=list(reduce.LEVELS),
                  values={s:{a:files[f,a,s] for a in arms} for s in DATES}))
        immutable(path/"parents.json",{k:{a:receipts[k,a] for a in arms} for k in freqs})
        receipt=seal(path,subset(None if f=="all" else f),"summary",tag)
        summary[f]=receipt
        register(path.name,"分解、对账和配对质检通过。D128 两组均已逐点核验。",receipt,None if f=="all" else f)
        log("summary",frequency=f,receipt=receipt)
    return dict(input=read(WORK/"receipts"/f"reuse_{INPUT[:24]}.json"),summaries=summary,head=HEAD,
                code=CODE, signature=COMPUTE_TAG, qc=science.QC, matrix=dict(main=20,shared=180,
                model_days=900,D128=8,P_extra=3,P3="E0/30min",all_model_days=1395),complete=True)


def run():
    require(np.max(abs(science.B@science.B.T-np.eye(4)))<1e-15,"orthogonality")
    status("source_review")
    prepare()
    preserve_previous()
    points()
    checked=reduce_all()
    status("verified",shared=180,all_model_days=1395)
    log("science_verified",matrix=checked["matrix"])
    checked["attempt"]=ATTEMPT.name
    record(WORK/"science.json",checked)


def load_verified():
    global PLAN
    science_record=read(WORK/"science.json")
    require(science_record["complete"] and all(science_record["code"][k]==CODE[k] for k in
            ("sources.py","__init__.py","science.py","reduce.py")), "science changed")
    PLAN=read(sources.verify(science_record["input"])/"inputs.json")
    results={}
    parents={}
    for f,receipt in science_record["summaries"].items():
        path=sources.verify(receipt)
        results[f]=read(path/"summary.json")
        if f!="all":
            parents[f]=read(path/"parents.json")[f]
    require(set(results)==set(FREQ)|{"all"} and len(subset())==31
            and sum(len(v) for v in parents.values())==31,"full coverage")
    return science_record,results,parents


def verify_parent(job):
    sources.verify(job[1] if isinstance(job,tuple) else job)
    return True


def finalize(body):
    from .report import render
    evidence,results,parents=load_verified()
    receipts={item["path"]:item for v in parents.values() for item in v.values()}
    global PARENTS
    PARENTS=receipts
    schedule("final_readback",verify_points,list(receipts),8)
    review=body.read_text(encoding="utf-8")
    require(len(review)>700 and BATCH in review and body.resolve().is_relative_to(WORK),body)
    tag=identifier([evidence,review,CODE["report.py"],CODE["controller.py"]])
    path=JOINT/("review_"+tag[:24])
    reports=render(review,path,PLAN,evidence,results,parents)
    require(len(reports)==5, "five narratives")
    for name,data in reports.items():
        idx.report_bytes(data)
        target=path/Path(name).relative_to(Path("analysis")/NAME/"report/cpu2"/BATCH/path.name)
        if target.exists():
            require(target.read_bytes()==data,target)
        else:
            ar.atomic(target,data)
    immutable(path/"acceptance.json",dict(**evidence,point_archives=parents,review_head=HEAD,
              review_code=CODE,review_digest=sha(body),checked_points=len(PARENTS)))
    history=path/"execution"
    if not history.exists():
        tmp=WORK/"staging"/uuid.uuid4().hex
        tmp.mkdir(parents=True)
        for p in sorted((WORK/"attempts").iterdir()):
            if p<=ATTEMPT:
                shutil.copytree(p,tmp/p.name)
        tmp.rename(history)
    receipt=seal(path,subset(),"review",tag)
    sources.verify(receipt)
    item=register(path.name,"验收完成。20 主轮，180 共享日期，900 主模型日期。另核 11 个历史运行，P3 同 E0。"
                  "运行现场、异常与恢复见 execution。",receipt,reports=reports)
    for f,v in parents.items():
        for a,obj in v.items():
            pin=PLAN["frequencies"][f]["models"][a]
            register("reuse_"+f+"_"+a,f"主轮 {pin['epoch']+1}，SHA-256 {pin['sha']}。"
                     +("旧目录无独立预测侧车，双读原位清单见 inputs.json。" if a in OLD else
                       "原回执 "+pin["archive"]["receipt"]+"。")+"终稿 "+path.name,
                     evidence["input"],f,a)
    record(WORK/"review.json",dict(archive=receipt,reports=item["reports"],index=sha(dr.code_root()/idx.INDEX),
           head=HEAD,attempt=ATTEMPT.name,scientific=True,archived=True,commit="pending"))
    status("reported",receipt=receipt)
    log("reported",receipt=receipt)


def verify_points(k):
    return verify_parent(PARENTS[k])


def confirm(commit):
    evidence,results,parents=load_verified()
    review=read(WORK/"review.json")
    path=sources.verify(review["archive"])
    require(read(path/"acceptance.json")["point_archives"]==parents and
            read(path/"acceptance.json")["summaries"]==evidence["summaries"],"review chain")
    expected=set(review["reports"])|{idx.INDEX}
    files=set(idx.git("diff-tree","--no-commit-id","--name-only","-r",commit).decode().splitlines())
    require(files==expected and commit==idx.head(),files)
    index=idx.blob_at(commit,idx.INDEX).decode()
    for name,digest in review["reports"].items():
        p=dr.code_root()/name
        require(sha(p)==digest and p.read_bytes()==idx.blob_at(commit,name)
                and p.read_bytes()==(path/Path(name).relative_to(Path("analysis")/NAME/"report/cpu2"/BATCH/path.name)).read_bytes()
                and name.removeprefix("analysis/") in index,name)
        for link in __import__("re").findall(r"\]\(([^)]+)\)",p.read_text()):
            require((p.parent/link).resolve().is_file(),link)
    for receipt in [review["archive"],evidence["input"],*evidence["summaries"].values(),
                    *(r for v in parents.values() for r in v.values())]:
        require(receipt["path"] in index and receipt["receipt"] in index,receipt)
    require(all(pin["path"] in index for pin in subset()), "training paths")
    record(WORK/"delivery.json",dict(**{k:v for k,v in review.items() if k!="commit"},commit=commit,
           index_verified=True,finished=idx.timestamp(),matrix=evidence["matrix"]))
    status("complete",commit=commit)
    log("accepted",commit=commit)


def main():
    global MON, DEVICE
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",action="store_true")
    group.add_argument("--review",type=Path)
    group.add_argument("--confirm")
    args=parser.parse_args()
    lock=roots()
    try:
        mount=subprocess.check_output(["findmnt","-n","-T",str(OUT),"-o","SOURCE,FSTYPE,TARGET"],text=True).strip()
        DEVICE=Path(mount.split()[0]).name
        MON=Monitor()
        pools=threadpool_info()
        require(all(p["num_threads"]==1 for p in pools),pools)
        record(ATTEMPT/"version.json",dict(batch=BATCH,command=command(),head=HEAD,branch=BRANCH,code=CODE,
               mount=mount,roots=dr.runtime_roots(),cpu2_root=str(OUT),host=socket.gethostname(),
               cores=MON.cores,quotas=MON.quotas,python=sys.executable,version=sys.version,numpy=np.__version__,
               pools=pools,available=MON.free,disk=shutil.disk_usage(OUT).free,load=os.getloadavg(),
               pid=os.getpid(),created=MON.parent.create_time(),time=time.time(),controller=str(WORK)))
        log("start",pid=os.getpid(),command=command(),capacity=MON.max_workers)
        if args.run:
            run()
        elif args.review:
            finalize(args.review)
        else:
            confirm(args.confirm)
        record(ATTEMPT/"exit.json",dict(time=time.time(),exit=0,peak=MON.peak))
    except BaseException:
        failure=traceback.format_exc()
        record(ATTEMPT/"failure.json",dict(time=time.time(),error=failure))
        status("failed",reason=failure[-900:])
        if not args.confirm:
            register("attempt_"+ATTEMPT.name,"失败已保全。恢复状态以最后验收代次为准。",failed=True)
        raise
    finally:
        lock.close()


if __name__=="__main__":
    main()
