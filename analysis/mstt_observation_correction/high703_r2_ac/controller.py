"""CPU2 audit controller. A forked worker retains the controller lease through its last write."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import psutil
import scipy
from threadpoolctl import threadpool_info

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, record, require, sha
from . import ARMS, BASE, BATCH, BRANCH, DATES, FREQ, JOBS, NAME, N, SEEDS
from . import sources, science, reduce, readback
from .sources import old, parent
from . import POLICIES, STAGES

HERE = Path(__file__).resolve().parent
CTX = mp.get_context("fork")
GIB = 1024**3
PHASES = ("idle", "reading", "computing", "waiting_write", "writing", "readback", "archive", "reduce")


def roots():
    global WORK, OUT, JOINT, ATTEMPT, CODE, HEAD, WRITERS, READERS
    require(socket.gethostname().split(".")[0] == "cpu2" and dr.code_root() == Path.cwd() == HERE.parents[2]
            and idx.ref() == BRANCH and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH, "CPU2 checkout/batch")
    idx.git("merge-base", "--is-ancestor", BASE, "HEAD")
    OUT = ar.cpu_root()
    dr.assert_code_and_data_separated()
    WORK = dr.tmp_root()/"trafficflow/tasks"/BATCH
    JOINT = dr.xuancheng26_training_results_3s_root()/"audits"/NAME/BATCH/"products/report/all"
    for p in (OUT, dr.tmp_root()):
        dr.assert_not_code_root_output(p)
        require(p.is_dir() and p == p.resolve() and os.access(p, os.W_OK), p)
    require(OUT.stat().st_dev == dr.tmp_root().stat().st_dev == dr.data_root().stat().st_dev, OUT)
    WORK.mkdir(parents=True, exist_ok=True)
    lock = (WORK/"controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    HEAD = idx.head()
    paths = list(HERE.glob("*.py")) + [dr.code_root()/p for p in ("data_root.py", "experiment_index.py",
            "experiment_archive.py", "experiment_delivery.py")]
    paths.extend(HERE.parent/"conservation_error"/p for p in ("sources.py", "__init__.py"))
    paths.extend(HERE.parent/"kalman_io_bounds"/p for p in
                 ("__init__.py", "science.py", "reduce.py", "sources.py", "report.py"))
    paths.extend([HERE.parent/"dual_kalman_fusion"/p for p in ("__init__.py","sources.py","science.py")])
    paths.extend([dr.code_root()/"MSTT/data/road_flow_classes.py",HERE/"README.md"])
    CODE = {str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p.relative_to(dr.code_root())):
            sha(p) for p in paths}
    require(not idx.git("status", "--porcelain", "--", *[str(p) for p in paths]), "commit source first")
    ATTEMPT = WORK/"attempts"/(str(time.time_ns())+"_"+str(os.getpid()))
    ATTEMPT.mkdir(parents=True)
    WRITERS = CTX.BoundedSemaphore(12)
    READERS = CTX.BoundedSemaphore(40)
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
        self.process = psutil.Process()
        self.cap = 120
        self.last = self.snapshot()
        self.peak = 0
        self.per_task = 3*GIB
        self.last_message = 0

    def snapshot(self):
        children = {}
        for child in self.process.children():
            try:
                with child.oneshot():
                    cpu = child.cpu_times()
                    children[child.pid] = (cpu.user+cpu.system, child.memory_info().rss, child.num_threads())
            except psutil.NoSuchProcess:
                continue
        io = psutil.disk_io_counters(perdisk=True).get(DEVICE)
        return time.monotonic(), children, psutil.cpu_times(), io

    def tick(self, stage, done, running, waiting, force=False):
        start, old, cpu, disk = self.last
        if not force and time.monotonic()-start < 1:
            return
        self.last = self.snapshot()
        now, children, current, io = self.last
        dt = max(.001, now-start)
        used = {p: max(0, t[0]-old.get(p, (0,))[0])/dt for p, t in children.items()}
        busy = sum(getattr(current, k)-getattr(cpu, k) for k in ("user", "nice", "system", "irq", "softirq"))/dt
        iowait = (current.iowait-cpu.iowait)/dt/(psutil.cpu_count() or 1)
        external = max(0., busy-sum(used.values())) if dt >= .4 else 0.
        cores, free, _ = capacity()
        space = shutil.disk_usage(OUT).free
        limits = dict(affinity_quota=min(120, max(1, cores-8)),
                      external=max(0, cores-max(8, int(external)+4)),
                      memory=max(0, running+int((free-32*GIB)//self.per_task)),
                      space=120 if space > (160 if stage in ("first", "days") else 4)*GIB else 0)
        if dt >= .4 and iowait > .12:
            limits["iowait"] = max(1, self.cap//2)
        phases = collections.Counter(PHASES[n] for n in STATE if n)
        if phases["waiting_write"] > 24:
            limits["writers"] = max(8, self.cap-8)
        self.cap = min(limits.values())
        self.peak = max(self.peak, running)
        sample = dict(at=time.time(), stage=stage, done=done, dispatched=running, waiting=waiting,
                      host_busy=busy, external=external, iowait=iowait, limit=self.cap,
                      reasons={k: v for k, v in limits.items() if v < 120}, cpu=sum(used.values()),
                      busy_workers=sum(v > .5 for v in used.values()), dt=dt, phases=dict(phases),
                      pids=list(children), threads=max((c[2] for c in children.values()), default=0),
                      rss=sum(c[1] for c in children.values()), maxrss=max((c[1] for c in children.values()), default=0),
                      available=free, space=space, read_MBps=(io.read_bytes-disk.read_bytes)/dt/1e6 if disk and io else None,
                      write_MBps=(io.write_bytes-disk.write_bytes)/dt/1e6 if disk and io else None)
        with (ATTEMPT/"resources.jsonl").open("a") as file:
            print(json.dumps(sample), file=file)
        status(stage, done=done, running=running, queued=waiting, resources=sample)
        if now > self.last_message or force:
            log("progress", stage=stage, done=done, pending=running, waiting=waiting, phases=dict(phases),
                cpu=round(sample["cpu"], 2), limit=self.cap, reasons=sample["reasons"])
            self.last_message = now+12


def worker_init(counter):
    global SLOT
    with counter.get_lock():
        SLOT = counter.value
        counter.value += 1


def dispatch(fn, job, phase):
    start, cpu = time.time(), time.process_time()
    STATE[SLOT] = PHASES.index(phase)
    try:
        output = fn(job)
        process = psutil.Process()
        return output, dict(pid=os.getpid(), started=process.create_time(), start=start, end=time.time(),
                            cpu=time.process_time()-cpu, threads=process.num_threads(),
                            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    except BaseException:
        record(ATTEMPT/"errors"/(identifier(job)+".json"), dict(job=job, error=traceback.format_exc()))
        raise
    finally:
        STATE[SLOT] = 0


def schedule(stage, fn, jobs, cap, phase="reading", callback=None):
    queue = collections.deque(jobs)
    require(len(set(queue)) == len(queue) and queue, stage)
    limit = min(120, cap, len(queue), max(1, capacity()[0]-8))
    log("queue", stage=stage, jobs=len(queue), workers=limit)
    pending, values = {}, {}
    MON.tick(stage, 0, 0, len(queue), True)
    with ProcessPoolExecutor(limit, mp_context=CTX, initializer=worker_init,
                             initargs=(CTX.Value("i", 0),)) as pool:
        while queue or pending:
            while queue and len(pending) < min(MON.cap, limit):
                key = queue.popleft()
                pending[pool.submit(dispatch, fn, key, phase)] = key
            MON.tick(stage, len(values), len(pending), len(queue))
            if not pending:
                time.sleep(1)
                continue
            finished, _ = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
            for future in finished:
                key = pending.pop(future)
                try:
                    value, stats = future.result()
                    require(stats["threads"] == 1, stats)
                    values[key] = value
                    if phase == "reading" and stage in ("days", "first"):
                        stats.update(value)
                    with (ATTEMPT/"workers.jsonl").open("a") as fp:
                        print(json.dumps(dict(stage=stage, job=key, **stats)), file=fp)
                    if callback:
                        callback(key, value)
                except BaseException:
                    log("failed", stage=stage, key=key)
                    for task in pending:
                        task.cancel()
                    raise
    MON.tick(stage, len(values), 0, 0, True)
    return values


def immutable(path, body):
    if path.exists():
        require(read(path) == body, path)
    else:
        record(path, body)


def pins(f=None):
    return [pin for v in FREQ if not f or v == f for pin in PLAN["frequencies"][v]["models"].values()]


def register(key, text, receipt=None, f=None, model=None, reports=None, failed=False):
    item = idx.event("audit", key, BATCH)
    item.update(identity=NAME+" / "+key, code=HEAD, time=idx.timestamp(),
                conditions=f"variable_{f or '{30min,1h,2h,day}'}_p5_p15 · p5_p15 · independent_fcd_v1 · "
                           "MSTT AllSpC2All in_all_sp_c__out_all · 模型、训练采样、日程各 42 · 评估 42–46",
                runs="见本批复用行与清单 identity.runs", scope="CPU2 离线，新增训练、前向、拟合、GPU 均 0。"+text)
    if model:
        pin = PLAN["frequencies"][f]["models"][model]
        item.update(identity=f"{key} · {pin['experiment']} · {pin['run']}", runs=pin["path"])
        item["scope"] += f" 主轮 {pin['epoch']+1}，SHA-256 {pin['sha']}，清单 {pin['archive']['sha256']}，原回执 {pin['archive']['receipt']}。"
    if receipt:
        item["archive"] = receipt
        item["scope"] += f" 清单 SHA-256 {receipt['sha256']}。"
    if failed:
        item["failure"] = "保留现场 "+ATTEMPT.name
    return idx.update(item, reports, commit=False)


def seal(path, kind, tag, f=None):
    rel = str(path.relative_to(OUT))
    identity = dict(module=NAME, batch=BATCH, generation=path.name, stage=kind, signature=tag,
                    runs={p["path"]: dict(checkpoint=p["sha"], epoch=p["epoch"], receipt=p["archive"])
                          for p in pins(f)})
    marker = OUT/ar.REGISTRY/"objects"/identifier(rel)/"verified.json"
    if marker.exists():
        prior = read(marker)
        require(prior["identity"] == identity, rel)
        files = prior["files"]
        result = dict(path=rel, receipt=str(marker.relative_to(OUT)), sha256=sha(marker), files=len(files),
                      bytes=sum(e["bytes"] for e in files.values()))
    else:
        result = ar.archive(path, rel, identity)
    require(old.verify(result) == path, rel)
    immutable(WORK/"receipts"/(path.name+".json"), result)
    return result


def ordered(f,s):
    return [(f,s,seed,j) for seed in SEEDS for j in range(len(DATES[s]))]


def key_of(job):
    f,s,seed,j = job
    return [f,s,seed,DATES[s][j]]


def day_path(job):
    return "/".join(map(str,key_of(job)[1:]))


def entry(job):
    return PLAN["days"][job[0]][day_path(job)]


def source_job(job):
    f,k = job
    if f=="route":
        return old.verify(PLAN["routes"][k]).name
    if k=="days":
        return parent.inventory(PLAN,f)
    if k=="summary":
        return parent.summary(PLAN,f)
    if k=="bare":
        for name in (("summaries",) if f=="all" else ("summaries","locks","points")):
            path = old.verify(PLAN["bare"][name][f])
            if name=="locks":
                require(read(path/"lock.json")["constants"]==parent.frozen(f,PLAN["frequencies"][f]),path)
        return True
    info = PLAN["frequencies"][f]
    if k=="lock":
        return parent.frozen(f,info)
    if k=="keys":
        return [old.verify(info["split"][s]["keys"]).name for s in DATES]
    if k=="S":
        return sources.specialist(info)
    return parent.training(f,k,info)


def prepare():
    global PLAN, INPUT, TAG
    status("parents")
    PLAN = sources.prepare()
    tasks = [("route",k) for k in PLAN["routes"]]+[(f,k) for f in FREQ
             for k in ("days","summary","lock","E0","H","keys","bare")]+[("all","summary"),("all","bare")]
    record(ATTEMPT/"jobs.json",dict(batch=BATCH,sources=tasks+[(f,"S") for f in FREQ],arms=ARMS,
        jobs=[key_of(j) for j in JOBS],readback=len(JOBS),summary=[*FREQ,"all"],order=list(DATES)))
    require(len(JOBS)==len(set(JOBS))==180 and len(ARMS)==8,"matrix")
    register("inventory","复用与联合审计开始，按分阶段回执接管。")
    checks = schedule("sources",source_job,tasks,28)
    PLAN["checked"] = {f+"_"+k:checks[f,k] for f,k in tasks if k!="days"}
    for f in FREQ:
        PLAN["days"][f],PLAN["proof"][f] = checks[f,"days"]
        require(PLAN["frequencies"][f]["edges"]==PLAN["frequencies"]["30min"]["edges"],f)
    require(all(entry(j)["key"]==key_of(j) for j in JOBS),"days")
    sources.authenticate(PLAN)
    schedule("specialists",source_job,[(f,"S") for f in FREQ],4)
    require(len(pins())==12,"training")
    kernel = {k:v for k,v in CODE.items() if k not in ("controller.py","reduce.py","report.py","README.md")}
    PLAN.update(kernel=kernel,numpy=np.__version__)
    PLAN = json.loads(json.dumps(PLAN))
    TAG = identifier(PLAN)
    path = JOINT/("reuse_"+TAG[:24])
    immutable(path/"inputs.json",PLAN)
    if not (path/"freeze.json").exists():
        record(path/"freeze.json",dict(timestamp=idx.timestamp(),head=HEAD,signature=TAG,
               code=CODE,inputs=sha(path/"inputs.json"),protocol=PLAN["protocol"],locks=PLAN["locks"]))
    require(read(path/"freeze.json")["inputs"]==sha(path/"inputs.json") and
            read(path/"freeze.json")["signature"]==TAG,path)
    INPUT = seal(path,"reuse",TAG)
    for f in FREQ:
        for a in ("E0","H","S"):
            register("reuse_"+f+"_"+a,"训练原件、主轮、H 隔离、路序、锁与日块清单已复验。",INPUT,f,a)
    log("sealed",tag=TAG,receipt=INPUT,locks=PLAN["locks"])


def folder(job):
    return DIRS[job[0]]/day_path(job)


def gate(s):
    require(s==SPLIT and read(OUT/INPUT["path"]/"freeze.json")["signature"]==TAG,s)
    if s=="test":
        token = read(OUT/OPENING["path"]/"opening.json")
        require(token==dict(input=INPUT,validation=SUMMARY["validation"],points=POINTS["validation"],
                    checked=80,outputs=640) and token["checked"]==80, s)


def load(job,reread=False):
    gate(job[1])
    key = key_of(job)
    qc = sources.Check(key,PLAN["frequencies"][job[0]]["edges"])
    with READERS:
        inputs = sources.inputs(PLAN,key,qc,reread)
    return inputs,qc


def day_job(job):
    path = folder(job)
    if path.exists():
        require(read(path/"done.json")["signature"]==DAY_TAG,path)
        return dict(reused=True)
    start = time.time()
    data,qc = load(job)
    read_at = time.time()
    STATE[SLOT] = 2
    arr,row = science.compute(PLAN,key_of(job),data,qc)
    computed = time.time()
    STATE[SLOT] = 3
    with WRITERS:
        writing = time.time()
        STATE[SLOT] = 4
        tmp = WORK/"staging"/uuid.uuid4().hex
        tmp.mkdir(parents=True)
        with (tmp/"points.npz").open("wb") as stream:
            np.savez(stream,**arr)
            stream.flush()
            os.fsync(stream.fileno())
        record(tmp/"statistics.json",row)
        files = ar.snapshot(tmp)
        record(tmp/"done.json",dict(key=key_of(job),signature=DAY_TAG,files=files,source=entry(job)["done"],
               start=start,head=HEAD,pid=os.getpid(),time=time.time(),arms=ARMS))
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp.rename(path)
    return dict(reused=False,read_s=read_at-start,compute_s=computed-read_at,wait_s=writing-computed,
                write_s=time.time()-writing,bytes=sum(v["bytes"] for v in files.values()),
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def verify_day(job):
    path = folder(job)
    done = read(path/"done.json")
    require(done["key"]==key_of(job) and done["signature"]==DAY_TAG and done["arms"]==ARMS
            and done["source"]==entry(job)["done"] and set(done["files"])=={"points.npz","statistics.json"},path)
    with READERS:
        for k,v in done["files"].items():
            require((path/k).stat().st_size==v["bytes"] and sha(path/k)==v["sha256"],path/k)
    data,qc = load(job,True)
    token = readback.verify(PLAN,key_of(job),data,qc,path,read(path/"statistics.json"))
    token.update(day=sha(path/"done.json"),signature=DAY_TAG)
    immutable(WORK/"readback"/DAY_TAG/(identifier(job)+".json"),token)
    return token


def archive_days(f):
    path = DIRS[f]
    jobs = ordered(f,SPLIT)
    require(set(path.glob("*/*/*"))=={folder(j) for j in jobs},path)
    immutable(path/"proof.json",dict(input=INPUT,opening=OPENING,signature=DAY_TAG,frequency=f,
              split=SPLIT,days=[READS[j] for j in jobs]))
    return seal(path,"points",DAY_TAG,f)


def point_index(f,receipt):
    n = len(DATES[SPLIT])*5
    register(Path(receipt["path"]).name,f"{SPLIT} 共享 {n} 块、{n*8} 主输出，四态、增量、分层与胜负全量回读。",receipt,f)


def tail_job(name):
    return reduce.quantiles(name,{f:[folder(j)/"points.npz" for j in ordered(f,SPLIT)] for f in FREQ})


def summary_job(f):
    freqs = FREQ if f=="all" else [f]
    jobs = [j for v in freqs for j in ordered(v,SPLIT)]
    path = JOINT/f"summary_{SPLIT}_{f}_{SUMMARY_TAG[:20]}"
    result = reduce.aggregate(PLAN,f,SPLIT,[ROWS[j] for j in jobs],[READS[j] for j in jobs],TAILS)
    # Keep a previous per-frequency generation only after exact re-verification.
    original = read(OUT/INPUT["path"]/"freeze.json")["code"]["reduce.py"]
    original_tag = identifier([POINTS[SPLIT],original])
    prior = JOINT/f"summary_{SPLIT}_{f}_{original_tag[:20]}"
    if f!="all" and prior!=path and (WORK/"receipts"/(prior.name+".json")).exists():
        receipt = read(WORK/"receipts"/(prior.name+".json"))
        require(old.verify(receipt)==prior,prior)
        if (read(prior/"parents.json")=={f:POINTS[SPLIT][f]} and
                read(prior/"summary.json")==result):
            return receipt
    immutable(path/"summary.json",result)
    immutable(path/"parents.json",{v:POINTS[SPLIT][v] for v in freqs})
    return seal(path,"summary",SUMMARY_TAG,None if f=="all" else f)


def summary_index(f,receipt):
    register(Path(receipt["path"]).name,SPLIT+" 汇总，历史、四态、分位数与逐点贡献闭合。",receipt,None if f=="all" else f)


def restore_days(f):
    path = DIRS[f]
    receipt = seal(path,"points",DAY_TAG,f)
    proof = read(path/"proof.json")
    jobs = ordered(f,SPLIT)
    require(proof["signature"]==DAY_TAG and proof["input"]==INPUT and proof["opening"]==OPENING
            and proof["frequency"]==f and proof["split"]==SPLIT and len(proof["days"])==len(jobs),path)
    for j,v in zip(jobs,proof["days"],strict=True):
        require(v["key"]==key_of(j) and v["day"]==sha(folder(j)/"done.json")
                and v==read(WORK/"readback"/DAY_TAG/(identifier(j)+".json"))
                and v["outputs"]==8 and v["points"]==N and v["signature"]==DAY_TAG,j)
    return receipt


def run_split(s):
    global SPLIT, DIRS, READS, ROWS, TAILS, DAY_TAG, SUMMARY_TAG
    SPLIT = s
    DAY_TAG = identifier([TAG,INPUT,OPENING,s])
    DIRS = {f:JOINT/f"points_{s}_{f}_{DAY_TAG[:20]}" for f in FREQ}
    jobs = [j for j in JOBS if j[1]==s]
    if all((WORK/"receipts"/(p.name+".json")).exists() for p in DIRS.values()):
        POINTS[s] = schedule(s+"_restore",restore_days,FREQ,4,"archive",point_index)
        READS = {j:read(WORK/"readback"/DAY_TAG/(identifier(j)+".json")) for j in jobs}
        log("restored",split=s,days=len(READS),outputs=8*len(READS))
        pending = []
    elif s=="validation":
        first = schedule("first",day_job,jobs[:4],4)
        new = [v for v in first.values() if not v["reused"]]
        if new:
            MON.per_task = max(3*GIB,max(v["peak"] for v in new)*2)
            log("sample", peak=max(r["peak"] for r in new), projected=max(r["bytes"] for r in new)*180,
                compute_seconds=max(r["compute_s"] for r in new),per_task=MON.per_task,
                single_write_MBps=min(r["bytes"]/r["write_s"]/1e6 for r in new))
        pending = jobs[4:]
    else:
        pending = jobs
    if pending:
        schedule("days",day_job,pending,120)
        READS = schedule(s+"_readback",verify_day,jobs,120,"readback")
        POINTS[s] = schedule(s+"_archive",archive_days,FREQ,4,"archive",point_index)
    require(len(READS)==len(jobs) and sum(v["outputs"] for v in READS.values())==8*len(jobs),s)
    SUMMARY_TAG = identifier([POINTS[s],CODE["reduce.py"]])
    ROWS = {j:read(folder(j)/"statistics.json") for j in jobs}
    TAILS = schedule(s+"_tails",tail_job,[w+"."+k for w in POLICIES for k in STAGES],20,"reduce")
    SUMMARY[s] = schedule(s+"_summaries",summary_job,(*FREQ,"all"),4,"reduce",summary_index)
    result = read(OUT/SUMMARY[s]["all"]["path"]/"summary.json")
    require(result["outputs"]==len(jobs)*8 and len(result["keys"])==len(jobs),s)
    log("passed",split=s,blocks=len(jobs),outputs=result["outputs"],net={k:v["G"]["mean"] for k,v in result["pairs"].items()})


def run():
    global POINTS, SUMMARY, OPENING
    log("plan",inputs=[BASE,sources.ROUTING,sources.PARENTS],days=[80,100],outputs=1440)
    log("budget",cpu=120,per_worker_GiB=3,reserve_GiB=32,disk_reserve_GiB=160,output=str(JOINT))
    prepare()
    POINTS,SUMMARY,OPENING = {},{},None
    run_split("validation")
    body = dict(input=INPUT,validation=SUMMARY["validation"],points=POINTS["validation"],checked=80,outputs=640)
    path = JOINT/("open_"+identifier(body)[:24])
    immutable(path/"opening.json",body)
    OPENING = seal(path,"opening",identifier(body))
    register(path.name,"80 验证块、640 项及独立复算通过，开放测试。",OPENING)
    run_split("test")
    matrix = dict(runs=12,locks=4,blocks=180,outputs=1440,per_block=N,validation=80*N,test=100*N,
                  checked=180,missing=0,training=0,forwards=0,fits=0,gpu=0)
    record(WORK/"science.json",dict(input=INPUT,opening=OPENING,points=POINTS,summaries=SUMMARY,head=HEAD,
           code=CODE,signature=TAG,matrix=matrix,attempt=ATTEMPT.name,scientific=True,archived=True))
    register("inventory","复用 12 份训练原件，全部 180 块和 1440 主输出已回读归档。",INPUT)
    status("verified",matrix=matrix,running=0,queued=0)
    log("verified",matrix=matrix)


def verify_object(key):
    s,f = key
    path = old.verify(EVIDENCE["points"][s][f])
    proof = read(path/"proof.json")
    require(proof["input"]==EVIDENCE["input"] and proof["opening"]==(EVIDENCE["opening"] if s=="test" else None)
            and [d["key"] for d in proof["days"]]==[key_of(j) for j in ordered(f,s)]
            and all(d["outputs"]==8 and d["points"]==N and d["day"]==
                    sha(path/day_path(j)/"done.json") for d,j in zip(proof["days"],ordered(f,s),strict=True)),path)
    return len(proof["days"])


def verified():
    global PLAN, EVIDENCE
    EVIDENCE = e = read(WORK/"science.json")
    require(e["scientific"] and e["archived"] and set(e["points"])==set(e["summaries"])==set(DATES)
            and all(e["code"][k]==v for k,v in CODE.items() if k not in ("controller.py","report.py","README.md")),
            "changed science")
    PLAN = read(old.verify(e["input"])/"inputs.json")
    require(len(pins())==12 and identifier(PLAN)==e["signature"] and
            read(old.verify(e["opening"])/"opening.json")==dict(input=e["input"],validation=e["summaries"]["validation"],
            points=e["points"]["validation"],checked=80,outputs=640),"input gate")
    results = {}
    for s in DATES:
        results[s] = {}
        require(set(e["summaries"][s])=={*FREQ,"all"} and set(e["points"][s])==set(FREQ),s)
        for f,receipt in e["summaries"][s].items():
            path = old.verify(receipt)
            require(read(path/"parents.json")=={v:e["points"][s][v] for v in (FREQ if f=="all" else [f])},f)
            results[s][f] = read(path/"summary.json")
    return results


def finalize(body):
    from .report import render
    results = verified()
    require(sum(schedule("final_readback",verify_object,[(s,f) for s in DATES for f in FREQ],4,"archive").values())==180,"coverage")
    review = body.read_text(encoding="utf-8")
    require(len(review) > 500 and BATCH in review and body.resolve().is_relative_to(WORK), body)
    tag = identifier([EVIDENCE, review, CODE["report.py"], CODE["controller.py"]])
    path = JOINT/("review_"+tag[:24])
    base = Path("analysis")/NAME/"report/cpu2"/BATCH/path.name
    reports = render(review, base, PLAN, EVIDENCE, results)
    require(len(reports) == 5, "reports")
    for name, data in reports.items():
        idx.report_bytes(data)
        target = path/Path(name).relative_to(base)
        if target.exists():
            require(target.read_bytes() == data, target)
        else:
            ar.atomic(target, data)
    immutable(path/"acceptance.json", dict(**EVIDENCE, review_head=HEAD, review_code=CODE,
              review_digest=sha(body), checked_days=len(JOBS), review_generation=path.name))
    history = path/"execution"
    if not history.exists():
        tmp = WORK/"staging"/uuid.uuid4().hex
        shutil.copytree(WORK/"attempts", tmp)
        tmp.rename(history)
    receipt = seal(path, "review", tag)
    item = register(path.name, "终稿验收，12 份复用、4 旧锁、180 块、1440 项，零拟合。失败与恢复见 execution。", receipt, reports=reports)
    record(WORK/"review.json", dict(archive=receipt, reports=item["reports"], head=HEAD, attempt=ATTEMPT.name,
           scientific=True, archived=True, commit="pending"))
    status("reported", receipt=receipt, running=0, queued=0)
    log("reported", receipt=receipt)


def confirm(commit):
    verified()
    review = read(WORK/"review.json")
    path = old.verify(review["archive"])
    accepted = read(path/"acceptance.json")
    require(all(accepted[k] == v for k, v in EVIDENCE.items()) and accepted["review_code"] == CODE, "review chain")
    expected = set(review["reports"]) | {idx.INDEX}
    files = set(idx.git("diff-tree", "--no-commit-id", "--name-only", "-r", commit).decode().splitlines())
    require(files == expected and commit == idx.head(), files)
    index = idx.blob_at(commit, idx.INDEX).decode()
    before = idx.blob_at(commit+"^", idx.INDEX).decode()
    require([r for r in index.splitlines() if BATCH not in r] == before.splitlines(), "other index rows")
    for name, digest in review["reports"].items():
        p = dr.code_root()/name
        require(sha(p) == digest and p.read_bytes() == idx.blob_at(commit, name)
                and p.read_bytes() == (path/Path(name).relative_to(Path("analysis")/NAME/"report/cpu2"/BATCH/path.name)).read_bytes()
                and name.removeprefix("analysis/") in index, name)
        for link in __import__("re").findall(r"\]\(([^)]+)\)", p.read_text()):
            require((p.parent/link).resolve().is_file(), link)
    for receipt in [review["archive"], EVIDENCE["input"], EVIDENCE["opening"],
                    *(r for k in ("points","summaries") for s in DATES for r in EVIDENCE[k][s].values())]:
        require(all(receipt[k] in index for k in ("path", "receipt", "sha256")), receipt)
    require(all(pin["path"] in index and pin["archive"]["receipt"] in index for pin in pins()), "training paths")
    review.update(commit=commit, index_verified=True, finished=idx.timestamp(), matrix=EVIDENCE["matrix"],
                  index_sha=sha(dr.code_root()/idx.INDEX))
    record(WORK/"delivery.json", review)
    status("complete", commit=commit, running=0, queued=0)
    log("accepted", commit=commit)


def main():
    global MON, DEVICE, STATE
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", action="store_true")
    group.add_argument("--review", type=Path)
    group.add_argument("--confirm")
    args = parser.parse_args()
    lock = roots()
    try:
        mount = subprocess.check_output(["findmnt", "-n", "-T", str(OUT), "-o", "SOURCE,FSTYPE,TARGET"], text=True).strip()
        DEVICE = Path(mount.split()[0]).name
        require(mount.split()[0].startswith("/dev/") and mount.split()[2] != "/", mount)
        STATE = CTX.RawArray("i", 120)
        MON = Monitor()
        pools = threadpool_info()
        require(all(p["num_threads"] == 1 for p in pools) and not os.environ["CUDA_VISIBLE_DEVICES"], pools)
        cores, free, quotas = capacity()
        record(ATTEMPT/"version.json", dict(batch=BATCH, command=command(), head=HEAD, branch=BRANCH, code=CODE,
               mount=mount, roots=dr.runtime_roots(), cpu2_root=str(OUT), host=socket.gethostname(),
               cores=cores, quotas=quotas, python=sys.executable, version=sys.version, numpy=np.__version__, scipy=scipy.__version__,
               pools=pools, available=free, disk=shutil.disk_usage(OUT).free, load=os.getloadavg(),
               pid=os.getpid(), created=MON.process.create_time(), time=time.time(), controller=str(WORK)))
        log("start", pid=os.getpid(), command=command(), capacity=cores)
        if args.run:
            run()
        elif args.review:
            finalize(args.review)
        else:
            confirm(args.confirm)
        record(ATTEMPT/"exit.json", dict(time=time.time(), exit=0, peak=MON.peak))
    except BaseException:
        failure = traceback.format_exc()
        record(ATTEMPT/"failure.json", dict(time=time.time(), error=failure))
        record(ATTEMPT/"exit.json", dict(time=time.time(), exit=1))
        status("failed", reason=failure[-900:])
        if not args.confirm:
            register("attempt_"+ATTEMPT.name, "失败现场已保全。以最终验收代次为准。", failed=True)
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
