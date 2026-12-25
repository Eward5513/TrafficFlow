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
from . import sources, science, reduce, fit

HERE = Path(__file__).resolve().parent
CTX = mp.get_context("fork")
GIB = 1024**3
PHASES = ("idle", "reading", "computing", "waiting_write", "writing", "readback", "archive", "reduce")


def roots():
    global WORK, OUT, JOINT, ATTEMPT, CODE, HEAD, WRITERS, READERS, FIT_CAP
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
    CODE = {str(p.relative_to(HERE)) if p.is_relative_to(HERE) else str(p.relative_to(dr.code_root())):
            sha(p) for p in paths}
    require(not idx.git("status", "--porcelain", "--", *[str(p) for p in paths]), "commit source first")
    ATTEMPT = WORK/"attempts"/(str(time.time_ns())+"_"+str(os.getpid()))
    ATTEMPT.mkdir(parents=True)
    FIT_CAP = CTX.Value("i", 120)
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
        FIT_CAP.value = self.cap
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
                    require(stats["threads"] == 1 or stage == "fit", stats)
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
                runs="见本批复用行与清单 identity.runs", scope="CPU2 离线，新增训练、前向、GPU 均 0。"+text)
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
    require(sources.old.verify(result) == path, rel)
    immutable(WORK/"receipts"/(path.name+".json"), result)
    return result


def source_job(key):
    f, role = key
    if role == "summary":
        return sources.summary(PLAN,f)
    if role == "points":
        return sources.inventory(PLAN,f)
    info = PLAN["frequencies"][f]
    if role == "lock":
        return sources.frozen(f,info)
    return sources.training(f,role,info)


def ordered(f,s):
    return [(f,s,seed,j) for seed in SEEDS for j in range(len(DATES[s]))]


def key_of(job):
    f,s,seed,j = job
    return [f,s,seed,DATES[s][j]]


def day_path(job):
    return "/".join(map(str,key_of(job)[1:]))


def entry(job):
    return PLAN["days"][job[0]][day_path(job)]


def prepare():
    global PLAN, INPUT
    status("parents")
    PLAN = sources.parents()
    tasks = [(f,k) for f in FREQ for k in ("E0","H","lock","points","summary")]+[("all","summary")]
    require(len(JOBS)==len(set(JOBS))==180 and len(ARMS)==10 and len(pins())==8,"matrix")
    record(ATTEMPT/"jobs.json",dict(sources=tasks,fit={f:["D","E"] for f in FREQ},
           jobs=[key_of(j) for j in JOBS],arms=ARMS,batch=BATCH,readback=180,summaries=[*FREQ,"all"]))
    checks = schedule("sources",source_job,tasks,21)
    PLAN["checked"] = {f+"_"+k:checks[f,k] for f,k in tasks if k!="points"}
    for f in FREQ:
        PLAN["days"][f],PLAN["proof"][f] = checks[f,"points"]
        info = PLAN["frequencies"][f]
        require(info["edges"] == PLAN["frequencies"]["30min"]["edges"],f)
    require(all(entry(j)["key"]==key_of(j) for j in JOBS), "keys")
    tag = identifier([PLAN,CODE["sources.py"]])
    path = JOINT/("reuse_"+tag[:24])
    immutable(path/"inputs.json",PLAN)
    INPUT = seal(path,"reuse",tag)
    for f in FREQ:
        for a in ("E0","H"):
            register("reuse_"+f+"_"+a,"训练原件、主轮、H 隔离、旧锁与日块清单已复验。",INPUT,f,a)
    log("reuse",receipt=INPUT)


def manifest(f):
    # Whitelist only validation paths, old coefficients and identity hashes.
    return dict(frequency=f, entries=[entry(j) for j in ordered(f,"validation")],
                constants=PLAN["checked"][f+"_lock"],
                code={k:CODE[k] for k in ("fit.py","sources.py","__init__.py")},
                numpy=np.__version__,scipy=scipy.__version__)


def fit_job(f):
    spec = manifest(f)
    tag = identifier(spec)
    path = JOINT/f"fit_{f}_{tag[:20]}"
    if not path.exists():
        def progress(v):
            with (ATTEMPT/(f+".jsonl")).open("a") as fp:
                print(json.dumps(dict(time=time.time(),**v)),file=fp)
        STATE[SLOT] = 2
        lock = fit.fit(spec,lambda:min(30,max(int(FIT_CAP.value>0),FIT_CAP.value//4)),progress)
        lock.update(head=HEAD, signature=tag, batch=BATCH)
        stage = WORK/"staging"/uuid.uuid4().hex
        trace = lock["E"].pop("trace")
        record(stage/"trace.json",trace)
        record(stage/"validation.json",spec)
        lock.update(trace=sha(stage/"trace.json"),validation=sha(stage/"validation.json"))
        record(stage/"lock.json",lock)
        record(stage/"sha256.json",dict(lock=sha(stage/"lock.json")))
        stage.rename(path)
    require(read(path/"validation.json")==spec,path)
    return seal(path,"fit",tag,f)


def validate_lock(f,obj):
    path = sources.old.verify(obj)
    lock = read(path/"lock.json")
    e,d = lock["E"],lock["D"]
    trace = read(path/"trace.json")
    require(read(path/"sha256.json")["lock"] == sha(path/"lock.json")
            and lock["signature"] == identifier(manifest(f)) and lock["batch"] == BATCH
            and lock["validation"] == sha(path/"validation.json") and read(path/"validation.json") == manifest(f)
            and lock["trace"] == sha(path/"trace.json") and lock["constants"] == manifest(f)["constants"]
            and lock["n"] == N*20 and lock["frequency"] == f and d["weight"] == d["interval"][0]
            and 0 <= d["weight"] <= 1 and fit.feasible(e["q"]) and e["iterations"] == len(trace)
            and 0 <= e["gap"] <= 1e-9 and e["upper"] <= d["objective"]+1e-9
            and abs(d["fixed"][0]["loss"]-PLAN["frequencies"][f]["cell"]["objective"]) <= 1e-9, f)
    weights = np.array(e["certificate"]["weights"])
    require(min(weights)>=0 and abs(weights.sum()-1)<1e-12 and len(weights)==len(trace),f)
    minorant = weights@np.array([r["cut"] for r in trace])
    require(abs(float(minorant.min())-e["margin"]-e["lower"])<=1e-12
            and abs(e["upper"]-e["lower"]-e["gap"])<=1e-12, f)
    return lock


def fitted(f,obj):
    lock = validate_lock(f,obj)
    register(Path(obj["path"]).name, f"验证 D、E 封存，gap {lock['E']['gap']:.4g}，锁 SHA-256 "
             +sha(OUT/obj["path"]/"lock.json")+"。",obj,f)
    log("fit",frequency=f,weight=lock["D"]["weight"],gap=lock["E"]["gap"],q=lock["E"]["q"])


def calibrate():
    global FITS, LOCKS, BARRIER, TAG, DIRS
    FITS = schedule("fit",fit_job,FREQ,4,"computing",fitted)
    LOCKS = {f:validate_lock(f,FITS[f]) for f in FREQ}
    token = identifier(FITS)
    path = WORK/"barriers"/(token+".json")
    if not path.exists():
        record(path,dict(sealed=time.time(),fits=FITS,sha={f:sha(OUT/FITS[f]["path"]/"lock.json") for f in FREQ}))
    BARRIER = read(path)
    require(BARRIER["fits"]==FITS and all(LOCKS[f]["timestamp"] <= BARRIER["sealed"]
            and sha(OUT/FITS[f]["path"]/"lock.json")==BARRIER["sha"][f] for f in FREQ),token)
    TAG = identifier([INPUT,BARRIER,{k:v for k,v in CODE.items()
                      if k not in ("controller.py","report.py","reduce.py")},np.__version__,"dual_v1"])
    DIRS = {f:JOINT/f"points_{f}_{TAG[:20]}" for f in FREQ}
    log("sealed",sealed=BARRIER["sealed"],signature=TAG)


def folder(job):
    return DIRS[job[0]]/day_path(job)


def verify_day(job):
    path = folder(job)
    done = read(path/"done.json")
    require(done["key"]==key_of(job) and done["signature"]==TAG and done["day"]==entry(job)["done"]
            and done["start"]>=BARRIER["sealed"] and done["lock"]==BARRIER["sha"][job[0]]
            and set(done["files"])=={"statistics.json","points.npz","tails.f64"},path)
    with READERS:
        for k,ref in done["files"].items():
            require((path/k).stat().st_size==ref["bytes"] and sha(path/k)==ref["sha256"],path/k)
        row = read(path/"statistics.json")
        require(row["key"]==done["key"] and row["n"]==N,path)
        inputs = sources.arrays(entry(job))
    y = science.readback(path,inputs,row,LOCKS[job[0]])
    token = dict(day=sha(path/"done.json"),signature=TAG,outputs=list(ARMS),key=key_of(job),truth=y)
    immutable(WORK/"readback"/TAG/(identifier(job)+".json"),token)
    return token


def day_job(job):
    path = folder(job)
    if path.exists():
        require(read(path/"done.json")["signature"]==TAG,path)
        return dict(reused=True)
    f = job[0]
    started = time.time()
    require(started>=BARRIER["sealed"],job)
    t0 = time.monotonic()
    with READERS:
        inputs = sources.arrays(entry(job))
    t1 = time.monotonic()
    STATE[SLOT] = 2
    worker = science.Day(entry(job),PLAN["frequencies"][f]["edges"],LOCKS[f],inputs)
    row = worker.compute()
    t2 = time.monotonic()
    STATE[SLOT] = 3
    with WRITERS:
        t3 = time.monotonic()
        STATE[SLOT] = 4
        tmp = WORK/"staging"/uuid.uuid4().hex
        tmp.mkdir(parents=True)
        worker.save(tmp,row)
        record(tmp/"statistics.json",row)
        files = ar.snapshot(tmp)
        record(tmp/"done.json",dict(key=key_of(job),signature=TAG,files=files,day=entry(job)["done"],
               lock=BARRIER["sha"][f],start=started,head=HEAD,pid=os.getpid(),time=time.time()))
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp.rename(path)
    return dict(reused=False, read_s=t1-t0, compute_s=t2-t1, wait_s=t3-t2, write_s=time.monotonic()-t3,
                bytes=sum(v["bytes"] for v in files.values()), rss=psutil.Process().memory_info().rss,
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def points():
    first = schedule("first", day_job, JOBS[:4], 4)
    new = [v for v in first.values() if not v["reused"]]
    if new:
        MON.per_task = max(2*GIB, max(r["peak"] for r in new)*2)
        log("sample", peak=max(r["peak"] for r in new), bytes_per_day=max(r["bytes"] for r in new),
            compute_seconds=max(r["compute_s"] for r in new), workers_memory=MON.per_task,
            projected_bytes=max(r["bytes"] for r in new)*180, free=shutil.disk_usage(OUT).free,
            single_write_MBps=min(r["bytes"]/r["write_s"]/1e6 for r in new))
    schedule("days", day_job, JOBS[4:], 120)
    proofs = schedule("readback", verify_day, JOBS, 120, "readback")
    require(len(proofs) == 180 and sum(len(p["outputs"]) for p in proofs.values()) == 1800, "readback")
    for s,dates in DATES.items():
        for j in range(len(dates)):
            require(len({proofs[f,s,seed,j]["truth"] for f in FREQ for seed in SEEDS}) == 1, (s,j))


def archive_days(f):
    path = DIRS[f]
    jobs = [job for s in DATES for job in ordered(f, s)]
    require(set(path.glob("*/*/*")) == {folder(job) for job in jobs}, path)
    proofs = [read(WORK/"readback"/TAG/(identifier(j)+".json")) for j in jobs]
    require([p["key"] for p in proofs] == [key_of(j) for j in jobs], f)
    immutable(path/"proof.json", dict(input=INPUT, barrier=BARRIER, signature=TAG, days=proofs, frequency=f))
    return seal(path, "days", TAG, f)


def day_receipt(f, receipt):
    register(Path(receipt["path"]).name, "45 共享日，450 项输出与逐点绝对及平方误差差值回读一致。", receipt, f)


def tail_job(key):
    s, name = key
    return reduce.quantiles(name, {f: [(folder(job)/"tails.f64", ROWS[job]["offsets"][name])
                                         for job in ordered(f, s)] for f in FREQ})


def summary_job(f):
    freqs = FREQ if f == "all" else [f]
    path = JOINT/f"summary_{f}_{REDUCE_TAG[:20]}"
    result = {}
    for s in DATES:
        rows = [ROWS[job] for freq in freqs for job in ordered(freq, s)]
        tails = {name: TAILS[s, owner][f] for name, owner in ALIASES[s].items()}
        result[s] = reduce.aggregate(f, s, rows, tails, PLAN, LOCKS)
    immutable(path/"summary.json", result)
    immutable(path/"parents.json", {freq: POINTS[freq] for freq in freqs})
    return seal(path, "summary", REDUCE_TAG, None if f == "all" else f)


def summary_receipt(f, receipt):
    register(Path(receipt["path"]).name, "双划分、10 项、精确分位、分层和父批评分对账通过。",
             receipt, None if f == "all" else f)


def run():
    global ROWS, TAILS, ALIASES, POINTS, REDUCE_TAG
    prepare()
    calibrate()
    points()
    POINTS = schedule("point_archive", archive_days, FREQ, 4, "archive", day_receipt)
    REDUCE_TAG = identifier([POINTS, CODE["reduce.py"], "exact_quantiles_v1"])
    ROWS = {job: read(folder(job)/"statistics.json") for job in JOBS}
    ALIASES = {}
    tasks = []
    for s in DATES:
        jobs = [job for job in JOBS if job[1] == s]
        unique = {}
        ALIASES[s] = {}
        for name in sorted(ROWS[jobs[0]]["offsets"]):
            spans = tuple(tuple(ROWS[job]["offsets"][name]) for job in jobs)
            ALIASES[s][name] = unique.setdefault(spans, name)
        tasks.extend((s, key) for key in unique.values())
    cache = WORK/"quantiles"/(REDUCE_TAG+".json")
    if cache.exists():
        TAILS = {(s, k): v for s, k, v in read(cache)}
        require(set(TAILS) == set(tasks), cache)
    else:
        TAILS = schedule("quantiles", tail_job, tasks, 60, "reduce")
        record(cache, [[s, k, TAILS[s, k]] for s, k in tasks])
    summary = schedule("summaries", summary_job, (*FREQ, "all"), 5, "reduce", summary_receipt)
    matrix = dict(runs=8, locks=4, blocks=180, outputs=1800, group_days=900, groups=20, per_block=N, validation=80*N,
                  test=100*N, missing=0, training=0, forwards=0, fits=8, gpu=0)
    record(WORK/"science.json", dict(input=INPUT, fits=FITS, barrier=BARRIER, points=POINTS, summaries=summary, head=HEAD, code=CODE,
           signature=TAG, reduction=REDUCE_TAG, matrix=matrix, attempt=ATTEMPT.name, scientific=True, archived=True))
    status("verified", matrix=matrix, running=0, queued=0)
    log("verified", matrix=matrix)


def verify_object(f):
    sources.old.verify(EVIDENCE["points"][f])
    return True


def verified():
    global PLAN, EVIDENCE
    EVIDENCE = read(WORK/"science.json")
    require(EVIDENCE["scientific"] and EVIDENCE["archived"] and set(EVIDENCE["points"]) == set(FREQ)
            and set(EVIDENCE["summaries"]) == set(FREQ) | {"all"}
            and all(EVIDENCE["code"][k] == CODE[k] for k in CODE if k not in ("controller.py", "report.py")),
            "changed science")
    PLAN = read(sources.old.verify(EVIDENCE["input"])/"inputs.json")
    require(len(pins()) == 8, "training")
    for f in FREQ:
        lock = validate_lock(f,EVIDENCE["fits"][f])
        barrier = EVIDENCE["barrier"]
        require(barrier["fits"] == EVIDENCE["fits"] and lock["timestamp"] <= barrier["sealed"]
                and sha(OUT/EVIDENCE["fits"][f]["path"]/"lock.json") == barrier["sha"][f], f)
    results = {}
    for f, receipt in EVIDENCE["summaries"].items():
        path = sources.old.verify(receipt)
        parents = read(path/"parents.json")
        require(parents == {v: EVIDENCE["points"][v] for v in (FREQ if f == "all" else [f])}, f)
        results[f] = read(path/"summary.json")
    return results


def finalize(body):
    from .report import render
    results = verified()
    schedule("final_readback", verify_object, FREQ, 4, "archive")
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
    item = register(path.name, "终稿验收，8 份复用、4 旧锁、8 项验证拟合、180 块、1800 项。失败与恢复见 execution。", receipt, reports=reports)
    record(WORK/"review.json", dict(archive=receipt, reports=item["reports"], head=HEAD, attempt=ATTEMPT.name,
           scientific=True, archived=True, commit="pending"))
    status("reported", receipt=receipt, running=0, queued=0)
    log("reported", receipt=receipt)


def confirm(commit):
    verified()
    review = read(WORK/"review.json")
    path = sources.old.verify(review["archive"])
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
    for receipt in [review["archive"], EVIDENCE["input"], *EVIDENCE["fits"].values(), *EVIDENCE["summaries"].values(), *EVIDENCE["points"].values()]:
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
