"""Recoverable single-card dispatch. No other experimental queue is called."""
import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time
import traceback

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import check_mount, guard_writes, resources, GIB
from MSTT.run_time_decomposition import start_ticks, cmdline
from MSTT.timee_bounds import (
    BATCH, BRANCH, RUN, MODULE, OPS, REL, ROOT, REPORT, DATASET, EXPERIMENT,
    bind, configuration, evidence, fit, publish, read, require, revision, sha, write, assess_run,
)

ENTRY = "MSTT.run_timee_bounds"
STAGES = ("inputs", "train", "publish", "replay", "analysis", "report")
ACTIVE = OPS/"active.json"
PHASE = OPS/"phase.json"
STATUS = OPS/"status.json"
MIN_MIB = 8704  # E0/H reserved <=6858 + 768 context + 512 joint/monitor + 566 spare


def now():
    return dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), time=time.time())


def log(name, **values):
    with (OPS/(name+".jsonl")).open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(time=time.time(), **values), ensure_ascii=False, default=str)+"\n")


def get(path):
    return read(path) if path.exists() else {}


def status(stage, **details):
    write(STATUS, dict(batch=BATCH, controller=now(), phase=get(PHASE), stage=stage, **details))


def result(stage):
    return OPS/"receipts"/(stage+".json")


def smi(kind, fields):
    raw = subprocess.check_output(["nvidia-smi","-i","3","--query-"+kind+"="+fields,
                                   "--format=csv,noheader,nounits"], text=True, timeout=15)
    return [[v.strip() for v in row.split(",")] for row in raw.splitlines() if row.strip()]


def card(plan):
    row, = smi("gpu", "index,uuid,pci.bus_id,memory.total,memory.used,memory.free,utilization.gpu,compute_mode")
    i, uuid, pci, total, used, free, util, mode = row
    require(i == "3" and uuid == plan["uuid"] and pci == plan["pci"] and mode == "Default", row)
    apps = {}
    for uid, pid, mib in smi("compute-apps","gpu_uuid,pid,used_memory"):
        require(uid == uuid, uid)
        apps[pid] = int(mib)
    return dict(index=3, uuid=uuid, pci=pci, mode=mode, total=int(total), used=int(used), free=int(free),
                util=int(util), apps=apps, t=time.time())


def summary(samples):
    first = samples[0]["apps"]
    pids = sorted({pid for s in samples for pid in s["apps"]})
    ranges = {pid:[min(s["apps"].get(pid,0) for s in samples),max(s["apps"].get(pid,0) for s in samples)] for pid in pids}
    u = sorted(s["util"] for s in samples)
    growth = sum(hi-lo for lo,hi in ranges.values())
    return dict(seconds=samples[-1]["t"]-samples[0]["t"], mean=sum(u)/len(u), p90=u[math.ceil(.9*len(u))-1],
                min_free=min(s["free"] for s in samples), required=MIN_MIB+growth, mib_ranges=ranges,
                new=sorted(set(pids)-set(first)))


def low(window):
    return (window["seconds"] >= 59 and window["mean"] < 30 and window["p90"] < 60 and not window["new"]
            and window["min_free"] >= window["required"])


def wait_window(plan):
    samples = deque(maxlen=13)
    while True:
        s = card(plan)
        samples.append(s)
        window = summary(samples)
        log("admission", snapshot=s, window=window)
        status("waiting", reason="observe" if len(samples)<13 else "load or capacity", window=window)
        if len(samples) == 13 and low(window):
            return list(samples)
        time.sleep(5)


def exclusive(path, stack, existing=False):
    f = stack.enter_context(path.open("r+" if existing else "a+"))
    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(os.path.samestat(os.fstat(f.fileno()), path.stat()), path)
    return f


def identity(plan):
    require(socket.gethostname().split(".")[0] == plan["host"] == "gpu4" and plan["index"] == 3
            and plan["limit"] == 1 and plan["batch"] == BATCH and ROOT == Path.cwd() == Path(plan["code"])
            and idx.ref() == BRANCH and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH, "wrong environment")
    require(not os.environ.get("MSTT_AFR_DIRECT") and not os.environ.get("TRAFFICFLOW_RESULT_REL")
            and not os.environ.get("TRAFFICFLOW_AUDIT_SOURCES"), "foreign launcher settings")
    gpu = runtime.gpu_lock_dir()/(plan["uuid"]+".lock")
    require(gpu.resolve() == Path(plan["lock"]) and gpu.is_file() and runtime.task_dir(RUN) == Path(plan["scratch"]),
            "GPU lock or CPU2 scratch changed")
    check_mount(runtime.tasks_root())
    return gpu


def worker(request):
    folder = request.parent
    req, plan = read(request), read(OPS/"plan.json")
    stage = req["stage"]
    try:
        write(folder/"started.json", now())
        require(req["batch"] == BATCH and req["run_id"] == RUN and stage in STAGES
                and req["source"] == revision() and req["plan"] == sha(OPS/"plan.json"), request)
        gpu = identity(plan)
        job = runtime.scheduler_dir(BATCH)/"job.lock"
        require(os.path.samestat(os.fstat(req["job_fd"]), job.stat()), job)
        if stage == "train":
            require(os.path.samestat(os.fstat(req["gpu_fd"]), gpu.stat())
                    and os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"] == plan["uuid"], gpu)
            fresh = card(plan)
            if not low(summary(req["window"]+[fresh])):
                write(folder/"defer.json", fresh)
                return
            import torch
            require(torch.cuda.device_count() == 1, "unexpected visibility")
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda:0")
            mapped = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-").lower()
            start = card(plan)
            write(folder/"cuda.json", dict(**now(), mapped=mapped, snapshot=start, local_device="cuda:0"))
            require(str(os.getpid()) in start["apps"] and "GPU-"+mapped == plan["uuid"], start)
        else:
            require(not os.environ["CUDA_VISIBLE_DEVICES"] and req["gpu_fd"] is None, request)
        write(folder/"handshake.json", dict(**now(), batch=BATCH, stage=stage))
        if stage == "inputs":
            body = bind(plan)
        else:
            batch = read(result("inputs"))["body"]
            require(req["parents"] == {s:sha(result(s)) for s in STAGES[:STAGES.index(stage)]}, "changed parents")
            if stage == "train":
                body = fit(batch, folder)
            elif stage == "publish":
                body = publish(batch, read(result("train"))["body"])
            else:
                from analysis.mstt_observation_model.bounds.audit import execute
                body = execute(stage, batch, folder, {s:read(result(s)) for s in req["parents"]})
        write(folder/"result.json", dict(request=req, body=body, finished=now()))
    except BaseException:
        write(folder/"failure.json", dict(**now(), traceback=traceback.format_exc()))
        raise


def readiness(plan, stage):
    if stage != "train":
        return
    batch = read(result("inputs"))["body"]
    cfg, loc = configuration()
    require(cfg == batch["config"] and not loc["official_run"].exists()
            and not result("train").exists() and cfg["device"] == "cuda:0", "train no longer ready")
    require(not (OPS/"STOP").exists(), "STOP requested")


def dispatch(plan, stage, src, window, gpu):
    job = runtime.scheduler_dir(BATCH)/"job.lock"
    with ExitStack() as stack:
        lock = exclusive(job, stack)
        token = None
        if stage == "train":
            token = exclusive(gpu, stack, existing=True)
            # A second open description must see the lease, including in a different worktree.
            with gpu.open("r") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("UUID lock not visible")
            s = card(plan)
            window = window+[s]
            log("admission", under_lock=s, window=summary(window))
            if not low(summary(window)):
                return None
            readiness(plan, stage)
        require(not ACTIVE.exists() and not result(stage).exists(), "pending or complete")
        folder = OPS/"attempts"/stage/str(time.time_ns())
        folder.mkdir(parents=True)
        request = folder/"request.json"
        env = runtime.runtime_env()
        env.update(CUDA_VISIBLE_DEVICES=plan["uuid"] if token else "", NVIDIA_TF32_OVERRIDE="0",
                   MSTT_BOUNDS_STOP=str(folder/"pressure.json"))
        fds = (lock.fileno(), token.fileno()) if token else (lock.fileno(),)
        req = dict(batch=BATCH, run_id=RUN, stage=stage, source=src, controller=now(), folder=str(folder),
                   uuid=env["CUDA_VISIBLE_DEVICES"], job_fd=lock.fileno(), gpu_fd=token.fileno() if token else None,
                   lock=str(gpu), inode=gpu.stat().st_ino, device=gpu.stat().st_dev, window=window,
                   parents={s:sha(result(s)) for s in STAGES[:STAGES.index(stage)]}, plan=sha(OPS/"plan.json"))
        write(request, req)
        write(ACTIVE, dict(folder=str(folder), stage=stage, reservation=now()))
        args = [sys.executable,"-B","-u","-m",ENTRY,"--worker",str(request)]
        with (folder/"worker.log").open("a") as out:
            child = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, env=env, pass_fds=fds,
                                     start_new_session=True)
        active = dict(folder=str(folder), stage=stage, pid=child.pid, ticks=start_ticks(child.pid), start=time.time())
        write(ACTIVE, active)
        log("dispatch", active=active, uuid=req["uuid"])
        print("launched", active, flush=True)
        # ExitStack closes the parent's descriptors. The worker keeps both leases until exit.
        return child


def live(active):
    pid = active["pid"]
    return (active["ticks"] is not None and start_ticks(pid) == active["ticks"]
            and ENTRY in cmdline(pid) and active["folder"] in cmdline(pid))


def reconcile(plan, child=None):
    active = read(ACTIVE)
    folder, stage = Path(active["folder"]), active["stage"]
    if "pid" not in active:
        with (runtime.scheduler_dir(BATCH)/"job.lock").open("a") as job:
            while not (folder/"started.json").exists():
                try:
                    fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(2)
        active.update(get(folder/"started.json") or dict(pid=-1,ticks=None))
    pressure = 0
    while (child.poll() is None if child else live(active)):
        details = {}
        if stage == "train":
            snap = card(plan)
            own = snap["apps"].get(str(active["pid"]),0)
            if own and not (folder/"observed.json").exists():
                write(folder/"observed.json", snap)
            log("sharing", snapshot=snap, own=own, attempt=folder.name, pid=active["pid"])
            details.update(snapshot=snap, own=own)
            pressure = pressure+1 if own and snap["free"] < 1024 else 0
            if pressure >= 2 and not (folder/"pressure.json").exists():
                write(folder/"pressure.json", snap)
        status(stage, active=active, **details)
        time.sleep(5 if stage=="train" else 10)
    rc = child.wait() if child else None
    if stage == "train":
        snap = card(plan)
        while str(active["pid"]) in snap["apps"]:
            time.sleep(2)
            snap = card(plan)
        log("releases", worker=active, exit_code=rc, released=snap)
        if ((folder/"cuda.json").exists() or (folder/"observed.json").exists()) and not PHASE.exists():
            write(PHASE, dict(first_real_exit=active, exit_code=rc, released=snap, time=time.time(),
                              startup_cap_lifted=True, hard_limit=1, allowed=[plan["uuid"]]))
    success = rc in (0,None) and (folder/"result.json").is_file()
    write(folder/"exit.json", dict(**now(), worker=active, code=rc, success=success))
    if success:
        record = read(folder/"result.json")
        require(record["request"] == read(folder/"request.json"), folder)
        write(result(stage), record)
    ACTIVE.unlink()
    if success or (folder/"defer.json").exists():
        return
    if (folder/"pressure.json").exists() and "shared card" in get(folder/"failure.json").get("traceback",""):
        log("admission", reason="pressure", attempt=folder.name)
        return
    raise RuntimeError(f"{stage} exited {rc}. See {folder}/worker.log")


def index_state(batch, stage, problem=None):
    event = idx.event("summary", EXPERIMENT, BATCH)
    event.update(identity=f"{EXPERIMENT} / {RUN}", time=idx.timestamp(), code=idx.head(),
                 conditions=f"{DATASET} physical_independent_fcd_v1 AllSpC2All p5_p15 30min model 42 train 42 eval 42–46",
                 scope=f"{stage} · {ar.RESULTS}/operations/{MODULE}/{BATCH}/receipts")
    if batch:
        event["runs"] = " · ".join(k+" "+v["path"]+" "+v["archive"]["receipt"] for k,v in batch["controls"].items())
    if batch and result("publish").exists():
        publication = read(result("publish"))
        archive = publication["body"]["item"]["archive"]
        training = read(result("train"))["request"]["source"]["commit"]
        event["runs"] += f" · M {archive['path']} · {archive['receipt']} · 训练 {training}"
    if problem:
        event["failure"] = delivery.public(str(problem))[:360]
    else:
        event.pop("failure", None)
    if not problem and result("report").exists():
        item = read(result("report"))["body"]["item"]
        generations = " · ".join(read(result(s))["body"]["item"]["generation"] for s in STAGES[3:])
        # A later verification must keep the actual report revision and completion time.
        event.update(archive=item["archive"], reports=item["reports"], time=item["time"], code=item["code"],
                     scope=f"单次训练及 45 块配对验收完成 · {generations} · 训练行记录发布时状态")
    else:
        event.pop("archive",None)
        event["reports"] = {}
    idx.update(event)


def supersede_draft():
    """Retain the accepted first draft. Only an unchanged, generated, untracked report can move."""
    draft = OPS/"draft"
    path = result("report")
    if not path.exists():
        return
    record = read(path)
    item = record["body"]["item"]
    if "training_source" in read(Path(item["source"])/"QC.json"):
        return
    require(not ACTIVE.exists() and all(result(s).exists() for s in STAGES), "incomplete batch")
    file = REPORT/"REPORT.md"
    rel = str(file.relative_to(ROOT))
    require(not idx.git("ls-files","--",rel) and list(item["reports"]) == [rel], "foreign report")
    draft.mkdir(exist_ok=True)
    original = draft/file.name
    if file.exists():
        require(delivery.accepted(item) and not file.is_symlink(), "draft was edited")
        if not original.exists():
            ar.atomic(original, file.read_bytes())
        require(sha(original) == sha(file) == item["reports"][rel], "draft changed during retention")
        file.unlink()
    require(sha(original) == item["reports"][rel] and not file.exists(), "retain both drafts for review")
    item.update(reports={}, expected=[], scope="初稿已核验并保留。来源追溯和舍入明细见本批最终报告代次")
    idx.update(item)
    require(not (draft/path.name).exists(), "conflicting draft receipt")
    path.rename(draft/path.name)


def supervise(plan, resume, revise_report=False):
    gpu = identity(plan)
    for name in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES"):
        value = os.getenv(name)
        require(value is None or value == "all" or set(value.split(",")) & {"3",plan["uuid"]}, name)
    src = revision()
    names = list(src["training"])+list(src["audit"])+list(src["controller"])
    require(not idx.git("status","--porcelain","--",*names), "uncommitted execution files")
    require(resume or not (ACTIVE.exists() or result("inputs").exists()), "use --resume")
    hw = dict(**now(), card=card(plan), mount=check_mount(OPS), resources=resources(), free=shutil.disk_usage(OPS).free,
              inodes=os.statvfs(OPS).f_favail, lock=str(gpu), device=gpu.stat().st_dev, inode=gpu.stat().st_ino,
              interpreter=sys.executable, source=src, batch=BATCH, limits=dict(physical=3, concurrent=1, min_mib=MIN_MIB))
    write(OPS/"starts"/f"{time.time_ns()}.json", hw)
    if ACTIVE.exists():
        reconcile(plan)
    if revise_report:
        require(resume and all(result(s).exists() for s in STAGES[:-1]), "review needs accepted upstream receipts")
    batch = None
    for stage in STAGES:
        status("verifying", checking=stage, active=[])
        if stage == "train":
            delivery.remember_run(REL)
        if revise_report and stage == "report":
            # Keep the accepted draft in place until all upstream archives have been rechecked.
            supersede_draft()
        while not result(stage).exists():
            require(not revise_report or stage == "report", "report revision cannot dispatch upstream work")
            check_mount(OPS)
            hw = resources()
            if (hw["available"] < hw["reserve"]+48*GIB or hw["cpus"]<4 or
                    shutil.disk_usage(OPS).free < 64*GIB or os.statvfs(OPS).f_favail < 10000):
                status("waiting", reason="host or archive capacity", resources=hw)
                time.sleep(30)
                continue
            require(revision() == src and not (OPS/"STOP").exists(), "execution source changed or STOP")
            if stage == "train":
                _, loc = configuration()
                temp = loc["temp_run"]
                if assess_run(temp,run_id=RUN,epochs=100)["phase"] == "complete":
                    evidence(temp,batch)
                    write(result(stage), dict(body=dict(best=sha(temp/"best_checkpoint.pt"),last=sha(temp/"last_checkpoint.pt")),
                                              request=dict(source=src, stage=stage), recovered=now()))
                    break
            samples = wait_window(plan) if stage=="train" else []
            try:
                child = dispatch(plan, stage, src, samples, gpu)
            except BlockingIOError:
                log("admission", reason="lock contention", stage=stage)
                child = None
            if child is None:
                time.sleep(3+random.random()*2)
                continue
            reconcile(plan, child)
        record = read(result(stage))
        req = record["request"]
        require(req["stage"] == stage, stage)
        if "parents" in req:
            require(all(sha(result(k))==v for k,v in req["parents"].items()), "superseded parent")
        if stage == "inputs":
            batch = record["body"]
            require(batch["plan"] == plan and batch["config"] == configuration()[0]
                    and batch["input"] == os.environ["TRAFFICFLOW_DATA_ROOT"], "different identity")
            if not result("train").exists():
                require(req["source"]["training"] == src["training"], "review training compatibility")
        if stage in ("publish","replay","analysis","report"):
            item = record["body"]["item"]
            require(delivery.accepted(item), stage)
            archive = item["archive"]
            files = read(ar.cpu_root()/archive["receipt"])["files"]
            require(len(files) == archive["files"] and sum(v["bytes"] for v in files.values()) == archive["bytes"],
                    f"{stage} archive totals")
        if stage == "report" or not result("report").exists():
            index_state(batch, stage)
        print(stage, "verified", record["request"]["source"]["commit"], flush=True)
    require(PHASE.exists() and not ACTIVE.exists() and (REPORT/"REPORT.md").exists(), "incomplete")
    status("accepted", queued=[], active=[], remaining=[], failed=[], complete=list(STAGES))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--revise-report", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    guard_writes()
    plan = read(OPS/"plan.json")
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    identity(plan)
    if args.worker:
        worker(args.worker)
        return
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = runtime.task_cache_dir(RUN)
        os.environ.update(MSTT_MAPPED_CACHE_TASK=RUN, MSTT_OBS_SCRATCH=str(runtime.task_dir(RUN)),
                          TRAFFICFLOW_VALIDATION_CACHE=str(cache))
        for key in ("TMPDIR","TMP","TEMP","MPLCONFIGDIR","TORCH_HOME","CUDA_CACHE_PATH","XDG_CACHE_HOME"):
            os.environ[key] = str(cache)
        for key in ("OPENBLAS","OMP","MKL","NUMEXPR","MSTT"):
            os.environ[key+"_NUM_THREADS"] = "4"
        try:
            supervise(plan, args.resume, args.revise_report)
        except BaseException as exc:
            write(OPS/"failures"/f"{time.time_ns()}.json", dict(**now(), traceback=traceback.format_exc()))
            status("interrupted", error=str(exc), active=get(ACTIVE))
            index_state(get(result("inputs")).get("body"), "中断，保留现场", problem=exc)
            raise


if __name__ == "__main__":
    main()
