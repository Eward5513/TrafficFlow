"""One local dispatcher. Its workers own both descriptors until process exit."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import uuid

import data_root as dr
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import locked, read, record, require, sha, identifier
import task_runtime as rt
from . import devices as gpu
from .protocol import (BATCH, BRANCH, CAP, MODULE, WIDE, cache, final, group, local, matrix, mount, scratch, work)
from .acceptance import done, publish
from .inputs import prepare
from . import sharing

BUSY = 75
ENTRY = "MSTT.city_reconstruction"


def process(pid):
    stat = Path("/proc",str(pid),"stat").read_text().rsplit(")",1)[1].split()
    return dict(pid=pid,ticks=int(stat[19]),boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def live(p):
    try:
        return p and process(p["pid"]) == p
    except (FileNotFoundError,ProcessLookupError):
        return False


def folder(a):
    return scratch()/"attempts"/a["number"]/a["token"]


def task_lock(number):
    return local()/(number+".lock")


def state_path():
    return local()/"state.json"


def event(state,kind,**values):
    gpu.check_limit(state["active"])
    cards = {k:a["uuid"] for k,a in state["active"].items()}
    row = dict(time=idx.timestamp(),event=kind,active=cards,count=len(cards),**values)
    state["events"].append(row)
    record(state_path(),state)
    print(json.dumps(row),flush=True)


def plan():
    site = mount()
    require(not any(p.endswith((".py",".json")) for p in
                    idx.git("diff","--name-only","HEAD").decode().splitlines()), "uncommitted source/config")
    idx.git("merge-base","--is-ancestor","040cda897ce2aecedc9ba041e052d087e878c2dd",idx.head())
    if WIDE:
        from .preflight import freeze
        jobs = freeze()
        receipt = read(scratch()/"preflight.json")["verified"]
        require(receipt["matrix"] == sha(scratch()/"matrix.json") and
                receipt["inputs"] == {group(j):sha(cache(j)/"ready.json") for j in jobs if j["model_name"]=="MSTT"},
                "unverified inputs")
    else:
        jobs = matrix()
    planfile = scratch()/"plan.json"
    masks = {k:os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","SLURM_JOB_GPUS","SLURM_STEP_GPUS")}
    grants = gpu.allowed()
    identity = dict(batch=BATCH,cap=CAP,permanent=True,branch=BRANCH,code_root=str(dr.code_root()),masks=masks,
                    host="gpu4",export=site["export"],cards=grants,locks={k:gpu.binding(k) for k in grants},
                    jobs=jobs,dependencies=["verify train/validation", "train and validate 42-46", "seal", "strict reload",
                        "validation replay","test 42-46","point QC","publish and verify","city comparison","reports"])
    if WIDE:
        identity.update(interpreter=sys.executable, preflight=sha(scratch()/"preflight.json"),
                        sources={k:sha(scratch()/k) for k in ("matrix.json","receipts/observations.json")})
        old = read(dr.city_results_root("tartu")/"audits/city_reconstruction/20261230T1522Z/products/report/all/g01/plan.json")
        chi = read(dr.output_root()/"shrp2/audits/last_slot_reconstruction/chicago_1000_p5_p15_i2i_gpu4_20261229/products/report/all/g01/execution/plan.json")["plan"]
        for uid, binding in identity["locks"].items():
            prev = chi["locks"][uid]
            require(binding == old["locks"][uid] == dict(path=prev["path"],inode=[prev["dev"],prev["inode"]]),uid)
            path = Path(binding["path"])
            fd = gpu.acquire(path)
            if fd:
                with fd:
                    gpu.verify_fd(fd.fileno(),path)
            sharing.log(scratch()/"lock_checks.jsonl", uuid=uid, binding=binding, visible=bool(fd), busy=not fd)
    if planfile.exists():
        p = read(planfile)
        require(all(p[k]==v for k,v in identity.items()),"locked plan conflict")
    else:
        require(not state_path().exists() and all(not final(j).exists() and not work(j).exists()
                and not done(j).exists() and not rt.read_publish_status(j["run_id"]) for j in jobs),"existing run")
        p = dict(**identity,time=idx.timestamp(),code=idx.head(),space=site)
        record(planfile,p)
    version = dict(sha=idx.head(),interpreter=sys.executable,python=sys.version,packages={
        name:importlib.metadata.version(name) for name in ("numpy","torch","scipy")},
        driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                       text=True).splitlines(),plan_sha256=sha(planfile))
    record(scratch()/"versions"/(idx.head()+".json"),version)
    return p


def check_claim(a,job):
    state = read(state_path())
    gpu.check_limit(state["active"])
    if WIDE:
        require(not idx.git("diff","--name-only","HEAD","--","*.py","*.json").strip(), "uncommitted worker code")
    require(state["cap"] == CAP and state["batch"] == BATCH and state["active"][job["number"]]["token"] == a["token"]
            and a["code"] == idx.head() and (cache(job)/"ready.json").is_file() and not done(job).exists()
            and not final(job).exists() and not (work(job)/"gpu_completed.json").exists(), "dispatch identity")


def preserve_uncommitted_epoch(job):
    """Isolate an interrupted first epoch so no monitor rows enter its retry."""
    d = work(job)
    if not (d/"resolved_config.json").is_file() or (d/"last_checkpoint.pt").exists():
        return
    require(read(d/"resolved_config.json") == job and not (d/"selection.json").exists()
            and not (d/"training_history.json").exists(), "incompatible partial training")
    prior = next(e for e in reversed(read(state_path())["events"]) if e["event"] == "release"
                 and e["number"] == job["number"] and e["actual"] and e["exit_code"] != 0)
    target = folder(prior)/"before_first_checkpoint"
    require(prior["run_id"] == job["run_id"] and not target.exists()
            and (target.parent/"release.json").is_file(), prior)
    d.rename(target)


def worker(number,token,device_fd,job_fd):
    state = read(state_path())
    a = state["active"][number]
    uid = a["uuid"]
    require(a["token"]==token and a["lock"] == gpu.binding(uid), token)
    gpu.verify_fd(int(device_fd),Path(a["lock"]["path"]))
    gpu.verify_fd(int(job_fd),task_lock(number))
    p = folder(a)
    pid = process(os.getpid())
    record(p/"worker.json",pid)
    code = 1
    try:
        mount()
        plan_doc = read(scratch()/"plan.json")
        job = next(j for j in plan_doc["jobs"] if j["number"] == number)
        check_claim(a,job)
        require(gpu.allowed() == {uid:plan_doc["cards"][uid]} and a["lock"] == plan_doc["locks"][uid],uid)
        if WIDE:
            require(sys.executable == plan_doc["interpreter"] and Path.cwd() == dr.code_root()
                    and plan_doc["code_root"] == str(dr.code_root()), "worker root")
            from .training import execute
            import torch
            policy, before = sharing.recheck(plan_doc,job,uid,a["policy"],"worker",p)
            record(p/"worker_admission.json",dict(policy=policy,samples=before))
            if not policy["ok"]:
                code = BUSY
                return code
            gpu.verify_fd(int(device_fd),Path(a["lock"]["path"]))
            gpu.check_device(uid)
        else:
            first = gpu.probe(uid)[uid]
            require(first["valid"],first)
            if not gpu.empty(first):
                code = BUSY
                return code
            gpu.check_device(uid)
            import torch
            last = gpu.probe(uid)[uid]
            require(last["valid"],last)
            if not gpu.empty(last):
                code = BUSY
                return code
            before = [first,last]
        preserve_uncommitted_epoch(job)
        check_claim(a,job)
        torch.cuda.set_device(0)
        prop = torch.cuda.get_device_properties(0)
        require(torch.cuda.device_count() == 1 and str(prop.uuid).removeprefix("GPU-").lower() == uid[4:], "torch mapping")
        if WIDE:
            torch.empty(1,device="cuda:0")
            own = sharing.sample(uid)[uid]
            require(own["valid"] and own["model"] == prop.name and own["ticks"].get(str(pid["pid"])) == pid["ticks"],own)
            record(p/"mapping.json",own)
        record(p/"start.json",dict(**a,worker=pid,before=before,started=idx.timestamp(),device=prop.name,
                                   version=str(torch.__version__),cuda=torch.version.cuda))
        from .training import execute
        if WIDE and {k:v for k,v in own["ticks"].items() if k!=str(pid["pid"])} != policy["ticks"]:
            code = BUSY
            return code

        def phase(stage,epoch,**fields):
            if WIDE and stage in ("train_start","validation_start","checkpoint","reload","test","finish"):
                boundary(stage.removesuffix("_start"),epoch)
            entry = dict(time=idx.timestamp(),stage=stage,epoch=epoch,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                         reserved_mib=torch.cuda.max_memory_reserved()/2**20,**fields)
            record(p/"progress.json",entry)
            print(json.dumps(entry),flush=True)
            if stage in ("train","final_validation","final_test") and not (p/"compute.json").is_file():
                row = gpu.probe(uid)[uid]
                require(row["valid"] and pid["pid"] in row["pids"]
                        and (WIDE or row["pids"] == [pid["pid"]]),row)
                record(p/"compute.json",dict(**entry,physical=row,process=pid))

        context = sharing.watch(dict(a,policy=policy),p) if WIDE else nullcontext()
        with context as boundary:
            execute(job,phase,a["code"])
            torch.cuda.synchronize()
        code = 0
    except BaseException:
        record(p/"failure.json",dict(time=idx.timestamp(),detail=traceback.format_exc()))
        raise
    finally:
        record(p/"exit.json",dict(code=code,process=pid,time=idx.timestamp(),uuid=uid))
    return code


def launch(plan,state,children,job,uid,series,prior=None):
    number = job["number"]
    with ExitStack() as stack:
        for path in (task_lock(number),Path(plan["locks"][uid]["path"])):
            handle = gpu.acquire(path)
            if handle is None:
                return "contended"
            stack.enter_context(handle)
            gpu.verify_fd(handle.fileno(),path)
            if path == task_lock(number):
                task_fd = handle.fileno()
            else:
                gpu_fd = handle.fileno()
        check = gpu.probe(uid)[uid]
        require(check["valid"] and gpu.binding(uid) == plan["locks"][uid]
                and gpu.allowed() == plan["cards"], check)
        if WIDE:
            policy, samples = sharing.recheck(plan,job,uid,prior,"locked",scratch())
            if not policy["ok"]:
                return "became_busy"
            check = dict(samples=samples,policy=policy)
        elif not gpu.empty(check):
            return "became_busy"
        require(len(state["active"]) < CAP and number not in state["active"] and not done(job).exists()
                and uid not in [a["uuid"] for a in state["active"].values()] and (cache(job)/"ready.json").is_file()
                and not final(job).exists() and not (work(job)/"gpu_completed.json").exists()
                and state["code"] == idx.head(),job["run_id"])
        a = dict(number=number,uuid=uid,token=uuid.uuid4().hex,lock=gpu.binding(uid),code=state["code"],
                 run_id=job["run_id"],reserved=idx.timestamp())
        if WIDE:
            a.update(policy=policy,index=plan["cards"][uid])
        p = folder(a)
        p.mkdir(parents=True)
        record(p/"admission.json",dict(**a,series=series,under_lock=check))
        delivery.remember_run(job["result_rel"])
        env = rt.runtime_env(task_id=job["run_id"])
        env.update(CUDA_VISIBLE_DEVICES=uid)
        if not WIDE or job["city"] == "tartu" or job["model_name"] == "MSTT":
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        state["active"][number] = a
        event(state,"reserve",**a)
        with (p/"worker.log").open("xb") as log:
            proc = subprocess.Popen([sys.executable,"-B","-u","-m",ENTRY,"worker",number,a["token"],
                                     str(gpu_fd),str(task_fd)],env=env,stdout=log,stderr=subprocess.STDOUT,
                                    pass_fds=(gpu_fd,task_fd),start_new_session=True)
            children[a["token"]] = proc
            a["process"] = process(proc.pid)
            event(state,"launch",**a)
    # close only our copies of the shared file descriptions
    return "launched"


def fail(state,name,reason,job=None):
    state["failed"][name] = reason
    event(state,"failure",task=name,reason=reason)
    if job is not None:
        delivery.training_failure(job["result_rel"],RuntimeError(reason))
    else:
        delivery.audit_failure(MODULE,RuntimeError(reason),batch=BATCH,key=name)


def reconcile(plan,state,children):
    for number,a in list(state["active"].items()):
        p,uid = folder(a),a["uuid"]
        proc = children.get(a["token"])
        rc = proc.poll() if proc else None
        who = read(p/"worker.json") if (p/"worker.json").exists() else a.get("process")
        handle = gpu.acquire(task_lock(number))
        if handle is None:
            if who:
                require(live(who) and gpu.binding(uid) == a["lock"], ("lifetime mismatch",a))
                if (p/"start.json").exists():
                    other = gpu.acquire(Path(a["lock"]["path"]))
                    require(other is None,"UUID lock lost")
            continue
        handle.close()
        if proc is None and live(who):
            # execv preserves children but discards the original Popen objects.
            # Reap only a matching worker after its private task lock is free.
            try:
                exited, status = os.waitpid(who["pid"], os.WNOHANG)
            except ChildProcessError:
                pass  # The worker belongs to a different controller process.
            else:
                if exited:
                    rc = os.waitstatus_to_exitcode(status)
        if (proc and rc is None) or live(who):
            continue
        row = gpu.probe(uid)[uid]
        require(row["valid"],row)
        if who and who["pid"] in row["pids"]:
            continue
        exit_record = read(p/"exit.json") if (p/"exit.json").exists() else {}
        retreat = read(p/"retreat.json") if (p/"retreat.json").exists() else None
        code = exit_record.get("code",BUSY if retreat else 1) if rc is None else rc
        if code != exit_record.get("code") and not (retreat and code == BUSY):
            code = code or 1
        children.pop(a["token"],None)
        job = next(j for j in plan["jobs"] if j["number"] == number)
        used = (p/"start.json").exists()
        history = dict(**a,exit_code=code,actual=used,compute=(p/"compute.json").is_file(),after=row,
                       released=idx.timestamp())
        if WIDE:
            history.update(reason=(retreat["reason"] if retreat else
                           "admission changed" if code==BUSY else "completed" if not code else "worker failure"))
            if who:
                history["process"] = who
            if not code and (p/"peak.json").is_file():
                peak = read(p/"peak.json")
                if peak["empty"] and not any(e["event"]=="release" and e["actual"]
                        and e["number"]==number for e in state["events"]):
                    record(scratch()/"peaks"/(a["token"]+".json"),peak)
        record(p/"release.json",history)
        del state["active"][number]
        if used and (not WIDE or (p/"mapping.json").exists()) and "first_exit" not in state:
            state["first_exit"] = a["token"]
        event(state,"release",**history)
        if code not in (0,BUSY):
            fail(state,number,f"{a['token']} exited {code} at {a['code']}",job)


def cpu_action(job,kind):
    mount()
    name = group(job) if kind=="prepare" else job["number"]
    with locked(local()/(kind+"_"+name+".lock")):
        if kind == "prepare":
            if not (cache(job)/"ready.json").is_file():
                prepare(job)
        elif not done(job).exists():
            publish(job)


def closed_progress(state):
    """Reconcile the last CPU completion even if the last polling snapshot predates it."""
    doc = read(scratch()/"plan.json")
    require(state["closed"] and not state["active"] and not state["failed"]
            and state["batch"] == doc["batch"] == BATCH and state["plan"] == identifier(doc)
            and state["cap"] == doc["cap"] == CAP and doc["permanent"]
            and doc["branch"] == BRANCH and doc["code_root"] == str(dr.code_root())
            and doc["export"] == mount()["export"], "closed batch mismatch")
    finished = []
    for job in doc["jobs"]:
        receipt = read(done(job))
        require(receipt["job"] == job["number"] and receipt["training"]["path"] == job["result_rel"],
                job["run_id"])
        finished.append(job["number"])
    require(len(finished) == len(set(finished)) == 24, "closed batch coverage")
    return dict(time=state["closed"], finished=finished, active={}, waiting=[], cpu=[], failed={}, total=len(finished))


def close_queue(state):
    progress = closed_progress(state)
    path = scratch()/"dispatch.json"
    if path.exists():
        require(read(path) == state, "closed dispatch changed")
    else:
        record(path,state)
    record(local()/"heartbeat.json",progress)
    return "complete"


def run(resume=False):
    lock = gpu.acquire(local()/"controller.lock")
    if lock is None:
        if resume:
            record(local()/"resume.json",dict(code=idx.head(),time=idx.timestamp()))
            print("Resume requested from running controller")
            return
        raise RuntimeError("batch controller already running")
    with lock, ThreadPoolExecutor(4) as loaders, ThreadPoolExecutor(3) as publishers:
        state = read(state_path()) if state_path().exists() else None
        if state is not None and state.get("closed"):
            # plan() records the current HEAD in versions/, part of the sealed comparison.
            # A delivery retry must retain the actual execution revisions and ledger.
            return close_queue(state)
        plan_doc = plan()
        jobs = plan_doc["jobs"]
        if state is None:
            state = dict(batch=BATCH,cap=CAP,plan=identifier(plan_doc),active={},failed={},events=[])
        require(state["batch"]==BATCH and state["cap"]==CAP and state["plan"] == identifier(plan_doc),"state mismatch")
        if resume:
            if state["failed"]:
                event(state,"repair",previous=state["failed"],code=idx.head())
            state["failed"] = {}
        state.update(controller=process(os.getpid()),code=idx.head())
        event(state,"controller",process=state["controller"],code=state["code"],total=len(jobs))
        children,futures = {},{}
        last_wait = 0
        while True:
            reconcile(plan_doc,state,children)
            for name,(future,job) in list(futures.items()):
                if future.done():
                    del futures[name]
                    try:
                        future.result()
                        event(state,"cpu_complete",task=name)
                    except Exception as exc:
                        traceback.print_exc()
                        fail(state,name,str(exc)[:400],job)
            request = local()/"resume.json"
            if request.exists() and read(request)["time"] != state.get("resume"):
                require(read(request)["code"]==idx.head(),"resume revision changed")
                state["resume"] = read(request)["time"]
                event(state,"resume",previous=state["failed"])
                return "restart"
            finished,ready = [],[]
            for job in jobs:
                num,g = job["number"],group(job)
                if num in state["active"] or num in state["failed"] or num in futures:
                    continue
                if done(job).exists():
                    finished.append(num)
                elif final(job).exists() or (work(job)/"gpu_completed.json").exists():
                    futures[num] = (publishers.submit(cpu_action,job,"publish"),job)
                elif not (cache(job)/"ready.json").is_file():
                    if g not in futures and g not in state["failed"]:
                        futures[g] = (loaders.submit(cpu_action,job,"prepare"),None)
                else:
                    ready.append(job)
            blocked = {j["model_name"] for j in jobs if j["number"] in state["failed"]
                       and not (work(j)/"gpu_completed.json").exists()}
            ready = [j for j in ready if j["model_name"] not in blocked]
            ready.sort(key=lambda j:(("30min","1h","2h","day").index(j["frequency"]),
                                     j["model_name"]=="stid",j["city"]!="tartu",j["model_name"]!="staeformer"))
            if len(finished)==len(jobs) and not futures and not state["active"]:
                require(not state["failed"],state["failed"])
                state["closed"] = idx.timestamp()
                event(state,"delivered",total=len(finished))
                return close_queue(state)
            if WIDE and ready and len(state["active"]) < CAP and (state["code"]!=idx.head()
                    or idx.git("diff","--name-only","HEAD","--","*.py","*.json").strip()):
                if time.monotonic()-last_wait > 45:
                    sharing.log(scratch()/"waiting.jsonl",reasons={"code":"revision pending resume"})
                    last_wait = time.monotonic()
            elif WIDE and ready and len(state["active"]) < CAP:
                mount()
                from MSTT.afr_runtime import resources, GIB
                headroom = resources()
                if headroom["available"] > headroom["reserve"] + 96*GIB:
                    active = {a["uuid"] for a in state["active"].values()}
                    choices = sharing.candidates(plan_doc,ready,active)
                    skipped = set()
                    for _, job, uid, prior, rows in choices:
                        if len(state["active"]) >= CAP:
                            break
                        if job not in ready or uid in active or uid in skipped:
                            continue
                        result = launch(plan_doc,state,children,job,uid,rows,prior)
                        if result == "launched":
                            ready.remove(job)
                            active.add(uid)
                        else:
                            skipped.add(uid)
                            sharing.log(scratch()/"waiting.jsonl",run=job["run_id"],uuid=uid,
                                        reasons={uid:result},lock=plan_doc["locks"][uid])
                    if ready and len(state["active"]) < CAP and time.monotonic()-last_wait > 45:
                        sharing.log(scratch()/"waiting.jsonl",reasons={"admission":"no safe unlocked card"},
                                    queued=[j["number"] for j in ready])
                        last_wait = time.monotonic()
                else:
                    sharing.log(scratch()/"waiting.jsonl",reasons={"host":"low available memory"},memory=headroom)
            elif ready and len(state["active"]) < CAP:
                mount()
                samples = [gpu.probe()]
                time.sleep(.45)
                samples.append(gpu.probe())
                reasons = {}
                for uid in plan_doc["cards"]:
                    if not ready or len(state["active"]) >= CAP:
                        break
                    if uid in [a["uuid"] for a in state["active"].values()]:
                        continue
                    series = [s[uid] for s in samples]
                    if not all(gpu.empty(r) for r in series):
                        reasons[uid] = "busy" if all(r["valid"] for r in series) else "telemetry"
                        continue
                    result = launch(plan_doc,state,children,ready[0],uid,series)
                    if result == "launched":
                        ready.pop(0)
                    else:
                        reasons[uid] = result
                if ready and len(state["active"]) < CAP and time.monotonic()-last_wait > 45:
                    print(idx.timestamp(),"waiting",reasons,flush=True)
                    with (scratch()/"waiting.jsonl").open("a") as out:
                        out.write(json.dumps(dict(time=idx.timestamp(),reasons=reasons,telemetry=samples[-1]))+"\n")
                    last_wait = time.monotonic()
            record(local()/"heartbeat.json",dict(time=idx.timestamp(),finished=finished,active=state["active"],
                       waiting=[j["number"] for j in ready],cpu=list(futures),failed=state["failed"],total=len(jobs)))
            time.sleep(random.uniform(2,4))


def status():
    state = read(state_path())
    print("batch",BATCH,"controller",state["controller"],"live",live(state["controller"]),
          "cap",CAP,"first_exit",state.get("first_exit"),"closed",state.get("closed"))
    if state.get("closed") or (local()/"heartbeat.json").exists():
        h = closed_progress(state) if state.get("closed") else read(local()/"heartbeat.json")
        print(h["time"],"finished",h["finished"],"ready",h["waiting"],"CPU",h["cpu"],"failed",h["failed"])
    if state.get("closed"):
        path = scratch()/"accepted.json"
        print("comparison accepted", read(path)["time"] if path.exists() else "pending")
    for k,a in state["active"].items():
        p = folder(a)/"progress.json"
        print(k,a["uuid"],a.get("process"),read(p) if p.exists() else "initializing")
