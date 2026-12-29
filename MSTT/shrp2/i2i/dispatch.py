"""One persistent GPU4 reservation ledger. Publication and scoring audits are CPU-only."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback

import psutil

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from experiment_archive import read, record, require, sha
from experiment_index import timestamp
from .. import inputs
from ..dispatch import contract, lock_id, verify_fd
from . import devices
from .protocol import (BATCH, BRANCH, CAP, FREQ, REPORT, cache, final, journal, local, matrix,
                       scratch, work)

ENTRY = "MSTT.shrp2.i2i"


def roots():
    require(socket.gethostname() == "gpu4" and idx.ref() == BRANCH and Path.cwd() == dr.code_root(), "wrong checkout")
    require(idx.git("remote","get-url","origin").decode().strip().endswith("Eward5513/TrafficFlow.git"), "origin")
    require(os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and "TRAFFICFLOW_RESULT_REL" not in os.environ, "batch")
    cpu = ar.cpu_root(ar.CHICAGO)
    require(dr.data_root() == dr.output_root() == cpu == Path(os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"])
            and os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"] and os.access(cpu,os.W_OK), "CPU2")
    dirs = (dr.shrp2_results_root(), dr.shrp2_training_root(), runtime.tasks_root())
    require(all(p.resolve() == p and p.stat().st_dev == cpu.stat().st_dev for p in dirs)
            and all(os.access(p,os.W_OK) for p in (dirs[0],dirs[2]))
            and dirs[2] == cpu/".trafficflow-scratch/gpu4/tasks", "storage")
    require(runtime.gpu_lock_dir() == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks"
            and not dr.tmp_root().is_relative_to(dr.code_root()), "host locks")


def clean():
    allowed = {idx.INDEX, REPORT+"/report.md"}
    changed = idx.git("status","--porcelain","--untracked-files=all").decode().splitlines()
    require(all(s[3:] in allowed for s in changed), ("uncommitted source",changed[:10]))
    for version in ("8b452093","2a8fb252","ca3297d3","bf1fb386","0febd41f"):
        idx.git("merge-base","--is-ancestor",version,"HEAD")


def identity(pid):
    proc = psutil.Process(pid)
    ticks = int(Path("/proc",str(pid),"stat").read_text().rsplit(")",1)[1].split()[19])
    return dict(pid=pid, created=proc.create_time(), ticks=ticks)


def live(worker):
    try:
        return bool(worker and identity(worker["pid"]) == worker and
                    psutil.Process(worker["pid"]).status() != psutil.STATUS_ZOMBIE)
    except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
        return False


def log(event, **details):
    row = dict(time=timestamp(), batch=BATCH, event=event, controller=os.getpid(), **details)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    with (journal()/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def freeze(mode):
    clean()
    cards = devices.authorized()
    locks = {u:lock_id(runtime.gpu_lock_dir()/(u+".lock")) for u in cards}
    meta = inputs.verify_metadata(FREQ)
    jobs = matrix(meta)
    plan = dict(batch=BATCH, branch=BRANCH, root=str(dr.code_root()), input=str(dr.data_root()),
                output=str(dr.output_root()), tmp=str(dr.tmp_root()), cpu2_export=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],
                scratch=str(scratch()), locks=locks, devices=cards, cap=CAP, inputs=meta, jobs=jobs,
                configs={j["run_id"]:ar.identifier(j) for j in jobs}, interpreter=sys.executable,
                dependencies={p:importlib.metadata.version(p) for p in ("torch","numpy","psutil","pandas")},
                resume=[sys.executable,"-B","-u","-m",ENTRY,"resume"])
    path = journal()/"plan.json"
    if path.exists():
        frozen = read(path)
        require(mode == "resume" and frozen["plan"] == plan, "frozen GPU4 submission changed or requires resume")
        idx.git("merge-base","--is-ancestor",frozen["code"],"HEAD")
    else:
        require(mode == "run" and not any(final(j).exists() or work(j).exists() for j in jobs)
                and not (journal()/"state.json").exists(), "unexpected training identity")
        record(path,dict(plan=plan,code=idx.head(),created=timestamp()))
    log("plan",mode=mode,code=idx.head(),identity=identity(os.getpid()),devices=cards,cap=CAP,
        jobs=list(plan["configs"]),session=os.environ.get("TMUX_PANE"),argv=sys.argv)
    return plan


def active(states):
    busy = {}
    for run,state in states.items():
        for a in state["attempts"]:
            if "exit" not in a:
                require(a["uuid"] not in busy and run not in busy.values(), "duplicate GPU or task reservation")
                busy[a["uuid"]] = run
    require(len(busy) <= CAP, busy)
    return busy


def persist(states):
    record(journal()/"state.json",dict(batch=BATCH,cap=CAP,reserved=active(states),tasks=states,time=timestamp()))


def attempt_dir(a):
    return journal()/ar.component(a["token"])


def try_lock(path):
    stream = path.open("r+")
    try:
        fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


def launch(plan, states, children, job, uid, prior):
    run = job["run_id"]
    state = states[run]
    lock = plan["locks"][uid]
    handle = try_lock(Path(lock["path"]))
    if handle is None:
        log("contention",run=run,uuid=uid,lock=lock)
        return False
    with handle:
        fd = handle.fileno()
        verify_fd(fd,lock)
        require(devices.authorized() == plan["devices"], "authorization changed")
        policy = devices.recheck(plan,job,uid,prior,"locked")
        if not policy["ok"]:
            log("busy_recheck",run=run,uuid=uid,reason=policy["reason"])
            return False
        busy = active(states)
        require(len(busy)<CAP and uid not in busy and run not in busy.values() and state["phase"]=="ready"
                and plan["configs"][run] == ar.identifier(job) and not final(job).exists()
                and not (work(job)/"gpu_completed.json").exists(), "dispatch identity")
        token = f"{run}_{len(state['attempts'])+1:03d}"
        cmd = [sys.executable,"-B","-u","-m",ENTRY,"worker",run,str(fd),token]
        a = dict(token=token,run=run,uuid=uid,index=plan["devices"][uid],lock=lock,policy=policy,
                 cmd=cmd,code=idx.head(),reserved=timestamp())
        folder = attempt_dir(a)
        folder.mkdir(exist_ok=True)
        state["attempts"].append(a)
        state["phase"] = "reserved"
        persist(states)
        log("reserved",run=run,token=token,uuid=uid,shared=policy["shared"],active=active(states))
        # The task descriptor closes the fork-to-PID gap on controller restart.
        with (folder/"lifetime.lock").open("a") as guard, (folder/"worker.log").open("xb") as out:
            fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = runtime.runtime_env(task_id=run)
            env.update(CUDA_VISIBLE_DEVICES=uid, SHRP2_PHYSICAL_INDEX=a["index"])
            if job["model_name"]=="MSTT":
                env["PYTORCH_CUDA_ALLOC_CONF"] = policy["signature"]["allocator"]
            try:
                proc = subprocess.Popen(cmd,cwd=dr.code_root(),env=env,stdin=subprocess.DEVNULL,
                                        stdout=out,stderr=subprocess.STDOUT,start_new_session=True,
                                        pass_fds=(fd,guard.fileno()))
            except OSError as exc:
                a.update(exit=timestamp(),returncode="launch_error",error=str(exc))
                state["phase"] = "failed"
                persist(states)
                log("launch_error",run=run,token=token,uuid=uid,error=str(exc))
                raise
            children[token] = proc
            a.update(worker=identity(proc.pid),launched=timestamp())
    # No LOCK_UN on either inherited open file description.
    state["phase"] = "running"
    persist(states)
    log("launch",run=run,token=token,uuid=uid,worker=a["worker"],code=a["code"])
    return True


def worker(run, fd, token):
    roots()
    plan = read(journal()/"plan.json")["plan"]
    ledger = read(journal()/"state.json")
    job = next(j for j in plan["jobs"] if j["run_id"] == run)
    a = ledger["tasks"][run]["attempts"][-1]
    folder = attempt_dir(a)
    uid = a["uuid"]
    require(token == a["token"] and a["code"] == idx.head() and "exit" not in a and
            active(ledger["tasks"]) == ledger["reserved"] and ledger["reserved"][uid] == run
            and uid == os.environ["CUDA_VISIBLE_DEVICES"] and devices.authorized() == {uid:a["index"]}
            and plan["root"] == str(dr.code_root()) and sys.executable == plan["interpreter"]
            and not final(job).exists() and not (work(job)/"gpu_completed.json").exists(), "worker identity")
    verify_fd(fd,plan["locks"][uid])
    who = identity(os.getpid())
    record(folder/"worker.json",who)
    runtime.begin_task(run)
    from ..training import train_and_score
    import torch

    policy = devices.recheck(plan,job,uid,a["policy"],"child",token)
    record(folder/"admission.json",policy)
    if not policy["ok"]:
        return devices.RETRY
    verify_fd(fd,a["lock"])
    require(torch.cuda.device_count() == 1, "worker mask")
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix("GPU-").lower() == uid[4:].lower(), "wrong device")
    row = devices.sample(uid)[uid]
    pid = str(os.getpid())
    require(row["valid"] and row["ticks"].get(pid) == who["ticks"], row)
    record(folder/"start.json",dict(time=timestamp(),worker=who,token=token,uuid=uid,card=row,lock=a["lock"],
                                    code=a["code"],name=props.name))
    if {p:t for p,t in row["ticks"].items() if p != pid} != policy["ticks"]:
        return devices.RETRY
    with devices.watch(dict(a,policy=policy),folder) as phase:
        if job["model_name"]=="MSTT":
            require(os.environ["PYTORCH_CUDA_ALLOC_CONF"]==policy["signature"]["allocator"],"allocator")
            directory = work(job)
            if not (directory/"last_checkpoint.pt").exists() and (directory/"monitoring").exists():
                # Preserve the interrupted init probes without duplicating them in the new monitor.
                (directory/"monitoring").rename(folder/"prior_uncommitted_monitoring")
        train_and_score(job,scene_cache=cache(),phase=phase,code=a["code"],
                        checkpoint_residuals=policy["signature"].get("checkpoint_residuals",False))
    return 0


def reconcile(job, states, children):
    run = job["run_id"]
    state = states[run]
    a = state["attempts"][-1]
    folder = attempt_dir(a)
    proc = children.get(a["token"])
    if proc and proc.poll() is None:
        return
    if (folder/"lifetime.lock").exists():
        guard = try_lock(folder/"lifetime.lock")
        if guard is None:
            return
        guard.close()
    if (folder/"worker.json").exists():
        who = read(folder/"worker.json")
        require(who == a.setdefault("worker",who), "worker PID reused")
    who = a.get("worker")
    if live(who):
        return
    row = devices.sample(a["uuid"])[a["uuid"]]
    require(row["valid"], row)
    if who and row["ticks"].get(str(who["pid"])) == who["ticks"]:
        return
    code = proc.returncode if proc else None
    if (folder/"exit.json").exists():
        evidence = read(folder/"exit.json")
        if code is None:
            code = evidence["returncode"]
    elif code is None and (folder/"retreat.json").exists():
        code = devices.RETRY
    if (folder/"start.json").exists():
        a["start"] = read(folder/"start.json")
    if (folder/"retreat.json").exists():
        a["retreat"] = read(folder/"retreat.json")["reason"]
    a.update(exit=timestamp(),returncode=code,reconciled=not bool(proc))
    children.pop(a["token"],None)
    complete = (work(job)/"gpu_completed.json").is_file()
    state["phase"] = "gpu_done" if complete else ("ready" if code == devices.RETRY else "failed")
    persist(states)
    log("exit",token=a["token"],run=run,returncode=code,uuid=a["uuid"],phase=state["phase"],
        observed=bool(a.get("start")),active=active(states),retreat=a.get("retreat"))
    if code == 0 and complete:
        peak = read(folder/"peak.json")
        require(peak["token"] == a["token"] and peak["uuid"] == a["uuid"], "peak provenance")
        record(journal()/"peaks"/(a["token"]+".json"),peak)
    if state["phase"] == "failed":
        error = RuntimeError(f"{a['token']} exited {code}, inspect worker.log")
        delivery.training_failure(job["result_rel"],error)
        raise error


def publish(job, attempts):
    roots()
    run = job["run_id"]
    d = work(job)
    if not final(job).exists() and not (d/"manifest.json").exists():
        gpu = read(d/"gpu_completed.json")
        require(attempts and attempts[-1].get("start") and "exit" in attempts[-1], "GPU exit evidence")
        record(d/"dispatch.json",dict(job=run,attempts=attempts))
        for a in attempts:
            shutil.copytree(attempt_dir(a),d/"logs"/a["token"],dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("lifetime.lock"))
        record(d/"run_metadata.json",dict(status="completed",config=job,checkpoint_format=2,
               branch=BRANCH,code=gpu["code"],started=attempts[0]["reserved"],finished=gpu["time"],
               epochs=gpu["epochs"],peak_mib=gpu["peak_mib"],gpu_uuid=attempts[-1]["uuid"]))
        record(d/"manifest.json",dict(run_id=run,files=ar.snapshot(d)))
        contract(d,job)
    dest = runtime.publish_result(run,job["result_rel"],contract=lambda path:contract(path,job))
    status = runtime.read_publish_status(run)
    receipt = status["training_archive"]
    require(dest == final(job) == ar.verify(receipt) and status["phase"] == "published" and
            status["experiment_index"] == "written" and receipt["path"] == job["result_rel"], status)
    require(list(dr.training_glob(dest.parents[3],dest.parents[2].name+"/seed_42/"+run)) == [dest],
            "published scan")
    record(journal()/(run+".published.json"),receipt)
    return receipt


def capacity():
    root = dr.output_root()
    return (psutil.virtual_memory().available >= 96*2**30 and shutil.disk_usage(root).free >= 64*2**30
            and os.statvfs(root).f_favail > 20000)


def loop(plan, pool, readers, stop):
    from .audit import individual, joint
    jobs = {j["run_id"]:j for j in plan["jobs"]}
    path = journal()/"state.json"
    if path.exists():
        ledger = read(path)
        states = ledger["tasks"]
        require(ledger["batch"] == BATCH and ledger["cap"] == CAP and list(states) == list(jobs)
                and active(states) == ledger["reserved"], "ledger")
    else:
        states = {r:dict(run=r,phase="queued",attempts=[]) for r in jobs}
    running = active(states)
    for r,j in jobs.items():
        state = states[r]
        delivery.remember_run(j["result_rel"])
        if r in running.values():
            continue
        if state.get("audit"):
            require(state["phase"]=="verified" and ar.verify(state["receipt"]) == final(j)
                    and ar.verify(state["audit"]).is_dir(),r)
        elif state.get("receipt"):
            state["phase"] = "published"
        elif final(j).exists() or (work(j)/"gpu_completed.json").exists():
            require(state["attempts"],"unowned result")
            state["phase"] = "gpu_done"
        else:
            state["phase"] = "queued"
    persist(states)
    children, prep, cpu = {}, {}, {}
    waiting = 0
    while not all(s["phase"] == "verified" for s in states.values()):
        for r in list(active(states).values()):
            reconcile(jobs[r],states,children)
        for r,j in jobs.items():
            state = states[r]
            phase = state["phase"]
            if phase == "queued" and capacity():
                key = (j["dataset_id"],j["input_type"],j["target_type"])
                if key not in prep:
                    prep[key] = readers.submit(inputs.prepare,cache(),j,stop)
                if prep[key].done():
                    prep[key].result()
                    state["phase"] = "ready"
                    persist(states)
                    log("ready",run=r)
            if r in cpu and cpu[r].done():
                receipt = cpu.pop(r).result()
                if phase == "publishing":
                    state.update(phase="published",receipt=receipt)
                else:
                    require(phase=="auditing",phase)
                    state.update(phase="verified",audit=receipt)
                persist(states)
                log(state["phase"],run=r,receipt=receipt)
            if state["phase"] == "gpu_done":
                state["phase"] = "publishing"
                cpu[r] = pool.submit(publish,j,state["attempts"])
                persist(states)
            elif state["phase"] == "published":
                state["phase"] = "auditing"
                cpu[r] = pool.submit(individual,j,state["receipt"])
                persist(states)
        busy = active(states)
        todo = [jobs[r] for r,s in states.items() if s["phase"] == "ready"]
        record(local()/"controller.json",dict(time=timestamp(),identity=identity(os.getpid()),active=busy,
                                              phases={r:s["phase"] for r,s in states.items()}))
        if todo and len(busy)<CAP and capacity():
            roots()
            clean()
            denied = set()
            for _,r,uid,policy in devices.candidates(plan,todo,busy):
                if len(active(states)) >= CAP:
                    break
                if uid in denied or states[r]["phase"] != "ready":
                    continue
                denied.add(uid)
                launch(plan,states,children,jobs[r],uid,policy)
            if active(states) == busy:
                waiting += 1
                if waiting%10 == 1:
                    log("wait",active=busy,ready=[j["run_id"] for j in todo])
                time.sleep(random.uniform(2,5))
                continue
        time.sleep(2 if len(busy)<CAP else 5)
    require(not active(states) and not children and not cpu, "unfinished stages")
    roots()
    receipt = joint(plan,states)
    record(journal()/"accepted.json",dict(time=timestamp(),states=states,audit=receipt,code=idx.head()))
    log("accepted",runs=len(states),audit=receipt)


def main():
    mode, *args = sys.argv[1:]
    require(socket.gethostname()=="gpu4" and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and
            idx.ref() == BRANCH, "wrong host, branch or batch")
    if mode == "worker":
        run,fd,token = args
        code = 1
        try:
            code = worker(run,int(fd),token)
        finally:
            record(journal()/ar.component(token)/"exit.json",dict(returncode=code,time=timestamp()))
        sys.exit(code)
    require(not args and mode in ("run","resume"), mode)
    roots()
    with (local()/"controller.lock").open("a") as controller:
        fcntl.flock(controller,fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime.begin_task(BATCH)
        journal().mkdir(exist_ok=True)
        try:
            plan = freeze(mode)
            with ThreadPoolExecutor(max_workers=2) as pool, ThreadPoolExecutor(max_workers=2) as readers:
                stop = threading.Event()
                try:
                    loop(plan,pool,readers,stop)
                finally:
                    stop.set()
        except BaseException as exc:
            traceback.print_exc()
            log("failure",code=idx.head(),error=repr(exc))
            path = journal()/f"failure_{time.time_ns()}.json"
            record(path,dict(time=timestamp(),code=idx.head(),trace=traceback.format_exc()))
            delivery.audit_failure("shrp2/"+BATCH,exc,batch=BATCH,key=path.stem)
            raise
