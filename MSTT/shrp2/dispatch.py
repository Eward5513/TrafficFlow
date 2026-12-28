"""One physical card for the entire batch, one lifetime-locked worker at a time."""
import fcntl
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
from . import inputs
from .protocol import BATCH, BRANCH, cache, control, matrix, work, final


def log(event, **details):
    row = dict(time=timestamp(), batch=BATCH, event=event, pid=os.getpid())
    if "pid" in details:
        details["worker_pid"] = details.pop("pid")
    row.update(details)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (control()/"events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False)+"\n")
        f.flush()
        os.fsync(f.fileno())


def roots():
    require(socket.gethostname() == "gpu2" and idx.ref() == BRANCH and Path.cwd() == dr.code_root(), "wrong host/checkout")
    require(idx.git("remote", "get-url", "origin").decode().strip().endswith("Eward5513/TrafficFlow.git"), "origin")
    require(os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and "TRAFFICFLOW_RESULT_REL" not in os.environ, "batch")
    cpu = ar.cpu_root(ar.CHICAGO)
    require(dr.data_root() == dr.output_root() == cpu and os.access(cpu, os.W_OK)
            and dr.shrp2_training_root().stat().st_dev == cpu.stat().st_dev
            and dr.shrp2_results_root().stat().st_dev == cpu.stat().st_dev, "CPU2 mount")
    require(runtime.gpu_lock_dir() == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks"
            and not dr.tmp_root().is_relative_to(dr.code_root()), "lock root")
    return cpu


def gpu_snapshot():
    def query(key, fields):
        out = subprocess.check_output(["nvidia-smi", "--query-"+key+"="+fields, "--format=csv,noheader,nounits"],
                                      text=True, timeout=15)
        return [[v.strip() for v in line.split(",")] for line in out.splitlines() if line.strip()]
    index, uuid = os.environ["SHRP2_PHYSICAL_INDEX"], os.environ["CUDA_VISIBLE_DEVICES"]
    require("," not in uuid and uuid.startswith("GPU-") and len(uuid) == 40, "one full GPU UUID required")
    devices = query("gpu","index,uuid,memory.total,memory.used,utilization.gpu")
    rows = [r for r in devices if r[0] == index and r[1] == uuid]
    require(len(rows) == 1, (index, uuid, devices))
    pids = [int(pid) for gpu,pid in query("compute-apps","gpu_uuid,pid") if gpu == uuid]
    _,_,total,used,load = rows[0]
    return dict(index=int(index), uuid=uuid, pids=pids, total=int(total), used=int(used), load=int(load))


def idle(card):
    return not card["pids"] and card["used"] < 1024 and card["load"] <= 5


def lock_id(path):
    stat = path.stat()
    require(path.resolve() == path, path)
    return dict(path=str(path), dev=stat.st_dev, inode=stat.st_ino)


def verify_fd(fd, identity):
    path = Path(identity["path"])
    require(lock_id(path) == identity and os.path.samestat(path.stat(), os.fstat(fd)), "GPU lock changed")
    with path.open("r+") as check:
        try:
            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError("shared GPU UUID lock not visible")


def controller_check():
    changed = idx.git("status","--porcelain","--untracked-files=all").decode().splitlines()
    allowed = {idx.INDEX, f"analysis/shrp2/{BATCH}/report.md"}
    require(all(line[3:] in allowed for line in changed), ("uncommitted source", changed[:8]))
    for version in ("8b45209364e108024519b71c3792694a6e49790f","b6b4f5b1","54e32ab3"):
        idx.git("merge-base","--is-ancestor",version,"HEAD")


def freeze(mode):
    cpu = roots()
    controller_check()
    state = control()/"plan.json"
    card = gpu_snapshot()
    log("preflight", card=card, code=idx.head(), mode=mode, argv=sys.argv)
    inputs_meta = inputs.verify_metadata()
    jobs = matrix()
    for job in jobs:
        job.update(hashes=inputs_meta["datasets"][job["dataset_id"]]["hashes"], gpu_uuid=card["uuid"],
                   gpu_index=card["index"])
    lock = runtime.gpu_lock_dir()/(card["uuid"]+".lock")
    plan = dict(batch=BATCH, branch=BRANCH, root=str(dr.code_root()), input=str(dr.data_root()), output=str(cpu),
                tmp=str(dr.tmp_root()), cpu2_export=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],
                gpu=card["uuid"], index=card["index"], lock=lock_id(lock), concurrency=1, jobs=jobs, inputs=inputs_meta,
                interpreter=sys.executable, resume=[sys.executable,"-B","-u","-m","MSTT.shrp2","resume"])
    if state.exists():
        require(mode == "resume", "existing plan requires resume")
        old = read(state)
        require(plan == old["plan"], "locked plan changed")
        idx.git("merge-base","--is-ancestor",old["code"],"HEAD")
    else:
        require(mode == "run" and not any(final(j).exists() or work(j).exists() for j in jobs), "existing result")
        record(state, dict(plan=plan, code=idx.head(), created=timestamp()))
    log("queue", jobs=[j["run_id"] for j in jobs], lock=plan["lock"], concurrency=1)
    return plan


def run_file(job):
    return control()/(job["run_id"]+".json")


def wait_capacity():
    while (psutil.virtual_memory().available < 28*2**30 or shutil.disk_usage(dr.tmp_root()).free < 32*2**30
           or shutil.disk_usage(dr.output_root()).free < 16*2**30):
        log("capacity_wait")
        time.sleep(20)


def available(job, plan, n, state):
    while True:
        wait_capacity()
        card = gpu_snapshot()
        reason = "busy"
        if idle(card):
            lock = Path(plan["lock"]["path"]).open("r+")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                reason = "contended"
            else:
                verify_fd(lock.fileno(), plan["lock"])
                card = gpu_snapshot()
                if idle(card):
                    require(card["uuid"] == plan["gpu"] and card["index"] == plan["index"]
                            and plan["jobs"][n] == job and not final(job).exists()
                            and not (work(job)/"gpu_completed.json").exists(), "dispatch identity")
                    require(not any(a.get("exit") is None for a in state["attempts"]), "live attempt")
                    for prev in plan["jobs"][:n]:
                        require(read(run_file(prev))["phase"] == "verified", prev["run_id"])
                    return lock, card
            lock.close()
        log("wait", run=job["run_id"], reason=reason, card=card)
        time.sleep(random.uniform(8,15))


def reconcile(state, job):
    """The controller flock is inherited by the worker, so a replacement waits for it too."""
    for attempt in state["attempts"]:
        if "exit" in attempt:
            continue
        pid = attempt.get("pid")
        require(not pid or not psutil.pid_exists(pid) or psutil.Process(pid).create_time() != attempt["created"],
                ("surviving worker", pid))
        end = control()/attempt["end_file"]
        result = read(end) if end.exists() else dict(returncode="interrupted")
        attempt.update(exit=timestamp(), **result, reconciled=True)
        log("reconcile", run=job["run_id"], attempt=attempt)
    record(run_file(job), state)


def dispatch(n, job, plan, state, batch_fd):
    lock, card = available(job, plan, n, state)
    run = job["run_id"]
    token = f"{run}_{len(state['attempts'])+1:02d}"
    command = [sys.executable,"-B","-u","-m","MSTT.shrp2","worker", str(n), str(lock.fileno()), token]
    attempt = dict(command=command, code=idx.head(), token=token, card=card, lock=plan["lock"],
                   reserved=timestamp(), end_file=token+".exit.json", log=token+".log")
    state["attempts"].append(attempt)
    state["phase"] = "reserved"
    record(run_file(job), state)
    log("reserved", run=run, token=token, card=card)
    try:
        with (control()/attempt["log"]).open("xb") as out:
            proc = subprocess.Popen(command, cwd=dr.code_root(), env=runtime.runtime_env(task_id=run),
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(lock.fileno(), batch_fd))
    finally:
        # Never LOCK_UN the open description passed to the child.
        lock.close()
    attempt.update(pid=proc.pid, created=psutil.Process(proc.pid).create_time(), launched=timestamp())
    state["phase"] = "running"
    record(run_file(job), state)
    log("launch", run=run, **attempt)
    code = proc.wait()
    while proc.pid in gpu_snapshot()["pids"]:
        time.sleep(1)
    attempt.update(exit=timestamp(), returncode=code)
    state["phase"] = "exited"
    record(run_file(job), state)
    log("exit", run=run, token=token, returncode=code, card=gpu_snapshot())
    if code == 75:
        return
    require(code == 0 and (work(job)/"gpu_completed.json").is_file(), attempt)


def watch(token, done):
    while not done.is_set():
        try:
            card = gpu_snapshot()
            record(control()/(token+".heartbeat.json"), dict(time=timestamp(), pid=os.getpid(), card=card))
            if set(card["pids"]) - {os.getpid()}:
                log("foreign_gpu_process", token=token, card=card)
                record(control()/(token+".exit.json"), dict(time=timestamp(), returncode=75))
                os._exit(75)
        except Exception:
            traceback.print_exc()
            os._exit(74)
        done.wait(4)


def worker(n, fd, token):
    roots()
    plan = read(control()/"plan.json")["plan"]
    job = plan["jobs"][n]
    state = read(run_file(job))
    require(state["attempts"][-1]["token"] == token and state["attempts"][-1]["code"] == idx.head()
            and job["gpu_uuid"] == os.environ["CUDA_VISIBLE_DEVICES"] == plan["gpu"]
            and not final(job).exists(), "worker identity")
    verify_fd(fd, plan["lock"])
    runtime.begin_task(job["run_id"])
    from .training import train_and_score
    import torch
    if not idle(gpu_snapshot()):
        return 75
    require(torch.cuda.device_count() == 1, "worker mask")
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    props = torch.cuda.get_device_properties(0)
    actual = str(props.uuid).removeprefix("GPU-").lower()
    require(actual == plan["gpu"][4:].lower(), (actual, plan["gpu"]))
    card = gpu_snapshot()
    require(os.getpid() in card["pids"], card)
    if len(card["pids"]) != 1:
        return 75
    log("gpu_start", run=job["run_id"], token=token, card=card, created=psutil.Process().create_time(),
        code=idx.head(), lock=plan["lock"], name=props.name)
    done = threading.Event()
    thread = threading.Thread(target=watch, args=(token,done), daemon=True)
    thread.start()
    try:
        train_and_score(job)
    finally:
        done.set()
        thread.join()
    return 0



def contract(directory, job):
    runtime.metadata_complete(directory)
    require(read(directory/"resolved_config.json") == job, "training identity")
    files = read(directory/"manifest.json")["files"]
    require(all((directory/name).is_file() and (directory/name).stat().st_size == item["bytes"]
                and sha(directory/name) == item["sha256"] for name,item in files.items()), "manifest verification")
    require(set(files) == {str(f.relative_to(directory)) for f in directory.rglob("*")
                           if f.is_file() and f != directory/"manifest.json"}, "manifest coverage")
    required = {"first_batch.json","last_checkpoint.pt","best_checkpoint.pt","selection.json",
                "training_history.json","validation_reload.json","test_open.json","gpu_completed.json",
                "resolved_config.json","run_metadata.json","checkpoint_comparison.json"}
    for split in ("validation","test"):
        required.add(split+"_sampling_metrics.json")
        for seed in inputs.p.SEEDS:
            required.add(f"predictions/seed_{seed}/{split}.npz")
    if job["model_name"] == "MSTT":
        from MSTT.trainer import run_is_complete
        required.update(("best_by_loss_checkpoint.pt","monitoring/health.jsonl","monitoring/manifest.json"))
        require(run_is_complete(directory), "TimeE completion")
    require(required <= files.keys(), required-files.keys())
    seal = read(directory/"selection.json")["seal"]
    require(seal["history"] == files["training_history.json"]["sha256"]
            and seal["config"] == files["resolved_config.json"]["sha256"]
            and seal["last"] == files["last_checkpoint.pt"]["sha256"]
            and all(files[name]["sha256"] == winner["sha256"] for name,winner in seal["choices"].items()),
            "training seal")


def assemble(job, state):
    d = work(job)
    if (d/"manifest.json").exists():
        contract(d, job)
        return
    gpu = read(d/"gpu_completed.json")
    attempts = state["attempts"]
    require(attempts and attempts[-1]["returncode"] == 0, "missing clean exit")
    record(d/"dispatch.json", dict(job=job["run_id"], attempts=attempts))
    logs = d/"logs"
    logs.mkdir(exist_ok=True)
    for a in attempts:
        for path in control().glob(a["token"]+".*"):
            shutil.copy2(path, logs/path.name)
    record(d/"run_metadata.json", dict(status="completed", config=job, checkpoint_format=2,
           branch=BRANCH, code=gpu["code"], started=attempts[0]["reserved"], finished=gpu["time"],
           epochs=gpu["epochs"], peak_mib=gpu["peak_mib"], gpu_uuid=job["gpu_uuid"]))
    record(d/"manifest.json", dict(run_id=job["run_id"], files=ar.snapshot(d)))
    contract(d, job)


def complete(n, job, plan, batch_fd):
    run = job["run_id"]
    path = run_file(job)
    state = read(path) if path.exists() else dict(run=run, phase="queued", attempts=[])
    require(state["run"] == run, run)
    reconcile(state, job)
    if state["phase"] == "verified":
        ar.verify(state["receipt"])
        contract(final(job), job)
        require(delivery.accepted(delivery.training_event(job["result_rel"])), "training index")
        log("reuse", run=run)
        return state
    delivery.remember_run(job["result_rel"])
    if not final(job).exists():
        if not (work(job)/"gpu_completed.json").exists():
            wait_capacity()
            state["phase"] = "inputs"
            record(path, state)
            inputs.prepare(cache(), job)
            while not (work(job)/"gpu_completed.json").exists():
                roots()
                controller_check()
                dispatch(n, job, plan, state, batch_fd)
        assemble(job, state)
        state["phase"] = "training_complete"
        record(path, state)
    else:
        require(state["attempts"], "unrelated published run")
        contract(final(job), job)
    roots()
    published = runtime.publish_result(run, job["result_rel"], contract=lambda path:contract(path, job))
    status = runtime.read_publish_status(run)
    require(published == final(job) and status["phase"] == "published" and status["experiment_index"] == "written"
            and status["training_archive"]["path"] == job["result_rel"], status)
    require(ar.verify(status["training_archive"]) == published, published)
    state.update(phase="verified", verified=timestamp(), receipt=status["training_archive"], delivery=status["delivery_key"])
    record(path, state)
    log("verified", run=run, receipt=state["receipt"])
    return state


def controller(mode):
    with (control()/"controller.lock").open("a") as batch:
        fcntl.flock(batch, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = "preflight"
        try:
            plan = freeze(mode)
            states = []
            for n, job in enumerate(plan["jobs"]):
                active = job["run_id"]
                states.append(complete(n,job,plan,batch.fileno()))
            active = "audit"
            roots()
            from .audit import deliver
            receipt = deliver(plan, states)
            log("accepted", runs=len(states), audit=receipt)
            record(control()/"accepted.json", dict(time=timestamp(), states=states, audit=receipt))
        except BaseException as exc:
            traceback.print_exc()
            log("failure", stage=active, error=repr(exc))
            failure = control()/f"failure_{time.time_ns()}.json"
            record(failure, dict(time=timestamp(), stage=active, code=idx.head(), trace=traceback.format_exc()))
            if idx.ref() == BRANCH:
                delivery.audit_failure("shrp2/"+active, exc, batch=BATCH, key=failure.stem)
            raise


def main():
    mode, *args = sys.argv[1:]
    require(socket.gethostname() == "gpu2" and idx.ref() == BRANCH and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH,
            "wrong host, branch or batch")
    if mode == "worker":
        n, fd, token = args
        code = 1
        try:
            code = worker(int(n), int(fd), token)
        finally:
            record(control()/(ar.component(token)+".exit.json"), dict(returncode=code, time=timestamp()))
        sys.exit(code)
    require(mode in ("run","resume") and not args, mode)
    controller(mode)
