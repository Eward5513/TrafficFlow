"""One fixed GPU, one serial queue. Only the CPU stages overlap training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import time
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.run_contract import assess_run
from MSTT.run_local_observation_calibration import hardware, room, snapshot, valid_card
from MSTT.run_time_decomposition import cmdline, start_ticks, mem_available
from MSTT.signed_projection_protocol import guard
from MSTT.stepwise_protocol import (ARMS, BATCH, BRANCH, CONTROL, FREQ, KEYS, NAME, NEW, OPS, OUT, PLAN,
                                    RATE, ROOT, check_inputs, historical, inputs, matrix, prepare, read,
                                    receipt, register, require, version, work)

MODULE = "MSTT.run_stepwise"
COMMAND = [sys.executable,"-B","-u","-m",MODULE]
ACTIVE = CONTROL/"active.json"
STATUS = CONTROL/"status.json"
EVENTS = OPS/"dispatch.jsonl"


def event(kind, **fields):
    row = dict(event=kind, batch=BATCH, time=idx.timestamp(), timestamp=time.time(), **fields)
    with EVENTS.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(row["time"],kind,fields.get("key",""),fields.get("detail",""),flush=True)


def stamp(path):
    st = path.stat()
    return dict(path=str(path.resolve()),dev=st.st_dev,inode=st.st_ino)


def lock_file(uid):
    return runtime.gpu_lock_dir()/(uid+".lock")


def acquire(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def verify_fd(pid, fd, expected):
    path = Path(expected["path"])
    require(stamp(path) == expected and os.path.samestat(path.stat(),Path(f"/proc/{pid}/fd/{fd}").stat()),
            (pid,expected))
    with path.open("r") as trial:
        require(not acquire(trial), ("lease lost", pid,expected))


def probe(allowed):
    cards = hardware(allowed)
    require(cards and all(valid_card(c) for c in cards.values()), ("invalid GPU probe",cards))
    # Account for graphics processes too. Only the resident system desktop is exempt.
    display = subprocess.check_output(["nvidia-smi"], text=True)
    require("Processes:" in display, "GPU process table unavailable")
    for card in cards.values():
        card.update(graphics=[],other=[])
    for line in display.split("Processes:")[-1].splitlines():
        match = re.match(r"\|\s*(\d+)\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+(.+?)\s+\d+MiB\s*\|",line)
        if not match or int(match[1]) not in cards:
            continue
        card = cards[int(match[1])]
        name = Path(match[4]).name
        if match[3] == "G" and name in ("Xorg","gnome-shell","snapd-desktop-integration"):
            card["graphics"].append([int(match[2]),name])
        else:
            card["other"].append(int(match[2]))
    return cards


def idle(card):
    return not card["pids"] and not card["other"] and card["memory_free"] >= 12000 and (
        card["memory_used"] < 1024 and card["util"] == 0)


def admission(batch, index, uid):
    card = probe({uid})[index]
    require(uid == card["uuid"] and batch["uuid"] in (None,uid) and
            batch["locks"][uid] == stamp(lock_file(uid)), uid)
    return card


def need_gpu(job):
    if (OUT/job["relative_path"]).exists():
        return False
    return assess_run(work(job),run_id=job["run_id"],epochs=100)["phase"] != "complete"


def train(job, attempt):
    from MSTT.train import mstt_locations, resolve_output_root, _mstt_contract
    from MSTT.trainer import train_task

    cfg = dict(job["config"])
    rid, task = job["run_id"], job["task"]
    places = mstt_locations(cfg, task, RATE, resolve_output_root(cfg))
    temp = work(job)
    require(places["temp_run"] == temp and places["official_run"] == OUT/job["relative_path"]
            and not places["official_run"].exists(), rid)
    runtime.begin_task(rid)
    verdict = assess_run(temp,run_id=rid,epochs=100)
    print("recovery",verdict,flush=True)
    if temp.exists() and not (temp/"last_checkpoint.pt").exists():
        require(verdict["phase"] in ("fresh","blocked") and not (temp/"training_finished.json").exists()
                and not (temp/"training_history.json").exists(), verdict)
        recovery = runtime.task_dir(rid)/"recovery"/attempt
        recovery.parent.mkdir(exist_ok=True)
        temp.rename(recovery)
        verdict = assess_run(temp,run_id=rid,epochs=100)
    require(verdict["phase"] in ("absent","resume","fresh"), verdict)
    cfg["official_output_root"] = str(places["official_base"].relative_to(OUT))
    train_task(cfg, task=task, rate=RATE, output_root=places["write_base"])
    _mstt_contract(temp)
    require((temp/"last_checkpoint.pt").is_file(), rid)


def worker(request):
    req = read(request)
    folder, key, uid, pid = request.parent, req["key"], req["uuid"], os.getpid()
    batch = read(PLAN)
    job = batch["jobs"][key]
    started = dict(pid=pid,ticks=start_ticks(pid),time=idx.timestamp())
    ar.record(folder/"started.json",started)
    for fd, lock in ((req["fd"],req["lock"]), (req["slot_fd"],req["slot"])):
        verify_fd(pid,fd,lock)
    require(batch["uuid"] == uid == os.environ["CUDA_VISIBLE_DEVICES"] and batch["batch"] == req["batch"] == BATCH
            and request == OPS/"attempts"/key/req["attempt"]/"request.json" and req["head"] == idx.head()
            and req["training"] == version()["training"] and read(ACTIVE)["request"] == str(request)
            and job["arm"] in NEW and req["job"] == ar.identifier(job) and need_gpu(job), req)
    check_inputs(job["frequency"], req["inputs"])
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    card = admission(batch,req["index"],uid)
    if not idle(card):
        ar.record(folder/"busy.json",snapshot(card))
        return 75
    require(torch.cuda.device_count() == 1, uid)
    actual = str(torch.cuda.get_device_properties(0).uuid)
    require(actual.lower().removeprefix("gpu-") == uid[4:].lower(), (actual,uid))
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.empty(1, device="cuda")
    card = admission(batch,req["index"],uid)
    ar.record(folder/"gpu.json",dict(**started,mapped=actual,device=uid,observed=snapshot(card),
                                    gpu_time=idx.timestamp(),torch=torch.__version__,cuda=torch.version.cuda))
    if (card["pids"] | set(card["other"])) - {pid}:
        ar.record(folder/"busy.json",snapshot(card))
        return 75
    require(card["pids"] == {pid}, card)
    train(job, req["attempt"])
    require(req["training"] == version()["training"], "training implementation changed during fit")
    return 0


def launch(batch, job):
    key = job["key"]
    require(not read(ACTIVE) and key in KEYS and job["arm"] in NEW, key)
    if mem_available() < 48*1024**3:
        event("memory_wait",key=key)
        return None
    room(runtime.tasks_root(),32,2000)
    locked = batch["uuid"]
    cards = probe({locked} if locked else set(batch["locks"]))
    event("scan",key=key,cards={i:snapshot(c) for i,c in cards.items()})
    for i, card in sorted(cards.items()):
        uid = card["uuid"]
        if not idle(card):
            continue
        with (CONTROL/"worker.lock").open("a") as slot, lock_file(uid).open("r+") as lease:
            require(acquire(slot), "surviving worker owns batch slot")
            if not acquire(lease):
                event("contention",key=key,uuid=uid,lock=batch["locks"][uid])
                continue
            card = admission(batch,i,uid)
            if not idle(card):
                event("busy_recheck",key=key,card=snapshot(card))
                continue
            require(os.path.samestat(os.fstat(lease.fileno()),lock_file(uid).stat())
                    and not read(ACTIVE) and need_gpu(job) and batch["cap"] == 1, key)
            if locked is None:
                batch["uuid"] = uid
                ar.record(PLAN,batch)
                event("pinned",key=key,uuid=uid,lock=batch["locks"][uid])
            token = str(time.time_ns())
            folder = OPS/"attempts"/key/token
            folder.mkdir(parents=True)
            request = folder/"request.json"
            command = COMMAND+["--worker",str(request)]
            req = dict(key=key,index=i,uuid=uid,lock=stamp(lock_file(uid)),fd=lease.fileno(),attempt=token,
                       slot=stamp(CONTROL/"worker.lock"),slot_fd=slot.fileno(),batch=BATCH,command=command,
                       card=snapshot(card),head=idx.head(),training=version()["training"],job=ar.identifier(job),
                       inputs=read(receipt("inputs_"+job["frequency"]))["sha"],reserved=time.time())
            ar.record(request,req)
            ar.record(ACTIVE,dict(request=str(request)))
            event("reserve",key=key,uuid=uid,request=request,attempt=token)
            env = runtime.runtime_env(task_id=job["run_id"])
            env.update(CUDA_VISIBLE_DEVICES=uid, MSTT_READONLY_WINDOWS="1", NVIDIA_TF32_OVERRIDE="0",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8")
            with (folder/"worker.log").open("a") as log:
                proc = subprocess.Popen(command, env=env, pass_fds=(slot.fileno(),lease.fileno()),
                                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                        start_new_session=True,cwd=ROOT)
            # close() only. The child shares both open file descriptions.
        launched = dict(pid=proc.pid, ticks=start_ticks(proc.pid),time=idx.timestamp())
        ar.record(folder/"launched.json",launched)
        event("launch",key=key,attempt=token,uuid=uid,process=launched)
        return proc
    return None


def pulse(**state):
    ar.record(STATUS, dict(controller=os.getpid(),ticks=start_ticks(os.getpid()),time=idx.timestamp(),
                           batch=BATCH,active=read(ACTIVE),**state))


def follow(batch, proc=None, poll_cpu=None):
    """Also adopt a child whose controller exited between Popen and its PID record."""
    request = Path(read(ACTIVE)["request"])
    folder, req = request.parent, read(request)
    key, uid = req["key"], req["uuid"]
    require(uid == batch["uuid"] and req["batch"] == BATCH, req)
    job = batch["jobs"][key]
    register(job, "单卡训练中 · "+uid+" · "+req["attempt"],code=req["head"])
    last = -1
    while True:
        if poll_cpu:
            poll_cpu()
        if proc:
            proc.poll()
        with (CONTROL/"worker.lock").open("a") as slot:
            if acquire(slot):
                break
        if not (folder/"started.json").exists():
            pulse(stage="starting",key=key)
            time.sleep(2)
            continue
        info = read(folder/"started.json")
        pid = info["pid"]
        if start_ticks(pid) != info["ticks"] or str(request) not in cmdline(pid):
            time.sleep(1)
            continue
        try:
            verify_fd(pid,req["fd"],req["lock"])
        except FileNotFoundError:
            continue
        log = work(job)/"training_log.jsonl"
        step = work(job)/"time_first_step.json"
        progress = read(work(job)/"training_history.json") if (work(job)/"training_history.json").is_file() else []
        card = admission(batch,req["index"],uid)
        first = read(step) if step.is_file() else None
        stats = dict(key=key,pid=pid,worker_ticks=info["ticks"],uuid=uid,epoch=len(progress),first_step=bool(first),
                     logfile=str(folder/"worker.log"),modified=log.stat().st_mtime if log.exists() else None,
                     card=snapshot(card))
        pulse(stage="training",**stats)
        if last != len(progress) or first and not (folder/"first_update.json").exists():
            if first:
                require(first["optimizer_step_completed"] and first["gpu_uuid"] == uid, key)
                if not (folder/"first_update.json").exists():
                    ar.record(folder/"first_update.json",first)
            event("heartbeat",**stats)
            last = len(progress)
        if (card["pids"] | set(card["other"])) - {pid} and (folder/"gpu.json").exists():
            event("unexpected_external_process",**stats)
        if proc:
            try:
                proc.wait(timeout=20 if first else 5)
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(15)
    code = proc.wait() if proc else None
    outcome = read(folder/"exit.json") if (folder/"exit.json").exists() else {}
    started = read(folder/"started.json") if (folder/"started.json").exists() else {}
    if code is None:
        code = outcome.get("code")
    pid = started.get("pid")
    card = admission(batch,req["index"],uid)
    while pid in card["pids"] or (pid and start_ticks(pid) == started["ticks"] and str(request) in cmdline(pid)):
        time.sleep(2)
        card = admission(batch,req["index"],uid)
    used = (folder/"gpu.json").is_file()
    busy = (folder/"busy.json").exists() and code == 75
    row = dict(key=key,uuid=uid,attempt=req["attempt"],code=code,actual_gpu=used,process=started,
               release=time.time(),card=snapshot(card),busy=busy,request=str(request))
    ar.record(folder/"released.json",row)
    event("released",**row)
    ar.record(ACTIVE,{})
    if busy:
        register(job,"锁内复查繁忙，继续等待")
        return False
    if code != 0 and need_gpu(job):
        raise RuntimeError(f"{key} worker exited {code}, see {folder}/worker.log")
    return True


def archive(job):
    from MSTT.train import _mstt_contract
    from analysis.mstt_observation_correction.stepwise.audit import identity

    key, f, rel = job["key"], job["frequency"], job["relative_path"]
    data = check_inputs(f,read(receipt("inputs_"+f))["sha"])
    if job["control"]:
        result = historical(job,data)
        stage = "只读复用原始 TimeE"
    else:
        dest, rid = OUT/rel, job["run_id"]
        register(job,"训练结束，待发布和 CPU2 归档")
        if not dest.exists():
            runtime.publish_result(rid,rel,contract=_mstt_contract,cleanup=False)
        _mstt_contract(dest)
        item = delivery.training_event(rel,BATCH)
        if not item.get("archive") or item["index"] != "written":
            item = delivery.register_training(dest,BATCH)
        marker = item["archive"]
        manifest = read(OUT/marker["receipt"])
        require(ar.verify(marker) == dest and manifest["identity"] == delivery.training_info(dest)
                and (not work(job).exists() or ar.snapshot(work(job)) == manifest["files"]), key)
        result = dict(archive=marker,sha=ar.sha(dest/"best_checkpoint.pt"),publication=runtime.read_publish_status(rid),
                      reuse=False)
        stage = "新训 100 轮，正式发布和 CPU2 原位归档通过"
    evidence = identity(job,data,result)
    result.update(time=idx.timestamp(),primary=evidence["primary"],secondary=evidence["secondary"],
                  parameters=evidence["parameters"],inputs=job["inputs"],outputs=job["outputs"])
    register(job,stage+f" · 主轮 {result['primary']} · 副轮 {result['secondary']}",result)
    ar.record(receipt(key),result)
    event("verified",key=key,archive=result["archive"])


def inputs_for(f,jobs):
    key = "inputs_"+f
    if receipt(key).exists():
        check_inputs(f,read(receipt(key))["sha"])
    else:
        sha = prepare(f,jobs)
        ar.record(receipt(key),dict(sha=sha,time=idx.timestamp(),file=inputs(f)))
    event("inputs_verified",key=key)


def cpu_stage(key, fn, *args):
    for attempt in range(3):
        try:
            event("cpu_start",key=key)
            fn(*args)
            event("cpu_end",key=key)
            return
        except Exception as exc:
            failure = traceback.format_exc()
            print(failure,flush=True)
            ar.record(CONTROL/"failures"/(key+"_"+str(time.time_ns())+".json"),
                      dict(traceback=failure,time=idx.timestamp(),head=idx.head()))
            if isinstance(exc, OSError) and attempt < 2:
                time.sleep(15*(attempt+1))
                continue
            raise


def controller(batch):
    from analysis.mstt_observation_correction.stepwise.report import frequency, summary

    jobs = batch["jobs"]
    failures = {}
    pending = {}
    done = set()

    def fail(key, exc):
        detail = f"{type(exc).__name__} {exc}"
        failures[key] = detail
        event("failure",key=key,detail=detail)
        if key in jobs:
            register(jobs[key], ("复用未通过" if jobs[key]["control"] else "训练或发布未通过")+" · "+detail)
        else:
            delivery.audit_failure(NAME,exc,batch=BATCH,key=key)

    def collect():
        for key,future in list(pending.items()):
            if future.done():
                try:
                    future.result()
                    done.add(key)
                except Exception as exc:
                    fail(key,exc)
                del pending[key]

    def schedule_cpu():
        collect()
        for f in FREQ:
            key = "score_"+f
            if (key not in pending and key not in failures and key not in done
                    and all(a+"_"+f in done for a in NEW) and ("E_"+f in done or "E_"+f in failures)):
                pending[key] = publish.submit(cpu_stage,key,frequency,f,jobs)

    def finish_job(key):
        if key not in pending and key not in done:
            pending[key] = publish.submit(cpu_stage,key,archive,jobs[key])

    with ThreadPoolExecutor(1) as prep, ThreadPoolExecutor(1) as publish:
        if read(ACTIVE):
            key = read(Path(read(ACTIVE)["request"]))["key"]
            event("adopt",key=key)
            try:
                if follow(batch):
                    finish_job(key)
            except RuntimeError as exc:
                if read(ACTIVE):
                    raise
                fail(key,exc)
        for f in FREQ:
            key = "inputs_"+f
            pending[key] = prep.submit(cpu_stage,key,inputs_for,f,jobs)
        for f in FREQ:
            ready = "inputs_"+f
            while ready in pending:
                schedule_cpu()
                pulse(stage="preparing",frequency=f,pending=list(pending),failed=failures)
                if ready in pending:
                    time.sleep(5)
            if ready in failures:
                continue
            finish_job("E_"+f)
            for a in NEW:
                key = a+"_"+f
                job = jobs[key]
                if key in pending or key in failures or key in done:
                    continue
                schedule_cpu()
                if not need_gpu(job):
                    finish_job(key)
                    continue
                check_inputs(f,read(receipt(ready))["sha"])
                register(job,"就绪，等待独占单卡",code=idx.head())
                while True:
                    require(not (CONTROL/"STOP").exists(), "dispatch paused")
                    proc = launch(batch,job)
                    if proc is None:
                        schedule_cpu()
                        pulse(stage="waiting",key=key,uuid=batch["uuid"],pending=list(pending),failed=failures)
                        time.sleep(random.uniform(5,12))
                        continue
                    try:
                        if follow(batch,proc,schedule_cpu):
                            finish_job(key)
                            break
                    except RuntimeError as exc:
                        if read(ACTIVE):
                            raise
                        fail(key,exc)
                        break
        while pending:
            schedule_cpu()
            pulse(stage="delivery",pending=list(pending),failed=failures)
            if pending:
                time.sleep(5)
    if all("score_"+f in done for f in FREQ):
        cpu_stage("summary",summary,batch)
    require(not failures and len(done) == 28 and receipt("summary").is_file(), (failures,sorted(done)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--detach",action="store_true")
    parser.add_argument("--worker",type=Path)
    args = parser.parse_args()
    require(socket.gethostname().split(".")[0] == "gpu2" and idx.ref() == BRANCH and ROOT == Path.cwd()
            and os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and ar.cpu_root() == OUT
            and not any(os.getenv(k) for k in ("MSTT_AFR_DIRECT","TRAFFICFLOW_RESULT_REL",
                "TRAFFICFLOW_AUDIT_SOURCES","MSTT_COUNT_WINDOWS","MSTT_OBS_SCRATCH","TRAFFICFLOW_EVIDENCE_MAP")),ROOT)
    mount = guard()
    if args.worker:
        code = 1
        try:
            code = worker(args.worker)
        except BaseException:
            traceback.print_exc()
        ar.record(args.worker.parent/"exit.json",dict(time=idx.timestamp(),code=code))
        return code
    require(not os.environ.get("MSTT_READONLY_WINDOWS"), "controller prepares maps")
    runtime.scheduler_dir(BATCH)
    OPS.mkdir(parents=True,exist_ok=True)
    if args.detach:
        with (OPS/"controller.log").open("a") as log:
            proc = subprocess.Popen(COMMAND+(["--resume"] if args.resume else []),
                                    start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        print(proc.pid,OPS/"controller.log",CONTROL)
        return 0
    with (CONTROL/"controller.lock").open("a") as lock:
        require(acquire(lock), "another stepwise controller is active")
        session = OPS/"controllers"/str(time.time_ns())
        session.mkdir(parents=True)
        try:
            room(OUT,160,100000)
            room(runtime.tasks_root(),240,50000)
            require(runtime.gpu_lock_dir() == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks", CONTROL)
            allowed = probe(None)
            locks = {c["uuid"]:stamp(lock_file(c["uuid"])) for c in allowed.values()}
            state = dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),head=idx.head(),time=idx.timestamp(),
                         command=COMMAND+sys.argv[1:],mount=mount,versions=version(),devices={k:snapshot(v) for k,v in allowed.items()})
            ar.record(session/"start.json",state)
            jobs = matrix()
            if PLAN.exists():
                batch = read(PLAN)
                require(args.resume and jobs == batch["jobs"] and batch["locks"] == locks and ACTIVE.exists()
                        and batch["roots"] == dr.runtime_roots() and batch["cap"] == 1, "resume identity")
            else:
                require(not args.resume and not ACTIVE.exists() and all(not work(jobs[k]).exists()
                        and not (OUT/jobs[k]["relative_path"]).exists() for k in KEYS), "batch collision")
                batch = dict(batch=BATCH,branch=BRANCH,roots=dr.runtime_roots(),jobs=jobs,queue=KEYS,
                             locks=locks,cap=1,expand=False,uuid=None,initial=state,control=CONTROL,
                             data={f:str(inputs(f)) for f in FREQ},recovery=COMMAND+["--resume","--detach"],
                             pairing=["split","seed","date","target_slot","sample_index","edge_id"])
                ar.record(ACTIVE,{})
                ar.record(PLAN,batch)
            event("controller",session=session,pid=os.getpid(),head=idx.head(),uuid=batch["uuid"])
            if not args.resume:
                for job in jobs.values():
                    register(job,"待核验原始 E" if job["control"] else "已登记，待核验正式输入")
            controller(batch)
            pulse(stage="complete")
            ar.record(session/"exit.json",dict(code=0,time=idx.timestamp()))
            return 0
        except BaseException:
            error = traceback.format_exc()
            ar.record(session/"exit.json",dict(code=1,time=idx.timestamp(),traceback=error))
            if ACTIVE.exists():
                pulse(stage="interrupted",error=error)
            raise


if __name__ == "__main__":
    sys.exit(main())
