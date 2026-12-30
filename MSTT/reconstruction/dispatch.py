"""One GPU4 dispatcher, durable reservation before exec, UUID and attempt locks inherited by workers."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

import psutil

import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require
from experiment_index import timestamp
from . import plan as planning
from .protocol import BATCH, NEW, control, immutable, product, _started

RETRY = 75
CAP = 4

# Physical telemetry and PID identity follow the GPU4 i2i launcher.
def sample(only=None):
    cmd = ["nvidia-smi", "-q", "-x"]
    if only:
        cmd.extend(["-i",only])
    root = ET.fromstring(subprocess.check_output(cmd, timeout=10))
    result = {}
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    for gpu in root.findall("gpu"):
        uid = gpu.findtext("uuid")
        require(uid == "GPU-"+str(uuid.UUID(uid[4:])) and uid not in result, uid)
        index = gpu.findtext("minor_number")
        row = dict(index=index, time=time.time(), model=gpu.findtext("product_name"),
                   mode=gpu.findtext("compute_mode"), valid=False, processes={}, ticks={}, age={})
        result[uid] = row
        try:
            for k in ("free","total","reserved","used"):
                row[k] = int(gpu.findtext("fb_memory_usage/"+k).split()[0])
            row["util"] = int(gpu.findtext("utilization/gpu_util").split()[0])
            processes = gpu.find("processes")
            if processes is None or (processes.text or "").strip() == "N/A":
                continue
            for p in processes.findall("process_info"):
                pid = str(int(p.findtext("pid")))
                ticks = int(Path("/proc", pid, "stat").read_text().rsplit(")",1)[1].split()[19])
                row["ticks"][pid] = ticks
                row["age"][pid] = uptime-ticks/os.sysconf("SC_CLK_TCK")
                row["processes"][pid] = int(p.findtext("used_memory").split()[0])
            row["valid"] = (row["mode"] == "Default" and 0 <= row["util"] <= 100 and row["free"] >= 0
                            and abs(row["total"]-row["free"]-row["reserved"]-row["used"]) <= 32
                            and os.access("/dev/nvidia"+index, os.R_OK | os.W_OK))
        except (ValueError, AttributeError, IndexError, FileNotFoundError, PermissionError, TypeError) as exc:
            row["error"] = str(exc)
    require(result and (not only or list(result) == [only]), "unexpected device enumeration")
    return result


def authorized():
    rows = sample()
    order = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],
                                    text=True, timeout=10)
    indices = {u.strip(): i.strip() for i,u in (line.split(",") for line in order.splitlines())}
    require(indices == {k:r["index"] for k,r in rows.items()}, "physical index / minor mapping")
    for var in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","SLURM_JOB_GPUS"):
        value = os.environ.get(var)
        if value is not None and value != "all":
            allowed = value.split(",")
            rows = {k:r for k,r in rows.items() if k in allowed or r["index"] in allowed}
    require(rows and any(r["valid"] for r in rows.values()), "no authorized GPU telemetry")
    return {k:r["index"] for k,r in rows.items() if os.access("/dev/nvidia"+r["index"], os.R_OK | os.W_OK)}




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



def lock_path(uid):
    return rt.gpu_lock_dir()/(uid+".lock")


def inode(stat):
    return [stat.st_dev,stat.st_ino]


def grants():
    result = {}
    for uid,index in authorized().items():
        path = lock_path(uid)
        require(path.is_file() and path.resolve()==path and os.access(path,os.W_OK),path)
        result[uid] = dict(index=index, path=str(path), inode=inode(path.stat()))
    require(len({tuple(d["inode"]) for d in result.values()})==len(result),"aliased UUID locks")
    return result


def acquire(path, *, create=False):
    handle = path.open("a" if create else "r+")
    try:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def verify_fd(fd, binding):
    path = Path(binding["path"])
    require(inode(os.fstat(fd)) == binding["inode"] == inode(path.stat()) and path.resolve()==path, path)
    fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(acquire(path) is None,"lock not visible through shared path")


def idle(row):
    require(row["valid"], ("telemetry failed",row))
    return not row["processes"] and row["used"] < 512 and row["free"] >= 9600 and row["util"] < 5


def jobs(plan, phase):
    for case in sorted(plan["cases"].values(),key=lambda c:plan["config"]["frequencies"].index(c["frequency"])):
        for role in NEW if phase in ("train","finish") else (None,):
            name = phase+"_"+case["key"]+("_"+role if role else "")
            yield dict(name=name,phase=phase,case=case["key"],role=role)


def folder(a):
    return control()/"workers"/a["token"]


def active(state):
    running = [a for a in state["attempts"] if "exit" not in a]
    require(len({a["uuid"] for a in running}) == len(running) ==
            len({a["task"]["name"] for a in running}) <= CAP,"duplicate reservation or capacity")
    return running


def ready(plan, task):
    phase,case,role = task["phase"],plan["cases"][task["case"]],task["role"]
    opened = (product(plan,"test")/"opening.json").exists()
    require(opened == (phase in ("finish","predictions")), ("phase/opening",phase,opened))
    require(task in list(jobs(plan,phase)),task)
    if phase=="train":
        require(case["jobs"][role]["train"] and (control()/"reused.json").is_file(),task)
    if phase in ("new","replay"):
        require((control()/"trained.json").is_file(),task)
    if phase in ("replay","finish","predictions"):
        require((product(plan,"seal")/case["key"]/"manifest.json").is_file(),task)


def attach(a, fd, lifetime):
    plan = planning.load()
    uid = a["uuid"]
    path = folder(a)
    task = a["task"]
    state = read(control()/"dispatch.json")
    require(any(r["token"]==a["token"] and r["task"]==task and r["uuid"]==uid for r in active(state))
            and a["code"]==idx.head() and os.environ["CUDA_VISIBLE_DEVICES"]==uid
            and authorized()=={uid:a["lock"]["index"]} and plan["devices"][uid]==a["lock"], "worker grant")
    verify_fd(fd,a["lock"])
    verify_fd(lifetime,a["lifetime"])
    ready(plan,task)
    who = identity(os.getpid())
    immutable(path/"worker.json",who)
    if not idle(sample(uid)[uid]):
        return RETRY
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify_fd(fd,a["lock"])
    if not idle(sample(uid)[uid]):
        return RETRY
    require(torch.cuda.device_count()==1,"single visible GPU")
    torch.cuda.set_device(0)
    torch.empty(1,device="cuda:0")
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).removeprefix("GPU-").lower()==uid[4:].lower(),"cuda:0 UUID mismatch")
    row = sample(uid)[uid]
    require(row["valid"] and row["ticks"].get(str(os.getpid()))==who["ticks"],row)
    immutable(path/"start.json",dict(time=timestamp(),worker=who,token=a["token"],uuid=uid,card=row,
              lock=a["lock"],code=a["code"],name=props.name,torch=torch.__version__,cuda=torch.version.cuda))
    if len(row["ticks"])!=1:
        return RETRY

    def started():
        torch.cuda.synchronize()
        immutable(path/"forward.json",dict(time=timestamp(),worker=who,uuid=uid,token=a["token"],
                                          allocated=torch.cuda.memory_allocated(),task=task))
    _started.set(started)
    from . import panels, roles
    phase,case,role = task["phase"],plan["cases"][task["case"]],task["role"]
    if phase in ("train","finish"):
        info = panels.metadata(plan,case)
        if phase=="train":
            roles.train(plan,case,info,role)
        else:
            roles.finish(plan,case,info,role)
    else:
        panels.generate(plan,case,phase,"cuda:0")
    torch.cuda.synchronize()
    verify_fd(fd,a["lock"])
    record(path/"peak.json",dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
    return 0


def worker(token, fd, lifetime):
    a = next(a for a in active(read(control()/"dispatch.json")) if a["token"]==token)
    try:
        code = attach(a,fd,lifetime)
    except BaseException:
        record(folder(a)/"error.json",dict(time=timestamp(),trace=traceback.format_exc()))
        raise
    immutable(folder(a)/"exit.json",dict(code=code,token=token,time=timestamp()))
    return code


def event(state,kind,**values):
    row = dict(time=timestamp(),kind=kind,controller=os.getpid(),batch=BATCH,
               reserved=[a["uuid"] for a in active(state)],**values)
    state["events"].append(row)
    record(control()/"dispatch.json",state)
    print(json.dumps(row,ensure_ascii=False),flush=True)


def attempt(plan,state,children,task,uid):
    binding = plan["devices"][uid]
    lock = acquire(lock_path(uid))
    if lock is None:
        return "contention"
    with lock:
        verify_fd(lock.fileno(),binding)
        if not idle(sample(uid)[uid]):
            return "busy_recheck"
        require(grants()==plan["devices"] and len(active(state))<CAP and task["name"] not in state["done"],task)
        ready(plan,task)
        token = task["name"]+"_"+uuid.uuid4().hex[:10]
        a = dict(token=token,uuid=uid,task=task,lock=binding,time=timestamp(),code=idx.head())
        path = folder(a)
        path.mkdir(parents=True)
        guard = path/"lifetime.lock"
        with guard.open("x+") as lease, (path/"worker.log").open("xb") as log:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            a["lifetime"] = dict(path=str(guard),inode=inode(guard.stat()))
            state["attempts"].append(a)
            event(state,"reserve",token=token,task=task,uuid=uid,lock=binding)
            env = rt.runtime_env()
            env.update(CUDA_VISIBLE_DEVICES=uid,MSTT_GPU_INDEX=binding["index"])
            cmd = [sys.executable,"-B","-u","-m","MSTT.split_prior","worker",token,str(lock.fileno()),str(lease.fileno())]
            child = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                     pass_fds=(lock.fileno(),lease.fileno()),start_new_session=True)
            children[token] = child
            a["process"] = identity(child.pid)
            event(state,"launch",token=token,process=a["process"],uuid=uid)
    return "launched"


def reconcile(plan,state,children):
    errors = []
    for a in list(active(state)):
        path,token,uid = folder(a),a["token"],a["uuid"]
        proc = children.get(token)
        for tag in ("worker","start","forward"):
            f = path/(tag+".json")
            if tag not in a and f.exists():
                a[tag] = read(f)
                if tag=="forward":
                    event(state,"forward",token=token,details=a[tag])
                else:
                    record(control()/"dispatch.json",state)
        if proc and proc.poll() is None:
            continue
        who = a.get("worker") or a.get("process")
        if live(who):
            continue
        guard = acquire(path/"lifetime.lock")
        if guard is None:
            continue
        with guard:
            card = sample(uid)[uid]
            require(card["valid"],card)
            if who and card["ticks"].get(str(who["pid"]))==who["ticks"]:
                continue
            result = read(path/"exit.json") if (path/"exit.json").exists() else {}
            code = result.get("code",-1)
            if proc and proc.returncode!=0:
                code = proc.returncode
            a["exit"] = dict(time=timestamp(),code=code,card=card,receipt=result)
            if "start" in a:
                state.setdefault("first_exit",dict(token=token,time=a["exit"]["time"],limit=CAP))
            if code==0 and result.get("token")==token:
                state["done"][a["task"]["name"]] = token
            elif code!=RETRY:
                errors.append((token,code))
            event(state,"exit",token=token,code=code,uuid=uid,first=state.get("first_exit",{}).get("token")==token)
    return errors


def collect(plan,state,task):
    """CPU checks and snapshot/publication start on release, independently of other GPU tasks."""
    from . import panels, transfer
    phase,case,role = task["phase"],plan["cases"][task["case"]],task["role"]
    if phase=="train":
        logs = [folder(a)/"worker.log" for a in state["attempts"] if a["task"]==task]
        transfer.freeze(plan,case,role,logs)
    elif phase=="finish":
        transfer.publish(plan,case,role)
    elif phase in ("reuse","replay","predictions"):
        panels.evaluate(plan,case,phase)
    else:
        panels.isolation(plan,case,phase)
    return task["name"]


def state_now():
    path = control()/"dispatch.json"
    return read(path) if path.exists() else dict(attempts=[],events=[],done={},accepted=[],waits={})


def dispatch(plan,phase):
    state = state_now()
    tasks = list(jobs(plan,phase))
    require(all(a["task"] in tasks for a in active(state)), "outstanding workers in another phase")
    event(state,"enter",phase=phase)
    children, futures, errors = {},{},[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            errors.extend(reconcile(plan,state,children))
            for task in tasks:
                name = task["name"]
                if name in state["done"] and name not in state["accepted"]:
                    if name not in futures:
                        futures[name] = pool.submit(collect,plan,state,task)
                    if futures[name].done():
                        exc = futures[name].exception()
                        if exc is not None:
                            if not errors:
                                traceback.print_exception(type(exc),exc,exc.__traceback__)
                                errors.append((name,str(exc)[:1000]))
                        else:
                            state["accepted"].append(name)
                            event(state,"accepted",task=name)
            if errors:
                raise RuntimeError(f"paused after {errors}")
            if all(t["name"] in state["accepted"] for t in tasks):
                require(not active(state),phase)
                event(state,"complete",phase=phase)
                return
            running = active(state)
            free = CAP-len(running)
            pending = [t for t in tasks if t["name"] not in state["done"] and
                       all(t!=a["task"] for a in running)]
            if pending and free:
                require(shutil.disk_usage(control()).free>150*2**30,"insufficient CPU2 space")
                rows = sample()
                for uid,binding in plan["devices"].items():
                    if not pending or len(active(state))>=CAP or psutil.virtual_memory().available<64*2**30:
                        break
                    if any(a["uuid"]==uid for a in active(state)):
                        continue
                    require(rows[uid]["index"]==binding["index"],uid)
                    reason = attempt(plan,state,children,pending[0],uid) if idle(rows[uid]) else "busy"
                    if reason=="launched":
                        pending.pop(0)
                    else:
                        key = uid+"/"+reason
                        wait = state["waits"].setdefault(key,dict(first=timestamp(),count=0))
                        wait.update(count=wait["count"]+1,last=timestamp())
                        if wait["count"]==1 or wait["count"]%120==0:
                            event(state,"wait",uuid=uid,reason=reason,count=wait["count"])
                record(control()/"dispatch.json",state)
            time.sleep(random.uniform(1.5,3.0))


def audit(plan):
    state = state_now()
    reserved = {}
    peak = 0
    for row in state["events"]:
        if row["kind"]=="reserve":
            require(row["uuid"] not in reserved,row)
            reserved[row["uuid"]] = row["token"]
        if row["kind"]=="exit":
            require(reserved.pop(row["uuid"])==row["token"],row)
        require(set(reserved)==set(row["reserved"]) and len(reserved)<=CAP,row)
        peak = max(peak,len(reserved))
    phases = ("reuse","train","new","replay","finish","predictions")
    expected = {t["name"] for p in phases for t in jobs(plan,p)}
    require(not reserved and not active(state) and set(state["done"])==set(state["accepted"])==expected
            and len(expected)==32 and state["first_exit"]["limit"]==CAP, "dispatch completeness")
    for a in state["attempts"]:
        if a["exit"]["code"]==0:
            require("forward" in a or any(old["task"]==a["task"] and "forward" in old
                                        for old in state["attempts"]),a["token"])
    return dict(peak=peak, first_exit=state["first_exit"], waits=state["waits"], completed=len(expected),
                failed=[a["token"] for a in state["attempts"] if a["exit"]["code"] not in (0,RETRY)],
                actual_forward=sum("forward" in a for a in state["attempts"]), ledger=identifier(state))
