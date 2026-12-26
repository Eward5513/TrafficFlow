"""One batch lease and one shared physical UUID lease per live GPU worker."""
from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid

import data_root as dr
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from .protocol import _started, control, immutable, load_plan
from . import devices, workspace


def process(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return dict(pid=pid, ticks=int(stat[19])) if stat[0] != "Z" else None
    except FileNotFoundError:
        return None


def log_root(batch):
    return rt.task_dir("reconstruct_"+batch)/"logs"


def status(batch):
    root = control(batch)
    result = {}
    for path in sorted(root.glob("*.json")):
        if path.stem in ("plan","controller","dispatch","progress","failure","complete","space"):
            item = read(path)
            if path.stem == "plan":
                item = {k:item[k] for k in ("batch","branch","code","counts","host","generation")}
            if path.stem == "controller":
                item["alive"] = process(item["process"]["pid"]) == item["process"]
            result["last_failure" if path.stem == "failure" else path.stem] = item
    if "dispatch" in result:
        for job in result["dispatch"]["active"].values():
            path = root/"workers"/job["attempt"]/"heartbeat.json"
            if path.exists():
                heartbeat = read(path)
                job["heartbeat"] = heartbeat
                job["alive"] = process(heartbeat["process"]["pid"]) == heartbeat["process"]
    return result


def lease(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


@contextlib.contextmanager
def heartbeat(path, details, progress=None):
    stop = threading.Event()
    def beat():
        while True:
            record(path,dict(**details,process=process(os.getpid()),heartbeat=time.time(),
                             progress=progress() if progress else None))
            if stop.wait(20):
                return
    thread = threading.Thread(target=beat,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _smi(query):
    result = subprocess.check_output(["nvidia-smi","--query-"+query,"--format=csv,noheader,nounits"],
                                     text=True,timeout=30)
    return [[s.strip() for s in line.split(",")] for line in result.splitlines() if line.strip()]


def available(plan, authorized):
    gpu = _smi("gpu=index,uuid,memory.free,memory.used,utilization.gpu")
    occupied = {v[0] for v in _smi("compute-apps=gpu_uuid")}
    permitted = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = set(permitted.split(",")) if permitted is not None else None
    result = {}
    for index, physical, free, used, utilization in gpu:
        require(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}",physical), physical)
        if index not in authorized and physical not in authorized:
            continue
        require(allowed is None or index in allowed or physical in allowed, "GPU outside inherited authorization")
        idle = (physical not in occupied and int(used) < 512 and int(utilization) < 5
                and int(free) >= plan["config"]["resources"]["gpu_free_mib"])
        result[physical] = dict(index=index, idle=idle, free=int(free))
    require(len(result) == len(authorized), "unknown or duplicate physical GPU")
    return result


def _capacity(resources, limit):
    fields = dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
    memory = int(fields["MemAvailable"].split()[0])/(1024**2)
    return min(limit, resources.get("max_io_workers",limit),len(os.sched_getaffinity(0))//resources["cpu_per_worker"],
               max(0,int((memory-4)//resources["memory_gib_per_worker"])))


def _completion(plan, job):
    from . import panels, roles, transfer
    stage = job["stage"]
    case = plan["cases"][job["case"]]
    evidence = dict(plan=identifier(plan), signature=job["signature"])
    if stage == "train":
        spec = case["jobs"][job["role"]]
        source = transfer.resolve(plan,case,spec)
        evidence["selection"] = sha(source/"selection.json")
        if "storage" in plan:
            folder = transfer.receipt_dir(plan,spec)
            evidence["accepted"] = sha(folder/"accepted.json")
            evidence["released"] = sha(folder/"released.json")
    elif stage == "finish":
        native = roles.native_evidence(plan,case,job["role"])
        require(native, f"incomplete native finish {job['name']}")
        evidence["native"] = native
    elif stage in ("base","replay","predictions"):
        split = "test" if stage == "predictions" else "validation"
        folder = panels.area(plan,case,split)
        evidence["panel"] = sha(folder/(stage+".json"))
        if stage == "base":
            evidence["isolation"] = sha(folder/"isolation.json")
    return evidence


def _done(plan, job):
    from . import roles, transfer
    path = control(plan["batch"])/"done"/(job["name"]+".json")
    if job["stage"]=="finish":
        case = plan["cases"][job["case"]]
        spec = case["jobs"][job["role"]]
        if not path.exists() and not transfer.result(plan,spec).exists():
            return False
        actual = roles.native_evidence(plan,case,job["role"])
        if actual is None:
            if path.exists():
                require(not rt.official_result(spec["result_rel"]).exists(), "incomplete official result")
                folder = path.parent.parent/"invalidated"
                folder.mkdir(exist_ok=True)
                path.rename(folder/(path.stem+"_"+str(time.time_ns())+".json"))
            return False
        fresh = dict(plan=identifier(plan),signature=job["signature"],native=actual)
        if path.exists() and "native" not in read(path):
            require(read(path)=={k:fresh[k] for k in ("plan","signature")},"old finish identity")
            immutable(path.parent.parent/"native"/path.name,fresh)
        else:
            immutable(path,fresh)
        return True
    if path.exists():
        require(read(path) == _completion(plan, job), f"stale stage {job['name']}")
        return True
    return False


def check_dependency(plan, job):
    from .workflow import jobs
    from .panels import closed
    if job["stage"] in ("train", "base", "replay"):
        closed(plan)
    fresh = next((j for j in jobs(plan, job["stage"],job["case"]) if j["name"] == job["name"]), None)
    require(fresh and all(job[k] == v for k,v in fresh.items()), f"stale reservation {job['name']}")


class Queue:
    def __init__(self, plan, controller, gpus, limit):
        self.plan, self.controller = plan, controller
        self.gpus, self.limit = gpus, limit
        self.root = control(plan["batch"])
        self.path = self.root/"dispatch.json"
        self.state = read(self.path) if self.path.exists() else dict(lifted=False,active={},exits=[])
        self.live = {}
        self.streaming = "storage" in plan
        if self.streaming:
            self.state["lifted"] = True
            self.state["policy"] = workspace.POLICY
        # No prior worker can still hold the inherited controller descriptor.
        for physical, job in list(self.state["active"].items()):
            pid = job.get("process")
            require(not pid or process(pid["pid"]) != pid, f"detached worker {pid}")
            if self.streaming:
                require(physical in plan["storage"]["devices"],"foreign prior attempt")
                heartbeat_path = self.root/"workers"/job["attempt"]/"heartbeat.json"
                if heartbeat_path.exists():
                    worker_id = read(heartbeat_path)["process"]
                    require(worker_id!=process(worker_id["pid"]), "orphaned worker")
                devices.event(plan,dict(recovered=job["attempt"],pid=pid,uuid=physical,time=time.time()))
            self.release(physical, None)

    def release(self, physical, code):
        job = self.state["active"].pop(physical)
        marker = self.root/"workers"/job["attempt"]/"started.json"
        ran = marker.is_file() and read(marker)["uuid"] == physical
        if ran:
            self.state["lifted"] = True
        self.state["exits"].append(dict(**job,exit=code,ran=ran,ended=time.time(),
                                         quarantined=code not in (0,devices.RETRY),retreated=code==devices.RETRY))
        record(self.path,self.state)

    def launch(self, physical, job, cap, candidate=None):
        active = self.state["active"]
        require(len(active) < cap and physical not in active, "duplicate GPU reservation")
        job = dict(**job,uuid=physical,attempt=uuid.uuid4().hex,submitted=time.time())
        active[physical] = job
        record(self.path,self.state)
        lock = None
        try:
            require(str(rt.gpu_lock_dir()) == self.plan["lock_dir"], "GPU lock path changed")
            lock = lease(rt.gpu_lock_dir()/(physical+".lock"))
            if lock is None:
                if self.streaming:
                    devices.event(self.plan,dict(uuid=physical,time=time.time(),reason="shared lock busy"))
                return False
            check_dependency(self.plan, job)
            if self.streaming:
                from . import storage
                workspace.check(self.plan)
                require(os.path.samestat(os.fstat(lock.fileno()),(rt.gpu_lock_dir()/(physical+".lock")).stat()),
                        "replaced GPU lock")
                probe = devices.scan(self.plan,job["stage"],physical=physical,expected=candidate)[physical]
                job["admission"] = probe
            else:
                probe = available(self.plan,self.gpus)[physical]
            if not probe["idle"]:
                return False
            if _done(self.plan,job):
                return False
            batch = self.plan["batch"]
            env = rt.runtime_env(task_id="reconstruct_"+batch)
            if self.streaming:
                env["MSTT_WINDOW_TICKETS"] = json.dumps(storage.tickets(self.plan,job))
                env["MSTT_READER_RECORD"] = str(self.root/"workers"/job["attempt"]/"readers.json")
                workspace.set_temp(rt.private_batch()/"runtime"/job["attempt"],env)
            threads = str(self.plan["config"]["resources"]["cpu_per_worker"])
            env.update(CUDA_VISIBLE_DEVICES=physical, TRAFFICFLOW_BATCH_ID=batch, MSTT_GPU_INDEX=probe["index"],
                       TRAFFICFLOW_PHYSICAL_GPU_INDEX=probe["index"],
                       OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                       MSTT_LEASE=str(lock.fileno()), MSTT_CONTROLLER=str(self.controller.fileno()))
            logs = log_root(batch)
            logs.mkdir(parents=True,exist_ok=True)
            log = logs/(job["name"]+"_"+job["attempt"]+".log")
            job["log"] = log.name
            record(self.path,self.state)
            with log.open("xb") as stream:
                proc = subprocess.Popen([sys.executable,"-u","-m","MSTT.reconstruct","_worker",
                                         "--batch",batch,"--attempt",job["attempt"]],
                                        cwd=dr.code_root(),env=env,pass_fds=(lock.fileno(),self.controller.fileno()),
                                        stdout=stream,stderr=subprocess.STDOUT)
            self.live[physical] = proc
            job["process"] = process(proc.pid)
            record(self.path,self.state)
            return True
        finally:
            # The child inherits the open file description. Never LOCK_UN a shared description.
            if lock is not None:
                lock.close()
            if physical not in self.live:
                active.pop(physical,None)
                record(self.path,self.state)

    def run(self, jobs, on_exit=None):
        if self.streaming:
            return self.stream(jobs,on_exit)
        pending = [job for job in jobs if not _done(self.plan,job)]
        if pending:
            require(self.gpus and self.limit > 0, "explicit --gpus required for unfinished GPU work")
        failures = []
        try:
            while pending or self.live:
                for physical, proc in list(self.live.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    del self.live[physical]
                    job = self.state["active"][physical]
                    self.release(physical,code)
                    if code or not _done(self.plan,job):
                        failures.append((job["name"],code,job["log"]))
                    elif on_exit:
                        on_exit(job)
                if failures:
                    pending.clear()
                if pending:
                    cap = _capacity(self.plan["config"]["resources"],self.limit)
                    if not self.state["lifted"]:
                        cap = min(cap,4)
                    if len(self.live) < cap:
                        for physical, info in available(self.plan,self.gpus).items():
                            if not pending or len(self.live) >= cap:
                                break
                            if physical not in self.live and info["idle"] and self.launch(physical,pending[0],cap):
                                pending.pop(0)
                if pending or self.live:
                    time.sleep(5)
        finally:
            for physical, proc in list(self.live.items()):
                self.release(physical,proc.wait())
                del self.live[physical]
        require(not failures, f"quarantined GPU work {failures}")

    def stream(self, jobs, on_exit):
        from . import storage, transfer
        plan = self.plan
        pending, failures, copies = [], [], {}
        def enqueue(task):
            copies[task["name"]] = pool.submit(transfer.handoff,plan,task)
        def exited(physical,code):
            task = self.state["active"][physical]
            del self.live[physical]
            self.release(physical,code)
            stage = task["stage"]
            if stage=="train" and transfer.pending(plan,task):
                enqueue(task)
            elif code==devices.RETRY:
                pending.insert(0,{k:task[k] for k in ("name","case","stage","role","signature")})
            elif code or not (self.root/"done"/(task["name"]+".json")).is_file():
                failures.append((task["name"],code,task["log"]))
            elif on_exit:
                on_exit(task)
        with ThreadPoolExecutor(max_workers=len(plan["storage"]["devices"])) as pool:
            for task in jobs:
                if _done(plan,task):
                    continue
                if task["stage"]=="train" and transfer.pending(plan,task):
                    enqueue(task)
                else:
                    pending.append(task)
            require(not pending or self.gpus,"explicit authorized GPUs required")
            last_space = 0
            try:
                while pending or self.live or copies:
                    for physical,proc in list(self.live.items()):
                        code = proc.poll()
                        if code is not None:
                            exited(physical,code)
                            last_space = 0
                    for name,future in list(copies.items()):
                        if future.done():
                            del copies[name]
                            if future.exception():
                                failures.append((name,repr(future.exception())))
                                record(self.root/"failures"/(name+"_"+str(time.time_ns())+".json"),
                                       dict(time=time.time(),error="".join(traceback.format_exception(future.exception()))))
                    if failures:
                        pending.clear()
                    active = self.state["active"]
                    if time.monotonic()-last_space>=30:
                        space = storage.rolling(plan,list(active.values()),evict=True)
                        last_space = time.monotonic()
                    if pending:
                        cap = _capacity(plan["config"]["resources"],self.limit)
                        if len(self.live)<cap and len(copies)<2*len(self.gpus):
                            for physical,info in devices.scan(plan,pending[0]["stage"]).items():
                                if not pending or len(self.live)>=cap:
                                    break
                                if physical in self.live or not info["idle"]:
                                    continue
                                # Prefer existing mappings when the next dataset would not fit.
                                for i,task in enumerate(pending):
                                    space = storage.rolling(plan,[*active.values(),task])
                                    if space["safe"]:
                                        if self.launch(physical,task,cap,info):
                                            pending.pop(i)
                                        break
                                else:
                                    if not active and not copies:
                                        require(space["safe"],f"no single working set fits {space}")
                                    break
                    if pending or self.live or copies:
                        time.sleep(2)
            finally:
                for physical,proc in list(self.live.items()):
                    exited(physical,proc.wait())
                for future in copies.values():
                    future.result()
                storage.rolling(plan,[],evict=True)
        require(not failures,f"quarantined work {failures}")
        require(all((self.root/"done"/(t["name"]+".json")).exists() for t in jobs),"lost work")


def worker(batch, attempt):
    import torch
    from . import panels, roles
    plan = load_plan(batch)
    root = control(batch)
    physical = os.environ["CUDA_VISIBLE_DEVICES"]
    for var, path in (("MSTT_LEASE",rt.gpu_lock_dir()/(physical+".lock")),
                      ("MSTT_CONTROLLER",root/"controller.lock")):
        fd = int(os.environ[var])
        require(os.path.samestat(os.fstat(fd),path.stat()), "wrong inherited lease")
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    job = read(root/"dispatch.json")["active"][physical]
    require(job["attempt"] == attempt and job["uuid"] == physical, "not reserved")
    check_dependency(plan,job)
    case = plan["cases"][job["case"]]
    role, stage = job["role"], job["stage"]
    details = dict(attempt=attempt,uuid=physical,name=job["name"],start=time.time())
    state = root/"workers"/attempt
    streaming = "storage" in plan
    if streaming:
        from . import storage, transfer
        workspace.check(plan)
        require(json.loads(os.environ["MSTT_WINDOW_TICKETS"])==storage.tickets(plan,job),"wrong cache reservation")
        decision = devices.scan(plan,stage,physical=physical,expected=job["admission"])[physical]
        if not decision["idle"]:
            record(state/"retreat.json",decision)
            return devices.RETRY
    def progress():
        if stage=="train":
            path = roles.work(case["jobs"][role])/"training_history.json"
            return len(read(path)) if path.exists() else 0
        if stage == "finish":
            location = transfer.staging(plan,case["jobs"][role]) if streaming else roles.work(case["jobs"][role])
            return len(list((location/"_capture").glob("*/*/*/seed_*/*.npz")))
        split = "test" if stage=="predictions" else "validation"
        return len(list((panels.area(plan,case,split)/stage).glob("*.json")))
    monitoring = devices.watch(plan,job,state) if streaming else contextlib.nullcontext()
    mutex = (lease(root/"run-locks"/case["jobs"][role]["run_id"]) if streaming and role
             else contextlib.nullcontext())
    require(mutex is not None,"role lease busy")
    with mutex, heartbeat(state/"heartbeat.json",details,progress), monitoring as peaks:
        try:
            require(torch.cuda.device_count()==1, "physical GPU visibility")
            torch.cuda.set_device(0)
            if streaming:
                devices.verify_cuda(physical)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            device = torch.device("cuda:0")
            def first_forward():
                torch.cuda.synchronize()
                record(state/"started.json",dict(**details,process=process(os.getpid()),forward=time.time()))
            _started.set(first_forward)
            if stage=="train":
                roles.train(plan,case,panels.metadata(plan,case),role)
            elif stage=="finish":
                roles.finish(plan,case,panels.metadata(plan,case),role)
            else:
                require(stage in ("base","replay","predictions"), stage)
                panels.generate(plan,case,stage,device)
            torch.cuda.synchronize()
            if streaming and stage=="train":
                require(transfer.pending(plan,job),"missing transfer ticket")
            else:
                immutable(root/"done"/(job["name"]+".json"),_completion(plan, job))
            peak = torch.cuda.max_memory_reserved()
            record(state/"result.json",dict(**details,ended=time.time(),peak_bytes=torch.cuda.max_memory_allocated(),
                   reserved_bytes=peak))
            if streaming and peaks["driver_self"]:
                record(root/"peaks"/stage/(attempt+".json"),dict(**peaks,reserved=math.ceil(peak/(1<<20))))
        except BaseException:
            record(state/"failure.json",dict(**details,ended=time.time(),error=traceback.format_exc()))
            raise
