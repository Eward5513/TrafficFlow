"""One durable GPU queue. Reservations and live workers always share the same cap."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import uuid

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from . import devices as gpu
from .protocol import (BATCH, CAP, closed, final, freeze, jobs, load_plan, local, plan_path,
                       product, progress, scratch, work)

ENTRY = "MSTT.cross_backbone"
BUSY = 75


def process(pid):
    stats = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, ticks=int(stats[19]), boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def alive(info):
    try:
        return info and process(info["pid"]) == info
    except (FileNotFoundError, ProcessLookupError):
        return False


def state_path():
    return local() / "dispatch.json"


def folder(task):
    return scratch() / "attempts" / task["token"]


def log_wait(**fields):
    with (scratch() / "logs/waits.jsonl").open("a", encoding="utf8") as stream:
        print(json.dumps(dict(time=idx.timestamp(), **fields)), file=stream)


def binding_paths(task):
    return [Path(task["binding"]["path"]), local() / (task["id"] + ".lock"),
            local() / f"slot_{task['slot']}.lock"]


def ready(stage, job):
    require(not final(job).exists(), "already published")
    if stage == "train":
        closed()
        require(not (work(job) / "weights_ready.json").exists(), "train already complete")
    else:
        require(stage == "test" and (work(job) / "weights_ready.json").exists() and
                (scratch() / "opened.json").exists() and (product("test") / "targets" /
                (job["frequency"] + ".json")).exists(), "test dependency")
        require(not (work(job) / "test_sampling_metrics.json").exists(), "test already complete")


def output(stage, job):
    return work(job) / ("weights_ready.json" if stage == "train" else "test_sampling_metrics.json")


def worker(token):
    folder_path = scratch() / "attempts" / ar.component(token)
    task = read(folder_path / "task.json")
    uid = task["uuid"]
    pid = os.getpid()
    record(folder_path / "process.json", process(pid))
    fds = [int(v) for v in os.environ["CROSS4_FDS"].split(",")]
    require(task["token"] == token and len(fds) == 3, task)
    for fd, path in zip(fds, binding_paths(task), strict=True):
        gpu.verify_fd(fd, path)
        os.set_inheritable(fd, False)
    plan = load_plan()
    require(task["code"] == idx.head() and task["job"] in jobs(plan)
            and gpu.binding(uid) == task["binding"] == plan["locks"][uid], task)
    state = read(state_path())
    gpu.check_limit(state["active"])
    require(state["active"][task["id"]]["token"] == token, "reservation lost")
    ready(task["stage"], task["job"])
    row = gpu.probe(uid)[uid]
    require(row["valid"] and row["index"] == plan["cards"][uid], row)
    if not gpu.empty(row):
        record(folder_path / "busy.json", row)
        return BUSY
    gpu.check_device(uid)
    import torch
    from . import training
    require(torch.cuda.device_count() == 1, "GPU visibility")
    started = []
    stop = threading.Event()
    def heartbeat():
        while not stop.wait(25):
            record(folder_path / "heartbeat.json", dict(time=idx.timestamp(), pid=pid, uuid=uid))
    def notify():
        if not started:
            torch.cuda.synchronize()
            observed = gpu.probe(uid)[uid]
            require(observed["valid"] and pid in observed["pids"] and torch.cuda.memory_allocated() > 0,
                    (uid, pid, observed))
            started.append(True)
            record(folder_path / "started.json", dict(uuid=uid, pid=pid, time=idx.timestamp(), observed=observed,
                   gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda))
    start = time.monotonic()
    pulse = threading.Thread(target=heartbeat, daemon=True)
    pulse.start()
    try:
        if task["stage"] == "train":
            training.train(plan, task["job"], folder_path, notify)
        else:
            training.test(plan, task["job"], notify)
        require(started, "no GPU computation")
        record(folder_path / "result.json", dict(success=True, seconds=time.monotonic()-start,
               uuid=uid, time=idx.timestamp(), peak_mib=torch.cuda.max_memory_allocated()/(1<<20),
               output=sha(output(task["stage"], task["job"]))))
    finally:
        stop.set()
        pulse.join()
    return 0


class Queue:
    def __init__(self, plan):
        self.plan = plan
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.publications = {}
        self.live = {}
        self.state = read(state_path()) if state_path().exists() else dict(batch=BATCH, cap=CAP,
            plan=sha(plan_path()), active={}, exits=[], events=[], waits=0, first_gpu_exit=None)
        require(self.state["batch"] == BATCH and self.state["cap"] == CAP and
                self.state["plan"] == sha(plan_path()) and gpu.allowed() == plan["cards"], "stale dispatch")
        self.active = self.state["active"]
        self.done = {t["id"] for t in self.state["exits"] if t["status"] == "complete"}
        self.event("controller", pid=process(os.getpid()), code=idx.head())

    def event(self, name, **details):
        gpu.check_limit(self.active)
        require(len({a["slot"] for a in self.active.values()}) == len(self.active), "duplicate slot")
        entry = dict(time=idx.timestamp(), event=name, active={k:v["uuid"] for k,v in self.active.items()}, **details)
        self.state["events"].append(entry)
        record(state_path(), self.state)
        print(json.dumps(entry), flush=True)

    def launch(self, stage, job, uid):
        from .controller import revision
        task_id = stage+"_"+job["name"]
        require(task_id not in self.done and task_id not in self.active and len(self.active) < CAP, task_id)
        slot = min(set(range(CAP)) - {a["slot"] for a in self.active.values()})
        task = dict(id=task_id, job=job, stage=stage, uuid=uid, binding=self.plan["locks"][uid],
                    code=idx.head(), slot=slot, token=uuid.uuid4().hex, submitted=idx.timestamp())
        revision(self.plan)
        with ExitStack() as holds:
            handles = []
            for path in binding_paths(task):
                handle = gpu.acquire(path)
                if handle is None:
                    self.state["waits"] += 1
                    log_wait(reason="flock", task=task_id, path=str(path), uuid=uid)
                    return False
                holds.enter_context(handle)
                handles.append(handle.fileno())
                gpu.verify_fd(handle.fileno(), path)
            require(gpu.binding(uid) == task["binding"] and gpu.allowed() == self.plan["cards"] and
                    len(self.active) < CAP and uid not in {a["uuid"] for a in self.active.values()}, task)
            row = gpu.probe(uid)[uid]
            require(row["valid"] and row["index"] == self.plan["cards"][uid], row)
            if not gpu.empty(row):
                self.state["waits"] += 1
                log_wait(reason="busy under lock", task=task_id, row=row)
                return False
            ready(stage, job)
            task["probe"] = row
            root = folder(task)
            freeze(root / "task.json", task)
            self.active[task_id] = task
            self.event("reserved", id=task_id, token=task["token"], binding=task["binding"])
            env = rt.runtime_env(task_id=job["run_id"])
            env.update(CUDA_VISIBLE_DEVICES=uid, CROSS4_FDS=",".join(map(str,handles)))
            with (root / "worker.log").open("xb") as log:
                proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", ENTRY, "_worker", task["token"]],
                      env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(handles), start_new_session=True)
            self.live[task_id] = proc
            task["process"] = process(proc.pid)
            self.event("launched", id=task_id, process=task["process"])
        return True

    def reap(self):
        for name, task in list(self.active.items()):
            root = folder(task)
            process_file = root / "process.json"
            child = self.live.get(name)
            if child is not None and child.poll() is None:
                continue
            owner = task.get("process")
            if process_file.exists():
                require(owner is None or owner == read(process_file), "worker process identity")
                owner = task["process"] = read(process_file)
            if alive(owner):
                continue
            # A forked worker can survive a crash between Popen and recording its PID.
            lock = gpu.acquire(binding_paths(task)[2])
            if lock is None:
                continue
            lock.close()
            row = gpu.probe(task["uuid"])[task["uuid"]]
            require(row["valid"], row)
            if owner and owner["pid"] in row["pids"]:
                continue
            code = child.returncode if child is not None else None
            actual = (root / "started.json").exists()
            if (root / "result.json").exists() and code in (None, 0):
                require(actual and read(root/"result.json")["output"] == sha(output(task["stage"], task["job"])), name)
                status = "complete"
                self.done.add(name)
            elif (root / "busy.json").exists() and not actual and code in (None, BUSY):
                status = "busy"
                self.state["waits"] += 1
            else:
                status = "failed"
            self.active.pop(name)
            self.live.pop(name, None)
            if actual and not self.state["first_gpu_exit"]:
                self.state["first_gpu_exit"] = dict(time=idx.timestamp(), id=name, token=task["token"], cap=CAP)
            self.state["exits"].append(dict(**task, ended=idx.timestamp(), status=status, exit=code, actual=actual))
            self.event(status, id=name, token=task["token"], exit=code, actual=actual)
            if status == "failed":
                delivery.training_failure(task["job"]["result_rel"], f"详见 attempts/{task['token']}/worker.log")
                raise RuntimeError(f"quarantined {name}, inspect {root}")
            if status == "complete":
                if task["stage"] == "test":
                    self.publish(task["job"])
                else:
                    item = delivery.training_event(task["job"]["result_rel"])
                    item.pop("failure", None)
                    item.update(conditions="AllSpC2All 训练/模型/拟合/日程 42 · 验证 42–46",
                                scope="主副及续跑权重、主轮验证回放已保存，等待整批封存", time=idx.timestamp())
                    idx.update(item)

    def publish(self, job):
        from .audit import publish, publication
        if job["name"] not in self.publications and not publication(job).exists():
            self.publications[job["name"]] = self.pool.submit(publish, self.plan, job)

    def run(self, stage):
        from .controller import revision
        from .audit import publication
        planned = jobs(self.plan)
        # Include all three native configurations at first dispatch. No pilot training.
        order = ["staeformer_30min_T", "graph_wavenet_30min_H", "stid_30min_L", "staeformer_30min_R"]
        planned.sort(key=lambda j:order.index(j["name"]) if j["name"] in order else len(order))
        require(len(planned) == 48, "queue size")
        for job in planned:
            if stage+"_"+job["name"] in self.done:
                require(output(stage, job).is_file(), job)
                if stage == "test":
                    self.publish(job)
        progress(stage, "单队列 48 项 · 硬上限四卡 · 无其他批次复用")
        last = 0
        while True:
            self.reap()
            for name, future in self.publications.items():
                if future.done():
                    future.result()
            waiting = [j for j in planned if stage+"_"+j["name"] not in self.done | self.active.keys()]
            if waiting and len(self.active) < CAP:
                revision(self.plan)
                probes = gpu.probe()
                for uid in sorted(self.plan["cards"], key=lambda u:int(self.plan["cards"][u])):
                    if not waiting or len(self.active) == CAP:
                        break
                    if uid in {a["uuid"] for a in self.active.values()}:
                        continue
                    require(probes[uid]["valid"], probes[uid])
                    if gpu.empty(probes[uid]) and self.launch(stage, waiting[0], uid):
                        waiting.pop(0)
                if waiting and len(self.active) < CAP:
                    log_wait(reason="no further idle GPU", stage=stage, rows=probes, pending=len(waiting))
            if time.monotonic()-last > 30:
                record(local() / "controller.json", dict(pid=process(os.getpid()), time=idx.timestamp(),
                       stage=stage, pending=len(waiting), active=list(self.active), completed=len(self.done)))
                last = time.monotonic()
            if not waiting and not self.active:
                break
            time.sleep(3+random.random()*2)
        for future in self.publications.values():
            future.result()
        require(all(stage+"_"+j["name"] in self.done for j in planned), "missing worker")
        if stage == "test":
            require(all(publication(j).is_file() for j in planned), "missing CPU receipt")
        self.event("end_"+stage)
