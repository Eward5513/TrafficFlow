"""GPU4 only. Resume a single immutable H1 T/H/L batch, from data receipts to the joint report."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require
from MSTT import forecast_layer as layer, run_timee_forecast as native
from MSTT.reconstruction.protocol import _started, immutable
from MSTT.reconstruction.scheduler import _smi, heartbeat, lease, process

GPU = {"train", "finish"}


def marker(base, stage, key):
    return base/stage/(key+".json")


def four_card_limit(base, plan_id):
    path = base/"gpu_limit.json"
    if not path.exists():
        return None
    limit = read(path)
    require(limit["plan"] == plan_id and limit["max_gpus"] == 4, path)
    return limit


def limit_four(plan):
    """Persist a lower dispatch ceiling without changing any existing reservation or training ID."""
    base = layer.control(plan["batch"])
    pin = identifier(plan)
    with ar.locked(base/"gpu_limit.lock"):
        limit = four_card_limit(base, pin)
        if limit is None:
            active = read(base/"dispatch.json")["active"]
            limit = dict(plan=pin, max_gpus=4, at=idx.timestamp(), code=idx.head(),
                         retained={v["attempt"]: v["uuid"] for v in active.values() if v["uuid"]})
            immutable(base/"gpu_limit.json", limit)
    print("batch GPU ceiling", limit, flush=True)


def check_lease(var, path):
    fd = int(os.environ[var])
    require(not path.is_symlink() and os.path.samestat(os.fstat(fd), path.stat()), path)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def gpu_start(state, item):
    import torch

    physical = item["uuid"]
    path = rt.gpu_lock_dir()/(physical+".lock")
    check_lease("MSTT_LEASE", path)
    require(item["lock"] == str(path) and os.environ["CUDA_VISIBLE_DEVICES"] == physical
            and torch.cuda.device_count() == 1, physical)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.empty(1, device="cuda:0")
    require([physical, str(os.getpid())] in _smi("compute-apps=gpu_uuid,pid"), physical)
    print("physical GPU", item["index"], physical, path, os.getpid(), flush=True)

    def first_forward():
        torch.cuda.synchronize()
        immutable(state/"started.json", dict(uuid=physical, process=process(os.getpid()), at=idx.timestamp(),
                                             attempt=item["attempt"], lock=str(path)))
    _started.set(first_forward)


def execute(plan, state, item):
    from MSTT import forecast_fusion as fusion
    batch = plan["batch"]
    base, work = layer.control(batch), layer.work(batch)
    key, stage = item["key"], item["stage"]
    job = plan["jobs"].get(key)
    dataset = job["dataset_id"] if job else key
    pin = identifier(plan)
    if stage == "data":
        immutable(marker(base, "accepted", key), dict(plan=pin, **layer.accept_data(plan, key)))
        return
    layer.gate(plan, dataset)
    if stage in GPU or stage in ("finish_cpu", "publish"):
        require(job["train"] and key in plan["queue"] and not marker(base, "published", key).exists(), key)
        if stage == "publish":
            result = native.publish(plan, job, logs=work/"logs")
            layer.event(plan, "native", key, receipt=result, scope="100 轮及原生终评完成，已独立发布并校验")
            immutable(marker(base, "published", key), result)
            return
        cfg = layer.config_for(plan, job)
        if stage in GPU:
            gpu_start(state, item)
        native.native(plan, job, stage, cfg=cfg)
        layer.event(plan, "native", key, scope="100 轮及原生终评完成，等待独立发布")
    elif stage == "model":
        receipt = read(marker(base, "published", key)) if job["train"] else plan["reused"][key]
        review = fusion.verify_model(plan, job, receipt)
        digest = immutable(work/"models"/key/"review.json", review)
        origin = "新训，发布及原位验收" if job["train"] else "只读复用 "+layer.SOURCE
        layer.event(plan, "source", key, receipt=receipt, scope=origin+"，训练身份与主副权重已核对")
        immutable(marker(base, "models", key), dict(plan=pin, sha256=digest))
    elif stage == "validation":
        fusion.validation(plan, key)
    elif stage == "test":
        immutable(marker(base, "scored", key), dict(plan=pin, **fusion.test(plan, key)))
    elif stage == "single":
        immutable(marker(base, "audited", key), fusion.single(plan, key))
    else:
        raise ValueError(stage)


def worker(plan, attempt):
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    base = layer.control(plan["batch"])
    check_lease("MSTT_CONTROLLER", base/"controller.lock")
    state = base/"attempts"/attempt
    item = read(state/"launch.json")
    key, stage = item["key"], item["stage"]
    job = plan["jobs"].get(key)
    require(item["attempt"] == attempt and item["plan"] == identifier(plan) and item["code"] == idx.head(), attempt)
    active = read(base/"dispatch.json")["active"]
    require(active[key]["attempt"] == attempt, "reservation changed")
    if stage in GPU:
        limit = four_card_limit(base, item["plan"])
        if limit and attempt not in limit["retained"]:
            require(sum(bool(v["uuid"]) for v in active.values()) <= limit["max_gpus"], "GPU ceiling")

    def progress():
        if stage == "train":
            path = native.temp(job)/"committed_epoch.json"
            return read(path)["epoch"]+1 if path.exists() else 0
    with heartbeat(state/"heartbeat.json", dict(attempt=attempt, stage=stage, key=key), progress):
        try:
            execute(plan, state, item)
            record(state/"result.json", dict(time=idx.timestamp(), key=key, stage=stage))
        except BaseException as exc:
            record(state/"failure.json", dict(at=idx.timestamp(), error=repr(exc), traceback=traceback.format_exc()))
            if stage in GPU or stage in ("finish_cpu", "publish"):
                delivery.training_failure(job["result_rel"], exc)
            layer.event(plan, "failure_"+attempt, key, scope=f"{stage} 失败，保留现场 {item['log']}", error=exc)
            raise


class Queue:
    def __init__(self, plan, controller):
        self.plan, self.controller = plan, controller
        self.base, self.work = layer.control(plan["batch"]), layer.work(plan["batch"])
        self.path = self.base/"dispatch.json"
        self.state = read(self.path) if self.path.exists() else dict(lifted=False, active={}, exits=[])
        self.live, self.failed, self.phases = {}, {}, {}
        # A previous worker would still own the controller lease until its process exits.
        for key, item in list(self.state["active"].items()):
            pid = item.get("process")
            require(not pid or process(pid["pid"]) != pid, f"live unowned worker {pid}")
            self.release(key, None)
        record(self.path, self.state)

    def release(self, key, code):
        # Serialize both ends of the reservation interval with the live limit snapshot.
        with ar.locked(self.base/"gpu_limit.lock"):
            self._release(key, code)

    def _release(self, key, code):
        item = self.state["active"].pop(key)
        attempt = self.base/"attempts"/item["attempt"]
        started = attempt/"started.json"
        ran = bool(item["uuid"] and started.is_file() and read(started)["uuid"] == item["uuid"])
        event = dict(**item, exit=code, ended=idx.timestamp(), ran=ran)
        if ran and not self.state["lifted"]:
            self.state["lifted"] = True
            self.state["first_exit"] = item["attempt"]
            print("initial four-GPU cap lifted", key, item["uuid"], event["ended"], flush=True)
        self.state["exits"].append(event)
        record(self.path, self.state)
        record(attempt/"exit.json", event)
        print("released", key, item["stage"], code, item["uuid"], ran, flush=True)

    def reap(self):
        for key, proc in list(self.live.items()):
            code = proc.poll()
            if code is None:
                continue
            item = self.state["active"][key]
            del self.live[key]
            self.release(key, code)
            if code or not (self.base/"attempts"/item["attempt"]/"result.json").exists():
                self.failed[key] = item
                if not (self.base/"attempts"/item["attempt"]/"failure.json").exists():
                    layer.event(self.plan, "failure_"+item["attempt"], key, scope=item["stage"], error=f"exit {code}")
            elif item["stage"] in GPU or item["stage"] == "finish_cpu":
                self.phases[key] = "publish"

    def retries(self):
        for key, item in list(self.failed.items()):
            attempt = item["attempt"]
            path = self.base/"attempts"/attempt/"retry.json"
            if not path.exists():
                continue
            request = read(path)
            require(request["attempt"] == attempt and request["plan"] == identifier(self.plan), path)
            self.phases.pop(key, None)
            self.failed.pop(key)
            print("retry after diagnosis", key, attempt, request["code"], flush=True)

    def ready(self):
        active = self.state["active"]
        blocked = self.failed.keys() | active.keys()
        def has(stage, key):
            return marker(self.base, stage, key).exists()
        cpu, gpu = [], []
        quarantine = {self.plan["jobs"][k]["role"] for k, item in self.failed.items() if item["stage"] in GPU}
        for key, job in self.plan["jobs"].items():
            if key in blocked or not has("accepted", job["dataset_id"]):
                continue
            if has("models", key):
                if has("scored", job["dataset_id"]) and not has("audited", key):
                    cpu.append((key, "single"))
            elif not job["train"] or has("published", key):
                cpu.append((key, "model"))
            else:
                if key not in self.phases:
                    self.phases[key] = native.phase(self.plan, job)
                stage = self.phases[key]
                if stage not in GPU:
                    cpu.insert(0, (key, stage))
                elif job["role"] not in quarantine:
                    gpu.append((key, stage))
        for dataset in layer.DATASETS:
            if dataset in blocked:
                continue
            if not has("accepted", dataset):
                cpu.append((dataset, "data"))
            elif all(has("models", k) for k in self.plan["cases"][dataset]["roles"].values()):
                if not has("opening", dataset):
                    cpu.append((dataset, "validation"))
                elif not has("scored", dataset):
                    cpu.append((dataset, "test"))
        return cpu, sorted(gpu, key=lambda x: self.plan["queue"].index(x[0]))

    def capacity(self):
        cap = len(os.sched_getaffinity(0))//4
        if not self.state["lifted"] or four_card_limit(self.base, identifier(self.plan)):
            cap = min(cap, 4)
        return cap

    def launch(self, key, stage, physical="", index="", lock=None):
        batch = self.plan["batch"]
        active = self.state["active"]
        require(key not in active and (stage in GPU) == bool(physical), key)
        if physical:
            busy = [v["uuid"] for v in active.values() if v["uuid"]]
            require(len(set(busy)) == len(busy) and physical not in busy
                    and len(busy) < self.capacity(), busy)
        attempt = uuid.uuid4().hex
        state = self.base/"attempts"/attempt
        log = self.work/"logs"/f"{key}_{stage}_{attempt}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = rt.runtime_env(task_id="layer1_"+batch)
        env.update(CUDA_VISIBLE_DEVICES=physical, MSTT_GPU_INDEX=index, MSTT_NUM_THREADS="4",
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                   MSTT_CONTROLLER=str(self.controller.fileno()))
        fds = [self.controller.fileno()]
        if lock is not None:
            env["MSTT_LEASE"] = str(lock.fileno())
            fds.append(lock.fileno())
        cmd = [sys.executable, "-u", "-m", "MSTT.run_h1_layer", "--batch", batch, "--worker", attempt]
        item = dict(attempt=attempt, key=key, stage=stage, started=idx.timestamp(), uuid=physical,
                    index=index, plan=identifier(self.plan), code=idx.head(), log=log.name, command=cmd,
                    lock=str(rt.gpu_lock_dir()/(physical+".lock")) if physical else None)
        record(state/"launch.json", item)
        active[key] = item
        record(self.path, self.state)
        with log.open("xb") as stream:
            proc = subprocess.Popen(cmd, cwd=dr.code_root(), env=env, pass_fds=tuple(fds),
                                    stdout=stream, stderr=subprocess.STDOUT)
        self.live[key] = proc
        item["process"] = process(proc.pid)
        record(self.path, self.state)
        print("started", stage, key, physical, proc.pid, log.name, flush=True)

    def dispatch(self, pending):
        if not pending:
            return
        busy = {v["uuid"] for v in self.state["active"].values() if v["uuid"]}
        cap = self.capacity()
        if len(busy) >= cap:
            return
        for card, info in native.devices().items():
            if not pending or len(busy) >= cap:
                return
            if not info["idle"] or card in busy:
                continue
            mem = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
            if int(mem.split()[1]) < (48+20*(len(busy)+1))*1024**2:
                return
            key, stage = pending[0]
            job = self.plan["jobs"][key]
            path = rt.gpu_lock_dir()/(card+".lock")
            require(str(path.parent) == self.plan["lock_dir"] and path.resolve() == path, path)
            lock = lease(path)
            if lock is None:
                continue
            with lock:
                require(os.path.samestat(os.fstat(lock.fileno()), path.stat()), path)
                require(job["train"] and key not in self.state["active"]
                        and not marker(self.base, "published", key).exists()
                        and native.phase(self.plan, job) == stage, key)
                layer.gate(self.plan, job["dataset_id"])
                current = native.devices()[card]
                if not current["idle"] or current["index"] != info["index"]:
                    continue
                with ar.locked(self.base/"gpu_limit.lock"):
                    if len(busy) >= self.capacity():
                        return
                    self.launch(key, stage, card, info["index"], lock)
                busy.add(card)
                pending.pop(0)

    def run(self):
        while True:
            self.reap()
            self.retries()
            cpu, gpu = self.ready()
            self.dispatch(gpu)
            io = sum(v["stage"] == "data" for v in self.state["active"].values())
            for key, stage in cpu:
                if stage == "data" and io >= 2:
                    continue
                if stage != "publish" and sum(not v["uuid"] for v in self.state["active"].values()) >= 4:
                    continue
                self.launch(key, stage)
                io += int(stage == "data")
            done = {stage: len(list((self.base/stage).glob("*.json"))) for stage in
                    ("accepted", "published", "models", "opening", "scored", "audited")}
            record(self.base/"progress.json", dict(at=idx.timestamp(), active=list(self.live), pending_gpu=gpu,
                   failed=self.failed, lifted=self.state["lifted"], gpu_capacity=self.capacity(), done=done))
            if not (self.live or cpu or gpu):
                require(not self.failed and done == dict(accepted=8, published=20, models=24, opening=8,
                        scored=8, audited=24), (self.failed, done))
                return
            time.sleep(5)


def run(batch):
    base = layer.control(batch)
    lock = lease(base/"controller.lock")
    require(lock is not None, "a controller or inherited worker is still alive")
    with lock:
        plan = layer.plan_for(batch, create=True)
        details = dict(host=plan["host"], code=idx.head(), command=sys.argv, started=idx.timestamp(),
                       process_id=process(os.getpid()), python=sys.executable)
        record(base/"controllers"/(uuid.uuid4().hex+".json"), details)
        with heartbeat(base/"controller.json", details):
            if (base/"complete.json").exists():
                ar.verify(read(base/"complete.json")["archive"])
                print("already delivered", batch, flush=True)
                return
            print("locked plan", batch, plan["queue"], "reuse", list(plan["reused"]), flush=True)
            Queue(plan, lock).run()
            from MSTT.forecast_layer_report import deliver
            record(base/"complete.json", deliver(plan))
            print("complete", batch, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--worker")
    group.add_argument("--retry", help="Release one diagnosed failed attempt on a live controller")
    group.add_argument("--limit-four", action="store_true", help="Cap all further GPU launches in this batch at four")
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    os.environ["TRAFFICFLOW_BATCH_ID"] = batch
    os.environ[dr.ENV_DATA_ROOT] = str(ar.cpu_root())
    layer.location(batch)
    rt.begin_task("layer1_"+batch)
    if args.limit_four:
        limit_four(layer.plan_for(batch))
    elif args.retry:
        plan = layer.plan_for(batch)
        base = layer.control(batch)
        attempt = rt.validate_task_id(args.retry)
        failed = read(base/"progress.json")["failed"]
        require(any(item["attempt"] == attempt for item in failed.values()), "unknown failure")
        require((base/"attempts"/attempt/"exit.json").exists(), "no exit record")
        immutable(base/"attempts"/attempt/"retry.json", dict(attempt=attempt, plan=identifier(plan),
                                                           code=idx.head(), at=idx.timestamp()))
    elif args.worker:
        worker(layer.plan_for(batch), rt.validate_task_id(args.worker))
    else:
        try:
            run(batch)
        except BaseException as exc:
            token = uuid.uuid4().hex
            record(layer.control(batch)/"failures"/(token+".json"),
                   dict(code=idx.head(), at=idx.timestamp(), traceback=traceback.format_exc()))
            delivery.audit_failure(layer.MODULE, exc, batch=batch, key=token)
            raise


if __name__ == "__main__":
    main()
