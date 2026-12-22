"""GPU4 controller. Children inherit the batch lock and (GPU stages only) the shared card lock."""
import argparse
import fcntl
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from uuid import uuid4

from data_root import ENV_TMP_ROOT, code_root, output_root
from task_runtime import gpu_lock_dir
from MSTT.afr_runtime import GIB, check_mount, guard_writes
from MSTT.run_time_decomposition import GpuLease, query_gpus, rss_bytes, start_ticks
from ..oracle_learnability.expert_function import design as evidence
from ..oracle_learnability.frozen.runtime import versions
from ..oracle_learnability.frozen.store import checked, ref, seal, unseal
from ..oracle_learnability.full_representation.scheduler import environment, resources
from ..oracle_learnability.protocol import digest, read, require, write
from .design import BATCH, KEYS, paths, plan, scratch
from .stages import GPU, STAGES, execute

POLL = 20
PRIVATE = 32*GIB


def idle(card):
    mode = card["compute_mode"].lower().replace(" ", "_")
    return (card["uuid"].startswith("GPU-") and mode in ("default", "exclusive_process")
            and not card["pids"] and card["memory_free"] is not None and card["memory_free"] >= 12000)


def inventory(active):
    snapshot = dict(visible={}, eligible=[], lock_conflicts=[], recheck_failed=[], ready=0)
    try:
        cards = query_gpus(check_compute_mode=True)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        snapshot["query_error"] = repr(exc)
        return snapshot
    for idx, card in cards.items():
        uuid = card["uuid"]
        snapshot["visible"][uuid] = dict(index=idx, free_mib=card["memory_free"],
                                         mode=card["compute_mode"], pids=sorted(card["pids"]))
        if uuid not in active and idle(card):
            snapshot["eligible"].append(uuid)
    return snapshot


def lease_idle(snapshot, candidates):
    while candidates:
        uuid = candidates.pop(0)
        idx = snapshot["visible"][uuid]["index"]
        lease = GpuLease(uuid)
        try:
            if not lease.acquire(dict(batch=BATCH, pid=os.getpid(), time=time.time())):
                snapshot["lock_conflicts"].append(uuid)
                continue
            fresh = query_gpus(check_compute_mode=True).get(idx)
            if fresh and fresh["uuid"] == uuid and idle(fresh):
                return lease
            snapshot["recheck_failed"].append(uuid)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            snapshot["recheck_failed"].append(f"{uuid}: {exc!r}")
        lease.release()


def worker(path):
    ops, audit, _ = paths()
    req = unseal(path, {})
    stage, key = req["stage"], req["key"]
    attempt = path.parent
    require(attempt == ops/"attempts"/key/stage/req["generation"]
            and os.path.samestat(os.fstat(req["lock"]), (ops/"controller.lock").stat()), "worker registration")
    pid = os.getpid()
    result = dict(key=key, stage=stage, signature=req["signature"], request=ref(path),
                  pid=pid, start_ticks=start_ticks(pid), started=time.time(), uuid=req["uuid"], cpus=req["cpus"])

    def tick(phase):
        write(attempt/"progress.json", dict(pid=pid, stage=stage, phase=phase, time=time.time(), rss=rss_bytes(pid)))

    try:
        require(os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"], "device isolation")
        if stage in GPU:
            lock = gpu_lock_dir()/(req["uuid"]+".lock")
            require(os.path.samestat(os.fstat(req["gpu_fd"]), lock.stat()), "GPU lock")
        require(set(os.sched_getaffinity(0)) == set(req["cpus"]), "worker affinity")
        temp = Path(os.environ["TMPDIR"])
        check_mount(temp)
        require(temp == ops/"temp"/req["generation"], temp)
        tempfile.tempdir = str(temp)
        # Only the child uses this private task_runtime root. The GPU lease was acquired
        # and verified in the unchanged machine-local control tree.
        os.environ[ENV_TMP_ROOT] = str(scratch())
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        if stage in GPU:
            import torch
            require(torch.cuda.device_count() == 1, "one UUID")
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda:0")
        tick("started")
        identity = unseal(ops/"batch.json", {})
        require(identity["plan"] == plan() and identity["versions"] == versions()
                and req["signature"] == signature(identity, key, stage, req["done"]), "request changed")
        folder = audit/stage/key/req["generation"]
        folder.mkdir(parents=True)
        if stage == "report":
            from .report import report
            product = report(identity, req["done"], req["errors"], folder, tick, req["commit_results"])
        else:
            require(receipts(identity, key) == req["done"], "upstream receipts changed")
            product = execute(stage, identity["plan"]["jobs"][key], req["done"], folder, tick)
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= PRIVATE, "RSS over budget")
        require(identity["plan"] == plan(), "implementation changed during stage")
        result.update(status="complete", product=product)
    except Exception as exc:
        traceback.print_exc()
        result.update(status="blocked", error=repr(exc))
    result.update(ended=time.time(), peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    check_mount(attempt)
    seal(attempt/"receipt.json", result)
    if result["status"] != "complete":
        return 2
    if stage != "report":
        seal(ops/"receipts"/key/(stage+".json"), dict(signature=req["signature"], receipt=ref(attempt/"receipt.json")))
    return 0


def signature(identity, key, stage, done):
    return digest([identity, key, stage, done])


def receipts(identity, key):
    folder = paths()[0]/"receipts"/key
    done = {}
    for stage in STAGES:
        index = folder/(stage+".json")
        if not index.exists():
            continue
        require(stage == STAGES[len(done)], f"missing upstream receipt before {index}")
        sig = signature(identity, key, stage, done)
        item = unseal(index, dict(signature=sig))
        receipt = unseal(checked(item["receipt"]), dict(status="complete", key=key, stage=stage, signature=sig))
        request = unseal(checked(receipt["request"]), dict(key=key, stage=stage, signature=sig, done=done))
        require(request["uuid"] == receipt["uuid"] and receipt["start_ticks"], "worker identity")
        product = receipt["product"]
        if stage in ("prepare", "test_data", "archive"):
            checked(product)
        done[stage] = product
    return done


class Queue:
    def __init__(self, identity, lock, args):
        self.ops = paths()[0]
        self.identity, self.lock, self.args = identity, lock, args
        self.done, self.active, self.errors, self.processes = {}, {}, {}, {}
        self.stop = self.ops/"STOP"
        self.reported = None
        for key in KEYS:
            try:
                self.done[key] = receipts(identity, key)
            except Exception as exc:
                self.errors[key] = repr(exc)

    def launch(self, key, stage, cpus, lease):
        token = uuid4().hex
        attempt = self.ops/"attempts"/key/stage/token
        done = self.done if stage == "report" else self.done[key]
        fd = self.lock.fileno()
        uuid = lease.uuid if lease else ""
        gpu_fd = lease.handle.fileno() if lease else None
        request = attempt/"request.json"
        seal(request, dict(key=key, stage=stage, generation=token, done=done, cpus=cpus, uuid=uuid, lock=fd,
                           gpu_fd=gpu_fd, signature=signature(self.identity, key, stage, done),
                           errors=self.errors, commit_results=self.args.commit_results))
        env = environment(self.ops/"temp"/token, len(cpus), uuid)
        if lease:
            env["TRAFFICFLOW_PHYSICAL_GPU_INDEX"] = str(self.gpus["visible"][uuid]["index"])
        cmd = [sys.executable, "-B", "-u", "-m", __package__, "--worker", str(request)]
        with (attempt/"worker.log").open("xb") as log:
            # Bind before exec so even native pools opened at import inherit the allocation.
            original = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, cpus)
                proc = subprocess.Popen(cmd, cwd=code_root(), env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(fd, gpu_fd) if lease else (fd,))
            finally:
                os.sched_setaffinity(0, original)
        self.processes[key] = proc
        self.active[key] = dict(pid=proc.pid, start_ticks=start_ticks(proc.pid), uuid=uuid, stage=stage,
                                attempt=str(attempt), cpus=cpus, started=time.time())

    def poll(self):
        for key, entry in list(self.active.items()):
            proc = self.processes[key]
            if proc.poll() is None:
                entry["rss"] = rss_bytes(proc.pid)
                continue
            del self.active[key]
            try:
                path = Path(entry["attempt"])/"receipt.json"
                receipt = unseal(path, dict(key=key, stage=entry["stage"], pid=proc.pid,
                                            start_ticks=entry["start_ticks"]))
                require(proc.returncode == 0 and receipt["status"] == "complete", receipt.get("error", path))
                if key == "combined":
                    self.reported = receipt["product"]
                else:
                    self.done[key] = receipts(self.identity, key)
                    require(self.done[key][entry["stage"]] == receipt["product"], "receipt mismatch")
            except Exception as exc:
                self.errors[key] = f"{entry['stage']} {entry['attempt']} {exc!r}"

    def admit(self, key, stage):
        active = list(self.active.values())
        cpu_active = sum(x["stage"] not in GPU for x in active)
        if stage not in GPU and cpu_active >= self.args.io_jobs:
            return "CPU-only heavy I/O"
        hw = resources()
        # MemAvailable and cgroup headroom already exclude resident pages.
        growth = sum(max(0, PRIVATE - rss_bytes(x["pid"])) for x in active)
        need = growth + PRIVATE + 2*GIB
        if hw["budget"] < need:
            return f"memory: need {need} bytes including future growth, budget {hw['budget']}"
        check_mount(self.ops)
        if shutil.disk_usage(output_root()).free < (8+4*len(active))*GIB:
            return "CPU2 capacity"
        busy = {c for x in active for c in x["cpus"]}
        free = sorted(os.sched_getaffinity(0)-busy)
        room = min(len(free), min(120, hw["cpus"]-1)-len(busy))
        if room < 1:
            return "CPU affinity or cgroup quota"
        # Reserve shares for other objects even while their prepare is running or
        # another controller holds a visible card. No resizing live thread pools.
        gpu_active = len(active)-cpu_active
        remaining = sum(k not in self.errors and "finish" not in done for k, done in self.done.items())
        gpu_slots = min(remaining, len(self.gpus["visible"])) if self.args.stage in ("all", *GPU) else 0
        cpu_slots = self.args.io_jobs if self.args.stage not in GPU else 0
        shares = max(0, gpu_slots-gpu_active) + max(0, cpu_slots-cpu_active)
        cpus = free[:max(1, min(15, room//max(1, shares)))]
        lease = None
        if stage in GPU:
            lease = lease_idle(self.gpus, self.candidates)
            if not lease:
                if "query_error" in self.gpus:
                    return "GPU query: "+self.gpus["query_error"]
                if self.gpus["lock_conflicts"] or self.gpus["recheck_failed"]:
                    return "no lease: UUID locked or idle recheck failed"
                return "no remaining idle UUID with 12000 MiB free"
        try:
            self.launch(key, stage, cpus, lease)
        finally:
            if lease:
                # After Popen only the child holds the flock. Never LOCK_UN its shared fd.
                lease.handle.close()

    def status(self, phase, wait):
        self.gpus["active"] = sum(bool(x["uuid"]) for x in self.active.values())
        body = dict(phase=phase, pid=os.getpid(), start_ticks=start_ticks(os.getpid()), sid=os.getsid(0),
                    heartbeat=time.time(), active=self.active, wait=wait, resources=resources(), gpus=self.gpus,
                    completed={k: list(v) for k, v in self.done.items()}, errors=self.errors, report=self.reported)
        write(self.ops/"status.json", body)
        write(self.ops/"heartbeat", str(body["heartbeat"]))

    def run(self):
        which = self.args.stage
        while True:
            check_mount(self.ops)
            self.poll()
            self.gpus = inventory({x["uuid"] for x in self.active.values()})
            self.candidates = list(self.gpus["eligible"])
            for key, entry in self.active.items():
                if entry["stage"] == "fit" and not entry.get("resident"):
                    path = Path(entry["attempt"])/"progress.json"
                    entry["resident"] = path.exists() and read(path)["phase"] == "resident"
            wait = {}
            if not self.stop.exists():
                ready = []
                for key in sorted(self.done, key=lambda k: -len(self.done[k])):
                    done = self.done[key]
                    if key in self.errors or key in self.active or len(done) == len(STAGES):
                        continue
                    stage = STAGES[len(done)]
                    if which not in ("all", stage):
                        if which == "report" or STAGES.index(which) > len(done):
                            self.errors[key] = f"missing {stage}"
                        continue
                    ready.append((key, stage))
                self.gpus["ready"] = sum(stage in GPU for _, stage in ready)
                for key, stage in sorted(ready, key=lambda item: item[1] not in GPU):
                    if self.stop.exists():
                        break
                    reason = self.admit(key, stage)
                    if reason:
                        wait[key] = reason
                if (not self.stop.exists() and not self.active and not wait and which in ("all", "report")
                        and not self.reported and "combined" not in self.errors):
                    reason = self.admit("combined", "report")
                    if reason:
                        wait["combined"] = reason
            if not self.active and not wait:
                break
            self.status("draining" if self.stop.exists() else "running", wait)
            time.sleep(POLL)
        stopped = self.stop.exists()
        failed = bool(self.errors or (self.reported and not self.reported["passed"]))
        self.status("stopped" if stopped else "blocked" if failed else "complete", {})
        return 3 if stopped else 2 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGES, "report"), default="all")
    parser.add_argument("--io-jobs", type=int, choices=(1, 2), default=2)
    for flag in ("resume", "detach", "stop", "commit-results"):
        parser.add_argument("--"+flag, action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(socket.gethostname().split(".")[0].lower() == "gpu4" and
            evidence.git("branch", "--show-current") == evidence.BRANCH, "GPU4 functional-routing worktree required")
    guard_writes()
    ops, audit, dest = paths()
    for path in (ops, audit, scratch()):
        check_mount(path)
        require(path.resolve() == path, path)
    if args.worker:
        return worker(args.worker)
    if args.stop:
        write(ops/"STOP", str(time.time()))
        return 0
    if args.detach:
        token = uuid4().hex
        env = environment(ops/"launch"/token, 1, "")
        log = ops/f"launch-{token}.log"
        with log.open("xb") as stream:
            cmd = [sys.executable, "-B", "-u", "-m", __package__, *[a for a in sys.argv[1:] if a != "--detach"]]
            proc = subprocess.Popen(cmd, env=env, cwd=code_root(), start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        print(dict(pid=proc.pid, log=str(log)))
        return 0
    ops.mkdir(parents=True, exist_ok=True)
    with (ops/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index = ops/"batch.json"
        require(index.exists() == args.resume, "existing batch needs --resume; first start omits it")
        if args.resume and (ops/"STOP").exists():
            (ops/"STOP").rename(ops/("STOP."+uuid4().hex))
        try:
            require(shutil.disk_usage(code_root()).free > 12_000_000, "checkout capacity")
            require(shutil.disk_usage(output_root()).free > (8 if args.resume else 48)*GIB, "CPU2 capacity")
            proof = evidence.inventory()
            spec = dict(plan=plan(), versions=versions(), evidence=proof)
            if args.resume:
                identity = unseal(index, spec)
            else:
                identity = dict(spec, commit=evidence.git("rev-parse", "HEAD"))
                seal(index, identity)
            return Queue(identity, lock, args).run()
        except Exception as exc:
            write(ops/"controller_failure.json", dict(error=repr(exc), time=time.time(), pid=os.getpid()))
            raise


if __name__ == "__main__":
    sys.exit(main())
