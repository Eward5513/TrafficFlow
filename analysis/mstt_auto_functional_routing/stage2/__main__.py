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


def lease_idle():
    for idx, card in query_gpus().items():
        if card["pids"] or card["memory_free"] < 12000:
            continue
        lease = GpuLease(card["uuid"])
        if not lease.acquire(dict(batch=BATCH, pid=os.getpid(), time=time.time())):
            continue
        fresh = query_gpus().get(idx)
        if fresh and fresh["uuid"] == lease.uuid and not fresh["pids"] and fresh["memory_free"] >= 12000:
            return lease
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
        os.sched_setaffinity(0, req["cpus"])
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
        cmd = [sys.executable, "-B", "-u", "-m", __package__, "--worker", str(request)]
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=code_root(), env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(fd, gpu_fd) if lease else (fd,))
        if lease:
            lease.handle.close()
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
        hw = resources()
        if hw["budget"] < (len(active)+1)*PRIVATE+2*GIB:
            return "memory"
        require(shutil.disk_usage(output_root()).free >= (8+4*len(active))*GIB, "CPU2 capacity")
        busy = {c for x in active for c in x["cpus"]}
        free = sorted(os.sched_getaffinity(0)-busy)
        room = min(120, hw["cpus"]-1)-len(busy)
        cpus = free[:max(0, min(15, room))]
        if not cpus:
            return "CPU"
        # Fit is heavy up to the first validation pass (all draws then resident).
        if sum(x["stage"] != "fit" or not x.get("resident") for x in active) >= self.args.io_jobs:
            return "I/O"
        lease = None
        if stage in GPU:
            if sum(bool(x["uuid"]) for x in active) >= self.args.gpu_jobs:
                return "GPU limit"
            lease = lease_idle()
            if not lease:
                return "waiting for idle UUID"
        self.launch(key, stage, cpus, lease)

    def status(self, phase, wait):
        body = dict(phase=phase, pid=os.getpid(), start_ticks=start_ticks(os.getpid()), sid=os.getsid(0),
                    heartbeat=time.time(), active=self.active, wait=wait, resources=resources(),
                    completed={k: list(v) for k, v in self.done.items()}, errors=self.errors, report=self.reported)
        write(self.ops/"status.json", body)
        write(self.ops/"heartbeat", str(body["heartbeat"]))

    def run(self):
        which = self.args.stage
        while True:
            check_mount(self.ops)
            self.poll()
            for key, entry in self.active.items():
                if entry["stage"] == "fit" and not entry.get("resident"):
                    path = Path(entry["attempt"])/"progress.json"
                    entry["resident"] = path.exists() and read(path)["phase"] == "resident"
            wait = {}
            if not self.stop.exists():
                for key in sorted(self.done, key=lambda k: -len(self.done[k])):
                    done = self.done[key]
                    if key in self.errors or key in self.active or len(done) == len(STAGES):
                        continue
                    stage = STAGES[len(done)]
                    if which not in ("all", stage):
                        if which == "report" or STAGES.index(which) > len(done):
                            self.errors[key] = f"missing {stage}"
                        continue
                    reason = self.admit(key, stage)
                    if reason:
                        wait[key] = reason
                if (not self.active and not wait and which in ("all", "report")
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
    parser.add_argument("--gpu-jobs", type=int, choices=range(1, 5), default=4)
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
            require(shutil.disk_usage(code_root()).free > 2*GIB, "checkout capacity")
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
