"""GPU4 controller. A worker inherits its UUID flock and waits for durable PID registration."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from data_root import code_root, tmp_root
from task_runtime import validate_task_id
from MSTT.afr_runtime import check_mount, flush, guard_writes, resources, GIB, STATS
from MSTT.run_time_decomposition import GpuLease, query_gpus, start_ticks, cmdline, rss_bytes
from analysis.mstt_auto_functional_routing.common import (
    BASE, fingerprint, identity, paths, read, sha, valid_marker, write,
)

GPU = ("run", "audit")


def live(record):
    pid = record.get("pid")
    return bool(pid and record.get("ticks") and record["ticks"] == start_ticks(pid)
                and "MSTT.run_auto_functional_routing" in cmdline(pid))


def older_queue():
    for path in sorted((tmp_root() / "trafficflow/control").glob("*/state.json")):
        try:
            pid = int(path.with_name("scheduler.pid").read_text().strip())
            ticks = start_ticks(pid)
            ours = int(os.getenv("MSTT_AFR_CONTROLLER_TICKS", "0")) or start_ticks(os.getpid())
            if not ticks or (ours and ticks >= ours) or "run_" not in cmdline(pid):
                continue
            data = read(path)
            if str(data.get("scheduler_start_ticks") or ticks) != str(ticks):
                continue
            for job in data.get("jobs", []):
                if any(job.get(k) in ("pending", "retry_pending", "waiting_for_gpu", "launching", "resume_pending",
                                      "queued", "finish_pending")
                       for k in ("status", "train_status", "intervene_status", "gpu_status")):
                    return f"{path.parent.name} pid={pid} {job.get('job_key', '')}"
        except (FileNotFoundError, ValueError):
            continue


def environment(folder, cpus, uuid, cache):
    check_mount(folder)
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MSTT_AFR_DIRECT="1",
               CUDA_VISIBLE_DEVICES=uuid, MSTT_AFR_CACHE_GIB=str(cache))
    for name in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_HOME",
                 "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "MPLCONFIGDIR", "TRAFFICFLOW_VALIDATION_CACHE"):
        env[name] = str(folder)
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(len(cpus))
    return env


def assess(job):
    from MSTT.run_contract import assess_run

    root = Path(job["run"])
    cfg = read(root / "resolved_config.json", {})
    if cfg and any(cfg.get(k) != job["config"].get(k) for k in
                   ("run_id", "experiment_id", "dataset_id", "functional_routing", "model_seed",
                    "physical_definition_version", "epochs", "result_write_mode")):
        raise ValueError(f"foreign run at {root}")
    return assess_run(root, epochs=100, run_id=job["run_id"])


def run_job(job, ops, stage, attempt):
    from MSTT.train import main as train
    from MSTT.finish_run import finish_run

    root = Path(job["run"])
    check_mount(root)
    verdict = assess(job)
    phase = verdict["phase"]
    if phase == "complete":
        write(ops / f"{job['key']}.complete.json", identity(job))
        return
    if phase == "finish":
        finish_run(root, device="cuda:0")
    else:
        if stage == "finish" and verdict.get("next_epoch") != 100:
            raise ValueError("unfinished training excluded from finish")
        if phase == "blocked" or (phase == "fresh" and root.exists() and any(root.iterdir())):
            from MSTT.run_contract import history_rows
            if (len(history_rows(root)) >= 100 or (root / "training_finished.json").exists()
                    or read(ops / f"{job['key']}.owner", {}).get("run_id") != job["run_id"]):
                raise ValueError(verdict)
            preserved = ops / "failed" / f"{job['key']}_before_{attempt}"
            preserved.parent.mkdir(exist_ok=True)
            if preserved.exists():
                raise FileExistsError(preserved)
            os.rename(root, preserved)
        write(ops / f"{job['key']}.owner", dict(run_id=job["run_id"], attempt=attempt))
        train(job["argv"] + (["--resume", str(root / "last_checkpoint.pt")] if phase == "resume" else []))
    verdict = assess(job)
    if verdict["phase"] != "complete":
        raise RuntimeError(verdict)
    write(ops / f"{job['key']}.complete.json", identity(job))


def worker(args):
    if sys.stdin.buffer.read(1) != b"+":
        return 75
    ops, audit = paths(args.batch_id)
    entry = read(ops / "state.json")["active"][args.worker]
    if entry["pid"] != os.getpid() or not live(entry):
        return 75
    os.sched_setaffinity(0, entry["cpus"])
    phase, key = entry["phase"], entry["key"]
    rc, error = 0, None
    try:
        guard_writes()
        if phase in GPU:
            card = next(c for c in query_gpus().values() if c["uuid"] == entry["uuid"])
            if card["pids"] or card["memory_free"] < 12000 or older_queue():
                raise BlockingIOError("GPU or older queue changed before context")
            import torch
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda:0")
            confirm = next(c for c in query_gpus().values() if c["uuid"] == entry["uuid"])
            if confirm["pids"] - {os.getpid()}:
                raise BlockingIOError("foreign process arrived during context initialization")
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        manifest = read(ops / "task_manifest.json")
        if phase == "report":
            from analysis.mstt_auto_functional_routing.report import report
            report(manifest, ops, audit)
        else:
            job = next(j for j in manifest["jobs"] + manifest["references"] if j["key"] == key)
            from analysis.mstt_auto_functional_routing.plan import inputs
            if inputs(job["dataset"])["data_sha"] != job["data_sha"]:
                raise ValueError("input manifest changed")
            if phase == "run":
                run_job(job, ops, entry["stage"], entry["attempt"])
            elif phase == "audit":
                from analysis.mstt_auto_functional_routing.run_task import audit_run
                audit_run(job, audit / key)
            else:
                from analysis.mstt_auto_functional_routing.aggregate import aggregate
                aggregate(job, audit / key)
        flush()
    except BaseException as exc:
        error = repr(exc)
        traceback.print_exc()
        rc = 75 if isinstance(exc, (BlockingIOError, MemoryError)) else 74 if isinstance(exc, OSError) and not isinstance(
            exc, FileNotFoundError) else 1
    import resource
    record = dict(entry, code=rc, error=error, ended=time.time(), io=STATS,
                  peak_rss_kib=resource.getrusage(0).ru_maxrss)
    if phase in GPU and "torch" in locals():
        record["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    try:
        write(Path(entry["receipt"]), record)
    except OSError:
        traceback.print_exc()
        return 74
    return rc


def lease_idle():
    for idx, card in query_gpus().items():
        if card["pids"] or card["memory_free"] < 12000:
            continue
        lease = GpuLease(card["uuid"])
        if not lease.acquire(dict(pid=os.getpid(), queue="afr", time=time.time())):
            continue
        fresh = query_gpus().get(idx)
        if (fresh and fresh["uuid"] == card["uuid"] and not fresh["pids"]
                and fresh["memory_free"] >= 12000 and not older_queue()):
            return lease
        lease.release()


class Queue:
    def __init__(self, args, ops, audit, manifest):
        self.args, self.ops, self.audit = args, ops, audit
        self.jobs = {j["key"]: j for j in manifest["jobs"] + manifest["references"]}
        self.train = [j["key"] for j in manifest["jobs"]]
        self.state = read(ops / "state.json", dict(active={}, failures={}, serial=0, started=time.time(),
                                                   wait_seconds={}, manifest=fingerprint(manifest)))
        if self.state["manifest"] != fingerprint(manifest):
            raise ValueError("state/manifest mismatch")
        self.active = self.state["active"]
        self.children = {}
        self.done = set()
        self.blocked = {}
        self.reason = None
        self.previous_wait = None
        self.last = time.time()
        self.state["cache_pool"] = min(self.state.get("cache_pool", 512*GIB), resources()["available"] // 2)
        self.persist()

    def persist(self):
        write(self.ops / "state.json", self.state)

    def launch(self, phase, key, cpus, lease, cache):
        self.state["serial"] += 1
        token = f"{phase}_{key}_{self.state['serial']}"
        uuid = lease.uuid if lease else ""
        env = environment(self.ops / "temp" / token, cpus, uuid, cache)
        argv = [sys.executable, "-B", "-m", "MSTT.run_auto_functional_routing",
                "--batch-id", self.args.batch_id, "--worker", token]
        with (self.ops / f"{token}.log").open("ab") as log:
            child = subprocess.Popen(argv, cwd=code_root(), env=env, stdin=subprocess.PIPE, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     pass_fds=(lease.handle.fileno(),) if lease else ())
        if lease:
            lease.handle.close()  # flock remains held by the worker even if the controller dies
        entry = dict(pid=child.pid, ticks=start_ticks(child.pid), uuid=uuid, key=key, cpus=cpus, phase=phase,
                     stage=self.args.stage, started=time.time(), cache_gib=cache, token=token,
                     attempt=self.state["failures"].get(f"{phase}_{key}", 0) + 1,
                     receipt=str(self.ops / "receipts" / f"{token}.json"))
        if not entry["ticks"]:
            raise RuntimeError("worker exited before registration")
        self.active[token] = entry
        self.children[token] = child
        self.persist()
        child.stdin.write(b"+")
        child.stdin.close()

    def reap(self):
        for token, entry in list(self.active.items()):
            child = self.children.get(token)
            if (child and child.poll() is None) or (not child and live(entry)):
                continue
            receipt = read(Path(entry["receipt"]), {})
            rc = receipt.get("code", 74 if child and child.returncode == 74 else 1)
            if child and child.returncode and rc == 0:
                rc = child.returncode
            if receipt and (receipt["ticks"], receipt["token"]) != (entry["ticks"], token):
                raise RuntimeError("foreign receipt")
            key, phase = entry["key"], entry["phase"]
            label = f"{phase}_{key}"
            del self.active[token]
            if rc == 0:
                self.done.add(label)
            elif rc == 74:
                self.persist()
                raise OSError(f"worker storage failure {token}")
            elif rc != 75:
                self.state["failures"][label] = entry["attempt"]
                self.state.setdefault("errors", {})[label] = receipt.get("error") or f"worker lost: {token}"
            self.persist()

    def status(self, phase, state="running"):
        now = time.time()
        if self.previous_wait:
            waits = self.state["wait_seconds"]
            waits[self.previous_wait] = waits.get(self.previous_wait, 0.) + now - self.last
        self.previous_wait = self.reason
        self.last = now
        progress, times = {}, []
        for key in self.train:
            root = Path(self.jobs[key]["run"])
            try:
                rows = read(root / "training_history.json", [])
                if not isinstance(rows, list) or any(not isinstance(r, dict) or "epoch_total_seconds" not in r for r in rows):
                    rows = []
            except ValueError:
                rows = []
            times.extend(r["epoch_total_seconds"] for r in rows)
            progress[key] = dict(epochs=len(rows), stage=(
                "complete" if "cpu_" + key in self.done else "audit_pending" if "run_" + key in self.done
                else "finalizing" if (root / "training_finished.json").exists()
                else "training_finished" if len(rows) == 100 else "training" if rows else "pending"))
        mem = resources()
        eta = None
        if len(times) >= 3:
            remaining = [100 - p["epochs"] for p in progress.values()]
            eta = max(max(remaining), sum(remaining)/max(1, self.args.max_gpu_jobs)) * sum(times)/len(times)
        result = dict(state=state, phase=phase, pid=os.getpid(), ticks=start_ticks(os.getpid()), now=now,
                      active=self.active, wait=self.reason, blocked=self.blocked, progress=progress,
                      eta_training_seconds_at_capacity=eta, elapsed_seconds=now-self.state["started"],
                      budget_warning="epoch time plus elapsed waits exceed 12h" if eta is not None
                      and now-self.state["started"]+eta > 43200 else None, waits=self.state["wait_seconds"])
        write(self.ops / "status.json", result)
        write(self.ops / "heartbeat", str(now))
        sample = dict(time=now, phase=phase, wait=self.reason, **mem,
                      workers=[dict(token=t, uuid=e["uuid"], threads=len(e["cpus"]), rss=rss_bytes(e["pid"]))
                               for t, e in self.active.items()])
        with (self.ops / "scheduler.log").open("a", encoding="utf-8") as log:
            print(time.strftime("%FT%TZ", time.gmtime()), state, phase, list(self.active), self.reason,
                  "ETA_seconds", eta, "blocked", self.blocked, file=log)
        with (self.ops / "resources.jsonl").open("a") as f:
            f.write(json.dumps(sample) + "\n")
        self.persist()

    def dispatch(self, phase, pending):
        limits = read(self.ops / "limits.json")
        gpu = phase in GPU
        mem = resources()
        pool = min(self.state["cache_pool"], int(limits["pool_gib"])*GIB)
        cache = min(int(limits["cache_gib"]), 128, pool // GIB)
        for key in pending:
            if (self.ops / "STOP").exists():
                return "STOP"
            if gpu and len(self.active) >= min(4, self.args.max_gpu_jobs, int(limits["max_gpu_jobs"]),
                                               int(limits["max_train_jobs"]) if phase == "run" else 4):
                return "GPU_limit"
            if not gpu and len(self.active) >= min(2, int(limits["max_cpu_jobs"])):
                return "CPU_jobs"
            used = {i for v in self.active.values() for i in v["cpus"]}
            n = 8 if gpu else 12
            available = sorted(os.sched_getaffinity(0))[1:min(mem["cpus"], int(limits["cpu_budget"]), 96)]
            cpus = [i for i in available if i not in used][:n]
            if len(cpus) < n:
                return "CPU_budget"
            if gpu and (cache < 12 or (sum(v["cache_gib"] for v in self.active.values()) + cache)*GIB > pool):
                return "cache_budget"
            reserved = sum(max(0, (v["cache_gib"]+24)*GIB-rss_bytes(v["pid"])) for v in self.active.values())
            room = (mem["available"] - reserved - mem["reserve"]) // GIB - 24
            if gpu:
                cache = min(cache, room)
            if room < (12 if gpu else 0):
                return "RAM_reserve"
            check_mount(self.ops)
            if gpu and (hold := older_queue()):
                return hold
            lease = lease_idle() if gpu else None
            if gpu and not lease:
                return "idle_GPU"
            if (self.ops / "STOP").exists():
                if lease:
                    lease.release()
                return "STOP"
            self.launch(phase, key, cpus, lease, cache if gpu else 0)

    def drain(self, phase, keys):
        while True:
            check_mount(self.ops)
            self.reap()
            running = {v["key"] for v in self.active.values()}
            pending = []
            for key in keys:
                label = f"{phase}_{key}"
                if label in self.done or key in running:
                    continue
                if self.state["failures"].get(label, 0) >= 3:
                    self.blocked[label] = self.state["errors"][label]
                else:
                    pending.append(key)
            stop = (self.ops / "STOP").exists()
            if stop and not self.active:
                self.status(phase, "stopped")
                raise SystemExit(3)
            if not pending and not self.active:
                self.reason = None
                self.status(phase)
                break
            self.reason = None if stop else self.dispatch(phase, pending)
            self.status(phase, "stopping" if stop else "running")
            time.sleep(self.args.poll_seconds)
        self.reason = None

    def execute(self):
        args = self.args
        if self.active:
            self.drain("adopting", [])
        todo = []
        for key in self.train:
            self.done.discard("run_" + key)
            job = self.jobs[key]
            try:
                v = assess(job)
            except (ValueError, KeyError, TypeError) as exc:
                self.blocked["run_" + key] = str(exc)
                continue
            if v["phase"] == "complete":
                try:
                    sig = identity(job)
                    marker = self.ops / f"{key}.complete.json"
                    if marker.is_file() and read(marker) != sig:
                        self.blocked["run_" + key] = "completed run identity changed"
                        continue
                    write(marker, sig)
                except FileNotFoundError as exc:
                    self.blocked["run_" + key] = str(exc)
                    continue
                self.done.add("run_" + key)
            elif args.stage == "all" or (args.stage == "finish" and
                                        (v["phase"] == "finish" or v.get("next_epoch") == 100)):
                todo.append(key)
            else:
                self.blocked["run_" + key] = v["reason"]
        self.drain("run", todo)
        ready = []
        for key, job in self.jobs.items():
            if job["group"] == BASE:
                p = Path(job["run"]) / "best_checkpoint.pt"
                if not p.is_file() or sha(p) != job["expected_sha"]:
                    self.blocked[key] = "historical checkpoint missing or SHA mismatch"
                    continue
            elif "run_" + key not in self.done:
                continue
            ready.append(key)
        write(self.ops / "coverage.json", dict(ready=ready, blocked=self.blocked))
        if args.stage != "finish":
            for phase in ("audit", "cpu"):
                todo = []
                for key in ready:
                    label = phase + "_" + key
                    # A receipt from an adopted worker may predate the current implementation.
                    self.done.discard(label)
                    try:
                        valid = valid_marker(self.audit / key, phase, self.jobs[key])
                    except (FileNotFoundError, ValueError):
                        valid = False
                    if valid:
                        self.done.add(label)
                    elif args.stage == "report":
                        self.blocked[label] = "missing or stale stage"
                    else:
                        todo.append(key)
                self.drain(phase, todo)
                ready = [k for k in ready if phase + "_" + k in self.done]
            write(self.ops / "coverage.json", dict(ready=ready, blocked=self.blocked))
            self.done.discard("report_summary")
            self.persist()
            # Rebuild only if inputs changed, the user requested report, or an output is missing.
            from analysis.mstt_auto_functional_routing.report import report_current
            if args.stage == "report" or not report_current(self.ops, self.audit):
                self.drain("report", ["summary"])
            if not report_current(self.ops, self.audit) or not read(self.audit / "QC.json", {}).get("passed"):
                self.blocked["QC"] = "see QC.json"
        state = "blocked" if self.blocked else "audit_pending" if args.stage == "finish" else "complete"
        self.status(args.stage, state)
        return 2 if self.blocked else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-id", required=True, type=validate_task_id)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stage", choices=("all", "finish", "audit", "report"), default="all")
    p.add_argument("--max-gpu-jobs", type=int, choices=range(1, 5), default=4)
    p.add_argument("--poll-seconds", type=int, default=20)
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(args)
    if args.poll_seconds < 1 or (args.stage != "all" and not args.resume):
        p.error("use positive polling and --resume for partial stages")
    mount = check_mount()
    guard_writes()
    ops, audit = paths(args.batch_id)
    check_mount(ops)
    check_mount(audit)
    ops.parent.mkdir(parents=True, exist_ok=True)
    with (ops.parent / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for other in ops.parent.glob("*/state.json"):
            if other.parent != ops and any(live(v) for v in read(other)["active"].values()):
                raise RuntimeError(f"live AFR workers in {other.parent}")
        path = ops / "task_manifest.json"
        if not path.exists() and (ops / "state.json").exists():
            raise ValueError("lost manifest: refusing to create duplicate run IDs")
        if args.resume != path.exists():
            raise ValueError("batch manifest existence and --resume disagree")
        ops.mkdir(exist_ok=True)
        audit.mkdir(parents=True, exist_ok=True)
        os.environ.update(environment(ops / "temp/controller", [min(os.sched_getaffinity(0))], "", 128))
        os.environ["MSTT_AFR_CONTROLLER_TICKS"] = str(start_ticks(os.getpid()))
        write(ops / "scheduler.pid", str(os.getpid()))
        with (ops / "controller.log").open("a", encoding="utf-8") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
        from analysis.mstt_auto_functional_routing.plan import build
        manifest = build(args.batch_id, read(path) if args.resume else None)
        if not args.resume:
            write(path, manifest)
        if not (ops / "limits.json").exists():
            write(ops / "limits.json", dict(max_gpu_jobs=args.max_gpu_jobs, max_train_jobs=4, max_cpu_jobs=2,
                  cpu_budget=resources()["cpus"], cache_gib=128, pool_gib=min(512, resources()["available"] // (2*GIB))))
        write(ops / "runtimeconfig.json", dict(mount=mount, args=vars(args), resources=resources()))
        try:
            print(f"AFR {args.batch_id} logs and status: {ops}", flush=True)
            return Queue(args, ops, audit, manifest).execute()
        except Exception as exc:
            traceback.print_exc()
            write(ops / "status.json", dict(state="blocked", reason=repr(exc), time=time.time()))
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
