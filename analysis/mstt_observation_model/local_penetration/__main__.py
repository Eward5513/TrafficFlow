"""CPU2 driver. One writer for progress and one immutable published package per ID."""
import os

for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS", "VECLIB_MAXIMUM"):
    os.environ[name + "_NUM_THREADS" if name != "VECLIB_MAXIMUM" else name + "_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import fcntl
import json
import multiprocessing
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import data_root as paths
from .common import (ATOL, BOOT, FREQ, RNG, RTOL, SCHEMA, SEEDS, STATES, fingerprint,
                     read, require, save, sha)
from .moments import compute
from .sources import PREP, inventory, matrices

PACKAGE = Path(__file__).resolve().parent
BRANCH = "exp/mstt-observation-model"
SHARED = {}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=paths.code_root(), text=True).strip()


def resources(requested):
    affinity = len(os.sched_getaffinity(0))
    mem = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))) * 1024
    quotas = [affinity]
    base = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, location = line.split(":", 2)
        if controllers:
            continue
        group = base / location.lstrip("/")
        while group.is_relative_to(base):
            if (group / "cpu.max").is_file():
                quota, period = (group / "cpu.max").read_text().split()
                if quota != "max":
                    quotas.append(int(quota)/int(period))
            if (group / "memory.max").is_file():
                limit = (group / "memory.max").read_text().strip()
                if limit != "max":
                    mem = min(mem, int(limit)-int((group / "memory.current").read_text()))
            group = group.parent
    load = os.getloadavg()[0]
    pressure = Path("/proc/pressure/io")
    io = float(pressure.read_text().split()[1].split("=")[1]) if pressure.exists() else 0.
    cpu = max(1, int(min(quotas))-4)
    available = max(1, cpu-int(load))
    limits = dict(tasks=116, cpu=cpu, load=available, memory=(mem-(4 << 30))//(1 << 30),
                  io=max(1, int(available*(1-min(io/100, .9)))))
    workers = min(requested, *limits.values())
    require(workers >= 1, f"insufficient RAM {mem}")
    return dict(requested=requested, workers=workers, limits=limits, affinity=affinity,
                effective_cpus=min(quotas), load1=load, mem_bytes=mem, io_some_avg10=io,
                reductions=[k for k, v in limits.items() if v < requested], threads_per_worker=1)


class Progress:
    def __init__(self, work):
        self.work = work
        self.start = time.monotonic()
        self.last = 0
        self.phase("initialize", 1)

    def phase(self, phase, total):
        self.data = dict(phase=phase, total=total, completed=0, running=0, failed=0,
                         reused=0, pid=os.getpid())
        self.since = time.monotonic()
        self.emit()

    def tick(self):
        self.data["completed"] += 1

    def emit(self, **changes):
        self.last = time.monotonic()
        self.data.update(changes)
        d = self.data
        done = d["completed"] + d["failed"]
        speed = (done-d["reused"])/max(.001, self.last-self.since)
        d.update(elapsed_s=self.last-self.start, throughput=speed, timestamp=time.time(),
                 eta_s=(d["total"]-done)/speed if speed else None)
        save(self.work / "status.json", d)
        line = json.dumps(d, allow_nan=False)
        with (self.work / "progress.jsonl").open("a", encoding="utf-8") as stream:
            print(line, file=stream)
        print(line, flush=True)

    @contextmanager
    def heartbeat(self, phase, total=1):
        self.phase(phase, total)
        self.emit(running=1)
        stop = threading.Event()

        def beat():
            while not stop.wait(20):
                self.emit(running=1)

        thread = threading.Thread(target=beat)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
        if total > 1:
            require(self.data["completed"] == total, f"incomplete {phase}")
        self.emit(completed=total, running=0)


def valid(path, signature):
    try:
        receipt = read(path.with_suffix(".json"))
        body = receipt["body"]
        return (receipt["checksum"] == fingerprint(body) and body["signature"] == signature
                and body["size"] == path.stat().st_size and body["sha256"] == sha(path))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def worker(key, stage):
    work, full, tasks, edges, signatures = (SHARED[k] for k in
                                           ("work", "full", "tasks", "edges", "signatures"))
    _, date, folders = tasks[key]
    signature = signatures[key]
    cache = work / "cache" / f"{key}.npy"
    detail = work / "details" / f"{key}.npz"
    path = cache if stage == "preflight" else detail
    if valid(path, signature):
        return True
    require(stage != "report", f"missing or invalid {detail}, resume with --stage all")
    tmp = path.with_suffix(".tmp")
    begin = time.monotonic()
    with tmp.open("wb") as stream:
        if stage == "preflight":
            partial, qc = [], {}
            for seed, folder in zip(SEEDS, folders):
                x, qc[str(seed)] = matrices(folder, edges, SHARED["inventory"])
                require((x <= full[date]).all(), f"partial > full {folder}")
                partial.append(x)
            require(len({fingerprint_array(x) for x in partial}) == 5, f"repeated aligned states {key}")
            np.save(stream, np.stack(partial), allow_pickle=False)
        else:
            require(valid(cache, signature), f"bad input cache {key}")
            partial = np.load(cache, mmap_mode="r", allow_pickle=False)
            arrays, errors = compute(full[date], partial, key, signature, edges)
            qc = dict(errors=errors, partial_residuals=read(cache.with_suffix(".json"))["body"]["qc"])
            np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    body = dict(signature=signature, size=path.stat().st_size, sha256=sha(path),
                qc=qc, seconds=time.monotonic()-begin)
    save(path.with_suffix(".json"), dict(body=body, checksum=fingerprint(body)))
    return False


def fingerprint_array(x):
    import hashlib
    return hashlib.sha256(x.tobytes()).digest()


def dispatch(stage, progress, run):
    tasks = iter(SHARED["tasks"])
    plan = resources(run["args"]["workers"])
    run["resources"][stage] = plan
    count = plan["workers"]
    progress.phase(stage, 116)
    d = progress.data
    with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {}
        while True:
            while len(pending) < count:
                key = next(tasks, None)
                if key is None:
                    break
                pending[pool.submit(worker, key, stage)] = key
            if not pending:
                break
            ready, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in ready:
                key = pending.pop(future)
                try:
                    d["reused"] += int(future.result())
                    d["completed"] += 1
                except Exception:
                    d["failed"] += 1
                    failure = progress.work / f"{stage}_{key}_{time.time_ns()}.log"
                    failure.write_text(traceback.format_exc(), encoding="utf-8")
            progress.emit(running=len(pending))
    require(d["completed"] == 116, f"{stage} failed, see {progress.work}")
    run["resources"][stage].update(reused=d["reused"], elapsed_s=time.monotonic()-progress.since)


def code_hashes():
    files = [*PACKAGE.glob("*.py"), PACKAGE / "FIELDS.md", paths.code_root() / "data_root.py",
             PREP / "configs/variable_p5_p15.json",
             *(PREP / name for name in ("independent_states.py", "vehicle_sampling.py",
                                       "variable_penetration.py"))]
    return {str(p.relative_to(paths.code_root())): sha(p) for p in sorted(files)}


def execute(args, work, dest, progress):
    start = time.time()
    code = code_hashes()
    run = dict(args=vars(args), schema=SCHEMA, branch=BRANCH, commit=git("rev-parse", "HEAD"),
               source_sha256=code, started=start, command=[sys.executable, "-B", "-m", __package__,
                                                           *sys.argv[1:]],
               resources={}, seeds=SEEDS, schedule_seed=42, bootstrap=BOOT, rng=RNG,
               numpy=np.__version__, python=sys.version, hostname=socket.gethostname(),
               roots=paths.runtime_roots(), frequencies=FREQ, states=STATES, atol=ATOL, rtol=RTOL)
    with progress.heartbeat("inventory", 145):
        inv, full, tasks, meta = inventory(progress.tick)
    run.update(meta)
    config = dict(schema=SCHEMA, seeds=SEEDS, frequencies=FREQ, states=STATES, numpy=np.__version__,
                  code={k: v for k, v in code.items() if Path(k).name not in
                        ("FIELDS.md", "tables.py", "report.py")})
    content = {k: v["sha256"] for k, v in inv.files.items()}
    run["input_sha256"] = fingerprint(content)
    run["config_sha256"] = fingerprint(config)
    signatures = {key: fingerprint([key, run["input_sha256"], run["config_sha256"]]) for key in tasks}
    run["tasks"] = signatures
    save(work / "inputs.json", run)
    SHARED.update(work=work, full=full, tasks=tasks, edges=meta["edges"], signatures=signatures,
                  inventory=inv)
    if args.stage != "report":
        dispatch("preflight", progress, run)
        with progress.heartbeat("verify_inputs"):
            inv.verify()
        if args.stage != "preflight":
            dispatch("compute", progress, run)
    if args.stage in ("all", "report"):
        dispatch("report", progress, run)
        with progress.heartbeat("aggregate"):
            from .report import deliver
            run["shards"] = {key: read(work / "details" / f"{key}.json")["body"] for key in tasks}

            def verify():
                inv.verify()
                require(git("branch", "--show-current") == BRANCH and code_hashes() == code
                        and git("rev-parse", "HEAD") == run["commit"], "checkout changed")

            from experiment_delivery import accepted
            item = deliver(work, dest, run, verify)
            require(accepted(item), dest)
            save(work/"delivery.json", item)
    save(work / "run.json", run)
    progress.emit(status="complete", stage=args.stage, published=args.stage in ("all", "report"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "preflight", "compute", "report", "status"), default="all")
    parser.add_argument("--workers", type=int, default=116)
    parser.add_argument("--audit-id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", args.audit_id) and args.workers > 0,
            "invalid audit id or workers")
    work = paths.tmp_root() / "trafficflow/tasks" / ("local_penetration_" + args.audit_id)
    if args.stage == "status":
        print(json.dumps(read(work / "status.json"), indent=2))
        return
    require(socket.gethostname().split(".")[0].lower() == "cpu2", "CPU2 only")
    require(paths.code_root() == PACKAGE.parents[2] and git("branch", "--show-current") == BRANCH,
            "wrong checkout or branch")
    paths.assert_not_code_root_output(work)
    require(work.resolve() == work and not work.is_relative_to(paths.xuancheng26_training_3s_root()),
            "unsafe scratch directory")
    dest = PACKAGE.parent / "report/cpu2" / args.audit_id
    require(dest.resolve() == dest and (args.resume or not dest.exists()), f"refusing existing/linked {dest}")
    if args.resume:
        require(work.is_dir(), f"missing {work}")
    else:
        work.mkdir(parents=True)
    with (work / "lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            from experiment_delivery import accepted, for_report
            item = for_report(dest)
            require(args.resume and item["batch"] == args.audit_id and accepted(item), dest)
            save(work/"delivery.json", item)
            Progress(work).emit(status="complete", stage="report", published=True)
            return
        for name in ("cache", "details"):
            (work / name).mkdir(exist_ok=True)
        progress = Progress(work)
        try:
            os.environ["MPLCONFIGDIR"] = str(work / "mpl")
            execute(args, work, dest, progress)
        except BaseException as exc:
            from experiment_delivery import audit_failure
            audit_failure("mstt_observation_model_local_penetration", exc, batch=args.audit_id, key=args.stage)
            log = work / f"failure_{time.time_ns()}.log"
            log.write_text(traceback.format_exc(), encoding="utf-8")
            progress.emit(status="failed", running=0, error=str(log))
            raise


if __name__ == "__main__":
    main()
