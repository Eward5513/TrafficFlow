"""CPU2 controller. Import numerical libraries only in a bounded child process."""
import argparse
import fcntl
import importlib.metadata
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from data_root import code_root, data_root, output_root, tmp_root
from .evidence import catalog, dependencies, locate
from .protocol import (BATCH, FREQ, SOURCE, digest, paths, plan, read, records, require, sha, write)

GIB = 1 << 30
LIMITS = dict(base=(4, 8), describe=(16, 7), probe=(8, 15), report=(1, 12))
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT", "LOKY_MAX_CPU_COUNT")


def resources():
    fields = {a.rstrip(":"): int(b) * 1024 for a, b, *_ in
              (s.split() for s in Path("/proc/meminfo").read_text().splitlines())}
    available, total = fields["MemAvailable"], fields["MemTotal"]
    cpus = len(os.sched_getaffinity(0))
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            p = root / line[3:].lstrip("/")
            while p.is_relative_to(root):
                if (p/"cpu.max").exists():
                    quota, period = (p/"cpu.max").read_text().split()
                    if quota != "max":
                        cpus = min(cpus, int(quota)//int(period))
                if (p/"memory.max").exists():
                    limit = (p/"memory.max").read_text().strip()
                    if limit != "max":
                        total = min(total, int(limit))
                        available = min(available, int(limit)-int((p/"memory.current").read_text()))
                p = p.parent
    reserve = max(64*GIB, total//5)
    return dict(cpus=cpus, available=available, total=total, reserve=reserve, load1=os.getloadavg()[0],
                budget=min(384*GIB, available//2, available-reserve))


def code():
    folder = Path(__file__).resolve().parent
    files = [p for p in sorted(folder.glob("*.py")) if p.name != "frozen_run.py"]
    files.extend([folder/"README.md", code_root()/"data_root.py"])
    return {str(p.relative_to(code_root())): sha(p) for p in files}


def inventory(directory):
    return {str(p.relative_to(directory)): [p.stat().st_size, sha(p)]
            for p in sorted(directory.rglob("*")) if p.is_file()}


def versions():
    result = {"python": sys.version}
    for package in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    require(result["numpy"], "missing numpy")
    return result


def usage(start, cpu):
    seconds = time.monotonic()-start
    spent = time.process_time()-cpu
    io = {a.rstrip(":"): int(b) for a, b in (s.split() for s in Path("/proc/self/io").read_text().splitlines())}
    return dict(seconds=seconds, cpu_seconds=spent, mean_cpu_cores=spent/seconds,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                read_bytes=io["read_bytes"], logical_read_bytes=io["rchar"], write_bytes=io["write_bytes"])


def alignment(a, b):
    for x, y in zip(a["alignment"], b["alignment"], strict=True):
        require(all(x[k] == y[k] for k in ("split", "seed", "target_sha", "x_sha")), "Base alignment")


def execute(request, out, cache, start, cpu):
    stage, key = request["stage"], request["key"]
    spec, info = request["plan"], request["info"]
    deps = request["deps"]
    base = deps.get("base")
    base_cache = base["cache"] if base else None
    if stage in ("base", "describe"):
        from .samples import prepare
        source = prepare(request["item"], info, cache, out, request["history"])
        if not key.startswith("Base_"):
            from .geometry import describe
            if base:
                alignment(source, read(Path(base["out"])/"source.json"))
            describe(cache, base_cache, info["nodes"], out)
        require(sha(locate(source["job"])/"best_checkpoint.pt") ==
                source["identity"]["files"]["best_checkpoint.pt"], "checkpoint changed")
    elif stage == "probe":
        from .probes import run_probe
        descr = deps["describe"]
        random = deps.get("random")
        paired = {}
        if random:
            paired = {(r["date"], int(r["seed"])): float(r["inflow_mae"])
                      for r in records(Path(random["out"])/"blend_metrics.csv") if r["method"] == "actual"}
            require(len(paired) == 45, "random pair support")
        f3 = bool(base and read(Path(base["out"])/"source.json")["f3"] == "available")
        run_probe(out, descr["cache"], descr["out"], base_cache, f3, paired, info["nodes"], spec)
    else:
        from .report import report
        report(request, out, lambda: usage(start, cpu))


def worker(path):
    start, cpu = time.monotonic(), time.process_time()
    request = read(path)
    out, cache = Path(request["out"]), Path(request["cache"])
    limit = request["memory_gib"]*GIB
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    result = {k: request[k] for k in ("stage", "key", "signature", "cache", "out", "threads", "memory_gib")}
    result.update(pid=os.getpid(), started=time.time(), status="blocked", affinity=request["affinity"])
    try:
        os.sched_setaffinity(0, request["affinity"])
        require(code() == request["code"], "source changed before start")
        cache.mkdir(parents=True)
        out.mkdir()
        execute(request, out, cache, start, cpu)
        result.update(files=inventory(out), cached=inventory(cache))
        require(code() == request["code"], "implementation changed")
        if "item" in request:
            require(dependencies(request["item"], request["history"]) == request["stamp"], "source changed")
        result["status"] = "complete"
    except Exception as exc:
        traceback.print_exc()
        result["error"] = repr(exc)
    result.update(usage(start, cpu), ended=time.time())
    write(path.parent/"receipt.json", result)
    return 0 if result["status"] == "complete" else 2


def reusable(path, signature):
    try:
        r = read(path)
        if r["status"] == "complete" and r["signature"] == signature and r["files"] == inventory(Path(r["out"])) and (
                r["cached"] == inventory(Path(r["cache"]))):
            return r
    except (OSError, KeyError, ValueError):
        pass
    return None


def jobs(stage, items, ready):
    if stage == "report":
        yield "report", ready.copy()
        return
    groups = dict(base=["Base"], describe="BCDE", probe="CE")[stage]
    for g in groups:
        for f in FREQ:
            key = f"{g}_{f}"
            require(key in items, key)
            deps = {}
            if stage != "base" and "Base_"+f in ready:
                deps["base"] = ready["Base_"+f]
            if stage == "probe":
                if key in ready:
                    deps["describe"] = ready[key]
                random = ("B" if g == "C" else "D")+"_"+f
                if random in ready:
                    deps["random"] = ready[random]
                key = "probe_"+key
            yield key, deps


def controller(args, root, scratch, archive, lock):
    info, items = catalog()
    spec = plan(versions(), not args.no_history)
    source = code()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run = root/"sessions"/uuid4().hex
    start = time.time()
    initial = resources()
    common = dict(info=info, plan=spec, code=source, history=not args.no_history, commit=commit)
    write(run/"plan.json", dict(**common, resources=initial, cli=vars(args)))
    ready, blocked, failed, times = {}, {}, {}, {}
    stamps = {k: dependencies(item, common["history"]) for k, item in items.items()}
    active, assigned = {}, {}
    status = root/"status.json"
    locks = (lock,) if args.parent_lock is None else (lock, args.parent_lock)

    def stopping():
        return (root/"STOP").exists() or bool(args.parent_stop and Path(args.parent_stop).exists())

    def update(state):
        write(status, dict(session=str(run), pid=os.getpid(), started=start, updated=time.time(), stage=stage,
                           state=state, active={k: dict(pid=p.pid, attempt=str(a)) for k, (p, a) in active.items()},
                           complete=list(ready), blocked=blocked, times=times, resources=initial,
                           report=ready.get("report", {}).get("out"), archive=str(archive)))

    for stage in LIMITS:
        started = time.time()
        cap = args.probe_gib if stage == "probe" else args.task_gib
        current = resources()
        threads = min(getattr(args, stage+"_threads"), current["cpus"], args.cpu_limit)
        budget = min(initial["budget"], current["budget"], args.memory_gib*GIB)
        require(threads > 0 and budget >= cap*GIB, f"insufficient capacity {current}")
        workers = min(getattr(args, stage+"_workers"), min(current["cpus"], args.cpu_limit)//threads,
                      budget//(cap*GIB))
        times[stage] = dict(start=started, threads=threads, workers=workers, budget=budget)
        print(f"{stage} {workers} workers x {threads} threads", flush=True)
        if stage == "report":
            require(catalog()[0] == info and code() == source, "input metadata or code changed, resume")
            for key, item in items.items():
                if key in ready:
                    require(stamps[key] == dependencies(item, common["history"]), f"{key} changed, resume")
                    src = read(Path(ready[key]["out"])/"source.json")
                    require(sha(locate(item["job"])/"best_checkpoint.pt") ==
                            src["identity"]["files"]["best_checkpoint.pt"], key)
        pending = list(jobs(stage, items, ready))
        while pending or active:
            stop = stopping()
            while pending and len(active) < workers and not stop:
                key, deps = pending.pop(0)
                if stage == "probe" and "describe" not in deps:
                    blocked[key] = "candidate evidence or description unavailable"
                    continue
                request = dict(**common, stage=stage, key=key, deps=deps)
                if stage in ("base", "describe"):
                    request.update(item=items[key], stamp=stamps[key])
                if stage == "report":
                    request.update(blocked=blocked, failed=failed, items=items, resources=initial)
                # A documentation-only Git commit outside this package does not change results.
                signature = digest({k: v for k, v in request.items() if k not in ("commit", "resources")})
                pointer = root/"state"/(key+".json")
                old = reusable(pointer, signature) if args.resume else None
                if old:
                    ready[key] = old
                    print(f"reuse {key}", flush=True)
                    continue
                if stage == "report":
                    request.update(times=times, start=start)
                attempt = run/key
                cache = scratch/run.name/key
                request.update(signature=signature, out=str(attempt/"out"), cache=str(cache),
                               threads=threads, memory_gib=cap)
                used = {c for cpus in assigned.values() for c in cpus}
                request["affinity"] = sorted(os.sched_getaffinity(0) - used)[:threads]
                require(len(request["affinity"]) == threads, "CPU affinity changed")
                assigned[key] = request["affinity"]
                write(attempt/"request.json", request)
                env = dict(os.environ, **{k: str(threads) for k in THREADS}, CUDA_VISIBLE_DEVICES="",
                           OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE")
                if stopping():
                    stop = True
                    break
                with (attempt/"worker.log").open("xb") as log:
                    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __spec__.name,
                                             "--worker", str(attempt/"request.json")],
                                            env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=locks)
                active[key] = proc, attempt
                print(f"started {key} {proc.pid}", flush=True)
            for key, (proc, attempt) in list(active.items()):
                if proc.poll() is None:
                    continue
                receipt = attempt/"receipt.json"
                result = read(receipt) if receipt.exists() else dict(status="blocked", key=key, stage=stage)
                if proc.returncode == 0 and result["status"] == "complete":
                    ready[key] = result
                    write(root/"state"/(key+".json"), result)
                else:
                    failed[key] = result
                    blocked[key] = f"{result.get('error', proc.returncode)} ({attempt}/worker.log)"
                print(key, result["status"], flush=True)
                del active[key]
                del assigned[key]
            update("draining" if stop else "running")
            if stop and not active:
                update("stopped")
                return 3
            if active:
                time.sleep(2)
        times[stage]["wall_seconds"] = time.time()-started
        if stage == args.stage:
            break
    if "report" in ready:
        from .delivery import deliver
        folder = Path(ready["report"]["out"])
        if read(folder/"QC.json")["passed"]:
            if not args.defer_delivery:
                deliver(folder, archive)
        else:
            blocked["QC"] = str(folder/"BLOCKERS.md")
    update("blocked" if blocked else "complete")
    return 2 if blocked else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=["all", *LIMITS], default="all")
    parser.add_argument("--batch-id", default=BATCH)
    parser.add_argument("--source-batch", choices=[SOURCE], default=SOURCE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--defer-delivery", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--parent-lock", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--parent-stop", help=argparse.SUPPRESS)
    for stage, (workers, threads) in LIMITS.items():
        parser.add_argument(f"--{stage}-workers", type=int, default=workers, choices=range(1, workers+1))
        parser.add_argument(f"--{stage}-threads", type=int, default=threads, choices=range(1, threads+1))
    for name, limit in (("cpu-limit", 120), ("task-gib", 16), ("probe-gib", 32), ("memory-gib", 384)):
        parser.add_argument("--"+name, type=int, default=limit, choices=range(1, limit+1), metavar="N")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", args.batch_id) and args.batch_id != SOURCE, "batch id")
    require(code_root() == Path.cwd() and all(p.is_dir() and not p.is_relative_to(code_root())
            for p in (data_root(), output_root(), tmp_root())), "TrafficFlow roots")
    root, scratch, archive = paths(args.batch_id)
    require(root.resolve() == root and scratch.resolve() == scratch and archive.resolve() == archive, "symlink path")
    root.mkdir(parents=True, exist_ok=True)
    with (root/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not any(p.name != "batch.lock" for p in root.iterdir()), "existing batch: --resume")
        require(not archive.exists() or (args.resume and (root/"state/report.json").exists()),
                f"archive occupied {archive}")
        require(shutil.disk_usage(tmp_root()).free > 64*GIB and shutil.disk_usage(root).free > 8*GIB, "disk budget")
        try:
            return controller(args, root, scratch, archive, lock.fileno())
        except Exception as exc:
            failure = dict(state="blocked", error=repr(exc), time=time.time())
            write(root/"failures"/(uuid4().hex+".json"), failure)
            write(root/"status.json", failure)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
