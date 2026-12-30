"""CPU-only batch controller. All processes, including the scanner, inherit the lock."""
import argparse
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
import os
import resource
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil
import data_root as dr
from .contract import (BASE, BRANCH, SOURCES, STAGES, GROUPS, batch, work, dates, step, unit,
                       sha, info, encode, spec, load, save, require, utc)
from .extract import scan, network

HERE = Path(__file__).parent
GIB = 1 << 30


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def event(action, **fields):
    rec = dict(time=utc(), action=action, pid=os.getpid(), start=psutil.Process().create_time(),
               code=os.environ.get("CITY_CODE"), **fields)
    with (work() / "events.jsonl").open("ab") as f:
        f.write(encode(rec))
    if action not in ("start", "finish", "reused"):
        print(json.dumps(rec, ensure_ascii=False), flush=True)


def resources():
    disk = psutil.disk_usage(str(dr.data_root()))
    io = psutil.disk_io_counters(perdisk=True).get(os.environ["CITY_DISK"])
    return dict(load=os.getloadavg()[0], affinity=len(os.sched_getaffinity(0)),
                available=psutil.virtual_memory().available, free=disk.free,
                free_inodes=os.statvfs(dr.data_root()).f_favail, read=io.read_bytes if io else None,
                written=io.write_bytes if io else None, fd=resource.getrlimit(resource.RLIMIT_NOFILE)[0])


def update_index(city, stage, status):
    filename = dr.code_root() / "analysis/EXPERIMENT_INDEX.md"
    marker = f"<!-- city-training-{batch()}-{city} -->"
    title = "东莞 R9" if city == "dongguan" else "Tartu R8"
    source = SOURCES[city]
    state = work() / city / "status.json"
    rows = load(state) if state.exists() else {}
    rows[stage] = dict(time=utc(), code=os.environ["CITY_CODE"], status=status)
    save(state, rows)
    row = (f"| {title} · 道路重建数据 {batch()} | 14 设置，42–46，AllSpC2All 与 I2I，"
           f"{len(dates(city))*70} 日单元 | CPU2 · {source['version']} · {utc()} · "
           f"{os.environ['CITY_CODE']} | 未训练 | {stage} · {status} | "
           f"{city}/audits/training_data/{batch()}/g01/ · 阶段记录见本批控制目录 {marker} |")
    old = filename.read_text()
    lines = old.splitlines()
    ix = [i for i, line in enumerate(lines) if marker in line]
    require(len(ix) <= 1, marker)
    if ix:
        # A read-only resume must not downgrade an already delivered batch.
        if f"]({city}/{batch()}/report.md)" in lines[ix[0]] and (
                status == "进行中" or ("新增 0 " in status and status.endswith("失败 0"))):
            return
        lines[ix[0]] = row
    else:
        lines.insert(next(i for i, line in enumerate(lines) if line.startswith("|---"))+1, row)
    tmp = filename.with_name(".index-" + batch())
    tmp.write_text("\n".join(lines)+"\n")
    require(filename.read_text() == old, "concurrent index edit")
    os.replace(tmp, filename)


def inventory(root):
    return {str(p.relative_to(root)):info(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root/"seal.json"}


def keys(city, stage):
    if stage in ("scan", "observations", "audit"):
        return dates(city)
    if stage in ("windows", "readback"):
        return [unit(d, g) for d in dates(city) for g in range(len(GROUPS))]
    return ["city"]


def check_step(city, stage, key, verify=True):
    dst = step(city, stage, key)
    seal = load(dst / "seal.json")
    require(seal["job"] == [city, stage, key] and seal["batch"] == batch()
            and seal["contract"] == os.environ["SPEC_" + city], dst)
    if verify:
        require(inventory(dst) == seal["files"], dst)
    return seal


def process(job):
    city, stage, key = job
    dest = step(*job)
    if dest.exists():
        seal = check_step(*job)
        if stage == "archive":
            # Earlier controllers returned the training receipt's digest twice.
            # Preserve the affected control record. Reverify both original packages in place.
            from .contract import official
            result = seal["result"]
            old = result["audit"]["receipt_sha256"]
            if old == result["training"]["receipt_sha256"]:
                require(not seal["files"] and old == sha(official(city)/"receipt.json")
                        and old != sha(official(city, True)/"receipt.json")
                        and result["audit"] == dict(load(official(city,True)/"receipt.json"),
                                                   receipt_sha256=old), job)
                previous = sha(dest/"seal.json")
                prior = work()/city/"superseded"/previous
                prior.parent.mkdir(exist_ok=True)
                require(not prior.exists(), prior)
                dest.rename(prior)
                event("superseded", job=job, previous=previous, reason="audit receipt digest")
    if dest.exists():
        if stage in ("publish", "archive"):
            from .release import verify
            kind = "receipt" if stage=="publish" else "audit"
            require(verify(city,stage=="archive")==seal["result"][kind], job)
            if stage == "archive":
                require(verify(city)==seal["result"]["training"], job)
        event("reused", job=job, previous=seal["code"])
        return "reused"
    attempt = work() / "attempts" / city / stage / f"{key}_{time.time_ns()}"
    attempt.mkdir(parents=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    event("start", job=job, attempt=str(attempt))
    log = attempt.with_suffix(".log")
    with log.open("xb") as output:
        sys.stdout.flush()
        saved = [os.dup(i) for i in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(output.fileno(), fd)
            if stage in ("network", "scan"):
                fn = {"scan":scan, "network":network}[stage]
            elif stage in ("shared", "observations", "fit", "windows"):
                from .matrices import shared, observations
                from .windows import fit, windows
                fn = {"shared":shared, "observations":observations, "fit":fit, "windows":windows}[stage]
            else:
                from .pipeline import handlers
                fn = handlers[stage]
            result = fn(city, key, attempt)
            files = inventory(attempt)
            seal = dict(job=job, batch=batch(), code=os.environ["CITY_CODE"], completed=utc(),
                        contract=os.environ["SPEC_" + city], files=files, result=result)
            save(attempt / "seal.json", seal)
            require(inventory(attempt) == files, attempt)
            require(not dest.exists(), dest)
            attempt.rename(dest)
            rss = max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
            event("finish", job=job, elapsed=time.monotonic()-start, peak_kib=rss,
                  bytes=sum(f["bytes"] for f in files.values()), seal_sha256=sha(dest/"seal.json"))
            return "finished"
        except Exception:
            traceback.print_exc()
            event("failed", job=job, log=str(log), elapsed=time.monotonic()-start)
            return "failed"
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, dup in enumerate(saved, 1):
                os.dup2(dup, fd)
                os.close(dup)


def capacity(stage, running):
    r = resources()
    # Reserve CPU for existing load, system buffers and unrelated work.
    cpu = max(1, int((r["affinity"] - max(0, r["load"]-running)) * .78))
    memory = max(1, int((r["available"]/GIB-128) / (12 if stage=="audit" else 7)))
    limit = {"scan":30, "observations":30, "windows":56, "readback":48, "audit":30}.get(stage, 2)
    require(r["free"]>100*GIB and r["free_inodes"]>100000, r)
    return min(cpu, memory, limit, int(os.environ.get("CITY_WORKERS", 128)))


def dispatch(stage, jobs):
    todo = list(reversed(jobs))
    running, counts, errors = {}, {c:dict(finished=0, reused=0, failed=0) for c in SOURCES}, []
    t0 = last = time.monotonic()
    first = capacity(stage, 0)
    event("dispatch", stage=stage, planned=len(todo), capacity=first, resources=resources())
    for c in {job[0] for job in jobs}:
        update_index(c, stage, "进行中")
    with cf.ProcessPoolExecutor(min(first, len(jobs)), mp_context=mp.get_context("fork")) as pool:
        while todo or running:
            cap = min(first, capacity(stage, len(running)))
            while todo and len(running) < cap:
                job = todo.pop()
                running[pool.submit(process, job)] = job
            done, _ = cf.wait(running, 5, return_when=cf.FIRST_COMPLETED)
            for future in done:
                job = running.pop(future)
                outcome = future.result()
                counts[job[0]][outcome] += 1
                if outcome == "failed":
                    errors.append(job)
                    event("error", job=job)
                    # Preserve queued work on broad failure until a repaired reentry.
                    if len(errors) >= 3:
                        todo.clear()
            if time.monotonic()-last > 15 or not todo and not running:
                last = time.monotonic()
                event("progress", stage=stage, counts=counts, remaining=len(todo), running=len(running),
                      elapsed=last-t0, capacity=cap, resources=resources())
    for c in {job[0] for job in jobs}:
        n = counts[c]
        complete = n["reused"]+n["finished"] == len(keys(c, stage))
        status = "通过" if complete else "未齐"
        update_index(c, stage, f"{status} · 新增 {n['finished']} 复用 {n['reused']} 失败 {n['failed']}")
    require(not errors, errors)


def run(args):
    require(socket.gethostname().split(".")[0] == "cpu2" and git("branch","--show-current") == BRANCH
            and dr.code_root() == Path.cwd() and not git("status","--porcelain","--","dataset/city_training"), "checkout")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    os.environ["CITY_CODE"] = git("rev-parse","HEAD")
    require(dr.data_root() == dr.output_root() and dr.data_root().stat().st_dev == dr.tmp_root().stat().st_dev
            and dr.data_root().stat().st_dev != dr.code_root().stat().st_dev, dr.runtime_roots())
    dev = subprocess.check_output(["findmnt","-no","SOURCE","-T",str(dr.data_root())],text=True).strip()
    require(dev.startswith("/dev/"), dev)
    os.environ["CITY_DISK"] = Path(dev).name
    os.umask(0o027)
    control = dr.tmp_root() / "trafficflow/control/city-training.lock"
    lock = control.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ["CITY_LOCK"] = str(lock.fileno())
    work().mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(work())
    event("controller", command=sys.argv, roots=dr.runtime_roots(), device=dev,
          python=sys.executable, version=sys.version, resources=resources(), lock=str(control))
    for city in SOURCES:
        path = work() / city / "expected.json"
        expected = spec(city)
        if path.exists():
            require(path.read_bytes() == encode(expected), path)
        else:
            save(path, expected)
        os.environ["SPEC_" + city] = sha(path)
    if "scan" in args.stages:
        cpp = HERE / "scan.cpp"
        binary = work() / f"scan-{sha(cpp)[:16]}-{time.time_ns()}"
        subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", str(cpp), "-lz", "-o", str(binary)],
                       check=True, pass_fds=(lock.fileno(),))
        os.environ["CITY_SCANNER"] = binary.name
        event("compiled", source=sha(cpp), binary=info(binary))
    checked = set()
    require(list(args.stages) == sorted(set(args.stages), key=STAGES.index), args.stages)
    for stage in args.stages:
        jobs = []
        for c in args.city or SOURCES:
            chosen = [k for k in keys(c, stage) if (not args.day or k.split("-")[0] in args.day)
                      and (args.group is None or k.endswith(f"-{args.group:02}"))]
            jobs.extend((c, stage, k) for k in chosen)
        require(jobs, "scope matches no jobs")
        previous = [(city, earlier, k) for city in sorted({j[0] for j in jobs})
                    for earlier in STAGES[:STAGES.index(stage)] for k in keys(city, earlier)
                    if (city, earlier, k) not in checked]
        if previous:
            event("reconcile", count=len(previous), stage=stage)
            with cf.ThreadPoolExecutor(max_workers=12) as pool:
                for job in pool.map(lambda j: check_step(*j)["job"], previous):
                    checked.add(tuple(job))
            event("reconciled", count=len(previous), stage=stage)
        dispatch(stage, jobs)
        checked.update(jobs)
    event("controller_exit", stages=args.stages, status=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["run", "status", "verify"])
    cli.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    cli.add_argument("--city", action="append", choices=SOURCES)
    cli.add_argument("--day", action="append")
    cli.add_argument("--group", type=int, choices=range(70))
    args = cli.parse_args()
    if args.action == "verify":
        from .release import verify
        for city in args.city or SOURCES:
            for audit in (False, True):
                print(json.dumps(verify(city,audit),ensure_ascii=False),flush=True)
    elif args.action == "status":
        for city in SOURCES:
            print(city, {s:sum((step(city,s,k)/"seal.json").exists() for k in keys(city,s)) for s in STAGES})
        print(*((work()/"events.jsonl").read_text().splitlines()[-4:]), sep="\n")
    else:
        run(args)
