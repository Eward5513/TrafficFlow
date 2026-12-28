"""CPU2 controller. No training, GPU discovery, downloads or model imports."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import psutil

import data_root as dr
import experiment_index as index
from ..common import read, record, require, sha, timestamp
from . import passages, windows
from .package import (CONFIG, DAYS, IDENTITY, SEEDS, SPECS, SPLITS, UNITS, digest, links, plan, verify_links)
from .quality import key, receipt, reduce_quality
from .storage import entry, perform, retain

BATCH = "chicago_1000_v1"
GEN = "g01"
BRANCH = "exp/mstt-functional-routing"
HERE = Path(__file__).parent
CONTROL = dr.tmp_root()/"trafficflow/tasks"/("shrp2-"+BATCH)
TARGET = dr.shrp2_training_root()
RESULTS = dr.shrp2_results_root()
ARCHIVE = dr.output_root()/"shrp2/audits/training_data"/BATCH
QC = CONTROL/"qc"
PRODUCT = ARCHIVE/"products/report/all"/GEN
ACCEPTED = ARCHIVE/"receipts"/GEN/"verified.json"
CANDIDATE = CONTROL/"candidate"
STATUS = CONTROL/"status.json"
GIB = 1 << 30


def files(root, omit=()):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and not p.is_symlink() and str(p.relative_to(root)) not in omit)


def check_one(pair):
    path, info = pair
    require(path.is_file() and path.resolve() == path and entry(path) == info, path)
    return info["bytes"]


def verified(root, table, concurrency, omit):
    require(files(root, omit) == sorted(table), f"unexpected inventory in {root}")
    with ThreadPoolExecutor(concurrency) as pool:
        return sum(pool.map(check_one, [(root/name, v) for name, v in table.items()]))


def verify_qc(concurrency):
    accepted = read(ACCEPTED)
    manifest = PRODUCT/"manifest.json"
    require(accepted["verified"] and entry(manifest) == accepted["manifest"]
            and accepted["package_receipt"] == entry(TARGET/"verified.json"), "QC receipt")
    table = read(manifest)["files"]
    require(verified(PRODUCT, table, concurrency, ["manifest.json"]) == accepted["bytes"]
            and accepted["files"] == len(table), "QC totals")
    return accepted


def package_index(root):
    manifest = read(root/"manifest.json")
    require(manifest["batch"] == BATCH and manifest["generation"] == GEN
            and manifest["identity"] == IDENTITY and manifest["links"] == verify_links(root)
            and {str(p.relative_to(root)) for p in root.rglob("*") if p.is_symlink()} == set(manifest["links"])
            and not (root/"sampling_seeds").exists(), "package identity or references")
    return manifest


def table_from_stages():
    table = {}
    for path in sorted((QC/"stages").rglob("*.json")):
        for name, info in read(path)["files"].items():
            if name.startswith("candidate/"):
                rel = name.removeprefix("candidate/")
                require(rel not in table, name)
                table[rel] = info
    return table


def telemetry():
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_times_percent()
    disk = psutil.disk_io_counters(perdisk=True)
    part = next(p for p in psutil.disk_partitions(all=True) if p.mountpoint == str(mount()))
    device = Path(part.device).name
    stat = disk.get(device)
    return dict(time=timestamp(), available_gib=round(mem.available/GIB), free_gib=round(shutil.disk_usage(CONTROL).free/GIB),
                load=round(os.getloadavg()[0], 1), iowait=cpu.iowait, idle=cpu.idle,
                swap_used=psutil.swap_memory().used, device=device,
                read_bytes=stat.read_bytes if stat else 0, write_bytes=stat.write_bytes if stat else 0)


def mount():
    return next(p for p in TARGET.parents if p.is_mount())


def capacity():
    logical = len(os.sched_getaffinity(0))
    limits = [logical, psutil.cpu_count(logical=False) or logical]
    available = psutil.virtual_memory().available
    group = Path("/sys/fs/cgroup")/Path(Path("/proc/self/cgroup").read_text().split("::")[-1].strip()).as_posix().lstrip("/")
    while group.is_relative_to("/sys/fs/cgroup"):
        if (group/"cpu.max").is_file():
            quota, period = (group/"cpu.max").read_text().split()
            if quota != "max":
                limits.append(int(quota)//int(period))
        if (group/"memory.max").is_file():
            value = (group/"memory.max").read_text().strip()
            if value != "max":
                available = min(available, int(value)-int((group/"memory.current").read_text()))
        group = group.parent
    return max(1, min(limits)-max(4, round(os.getloadavg()[0]))), available


def log(event, **fields):
    line = json.dumps(dict(time=timestamp(), event=event, **fields), ensure_ascii=False, default=str)
    print(line, flush=True)
    with (CONTROL/"execution.jsonl").open("a", encoding="utf-8") as stream:
        print(line, file=stream, flush=True)


def register(stage, code, accepted=None, failure=None, report=None):
    item = index.event("training_data", [BATCH, GEN], BATCH)
    item.update(identity=f"SHRP2 Chicago / training_data / {GEN}",
                conditions="shrp2_interval_v1 · p5_p15、p5_p35、p10_p30 × 30min、1h、2h、day · 日程与拟合 42 · 抽样 42–46",
                runs="未训练、未归档模型结果、未审计模型", code=code, time=timestamp(),
                scope=f"{stage}。复用 {CONFIG['audit_batch']} g03 ← g02。shrp2/training_data/manifest.json")
    if failure:
        item["failure"] = failure
    else:
        item.pop("failure", None)
    if accepted:
        item.update(archive=dict(path=str(PRODUCT.relative_to(dr.output_root())), files=accepted["files"],
                                 receipt=str(ACCEPTED.relative_to(dr.output_root())), sha256=sha(ACCEPTED)))
        item["scope"] += (f"。数据回执 shrp2/training_data/verified.json。QC 清单 {item['archive']['path']}/manifest.json。"
                          f"训练、验证、测试 45360/22680/22680。开始 {accepted['start']}，验收 {accepted['time']}")
    index.update(item, report)
    require(index.describe(item) in (dr.code_root()/index.INDEX).read_text(), "index readback")


class Batch:
    def __init__(self, args, code):
        self.args = args
        self.code = code
        self.state = dict(batch=BATCH, generation=GEN, start=read(CONTROL/"owner.json")["start"], code=code,
                          pid=os.getpid(), run_start=timestamp(), stages={}, phase="starting")
        self.cores, self.memory = capacity()
        self.limit = min(self.cores, args.workers or self.cores, max(1, int(self.memory*.65/(5*GIB))))
        self.hashers = min(32, self.limit)
        self.deps = {}
        self.forced = set()
        self.last = time.monotonic()
        self.io = telemetry()

    def status(self, phase=None, **extra):
        if phase:
            self.state["phase"] = phase
            log("stage", phase=phase, **extra)
        stats = telemetry()
        elapsed = max(.01, time.monotonic()-self.last)
        for k in ("read", "write"):
            field = k+"_bytes"
            stats[k+"_MiB_s"] = round((stats[field]-self.io[field])/elapsed/(1 << 20), 1)
        self.last = time.monotonic()
        self.io = stats
        record(STATUS, dict(**self.state, **extra, resources=stats, heartbeat=timestamp()))
        with (CONTROL/"progress.jsonl").open("a") as stream:
            print(json.dumps(read(STATUS)), file=stream)

    def stage(self, stage, fn, work, deps, *, initial=None):
        self.status(stage, planned=len(work))
        register(f"{stage} 进行中，{len(work)} 项", self.code)
        jobs = []
        for name, args in work:
            identity = stage+"/"+name
            force = self.args.stage == stage and (not self.args.unit or self.args.unit == name)
            if force:
                self.forced.add(identity)
            # A change in the input of a stage propagates through actual output hashes.
            dependencies = {k: self.deps[k] for k in deps(*args)}
            jobs.append((CONTROL, identity, fn, args, dependencies, self.code, force))
        maximum = min(self.limit, len(jobs))
        if stage == "source":
            maximum = min(maximum, max(1, int(self.memory*.65/(16*GIB))))
        info = dict(planned=len(jobs), done=0, reused=0, peak_workers=0, max_rss=0, bytes=0)
        self.state["stages"][stage] = info
        goal = min(initial or maximum, maximum)
        start = time.monotonic()
        pending = {}
        queue = iter(jobs)
        more = True
        if maximum == 1 and len(jobs) == 1:
            self.finish(info, perform(jobs[0]))
            info["peak_workers"] = 1
        else:
            with ProcessPoolExecutor(maximum, mp_context=mp.get_context("fork")) as pool:
                while more or pending:
                    override = CONTROL/"workers.json"
                    if override.exists():
                        goal = max(1, min(maximum, int(read(override).get(stage, goal))))
                    while more and len(pending) < goal:
                        job = next(queue, None)
                        if job is None:
                            more = False
                        else:
                            pending[pool.submit(perform, job)] = job[1]
                    info["peak_workers"] = max(info["peak_workers"], len(pending))
                    done, _ = wait(pending, timeout=8, return_when=FIRST_COMPLETED)
                    for future in done:
                        task = pending.pop(future)
                        try:
                            self.finish(info, future.result())
                        except Exception:
                            log("failure", task=task, traceback=traceback.format_exc())
                            raise
                    if time.monotonic()-self.last > 6 or not done or info["done"] == 1:
                        self.status(running=len(pending), target=goal, tasks=sorted(pending.values()))
                        if self.io["available_gib"] < 100 or self.io["iowait"] > 30:
                            goal = max(1, goal*3//4)
                        elif info["done"] and self.io["iowait"] < 15:
                            goal = min(maximum, goal+max(2, goal//3))
        require(info["done"] == len(jobs), info)
        info["seconds"] = round(time.monotonic()-start, 3)
        self.status(stage+" verified", summary=info)

    def finish(self, info, result):
        name, reused, elapsed, rss = result
        data = receipt(CONTROL, name)
        self.deps[name] = digest(data["files"])
        size = sum(v["bytes"] for v in data["files"].values())
        info["done"] += 1
        info["reused"] += int(reused)
        info["bytes"] += size
        info["max_rss"] = max(info["max_rss"], rss)
        log("unit", task=name, reused=reused, seconds=round(elapsed, 3), bytes=size, rss=rss,
            pid=data["pid"], completed=info["done"])

    def generate(self, sources):
        def unit_jobs():
            return [(key(*u), u) for u in UNITS]
        CANDIDATE.mkdir(exist_ok=True)
        self.deps["inputs"] = digest(sources)
        self.stage("graph", passages.graph, [("all", (sources,))], lambda _: ["inputs"])
        self.stage("source", passages.reconstruct, [(d, (d, sources)) for d in DAYS],
                   lambda d, _: ["graph/all", "inputs"])
        self.stage("shared", windows.shared, [("all", ())], lambda: ["source/"+d for d in DAYS])
        self.stage("draw", passages.draw, [(f"{s}-{d}", (d, s)) for s in SEEDS for d in DAYS],
                   lambda d, s: ["source/"+d])
        self.stage("observe", passages.observe, unit_jobs(),
                   lambda data, s, d: ["source/"+d, f"draw/{s}-{d}", "graph/all"], initial=24)
        self.stage("fit", windows.fit, [(d, (d,)) for d in SPECS],
                   lambda data: ["shared/all"]+["observe/"+key(data, 42, d) for d in SPLITS["train"]])
        self.stage("windows", windows.windows, unit_jobs(),
                   lambda data, s, d: ["fit/"+data, "shared/all", "source/"+d, "observe/"+key(data, s, d)], initial=12)
        summary = reduce_quality(CONTROL)
        self.stage("release", windows.finalize, [(d, (d,)) for d in SPECS],
                   lambda data: ["windows/"+key(data, s, d) for s in SEEDS for d in DAYS])
        require(not self.args.stage or self.forced, "no matching recovery unit")
        for link, dest in links(CANDIDATE):
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(dest, link.parent))
        table = table_from_stages()
        manifest = dict(identity=IDENTITY, code=self.code, batch=BATCH, generation=GEN,
                        files=table, links=verify_links(CANDIDATE), source=digest(sources),
                        bytes=sum(v["bytes"] for v in table.values()), windows=summary["windows"])
        record(CANDIDATE/"manifest.json", manifest)
        require(files(CANDIDATE, ["manifest.json"]) == sorted(table) and package_index(CANDIDATE) == manifest,
                "candidate matrix")
        require(not TARGET.exists() and not TARGET.is_symlink(), "existing release")
        CANDIDATE.rename(TARGET)
        self.status("published, pending verification", files=len(table), bytes=manifest["bytes"])

    def check_package(self, sources):
        manifest = package_index(TARGET)
        require(manifest["source"] == digest(sources), "input identity changed")
        self.status("verify CPU2 files")
        register("四态、辅助通道与共享资源逐单元通过，核验正式目录", self.code)
        total = verified(TARGET, manifest["files"], self.hashers, ["manifest.json", "verified.json"])
        require(total == manifest["bytes"], "package bytes")
        self.status("readback", files=len(manifest["files"]), bytes=total)
        with ProcessPoolExecutor(self.limit, mp_context=mp.get_context("fork")) as pool:
            rows = []
            for row in pool.map(windows.readback, [(TARGET, *u) for u in UNITS]):
                rows.append(row)
                if time.monotonic()-self.last > 8:
                    self.status(read=len(rows))
        require(len(rows) == 480, "reader matrix")
        record(QC/"readback.json", rows)
        ready = dict(status="ready", identity=IDENTITY, code=manifest["code"], batch=BATCH, generation=GEN,
                     bytes=total, files=len(manifest["files"]), links=len(manifest["links"]),
                     manifest_sha256=sha(TARGET/"manifest.json"), readback_sha256=sha(QC/"readback.json"),
                     shared=True, four_state=True, all_sp_c=True, units=len(rows), windows=90720)
        if (TARGET/"verified.json").exists():
            require(read(TARGET/"verified.json") == ready, "package receipt conflict")
        else:
            record(TARGET/"verified.json", ready)
        require(read(TARGET/"verified.json") == ready, "package receipt")
        return ready

    def archive(self, ready):
        self.status("archive", receipt=ready)
        register("正式数据与全部读取通过，核验独立 QC 原件", self.code)
        if not (PRODUCT/"manifest.json").exists():
            require(not PRODUCT.exists(), PRODUCT)
            record(QC/"package_receipt.json", ready)
            record(QC/"run.json", self.state)
            for name in ("execution.jsonl", "progress.jsonl", "owner.json"):
                shutil.copyfile(CONTROL/name, QC/name)
            for path in (CONTROL/"failures").glob("*.json"):
                record(QC/"failures"/path.name, read(path))
            entries = {name: entry(QC/name) for name in files(QC, ["manifest.json"])}
            record(QC/"manifest.json", dict(batch=BATCH, generation=GEN, files=entries,
                   code=self.code, training="not_run", package_manifest=entry(TARGET/"manifest.json")))
            PRODUCT.parent.mkdir(parents=True, exist_ok=True)
            QC.rename(PRODUCT)
        manifest = read(PRODUCT/"manifest.json")
        require(read(PRODUCT/"package_receipt.json") == ready and
                manifest["package_manifest"] == entry(TARGET/"manifest.json"), "QC package binding")
        total = verified(PRODUCT, manifest["files"], self.hashers, ["manifest.json"])
        accepted = dict(verified=True, time=timestamp(), start=self.state["start"], code=manifest["code"],
                        bytes=total, files=len(manifest["files"]), path=str(PRODUCT.relative_to(dr.output_root())),
                        qc="complete", package_receipt=entry(TARGET/"verified.json"),
                        manifest=entry(PRODUCT/"manifest.json"), training="not_run")
        require(not ACCEPTED.exists(), ACCEPTED)
        record(ACCEPTED, accepted)
        require(verify_qc(self.hashers) == accepted, "receipt readback")

    def run(self):
        if not PRODUCT.exists():
            QC.mkdir(exist_ok=True)
            self.status("source verification")
            register("核验输入与 480 单元计划", self.code)
            record(QC/"plan.json", plan())
            sources = passages.verify_sources(self.args.source)
            record(QC/"source_chain.json", sources)
            if TARGET.exists() and self.args.stage:
                # Only this batch's unsealed candidate can return to staging.
                require(not (TARGET/"verified.json").exists() and not CANDIDATE.exists()
                        and package_index(TARGET)["files"] == table_from_stages(), "sealed or foreign data")
                TARGET.rename(CANDIDATE)
                retain(CONTROL, CANDIDATE/"manifest.json")
            if not TARGET.exists():
                self.generate(sources)
            else:
                require(not self.args.stage and package_index(TARGET)["files"] == table_from_stages(), "foreign data")
            ready = self.check_package(sources)
        else:
            require(not self.args.stage and not QC.exists(), "sealed generation")
            ready = read(TARGET/"verified.json")
        if not ACCEPTED.exists():
            self.archive(ready)
        accepted = verify_qc(self.hashers)
        require(ready["manifest_sha256"] == sha(TARGET/"manifest.json"), "manifest conflict")
        register("complete，12 套、60 组、480 单元、90,720 窗，四态、六通道、读回与 CPU2 原件通过，报告待复核",
                 accepted["code"], accepted)
        self.status("complete", receipt=accepted, package=ready)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "status", "run", "resume", "verify", "deliver"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--stage", choices=["graph", "source", "shared", "draw", "observe", "fit", "windows", "release"])
    parser.add_argument("--unit")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(), indent=2))
        return
    if args.command == "status":
        print(json.dumps(read(STATUS) if STATUS.exists() else {"phase": "not started"}, indent=2))
        return
    require(socket.gethostname().split(".")[0] == "cpu2" and dr.code_root() == Path.cwd() and index.ref() == BRANCH
            and dr.data_root() == dr.output_root() and mount() != Path("/") and not TARGET.is_symlink(),
            "verify CPU2 roots, mount and checkout")
    for path in (CONTROL, TARGET, RESULTS, ARCHIVE):
        require(path.resolve() == path and path.is_relative_to(mount()), path)
        dr.assert_not_code_root_output(path)
    require(args.workers is None or args.workers > 0, "positive pool limit")
    if args.command in ("verify", "deliver"):
        accepted = verify_qc(24)
        manifest = package_index(TARGET)
        ready = read(TARGET/"verified.json")
        require(ready["manifest_sha256"] == sha(TARGET/"manifest.json")
                and ready == read(PRODUCT/"package_receipt.json"), "package receipt")
        if args.command == "verify":
            require(verified(TARGET, manifest["files"], 24, ["manifest.json", "verified.json"]) == ready["bytes"],
                    "training file bytes")
        else:
            name = f"analysis/shrp2/{BATCH}/report.md"
            register("complete，12/12 套、60/60 组、480/480 单元、90,720 窗，四态、六通道、正式读回及 CPU2 原件通过",
                     accepted["code"], accepted, report={name: (dr.code_root()/name).read_bytes()})
        print(json.dumps(dict(package=ready, qc=accepted), indent=2))
        return
    require(args.source and args.source.is_absolute() and args.source.resolve() == args.source
            and args.source.stat().st_dev == mount().stat().st_dev, "specify the verified source on CPU2")
    require(os.environ.get("TRAFFICFLOW_BATCH_ID") == BATCH and (not args.unit or args.stage), "batch or unit")
    require(not index.git("status", "--porcelain", "--", "dataset/SHRP2", "data_root.py",
            "dataset/xuancheng26/model_prep/variable_penetration.py"), "commit implementation before execution")
    code = index.head()
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = CONTROL/"owner.json"
        identity = dict(batch=BATCH, generation=GEN, root=str(TARGET), code_root=str(dr.code_root()),
                        source=str(args.source), config=digest(CONFIG), branch=BRANCH)
        if args.command == "run":
            require(not owner.exists() and not TARGET.exists() and not ARCHIVE.exists() and not args.stage
                    and not CANDIDATE.exists() and not QC.exists(), "use resume for an existing batch")
            record(owner, dict(**identity, start=timestamp(), code=code))
        else:
            require(all(read(owner)[k] == v for k, v in identity.items()), "owner mismatch")
        if not TARGET.exists():
            require(shutil.disk_usage(CONTROL).free > 900*GIB and os.statvfs(CONTROL).f_favail > 50000, "capacity")
        RESULTS.mkdir(exist_ok=True)
        require(not any(RESULTS.iterdir()) and RESULTS.stat().st_dev == CONTROL.stat().st_dev, "results reservation")
        batch = Batch(args, code)
        try:
            log("controller", command=sys.argv, code=code, pid=os.getpid(), limits=batch.limit,
                affinity=sorted(os.sched_getaffinity(0)), resources=telemetry(), version=sys.version,
                numpy=windows.np.__version__, pandas=passages.pd.__version__)
            batch.run()
        except BaseException:
            failure = dict(time=timestamp(), code=code, state=batch.state, error=traceback.format_exc())
            record(CONTROL/"failures"/(str(time.time_ns())+".json"), failure)
            batch.status("failed", error=failure["error"])
            register("中断，保留单元回执待恢复", code, failure=failure["error"].splitlines()[-1][:160])
            raise


if __name__ == "__main__":
    main()
