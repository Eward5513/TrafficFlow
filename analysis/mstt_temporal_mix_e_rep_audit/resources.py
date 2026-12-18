"""Mount identity, physical capacity and process admission for the GPU4 batch."""
from collections import defaultdict
import os
from pathlib import Path
import socket
import subprocess
import time
import json

from data_root import code_root, data_root, output_root, tmp_root
from task_runtime import tasks_root
from MSTT.run_temporal_mix_e_stage2 import GIB, selectors
from analysis.mstt_temporal_mix_e_stage2_audit.common import DATA, check, write


def mount(path, *, canonical=False, writable=False):
    real = path.resolve(strict=True)
    source, target, fs, device = subprocess.check_output(
        ["findmnt", "-n", "-r", "-T", str(real), "-o", "SOURCE,TARGET,FSTYPE,MAJ:MIN"], text=True
    ).strip().split()
    check(fs in ("nfs", "nfs4") and ":" in source, f"{real}: expected CPU2 NFS, found {source} {fs}")
    server, export = source.rsplit(":", 1)
    expected, remote = os.environ["TRAFFICFLOW_CPU2_CANONICAL"].rsplit(":", 1)
    check(expected and server == expected and Path(remote).is_absolute(), f"CPU2 identity mismatch {source}")
    location = Path(export) / real.relative_to(target)
    if canonical:
        check(location == Path(remote), f"{real} maps to {server}:{location}, expected {remote}")
    mask = os.R_OK | (os.X_OK if real.is_dir() else 0) | (os.W_OK if writable else 0)
    check(os.access(real, mask), f"permissions {real}")
    stats = os.statvfs(real)
    check(not writable or not stats.f_flag & os.ST_RDONLY, f"read-only {real}")
    return dict(path=str(real), source=source, mount=target, filesystem=fs, device=device,
                server_path=str(location), free=stats.f_bavail*stats.f_frsize, inodes=stats.f_favail)


def paths():
    code = code_root()
    check(socket.gethostname().split(".")[0].lower() == "gpu4" and code.name == "mstt-rep_learning",
          f"GPU4 mstt-rep_learning worktree required, got {code}")
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=code, text=True).strip()
    check(branch == "exp/mstt-rep_learning", f"wrong branch {branch}")
    locks = tmp_root() / "trafficflow/control/gpu_uuid_locks"
    check(locks.is_dir() and os.access(locks, os.W_OK | os.X_OK) and locks.resolve() == locks, locks)
    bulk = Path(os.environ["TRAFFICFLOW_BULK_ROOT"])
    check(bulk == bulk.resolve() and tasks_root() == bulk / "trafficflow/tasks", bulk)
    for root in (bulk, data_root(), output_root(), tmp_root()):
        check(not root.is_relative_to(code), root)
    results = output_root() / "xuancheng26/training_results_3s"
    for tree in (results, data_root()/DATA):
        check(tree.is_dir() and not bulk.is_relative_to(tree) and tree.resolve() == tree, tree)
    for root in (output_root()/".publish-locks", output_root()/".publish-staging",
                 output_root()/".publish-conflicts", results/"datasets"):
        check(root.resolve() == root and (not root.exists() or root.stat().st_dev == output_root().stat().st_dev),
              f"unexpected publication path {root}")
    mounts = dict(data=mount(data_root(), canonical=True), output=mount(output_root(), canonical=True, writable=True),
                  bulk=mount(bulk, writable=True), results=mount(results, writable=True), inputs=mount(data_root()/DATA))
    for name, parent in (("results", "output"), ("inputs", "data")):
        check(mounts[name]["device"] == mounts[parent]["device"], f"nested mount {name}")
    for child in ("trafficflow", "trafficflow/tasks", "trafficflow/audits"):
        location = bulk / child
        if location.exists():
            check(location.resolve() == location and location.stat().st_dev == bulk.stat().st_dev, location)
    return mounts, str(locks)


def capacity(mounts, transfer, *, d80=False):
    sizes = defaultdict(int)
    for record in transfer["files"].values():
        for owner in set(record["owners"]):
            if "/" not in owner:
                sizes[owner] += record["size"]
    mapped = transfer["mapped_bytes_estimate"]
    # Include temporary and published trees simultaneously, both selectors, replay arrays and report staging.
    runs, replay = (4, 4) if d80 else (8, 20)
    budgets = dict(bulk=mapped + (runs*8 + replay*4 + 40)*GIB, output=runs*8*GIB)
    devices = defaultdict(int)
    for key, amount in budgets.items():
        devices[mounts[key]["device"]] += amount
    for key in budgets:
        entry = mounts[key]
        required = devices[entry["device"]] + 20*GIB
        check(entry["free"] >= required and entry["inodes"] >= 50000, f"need {required} bytes, 50000 inodes: {entry}")
    return dict(mounts=mounts, input_bytes=sizes, mapped_bytes=mapped, mapped_per_frequency=mapped//4,
                bytes_by_device=devices,
                budgets=budgets, margin_bytes=20*GIB)


def cpu_budget():
    cpus = len(os.sched_getaffinity(0))
    node = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    for p in (node, *node.parents):
        if (p / "cpu.max").is_file():
            quota, period = (p / "cpu.max").read_text().split()
            if quota != "max":
                cpus = min(cpus, int(quota)//int(period))
    return min(112, max(0, cpus - min(16, max(1, cpus//8))))


def plan(*, d80=False):
    budget = cpu_budget()
    check(budget >= 3, "insufficient CPU budget")
    stages = {}
    limits = dict(train=(4, 12), prepare=(1, 8), static=(8, 8), prediction=(8, 12),
                  gpu=(4, 8), report=(1, 6)) if d80 else dict(
        train=(8, 12), prepare=(1, 8), static=(20, 5), prediction=(12, 8), gpu=(16, 6), report=(1, 6))
    for name, (limit, threads) in limits.items():
        count = min(threads, budget-1)
        stages[name] = [min(limit, (budget-1)//count), count]
    reductions = {name: "CPU affinity / cgroup budget" for name in limits if tuple(stages[name]) != limits[name]}
    return dict(budget=budget, reductions=reductions, affinity=sorted(os.sched_getaffinity(0)), stages=stages,
                preflight=[2, 1], controller_threads=1, interop=1, dataloader_workers=0,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def admission(control, stage, count, active, limit):
    from MSTT.run_time_decomposition import mem_available, cgroup_ancestors
    from MSTT.queue_logic import tightest_remaining

    ram, constraint = tightest_remaining(mem_available(), cgroup_ancestors())
    io = Path("/proc/pressure/io")
    pressure = float(io.read_text().splitlines()[-1].split()[1].split("=")[1]) if io.exists() else 0
    reserve = {"train": 12, "prepare": 12, "static": 5, "prediction": 8, "gpu": 6}[stage]*GIB
    cpu_cap = (cpu_budget()-1)//count
    memory_cap = max(0, (ram-4*GIB)//reserve)
    cap = min(cpu_cap, memory_cap)
    cap = min(cap, limit)
    reasons = [name for name, slots in (("CPU", cpu_cap), ("RAM", memory_cap)) if slots < limit]
    if pressure > 10:
        cap = min(cap, 1)
        reasons.append("I/O pressure")
    now = time.time()
    path = control / "resources.json"
    signature = (stage, cap, tuple(reasons))
    if signature != getattr(admission, "last", None) or now - path.stat().st_mtime >= 14:
        admission.last = signature
        vm = {k: int(v) for k, v in (line.split() for line in Path("/proc/vmstat").read_text().splitlines())
              if k in ("pswpin", "pswpout", "oom_kill")}
        mountstats = Path("/proc/self/mountstats")
        nfs = []
        if mountstats.exists():
            nfs = [s.strip() for s in mountstats.read_text().splitlines()
                   if s.strip().startswith(("bytes:", "READ:", "WRITE:"))]
        rec = dict(time=now, stage=stage, active=active, limit=cap, reductions=reasons,
                   threads=count, ram=ram, constraint=constraint,
                   io_full_avg10=pressure, nfs_counters=nfs, vm=vm)
        write(path, rec)
        with (control / "resources.jsonl").open("a") as stream:
            stream.write(json.dumps(rec) + "\n")
    return cap


def authorized(cards, requested):
    indices = selectors(cards, requested)
    check(indices, "empty CUDA_VISIBLE_DEVICES / --gpus intersection")
    return indices
