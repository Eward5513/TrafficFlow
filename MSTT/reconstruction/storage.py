"""Remaining, uncompressed storage by filesystem. Only inspect metadata and byte counts."""
from __future__ import annotations

from collections import Counter
import os
import re
from pathlib import Path
import shutil
import time

import numpy as np

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from MSTT.data import mapped_windows
from . import data, roles
from .protocol import control, product

MIB = 1 << 20
FP32, FP64, INDEX = (np.dtype(t).itemsize for t in (np.float32, np.float64, np.int64))
MODEL = 699464 * FP32


def panel_bytes(case, info):
    """Bytes per full day, excluding container headers and small JSON sidecars."""
    windows = info["windows"]
    points = windows * len(info["edges"])
    states = len(info["outputs"])
    axes = windows * 2 * INDEX
    base = points * (1 + 2*len(case["jobs"])) * states * FP32
    families = {v.split("_")[0] for v in case["variants"]}
    # Each family saves P, single, Q and two increments. NPZ writes each endpoint again.
    extra = points * (len(families)*(3*states+2) + len(case["variants"])*states) * FP64
    return dict(base=base+axes, replay=base+extra+axes, predictions=base+extra+axes,
                targets=points*states*FP32+axes)


def _cache_bytes(case, info, seen):
    size = 0
    spec = dr.resolve_xuancheng_dataset(dataset_id=case["dataset_id"])
    for split, days in info["days"].items():
        seeds = [case["train_sampling_seed"]] if split=="train" else case[split+"_sampling_seeds"]
        for seed in seeds:
            root = dr.sampling_window_root(spec["sampling_root"], seed)
            key = mapped_windows._fingerprint(root,case["observation_key"],split,"all_sp_c","all",
                                              days,info["history"],len(info["edges"]),1)
            if key in seen:
                continue
            seen.add(key)
            manifest = mapped_windows.cache_root()/key/"manifest.json"
            if manifest.is_file() and mapped_windows._manifest_fresh(ar.read(manifest), root):
                continue
            width = info["history"]*len(info["inputs"]) + len(info["outputs"])
            size += info["counts"][split] * (len(info["edges"])*2*width*FP32 + 3*INDEX)
    return size


def _training(case, info, job, finished):
    root = roles.work(job)
    existing = Counter()
    for path in root.rglob("*"):
        if path.is_file():
            parts = path.relative_to(root).parts
            kind = ("monitor" if parts[0]=="monitoring" else
                    "native" if "_capture" in parts or "predictions" in parts else "training")
            existing[kind] += path.stat().st_size
    if finished:
        return {}, sum(existing.values())
    winners = 2
    if (root/"selection.json").exists():
        w = ar.read(root/"selection.json")["winners"]
        winners = 1 if w["I"]["index"] == w["J"]["index"] else 2
    samples = sum(info["counts"][s]*len(case[s+"_sampling_seeds"]) for s in ("validation","test"))
    # Each winner retains both captures and installed per-seed archives of five FP32 four-state arrays.
    native = 2*winners*samples*(5*len(info["outputs"])*len(info["edges"])*FP32 + 4*INDEX)
    # Three checkpoints include AdamW moments. Allow for logs, histories and monitoring growth.
    estimates = dict(native=native, training=9*MODEL+32*MIB, monitor=256*MIB)
    remaining = {k:max(0, v-existing[k]) for k,v in estimates.items()}
    return remaining, sum(remaining.values())+sum(existing.values())


def check(plan):
    if "storage" in plan:
        return preflight(plan)
    cpu, output, scratch = ar.cpu_root(), dr.output_root(), rt.tasks_root()
    paths = {stage:product(plan,stage) for stage in ("seal","validation","test")}
    local, joint, official = Counter(), Counter(), Counter()
    seen = set()
    state = control(plan["batch"])
    for name,case in plan["cases"].items():
        info = ar.read(paths["validation"]/name/"data.json")
        sizes = panel_bytes(case,info)
        for split, modes in (("validation",("base","replay","targets")), ("test",("predictions","targets"))):
            folder = paths[split]/name
            for key in data.panel(case,info,split):
                for mode in modes:
                    path = folder/mode/(key["name"]+".npz")
                    if not (path.is_file() and path.with_suffix(".json").is_file()):
                        joint[split+"_"+mode] += sizes[mode]+32768
            if not (folder/"scores.json").is_file():
                joint["reports_and_metadata"] += 8*MIB
        bundle = paths["seal"]/name
        if not (bundle/"manifest.json").is_file():
            joint["package"] += 8*MIB
            if not (bundle/"graph.npz").is_file():
                joint["package"] += Path(data.parent(case)["graph_path"]).stat().st_size
            joint["package"] += sum(MODEL+MIB for r in case["jobs"] if not (bundle/(r+".pt")).exists())
        needs_cache = False
        for role,job in case["jobs"].items():
            if not job["train"]:
                continue
            finished = (state/"done"/f"finish_{name}_{role}.json").exists()
            needs_cache |= not finished
            remaining, total = _training(case,info,job,finished)
            local.update(remaining)
            if not (output/job["result_rel"]).is_dir():
                official["publish"] += total
            if output.resolve() != cpu and not (cpu/job["result_rel"]).is_dir():
                joint["training_archive"] += total
        if needs_cache:
            local["mapped_windows"] += _cache_bytes(case,info,seen)
    if not (paths["test"]/"REPORT.md").exists():
        joint["reports_and_metadata"] += 32*MIB
    devices = {}
    for root, costs in ((cpu,joint),(output,official),(scratch,local)):
        if not sum(costs.values()):
            continue
        while not root.exists():
            root = root.parent
        dev = devices.setdefault(root.stat().st_dev, dict(root=str(root), free=shutil.disk_usage(root).free,
                                                        remaining=Counter()))
        dev["remaining"].update(costs)
    for dev in devices.values():
        costs = dev["remaining"]
        total = sum(costs.values())
        dev["margin"] = max(total//10, 64*MIB, mapped_windows.DISK_MARGIN if costs["mapped_windows"] else 0)
        dev["required"] = total + dev["margin"]
    ar.record(state/"space.json",list(devices.values()))
    for dev in devices.values():
        ar.require(dev["free"] >= dev["required"], f"insufficient storage (bytes): {dev}")


# The private workspace has a single controller. Each reservation is made in
# dispatch.json before a worker receives the keys it is allowed to build.
GIB = 1024*MIB
TRAIN_BYTES = 768*MIB
POINTS = 1406*277
NATIVE = 4*45*(POINTS*5*4*FP32+277*4*INDEX) + TRAIN_BYTES
JOINT = POINTS*(20*448+25*304)+128*MIB
_TICKETS = {}


def tickets(plan,job):
    stage = job["stage"]
    if stage not in ("train","finish"):
        return {}
    case = plan["cases"][job["case"]]
    cache = (plan["batch"],case["key"],stage)
    if cache not in _TICKETS:
        from .panels import metadata
        info = metadata(plan,case)
        spec = dr.resolve_xuancheng_dataset(dataset_id=case["dataset_id"])
        result = {}
        for split in (("train","validation") if stage=="train" else ("train","validation","test")):
            seeds = [case["train_sampling_seed"]] if split=="train" else case[split+"_sampling_seeds"]
            for seed in seeds:
                root = dr.sampling_window_root(spec["sampling_root"],seed)/case["observation_key"]/split
                files = [info["files"][f"{split}_{seed}_{d}"] for d in info["days"][split]]
                signature = [str(root),files,info["node_sha"],info["normalization_sha"],info["extra_sha"],
                             info["inputs"],info["outputs"],info["history"],mapped_windows.SCHEMA]
                if "setting" in case:
                    signature.extend([case["dataset_id"],case["setting"],info["version"],info["definition_sha"],
                                      info["target_sha"],info["windows"],info["days"][split]])
                key = ar.identifier(signature)
                result[str(root)] = dict(key=key,bytes=info["counts"][split]*(1406*76*8+24)+MIB)
        _TICKETS[cache] = result
    return _TICKETS[cache]


def _size(folder):
    from .transfer import LOCAL_TREE_LOCK
    total = 0
    with LOCAL_TREE_LOCK:
        for path, _, names in os.walk(folder):
            for name in names:
                try:
                    total += (Path(path)/name).stat().st_blocks * 512
                except FileNotFoundError:
                    pass
    return total


def reclaim(keep):
    """Remove only private, unleased arrays. Partial builds use the same key lock."""
    from .scheduler import lease
    from .transfer import private_tree
    cache = mapped_windows.cache_root()
    ar.require(cache==rt.private_batch()/"tasks/mstt_mapped_windows/window_cache",cache)
    if not cache.exists():
        return
    allowed = {"manifest.json",*(f+".npy" for f in mapped_windows.FIELDS)}
    def modified(p):
        try:
            return p.stat().st_mtime_ns
        except FileNotFoundError:
            return 0
    for folder in sorted(cache.iterdir(),key=modified):
        if not re.fullmatch(r"[a-f0-9]{64}(?:\.partial-\d+)?",folder.name):
            continue
        key = folder.name[:64]
        if key in keep and key==folder.name:
            continue
        writer = lease(cache/(key+".build"))
        if not writer:
            continue
        with writer:
            reader = lease(cache/(key+".readers"))
            if not reader:
                continue
            with reader:
                if folder.exists():
                    entries = private_tree(folder,allow_empty=True)
                    ar.require(entries.keys()<=allowed and folder.parent==cache, "unknown cache members")
                    for name in entries:
                        ar.safe(folder,name).unlink()
                    folder.rmdir()


def _device(path,prior,used,remaining,margin):
    stat = os.statvfs(path)
    free = stat.f_bavail * stat.f_frsize
    return dict(path=str(path),device=path.stat().st_dev,free=free,inodes=stat.f_favail,
                minimum_free=min(prior.get("minimum_free",free),free),used=used,
                peak=max(prior.get("peak",0),used),remaining=remaining,margin=margin,
                required=sum(remaining.values())+margin,
                quota="statvfs available to caller, no separate quota utility" if not shutil.which("quota")
                      else "statvfs available to caller")


def rolling(plan,active,*,evict=False,probe=False):
    from .workspace import check as check_mount
    check_mount(plan)
    state = control(plan["batch"])
    path = state/"space.json"
    prior = ar.read(path) if path.exists() else {}
    work = rt.private_batch()
    cache = mapped_windows.cache_root()
    reserved, refs = {}, Counter()
    active_runs = []
    for task in active:
        for item in tickets(plan,task).values():
            reserved[item["key"]] = item["bytes"]
            refs[item["key"]] += 1
        if task["stage"]=="train":
            active_runs.append(plan["cases"][task["case"]]["jobs"][task["role"]])
    if evict:
        reclaim(set(reserved))
    local = Counter(runtime_and_logs=max(256*MIB,2*GIB-_size(work/"runtime")-_size(state)))
    for k,size in reserved.items():
        installed = _size(cache/k)
        # The partial files are part of the same reservation. Never deduct
        # unallocated holes in a newly sized mmap from the outstanding bytes.
        parts = [_size(p) for p in cache.glob(k+".partial-*")]
        local["windows"] += max(0,size-installed-max(parts,default=0))
    for job in active_runs:
        used = _size(roles.work(job))
        local["training"] += max(TRAIN_BYTES-used,128*MIB,used//3)
    if probe:
        local.update(first_job=TRAIN_BYTES, first_window_set=10*GIB)
    releases = [ar.read(p) for p in (state/"released").glob("*.json")]
    publications = [ar.read(p) for p in (state/"published").glob("*.json")]
    transferred = sum(row["bytes"] for row in releases)
    published = sum(row["bytes"] for row in publications)
    # CPU2 stages by rename. Count the private finalization copy once per
    # outstanding role, with headroom for the concurrent capture writers.
    counts = plan["counts"]
    remote = Counter(snapshots=(counts["train"]-len(releases))*TRAIN_BYTES,
                     native=(counts["finish"]-len(publications))*NATIVE,
                     joint=counts["fit"]*JOINT,logs=4*GIB, concurrent_writes=len(active)*256*MIB)
    evidence = transferred+published
    for stage in ("seal","validation","test"):
        marker = state/(stage+"_archive.json")
        if marker.exists():
            count = ar.read(marker)["bytes"]
            evidence += count
            remote["joint"] = max(0,remote["joint"]-count)
    local_dev = _device(work,prior.get("local",{}),_size(work),local,mapped_windows.DISK_MARGIN)
    cpu_dev = _device(ar.cpu_root(),prior.get("cpu2",{}),evidence,remote,max(16*GIB,sum(remote.values())//10))
    valid = all(d["free"]>=d["required"] and d["inodes"]>4096 for d in (local_dev,cpu_dev))
    pending = len(list((state/"pending").glob("*.json")))-len(releases)
    readers = Counter()
    for task in active:
        if task.get("attempt"):
            marker = state/"workers"/task["attempt"]/"readers.json"
            if marker.exists():
                readers.update(ar.read(marker))
    row = dict(time=time.time(),local=local_dev,cpu2=cpu_dev,reservations=refs,readers=readers,released_bytes=transferred,
               released=len(releases),pending=pending,published=len(publications),safe=valid)
    ar.record(path,row)
    return row


def preflight(plan):
    import subprocess
    work = rt.private_batch()
    if shutil.which("quota"):
        subprocess.run(["quota","-s"],timeout=30,check=False)
    row = rolling(plan,[],evict=True,probe=not (control(plan["batch"])/"exposed.json").exists())
    print("space",row,flush=True)
    ar.require(row["safe"], f"insufficient space for first working set {work}: {row}")
    return row
