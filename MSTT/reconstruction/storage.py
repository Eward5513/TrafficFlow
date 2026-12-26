"""Remaining, uncompressed storage by filesystem. Only inspect metadata and byte counts."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil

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
