"""Budget by filesystem and phase, counting a shared output/archive only once."""
from collections import defaultdict
from pathlib import Path
import shutil

from data_root import code_root, output_root, sampling_window_root, tmp_root
from MSTT.config import task_spec
from MSTT.data.dataset import validate_state_package
from MSTT.data.mapped_windows import DISK_MARGIN, FIELDS, _fingerprint, _manifest_fresh, cache_root
from MSTT.run_timee_loo_ffn_softmix import GIB, RATE, RESULT_BYTES, TASK
from .common import SEEDS, read, require
from .delivery import git


def mapped(configs):
    ready_bytes = pending_bytes = 0
    cache = cache_root()
    task = task_spec(TASK)
    counts = {}
    seen = set()
    for freq, cfg in configs.items():
        package = validate_state_package(Path(cfg["data_root"]), num_nodes=1406, n_his=12)
        counts[freq] = package["sample_counts"]
        for seed in SEEDS:
            root = sampling_window_root(Path(cfg["sampling_root"]), seed)
            for split, days in package["days"].items():
                if seed != 42 and split == "train":
                    continue
                key = _fingerprint(root, RATE, split, task.input_type, task.target_type, days, 12, 1406, 1)
                if key in seen:
                    continue
                seen.add(key)
                folder = cache/key
                manifest = folder/"manifest.json"
                if manifest.is_file() and _manifest_fresh(read(manifest), root):
                    ready_bytes += sum((folder/f"{k}.npy").stat().st_size for k in FIELDS)
                else:
                    pending_bytes += counts[freq][split]*(1406*(12*6+4)*2*4 + 3*8) + 4096*len(FIELDS)
    return counts, cache, ready_bytes, pending_bytes


def capacity(state, configs=None):
    devices = {}
    def reserve(label, path, size, phases):
        path = path.resolve()
        parent = path
        while not parent.exists():
            parent = parent.parent
        dev = str(parent.stat().st_dev)
        group = devices.setdefault(dev, dict(free=shutil.disk_usage(parent).free, items={}, phases=defaultdict(int)))
        group["items"][label] = dict(path=str(path), additional=size)
        for phase in phases:
            group["phases"][phase] += size

    if configs is not None:
        counts, cache, ready, pending = mapped(configs)
        reserve("mapped", cache, pending, ["training", "audit", "delivery"])
        reserve("cache_margin", cache, DISK_MARGIN if pending else 0, ["training"])
        runs = sum(not Path(j["spec"]["official_run"]).exists() for j in state["jobs"])
        reserve("training_staging", tmp_root(), runs*RESULT_BYTES, ["training"])
        reserve("published", output_root(), runs*RESULT_BYTES, ["training","audit","delivery"])
    else:
        ready = pending = None
        counts = {j["frequency"]:read(Path(j["spec"]["official_run"])/"run_metadata.json")["sample_counts"]
                  for j in state["jobs"]}
        require(counts == state["capacity_start"]["samples"], "published counts differ from preflight")
    cpu2 = Path(state["mount"]["root"])
    reserve("archive", cpu2, 0 if cpu2 == output_root() else len(counts)*RESULT_BYTES, ["delivery"])
    points = 1406*5*sum(c["validation"]+c["test"] for c in counts.values())
    largest = 1406*max(sum(c[k] for c in counts.values())*factor
                       for k, factor in (("train",1),("validation",10),("test",10)))
    reserve("day_blocks", Path(state["scratch"]), largest*800 + 4*GIB, ["audit"])
    reserve("cpu2_evidence", Path(state["audit"]), points*240 + 3*GIB, ["audit","delivery"])
    reserve("reports", code_root(), 12_000_000, ["delivery"])
    reserve("verified_copy", Path(state["audit"]), points*240 + 3*GIB, ["delivery"])
    for group in devices.values():
        group["peak"] = max(group["phases"].values())
    result = dict(samples=counts, existing_mapped=ready, pending_mapped=pending, devices=devices)
    print("softmix capacity (bytes)", result, flush=True)
    require(all(g["peak"] <= g["free"] for g in devices.values()), f"insufficient space by device {devices}")
    return result
