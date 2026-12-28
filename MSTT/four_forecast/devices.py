"""One admission policy for the whole campaign, including restarts and replay. MiB throughout."""
import contextlib
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET

from experiment_archive import read, record, require
from .plan import control, work

RETRY = 75
INFERENCE = {"base", "replay", "cache", "test"}
GPU = INFERENCE | {"train", "open", "finish"}


def sample(only=None):
    cmd = ["nvidia-smi", "-q", "-x"]
    if only:
        cmd.extend(["-i",only])
    root = ET.fromstring(subprocess.check_output(cmd, timeout=10))
    result = {}
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    for gpu in root.findall("gpu"):
        uid = gpu.findtext("uuid")
        require(uid == "GPU-"+str(uuid.UUID(uid[4:])) and uid not in result, uid)
        index = gpu.findtext("minor_number")
        row = dict(index=index, time=time.time(), model=gpu.findtext("product_name"),
                   mode=gpu.findtext("compute_mode"), valid=False, processes={}, age={})
        result[uid] = row
        try:
            for k in ("free","total","reserved","used"):
                row[k] = int(gpu.findtext("fb_memory_usage/"+k).split()[0])
            row["util"] = int(gpu.findtext("utilization/gpu_util").split()[0])
            processes = gpu.find("processes")
            if processes is None or (processes.text or "").strip() == "N/A":
                continue
            for p in processes.findall("process_info"):
                pid = str(int(p.findtext("pid")))
                ticks = int(Path("/proc", pid, "stat").read_text().rsplit(")",1)[1].split()[19])
                row["age"][pid] = uptime-ticks/os.sysconf("SC_CLK_TCK")
                row["processes"][pid] = int(p.findtext("used_memory").split()[0])
            row["valid"] = (row["mode"] == "Default" and 0 <= row["util"] <= 100 and row["free"] >= 0
                            and abs(row["total"]-row["free"]-row["reserved"]-row["used"]) <= 32
                            and os.access("/dev/nvidia"+index, os.R_OK | os.W_OK))
        except (ValueError, AttributeError, IndexError, FileNotFoundError, PermissionError, TypeError) as exc:
            row["error"] = str(exc)
    require(result and (not only or list(result) == [only]), "unexpected device enumeration")
    return result


def authorized():
    rows = sample()
    for var in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","SLURM_JOB_GPUS"):
        value = os.environ.get(var)
        if value is not None and value != "all":
            allowed = value.split(",")
            rows = {k:r for k,r in rows.items() if k in allowed or r["index"] in allowed}
    require(rows and any(r["valid"] for r in rows.values()), "no authorized GPU telemetry")
    return {k:r["index"] for k,r in rows.items()}


def log(plan, **entry):
    path = work(plan["batch"])/"admission.jsonl"
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(dict(time=time.time(), **entry))+"\n")


def budget(plan, stage, model):
    # All reconstruction passes run four fp32 roles sequentially at 32. The native training
    # references have identical attention, monitoring, optimizer and larger six-channel embeddings.
    path = control(plan["batch"])/"peaks"
    evidence = [read(p) for p in path.glob("*.json")]
    evidence = [r for r in evidence if r["model"] == model and r["driver_self"] > 0]
    family = INFERENCE if stage in INFERENCE else GPU-INFERENCE
    same = [r for r in evidence if r["stage"] in family]
    historical = [j["reserved"] for j in plan["jobs"].values() if j["device"] == model]
    if stage in INFERENCE:
        historical = []
    observed = max([0]+[r["driver_self"] for r in same])
    overhead = max([1536]+[r["driver_self"]-r["reserved"] for r in evidence])
    reserved = max([0]+historical+[r["reserved"] for r in same])
    worst = max(observed, reserved+overhead)
    return dict(peak=max(10240 if stage in INFERENCE else 12800, math.ceil(worst*1.25)+768),
                comparable=len(same), reserved=reserved, driver=observed, overhead=overhead,
                calibrated=bool(same or (historical and evidence)))


def decision(plan, stage, series, prior=None, *, estimate=None):
    now = series[-1]
    if not all(r["valid"] for r in series):
        return dict(ok=False, reason="unavailable counters, permission or compute mode")
    pids = sorted(now["processes"])
    free = min(r["free"] for r in series)
    util = sum(r["util"] for r in series)/len(series)
    empty = all(not r["processes"] and r["used"] < 512 and r["util"] < 5 for r in series)
    b = budget(plan,stage,now["model"]) if estimate is None else estimate
    change = [now["processes"][p]-series[0]["processes"].get(p,0) for p in pids]
    growth = max([0,series[0]["free"]-free,*change])
    reserve = 0 if empty else max(3584,len(pids)*1024, math.ceil(now["used"]*.4),growth*8)
    need = b["peak"] + reserve + 2048
    reason = ""
    if (any(sorted(r["processes"]) != pids or r["model"] != now["model"] for r in series)
            or prior and (pids != prior["pids"] or prior["free"]-free > 192 or prior["model"] != now["model"])):
        reason = "changed processes or device"
    elif not empty and (not pids or not b["calibrated"] or min(now["age"].values()) < 120):
        reason = "no comparable peak or recent process"
    elif not empty and (util >= 55 or max(r["util"] for r in series)>=90 or
                        max(r["util"] for r in series)-min(r["util"] for r in series)>55):
        reason = "busy or unstable load"
    elif growth > 192 or any(all(r["processes"][p] < s["processes"][p]
                                  for r,s in zip(series,series[1:])) for p in pids):
        reason = "growing memory"
    elif any(r["used"]-sum(r["processes"].values()) > 512 for r in series) or free < need:
        reason = "unattributed memory or insufficient headroom"
    return dict(ok=not reason, reason=reason or ("empty" if empty else "stable sharing"),
                shared=not empty, model=now["model"], free=free, utilization=util, pids=pids, growth=growth,
                reserve=reserve, margin=2048, required=need, **b)


def scan(plan, stage, active, only=None, prior=None):
    rounds = []
    for _ in range(4 if only else 6):
        if rounds:
            time.sleep(.65 if only else 1)
        rounds.append(sample(only))
    ready = {}
    for uid in ([only] if only else plan["devices"]):
        if uid in active and not only:
            continue
        series = [r[uid] for r in rounds]
        require(all(r["index"] == plan["devices"][uid] for r in series), uid)
        d = decision(plan,stage,series,prior)
        log(plan, stage=stage, uuid=uid, locked=bool(only), samples=series, decision=d)
        if d["ok"]:
            ready[uid] = d
    return sorted(ready.items(), key=lambda x:(x[1]["shared"],round(x[1]["utilization"]/3),-x[1]["free"]))


@contextlib.contextmanager
def watch(plan, item, state, *, logger=log):
    import torch

    uid = item["uuid"]
    own_pid = str(os.getpid())
    stop = threading.Event()
    policy = item["policy"]
    peak = dict(stage=item["stage"], model=policy["model"], uuid=uid, driver_self=0, reserved=0,
                driver_used=0, free=policy["free"], shared_samples=0, samples=0)
    def retreat(reason, row):
        record(state/"retreat.json", dict(reason=reason, last=row, peak=peak.copy(), at=time.time()))
        os._exit(RETRY)

    def poll():
        previous = {}
        errors = 0
        while not stop.wait(2):
            try:
                row = sample(uid)[uid]
                if not row["valid"]:
                    raise RuntimeError(str(row))
                errors = 0
            except Exception as exc:
                errors += 1
                if errors >= 2:
                    retreat("telemetry unavailable",str(exc))
                continue
            own = row["processes"].get(own_pid, 0)
            other = {p:v for p,v in row["processes"].items() if p != own_pid}
            peak.update(driver_self=max(peak["driver_self"],own), driver_used=max(peak["driver_used"],row["used"]),
                        free=min(peak["free"],row["free"]), samples=peak["samples"]+1,
                        shared_samples=peak["shared_samples"]+int(bool(other)))
            growth = sum(max(0,v-previous.get(p,v)) for p,v in other.items())
            remaining = max(0, max(policy["peak"],peak["driver_self"]*1.20+512)-own)
            headroom = row["free"]-remaining-2048
            if other or row["used"]-own > 512:
                headroom -= max(3072,1024*len(other),sum(other.values())*.35,4*growth)
            if headroom < 0:
                retreat("insufficient remaining budget",row)
            if previous.keys() != other.keys() or growth > 128 or peak["samples"]%15 == 1:
                record(state/"driver.json",dict(**peak, last=row, headroom=headroom))
                logger(plan, attempt=item["attempt"], previous=previous, current=row, headroom=headroom, peaks=peak)
            previous = other

    def checked_poll():
        try:
            poll()
        except BaseException as exc:
            try:
                retreat("monitor failure",str(exc))
            finally:
                os._exit(RETRY)

    thread = threading.Thread(target=checked_poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        peak["reserved"] = math.ceil(torch.cuda.max_memory_reserved()/2**20)
        peak["allocated"] = math.ceil(torch.cuda.max_memory_allocated()/2**20)
        record(state/"peak.json",peak)
