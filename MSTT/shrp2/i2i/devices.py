"""GPU4 admission and retreat adapted from four_forecast at aeec24f6. Units are MiB."""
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
from .protocol import BATCH, journal

RETRY = 75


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
                   mode=gpu.findtext("compute_mode"), valid=False, processes={}, ticks={}, age={})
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
                row["ticks"][pid] = ticks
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
    order = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],
                                    text=True, timeout=10)
    indices = {u.strip(): i.strip() for i,u in (line.split(",") for line in order.splitlines())}
    require(indices == {k:r["index"] for k,r in rows.items()}, "physical index / minor mapping")
    for var in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","SLURM_JOB_GPUS"):
        value = os.environ.get(var)
        if value is not None and value != "all":
            allowed = value.split(",")
            rows = {k:r for k,r in rows.items() if k in allowed or r["index"] in allowed}
    require(rows and any(r["valid"] for r in rows.values()), "no authorized GPU telemetry")
    return {k:r["index"] for k,r in rows.items() if os.access("/dev/nvidia"+r["index"], os.R_OK | os.W_OK)}



def log(path, **entry):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(time=time.time(), batch=BATCH, **entry))+"\n")


def signature(job, model):
    extra = dict(checkpoint_residuals=True, allocator="expandable_segments:True") if job["model_name"]=="MSTT" else {}
    return dict(**extra, model=model, family=job["model_name"], roads=job["num_nodes"], traffic=job["input_channels"],
                outputs=job["target_channels"], precision=job["precision"], train=job["batch_size"],
                micro=job.get("train_microbatch",job["batch_size"]), evaluation=job["eval_microbatch"],
                spatial=job.get("spatial_chunk_size"), query=job.get("global_query_chunk"),
                monitor=job.get("monitor_level",0), stages=["train","validation","checkpoint","reload","test","finish"])


def budget(job, model, peaks):
    sig = signature(job, model)
    same = [r for r in peaks if r["signature"] == sig and r["driver_self"] > 0 and r["empty"] and
            (set(sig["stages"]) <= r["stages"].keys() or
             (sig["family"]=="staeformer" and r.get("completed_epochs",0)>=2
              and {"train","validation","checkpoint"} <= r["stages"].keys()))]
    reserved = max([0]+[r["reserved"] for r in same])
    observed = max([0]+[r["driver_self"] for r in same])
    overhead = max([1536]+[r["driver_self"]-r["reserved"] for r in same])
    floor = {"MSTT":12800, "staeformer":12800, "stid":4096}[sig["family"]]
    peak = max(floor, math.ceil(max(observed, reserved+overhead)*1.25)+768)
    # Unknown shapes only start on empty cards. A conservative initial budget protects other jobs.
    if not same:
        peak = 8192 if sig["family"] == "stid" else 21504
    return dict(peak=peak, calibrated=bool(same), signature=sig, driver=observed, reserved=reserved,
                references=[r["token"] for r in same], overhead=overhead,
                measured={r["token"]:r["stages"] for r in same})


def decision(series, b, prior=None):
    now = series[-1]
    if not all(r["valid"] for r in series):
        return dict(ok=False, reason="unavailable counters, permission or compute mode")
    pids = sorted(now["processes"])
    free = min(r["free"] for r in series)
    util = sum(r["util"] for r in series)/len(series)
    empty = all(not r["processes"] and r["used"] < 512 and r["util"] < 5 for r in series)
    change = [now["processes"][p]-series[0]["processes"].get(p,0) for p in pids]
    growth = max([0,series[0]["free"]-free,*change])
    reserve = 0 if empty else max(3584,len(pids)*1024, math.ceil(now["used"]*.4),growth*8)
    need = b["peak"] + reserve + 2048
    reason = ""
    if (any(r["ticks"] != now["ticks"] or r["model"] != now["model"] for r in series)
            or prior and (now["ticks"] != prior["ticks"] or prior["free"]-free > 192 or prior["model"] != now["model"])):
        reason = "changed processes or device"
    elif not empty and (not pids or not b["calibrated"] or min(now["age"].values()) < 120):
        reason = "no comparable peak or recent process"
    elif not empty and (util >= 55 or max(r["util"] for r in series)>=90 or
                        max(r["util"] for r in series)-min(r["util"] for r in series)>55):
        reason = "busy or unstable load"
    elif prior and prior["shared"] != (not empty):
        reason = "changed admission class"
    elif growth > 192 or any(all(r["processes"][p] < s["processes"][p]
                                  for r,s in zip(series,series[1:])) for p in pids):
        reason = "growing memory"
    elif any(r["used"]-sum(r["processes"].values()) > 512 for r in series) or free < need:
        reason = "unattributed memory or insufficient headroom"
    return dict(ok=not reason, reason=reason or ("empty" if empty else "stable sharing"),
                shared=not empty, ticks=now["ticks"], model=now["model"], free=free, utilization=util, pids=pids, growth=growth,
                reserve=reserve, margin=2048, required=need, **b)



def series(plan, only=None):
    rows = []
    for _ in range(4 if only else 6):
        if rows:
            time.sleep(.65 if only else 1)
        batch = sample(only)
        for uid in ([only] if only else plan["devices"]):
            require(batch[uid]["index"] == plan["devices"][uid], uid)
        rows.append(batch)
    return rows


def recheck(plan, job, uid, prior, phase, token=None):
    rows = [r[uid] for r in series(plan,uid)]
    b = budget(job,rows[-1]["model"],peaks())
    d = decision(rows,b,prior)
    dest = journal()/token if token else journal()
    log(dest/"admission.jsonl", phase=phase, run=job["run_id"], token=token, uuid=uid, samples=rows, decision=d)
    require(all(r["valid"] for r in rows), ("invalid locked telemetry",rows))
    return d


def baseline_epoch_peak(folder, attempt):
    """Use actual empty-card training plus full five-draw validation, as in downstream_h1.

    The baseline's strict reload is from CPU. Both final draws run the identical
    no-grad model and evaluation microbatch as validation. Additional prediction
    storage is on CPU. This equivalence does not cover TimeE's extra monitoring.
    """
    path = folder/"phases.jsonl"
    if not path.exists() or not (folder/"start.json").exists():
        return None
    start = read(folder/"start.json")
    admission = read(folder/"admission.json")
    sig = admission["signature"]
    require(start["worker"]==attempt["worker"] and start["uuid"]==attempt["uuid"]
            and start["token"]==attempt["token"] and admission["ok"]
            and sig==attempt["policy"]["signature"], "calibration identity")
    if admission["shared"] or sig["family"]!="staeformer":
        return None
    # Each boundary logs the high water for the preceding phase. Ignore a
    # trailing append and any epoch without all three committed boundaries.
    rows = [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1]]
    complete, phases = [], {}
    for before, after in zip(rows,rows[1:]):
        require(before["batch"]==after["batch"]==BATCH,"wrong calibration batch")
        if before["stage"]=="train":
            phases = {}
        if before["stage"] not in ("train","validation","checkpoint"):
            break
        v = after["cumulative"]
        if v["epoch"] != before["epoch"]:
            break
        phases[before["stage"]] = v
        if before["stage"]=="checkpoint" and len(phases)==3 and len({v["epoch"] for v in phases.values()})==1:
            complete.append(phases)
    if len(complete)<2:
        return None
    stages = {k:{col:max(r[k].get(col,0) for r in complete) for col in ("driver","reserved","allocated","epoch")}
              for k in ("train","validation","checkpoint")}
    if not all(stages[k]["driver"]>0 for k in ("train","validation")):
        return None
    return dict(token=attempt["token"],signature=sig,empty=True,completed_epochs=len(complete),stages=stages,
                driver_self=max(v["driver"] for v in stages.values()),reserved=max(v["reserved"] for v in stages.values()))


def peaks():
    root = journal()
    result = [read(f) for f in sorted((root/"peaks").glob("*.json"))]
    for task in read(root/"state.json")["tasks"].values():
        if task["phase"]!="running":
            continue
        a = task["attempts"][-1]
        if a["policy"]["signature"]["family"]=="staeformer" and not a["policy"]["shared"]:
            peak = baseline_epoch_peak(root/a["token"],a)
            if peak:
                result.append(peak)
    return result


def candidates(plan, todo, active):
    rounds = series(plan)
    evidence = peaks()
    choices = []
    for uid in plan["devices"]:
        if uid in active:
            continue
        rows = [r[uid] for r in rounds]
        answers = {}
        for j in todo:
            family = j["model_name"]
            if family not in answers:
                answers[family] = decision(rows,budget(j,rows[-1]["model"],evidence))
            d = answers[family]
            if d["ok"]:
                priority = (d["shared"], d["calibrated"], j["frequency"]!="30min",
                            -d["peak"], j["run_id"], round(d["utilization"]/3), -d["free"])
                choices.append((priority,j["run_id"],uid,d))
        log(journal()/"admission.jsonl",phase="scan",uuid=uid,samples=rows,decisions=answers)
    require(any(all(r[u]["valid"] for r in rounds) for u in plan["devices"]), "telemetry unavailable")
    return sorted(choices, key=lambda x:x[0])


@contextlib.contextmanager
def watch(item, folder):
    """The worker itself owns the UUID descriptor. Never signal a resident or the controller."""
    import torch

    uid = item["uuid"]
    own_pid = str(os.getpid())
    stop = threading.Event()
    policy = item["policy"]
    current = dict(stage="build",epoch=0)
    peak = dict(token=item["token"], signature=policy["signature"], uuid=uid, driver_self=0,
                free=policy["free"], samples=0, empty=not policy["shared"], stages={})
    previous = {}
    last = policy["ticks"]
    monitor = folder/"driver.jsonl"

    def retreat(reason, row):
        try:
            record(folder/"retreat.json", dict(reason=reason, last=row, peak=peak, at=time.time(), **current))
        finally:
            os._exit(RETRY)

    def phase(stage, epoch):
        # Cumulative high water at each boundary also covers phases shorter than a driver poll.
        old = peak["stages"].setdefault(current["stage"], {})
        old.update(reserved=math.ceil(torch.cuda.max_memory_reserved()/2**20),
                   allocated=math.ceil(torch.cuda.max_memory_allocated()/2**20), epoch=current["epoch"])
        current.update(stage=stage, epoch=epoch)
        log(folder/"phases.jsonl", **current, cumulative=old)

    def poll():
        nonlocal previous, last
        errors = 0
        while not stop.is_set():
            try:
                row = sample(uid)[uid]
                if not row["valid"] or row["index"] != item["index"] or row["model"] != policy["model"]:
                    raise RuntimeError(str(row))
                errors = 0
            except Exception as exc:
                errors += 1
                if errors >= 2:
                    retreat("telemetry unavailable",str(exc))
                stop.wait(1)
                continue
            own = row["processes"].get(own_pid, 0)
            other = {p:v for p,v in row["processes"].items() if p != own_pid}
            ticks = {p:row["ticks"][p] for p in other}
            peak.update(driver_self=max(peak["driver_self"],own), free=min(peak["free"],row["free"]),
                        samples=peak["samples"]+1)
            stage = peak["stages"].setdefault(current["stage"], {})
            stage["driver"] = max(stage.get("driver",0),own)
            growth = sum(max(0,v-previous.get(p,v)) for p,v in other.items())
            remaining = max(0, max(policy["peak"],peak["driver_self"]*1.20+512)-own)
            headroom = row["free"]-remaining-2048
            if other or row["used"]-own > 512:
                headroom -= max(3072,1024*len(other),sum(other.values())*.35,4*growth)
            if any(last.get(p) != t for p,t in ticks.items()):
                retreat("unexpected resident identity",row)
            if headroom < 0 or row["used"]-sum(row["processes"].values()) > 512:
                retreat("insufficient remaining budget",row)
            if previous.keys() != other.keys() or growth > 128 or peak["samples"]%15 == 1:
                log(monitor, previous=previous, current=row, headroom=headroom, **current)
            record(folder/"heartbeat.json",dict(time=time.time(),pid=os.getpid(),card=row,
                                                headroom=headroom,**current))
            previous, last = other, ticks
            stop.wait(2)

    def checked_poll():
        try:
            poll()
        except BaseException as exc:
            retreat("monitor failure",str(exc))

    thread = threading.Thread(target=checked_poll,daemon=True)
    thread.start()
    try:
        yield phase
        phase("exit",current["epoch"])
    finally:
        stop.set()
        thread.join()
        peak["reserved"] = math.ceil(torch.cuda.max_memory_reserved()/2**20)
        peak["allocated"] = math.ceil(torch.cuda.max_memory_allocated()/2**20)
        record(folder/"peak.json",peak)
