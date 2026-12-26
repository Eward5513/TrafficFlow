"""Admission and continuous driver-side pressure checks. MiB throughout."""
from __future__ import annotations

import contextlib
import ctypes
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
from .protocol import control

RETRY = 75


def sample(only=None):
    command = ["nvidia-smi","-q","-x"]
    if only:
        command.extend(["-i",only])
    document = ET.fromstring(subprocess.check_output(command,timeout=12))
    rows = {}
    for gpu in document.findall("gpu"):
        physical = gpu.findtext("uuid")
        require(physical=="GPU-"+str(uuid.UUID(physical.removeprefix("GPU-"))),physical)
        index = gpu.findtext("minor_number")
        row = dict(index=index,model=gpu.findtext("product_name"),mode=gpu.findtext("compute_mode"),
                   time=time.time(), processes={},valid=False)
        rows[physical] = row
        try:
            for name in ("total","used","free","reserved"):
                row[name] = int(gpu.findtext("fb_memory_usage/"+name).split()[0])
            row["utilization"] = int(gpu.findtext("utilization/gpu_util").split()[0])
            processes = gpu.find("processes")
            if processes is None or (processes.text or "").strip()=="N/A":
                continue
            for proc in processes.findall("process_info"):
                row["processes"][str(int(proc.findtext("pid")))] = int(proc.findtext("used_memory").split()[0])
            row["valid"] = (row["mode"] == "Default" and os.access("/dev/nvidia"+index,os.R_OK | os.W_OK)
                            and row["total"]>0 and row["free"]>=0 and row["model"] is not None)
        except (ValueError, TypeError, AttributeError):
            continue
    require(rows and (not only or set(rows)=={only}),"GPU enumeration or UUID changed")
    return rows


def authorized(requested):
    rows = sample()
    for var in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES"):
        inherited = os.environ.get(var)
        if inherited is not None and inherited!="all":
            allowed = set(inherited.split(","))
            rows = {u:v for u,v in rows.items() if u in allowed or v["index"] in allowed}
    chosen = {u:v for u,v in rows.items() if u in requested or v["index"] in requested}
    require(chosen and len(chosen)==len(requested)==len(rows),"use the complete authorized physical GPU set")
    return chosen


def verify_cuda(physical):
    # Query the CUDA driver after CUDA_VISIBLE_DEVICES has taken effect.
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte*16)()
    require(cuda.cuDeviceGet(ctypes.byref(device),0)==0 and
            cuda.cuDeviceGetUuid(ctypes.byref(raw),device)==0 and
            "GPU-"+str(uuid.UUID(bytes=bytes(raw)))==physical, "visible CUDA device is not the reserved UUID")


def budget(plan, stage, model):
    # Use only this batch's successful end-to-end runs on the same device model.
    # All four roles use the same full forward geometry, optimizer and precision.
    root = control(plan["batch"])/"peaks"/stage
    peaks = [read(p) for p in root.glob("*.json")]
    peaks = [r for r in peaks if r["model"]==model]
    minimum = plan["config"]["resources"]["gpu_free_mib"]
    if not peaks:
        return dict(peak=minimum,source="empty only until a complete run",calibrated=False)
    worst = max(max(r["driver_self"],r["reserved"]+1024) for r in peaks)
    return dict(peak=max(minimum,math.ceil(worst*1.20)+512),source=f"{len(peaks)} completed, max {worst}",
                calibrated=True)


def decision(plan,stage,series,expected=None):
    now = series[-1]
    if not all(r["valid"] for r in series):
        return dict(idle=False,reason="device mode, permission or counters unavailable")
    pids = set(now["processes"])
    free = min(r["free"] for r in series)
    growth = max(0,series[0]["free"]-free)
    empty = all(not r["processes"] and r["used"]<512 and r["utilization"]<5 for r in series)
    allowance = 0 if empty else max(3072, 1024*len(pids),growth*8,math.ceil(now["used"]*.35))
    b = budget(plan,stage,now["model"])
    need = b["peak"]+allowance+2048
    reason = "empty" if empty else "stable sharing"
    admitted = True
    if any(set(r["processes"]) != pids or r["model"]!=now["model"] for r in series) or (
            expected is not None and (set(expected["pids"])!=pids or expected["model"]!=now["model"]
                                       or expected["minimum_free"]-free>256)):
        admitted,reason = False,"processes or device changed"
    elif growth>256 or any(now["processes"][p]-series[0]["processes"][p]>256 for p in pids):
        admitted,reason = False,"growing memory"
    elif not empty and (not b["calibrated"] or not pids or now["used"]-sum(now["processes"].values())>768):
        admitted,reason = False,"insufficient evidence"
    elif free<need:
        admitted,reason = False,"insufficient headroom"
    return dict(index=now["index"],idle=admitted,shared=not empty,pids=sorted(pids),reason=reason,
                model=now["model"],minimum_free=free,growth=growth,external_reserve=allowance,
                margin=2048,required=need,**b)


def scan(plan,stage,*,physical=None,expected=None):
    rounds = []
    for _ in range(3):
        if rounds:
            time.sleep(.4)
        rounds.append(sample(physical))
    uuids = [physical] if physical else plan["storage"]["devices"]
    candidates = {}
    for u in uuids:
        history = [r[u] for r in rounds]
        info = decision(plan,stage,history,expected)
        candidates[u] = info
        event(plan,dict(time=time.time(),stage=stage,uuid=u,decision=info,samples=history))
    return dict(sorted(candidates.items(),key=lambda pair:(
        not pair[1]["idle"],pair[1].get("shared",True),-pair[1].get("minimum_free",0))))


def event(plan,entry):
    path = control(plan["batch"])/"admission.jsonl"
    with path.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(entry,ensure_ascii=False)+"\n")


@contextlib.contextmanager
def watch(plan,job,state):
    """The monitored worker exits itself. Never signal a PID reported by another process."""
    physical = job["uuid"]
    pid = str(os.getpid())
    stop = threading.Event()
    policy = job["admission"]
    peaks = dict(model=policy["model"],driver_self=0,driver_used=0,minimum_free=policy["minimum_free"],
                 shared_samples=0,samples=0)
    def retreat(reason,row):
        record(state/"retreat.json",dict(time=time.time(),reason=reason,last=row,peak=peaks.copy()))
        os._exit(RETRY)
    def poll():
        previous = {}
        errors = 0
        while not stop.wait(2):
            try:
                row = sample(physical)[physical]
                if not row["valid"]:
                    retreat("lost device counters",row)
                errors = 0
            except Exception as exc:
                errors += 1
                if errors>=2:
                    retreat("driver unavailable",str(exc))
                continue
            own = row["processes"].get(pid,0)
            external = {p:v for p,v in row["processes"].items() if p!=pid}
            peaks.update(driver_self=max(peaks["driver_self"],own),driver_used=max(peaks["driver_used"],row["used"]),
                         minimum_free=min(peaks["minimum_free"],row["free"]),samples=peaks["samples"]+1,
                         shared_samples=peaks["shared_samples"]+int(bool(external)))
            growth = sum(max(0,v-previous.get(p,v)) for p,v in external.items())
            if previous.keys()!=external.keys() or growth>256 or peaks["samples"]%15==1:
                record(state/"driver.json",dict(**peaks,last=row))
                if previous.keys()!=external.keys() or growth>256:
                    event(plan,dict(time=time.time(),attempt=job["attempt"],previous=previous,current=row))
            if external or row["used"]-own>768:
                expected = max(policy["peak"],math.ceil(peaks["driver_self"]*1.2)+512)
                reserve = max(3072,len(external)*1024,sum(external.values())*.35,growth*4)
                if row["free"] < max(0,expected-own)+2048+reserve:
                    retreat("external memory pressure",row)
            previous = external
    thread = threading.Thread(target=poll,daemon=True)
    thread.start()
    try:
        yield peaks
    finally:
        stop.set()
        thread.join()
        record(state/"driver_peak.json",peaks)
