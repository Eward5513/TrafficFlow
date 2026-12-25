"""GPU1 admission for one pinned submission. All memory figures in MiB."""
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

from experiment_archive import read, record, require
from MSTT.run_time_decomposition import start_ticks
from MSTT.run_timee_flow_specialists12 import confirm_fd
from .protocol import PLAN, control, idx, scratch

MARGIN = 2048
MIB = 1 << 20


def query(kind, columns):
    text = subprocess.check_output(["nvidia-smi","--query-"+kind+"="+columns,
                                    "--format=csv,noheader,nounits"],text=True,timeout=12)
    return [[v.strip() for v in row.split(",")] for row in text.splitlines() if row.strip()]


def inventory():
    pins = read(PLAN)["physical"]
    require(set(pins)==set("4567") and len(set(pins.values()))==4, "GPU1 physical grant")
    cards = {i:dict(uuid=u,bus=pci,name=name,total=int(total))
             for i,u,pci,name,total in query("gpu","index,uuid,pci.bus_id,name,memory.total") if i in pins}
    require({i:v["uuid"] for i,v in cards.items()}==pins,"GPU1 index mapping")
    return cards


def visible_devices():
    # The controller never initializes CUDA. If a mask exists, intersect it via
    # driver enumeration in a short-lived subprocess (no contexts or allocations).
    allow = {a["uuid"] for a in inventory().values()}
    if "CUDA_VISIBLE_DEVICES" in os.environ or "NVIDIA_VISIBLE_DEVICES" in os.environ:
        import sys
        cmd = "from MSTT.run_timee_loo_ffn_softmix import visible_uuids; print(*visible_uuids())"
        allow &= set(subprocess.check_output([sys.executable,"-B","-c",cmd],text=True).split())
    return allow


def sample(visible):
    cards = {}
    for u,name,mode,total,used,free,util in query("gpu","uuid,name,compute_mode,memory.total,memory.used,memory.free,utilization.gpu"):
        if u in visible:
            cards[u] = dict(name=name,mode=mode.lower(),total=int(total),used=int(used),free=int(free),
                            util=int(util),pids={},time=time.time())
    require(set(cards)==set(visible),"incomplete GPU inventory")
    for u,pid,memory in query("compute-apps","gpu_uuid,pid,used_memory"):
        if u in cards:
            cards[u]["pids"][pid] = [start_ticks(int(pid)),int(memory)]
    return cards


def pressure(c,pid,budget):
    others = c["pids"].copy()
    ours = others.pop(str(pid),[None,0])[1]
    for p,(ticks,mem) in others.items():
        if p not in budget["pids"] or ticks!=budget["pids"][p][0] or not ticks:
            return "residency changed"
    growth = sum(max(0,m-budget["pids"][p][1]) for p,(_,m) in others.items())
    if growth>budget["growth"] or growth>768:
        return "resident growth"
    if c["free"]-max(0,budget["need"]-ours)-max(0,budget["growth"]-growth)<=MARGIN:
        return "memory reserve"
    if c["mode"]!="default" and others:
        return "compute mode"


def safe_boundary():
    u = os.environ["CUDA_VISIBLE_DEVICES"]
    budget = json.loads(os.environ["FUSION_BUDGET"])
    return not pressure(sample([u])[u],os.getpid(),budget)


def bind(w,s):
    import torch
    u = w["gpu_uuid"]
    confirm_fd(w["fds"][0],u,w["lock"])
    inventory()
    if not safe_boundary():
        raise InterruptedError("occupancy changed at handoff")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    require(torch.cuda.device_count()==1 and "GPU-"+str(props.uuid).removeprefix("GPU-")==u,u)
    torch.cuda.set_per_process_memory_fraction(min(.96,w["budget"]["allocator"]*MIB/props.total_memory),0)
    torch.empty(1,device="cuda").zero_()
    torch.cuda.synchronize()
    record(control()/"device"/(w["token"]+".json"),dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),
           uuid=u, time=idx.timestamp(), batch=s["batch"], lock=w["lock"], name=props.name,
           torch=torch.__version__,cuda=torch.version.cuda))
    if not safe_boundary():
        raise InterruptedError("occupancy changed at handoff")


class Admission:
    def __init__(self,s,visible):
        self.s,self.visible = s,visible
        self.hist = {u:deque(maxlen=31) for u in visible}
        self.log = scratch(s)/"telemetry.jsonl"
        self.last = 0

    def refresh(self):
        self.cards = sample(self.visible)
        if time.monotonic()-self.last >= 1.9:
            for u,c in self.cards.items():
                self.hist[u].append(c)
            self.last = time.monotonic()
            self.event("sample",cards=self.cards)
        return self.cards

    def event(self,kind,**data):
        with self.log.open("a") as f:
            print(json.dumps(dict(kind=kind,time=idx.timestamp(),cycle=self.s["cycle"],
                                  batch=self.s["batch"],**data)),file=f)

    def budget(self,u,c,action,key):
        hist = list(self.hist[u])
        samples = hist+[c]
        count = len(hist)
        shared = bool(c["pids"])
        residents = {p:v[0] for p,v in c["pids"].items()}
        out = dict(uuid=u,kind="shared" if shared else "idle",samples=count,free=c["free"],
                   mean=sum(a["util"] for a in samples)/len(samples),util_peak=max(a["util"] for a in samples),
                   min_free=min(a["free"] for a in samples),growth=0,margin=MARGIN,pids=c["pids"],
                   model=c["name"],reason=None)
        if count<30 or c["time"]-hist[0]["time"]<60 or any(not t for t in residents.values()) or any(
            {p:v[0] for p,v in h["pids"].items()}!=residents for h in hist):
            return dict(out,reason="need stable 60 s history")
        if c["mode"]!="default" or out["mean"]>25 or out["util_peak"]>65 or (not shared and c["used"]>=1024):
            return dict(out,reason="mode or utilization")
        for pid,(_,mem) in c["pids"].items():
            track = [h["pids"][pid][1] for h in samples]
            if max(track)-min(track)>256 or mem-track[-5]>96:
                return dict(out,reason="growth")
            out["growth"] += max(2048,math.ceil(.20*mem),8*(max(track)-min(track)))
        # One live graph at a time. Bound the allocator even during the first
        # full-sized replay and first real update. Include context/workspaces.
        kind = ("four" if key in ("C","D") else "two") if action=="fit" else action
        estimates = {"parent":5888,"test":5888,"two":8704,"four":8960}
        need = estimates[kind]
        peaks = [v["peak_mib"] for v in self.s.get("previous_peaks",[])
                 if v["model"]==c["name"] and v["stage"]==kind]
        for w in self.s["workers"].values():
            if w.get("model")!=c["name"] or w["action"]!=action or w["budget"]["stage"]!=kind:
                continue
            row = (w.get("receipt") or {}).get("details")
            if row:
                peaks.append(max(math.ceil(row["reserved"]/MIB)+1024,w.get("driver_peak",0)))
        if peaks:
            need = max(need,math.ceil(1.15*max(peaks)))
        out.update(need=need,stage=kind,observations=peaks,allocator=need-1024)
        out["remaining"] = out["min_free"]-out["growth"]-need-MARGIN
        if out["remaining"]<=0:
            out["reason"] = "memory"
        return out

    def reserve(self,held,action,key):
        cards = self.refresh()
        rows = [self.budget(u,c,action,key) for u,c in cards.items() if u not in held]
        self.event("admission",task=key,action=action,candidates=rows)
        ordered = sorted((b for b in rows if not b["reason"]),
                         key=lambda b:(b["kind"]!="idle",b["mean"],-b["remaining"],b["uuid"]))
        for b in ordered:
            u = b["uuid"]
            handle = Path(self.s["locks"][u]["path"]).open("r+")
            transfer = False
            try:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    self.s["contention"] += 1
                    self.event("contention",task=key,uuid=u,lock=self.s["locks"][u])
                    continue
                confirm_fd(handle.fileno(),u,self.s["locks"][u])
                require(inventory()==self.s["inventory"],"identity under lock")
                fresh = sample(self.visible)
                latest = self.budget(u,fresh[u],action,key)
                if latest["reason"] or b["kind"]!=latest["kind"]:
                    self.event("changed",task=key,check=latest)
                    continue
                transfer = True
                return handle,latest
            finally:
                if not transfer:
                    handle.close()
        return None

def external_load(s,running):
    active = {w["gpu_uuid"]:str(w["pid"]) for w in running if w["gpu_uuid"]}
    indices = {i:v["uuid"] for i,v in s["inventory"].items() if v["uuid"] in active}
    output = subprocess.check_output(["nvidia-smi","pmon","-i",",".join(indices),"-s","u","-c","1"],
                                     text=True,timeout=10)
    sm = dict.fromkeys(active,0)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] in indices and fields[3].isdigit():
            u = indices[fields[0]]
            if fields[1]!=active[u]:
                sm[u] += int(fields[3])
    return sm
