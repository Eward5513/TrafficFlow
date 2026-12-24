"""Whole-batch GPU4 admission. Driver measurements and allocator limits are in MiB."""
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

from experiment_archive import read, record, require, sha
from MSTT.run_time_decomposition import start_ticks
from MSTT.run_timee_flow_specialists12 import confirm_fd, lock_inventory
from .protocol import control, idx, scratch

MARGIN = 2048
MIB = 1 << 20


def query(kind, columns):
    text = subprocess.check_output(["nvidia-smi","--query-"+kind+"="+columns,
                                    "--format=csv,noheader,nounits"],text=True,timeout=12)
    return [[v.strip() for v in row.split(",")] for row in text.splitlines() if row.strip()]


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


def idle(c):
    return (not c["pids"] and c["util"]<=5 and c["used"]<1024 and c["free"]>=16384
            and c["mode"] in ("default","exclusive_process","exclusive process"))


def resident(c, uuid):
    """Only documented hard ceilings count. A steady sample alone cannot bound future phases."""
    path = control()/"resident_bounds.json"
    limits = read(path).get(uuid,{}) if path.is_file() else {}
    growth = 0
    for pid,(ticks,memory) in c["pids"].items():
        bound = limits.get(pid,{})
        if not (ticks and bound.get("ticks")==ticks and bound.get("inclusive_peak_mib",0)>=memory
                and bound.get("authorized") and bound.get("all_phases") and bound.get("evidence")
                and sha(Path(bound["evidence"]))==bound["sha256"]):
            return None
        growth += bound["inclusive_peak_mib"]-memory
    return growth if c["pids"] else None


def safe_boundary():
    u = os.environ["CUDA_VISIBLE_DEVICES"]
    budget = json.loads(os.environ["COOP_BUDGET"])
    c = sample([u])[u]
    ours = c["pids"].pop(str(os.getpid()),[None,0])[1]
    if budget["kind"]=="idle":
        return not c["pids"] and c["free"]>=1024
    extra = resident(c,u) if c["pids"] else 0
    return (extra is not None and c["free"]-extra-max(0,budget["need"]-ours)-MARGIN>0
            and c["mode"]=="default")


def bind(w,s):
    import torch
    u = w["gpu_uuid"]
    confirm_fd(w["fds"][0],u,w["lock"])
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

    def bound(self, model, action):
        # A dual training probe, AdamW and eval must actually have run. A test
        # worker needs only the paired eval peak measured on this card type.
        peaks = []
        for w in self.s["workers"].values():
            if w.get("model")!=model or w["action"]!="fit" or w["key"] not in "DE":
                continue
            if not w.get("driver_peak"):
                continue
            if w["status"]=="done":
                # Test progress reuses the group's heartbeat. Only the fit exit
                # receipt keeps its final allocator peak bound to the original PID.
                row = w["receipt"]["details"]
            elif w["status"]=="running":
                p = control()/"progress"/(w["key"]+".json")
                if not p.is_file():
                    continue
                row = read(p)
                if row["pid"]!=w["pid"] or "reserved" not in row or row.get("epoch",0)<2:
                    continue
            else:
                continue
            peaks.append((max(math.ceil(row["reserved"]/MIB)+1024,w["driver_peak"]), w["token"]))
        if peaks:
            peak,source = max(peaks)
            return dict(peak=peak,source=source,need=math.ceil(peak*1.15),action=action)
        return {}

    def budget(self,u,c,action):
        hist = list(self.hist[u])
        out = dict(uuid=u,kind="idle" if idle(c) else "shared",samples=len(hist),free=c["free"],
                   mean=sum(a["util"] for a in hist)/max(len(hist),1),min_free=min([a["free"] for a in hist]+[c["free"]]),
                   growth=0,margin=MARGIN,pids=c["pids"],model=c["name"],reason=None)
        if idle(c):
            return dict(out,allocator=c["free"]-MARGIN,remaining=c["free"]-MARGIN)
        out.update(self.bound(c["name"],action))
        out["growth"] = resident(c,u)
        if not c["pids"] or c["mode"]!="default":
            out["reason"] = "not idle or shareable"
        elif len(hist)<30 or hist[-1]["time"]-hist[0]["time"]<56 or any(
            {p:v[0] for p,v in h["pids"].items()}!={p:v[0] for p,v in c["pids"].items()} for h in hist):
            out["reason"] = "limited history or process change"
        elif "need" not in out:
            out["reason"] = "unmeasured dual peak"
        elif out["min_free"]<=out["need"]+MARGIN:
            out["reason"] = "insufficient even before resident growth"
        elif out["growth"] is None:
            out["reason"] = "unverified resident peak"
        else:
            out["remaining"] = out["min_free"]-out["growth"]-out["need"]-MARGIN
            if out["remaining"]<=0:
                out["reason"] = "memory"
            out["allocator"] = out["need"]-1024
        return out

    def reserve(self,held,action,key):
        cards = self.refresh()
        rows = [self.budget(u,c,action) for u,c in cards.items() if u not in held]
        self.event("admission",task=key,action=action,candidates=rows)
        ordered = sorted((b for b in rows if not b["reason"]),
                         key=lambda b:(b["kind"]!="idle",b["mean"],-b["remaining"],b["uuid"]))
        busy = set()
        for b in ordered:
            u = b["uuid"]
            handle = Path(self.s["locks"][u]["path"]).open("r+")
            transfer = False
            try:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    busy.add(u)
                    self.s["contention"] += 1
                    self.event("contention",task=key,uuid=u,lock=self.s["locks"][u])
                    continue
                confirm_fd(handle.fileno(),u,self.s["locks"][u])
                fresh = sample(self.visible)
                latest = self.budget(u,fresh[u],action)
                if latest["reason"] or b["kind"]!=latest["kind"] or (b["kind"]=="shared" and
                        any(idle(c) for v,c in fresh.items() if v not in held|busy)):
                    self.event("changed",task=key,check=latest)
                    continue
                transfer = True
                return handle,latest
            finally:
                if not transfer:
                    handle.close()
        return None
