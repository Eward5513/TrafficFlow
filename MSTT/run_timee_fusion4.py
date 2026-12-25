"""GPU1 single dispatcher for TimeE-Fusion4-30min. No Git mutation except the index."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from MSTT.run_time_decomposition import cmdline, start_ticks, rss_bytes
from MSTT.run_timee_flow_specialists12 import descendants, lock_inventory
from MSTT.fusion4.devices import Admission, bind, inventory, pressure, visible_devices, external_load
from MSTT.fusion4.protocol import (BASE, BRANCH, CONTROLLER, DATASET, GROUPS, LIMIT, MODULE, PLAN, PROJECT, authenticate,
                                control, design, product, read, record, require, scratch, sha, work)
from MSTT.fusion4.delivery import note as original_note, terminal, publish, archive_joint

ENTRY = "MSTT.run_timee_fusion4"
GPU = ("parent","fit","test")
STATE = "state.json"


def source():
    require(socket.gethostname().split(".")[0].lower()=="gpu1" and idx.ref()==BRANCH and
            Path.cwd().resolve()==PROJECT==dr.code_root() and os.getenv("TRAFFICFLOW_CPU2_MOUNT_SOURCE")
            and str(ar.cpu_root())==os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"]==str(dr.output_root())
            and not os.getenv("TRAFFICFLOW_RESULT_REL") and os.getenv("MSTT_AFR_DIRECT")!="1", "GPU1 environment")
    for p in (ar.cpu_root(),dr.tmp_root()):
        require(os.access(p,os.W_OK|os.X_OK),p)
    require(rt.tasks_root().is_relative_to(dr.tmp_root()) and
            not idx.git("diff","--name-only","HEAD","--","MSTT","reimplementation/common","analysis/"+MODULE,
                        "analysis/mstt_timee_as_fusion4","data_root.py","task_runtime.py","experiment_archive.py"),"uncommitted source or local scratch")
    sig = dict(roots=dr.runtime_roots(),mount=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],
               python=sys.executable,plan=sha(PLAN),base=sha(BASE),cap=LIMIT)
    if CONTROLLER.get()!="timee_fusion4_30min_v1":
        from MSTT.fusion4.extension import CONFIG
        sig.update(extension=sha(CONFIG),control=str(control()))
    return sig


def initial(visible,baseline,extension=None):
    require(baseline==idx.git("rev-parse","origin/"+BRANCH).decode().strip(),baseline)
    idx.git("merge-base","--is-ancestor",baseline,idx.head())
    batch = dr.new_run_id(MODULE, extension.QUEUE if extension else DATASET)
    generation = time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"_"+idx.head()[:10]
    p,jobs,paths = (extension.design if extension else design)(batch,generation)
    require(all(not (ar.cpu_root()/rel).exists() for rel in paths.values()) and
            all(not work(j).exists() for j in jobs.values()) and not (control()/"receipts").exists(),batch)
    root = rt.begin_task("fusion4_"+batch)
    for pth in (root,ar.cpu_root()):
        require(shutil.disk_usage(pth).free>(230 if extension else 140)*(1<<30) and os.statvfs(pth).f_favail>20000,pth)
    s = dict(batch=batch,generation=generation,scratch=str(root),jobs=jobs,paths=paths,plan=p,
                revision=idx.head(),base=baseline,code=idx.head(),started=idx.timestamp(),cycle=0,
                inventory=inventory(),visible=sorted(visible),locks=lock_inventory(visible),signature=source(),phase="initial",
                first_exit=None,workers={},done=[],attempts=[],contention=0,peak=0,observed=0)
    if extension:
        extension.initialize(s)
    return s


def active(s):
    running = [w for w in s["workers"].values() if w["status"] in ("dispatch","running")]
    uuids = [w["gpu_uuid"] for w in running if w["action"] in GPU]
    require(len(set(uuids))==len(uuids)<=LIMIT==s["plan"]["max_devices"] and
            set(uuids)<=set(s["visible"]) and len({w["key"] for w in running})==len(running)
            and (s["phase"]=="open")==bool(s["first_exit"]), "GPU cap")
    return running,set(uuids)


def pending(s):
    if "frequencies" in s:
        from MSTT.fusion4.extension import pending as ready
        return ready(s)
    done = set(s["done"])
    for act in ("check","initial","seal","prepare_test","score","review"):
        if act+":all" in done:
            continue
        if act=="initial":
            todo = [("parent",k) for k in "TRHL" if "parent:"+k not in done]
            if todo:
                return todo
        if act in ("seal","score"):
            a,b,keys = ("fit","publish","CDAB") if act=="seal" else ("test","terminal","0ABCD")
            todo = [(a if a+":"+g not in done else b,g) for g in keys if b+":"+g not in done]
            if todo:
                return todo
        return [(act,"all")]
    return []


def note(s,w):
    if "frequencies" in s:
        from MSTT.fusion4.extension import note as event
        return event(s,w)
    original_note(s,w)


def invoke(s,w):
    act,g = w["action"],w["key"]
    if act in GPU:
        bind(w,s)
    else:
        require(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU isolation")
    if "frequencies" in s:
        from MSTT.fusion4.extension import invoke as run
        return run(s,w)
    if act in GPU:
        from MSTT.fusion4.training import execute
        return execute(s,w)
    if act=="check":
        authenticate(s)
    elif act=="terminal":
        terminal(s,g)
    elif act=="publish":
        publish(s,g)
    else:
        from analysis.mstt_timee_fusion4 import audit
        if act=="prepare_test":
            audit.prepare_test(s)
        else:
            archive_joint(s,act,getattr(audit,act))


def worker(token):
    for _ in range(300):
        s = read(control()/STATE)
        w = s["workers"][token]
        if w["status"]!="dispatch":
            break
        time.sleep(.2)
    active(s)
    require(("frequencies" in s)==(CONTROLLER.get()!="timee_fusion4_30min_v1"),"entry mismatch")
    require(w["status"]=="running" and w["pid"]==os.getpid()==os.getpgrp()
            and start_ticks(os.getpid())==w["ticks"] and s["code"]==w["code"]==idx.head()
            and os.environ["TRAFFICFLOW_BATCH_ID"]==s["batch"] and os.environ["CUDA_VISIBLE_DEVICES"]==w["gpu_uuid"]
            and s["signature"]==source() and (w["action"],w["key"]) in pending(s),token)
    with (control()/(w["key"]+".lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rc,details = 1,None
        try:
            details = invoke(s,w)
            rc = 0
        except InterruptedError as e:
            if str(e) not in ("evacuate","GPU memory reserve","occupancy changed at handoff"):
                raise
            print(e,flush=True)
            rc = 75
        except Exception:
            traceback.print_exc()
            raise
        finally:
            record(control()/"exits"/(token+".json"),dict(pid=w["pid"],ticks=w["ticks"],token=token,
                   batch=s["batch"],code=w["code"],rc=rc,end=idx.timestamp(),details=details))
        return rc


class Queue:
    def __init__(self,s,visible):
        self.s,self.visible = s,visible
        self.admit = Admission(s,visible)
        self.children = {}
        self.failed = []
        self.paused = False
        for w in s["workers"].values():
            if w["status"]=="dispatch":
                # No worker can initialize CUDA before the durable PID handshake.
                w.update(status="interrupted",ended=idx.timestamp())

    def save(self):
        s = self.s
        _,held = active(s)
        s.update(heartbeat=idx.timestamp(),peak=max(s["peak"],len(held)))
        record(control()/STATE,s)

    def poll(self):
        s = self.s
        running,held = active(s)
        self.admit.visible = self.visible | held
        for u in held-self.visible:
            from collections import deque
            self.admit.hist.setdefault(u,deque(maxlen=31))
        cards = self.admit.refresh()
        self.paused = False
        loads = external_load(s,running) if held and s["cycle"]%3==0 else {}
        if loads:
            self.admit.event("external",loads=loads)
        self.admit.visible = self.visible
        exited,observed = [],0
        for w in running:
            pid,token,u = w["pid"],w["token"],w["gpu_uuid"]
            child = self.children.get(token)
            rc = child.poll() if child else None
            live = start_ticks(pid)==w["ticks"]
            if u:
                path = control()/"device"/(token+".json")
                if path.exists() and not w.get("device"):
                    d = read(path)
                    require(d["pid"]==pid and d["ticks"]==w["ticks"] and d["batch"]==s["batch"]
                            and d["uuid"]==u and d["lock"]==w["lock"],token)
                    w["device"] = d
                c = cards[u]
                if str(pid) in c["pids"] and live:
                    observed += 1
                    w.setdefault("observed",idx.timestamp())
                    w["driver_peak"] = max(w.get("driver_peak",0),c["pids"][str(pid)][1])
                    reason = pressure(c,pid,w["budget"])
                    if u in loads:
                        w["pressure_samples"] = w.get("pressure_samples",0)+1 if loads[u]>35 else 0
                    if w.get("pressure_samples",0)>=2:
                        reason = "external contention"
                    if reason:
                        self.paused = True
                        path = control()/"evacuate"/token
                        if not path.exists():
                            record(path,dict(time=idx.timestamp(),card=c,reason=reason))
                            self.admit.event("evacuate",token=token,card=c,reason=reason)
            if live:
                try:
                    live = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0]!="Z"
                except (FileNotFoundError,ProcessLookupError):
                    live = False
            if live:
                if not child:
                    require(os.getpgid(pid)==pid and cmdline(pid).strip()==" ".join(w["argv"]),token)
                    if u:
                        require(os.path.samefile(f"/proc/{pid}/fd/{w['fds'][0]}",w["lock"]["path"]),token)
                w["rss_peak"] = max(w.get("rss_peak",0),rss_bytes(pid))
                continue
            if u and (any(str(pid) in c["pids"] for c in cards.values()) or list(descendants(pid))):
                continue
            if child:
                rc = child.wait()
            marker = control()/"exits"/(token+".json")
            e = read(marker) if marker.exists() else {}
            if e:
                require(all(e[k]==w[k] for k in ("pid","ticks","token","code")) and e["batch"]==s["batch"],token)
            exited.append((e.get("end",idx.timestamp()),token,rc,e))
        s["observed"] = max(s["observed"],observed)
        for _,token,rc,e in sorted(exited):
            w = s["workers"][token]
            act,g = w["action"],w["key"]
            used = bool(w.get("device") or w.get("observed"))
            good = e.get("rc")==0 and rc in (0,None) and (act not in GPU or w.get("device") is not None)
            retry = e.get("rc")==75 and rc in (75,None) and act in GPU
            w.update(status="done" if good else "evacuated" if retry else "failed",ended=idx.timestamp(),
                     exit=rc if rc is not None else e.get("rc"),receipt=e,release_cycle=s["cycle"])
            if used and not s["first_exit"]:
                s.update(phase="open",first_exit=dict(token=token,pid=w["pid"],uuid=w["gpu_uuid"],exit=w["exit"],
                         ended=w["ended"],cycle=s["cycle"],ticks=w["ticks"]))
                self.admit.event("lift",cap=LIMIT,exit=s["first_exit"],rescan=sorted(self.admit.refresh()))
            print(w["ended"],token,w["status"],flush=True)
            if good:
                if act=="check":
                    if "frequencies" in s:
                        f = scratch(s)/g/"inputs.json"
                        s["input_sha"][g],s["lr"][g] = sha(f),read(f)["lr"]
                    else:
                        f = scratch(s)/"inputs.json"
                        s.update(input_sha=sha(f),lr=read(f)["lr"])
                s["done"].append(act+":"+g)
            elif not retry:
                self.failed.append(token)
                self.admit.event("failure",token=token,log=w["log"])
            self.save()
            note(s,w)
        return active(s)

    def launch(self,action,key,choice):
        s = self.s
        running,held = active(s)
        require((action,key) in pending(s) and key not in [w["key"] for w in running]
                and s["code"]==idx.head() and s["signature"]==source(), "dispatch check")
        budget = choice[1] if choice else {}
        u = budget.get("uuid","")
        fds = [choice[0].fileno()] if choice else []
        require((action in GPU)==bool(u) and (not u or (u in self.visible-held and len(held)<LIMIT)),key)
        token = f"{action}-{key}-{len(s['workers']):03d}"
        argv = [sys.executable,"-B","-u","-m",s.get("entry",ENTRY),"worker",token]
        log = scratch(s)/"logs"/(token+".log")
        log.parent.mkdir(parents=True,exist_ok=True)
        env = dict(rt.runtime_env(task_id="fusion4_"+s["batch"]),CUDA_VISIBLE_DEVICES=u,TRAFFICFLOW_BATCH_ID=s["batch"],
                   FUSION_BUDGET=json.dumps(budget),FUSION_TOKEN=token,PYTHONHASHSEED="42",CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   FUSION_WORK_KEY=key,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        w = dict(key=key,action=action,token=token,argv=argv,status="dispatch",started=idx.timestamp(),
                 fds=fds,gpu_uuid=u,lock=s["locks"].get(u),budget=budget,model=budget.get("model"),
                 code=s["code"],cycle=s["cycle"],phase=s["phase"],log=str(log))
        s["workers"][token] = w
        self.save()
        try:
            with log.open("x") as out:
                child = subprocess.Popen(argv,cwd=PROJECT,env=env,pass_fds=fds,start_new_session=True,
                                         stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        except Exception as exc:
            w.update(status="failed",error=str(exc),ended=idx.timestamp())
            self.save()
            note(s,w)
            raise
        self.children[token] = child
        w.update(pid=child.pid,ticks=start_ticks(child.pid),status="running")
        require(w["ticks"],token)
        self.save()
        print(w["started"],token,child.pid,u,flush=True)

    def run(self):
        s = self.s
        while True:
            s["cycle"] += 1
            running,held = self.poll()
            todo = pending(s)
            s["pending"] = todo
            for act,key in todo:
                s.setdefault("ready",{}).setdefault(act+":"+key,idx.timestamp())
            if s["cycle"]%12==1:
                self.admit.event("host",available_kib=int(Path("/proc/meminfo").read_text().split(
                    "MemAvailable:")[1].split()[0]),load=os.getloadavg(),free=shutil.disk_usage(scratch(s)).free,
                    workers={w["token"]:w.get("rss_peak") for w in running})
            if self.failed or not todo:
                if not running:
                    break
            elif not self.paused and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])>96*1024**2:
                cpu = sum(not w["gpu_uuid"] for w in running)
                for act,key in sorted(todo,key=lambda a:a[0] in GPU):
                    if any(w["key"]==key for w in running):
                        continue
                    if act not in GPU:
                        if cpu<4:
                            self.launch(act,key,None)
                            cpu += 1
                        continue
                    if len(held)>=LIMIT:
                        break
                    choice = self.admit.reserve(held,act,key)
                    if choice:
                        try:
                            self.launch(act,key,choice)
                        finally:
                            choice[0].close()
                        running,held = active(s)
                    else:
                        break
            self.save()
            time.sleep(2+random.uniform(0,.25))
        s["status"] = "failed" if self.failed else "verified"
        self.save()
        require(not self.failed and not pending(s) and s["first_exit"] and 0<s["observed"]<=s["peak"]<=LIMIT,s["status"])


def main(extension=None):
    if extension:
        CONTROLLER.set(extension.QUEUE)
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","resume","status","worker","deliver","confirm"))
    parser.add_argument("token",nargs="?")
    parser.add_argument("--baseline")
    parser.add_argument("--compatible-from")
    if extension:
        parser.add_argument("--review-sha256")
    args = parser.parse_args()
    if extension and args.review_sha256 is not None and args.action not in ("deliver","confirm"):
        parser.error("--review-sha256 requires deliver or confirm")
    path = control()/STATE
    if args.action=="worker":
        return worker(args.token)
    if args.action=="status":
        s = read(path)
        print({k:s.get(k) for k in ("batch","status","heartbeat","phase","observed","peak","pending","done")})
        for w in active(s)[0]:
            p = control()/"progress"/(w["key"]+".json")
            print(w["token"],w["pid"],w["gpu_uuid"],w.get("driver_peak"),read(p) if p.exists() else w["log"])
        return
    with (control()/"batch.lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action in ("deliver","confirm"):
            if extension:
                return extension.deliver(read(path),args.action=="confirm",args.review_sha256)
            from MSTT.fusion4.delivery import deliver
            return deliver(read(path),args.action=="confirm")
        sig = source()
        visible = visible_devices()
        require(visible,"no authorized GPUs")
        if args.action=="start":
            require(not path.exists(), "use resume")
            s = initial(visible,args.baseline,extension)
            record(path,s)
        else:
            s = read(path)
            if extension:
                extension.reconcile(s)
            require(sig==s["signature"] and s.get("status")!="verified","incompatible resume")
            if s["code"]!=idx.head():
                require(args.compatible_from==s["code"],"review compatibility")
                idx.git("merge-base","--is-ancestor",s["code"],idx.head())
                s["code"] = idx.head()
        visible &= set(s["visible"])
        require(inventory()==s["inventory"] and visible and lock_inventory(s["visible"])==s["locks"],"grant or UUID lock changed")
        os.environ["TRAFFICFLOW_BATCH_ID"] = s["batch"]
        for j in s["jobs"].values():
            delivery.remember_run(j["result_rel"])
        s["attempts"].append(dict(time=idx.timestamp(),pid=os.getpid(),ticks=start_ticks(os.getpid()),
                                  code=idx.head(),argv=sys.argv))
        s.update(status="running")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        q = Queue(s,visible)
        q.save()
        try:
            q.run()
        except Exception:
            record(control()/("controller_error_"+str(os.getpid())+".json"),
                   dict(time=idx.timestamp(),traceback=traceback.format_exc()))
            raise


if __name__=="__main__":
    sys.exit(main())
