"""Single durable GPU1 dispatcher for F/J/S. No launch limit other than idle authorized hardware."""
import argparse
import fcntl
import json
import math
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
import experiment_delivery as ed
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.fusion4.protocol import BRANCH, CONTROLLER, PROJECT, work
from MSTT.fusion4.devices import MIB, MARGIN, sample, pressure, query
from MSTT.fjs.protocol import (CONFIG, ENTRY, GPU, OLD, QUEUE, MODULE, ctl, design, destination,
                               graph, local, note, ready)
from MSTT.run_time_decomposition import start_ticks, cmdline, rss_bytes
from MSTT.run_timee_flow_specialists12 import confirm_fd, descendants, lock_inventory
from MSTT.run_timee_loo_ffn_softmix import visible_uuids


def signature():
    require(socket.gethostname().split(".")[0].lower()=="gpu1" and idx.ref()==BRANCH and
            Path.cwd().resolve()==PROJECT==dr.code_root() and os.getenv("TRAFFICFLOW_CPU2_MOUNT_SOURCE") and
            ar.cpu_root()==dr.output_root()==Path(os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"]) and
            not os.getenv("TRAFFICFLOW_RESULT_REL") and rt.tasks_root().is_relative_to(dr.tmp_root()),"roots")
    require(all(os.access(p,os.W_OK|os.X_OK) for p in (dr.tmp_root(),ar.cpu_root(),PROJECT)),"write access")
    require(not idx.git("diff","--name-only","HEAD","--","MSTT","reimplementation/common",
                        "analysis/"+MODULE,"analysis/mstt_timee_fusion4","analysis/mstt_timee_as_fusion4",
                        "analysis/mstt_timee_loo_decoupled","data_root.py","task_runtime.py",
                        "experiment_archive.py","experiment_delivery.py","experiment_index.py"),"unstaged source")
    return dict(roots=dr.runtime_roots(),python=sys.executable,entry=ENTRY,plan=sha(CONFIG),control=str(ctl()),
                mount=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],policy="idle UUID only, open at dispatch zero")


def hardware():
    physical = {u:dict(index=i,bus=pci,name=model,total=int(total)) for i,u,pci,model,total in
                query("gpu","index,uuid,pci.bus_id,name,memory.total")}
    grant = visible_uuids()
    require(grant and grant<=physical.keys() and len({v["bus"] for v in physical.values()})==len(physical),
            "incomplete grant")
    return {u:physical[u] for u in sorted(grant)}


def initial(base):
    require(base==idx.git("rev-parse","origin/"+BRANCH).decode().strip(),"upstream changed")
    idx.git("merge-base","--is-ancestor",base,idx.head())
    batch = dr.new_run_id(MODULE,QUEUE)
    gen = time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"_"+idx.head()[:10]
    plan,jobs,paths,old = design(batch,gen)
    require(not (ctl()/"receipts").exists() and not any(work(j).exists() for j in jobs.values())
            and not any((ar.cpu_root()/p).exists() for p in paths.values()),batch)
    folder = rt.begin_task("fjs_"+batch)
    for p in (folder,ar.cpu_root()):
        require(shutil.disk_usage(p).free>230*(1<<30) and os.statvfs(p).f_favail>20000,p)
    cards = hardware()
    locks = lock_inventory(cards)
    peaks = []
    for history in OLD:
        old_state = read(rt.control_dir()/history/"state.json")
        for u in set(locks)&set(old_state["locks"]):
            require(locks[u]==old_state["locks"][u],u)
        for w in old_state["workers"].values():
            if w["status"]=="done" and w["gpu_uuid"]:
                peaks.append(dict(token=w["token"],batch=old_state["batch"],stage=w["budget"]["stage"],
                                  model=w["model"],mib=max(w.get("driver_peak",0),
                                  math.ceil(w["receipt"]["details"]["reserved"]/MIB)+1024)))
    return dict(batch=batch,generation=gen,scratch=str(folder),jobs=jobs,paths=paths,old=old,plan=plan,
                base=base,code=idx.head(),revision=idx.head(),cycle=0,graph=graph(),signature=signature(),inputs={},
                grant=cards,locks=locks,history=peaks,phase="open",first_exit=None,started=idx.timestamp(),
                contention=0,peak=0,observed=0,workers={},attempts=[],done=[],ready={},status="new")


def active(s):
    running = [w for w in s["workers"].values() if w["status"] in ("dispatch","running")]
    ids = [w["gpu_uuid"] for w in running if w["gpu_uuid"]]
    require(len(ids)==len(set(ids)) and set(ids)<=s["grant"].keys() and s["phase"]=="open" and
            all(bool(w["gpu_uuid"])==(w["action"] in GPU) for w in running)
            and len({w["task"] for w in running})==len(running),"reservations")
    return running,set(ids)


def reconcile(s):
    done = set(s["done"])
    require(s["graph"]==graph() and (s["plan"],s["jobs"],s["paths"],s["old"])==design(s["batch"],s["generation"])
            and len(done)==len(s["done"]) and all(done.issuperset(s["graph"][k]) for k in done),"plan changed")
    for task in done:
        w, = [w for w in s["workers"].values() if w["task"]==task and w["status"]=="done"]
        require(w["exit"]==0 and w["receipt"]==read(ctl()/"exits"/(w["token"]+".json")),task)
    for f,h in s["inputs"].items():
        require(sha(local(s,f)/"inputs.json")==h,f)
    if (ar.cpu_root()/s["paths"]["seal"]).exists():
        require(done.issuperset(s["graph"]["seal:all"]),"no training after seal")
    active(s)


def eligible(c,need):
    return (not c["pids"] and c["mode"] in ("default","exclusive_process") and c["used"]<1024
            and c["util"]<=5 and c["free"]>need+MARGIN)


def bind(w,s):
    import torch
    u = w["gpu_uuid"]
    confirm_fd(w["fds"][0],u,w["lock"])
    require(hardware()=={u:s["grant"][u]},u)
    if not eligible(sample([u])[u],w["budget"]["need"]):
        raise InterruptedError("occupancy changed at handoff")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    require(torch.cuda.device_count()==1 and "GPU-"+str(props.uuid).removeprefix("GPU-")==u,u)
    torch.cuda.set_per_process_memory_fraction(min(.96,w["budget"]["allocator"]*MIB/props.total_memory),0)
    torch.empty(1,device="cuda").zero_()
    torch.cuda.synchronize()
    record(ctl()/"device"/(w["token"]+".json"),dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),
           uuid=u,time=idx.timestamp(),batch=s["batch"],lock=w["lock"],model=props.name,
           torch=torch.__version__,cuda=torch.version.cuda))
    if pressure(sample([u])[u],os.getpid(),w["budget"]):
        raise InterruptedError("GPU memory reserve")


def invoke(s,w):
    import torch
    from reimplementation.common.utils.reproducibility import seed_everything
    action = w["action"]
    f,_,g = w["key"].partition("-")
    if action in GPU:
        bind(w,s)
    else:
        require(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU isolation")
    torch.set_num_threads(1)
    seed_everything(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if action in ("check","prepare"):
        from MSTT.fjs.sources import prepare
        prepare(s,f,action=="prepare")
    elif action in ("joint","scalar","second","infer"):
        from MSTT.fjs.training import Stage, terminal
        if action=="infer":
            return terminal(s,f,g)
        target = "Q" if action=="second" else s["plan"]["methods"][g][0]
        return Stage(s,f,g,target).run()
    elif action in ("fit","solve"):
        from analysis.mstt_timee_fjs.solve import fit, combine
        if action=="fit":
            fit(s,f,g)
        else:
            combine(s,f)
    elif action in ("publish","validate","select","seal"):
        from MSTT.fjs import publication
        getattr(publication,action)(s,*([f,g] if g else [f] if f!="all" else []))
    else:
        from analysis.mstt_timee_fjs import audit
        require(action in ("terminal","review","summary"),action)
        getattr(audit,action)(s,*([f,g] if g else [f] if f!="all" else []))


def worker(token):
    for _ in range(300):
        s = read(ctl()/"state.json")
        w = s["workers"][token]
        if w["status"]!="dispatch":
            break
        time.sleep(.2)
    active(s)
    require(w["status"]=="running" and w["pid"]==os.getpid()==os.getpgrp() and
            w["ticks"]==start_ticks(os.getpid()) and s["code"]==w["code"]==idx.head()
            and s["batch"]==os.environ["TRAFFICFLOW_BATCH_ID"] and s["signature"]==signature()
            and w["task"] in ready(s) and w["gpu_uuid"]==os.environ["CUDA_VISIBLE_DEVICES"],token)
    with (ctl()/(w["task"].replace(":","-")+".lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rc,details = 1,None
        try:
            details = invoke(s,w)
            rc = 0
        except InterruptedError as exc:
            if str(exc) not in ("GPU memory reserve","occupancy changed at handoff"):
                raise
            print(exc,flush=True)
            rc = 75
        finally:
            record(ctl()/"exits"/(token+".json"),dict(pid=w["pid"],ticks=w["ticks"],token=token,batch=s["batch"],
                   code=w["code"],end=idx.timestamp(),rc=rc,details=details,cpu_seconds=time.process_time()))
    return rc


class Queue:
    def __init__(self,s):
        self.s,self.children = s,{}
        for w in s["workers"].values():
            if w["status"]=="dispatch":
                # A child cannot acquire a CUDA context until its persisted PID handshake.
                w.update(status="interrupted",ended=idx.timestamp())

    def event(self,kind,**data):
        with (Path(self.s["scratch"])/"telemetry.jsonl").open("a") as out:
            print(json.dumps(dict(kind=kind,time=idx.timestamp(),cycle=self.s["cycle"],
                                  batch=self.s["batch"],**data)),file=out)

    def save(self):
        s = self.s
        _,held = active(s)
        s.update(heartbeat=idx.timestamp(),peak=max(s["peak"],len(held)),pending=ready(s))
        record(ctl()/"state.json",s)

    def poll(self):
        s = self.s
        running,held = active(s)
        cards = sample(s["grant"])
        self.event("sample",cards=cards)
        observed,exits = 0,[]
        for w in running:
            pid,token,u = w["pid"],w["token"],w["gpu_uuid"]
            child = self.children.get(token)
            rc = child.poll() if child else None
            live = start_ticks(pid)==w["ticks"]
            if live:
                try:
                    live = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0]!="Z"
                except (FileNotFoundError,ProcessLookupError):
                    live = False
            if u:
                path = ctl()/"device"/(token+".json")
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
                    path = ctl()/"evacuate"/token
                    if reason and not path.exists():
                        record(path,dict(reason=reason,time=idx.timestamp(),card=c))
                        self.event("evacuate",token=token,card=c,reason=reason)
            if live:
                if not child:
                    require(os.getpgid(pid)==pid and cmdline(pid).strip()==" ".join(w["argv"]),token)
                    if u:
                        require(os.path.samefile(f"/proc/{pid}/fd/{w['fds'][0]}",w["lock"]["path"]),token)
                w["rss_peak"] = max(w.get("rss_peak",0),rss_bytes(pid))
                continue
            if u and (str(pid) in cards[u]["pids"] or list(descendants(pid))):
                continue
            if child:
                rc = child.wait()
            marker = ctl()/"exits"/(token+".json")
            e = read(marker) if marker.exists() else {}
            if e:
                require(all(e[k]==w[k] for k in ("pid","ticks","token","code")) and e["batch"]==s["batch"],token)
            exits.append((e.get("end",idx.timestamp()),token,rc,e))
        s["observed"] = max(s["observed"],observed)
        failures = []
        for _,token,rc,e in sorted(exits):
            w = s["workers"][token]
            used = bool(w.get("device") or w.get("observed"))
            good = e.get("rc")==0 and rc in (0,None) and (not w["gpu_uuid"] or w.get("device") is not None)
            retry = e.get("rc")==75 and rc in (75,None) and w["gpu_uuid"]
            w.update(status="done" if good else "evacuated" if retry else "failed",ended=idx.timestamp(),
                     exit=rc if rc is not None else e.get("rc"),receipt=e,release_cycle=s["cycle"])
            if used and not s["first_exit"]:
                s["first_exit"] = dict(token=token,uuid=w["gpu_uuid"],pid=w["pid"],ticks=w["ticks"],
                                       cycle=s["cycle"],ended=w["ended"],exit=w["exit"])
                self.event("first_exit",exit=s["first_exit"],rescan=sample(s["grant"]))
            if good:
                if w["action"]=="check":
                    s["inputs"][w["key"]] = sha(local(s,w["key"])/"inputs.json")
                s["done"].append(w["task"])
            elif not retry:
                failures.append(token)
            self.save()
            note(s,destination(w["task"]),event=w)
            print(w["ended"],token,w["status"],flush=True)
        require(not failures,failures)
        return active(s)

    def launch(self,task,budget=None,handle=None):
        s = self.s
        action,key = task.split(":")
        running,held = active(s)
        budget = budget or {}
        u = budget.get("uuid","")
        fds = [handle.fileno()] if handle else []
        require(task in ready(s) and all(w["task"]!=task for w in running) and idx.head()==s["code"]
                and signature()==s["signature"] and (action in GPU)==bool(u)
                and (not u or u in s["grant"].keys()-held),"dispatch")
        token = f"{action}-{key}-{len(s['workers']):04d}"
        argv = [sys.executable,"-B","-u","-m",ENTRY,"worker",token]
        log = Path(s["scratch"])/"logs"/(token+".log")
        log.parent.mkdir(exist_ok=True)
        env = dict(rt.runtime_env(task_id="fjs_"+s["batch"]),CUDA_VISIBLE_DEVICES=u,TRAFFICFLOW_BATCH_ID=s["batch"],
                   FUSION_BUDGET=json.dumps(budget),FUSION_TOKEN=token,FJS_CONTROL=str(ctl()),PYTHONHASHSEED="42",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8",FUSION_WORK_KEY=token,OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        w = dict(task=task,action=action,key=key,generation=s["generation"],token=token,argv=argv,status="dispatch",
                 started=idx.timestamp(),fds=fds,gpu_uuid=u,lock=s["locks"].get(u),budget=budget,
                 code=s["code"],cycle=s["cycle"],log=str(log))
        s["workers"][token] = w
        self.save()
        try:
            with log.open("x") as out:
                child = subprocess.Popen(argv,cwd=PROJECT,env=env,pass_fds=fds,start_new_session=True,
                                         stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        except Exception as exc:
            w.update(status="failed",error=str(exc),ended=idx.timestamp())
            self.save()
            note(s,destination(task),event=w)
            raise
        self.children[token] = child
        w.update(pid=child.pid,ticks=start_ticks(child.pid),status="running")
        require(w["ticks"],token)
        self.save()
        print(w["started"],token,child.pid,u,flush=True)

    def dispatch(self,task,held):
        s = self.s
        stage = "two" if task.startswith("joint:") else "test"
        require(hardware()==s["grant"],"physical inventory or authorization changed")
        cards = sample(s["grant"])
        for u,c in sorted(cards.items(),key=lambda kv:-kv[1]["free"]):
            if u in held or c["pids"]:
                continue
            peaks = [p["mib"] for p in s["history"] if p["model"]==c["name"] and p["stage"]==stage]
            peaks += [max(w.get("driver_peak",0),math.ceil(w["receipt"]["details"]["reserved"]/MIB)+1024)
                      for w in s["workers"].values() if w["status"]=="done" and w["gpu_uuid"]
                      and w["budget"]["model"]==c["name"] and w["budget"]["stage"]==stage]
            need = max(11264 if stage=="two" else 7168,math.ceil(max(peaks,default=0)*1.2))
            if not eligible(c,need):
                continue
            with Path(s["locks"][u]["path"]).open("r+") as fd:
                try:
                    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    s["contention"] += 1
                    self.event("contention",task=task,uuid=u,lock=s["locks"][u])
                    continue
                confirm_fd(fd.fileno(),u,s["locks"][u])
                require(hardware()[u]==s["grant"][u],u)
                fresh = sample([u])[u]
                if not eligible(fresh,need):
                    self.event("changed",task=task,uuid=u,card=fresh)
                    continue
                budget = dict(stage=stage,uuid=u,need=need,allocator=need-1024,margin=MARGIN,
                              pids={},growth=0,model=c["name"],peaks=peaks,probe=fresh)
                self.launch(task,budget,fd)
                # close our copy only. The worker holds this description through process exit.
                return True
        return False

    def run(self):
        s = self.s
        while True:
            s["cycle"] += 1
            running,held = self.poll()
            active_tasks = {w["task"] for w in running}
            todo = [task for task in ready(s) if task not in active_tasks]
            for task in todo:
                s["ready"].setdefault(task,idx.timestamp())
            if not running and not todo:
                break
            free = shutil.disk_usage(s["scratch"]).free
            available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])//1024**2
            cpus = min(12,max(1,len(os.sched_getaffinity(0))//5),max(0,(available-96)//12))
            self.event("dispatch",free=free,available_gib=available,cpus=cpus,held=sorted(held),ready=todo)
            if available>=96 and free>40*(1<<30):
                for task in todo:
                    if task.split(":")[0] not in GPU:
                        continue
                    if len(held)==len(s["grant"]) or not self.dispatch(task,held):
                        break
                    running,held = active(s)
                slots = cpus-sum(not w["gpu_uuid"] for w in running)
                for task in sorted(todo,key=lambda v:v.startswith("fit:")):
                    if task.split(":")[0] not in GPU and slots>0:
                        self.launch(task)
                        slots -= 1
            self.save()
            time.sleep(2+random.uniform(0,.35))
        require(set(s["done"])==set(graph()) and s["first_exit"] and 0<s["observed"]<=s["peak"]<=len(s["grant"]),
                "incomplete graph")
        s["status"] = "verified"
        self.save()


def main():
    CONTROLLER.set(QUEUE)
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","resume","worker","deliver","confirm"))
    parser.add_argument("token",nargs="?")
    parser.add_argument("--baseline")
    parser.add_argument("--compatible-from")
    args = parser.parse_args()
    if args.action=="worker":
        return worker(args.token)
    path = ctl()/"state.json"
    with (ctl()/"batch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=="start":
            require(not path.exists(),"use resume")
            s = initial(args.baseline)
            record(path,s)
        else:
            s = read(path)
            reconcile(s)
            if args.action in ("deliver","confirm"):
                from analysis.mstt_timee_fjs.report import deliver
                return deliver(s,args.action=="confirm")
            require(s["status"]!="verified" and signature()==s["signature"],"incompatible resume")
            if s["code"]!=idx.head():
                require(args.compatible_from==s["code"],"review revisions")
                idx.git("merge-base","--is-ancestor",s["code"],idx.head())
                s["code"] = idx.head()
        require(hardware()==s["grant"] and lock_inventory(s["grant"])==s["locks"],"UUID mapping changed")
        os.environ["TRAFFICFLOW_BATCH_ID"] = s["batch"]
        for j in s["jobs"].values():
            ed.remember_run(j["result_rel"])
        s["attempts"].append(dict(time=idx.timestamp(),pid=os.getpid(),ticks=start_ticks(os.getpid()),
                                  code=idx.head(),argv=[sys.executable,"-B","-u","-m",ENTRY,*sys.argv[1:]],
                                  python=sys.version,mask=os.getenv("CUDA_VISIBLE_DEVICES")))
        s["status"] = "running"
        q = Queue(s)
        q.save()
        try:
            q.run()
        except Exception:
            s["status"] = "failed"
            record(ctl()/("controller_error_"+str(os.getpid())+".json"),
                   dict(time=idx.timestamp(),traceback=traceback.format_exc()))
            q.save()
            raise


if __name__=="__main__":
    sys.exit(main())
