"""One GPU4 dispatcher for all 24 runs and CPU-only consumers, including crash recovery."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import data_root as dr
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require
from MSTT.data.base_h1 import FREQUENCIES
from MSTT.reconstruction.protocol import immutable
from MSTT.reconstruction.scheduler import _capacity, heartbeat, lease, process
from MSTT.run_h1_layer import check_lease, gpu_start
from . import devices, stages
from .devices import policy
from .plan import control, environment, event, flag, joint, load, partition, work

ENTRY = "MSTT.downstream_h1"


def worker(plan,attempt):
    base = control(plan["batch"])
    state = work(plan["batch"])/"attempts"/attempt
    item = read(state/"job.json")
    key,stage,uid = item["key"],item["stage"],item["uuid"]
    check_lease("DOWN_JOB",base/"leases"/(attempt+".lock"))
    slots = read(base/"dispatch.json")["active"]
    cards = [v["uuid"] for v in slots.values() if v["uuid"]]
    require(item["plan"]==identifier(plan) and slots[key]["attempt"]==attempt and slots[key]["uuid"]==uid
            and len(cards)==len(set(cards))<=plan["hard_limit"]==4 and item["code"]==idx.head(),"reservation")
    record(state/"pid.json",process(os.getpid()))
    with heartbeat(state/"heartbeat.json",dict(attempt=attempt,stage=stage,uuid=uid)):
        try:
            print(idx.timestamp(),key,stage,idx.head(),sys.executable,dr.runtime_roots(),flush=True)
            require(bool(uid)==(stage in devices.GPU) and os.environ["CUDA_VISIBLE_DEVICES"]==uid,stage)
            if uid:
                check_lease("MSTT_LEASE",rt.gpu_lock_dir()/(uid+".lock"))
                if not devices.scan(plan,{key:stage},cards,uid,item["policy"]):
                    record(state/"retreat.json",dict(reason="changed before CUDA",at=time.time()))
                    return policy.RETRY
                gpu_start(state,item)
                with policy.watch(plan,item,state,logger=devices.log):
                    stages.execute(plan,key,stage)
            else:
                stages.execute(plan,key,stage)
            immutable(state/"ok.json",dict(attempt=attempt,code=idx.head(),at=time.time()))
            return 0
        except BaseException:
            record(state/"failure.json",dict(error=traceback.format_exc(),at=time.time(),code=idx.head()))
            raise


class Queue:
    def __init__(self,plan):
        self.plan,self.batch = plan,plan["batch"]
        self.base,self.work = control(self.batch),work(self.batch)
        self.path = self.base/"dispatch.json"
        self.live = {}
        self.state = read(self.path) if self.path.exists() else dict(plan=identifier(plan),active={},exits=[],
                    max_cards=0,failed={},retries=[])
        self.active = self.state["active"]
        require(self.state["plan"]==identifier(plan),self.path)
        self.save()
        self.collect()

    def cards(self):
        return [v["uuid"] for v in self.active.values() if v["uuid"]]

    def save(self):
        cards = self.cards()
        require(len(cards)==len(set(cards))<=self.plan["hard_limit"]==4,"physical UUID cap")
        self.state["max_cards"] = max(self.state["max_cards"],len(cards))
        record(self.path,self.state)

    def launch(self,key,stage,uid="",candidate=None):
        require(key not in self.active and (not uid or uid not in self.cards() and len(self.cards())<4),key)
        attempt = uuid.uuid4().hex
        item = dict(attempt=attempt,key=key,stage=stage,uuid=uid,plan=identifier(self.plan),
                    reserved=time.time(),code=idx.head())
        self.active[key] = item
        self.save()
        lock = None
        ticket = lease(self.base/"leases"/(attempt+".lock"))
        try:
            env = rt.runtime_env(task_id=self.batch)
            env.update(DOWN_JOB=str(ticket.fileno()),CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",PYTHONHASHSEED="42")
            fds = [ticket.fileno()]
            if uid:
                path = rt.gpu_lock_dir()/(uid+".lock")
                require(path.parent==Path(self.plan["lock_dir"]) and path.resolve()==path,path)
                lock = lease(path)
                if lock is None:
                    item["cancel"] = "UUID lock busy"
                    return False
                require(uid in policy.authorized() and os.path.samestat(os.fstat(lock.fileno()),path.stat()),uid)
                checked = devices.scan(self.plan,{key:stage},self.cards(),uid,candidate)
                if not checked:
                    item["cancel"] = "changed under lock"
                    return False
                item.update(policy=checked[0][-1],lock=str(path),index=self.plan["devices"][uid])
                env.update(MSTT_LEASE=str(lock.fileno()),MSTT_GPU_INDEX=item["index"])
                fds.append(lock.fileno())
            require(stages.todo(self.plan).get(key)==stage and len(self.cards())<=4
                    and read(self.base/"identity.json")["plan"]==item["plan"],key)
            item.update(started=time.time(),log=f"{key}_{stage}_{attempt}.log")
            self.save()
            immutable(self.work/"attempts"/attempt/"job.json",item)
            path = self.work/"logs"/item["log"]
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as log:
                proc = subprocess.Popen([sys.executable,"-u","-m",ENTRY,"--batch",self.batch,"--worker",attempt],
                         cwd=dr.code_root(),pass_fds=fds,env=env,stdout=log,stderr=subprocess.STDOUT)
            self.live[key] = proc
            item["process"] = process(proc.pid)
            self.save()
            print(idx.timestamp(),"launch",key,stage,uid,proc.pid,path,flush=True)
            return True
        finally:
            if lock:
                lock.close()
            ticket.close()
            if key not in self.live:
                item.update(ended=time.time(),cancel=item.get("cancel","launch interrupted"))
                devices.log(self.plan,cancelled=item)
                self.state["exits"].append(self.active.pop(key))
                self.save()

    def collect(self):
        for key,x in list(self.active.items()):
            attempt = x["attempt"]
            state = self.work/"attempts"/attempt
            if key in self.live:
                rc = self.live[key].poll()
                if rc is None:
                    continue
                self.live.pop(key)
            else:
                # A ticket spans spawn to process exit, including the interval before PID persistence.
                ticket = lease(self.base/"leases"/(attempt+".lock"))
                if not ticket:
                    if (state/"pid.json").exists():
                        x["process"] = read(state/"pid.json")
                        self.save()
                    continue
                ticket.close()
                pid = x.get("process")
                if pid and process(pid["pid"])==pid:
                    continue
                rc = 0 if (state/"ok.json").exists() else policy.RETRY if (state/"retreat.json").exists() else None
            x.update(ended=time.time(),exit=rc,ran=(state/"started.json").is_file())
            if rc==0:
                require(read(state/"ok.json")["attempt"]==attempt,state)
            if (state/"peak.json").exists():
                x["peak"] = read(state/"peak.json")
                if rc==0 and x["ran"] and x["peak"]["driver_self"]>0:
                    job = self.plan["jobs"][key]
                    immutable(self.base/"peaks"/(attempt+".json"),dict(**x["peak"],**devices.signature(job),
                              source=job["source"],evidence=attempt))
            if rc==policy.RETRY:
                x["retreat"] = read(state/"retreat.json")["reason"]
            elif rc!=0:
                self.state["failed"][key] = attempt
            self.state["exits"].append(self.active.pop(key))
            self.save()
            print(idx.timestamp(),"exit",key,x["stage"],rc,x.get("retreat",x.get("peak")),flush=True)
            if rc not in (0,policy.RETRY):
                event(self.plan,"failure_"+attempt,key,x["stage"],failure=x.get("log","interrupted"))
            elif rc==0 and x["stage"] in devices.GPU:
                event(self.plan,"progress",key,x["stage"]+" 已完成，继续按关卡交付")

    def run(self):
        while True:
            self.collect()
            failed = self.state["failed"]
            for key,attempt in list(failed.items()):
                retry = self.base/"retry"/(attempt+".json")
                if retry.exists():
                    self.state["retries"].append(read(retry))
                    failed.pop(key)
                    self.save()
            tasks = stages.todo(self.plan)
            blocked = {x["stage"] for x in self.state["exits"] if x["attempt"] in failed.values()}
            todo = {k:v for k,v in tasks.items() if k not in self.active and k not in failed and v not in blocked}
            record(self.base/"progress.json",dict(at=idx.timestamp(),todo=tasks,failed=failed,cards=self.cards(),
                   active={k:x["stage"] for k,x in self.active.items()}))
            if not self.active and not todo:
                require(not failed, f"inspect and explicitly retry {failed}")
                require(all(flag(self.plan,k,"audit").exists() for k in self.plan["jobs"])
                        and all(flag(self.plan,f,"paired").exists() for f in FREQUENCIES),"unresolved dependencies")
                return
            capacity = _capacity(dict(cpu_per_worker=4,memory_gib_per_worker=32,max_io_workers=6),6)
            launched = False
            for key,stage in sorted(todo.items(),key=lambda x:(x[1]!="publish",x[1]=="prepare","_Q_" not in x[0])):
                if len(self.active)>=capacity or len(self.active)-len(self.cards())>=2:
                    break
                if stage not in devices.GPU:
                    launched |= self.launch(key,stage)
            gpu = {k:v for k,v in todo.items() if v in devices.GPU}
            if gpu and len(self.cards())<4 and len(self.active)<capacity:
                for _,key,uid,d in devices.scan(self.plan,gpu,self.cards()):
                    if len(self.cards())>=4 or len(self.active)>=capacity:
                        break
                    if key not in self.active and uid not in self.cards():
                        launched |= self.launch(key,gpu[key],uid,d)
            if not launched:
                time.sleep(12 if gpu else 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True)
    parser.add_argument("--worker")
    parser.add_argument("--retry",nargs="+")
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    fields = environment(batch)
    base = control(batch)
    if args.worker:
        return worker(load(batch,fields),rt.validate_task_id(args.worker))
    if args.retry:
        state = read(base/"dispatch.json")
        for attempt in args.retry:
            require(attempt in state["failed"].values(),attempt)
            record(base/"retry"/(attempt+".json"),dict(attempt=attempt,time=idx.timestamp(),code=idx.head()))
        return 0
    lock = lease(base/"controller.lock")
    require(lock,"live controller")
    with lock, heartbeat(base/"controller.json",dict(start=time.time(),code=idx.head(),command=sys.argv)):
        plan = fields
        try:
            plan = load(batch,fields,policy.authorized())
            from .report import deliver, verify
            if (base/"complete.json").exists():
                verify(plan,read(base/"complete.json"))
                return
            event(plan,"plan","all","24 项新训、四频各六项，复用原预测与上游，四卡硬上限")
            for name,receipt in plan["references"].items():
                event(plan,"reuse",name,"沿用主轮与来源，逐点复算在开测后独立执行",receipt)
            queue = Queue(plan)
            if not (joint(plan)/"groups.json").exists():
                partition(plan)
            queue.run()
            result = deliver(plan)
            verify(plan,result)
            immutable(base/"complete.json",result)
            print("complete",result["archive"],flush=True)
        except BaseException as exc:
            path = work(batch)/"failures"/(str(time.time_ns())+".json")
            record(path,dict(time=time.time(),error=traceback.format_exc(),code=idx.head()))
            event(plan,"controller",path.stem,"保留现场供同批恢复",failure=exc)
            raise
    return 0


if __name__=="__main__":
    sys.exit(main())
