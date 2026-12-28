"""Run or resume exactly one four-frequency campaign. Controller owns every reservation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require
from MSTT.data.base_h1 import FREQUENCIES
from MSTT.reconstruction import protocol as rp, scheduler
from MSTT.reconstruction.protocol import immutable
from MSTT.reconstruction.scheduler import heartbeat, lease, process
from MSTT.run_h1_layer import check_lease, gpu_start
from . import devices, stages
from .plan import control, environment, event, load, work


def worker(plan,attempt):
    batch = plan["batch"]
    base, scratch = control(batch), work(batch)
    check_lease("MSTT_CONTROLLER",base/"controller.lock")
    check_lease("FOUR_UPSTREAM",rp.control(batch)/"controller.lock")
    state = scratch/"attempts"/attempt
    item = read(state/"job.json")
    slots = read(base/"dispatch.json")["active"]
    uid = item["uuid"]
    require(item["plan"] == identifier(plan) and slots[item["frequency"]]["attempt"] == attempt
            and len({j["uuid"] for j in slots.values() if j["uuid"]}) <= plan["hard_limit"] == 4,
            "worker reservation")
    with heartbeat(state/"heartbeat.json",dict(attempt=attempt, stage=item["stage"],uuid=uid)):
        try:
            print("worker",item["stage"],item["frequency"],idx.head(),sys.executable,dr.runtime_roots(),flush=True)
            require(bool(uid) == (item["stage"] in devices.GPU), item["stage"])
            if uid:
                require(uid in plan["devices"] and plan["devices"][uid] == item["index"],uid)
                check_lease("MSTT_LEASE",rt.gpu_lock_dir()/(uid+".lock"))
                # Python startup took time. Recheck under the inherited lock before touching CUDA.
                if not devices.scan(plan,item["stage"],set(),uid,item["policy"]):
                    record(state/"retreat.json",dict(reason="candidate changed during startup",at=time.time()))
                    return devices.RETRY
                gpu_start(state,item)
                with devices.watch(plan,item,state):
                    stages.run_stage(plan,item)
            else:
                require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU worker GPU visibility")
                stages.run_stage(plan,item)
            immutable(state/"ok.json",dict(attempt=attempt,code=idx.head(),at=time.time()))
        except BaseException:
            record(state/"failure.json",dict(error=traceback.format_exc(),at=time.time(),code=idx.head()))
            raise
    return 0


class Queue:
    def __init__(self,plan,master,upstream):
        self.plan, self.master, self.upstream = plan, master, upstream
        self.batch = plan["batch"]
        self.base, self.scratch = control(self.batch), work(self.batch)
        self.path = self.base/"dispatch.json"
        self.live, self.failed = {}, set()
        self.state = read(self.path) if self.path.is_file() else dict(plan=identifier(plan),active={},exits=[],max_cards=0)
        require(self.state["plan"] == identifier(plan), self.path)
        self.active = self.state["active"]
        # The inherited master lock prevents takeover while a worker is alive.
        for f,j in list(self.active.items()):
            pid = j.get("process")
            require(not pid or process(pid["pid"]) != pid, "live orphan")
            self.release(f,None)
        self.save()

    def cards(self):
        return [v["uuid"] for v in self.active.values() if v["uuid"]]

    def save(self):
        cards = self.cards()
        require(len(set(cards)) == len(cards) <= self.plan["hard_limit"] == 4,"physical UUID ceiling")
        self.state["max_cards"] = max(len(cards),self.state["max_cards"])
        record(self.path,self.state)

    def launch(self, f, stage, dep, uid="", candidate=None):
        require(f not in self.active and (not uid or uid not in self.cards() and len(self.cards())<4), f)
        item = dict(stage=stage,frequency=f,dependency=dep,attempt=uuid.uuid4().hex,uuid=uid,plan=identifier(self.plan),
                    code=idx.head(),reserved=time.time())
        self.active[f] = item
        self.save()
        lock = None
        try:
            env = rt.runtime_env(task_id="four_"+self.batch)
            env.update(MSTT_CONTROLLER=str(self.master.fileno()),FOUR_UPSTREAM=str(self.upstream.fileno()),
                       CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
            fds = [self.master.fileno(),self.upstream.fileno()]
            if uid:
                path = rt.gpu_lock_dir()/(uid+".lock")
                require(path.parent == Path(self.plan["lock_dir"]) and path.resolve() == path, path)
                lock = lease(path)
                if lock is None:
                    devices.log(self.plan, reason="UUID lock busy", uuid=uid, stage=stage)
                    return False
                require(uid in devices.authorized() and os.path.samestat(os.fstat(lock.fileno()), path.stat()), uid)
                checked = devices.scan(self.plan,stage,self.cards(),uid,candidate)
                if not checked:
                    return False
                item.update(policy=checked[0][1],lock=str(path),index=self.plan["devices"][uid])
                env.update(MSTT_LEASE=str(lock.fileno()),MSTT_GPU_INDEX=item["index"])
                fds.append(lock.fileno())
            if dep:
                scheduler.check_dependency(self.plan["upstream"],dep)
                require(not scheduler._done(self.plan["upstream"],dep),dep)
            else:
                require(stages.downstream(self.plan,self.plan["jobs"][f]) == stage,f)
            require(read(self.base/"identity.json")["plan"] == item["plan"], "batch plan")
            item.update(started=time.time(),log=f"{f}_{stage}_{item['attempt']}.log")
            self.save()
            state = self.scratch/"attempts"/item["attempt"]
            immutable(state/"job.json",item)
            log = self.scratch/"logs"/item["log"]
            log.parent.mkdir(parents=True,exist_ok=True)
            with log.open("xb") as stream:
                proc = subprocess.Popen([sys.executable,"-u","-m","MSTT.four_forecast","--batch",self.batch,
                                         "--worker",item["attempt"]],cwd=dr.code_root(),env=env,pass_fds=fds,
                                        stdout=stream,stderr=subprocess.STDOUT)
            self.live[f] = proc
            item["process"] = process(proc.pid)
            self.save()
            print(idx.timestamp(), "start", f,stage,uid,proc.pid,log,flush=True)
            return True
        finally:
            if lock:
                lock.close()
            if f not in self.live:
                self.active.pop(f)
                self.save()

    def release(self,f,code):
        item = self.active.pop(f)
        path = self.scratch/"attempts"/item["attempt"]
        if code == 0:
            require(read(path/"ok.json")["attempt"] == item["attempt"],path)
        ran = (path/"started.json").is_file()
        item.update(exit=code, ended=time.time(),ran=ran)
        if (path/"peak.json").is_file():
            item["peak"] = read(path/"peak.json")
            if code == 0 and ran:
                immutable(self.base/"peaks"/(item["attempt"]+".json"),item["peak"])
        if (path/"retreat.json").is_file():
            item["retreat"] = read(path/"retreat.json")["reason"]
        self.state["exits"].append(item)
        self.save()
        print(idx.timestamp(),"exit",f,item["stage"],code,item.get("peak",{}),flush=True)
        if code not in (0,None,devices.RETRY):
            self.failed.add(f)
            event(self.plan,"failure_"+item["attempt"],self.plan["jobs"][f],failure=item["log"])
        elif code==0 and item["stage"] in ("train","open","finish","finish_cpu"):
            event(self.plan,"progress",self.plan["jobs"][f],detail=item["stage"]+" 已完成，继续下一阶段")

    def run(self,jobs=None):
        upstream = jobs is not None
        pending = {self.plan["upstream"]["cases"][j["case"]]["frequency"]:j for j in (jobs or [])}
        while True:
            for f,proc in list(self.live.items()):
                if proc.poll() is not None:
                    self.live.pop(f)
                    self.release(f,proc.returncode)
            todo = {}
            for f in FREQUENCIES:
                if f in self.active or f in self.failed:
                    continue
                if upstream:
                    if f in pending and not scheduler._done(self.plan["upstream"],pending[f]):
                        todo[f] = pending[f]["stage"]
                else:
                    stage = stages.downstream(self.plan,self.plan["jobs"][f])
                    if stage:
                        todo[f] = stage
            record(self.base/"progress.json",dict(at=idx.timestamp(),todo=todo,failed=sorted(self.failed),
                   active={f:j["stage"] for f,j in self.active.items()},cards=self.cards()))
            if not self.live and not todo:
                require(not self.failed, f"inspect failed attempts for {self.failed}")
                return
            capacity = scheduler._capacity(dict(max_io_workers=6, cpu_per_worker=4, memory_gib_per_worker=24),6)
            # Finish CPU publications immediately, with at most two bulk CPU workers.
            launched = False
            for f,stage in sorted(todo.items(),key=lambda kv:kv[1]!="publish"):
                if len(self.active)>=capacity:
                    break
                if stage not in devices.GPU and len(self.active)-len(self.cards())<2:
                    launched |= self.launch(f,stage,None)
            scanned = set()
            for f,stage in todo.items():
                if len(self.cards())>=4 or len(self.active)>=capacity:
                    break
                if stage not in devices.GPU or stage in scanned:
                    continue
                scanned.add(stage)
                for uid,candidate in devices.scan(self.plan,stage,self.cards()):
                    if self.launch(f,stage,pending.get(f),uid,candidate):
                        launched = True
                        break
                if launched:
                    break
            if not launched:
                time.sleep(2 if self.live else 12)


def controller(batch, fields):
    base = control(batch)
    lock = lease(base/"controller.lock")
    require(lock, "live batch controller or child")
    with lock:
        upstream = lease(rp.control(batch)/"controller.lock")
        require(upstream, "upstream controller busy")
        with upstream, heartbeat(base/"controller.json",dict(start=time.time(),code=idx.head(),command=sys.argv)):
            plan = load(batch, fields, devices.authorized())
            if (base/"complete.json").exists():
                from .audit import verify
                verify(plan,read(base/"complete.json"))
                return
            event(plan,"plan",detail="16 项复用、4 项新训、两组对照零训练，最多四卡")
            queue = Queue(plan,lock,upstream)
            stages.Assembly(plan,queue).prepare_opening()
            queue.run()
            from .audit import deliver, verify
            result = deliver(plan)
            verify(plan,result)
            immutable(base/"complete.json",result)
            print("complete",result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True)
    parser.add_argument("--worker")
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    fields = environment(batch)
    if args.worker:
        return worker(load(batch,fields),rt.validate_task_id(args.worker))
    try:
        controller(batch,fields)
    except BaseException as exc:
        path = work(batch)/"failures"/(str(time.time_ns())+".json")
        record(path,dict(time=time.time(),error=traceback.format_exc(),code=idx.head()))
        if (control(batch)/"plan.json").exists():
            event(read(control(batch)/"plan.json"),"controller_"+path.stem,failure=exc)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
