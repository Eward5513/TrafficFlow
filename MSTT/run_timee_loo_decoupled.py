"""Foreground GPU1 queue. Training, publication, independent receipts and paired replay."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0,str(PROJECT))

from data_root import code_root, output_root, tmp_root, runtime_roots, assert_not_code_root_output
from task_runtime import scheduler_dir, runtime_env
from MSTT.run_timee_loo_ffn_softmix import (
    require, read, now, live, write_json, start_ticks, resources, lease_card, visible_uuids, GIB,
    THREAD_ENV_KEYS, MAX_THREADS, apply_thread_cap, query_gpus, FREQUENCIES, assess, RATE, TASK,
)

EXPERIMENT = "timee_road4_loo_decoupled_12_v1"
BRANCH = "exp/mstt-functional-routing"
from experiment_archive import cpu_root, RESULTS


def invoke(state, path, ticket):
    """Only workers compute. No worker edits the controller state."""
    action = ticket["action"]
    if action in ("panel","replay","statistics"):
        from analysis.mstt_timee_loo_decoupled.pipeline import worker
        worker(state, ticket)
        return
    from MSTT.loo_protocol import configuration
    from MSTT.train import mstt_locations, resolve_output_root, publish_mstt_run
    from MSTT.trainer import train_task, finalize_run, release_resume_files
    from task_runtime import begin_task
    from analysis.mstt_timee_loo_decoupled.delivery import archive
    from analysis.mstt_timee_loo_ffn_softmix.delivery import destination

    job = next(j for j in state["jobs"] if j["key"] == ticket["job"])
    spec = job["spec"]
    if action == "archive":
        archive(state,job,path.parent)
        return
    cfg = configuration(state, job)
    places = mstt_locations(cfg,TASK,RATE,resolve_output_root(cfg))
    require(str(places["result_rel"]) == spec["result_rel"], spec)
    temp = Path(spec["temp_run"])
    if action == "publish":
        require(destination() == state["mount"],"mount changed")
        publish_mstt_run(places)
    elif action == "finish":
        finalize_run(temp,device="cuda:0" if ticket["gpu_uuid"] else "cpu")
        release_resume_files(temp)
    else:
        import torch
        require(action in ("fresh","resume") and not Path(spec["official_run"]).exists()
                and (temp.exists() == (action=="resume")),job["key"])
        torch.cuda.set_device(0)
        torch.empty(1,device="cuda:0")
        begin_task(spec["run_id"])
        base = places["official_base"].relative_to(output_root()).as_posix()
        cfg.update(device="cuda:0",official_output_root=base,output_root=base)
        train_task(cfg, task=TASK, rate=RATE, output_root=places["write_base"],
                   resume=temp/"last_checkpoint.pt" if action=="resume" else None)


class Queue:
    def __init__(self, path, state, bases):
        self.path, self.state, self.bases = path, state, bases
        self.children = {}
        self.work = state.setdefault("workers",{})
        self.visible = set()
        self.allowed = None
        if state["stage"] not in ("audit_commit","completed"):
            self.visible = visible_uuids()
            state["visible_uuids"] = sorted(self.visible)
            cards = query_gpus(check_compute_mode=True)
            require(self.visible and any(c["uuid"] in self.visible for c in cards.values()),
                    "no accessible GPU UUID")
            require(os.sched_getaffinity(0), "no CPU affinity")
        for key,w in self.work.items():
            if w["status"] == "launching":
                # The worker cannot start computation until its PID and ticks are durable.
                w.update(status="pending")
            if w["status"] == "running":
                self.alive(w)
            if w["status"] == "failed":
                w.setdefault("failures",[]).append(dict(error=w["error"],ended=w["ended"]))
                w["status"] = ("pending" if w["action"] in ("panel","replay","statistics","archive")
                               else "interrupted")

    @staticmethod
    def alive(w):
        return live(dict(w,spec=dict(run_id=w["key"])))

    def save(self):
        state = self.state
        state.update(updated=now(),published=sum(j["status"]=="published" for j in state["jobs"]),
                     verified=sum(j["cpu2_backup"]=="verified" for j in state["jobs"]))
        write_json(self.path,state)

    def submit(self,key,action,gpu,**kwargs):
        w = self.work.setdefault(key,dict(key=key,action=action,needs_gpu=gpu,status="pending",
                                          queued_at=time.time(),**kwargs))
        require(w["action"]==action and w["needs_gpu"]==gpu and all(w[k]==v for k,v in kwargs.items()),key)

    def launch(self,w,cpus,lease):
        gpu = lease.uuid if lease else ""
        env = runtime_env()
        env.update(CUDA_VISIBLE_DEVICES=gpu, MSTT_NUM_THREADS=str(len(cpus)),
                   **{k:str(len(cpus)) for k in THREAD_ENV_KEYS})
        argv = [sys.executable,"-u","-m","MSTT.run_timee_loo_decoupled","worker",w["key"]]
        log = self.path.parent/"logs"/(w["key"]+".log")
        log.parent.mkdir(exist_ok=True)
        if lease:
            lease.handle.seek(0)
            lease.handle.truncate()
            lease.handle.write(json.dumps(dict(queue=EXPERIMENT,worker=w["key"],pid=os.getpid(),time=now()))+"\n")
            lease.handle.flush()
        w.update(argv=argv,gpu_uuid=gpu,cpus=cpus,log=str(log),started=now(),started_at=time.time(),
                 status="launching",wait_seconds=time.time()-w["queued_at"],last_wait=w.get("wait"),wait=None)
        self.save()
        with log.open("a",encoding="utf-8") as stream:
            print(now(), w, file=stream, flush=True)
            child = subprocess.Popen(["taskset","--cpu-list",",".join(map(str,cpus)),*argv],
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=PROJECT,
                start_new_session=True,pass_fds=(lease.handle.fileno(),) if lease else ())
        w.update(status="running",pid=child.pid,ticks=start_ticks(child.pid))
        self.children[w["key"]] = child
        self.save()

    def poll(self):
        for key,w in self.work.items():
            if w["status"] != "running":
                continue
            child = self.children.get(key)
            if (child is not None and child.poll() is None) or (child is None and self.alive(w)):
                from MSTT.run_time_decomposition import rss_bytes
                w["peak_rss"] = max(w.get("peak_rss",0),rss_bytes(w["pid"]))
                continue
            self.children.pop(key,None)
            rc = child.returncode if child else None
            # Reconcile an orphan through its files, never assume its exit code.
            status = "failed" if rc else "done"
            if rc is None:
                status = ("pending" if w["action"] in ("panel","statistics","replay","archive")
                          else "interrupted")
            w.update(status=status, exit_code=rc, ended=now(), seconds=time.time()-w["started_at"])
            if rc:
                w["error"] = f"exit {rc}, inspect {w['log']}"

    def dispatch(self):
        pending = [w for w in self.work.values() if w["status"]=="pending" and
                   (self.allowed is None or w["key"] in self.allowed)]
        active = [w for w in self.work.values() if w["status"]=="running"]
        if pending:
            gate = self.state["resources"] = resources(active)
            gate["io"] = float(Path("/proc/pressure/io").read_text().split("full avg10=")[1].split()[0])
            cpus = gate["cpus"][:]
            memory = gate["headroom"]
            slots = sum(w["needs_gpu"] for w in pending)
            for w in sorted(pending,key=lambda x:(x["needs_gpu"],not x.get("priority"))):
                lease = None
                if not cpus or memory < 16*GIB or max(gate["io"],gate["pressure"]) > 20:
                    w["wait"] = "CPU, RAM or I/O pressure"
                    continue
                threads = 1
                if w["needs_gpu"]:
                    lease,cards = lease_card(self.visible-{j["gpu_uuid"] for j in active})
                    if not lease:
                        w["wait"] = "idle visible GPU, memory and UUID lock"
                        continue
                    threads = min(MAX_THREADS,max(1,len(cpus)//min(cards,slots)))
                    slots -= 1
                try:
                    self.launch(w,cpus[:threads],lease)
                    active.append(w)
                    del cpus[:threads]
                    memory -= 16*GIB
                finally:
                    if lease:
                        lease.handle.close()
        stage = self.state["stage"]
        peak = self.state.setdefault("peak_concurrency",{}).setdefault(stage,dict(cpu=0,gpu=0,workers=0))
        peak.update(cpu=max(peak["cpu"],sum(len(w["cpus"]) for w in active)),
                    gpu=max(peak["gpu"],sum(w["needs_gpu"] for w in active)),
                    workers=max(peak["workers"],len(active)))
        self.save()
        if active or pending:
            time.sleep(15 if pending else 3)
            return True
        return False

    def drain(self):
        while True:
            self.poll()
            if not self.dispatch():
                break
        failed = [w["error"] for w in self.work.values() if w["status"]=="failed"]
        require(not failed,failed)

    def training(self):
        from MSTT.loo_protocol import configuration, parent
        from MSTT.run_contract import BEST, checkpoint_epoch, sha256_file
        from task_runtime import read_publish_status
        jobs = self.state["jobs"]
        by_key = {j["key"]:j for j in jobs}
        for j in jobs:
            if j["status"] != "published":
                j["status"] = "pending"
            j.pop("error",None)
        checked = set()
        while True:
            self.poll()
            self.allowed = set()
            for j in jobs:
                key, spec = j["key"],j["spec"]
                if j.get("error"):
                    continue
                try:
                    if j["role"] == "S2":
                        first = by_key["S1-"+j["frequency"]]
                        if first["key"] not in checked:
                            j["wait"] = first["key"]
                            continue
                        require(j["identity"]["parent"] in (None,first["winner"]),key)
                        j["identity"]["parent"] = first["winner"]
                    if key not in checked:
                        w = self.work.get(j.get("worker"))
                        if w and w["status"] in ("running","launching","pending"):
                            self.allowed.add(w["key"])
                            j["status"] = w["status"]
                            progress = Path(spec["temp_run"])/"training_history.json"
                            if w["action"] in ("fresh","resume") and progress.exists():
                                j["epochs"] = len(read(progress))
                            continue
                        cfg = configuration(self.state,j,self.bases[j["frequency"]])
                        final = Path(spec["official_run"])
                        temp = Path(spec["temp_run"])
                        if final.exists() and temp.exists():
                            from task_runtime import _same_tree
                            require(_same_tree(temp,final),f"conflicting trees {final} {temp}")
                            action,gpu = "publish",False
                        else:
                            action,gpu = assess(j,cfg)
                        if final.exists():
                            require(action in ("published","publish"), f"damaged official result {final}")
                            publication = read_publish_status(spec["run_id"]) or {}
                            if publication.get("phase") != "published" or publication.get("cleanup")=="pending":
                                action,gpu = "publish",False
                        if action != "published":
                            require(not w or w["status"] != "failed",w.get("error") if w else key)
                            require(not w or w["status"] != "done" or
                                    (w["action"] != "publish" and action == "publish"),f"no progress {key}")
                            j.update(attempt=j["attempt"]+1,status="pending",wait=None)
                            token = f"{key}_{spec['run_id']}_{j['attempt']}_{action}"
                            j.update(worker=token)
                            j.setdefault("logs",[]).append(str(self.path.parent/"logs"/(token+".log")))
                            j["log"] = j["logs"][0]
                            self.submit(token,action,gpu,job=key,priority=j["role"]=="S2")
                            self.allowed.add(token)
                            continue
                        winner = parent(final,spec["result_rel"],checkpoint_epoch(final/BEST)+1,sha256_file(final/BEST))
                        require(j.get("winner",winner) == winner,final)
                        j.update(status="published",winner=winner,epochs=100,wait=None)
                        checked.add(key)
                        token = f"archive_{key}_{spec['run_id']}"
                        self.submit(token,"archive",False,job=key)
                        j["backup_worker"] = token
                        if self.work[token]["status"] == "done":
                            self.work[token]["status"] = "pending"
                    self.allowed.add(j["backup_worker"])
                    archive = self.work[j["backup_worker"]]
                    if archive["status"] == "done":
                        receipt = self.path.parent/"receipts"/(spec["run_id"]+".json")
                        data = read(receipt)
                        require(data["identity"] == j["identity"] and data["status"] == "verified",receipt)
                        sha = sha256_file(receipt)
                        require(j.get("receipt_sha256",sha)==sha,receipt)
                        j.update(cpu2_backup="verified",receipt=str(receipt),receipt_sha256=sha)
                    elif archive["status"] == "failed":
                        j.update(cpu2_backup="failed",error=archive["error"])
                except Exception as exc:
                    j["error"] = repr(exc)
            if not self.dispatch():
                break
        require(self.state["published"] == self.state["verified"] == 12
                and not any(j.get("error") for j in jobs),f"training or archive blocked, see {self.path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("start","resume","status","worker"))
    parser.add_argument("token",nargs="?")
    args = parser.parse_args()
    path = tmp_root()/"trafficflow/control"/EXPERIMENT/"state.json"
    if args.action == "status":
        print(json.dumps(read(path),ensure_ascii=False,indent=2))
        return
    require(code_root() == PROJECT == Path.cwd().resolve() and socket.gethostname().split(".")[0].lower()=="gpu1",
            "use GPU1 and set TRAFFICFLOW_CODE_ROOT to this checkout")
    require(os.getenv("MSTT_AFR_DIRECT") != "1" and shutil.which("taskset"),"unset MSTT_AFR_DIRECT, check taskset")
    if args.action == "worker":
        apply_thread_cap()
        for _ in range(120):
            state = read(path)
            ticket = state["workers"][args.token]
            if ticket["status"] != "launching":
                break
            time.sleep(.25)
        require(ticket["status"]=="running" and ticket["pid"]==os.getpid()
                and ticket["ticks"]==start_ticks(os.getpid()),"stale worker")
        from MSTT.loo_protocol import PLAN, CONFIG
        from MSTT.run_contract import sha256_file
        from analysis.mstt_timee_loo_ffn_softmix.delivery import destination, git
        require(sha256_file(PLAN)==state["signature"]["plan"] and sha256_file(CONFIG)==state["signature"]["base"]
                and git("rev-parse","HEAD")==state["revision"] and destination()==state["mount"],
                "batch source or mount changed")
        with (path.parent/(args.token+".lock")).open("a+") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            invoke(state,path,ticket)
        return
    os.environ["MSTT_NUM_THREADS"] = "1"
    apply_thread_cap()
    from MSTT.loo_protocol import PLAN, CONFIG, matrix
    from MSTT.run_contract import sha256_file
    from analysis.mstt_timee_loo_decoupled.delivery import capacity, destination, git, deliver
    from analysis.mstt_timee_loo_decoupled.pipeline import audit
    from analysis.mstt_timee_loo_ffn_softmix.common import network
    for root in (output_root(),tmp_root()):
        assert_not_code_root_output(root,what="LOO tasks")
        require(root.is_dir() and os.access(root,os.W_OK|os.X_OK),root)
    with (scheduler_dir(EXPERIMENT)/"controller.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(git("branch","--show-current") == BRANCH and git("var","GIT_AUTHOR_IDENT")
                and git("var","GIT_COMMITTER_IDENT") and read(PLAN)["batch"]==EXPERIMENT,BRANCH)
        head = git("rev-parse","HEAD")
        for directory in ("index","HEAD","objects","refs/heads/"+BRANCH):
            check = PROJECT/git("rev-parse","--git-path",directory)
            while not check.is_dir():
                check = check.parent
            require(os.access(check,os.W_OK|os.X_OK),f"Git metadata not writable at {check}")
        signature = dict(experiment=EXPERIMENT,roots=runtime_roots(),python=sys.executable,
                         plan=sha256_file(PLAN),base=sha256_file(CONFIG))
        mount = destination()
        require(cpu_root() == Path(mount["root"]), "CPU2 root changed")
        starting = args.action == "start"
        if starting:
            require(not path.exists() and not (path.parent/"logs").exists(),"batch exists, use resume")
            state = dict(revision=head,signature=signature,stage="training",mount=mount,started=now())
        else:
            state = read(path)
            require(state["signature"] == signature and state["mount"] == mount,"configuration or mount changed")
            require(state["revision"] == head or state["stage"] in ("audit_commit","completed"),"HEAD changed")
        require(not git("diff","HEAD","--name-only","--","MSTT","data_root.py","task_runtime.py",
                        "reimplementation/common","analysis/mstt_timee_loo_ffn_softmix",
                        "analysis/mstt_timee_loo_decoupled",":(exclude)analysis/mstt_timee_loo_decoupled/report"),
                "uncommitted source changes")
        state.update(controller=dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),started=now()),error=None)
        bases = matrix(state,starting)
        batch = state["jobs"][0]["spec"]["run_id"]
        os.environ["TRAFFICFLOW_BATCH_ID"] = batch
        root = cpu_root()/RESULTS/".audit-work/mstt_timee_loo_decoupled"/batch
        scratch = tmp_root()/"trafficflow/tasks"/("audit_loo_"+batch)
        require(root.resolve()==root and scratch.resolve()==scratch and
                (not starting or (not root.exists() and not scratch.exists())),root)
        if starting:
            state.update(audit=str(root),scratch=str(scratch))
            state["capacity_start"] = capacity(state,bases)
        require(state["audit"] == str(root) and state["scratch"] == str(scratch),root)
        if state["stage"] not in ("audit_commit","completed"):
            net = network(bases[FREQUENCIES[0]])
        try:
            queue = Queue(path,state,bases)
            queue.save()
            if state["stage"]=="training":
                queue.training()
                state["capacity_audit"] = capacity(state,bases)
                state["stage"] = "audit"
                queue.save()
            else:
                from analysis.mstt_timee_loo_decoupled.delivery import archive
                for job in state["jobs"]:
                    require(sha256_file(job["receipt"]) == job["receipt_sha256"], job["receipt"])
                    archive(state,job,path.parent)
            if state["stage"] not in ("audit_commit","completed"):
                audit(queue,net)
                state["stage"] = "audit_commit"
                queue.save()
            require(state["published"] == state["verified"] == 12 and read(root/"qc.json")["passed"],root)
            deliver(state,path)
            state.update(stage="completed",ended=now())
            queue.save()
            print(path.parent,root,[j["spec"]["official_run"] for j in state["jobs"]],state["report_commit"])
        except BaseException as exc:
            state.update(error=repr(exc),updated=now())
            from experiment_delivery import audit_failure
            audit_failure("mstt_timee_loo_decoupled", exc, batch=batch)
            write_json(path,state)
            raise


if __name__ == "__main__":
    main()
