"""Single GPU4 dispatcher, with a permanent batch cap across training and replay."""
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
from uuid import uuid4

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import GIB, check_mount, guard_writes, resources
from MSTT.count_protocol import publish, train
from MSTT.projection_aux_truth import trace_targets
from MSTT.projection_aux_protocol import (BATCH, BRANCH, LIMIT, NAME, OPS, OUT, PLAN, ROOT, SCRATCH, STATUS,
                                          graph, index_training, plan, product, read, receipt, require, versions, write)
from MSTT.run_local_observation_calibration import environment, hardware, room, snapshot, valid_card
from MSTT.run_observation_correction import idle
from MSTT.run_time_decomposition import GpuLease, cmdline, start_ticks

MODULE = "MSTT.run_projection_aux"
STOP = OPS/"STOP"


def stage_version(stage, code):
    names = []
    if stage == "freeze":
        names = ["freeze", "replay_base"]
    elif stage.startswith(("validation", "test")):
        names = ["replay", "replay_base", "audit_base"]
    elif stage == "fit":
        names = ["fit", "calibrate_base"]
    elif stage == "score":
        names = ["score", "calibrate_base"]
    elif stage in ("summary","deliver"):
        names = ["report"]
    return ar.identifier([code["training"], {k:code["audit"][k] for k in names}])


def gpu_needed(stage, key):
    if stage.endswith("_infer"):
        return bool(product(stage.replace("_infer","_sources"),key)["missing"])
    return stage == "train"


def execute(req, batch, folder):
    stage, key = req["stage"], req["key"]
    if stage == "train":
        job = batch["jobs"][key]
        result = train(job, folder)
        index_training(job, "100 轮和原生评估完成，等待发布")
        return result
    if stage == "archive":
        return publish(batch["jobs"][key], BATCH)
    from analysis.mstt_observation_correction.projection_aux import freeze, replay, fit, score, report
    if stage.startswith(("test","validation")):
        return replay.run(batch, key, req)
    fn = {"freeze":freeze.run, "fit":fit.run, "score":score.run,
          "summary":report.summary, "deliver":report.deliver}[stage]
    return fn(batch, key, req)


def identity(path):
    s = path.stat()
    return dict(path=str(path.resolve()), dev=s.st_dev, inode=s.st_ino)


def lock_path(uid):
    return runtime.gpu_lock_dir()/(uid+".lock")


def verify_lock(row, pid):
    uid = row["uuid"]
    if not uid:
        return
    path = lock_path(uid)
    require(identity(path) == row["lock"] and os.path.samestat(
        Path(f"/proc/{pid}/fd/{row['fd']}").stat(), path.stat()), "lease inode mismatch")
    with path.open("r") as check:
        try:
            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError("inherited UUID lease is not exclusive")


def worker(request):
    req, folder = read(request), request.parent
    stage, key, uid = req["stage"], req["key"], req["uuid"]
    pid = os.getpid()
    record = dict(req, pid=pid, ticks=start_ticks(pid))
    write(folder/"started.json", record)
    try:
        batch = read(PLAN)
        require((stage,key) in graph() and req["batch"] == BATCH and req["batch_sha"] == ar.sha(PLAN)
                and req["head"] == idx.head() and req["version"] == stage_version(stage,versions())
                and folder == OPS/"attempts"/stage/key/req["attempt"] and bool(uid) == gpu_needed(stage,key)
                and req["attempt"] == read(active_path((stage,key)))["attempt"]
                and os.environ["CUDA_VISIBLE_DEVICES"] == uid, "worker signature")
        require(all(read(receipt(*p))["sha256"] == req["parents"]["/".join(p)] for p in graph()[stage,key]),
                "stale dependencies")
        os.sched_setaffinity(0, req["cpus"])
        verify_lock(req, pid)
        f = key.split("_")[-1]
        if f in batch["windows"]:
            cache = batch["windows"][f]
            os.environ.update(MSTT_OBS_SCRATCH=str(SCRATCH), MSTT_COUNT_WINDOWS=cache["path"],
                              MSTT_READONLY_WINDOWS=str(int(cache["readonly"])))
            for k,h in cache.get("manifests",{}).items():
                require(ar.sha(Path(cache["path"])/k/"manifest.json") == h, k)
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        if uid:
            card = hardware({uid})[req["index"]]
            if not idle(card):
                write(folder/"busy.json", snapshot(card))
                return 75
            require(valid_card(card) and torch.cuda.device_count() == 1, uid)
            actual = str(torch.cuda.get_device_properties(0).uuid)
            require(actual.removeprefix("GPU-").lower() == uid[4:].lower(), (actual,uid))
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            torch.empty(1, device="cuda")
            write(folder/"gpu.json", dict(uuid=uid, mapped=actual, pid=pid, started=time.time()))
            card = hardware({uid})[req["index"]]
            require(card["pids"] == {pid}, snapshot(card))
        write(folder/"handshake.json", record)
        with ar.locked(OPS/"writers"/stage/(key+".lock")):
            result = execute(req, batch, folder)
            require(req["version"] == stage_version(stage,versions()), "source drift during execution")
            write(folder/"result.json", result)
        return 0
    except BaseException as exc:
        traceback.print_exc()
        write(folder/"failure.json", dict(error=traceback.format_exc(),
                                          transient=isinstance(exc, OSError) and exc.errno is not None))
        return 2


def active_path(node):
    return OPS/"active"/node[0]/(node[1]+".json")


def event(kind, **data):
    row = dict(event=kind, batch=BATCH, time=time.time(), controller=os.getpid(), **data)
    with (OPS/"dispatch.jsonl").open("a") as out:
        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        out.flush()
        os.fsync(out.fileno())


def reserve(node, candidates, active, parents):
    while candidates:
        i, card = candidates.pop(0)
        uid = card["uuid"]
        token = GpuLease(uid)
        # GpuLease.acquire folds permission errors into contention. Only EAGAIN is busy here.
        try:
            fcntl.flock(token.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            token.handle.close()
            event("contention", node=node, uuid=uid, lock=identity(token.path))
            continue
        try:
            fresh = hardware(None)[i]
            require(valid_card(fresh) and fresh["uuid"] == uid, "GPU identity/telemetry changed")
            if not idle(fresh):
                event("busy", node=node, uuid=uid, card=snapshot(fresh))
                token.release()
                continue
            check_capacity(active, uid)
            require(node not in active and not active_path(node).exists() and
                    all(read(receipt(*p))["sha256"] == parents["/".join(p)] for p in graph()[node]), node)
            token.handle.seek(0)
            token.handle.truncate()
            token.handle.write(json.dumps(dict(batch=BATCH, node=node, pid=os.getpid(), time=time.time()))+"\n")
            token.handle.flush()
            return token, i
        except BaseException:
            token.release()
            raise
    return None, None


def check_capacity(active, new=""):
    ids = [r["uuid"] for r in active.values() if r["uuid"]] + ([new] if new else [])
    require(len(set(ids)) == len(ids) <= LIMIT, ids)
    return ids


def start(node, signature, cpus, token, index, active):
    stage, key = node
    folder = OPS/"attempts"/stage/key/uuid4().hex
    folder.mkdir(parents=True)
    fd, uid = (token.handle.fileno(), token.uuid) if token else (None,"")
    command = [sys.executable,"-B","-u","-m",MODULE,"--worker",str(folder/"request.json")]
    req = dict(stage=stage, key=key, attempt=folder.name, batch=BATCH, folder=str(folder),
               uuid=uid, fd=fd, index=index, lock=identity(token.path) if token else None,
               started=time.time(), cpus=cpus, command=command, head=idx.head(), **signature)
    env = environment(folder, uid, len(cpus))
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    write(folder/"request.json", req)
    # The reservation precedes Popen. On takeover the attempt and command identify even a pre-handshake worker.
    write(active_path(node), req)
    active[node] = req
    event("reserve", node=node, attempt=folder.name, uuid=uid, lock=req["lock"], occupied=check_capacity(active))
    with (folder/"worker.log").open("a") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=(fd,) if token else ())
    req.update(pid=proc.pid, ticks=start_ticks(proc.pid))
    write(active_path(node), req)
    event("launch", node=node, attempt=folder.name, pid=proc.pid, ticks=req["ticks"], uuid=uid)
    print("launch", node, proc.pid, uid, folder, flush=True)
    return proc


def adopt(row):
    folder = Path(row["folder"])
    if "pid" not in row:
        if (folder/"started.json").exists():
            row.update(read(folder/"started.json"))
        else:
            found = [int(p.name) for p in Path("/proc").glob("[0-9]*") if str(folder/"request.json") in cmdline(int(p.name))]
            require(len(found) <= 1, found)
            if not found:
                return False
            row.update(pid=found[0], ticks=start_ticks(found[0]))
    pid = row["pid"]
    if row["ticks"] is None or start_ticks(pid) != row["ticks"] or not cmdline(pid):
        return False
    require(MODULE in cmdline(pid) and str(folder/"request.json") in cmdline(pid)
            and os.getpgid(pid) == pid, "worker process identity")
    verify_lock(row,pid)
    return True


def supervise(batch, stage):
    nodes = graph()
    stages = {n[0] for n in nodes}
    if stage == "audit":
        stages -= {"train","archive"}
    elif stage == "deliver":
        stages = {"summary","deliver"}
    elif stage != "all":
        stages = {stage}
    code, digest = versions(), ar.sha(PLAN)
    active = {(p.parent.name,p.stem):read(p) for p in (OPS/"active").glob("*/*.json")}
    handles, done, failed, retries, delays = {}, {}, {}, {}, {}
    phase = OPS/"first_exit.json"

    def signature(n):
        return dict(batch_sha=digest, version=stage_version(n[0],code), parents={"/".join(p):done[p] for p in nodes[n]})

    for n, parents in nodes.items():
        path = receipt(*n)
        if n in active or not path.is_file() or not all(p in done for p in parents):
            continue
        row = read(path)
        if all(row[k] == v for k,v in signature(n).items()):
            result = product(*n)
            for obj in result.get("archives", []) + ([result["archive"]] if "archive" in result else []):
                require(ar.sha(OUT/obj["receipt"]) == obj["sha256"] and (OUT/obj["path"]).is_dir(), obj)
            done[n] = row["sha256"]
    for n,r in active.items():
        require(n in nodes and all(r[k] == v for k,v in signature(n).items()), n)
        event("takeover", node=n, live=adopt(r), uuid=r["uuid"], attempt=r["attempt"], occupied=check_capacity(active))
    while True:
        check_mount(OPS)
        for n, r in list(active.items()):
            proc = handles.get(n)
            if (proc and proc.poll() is None) or (not proc and adopt(r)):
                continue
            folder = Path(r["folder"])
            rc = proc.returncode if proc else None
            uid = r["uuid"]
            used = (folder/"gpu.json").exists()
            if uid and used:
                # Single-process workers use num_workers=0. Check for a surviving member of this session.
                apps = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                                                "--format=csv,noheader"], text=True)
                if any(line.split(",")[0].strip() == uid and int(line.split(",")[1]) == r["pid"]
                       for line in apps.splitlines() if line.strip()):
                    continue
                children = [p.name for p in Path("/proc").glob("[0-9]*")
                            if str(folder/"request.json") in cmdline(int(p.name))]
                require(not children, children)
            write(folder/"exit.json", dict(exit_code=rc, ended=time.time(), adopted=proc is None, used_gpu=used))
            if uid and used and not phase.exists():
                write(phase, dict(node=n, pid=r["pid"], uuid=uid, time=time.time(), limit=LIMIT))
            if (folder/"busy.json").exists() and rc in (None,75):
                event("busy", node=n, uuid=uid, attempt=r["attempt"])
            elif (rc in (None,0) and (folder/"result.json").is_file() and (folder/"handshake.json").is_file()
                  and all(r[k] == v for k,v in signature(n).items())):
                require(read(folder/"handshake.json")["pid"] == r["pid"] and used == bool(uid), n)
                done[n] = ar.sha(folder/"result.json")
                write(receipt(*n), dict(r, sha256=done[n], end=time.time(), exit_code=rc))
                print("verified", n, flush=True)
            else:
                reason = folder/"failure.json"
                detail = read(reason) if reason.exists() else dict(error=f"worker exit {rc}, incomplete evidence")
                error = RuntimeError(detail["error"][-350:])
                delivery.audit_failure(NAME,error,batch=BATCH,key="/".join((*n,folder.name)))
                if n[0] in ("train","archive"):
                    delivery.training_failure(batch["jobs"][n[1]]["relative_path"],error)
                retries[n] = retries.get(n,0)+1
                if detail.get("transient") and retries[n] < 3:
                    delays[n] = time.time()+20*retries[n]
                else:
                    failed[n] = str(folder)
                print("failure",n,detail,flush=True)
            del active[n]
            handles.pop(n,None)
            event("exit", node=n, attempt=folder.name, uuid=uid, rc=rc, used_gpu=used, occupied=check_capacity(active))
            active_path(n).unlink()
        ready = [n for n,p in nodes.items() if n[0] in stages and n not in active and n not in failed and n not in done
                 and all(k in done for k in p)]
        hw = resources()
        stop = STOP.exists()
        cards, available, fault = {}, None, None
        for n in sorted(ready, key=lambda n: (n[0] != "archive", n[0] == "train")):
            if stop or time.time() < delays.get(n,0) or any(k[0] == n[0] for k in failed):
                continue
            if hw["available"] < hw["reserve"] + (len(active)+1)*48*GIB or shutil.disk_usage(OPS).free < 160*GIB:
                break
            cpus = sorted(set(sorted(os.sched_getaffinity(0))[:hw["cpus"]]) -
                          {c for row in active.values() for c in row["cpus"]})
            if len(cpus) < 4:
                break
            token = index = None
            if gpu_needed(*n):
                occupied = check_capacity(active)
                if len(occupied) >= LIMIT or fault:
                    continue
                try:
                    if available is None:
                        cards = hardware(None)
                        if not any(valid_card(c) for c in cards.values()):
                            raise ValueError("no authorized devices with usable telemetry")
                        available = [(i,c) for i,c in cards.items() if valid_card(c) and idle(c)
                                     and c["uuid"] not in occupied]
                        event("scan", ready=ready, occupied=occupied, candidates=[c["uuid"] for i,c in available],
                              devices={i:snapshot(c) for i,c in cards.items()}, after_first_exit=phase.exists())
                    token,index = reserve(n, available, active, signature(n)["parents"])
                except (ValueError, subprocess.CalledProcessError) as exc:
                    fault = str(exc)
                    event("probe_error", error=fault)
                if not token:
                    continue
            elif sum(not r["uuid"] for r in active.values()) >= 3:
                continue
            try:
                handles[n] = start(n, signature(n), cpus[:4], token, index, active)
            finally:
                if token:
                    token.handle.close()  # Never unlock the child's open file description.
        for r in active.values():
            log = Path(r["folder"])/"worker.log"
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(log.stat().st_size-900,0))
                    r.update(last_log=stream.read().decode(errors="replace")[-420:],mtime=log.stat().st_mtime)
        def named(mapping):
            return {"/".join(n):v for n,v in mapping.items()}
        outstanding = [n for n in nodes if n[0] in stages and n not in done]
        finished = not active and (stop or not any(all(k[0] != n[0] for k in failed) for n in ready))
        waiting = [n for n in ready if n not in active]
        write(STATUS, dict(batch=BATCH, pid=os.getpid(), ticks=start_ticks(os.getpid()), heartbeat=time.time(),
                           active=named(active), failed=named(failed), done=named(done), outstanding=outstanding,
                           ready=waiting, stopped=stop, finished=finished, telemetry_error=fault, limit=LIMIT,
                           occupied=check_capacity(active), resources=hw, free_bytes=shutil.disk_usage(OPS).free,
                           head=idx.head(), first_exit=read(phase) if phase.exists() else None))
        if finished:
            return 3 if stop else 2 if outstanding or failed else 0
        time.sleep(8+random.random()*3)


def recover_epoch_zero(batch):
    """Preserve the failed first epoch and old plan. Never replace a committed epoch or published run."""
    old = read(PLAN)
    previous = old["training"]
    require(not list((OPS/"active").glob("*/*.json")) and not list((OPS/"receipts").glob("*/*.json")),
            "uncommitted recovery requires no active workers or completed stages")
    base = OPS/"repairs"/previous
    base.mkdir(parents=True,exist_ok=True)
    if not (base/"batch.json").exists():
        shutil.copyfile(PLAN,base/"batch.json")
    for file in (STATUS,OPS/"exit.json"):
        if file.exists() and not (base/file.name).exists():
            shutil.copyfile(file,base/file.name)
    require(ar.sha(PLAN) == ar.sha(base/"batch.json"),"old plan snapshot")
    old["training"] = batch["training"]
    for job in old["jobs"].values():
        for section in ("config","delta"):
            require(job[section]["projection_aux"]["signature"] == previous,job["key"])
            job[section]["projection_aux"]["signature"] = batch["training"]
    require(old == batch and previous != batch["training"],"recovery may only change the implementation signature")
    move = []
    for key,job in batch["jobs"].items():
        rel = job["relative_path"]
        require(not (OUT/rel).exists(),rel)
        temp = runtime.task_dir(job["run_id"])/rel
        if temp.exists():
            require(read(temp/"resolved_config.json")["run_id"] == job["run_id"] and
                    not any(temp.glob("*checkpoint*.pt")) and not (temp/"training_history.json").exists()
                    and not (temp/"training_finished.json").exists(),key)
            move.append((temp,base/key))
    for source,target in move:
        require(not target.exists(),target)
        source.rename(target)
    write(base/"repair.json",dict(old=previous,new=batch["training"],head=idx.head(),time=time.time(),
                                  reason="trace the 14 original train stock offsets and verify each batch by key",
                                  archived=[p.name for _,p in move]))
    write(PLAN,batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all","preflight","train","archive","audit","deliver","status","stop"),
                        default="all")
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--repair-uncommitted",action="store_true")
    parser.add_argument("--detach",action="store_true")
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and idx.ref() == BRANCH and
            not any(os.getenv(k) for k in ("MSTT_AFR_DIRECT","TRAFFICFLOW_RESULT_REL","TRAFFICFLOW_AUDIT_SOURCES")),ROOT)
    guard_writes()
    require(ar.cpu_root() == OUT and runtime.tasks_root().is_relative_to(SCRATCH),OUT)
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if args.worker:
        return worker(args.worker)
    OPS.mkdir(parents=True,exist_ok=True)
    if args.stage == "status":
        print(STATUS.read_text())
        return 0
    if args.stage == "stop":
        STOP.touch()
        return 0
    if args.detach:
        cmd = [sys.executable,"-B","-u","-m",MODULE,*[x for x in sys.argv[1:] if x != "--detach"]]
        with (OPS/"controller.log").open("a") as out:
            proc = subprocess.Popen(cmd,start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        print(proc.pid,OPS/"controller.log")
        return 0
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            room(OPS,600,100000)
            locks = runtime.gpu_lock_dir()
            require(os.access(locks,os.W_OK) and locks == ar.dr.tmp_root()/"trafficflow/control/gpu_uuid_locks",locks)
            if STOP.exists() and args.resume:
                STOP.rename(OPS/f"STOP.{time.time_ns()}")
            record = dict(head=idx.head(), branch=idx.ref(), command=sys.argv, python=sys.executable,
                          machine=socket.gethostname(), started=time.time(), versions=versions(), resources=resources(),
                          mount=check_mount(SCRATCH), free=shutil.disk_usage(OPS).free, inodes=os.statvfs(OPS).f_favail,
                          locks=[identity(p) for p in sorted(locks.glob("GPU-*.lock"))],
                          pid=os.getpid(), ticks=start_ticks(os.getpid()), budget_gib=dict(windows=64,workers=336,disk=600))
            write(OPS/"controllers"/f"{time.time_ns()}.json",record)
            batch = plan()
            physical = trace_targets(batch)
            proof = OPS/"physical.json"
            if not proof.exists():
                write(proof,physical)
            require(read(proof) == physical, "physical source drift")
            print("physical source verified", ar.sha(proof), physical["mapped_days"],flush=True)
            if PLAN.exists():
                if args.resume and args.repair_uncommitted and batch != read(PLAN):
                    recover_epoch_zero(batch)
                require(args.resume and batch == read(PLAN),"resume requires identical matrix, signature and inputs")
            else:
                for j in batch["jobs"].values():
                    require(not (OUT/j["relative_path"]).exists() and not runtime.task_dir(j["run_id"]).exists(),j["key"])
                write(PLAN,batch)
            require(batch == read(PLAN) and len(batch["jobs"]) == 8 and len(graph()) == 54,"plan readback")
            for j in batch["jobs"].values():
                if not receipt("train",j["key"]).exists():
                    index_training(j,"等待训练或续训")
            print("verified plan", BATCH, idx.head(),ar.sha(PLAN),flush=True)
            if args.stage == "preflight":
                return 0
            rc = supervise(batch,args.stage)
            write(OPS/"exit.json",dict(pid=os.getpid(),exit_code=rc,ended=time.time()))
            return rc
        except Exception as exc:
            write(OPS/f"failure_{time.time_ns()}.json",dict(error=traceback.format_exc()))
            delivery.audit_failure(NAME,exc,batch=BATCH,key=f"controller-{time.time_ns()}")
            raise


if __name__ == "__main__":
    sys.exit(main())
