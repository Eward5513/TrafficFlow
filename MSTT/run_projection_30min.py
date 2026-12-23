"""Resumable three-card TimeE controller. No count-experiment dispatch."""
import argparse
import fcntl
import os
from pathlib import Path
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
from MSTT.count_protocol import train, publish
from MSTT.projection_protocol import (BATCH, BRANCH, NAME, OPS, OUT, ROOT, SCRATCH, deliver, plan,
                                      product, read, require, reuse, stage_index, versions, write)
from MSTT.run_local_observation_calibration import hardware, room, valid_card, environment, snapshot
from MSTT.run_observation_correction import lease
from MSTT.run_time_decomposition import cmdline, start_ticks

MODULE = "MSTT.run_projection_30min"
PLAN = OPS / "batch.json"
STATUS = OPS / "status.json"
PARENTS = {"A": (), "B": (), "C": (), "D": (),
           "publish_A": ("A",), "publish_B": ("B",), "publish_C": ("C",),
           "score": ("publish_A", "publish_B", "publish_C", "D"), "deliver": ("score",)}
GPU = {"A", "B", "C", "score"}


def execute(key, batch, folder):
    if key in batch["jobs"]:
        result = train(batch["jobs"][key], folder)
        stage_index(batch["jobs"][key], "100 轮与正式评估已完成，待发布核验")
        return result
    if key == "D":
        return reuse(batch["reuse"])
    if key.startswith("publish_"):
        return publish(batch["jobs"][key[-1]], BATCH)
    if key == "score":
        from analysis.mstt_observation_correction.projection_30min import score
        return score(batch, folder.name)
    require(key == "deliver", key)
    return deliver(batch)


def worker(path):
    req, folder, batch = read(path), path.parent, read(PLAN)
    key, uid = req["key"], req["uuid"]
    try:
        require(key in PARENTS and folder == OPS/"attempts"/key/req["attempt"] and req["batch"] == BATCH
                and bool(uid) == (key in GPU) and req["batch_sha"] == ar.sha(PLAN)
                and idx.head() == req["head"] and req["versions"] == versions(), "worker identity")
        os.sched_setaffinity(0, req["cpus"])
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        if uid:
            lock = runtime.gpu_lock_dir()/(uid+".lock")
            require(os.path.samestat(os.fstat(req["fd"]), lock.stat())
                    and os.environ["CUDA_VISIBLE_DEVICES"] == uid and torch.cuda.device_count() == 1, uid)
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            torch.empty(1, device="cuda")
            require(any(card["uuid"] == uid and os.getpid() in card["pids"]
                        for card in hardware(None).values()), uid)
        write(folder/"handshake.json", dict(req, pid=os.getpid(), ticks=start_ticks(os.getpid())))
        os.environ.update(MSTT_OBS_SCRATCH=str(SCRATCH), MSTT_COUNT_WINDOWS=batch["windows"]["path"],
                          MSTT_READONLY_WINDOWS=str(int(batch["windows"]["readonly"])))
        with ar.locked(OPS/"writers"/(key+".lock")):
            result = execute(key, batch, folder)
            require(versions()["training"] == req["versions"]["training"], "training source changed")
            write(folder/"result.json", result)
    except BaseException as exc:
        traceback.print_exc()
        write(folder/"failure.json", dict(error=traceback.format_exc(), transient=isinstance(exc, OSError)))
        if key in batch["jobs"] or key.startswith("publish_"):
            delivery.training_failure(batch["jobs"][key[-1]]["relative_path"], exc)
        else:
            delivery.audit_failure(NAME, exc, batch=BATCH, key=key+"/"+folder.name)
        return 2
    return 0


def start(key, token, cpus, signature):
    folder = OPS/"attempts"/key/uuid4().hex
    folder.mkdir(parents=True)
    fd = token.handle.fileno() if token else None
    uid = token.uuid if token else ""
    request = folder/"request.json"
    cmd = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(request)]
    req = dict(batch=BATCH, key=key, attempt=folder.name, folder=str(folder), cpus=cpus, uuid=uid, fd=fd,
               head=idx.head(), command=cmd, started=time.time(), versions=versions(), **signature)
    write(request, req)
    env = environment(folder, uid, len(cpus))
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    with (folder/"worker.log").open("a") as log:
        proc = subprocess.Popen(cmd, env=env, start_new_session=True, pass_fds=(fd,) if token else (),
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if token:
        token.handle.close()  # Child keeps the open file description and lock.
    row = dict(req, pid=proc.pid, ticks=start_ticks(proc.pid))
    write(OPS/"active"/(key+".json"), row)
    print("launch", key, proc.pid, uid, folder, flush=True)
    return proc, row


def supervise(batch):
    active = {p.stem: read(p) for p in (OPS/"active").glob("*.json")}
    handles, done, failed, retries = {}, {}, {}, {}
    digest = ar.sha(PLAN)

    def signature(key):
        return dict(batch_sha=digest, parents={p: done[p] for p in PARENTS[key]})

    for key, parents in PARENTS.items():
        path = OPS/"receipts"/(key+".json")
        if key not in active and path.is_file() and all(p in done for p in parents):
            r = read(path)
            require(all(r[k] == v for k,v in signature(key).items()), path)
            result = product(key)
            if "archive" in result:
                obj = result["archive"]
                require(ar.sha(OUT/obj["receipt"]) == obj["sha256"] and (OUT/obj["path"]).is_dir(), key)
            done[key] = r["sha256"]
    while True:
        check_mount(OPS)
        for key, row in list(active.items()):
            proc = handles.get(key)
            if proc and proc.poll() is None:
                continue
            if not proc and row["ticks"] == start_ticks(row["pid"]) and row["folder"] in cmdline(row["pid"]):
                continue
            rc = proc.returncode if proc else None
            folder = Path(row["folder"])
            write(folder/"exit.json", dict(exit_code=rc, adopted=not proc, ended=time.time()))
            if (rc in (None, 0) and (folder/"result.json").exists() and (folder/"handshake.json").exists()
                    and all(row[k] == v for k,v in signature(key).items())):
                done[key] = ar.sha(folder/"result.json")
                write(OPS/"receipts"/(key+".json"), dict(row, exit_code=rc, end=time.time(), sha256=done[key]))
                print("completed", key, rc, flush=True)
            else:
                why = folder/"failure.json"
                error = read(why) if why.exists() else dict(error=f"process exit {rc}", transient=True)
                retries[key] = retries.get(key, 0)+1
                if not why.exists():
                    delivery.audit_failure(NAME, RuntimeError(error["error"]), batch=BATCH, key=str(folder.name))
                if not error["transient"] or retries[key] >= 3:
                    failed[key] = str(folder)
                print("failure", key, error, flush=True)
            del active[key]
            handles.pop(key, None)
            (OPS/"active"/(key+".json")).unlink(missing_ok=True)
        ready = [k for k,p in PARENTS.items() if k not in active and k not in done and k not in failed
                 and all(parent in done for parent in p)]
        cards, fault = {}, None
        if any(k in GPU for k in ready) or active:
            try:
                cards = hardware(None)
                if not any(valid_card(c) for c in cards.values()):
                    fault = "no usable device telemetry"
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                fault = str(exc)
        if fault:
            print("GPU detection error", fault, flush=True)
        available = [(i,c) for i,c in cards.items() if valid_card(c) and not c["pids"]
                     and c["memory_free"] >= 12000 and c["uuid"] not in {r["uuid"] for r in active.values()}]
        hw = resources()
        for key in sorted(ready, key=lambda k: not k.startswith("publish_")):
            if hw["available"] < hw["reserve"] + (len(active)+1)*32*GIB:
                break
            cpus = sorted(set(sorted(os.sched_getaffinity(0))[:hw["cpus"]]) -
                          {c for r in active.values() for c in r["cpus"]})
            if len(cpus) < 4:
                break
            token = None
            if key in GPU:
                if fault or sum(bool(r["uuid"]) for r in active.values()) >= 3:
                    continue
                try:
                    token = lease(available, BATCH)
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    fault = str(exc)
                    print("GPU recheck error", fault, flush=True)
                    continue
                if not token:
                    continue
            elif any(not r["uuid"] for r in active.values()):
                continue
            handles[key], active[key] = start(key, token, cpus[:4], signature(key))
        for row in active.values():
            log = Path(row["folder"])/"worker.log"
            with log.open("rb") as stream:
                stream.seek(max(log.stat().st_size-1200, 0))
                row.update(last_log=stream.read().decode(errors="replace")[-350:], mtime=log.stat().st_mtime)
        finished = not active and not ready
        write(STATUS, dict(batch=BATCH, heartbeat=time.time(), pid=os.getpid(), ticks=start_ticks(os.getpid()),
                           active=active, done=done, failed=failed, waiting=[k for k in ready if k not in active],
                           devices={i:snapshot(c) for i,c in cards.items()}, telemetry_error=fault, resources=hw,
                           finished=finished, head=idx.head()))
        if finished:
            return 0 if len(done) == len(PARENTS) else 2
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and idx.ref() == BRANCH
            and not os.getenv("MSTT_AFR_DIRECT") and not os.getenv("TRAFFICFLOW_RESULT_REL")
            and not os.getenv("TRAFFICFLOW_AUDIT_SOURCES"), ROOT)
    guard_writes()
    require(OUT == ar.cpu_root() and runtime.tasks_root().is_relative_to(SCRATCH), OUT)
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if args.worker:
        return worker(args.worker)
    OPS.mkdir(parents=True, exist_ok=True)
    if args.detach:
        cmd = [sys.executable, "-B", "-u", "-m", MODULE] + (["--resume"] if args.resume else [])
        with (OPS/"controller.log").open("a") as log:
            proc = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        print(proc.pid, OPS/"controller.log")
        return 0
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            room(OPS, 120, 10000)
            require(os.access(runtime.gpu_lock_dir(), os.W_OK), "UUID lock directory")
            check_mount(SCRATCH)
            batch = plan()
            write(OPS/"controllers"/f"{time.time_ns()}.json",
                  dict(head=idx.head(), machine=socket.gethostname(), command=sys.argv, python=sys.executable,
                       versions=versions(), pid=os.getpid(), started=time.time(), mount=check_mount()))
            if PLAN.exists():
                require(args.resume and read(PLAN) == batch, "resume requires identical plan and inputs")
            else:
                for job in batch["jobs"].values():
                    require(not (OUT/job["relative_path"]).exists() and not runtime.task_dir(job["run_id"]).exists(),
                            job["relative_path"])
                write(PLAN, batch)
            for job in batch["jobs"].values():
                if not (OPS/"receipts"/(job["arm"]+".json")).exists():
                    stage_index(job, job["arm"]+" · 等待训练或续训")
            print("verified", BATCH, "3 trainings, 1 reuse", batch["windows"], flush=True)
            rc = supervise(batch)
            write(OPS/"exit.json", dict(pid=os.getpid(), exit_code=rc, ended=time.time()))
            return rc
        except Exception as exc:
            write(OPS/f"failure_{time.time_ns()}.json", dict(error=traceback.format_exc()))
            delivery.audit_failure(NAME, exc, batch=BATCH, key="controller-"+idx.head())
            raise


if __name__ == "__main__":
    sys.exit(main())
