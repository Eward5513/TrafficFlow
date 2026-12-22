"""GPU4 queue for the closed TimeE count experiment. One inherited lease per GPU."""
import argparse
import fcntl
import os
from pathlib import Path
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
from MSTT.count_protocol import (BATCH, BRANCH, FREQ, NAME, OPS, OUT, ROOT, SCRATCH, plan, product,
                                 publish, read, receipt, require, train, verify_history, versions, write)
from MSTT.run_local_observation_calibration import hardware, valid_card, environment, snapshot
from MSTT.run_observation_correction import lease
from MSTT.run_time_decomposition import cmdline, start_ticks

MODULE = "MSTT.run_count_projection"
GPU = {"train", "validation", "fit", "test", "score"}
BFILE = OPS/"batch.json"
STATUS = OPS/"status.json"
STOP = OPS/"STOP"


def graph(batch):
    nodes = {}
    for job in batch["jobs"].values():
        k = job["key"]
        nodes["train", k] = []
        nodes["archive", k] = [("train", k)]
    for k in batch["reuse"]:
        nodes["reuse", k] = []
    for f in FREQ:
        nodes["freeze", f] = [("archive", a+"_"+f) for a in "BCD"] + [("reuse", a+"_"+f) for a in "AH"]
        nodes["validation", f] = [("freeze", f)]
        nodes["fit", f] = [("validation", f)]
        nodes["lock", f] = [("fit", f)]
        nodes["test", f] = [("lock", f)]
        nodes["score", f] = [("test", f)]
    nodes["report", "all"] = [("score", f) for f in FREQ]
    nodes["deliver", "all"] = [("report", "all")]
    return nodes


def version(stage, code):
    if stage in ("train", "archive"):
        return code["training"]
    if stage == "reuse":
        return ar.identifier([code["training"], code["protocol"]])
    parts = {"freeze":"replay", "validation":"replay", "test":"replay",
             "fit":"calibrate", "lock":"calibrate", "score":"score", "report":"report", "deliver":"report"}
    names = {parts[stage]}
    if stage == "score":
        names.update(("calibrate", "search", "replay"))
    return ar.identifier([code["training"], {k:code["audit"][k] for k in names}])


def execute(req, batch, folder):
    stage, key = req["stage"], req["key"]
    job = batch["jobs"].get(key)
    if stage == "train":
        return train(job, folder)
    if stage == "archive":
        return publish(job)
    if stage == "reuse":
        return verify_history(batch, key)
    from analysis.mstt_observation_correction.counts import replay
    if stage == "freeze":
        return replay.freeze(batch, key)
    if stage in ("validation", "test"):
        return replay.run(batch, key, stage, req)
    if stage == "fit":
        from analysis.mstt_observation_correction.counts.calibrate import fit
        return fit(batch, key, req)
    if stage == "lock":
        fit_row = product("fit", key)
        folder = Path(fit_row["path"])
        require(ar.sha(folder/"lock.json") == fit_row["sha"], key)
        runs = [job["relative_path"] for job in replay.jobs(batch,key).values()]
        return dict(archive=replay.deliver_part(folder,runs,f"{key} 验证拟合 24 格通过，参数已封存"))
    if stage == "score":
        from analysis.mstt_observation_correction.counts.score import score
        return score(batch, key, req)
    from analysis.mstt_observation_correction.counts.report import generate, deliver
    return (generate if stage == "report" else deliver)(batch, req)


def worker(path):
    req, folder = read(path), path.parent
    key, stage = req["key"], req["stage"]
    uid = req["uuid"]
    try:
        require(folder == OPS/"attempts"/stage/key/req["attempt"] and req["batch"] == BATCH
                and ar.sha(BFILE) == req["batch_sha"] and version(stage, versions()) == req["version"]
                and req["head"] == idx.head(), "worker signature")
        os.sched_setaffinity(0, req["cpus"])
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        if uid:
            lock = runtime.gpu_lock_dir()/(uid+".lock")
            require(os.path.samestat(os.fstat(req["fd"]), lock.stat()) and
                    os.environ["CUDA_VISIBLE_DEVICES"] == uid and torch.cuda.device_count() == 1, uid)
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            torch.empty(1, device="cuda")
            require(any(card["uuid"] == uid and os.getpid() in card["pids"]
                        for card in hardware(None).values()), uid)
        write(folder/"handshake.json", dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), **req))
        os.environ["MSTT_OBS_SCRATCH"] = str(SCRATCH)
        os.environ["MSTT_COUNT_WINDOWS"] = str(SCRATCH/BATCH/"windows"/key.split("_")[-1])
        os.environ["TRAFFICFLOW_AUDIT_GENERATION"] = req["attempt"]
        with ar.locked(OPS/"writers"/stage/(key+".lock")):
            result = execute(req, read(BFILE), folder)
            require(version(stage, versions()) == req["version"], "source changed during execution")
            write(folder/"result.json", result)
        return 0
    except BaseException as exc:
        traceback.print_exc()
        why = traceback.format_exc()
        kind = "transient" if isinstance(exc, OSError) or "CUDA error" in why else "contract"
        write(folder/"failure.json", dict(error=why, kind=kind))
        delivery.audit_failure(NAME, exc, batch=BATCH, key=f"{stage}/{key}/{req['attempt']}")
        if stage in ("train", "archive"):
            delivery.training_failure(read(BFILE)["jobs"][key]["relative_path"], exc)
        return 2


def live(row):
    pid = row["pid"]
    cmd = cmdline(pid)
    return start_ticks(pid) == row["ticks"] and MODULE in cmd and row["folder"] in cmd


def start(node, signature, cpus, token):
    stage, key = node
    attempt = uuid4().hex
    folder = OPS/"attempts"/stage/key/attempt
    folder.mkdir(parents=True)
    fd = token.handle.fileno() if token else None
    uid = token.uuid if token else ""
    request = folder/"request.json"
    command = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(request)]
    req = dict(batch=BATCH, stage=stage, key=key, attempt=attempt, uuid=uid, fd=fd, cpus=cpus,
               batch_sha=ar.sha(BFILE), head=idx.head(), folder=str(folder), started=time.time(),
               command=command, **signature)
    write(request, req)
    env = environment(folder, uid, len(cpus))
    # Follow the parent training runtime for GEMM.
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    with (folder/"worker.log").open("a") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(fd,) if token else ())
    if token:
        token.handle.close()
    record = dict(req, pid=proc.pid, ticks=start_ticks(proc.pid))
    write(OPS/"active"/stage/(key+".json"), record)
    print("launch", node, proc.pid, uid, folder, flush=True)
    return proc, record


def supervise(args, batch):
    nodes = graph(batch)
    stages = {s for s,k in nodes}
    if args.stage == "audit":
        stages -= {"train", "archive"}
    elif args.stage == "deliver":
        stages = {"report", "deliver"}
    elif args.stage != "all":
        stages = {args.stage}
    code = versions()
    done, failed, handles, delays, retries = {}, {}, {}, {}, {}
    active = {(p.parent.name, p.stem):read(p) for p in (OPS/"active").glob("*/*.json")}

    def signature(n):
        return dict(version=version(n[0], code), parents={"/".join(p):done[p] for p in nodes[n]})

    for n, parents in nodes.items():
        path = receipt(*n)
        if n in active or not path.exists() or not all(p in done for p in parents):
            continue
        row = read(path)
        if all(row[k] == v for k,v in signature(n).items()):
            result = product(*n)
            for obj in result.get("archives", []) + ([result["archive"]] if "archive" in result else []):
                require(ar.sha(OUT/obj["receipt"]) == obj["sha256"] and (OUT/obj["path"]).is_dir(), obj)
            if n[0] == "train" and not (Path(result["path"])/"best_checkpoint.pt").exists():
                require((OUT/batch["jobs"][n[1]]["relative_path"]/"best_checkpoint.pt").exists(), n)
            done[n] = row["sha256"]
    while True:
        try:
            check_mount(OPS)
            hw, cards = resources(), hardware(None)
            require(cards, "no permitted devices")
        except (OSError, subprocess.CalledProcessError) as exc:
            print("telemetry or mount unavailable", exc, flush=True)
            time.sleep(30)
            continue
        for n, row in list(active.items()):
            proc = handles.get(n)
            if (proc is not None and proc.poll() is None) or (proc is None and live(row)):
                continue
            directory = Path(row["folder"])
            rc = proc.returncode if proc else None
            success = directory/"result.json"
            write(directory/"exit.json", dict(exit_code=rc, ended=time.time(), adopted=proc is None))
            if rc in (None, 0) and success.exists() and all(row[k] == v for k,v in signature(n).items()):
                done[n] = ar.sha(success)
                write(receipt(*n), dict(row, sha256=done[n], end=time.time(), exit_code=rc))
                print("verified", n, flush=True)
            else:
                reason = directory/"failure.json"
                detail = read(reason) if reason.exists() else dict(error=f"exit={rc} or invalid evidence", kind="process")
                retries[n] = retries.get(n, 0)+1
                if detail["kind"] != "contract" and retries[n] < 3:
                    delays[n] = time.time()+10*retries[n]
                else:
                    failed[n] = str(directory)+" "+detail["error"]
                print("failure", n, detail, flush=True)
            del active[n]
            handles.pop(n, None)
            (OPS/"active"/n[0]/(n[1]+".json")).unlink(missing_ok=True)
        ready = [n for n, parents in nodes.items() if n[0] in stages and n not in active and n not in failed
                 and n not in done and all(p in done for p in parents)]
        stop = STOP.exists()
        available = [(i,c) for i,c in cards.items() if valid_card(c) and not c["pids"]
                     and c["memory_free"] >= 12000 and c["uuid"] not in {r["uuid"] for r in active.values()}]
        for n in sorted(ready, key=lambda n: n[0] != "archive"):
            if stop or time.time() < delays.get(n, 0):
                continue
            if (len(active)+1)*32*GIB > hw["available"]-hw["reserve"] or shutil.disk_usage(OPS).free < 120*GIB:
                break
            cpus = sorted(set(sorted(os.sched_getaffinity(0))[:hw["cpus"]]) -
                          {c for row in active.values() for c in row["cpus"]})
            if len(cpus) < 4:
                break
            gpu = n[0] in GPU
            if not gpu and (sum(not r["uuid"] for r in active.values()) >= 2 or
                            n[0] == "archive" and any(k[0] == "archive" for k in active)):
                continue
            token = lease(available) if gpu else None
            if gpu and not token:
                continue
            handles[n], active[n] = start(n, signature(n), cpus[:4], token)
        def named(mapping):
            return {"/".join(n):v for n,v in mapping.items()}
        for row in active.values():
            log = Path(row["folder"])/"worker.log"
            with log.open("rb") as stream:
                stream.seek(max(log.stat().st_size-1200, 0))
                row.update(last_log=stream.read().decode(errors="replace")[-350:], mtime=log.stat().st_mtime)
        outstanding = [n for n in nodes if n[0] in stages and n not in done]
        finished = not active and (stop or not ready)
        status = dict(batch=BATCH, pid=os.getpid(), ticks=start_ticks(os.getpid()), heartbeat=time.time(),
                      active=named(active), failed=named(failed), done=named(done), outstanding=outstanding,
                      ready=ready, stopped=stop, finished=finished, devices={i:snapshot(c) for i,c in cards.items()},
                      resources=hw, free_bytes=shutil.disk_usage(OPS).free, head=idx.head())
        write(STATUS, status)
        if finished:
            return 3 if stop else 2 if failed or outstanding else 0
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all","preflight","train","archive","audit","deliver","status","stop"),
                        default="all")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and idx.ref() == BRANCH
            and not os.getenv("MSTT_AFR_DIRECT") and not os.getenv("TRAFFICFLOW_RESULT_REL"), ROOT)
    guard_writes()
    require(ar.cpu_root() == OUT, OUT)
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if args.worker:
        return worker(args.worker)
    OPS.mkdir(parents=True, exist_ok=True)
    if args.stage == "status":
        print(STATUS.read_text())
        return 0
    if args.stage == "stop":
        STOP.touch()
        return 0
    if args.detach:
        cmd = [sys.executable, "-B", "-u", "-m", MODULE, *[x for x in sys.argv[1:] if x != "--detach"]]
        with (OPS/"controller.log").open("a") as out:
            proc = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT)
        print(proc.pid, OPS/"controller.log")
        return 0
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(os.access(runtime.gpu_lock_dir(),os.W_OK) and os.statvfs(OPS).f_favail > 100000
                and shutil.disk_usage(OPS).free > 600*GIB, OPS)
        require(hardware(None), "no visible GPUs")
        if STOP.exists() and args.resume:
            STOP.rename(OPS/f"STOP.{time.time_ns()}")
        log = OPS/"controller.log"
        if log.exists() and not BFILE.exists():
            for line in log.read_text().splitlines():
                if line.startswith("FileNotFoundError:") and "audit/release.json" in line:
                    delivery.audit_failure(NAME, RuntimeError(line), batch=BATCH, key="preflight-release")
                    break
        try:
            batch = plan()
        except Exception as exc:
            delivery.audit_failure(NAME, exc, batch=BATCH, key="preflight-"+idx.head())
            raise
        record = dict(head=idx.head(), command=sys.argv, python=sys.executable, machine=socket.gethostname(),
                      started=time.time(), roots=[str(x) for x in (ROOT, ar.dr.data_root(), OUT, ar.dr.tmp_root())],
                      mount=check_mount(), versions=versions(), resources=resources())
        write(OPS/"controllers"/f"{time.time_ns()}.json", record)
        if BFILE.exists():
            require(args.resume and batch == read(BFILE), "resume requires identical matrix and inputs")
        else:
            for job in batch["jobs"].values():
                require(not (OUT/job["relative_path"]).exists() and not runtime.task_dir(job["run_id"]).exists(),
                        job["relative_path"])
            write(BFILE, batch)
        print("verified plan", BATCH, len(batch["jobs"]), idx.head(), flush=True)
        if args.stage == "preflight":
            return 0
        try:
            return supervise(args, batch)
        except Exception as exc:
            write(OPS/f"failure_{time.time_ns()}.json", dict(error=traceback.format_exc()))
            delivery.audit_failure(NAME, exc, batch=BATCH, key=f"controller-{time.time_ns()}")
            raise


if __name__ == "__main__":
    sys.exit(main())
