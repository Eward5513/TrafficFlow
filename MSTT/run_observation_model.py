"""GPU4 queue for Q and U. One local controller, inherited device and job locks."""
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
import traceback

import task_runtime as runtime
from MSTT.afr_runtime import check_mount, guard_writes, resources, GIB
from MSTT.observation_model import (
    BATCH, DELIVERY, FREQ, KEYS, MATRIX, OPS, OUT, PACKAGE, RATE, ROOT, SCRATCH, SPEC,
    digest, git, plan, protocol, read, receipt, require, write,
)
from MSTT.run_contract import assess_run, sha256_file
from MSTT.run_observation_correction import fingerprint, idle, sources as shared_sources
from MSTT.run_time_decomposition import GpuLease, query_gpus, start_ticks, cmdline

MODULE = "MSTT.run_observation_model"
BINDING = OPS/"batch.json"
BRANCH = "exp/mstt-observation-model"
STAGES = [(k, s) for s in ("train", "archive") for k in KEYS] + [(f, "audit") for f in FREQ] + [
    ("combined", "report")]


def sources():
    train = shared_sources()["training"]
    train.update(fingerprint([MATRIX, ROOT/"MSTT/afr_runtime.py"]))
    audit = fingerprint([PACKAGE/name for name in ("audit.py", "statistics.py")])
    report = fingerprint([PACKAGE/"report.py"])
    return dict(training=train, audit=audit, report=report, commit=git("rev-parse", "HEAD").decode().strip(),
                controller=fingerprint([Path(__file__).resolve(), ROOT/"MSTT/observation_model.py",
                                        ROOT/"MSTT/run_observation_correction.py"]))


def dependencies(key, stage):
    if stage == "archive":
        return [(key, "train")]
    if stage == "audit":
        return [(a+"_"+key, "archive") for a in "QU"]
    if stage == "report":
        return [(f, "audit") for f in FREQ]
    return []


def files(root):
    return {str(p.relative_to(root)): [p.stat().st_size, sha256_file(p)]
            for p in sorted(root.rglob("*")) if p.is_file()}


def train(job, stage):
    from MSTT.train import mstt_locations, resolve_output_root, _mstt_contract
    from MSTT.trainer import train_task

    cfg = job["config"].copy()
    protocol(cfg)
    cfg["result_rel"] = job["relative_path"]
    loc = mstt_locations(cfg, job["task"], RATE, resolve_output_root(cfg))
    rid = job["run_id"]
    dest, temp = loc["official_run"], loc["temp_run"]
    require(dest == OUT/job["relative_path"] and temp.is_relative_to(SCRATCH) and temp.name == rid, loc)
    check_mount(temp)
    if stage == "archive":
        _mstt_contract(temp)
        require(sha256_file(temp/"best_checkpoint.pt") == read(receipt(job["key"], "train"))["best_sha256"], rid)
        if not dest.exists():
            runtime.publish_result(rid, loc["result_rel"], contract=_mstt_contract, cleanup=False)
        _mstt_contract(dest)
        require(read(dest/"resolved_config.json")["run_id"] == rid, dest)
        write(receipt(job["key"], "published"), dict(path=dest, run_id=rid, time=time.time()))
        listing = files(dest)
        require("last_checkpoint.pt" in listing and listing == files(temp), ("archive mismatch", dest))
        from experiment_delivery import register_training
        item = register_training(dest, batch=BATCH)
        return dict(cpu2_verified=True, registration=item["key"], mount=check_mount(dest), relative_path=job["relative_path"],
                    files=listing, total_bytes=sum(v[0] for v in listing.values()))
    runtime.begin_task(rid)
    verdict = assess_run(temp, run_id=rid, epochs=100)
    print(verdict, flush=True)
    if verdict["phase"] == "blocked":
        require(not dest.exists() and not (temp/"last_checkpoint.pt").exists()
                and not (temp/"training_finished.json").exists(), verdict)
        quarantine = SCRATCH/"interrupted"/rid/str(time.time_ns())
        quarantine.parent.mkdir(parents=True, exist_ok=True)
        temp.rename(quarantine)
        verdict["isolated"] = str(quarantine)
    if verdict["phase"] != "complete":
        require(not dest.exists() and verdict["phase"] != "finish", (dest, verdict))
        cfg["official_output_root"] = str(loc["official_base"].relative_to(OUT))
        train_task(cfg, task=job["task"], rate=RATE, output_root=loc["write_base"])
    _mstt_contract(temp)
    require(read(temp/"resolved_config.json")["run_id"] == rid, temp)
    return dict(trained=True, recovery=verdict, best_sha256=sha256_file(temp/"best_checkpoint.pt"))


def worker(request):
    folder = request.parent
    req = read(request)
    key, stage = req["key"], req["stage"]
    try:
        batch = read(BINDING)
        require(sha256_file(BINDING) == req["batch_sha"] and req["sources"] == sources(), "changed source")
        require((key, stage) in STAGES and req["run_id"] == batch["jobs"].get(key, {}).get("run_id", key), key)
        lock = runtime.scheduler_dir(BATCH)/(key+".lock")
        require(os.path.samestat(os.fstat(req["job_fd"]), lock.stat()), lock)
        if req["uuid"]:
            lock = runtime.gpu_lock_dir()/(req["uuid"]+".lock")
            require(os.path.samestat(os.fstat(req["gpu_fd"]), lock.stat()), lock)
            import torch
            require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"], key)
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda")
            require(any(c["uuid"] == req["uuid"] and os.getpid() in c["pids"]
                        for c in query_gpus(check_compute_mode=True).values()), "GPU handshake")
        write(folder/"handshake.json", dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), **req))
        os.environ.update(TRAFFICFLOW_BATCH_ID=BATCH, TRAFFICFLOW_TMP_ROOT=str(SCRATCH), MSTT_OBS_SCRATCH=str(SCRATCH))
        if stage == "audit":
            from analysis.mstt_observation_model.audit import audit
            result = audit(batch, key, folder)
        elif stage == "report":
            from analysis.mstt_observation_model.report import report
            result = report(batch, folder)
        else:
            result = train(batch["jobs"][key], stage)
        record = dict(request=req, pid=os.getpid(), finished=time.time(), **result)
        write(folder/"result.json", record)
        write(receipt(key, stage), record)
    except BaseException as exc:
        from experiment_delivery import audit_failure
        audit_failure(PACKAGE.name, exc, batch=BATCH, key=stage+"/"+key)
        write(folder/"failure.json", dict(error=traceback.format_exc(), request=req, time=time.time()))
        raise


def launch(key, stage, cards, batch, src, binding, parents):
    folder = OPS/"attempts"/key/stage/str(time.time_ns())
    job_lock = (runtime.scheduler_dir(BATCH)/(key+".lock")).open("a")
    token = None
    try:
        try:
            fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if stage in ("train", "audit"):
            while cards:
                index, gpu = cards.pop(0)
                candidate = GpuLease(gpu["uuid"])
                if not candidate.acquire(dict(batch=BATCH, key=key, pid=os.getpid(), time=time.time())):
                    continue
                fresh = query_gpus(check_compute_mode=True).get(index)
                if fresh and fresh["uuid"] == candidate.uuid and idle(fresh):
                    token = candidate
                    break
                candidate.release()
            if not token:
                return
        folder.mkdir(parents=True)
        uid = token.uuid if token else ""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, NVIDIA_TF32_OVERRIDE="0", PYTHONDONTWRITEBYTECODE="1")
        for name in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TRAFFICFLOW_VALIDATION_CACHE"):
            env[name] = str(folder)
        for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "MSTT"):
            env[name+"_NUM_THREADS"] = "4"
        rid = batch["jobs"].get(key, {}).get("run_id", key)
        fd = token.handle.fileno() if token else None
        req = dict(key=key, stage=stage, run_id=rid, uuid=uid, gpu_fd=fd, job_fd=job_lock.fileno(),
                   attempt=str(folder), batch_sha=binding, sources=src, started=time.time(), parents=parents)
        write(folder/"request.json", req)
        args = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(folder/"request.json")]
        with (folder/"worker.log").open("a") as log:
            p = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                 pass_fds=(job_lock.fileno(), fd) if token else (job_lock.fileno(),))
        record = dict(pid=p.pid, ticks=start_ticks(p.pid), folder=str(folder), stage=stage, uuid=uid, run_id=rid)
        write(OPS/"active"/(key+".json"), record)
        return record, p
    finally:
        job_lock.close()
        if token:
            token.handle.close()  # the child still holds the open file description


def live(r):
    return (start_ticks(r["pid"]) == r["ticks"] and MODULE in cmdline(r["pid"])
            and r["folder"] in cmdline(r["pid"]))


def parents_for(k, s, done):
    return {key+"/"+stage: done[key, stage] for key, stage in dependencies(k, s)}


def accepted(k, s, binding, parents, src):
    path = receipt(k, s)
    if not path.is_file():
        return
    record = read(path)
    r = record["request"]
    require(r["batch_sha"] == binding and r["stage"] == s and r["key"] == k
            and record == read(Path(r["attempt"])/"result.json"), path)
    if r["parents"] != parents or (s in ("audit", "report") and r["sources"][s] != src[s]):
        return
    if s == "train":
        require(record["trained"], k)
    elif s == "archive":
        from experiment_delivery import register_training
        require(record["cpu2_verified"] and (OUT/record["relative_path"]/"archive_acceptance.json").is_file(), k)
        require(files(OUT/record["relative_path"]) == record["files"], k)
        register_training(OUT/record["relative_path"], batch=BATCH)
    elif s == "audit":
        require(record["blocks"] == 45 and record["qc"] and files(Path(record["tables"])) == record["files"], k)
    else:
        from experiment_archive import verify
        from experiment_delivery import accepted as delivered
        if not delivered(record.get("delivery")):
            return
        original = verify(record["delivery"]["archive"])
        require(record["accepted"] and record["blocks"] == 180 and files(original) == record["files"]
                and read(original/"QC.json")["verified_blocks"] == 180, k)
    return sha256_file(path)


def supervise(batch, src):
    binding = sha256_file(BINDING)
    active = {p.stem: read(p) for p in (OPS/"active").glob("*.json")}
    done, failed, children = {}, {}, {}
    while True:
        check_mount(OPS)
        for k, r in list(active.items()):
            if live(r):
                continue
            child = children.pop(k, None)
            rc = child.wait() if child else None
            folder = Path(r["folder"])
            if rc not in (0, None) or not (folder/"result.json").exists() or not receipt(k, r["stage"]).exists():
                failed[k] = dict(**r, exit_code=rc)
                write(folder/"exit.json", failed[k])
            del active[k]
            (OPS/"active"/(k+".json")).unlink(missing_ok=True)
        ready, waiting = [], {}
        for k, s in STAGES:
            if (k, s) in done or k in active or k in failed:
                continue
            if any(dep not in done for dep in dependencies(k, s)):
                continue
            parents = parents_for(k, s, done)
            sha = accepted(k, s, binding, parents, src)
            if sha:
                done[k, s] = sha
            else:
                ready.append((k, s, parents))
        stop = (OPS/"STOP").exists()
        hw = resources()
        cards = query_gpus(check_compute_mode=True)
        require(cards, "no device telemetry")
        free = [(i, c) for i, c in cards.items() if idle(c)]
        for key, stage, parents in ready:
            reason = None
            if stop:
                reason = "STOP"
            elif ((len(active)+1)*4 > hw["cpus"] or (len(active)+1)*32*GIB > hw["available"]-hw["reserve"]
                  or shutil.disk_usage(OPS).free < 32*GIB):
                reason = "capacity"
            elif stage == "archive" and any(r["stage"] == "archive" for r in active.values()):
                reason = "serial publish"
            else:
                launched = launch(key, stage, free, batch, src, binding, parents)
                if launched:
                    active[key], children[key] = launched
                    continue
                reason = "device or shared lease"
            waiting[key] = dict(stage=stage, reason=reason)
        complete = not (active or waiting or failed or stop) and set(done) == set(STAGES)
        state = dict(batch=BATCH, pid=os.getpid(), ticks=start_ticks(os.getpid()), heartbeat=time.time(),
                     controller_log=str(OPS/"controller.log"), next_check=str(OPS/"status.json"),
                     active=active, failed=failed, waiting=waiting, resources=hw, devices=cards, stop=stop,
                     trained=[k for k in KEYS if (k, "train") in done],
                     verified=[k for k in KEYS if (k, "archive") in done],
                     audited=[f for f in FREQ if (f, "audit") in done], accepted=complete,
                     remaining=[(k, s) for k, s in STAGES if (k, s) not in done])
        write(OPS/"status.json", state)
        print(time.strftime("%FT%T"), "active", list(active), "waiting", waiting, "failed", list(failed),
              "accepted stages", len(done), "/", len(STAGES), flush=True)
        if complete:
            return 0
        if not active and (stop or not waiting):
            return 3 if stop else 2
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--stage", choices=("preflight", "all", "status"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and not os.getenv("MSTT_AFR_DIRECT"), ROOT)
    require(git("branch", "--show-current").decode().strip() == BRANCH, "branch")
    if args.stage == "status":
        print((OPS/"status.json").read_text())
        return 0
    guard_writes()
    if args.worker:
        worker(args.worker)
        return 0
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OPS.mkdir(parents=True, exist_ok=True)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        for p in (runtime.gpu_lock_dir(), OPS, SCRATCH, PACKAGE):
            require(os.access(p, os.W_OK) and os.statvfs(p).f_favail > (128 if p == PACKAGE else 10000), p)
        require(shutil.disk_usage(PACKAGE).free > 12_000_000 and shutil.disk_usage(OPS).free > 64*GIB, "space")
        src = sources()
        hardware = dict(mount=check_mount(SCRATCH), memory=resources(), locks=str(runtime.gpu_lock_dir()),
                        devices=query_gpus(check_compute_mode=True), disk={str(p): [shutil.disk_usage(p).free,
                        os.statvfs(p).f_favail] for p in (PACKAGE, OPS)}, pid=os.getpid(), time=time.time(), sources=src)
        require(hardware["devices"], "device query failed")
        write(OPS/"starts"/f"{time.time_ns()}.json", hardware)
        if BINDING.exists():
            require(args.resume, "existing batch needs --resume")
            batch = read(BINDING)
            require(batch["training"] == src["training"] and batch["spec"] == SPEC and batch["code"] == str(ROOT)
                    and batch["output"] == str(OUT) and batch["scratch"] == str(SCRATCH)
                    and batch["input"] == os.environ["TRAFFICFLOW_DATA_ROOT"]
                    and list(batch["jobs"]) == KEYS, "training or batch identity changed")
        else:
            require(not DELIVERY.exists(), DELIVERY)
            batch = plan(src["training"])
            for job in batch["jobs"].values():
                require(not (OUT/job["relative_path"]).exists(), job["run_id"])
            write(BINDING, batch)
        print("matrix", batch["stages"], "pid", os.getpid(), "commit", src["commit"], flush=True)
        if args.stage == "preflight":
            return 0
        return supervise(batch, src)


if __name__ == "__main__":
    sys.exit(main())
