"""Foreground SPA8 controller. Requires explicit GPU4 CPU2 storage bindings."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from MSTT import run_time_decomposition as queue
from analysis.mstt_spatial_proxy_attention_audit.protocol import (
    CONFIG, FREQS, PARENT, REPORT, ROOT, RULES, digest, freeze, match_files, plan, published_files,
    read, require, sha, write,
)
from data_root import code_root, data_root, new_run_id, output_root, tmp_root
from task_runtime import bulk_workspace, gpu_lock_dir, scheduler_dir, validate_task_id

BRANCH = "exp/mstt-attention-lowrank"
STAGES = ("train", "archive", "capture", "intervene", "aggregate")
GPU = {"train", "capture", "intervene"}
GB = 10**9
REPORT_ESTIMATE = 12_000_000
BULK_ESTIMATE = 220 * GB


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def mounted(path, role):
    path = path.resolve(strict=True)
    spec = json.loads(command("findmnt", "-J", "-T", str(path), "-o", "SOURCE,TARGET,FSTYPE"))["filesystems"][0]
    require(spec["fstype"] in ("nfs", "nfs4", "fuse.sshfs"), f"BLOCKED: {path} is not a network mount")
    host, sep, exported = spec["source"].partition(":")
    host = host.split("@")[-1]
    require(sep and exported.startswith("/"), f"unknown mount {spec}")
    # Some GPU4 hosts mount CPU2 by address without a DNS alias. Pin the
    # verified export and mount point together, including in every worker.
    if os.environ.get("SPA8_CPU2_SOURCE"):
        require(spec["source"] == os.environ["SPA8_CPU2_SOURCE"] and
                spec["target"] == os.environ["SPA8_CPU2_MOUNT"], f"CPU2 mount changed: {spec}")
    elif host.split(".")[0].lower() != "cpu2":
        require(socket.gethostbyname(host) == socket.gethostbyname("cpu2"), f"unverified CPU2 server {host}")
    remote = Path(exported) / path.relative_to(spec["target"])
    require(remote == Path(os.environ[f"SPA8_CPU2_{role}"]), f"unexpected CPU2 {role} {remote}")
    with tempfile.NamedTemporaryFile(dir=path) as f:
        f.write(b"spa8")
        f.flush()
        os.fsync(f.fileno())
        require(Path(f.name).read_bytes() == b"spa8", f"cannot read back {path}")
    return dict(**spec, remote=str(remote), path=str(path), free=shutil.disk_usage(path).free)


def environment(action, audit_id):
    require(socket.gethostname().split(".")[0].lower() == "gpu4", "GPU4 execution only")
    require(code_root() == ROOT and command("git", "branch", "--show-current") == BRANCH, "wrong worktree")
    exclusions = [":(exclude,literal)analysis/EXPERIMENT_INDEX.md"]
    if action in ("resume", "audit-only", "report-only"):
        delivery = REPORT.relative_to(ROOT)
        for name in ("REPORT.md", "BLOCKERS.md"):
            exclusions.append(f":(exclude,literal){delivery}/{audit_id}/{name}")
    require(not command("git", "status", "--porcelain", "--untracked-files=normal", "--", ".", *exclusions),
            "dirty checkout")
    rc = (Path.home() / ".bashrc").read_text(encoding="utf-8")
    roots = dict(CODE_ROOT=code_root(), OUTPUT_ROOT=output_root(), DATA_ROOT=data_root(), TMP_ROOT=tmp_root())
    for key in roots:
        require("TRAFFICFLOW_" + key in rc, f"check .bashrc TRAFFICFLOW_{key}")
    require(("conda" in rc or "activate" in rc) and
            Path(os.environ.get("CONDA_PREFIX") or os.environ.get("VIRTUAL_ENV") or ".").resolve()
            == Path(sys.prefix).resolve(), "activate the configured training environment")
    scratch = Path(os.environ["SPA8_SCRATCH"])
    require(scratch.is_absolute(), "use absolute mounted scratch path")
    scratch = scratch.resolve(strict=True)
    for root in (code_root(), output_root() / "xuancheng26", data_root() / "xuancheng26", tmp_root()):
        require(scratch != root and root not in scratch.parents and scratch not in root.parents,
                f"scratch overlaps {root}")
    return dict(roots={k: str(v) for k, v in roots.items()}, python=sys.executable,
                output=mounted(output_root(), "OUTPUT_ROOT"), scratch=mounted(scratch, "TMP_ROOT"),
                checkout_free=shutil.disk_usage(ROOT).free, report_estimate=REPORT_ESTIMATE,
                bulk_estimate=BULK_ESTIMATE, sha=command("git", "rev-parse", "HEAD"),
                branch=BRANCH, config=sha(CONFIG), parent=sha(PARENT), protocol=digest([plan(), RULES]))


def limits():
    available = queue.mem_available()
    cpus = sorted(os.sched_getaffinity(0))
    cap = len(cpus)
    for directory, remaining in queue.cgroup_ancestors():
        if remaining is not None:
            available = min(available, remaining)
        file = Path(directory) / "cpu.max"
        if file.exists():
            quota, period = file.read_text().split()
            if quota != "max":
                cap = min(cap, int(quota)//int(period))
    return cpus, cap, available


def new_plan(name, env, nid):
    jobs = {}
    for freq in FREQS:
        dataset = f"variable_{freq}_p5_p15"
        rid = new_run_id("MSTT", dataset) + "_spa8"
        job = dict(run_id=rid, dataset_id=dataset, frequency=freq, code=env["sha"], config=env["config"])
        if nid:
            path = nid.resolve() / f"{freq}.json"
            if path.is_file():
                job["nid"] = dict(path=str(path), hash=sha(path))
        from analysis.mstt_spatial_proxy_attention_audit.identity import locations
        job["result_rel"] = str(locations(job)["result_rel"])
        jobs[freq] = job
    return dict(name=name, env=env, jobs=jobs, design=plan(), rules=RULES)


def gpu_idle(card):
    return not card["pids"] and card["util"] <= 2 and card["memory_used"] < 1024 and queue.gpu_ready(card)


def claim(job):
    for index, card in sorted(queue.query_gpus().items()):
        if not gpu_idle(card):
            continue
        uuid = card["uuid"]
        lease = queue.GpuLease(uuid)
        if lease.acquire(dict(**job, pid=os.getpid(), start=queue.start_ticks(os.getpid()), namespace="mstt_spa8")):
            current = queue.query_gpus()[index]
            if current["uuid"] == uuid and gpu_idle(current):
                return lease
            lease.release()
    return None


def stage_action(stage, job, base, note):
    from MSTT.train import publish_mstt_run, main as train, _mstt_contract
    from MSTT.trainer import finalize_run
    from analysis.mstt_spatial_proxy_attention_audit.identity import arguments, check_config, freeze_inputs, locations, resolved

    manifests = base / "manifests"
    bound = (manifests / "identity.json").is_file()
    sealed = (base / "sealed.json").is_file()
    require(sealed or not (base / "coverage.json").exists(), f"{base}: coverage without seal")
    if sealed and stage != "aggregate":
        # Never repair or refresh sealed evidence. Aggregate runs the read-only
        # acceptance gate even when all preceding stages are skipped.
        note["reused"] = True
        return "sealed_pending_verification"
    if not bound:
        require(not any((base / name).exists() for name in ("cache", "arrays", "receipts", "coverage.json")),
                f"{base}: evidence without frozen identity")
    else:
        for name in ("inputs", "archive", "donors", "official"):
            require((manifests / f"{name}.json").is_file(), f"{base}: missing frozen {name}")
        if (base / "arrays/interventions").exists():
            require((manifests / "controls.json").is_file() and (base / "receipts/references.json").is_file(),
                    f"{base}: missing reference binding")
    if stage == "aggregate":
        from analysis.mstt_spatial_proxy_attention_audit.scores import aggregate
        from analysis.mstt_spatial_proxy_attention_audit.pack import seal, verify
        if (base / "sealed.json").exists():
            verify(base)
            note["reused"] = True
            return "audited"
        aggregate(base)
        seal(base)
        return "audited"
    places = locations(job)
    official, temp = places["official_run"], places["temp_run"]
    require(temp.resolve() == temp and base.parent in temp.parents, f"redirected scratch run {temp}")
    rid = job["run_id"]
    note.update(official=str(official), temp=str(temp))
    archive_path = manifests / "archive.json"
    if archive_path.exists():
        require(official.is_dir(), f"{base}: archived SPA run disappeared: {official}")
    if official.exists() or temp.exists() or stage != "train":
        require((manifests / "inputs.json").is_file(), f"{base}: missing training source lock")
    if stage == "train":
        freeze_inputs(base, job)
        path = official if official.exists() else temp
        verdict = queue.classify_run(path, run_id=rid)
        note["recovery"] = verdict
        if official.exists():
            require(verdict["action"] == "accept", f"official collision {path}")
        if (path / "resolved_config.json").exists():
            check_config(read(path / "resolved_config.json"), resolved(job))
        action = verdict["action"]
        note["reused"] = action == "accept"
        if action == "finish":
            finalize_run(temp, device="cuda:0", write_base=places["write_base"])
        elif action in ("resume", "wait", "retry"):
            require(action == "resume" or not (temp / "last_checkpoint.pt").exists(), "damaged last checkpoint")
            argv = arguments(job)
            if job.get("result_rel"):
                argv.extend(["--result-rel", job["result_rel"]])
            if action == "resume":
                argv.extend(["--resume", str(temp / "last_checkpoint.pt")])
            note["train_argv"] = argv
            train(argv)
        else:
            require(action == "accept", verdict)
        _mstt_contract(path)
        check_config(read(path / "resolved_config.json"), resolved(job))
        return "completed"
    if stage == "archive":
        if temp.exists():
            _mstt_contract(temp)
            check_config(read(temp / "resolved_config.json"), resolved(job))
            require(publish_mstt_run(places) == official, "unexpected publication")
        _mstt_contract(official)
        from experiment_delivery import register_training
        register_training(official)
        note["published"] = True
        check_config(read(official / "resolved_config.json"), resolved(job))
        note["storage"] = mounted(output_root(), "OUTPUT_ROOT")
        files = published_files(official)
        if archive_path.exists():
            match_files(f"{base.name} SPA {official}", read(archive_path)["files"], files)
        freeze(archive_path, dict(run_id=rid, official=str(official), files=files))
        return "archived"
    from analysis.mstt_spatial_proxy_attention_audit.capture import capture, intervene
    _mstt_contract(official)
    if not bound:
        require(stage == "capture", f"{base}: no captured identity")
        freeze_inputs(base, job)
    require(read(archive_path)["run_id"] == rid, "not archived")
    (capture if stage == "capture" else intervene)(base, job, official)
    return "captured" if stage == "capture" else "intervened"


def mount_io():
    """Mount-wide counters include traffic from concurrent clients on this host."""
    data = {}
    mount = None
    for line in Path("/proc/self/mountstats").read_text().splitlines():
        if line.startswith("device "):
            mount = line.split()[4] if " fstype nfs" in line else None
        elif mount and line.strip().startswith("bytes:"):
            values = list(map(int, line.split()[1:]))
            if len(values) >= 6:
                data[mount] = values[4:6]
    return data


def worker(request):
    args = read(request)
    stage, job = args["stage"], args["job"]
    base = Path(args["base"])
    control = request.parent.parent
    require(control.parent == scheduler_dir("mstt_spa8") and stage in STAGES, "unbound worker")
    require(base == Path(os.environ["SPA8_SCRATCH"]).resolve() / "mstt_spa8" / control.name / job["frequency"]
            and base == base.resolve() and job == read(control / "plan.json")["jobs"][job["frequency"]],
            "worker path/plan mismatch")
    for fd, path in zip(args["fds"], (control / "controller.lock", gpu_lock_dir() / (args["gpu"]+".lock"))):
        require(os.path.samefile(f"/proc/self/fd/{fd}", path), "missing inherited lease")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(len(args["fds"]) == (2 if stage in GPU else 1) and os.environ["CUDA_VISIBLE_DEVICES"] == args["gpu"],
            "worker lease mismatch")
    note = dict(**args, pid=os.getpid(), start_ticks=queue.start_ticks(os.getpid()), start=time.time(),
                status="running", affinity=sorted(os.sched_getaffinity(0)))
    result = request.with_suffix(".result.json")
    note["mount_bytes_start"] = mount_io()
    try:
        require(command("git", "rev-parse", "HEAD") == job["code"] and sha(CONFIG) == job["config"], "code drift")
        mounted(Path(os.environ["SPA8_SCRATCH"]), "TMP_ROOT")
        mounted(output_root(), "OUTPUT_ROOT")
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        import torch
        note.update(torch=str(torch.__version__), cuda=torch.version.cuda, threads=torch.get_num_threads())
        if stage in GPU:
            require(torch.cuda.device_count() == 1, "one GPU per process")
            note["device"] = torch.cuda.get_device_name()
        with bulk_workspace(job["run_id"], base.parent):
            note["status"] = stage_action(stage, job, base, note)
        if stage in GPU:
            note["peak_gpu"] = torch.cuda.max_memory_allocated()
    except BaseException:
        note.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        note["mount_bytes_end"] = mount_io()
        note.update(seconds=time.time()-note["start"], peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    io=Path("/proc/self/io").read_text())
        write(result, note)


def launch(control, root, job, stage, cpus, lease, lock):
    token = f"{stage}-{job['frequency']}-{time.time_ns()}"
    request = control / "attempts" / (token + ".json")
    log = root / "logs" / (token + ".log")
    log.parent.mkdir(exist_ok=True)
    base = root / job["frequency"]
    base.mkdir(exist_ok=True)
    tmp = root / "process_cache" / job["frequency"]
    tmp.mkdir(parents=True, exist_ok=True)
    uuid = lease.uuid if lease else ""
    argv = [sys.executable, "-m", "MSTT.run_spatial_proxy_attention", "_worker", str(request)]
    info = dict(stage=stage, job=job, gpu=uuid, cpus=cpus, base=str(base), command=argv, log=str(log),
                attempt=token, started=time.time())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, MSTT_NUM_THREADS=str(len(cpus)), OMP_MAX_ACTIVE_LEVELS="1",
               TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp), MPLCONFIGDIR=str(tmp), MKL_DYNAMIC="FALSE")
    fds = (lock.fileno(),) + ((lease.handle.fileno(),) if lease else ())
    write(request, dict(**info, fds=fds))
    with log.open("xb") as f:
        child = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                 pass_fds=fds, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    if lease:
        lease.handle.close()  # inherited descriptor holds flock until the child exits
    info.update(pid=child.pid, start_ticks=queue.start_ticks(child.pid), status="running")
    return child, request, info


def heartbeat(info, root):
    freq = info["job"]["frequency"]
    info.update(heartbeat=time.time(), rss=queue.rss_bytes(info["pid"]))
    progress = root / freq / "progress.json"
    if progress.exists():
        info["progress"] = read(progress)
    if info["stage"] == "train":
        work = root / "trafficflow/tasks" / info["job"]["run_id"]
        for last in work.glob("xuancheng26/training_results_3s/datasets/*/*/MSTT/*/*/*/*/*/last_checkpoint.pt"):
            history = last.parent / "training_history.json"
            try:
                modified = last.stat().st_mtime
            except FileNotFoundError:  # trainer removes last during finalization
                continue
            info.update(last=str(last), modified=modified)
            if history.exists():
                rows = read(history)
                if rows:
                    info["epoch"] = rows[-1]["epoch"]
                    info["steps"] = rows[-1].get("train_batches")
        with Path(info["log"]).open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size-512))
            info["tail"] = stream.read().decode(errors="replace")


def dispatch(stage, frequencies, control, root, state, lock):
    pending, running, passed = list(frequencies), {}, []
    status = state["stages"][stage] = {f: {"status": "queued"} for f in pending}
    while pending or running:
        for freq, (child, request, info) in list(running.items()):
            if child.poll() is None:
                heartbeat(info, root)
                continue
            result = request.with_suffix(".result.json")
            item = read(result) if result.exists() else dict(info, status="failed", error="missing exit receipt")
            status[freq] = item
            if child.returncode == 0 and item["status"] not in ("failed", "running"):
                passed.append(freq)
            else:
                state["failures"].append(item["attempt"])
            del running[freq]
        if (control / "STOP").exists():
            pending.clear()
            state["paused"] = True
        if pending and len(running) < 4:
            cpus, cap, ram = limits()
            used = {c for _, _, info in running.values() for c in info["cpus"]}
            idle = [c for c in cpus if c not in used]
            sample = queue.cpu_sample([v[0].pid for v in running.values()], seconds=0.5)
            room = min(cap - 1, int(sample["ncpu"] - sample["host_busy"] + sample["own_busy"]) - 1)
            n = min(len(idle), 8, room - len(used))
            need = (32 if stage == "train" else 16) * GB
            freq = pending[0]
            job = state["jobs"][freq]
            wait = dict(status="waiting", available_ram=ram, need=need, cpu_room=room, cap=cap)
            if cap < 2:
                raise RuntimeError(f"BLOCKED: CPU quota {cap} cannot leave controller room")
            if n < 1 or ram < 16*GB + need * (len(running)+1):
                wait["reason"] = "CPU or RAM headroom"
            else:
                lease = claim(job) if stage in GPU else None
                if stage in GPU and not lease:
                    wait["reason"] = "GPU busy / low VRAM / UUID lock"
                else:
                    running[freq] = launch(control, root, job, stage, idle[:n], lease, lock)
                    wait = running[freq][2]
                    pending.pop(0)
            status[freq] = wait
        state["heartbeat"] = time.time()
        write(control / "status.json", state)
        if pending or running:
            time.sleep(8)
    return [f for f in frequencies if f in passed]


def aligned(root, frequencies):
    hashes = set()
    for freq in frequencies:
        identity = read(root / freq / "manifests/identity.json")
        hashes.add(digest([identity["nodes"], [(r["split"], r["date"], r["target"], r["seed"], r["label"])
                                              for r in identity["rows"]]]))
    require(len(hashes) == 1, "cross-frequency labels/roads/UID mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "status", "run", "resume", "audit-only", "report-only"))
    parser.add_argument("audit_id", type=validate_task_id)
    parser.add_argument("--nid-dir", type=Path)
    args = parser.parse_args()
    control = scheduler_dir("mstt_spa8") / args.audit_id
    if args.action == "status":
        print(json.dumps(read(control / "status.json"), ensure_ascii=False, indent=2))
        return
    env = environment(args.action, args.audit_id)
    os.environ["TRAFFICFLOW_BATCH_ID"] = args.audit_id
    root = Path(env["scratch"]["path"]) / "mstt_spa8" / args.audit_id
    if args.action == "plan":
        print(json.dumps(dict(env=env, design=plan(), resources=limits()), indent=2))
        return
    control.mkdir(parents=True, exist_ok=True)
    with (control / "controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = control / "plan.json"
        if args.action == "run":
            require(not path.exists() and not root.exists() and not (REPORT / args.audit_id).exists(), "id collision")
            require(env["scratch"]["free"] >= BULK_ESTIMATE and env["output"]["free"] >= 40*GB
                    and env["checkout_free"] >= REPORT_ESTIMATE, f"BLOCKED insufficient capacity {env}")
            write(path, new_plan(args.audit_id, env, args.nid_dir))
        design = read(path)
        if design["env"]["sha"] != env["sha"] and args.action == "report-only":
            from experiment_delivery import accepted
            prior = read(control / "local_delivery.json")
            require(accepted(prior) and prior["code"] == design["env"]["sha"], "prior report drift")
            command("git", "merge-base", "--is-ancestor", prior["code"], "HEAD")
            delta = command("git", "diff", "--name-only", prior["code"], "HEAD").splitlines()
            require(set(delta) <= set(prior["reports"]) | {"analysis/EXPERIMENT_INDEX.md"}, "code drift")
            env["sha"] = prior["code"]
        for key in ("sha", "protocol", "python", "config", "parent", "roots"):
            require(design["env"][key] == env[key], f"{key} changed")
        for key in ("output", "scratch"):
            require(design["env"][key]["remote"] == env[key]["remote"], "mount changed")
        root.mkdir(parents=True, exist_ok=True)
        require(root.resolve() == root, "scratch redirected")
        if args.action == "run":
            freeze(root / "plan.json", design)
        else:
            require(read(root / "plan.json") == design, f"{root}: frozen plan mismatch")
        state = dict(jobs=design["jobs"], stages={}, failures=[], started=time.time(), action=args.action,
                     pid=os.getpid(), ticks=queue.start_ticks(os.getpid()), status="running")
        try:
            active = list(FREQS)
            stages = STAGES if args.action in ("run", "resume") else STAGES[1:] if args.action == "audit-only" else ()
            for stage in stages:
                active = dispatch(stage, active, control, root, state, lock)
                if state.get("paused") or not active:
                    break
                if stage == "capture":
                    aligned(root, active)
            if state.get("paused"):
                state["status"] = "paused"
            elif state["failures"]:
                state["status"] = "INCOMPLETE"
            else:
                aligned(root, active)
                cpus, cap, ram = limits()
                require(cap >= 2 and ram > 16*GB, "BLOCKED: report resources")
                threads = min(8, cap-1)
                os.sched_setaffinity(0, cpus[:threads])
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    os.environ[key] = str(threads)
                os.environ.update(MPLCONFIGDIR=str(root / "mpl"), TMPDIR=str(root), CUDA_VISIBLE_DEVICES="")
                tempfile.tempdir = str(root)
                from analysis.mstt_spatial_proxy_attention_audit.report import deliver
                state["status"] = deliver(root, control, design, state)
        except BaseException:
            state.update(status="BLOCKED", error=traceback.format_exc())
            raise
        finally:
            write(control / "status.json", state)
        if state["status"] not in ("COMPLETE", "REBUILT"):
            from experiment_delivery import audit_failure
            audit_failure("mstt_spatial_proxy_attention_audit", state.get("error", state["status"]), batch=args.audit_id)
            raise SystemExit(state["status"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]))
    else:
        main()
