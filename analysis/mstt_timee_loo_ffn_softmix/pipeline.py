"""Finite post-publication stages. Failures are surfaced to the foreground controller."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from data_root import code_root, tmp_root
from task_runtime import runtime_env
from MSTT.run_time_decomposition import now, write_json
from MSTT.run_timee_loo_ffn_softmix import (FREQUENCIES, GIB, HOST_BYTES, MAX_THREADS, THREAD_ENV_KEYS,
                                            lease_card, resources, visible_uuids)
from .aggregate import day_worker
from .common import PROTOCOL, SEEDS, baseline, locate, network, read, require, write
from .compare import compare
from .delivery import archive, commit, destination, git, index_artifacts, published
from .online import online
from .report import finish, frequency_report


def prepare(state, configs):
    require(git("branch", "--show-current") == "exp/mstt-functional-routing", "wrong checkout")
    revision = git("rev-parse", "HEAD")
    if state.get("revision", revision) != revision:
        state.setdefault("previous_revisions", []).append(state["revision"])
    mount = destination()
    batch_id = state["jobs"][0]["spec"]["run_id"]
    root = Path(__file__).resolve().parent / "report" / batch_id
    scratch = tmp_root() / "trafficflow/tasks" / ("audit_"+batch_id)
    require(not root.exists() and not scratch.exists() and root.resolve().is_relative_to(code_root())
            and not git("ls-files", "--", str(root)), f"batch collision {root} or {scratch}")
    for job in state["jobs"]:
        require(destination(Path(mount["root"]) / job["spec"]["result_rel"]) == mount, job["spec"])
    state.update(revision=revision, mount=mount, audit=str(root), scratch=str(scratch), report=str(root/"REPORT.md"),
                 stage="training", error=None)
    return network(configs[FREQUENCIES[0]])


def phase(state, path, name):
    state.update(stage=name, updated=now())
    write_json(path, state)
    print(now(), name, state["audit"], flush=True)


def gpu_jobs(state, path, tasks):
    active = []
    visible = visible_uuids()
    require(visible, "no visible GPU for audit")
    try:
        while tasks or active:
            for item in active[:]:
                status = item["child"].poll()
                if status is not None:
                    active.remove(item)
                    require(status == 0, f"GPU audit exit {status}, see {item['log']}")
            if tasks:
                gate = resources(active)
                if gate["cpus"] and gate["headroom"] >= HOST_BYTES and gate["pressure"] <= 20:
                    lease, count = lease_card(visible - {j["uuid"] for j in active})
                    if lease:
                        try:
                            freq, split, seed = tasks.pop(0)
                            log = path.parent / "logs" / f"audit_{freq}_{split}_{seed}.log"
                            n = min(MAX_THREADS, max(1, len(gate["cpus"])//min(count, len(tasks)+1)))
                            cpus = gate["cpus"][:n]
                            env = runtime_env()
                            env.update(CUDA_VISIBLE_DEVICES=lease.uuid, MSTT_NUM_THREADS=str(n),
                                       **{k: str(n) for k in THREAD_ENV_KEYS})
                            with log.open("x") as stream:
                                child = subprocess.Popen(["taskset", "--cpu-list", ",".join(map(str, cpus)),
                                    sys.executable, "-u", "-m", "analysis.mstt_timee_loo_ffn_softmix.replay",
                                    str(path), freq, split, str(seed)], env=env, cwd=code_root(),
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    pass_fds=(lease.handle.fileno(),))
                            active.append(dict(pid=child.pid, child=child, uuid=lease.uuid, cpus=cpus, log=str(log)))
                            state["gpu_peak"] = max(len(active), state.get("gpu_peak", 0))
                        finally:
                            lease.handle.close()
            state["audit_workers"] = [{k:v for k,v in j.items() if k != "child"} for j in active]
            write_json(path, state)
            if active or tasks:
                time.sleep(2 if active else 15)
    finally:
        for item in active:
            item["child"].wait()


def roles(out, split):
    winners = read(out / "winners.json")
    return ["main"] if split == "train" or winners["main"]["epoch"] == winners["loss"]["epoch"] else ["main", "loss"]


def reduce_split(state, path, split):
    start = time.monotonic()
    jobs = []
    for freq in FREQUENCIES:
        directory, out, scratch = locate(state, freq)
        for role in roles(out, split):
            for seed in ([42] if split == "train" else SEEDS):
                sub = Path(role) / split / str(seed)
                qc = read(out / sub / "replay.json")
                require(qc["dates"] and qc["windows"] == read(directory/"run_metadata.json")["sample_counts"][split],
                        out / sub)
                jobs.extend((scratch / sub / f"{date}.npz", out, role, split, seed) for date in qc["dates"])
    largest = max(job[0].stat().st_size for job in jobs)
    room = resources([])
    workers = min(len(jobs), len(room["cpus"]), room["headroom"]//(2*GIB+6*largest))
    require(workers > 0, f"insufficient CPU or RAM for {largest} byte shards")
    stats = state.setdefault("cpu", {})[split] = dict(processes=workers, jobs=len(jobs), largest_day=largest)
    write_json(path, state)
    for key in THREAD_ENV_KEYS:
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for job, result in zip(jobs, pool.map(day_worker, jobs)):
            require(Path(result).is_relative_to(job[1]), result)
            job[0].unlink()  # private uncompressed audit input only
    total = 0
    for freq in FREQUENCIES:
        directory, out, _ = locate(state, freq)
        for role in roles(out, split):
            coverage = compare(directory, out, role, split)
            state.setdefault("coverage", {}).setdefault(freq, {})[f"{role}/{split}"] = coverage
            total += coverage["points"]
        if split == "train":
            online(directory, out)
    stats.update(seconds=time.monotonic()-start, points=total)
    stats["points_per_second"] = total/stats["seconds"]
    write_json(path, state)


def postprocess(state, path, net):
    root = Path(state["audit"])
    phase(state, path, "published")
    for job in state["jobs"]:
        require(job["status"] == "published", job["spec"])
        directory, _, _ = published(job)
    # Reserve scratch for one split and space for both worktree and Git objects.
    samples = read(directory / "run_metadata.json")["sample_counts"]
    max_points = 4*1406*max(samples["train"], 10*samples["validation"], 10*samples["test"])
    git_bytes = 4*1406*5*(samples["validation"]+samples["test"])*480 + 6*GIB
    require(shutil.disk_usage(code_root()).free >= git_bytes, f"checkout requires {git_bytes} bytes")
    scratch_bytes = max_points*800+4*GIB
    if tmp_root().stat().st_dev == code_root().stat().st_dev:
        scratch_bytes += git_bytes
    require(shutil.disk_usage(tmp_root()).free >= scratch_bytes, f"scratch requires {scratch_bytes} bytes")
    root.mkdir(parents=True)
    Path(state["scratch"]).mkdir(parents=True)
    for freq in FREQUENCIES:
        directory, out, _ = locate(state, freq)
        out.mkdir()
        np.savez_compressed(out/"network.npz", **net)
        write(out / "baseline.json", baseline(directory))
    for split in ("train", "validation", "test"):
        phase(state, path, split+"_replay")
        jobs = [(freq, split, seed) for seed in ([42] if split == "train" else SEEDS) for freq in FREQUENCIES]
        if split == "train":
            jobs.extend((freq, "panel", 42) for freq in FREQUENCIES)
        gpu_jobs(state, path, jobs)
        phase(state, path, split+"_statistics")
        reduce_split(state, path, split)
        if split == "validation":
            predictions = {f: frequency_report(locate(state, f)[1], f, validation=True) for f in FREQUENCIES}
            write(root / "frozen.json", dict(protocol=PROTOCOL, validation=predictions, timestamp=now()))
    phase(state, path, "report")
    results = {f: frequency_report(locate(state, f)[1], f) for f in FREQUENCIES}
    phase(state, path, "archive")
    for job in state["jobs"]:
        state["archiving"] = job["spec"]["official_run"]
        write_json(path, state)
        job["cpu2_backup"] = archive(job, state, path.parent)
        write_json(path, state)
    phase(state, path, "audit_commit")
    main = finish(root, state, results)
    index_artifacts(root)
    state["artifact_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    state["artifact_commit"] = commit(root, state["revision"])
    phase(state, path, "complete")
    print(f"训练完成 {sum(j['status']=='published' for j in state['jobs'])}/4，审计覆盖 {len(results)}/4，"
          f"归档核对 {sum(j['cpu2_backup']['status']=='verified' for j in state['jobs'])}/4",
          main, state["report"], path, state["artifact_commit"], sep="\n", flush=True)
