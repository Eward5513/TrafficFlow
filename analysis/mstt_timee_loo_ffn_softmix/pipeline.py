"""Finite post-publication stages. Failures are surfaced to the foreground controller."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from data_root import code_root, tmp_root
from task_runtime import runtime_env
from MSTT.run_contract import BEST, LOSS, sha256_file
from MSTT.run_time_decomposition import now, write_json
from MSTT.run_timee_loo_ffn_softmix import (FREQUENCIES, GIB, HOST_BYTES, MAX_THREADS, THREAD_ENV_KEYS,
                                            lease_card, resources, visible_uuids)
from .aggregate import day_worker
from .capacity import capacity
from .common import PROTOCOL, SEEDS, arrays, baseline, locate, network, read, require, write
from .compare import compare
from .delivery import archive, commit, destination, git, index_artifacts, published
from .online import online
from .report import finish, frequency_report


def prepare(state, configs, *, resume_audit=False):
    require(git("branch", "--show-current") == "exp/mstt-functional-routing", "wrong checkout")
    revision = git("rev-parse", "HEAD")
    if state.get("revision", revision) != revision:
        state.setdefault("previous_revisions", []).append(state["revision"])
    mount = destination()
    batch_id = state["jobs"][0]["spec"]["run_id"]
    root = Path(__file__).resolve().parent / "report" / batch_id
    scratch = tmp_root() / "trafficflow/tasks" / ("audit_"+batch_id)
    require(root.resolve() == root and scratch.resolve() == scratch and root.is_relative_to(code_root())
            and not git("ls-files", "--", str(root)), f"unexpected batch paths {root} or {scratch}")
    for job in state["jobs"]:
        require(destination(Path(mount["root"]) / job["spec"]["result_rel"]) == mount, job["spec"])
    if resume_audit:
        require(state["mount"] == mount and state["audit"] == str(root) and state["scratch"] == str(scratch)
                and state["report"] == str(root/"REPORT.md") and scratch.is_dir()
                and {p.name for p in root.iterdir()} == set(FREQUENCIES), "audit batch changed or already frozen")
        require(not any(p.is_symlink() for base in (root, scratch) for p in base.rglob("*")), "aliased batch file")
        net = network(configs[FREQUENCIES[0]])
        for job in state["jobs"]:
            freq = job["frequency"]
            directory, out, _ = locate(state, freq)
            published(job)
            saved = arrays(out / "network.npz")
            require(saved.keys() == net.keys() and all(np.array_equal(saved[k], net[k]) for k in net), out)
            winners = read(out / "winners.json")
            for role, name in (("main", BEST), ("loss", LOSS)):
                require(winners[role]["sha256"] == sha256_file(directory/name), directory/name)
            require(set(state["coverage"][freq]) == {"main/train"} and (out/"fixed.json").is_file()
                    and not (out/"decision.json").exists() and not (out/"main/test").exists()
                    and not (out/"main/validation/mean_qc.json").exists(), f"past day reduction: {out}")
        state.setdefault("audit_restarts", []).append(dict(
            stage=state["stage"], error=state["error"], revision=state["revision"],
            stopped=state["updated"], resumed=now(), cpu=state["cpu"]["validation"]))
        state.update(revision=revision, error=None, capacity_audit=capacity(state))
        return net
    require(not root.exists() and not scratch.exists(), f"batch collision {root} or {scratch}")
    state.update(revision=revision, mount=mount, audit=str(root), scratch=str(scratch), report=str(root/"REPORT.md"),
                 stage="training", error=None)
    state["capacity_start"] = capacity(state, configs)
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


def reduce_split(state, path, split, *, resume=False):
    start = time.monotonic()
    jobs = []
    completed = []
    for entry in state["jobs"]:
        freq = entry["frequency"]
        directory, out, scratch = locate(state, freq)
        expected = entry["spec"]["sources"]["classes"]
        dates = expected["train_dates" if split == "train" else split+"_dates_excluded"]
        windows = read(directory/"run_metadata.json")["sample_counts"][split]
        for role in roles(out, split):
            for seed in ([42] if split == "train" else SEEDS):
                sub = Path(role) / split / str(seed)
                qc = read(out / sub / "replay.json")
                require(sorted(qc["dates"]) == sorted(dates) and qc["windows"] == windows, out / sub)
                for date in qc["dates"]:
                    block = scratch / sub / f"{date}.npz"
                    marker = out / sub / date / "day.json"
                    if resume and marker.is_file():
                        record = read(marker)
                        require(record["day"] == date and (not block.exists() or
                                record["input_bytes"] == block.stat().st_size), marker)
                        names = ["metrics", "experts", "effective"]
                        if role == "main":
                            names.extend(["common", "pairs", "ranking", "cases"])
                        require(all((marker.parent / f"{name}.csv").stat().st_size for name in names), marker)
                        completed.append(block)
                    else:
                        jobs.append((block, out, role, split, seed))
    largest = max((job[0].stat().st_size for job in jobs), default=0)
    room = resources([])
    workers = min(len(jobs), len(room["cpus"]), room["headroom"]//(2*GIB+6*largest))
    require(workers > 0 or not jobs, f"insufficient CPU or RAM for {largest} byte shards")
    stats = state.setdefault("cpu", {})[split] = dict(processes=workers, jobs=len(jobs)+len(completed),
                                                     reused_days=len(completed), largest_day=largest)
    write_json(path, state)
    for key in THREAD_ENV_KEYS:
        os.environ[key] = "1"
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for job, result in zip(jobs, pool.map(partial(day_worker, resume=resume), jobs)):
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
    for block in completed:
        block.unlink(missing_ok=True)
    stats.update(seconds=time.monotonic()-start, points=total)
    stats["points_per_second"] = total/stats["seconds"]
    write_json(path, state)


def initialize_audit(state, path, net):
    root = Path(state["audit"])
    phase(state, path, "published")
    for job in state["jobs"]:
        require(job["status"] == "published", job["spec"])
        published(job)
    state["capacity_audit"] = capacity(state)
    write_json(path, state)
    root.mkdir(parents=True)
    Path(state["scratch"]).mkdir(parents=True)
    for freq in FREQUENCIES:
        directory, out, _ = locate(state, freq)
        out.mkdir()
        np.savez_compressed(out/"network.npz", **net)
        require(destination() == state["mount"], "CPU2 changed before E lookup")
        write(out / "baseline.json", baseline(directory, Path(state["mount"]["root"])))


def postprocess(state, path, net, *, resume_audit=False):
    root = Path(state["audit"])
    if not resume_audit:
        initialize_audit(state, path, net)
    splits = ("validation", "test") if resume_audit else ("train", "validation", "test")
    for split in splits:
        reuse = resume_audit and split == "validation"
        if not reuse:
            phase(state, path, split+"_replay")
            jobs = [(freq, split, seed) for seed in ([42] if split == "train" else SEEDS) for freq in FREQUENCIES]
            if split == "train":
                jobs.extend((freq, "panel", 42) for freq in FREQUENCIES)
            gpu_jobs(state, path, jobs)
        phase(state, path, split+"_statistics")
        reduce_split(state, path, split, resume=reuse)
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
    deliver(state, path)
    print(main, flush=True)


def deliver(state, path, *, resume=False):
    root = Path(__file__).resolve().parent / "report" / state["jobs"][0]["spec"]["run_id"]
    require(state["stage"] == "audit_commit" and state["audit"] == str(root) and root.resolve() == root,
            "unexpected audit batch or stage")
    manifest = read(root / "manifest.json")
    require(manifest["code"] == state["revision"] and manifest["experiment"] == state["signature"]
            and manifest["runs"] == [j["spec"] for j in state["jobs"]]
            and manifest["archive"] == [j["cpu2_backup"] for j in state["jobs"]]
            and all(r["status"] == "verified" for r in manifest["archive"]), "audit identity or archive mismatch")
    records = state.setdefault("artifact_commits", [])
    if resume:
        git("merge-base", "--is-ancestor", state["revision"], "HEAD")
    revision = git("rev-parse", "HEAD") if resume else state["revision"]
    state.setdefault("delivery_revision", revision)
    require(revision == (records[-1]["sha"] if records else state["delivery_revision"]), "delivery HEAD changed")
    state.update(error=None, updated=now())
    write_json(path, state)
    for record in commit(root, revision, records):
        records.append(record)
        state.update(updated=now(), artifact_bytes=sum(r["bytes"] for r in records))
        write_json(path, state)
        print(now(), "audit commit", record, flush=True)
    state["artifact_commit"] = records[-1]["sha"]
    phase(state, path, "complete")
    print(f"训练完成 {sum(j['status']=='published' for j in state['jobs'])}/4，审计覆盖 {len(state['coverage'])}/4，"
          f"归档核对 {sum(j['cpu2_backup']['status']=='verified' for j in state['jobs'])}/4",
          state["report"], path, state["artifact_commit"], sep="\n", flush=True)
