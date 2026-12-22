"""CPU2 inflow-only review. From the configured checkout with CUDA hidden and BLAS threads set to 1:

python -B -u -m analysis.mstt_timee_loo_decoupled.kalman_review

Creates one new CPU2 generation and updates its index row. After writing and reviewing
KALMAN_LOO_REVIEW.md, pass --link-report GENERATION to verify the receipt and link it.
No model imports, publication, Git staging or commits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
import os
import platform
import resource
import socket
import sys
import threading
import time
import traceback

import numpy as np

import data_root as dr
import experiment_archive as archive
import experiment_index as index
from .compact_io import DAYS, FREQ, encoded, need, seeds, sha
from .kalman_effects import ARMS, BLENDS, CONTRASTS, PARAMETERS, PARAMETERS_SHA256, baseline, evaluate, fit
from .kalman_sources import (BATCH, BRANCH, EXPERIMENTS, GROUPS, HISTORY, OBS, OLD, REPORT, REVIEW,
                             Inputs, group_digest)
from .kalman_summary import summarize, table

MODULE = "timee_kalman_loo"
BASE = archive.RESULTS / "audits" / MODULE / BATCH
NARRATIVE = REPORT / "KALMAN_LOO_REVIEW.md"


def register(item, status):
    item["scope"] = status
    item["time"] = index.timestamp()
    index.update(item)


def describe(runs):
    ids = "；".join(f"{f} " + " / ".join(runs[f][role]["run"] for role in EXPERIMENTS) for f in FREQ)
    return ("复用 E / A / S1 / S2，主最佳已核，训练与推理均 0。"
            + " / ".join(EXPERIMENTS.values()) + "。各实验下 seed_42/，按角色列 run。"
            + ids)


def scan(src, folder, f, split, frozen, log):
    path = folder/f
    path.mkdir()
    refs = src.references(f, split)
    _, cls = src.network[f]
    records, proofs, roads = [], [], {}
    keys = list(product(DAYS[split], seeds(split)))

    def paired():
        for i, (date, seed) in enumerate(keys, 1):
            a, proof = src.pair(f, split, date, seed)
            (path/f"{date}_{seed}_input.json").write_bytes(encoded(proof))
            proofs.append(proof)
            baseline(f, a)
            log(split, f, i, "/", len(keys), date, seed, "paired", proof["points"],
                "max |E-T|", proof["diffs"]["T"]["max"])
            yield a

    if split == "validation":
        blocks = list(paired())
        params = {arm: fit(f, blocks, arm) for arm in ARMS}
        log(split, f, "alpha", *(params[k]["alpha"] for k in ARMS))
    else:
        need(split == "test" and frozen is not None, split)
        params = frozen["alpha"][f]
        blocks = paired()
    for (date, seed), a in zip(keys, blocks, strict=True):
        masses, stats, road, qc = evaluate(f, a, params, cls)
        for k, sums in road.items():
            if k not in roads:
                roads[k] = np.zeros_like(sums)
            roads[k] += sums
        row = dict(date=date, seed=seed, sums=masses, stats=stats, qc=qc)
        (path/f"{date}_{seed}_effects.json").write_bytes(encoded(row))
        records.append(row)
    return dict(params=params, records=records, proofs=proofs, roads=roads, refs=refs)


def phase(src, root, split, frozen, workers, log):
    folder = root/split
    folder.mkdir()
    log("open", split)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {f: pool.submit(scan, src, folder, f, split, frozen, log) for f in FREQ}
        results = {f: j.result() for f, j in jobs.items()}
    proofs = [p for f in FREQ for p in results[f]["proofs"]]
    labels = {d: set() for d in DAYS[split]}
    for f in FREQ:
        for r, p in zip(results[f]["records"], results[f]["proofs"], strict=True):
            labels[r["date"]].add(p["diffs"]["Y"]["observation"])
    need(all(len(x) == 1 for x in labels.values()), "truth differs across draws or frequencies")
    digest = group_digest((p["file"], p["sha256"]) for p in proofs)
    need(digest == GROUPS[split] and len({p["file"] for p in proofs}) == len(proofs), (split, digest))
    hashes = [(s["file"], s["sha256"]) for p in proofs for s in p["shards"]]
    need(len(hashes) == len(set(hashes)) == len(proofs)*10, "shard coverage")
    table(folder/"alignment.csv", (dict(file=p["file"], moved=p["moved"], key=k, **diff)
                                   for p in proofs for k, diff in p["diffs"].items()))
    report = summarize(folder, split, results, src.network[FREQ[0]])
    checks = dict(blocks=len(proofs), points=report["all"]["points"], observed_sha256=digest,
                  expert_sha256=group_digest(hashes), shards=len(hashes),
                  shard_bytes=sum(v["bytes"] for p in proofs for v in p["shards"]),
                  observation_bytes=sum(p["bytes"] for p in proofs),
                  order_changes=sum(p["moved"] > 0 for p in proofs),
                  truth={d: next(iter(x)) for d, x in labels.items()},
                  summary_sha256=archive.sha(folder/"summary.json"))
    archive.atomic(folder/"checked.json", encoded(checks))
    log(split, "QC passed", len(proofs), digest)
    return {f: results[f]["params"] for f in FREQ}, checks


def perform(item, run, rel, workers, log):
    start = time.monotonic()
    log("begin", item["branch"], item["code"], rel, workers, "threads")
    src = Inputs()
    archive.atomic(run/"identity.json", encoded(src.identity))
    item["runs"] = describe(src.runs)
    register(item, "复用核验完成，验证计算中")
    params, validation = phase(src, run, "validation", None, workers, log)
    plan = dict(code=item["code"], time=index.timestamp(), validation=validation,
                sources=archive.sha(run/"identity.json"), supplied_parameters_sha256=PARAMETERS_SHA256,
                columns=["c", "K", "lambda", "old"], coef=PARAMETERS, alpha=params, blends=BLENDS,
                direct="T+old*(S2-T)", correction="H=A+K*(X-(1-c)*A), B=(1-lambda)*T+lambda*H",
                joint="B+alpha*((1-lambda)*(S-T))", contrasts=CONTRASTS,
                diagnostic="same q on T and B, strict signs, C0-C3 and C3 & X>=5, no test selection")
    frozen_bytes = encoded(plan)
    archive.atomic(run/"freeze.json", frozen_bytes)
    need(archive.sha(run/"freeze.json") == sha(frozen_bytes), "freeze readback")
    log("frozen all frequencies", sha(frozen_bytes))
    register(item, "验证 80 块已冻结，测试复核中")
    frozen = archive.read(run/"freeze.json")
    _, test = phase(src, run, "test", frozen, workers, log)
    need(archive.sha(run/"freeze.json") == sha(frozen_bytes), "freeze changed")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    qc = dict(passed=True, freeze=sha(frozen_bytes), validation=validation, test=test, created=item["started"],
              finished=index.timestamp(), wall_seconds=time.monotonic()-start,
              peak_rss_kib=usage.ru_maxrss, cpu_seconds=usage.ru_utime+usage.ru_stime,
              host=socket.gethostname(), workers=workers, affinity=len(os.sched_getaffinity(0)),
              python=platform.python_version(), numpy=np.__version__, command=sys.argv, code=item["code"],
              training=0, inference=0, completed=180, queued=0)
    archive.atomic(run/"qc.json", encoded(qc))
    log("scientific checks complete", qc["wall_seconds"], "s", usage.ru_maxrss, "KiB")
    return src.identity


def execute(workers):
    root = archive.cpu_root()
    need(1 <= workers <= min(4, len(os.sched_getaffinity(0))), workers)
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(k) == "1" for k in
         ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "hide CUDA and limit threads to one")
    generation = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+index.head()[:10]
    rel = BASE/generation
    item = index.event("audit", str(rel), BATCH)
    item.update(started=index.timestamp(), identity=f"{MODULE}/{generation}，专家 {BRANCH}@{REVIEW}，观测 {HISTORY}@{OLD}（{OBS}）",
                conditions="variable_{30min,1h,2h,day}_p5_p15/physical_independent_fcd_v1/MSTT/"
                           "in_all_sp_c__out_all/p5_p15，5%–15%，训练抽样、计划、模型各 42，评估抽样 42–46",
                runs="核对训练身份中")
    run = archive.safe(root, rel)
    dr.assert_training_results_output(run)
    run.mkdir(parents=True, exist_ok=False)
    print(run, flush=True)
    try:
        register(item, f"原位核验中，{rel}")
        with (run/"progress.log").open("x", encoding="utf-8") as stream:
            lock = threading.Lock()

            def log(*args):
                with lock:
                    line = " ".join(map(str, (index.timestamp(), *args)))
                    print(line, file=stream, flush=True)
                    print(line, flush=True)

            try:
                identity = perform(item, run, rel, workers, log)
            except Exception:
                log(traceback.format_exc())
                raise
        receipt = archive.archive(run, rel, identity)
        need(archive.verify(receipt) == run, rel)
        item["archive"] = receipt
        register(item, "180/180，科学检查及 CPU2 原位逐件验收通过，待报告")
        print(receipt, flush=True)
    except Exception as exc:
        item["failure"] = f"{type(exc).__name__}，保留进度 {rel}"
        register(item, "核验未完成，详见进度日志")
        raise


def link(generation):
    rel = BASE/dr.result_component(generation)
    item = index.event("audit", str(rel), BATCH)
    run = archive.verify(item["archive"])
    need(run == archive.cpu_root()/rel and archive.read(run/"qc.json")["passed"], rel)
    path = dr.code_root()/NARRATIVE
    need(generation in index.report_bytes(path.read_bytes()), path)
    item["reports"] = {str(NARRATIVE): archive.sha(path)}
    register(item, "验证 80/80、测试 100/100，配对与数值检查通过，原件逐件原位验收，0 排队")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--link-report")
    args = parser.parse_args()
    need(index.ref() == BRANCH and socket.gethostname().split(".")[0].lower() == "cpu2", BRANCH)
    if args.link_report:
        link(args.link_report)
    else:
        execute(args.workers)
