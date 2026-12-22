"""Run from the fixed CPU2 checkout with CUDA hidden. See the module README."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
from itertools import product
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
import psutil
import scipy

import data_root as dr
import experiment_archive as ar
import experiment_index as index
from ..compact_io import DAYS, FREQ, MEAN, N, encoded, need, seeds, sha
from ..kalman_effects import PARAMETERS
from ..kalman_sources import BATCH, BRANCH, GROUPS, OLD, REPORT, REVIEW, group_digest
from ..kalman_review import describe, register
from ..kalman_summary import EXPECTED_B
from . import fit, score, selection
from .inputs import RECEIPT, Readers, VALID, blocks, fields, matrix, measure

MODULE = "timee_loo_fusion"
BASE = ar.RESULTS/"audits"/MODULE/BATCH/"products/report/all"
NARRATIVE = REPORT/"FUSION_SEARCH_REVIEW.md"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# Workers inherit only source bindings or frozen coefficients, never other workers' data arrays.
SRC = CACHE = RUN = FITS = None


def save(name, obj):
    path = RUN/name
    data = encoded(obj)
    if path.exists():
        need(path.read_bytes() == data, ("immutable", name))
    else:
        ar.atomic(path, data)
    need(ar.sha(path) == sha(data), name)
    return sha(data)


def anchors(f, split):
    refs = SRC.references(f, split)
    old = SRC.old["alpha"][f]
    a, b = (old[k]["alpha"] for k in ("S1", "S2"))
    _, _, lam, direct = PARAMETERS[f]
    draws, proof, wins = [], [], [0, 0]
    for s in seeds(split):
        rows = []
        for day in DAYS[split]:
            d = fields(matrix(CACHE, f, day, s))
            e, base, y = d["E"], d["B"], d["Y"]
            models = dict(E=e, A=d["A"], S1=d["old0"], S2=d["old1"], B=base,
                          direct=e+direct*(d["old1"]-e), transfer=base+(1-lam)*direct*(d["old1"]-e),
                          B1=base+(1-lam)*a*(d["old0"]-e), B2=base+(1-lam)*b*(d["old1"]-e),
                          schedule=base+(1-lam)*b*(d["old4"]-e))
            row = {k: abs(v-y).sum() for k, v in models.items()}
            for j in range(2):
                wins[j] += int(row[f"B{j+1}"] < row["B"])
            rows.append(row)
        result = {k: sum(r[k] for r in rows)/(len(rows)*N) for k in rows[0]}
        proof.append({k: abs(result[k]-ref[s]) for k, ref in refs.items()})
        draws.append(dict(seed=s, blocks=rows, means=result))
    means = {k: np.mean([v["means"][k] for v in draws]) for k in result}
    need(abs(means["B"]-EXPECTED_B[split][FREQ.index(f)]) < 1e-8, f)
    qc = measure(np.array([list(row.values()) for row in proof]), MEAN)
    return dict(qc=qc, delta=proof, means=means, draws=draws, wins=wins)


def worker(stage, key):
    if stage == "extract":
        body = SRC.extract(CACHE, *key)
    elif stage == "coeff":
        f, hold = key
        body = fit.fit(CACHE, f, hold, SRC.fixed[f]["slots"])
        body["R2"] = SRC.static[f]["R2"]
    elif stage == "pool":
        body = fit.common(CACHE, *key)
    elif stage == "score":
        f, side, seed = key
        body = score.score(CACHE, RUN/f"{side}_{f}_{seed}.npz", f, side, seed, FITS)
    elif stage == "anchors":
        body = anchors(*key)
    else:
        need(stage == "candidates", stage)
        body = score.candidates(CACHE, *key)
    return body


def keyfile(stage, key):
    return stage+"/"+"_".join(map(str, key))+".json"


class Job:
    def __init__(self, item, workers, stream):
        self.item, self.workers, self.stream = item, workers, stream
        self.process = psutil.Process()
        self.peak = 0
        self.stats = []
        self.start = time.monotonic()

    def log(self, *args):
        line = " ".join(map(str, (index.timestamp(), *args)))
        print(line, file=self.stream, flush=True)
        print(line, flush=True)

    def sample(self):
        rss = 0
        for p in [self.process, *self.process.children(recursive=True)]:
            try:
                rss += p.memory_info().rss
            except psutil.Error:
                pass
        self.peak = max(self.peak, rss)

    def phase(self, tasks, limit):
        begin = time.monotonic()
        files, pending = {}, {}
        workers = min(limit, self.workers, len(tasks))
        self.log("start", len(tasks), "jobs", tasks[0], "slots", workers)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for stage, key in tasks:
                name = keyfile(stage, key)
                marker = CACHE/(name+".sha")
                path = RUN/name
                if marker.exists():
                    need(ar.sha(path) == marker.read_text(), name)
                    body = ar.read(path)
                    if stage == "extract":
                        need(all(ar.sha(CACHE/p) == h for p, h in body["cache"].items()), name)
                    if stage == "score":
                        need(ar.sha(RUN/body["key"]) == body["sha256"], name)
                    files[name] = ar.sha(path)
                else:
                    pending[pool.submit(worker, stage, key)] = (stage, key, name, marker)
            while pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                self.sample()
                for future in done:
                    stage, key, name, marker = pending.pop(future)
                    body = future.result()
                    files[name] = save(name, body)
                    ar.atomic(marker, files[name].encode())
                    self.log(len(files), "/", len(tasks), stage, *key, body.get("points", "") if isinstance(body, dict) else "",
                             "peak GiB", round(self.peak/2**30, 2))
        seconds = time.monotonic()-begin
        self.stats.append(dict(stage=tasks[0][0], jobs=len(tasks), limit=workers, seconds=seconds))
        self.log("phase done", tasks[0][0], round(seconds, 2), "seconds")
        return group_digest(files.items())

    def extract(self, split):
        todo = [("extract", (split, *k)) for k in blocks(split)]
        digest = self.phase(todo, 12)
        hashes, obs, labels = [], [], {day: set() for day in DAYS[split]}
        qc = {}
        size = 0
        for stage, key in todo:
            p = ar.read(RUN/keyfile(stage, key))
            labels[key[2]].add(p["diffs"]["Y"]["expert"])
            hashes.extend((v["file"], v["sha256"]) for v in p["shards"])
            size += p["bytes"]+sum(v["bytes"] for v in p["shards"])
            obs.append((p["file"], p["sha256"]))
            for k, row in p["qc"].items():
                v = qc.setdefault(k, dict(n=0, maximum=0., total=0., limit=row["limit"], exceed=0))
                v["n"] += row["n"]
                v["maximum"] = max(v["maximum"], row["max"])
                v["total"] += row["mean"]*row["n"]
                v["exceed"] += row["count"]
        need(group_digest(obs) == GROUPS[split] and len(set(hashes)) == len(hashes) == 10*len(todo)
             and len(set(obs)) == len(todo) and all(len(v) == 1 for v in labels.values()), split)
        body = dict(sha256=digest, qc=qc, truth={d: next(iter(v)) for d, v in labels.items()},
                    blocks=len(todo), points=len(todo)*N, bytes=size, observations=group_digest(obs),
                    shards=len(hashes), expert=group_digest(hashes))
        save(split+".json", body)
        return body

    def solve(self):
        global FITS
        jobs = [("coeff", key) for key in product(FREQ, fit.FOLDS)]
        jobs.extend(("pool", key) for key in product(fit.FOLDS, ("E", "B"), ("R0", "R1")))
        digest = self.phase(jobs, 24)
        FITS = {f: {} for f in FREQ}
        for f, hold in product(FREQ, fit.FOLDS):
            rec = ar.read(RUN/keyfile("coeff", (f, hold)))
            need(rec["n"] == (4 if hold == "full" else 3)*N*5, f)
            for t, k in product(("E", "B"), ("R0", "R1")):
                rec["methods"][t][k+"pool"] = ar.read(RUN/keyfile("pool", (hold, t, k)))
            FITS[f][hold] = rec
        return digest

    def perform(self):
        global SRC, FITS
        code = self.item["code"]
        self.log("pid", os.getpid(), code, "cache", CACHE)
        SRC = Readers()
        source = save("identity.json", SRC.identity)
        plan = save("plan.json", selection.plan(code, source))
        self.item["runs"] = describe(SRC.runs)+"。身份详见本代 identity.json"
        register(self.item, "16 个主最佳复用确认，计划已锁，读取验证")
        self.log("identity checked and plan sealed", plan)
        validate = self.extract(VALID)
        register(self.item, "验证 80 块已配对，四折重估与选择中")
        coeff = self.solve()
        validation = self.phase([("score", k) for k in product(FREQ, ("oof", "full"), seeds(VALID))]
                                +[("candidates", (f, VALID)) for f in FREQ], 24)
        val = {s: selection.scores(RUN, s) for s in ("oof", "full")}
        choices = selection.decide(FITS, val, SRC.network[FREQ[0]][1])
        val_digest = save("validation_scores.json", val)
        when = ar.read(RUN/"freeze.json")["utc"] if (RUN/"freeze.json").exists() else index.timestamp()
        frozen = save("freeze.json", dict(utc=when, plan=plan, code=code, source=source, inputs=validate,
                                          validation=validation, val_digest=val_digest, coefficients=coeff,
                                          fits=FITS, decisions=choices, eligible=SRC.identity["eligible"],
                                          kalman=PARAMETERS, rules=ar.read(RUN/"plan.json")))
        contents = ar.read(RUN/"freeze.json")
        need(sha(encoded(contents)) == frozen and index.head() == code, "freeze")
        FITS = contents["fits"]
        self.log("four frequencies frozen", frozen, {t: v["formal"][0] for t, v in choices.items()})
        register(self.item, "四频折外选型与四日拟合已冻结，进入测试")
        if not (RUN/"opening.json").exists():
            save("opening.json", dict(utc=index.timestamp(), freeze=frozen))
        opening = ar.read(RUN/"opening.json")
        need(opening["utc"] > when and opening["freeze"] == frozen, "barrier")
        self.log("first test access barrier", opening)
        test = self.extract("test")
        self.phase([("score", k) for k in product(FREQ, ("test",), seeds("test"))]
                   +[("candidates", k) for k in product(FREQ, ("test",))]
                   +[("anchors", k) for k in product(FREQ, (VALID, "test"))], 24)
        save("test_scores.json", selection.scores(RUN, "test"))
        old = ar.verify(RECEIPT)
        for split, data in [(VALID, validate), ("test", test)]:
            prior = ar.read(old/split/"checked.json")
            need(prior["expert_sha256"] == data["expert"] and prior["truth"] == data["truth"], split)
        anchors_test = [ar.read(RUN/keyfile("anchors", (f, "test"))) for f in FREQ]
        expected = dict(E=2.411891807, S1=2.4204588, S2=2.419084083, direct=2.390153586,
                        B=2.375750556, B1=2.365225411, B2=2.364822273, schedule=2.364865260)
        for key, ref in expected.items():
            avg = np.mean([v["means"][key] for v in anchors_test])
            need(abs(avg-ref) < (1e-7 if key == "S1" else 1e-8), (key, avg))
        need(np.sum([v["wins"] for v in anchors_test], axis=0).tolist() == [89, 88], "legacy wins")
        need(ar.sha(RUN/"freeze.json") == frozen and index.head() == code, "changed")
        qc = dict(passed=True, freeze=frozen, source=source, validation=validate, test=test, code=code,
                  opened=opening, finished=index.timestamp(), wall_seconds=time.monotonic()-self.start,
                  cache_bytes=sum(p.stat().st_size for p in CACHE.glob("*.npy")), disk_free=shutil.disk_usage(RUN).free,
                  peak_sampled_sum_rss=self.peak, phases=self.stats, training=0, inference=0, completed=180,
                  active=0, queued=0, closures="score/*.json", legacy=RECEIPT)
        self.log("scientific acceptance", qc["wall_seconds"], "seconds")
        save("qc.json", qc)


def execute(args):
    global RUN, CACHE
    generation = args.resume or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+index.head()[:10]
    rel = BASE/dr.result_component(generation)
    item = index.event("audit", str(rel), BATCH)
    root = ar.cpu_root()
    RUN = ar.safe(root, rel)
    dr.assert_training_results_output(RUN)
    if args.link:
        need(args.resume and ar.verify(item["archive"]) == RUN and ar.read(RUN/"qc.json")["passed"], rel)
        path = dr.code_root()/NARRATIVE
        need(generation in index.report_bytes(path.read_bytes()), path)
        item["reports"] = {str(NARRATIVE): ar.sha(path)}
        register(item, "验证 80/80，测试 100/100，冻结、复算和归档均通过，0 排队")
        return
    need(item["code"] == index.head() and not item.get("archive") and
         not index.git("diff", "HEAD", "--name-only", "--", str(Path(__file__).parent.relative_to(dr.code_root()))),
         "changed implementation or sealed generation")
    need(1 <= args.workers <= min(32, len(os.sched_getaffinity(0))) and
         os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ.get(k) == "1" for k in THREADS),
         "hide CUDA, limit threads and workers")
    if not args.resume:
        RUN.mkdir(parents=True, exist_ok=False)
        item.update(started=index.timestamp(),
                    identity=f"{MODULE}/{generation}，专家 {BRANCH}@{REVIEW}，观测 exp/mstt-observation-model@{OLD}",
                    conditions="variable_{30min,1h,2h,day}_p5_p15/physical_independent_fcd_v1/MSTT/"
                               "in_all_sp_c__out_all/p5_p15，训练抽样、计划、模型各 42，评估抽样 42–46",
                    runs="核验来源中", commit="pending")
    need(RUN.exists() and item.get("started"), rel)
    CACHE = ar.scratch(MODULE, BATCH, generation)
    with (CACHE/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(RUN, flush=True)
        try:
            if not (RUN/"qc.json").exists():
                register(item, f"读取身份与历史回执，{rel}")
                with (RUN/"progress.log").open("a", encoding="utf-8") as log:
                    try:
                        so = CACHE/"kernel.so"
                        cmd = ["g++", "-std=c++17", "-shared", "-fPIC", "-O3", "-ffp-contract=off",
                               str(Path(__file__).with_name("kernel.cpp")), "-o", str(so)]
                        subprocess.run(cmd, check=True)
                        fit.library(so)
                        env = dict(host=socket.gethostname(), pid=os.getpid(), python=platform.python_version(),
                                   numpy=np.__version__, scipy=scipy.__version__, command=sys.orig_argv,
                                   cache=str(CACHE), cwd=os.getcwd(), executable=sys.executable,
                                   affinity=sorted(os.sched_getaffinity(0)), available=psutil.virtual_memory().available,
                                   session=os.getenv("FUSION_SESSION"), disk_free=shutil.disk_usage(root).free,
                                   compiler=cmd, kernel=ar.sha(so), code=index.head(), workers=args.workers,
                                   environment={k: os.environ[k] for k in (*THREADS, "CUDA_VISIBLE_DEVICES",
                                                "TRAFFICFLOW_CODE_ROOT", "TRAFFICFLOW_TMP_ROOT",
                                                "TRAFFICFLOW_OUTPUT_ROOT", "TRAFFICFLOW_DATA_ROOT")})
                        save(f"environment_{os.getpid()}.json", env)
                        Job(item, args.workers, log).perform()
                    except Exception:
                        print(traceback.format_exc(), file=log, flush=True)
                        raise
            qc = ar.read(RUN/"qc.json")
            need(qc["passed"] and index.head() == qc["code"] and ar.sha(RUN/"freeze.json") == qc["freeze"], rel)
            item.pop("failure", None)
            register(item, "180/180 科学核验完成，正在逐件原位验收")
            receipt = ar.archive(RUN, rel, ar.read(RUN/"identity.json"))
            need(ar.verify(receipt) == RUN, rel)
            item["archive"] = receipt
            register(item, "科学检查与 CPU2 逐件回读通过，待报告")
            print(receipt, flush=True)
        except Exception as exc:
            item["failure"] = f"{type(exc).__name__}，保留断点 {rel}"
            register(item, "未完成，详见 progress.log")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--resume")
    parser.add_argument("--link", action="store_true")
    need(index.ref() == BRANCH and socket.gethostname().split(".")[0].lower() == "cpu2", BRANCH)
    execute(parser.parse_args())
