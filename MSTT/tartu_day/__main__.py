"""Run or reconcile the single Tartu day supplement, then register a reviewed report."""
import importlib.metadata
import json
import os
import sys
import traceback

import data_root as dr
import task_runtime as rt
import experiment_archive as ar
import experiment_index as idx
import experiment_delivery as delivery
from experiment_archive import read, record, require, sha
from MSTT.city_reconstruction import devices as gpu
from MSTT.city_reconstruction.dispatch import process
from . import audit, dispatch, observations, sources
from .protocol import (BASE, BATCH, BRANCH, DAYS, DS, GEN, MODELS, MODULE, REPORT, SEEDS, TASK, destination,
                       index, local, mount, official, publish, receipt_file, schedule, scratch, sealed)

STAGES = ("observations", *MODELS, "report")
SUMMARY = "补充测试 · 10 个观测日单元，15 组整体、30 组逐日，34,885,380 点，原成绩保留"


def log(action, **values):
    row = dict(action=action, time=idx.timestamp(), pid=os.getpid(), code=idx.head(), **values)
    print(row, flush=True)
    with (scratch() / "events.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def plan(src):
    where = scratch() / "plan.json"
    cards = gpu.allowed()
    locks = {u:gpu.binding(u) for u in cards}
    original = read(sources.comparison() / "plan.json")
    require(all(original["locks"][u] == locks[u] for u in cards), "shared UUID file mismatch")
    budget = {m:dict(peak=src[m]["peak"]["reserved_mib"], context=1024, buffer=1024, growth=2048, margin=3072)
              for m in MODELS}
    mask = {k:os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")}
    spec = dict(batch=BATCH, generation=GEN, branch=BRANCH, source_commit=BASE, cap=4, permanent=True,
                cards=cards, locks=locks, budget=budget, roots=dr.runtime_roots(), masks=mask,
                dataset=DS, days=DAYS, seeds=list(SEEDS), schedule=observations.probabilities(),
                sources=src, outputs={s:str(destination(s)) for s in STAGES}, train=False, validation=False,
                tasks=[dict(model=m, run=src[m]["run"], sampling_seeds=list(SEEDS), windows=554) for m in MODELS],
                stages=["source receipts", "seal schedule and prefixes", "FCD and old cell replay",
                        "ten units", "old test point replay", "three frozen workers", "individual QC and archive",
                        "paired comparison and archive", "report and index", "local commit review"],
                resume=f"TRAFFICFLOW_BATCH_ID={BATCH} python -B -u -m {dispatch.ENTRY}")
    if where.exists():
        doc = read(where)
        require(all(doc[k] == v for k, v in spec.items()), "locked plan conflict")
        return doc
    require(not dispatch.state_path().exists() and not any(official(s).exists() or
            (dr.output_root() / ar.receipt_path(destination(s))).exists() for s in STAGES), "batch collision")
    doc = dict(**spec, time=idx.timestamp(), code=idx.head(), site=mount(), python=sys.executable,
               packages={k:importlib.metadata.version(k) for k in ("numpy", "scipy", "torch")})
    record(where, doc)
    return doc


def finish(src):
    receipts = {s:publish(s, src) for s in STAGES}
    root = official("report")
    require(read(root / "receipts.json") == {s:receipts[s] for s in STAGES[:-1]}
            and read(root / "sources.json") == src and read(root / "qc.json")["schedule"] == sha(schedule())
            and not read(dispatch.state_path())["active"], root)
    report = dr.code_root() / REPORT
    require(report.is_file(), report)
    body = report.read_bytes()
    for stage in STAGES:
        item = idx.event("audit", [MODULE, stage, GEN], BATCH)
        registered = (item["reports"].get(REPORT) == sha(report) if stage == "report" else item.get("report_link"))
        if not registered or item.get("failure"):
            item = index(stage, src, SUMMARY if stage == "report" else item["scope"], receipts[stage], report=body)
        require(delivery.accepted(item), stage)
    record(scratch() / "accepted.json", dict(batch=BATCH, time=idx.timestamp(), receipts=receipts,
           report=REPORT, sha256=sha(report), qc=read(root / "qc.json"), code=idx.head()))
    log("accepted", report=REPORT, sha256=sha(report))


def run(fd, deliver):
    src = None
    stage = "sources"
    try:
        idx.git("merge-base", "--is-ancestor", BASE, idx.head())
        require(not any(name.endswith((".py", ".cpp", ".json")) for name in
                        idx.git("diff", "--name-only", "HEAD").decode().splitlines()), "uncommitted code")
        log("controller", process=process(os.getpid()), deliver=deliver, mount=mount())
        src = sources.sources()
        saved = scratch() / "sources.json"
        if saved.exists():
            require(read(saved) == src, "source mismatch")
        else:
            record(saved, src)
        if deliver or (scratch() / "accepted.json").exists():
            return finish(src)
        if receipt_file("report").exists():
            publish("report", src)
            index("report", src, SUMMARY + "，待复审报告", read(receipt_file("report")))
            return
        doc = plan(src)
        stage = "observations"
        if not receipt_file(stage).exists():
            index(stage, src, "三份正式运行已核验，待封存观测")
        log(stage)
        obs = sealed(stage, src, lambda out: observations.build(out, fd))
        require(sha(schedule()) == sha(scratch() / "schedule.json")
                == read(official(stage) / "qc.json")["schedule_sha256"], "seal")
        index(stage, src, "10 个严格子集及全量、原观测逐格复核通过 · " + sha(schedule()), obs)
        stage = "old"
        log(stage)
        old = audit.verify_old(src)
        index("report", src, "原测试 15 组逐点复核通过，待补充推理")
        stage = "dispatch"
        log(stage)
        ledger = dispatch.dispatch(doc, lambda model: audit.model_archive(model, src, old))
        stage = "report"
        log(stage)
        receipt = sealed(stage, src, lambda out: audit.compare(out, src, ledger))
        index(stage, src, SUMMARY + "，待复审报告", receipt)
        log("comparison_verified", qc=read(official(stage) / "qc.json"))
    except BaseException:
        detail = traceback.format_exc()
        log("failure", stage=stage, detail=detail)
        index("report", src, "恢复沿用同批次", failure=f"{stage} · {detail.splitlines()[-1][:180]}")
        raise


if __name__ == "__main__":
    os.umask(0o027)
    mount()
    if sys.argv[1:2] == ["worker"]:
        sys.exit(dispatch.worker(*sys.argv[2:]))
    require(sys.argv[1:] in ([], ["deliver"]), sys.argv)
    controller = gpu.acquire(local() / "controller.lock")
    require(controller is not None, "live controller")
    with controller:
        require(rt.begin_task(TASK) == scratch() and scratch().stat().st_dev == dr.output_root().stat().st_dev, TASK)
        run(controller.fileno(), len(sys.argv) == 2)
