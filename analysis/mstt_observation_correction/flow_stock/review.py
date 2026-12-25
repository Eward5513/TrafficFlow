"""One local Markdown delivery after reviewing the frozen four-frequency products."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.flow_stock_protocol import (AUDIT, BATCH, BRANCH, DOCS, FREQ, OPS, OUT, PLAN, ROOT, STATUS,
                                      graph, guard, product, read, receipt, require, seal, versions, write)
from MSTT.run_flow_stock import stage_version


def dispatch():
    pending,locks = {},{}
    counts = Counter()
    first = None
    peak = 0
    for line in (OPS/"dispatch.jsonl").read_text().splitlines():
        row = json.loads(line)
        require(row["batch"]==BATCH,line)
        kind = row["event"]
        counts[kind] += 1
        uid = row.get("uuid")
        if kind=="scan" and first is None:
            first = row
        if not uid:
            continue
        if kind=="reserve":
            require(uid not in pending,uid)
            pending[uid] = row["attempt"]
            locks[uid] = row["lock"]
            peak = max(peak,len(pending))
        if kind=="exit":
            require(pending.pop(uid)==row["attempt"],uid)
    require(not pending and first and peak and counts["reserve"]==counts["exit"],"dispatch ledger")
    for uid,entry in locks.items():
        path = runtime.gpu_lock_dir()/(uid+".lock")
        require(path==Path(entry["path"]) and (path.stat().st_dev,path.stat().st_ino)==(entry["dev"],entry["inode"]),uid)
    return dict(first=first,peak=peak,locks=locks,counts=dict(counts))


def review():
    guard()
    require(idx.ref()==BRANCH and os.environ.get("TRAFFICFLOW_BATCH_ID")==BATCH and
            os.environ.get("CUDA_VISIBLE_DEVICES")=="",BRANCH)
    status = read(STATUS)
    batch = read(PLAN)
    require(status["finished"] and not status["active"] and not status["failed"] and not status["outstanding"]
            and read(OPS/"exit.json")["exit_code"]==0 and not list((OPS/"active").glob("*/*.json")),STATUS)
    code = versions()
    sources = {}
    for n,parents in graph().items():
        r = read(receipt(*n))
        result = product(*n)
        require(r["version"]==stage_version(n[0],code) and r["batch_sha"]==ar.sha(PLAN)
                and r["parents"]=={"/".join(p):read(receipt(*p))["sha256"] for p in parents},n)
        if r["uuid"]:
            folder = Path(r["folder"])
            require(read(folder/"exit.json")["used_gpu"] and read(folder/"gpu.json")["uuid"]==r["uuid"],n)
        if "archive" in result:
            obj = result["archive"]
            require(ar.verify(obj)==OUT/obj["path"],n)
            sources["/".join(n)] = obj
    require(len(status["done"])==len(graph())==41 and len(sources)==25,len(sources))
    source = OUT/sources["summary/all"]["path"]
    body = sys.stdin.read()
    files = [f+"/FULL_REPORT.md" for f in FREQ]
    require(source.name in body and BATCH in body and all(file in body for file in files),"review links")
    path = AUDIT/f"review_{time.time_ns()}"
    path.mkdir(parents=True)
    for name in files:
        (path/name).parent.mkdir(parents=True)
        shutil.copyfile(source/name,path/name)
    (path/"REPORT.md").write_text(body,encoding="utf-8")
    write(path/"acceptance.json",dict(sources=sources,dispatch=dispatch(),head=idx.head()))
    for p in sorted(OPS.rglob("*")):
        if p.is_file() and p.suffix in (".json",".jsonl",".log",".md"):
            dst = path/"operations"/p.relative_to(OPS)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,dst)
    jobs = [*batch["reuse"].values(),*batch["jobs"].values()]
    obj = seal(path,jobs,"主、副角色同窗四频复核与运行记录",["REPORT.md",*files])
    for job in jobs:
        item = delivery.training_event(job["relative_path"],BATCH)
        require(item["archive"]["path"]==job["relative_path"],job["key"])
        f = job["frequency"]
        item.update(linked_audit=f"分频 {Path(sources['score/'+f]['path']).name} · 总报告 {path.name}",
                    reports={str(p.relative_to(ROOT)):ar.sha(p) for p in (DOCS/"REPORT.md",DOCS/f/"FULL_REPORT.md")})
        idx.update(item)
    write(OPS/"review.json",dict(archive=obj,dispatch=dispatch(),reports=files+["REPORT.md"]))
    print(obj,flush=True)


if __name__ == "__main__":
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        review()
