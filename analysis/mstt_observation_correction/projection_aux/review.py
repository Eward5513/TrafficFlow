"""Seal the reviewed interpretation alongside the accepted frequency tables."""
import fcntl
import os
from pathlib import Path
import shutil
import socket
import sys

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import guard_writes
from MSTT.projection_aux_protocol import (AUDIT, BATCH, BRANCH, DOCS, FREQ, NAME, OPS, OUT, PLAN, ROOT, STATUS,
                                           graph, product, read, require, write)
from .report import acceptance


def review(body):
    batch,status = read(PLAN),read(STATUS)
    require(status["batch"] == batch["batch"] == BATCH and status["finished"] and
            not any(status[k] for k in ("active","outstanding","ready","failed","stopped"))
            and set(status["done"]) == {"/".join(n) for n in graph()}
            and not list((OPS/"active").glob("*/*.json")) and read(OPS/"exit.json")["exit_code"]==0, status["pid"])
    evidence = acceptance()
    require({k:r["sha256"] for k,r in evidence["records"].items()} == status["done"],"receipt mismatch")
    summary = product("summary","all")["archive"]
    source = ar.verify(summary)
    require(read(source/"summary.json")["pins"] == {f:product("score",f)["archive"] for f in FREQ},source)
    require(BATCH in body and source.name in body and all(f"({f}/FULL_REPORT.md)" in body for f in FREQ),source.name)
    generation = "review_"+ar.identifier([status["done"],body])[:24]
    target = AUDIT/generation
    target.mkdir(parents=True,exist_ok=True)
    reports = ["REPORT.md"]
    for f in FREQ:
        file = f+"/FULL_REPORT.md"
        reports.append(file)
        (target/f).mkdir(exist_ok=True)
        shutil.copyfile(source/file,target/file)
    (target/"REPORT.md").write_text(body,encoding="utf-8")
    write(target/"acceptance.json",evidence)
    for file in ("status.json","exit.json","dispatch.jsonl","controller.log"):
        if (OPS/file).exists():
            shutil.copyfile(OPS/file,target/file)
    for file in OPS.glob("attempts/*/*/*/*"):
        if file.suffix in (".json",".log"):
            dest = target/file.relative_to(OPS)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,dest)
    shutil.copytree(OPS/"controllers",target/"controllers",dirs_exist_ok=True)
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    item = delivery.deliver(target,DOCS/generation,batch=BATCH,module=NAME,generation=generation,
                            runs=[j["relative_path"] for j in jobs],reports=reports,
                            scope="八项训练、四频 E0/H 复用、12 组验证系数及原件逐文件回读通过")
    require(item["index"]=="written" and ar.verify(item["archive"]) == target,target)
    for j in jobs:
        entry = delivery.training_event(j["relative_path"],BATCH)
        require(entry["archive"]["path"] in evidence["objects"],j["key"])
        entry["reports"] = item["reports"]
        entry["linked_audit"] = f"{generation} · {item['archive']['receipt']}"
        idx.update(entry)
    for path in idx.control().glob("*.json"):
        entry = read(path)
        if (entry.get("batch")==BATCH and entry["kind"]=="audit" and "archive" in entry
                and entry["archive"]["path"] in evidence["objects"]):
            entry.update(reports=item["reports"],scope="本代已核验，见终稿及分频附表")
            idx.update(entry)
    write(OPS/"review.json",dict(generation=generation,archive=item["archive"],reports=item["reports"],
                                 summary=summary,index=item["key"],peak=evidence["peak"],contention=evidence["contention"]))
    print(generation,item["archive"])


if __name__=="__main__":
    require(socket.gethostname()=="gpu4" and ROOT==Path.cwd() and idx.ref()==BRANCH,ROOT)
    guard_writes()
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    require(ar.cpu_root()==OUT,OUT)
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        review(sys.stdin.read())
