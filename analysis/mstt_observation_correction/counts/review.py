"""Seal the reviewed interpretation against the completed batch, without running models."""
import fcntl
import hashlib
import os
from pathlib import Path
import socket
import sys

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import guard_writes
from MSTT.count_protocol import (AUDIT, BATCH, BRANCH, DOCS, NAME, OPS, OUT, ROOT, product, read,
                                 receipt, require, write)
from MSTT.run_count_projection import BFILE, STATUS, graph


def seal(body):
    status = read(STATUS)
    batch = read(BFILE)
    require(status["batch"] == batch["batch"] == BATCH and status["finished"] and not status["stopped"]
            and not any(status[k] for k in ("failed","outstanding","active","ready"))
            and not list((OPS/"active").glob("*/*.json")), "incomplete controller")
    nodes = graph(batch)
    require(set(status["done"]) == {"/".join(n) for n in nodes}, "missing stage")
    manifest = dict(batch=ar.sha(BFILE), status=ar.sha(STATUS), receipts={}, objects={}, totals={})
    for (stage,key), parents in nodes.items():
        name = stage+"/"+key
        r = read(receipt(stage,key))
        folder = Path(r["folder"])
        finish = read(folder/"exit.json")
        require(r["batch_sha"] == manifest["batch"] and r["sha256"] == status["done"][name]
                and r["parents"] == {"/".join(p):status["done"]["/".join(p)] for p in parents}
                and finish["exit_code"] == r["exit_code"] and
                (finish["exit_code"] == 0 or (finish["adopted"] and finish["exit_code"] is None))
                and not (folder/"failure.json").exists(), name)
        result = product(stage,key)
        manifest["receipts"][name] = dict(receipt=r, exit=finish)
        if stage == "train":
            require(ar.sha(OUT/batch["jobs"][key]["relative_path"]/"best_checkpoint.pt")
                    == product("archive",key)["sha"], key)
        objects = [result["archive"]] if "archive" in result else result.get("archives",[])
        for obj in objects:
            path = ar.verify(obj)
            require(obj["path"] not in manifest["objects"], path)
            payload = read(OUT/obj["receipt"])["files"]
            require(len(payload)==obj["files"] and sum(a["bytes"] for a in payload.values())==obj["bytes"], path)
            group = stage if stage in ("archive","reuse") else "audit"
            total = manifest["totals"].setdefault(group,dict(objects=0,files=0,bytes=0))
            total["objects"] += 1
            for k in ("files","bytes"):
                total[k] += obj[k]
            manifest["objects"][obj["path"]] = dict(stage=name, **obj)
        print("verified", name, len(objects), flush=True)
    require({k:v["objects"] for k,v in manifest["totals"].items()} ==
            dict(archive=12,reuse=8,audit=57), "incomplete original evidence")
    item = product("deliver","all")
    reports = item["reports"]
    require(len(reports)==5 and all(ar.sha(ar.safe(ROOT,p))==value for p,value in reports.items()), reports)
    main = next(n for n in reports if Path(n).name=="REPORT.md")
    require("../"+Path(main).parent.name+"/REPORT.md" in body, "link the approved report generation")
    manifest.update(approved=reports, code=idx.head(), review_sha256=hashlib.sha256(body.encode()).hexdigest())
    generation = "review_all_"+ar.identifier(manifest)[:24]
    path = AUDIT/generation
    path.mkdir(parents=True,exist_ok=True)
    for file, data in (("CONCLUSION.md",body.encode()),("controller.log",(OPS/"controller.log").read_bytes()),
                       ("status.json",STATUS.read_bytes())):
        target = path/file
        if target.exists():
            require(target.read_bytes()==data, target)
        else:
            ar.atomic(target,data)
    if (path/"review.json").exists():
        require(read(path/"review.json")==manifest, "conflicting review")
    else:
        ar.record(path/"review.json",manifest)
    reviewed = delivery.handoff(path,DOCS/generation,module=NAME,batch=BATCH,generation=generation,
                                runs=product("report","all")["sources"],reports=["CONCLUSION.md"],
                                scope="四频人工复核，预检已恢复，12 项发布、8 项复用及 57 代审计原件验收通过")
    require(delivery.accepted(reviewed), reviewed["key"])
    write(OPS/"review.json", dict(generation=generation,archive=reviewed["archive"],totals=manifest["totals"],
                                 index=reviewed["key"],reports=reviewed["reports"],head=idx.head()))
    print(generation, manifest["totals"], reviewed["archive"], flush=True)


def main():
    require(ROOT==Path.cwd() and idx.ref()==BRANCH and socket.gethostname()=="gpu4", ROOT)
    guard_writes()
    require(ar.cpu_root()==OUT, OUT)
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    body = idx.report_bytes(sys.stdin.buffer.read())
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            seal(body)
        except Exception as exc:
            delivery.audit_failure(NAME,exc,batch=BATCH,key="review-"+idx.head())
            raise


if __name__ == "__main__":
    main()
