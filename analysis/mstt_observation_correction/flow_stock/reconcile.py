"""Accept existing stage results across the Path import repair, retaining original receipts."""
import fcntl
import hashlib
import os
from pathlib import Path
import time

import experiment_archive as ar
import experiment_index as idx
import task_runtime as runtime
from MSTT.flow_stock_protocol import (BATCH, BRANCH, OPS, OUT, PLAN, ROOT, STATUS, graph, guard,
                                      product, read, receipt, require, versions, write)
from MSTT.run_flow_stock import stage_version


def reconcile():
    guard()
    require(idx.ref()==BRANCH and os.environ.get("TRAFFICFLOW_BATCH_ID")==BATCH
            and os.environ.get("CUDA_VISIBLE_DEVICES")=="", BRANCH)
    status = read(STATUS)
    exit_row = read(OPS/"exit.json")
    require(status["finished"] and status["stopped"] and not status["active"] and
            not list((OPS/"active").glob("*/*.json")) and exit_row["exit_code"]==3
            and status["pid"]==exit_row["pid"], "wait for the stopped controller to drain")
    sources = [r for r in map(read, (OPS/"controllers").glob("*.json"))
               if r.get("pid")==status["pid"] and "versions" in r]
    require(len(sources)==1, "controller provenance")
    old, current = sources[0]["versions"], versions()
    name = "MSTT/flow_stock_protocol.py"
    code = (ROOT/name).read_bytes()
    change = b"from pathlib import Path\n"
    expected = code.replace(change,b"",1)
    require(code.count(change)==1 and hashlib.sha256(expected).hexdigest()==old["common"][name]
            and {k for k in old["common"] if old["common"][k]!=current["common"][k]}=={name}
            and old["common"].keys()==current["common"].keys()
            and old["training"]==current["training"] and old["files"]==current["files"]
            and all(current["audit"][k]==v for k,v in old["audit"].items()), "unexpected source changes")
    plan, digest = read(PLAN), ar.sha(PLAN)
    keep = OPS/"repairs"/"path_import"
    changes = {}
    for (stage,key),parents in graph().items():
        target = receipt(stage,key)
        if stage not in {"reuse","train","archive"}:
            require(not target.exists(),target)
            continue
        if not target.exists() and stage=="archive":
            # Verify the immediate publication. The regular archive worker will issue its receipt.
            record = read(OPS/"repairs"/"published_during_drain"/(key+".json"))
            require(record["published"] and record["parent"]==read(receipt("train",key))["sha256"]
                    and ar.verify(record["archive"])==OUT/plan["jobs"][key]["relative_path"],key)
            continue
        saved = keep/stage/target.name
        row = read(saved if saved.exists() else target)
        attempt = Path(row["folder"])
        result = product(stage,key)
        require(attempt==OPS/"attempts"/stage/key/row["attempt"] and row["head"]==sources[0]["head"]
                and row["version"]==stage_version(stage,old) and row["batch_sha"]==digest
                and row["parents"]=={"/".join(p):read(receipt(*p))["sha256"] for p in parents}
                and row["sha256"]==status["done"][stage+"/"+key]==ar.sha(attempt/"result.json")
                and read(attempt/"exit.json")["exit_code"]==row["exit_code"]==0
                and read(attempt/"request.json")["version"]==row["version"],key)
        job = plan["reuse" if stage=="reuse" else "jobs"][key]
        path = OUT/job["relative_path"]
        if stage=="train":
            require(read(attempt/"exit.json")["used_gpu"] and result["sha"]==ar.sha(path/"best_checkpoint.pt")
                    and len(read(path/"training_history.json"))==100,key)
        else:
            require(ar.verify(result["archive"])==path,key)
        # Only the dispatcher's compatibility key changes. Keep the execution identity and evidence.
        accepted = dict(row, version=stage_version(stage,current), executed_version=row["version"],
                        accepted_by=idx.head(), original_receipt=str(saved.relative_to(OPS)))
        require(read(target) in (row,accepted),target)
        changes[target] = (saved,row,accepted)
    require(len(changes)==len(status["done"]), "incomplete reconciliation")
    for target,(saved,row,accepted) in changes.items():
        if not saved.exists():
            ar.atomic(saved,target.read_bytes())
        require(read(saved)==row,saved)
        write(target,accepted)
    write(keep/"acceptance.json",dict(source=sources[0]["head"],accepted_by=idx.head(),time=time.time(),
                                      before=old["common"][name],after=current["common"][name],
                                      originals={str(s.relative_to(OPS)):ar.sha(s) for s,_,_ in changes.values()}))
    print("accepted upstream receipts",len(changes),flush=True)


if __name__=="__main__":
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        reconcile()
