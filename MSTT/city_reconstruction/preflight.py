"""Freeze the 24 jobs and prepare just the training and validation inputs, on CPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from MSTT import afr_runtime
from . import devices, inputs
from .protocol import (BATCH, MODULE, WIDE, N, SEEDS, audit_rel, cache, final, group, local, matrix, mount,
                       report, scratch, work)

BASE = "3a7a35a28edeb8076eb77fc223b2fd645d52b191"
REFERENCE = "1154d6000024e4ccba078467d4312e89802cfae5"


def freeze():
    ar.require(WIDE and dr.code_root() == dr.code_root().resolve() and dr.output_root() == dr.data_root(), BATCH)
    idx.git("merge-base","--is-ancestor",BASE,idx.head())
    jobs = matrix()
    doc = dict(batch=BATCH, branch=idx.ref(), base=BASE, reference=REFERENCE, roots=dr.runtime_roots(),
               interpreter=sys.executable, jobs=jobs, outputs=[str(audit_rel(j["city"],j)) for j in jobs],
               joint={c:str(audit_rel(c)) for c in N}, dependencies=[
               "package + graph + splits + training scalers + sampling schedule + paired training/validation grids",
               "Tartu day sealed observations for final test only", "fresh fit or same run atomic epoch",
               "minimum mean inflow MAE + strict validation replay", "test", "publish and archive",
               "individual CPU QC", "joint QC", "reports + index + local delivery"])
    path = scratch()/"matrix.json"
    if path.exists():
        ar.require(ar.read(path)["matrix"] == doc, "frozen matrix changed")
    else:
        ar.require(not (local()/"state.json").exists() and not (scratch()/"plan.json").exists(), BATCH)
        for job in jobs:
            ar.require(not final(job).parents[2].exists() and not work(job).exists()
                       and not rt.read_publish_status(job["run_id"])
                       and not (dr.output_root()/ar.receipt_path(job["result_rel"])).exists(), job["run_id"])
        for rel in [*doc["outputs"], *doc["joint"].values()]:
            ar.require(not (dr.output_root()/rel).exists() and not (dr.output_root()/ar.receipt_path(rel)).exists(),rel)
        ar.require(all(not (dr.code_root()/report(c)).exists() for c in N), BATCH)
        ar.record(path, dict(matrix=doc, code=idx.head(), time=idx.timestamp(), site=mount()))
    for j in jobs:
        print(j["number"], j["result_rel"], j["schedule_sha256"], j["test_schedule_sha256"], flush=True)
    return jobs


def prepare(job):
    with ar.locked(local()/("prepare_"+group(job)+".lock")):
        mount()
        target = cache(job)/"ready.json"
        if not target.exists():
            inputs.prepare(job)
        ready = ar.read(target)
        dates = job["dates"]
        ar.require(ready["package"] == job["package_sha256"] and ready["digest"] == ar.identifier(ready["days"])
                   and len(ready["days"]) == len(dates["train"]) + len(SEEDS)*len(dates["validation"]), target)
        return ar.sha(target)


def main():
    os.umask(0o027)
    mount()
    afr_runtime.guard_writes()
    lock = devices.acquire(local()/"controller.lock")
    ar.require(lock is not None and WIDE, "controller active or wrong batch")
    with lock:
        ar.require(rt.begin_task(MODULE+"_"+BATCH) == scratch(), BATCH)
        stamp = f"{idx.head()}_{os.getpid()}"
        try:
            jobs = freeze()
            resources = afr_runtime.resources()
            space = resources["available"]-resources["reserve"]
            workers = min(4, resources["cpus"]//2, space//(16*afr_runtime.GIB))
            ar.require(workers >= 1, resources)
            print(idx.timestamp(), "CPU readers", workers, resources, flush=True)
            hashes = {}
            with ThreadPoolExecutor(workers) as pool:
                futures = {pool.submit(prepare,j):group(j) for j in jobs if j["model_name"] == "MSTT"}
                for future in as_completed(futures):
                    name = futures[future]
                    hashes[name] = future.result()
                    print(idx.timestamp(), "ready", name, hashes[name], flush=True)
            ar.require(len(hashes)==8, hashes)
            result = dict(matrix=ar.sha(scratch()/"matrix.json"), inputs=hashes)
            path = scratch()/"preflight.json"
            if path.exists():
                ar.require(ar.read(path)["verified"] == result, path)
            else:
                ar.record(path, dict(verified=result, code=idx.head(), time=idx.timestamp(), resources=resources))
            print("ready for dispatch", result, flush=True)
        except BaseException as exc:
            ar.record(scratch()/("preflight_failure_"+stamp+".json"),
                      dict(time=idx.timestamp(), detail=traceback.format_exc()))
            delivery.audit_failure(MODULE, exc, batch=BATCH, key=stamp)
            raise


if __name__ == "__main__":
    main()
