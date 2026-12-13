"""Immutable products and independently recoverable model workers."""
import os
from pathlib import Path
import time
import traceback

from .. import run as legacy
from ..frozen.inventory import stamp
from ..frozen.runtime import versions
from ..frozen.store import checked, ref, same_identity, seal, unseal
from ..protocol import SIZE, digest, read, records, require, write
from .design import BA, FAILED, MAE, NEW, REFERENCE, fingerprint


def verify_lock(lock, req):
    same_identity(lock, {k: req[k] for k in ("key", "signature", "dataset_sha")})
    require(lock["plan_sha"] == digest(req["plan"]) and set(lock["methods"]) == set(NEW+[REFERENCE]),
            "objective coverage")
    require(lock["checkpoint_sha"] == req["checkpoint_sha"] and lock["constants"]["support"] == 20*SIZE,
            "checkpoint and normalization scope")
    for m, task in lock["methods"].items():
        if task["status"] != "trained":
            require(task["status"] in ("blocked", "degenerate_target", "no_cost_signal"), m)
            if task["status"] == "no_cost_signal":
                require(m in NEW[1:] and lock["constants"]["gbar"] == 0, m)
            if task["status"] == "degenerate_target":
                counts = lock["constants"]["train_counts"][req["plan"]["targets"][m]]
                require(min(counts) == 0 and counts[task["constant"]] == SIZE*20, m)
            continue
        history = read(checked(task["history"]))
        require([v["step"] for v in history] == list(range(1, task["step"]+1))
                and 10 <= task["step"] <= 50 and all(r[s]["support"] == 20*SIZE
                for r in history for s in ("train", "validation")), "epoch coverage")
        selectable = history[0]["validation"]["balanced_accuracy"] is not None
        require(set(task["best"]) == ({MAE, BA} if selectable else {MAE}), "snapshot coverage")
        for purpose, best in task["best"].items():
            checked(best["file"])
            winner = min if purpose == MAE else max
            expected = winner(history, key=lambda x: x["validation"][purpose.removeprefix("best_")])
            require(best["step"] == expected["step"] and best["validation"] == expected["validation"],
                    "strict validation optimum")
        if task["origin"] != "v2_mlp96":
            resume = checked(task["resume"])
            expected = dict(signature=req["signature"], dataset_sha=req["dataset_sha"], objective=m,
                            scale=lock["constants"]["scale"], step=task["step"], resume=task["resume"])
            for path in (resume.with_suffix(".json"), resume.parent/"latest.json"):
                require(unseal(path, expected) == task["step_receipt"], "epoch receipt")
        require(task["stop"] == ("early_stop" if min(history[-1]["stale"].values()) >= 8
                                 else "budget_limit" if task["step"] == 50 else None), "stopping reason")
    selected = None
    if all(lock["methods"][m]["status"] == "trained" for m in NEW):
        selected = min(NEW, key=lambda m: lock["methods"][m]["best"][MAE]["validation"]["inflow_mae"])
    require(lock["deployment"] == selected, "locked deployment")


def verify_product(req, result, tick):
    stage = req["stage"]
    path = checked(result["product"])
    if stage == "repair":
        from ..evidence import verify
        from .source import historic_request, validate_order
        historic_request(req["key"], req["item"], req["info"])
        source = read(path)
        ds = source["dataset"]
        validate_order(ds, req["info"])
        require(ds["signature"] == req["signature"] and source["dataset_sha"] == digest(ds) and
                stamp(req["item"]) == req["source_stamp"] and verify(req["item"], req["info"]) == ds["source"],
                "repair source")
        view = read(checked(result["fit_view"]))
        require(view["blocks"] == [b for b in ds["blocks"] if b["split"] != "test"]
                and view["dataset_sha"] == source["dataset_sha"] == result["dataset_sha"], "repair view")
        for b in ds["blocks"]:
            require(b["origin"] in ("v2", "v3") and b["signature"] ==
                    (FAILED if b["origin"] == "v2" else req["signature"]), "mixed signature")
            shard = checked(b["file"])
            require(shard.resolve() == shard and shard.parent.name == b["signature"], "mixed shard path")
            tick()
    elif stage == "fit":
        checked(req["fit_view"])
        verify_lock(read(path), req)
    else:
        manifest = read(path)
        same_identity(manifest, dict(signature=req["signature"], generation=result["generation"]))
        for f in manifest["files"]:
            checked(dict(f, path=str(path.parent/f["path"])))
            tick()
        if stage == "threshold":
            checked(req["metrics"])
            checked(req["decisions"])
            require(read(path.parent/"threshold_lock.json")["decisions"] == req["decisions"],
                    "threshold decision identity")
        if stage == "evaluate":
            decisions = read(path.parent/"decision_manifest.json")
            require(decisions["selection"] == req["selection"] and len(decisions["files"]) == 65,
                    "evaluation inputs")
            for b in decisions["files"]+(decisions["historical"] or [])+read(checked(req["dataset"]))["dataset"]["blocks"]:
                checked(b["file"])
                tick()


def package(folder, req):
    files = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and "decisions" not in p.relative_to(folder).parts:
            row = dict(ref(p), path=str(p.relative_to(folder)))
            if p.suffix == ".csv":
                row["rows"] = sum(1 for _ in records(p))
            files.append(row)
    path = folder/"artifact_manifest.json"
    write(path, dict(signature=req["signature"], generation=req["generation"], files=files))
    return ref(path)


def worker(request):
    req = read(request)
    attempt, folder = Path(req["attempt"]), Path(req["folder"])
    stage = req["stage"]
    start, cpu = time.monotonic(), time.process_time()
    result = {k: req[k] for k in ("key", "stage", "signature", "generation", "affinity", "threads",
                                  "memory_bytes", "attempt")}
    result.update(pid=os.getpid(), started=time.time(), status="blocked")
    try:
        os.sched_setaffinity(0, req["affinity"])
        require(req["code"] == fingerprint(stage) and versions() == req["versions"], "worker provenance")
        folder.mkdir(parents=True, exist_ok=True)
        if stage in ("fit", "evaluate", "repair", "threshold"):
            import torch
            from threadpoolctl import threadpool_limits
            torch.set_num_interop_threads(1)
            torch.set_num_threads(req["threads"])
            threadpool_limits(limits=req["threads"])
            require(torch.get_num_threads() <= req["threads"] and torch.get_num_interop_threads() == 1,
                    "CPU thread pool")
        if stage in ("source", "repair"):
            from .source import prepare
            result.update(prepare(req, folder))
        elif stage == "fit":
            from .fit import fit
            result.update(fit(req, folder))
            verify_lock(read(checked(result["product"])), req)
        else:
            if stage == "evaluate":
                from .evaluate import evaluate
                evaluate(req, folder)
            elif stage == "threshold":
                from .threshold import threshold
                threshold(req, folder)
            else:
                require(stage == "report", stage)
                from .report import report
                report(req, folder, legacy.usage(start, cpu))
            result.update(product=package(folder, req))
            if stage == "evaluate":
                for entry in read(folder/"decision_manifest.json")["files"]:
                    checked(entry["file"])
        require(req["code"] == fingerprint(stage) and versions() == req["versions"], "worker changed")
        result.update(status="partial" if result.get("partial") else "complete")
    except InterruptedError as exc:
        result.update(status="stopped", error=str(exc))
    except Exception as exc:
        traceback.print_exc()
        result.update(status="blocked", error=repr(exc))
    result.update(legacy.usage(start, cpu), ended=time.time())
    if result["peak_rss_kib"]*1024 > req["memory_bytes"]:
        result.update(status="blocked", error="RSS budget")
    seal(attempt/"receipt.json", result)
    return {"complete": 0, "partial": 0, "stopped": 3, "blocked": 2}[result["status"]]
