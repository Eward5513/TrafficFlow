"""Resource accounting and stage-local identities. No numerical imports in the controller."""
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from data_root import code_root
from .. import run as legacy
from ..protocol import SIZE, digest, read, require, sha, write
from .inventory import dimensions, extraction_code, stamp
from .store import KEYS, checked, ref, validate_manifest

GIB = 1 << 30
MODULES = dict(extract=["inventory", "extract"], fit=["classifiers", "fit", "plan"],
               evaluate=["classifiers", "evaluate"], report=["summary"])


def code(stage):
    root, folder = code_root(), Path(__file__).resolve().parent
    if stage == "audit":
        return legacy.code()
    files = [folder/(k+".py") for k in ["store", "runtime", *MODULES[stage]]]
    files += [folder.parent/name for name in ("protocol.py", "frozen_run.py", "run.py")]
    files.append(root/"data_root.py")
    if stage in ("extract", "evaluate"):
        files.extend(folder.parent/k for k in ("evidence.py", "samples.py"))
    if stage == "report":
        files.extend(folder.parent/k for k in ("README.md", "delivery.py"))
    result = {str(p.relative_to(root)): sha(p) for p in files}
    if stage == "extract":
        result.update(extraction_code())
    return result


def versions():
    result = dict(python=sys.version)
    for name in ("torch", "numpy", "scikit-learn", "scipy", "threadpoolctl", "joblib", "psutil"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def space(items, root, scratch, archive):
    estimates = [dimensions(items[key]["job"]) for key in KEYS]
    totals = {k: sum(row[k] for row in estimates) for k in estimates[0]}
    # Upper bounds on daily feature stores and dual snapshot predictions. Budget uncompressed legacy caches.
    main = sum(totals[k] for k in ("mean96", "supervision", "decisions"))
    legacy_cache = 45*SIZE*(16*124+4*(32+120))
    estimates = dict(output=main+32*GIB, temporary=legacy_cache+16*GIB, checkout=16*GIB)
    volumes = {}
    for kind, path in zip(estimates, (root, scratch, archive.parent)):
        path.mkdir(parents=True, exist_ok=True)
        require(os.access(path, os.W_OK | os.X_OK), f"unwritable {path}")
        device = str(path.stat().st_dev)
        v = volumes.setdefault(device, dict(free=shutil.disk_usage(path).free, required=0, paths=[]))
        v["paths"].append(str(path))
        v["required"] += (estimates[kind]*6+4)//5
    require(all(v["free"] >= v["required"] for v in volumes.values()), f"storage budget {volumes}")
    return dict(raw_bytes=totals, legacy_cache=legacy_cache, estimates=estimates, volumes=volumes)


def verified(result, tick=lambda: None):
    path = checked(result["product"])
    if result["stage"] == "extract":
        ds = validate_manifest(path)
        view = read(checked(result["fit_view"]))
        require(ds["signature"] == result["signature"] and view["dataset_sha"] == digest(ds)
                and view["blocks"] == [b for b in ds["blocks"] if b["split"] != "test"], "fit view")
        for b in ds["blocks"]:
            checked(b["file"])
            tick()
    elif result["stage"] == "fit":
        for task in read(path)["methods"].values():
            if task["status"] == "trained":
                checked(task["history"])
                checked(task["resume"])
                for best in task["best"].values():
                    checked(best["file"])
    else:
        for record in read(path)["files"]:
            p = path.parent/record["path"]
            require(p.stat().st_size == record["bytes"] and sha(p) == record["sha256"], p)
            tick()
        if result["stage"] == "evaluate":
            for entry in read(path.parent/"decision_manifest.json")["files"]:
                checked(entry["file"])
                tick()


def worker(request_file):
    req = read(request_file)
    stage, key = req["stage"], req["key"]
    folder, attempt = Path(req["folder"]), Path(req["attempt"])
    start, cpu = time.monotonic(), time.process_time()
    result = {k: req[k] for k in ("stage", "key", "signature", "threads", "affinity", "attempt", "memory_bytes")}
    result.update(pid=os.getpid(), started=time.time(), status="blocked")
    try:
        require(code(stage) == req["code"] and versions() == req["versions"], "source/environment changed")
        os.sched_setaffinity(0, req["affinity"])
        folder.mkdir(parents=True, exist_ok=True)
        if stage != "report":
            import torch
            from threadpoolctl import threadpool_limits
            torch.set_num_interop_threads(1)
            torch.set_num_threads(req["threads"])
            threadpool_limits(limits=req["threads"])
            require(torch.get_num_threads() <= req["threads"] and torch.get_num_interop_threads() == 1, "Torch pool")
        partial = False
        if stage == "extract":
            from .extract import extract
            require(stamp(req["item"]) == req["stamp"], "stale source files")
            extract(req, folder)
            require(stamp(req["item"]) == req["stamp"], "source changed during extraction")
            result["fit_view"] = ref(folder/"fit_view.json")
            product = folder/"dataset_manifest.json"
        elif stage == "fit":
            from .fit import fit
            lock = fit(req, folder)
            checked(req["fit_view"])
            partial = any(slot["status"] == "blocked" for slot in lock["methods"].values())
            product = attempt/"selection_lock.json"
        elif stage == "evaluate":
            from .evaluate import evaluate
            evaluate(req, folder)
            checked(req["manifest"])
            product = folder/"artifact_manifest.json"
            write(product, dict(files=[dict(ref(p), path=p.name) for p in sorted(folder.iterdir()) if p.is_file()]))
        else:
            from .summary import report
            report(req, folder, lambda: legacy.usage(start, cpu))
            product = folder/"artifact_manifest.json"
        result.update(product=ref(product))
        verified(result)
        require(code(stage) == req["code"] and versions() == req["versions"], "source/environment changed")
        result["status"] = "partial" if partial else "complete"
    except InterruptedError as exc:
        result.update(status="stopped", error=str(exc))
    except Exception as exc:
        traceback.print_exc()
        result["error"] = repr(exc)
    result.update(legacy.usage(start, cpu), ended=time.time())
    if result["peak_rss_kib"]*1024 > req["memory_bytes"]:
        result.update(status="blocked", error="worker peak RSS exceeded budget")
    write(attempt/"receipt.json", result)
    return 0 if result["status"] in ("partial", "complete") else 3 if result["status"] == "stopped" else 2
