"""CPU2 Tartu static audit. No simulator, converter, router, or previous controller."""
import argparse
import fcntl
import os
import shutil
import socket
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from data_root import assert_not_code_root_output, code_root, data_root, output_root, result_component
from experiment_archive import identifier, read, safe, sha, snapshot
from .common import context, log, now, part, write_json
from .scan import require
from .simulation import process, publish_dir
from .simplify_graph import certify
from .simplify_limits import limits
from .simplify_select import selection
from .simplify_sites import inventory
from .simplify_source import DAYS, VERSION, bind, load, roots, scan_day
from .simplify_summary import aggregate
from .simplify_trips import recheck

PLAN = ["bind source + network_match + sumo_fcd and F2 release receipts; rehash used inputs",
        "network: raw/C12, via permissions, signals, geometry, candidate conflicts",
        "scan x10: ZIP to original and refined, mappings, edits, anchors",
        "select: coverage, A/B/C, chain, junction, ring, joint and controls",
        "graph per distinct map: independent lane and reachability proof",
        "verify x10: dual round trip and timed F2 coverage",
        "summary, conflict bounds and compiled chain ports, source rehash, atomic delivery, receipt readback"]


def verify(folder):
    manifest = read(folder/"manifest.json")
    receipt = read(folder/"receipt.json")
    files = snapshot(folder)
    digest = files.pop("manifest.json")["sha256"]
    files.pop("receipt.json")
    require(receipt["status"] == "verified" and receipt["sha256"] == digest and
            receipt["files"] == len(files) and receipt["bytes"] == sum(f["bytes"] for f in files.values()) and
            files == manifest["files"] and manifest["batch"] == os.environ["TRAFFICFLOW_BATCH_ID"]
            and receipt["path"] == manifest["path"] == str(folder.relative_to(data_root())), str(folder))
    return manifest


def seal(stage, target, **data):
    files = snapshot(stage)
    rel = str(target.relative_to(data_root()))
    write_json(stage/"manifest.json", dict(**context(), path=rel, files=files, **data))
    check = snapshot(stage)
    digest = check.pop("manifest.json")["sha256"]
    require(check == files, "Archive readback")
    write_json(stage/"receipt.json", dict(status="verified", verified=now(), path=rel, sha256=digest,
               files=len(files), bytes=sum(v["bytes"] for v in files.values()), qc="pass"))
    publish_dir(stage, target)
    verify(target)


def work(root, label, signature, fn, args):
    folder = root/"parts"/(label+"_"+identifier(signature)[:16])
    if folder.exists():
        require(verify(folder)["signature"] == signature, label)
        return folder, "reused"
    temp = part(folder)
    temp.mkdir()
    write_json(temp/"start.json", dict(**context(), task=label, worker=process(os.getpid()), signature=signature))
    try:
        fn(temp, *args)
        seal(temp, folder, task=label, signature=signature)
    except BaseException:
        if temp.exists():
            write_json(temp/"failure.json", dict(task=label, utc=now(), error=traceback.format_exc()))
        raise
    return folder, "verified"


def save_inputs(out, inputs):
    write_json(out/"inputs.json", inputs)


def execute(root, generation, parent, repair):
    stage = part(generation)
    stage.mkdir()
    (root/"parts").mkdir(exist_ok=True)
    journal = stage/"progress.jsonl"
    started = context()
    require(started["branch"]=="exp/mstt-observation-model", "Branch")
    config = dict(**started, controller=process(os.getpid()), command=sys.orig_argv, plan=PLAN, dates=DAYS,
                  source=VERSION, parent=parent, repair=repair, disk_free=shutil.disk_usage(root).free,
                  cpu=sorted(os.sched_getaffinity(0)), workers=10, threads=1, generation=generation.name)
    write_json(stage/"request.json", config)
    log(journal, event="start", request=config)
    parts, receipts, status = {}, {}, {}

    def run(jobs, code, depends, parallel=1, extra=""):
        paths = [Path(__file__).parent/("simplify_"+x+".py") for x in ["source", *code]]
        paths += [Path(__file__).parent/(x+".py") for x in ("common", "simulation", "network", "scan")]
        sig = dict(code={f.name: sha(f) for f in paths}, upstream={k: receipts[k] for k in depends}, extra=extra)
        log(journal, event="dispatch", tasks=list(jobs), workers=parallel)
        with ProcessPoolExecutor(max_workers=parallel) as pool:
            futures = {pool.submit(work, root, label, dict(sig, task=label), fn, args): label
                       for label, (fn, args) in jobs.items()}
            faults = []
            for fut in as_completed(futures):
                label = futures[fut]
                try:
                    folder, result = fut.result()
                    parts[label] = folder
                    receipts[label] = read(folder/"receipt.json")["sha256"]
                    status[label] = result
                    log(journal, event=result, task=label, part_name=folder.name, sha256=receipts[label])
                except Exception:
                    log(journal, event="failed", task=label, error=traceback.format_exc())
                    faults.append(label)
            require(not faults, "Failed stages "+str(faults))

    try:
        inputs = bind()
        run({"inputs": (save_inputs, (inputs,))}, [], [], extra=identifier(inputs))
        run({"network": (inventory, (inputs["raw_net"],))}, ["sites"], ["inputs"])
        net = parts["network"]
        sites = load(net/"sites.json.gz")
        run({"scan_"+d: (scan_day, (d, sites)) for d in DAYS}, [], ["network"], 10)
        scans = {d: parts["scan_"+d] for d in DAYS}
        run({"select": (selection, (net, scans))}, ["select", "sites"], sorted(parts))
        selected = parts["select"]
        names = sorted({p["canonical"] for p in read(selected/"plans.json").values()})
        run({"graph_"+k: (certify, (net, selected, k)) for k in names}, ["graph"], ["select", "network"], 6)
        graphs = {k: parts["graph_"+k] for k in names}
        run({"verify_"+d: (recheck, (d, scans[d], net, selected, graphs)) for d in DAYS},
            ["trips"], sorted(parts), 10)
        days = {d: parts["verify_"+d] for d in DAYS}
        run({"summary": (aggregate, (net, selected, graphs, days))}, ["summary"], sorted(parts))
        run({"limits": (limits, (net, selected, graphs))}, ["limits", "graph"], sorted(parts))
        require(bind() == inputs and context()["code"] == started["code"], "Source or code drift")
        evidence = stage/"evidence"
        evidence.mkdir()
        for key, folder in sorted(parts.items()):
            doc = verify(folder)
            require(sha(folder/"manifest.json") == receipts[key], key)
            # Sealed parts never change. Use same-device links only within this
            # audit batch, never to historical or simulation artifacts.
            dest = evidence/key
            dest.mkdir()
            for file in [*doc["files"], "manifest.json", "receipt.json"]:
                os.link(folder/file, dest/file)
        write_json(stage/"quality.json", dict(**read(parts["summary"]/"summary.json")["checks"],
                   stages=status, inputs_unchanged=True, source=VERSION))
        log(journal, event="accepted", stages=status)
        seal(stage, generation, stages=receipts, source=VERSION, parent=parent, generation=generation.name)
    except BaseException:
        if stage.exists():
            write_json(stage/"failure.json", dict(time=now(), stages=status, error=traceback.format_exc()))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generation")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--parent", default="")
    parser.add_argument("--repair", default="")
    args = parser.parse_args()
    raw, project, version = roots()
    root = safe(project/"audits/network_simplification", result_component(os.environ["TRAFFICFLOW_BATCH_ID"]))
    generation = safe(root, result_component(args.generation))
    require(socket.gethostname().split(".")[0]=="cpu2" and data_root()==output_root()
            and Path.cwd()==code_root() and project.parents[2].is_mount() and
            len({p.stat().st_dev for p in (raw, project, version, project.parents[2])})==1, "CPU2 storage")
    assert_not_code_root_output(root)
    require(root == Path(os.environ["TMPDIR"]) and not os.getenv("CUDA_VISIBLE_DEVICES")
            and all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")),
            "Check temp directory and CPU thread settings")
    if not args.verify:
        root.mkdir(exist_ok=True, parents=True)
        with (root/".controller").open("a") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not generation.exists():
                execute(root, generation, args.parent, args.repair)
    m = verify(generation)
    q = read(generation/"quality.json")
    require(m["generation"]==args.generation and m["source"]==VERSION and q["qc"]=="pass"
            and set(m["stages"])==set(q["stages"]), "Generation")
    for k, digest in m["stages"].items():
        doc = generation/"evidence"/k/"manifest.json"
        require(sha(doc)==digest==read(doc.with_name("receipt.json"))["sha256"], k)
        for path, obj in read(doc)["files"].items():
            require(m["files"][f"evidence/{k}/{path}"]==obj, path)
    if args.verify:
        require(bind() == read(generation/"evidence/inputs/inputs.json"), "Source drift")
    print(read(generation/"receipt.json"), q, flush=True)


if __name__ == "__main__":
    main()
