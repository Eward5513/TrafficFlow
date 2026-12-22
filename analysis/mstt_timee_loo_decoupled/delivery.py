"""Per-device admission, resumable CPU2 receipts and path-limited local commits."""
from collections import defaultdict
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from data_root import code_root, output_root, tmp_root
from MSTT.data.mapped_windows import DISK_MARGIN
from MSTT.run_contract import sha256_file
from MSTT.run_time_decomposition import now, write_json
from MSTT.run_timee_loo_ffn_softmix import GIB, require, read
from analysis.mstt_timee_loo_ffn_softmix.capacity import mapped
from analysis.mstt_timee_loo_ffn_softmix.delivery import (
    destination, published, TARGET, inventory, git, reports_only,
)


def capacity(state, configs):
    counts, cache, ready, pending = mapped(configs)
    devices = {}

    def add(label, path, size, phases):
        path = Path(path).resolve()
        parent = path
        while not parent.exists():
            parent = parent.parent
        require(os.access(parent, os.W_OK|os.X_OK), parent)
        group = devices.setdefault(str(parent.stat().st_dev),
                                   dict(free=shutil.disk_usage(parent).free, items={}, phases=defaultdict(int)))
        group["items"][label] = dict(path=str(path), additional=size)
        for phase in phases:
            group["phases"][phase] += size

    all_phases = ["training","audit","delivery"]
    add("mapped", cache, pending, all_phases)
    add("cache_margin", cache, DISK_MARGIN if pending else 0, ["training"])
    add("frozen_features_online", tmp_root(), 0, ["training"])
    for job in state["jobs"]:
        spec = job["spec"]
        # Two winners x two copies (capture and installation), 110 full snapshots and monitoring.
        n = counts[job["frequency"]]
        require(n == dict(train=5540, validation=1108, test=1385), n)
        predictions = 4*5*(n["validation"]+n["test"])*1406*(240 if job["role"]!="R" else 112)
        size = predictions + 110*5*1024**2 + 6*GIB
        key = job["key"]
        if job["status"] != "published":
            add(key+"_staging",tmp_root(),size,["training"])
            add(key+"_published",output_root(),size,all_phases)
        else:
            require(read(Path(spec["official_run"])/"run_metadata.json")["sample_counts"] == n,key)
        if output_root() != TARGET and job["cpu2_backup"] != "verified":
            add(key+"_archive",TARGET,size,all_phases)
    # Keep all replay blocks for restart, including all four channels for nonlinear interventions.
    evaluation = sum((x["validation"]+x["test"])*5 for x in counts.values())*1406
    training = sum(x["train"] for x in counts.values())*1406
    add("train_replay",state["scratch"],training*2304+8*GIB,["audit","delivery"])
    final = evaluation*2560+36*GIB
    add("shards_and_tables",state["audit"],final,["audit","delivery"])
    add("verified_copy", state["audit"], final, ["delivery"])
    add("reports", code_root(), 12_000_000, ["delivery"])
    for device in devices.values():
        device["peak"] = max(device["phases"].values())
        require(device["free"] >= device["peak"], f"insufficient space {device}")
    return dict(samples=counts,existing_mapped=ready,pending_mapped=pending,devices=devices)


def archive(state, job, ops):
    source, rel, status = published(job)
    from experiment_delivery import register_training
    register_training(source, batch=Path(state["audit"]).name)
    target = TARGET/rel
    side = TARGET/"xuancheng26/training_results_3s/operations"/state["signature"]["experiment"]/source.name
    for path in (target,side):
        require(destination(path) == state["mount"] and path.resolve() == path, path)
    receipt = ops/"receipts"/f"{source.name}.json"
    files = inventory(source)
    if receipt.exists():
        record = read(receipt)
        require(record["identity"] == job["identity"] and record["inventory"] == files == inventory(target)
                and record["metadata"] == inventory(side) and record["status"] == "verified", receipt)
        return
    require(destination(target) == state["mount"] and inventory(target) == files, target)
    side.mkdir(parents=True,exist_ok=True)
    for filename in job["logs"]:
        log = Path(filename)
        dest = side/log.name
        if not dest.exists():
            temp = side/("."+log.name+".partial")
            shutil.copy2(log,temp)
            os.replace(temp,dest)
        require(sha256_file(dest) == sha256_file(log), dest)
    publisher = side/"publisher.json"
    metadata = dict(identity=job["identity"], status=status, signature=state["signature"], logs=job["logs"])
    if not publisher.exists():
        write_json(publisher, metadata)
    require(read(publisher) == metadata, publisher)
    write_json(receipt, dict(status="verified", verified=now(), source=str(source), destination=str(target),
               in_place=source==target, identity=job["identity"], inventory=files, metadata=inventory(side),
               bytes=sum(v["bytes"] for v in files.values())))


def index(root):
    """Stream one independent compressed part at a time. Re-open every field including the short tail."""
    files = {}
    schemas, tails = {}, {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), path)
        if path.is_dir() or path == root/"shards.json":
            continue
        name = path.relative_to(root).as_posix()
        require(path.suffix in {".npz",".json",".csv",".md"} and 0 < path.stat().st_size, path)
        entry = files[name] = dict(bytes=path.stat().st_size,sha256=sha256_file(path))
        if path.suffix == ".npz":
            with np.load(path,allow_pickle=False) as z:
                schema = {}
                for k in z.files:
                    x = z[k]
                    schema[k] = [str(x.dtype),list(x.shape)]
                signature = str(schema)
                if signature not in schemas:
                    schemas[signature] = (len(schemas),schema)
                entry["schema"] = schemas[signature][0]
                if "sample" in z.files:
                    s = z["sample"]
                    require(np.array_equal(s,np.arange(int(s[0]),int(s[-1])+1)), name)
                    directory = path.parent.relative_to(root)
                    split = directory.parts[2]
                    from MSTT.loo_protocol import DAYS
                    start = 277*DAYS[split].index(directory.name)
                    offset = tails.get(directory,0)
                    require(path.name==f"points_{offset:03d}.npz" and s[0]==start+offset and
                            np.array_equal(z["slot"],s-start+11) and all(a[1][0]==len(s) for a in schema.values()),name)
                    tails[directory] = offset+len(s)
                    entry.update(first=int(s[0]),last=int(s[-1]),windows=len(s),offset=offset,
                                 original=str(directory/"points.npz"),axis=0)
        elif path.suffix==".csv":
            stem,_,part = path.stem.rpartition("_")
            numbered = len(part)==3 and part.isdigit()
            entry.update(original=str(Path(name).with_name(stem+".csv")) if numbered else name,
                         part=int(part) if numbered else 0)
    require(len(tails)==4*5*(4+5) and set(tails.values())=={277},"incomplete day shards")
    return dict(files=files, schemas={str(i):s for i,s in schemas.values()})


def deliver(state, path):
    root = Path(state["audit"])
    manifest = root/"shards.json"
    expected = Path(state["scratch"])/"delivery.json"
    require(sha256_file(expected)==state["delivery_sha256"],expected)
    if not manifest.exists():
        write_json(manifest, index(root))
    if "shards_sha256" not in state:
        require(read(manifest) == index(root), manifest)
        state["shards_sha256"] = sha256_file(manifest)
        write_json(path,state)
    require(state["shards_sha256"] == sha256_file(manifest),manifest)
    artifacts = inventory(root)
    records = read(manifest)["files"]
    require(read(expected)=={k:v["sha256"] for k,v in records.items()},"unregistered or changed report file")
    require(artifacts.keys() == records.keys() | {"shards.json"} and all(
        artifacts[k] == {field:v[field] for field in ("bytes","sha256")} for k,v in records.items()),manifest)
    reports_only(state, root, "mstt_timee_loo_decoupled")
    write_json(path, state)
