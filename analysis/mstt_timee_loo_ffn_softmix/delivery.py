"""Verify the existing CPU2 NFS identity. Archive only the four sealed runs and their sidecars."""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from data_root import code_root, output_root
from task_runtime import read_publish_status
from MSTT.afr_runtime import SOURCE, CPU2, TARGET, check_mount
from MSTT.run_contract import assess_run, sha256_file
from MSTT.run_time_decomposition import now
from .common import read, require, write




def git(*args, data=None):
    return subprocess.run(["git", *args], cwd=code_root(), input=data, stdout=subprocess.PIPE,
                          check=True).stdout.decode().strip()


def destination(path=TARGET):
    # Reuse the project export only after the controller has pinned its source and mount.
    os.environ.setdefault("TRAFFICFLOW_CPU2_OUTPUT_ROOT", str(TARGET))
    os.environ.setdefault("TRAFFICFLOW_CPU2_MOUNT_SOURCE", SOURCE)
    require(Path(os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"]) == TARGET, "archive root mismatch")
    if output_root().resolve() == TARGET:
        return check_mount(path)
    lines = Path("/proc/self/mounts").read_text().splitlines()
    require(any(row.split()[:3] == [SOURCE, str(CPU2), "nfs4"] and "rw" in row.split()[3].split(",")
                for row in lines), "CPU2 mount source or mode")
    require(TARGET.resolve() == TARGET and path.resolve().is_relative_to(TARGET)
            and os.access(TARGET, os.W_OK | os.X_OK) and shutil.which("rsync"), "CPU2 target or rsync")
    parent = path
    while not parent.exists():
        parent = parent.parent
    require(parent.stat().st_dev == TARGET.stat().st_dev == CPU2.stat().st_dev, path)
    return dict(source=SOURCE, mount=str(CPU2), device=CPU2.stat().st_dev, root=str(TARGET), fstype="nfs4")


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink() and (path.is_dir() or path.is_file()), path)
        if path.is_file():
            files[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
    require(files, root)
    return files


def published(job):
    spec = job["spec"]
    path = Path(spec["official_run"])
    rel = path.relative_to(output_root())
    require(rel.as_posix() == spec["result_rel"] and rel.parts[:3] == ("xuancheng26", "training_results_3s", "datasets")
            and path.name == spec["run_id"] and path.resolve() == path, path)
    status = read_publish_status(path.name)
    require(status and status["phase"] == "published" and status["official"] == str(path)
            and status["result_rel"] == str(rel) and status["task_id"] == path.name, status)
    require(assess_run(path, run_id=path.name, epochs=100)["phase"] == "complete", path)
    return path, rel, status


def archive(job, state, ops):
    source, rel, status = published(job)
    from experiment_delivery import register_training
    register_training(source, batch=Path(state["audit"]).name)
    target = TARGET / rel
    require(destination(target) == state["mount"] and target.resolve() == target, target)
    original = inventory(source)
    mode = "in_place" if target == source else "verified"
    require(destination(target) == state["mount"] and inventory(target) == original, f"archive mismatch {target}")
    if mode != "in_place":
        require(assess_run(target, run_id=source.name, epochs=100)["phase"] == "complete", target)
    side = TARGET / "xuancheng26/training_results_3s/operations" / state["signature"]["experiment"] / source.name
    require(destination(side) == state["mount"] and side.resolve() == side, side)
    receipt = ops / "receipts" / f"{source.name}.json"
    if receipt.exists():
        previous = read(receipt)
        require(previous["inventory"] == original and previous["metadata"] == inventory(side)
                and previous["destination"] == str(target) and previous["status"] == "verified", receipt)
        return {k:v for k,v in previous.items() if k not in {"inventory", "metadata"}}
    side.mkdir(parents=True, exist_ok=True)
    log = Path(job["log"])
    if not (side / log.name).exists():
        shutil.copy2(log, side / log.name)
    publisher = side / "publisher.json"
    metadata = dict(status=status, job=job, signature=state["signature"], source_log=str(log))
    if not publisher.exists():
        write(publisher, metadata)
    require(read(publisher) == metadata, publisher)
    extra = inventory(side)
    require(extra[log.name]["sha256"] == sha256_file(log), side)
    summary = dict(run_id=source.name, source=str(source), destination=str(target), sidecar=str(side),
                   verified=now(), mode=mode, files=len(original), bytes=sum(f["bytes"] for f in original.values()),
                   sidecar_files=len(extra), receipt=str(receipt), status="verified")
    write(receipt, dict(summary, inventory=original, metadata=extra))
    return summary


def index_artifacts(root):
    files = inventory(root)
    for name, record in files.items():
        path = root / name
        require(path.suffix in (".csv", ".md", ".json", ".npz"), path)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                record["fields"] = z.files
                if "sample" in z:
                    idx = z["sample"]
                    require(np.array_equal(idx, np.arange(idx[0], idx[-1]+1)), name)
                    record.update(first=int(idx[0]), last=int(idx[-1]), windows=len(idx))
    write(root / "shards.json", files)


def reports_only(state, root, module):
    from experiment_delivery import accepted, handoff
    require(git("branch", "--show-current") == "exp/mstt-functional-routing", "wrong branch")
    git("merge-base", "--is-ancestor", state["revision"], "HEAD")
    drift = git("diff", "--name-only", state["revision"], "HEAD").splitlines()
    require(all(p == "analysis/EXPERIMENT_INDEX.md" or p.startswith(f"analysis/{module}/report/{root.name}/")
                and p.lower().endswith(".md") for p in drift), "execution code changed")
    destination = code_root()/"analysis"/module/"report"/root.name
    require((root/"REPORT.md").is_file(), root)
    item = handoff(root, destination, batch=root.name, generation=sha256_file(root/"shards.json")[:24],
                   runs=[j["spec"]["result_rel"] for j in state["jobs"]], commit=True)
    require(accepted(item, committed=True), "local report incomplete")
    state.update(delivery=item, report_commit=item["commit"], report=str(destination/"REPORT.md"))
