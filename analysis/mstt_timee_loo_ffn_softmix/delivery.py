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
from .common import require, write


def git(*args, data=None):
    return subprocess.run(["git", *args], cwd=code_root(), input=data, stdout=subprocess.PIPE,
                          check=True).stdout.decode().strip()


def destination(path=TARGET):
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
    target = TARGET / rel
    require(destination(target) == state["mount"] and target.resolve() == target, target)
    original = inventory(source)
    if target == source:
        mode = "in_place"
    elif target.exists():
        mode = "existing"
    else:
        mode = "rsync"
        target.mkdir(parents=True)
        subprocess.run(["rsync", "-a", "--ignore-existing", str(source)+"/", str(target)+"/"],
                       stdin=subprocess.DEVNULL, check=True)
    require(destination(target) == state["mount"] and inventory(target) == original, f"archive mismatch {target}")
    if mode != "in_place":
        require(assess_run(target, run_id=source.name, epochs=100)["phase"] == "complete", target)
    side = TARGET / "xuancheng26/training_results_3s/operations" / state["signature"]["experiment"] / source.name
    require(destination(side) == state["mount"] and side.resolve() == side, side)
    side.mkdir(parents=True)
    log = Path(job["log"])
    shutil.copy2(log, side / log.name)
    write(side / "publisher.json", dict(status=status, job=job, signature=state["signature"], source_log=str(log)))
    extra = inventory(side)
    require(extra[log.name]["sha256"] == sha256_file(log), side)
    receipt = ops / "receipts" / f"{source.name}.json"
    summary = dict(run_id=source.name, source=str(source), destination=str(target), sidecar=str(side),
                   verified=now(), mode=mode, files=len(original), bytes=sum(f["bytes"] for f in original.values()),
                   sidecar_files=len(extra), receipt=str(receipt), status="verified")
    write(receipt, dict(summary, inventory=original, metadata=extra))
    return summary


def index_artifacts(root):
    files = inventory(root)
    for name, record in files.items():
        path = root / name
        require(path.suffix in (".csv", ".md", ".json", ".npz") and record["bytes"] <= 90000000, path)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as z:
                record["fields"] = z.files
                if "sample" in z:
                    idx = z["sample"]
                    require(np.array_equal(idx, np.arange(idx[0], idx[-1]+1)), name)
                    record.update(first=int(idx[0]), last=int(idx[-1]), windows=len(idx))
    write(root / "shards.json", files)


def commit(root, revision):
    require(git("rev-parse", "HEAD") == revision and git("branch", "--show-current") == "exp/mstt-functional-routing",
            "checkout changed since start")
    relative = root.relative_to(code_root()).as_posix()
    require(not git("ls-files", "--", relative), "batch paths already in index")
    files = inventory(root)
    require(max(f["bytes"] for f in files.values()) <= 90000000, "oversized audit file")
    names = [f"{relative}/{p}" for p in files]
    paths = ("\0".join(names)+"\0").encode()
    options = ["--pathspec-from-file=-", "--pathspec-file-nul"]
    git("add", "-f", *options, data=paths)
    entries = git("ls-files", "--stage", "-z", "--", relative).rstrip("\0").split("\0")
    require({s.split("\t", 1)[1] for s in entries} == set(names), "unexpected staged batch content")
    ids = [s.split()[1] for s in entries]
    info = git("cat-file", "--batch-check=%(objecttype) %(objectsize)", data=("\n".join(ids)+"\n").encode())
    require(all(line.startswith("blob ") and int(line.split()[1]) <= 90000000 for line in info.splitlines()),
            "oversized staged blobs")
    git("commit", "--only", "-m", f"Archive GPU1 softmix audit {root.name}", *options, data=paths)
    sha = git("rev-parse", "HEAD")
    require(git("rev-parse", "HEAD^") == revision and
            set(git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()) == set(names),
            f"unexpected paths in {sha}")
    return sha
