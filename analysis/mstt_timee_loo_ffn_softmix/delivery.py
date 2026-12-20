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


COMMIT_BYTES = 1_800_000_000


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


def batches(sizes, relative):
    """Keep each frequency's validation and test shards together when they fit."""
    groups = {}
    for name in sorted(sizes):
        parts = Path(name).relative_to(relative).parts
        group = "summary"
        if len(parts) >= 4 and parts[1] == "main" and parts[2] in ("validation", "test"):
            group = f"{parts[0]} {parts[2]}"
        groups.setdefault(group, []).append(name)
    for group in sorted(groups, key=lambda k: (k == "summary", k)):
        batch, size = [], 0
        for name in groups[group]:
            if size + sizes[name] > COMMIT_BYTES:
                yield group, batch, size
                batch, size = [], 0
            batch.append(name)
            size += sizes[name]
        yield group, batch, size


def commit(root, revision, previous):
    branch = "exp/mstt-functional-routing"
    require(git("rev-parse", "HEAD") == revision and git("branch", "--show-current") == branch,
            "checkout changed since start")
    relative = root.relative_to(code_root()).as_posix()
    files = inventory(root)
    require(max(f["bytes"] for f in files.values()) <= 90000000, "oversized audit file")
    manifest = read(root / "shards.json")
    require(set(files) == set(manifest) | {"shards.json"} and
            all(files[p] == {k: v[k] for k in ("bytes", "sha256")} for p, v in manifest.items()),
            "audit files differ from shards.json")
    names = [f"{relative}/{p}" for p in files]
    options = ["--pathspec-from-file=-", "--pathspec-file-nul"]
    staged = set(git("ls-files", "--", relative).splitlines())
    require(staged <= set(names) and not git("diff", "--name-only", "--", relative),
            "unexpected staged files or worktree changes in audit")
    if staged != set(names):
        git("add", "-f", *options, data=("\0".join(names)+"\0").encode())
    entries = git("ls-files", "--stage", "-z", "--", relative).rstrip("\0").split("\0")
    indexed = [s.split("\t", 1)[1] for s in entries]
    require(len(indexed) == len(names) and set(indexed) == set(names), "unexpected staged batch content")
    ids = [s.split()[1] for s in entries]
    info = git("cat-file", "--batch-check=%(objecttype) %(objectsize)", data=("\n".join(ids)+"\n").encode())
    sizes = {name: int(line.split()[1]) for name, line in zip(indexed, info.splitlines())
             if line.startswith("blob ")}
    require(sizes == {f"{relative}/{p}": v["bytes"] for p, v in files.items()}, "staged blob size mismatch")
    plan = list(batches(sizes, relative))
    done = {name for _, batch, _ in plan[:len(previous)] for name in batch}
    tracked = set(git("ls-tree", "-r", "--name-only", "HEAD", "--", relative).splitlines())
    changes = set(git("diff", "--cached", "--name-only", "--", relative).splitlines())
    require(len(previous) <= len(plan) and tracked == done and changes == set(names) - done,
            "unexpected prior audit commits")
    for i, (group, batch, size) in enumerate(plan, 1):
        if i <= len(previous):
            continue
        require(0 < size <= COMMIT_BYTES and git("rev-parse", "HEAD") == revision
                and git("branch", "--show-current") == branch, "batch size or checkout changed")
        title = f"Archive GPU1 softmix audit {root.name} {group} ({i}/{len(plan)})"
        git("commit", "--only", "-q", "-m", title, *options, data=("\0".join(batch)+"\0").encode())
        sha = git("rev-parse", "HEAD")
        require(git("rev-parse", "HEAD^") == revision and
                set(git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()) == set(batch),
                f"unexpected paths in {sha}")
        yield dict(sha=sha, group=group, files=len(batch), bytes=size)
        revision = sha
