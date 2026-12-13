"""Supervise one frozen SPA8 plan and optionally commit its accepted delivery."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from MSTT.run_spatial_proxy_attention import BRANCH, REPORT, ROOT, command, read, require, sha, write
from task_runtime import scheduler_dir, validate_task_id


def commit_delivery(control, plan):
    directory = REPORT / control.name
    relative = str(directory.relative_to(ROOT))
    require(command("git", "branch", "--show-current") == BRANCH and
            command("git", "rev-parse", "HEAD") == plan["env"]["sha"], "checkout changed")
    require(read(control / "status.json")["status"] == "COMPLETE" and
            read(directory / "PLAN.json") == plan, "unaccepted delivery")
    manifest = directory / "ARTIFACT_MANIFEST.json"
    complete = read(directory / "COMPLETE")
    require(sha(manifest) == complete["manifest"], "manifest changed")
    files = read(manifest)["files"]
    require(len(files) == complete["files"], "file count mismatch")
    expected = {"COMPLETE", "ARTIFACT_MANIFEST.json"}
    for record in files:
        combined = hashlib.sha256()
        size = 0
        for i, part in enumerate(record["parts"]):
            name = part["path"]
            path = directory / name
            require(path.resolve().is_relative_to(directory) and name not in expected and
                    part["index"] == i and path.stat().st_size == part["size"] < 90_000_000, name)
            data = path.read_bytes()
            require(hashlib.sha256(data).hexdigest() == part["sha256"], name)
            combined.update(data)
            size += len(data)
            expected.add(name)
        require(size == record["size"] and combined.hexdigest() == record["sha256"], record["path"])
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    require(expected == actual and not any(p.is_symlink() for p in directory.rglob("*")), "unexpected delivery files")
    require(all((directory / name).stat().st_size < 90_000_000 for name in expected), "oversize delivery")
    require(not command("git", "status", "--porcelain", "--untracked-files=no"), "tracked changes")
    command("git", "add", "--", relative)
    paths = {f"{relative}/{name}" for name in expected}
    require(set(command("git", "diff", "--cached", "--name-only").splitlines()) == paths, "staged set mismatch")
    objects = command("git", "ls-files", "--stage", "--", relative).splitlines()
    blobs = {line.split()[1]: line.split("\t", 1)[1] for line in objects}
    listing = subprocess.check_output(["git", "cat-file", "--batch-check"], cwd=ROOT, text=True,
                                      input="".join(key+"\n" for key in blobs))
    sizes = {}
    for line in listing.splitlines():
        key, kind, size = line.split()
        require(kind == "blob" and int(size) < 90_000_000, blobs[key])
        sizes[key] = int(size)
    for line in objects:
        path = ROOT / line.split("\t", 1)[1]
        require(path.stat().st_size == sizes[line.split()[1]], f"filtered blob: {path}")
    require(command("git", "rev-parse", "HEAD") == plan["env"]["sha"] and
            not command("git", "diff", "--name-only", "--", relative), "checkout drift before commit")
    print(command("git", "commit", "--only", "-m", f"Deliver verified SPA8 audit {control.name}", "--", relative))
    head = command("git", "rev-parse", "HEAD")
    require(command("git", "rev-parse", "HEAD^") == plan["env"]["sha"] and
            set(command("git", "diff-tree", "--no-commit-id", "--name-only", "-r", head).splitlines()) == paths,
            "unexpected commit contents")
    return dict(commit=head, files=len(paths), max_blob=max(sizes.values()))


def supervise(args, control):
    status = control / "supervisor.json"
    action = args.action
    for attempt in range(1, 4):
        if (control / "STOP").exists():
            write(status, dict(status="paused", attempt=attempt))
            return
        argv = [sys.executable, "-m", "MSTT.run_spatial_proxy_attention", action, control.name]
        if action == "run" and args.nid_dir:
            argv.extend(["--nid-dir", str(args.nid_dir)])
        print(time.ctime(), argv, flush=True)
        write(status, dict(status="running", action=action, pid=os.getpid(), attempt=attempt))
        code = subprocess.call(argv, cwd=ROOT)
        if code == 0:
            result = {}
            if args.commit_delivery:
                write(status, dict(status="committing", attempt=attempt))
                result = commit_delivery(control, read(control / "plan.json"))
            write(status, dict(status="COMPLETE", attempt=attempt, **result))
            return
        print(time.ctime(), "controller exit", code, flush=True)
        if (control / "STOP").exists():
            write(status, dict(status="paused", attempt=attempt))
            return
        require((control / "plan.json").is_file() and attempt < 3, "controller failed")
        # A surviving worker still owns the inherited controller lock.
        with (control / "controller.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        action = "resume"
        time.sleep(60 * attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "resume"))
    parser.add_argument("audit_id", type=validate_task_id)
    parser.add_argument("--nid-dir", type=Path)
    parser.add_argument("--commit-delivery", action="store_true")
    args = parser.parse_args()
    control = scheduler_dir("mstt_spa8") / args.audit_id
    control.mkdir(parents=True, exist_ok=True)
    with (control / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require((control / "plan.json").exists() == (args.action == "resume"), "wrong launch mode")
        try:
            supervise(args, control)
        except BaseException:
            write(control / "supervisor.json", dict(status="failed", error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
