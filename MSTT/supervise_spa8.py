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
    from experiment_archive import verify
    from experiment_delivery import accepted, retry
    item = read(control / "local_delivery.json")
    directory = verify(item["archive"])
    require(command("git", "branch", "--show-current") == BRANCH and
            item["batch"] == control.name and item["key"] == read(control / "status.json")["delivery"], "checkout changed")
    require(read(control / "status.json")["status"] in {"COMPLETE", "REBUILT"} and
            read(directory / "PLAN.json") == plan and accepted(item), "unaccepted delivery")
    command("git", "merge-base", "--is-ancestor", plan["env"]["sha"], item["code"])
    delta = command("git", "diff", "--name-only", plan["env"]["sha"], item["code"]).splitlines()
    require(set(delta) <= set(item["reports"]) | {"analysis/EXPERIMENT_INDEX.md"}, "execution changed")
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
                    part["index"] == i and path.stat().st_size == part["size"], name)
            require(sha(path) == part["sha256"], name)
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 << 20), b""):
                    combined.update(block)
                    size += len(block)
            expected.add(name)
        require(size == record["size"] and combined.hexdigest() == record["sha256"], record["path"])
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    require(expected == actual and not any(p.is_symlink() for p in directory.rglob("*")), "unexpected delivery files")
    item = retry(item["key"], commit=True)
    require(accepted(item, committed=True), "local delivery pending")
    write(control / "local_delivery.json", item)
    return dict(commit=item["commit"], files=len(item["reports"]))


def supervise(args, control):
    status = control / "supervisor.json"
    action = args.action
    if args.commit_delivery and action == "resume" and (control/"local_delivery.json").is_file():
        result = commit_delivery(control, read(control/"plan.json"))
        write(status, dict(status="COMPLETE", **result))
        return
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
    parser.add_argument("--commit-delivery", action="store_true", help="Commit verified local reports and experiment index only")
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
