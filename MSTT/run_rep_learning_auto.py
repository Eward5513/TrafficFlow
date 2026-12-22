"""Detached, single-instance Share96 controller. CLI and scheduler do not initialize CUDA."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid

from data_root import code_root, tmp_root
from MSTT.run_temporal_mix_e_stage2 import lock
from analysis.mstt_temporal_mix_e_rep_audit.share96 import (
    BATCH, REPORT, ROLES, control, check, digest, matrix, read, sha, write,
)
from analysis.mstt_temporal_mix_e_rep_audit.share96.scheduler import (
    Scheduler, INTERVAL, initial, initialize,
)
from analysis.mstt_temporal_mix_e_rep_audit.share96.runtime import (
    checked, persist, identity, mount_error, runtime,
)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def status():
    ops = control()
    path = ops/"status.json"
    info = read(path) if path.exists() else dict(batch=BATCH, phase="not_registered")
    pulse = ops/"heartbeat"
    if pulse.exists():
        info["controller_heartbeat"] = pulse.stat().st_mtime
    return dict(info, control=str(ops))


def record(phase, **fields):
    ops = control()
    write(ops/"status.json", dict(batch=BATCH, phase=phase, heartbeat=time.time(), pid=os.getpid(),
          log=str(ops/"controller.log"), report=str(REPORT), **fields))


def pulse():
    while True:
        (control()/"heartbeat").touch()
        time.sleep(INTERVAL)


def assemble():
    # A standalone rebuild cannot create settings or call the dispatch loop.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from analysis.mstt_temporal_mix_e_rep_audit.share96.report import build
    ops = control()
    settings = checked(ops/"settings.json")
    check(identity() == settings["identity"], "report input identity changed")
    runtime(Path(settings["root"]), "report")
    result = build(settings, checked(ops/"matrix.json"), checked(ops/"state.json"))
    persist(ops/"accepted.json", result)
    return result


def controller(token, fd, requested, resume):
    ops = control()
    check(os.path.samestat(os.stat(ops/"queue.lock"), os.fstat(fd)), "lost queue lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    threading.Thread(target=pulse, daemon=True).start()
    queue = None
    recovered = False
    reporting = False
    meta = {}
    try:
        reg, tasks = initial(requested)
        meta = dict(branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        record("registered", **meta)
        persist(ops/"starts"/token, dict(status="started", pid=os.getpid(), batch=BATCH,
                control=str(ops), log=str(ops/"controller.log"), **meta))
        if (ops/"state.json").exists():
            # Local lease recovery, including STOP, is possible before NFS is back.
            queue = Scheduler(checked(ops/"settings.json"), tasks, requested, resume=resume)
        while True:
            try:
                if (ops/"STOP").exists():
                    if queue is None:
                        record("stopped", exit_code=2, **meta)
                        return 2
                    return queue.run()
                if not recovered:
                    if queue is not None:
                        queue.reap()
                    settings = initialize(reg)
                    if queue is None:
                        queue = Scheduler(settings, tasks, requested, resume=resume)
                    check(settings == queue.settings, "registration changed during recovery")
                    queue.recover()
                    recovered = True
                if not reporting:
                    result = queue.run()
                    if result is not None:
                        return result
                    reporting = True
                result = assemble()
                queue.status(result["phase"], exit_code=result["exit_code"], delivery=result)
                return result["exit_code"]
            except Exception as exc:
                if not mount_error(exc):
                    raise
                if queue is None:
                    record("waiting_for_mount", reason=str(exc), next_poll=time.time()+INTERVAL, **meta)
                else:
                    queue.reap()
                    queue.paused = str(exc)
                    queue.status("waiting_for_mount", str(exc))
                for _ in range(INTERVAL):
                    if (ops/"STOP").exists():
                        break
                    time.sleep(1)
    except BaseException as exc:
        traceback.print_exc()
        phase, code = ("report_input_failure", 5) if reporting else ("blocked", 4)
        from experiment_delivery import audit_failure
        audit_failure(REPORT.parents[1].name, exc, batch=BATCH, key=phase)
        if queue is not None:
            queue.paused = str(exc)
            queue.status(phase, repr(exc), exit_code=code)
        else:
            record(phase, reason=repr(exc), exit_code=code, **meta)
        return code


def start(handle, args):
    ops = control()
    if (ops/"accepted.json").exists():
        from analysis.mstt_temporal_mix_e_rep_audit.share96.verify_delivery import verify_delivery
        try:
            result = checked(ops/"accepted.json")
            if result["phase"] == "complete":
                from experiment_delivery import accepted
                from experiment_archive import verify
                check(accepted(result["delivery"]), "archive, report or index changed")
                original = verify(result["delivery"]["archive"])
                check(sha(original/"delivery.json") == result["delivery_sha256"], "accepted delivery changed")
                verify_delivery(original)
                coverage = read(original/"coverage.json")
                manifest = read(original/"manifest.json")
                check(coverage["complete"] and manifest["coverage"] == digest(coverage) and
                      manifest["settings"]["matrix"] == digest(matrix()) and manifest["state"] == result["state"],
                      "accepted coverage, matrix or state differs")
                emit(result)
                return 0
        except Exception as exc:
            record("report_input_failure", reason=repr(exc), exit_code=5)
            emit(status())
            return 5
    if args.command == "resume":
        check((ops/"registration.json").exists(), "no previous batch")
    token = uuid.uuid4().hex
    flag = ops/"STOP"
    if flag.exists():
        flag.rename(ops/("stopped-"+token))
    argv = [sys.executable, "-B", "-u", "-m", "MSTT.run_rep_learning_auto",
            "_controller", token, str(handle.fileno())]
    if args.command == "resume":
        argv.append("--resume")
    if args.gpus is not None:
        argv.append("--gpus="+args.gpus)
    with (ops/"controller.log").open("a") as log:
        child = subprocess.Popen(argv, start_new_session=True, pass_fds=(handle.fileno(),),
                                 cwd=code_root(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    ack = ops/"starts"/token
    while not ack.exists():
        if child.poll() is not None:
            emit(status())
            return child.returncode or 4
        time.sleep(.2)
    emit(checked(ack))
    return 0


def stop():
    ops = control()
    flag = ops/"STOP"
    flag.touch()
    while True:
        try:
            with lock(ops/"queue.lock"):
                if not flag.exists():
                    raise ValueError("stop superseded by another launch")
                # Reconcile process groups locally, leaving remote receipts for the next recovery.
                if (ops/"state.json").exists():
                    if any(j["status"] == "running" for j in checked(ops/"state.json")["jobs"].values()):
                        queue = Scheduler(checked(ops/"settings.json"), checked(ops/"matrix.json"), None)
                        queue.run()
                if status()["phase"] not in ("complete", "partial", "blocked", "stopped"):
                    record("stopped", exit_code=2)
                emit(status())
                return 0
        except BlockingIOError:
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("all", "_controller"):
        p = commands.add_parser(name)
        p.add_argument("--gpus")
        if name.startswith("_"):
            p.add_argument("token")
            p.add_argument("fd", type=int)
            p.add_argument("--resume", action="store_true")
    for name in ("status", "stop", "resume", "report"):
        commands.add_parser(name)
    parser.set_defaults(gpus=None)
    p = commands.add_parser("query")
    p.add_argument("--source", required=True)
    p.add_argument("--role", choices=ROLES, default=ROLES[0])
    p.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    p.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    p.add_argument("--window", type=int)
    road = p.add_mutually_exclusive_group()
    road.add_argument("--road-id")
    road.add_argument("--node", "--node-index", type=int)
    args = parser.parse_args()
    check(code_root() == Path(__file__).resolve().parents[1], "wrong TRAFFICFLOW_CODE_ROOT")
    ops = control()
    check(ops == ops.resolve() and not tmp_root().is_relative_to(code_root()), "unsafe coordination root")
    if args.command == "status":
        emit(status())
        return 0
    if args.command == "query":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from analysis.mstt_temporal_mix_e_rep_audit.share96.report import query
        emit(query(args))
        return 0
    ops.mkdir(parents=True, exist_ok=True)
    if args.command == "_controller":
        return controller(args.token, args.fd, args.gpus, args.resume)
    if args.command == "stop":
        return stop()
    try:
        handle = lock(ops/"queue.lock")
    except BlockingIOError:
        emit(dict(status(), queue_lock="held"))
        return 4 if args.command == "report" else 0
    with handle:
        if args.command == "report":
            try:
                result = assemble()
                emit(result)
                return result["exit_code"]
            except Exception as exc:
                emit(dict(phase="report_input_failure", reason=repr(exc)))
                return 5
        return start(handle, args)


if __name__ == "__main__":
    sys.exit(main())
