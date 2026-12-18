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
    BATCH, REPORT, ROLES, control, check, read, sha, write,
)
from analysis.mstt_temporal_mix_e_rep_audit.share96.scheduler import (
    Scheduler, INTERVAL, initial, initialize,
)
from analysis.mstt_temporal_mix_e_rep_audit.share96.runtime import (
    MountWait, checked, persist, identity, runtime,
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


def controller(token, fd, requested):
    ops = control()
    check(os.path.samestat(os.stat(ops/"queue.lock"), os.fstat(fd)), "lost queue lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    threading.Thread(target=pulse, daemon=True).start()
    queue = None
    reporting = False
    meta = {}
    try:
        reg, tasks = initial(requested)
        meta = dict(branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        record("registered", **meta)
        persist(ops/"starts"/token, dict(status="started", pid=os.getpid(), batch=BATCH,
                control=str(ops), log=str(ops/"controller.log"), **meta))
        while True:
            try:
                if queue is None:
                    queue = Scheduler(initialize(reg), tasks, requested)
                if not reporting:
                    result = queue.run()
                    if result is not None:
                        return result
                    reporting = True
                result = assemble()
                queue.status(result["phase"], exit_code=result["exit_code"], delivery=result)
                return result["exit_code"]
            except (MountWait, subprocess.TimeoutExpired) as exc:
                if (ops/"STOP").exists() and not (ops/"state.json").exists():
                    record("stopped", exit_code=2, **meta)
                    return 2
                record("waiting_for_mount", reason=str(exc), next_poll=time.time()+INTERVAL, **meta)
                time.sleep(INTERVAL)
    except BaseException as exc:
        traceback.print_exc()
        phase, code = ("report_input_failure", 5) if reporting else ("blocked", 4)
        if queue is not None:
            queue.paused = str(exc)
            queue.status(phase, repr(exc), exit_code=code)
        else:
            record(phase, reason=repr(exc), exit_code=code, **meta)
        return code


def start(handle, args):
    ops = control()
    if (ops/"accepted.json").exists():
        result = checked(ops/"accepted.json")
        if result["phase"] == "complete":
            check(sha(REPORT/"delivery.json") == result["delivery_sha256"], "accepted delivery changed")
            emit(result)
            return 0
    if args.command == "resume":
        check((ops/"registration.json").exists(), "no previous batch")
    token = uuid.uuid4().hex
    flag = ops/"STOP"
    if flag.exists():
        flag.rename(ops/("stopped-"+token))
    argv = [sys.executable, "-B", "-u", "-m", "MSTT.run_rep_learning_auto",
            "_controller", token, str(handle.fileno())]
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
                # A crashed controller may have left an inherited job lease in a worker.
                if (ops/"state.json").exists():
                    for j in checked(ops/"state.json")["jobs"].values():
                        if j["status"] == "running":
                            with lock(Path(j["attempt"]["job_lock"])):
                                pass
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
        return controller(args.token, args.fd, args.gpus)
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
