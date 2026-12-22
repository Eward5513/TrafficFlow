"""Serial stage barriers, bounded work-conserving subprocess pools and inherited UUID leases."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time

from data_root import assert_code_and_data_separated, code_root, runtime_roots
from task_runtime import gpu_lock_dir, runtime_env
from MSTT.run_temporal_mix_e_stage2 import THREAD_VARIABLES, lock, selectors

from .common import Audit, CONDITIONS, PROTOCOL, check, digest, read, sha, write
from .worker import inventory

MODULE = __package__
LIMITS = dict(static_workers=20, static_threads=5, prediction_workers=12, prediction_threads=8,
              gpu_slots_per_card=4, gpu_worker_threads=8, prepare_threads=8, report_threads=4)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("all", "plan", "resume", "gpu", "report", "status", "stop", "query"))
    parser.add_argument("--audit-id", required=True)
    for name in ("source-archive-root", "class-root", "input-root", "run-map", "receipts", "training-status"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--gpus")
    for name in (*LIMITS, "gpu_batch_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("frequency", "preprocess", "split"):
        parser.add_argument("--" + name)
    for name in ("k", "seed", "window", "node", "end-window", "end-node"):
        parser.add_argument("--" + name, type=int)
    return parser.parse_args()


def code_identity():
    root = code_root()
    folders = ("MSTT", "reimplementation/common", f"analysis/{Path(__file__).parent.name}",
               "analysis/mstt_temporal_mix_e_adaptive0_nid_audit")
    files = [root / name for name in ("data_root.py", "task_runtime.py", "reimplementation/stgcn/validation.py",
             "analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu1-adaptive0-nid-four-frequency/manifest.json",
             "analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu1-adaptive0-nid-four-frequency/coverage.json",
             "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv")]
    for folder in folders:
        files.extend((root / folder).rglob("*.py"))
    files.extend((root / "MSTT/configs").rglob("*.json"))
    packages = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "scipy", "scikit-learn", "matplotlib")}
    return dict(code_sha256=digest({str(p.relative_to(root)): sha(p) for p in files}),
                python=sys.version, executable=sys.executable, packages=packages, protocol_sha256=digest(PROTOCOL))


def threads(n):
    return {name: str(n) for name in THREAD_VARIABLES}


def resources(args):
    for name, limit in LIMITS.items():
        check(1 <= getattr(args, name) <= limit, f"{name} must be in 1..{limit}")
    check(args.gpu_batch_size > 0, "positive gpu batch required")
    available = min(128, len(os.sched_getaffinity(0)))
    plan = dict(transfer=[2, 1], prepare=[1, args.prepare_threads],
                static=[args.static_workers, args.static_threads],
                prediction=[args.prediction_workers, args.prediction_threads],
                gpu=[2*args.gpu_slots_per_card, args.gpu_worker_threads], report=[1, args.report_threads])
    for stage, (workers, n) in plan.items():
        check(workers*n <= available, f"{stage} needs {workers*n} threads, affinity budget {available}; lower workers/threads")
    return dict(available=available, stages=plan, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def allocate(stack, wanted):
    from MSTT.run_temporal_mix_e_adaptive0 import query_gpus
    cards = query_gpus(timeout=15)
    leases = {}
    for index in selectors(cards, wanted):
        card = cards[index]
        if card["pids"]:
            continue
        uuid = card["uuid"]
        try:
            leases[uuid] = stack.enter_context(lock(gpu_lock_dir() / f"{uuid}.lock"))
        except BlockingIOError:
            continue
        if len(leases) == 2:
            break
    check(len(leases) == 2, "two allowed idle GPUs with available UUID locks required")
    confirmed = query_gpus(timeout=15)
    check(set(leases) <= {c["uuid"] for c in confirmed.values() if not c["pids"]}, "GPU occupancy changed under lock")
    return leases


def signature(audit, stage, key, completed):
    freq = key.split("/")[0]
    deps = []
    if stage != "prepare":
        deps.append(("prepare", freq))
    if stage in ("prediction", "gpu"):
        deps.append(("static", key))
    if stage == "gpu":
        deps.append(("prediction", key))
    if stage == "static" and key.count("/") == 2:
        deps.append(("static", freq + "/adaptive0"))
        if ("static", freq + "/e") in completed:
            deps.append(("static", freq + "/e"))
    check(not audit.config["errors"].get(key), audit.config["errors"].get(key))
    if stage != "prepare":
        check(audit.sources[key]["bound"], audit.sources[key].get("reason", key))
    for dep in deps:
        check(dep in completed, f"missing verified dependency {dep}")
    if stage == "static" and key.count("/") == 2:
        package = completed["prepare", freq]["summary"]["packages"][key]
        check(package["status"] == "verified_input", package)
    return digest([audit.config["fingerprint"], stage, key, [completed[dep]["output_sha256"] for dep in deps],
                   audit.config["args"]["gpu_batch_size"] if stage == "gpu" else None])


def valid(audit, stage, key, fingerprint):
    folder = audit.shard(stage, key)
    try:
        state = read(folder / "done.json")
        if state["fingerprint"] != fingerprint or state["status"] != "done" or state["files"] != inventory(folder):
            return None
        if getattr(audit, "dual", False):
            if (state["schema"] != 1 or state["output_sha256"] != digest(state["files"])
                    or state["summary_sha256"] != digest(state["summary"])):
                return None
        if stage == "prepare":
            from .common import SEEDS, SPLITS
            if sha(audit.cache / "traffic.npz") != state["summary"]["traffic_sha256"]:
                return None
            for seed in SEEDS:
                for split in (("train", *SPLITS) if seed == 42 else SPLITS):
                    file = folder / f"mapped/{split}_{seed}.json"
                    manifest = read(file)
                    if getattr(audit, "dual", False):
                        from MSTT.data.mapped_windows import cache_intact
                        if not cache_intact(manifest):
                            return None
                    for field in ("x", "x_raw", "y", "y_raw", "day_index", "window_start_slot", "target_slot"):
                        if not (Path(manifest["directory"]) / f"{field}.npy").is_file():
                            return None
        return state
    except (OSError, ValueError, KeyError, TypeError):
        return None


def dispatch(audit, stage, keys, completed, controller, reuse_only=False):
    workers, n = audit.config["resources"]["stages"][stage]
    pending = deque()
    for key in keys:
        try:
            fingerprint = signature(audit, stage, key, completed)
            state = valid(audit, stage, key, fingerprint)
            if state:
                completed[stage, key] = state
                write(audit.status(stage, key), state)
                continue
            if reuse_only:
                continue
            pending.append((key, fingerprint))
            write(audit.status(stage, key), dict(status="pending", fingerprint=fingerprint))
        except Exception as exc:
            if not reuse_only:
                write(audit.status(stage, key), dict(status="blocked", reason=str(exc)))
    if not pending:
        return
    with ExitStack() as stack:
        leases = {}
        slots = deque([None]*workers)
        if stage == "gpu" and not audit.stop.exists():
            try:
                leases = allocate(stack, audit.config["args"]["gpus"])
                slots = deque(list(leases) * (workers//2))
            except Exception as exc:
                for key, _ in pending:
                    write(audit.status(stage, key), dict(status="blocked", reason=str(exc)))
                return
        active = {}
        while pending or active:
            if audit.stop.exists():
                for key, _ in pending:
                    write(audit.status(stage, key), dict(status="stopped", reason="STOP"))
                pending.clear()
            while pending and slots and not audit.stop.exists():
                key, fingerprint = pending.popleft()
                gpu = slots.popleft()
                task = "stage2-audit-" + digest([audit.name, stage, key])[:24]
                env = runtime_env(task_id=task)
                env.update(threads(n), TRAFFICFLOW_DATA_ROOT=str(audit.input),
                           TRAFFICFLOW_OUTPUT_ROOT=str(audit.source), CUDA_VISIBLE_DEVICES=gpu or "")
                folder = audit.root / "workers" / stage / key
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / f"{time.time_ns()}.log"
                fds = (controller.fileno(),) + ((leases[gpu].fileno(),) if gpu else ())
                command = [sys.executable, "-m", MODULE + ".worker", audit.name, stage, key, fingerprint]
                try:
                    with log.open("wb") as stream:
                        worker = subprocess.Popen(command, env=env, cwd=code_root(), pass_fds=fds,
                                                  stdout=stream, stderr=subprocess.STDOUT)
                    active[worker] = (key, fingerprint, gpu, log)
                except OSError as exc:
                    slots.append(gpu)
                    write(audit.status(stage, key), dict(status="failed", reason=str(exc)))
            for worker, (key, fingerprint, gpu, log) in list(active.items()):
                code = worker.poll()
                if code is None:
                    continue
                del active[worker]
                slots.append(gpu)
                status = audit.status(stage, key)
                state = read(status) if status.exists() else {}
                if state.get("pid") != worker.pid:
                    state = {}
                if code or state.get("status") != "done" or state.get("fingerprint") != fingerprint:
                    state.update(status="failed", reason=state.get("reason", f"worker exit {code}"))
                else:
                    completed[stage, key] = state
                state.update(log=str(log), exit_code=code)
                write(status, state)
            if active:
                time.sleep(.5)


def execute(audit, args, controller):
    command = args.command
    old = read(audit.plan) if command in ("resume", "gpu", "report") else {}
    for name, value in vars(args).items():
        if value is None:
            value = old.get("args", {}).get(name, LIMITS.get(name, 1 if name == "gpu_batch_size" else None))
            setattr(args, name, value)
    os.environ.update(threads(1))
    identity = code_identity()
    if command in ("gpu", "report"):
        check(old["identity"] == identity, "audit implementation or environment changed; resume required")
        if command == "gpu":
            check(sha(audit.control / "transfer_manifest.json") == old["transfer_sha256"], "staging changed")
            for src, record in read(audit.control / "transfer_manifest.json")["files"].items():
                if "sha256" in record:
                    stat = Path(src).stat()
                    check((stat.st_size, stat.st_mtime_ns) == (record["size"], record["mtime_ns"]),
                          f"source changed, resume required: {src}")
            old["args"].update(gpus=args.gpus, gpu_slots_per_card=args.gpu_slots_per_card,
                               gpu_batch_size=args.gpu_batch_size, gpu_worker_threads=args.gpu_worker_threads)
            old["resources"] = resources(args)
            write(audit.plan, old)
        else:
            check(1 <= args.report_threads <= min(4, len(os.sched_getaffinity(0))), "report thread budget")
    else:
        from .sources import DATASETS, transfer
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        plan = resources(args)
        check(args.source_archive_root, "--source-archive-root required")
        for field in ("source_archive_root", "input_root", "class_root", "training_status", "run_map", "receipts"):
            if getattr(args, field):
                setattr(args, field, Path(getattr(args, field)).resolve())
        sources, errors, files = transfer(audit, args, command != "plan")
        if command == "plan":
            return int(bool(errors) or not all(j["bound"] for j in sources.values()))
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code_root(), text=True).strip()
        fingerprint = digest([identity, files, sources, errors])
        write(audit.plan, dict(args=vars(args), revision=revision, identity=identity, sources=sources, errors=errors,
                               datasets=DATASETS, fingerprint=fingerprint, resources=plan, protocol=PROTOCOL,
                               roots=runtime_roots(), transfer_sha256=sha(audit.control / "transfer_manifest.json")))
    audit.load()
    completed = {}
    controls = [k for k, j in audit.sources.items() if j["kind"] != "stage2"]
    stages = [k for k in audit.sources if k not in controls]
    check(len(stages) == 20 and len(set(CONDITIONS)) == 31, "matrix changed")
    for phase, keys in [("prepare", audit.config["datasets"]), ("static", controls), ("static", stages),
                        ("prediction", list(audit.sources)), ("gpu", stages)]:
        reuse = command == "report" or command == "gpu" and phase != "gpu"
        dispatch(audit, phase, keys, completed, controller, reuse)
    write(audit.control / "verified.json", {f"{stage}/{key}": state for (stage, key), state in completed.items()})
    env = runtime_env(task_id="audit-report-" + digest(audit.name)[:20])
    env.update(threads(args.report_threads), CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=env["TMPDIR"])
    result = subprocess.call([sys.executable, "-m", MODULE + ".report", audit.name], env=env, cwd=code_root(),
                             pass_fds=(controller.fileno(),))
    if result not in (0, 1) or not (audit.report/"REPORT.md").is_file():
        from experiment_delivery import audit_failure
        audit_failure(audit.report.parents[1].name, ValueError(f"report exited {result}"), batch=audit.name, key="report")
    if result == 0:
        from experiment_delivery import originals
        check(read(originals(audit.report)/"coverage.json")["complete"], "unverified terminal status")
    return result


def main():
    args = arguments()
    audit = Audit(args.audit_id)
    if args.command == "query":
        from .query import query
        return query(audit, args)
    if args.command == "status":
        print(f"control={audit.control} STOP={audit.stop.exists()}")
        if audit.plan.exists():
            audit.load()
            print("identity_current", audit.config["identity"] == code_identity())
            for key, job in audit.sources.items():
                if not job["bound"]:
                    print(key, job["reason"], job["candidates"])
        for file in sorted(audit.control.rglob("status.json")):
            state = read(file)
            print(file.parent.relative_to(audit.control), state["status"], state.get("gpu", ""),
                  state.get("pid", ""), state.get("reason", ""))
        return 0
    audit.control.mkdir(parents=True, exist_ok=True)
    if args.command == "stop":
        audit.stop.touch()
        return 0
    assert_code_and_data_separated()
    with lock(audit.control / "controller.lock") as controller:
        if args.command == "resume":
            audit.stop.unlink(missing_ok=True)
        return execute(audit, args, controller)


if __name__ == "__main__":
    sys.exit(main())
