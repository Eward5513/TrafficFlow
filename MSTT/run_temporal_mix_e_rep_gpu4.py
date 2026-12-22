"""GPU4 representation batches. Only all/resume detach. The child owns the controller lock."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from data_root import code_root, runtime_roots
from MSTT import run_temporal_mix_e_stage2 as queue
from MSTT.run_temporal_mix_e_stage2_w112 import status, update
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write
from analysis.mstt_temporal_mix_e_stage2_audit.run import code_identity, threads
from analysis.mstt_temporal_mix_e_rep_audit import BATCH, D80_BATCH, INPUT_FAILURE, Study
from analysis.mstt_temporal_mix_e_rep_audit.resources import paths, plan, authorized

MODULE = "MSTT.run_temporal_mix_e_rep_gpu4"
AUDIT = "analysis.mstt_temporal_mix_e_rep_audit"


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d80", action="store_true")
    modes = parser.add_subparsers(dest="command", required=True)
    for name in ("all", "status", "stop", "resume", "query", "report"):
        cmd = modes.add_parser(name)
        if name == "all":
            cmd.add_argument("--gpus", help="physical indices or GPU UUIDs separated by commas")
        if name == "query":
            cmd.add_argument("--source-id", required=True)
            cmd.add_argument("--split", choices=["train", "validation", "test"], required=True)
            for arg in ("seed", "window", "end-window", "end-node"):
                cmd.add_argument("--"+arg, required=arg in ("seed", "window"), type=int)
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--node", type=int)
            group.add_argument("--road-id")
    return parser.parse_args()


def identity(study, mounts, locks):
    files = {}
    for folder in (study.report.parents[1], code_root()/"analysis/mstt_temporal_mix_e_stage2_w112_audit",
                   code_root()/"analysis/mstt_temporal_mix_e_stage2_single_frequency"):
        files.update({str(p.relative_to(code_root())): sha(p) for p in folder.glob("*.py")})
    if study.d80:
        wrapper = Path(__file__).with_name("run_temporal_mix_e_rep_d80_gpu4.sh")
        files[wrapper.name] = sha(wrapper)
    return dict(code_identity(), implementation=files, wrapper=sha(Path(__file__).with_suffix(".sh")),
                prior=sha(study.prior.report/"manifest.json"), roots=runtime_roots(), locks=locks,
                mounts={k: [r["source"], r["path"], r["server_path"]] for k, r in mounts.items()})


def execute(study, command, controller, mounts, locks):
    from analysis.mstt_temporal_mix_e_stage2_w112_audit.scheduler import pipeline
    from analysis.mstt_temporal_mix_e_stage2_w112_audit.sources import freeze
    from analysis.mstt_temporal_mix_e_rep_audit.sources import stage
    from MSTT.utils.threads import apply_thread_cap
    from MSTT.run_temporal_mix_e_adaptive0 import query_gpus

    apply_thread_cap()
    current = identity(study, mounts, locks)
    settings = study.control / "settings.json"
    report_only = command.command == "report"
    resources = plan(d80=study.d80)
    if command.command == "all":
        check(not settings.exists(), "batch already exists, use resume")
        cards = query_gpus(timeout=15)
        allowed = authorized(cards, command.gpus)
        args = dict(gpus=",".join(cards[i]["uuid"] for i in allowed), dual=True,
                    poll_seconds=15, gpu_batch_size=1, gpu_audit_slots_per_card=1 if study.d80 else 2, job=None)
        write(settings, dict(args=args, identity=current, sha256=digest([args, current])))
    else:
        saved = read(settings)
        args = saved["args"]
        check(current == saved["identity"] and digest([args, current]) == saved["sha256"],
              "code, paths, runtime or immutable settings changed")
    previous = {}
    if report_only or (study.d80 and command.command == "resume" and study.plan.exists()):
        study.load()
        check(study.config["identity"] == current and study.config["args"] == args, "changed study plan")
        previous = study.sources
    if report_only:
        check(sha(study.control/"transfer_manifest.json") == study.config["transfer_sha256"], "changed inventory")
    else:
        if previous:
            from analysis.mstt_temporal_mix_e_rep_audit.report_inputs import frozen_inventory
            for key, entry in previous.items():
                if entry["bound"]:
                    try:
                        frozen_inventory(study, key, entry)
                    except Exception as exc:
                        raise ValueError(f"{key} run_id={entry['run_id']} {entry['relative']}: {exc}") from exc
        if command.command == "resume":
            study.stop.unlink(missing_ok=True)
        update(study, "preflight")
        write(study.control/"resource_plan.json", resources)
        ready = stage(study, mounts)
        if study.stop.exists():
            return 2
        jobs, sources, packages, old = ready
        update(study, "training")
        limit, count = resources["stages"]["train"]
        dispatch = argparse.Namespace(**args, max_active=limit, train_threads=count)
        queue.dispatch(dispatch, study.control, jobs, [False], select_cards=authorized,
                       module=MODULE, controller=controller)
        check(not any(j["status"] in queue.ACTIVE for j in jobs), "training barrier")
        if study.stop.exists():
            return 2
        update(study, "publication")
        for job in jobs:
            item = sources[job["key"]]
            item["inventory_sha256"] = job.get("inventory_sha256")
        freeze(study, argparse.Namespace(**args), jobs, sources, packages, old, current, resources,
               previous=previous)
    pipeline(study, controller, update, report_only)
    if study.stop.exists() and not report_only:
        return 2
    update(study, "report")
    env = dict(os.environ, **threads(resources["stages"]["report"][1]), CUDA_VISIBLE_DEVICES="")
    code = subprocess.call([sys.executable, "-m", AUDIT+".report", study.name], env=env, cwd=code_root(),
                           pass_fds=(controller.fileno(),))
    delivered = {0: "complete", 3: "partial", 4: "blocked"}
    if code not in delivered:
        reason = f"report process exited with code {code}"
        if study.d80 and code == INPUT_FAILURE:
            reason = read(study.control/"report_failure.json")["reason"]
        from experiment_delivery import audit_failure
        audit_failure(study.report.parents[1].name, ValueError(reason), batch=study.name, key="report")
        update(study, "failed", exit_code=code, reason=reason)
        return code
    from experiment_delivery import originals
    summary = read(originals(study.report)/"coverage.json")
    terminal = delivered[code]
    update(study, terminal, exit_code=code, completion=summary.get("completion"))
    return code


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        queue.worker(Path(sys.argv[2]))
    os.environ.update(threads(1))
    command = parse()
    mounts, locks = paths()
    study = Study(D80_BATCH if command.d80 else BATCH)
    os.environ["TRAFFICFLOW_BATCH_ID"] = study.name
    if study.d80 and command.command in ("all", "resume"):
        if command.command == "all":
            check(command.gpus or os.environ.get("CUDA_VISIBLE_DEVICES"), "specify authorized GPUs")
        stats = os.statvfs(locks)
        check(stats.f_bavail > 0 and stats.f_favail > 0, "no local space for GPU locks or publish receipts")
    study.control.mkdir(parents=True, exist_ok=True)
    runtime = study.root / "runtime"
    runtime.mkdir(exist_ok=True)
    check(runtime.resolve() == runtime, runtime)
    for name in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME",
                 "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ[name] = str(runtime)
    import tempfile
    tempfile.tempdir = str(runtime)
    if command.command == "status":
        status(study)
        return 0
    if command.command == "stop":
        study.stop.touch()
        return 0
    if command.command == "query":
        from analysis.mstt_temporal_mix_e_stage2_audit.query import query
        return query(study, command)
    inherited = os.environ.pop("MSTT_REP_CONTROLLER_FD", None)
    handle = os.fdopen(int(inherited), "a+") if inherited else queue.lock(study.control/"controller.lock")
    with handle:
        if command.command in ("all", "resume") and not inherited:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
            log = study.control / f"controller-{time.time_ns()}.log"
            with log.open("ab") as stream:
                child = subprocess.Popen([sys.executable, "-u", "-m", MODULE, *sys.argv[1:]],
                    pass_fds=(handle.fileno(),), start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT,
                    env=dict(os.environ, MSTT_REP_CONTROLLER_FD=str(handle.fileno())))
            print(f"controller PID {child.pid}, log {log}. Check status for completion.")
            return 0
        write(study.control/"controller.pid", os.getpid())
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: study.stop.touch())
        try:
            code = execute(study, command, handle, mounts, locks)
            if code == 2:
                update(study, "stopped")
            return code
        except (Exception, SystemExit) as exc:
            update(study, "failed", reason=str(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
