"""Run the four paired GPU3 trainings, publish them, then audit the fixed cohort."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from data_root import code_root, output_root, runtime_roots, tmp_root
from task_runtime import runtime_env
from MSTT import run_temporal_mix_e_stage2 as queue
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write
from analysis.mstt_temporal_mix_e_stage2_audit.run import code_identity, threads
from analysis.mstt_temporal_mix_e_stage2_w112_audit import Study

MODULE = "MSTT.run_temporal_mix_e_stage2_w112"
AUDIT = "analysis.mstt_temporal_mix_e_stage2_w112_audit"
LIMITS = dict(cpu_budget=64, train_slots_per_card=1, train_threads=8, prepare_threads=8,
              static_workers=8, static_threads=6, prediction_workers=8, prediction_threads=6,
              gpu_audit_slots_per_card=2, gpu_audit_threads=8, gpu_audit_batch_size=1, report_threads=4)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("all", "resume", "status", "stop", "report", "query"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--batch-id", required=True)
        if name == "all":
            cmd.add_argument("--gpus", default="0,1")
            cmd.add_argument("--poll-seconds", type=int, default=15)
            cmd.add_argument("--source-archive-root", required=True)
            cmd.add_argument("--archive-target-root", help="optional, separate writable archive destination")
            for field, limit in LIMITS.items():
                cmd.add_argument("--" + field.replace("_", "-"), type=int, default=limit)
        if name == "query":
            cmd.add_argument("--source-id", required=True)
            cmd.add_argument("--split", required=True, choices=("train", "validation", "test"))
            for field in ("seed", "window", "end-window", "end-node"):
                cmd.add_argument("--" + field, type=int, required=field in ("seed", "window"))
            group = cmd.add_mutually_exclusive_group(required=True)
            group.add_argument("--node", type=int)
            group.add_argument("--road-id")
    return parser.parse_args()


def resources(args):
    affinity = sorted(os.sched_getaffinity(0))
    for name, limit in LIMITS.items():
        check(1 <= getattr(args, name) <= limit, f"{name} must be 1..{limit}")
    check(args.poll_seconds > 0, "positive poll interval required")
    stages = dict(transfer=[2, 1], train=[2*args.train_slots_per_card, args.train_threads], prepare=[1, args.prepare_threads],
                  static=[args.static_workers, args.static_threads],
                  prediction=[args.prediction_workers, args.prediction_threads],
                  gpu=[2*args.gpu_audit_slots_per_card, args.gpu_audit_threads], report=[1, args.report_threads])
    for stage, (workers, count) in stages.items():
        check(workers*count <= min(args.cpu_budget, len(affinity)), f"insufficient CPU budget for {stage}")
    return dict(affinity=affinity, stages=stages, budget=args.cpu_budget,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), interop=1)


def identity(study):
    return dict(code_identity(), study_code={p.name: sha(p) for p in sorted(study.report.parents[1].glob("*.py"))},
                prior_manifest=sha(study.prior.report / "manifest.json"), roots=runtime_roots())


def update(study, stage, **details):
    write(study.control / "pipeline.json", dict(stage=stage, pid=os.getpid(), updated=time.time(),
                                                report_path=str(study.report / "REPORT.md"), **details))


def status(study):
    state = queue.read(study.control / "pipeline.json", {})
    state.update(stop=study.stop.exists(), training=queue.read(study.control / "status.json", {}))
    for job in state["training"].get("jobs", []):
        complete = job["status"] == "completed"
        job.update(published=complete, finish="accepted" if complete else job.get("phase"))
        receipt = tmp_root() / "trafficflow/control/publish-status" / (job["run_id"] + ".json")
        job["publication"] = queue.read(receipt, {})
        if complete:
            job.update(epoch=99)
    state["archive"] = queue.read(study.control / "archive.json", {})
    state["audit"] = {}
    for stage in ("prepare", "static", "prediction", "gpu"):
        items = {}
        for path in sorted((study.control / stage).rglob("status.json")):
            key = str(path.parent.relative_to(study.control / stage))
            entry = read(path)
            items[key] = {k: entry.get(k) for k in ("pid", "status", "gpu", "reason", "log")}
        state["audit"][stage] = dict(completed=sum(j["status"] == "done" for j in items.values()), jobs=items)
    print(json.dumps(state, indent=2, ensure_ascii=False))


def execute(study, command, controller):
    from analysis.mstt_temporal_mix_e_stage2_w112_audit.scheduler import authorized, pipeline

    settings = study.control / "settings.json"
    current = identity(study)
    if command.command == "all":
        check(not settings.exists(), "batch already registered, use resume")
        args = command
        args.source_archive_root = str(Path(args.source_archive_root).resolve())
        if args.archive_target_root:
            destination = Path(args.archive_target_root).resolve()
            check(not destination.is_relative_to(args.source_archive_root) and
                  not destination.is_relative_to(code_root()), "archive target overlaps read-only source or checkout")
            args.archive_target_root = str(destination)
        args.gpu_batch_size = args.gpu_audit_batch_size
        args.max_active, args.job = 2*args.train_slots_per_card, None
        resources(args)
        write(settings, dict(args=vars(args), identity=current))
    else:
        registered = read(settings)
        args = argparse.Namespace(**registered["args"])
        check(registered["identity"] == current, "registered environment, code or prior manifest changed")
    plan = resources(args)
    report_only = command.command == "report"
    if report_only:
        study.load()
        check(study.config["identity"] == current and study.config["args"] == vars(args), "changed audit plan")
        check(sha(study.control / "transfer_manifest.json") == study.config["transfer_sha256"], "changed inventory")
    else:
        if command.command == "resume":
            study.stop.unlink(missing_ok=True)
        update(study, "transfer")
        if args.archive_target_root:
            queue.available_root(Path(args.archive_target_root), reserve=24*queue.GIB)
        for relative in (".publish-locks", ".publish-staging", "xuancheng26/training_results_3s/datasets"):
            queue.available_root(output_root() / relative, reserve=0)
        queue.available_root(tmp_root(), reserve=0)
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        from analysis.mstt_temporal_mix_e_stage2_w112_audit.sources import stage, freeze, archive_runs
        jobs, sources, packages, old = stage(study, Path(args.source_archive_root))
        if study.stop.exists():
            return 2
        update(study, "training")
        queue.dispatch(args, study.control, jobs, [False], select_cards=authorized, module=MODULE, controller=controller)
        check(not any(j["status"] in queue.ACTIVE for j in jobs), "training barrier")
        if study.stop.exists():
            return 2
        update(study, "publication")
        freeze(study, args, jobs, sources, packages, old, current, plan)
        archive_runs(study, jobs, args.archive_target_root)
    pipeline(study, controller, update, report_only)
    if study.stop.exists() and not report_only:
        return 2
    update(study, "report")
    env = runtime_env(task_id="w112-report-" + digest(study.name)[:20])
    env.update(threads(args.report_threads), CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=env["TMPDIR"])
    code = subprocess.call([sys.executable, "-m", AUDIT+".report", study.name], env=env,
                           cwd=code_root(), pass_fds=(controller.fileno(),))
    from experiment_delivery import originals, audit_failure
    if code not in (0, 3):
        audit_failure(study.report.parents[1].name, ValueError(f"report exited {code}"), batch=study.name, key="report")
    summary = read(originals(study.report) / "coverage.json") if code in (0, 3) else {}
    update(study, "complete" if not code else "incomplete", exit_code=code, completion=summary.get("completion"))
    return code


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        queue.worker(Path(sys.argv[2]))
    os.environ.update(threads(1))
    command = arguments()
    study = Study(command.batch_id)
    os.environ["TRAFFICFLOW_BATCH_ID"] = study.name
    if command.command == "query":
        from analysis.mstt_temporal_mix_e_stage2_audit.query import query
        return query(study, command)
    if command.command == "status":
        status(study)
        return 0
    if command.command == "stop":
        study.stop.touch()
        return 0
    with queue.lock(study.control / "controller.lock") as controller:
        write(study.control / "controller.pid", os.getpid())
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: study.stop.touch())
        try:
            code = execute(study, command, controller)
            if code == 2:
                update(study, "stopped")
            return code
        except (Exception, SystemExit) as exc:
            update(study, "failed", reason=str(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
