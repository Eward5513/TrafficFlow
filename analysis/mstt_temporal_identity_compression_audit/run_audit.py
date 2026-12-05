"""Orchestrator for the CPU-only temporal identity compression audit.

    python -m analysis.mstt_temporal_identity_compression_audit.run_audit run [--watch]
    python -m analysis.mstt_temporal_identity_compression_audit.run_audit status

``run`` discovers checkpoints, runs the static stage for every ready model, then drives the frozen replay queue
until no work is left (and, with ``--watch``, until the FFN96 runs have either been included or ruled out).
It is resumable: every finished pass is a ledger file and every static array is written atomically.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from typing import Any

from analysis.mstt_temporal_identity_compression_audit.common import OUT, atomic_json, force_cpu_environment, read_json, sub


def _static_worker_init() -> None:
    force_cpu_environment(2)


def refresh_models(groups: tuple[str, ...]) -> list[dict[str, Any]]:
    from analysis.mstt_temporal_identity_compression_audit.discovery import discover, write_inventory

    specs = discover(groups)
    atomic_json(sub("state") / "models.json", {"models": specs, "updated": time.time()})
    write_inventory(OUT / "checkpoint_inventory.csv", specs)
    return specs


def run_static(specs: list[dict[str, Any]], processes: int, force: bool = False) -> list[dict[str, Any]]:
    """Static candidates for every ready model whose static stage is incomplete. Runs (model, group) tasks in parallel."""
    from analysis.mstt_temporal_identity_compression_audit.candidates import GROUPS
    from analysis.mstt_temporal_identity_compression_audit.static_stage import merge_candidates, run_task, static_complete, static_dir

    ready = [spec for spec in specs if spec["status"] == "ready"]
    for spec in ready:  # complete libraries whose merge was interrupted
        if static_complete(spec) and not (static_dir(spec["model_key"]) / "candidates.json").is_file():
            merge_candidates(spec)
    todo = [spec for spec in ready if force or not static_complete(spec)]
    if not todo:
        return []
    tasks = [(spec, group, force) for spec in todo for group in ("stats",) + tuple(GROUPS)]
    print(f"[static] {len(todo)} models, {len(tasks)} tasks, {processes} processes", flush=True)
    # Spawned children import numpy before any initializer runs, so the BLAS pool size must be in the inherited environment.
    force_cpu_environment(2)
    context = mp.get_context("spawn")
    results = []
    with context.Pool(processes=min(processes, len(tasks)), initializer=_static_worker_init) as pool:
        for outcome in pool.imap_unordered(run_task, tasks):
            results.append(outcome)
            print(f"[static] {outcome['model_key']} {outcome['group']} {outcome['status']}", flush=True)
            if outcome["status"] == "failed":
                print(outcome.get("traceback", ""), file=sys.stderr, flush=True)
    for spec in todo:
        if static_complete(spec):
            merge_candidates(spec)
    atomic_json(sub("state") / "static_results.json", {"results": results})
    return results


def write_status(rows: list[dict[str, Any]], pool, snap: dict[str, Any] | None) -> None:
    atomic_json(sub("state") / "progress.json", {"time": time.time(), "tasks": rows, "workers": len(pool.workers), "finished_jobs": pool.finished,
                                                  "failed_jobs": pool.failed, "dead_tasks": len(pool.dead), "resources": snap})


def cmd_run(args: argparse.Namespace) -> int:
    from analysis.mstt_temporal_identity_compression_audit.planner import build_plan
    from analysis.mstt_temporal_identity_compression_audit.scheduler import Governor, Pool

    groups = tuple(args.groups.split(","))
    governor = Governor(args.threads, args.cpu_fraction, args.max_workers, args.memory_reserve_gb, args.worker_gb)
    pool = Pool(governor)
    print(f"[run] logical={governor.logical} physical={governor.physical} threads/worker={args.threads} cpu_fraction={args.cpu_fraction} "
          f"max_workers={args.max_workers}", flush=True)
    adopted = pool.adopt()
    print(f"[run] adopted {adopted} running replay workers", flush=True)
    specs = refresh_models(groups)
    run_static(specs, processes=min(16, governor.logical // 6))
    last_discover = last_log = last_plan = 0.0
    jobs: list[dict[str, Any]] = []
    status: list[dict[str, Any]] = []
    snap = None
    while True:
        now = time.time()
        events = pool.reap()
        if events or now - last_plan > 20:
            jobs, status = build_plan(specs, pool.inflight(), pool.dead)
            last_plan = time.time()
            write_status(status, pool, snap)
        for event in events:
            print(f"[done] {event['model_key']} {event['phase']} ok={event['ok']} {event['seconds']:.0f}s rss={event['peak_rss_gb']:.1f}GB "
                  f"| workers={len(pool.workers)} queue={len(jobs)}", flush=True)
        snap = governor.snapshot(pool.workers)
        if now - last_log > 30:
            pool.log_resources(snap)
            last_log = now
        launched = 0
        while jobs and governor.may_launch(snap) and launched < 3:
            job = jobs.pop(0)
            if any(key in pool.inflight() for key in ((job["model_key"], job["split"], job["seed"], job["window"], c) for c in job["candidates"])):
                continue
            pool.launch(job)
            launched += 1
            snap = governor.snapshot(pool.workers)
        pending_models = [s for s in specs if s["status"] == "pending"]
        if args.watch and now - last_discover > args.discover_interval:
            last_discover = now
            specs = refresh_models(groups)
            run_static(specs, processes=min(12, governor.logical // 4))
        if not pool.workers and not jobs:
            jobs, status = build_plan(specs, pool.inflight(), pool.dead)
            write_status(status, pool, snap)
            if not jobs:
                if args.watch and pending_models:
                    time.sleep(30)
                    continue
                print("[run] queue empty; all planned replays are in the ledger", flush=True)
                break
        time.sleep(4)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    progress = read_json(sub("state") / "progress.json", {})
    for row in progress.get("tasks", []):
        print(f"{row['model_key']:>9} {row['phase']:<20} {row['done']:>6}/{row['total']:<6}")
    print({k: v for k, v in progress.items() if k != "tasks"})
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from analysis.mstt_temporal_identity_compression_audit.analysis_stage import run_analysis

    result = run_analysis(draw=not args.no_figures)
    print(json.dumps(result, indent=1, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub_parsers = parser.add_subparsers(dest="command", required=True)
    run = sub_parsers.add_parser("run")
    run.add_argument("--groups", default="A,B,C")
    run.add_argument("--watch", action="store_true", help="keep polling for FFN96 (group C) completion")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--cpu-fraction", type=float, default=0.78)
    run.add_argument("--max-workers", type=int, default=40)
    run.add_argument("--memory-reserve-gb", type=float, default=150.0)
    run.add_argument("--worker-gb", type=float, default=6.0)
    run.add_argument("--discover-interval", type=float, default=300.0)
    run.set_defaults(func=cmd_run)
    analyze = sub_parsers.add_parser("analyze")
    analyze.add_argument("--no-figures", action="store_true")
    analyze.set_defaults(func=cmd_analyze)
    status = sub_parsers.add_parser("status")
    status.set_defaults(func=cmd_status)
    args = parser.parse_args()
    force_cpu_environment(1)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
