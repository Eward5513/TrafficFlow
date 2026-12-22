"""Run the CPU audit, optional replay, or an independent delivery stage."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    _apply_threads(args.threads)
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
        FOUR_FREQUENCY_AUDIT_ID, FREQUENCIES, HISTORICAL_AUDIT_ID, REPO, cache_root, report_root, safe_id,
    )

    explicit_audit_id = bool(args.audit_id)
    args.frequencies = _frequencies(args.frequencies or ",".join(FREQUENCIES))
    four = tuple(args.frequencies) == FREQUENCIES
    if args.workers is None:
        args.workers = 24 if four and args.stage == "cpu" else 4
    if args.gpu_parallel is None:
        args.gpu_parallel = 4 if four else 2
    if four and args.stage in {"cpu", "gpu"} and (args.gpu_parallel != 4 or args.gpu_wait):
        raise SystemExit(
            "four-frequency replay requires --gpu-parallel 4 and does not accept --gpu-wait. "
            "Use one-shot dispatch on four free GPUs."
        )
    if args.stage == "cpu":
        args.available_logical_cpus = len(os.sched_getaffinity(0))
        args.operator_thread_budget = args.workers * args.threads
        if four and args.operator_thread_budget > args.available_logical_cpus:
            raise SystemExit(
                f"four-frequency CPU audit requests {args.workers} workers × {args.threads} threads "
                f"= {args.operator_thread_budget} operator threads with affinity to {args.available_logical_cpus} logical CPUs; "
                "set smaller explicit --workers and/or --threads"
            )
    default_id = FOUR_FREQUENCY_AUDIT_ID if four else "adaptive0-nid-" + "-".join(args.frequencies)
    args.audit_id = safe_id(args.audit_id or default_id)
    if not four and args.audit_id == FOUR_FREQUENCY_AUDIT_ID:
        raise SystemExit("the default GPU1 audit ID requires all four frequencies")
    from experiment_archive import scratch, require
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import OPS_NAME
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import selection_source
    from experiment_delivery import audit_failure
    if args.archive_status and Path(args.archive_status).resolve().is_relative_to(REPO):
        raise ValueError("archive status belongs outside the checkout")
    logical = report_root(args.audit_id)
    work = scratch(OPS_NAME, args.audit_id)
    args.report = Path(args.resolved_report).absolute() if args.resolved_report else work/"report"
    require(args.report.resolve() == args.report, args.report)
    if args.stage in {"select", "archive"}:
        if not args.resolved_report or args.report == logical:
            args.report = selection_source(args, logical)
        require(not args.report.is_relative_to(REPO), args.report)
    else:
        require(args.report == work/"report", "use the CPU2 work directory for mutable stages")
    if args.stage in {"select", "archive"}:
        if not explicit_audit_id:
            raise SystemExit(f"--stage {args.stage} requires an explicit --audit-id")
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import archive, select

        try:
            path = select(args) if args.stage == "select" else archive(args)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            audit_failure(OPS_NAME, exc, batch=args.audit_id, key=args.stage)
            return _delivery_status(args, {"status": "failed", "reason": str(exc)})
        return _delivery_status(args, {"status": "complete", "path": str(path)})

    if args.audit_id == HISTORICAL_AUDIT_ID or HISTORICAL_AUDIT_ID in args.report.parts:
        raise SystemExit("the committed GPU2 historical report is read-only")
    if args.stage != "cpu" and (args.run or args.reference or args.archive_root):
        raise SystemExit("GPU and report stages reuse CPU identities; run paths are supplied to the CPU stage")
    args.primary_overrides = _overrides(args.run, primary=True)
    args.reference_overrides = _overrides(args.reference, primary=False)
    supplied = set(args.primary_overrides) | {frequency for _, frequency in args.reference_overrides}
    if supplied - set(args.frequencies):
        raise SystemExit(f"run overrides outside requested frequencies: {sorted(supplied - set(args.frequencies))}")
    args.cache = Path(args.resolved_cache).resolve() if args.resolved_cache else (
        cache_root(args.audit_id, args.cache_dir, four=four) if args.stage != "report" else None
    )
    if args.cache is not None and args.cache.is_relative_to(REPO):
        raise SystemExit("heavy audit cache must be outside the checkout")
    # The launcher holds this lock through the CPU or GPU stage. GPU workers
    # write their own cache shards and are supervised by that launcher.
    if args.stage == "gpu-frequency":
        if args.frequency not in args.frequencies or args.gpu is None:
            raise SystemExit("gpu-frequency requires a valid --frequency and --gpu")
        if four and (args.gpu_lease_fd is None or not args.gpu_attempt_id):
            raise SystemExit("four-frequency workers must be launched by --stage gpu with an inherited lease")
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.gpu_replay import run_frequency

        return run_frequency(args)

    import fcntl

    if args.stage == "cpu":
        args.report.mkdir(parents=True, exist_ok=True)
    with (work / ".audit.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import publish
        try:
            code = _run_stage(args)
            if (args.report/"REPORT.md").is_file():
                publish(args, "partial" if code else "complete")
            elif code:
                audit_failure(OPS_NAME, ValueError(f"stage exited {code}"), batch=args.audit_id, key=args.stage)
        except Exception as exc:
            audit_failure(OPS_NAME, exc, batch=args.audit_id, key=args.stage)
            raise
    if args.stage == "cpu" and code == 0 and args.gpu_replay:
        return _start_gpu(args)
    return code


def _delivery_status(args: argparse.Namespace, result: dict) -> int:
    payload = {"stage": args.stage, "audit_id": args.audit_id, **result}
    if args.stage == "archive" and args.archive_status:
        from .common import atomic_json

        atomic_json(args.archive_status, payload)
    failed = result["status"] != "complete"
    print(json.dumps(payload, ensure_ascii=False), file=sys.stderr if failed else sys.stdout, flush=True)
    return int(failed)


def _run_stage(args: argparse.Namespace) -> int:
    if args.stage == "report":
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.report import write_report

        write_report(args.report)
        print(f"[adaptive0-nid] report {args.report}", flush=True)
        return 0
    if args.stage == "gpu":
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.gpu_replay import schedule

        return schedule(args)
    args.original_visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.pipeline import run_cpu

    code = run_cpu(args)
    print(f"[adaptive0-nid] cpu exit {code} report {args.report}", flush=True)
    return code


def _start_gpu(args: argparse.Namespace) -> int:
    command = [
        sys.executable, "-m", "analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run",
        "--stage", "gpu", "--audit-id", args.audit_id, "--frequencies", ",".join(args.frequencies),
        "--resolved-cache", str(args.cache), "--report-dir", str(args.report),
        "--gpu-windows", str(args.gpu_windows), "--poll-seconds", str(args.poll_seconds),
        "--gpu-parallel", str(args.gpu_parallel), "--threads", str(args.threads),
    ]
    if args.gpus:
        command.extend(["--gpus", args.gpus])
    if args.gpu_wait:
        command.append("--gpu-wait")
    if args.recover_validation:
        command.append("--recover-validation")
    for candidate in args.gpu_candidate:
        command.extend(["--gpu-candidate", candidate])
    env = os.environ.copy()
    if args.original_visibility is None:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = args.original_visibility
    return subprocess.call(command, env=env)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Adaptive0 NID16 road classes. CPU by default.")
    parser.add_argument("--audit-id", default="")
    parser.add_argument("--frequencies")
    parser.add_argument("--stage", choices=("cpu", "gpu", "gpu-frequency", "report", "select", "archive"), default="cpu")
    parser.add_argument("--run", action="append", default=[], help="frequency=/published/run/dir")
    parser.add_argument("--reference", action="append", default=[], help="e|nid_ffn96|nid_ffn64:frequency=/published/run/dir")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--resolved-cache", default="")
    parser.add_argument("--report-dir", "--resolved-report", dest="resolved_report", type=Path, help="CPU2 原件目录，计算阶段固定使用仓外工作区")
    parser.add_argument("--archive-root", type=Path, help="TrafficFlow root on CPU2, for discovery or archive output")
    parser.add_argument("--archive-id", help="version of a report snapshot on the archive root")
    parser.add_argument("--archive-status", type=Path, help="local JSON path for archive success or failure")
    parser.add_argument("--preprocess", choices=("raw", "row_l2"))
    parser.add_argument("--k", type=int)
    parser.add_argument("--selection-id", help="optional version for a selected classification")
    parser.add_argument("--two-frequency-report", type=Path)
    parser.add_argument("--gpu-parallel", type=int, choices=range(1, 5), help="default: 4 for four frequencies, 2 otherwise")
    parser.add_argument("--gpu-candidate", action="append", default=[], help="extra candidate, e.g. raw:7")
    parser.add_argument("--workers", type=int, help="CPU cluster workers; default: 24 for four frequencies, 4 otherwise")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cluster-seed-start", type=int, default=42)
    parser.add_argument("--cluster-seed-count", type=int, default=20)
    parser.add_argument("--min-class-fraction", type=float, default=0.01)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--gpu-replay", action="store_true")
    parser.add_argument("--gpu-wait", action="store_true", help="wait for free GPUs in a partial audit")
    parser.add_argument("--gpus", default="")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpu-lease-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--gpu-attempt-id", help=argparse.SUPPRESS)
    parser.add_argument("--recover-validation", action="store_true")
    parser.add_argument("--frequency")
    parser.add_argument("--gpu-windows", type=int, default=128)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args(argv)
    if (args.workers is not None and args.workers < 1) or args.threads < 1:
        raise SystemExit("--workers and --threads must be positive")
    if args.cluster_seed_count != 20 or args.cluster_seed_start != 42:
        raise SystemExit("this audit keeps KMeans seeds 42..61; change the constants together with the report rule")
    if not 0 < args.min_class_fraction < 0.5:
        raise SystemExit("--min-class-fraction must sit between 0 and 0.5")
    if not 1 <= args.gpu_windows <= 128:
        raise SystemExit("--gpu-windows must be between 1 and 128")
    return args


def _apply_threads(threads: int) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
        os.environ[name] = str(int(threads))


def _frequencies(text: str) -> list[str]:
    allowed = ("30min", "1h", "2h", "day")
    items = [part.strip() for part in str(text).split(",") if part.strip()]
    unknown = [item for item in items if item not in allowed]
    if not items or unknown or len(items) != len(set(items)):
        raise SystemExit(f"--frequencies must be a unique subset of {','.join(allowed)}")
    return [item for item in allowed if item in set(items)]


def _overrides(values: list[str], *, primary: bool) -> dict:
    parsed = {}
    names = {"e", "nid_ffn96", "nid_ffn64"}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"expected name=path, got {value}")
        key, raw_path = value.split("=", 1)
        path = Path(raw_path).expanduser().resolve()
        if primary:
            if key not in {"30min", "1h", "2h", "day"}:
                raise SystemExit(f"--run frequency must be 30min, 1h, 2h, or day, got {key}")
            if key in parsed:
                raise SystemExit(f"duplicate override: {key}")
            parsed[key] = path
            continue
        if ":" not in key:
            raise SystemExit(f"--reference must look like e:30min={path}")
        name, frequency = key.split(":", 1)
        if name not in names or frequency not in {"30min", "1h", "2h", "day"}:
            raise SystemExit(f"unknown reference {key}")
        if (name, frequency) in parsed:
            raise SystemExit(f"duplicate override: {key}")
        parsed[(name, frequency)] = path
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
