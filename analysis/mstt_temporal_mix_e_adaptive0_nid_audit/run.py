"""Run the Adaptive0 NID audit. Importing this module does not start it.

CPU, from the repository root, after the 30min and 1h runs are published::

    python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \\
        --audit-id gpu2-adaptive0-nid-30min-1h \\
        --frequencies 30min,1h \\
        --workers 4 --threads 4

Optional GPU replay, only after that CPU run, on free cards::

    python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \\
        --stage gpu \\
        --audit-id gpu2-adaptive0-nid-30min-1h \\
        --frequencies 30min,1h \\
        --gpus 0,1 --gpu-wait

``--gpu-replay`` on the CPU command starts the GPU stage in a new process
after the CPU report exists. It does not change the published labels.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    _apply_threads(args.threads)
    args.frequencies = _frequencies(args.frequencies)
    args.primary_overrides = _overrides(args.run, primary=True)
    args.reference_overrides = _overrides(args.reference, primary=False)
    if not args.audit_id:
        args.audit_id = "gpu2-adaptive0-nid-" + "-".join(args.frequencies)
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import cache_root, report_root

    args.cache = Path(args.resolved_cache) if args.resolved_cache else cache_root(args.audit_id, args.cache_dir)
    args.report = Path(args.resolved_report) if args.resolved_report else report_root(args.audit_id)
    if args.stage == "report":
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.report import write_report

        write_report(args.report)
        print(f"[adaptive0-nid] report {args.report}", flush=True)
        return 0
    if args.stage == "gpu":
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.gpu_replay import schedule

        return schedule(args)
    if args.stage == "gpu-frequency":
        if args.frequency is None or args.gpu is None:
            raise SystemExit("gpu-frequency requires --frequency and --gpu")
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.gpu_replay import run_frequency

        return run_frequency(args)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.pipeline import run_cpu

    code = run_cpu(args)
    print(f"[adaptive0-nid] cpu exit {code} report {args.report}", flush=True)
    if code == 0 and args.gpu_replay:
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        command = [
            sys.executable, "-m", "analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run",
            "--stage", "gpu",
            "--audit-id", args.audit_id,
            "--frequencies", ",".join(args.frequencies),
            "--resolved-cache", str(args.cache),
            "--resolved-report", str(args.report),
            "--gpu-windows", str(args.gpu_windows),
            "--poll-seconds", str(args.poll_seconds),
            "--threads", str(args.threads),
        ]
        if args.gpus:
            command.extend(["--gpus", args.gpus])
        if args.gpu_wait:
            command.append("--gpu-wait")
        return subprocess.call(command, env=env)
    return code


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Adaptive0 NID16 road classes. CPU by default.")
    parser.add_argument("--audit-id", default="")
    parser.add_argument("--frequencies", default="30min,1h")
    parser.add_argument("--stage", choices=("cpu", "gpu", "gpu-frequency", "report"), default="cpu")
    parser.add_argument("--run", action="append", default=[], help="frequency=/published/run/dir")
    parser.add_argument("--reference", action="append", default=[], help="e|nid_ffn96|nid_ffn64:frequency=/published/run/dir")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--resolved-cache", default="")
    parser.add_argument("--resolved-report", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cluster-seed-start", type=int, default=42)
    parser.add_argument("--cluster-seed-count", type=int, default=20)
    parser.add_argument("--min-class-fraction", type=float, default=0.01)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--gpu-replay", action="store_true")
    parser.add_argument("--gpu-wait", action="store_true")
    parser.add_argument("--gpus", default="")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--frequency")
    parser.add_argument("--gpu-windows", type=int, default=128)
    parser.add_argument("--poll-seconds", type=int, default=20)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.threads < 1:
        raise SystemExit("--workers and --threads must be positive")
    if args.cluster_seed_count != 20 or args.cluster_seed_start != 42:
        raise SystemExit("this audit keeps KMeans seeds 42..61; change the constants together with the report rule")
    if not 0 < args.min_class_fraction < 0.5:
        raise SystemExit("--min-class-fraction must sit between 0 and 0.5")
    if args.gpu_windows < 1:
        raise SystemExit("--gpu-windows must be positive")
    return args


def _apply_threads(threads: int) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
        os.environ[name] = str(int(threads))


def _frequencies(text: str) -> list[str]:
    allowed = ("30min", "1h", "2h", "day")
    items = [part.strip() for part in str(text).split(",") if part.strip()]
    unknown = [item for item in items if item not in allowed]
    if unknown or len(items) != len(set(items)):
        raise SystemExit(f"--frequencies must be a unique subset of {','.join(allowed)}")
    return [item for item in allowed if item in set(items)]


def _overrides(values: list[str], *, primary: bool) -> dict:
    parsed = {}
    names = {"e", "nid_ffn96", "nid_ffn64"}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"expected name=path, got {value}")
        key, raw_path = value.split("=", 1)
        path = Path(raw_path).expanduser()
        if not path.is_dir():
            raise SystemExit(f"run directory does not exist: {path}")
        if primary:
            if key not in {"30min", "1h", "2h", "day"}:
                raise SystemExit(f"--run frequency must be 30min, 1h, 2h, or day, got {key}")
            parsed[key] = path
            continue
        if ":" not in key:
            raise SystemExit(f"--reference must look like e:30min={path}")
        name, frequency = key.split(":", 1)
        if name not in names or frequency not in {"30min", "1h", "2h", "day"}:
            raise SystemExit(f"unknown reference {key}")
        parsed[(name, frequency)] = path
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
