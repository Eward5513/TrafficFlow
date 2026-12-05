"""One audit stage for one frequency (CPU, or a free GPU the scheduler assigned). The scheduler calls this after the training closes.

    python -m analysis.mstt_id_joint_audit.run_task --stage {static|screen|full|test} --frequency F \
        --run-dir DIR --output-root AUDIT_DATA --device cpu|cuda:0

A stage writes ``markers/<stage>_<frequency>.done.json`` only when it completed for this checkpoint; the
scheduler uses it to skip finished stages, and a stage that was interrupted resumes from its ledger.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("static", "screen", "full", "test"), required=True)
    parser.add_argument("--frequency", choices=("30min", "1h", "2h", "day"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.startswith("cuda"):
        raise SystemExit("--device must be cpu or cuda[:N]")

    from analysis.mstt_id_joint_audit import common

    if args.device == "cpu":
        common.force_cpu_environment(args.threads)
    from analysis.mstt_id_joint_audit import full_task, screen_task, static_task, test_task

    module = {"static": static_task, "screen": screen_task, "full": full_task, "test": test_task}[args.stage]
    checkpoint_hash = common.file_sha256(args.run_dir / "best_checkpoint.pt")
    marker = args.output_root / "markers" / f"{args.stage}_{args.frequency}.done.json"
    if common.marker_ok(args.output_root, args.stage, args.frequency, checkpoint_hash):
        print(f"[joint-audit] {args.stage}/{args.frequency} already complete for this checkpoint", flush=True)
        return 0
    started = time.time()
    result = module.run(args.frequency, args.run_dir, args.output_root, device=args.device)
    common.atomic_json(marker, {"status": "complete", "stage": args.stage, "frequency": args.frequency, "run_dir": args.run_dir.as_posix(),
                                "checkpoint_sha256": checkpoint_hash, "seconds": time.time() - started, "result": result,
                                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"[joint-audit] {args.stage}/{args.frequency} complete in {time.time() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
