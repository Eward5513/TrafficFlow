"""One offline task of the staged NID -> TID audit: road, road_replace, week, or frozen.

CPU stages (`road`, `week`) hide every GPU. GPU stages need `--device cuda:0` under the scheduler-selected card.
A finished stage writes `markers/<stage>_<frequency>.done.json` with `status: complete`; a rerun with the same
checkpoint hash returns immediately.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

STAGES = ("road", "road_replace", "week", "frozen")
CPU_STAGES = ("road", "week")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--a-run-dir", default="")
    parser.add_argument("--b-run-dir", default="")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.stage in CPU_STAGES:
        from analysis.mstt_staged_nid_tid_d80_ffn160.common import force_cpu_environment

        force_cpu_environment(threads=4)
        args.device = "cpu"
    from analysis.mstt_staged_nid_tid_d80_ffn160 import common

    if args.frequency not in common.FREQUENCIES:
        raise SystemExit(f"unknown frequency {args.frequency}")
    root = Path(args.output_root) if args.output_root else common.audit_data_root()
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    a_dir = Path(args.a_run_dir) if args.a_run_dir else None
    b_dir = Path(args.b_run_dir) if args.b_run_dir else None
    try:
        if args.stage == "road":
            from analysis.mstt_staged_nid_tid_d80_ffn160 import road_task

            _need(a_dir, "A")
            result = road_task.run(args.frequency, a_dir, b_dir, root)
            hashed = a_dir
        elif args.stage == "road_replace":
            from analysis.mstt_staged_nid_tid_d80_ffn160 import road_replace_task

            _need(a_dir, "A")
            result = road_replace_task.run(args.frequency, a_dir, root, args.device)
            hashed = a_dir
        elif args.stage == "week":
            from analysis.mstt_staged_nid_tid_d80_ffn160 import week_task

            _need(b_dir, "B")
            result = week_task.run(args.frequency, b_dir, root)
            hashed = b_dir
        else:
            from analysis.mstt_staged_nid_tid_d80_ffn160 import frozen_task

            _need(b_dir, "B")
            result = frozen_task.run(args.frequency, b_dir, root, args.device)
            hashed = b_dir
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    common.atomic_json(root / "markers" / f"{args.stage}_{args.frequency}.done.json", {
        "status": "complete", "stage": args.stage, "frequency": args.frequency, "result": result,
        "checkpoint_sha256": common.file_sha256(hashed / "best_checkpoint.pt"), "run_dir": hashed.as_posix(),
        "seconds": time.time() - started, "device": args.device,
    })
    print(f"[staged-audit] {args.stage} {args.frequency} complete in {time.time() - started:.0f}s", flush=True)
    return 0


def _need(path: Path | None, name: str) -> None:
    if path is None or not (path / "best_checkpoint.pt").is_file():
        raise SystemExit(f"stage {name} run directory with best_checkpoint.pt is required, got {path}")


if __name__ == "__main__":
    sys.exit(main())
