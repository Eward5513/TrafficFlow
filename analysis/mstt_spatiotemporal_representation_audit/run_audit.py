"""Entry point for the spatiotemporal representation audit.

``static`` reads checkpoints and writes probe tables. ``report`` rewrites
REPORT.md from those tables. Hidden-state, attention, and frozen-intervention
stages have their own entry points and are not implied by ``static``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_spatiotemporal_representation_audit.common import OUT, write_json  # noqa: E402


def _manifest(stage: str) -> None:
    status_path = OUT / "task_status.csv"
    payload = {
        "stage_requested": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "output_dir": OUT.as_posix(),
        "cache_dir": "xuancheng26/training_results_3s/audits/mstt_spatiotemporal_representation_audit",
        "stages": {
            "static": "reads checkpoint tables only",
            "report": "writes REPORT.md from CSV outputs",
            "hidden": "forward hidden-state decomposition; separate entry",
            "attention": "temporal and sampled spatial attention; separate entry",
            "intervention": "frozen validation interventions; separate entry",
        },
    }
    if status_path.is_file():
        payload["task_status"] = status_path.as_posix()
    write_json(OUT / "manifest.json", payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("static", "report", "all"), default="static")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.stage in {"static", "all"}:
        from analysis.mstt_spatiotemporal_representation_audit.static_stage import run_static

        results = run_static(force=args.force, workers=args.workers)
        failed = [row for row in results if row.get("status") == "error"]
        print(f"static finished: {len(results) - len(failed)} ok, {len(failed)} failed", flush=True)
        for row in failed:
            print(row.get("error"), flush=True)
    if args.stage in {"report", "all"}:
        from analysis.mstt_spatiotemporal_representation_audit.report import write_report

        write_report()
    _manifest(args.stage)
    qc_path = OUT / "qc.json"
    if not qc_path.is_file():
        qc_path.write_text(json.dumps({"status": "partial"}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
