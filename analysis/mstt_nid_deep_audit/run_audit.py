"""CPU-only NID audit entry point.

Stages are independent. ``static`` reads checkpoints and writes probe tables.
``report`` rebuilds REPORT.md from those tables. Frozen intervention is a
separate stage and is not started by ``static``.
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

from analysis.mstt_nid_deep_audit.common import OUT, inventory, write_csv  # noqa: E402


def _write_inventory() -> None:
    rows = inventory()
    write_csv(OUT / "run_status.csv", rows)
    write_csv(OUT / "checkpoint_inventory.csv", rows)
    completed = sum(row.get("status") == "completed" for row in rows)
    manifest = {
        "completed_rows": completed,
        "rows": len(rows),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stages": ["static", "report"],
        "intervention": "not_run",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MSTT node-id embeddings on CPU.")
    parser.add_argument("--stage", choices=("static", "report", "all"), default="all")
    args = parser.parse_args()
    _write_inventory()
    if args.stage in {"static", "all"}:
        from analysis.mstt_nid_deep_audit.static_stage import run_static

        run_static()
    if args.stage in {"report", "all"}:
        from analysis.mstt_nid_deep_audit.report import write_report

        write_report()


if __name__ == "__main__":
    main()
