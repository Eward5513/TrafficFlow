"""Verify scientific evidence, seal originals and commit only local reports."""

from __future__ import annotations

import argparse
import json
from experiment_delivery import deliver, accepted
from pathlib import Path

from analysis.mstt_time_decomposition.common import FREQS, GROUPS, write_json

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    _require(ops)
    report = ops / "audit/report/REPORT.md"
    if not report.is_file():
        raise SystemExit("report is missing")
    if "blob/" in report.read_text(encoding="utf-8"):
        raise SystemExit("report contains a commit link before the commit exists")
    try:
        item = deliver(ops / "audit", ROOT / "analysis/mstt_time_decomposition",
                       batch=ops.name, commit=True, reports=["report/REPORT.md"])
        if not accepted(item, committed=True):
            raise RuntimeError("local delivery incomplete")
    except Exception as exc:
        write_json(ops / "STATUS", {"status": "delivery_pending", "reason": str(exc)})
        raise
    write_json(ops / "FINAL.json", {"status": "delivered_local", "delivery": item})
    write_json(ops / "STATUS", {"status": "delivered_local", "commit": item["commit"]})
    return 0


def _load_marker(path: Path) -> dict | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return body if isinstance(body, dict) else None


def _require(ops: Path) -> None:
    from MSTT.queue_logic import publish_evidence_ok

    markers = {}
    identity = _load_marker(ops / "audit" / "markers" / "identity.json")
    if identity:
        markers["identity"] = identity
    for group in ("Control", *GROUPS):
        for frequency in FREQS:
            for kind in ("light", "decompose"):
                body = _load_marker(ops / "audit" / "markers" / f"{kind}_{group}_{frequency}.json")
                if body:
                    markers[f"{kind}|{group}|{frequency}"] = body
    selection_path = ops / "audit" / "selection.json"
    selection = _load_marker(selection_path)
    if selection:
        for group in selection.get("groups") or []:
            for frequency in FREQS:
                body = _load_marker(ops / "audit" / "markers" / f"deep_{group}_{frequency}.json")
                if body:
                    markers[f"deep|{group}|{frequency}"] = body
    report = _load_marker(ops / "audit" / "markers" / "report.json")
    if report:
        markers["report"] = report
    ok, reason = publish_evidence_ok(markers, selection)
    if not ok:
        raise SystemExit(f"publish refused: {reason}")
    report = ops / "audit/report/REPORT.md"
    if not report.is_file():
        raise SystemExit("publish refused: REPORT.md is missing")
    text = report.read_text(encoding="utf-8")
    if "blob/" in text or "## 深度替换" not in text or "## 表的成分" not in text:
        raise SystemExit("publish refused: REPORT.md is missing required sections")


if __name__ == "__main__":
    raise SystemExit(main())
