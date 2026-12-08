"""Publish the report only after the audit markers are complete.

Other staged files, including the flow/stock audit, stay untouched. A rejected
fast-forward pushes a unique results branch instead of rewriting main.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from analysis.mstt_time_decomposition.common import FREQS, GROUPS, write_json

ROOT = Path(__file__).resolve().parents[2]
WHITELIST = [
    "MSTT/run_time_decomposition.py",
    "MSTT/data/mapped_windows.py",
    "MSTT/data/dataset.py",
    "MSTT/trainer.py",
    "MSTT/config.py",
    "MSTT/prediction_archive.py",
    "MSTT/queue_logic.py",
    "MSTT/run_contract.py",
    "MSTT/finish_run.py",
    "MSTT/utils/conservation_evaluation.py",
    "MSTT/configs/time_decomposition",
    "reimplementation/common/data/sampling_seeds.py",
    "analysis/mstt_time_decomposition",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    _require(ops)
    report = ROOT / "analysis/mstt_time_decomposition/report/REPORT.md"
    if not report.is_file():
        raise SystemExit("report is missing")
    if "blob/" in report.read_text(encoding="utf-8"):
        raise SystemExit("report contains a commit link before the commit exists")
    delay = 2
    for _attempt in range(6):
        try:
            sha, branch = _publish(ops)
            url = f"https://github.com/Eward5513/TrafficFlow/blob/{sha}/analysis/mstt_time_decomposition/report/REPORT.md"
            write_json(ops / "FINAL.json", {
                "status": "published", "sha": sha, "branch": branch, "url": url,
                "train_completed": 20, "control": 4, "light": 24,
            })
            write_json(ops / "STATUS", {"status": "published", "sha": sha, "url": url})
            return 0
        except subprocess.CalledProcessError:
            time.sleep(delay)
            delay = min(delay * 2, 120)
    write_json(ops / "STATUS", {"status": "publish_blocked", "reason": "git command failed"})
    return 1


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
    report = ROOT / "analysis/mstt_time_decomposition/report/REPORT.md"
    if not report.is_file():
        raise SystemExit("publish refused: REPORT.md is missing")
    text = report.read_text(encoding="utf-8")
    if "blob/" in text or "## 深度替换" not in text or "## 表的成分" not in text:
        raise SystemExit("publish refused: REPORT.md is missing required sections")


def _publish(ops: Path) -> tuple[str, str]:
    pending = ops / "publish_pending.json"
    if pending.is_file():
        body = json.loads(pending.read_text(encoding="utf-8"))
        sha = str(body["sha"])
        branch = str(body.get("branch") or "main")
        return sha, _push(sha, branch)
    _git(["fetch", "origin"])
    _git(["add", "--", *WHITELIST])
    commit = subprocess.run(
        ["git", "commit", "--only", "-m", "MSTT time decomposition: training recovery, audits, and the Chinese report.", "--", *WHITELIST],
        cwd=ROOT, capture_output=True, text=True,
    )
    from MSTT.queue_logic import publish_resume

    decision = publish_resume(None, commit.returncode == 0, commit.stdout + commit.stderr)
    if decision == "error":
        raise subprocess.CalledProcessError(commit.returncode, commit.args, commit.stdout, commit.stderr)
    sha = _git(["rev-parse", "HEAD"])
    branch = "main"
    pending.write_text(json.dumps({"sha": sha, "branch": branch}) + "\n", encoding="utf-8")
    return sha, _push(sha, branch)


def _push(sha: str, branch: str) -> str:
    try:
        _git(["push", "origin", f"{sha}:refs/heads/{branch}"])
        published = branch
    except subprocess.CalledProcessError:
        published = f"mstt-time-decomposition-{sha[:12]}"
        _git(["push", "origin", f"{sha}:refs/heads/{published}"])
    remote = _git(["ls-remote", "origin", f"refs/heads/{published}"])
    if sha not in remote:
        raise subprocess.CalledProcessError(1, ["ls-remote"])
    return published


def _git(args: list[str]) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
