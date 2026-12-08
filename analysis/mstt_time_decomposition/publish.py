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
            sha, branch = _publish()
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


def _require(ops: Path) -> None:
    missing = []
    for group in ("Control", *GROUPS):
        for frequency in FREQS:
            for kind in ("light", "decompose"):
                path = ops / "audit" / "markers" / f"{kind}_{group}_{frequency}.json"
                if not path.is_file():
                    missing.append(path.name)
    selection = ops / "audit" / "selection.json"
    if not selection.is_file():
        missing.append("selection.json")
    else:
        groups = json.loads(selection.read_text(encoding="utf-8")).get("groups") or []
        for group in groups:
            for frequency in FREQS:
                path = ops / "audit" / "markers" / f"deep_{group}_{frequency}.json"
                if not path.is_file():
                    missing.append(path.name)
    report = ROOT / "analysis/mstt_time_decomposition/report/REPORT.md"
    if not report.is_file():
        missing.append("REPORT.md")
    if missing:
        raise SystemExit("publish refused, missing " + ", ".join(missing[:12]))


def _publish() -> tuple[str, str]:
    _git(["fetch", "origin"])
    _git(["add", "--", *WHITELIST])
    _git(["commit", "--only", "-m", "MSTT time decomposition: training recovery, audits, and the Chinese report.", "--", *WHITELIST])
    sha = _git(["rev-parse", "HEAD"])
    try:
        _git(["push", "origin", f"HEAD:main"])
        branch = "main"
    except subprocess.CalledProcessError:
        branch = f"mstt-time-decomposition-{sha[:12]}"
        _git(["push", "-u", "origin", f"HEAD:refs/heads/{branch}"])
    remote = _git(["ls-remote", "origin", f"refs/heads/{branch}"])
    if sha not in remote:
        raise subprocess.CalledProcessError(1, ["ls-remote"])
    shown = _git(["ls-tree", "-r", "--name-only", sha, "analysis/mstt_time_decomposition/report/REPORT.md"])
    if "REPORT.md" not in shown:
        raise subprocess.CalledProcessError(1, ["ls-tree"])
    return sha, branch


def _git(args: list[str]) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
