"""Complete the final artifacts of a run whose training has already stopped.

The contract is ``MSTT/run_contract.py``. This entry point fills only what is missing: it installs
same-weight captures on CPU, evaluates a role whose metrics or archives are absent, rebuilds
``checkpoint_comparison.json``, reuses ``replay_level4`` for monitoring, and writes acceptance last.
No epoch runs. A run that already passes is left untouched, so the command is safe to repeat.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from MSTT.run_contract import assess_run  # noqa: E402


def finish_run(run_dir: Path, *, device: str | None = None) -> dict:
    """Return the structured outcome. Raises SystemExit when the run cannot be completed."""
    run_dir = Path(run_dir)
    verdict = assess_run(run_dir)
    phase = verdict["phase"]
    if phase == "complete":
        return {"run_dir": run_dir.as_posix(), "status": "already_complete", "stages": verdict["stages"]}
    if phase != "finish":
        raise SystemExit(f"{run_dir.name}: cannot finish from phase {phase}: {verdict.get('reason')}")
    from MSTT.trainer import finalize_run

    return finalize_run(run_dir, device=device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Complete the missing final artifacts of a stopped MSTT run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default=None, help="device for any missing evaluation or replay")
    parser.add_argument("--check", action="store_true", help="print the assessment and exit")
    args = parser.parse_args(argv)
    if args.check:
        print(json.dumps(assess_run(Path(args.run_dir)), indent=2, sort_keys=True, default=str))
        return 0
    result = finish_run(Path(args.run_dir), device=args.device)
    print(json.dumps(result, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
