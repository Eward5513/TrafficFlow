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

from MSTT.run_contract import assess_run, read_object  # noqa: E402


def _temp_tasks() -> Path:
    from task_runtime import tasks_root

    return tasks_root()


def _locate_run(run_dir: Path) -> Path:
    """Use an explicit temp run directly; resolve official paths to the same result."""
    from data_root import canonical_suffix, output_root, resolve_role_path

    raw = Path(run_dir).expanduser()
    temp_tasks = _temp_tasks()
    resolved = raw.resolve()
    if resolved.is_relative_to(temp_tasks.resolve()) and resolved.exists():
        return resolved
    if raw.is_absolute():
        found = canonical_suffix(raw)
        if found is not None and found[0] == "output":
            official = resolve_role_path(found[1], role="output", parameter="--run-dir")
            if official.exists():
                return official
            if temp_tasks.is_dir():
                for child in temp_tasks.iterdir():
                    candidate = child / found[1]
                    if candidate.exists():
                        return candidate
            return official
    official_root = output_root().resolve()
    if (resolved == official_root or official_root in resolved.parents) and resolved.exists():
        return resolved
    return resolved


def finish_run(run_dir: Path, *, device: str | None = None) -> dict:
    """Return the structured outcome. Raises SystemExit when the run cannot be completed."""
    from experiment_delivery import register_training
    from task_runtime import publish_result, validate_task_id

    run_dir = _locate_run(Path(run_dir))
    verdict = assess_run(run_dir)
    config = read_object(run_dir / "resolved_config.json")
    if config.get("use_class_time_embedding"):
        from MSTT.class_time_data import snapshot_binding, verify_binding

        _, _, source = verify_binding(config, config["task"], config["penetration"])
        if verdict["phase"] == "finish" and _temp_tasks().resolve() in run_dir.resolve().parents:
            snapshot_binding(config, source, run_dir)
    phase = verdict["phase"]
    temp_tasks = _temp_tasks()
    in_temp = temp_tasks.exists() and temp_tasks.resolve() in run_dir.resolve().parents
    if phase == "complete":
        if not in_temp:
            register_training(run_dir)
            return {"run_dir": run_dir.as_posix(), "status": "already_complete", "stages": verdict["stages"]}
        task_id = validate_task_id(run_dir.resolve().relative_to(temp_tasks.resolve()).parts[0])
        rel = run_dir.resolve().relative_to((temp_tasks / task_id).resolve())
        from MSTT.train import _mstt_contract

        published = publish_result(task_id, rel, contract=_mstt_contract)
        return {"run_dir": published.as_posix(), "status": "published", "stages": verdict["stages"]}
    if phase != "finish":
        raise SystemExit(f"{run_dir.name}: cannot finish from phase {phase}: {verdict.get('reason')}")
    from MSTT.trainer import finalize_run

    finished = finalize_run(run_dir, device=device)
    if in_temp:
        task_id = validate_task_id(run_dir.resolve().relative_to(temp_tasks.resolve()).parts[0])
        rel = run_dir.resolve().relative_to((temp_tasks / task_id).resolve())
        from MSTT.train import _mstt_contract

        published = publish_result(task_id, rel, contract=_mstt_contract)
        finished["run_dir"] = published.as_posix()
        finished["status"] = "published"
    else:
        register_training(run_dir)
    return finished


def main(argv: list[str] | None = None) -> int:
    from MSTT.utils.threads import apply_thread_cap

    apply_thread_cap()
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
