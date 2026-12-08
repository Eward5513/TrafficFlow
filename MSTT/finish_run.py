"""Finish the per-seed archives for a run whose training has already stopped.

Same-weight captures are installed when all ten files name the best checkpoint.
Otherwise the best weights are replayed. This module does not run an epoch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from MSTT.prediction_archive import ARCHIVE_PROTOCOL, monitor_archives_ok, plan_finish  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return body if isinstance(body, dict) else {}


def _seeds(meta: dict, config: dict) -> list[int]:
    raw = meta.get("evaluation_sampling_seeds") or config.get("evaluation_sampling_seeds") or [42, 43, 44, 45, 46]
    return [int(item) for item in raw]


def _counts(meta: dict) -> dict[str, int] | None:
    raw = meta.get("sample_counts")
    if isinstance(raw, dict) and "validation" in raw and "test" in raw:
        return {"validation": int(raw["validation"]), "test": int(raw["test"])}
    return None


def _accept(run_dir: Path, checkpoint_sha: str, seeds: list[int], counts: dict[str, int] | None) -> None:
    from reimplementation.common.utils.atomic_io import atomic_write_json

    meta_path = run_dir / "run_metadata.json"
    meta = _object(meta_path)
    meta["status"] = "completed"
    meta["archive_protocol"] = ARCHIVE_PROTOCOL
    if counts is not None:
        meta["sample_counts"] = counts
    atomic_write_json(meta_path, meta)
    atomic_write_json(run_dir / "archive_acceptance.json", {
        "status": "ok",
        "protocol": ARCHIVE_PROTOCOL,
        "checkpoint_sha256": checkpoint_sha,
        "seeds": seeds,
    })


def _install(run_dir: Path, captures: list[str], checkpoint_sha: str) -> None:
    from MSTT.prediction_archive import install_capture

    for raw in captures:
        source = Path(raw)
        identity = json.loads(source.with_suffix(".identity.json").read_text(encoding="utf-8"))
        split = str(identity["split"])
        seed = int(identity["seed"])
        install_capture(
            source,
            run_dir / "predictions" / f"seed_{seed}" / f"{split}.npz",
            seed=seed, checkpoint_sha=checkpoint_sha, split=split,
        )


def finish_run(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    best = run_dir / "best_checkpoint.pt"
    if not best.is_file() or best.stat().st_size == 0:
        raise SystemExit(f"missing {best}")
    checkpoint_sha = _sha256(best)
    meta = _object(run_dir / "run_metadata.json")
    config = _object(run_dir / "resolved_config.json")
    seeds = _seeds(meta, config)
    counts = _counts(meta)
    ok, reason = monitor_archives_ok(run_dir, seeds=seeds, checkpoint_sha=checkpoint_sha, counts=counts)
    if ok:
        _accept(run_dir, checkpoint_sha, seeds, counts)
        return
    plan = plan_finish(
        run_dir, seeds=seeds, counts=counts, checkpoint_sha=checkpoint_sha, require_monitor=True,
    )
    if plan["action"] in {"accept_verified", "accept_historical"}:
        _accept(run_dir, checkpoint_sha, seeds, counts)
        return
    if plan["action"] == "install_capture":
        _install(run_dir, list(plan["captures"]), checkpoint_sha)
        ok, reason = monitor_archives_ok(run_dir, seeds=seeds, checkpoint_sha=checkpoint_sha, counts=counts)
        if not ok:
            raise SystemExit(reason)
        _accept(run_dir, checkpoint_sha, seeds, counts)
        return
    if plan["action"] == "replay_from_best":
        from MSTT.trainer import archive_best_checkpoint

        archive_best_checkpoint(run_dir)
        return
    raise SystemExit(str(plan.get("reason") or reason or "cannot finish"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install or replay MSTT best-checkpoint archives.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    finish_run(Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
