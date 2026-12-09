"""Replay one finished run and write seed-equal physical metrics plus strata.

The replay uses the mapped window cache and the chunked metric path. Archived
inflow MAE is the reconciliation target, with the existing 1e-3 absolute tolerance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.mstt_time_decomposition.common import done, sha256_file, write_json

SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("validation", "test")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops, run_dir = Path(args.ops), Path(args.run_dir)
    if light_ready(ops, args.group, args.frequency):
        return 0
    checkpoint = run_dir / "best_checkpoint.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"missing {checkpoint}")
    from MSTT.trainer import TaskRun, load_checkpoint

    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    from data_root import bind_runtime_config

    bind_runtime_config(config)
    config["window_storage"] = "mapped"
    config["chunked_eval"] = True
    config["device"] = "cuda:0" if _cuda() else "cpu"
    run = TaskRun(config, task=config["task"], rate=config["penetration"], output_root=config["output_root"], splits=("validation",))
    checkpoint_sha = sha256_file(checkpoint)
    run.capture_predictions = True
    run.capture_role = "inflow"
    run.capture_sha = checkpoint_sha
    run.capture_root = ops / "audit" / "predictions" / f"{args.group}_{args.frequency}"
    model = run.build_model()
    payload = load_checkpoint(checkpoint, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    results = {}
    listed = []
    for split in SPLITS:
        metrics, packed = run.evaluate(model, split)
        results[split] = {key: value for key, value in metrics.items() if isinstance(value, (int, float))}
        listed.extend(capture_files(packed, split=split, root=run.capture_root, checkpoint_sha=checkpoint_sha))
        archived = run_dir / f"{split}_sampling_metrics.json"
        if archived.is_file() and "inflow_mae" in results[split]:
            previous = json.loads(archived.read_text(encoding="utf-8"))["mean"]["inflow_mae"]
            gap = abs(float(results[split]["inflow_mae"]) - float(previous))
            results[split]["archived_inflow_mae"] = float(previous)
            results[split]["archive_gap"] = gap
            if gap > 1e-3:
                raise SystemExit(f"{split} inflow MAE gap {gap} exceeds 1e-3")
    summary = {
        "group": args.group, "frequency": args.frequency, "run_id": config.get("run_id"),
        "checkpoint_sha256": checkpoint_sha, "metrics": results,
        "strata": consume_captures(listed, checkpoint_sha=checkpoint_sha),
    }
    commit_light(ops, args.group, args.frequency, summary)
    return 0


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def commit_light(ops: Path, group: str, frequency: str, summary: dict) -> None:
    strata = summary.get("strata") or {}
    files = int(strata.get("files") or 0)
    rows = strata.get("rows") or []
    if files != 10 or len(rows) != 10:
        raise SystemExit(f"light {group} {frequency} has {files} captures, expected 10")
    write_json(Path(ops) / "audit" / "light" / f"{group}_{frequency}.json", summary)
    done(ops, "light", group, frequency, {
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "files": files,
    })


def light_ready(ops: Path, group: str, frequency: str) -> bool:
    marker = Path(ops) / "audit" / "markers" / f"light_{group}_{frequency}.json"
    body_path = Path(ops) / "audit" / "light" / f"{group}_{frequency}.json"
    if not marker.is_file() or not body_path.is_file():
        return False
    try:
        marker_body = json.loads(marker.read_text(encoding="utf-8"))
        body = json.loads(body_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    strata = body.get("strata") or {}
    return (
        marker_body.get("status") == "completed"
        and int(marker_body.get("files") or 0) == 10
        and int(strata.get("files") or 0) == 10
        and len(strata.get("rows") or []) == 10
    )


def _split_seed(path: Path) -> tuple[str, int]:
    seed_name = path.parent.name
    if not seed_name.startswith("seed_") or not seed_name[5:].isdigit():
        raise SystemExit(f"light capture path has no seed: {path}")
    return path.parent.parent.name, int(seed_name[5:])


def capture_files(packed: dict, *, split: str, root: Path, checkpoint_sha: str) -> list[Path]:
    """Paths evaluate() wrote for one split, checked against capture_path()."""
    from MSTT.prediction_archive import capture_path

    predictions = packed.get("sampling_predictions") if isinstance(packed, dict) else None
    if not isinstance(predictions, dict):
        raise SystemExit(f"light capture missing: {split} seed {SEEDS[0]}")
    found = []
    for seed in SEEDS:
        body = predictions.get(str(seed))
        if not isinstance(body, dict) or not body.get("prediction_file"):
            raise SystemExit(f"light capture missing: {split} seed {seed}")
        expected = capture_path(root, "inflow", checkpoint_sha, split, seed)
        got = Path(str(body["prediction_file"]))
        if got.resolve() != expected.resolve():
            raise SystemExit(f"{split} seed {seed} capture path {got} != {expected}")
        found.append(got)
    return found


def consume_captures(paths: list[Path], *, checkpoint_sha: str) -> dict:
    """Read every listed capture. A missing or mismatched file names its split and seed."""
    from MSTT.prediction_archive import ArchiveError, verify_npz

    rows = []
    for path in paths:
        path = Path(path)
        split, seed = _split_seed(path)
        identity_path = path.with_suffix(".identity.json")
        if not path.is_file() or path.stat().st_size == 0 or not identity_path.is_file():
            raise SystemExit(f"light capture missing: {split} seed {seed}")
        try:
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{split} seed {seed} capture identity is unreadable") from exc
        if str(identity.get("checkpoint_sha256")) != str(checkpoint_sha):
            raise SystemExit(
                f"{split} seed {seed} capture belongs to checkpoint {identity.get('checkpoint_sha256')}, not {checkpoint_sha}"
            )
        if int(identity.get("seed")) != int(seed) or str(identity.get("split")) != str(split):
            raise SystemExit(f"{split} seed {seed} capture identity is {identity.get('split')} seed {identity.get('seed')}")
        try:
            verify_npz(path, seed=seed, count=int(identity["sample_count"]))
        except ArchiveError as exc:
            raise SystemExit(f"{split} seed {seed} capture is invalid: {exc}") from exc
        with np.load(path) as handle:
            pred = handle["pred_raw"]
            true = handle["y_raw"]
            slot = np.asarray(handle["target_slot"]).reshape(-1)
        inflow = np.abs(pred[..., 0] - true[..., 0]).reshape(pred.shape[0], -1)
        if slot.shape[0] != inflow.shape[0]:
            raise SystemExit(f"{split} seed {seed} target_slot does not match the inflow rows")
        boundary = (slot % 12) <= 1
        morning = (slot // 12 >= 7) & (slot // 12 < 9)
        evening = (slot // 12 >= 17) & (slot // 12 < 19)
        rows.append({
            "file": path.as_posix(), "split": split, "seed": int(seed), "count": int(inflow.size),
            "inflow_abs": float(inflow.sum()), "true_abs": float(np.abs(true[..., 0]).sum()),
            "boundary_abs": float(inflow[boundary].sum()),
            "morning_abs": float(inflow[morning].sum()),
            "evening_abs": float(inflow[evening].sum()),
        })
    if len(rows) != len(SEEDS) * len(SPLITS):
        raise SystemExit(f"light expected {len(SEEDS) * len(SPLITS)} captures, read {len(rows)}")
    return {"files": len(rows), "rows": rows, "row_count": len(rows)}


if __name__ == "__main__":
    raise SystemExit(main())
