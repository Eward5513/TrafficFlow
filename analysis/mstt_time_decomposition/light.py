"""Replay one finished run and write seed-equal physical metrics plus strata.

The replay uses the mapped window cache and the chunked metric path. Archived
inflow MAE is the reconciliation target, with the existing 1e-3 absolute tolerance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.mstt_time_decomposition.common import already, done, sha256_file, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops, run_dir = Path(args.ops), Path(args.run_dir)
    if already(ops, "light", args.group, args.frequency):
        return 0
    checkpoint = run_dir / "best_checkpoint.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"missing {checkpoint}")
    from MSTT.trainer import TaskRun, load_checkpoint

    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    config["window_storage"] = "mapped"
    config["chunked_eval"] = True
    config["device"] = "cuda:0" if _cuda() else "cpu"
    run = TaskRun(config, task=config["task"], rate=config["penetration"], output_root=config["output_root"], splits=("validation",))
    run.capture_predictions = True
    run.capture_root = ops / "audit" / "predictions" / f"{args.group}_{args.frequency}"
    model = run.build_model()
    payload = load_checkpoint(checkpoint, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    results = {}
    for split in ("validation", "test"):
        metrics, _packed = run.evaluate(model, split)
        results[split] = {key: value for key, value in metrics.items() if isinstance(value, (int, float))}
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
        "checkpoint_sha256": sha256_file(checkpoint), "metrics": results,
        "strata": _strata(run.capture_root),
    }
    write_json(ops / "audit" / "light" / f"{args.group}_{args.frequency}.json", summary)
    done(ops, "light", args.group, args.frequency, {"checkpoint_sha256": summary["checkpoint_sha256"]})
    return 0


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def _strata(root: Path) -> dict:
    """Paired-ready sums from this run's own predictions. Deltas are computed later against Control."""
    rows = []
    for path in sorted(root.glob("*/*/validation.npz")) + sorted(root.glob("*/*/test.npz")):
        with np.load(path) as handle:
            pred = handle["pred_raw"]
            true = handle["y_raw"]
            slot = handle["target_slot"].reshape(-1)
        inflow = np.abs(pred[..., 0] - true[..., 0]).reshape(pred.shape[0], -1)
        if slot.shape[0] != inflow.shape[0]:
            continue
        boundary = (slot % 12) <= 1
        morning = (slot // 12 >= 7) & (slot // 12 < 9)
        evening = (slot // 12 >= 17) & (slot // 12 < 19)
        rows.append({
            "file": path.as_posix(), "count": int(inflow.size),
            "inflow_abs": float(inflow.sum()), "true_abs": float(np.abs(true[..., 0]).sum()),
            "boundary_abs": float(inflow[boundary].sum()),
            "morning_abs": float(inflow[morning].sum()),
            "evening_abs": float(inflow[evening].sum()),
        })
    return {"files": len(rows), "rows": rows[:8], "row_count": len(rows)}


if __name__ == "__main__":
    raise SystemExit(main())
