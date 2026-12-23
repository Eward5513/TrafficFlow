"""Re-evaluate a finished fixed-backbone MSTT checkpoint on all five samplings.

Reports and per-seed predictions go under the run's reeval directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MSTT.config import TASKS, load_config, rate_tag, restore_saved_model_fields, with_legacy_defaults  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an MSTT checkpoint.")
    parser.add_argument("--run-dir", "--run_dir", dest="run_dir", type=Path, default=None)
    parser.add_argument("--task", choices=list(TASKS), default=None)
    parser.add_argument("--penetration", "--rate", dest="penetration", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", "--output_root", dest="output_root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["test"], choices=["validation", "test"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-predictions", "--save_predictions", dest="save_predictions", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> dict:
    from MSTT.utils.threads import apply_thread_cap

    apply_thread_cap()
    args = parse_args(argv)
    from MSTT.trainer import (
        TaskRun,
        assert_conservation_checkpoint,
        assert_model_checkpoint_matches,
        assert_road_class_checkpoint,
        assert_statistics_checkpoint,
        run_directory,
    )
    from reimplementation.common.errors import ReimplementationError
    from reimplementation.common.sampling_evaluation import save_sampling_outputs
    from MSTT.utils.conservation_evaluation import save_mstt_predictions
    from reimplementation.common.utils.atomic_io import atomic_write_json
    from reimplementation.common.utils.checkpoint import load_checkpoint

    run_dir = args.run_dir
    if run_dir is None:
        if args.task is None or args.penetration is None:
            raise SystemExit("pass --run-dir or both --task and --penetration")
        root = args.output_root or Path(load_config(None)["output_root"])
        run_dir = run_directory(root, rate_tag(args.penetration), args.task, args.seed, load_config(None))
    run_dir = Path(run_dir).resolve()
    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    from MSTT.flow_specialists.protocol import reserved
    if reserved(raw):
        raise SystemExit("use MSTT.run_timee_flow_specialists12 for the whole-batch test barrier")
    if raw.get("high703"):
        raise ReimplementationError("use MSTT.run_timee_high703 for sealed high-half evaluation")
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    if saved["task"] == "AFRStack2I":
        from MSTT.data.afr_stack import restore
        restore(config, saved)
    # Nested model_config is the built model. Every MSTTConfig field is restored
    # from it. A top-level value that disagrees with that nested field is an error.
    try:
        restore_saved_model_fields(config, raw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.device is not None:
        config["device"] = args.device
    from data_root import parse_canonical_run
    identity = parse_canonical_run(run_dir)
    config.update({key: value for key, value in identity.items() if value})
    output_root = identity.get("results_root") or run_dir.parents[2]
    run = TaskRun(config, task=saved["task"], rate=saved["penetration"], output_root=Path(output_root), splits=tuple(args.splits))
    # --run-dir is the stored run. TaskRun may allocate a new id when the historical
    # dataset label is not one of the current manifests.
    run.run_dir = run_dir
    checkpoint_path = args.checkpoint or run_dir / "best_checkpoint.pt"
    checkpoint = load_checkpoint(checkpoint_path, map_location=run.device)
    loss_role = (
        checkpoint.get("selection_rule") == "best_by_loss"
        or Path(checkpoint_path).name == "best_by_loss_checkpoint.pt"
    )
    reeval_dir = run_dir / ("reeval_by_loss" if loss_role else "reeval")
    if saved["task"] == "AFRStack2I":
        from MSTT.data.afr_stack import check_winner
        from MSTT.run_contract import sha256_file
        check_winner(run, checkpoint, "by_loss" if loss_role else "inflow", sha256_file(checkpoint_path))
    assert_conservation_checkpoint(checkpoint, config, normalization_sha256=run.package["state_normalization_sha256"])
    if checkpoint.get("task") != run.task.name or checkpoint.get("penetration_rate") != run.rate:
        raise SystemExit("checkpoint task/penetration does not match the run directory")
    if checkpoint.get("graph_sha256") != run.graph_info["graph_sha256"]:
        raise SystemExit("checkpoint graph SHA256 differs from the current r_graph.npz")
    try:
        assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    except (ReimplementationError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    model = run.build_model()
    assert_statistics_checkpoint(checkpoint, run)
    if model.softmix:
        from MSTT.trainer import assert_run_dir_matches
        from MSTT.run_contract import sha256_file

        assert_run_dir_matches(run_dir, run.config, run.task)
        assert_road_class_checkpoint(checkpoint, run)
        if args.save_predictions and config["chunked_eval"]:
            run.capture_predictions = True
            run.capture_role = "by_loss" if loss_role else "inflow"
            run.capture_sha = sha256_file(checkpoint_path)
            run.capture_root = reeval_dir / "_capture"
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    report = {"run_dir": run_dir.as_posix(), "checkpoint_epoch": int(checkpoint["epoch"]), "splits": {}}
    for split in args.splits:
        metrics, packed = run.evaluate(model, split, config.get("max_eval_batches"))
        if model.softmix and run.capture_predictions:
            from MSTT.trainer import _save_split

            _save_split(run, split, metrics, packed, True, output_dir=reeval_dir)
        else:
            save_sampling_outputs(reeval_dir, split, packed)
            atomic_write_json(reeval_dir / f"{split}_metrics.json", metrics)
            if args.save_predictions:
                save_mstt_predictions(reeval_dir / f"{split}_predictions.npz", packed)
        stored_path = (run_dir / "by_loss" / f"{split}_metrics.json") if loss_role else (run_dir / f"{split}_metrics.json")
        entry = {key: metrics[key] for key in ("mae", "rmse", "mape_nonzero", "wape", "sample_count")}
        entry["role"] = "best_by_loss" if loss_role else "best_by_inflow"
        if stored_path.is_file():
            stored = json.loads(stored_path.read_text(encoding="utf-8"))
            entry["max_abs_diff_vs_stored"] = max(abs(float(metrics[key]) - float(stored[key])) for key in ("mae", "rmse", "mape_nonzero", "wape"))
        report["splits"][split] = entry
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
