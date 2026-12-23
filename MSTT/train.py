"""Train MSTT on one task and one penetration rate.

    python MSTT/train.py --task I2I --penetration p05
    python MSTT/train.py --task All2All --penetration p30 --device cuda:2
    python MSTT/train.py --task All2AE --penetration p70 --batch-size 16 --amp bf16

Every config key is also a flag (``--d-model``, ``--use-gated-attention 1``,
...). ``--max-train-batches`` / ``--max-eval-batches`` make a smoke run that
writes under ``<output_root>/_smoke`` instead of the official tree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import PathLayoutError, assert_training_results_output  # noqa: E402
from MSTT import MODEL_NAME  # noqa: E402
from MSTT.config import (TASKS, add_config_arguments, load_config, overlay_args, rate_tag,
                         validate_config, validate_conservation_task, validate_tsf_mode, validate_value_embedding_task,
                         task_spec, conservation_output_root)  # noqa: E402


def resolve_output_root(config: dict, *, explicit_conservation: bool = False) -> Path:
    root = conservation_output_root(config, Path(config["output_root"]), explicit=explicit_conservation)
    if (config.get("max_train_batches") is not None or config.get("max_eval_batches") is not None) and "_smoke" not in root.parts:
        root = root / "_smoke"
    try:
        return assert_training_results_output(root, model_name=MODEL_NAME)
    except PathLayoutError as exc:
        raise SystemExit(f"error: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train MSTT on one Xuancheng26 task and penetration.")
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--penetration", "--rate", dest="penetration", required=True, help="p05 ... p70 (or 5 ... 70)")
    parser.add_argument("--config", type=Path, default=None, help="JSON overriding the defaults in MSTT/config.py")
    parser.add_argument("--overwrite", action="store_true", help="retrain even if the run is complete")
    parser.add_argument("--resume", type=Path, default=None, help="explicit checkpoint to resume from")
    parser.add_argument("--gpu", type=int, default=None, help="shortcut for --device cuda:<gpu>")
    parser.add_argument("--run-id", dest="run_id", default=None, help="reuse one persisted run id")
    parser.add_argument(
        "--defer-publish",
        action="store_true",
        help="write the temp run but leave publishing to the parent process",
    )
    parser.add_argument("--result-rel", help="Exact persisted run path for an existing --run-id")
    add_config_arguments(parser)
    return parser


def apply_explicit_run_id(config: dict, args: argparse.Namespace) -> dict:
    """Keep a scheduler-assigned run id after sampling configuration creates one."""
    run_id = getattr(args, "run_id", None)
    if run_id is None:
        if getattr(args, "result_rel", None):
            raise SystemExit("--result-rel requires --run-id")
        return config
    text = str(run_id).strip()
    if not text or "/" in text or "\\" in text:
        raise SystemExit(f"error: invalid run id {run_id!r}")
    config["run_id"] = text
    if getattr(args, "result_rel", None):
        config["result_rel"] = args.result_rel
    return config


def mstt_locations(config: dict, task: str, rate: str, official_base: Path) -> dict[str, object]:
    """One canonical result path, plus its temp and published directories."""
    from data_root import new_run_id, output_root
    from MSTT.trainer import is_smoke, run_directory, run_is_complete
    from task_runtime import task_dir, validate_task_id

    if not config.get("run_id"):
        config["run_id"] = new_run_id("MSTT", str(config.get("dataset_id") or "fixed_uniform"))
    task_id = validate_task_id(str(config["run_id"]))
    from task_runtime import read_publish_status
    saved = read_publish_status(task_id) or {}
    if "_smoke" not in Path(official_base).parts and not config.get("result_rel"):
        from data_root import parse_canonical_run
        persisted = saved.get("result_rel")
        identity = parse_canonical_run(persisted) if persisted else {}
        if (identity and identity["dataset_id"] == (config.get("dataset_id") or "fixed_uniform")
                and identity["model_seed"] == str(config["seed"]) and identity["observation_key"] == rate
                and identity["experiment_id"] == (config.get("experiment_id") or "baseline")):
            config["result_rel"] = persisted
    official_run = run_directory(official_base, rate, task, int(config["seed"]), config)
    root = output_root().resolve()
    result_rel = official_run.resolve().relative_to(root)
    base_rel = official_base.resolve().relative_to(root)
    if config.get("result_write_mode") == "direct_final":
        from MSTT.afr_runtime import check_mount, direct

        if not direct() or is_smoke(config) or task != "AllSpC2All" or rate != "p5_p15":
            raise ValueError("use the AFR controller for direct_final")
        check_mount(official_run)
        return dict(task_id=task_id, result_rel=result_rel, official_base=official_base,
                    official_run=official_run, visible=official_run, write_base=official_base,
                    smoke=False, temp_complete=False, official_complete=run_is_complete(official_run))
    work = task_dir(task_id)
    if "_smoke" not in result_rel.parts:
        from data_root import parse_canonical_run, training_candidates, resolve_training
        if parse_canonical_run(result_rel):
            locked = config.get("result_rel")
            if not locked:
                present = [rel for rel in training_candidates(result_rel)
                           if (work / rel).exists() or (root / rel).exists()]
                if len(present) > 1:
                    raise ValueError(f"conflicting published and temporary results: {present}")
                locked = present[0] if present else result_rel
            official_run = resolve_training(official_run, locked)
            result_rel = official_run.relative_to(root)
            config["result_rel"] = result_rel.as_posix()
    temp_run = work / result_rel
    official_complete = official_run.exists() and run_is_complete(official_run)
    temp_complete = temp_run.exists() and run_is_complete(temp_run)
    if official_complete:
        visible = official_run
    elif temp_run.exists() or not official_run.exists():
        visible = temp_run
    else:
        visible = official_run
    return {
        "task_id": task_id,
        "result_rel": result_rel,
        "official_base": official_base,
        "official_run": official_run,
        "temp_run": temp_run,
        "write_base": work / base_rel,
        "visible": visible,
        "smoke": bool(is_smoke(config) or "_smoke" in official_base.parts),
        "official_complete": official_complete,
        "temp_complete": temp_complete,
    }


def _mstt_contract(path: Path) -> None:
    from MSTT.run_contract import assess_run

    verdict = assess_run(path)
    if verdict.get("phase") != "complete":
        raise PathLayoutError(
            f"MSTT run is not publishable ({verdict.get('phase')}): {verdict.get('reason')} ({path})"
        )


def publish_mstt_run(places: dict[str, object]) -> Path:
    from task_runtime import publish_result

    if places["smoke"]:
        raise PathLayoutError(f"smoke runs stay in the temp root: {places['temp_run']}")
    return publish_result(str(places["task_id"]), Path(places["result_rel"]), contract=_mstt_contract)


def main(argv: list[str] | None = None) -> dict:
    from MSTT.utils.threads import apply_thread_cap

    apply_thread_cap()
    args = build_parser().parse_args(argv)
    config = apply_explicit_run_id(overlay_args(load_config(args.config), args), args)
    from MSTT.flow_specialists.protocol import reserved
    if reserved(config):
        raise SystemExit("use MSTT.run_timee_flow_specialists12 for the whole-batch test barrier")
    if config.get("high703") or config.get("experiment_id") == "timee_high703_full_v1":
        raise SystemExit("use MSTT.run_timee_high703 for the four-job selection and test barrier")
    if args.gpu is not None:
        config["device"] = f"cuda:{args.gpu}"
    validate_config(config)
    validate_conservation_task(config, task_spec(args.task))
    validate_value_embedding_task(config, task_spec(args.task))
    validate_tsf_mode(config, task_spec(args.task))
    from data_root import output_root as official_root
    from MSTT.trainer import summary_from_disk, train_task
    from task_runtime import begin_task

    official_base = resolve_output_root(
        config,
        explicit_conservation=args.task in {"All2All", "AllSpC2All"} and getattr(args, "conservation_mode", None) is not None,
    )
    places = mstt_locations(config, args.task, rate_tag(args.penetration), official_base)
    if config["road_class_ffn_fusion"] == "loo_softmax_v1":
        from MSTT.data.road_flow_classes import resolve_softmix_classes
        from MSTT.run_contract import BEST, LAST, LOSS, assess_run
        from MSTT.trainer import check_softmix_files

        resolve_softmix_classes(config)
        if args.overwrite:
            raise SystemExit("road FFN fusion requires an independent run ID")
        temp = Path(places["temp_run"])
        official = Path(places["official_run"])
        if official.exists() and (temp.exists() or not places["official_complete"]):
            raise SystemExit("inspect conflicting or incomplete published road FFN result")
        if places["official_complete"] or places["temp_complete"]:
            check_softmix_files(Path(places["visible"]), config, (BEST, LOSS))
            _mstt_contract(Path(places["visible"]))
        elif temp.exists() or args.resume:
            if (not args.resume or args.resume.resolve() != (temp / LAST).resolve()
                    or assess_run(temp, run_id=config["run_id"])["phase"] != "resume"):
                raise SystemExit("existing road FFN run requires a valid same-run resume or finish")
            check_softmix_files(temp, config, (LAST,))
    config["official_output_root"] = Path(places["official_base"]).resolve().relative_to(official_root().resolve()).as_posix()
    config["output_root"] = config["official_output_root"]
    try:
        if not places["smoke"]:
            from experiment_delivery import remember_run
            remember_run(places["result_rel"])
        if places["official_complete"] and not args.overwrite:
            from experiment_delivery import register_training
            register_training(Path(places["official_run"]))
            summary = summary_from_disk(Path(places["official_run"]))
        elif places["temp_complete"] and not args.overwrite and (places["smoke"] or args.defer_publish):
            summary = summary_from_disk(Path(places["temp_run"]))
        elif places["temp_complete"] and not args.overwrite:
            summary = summary_from_disk(publish_mstt_run(places))
        else:
            # Claim the selected GPU before the multi-gigabyte window load. Otherwise
            # the card looks idle to other schedulers until the model is first moved.
            if str(config.get("device") or "").startswith("cuda"):
                import torch

                torch.cuda.set_device(torch.device(config["device"]))
                torch.empty(1, device=config["device"])
            direct_final = config.get("result_write_mode") == "direct_final"
            if not direct_final:
                begin_task(str(places["task_id"]))
            summary = train_task(
                config,
                task=args.task,
                rate=rate_tag(args.penetration),
                output_root=Path(places["write_base"]),
                overwrite=bool(args.overwrite),
                resume=args.resume,
            )
            if direct_final:
                _mstt_contract(Path(places["official_run"]))
            elif not places["smoke"] and not args.defer_publish:
                summary = summary_from_disk(publish_mstt_run(places))
    except (Exception, SystemExit) as exc:
        from experiment_delivery import training_failure
        training_failure(places["result_rel"], exc)
        raise
    summary["result_rel"] = Path(places["result_rel"]).as_posix()
    summary["run_dir"] = Path(summary.get("run_dir") or places["visible"]).as_posix()
    if not places["smoke"] and not args.defer_publish and Path(places["official_run"]).exists():
        summary["run_dir"] = Path(places["official_run"]).as_posix()
    print(json.dumps({key: summary.get(key) for key in ("task", "rate", "best_epoch", "test_mae", "test_rmse", "test_wape", "run_dir", "result_rel", "smoke")}, indent=2))
    print("TRAFFICFLOW_RESULT " + json.dumps({"result_rel": summary.get("result_rel"), "smoke": bool(summary.get("smoke"))}))
    return summary


if __name__ == "__main__":
    main()
