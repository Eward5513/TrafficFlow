#!/usr/bin/env python3
"""Train the seven Xuancheng26 RF penetrations in detached worker processes.

A finished penetration keeps its predictions and metrics. The fitted scaler,
K-Means, forest, and LAD coefficients are removed after their sizes and
parameters are written to ``model_discarded.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from data_root import xuancheng26_model_results_3s_dir, xuancheng26_training_3s_root
DEFAULT_RATES = ["p05", "p10", "p20", "p30", "p40", "p50", "p70"]


def _log(message: str) -> None:
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def _parse_rates(values: list[str] | None, allowed: tuple[str, ...] | None = None) -> list[str]:
    catalog = tuple(allowed) if allowed else tuple(DEFAULT_RATES)
    if not values:
        return list(catalog)
    rates: list[str] = []
    for value in values:
        for part in value.split(","):
            name = part.strip()
            if name:
                rates.append(name)
    unknown = [name for name in rates if name not in catalog]
    if unknown or len(rates) != len(set(rates)):
        raise SystemExit(f"observation keys must be a subset of {catalog}, got {rates}")
    return rates


def _pair_dir(input_type: str, target_type: str, run_id: str | None) -> Path:
    from reimplementation.RF.data_loader import task_dir_name

    path = RESULTS_ROOT / task_dir_name(input_type, target_type)
    if run_id:
        path = path / run_id
    resolved = path.resolve()
    if RESULTS_ROOT.resolve() not in resolved.parents:
        raise SystemExit(f"run directory escapes {RESULTS_ROOT}: {resolved}")
    if CODE_ROOT.resolve() in resolved.parents or resolved == CODE_ROOT.resolve():
        raise SystemExit(f"run directory is inside the git tree: {resolved}")
    return path


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")
    temporary.replace(path)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _summarize(
    run_dir: Path,
    rate_dirs: dict[str, Path],
    elapsed: float,
    workers: int,
    model_seed: int = 42,
    train_sampling_seed: int = 42,
) -> None:
    rows = []
    for rate, directory in rate_dirs.items():
        metrics_path = directory / "metrics" / "test_metrics.json"
        validation_path = directory / "metrics" / "validation_metrics.json"
        status_path = directory / "status.json"
        config_path = directory / "config.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"status": "MISSING", "seconds": None}
        if not metrics_path.is_file() or not validation_path.is_file():
            rows.append(
                {
                    "model": "RF",
                    "penetration": rate,
                    "status": status.get("status", "MISSING"),
                    "val_mae": None,
                    "test_mae": None,
                    "test_rmse": None,
                    "test_bias": None,
                    "train_seconds": status.get("seconds"),
                }
            )
            continue
        test_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["overall"]
        validation_metrics = json.loads(validation_path.read_text(encoding="utf-8"))
        fit_seconds = None
        if config_path.is_file():
            fit_seconds = json.loads(config_path.read_text(encoding="utf-8")).get("fit_seconds")
        discard_path = directory / "model_discarded.json"
        discarded_bytes = None
        if discard_path.is_file():
            discarded_bytes = json.loads(discard_path.read_text(encoding="utf-8")).get("total_bytes")
        rows.append(
            {
                "model": "RF",
                "penetration": rate,
                "status": status.get("status"),
                "val_mae": validation_metrics["mae"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_bias": test_metrics["bias"],
                "train_seconds": fit_seconds if fit_seconds is not None else status.get("seconds"),
                "negative_prediction_fraction": test_metrics["negative_prediction_fraction"],
                "test_samples": test_metrics["sample_count"],
                "discarded_model_bytes": discarded_bytes,
            }
        )
    summary = {
        "model": "RF",
        "model_seed": model_seed,
        "train_sampling_seed": train_sampling_seed,
        "evaluation_sampling_seeds": [42, 43, 44, 45, 46],
        "elapsed_seconds": elapsed,
        "parallel_models": workers,
        "rates": rows,
    }
    _write_json(run_dir / "summary.json", summary)
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "model",
            "penetration",
            "status",
            "val_mae",
            "test_mae",
            "test_rmse",
            "test_bias",
            "train_seconds",
            "discarded_model_bytes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _log("summary")
    for row in rows:
        _log(
            f"{row['penetration']} status={row['status']} val_mae={row['val_mae']} "
            f"test_mae={row['test_mae']} test_rmse={row['test_rmse']} test_bias={row['test_bias']} "
            f"discarded_model_bytes={row.get('discarded_model_bytes')}"
        )


def main(argv: list[str] | None = None) -> int:
    global RESULTS_ROOT
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Xuancheng26 RF baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-id", default="fixed_uniform")
    parser.add_argument("--training-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--penetrations", nargs="*", default=None)
    parser.add_argument("--input-type", default="inflow")
    parser.add_argument("--target-type", default="inflow")
    parser.add_argument("--parallel-models", type=int, default=7)
    parser.add_argument("--n-jobs-per-model", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-sampling-seed",
        type=int,
        default=None,
        help="Published vehicle sample 42-46 used to fit. Omitted means 42. This is not --seed.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--kmeans-n-init", type=int, default=10)
    parser.add_argument("--n-clusters", type=int, default=50)
    args = parser.parse_args(argv)
    from data_root import resolve_role_path
    from task_runtime import mirror_official_output

    official_results = resolve_role_path(
        args.results_root or xuancheng26_model_results_3s_dir("RF"),
        role="output",
        parameter="--results-root",
    )
    RESULTS_ROOT = mirror_official_output(official_results, publish="_smoke" not in official_results.parts)
    training_root = (args.training_root or xuancheng26_training_3s_root()).expanduser().resolve()
    os.environ["XUANCHENG_RF_TRAINING_ROOT"] = str(training_root)
    os.environ["XUANCHENG_RF_RESULTS_ROOT"] = str(RESULTS_ROOT)
    if args.self_test:
        from reimplementation.RF.model import self_test

        self_test()
        return 0
    if args.parallel_models < 1 or args.n_jobs_per_model < 1:
        parser.error("parallelism must be >= 1")
    if args.n_clusters < 2:
        parser.error("--n-clusters must be >= 2")
    from data_root import SAMPLING_SEEDS, resolve_xuancheng_dataset
    train_sampling_seed = 42 if args.train_sampling_seed is None else int(args.train_sampling_seed)
    if train_sampling_seed not in SAMPLING_SEEDS:
        parser.error(f"--train-sampling-seed must be one of {list(SAMPLING_SEEDS)}")
    spec = resolve_xuancheng_dataset(dataset_id=args.dataset_id, training_root=training_root)
    rates = _parse_rates(args.penetrations, tuple(spec["observation_keys"]))
    from reimplementation.RF.data_loader import XuanchengRFData, validate_task

    try:
        validate_task(args.input_type, args.target_type)
    except Exception as exc:
        raise SystemExit(str(exc)) from exc

    _log(
        f"auditing RF inputs {args.input_type}->{args.target_type} "
        f"train_sampling_seed={train_sampling_seed} model_seed={args.seed}"
    )
    audit = XuanchengRFData(
        sampling_seed=train_sampling_seed,
        dataset_id=args.dataset_id,
        training_root=training_root,
    ).audit(args.input_type, args.target_type)
    audit["train_sampling_seed"] = train_sampling_seed
    _log(f"audit {audit}")
    if args.audit_only:
        return 0

    from data_root import model_report_dir, new_run_id, sampling_run_results_dir
    launch_id = args.run_id or new_run_id("RF", str(args.dataset_id or "fixed_uniform"))
    experiment_id = args.experiment_id or (
        "baseline" if int(args.n_clusters) == 50 else f"clusters_{int(args.n_clusters)}"
    )
    report_root = os.environ.get("TRAFFICFLOW_RF_REPORT_ROOT", "").strip()
    if report_root:
        run_dir = Path(report_root).expanduser().resolve() / launch_id
    else:
        run_dir = model_report_dir("RF") / launch_id
    previous = run_dir / "experiment_config.json"
    if previous.is_file() and json.loads(previous.read_text()).get("evaluation_sampling_seeds") != [42,43,44,45,46]:
        raise RuntimeError(f"historical RF experiment protected: {run_dir}; use --run-id or an empty --results-root")
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment = {
        "model": "RF",
        "dataset_id": args.dataset_id,
        "physical_definition_version": "independent_fcd_v1",
        "paper": "Othman et al., IEEE ITSC 2022",
        "paper_settings": {
            "kmeans_clusters": 50,
            "kmeans_clusters_this_run": args.n_clusters,
            "random_forest_trees": 50,
            "random_forest_criterion": "gini",
            "regression": "cluster-specific univariate absolute-error line on FCD flow",
            "voting": "soft",
        },
        "project_adaptations": [
            "K-Means features are the model inputs; a single state has seven and all input has ten.",
            "StandardScaler is fit on each penetration's training rows.",
            "Functional class is replaced by number of lanes.",
            "Capacity is replaced by the SUMO speed limit.",
            "Base speed is the SUMO speed limit.",
            "Samples are 5-minute directed-edge counts, supervised bins 11-287.",
            "Split is the existing Xuancheng26 20/4/5 manifest.",
            "The target is the current full count of the selected state, not a future bin.",
            "all input adds the other three partial counts as clustering features.",
            "all output fits four independent estimators.",
        ],
        "input_type": args.input_type,
        "target_type": args.target_type,
        "penetrations": rates,
        "seed": args.seed,
        "model_seed": args.seed,
        "train_sampling_seed": train_sampling_seed,
        "evaluation_sampling_seeds": [42, 43, 44, 45, 46],
        "parallel_models": min(args.parallel_models, len(rates)),
        "n_jobs_per_model": args.n_jobs_per_model,
        "kmeans_n_init": args.kmeans_n_init,
        "n_clusters": args.n_clusters,
        "force": args.force,
        "evaluate_only": args.evaluate_only,
        "run_dir": str(run_dir),
        "training_root": str(training_root),
        "results_root": str(RESULTS_ROOT),
    }
    _write_json(run_dir / "experiment_config.json", experiment)
    workers = min(args.parallel_models, len(rates))
    _log(
        f"run_dir={run_dir} training_root={training_root} results_root={RESULTS_ROOT} "
        f"task={args.input_type}->{args.target_type} rates={rates} clusters={args.n_clusters} "
        f"parallel={workers} n_jobs={args.n_jobs_per_model}"
    )
    started = time.perf_counter()
    context = mp.get_context("spawn")
    processes = []
    rate_dirs: dict[str, Path] = {}
    for rate in rates:
        rate_dir = sampling_run_results_dir(
            RESULTS_ROOT, args.input_type, args.target_type, rate, args.seed,
            physical_version="independent_fcd_v1",
            dataset_id=str(args.dataset_id or "fixed_uniform"),
            model_name="RF",
            experiment_id=experiment_id,
            run_id=launch_id,
        )
        rate_dirs[rate] = rate_dir
        config = {
            "penetration": rate,
            "rates": [rate],
            "run_dir": str(run_dir),
            "rate_dir": str(rate_dir),
            "result_rel": Path(*rate_dir.parts[rate_dir.parts.index("training_results_3s")-1:]).as_posix()
            if "training_results_3s" in rate_dir.parts else None,
            "input_type": args.input_type,
            "target_type": args.target_type,
            "seed": args.seed,
            "model_seed": args.seed,
            "train_sampling_seed": train_sampling_seed,
            "evaluation_sampling_seeds": [42, 43, 44, 45, 46],
            "dataset_id": str(args.dataset_id),
            "training_root": str(training_root),
            "experiment_id": experiment_id,
            "run_id": launch_id,
            "physical_definition_version": "independent_fcd_v1",
            "model_name": "RF",
            "n_jobs": args.n_jobs_per_model,
            "n_clusters": args.n_clusters,
            "n_estimators": 50,
            "kmeans_n_init": args.kmeans_n_init,
            "force": args.force,
            "evaluate_only": args.evaluate_only,
        }
        config_path = run_dir / f"worker_{rate}.json"
        _write_json(config_path, config)
        process = context.Process(target=_spawn_worker, args=(str(config_path),), name=f"rf-{rate}")
        processes.append(process)
    running = []
    exit_codes = {}
    next_index = 0
    while next_index < len(processes) or running:
        while next_index < len(processes) and len(running) < workers:
            process = processes[next_index]
            process.start()
            running.append((rates[next_index], process))
            next_index += 1
        still = []
        for rate, process in running:
            process.join(timeout=1.0)
            if process.is_alive():
                still.append((rate, process))
            else:
                exit_codes[rate] = process.exitcode
                _log(f"{rate} exit={process.exitcode}")
        running = still
    elapsed = time.perf_counter() - started
    _summarize(run_dir, rate_dirs, elapsed, workers, args.seed, train_sampling_seed)
    failed = [rate for rate, code in exit_codes.items() if code != 0]
    _log(f"done elapsed_seconds={elapsed:.1f} failed={failed}")
    return 1 if failed else 0


def _spawn_worker(config_path: str) -> None:
    from reimplementation.RF.train_worker import main as worker_main

    try:
        worker_main(config_path)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
