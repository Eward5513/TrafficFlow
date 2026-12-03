"""CPU audit of saved Adaptive32 predictions. It does not train and does not claim a GPU."""

from __future__ import annotations

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"

import time

import numpy as np

from analysis.mstt_ad32_error_structure_audit import (
    case_analysis,
    cross_seed_analysis,
    error_structure,
    gate_analysis,
    historical_analysis,
    joint_analysis,
    observation_analysis,
    penetration_analysis,
    projection_analysis,
)
from analysis.mstt_ad32_error_structure_audit.common import (
    OUT,
    audit_cache,
    base_row,
    write_csv,
    write_json,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import discover_runs, load_frequency, save_partitions
from analysis.mstt_ad32_error_structure_audit.summarize import publish


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["OPENBLAS_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    import torch

    torch.set_num_threads(8)


def audit_one(frequency: str) -> dict:
    started = time.perf_counter()
    runs = discover_runs()
    data = load_frequency(frequency, runs)
    cache_rows = save_partitions(data, audit_cache())
    tables: dict[str, list] = {}
    for module in (
        error_structure,
        historical_analysis,
        observation_analysis,
        penetration_analysis,
        cross_seed_analysis,
        joint_analysis,
        gate_analysis,
        projection_analysis,
    ):
        print(f"[audit] {frequency} {module.__name__}", flush=True)
        tables.update(module.analyze(data))
    tables.update(case_analysis.analyze(data, OUT / "figures" / frequency))
    part = OUT / "parts" / frequency
    part.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(part / name, rows)
    write_csv(part / "sample_cache_manifest.csv", cache_rows)
    elapsed = time.perf_counter() - started
    return {
        "frequency": frequency,
        "seconds": elapsed,
        "windows": int(data.truth.shape[0]),
        "roads": int(data.truth.shape[1]),
        "seeds": len(data.seeds),
        "models": sorted({key[0] for key in data.models}),
        "sample_cells": int(data.truth.shape[0] * data.truth.shape[1] * len(data.seeds)),
        "stats_check": data.stats_check,
        "schedule": data.schedule_meta,
        "clip": {key[0]: model.clip_grad_norm for key, model in data.models.items()},
    }


def merge_parts(frequencies: list[str] | None = None) -> None:
    root = OUT / "parts"
    if frequencies is None:
        frequencies = sorted(path.name for path in root.iterdir() if path.is_dir()) if root.is_dir() else []
    names = sorted({path.name for frequency in frequencies for path in (OUT / "parts" / frequency).glob("*.csv")})
    for name in names:
        if name == "sample_cache_manifest.csv":
            continue
        rows = []
        for frequency in frequencies:
            path = OUT / "parts" / frequency / name
            if path.is_file() and path.stat().st_size:
                from analysis.mstt_ad32_error_structure_audit.common import read_csv

                rows.extend(read_csv(path))
        write_csv(OUT / name, rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", action="append", default=[])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = discover_runs()
    write_csv(OUT / "coverage_audit.csv", runs)
    selected = [row["frequency"] for row in runs if row["group"] == "D" and row["audit_status"] == "complete"]
    if args.frequency:
        selected = [item for item in selected if item in set(args.frequency)]
    print(f"[audit] frequencies {selected}", flush=True)
    summaries = []
    failures = []
    workers = min(4, max(1, len(selected)))
    if len(selected) == 1:
        try:
            summaries.append(audit_one(selected[0]))
        except Exception:
            failures.append({"frequency": selected[0], "traceback": traceback.format_exc()})
            print(failures[-1]["traceback"], flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            future_map = {pool.submit(audit_one, frequency): frequency for frequency in selected}
            for future in as_completed(future_map):
                frequency = future_map[future]
                try:
                    summaries.append(future.result())
                    print(f"[audit] finished {frequency}", flush=True)
                except Exception:
                    failures.append({"frequency": frequency, "traceback": traceback.format_exc()})
                    print(failures[-1]["traceback"], flush=True)
    merge_parts()
    prior_path = OUT / "run_summaries.json"
    prior = []
    if prior_path.is_file():
        prior = json.loads(prior_path.read_text(encoding="utf-8")).get("finished") or []
    by_frequency = {item["frequency"]: item for item in prior}
    for item in summaries:
        by_frequency[item["frequency"]] = item
    summaries = [by_frequency[name] for name in ("30min", "1h", "2h", "day") if name in by_frequency]
    write_json(OUT / "run_summaries.json", {"finished": summaries, "failures": failures})
    if failures and not summaries:
        raise SystemExit(1)
    publish(runs, summaries, failures)
    print("[audit] published", flush=True)


if __name__ == "__main__":
    main()
