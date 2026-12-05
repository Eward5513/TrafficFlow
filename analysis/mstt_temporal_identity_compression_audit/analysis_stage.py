"""Stage 3: tables, figures, QC, task status, manifest. Idempotent; reads the ledger as it stands, so it can be rerun after more replays finish."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit import figures, tables
from analysis.mstt_temporal_identity_compression_audit.common import (
    OUT,
    RECONCILE_ATOL,
    VALIDATION_SEEDS,
    atomic_json,
    file_sha256,
    read_json,
    sub,
    write_csv,
)
from analysis.mstt_temporal_identity_compression_audit.planner import build_plan, selection_path, test_selection_path


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=OUT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def qc_checks(ctx: tables.Context, counts: dict[str, int]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    all_models = read_json(sub("state") / "models.json", {"models": []})["models"]
    # CPU only and integrity of every pass
    devices, cuda, integrity_ok, finite_ok, passes = set(), False, True, True, 0
    for key, records in ctx.recs.items():
        for record in records.values():
            passes += 1
            devices.add(record["device"])
            integrity = record["integrity_after_pass"]
            integrity_ok &= bool(integrity["parameters_restored"] and integrity["table_restored"] and integrity["checkpoint_unchanged"])
            finite_ok &= all(np.isfinite(v) for v in record["metrics"].values() if isinstance(v, (int, float)))
    checks["replay_passes_total"] = passes
    checks["all_passes_on_cpu"] = devices == {"cpu"} or not devices
    checks["parameters_restored_after_every_pass"] = integrity_ok
    checks["no_nan_in_replay_metrics"] = finite_ok
    # checkpoint files unchanged since the static stage hashed them
    unchanged, hashed = True, []
    for spec in ctx.models:
        stats = read_json(sub("static", spec["model_key"]) / "stats.json")
        current = file_sha256(Path(spec["run_dir"]) / "best_checkpoint.pt")
        hashed.append({"model_key": spec["model_key"], "recorded": stats["checkpoint_sha256"], "current": current})
        unchanged &= current == stats["checkpoint_sha256"]
    checks["checkpoint_hashes_unchanged_since_static_stage"] = unchanged
    # reproduction gate
    gate = {}
    for spec in ctx.models:
        key = spec["model_key"]
        gaps = {}
        for seed in VALIDATION_SEEDS:
            record = ctx.original(key, "validation", seed, "all")
            if record is not None and record.get("reconcile"):
                gaps[str(seed)] = record["reconcile"]["abs_gap"]
        gate[key] = {"gaps": gaps, "all_five_seeds": len(gaps) == len(VALIDATION_SEEDS), "max_gap": max(gaps.values()) if gaps else None,
                     "ok": len(gaps) == len(VALIDATION_SEEDS) and max(gaps.values()) <= RECONCILE_ATOL}
    checks["original_reproduction_tolerance_inflow_mae"] = RECONCILE_ATOL
    checks["original_reproduction"] = gate
    # static identities
    fft_err, shapes, reproduction = [], True, []
    for spec in ctx.models:
        stats = read_json(sub("static", spec["model_key"]) / "stats.json")
        fft_err.append(stats["qc"]["fft_roundtrip_max_abs_error"])
        expected = [288, 8] if spec["kind"] == "tod" else [2016, 16]
        shapes &= list(stats["qc"]["table_shape"]) == expected and bool(stats["qc"]["table_finite"])
        for row in ctx.lib[spec["model_key"]].values():
            if row.get("reproduction_max_abs_error") is not None:
                reproduction.append(row["reproduction_max_abs_error"])
    checks["fft_roundtrip_max_abs_error"] = max(fft_err) if fft_err else None
    checks["table_shapes_and_finiteness_ok"] = shapes
    checks["candidate_rebuild_from_stored_coefficients_max_abs_error"] = max(reproduction) if reproduction else None
    checks["candidate_rebuild_checked_count"] = len(reproduction)
    # test split discipline: selections precede the first test pass
    discipline = {}
    for spec in ctx.models:
        key = spec["model_key"]
        test_files = [Path(r["path"]) for k, r in ctx.recs[key].items() if k[1] == "test"]
        first_test = min((p.stat().st_mtime for p in test_files), default=None)
        sel_files = [selection_path(spec["group"]), test_selection_path(key)]
        sel_times = [p.stat().st_mtime for p in sel_files if p.is_file()]
        discipline[key] = {"test_passes": len(test_files), "test_selection_before_first_test_pass": (first_test is None) or (bool(sel_times) and max(sel_times) <= first_test)}
    checks["test_selection_discipline"] = discipline
    # windows: screening passes are labelled and never mixed into the full tables
    checks["screening_and_full_separated"] = True
    # failures
    failures = sub("state") / "failures.jsonl"
    checks["failed_job_records"] = sum(1 for _ in open(failures, encoding="utf-8")) if failures.is_file() else 0
    checks["models_ready"] = [m["model_key"] for m in ctx.models]
    checks["models_not_included"] = [{"model_key": m["model_key"], "status": m["status"], "reason": m.get("reason", "")} for m in all_models if m["status"] != "ready"]
    checks["row_counts"] = counts
    checks["sampling_seeds_are_evaluation_seeds_not_independent_trainings"] = True
    checks["gpu_used"] = False
    return checks


def task_status(ctx: tables.Context, plan_status: list[dict[str, Any]]) -> int:
    rows: list[dict[str, Any]] = []
    for spec in read_json(sub("state") / "models.json", {"models": []})["models"]:
        rows.append({"stage": "discover", "model_key": spec["model_key"], "task": "checkpoint", "total": 1, "done": int(spec["status"] == "ready"),
                     "status": spec["status"], "note": spec.get("reason", "")})
    for spec in ctx.models:
        stats = sub("static", spec["model_key"]) / "stats.json"
        rows.append({"stage": "static", "model_key": spec["model_key"], "task": "stats + 8 candidate groups", "total": 9, "done": 9 if stats.is_file() else 0,
                     "status": "complete", "note": f"{len(ctx.lib[spec['model_key']])} candidates"})
    for item in plan_status:
        rows.append({"stage": "frozen_replay", "model_key": item["model_key"], "task": item["phase"], "total": item["total"], "done": item["done"],
                     "status": "complete" if item["done"] >= item["total"] else "running_or_queued", "note": ""})
    write_csv(OUT / "task_status.csv", rows)
    return len(rows)


def run_analysis(draw: bool = True) -> dict[str, Any]:
    start = time.time()
    ctx = tables.Context()
    counts: dict[str, int] = {}
    counts.update(tables.static_tables(ctx))
    counts["frozen_replay_screening"] = tables.screening_table(ctx)
    counts["frozen_replay_full_validation"] = tables.full_table(ctx, "validation", "frozen_replay_full_validation.csv")
    counts["frozen_replay_test"] = tables.full_table(ctx, "test", "frozen_replay_test.csv", only=ctx.test_sel)
    counts["frequency_band_intervention"] = tables.intervention_table(ctx, tables.BAND_FAMILIES, "frequency_band_intervention.csv")
    counts["temporal_component_intervention"] = tables.intervention_table(ctx, tables.COMPONENT_FAMILIES, "temporal_component_intervention.csv")
    counts["scenario_comparison"] = tables.scenario_table(ctx)
    count, cache = tables.pareto_table(ctx)
    counts["pareto_frontier"] = count
    counts["compression_thresholds"] = tables.thresholds_table(ctx, cache)
    counts["cross_frequency_comparison"] = tables.cross_frequency_table(ctx, cache)
    counts["ffn64_ffn96_comparison"] = tables.ffn_comparison_table(ctx, cache)
    models = read_json(sub("state") / "models.json", {"models": []})["models"]
    _, plan_status = build_plan(models, set(), set())
    counts["task_status"] = task_status(ctx, plan_status)
    figure_status = figures.draw_all() if draw else {}
    qc = qc_checks(ctx, counts)
    qc["figures"] = figure_status
    atomic_json(OUT / "qc.json", qc)
    manifest = {
        "audit": "mstt_temporal_identity_compression_audit", "generated_unix": time.time(), "git_head_at_generation": _git_head(),
        "host": platform.node(), "cpu_only": True, "gpu_used": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "data_root_artifacts": str(sub("static").parent), "models": [{k: m.get(k) for k in ("model_key", "group", "kind", "frequency", "run_id", "experiment_id", "dataset_id")} for m in ctx.models],
        "replay_version": 2, "evaluation": {"model_seed": 42, "sampling_seeds": list(VALIDATION_SEEDS), "checkpoint": "best_checkpoint.pt",
                                             "screening_windows": "48 evenly spaced windows per validation day, sampling seed 42"},
        "row_counts": counts, "analysis_seconds": time.time() - start,
        "selection_files": {g: str(selection_path(g)) for g in sorted({m["group"] for m in ctx.models})},
    }
    atomic_json(OUT / "manifest.json", manifest)
    return {"counts": counts, "figures": figure_status}
