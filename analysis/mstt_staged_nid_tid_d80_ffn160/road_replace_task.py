"""Frozen road (NID) replacement on stage A: zero, shuffle, K-means representatives, random-group controls.

Same conditions, ledger, tolerance rule, and test policy as the single-axis multi-K intervention, scored by the
staged scorer (only the `road` table is replaced; the stage-A week slice stays the explicit zero). Test scores
only the original, the pre-fixed geometric K, and the validation-selected tolerance K values.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from analysis.mstt_id_pretrain import intervene_multik as im
from analysis.mstt_id_pretrain import multik
from analysis.mstt_staged_nid_tid_d80_ffn160 import common, scoring


def run(frequency: str, a_dir: Path, output_root: Path, device: str) -> dict:
    a_dir = Path(a_dir)
    cluster_dir = output_root / "road" / frequency
    out = output_root / "road_replace" / frequency
    checkpoint_hash = common.file_sha256(a_dir / "best_checkpoint.pt")
    done = common.read_json(out / "manifest.json", {})
    if done.get("status") == "complete" and done.get("checkpoint_sha256") == checkpoint_hash:
        return {"status": "complete", "cached": True}
    cluster = common.read_json(cluster_dir / "manifest.json", {})
    if cluster.get("status") != "complete" or cluster.get("checkpoint_sha256") != checkpoint_hash:
        raise SystemExit("road clustering is missing or belongs to another checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    run, model = scoring.open_run(a_dir, device)
    parameter_hash = scoring.parameter_sha256(model)
    table = model.embedding.identity_parameter("road").detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(np.load(cluster_dir / "embedding.npy"), table):
        raise SystemExit("clustered table is not the checkpoint road table")
    week_zero = bool((model.embedding.identity_parameter("week").detach() == 0).all())
    partitions = {k: im._load_k(cluster_dir / f"k_{k}", table) for k in multik.K_GRID}
    decile = scoring.deciles(a_dir)
    conditions = im._conditions(table, partitions)
    ledger = out / "validation_conditions.jsonl"
    scored = im._read_ledger(ledger, checkpoint_hash)
    started = time.time()
    for index, (name, meta, override) in enumerate(conditions):
        if name in scored:
            continue
        result = scoring.score_split(run, model, "validation", None if override is None else {"road": override}, decile)
        scored[name] = {"name": name, **meta, "per_seed": result["per_seed"], "mean": result["mean"], "buckets": result["buckets"]}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"checkpoint_sha256": checkpoint_hash, **scored[name]}, ensure_ascii=False) + "\n")
        print(f"[staged-road-replace] {frequency} {index + 1}/{len(conditions)} {name} "
              f"inflow={result['mean']['inflow_mae']:.5f} elapsed={time.time() - started:.0f}s", flush=True)
    stored = json.loads((a_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
    reconciliation = scoring.reconcile(scored["original"], stored)
    if not reconciliation["within_tolerance"]:
        common.atomic_json(out / "manifest.json", {"status": "failed_reconciliation", "checkpoint_sha256": checkpoint_hash,
                                                    "reconciliation": reconciliation})
        raise SystemExit(f"original validation inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}")
    curve = im._compression_curve(table, partitions, scored)
    selection = im._tolerance_selection(curve)
    geometric_k = int(cluster["clustering"]["raw16_geometric_optimum"]["k"])
    test_ks = sorted({geometric_k, *[item["k"] for item in selection.values() if item["k"] is not None]})
    test = {"original": scoring.score_split(run, model, "test", None, decile)}
    for k in test_ks:
        override = im._override_for(table, partitions, k, "representative")
        test[f"representative_k{k}"] = scoring.score_split(run, model, "test", {"road": override}, decile)
    if scoring.parameter_sha256(model) != parameter_hash or common.file_sha256(a_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replacement changed the checkpoint parameters or file")
    im._emit(out, a_dir, scored, test, curve, selection, geometric_k, test_ks, reconciliation,
             checkpoint_hash, parameter_hash, partitions, table, decile)
    manifest = common.read_json(out / "manifest.json", {})
    manifest.update({"staged_stage": "A", "replaced_table": "road", "week_slice_during_replacement": "explicit zero (stage A)",
                     "week_parameter_all_zero": week_zero, "frequency": frequency})
    common.atomic_json(out / "manifest.json", manifest)
    return {"status": "complete", "out": out.as_posix()}
