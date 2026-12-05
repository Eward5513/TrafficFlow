"""Frozen replay on the finished stage-B checkpoint (GPU, eval only, nothing is trained or written back).

1. Table interventions, one table at a time, against the same checkpoint's unmodified output on the same
   validation windows: TID zero, TID shuffled, NID zero, NID shuffled. Paired delta inflow MAE and signed bias,
   bucketed by hour of day, train-flow decile of the road, and last-slice zero/positive observation.
2. Static-screen candidates for the TID table (Fourier, spline, low-rank calendar, K-means, controls) swapped in
   while NID stays untouched. Validation scores every candidate; `locked_scheme.json` is written from
   validation alone, and only then does test score the original plus the locked candidates.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from analysis.mstt_staged_nid_tid_d80_ffn160 import common, scoring

SHUFFLE_SEEDS = (101, 102, 103)
TOLERANCES = (0.01, 0.02, 0.05)
PRIMARY_TOLERANCE = 0.02
METRICS = ("mae", "rmse", "wape", "inflow_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias",
           "outflow_mae", "accumulation_start_mae", "accumulation_end_mae")


def interventions(road: np.ndarray, week: np.ndarray) -> list[tuple[str, dict, dict | None]]:
    items: list[tuple[str, dict, dict | None]] = [("original", {"table": None, "kind": "original"}, None)]
    items.append(("tid_zero", {"table": "week", "kind": "zero"}, {"week": np.zeros_like(week)}))
    items.append(("nid_zero", {"table": "road", "kind": "zero"}, {"road": np.zeros_like(road)}))
    for seed in SHUFFLE_SEEDS:
        items.append((f"tid_shuffle_s{seed}", {"table": "week", "kind": "shuffle", "seed": seed},
                      {"week": week[np.random.default_rng(seed).permutation(week.shape[0])]}))
    for seed in SHUFFLE_SEEDS:
        items.append((f"nid_shuffle_s{seed}", {"table": "road", "kind": "shuffle", "seed": seed},
                      {"road": road[np.random.default_rng(seed).permutation(road.shape[0])]}))
    return items


def _read_ledger(path: Path, checkpoint_hash: str) -> dict:
    scored = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("checkpoint_sha256") == checkpoint_hash:
                    scored[row["name"]] = row
    return scored


def _score(run, model, split, overrides, decile):
    result = scoring.score_split(run, model, split, overrides, decile)
    return {"per_seed": result["per_seed"], "mean": result["mean"], "buckets": result["buckets"]}


def _metric_rows(split: str, name: str, meta: dict, payload: dict, baseline: dict) -> list[dict]:
    rows = []
    for seed, metrics in [*payload["per_seed"].items(), ("mean", payload["mean"])]:
        reference = baseline["mean"] if seed == "mean" else baseline["per_seed"][seed]
        row = {"split": split, "condition": name, **{key: value for key, value in meta.items() if key != "buckets"}, "seed": seed}
        for key in METRICS:
            row[key] = metrics.get(key)
        row["delta_inflow_mae"] = float(metrics["inflow_mae"]) - float(reference["inflow_mae"])
        row["relative_delta_inflow_mae"] = row["delta_inflow_mae"] / float(reference["inflow_mae"])
        row["delta_inflow_signed_bias"] = float(metrics["inflow_signed_bias"]) - float(reference["inflow_signed_bias"])
        rows.append(row)
    return rows


def lock_scheme(plan: list[dict], static_rows: dict, scored: dict) -> dict:
    """Pick, from validation only, the smallest stored budget per family and tolerance; one primary scheme overall."""
    original = float(scored["original"]["mean"]["inflow_mae"])
    candidates = []
    for item in plan:
        if item["role"] != "compression" or item["cid"] not in scored:
            continue
        row = static_rows[item["cid"]]
        mae = float(scored[item["cid"]]["mean"]["inflow_mae"])
        candidates.append({"cid": item["cid"], "family": item["family"], "effective_params": float(row["effective_params"]),
                           "validation_inflow_mae": mae, "relative_delta": (mae - original) / original})
    picks: dict[str, dict] = {}
    for tolerance in TOLERANCES:
        label = f"{int(round(tolerance * 100))}pct"
        for family in sorted({row["family"] for row in candidates}):
            ok = [row for row in candidates if row["family"] == family and row["relative_delta"] <= tolerance]
            picks[f"{family}|{label}"] = (min(ok, key=lambda row: (row["effective_params"], row["validation_inflow_mae"], row["cid"]))
                                          if ok else {"cid": None, "note": "no candidate within tolerance on validation"})
        ok = [row for row in candidates if row["relative_delta"] <= tolerance]
        picks[f"overall|{label}"] = (min(ok, key=lambda row: (row["effective_params"], row["validation_inflow_mae"], row["cid"]))
                                     if ok else {"cid": None, "note": "no candidate within tolerance on validation"})
    primary = picks[f"overall|{int(round(PRIMARY_TOLERANCE * 100))}pct"]
    return {"rule": "smallest effective parameter count with validation inflow MAE within the tolerance of the original, per family and overall",
            "tolerances": list(TOLERANCES), "primary_tolerance": PRIMARY_TOLERANCE, "primary": primary, "picks": picks,
            "test_policy": "test scores the original and the locked picks only; it never changes them"}


def run(frequency: str, b_dir: Path, output_root: Path, device: str) -> dict:
    b_dir = Path(b_dir)
    week_dir = output_root / "week" / frequency
    out = output_root / "frozen" / frequency
    checkpoint_hash = common.file_sha256(b_dir / "best_checkpoint.pt")
    done = common.read_json(out / "manifest.json", {})
    if done.get("status") == "complete" and done.get("checkpoint_sha256") == checkpoint_hash:
        return {"status": "complete", "cached": True}
    week_manifest = common.read_json(week_dir / "manifest.json", {})
    if week_manifest.get("status") != "complete" or week_manifest.get("checkpoint_sha256") != checkpoint_hash:
        raise SystemExit("week static screen is missing or belongs to another checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    run_, model = scoring.open_run(b_dir, device)
    parameter_hash = scoring.parameter_sha256(model)
    road = model.embedding.identity_parameter("road").detach().cpu().numpy().astype(np.float32)
    week = model.embedding.identity_parameter("week").detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(np.load(week_dir / "week_table.npy"), week):
        raise SystemExit("registered week table is not the checkpoint week table")
    decile = scoring.deciles(b_dir)
    candidates = common.read_json(week_dir / "candidates.json")["candidates"]
    static_rows = {row["cid"]: row for row in candidates}
    plan = common.read_json(week_dir / "replay_plan.json")["plan"]
    libraries: dict[str, object] = {}

    def candidate_table(item: dict) -> np.ndarray:
        if item["lib"] not in libraries:
            libraries[item["lib"]] = np.load(week_dir / item["lib"])
        return np.asarray(libraries[item["lib"]][f"t{item['index']}"], dtype=np.float32)

    ledger = out / "validation_conditions.jsonl"
    scored = _read_ledger(ledger, checkpoint_hash)
    work = [(name, meta, overrides) for name, meta, overrides in interventions(road, week)]
    work += [(item["cid"], {"table": "week", "kind": "candidate", "family": item["family"], "role": item["role"]},
              {"week": candidate_table(item)}) for item in plan if item["cid"] != "original"]
    started = time.time()
    for index, (name, meta, overrides) in enumerate(work):
        if name in scored:
            continue
        payload = _score(run_, model, "validation", overrides, decile)
        scored[name] = {"name": name, **meta, **payload}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"checkpoint_sha256": checkpoint_hash, **scored[name]}, ensure_ascii=False) + "\n")
        print(f"[staged-frozen] {frequency} {index + 1}/{len(work)} {name} inflow={payload['mean']['inflow_mae']:.5f} "
              f"elapsed={time.time() - started:.0f}s", flush=True)
    stored = json.loads((b_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
    reconciliation = scoring.reconcile(scored["original"], stored)
    if not reconciliation["within_tolerance"]:
        common.atomic_json(out / "manifest.json", {"status": "failed_reconciliation", "checkpoint_sha256": checkpoint_hash,
                                                    "reconciliation": reconciliation})
        raise SystemExit(f"original validation inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}")

    baseline = scored["original"]
    intervention_names = [name for name, _, _ in interventions(road, week)]
    metric_rows, bucket_rows = [], []
    for name in intervention_names:
        metric_rows.extend(_metric_rows("validation", name, {k: v for k, v in scored[name].items()
                                                              if k in {"table", "kind", "seed"}}, scored[name], baseline))
        if name != "original":
            bucket_rows.extend(scoring.bucket_rows(name, baseline, scored[name]))
    common.write_csv(out / "intervention_validation.csv", metric_rows)
    common.write_csv(out / "intervention_buckets.csv", bucket_rows)

    replay_rows = []
    for item in plan:
        if item["cid"] not in scored:
            continue
        static = static_rows[item["cid"]]
        meta = {"cid": item["cid"], "family": item["family"], "role": item["role"], "budget_tag": item.get("budget_tag"),
                "effective_params": static["effective_params"], "n_float": static["n_float"], "storage_bytes": static["storage_bytes"],
                "compression_ratio": None if static["effective_params"] is None else static["effective_params"] / week.size,
                "static_rel_frobenius": static["metrics"]["rel_frobenius"], "static_linear_cka": static["metrics"]["linear_cka"]}
        replay_rows.extend(_metric_rows("validation", item["cid"], meta, scored[item["cid"]], baseline))
    common.write_csv(out / "replay_validation.csv", replay_rows)

    locked = lock_scheme(plan, static_rows, scored)
    common.atomic_json(out / "locked_scheme.json", locked)
    test_names = sorted({pick["cid"] for pick in locked["picks"].values() if pick.get("cid")})
    test = {"original": _score(run_, model, "test", None, decile)}
    by_cid = {item["cid"]: item for item in plan}
    for cid in test_names:
        test[cid] = _score(run_, model, "test", {"week": candidate_table(by_cid[cid])}, decile)
    test_rows = []
    for name, payload in test.items():
        static = static_rows.get(name, {})
        meta = {"cid": name, "family": by_cid.get(name, {}).get("family", "original"),
                "effective_params": static.get("effective_params")}
        test_rows.extend(_metric_rows("test", name, meta, payload, test["original"]))
    common.write_csv(out / "replay_test.csv", test_rows)

    if scoring.parameter_sha256(model) != parameter_hash or common.file_sha256(b_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the checkpoint parameters or file")
    after_week = model.embedding.identity_parameter("week").detach().cpu().numpy()
    after_road = model.embedding.identity_parameter("road").detach().cpu().numpy()
    if not (np.array_equal(after_week, week) and np.array_equal(after_road, road)):
        raise SystemExit("an override leaked into the stored tables")
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "run_dir": b_dir.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "parameter_sha256": parameter_hash, "checkpoint_unchanged": True, "tables_restored": True,
        "reconciliation": reconciliation, "validation_conditions": sorted(scored), "test_conditions": sorted(test),
        "shuffle_seeds": list(SHUFFLE_SEEDS), "delta_definition": "condition minus the same checkpoint's unmodified output; positive is worse",
        "bucket_definitions": {"hour": "target slot // 12", "train_flow_decile": "equal-count rank deciles of road train-window mean target inflow",
                               "last_slice_observation": "speed_observation_count of the last history step > 0",
                               "counts": "pooled over the five sampling seeds"},
        "locked_primary": locked["primary"], "test_policy": locked["test_policy"],
    })
    return {"status": "complete", "out": out.as_posix()}
