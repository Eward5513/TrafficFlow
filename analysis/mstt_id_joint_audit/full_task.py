"""Stage ``full``: five-sampling-seed validation of the screening finalists, thresholds, Pareto, locked picks.

Order: the unmodified checkpoint is scored first and must reproduce the saved validation inflow MAE within
``RECONCILE_ATOL`` for every seed (and the saved lineage must match), otherwise the stage stops. Then the
basic interventions, the finalists of each table, and the joint pairs. Selection here uses validation numbers
only; ``locked.json`` is what the test stage reads.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.mstt_id_joint_audit import common, replay_common as rc, scoring, supplement

MAX_PAIRS = 4
PAIR_TOLERANCES = (0.01, 0.02, 0.05, 0.10)
LOCK_TOLERANCES = (0.005, 0.01, 0.02, 0.05)


def lineage_check(run_, model, run_dir: Path) -> dict:
    from MSTT import staged_identity

    saved = common.read_json(common.joint_dir(run_dir) / "lineage.json", {})
    current = staged_identity.lineage_record(run_, model)
    mismatches = {}
    for key in staged_identity._LINEAGE_MATCH:
        if key == "data_file_sha256" and current.get(key) in (None, ""):
            continue
        if saved.get(key) != current.get(key):
            mismatches[key] = {"saved": saved.get(key), "current": current.get(key)}
    return {"checked_keys": [key for key in staged_identity._LINEAGE_MATCH], "mismatches": mismatches, "ok": not mismatches and bool(saved)}


def delta(ledger: rc.Ledger, name: str, seed: str = "mean") -> float:
    row, base = ledger.get(name), ledger.get("original")
    pick = (lambda item: item["mean"]) if seed == "mean" else (lambda item: item["per_seed"][seed])
    return float(pick(row)["inflow_mae"]) - float(pick(base)["inflow_mae"])


def nonadditivity(ledger: rc.Ledger, triples: list[tuple[str, str, str, str]]) -> list[dict]:
    """J = joint delta - NID delta - TOW delta (inflow MAE, positive is worse). triples: (label, nid, tow, joint)."""
    rows = []
    base = ledger.get("original")
    seeds = [*base["per_seed"], "mean"]
    for label, nid, tow, joint in triples:
        if not all(ledger.get(name) for name in (nid, tow, joint)):
            continue
        for seed in seeds:
            d_nid, d_tow, d_joint = delta(ledger, nid, seed), delta(ledger, tow, seed), delta(ledger, joint, seed)
            rows.append({"label": label, "nid_condition": nid, "tow_condition": tow, "joint_condition": joint, "seed": seed,
                         "delta_nid": d_nid, "delta_tow": d_tow, "delta_joint": d_joint, "delta_sum_of_singles": d_nid + d_tow,
                         "J": d_joint - d_nid - d_tow,
                         "J_over_joint_delta": (d_joint - d_nid - d_tow) / d_joint if abs(d_joint) > 1e-12 else None,
                         "interpretation": "J>0: the two replacements hurt more together than separately (shared information); "
                                           "J<0: they partly cancel; J=0: additive"})
    return rows


def lock_picks(ledger: rc.Ledger, baseline: dict) -> dict:
    tables = {"nid": rc.candidate_table_rows(ledger, "nid", baseline), "tow": rc.candidate_table_rows(ledger, "tow", baseline)}
    pairs = []
    for name, row in ledger.items.items():
        if row.get("table") == "joint" and row.get("kind") == "candidate_pair":
            mae = float(row["mean"]["inflow_mae"])
            ref = float(baseline["mean"]["inflow_mae"])
            pairs.append({"cid": name, "family": "joint", "effective_params": float(row["effective_params"]), "inflow_mae": mae,
                          "delta": mae - ref, "relative_delta": (mae - ref) / ref})
    tables["joint"] = pairs
    picks: dict[str, dict] = {}
    for which, rows in tables.items():
        for tolerance in LOCK_TOLERANCES:
            ok = [row for row in rows if row["relative_delta"] <= tolerance + 1e-12]
            best = min(ok, key=lambda row: (row["effective_params"], row["inflow_mae"], row["cid"])) if ok else None
            entry = {"table": which, "relative_tolerance": tolerance, "cid": None if best is None else best["cid"]}
            if best is not None:
                entry.update({"effective_params": best["effective_params"], "validation_relative_delta": best["relative_delta"],
                              "validation_secondary": rc.secondary_checks(ledger.get(best["cid"]), baseline, tolerance)})
            picks[f"{which}@{tolerance}"] = entry
    return {"selection_data": "validation, five sampling seeds, fully validated finalists only", "tolerances": list(LOCK_TOLERANCES),
            "picks": picks,
            "test_policy": "test replays the unmodified checkpoint and exactly these picks; no candidate is chosen, re-ranked or dropped by test"}


def run(frequency: str, run_dir: Path, root: Path, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    static, screen_out = Path(root) / "static" / frequency, Path(root) / "screen" / frequency
    out = common.stage_dir(root, "full", frequency)
    checkpoint_hash = common.file_sha256(run_dir / "best_checkpoint.pt")
    if not common.marker_ok(root, "screen", frequency, checkpoint_hash):
        raise SystemExit("screen stage is missing or belongs to another checkpoint")
    chosen = common.read_json(screen_out / "finalists.json", {})
    library = rc.Library(static)
    run_, model, road, week, decile = rc.open_for_replay(run_dir, device)
    parameter_hash = scoring.parameter_sha256(model)
    lineage = lineage_check(run_, model, run_dir)
    if not lineage["ok"]:
        common.atomic_json(out / "manifest.json", {"status": "failed_lineage", "checkpoint_sha256": checkpoint_hash, "lineage": lineage})
        raise SystemExit(f"lineage differs from the saved run: {lineage['mismatches']}")
    ledger = rc.Ledger(out / "ledger_full.jsonl", checkpoint_hash, "validation", "full")
    basic = {name: (meta, overrides) for name, meta, overrides in rc.interventions(road, week)}
    with scoring.unchanged(model, run_dir):
        rc.score_all(run_, model, ledger, [("original", *basic["original"])], decile, f"full {frequency}")
        stored = json.loads((run_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
        reconciliation = scoring.reconcile(ledger.get("original"), stored)
        if not reconciliation["within_tolerance"]:
            common.atomic_json(out / "manifest.json", {"status": "failed_reconciliation", "checkpoint_sha256": checkpoint_hash,
                                                        "reconciliation": reconciliation})
            raise SystemExit(f"original validation inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}")

        pairs = [item for item in chosen.get("joint", [])
                 if item["nid_tolerance"] == item["tow_tolerance"] and item["nid_tolerance"] in PAIR_TOLERANCES][:MAX_PAIRS]
        single = {"nid": list(chosen.get("nid", [])), "tow": list(chosen.get("tow", []))}
        for item in pairs:
            for which, key in (("nid", "nid_cid"), ("tow", "tow_cid")):
                if item[key] not in single[which]:
                    single[which].append(item[key])
        work = [(name, *basic[name]) for name in rc.FULL_VALIDATION_INTERVENTIONS if name != "original"]
        for which, table_key in (("nid", "road"), ("tow", "week")):
            for name in single[which]:
                cid = name.split("|", 1)[1]
                work.append((name, {**rc.candidate_meta(which, library.static(which, cid)), "cid": name}, {table_key: library.table(which, cid)}))
        for item in pairs:
            nid_cid, tow_cid = item["nid_cid"], item["tow_cid"]
            name = f"joint|{nid_cid}|{tow_cid}"
            effective = float(library.static("nid", nid_cid.split("|", 1)[1])["effective_params"]) + \
                float(library.static("tow", tow_cid.split("|", 1)[1])["effective_params"])
            work.append((name, {"table": "joint", "kind": "candidate_pair", "cid": name, "nid_cid": nid_cid, "tow_cid": tow_cid,
                                "nid_tolerance": item["nid_tolerance"], "tow_tolerance": item["tow_tolerance"], "role": "compression",
                                "effective_params": effective, "family": "joint"},
                         {"road": library.table("nid", nid_cid.split("|", 1)[1]), "week": library.table("tow", tow_cid.split("|", 1)[1])}))
        rc.score_all(run_, model, ledger, work, decile, f"full {frequency}")

    baseline = ledger.get("original")
    metric_rows, bucket_rows = [], []
    for name, row in ledger.items.items():
        metric_rows.extend({"frequency": frequency, **item} for item in rc.metric_rows("validation", "full", name, row, baseline))
        if name != "original":
            bucket_rows.extend({"frequency": frequency, **item} for item in scoring.bucket_rows(name, baseline, row))
    common.write_csv(out / "frozen_replay_validation.csv", metric_rows)
    common.write_csv(out / "scenario_error_comparison.csv", bucket_rows)

    triples = [("zero", "nid_zero", "tow_zero", "joint_zero"), ("global_mean", "nid_mean", "tow_mean", "joint_mean"),
               ("shuffle_s101", "nid_shuffle_s101", "tow_shuffle_s101", "joint_shuffle_s101")]
    triples += [(f"pair_tol_{item['nid_tolerance']}", item["nid_cid"], item["tow_cid"], f"joint|{item['nid_cid']}|{item['tow_cid']}")
                for item in pairs]
    nonadd = nonadditivity(ledger, triples)
    common.write_csv(out / "identity_nonadditivity.csv", [{"frequency": frequency, **row} for row in nonadd])

    joint_rows = []
    for item in pairs:
        name = f"joint|{item['nid_cid']}|{item['tow_cid']}"
        row = ledger.get(name)
        if row is None:
            continue
        tolerance = float(item["nid_tolerance"])
        joint_rows.append({
            "frequency": frequency, "joint_condition": name, "nid_condition": item["nid_cid"], "tow_condition": item["tow_cid"],
            "tolerance": tolerance, "effective_params": row["effective_params"], "inflow_mae": row["mean"]["inflow_mae"],
            "delta_inflow_mae": delta(ledger, name), "relative_delta": delta(ledger, name) / float(baseline["mean"]["inflow_mae"]),
            "delta_nid_alone": delta(ledger, item["nid_cid"]), "delta_tow_alone": delta(ledger, item["tow_cid"]),
            **rc.secondary_checks(row, baseline, tolerance)})
    common.write_csv(out / "joint_compression_intervention.csv", joint_rows)

    threshold_rows, pareto_rows = [], []
    for which in ("nid", "tow"):
        rows = rc.candidate_table_rows(ledger, which, baseline)
        for item in rc.thresholds(rows):
            checks = {}
            if item["cid"] is not None:
                tolerance = item["tolerance"] if item["tolerance_kind"] == "relative" else item["tolerance"] / float(baseline["mean"]["inflow_mae"])
                checks = rc.secondary_checks(ledger.get(item["cid"]), baseline, tolerance)
            threshold_rows.append({"frequency": frequency, "table": which, **item, **checks,
                                   "scope": "fully validated finalists only; candidates that were only screened are not eligible"})
        for item in rc.pareto(rows):
            pareto_rows.append({"frequency": frequency, "table": which, **item})
    joint_candidates = [{"cid": row["joint_condition"], "family": "joint", "effective_params": row["effective_params"],
                         "inflow_mae": row["inflow_mae"], "delta": row["delta_inflow_mae"], "relative_delta": row["relative_delta"]}
                        for row in joint_rows]
    for item in rc.thresholds(joint_candidates):
        threshold_rows.append({"frequency": frequency, "table": "joint", **item, "scope": "joint pairs scored on the full validation"})
    for item in rc.pareto(joint_candidates):
        pareto_rows.append({"frequency": frequency, "table": "joint", **item})
    common.write_csv(out / "compression_thresholds.csv", threshold_rows)
    common.write_csv(out / "compression_pareto_frontier.csv", pareto_rows)

    locked = lock_picks(ledger, baseline)
    common.atomic_json(out / "locked.json", locked)

    supplement_status = {}
    try:
        adaptive0, standalone = supplement.run(frequency, out, decile, device)
        common.write_csv(out / "adaptive0_nid_intervention.csv", [{"frequency": frequency, **row} for row in adaptive0])
        common.write_csv(out / "standalone_nid_intervention.csv", [{"frequency": frequency, **row} for row in standalone])
        supplement_status = {"status": "complete"}
    except Exception as error:  # the main audit stays valid; the failure is recorded and the report shows it
        supplement_status = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        print(f"[joint-audit] supplement failed: {supplement_status['error']}", flush=True)

    if scoring.parameter_sha256(model) != parameter_hash or common.file_sha256(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the checkpoint parameters or file")
    after_road = model.embedding.identity_parameter("road").detach().cpu().numpy()
    after_week = model.embedding.identity_parameter("week").detach().cpu().numpy()
    if not (np.array_equal(after_road, road) and np.array_equal(after_week, week)):
        raise SystemExit("an override leaked into the stored tables")
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "checkpoint_sha256": checkpoint_hash, "parameter_sha256": parameter_hash,
        "reconciliation": reconciliation, "lineage": lineage, "conditions": len(ledger.items), "nid_finalists": single["nid"],
        "tow_finalists": single["tow"], "pairs": pairs, "supplement": supplement_status,
        "delta_definition": "condition minus the same checkpoint's unmodified output; positive is worse",
    })
    return {"status": "complete", "conditions": len(ledger.items)}
