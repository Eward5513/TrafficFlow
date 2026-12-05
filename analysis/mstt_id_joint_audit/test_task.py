"""Stage ``test``: replay the unmodified checkpoint and the validation-locked picks on the test split.

The test split decides nothing. ``locked.json`` was written by the full-validation stage from validation
numbers alone; this stage scores exactly those conditions, reconciles the unmodified checkpoint with the
saved test metrics, and reports how the validation verdicts hold up.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.mstt_id_joint_audit import common, replay_common as rc, scoring


def run(frequency: str, run_dir: Path, root: Path, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    static = Path(root) / "static" / frequency
    out = common.stage_dir(root, "test", frequency)
    checkpoint_hash = common.file_sha256(run_dir / "best_checkpoint.pt")
    if not common.marker_ok(root, "full", frequency, checkpoint_hash):
        raise SystemExit("full validation stage is missing or belongs to another checkpoint")
    locked = common.read_json(Path(root) / "full" / frequency / "locked.json", {})
    library = rc.Library(static)
    run_, model, road, week, decile = rc.open_for_replay(run_dir, device)
    parameter_hash = scoring.parameter_sha256(model)
    ledger = rc.Ledger(out / "ledger_test.jsonl", checkpoint_hash, "test", "full")

    names: dict[str, list[str]] = {}
    for key, pick in locked.get("picks", {}).items():
        if pick.get("cid"):
            names.setdefault(pick["cid"], []).append(key)
    work = [("original", {"table": "none", "kind": "original"}, None)]
    for name in sorted(names):
        parts = name.split("|")
        if parts[0] == "joint":
            nid_cid = "|".join(parts[1:]).split("|tow|")[0]
            tow_cid = "tow|" + "|".join(parts[1:]).split("|tow|")[1]
            work.append((name, {"table": "joint", "kind": "candidate_pair", "cid": name, "family": "joint"},
                         {"road": library.table("nid", nid_cid.split("|", 1)[1]), "week": library.table("tow", tow_cid.split("|", 1)[1])}))
        else:
            which, cid = name.split("|", 1)
            work.append((name, {**rc.candidate_meta(which, library.static(which, cid)), "cid": name},
                         {"road" if which == "nid" else "week": library.table(which, cid)}))
    with scoring.unchanged(model, run_dir):
        rc.score_all(run_, model, ledger, work, decile, f"test {frequency}")
    baseline = ledger.get("original")
    stored = json.loads((run_dir / "test_sampling_metrics.json").read_text(encoding="utf-8"))
    reconciliation = scoring.reconcile(baseline, stored)
    if not reconciliation["within_tolerance"]:
        common.atomic_json(out / "manifest.json", {"status": "failed_reconciliation", "checkpoint_sha256": checkpoint_hash,
                                                    "reconciliation": reconciliation})
        raise SystemExit(f"original test inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}")

    rows = []
    for name, row in ledger.items.items():
        picked_by = names.get(name, [])
        for item in rc.metric_rows("test", "full", name, row, baseline):
            rows.append({"frequency": frequency, **item, "locked_as": " ".join(picked_by)})
    common.write_csv(out / "frozen_replay_test.csv", rows)

    verdicts = []
    for name, keys in sorted(names.items()):
        for key in keys:
            pick = locked["picks"][key]
            tolerance = float(pick["relative_tolerance"])
            row = ledger.get(name)
            delta = float(row["mean"]["inflow_mae"]) - float(baseline["mean"]["inflow_mae"])
            relative = delta / float(baseline["mean"]["inflow_mae"])
            checks = rc.secondary_checks(row, baseline, tolerance)
            verdicts.append({"frequency": frequency, "pick": key, "cid": name, "table": pick["table"], "tolerance": tolerance,
                             "effective_params": pick.get("effective_params"),
                             "validation_relative_delta": pick.get("validation_relative_delta"), "test_relative_delta": relative,
                             "test_within_tolerance": bool(relative <= tolerance + 1e-12), "test_delta_inflow_mae": delta, **checks})
    common.write_csv(out / "locked_pick_verdicts.csv", verdicts)
    if scoring.parameter_sha256(model) != parameter_hash or common.file_sha256(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the checkpoint parameters or file")
    common.atomic_json(out / "manifest.json", {"status": "complete", "frequency": frequency, "checkpoint_sha256": checkpoint_hash,
                                                "parameter_sha256": parameter_hash, "reconciliation": reconciliation,
                                                "conditions": sorted(ledger.items), "locked_picks": locked.get("picks")})
    return {"status": "complete", "conditions": len(ledger.items)}
