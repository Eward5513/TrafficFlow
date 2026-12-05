"""Stage ``screen``: fixed-validation screening replay (CPU, eval only, nothing is trained or written back).

Windows: sampling seed 42, validation days, 48 evenly spaced target slots per day (192 windows). Everything
here ranks and prunes; it never decides a verdict. Scored on that subset:

1. basic interventions of each table and of both (zero, global mean, shuffles, time shifts, weekday/weekend
   swap), so a joint effect can be compared with the sum of the single-table effects;
2. every screening candidate of the NID and TOW libraries, one table at a time;
3. diagnostics: low-rank residual recovery on top of coarse bases, single principal-direction removal and
   rescaling, and the TOW spectral-band interventions of the library;
4. joint combinations built from the screening picks at several relative tolerances.
It writes ``finalists.json`` for the full validation stage and the screening CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.mstt_id_joint_audit import common, nid_candidates, replay_common as rc, scoring

RESIDUAL_BASE_K = (4, 16, 64)
RESIDUAL_RANKS = (0, 1, 2, 4, 8, 16)
PCA_DIRECTIONS = 8
JOINT_TOLERANCES = (0.005, 0.01, 0.02, 0.05, 0.10)
FINALISTS_PER_TABLE = 5


def low_rank_add(base: np.ndarray, target: np.ndarray, rank: int) -> np.ndarray:
    residual = np.asarray(target, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    if rank <= 0:
        return np.asarray(base, dtype=np.float32)
    u, s, vt = np.linalg.svd(residual, full_matrices=False)
    r = min(rank, s.size)
    return (base + (u[:, :r] * s[:r]) @ vt[:r]).astype(np.float32)


def direction_tables(table: np.ndarray) -> list[tuple[str, dict, np.ndarray]]:
    values = np.asarray(table, dtype=np.float64)
    mean = values.mean(axis=0)
    u, s, vt = np.linalg.svd(values - mean, full_matrices=False)
    energy = s ** 2 / np.sum(s ** 2)
    out = []
    for k in range(min(PCA_DIRECTIONS, s.size)):
        component = np.outer(u[:, k] * s[k], vt[k])
        for label, factor in (("removed", 0.0), ("scaled_0p5", 0.5)):
            out.append((f"pc{k + 1}_{label}", {"pc": k + 1, "variant": label, "energy_share": float(energy[k]),
                                                "factor": factor}, (values - (1.0 - factor) * component).astype(np.float32)))
    return out


def tow_bases(week: np.ndarray) -> dict[str, np.ndarray]:
    cube = np.asarray(week, dtype=np.float64).reshape(7, 288, -1)
    mu = cube.mean(axis=(0, 1))
    a = cube.mean(axis=0) - mu
    b = cube.mean(axis=1) - mu
    mean = week.astype(np.float64).mean(axis=0)
    u, s, vt = np.linalg.svd(week - mean, full_matrices=False)
    return {"main_effects": (mu + a[None] + b[:, None]).reshape(week.shape),
            "pca_rank2": (u[:, :2] * s[:2]) @ vt[:2] + mean}


def screening_rows(ledger: rc.Ledger) -> list[dict]:
    baseline = ledger.get("original")
    rows = []
    for name, row in ledger.items.items():
        rows.extend(rc.metric_rows("validation", "screen", name, row, baseline)[-1:])
    return rows


def pick(rows: list[dict], tolerance: float) -> dict | None:
    ok = [row for row in rows if row["relative_delta"] <= tolerance]
    return min(ok, key=lambda row: (row["effective_params"], row["inflow_mae"], row["cid"])) if ok else None


def finalists(ledger: rc.Ledger, baseline: dict) -> dict:
    """Per table: the screening Pareto frontier (thinned to evenly spread points) plus the smallest candidate within 5% per family."""
    out: dict[str, list[str]] = {}
    for which in ("nid", "tow"):
        rows = rc.candidate_table_rows(ledger, which, baseline)
        frontier = rc.pareto(rows)
        chosen: list[str] = []
        if frontier:
            positions = np.unique(np.round(np.linspace(0, len(frontier) - 1, min(FINALISTS_PER_TABLE, len(frontier)))).astype(int))
            chosen = [frontier[int(index)]["cid"] for index in positions]
        for family in sorted({row["family"] for row in rows}):
            member = pick([row for row in rows if row["family"] == family], 0.05)
            if member is not None and member["cid"] not in chosen and len(chosen) < FINALISTS_PER_TABLE + 3:
                chosen.append(member["cid"])
        out[which] = chosen
    return out


def joint_combos(ledger: rc.Ledger, baseline: dict) -> list[tuple[str, str, float, float]]:
    nid = rc.candidate_table_rows(ledger, "nid", baseline)
    tow = rc.candidate_table_rows(ledger, "tow", baseline)
    combos: list[tuple[str, str, float, float]] = []
    for tolerance in JOINT_TOLERANCES:
        a, b = pick(nid, tolerance), pick(tow, tolerance)
        if a and b:
            combos.append((a["cid"], b["cid"], tolerance, tolerance))
    for t_nid, t_tow in ((0.01, 0.05), (0.05, 0.01)):
        a, b = pick(nid, t_nid), pick(tow, t_tow)
        if a and b:
            combos.append((a["cid"], b["cid"], t_nid, t_tow))
    seen, unique = set(), []
    for item in combos:
        if item[:2] not in seen:
            seen.add(item[:2])
            unique.append(item)
    return unique


def run(frequency: str, run_dir: Path, root: Path, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    static = Path(root) / "static" / frequency
    out = common.stage_dir(root, "screen", frequency)
    checkpoint_hash = common.file_sha256(run_dir / "best_checkpoint.pt")
    if not common.marker_ok(root, "static", frequency, checkpoint_hash):
        raise SystemExit("static stage is missing or belongs to another checkpoint")
    library = rc.Library(static)
    run_, model, road, week, decile = rc.open_for_replay(run_dir, device)
    ledger = rc.Ledger(out / "ledger_screen.jsonl", checkpoint_hash, "validation", "screen")
    with scoring.unchanged(model, run_dir):
        work = [(name, meta, overrides) for name, meta, overrides in rc.interventions(road, week)]
        for which, key in (("nid", "road"), ("tow", "week")):
            for item in library.plan[which]:
                row = library.static(which, item["cid"])
                work.append((f"{which}|{item['cid']}", {**rc.candidate_meta(which, row), "cid": f"{which}|{item['cid']}"},
                             {key: library.table(which, item["cid"])}))
        for cid, row in library.rows["tow"].items():
            if row["role"] == "intervention" and row["family"] != "component_intervention" and f"tow|{cid}" not in {w[0] for w in work}:
                work.append((f"tow|{cid}", {"table": "tow", "kind": "band_or_rank_intervention", "cid": f"tow|{cid}", "family": row["family"],
                                            "role": "intervention"}, {"week": library.table("tow", cid)}))
        for k in RESIDUAL_BASE_K:
            base = library.table("nid", f"B|kmeans_centroid|k={k}")
            for rank in RESIDUAL_RANKS:
                work.append((f"residual|nid|centroid_k{k}|top{rank}", {"table": "nid", "kind": "residual_recovery", "base": f"centroid_k{k}", "rank": rank},
                             {"road": low_rank_add(base, road, rank)}))
        for label, base in tow_bases(week).items():
            for rank in RESIDUAL_RANKS:
                work.append((f"residual|tow|{label}|top{rank}", {"table": "tow", "kind": "residual_recovery", "base": label, "rank": rank},
                             {"week": low_rank_add(base, week, rank)}))
        for which, table, key in (("nid", road, "road"), ("tow", week, "week")):
            for name, meta, replaced in direction_tables(table):
                work.append((f"direction|{which}|{name}", {"table": which, "kind": "pca_direction", **meta}, {key: replaced}))
        rc.score_all(run_, model, ledger, work, decile, f"screen {frequency}")
        baseline = ledger.get("original")
        combos = joint_combos(ledger, baseline)
        extra = []
        for nid_cid, tow_cid, t_nid, t_tow in combos:
            name = f"joint|{nid_cid}|{tow_cid}"
            extra.append((name, {"table": "joint", "kind": "candidate_pair", "cid": name, "nid_cid": nid_cid, "tow_cid": tow_cid,
                                 "nid_tolerance": t_nid, "tow_tolerance": t_tow, "role": "compression",
                                 "effective_params": ledger.get(nid_cid)["effective_params"] + ledger.get(tow_cid)["effective_params"],
                                 "family": "joint"},
                          {"road": library.table("nid", nid_cid.split("|", 1)[1]), "week": library.table("tow", tow_cid.split("|", 1)[1])}))
        rc.score_all(run_, model, ledger, extra, decile, f"screen-joint {frequency}")
    chosen = finalists(ledger, baseline)
    chosen["joint"] = [{"nid_cid": a, "tow_cid": b, "nid_tolerance": ta, "tow_tolerance": tb} for a, b, ta, tb in combos]
    chosen["rule"] = ("screen Pareto frontier (<= 5 points evenly spread) plus the smallest candidate within 5% of each family; joint pairs "
                      "from per-table picks at 0.5/1/2/5/10% and the two mixed 1%/5% pairs")
    common.atomic_json(out / "finalists.json", chosen)
    screen = screening_rows(ledger)
    common.write_csv(out / "frozen_replay_screening.csv", [{"frequency": frequency, **row} for row in screen])
    common.write_csv(out / "temporal_frequency_intervention.csv", [
        {"frequency": frequency, **row} for row in screen if row.get("table") == "tow" and row.get("kind") in
        ("band_or_rank_intervention", "candidate") and (row.get("role") == "intervention")])
    common.write_csv(out / "pca_direction_sensitivity.csv", [
        {"frequency": frequency, **row} for row in screen if row.get("kind") == "pca_direction"])
    common.write_csv(out / "residual_recovery_curves.csv", [
        {"frequency": frequency, **row} for row in screen if row.get("kind") == "residual_recovery"])
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "checkpoint_sha256": checkpoint_hash, "conditions": len(ledger.items),
        "subset": "sampling seed 42, 48 evenly spaced windows per validation day (192 windows)",
        "finalists": {key: value for key, value in chosen.items() if key != "rule"},
    })
    return {"status": "complete", "conditions": len(ledger.items)}
