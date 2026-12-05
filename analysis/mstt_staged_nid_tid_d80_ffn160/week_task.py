"""CPU week-table (TID) structure of stage B and the static compression screen.

* Structure: `week[7,288,16]` of stage B against the independent single-axis week table of the same frequency
  (adjacent-slot distance versus shuffle, day/week boundary continuity, intraday spectrum, TOD/DOW ANOVA, CKA,
  distance correlation). Stage B's week starts from exact zeros, so the zero initial table carries no
  structure and its effective rank is not reported as one; only the learned table is described.
* Static screen: the existing candidate library (periodic Fourier, periodic B-spline, low-rank calendar
  decomposition, K-means representatives, controls) is fitted to the B week table and costed with the same
  storage rules. `replay_plan.json` lists the candidates that go to frozen replay: for every family and every
  nominal budget, the lowest reconstruction error within the budget. Validation labels play no role here.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from analysis.mstt_staged_nid_tid_d80_ffn160 import common
from analysis.mstt_staged_nid_tid_d80_ffn160.road_task import distance_correlation, linear_cka

GROUPS = ("controls", "fourier", "spline", "lowrank", "cluster")
NOMINAL_BUDGETS = (64, 128, 256, 512, 1024, 2048, 4096)


def train_flow(run_dir: Path) -> np.ndarray:
    directory = Path(run_dir) / "monitoring/identity/week"
    flow = np.load(directory / "train_network_inflow_by_date.npy").astype(np.float64)
    dates = [line.strip() for line in (directory / "train_dates.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if flow.shape != (len(dates), 288):
        raise RuntimeError(f"train network inflow {flow.shape} does not match {len(dates)} dates")
    weekdays = np.asarray([dt.date.fromisoformat(item.replace("_", "-")).weekday() for item in dates], dtype=np.int64)
    overall = flow.mean(axis=0)
    rows = np.empty((7, 288), dtype=np.float64)
    for weekday in range(7):
        chosen = weekdays == weekday
        rows[weekday] = flow[chosen].mean(axis=0) if chosen.any() else overall
    return rows.reshape(-1)


def support(run_dir: Path) -> dict[str, np.ndarray]:
    counts = np.load(Path(run_dir) / "monitoring/identity/week/support_counts.npz")
    history = np.asarray(counts["history_hits"], dtype=np.float64)
    target = np.asarray(counts["target_hits"], dtype=np.float64)
    return {"history": history, "target": target, "low_support": history < common.LOW_HISTORY_THRESHOLD}


def structure(label: str, table: np.ndarray) -> dict:
    from analysis.mstt_temporal_identity_compression_audit import temporal_statistics as stats

    identity, _, _ = stats.identity_row(label, "trained", table, "tid")
    continuity, _ = stats.continuity_rows(label, "trained", table, "tid")
    return {"identity": identity, "continuity": continuity, "anova": stats.anova_rows(label, table, "tid"),
            "spectrum": stats.spectrum_rows(label, "trained", table, "tid")}


def select_for_replay(rows: list[dict]) -> list[dict]:
    """Controls, TOD/DOW component probes, and per family/budget the lowest static error within the budget.

    Spectral-band and PCA-rank interventions of the single-axis audit stay in the static library but are not replayed."""
    chosen: dict[str, dict] = {}
    for row in rows:
        if row["role"] == "control" or row["family"] == "component_intervention":
            chosen[row["cid"]] = {"cid": row["cid"], "index": row["index"], "lib": row["lib"], "family": row["family"],
                                  "role": row["role"], "budget_tag": None}
    compression = [row for row in rows if row["role"] == "compression" and row["deployable"] and row["n_float"] is not None]
    for family in sorted({row["family"] for row in compression}):
        members = [row for row in compression if row["family"] == family]
        for budget in NOMINAL_BUDGETS:
            fit = [row for row in members if row["effective_params"] <= budget]
            if not fit:
                continue
            best = min(fit, key=lambda row: (row["metrics"]["rel_frobenius"], row["effective_params"], row["cid"]))
            entry = chosen.setdefault(best["cid"], {"cid": best["cid"], "index": best["index"], "lib": best["lib"],
                                                    "family": family, "role": "compression", "budget_tag": []})
            if entry["budget_tag"] is None:
                entry["budget_tag"] = []
            entry["budget_tag"].append(budget)
    return list(chosen.values())


def run(frequency: str, b_dir: Path, output_root: Path) -> dict:
    from analysis.mstt_temporal_identity_compression_audit.candidates import build_group
    from analysis.mstt_temporal_identity_compression_audit.static_stage import _meta

    b_dir = Path(b_dir)
    out = output_root / "week" / frequency
    out.mkdir(parents=True, exist_ok=True)
    table = common.week_table(b_dir)
    init = np.load(b_dir / "monitoring/identity/tables/week_init.npy")
    if table.shape != (2016, 16) or not np.isfinite(table).all():
        raise SystemExit(f"week table is {table.shape} or non-finite")
    checkpoint_hash = common.file_sha256(b_dir / "best_checkpoint.pt")
    init_zero = bool((init == 0).all())
    common.atomic_npy(out / "week_table.npy", table)
    common.atomic_npy(out / "week_7x288x16.npy", table.reshape(7, 288, 16))

    label = f"staged_B_{frequency}"
    report = {"staged_B": structure(label, table), "references": {}}
    comparisons = {}
    for batch in ("ffn96", "ffn64"):
        directory, status = common.reference_run(batch, "week", frequency)
        entry = {"status": status, "run_dir": None if directory is None else directory.as_posix()}
        if directory is not None:
            reference = common.week_table(directory)
            entry["checkpoint_sha256"] = common.file_sha256(directory / "best_checkpoint.pt")
            entry["linear_cka"] = linear_cka(table, reference)
            entry["distance_spearman"] = distance_correlation(table, reference)
            report["references"][batch] = structure(f"independent_week_{batch}_{frequency}", reference)
        comparisons[batch] = entry

    ctx = {"train_flow": train_flow(b_dir)}
    sup = support(b_dir)
    rows, skipped = [], []
    for group in GROUPS:
        candidates, skip = build_group(group, "tid", table, ctx)
        skipped.extend(skip)
        arrays = {}
        group_rows = []
        for index, candidate in enumerate(candidates):
            meta = _meta(candidate, index, table, sup, "tid")
            meta["lib"] = f"lib_{group}.npz"
            meta["group_name"] = group
            group_rows.append(meta)
            arrays[f"t{index}"] = np.asarray(candidate.table, dtype=np.float32)
            for name, value in candidate.coef.items():
                arrays[f"c{index}__{name}"] = np.asarray(value)
        common.atomic_npz(out / f"lib_{group}.npz", **arrays)
        rows.extend(group_rows)
        print(f"[staged-week] {frequency} {group}: {len(group_rows)} candidates", flush=True)
    ids = [row["cid"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate candidate ids")
    plan = select_for_replay(rows)
    common.atomic_json(out / "candidates.json", {"checkpoint_sha256": checkpoint_hash, "candidates": rows, "skipped": skipped})
    common.atomic_json(out / "replay_plan.json", {"checkpoint_sha256": checkpoint_hash, "nominal_budgets": list(NOMINAL_BUDGETS),
                                                   "rule": "per family and nominal budget: lowest rel_frobenius with effective_params <= budget",
                                                   "plan": plan})
    common.write_csv(out / "static_metrics.csv", [{
        "frequency": frequency, "cid": row["cid"], "family": row["family"], "method": row["method"], "role": row["role"],
        "deployable": row["deployable"], "n_float": row["n_float"], "n_index": row["n_index"], "index_bytes": row["index_bytes"],
        "storage_bytes": row["storage_bytes"], "effective_params": row["effective_params"],
        "compression_ratio": None if row["effective_params"] is None else row["effective_params"] / table.size,
        **{key: value for key, value in row["metrics"].items() if not isinstance(value, (list, dict))},
    } for row in rows])
    common.atomic_json(out / "structure.json", {**report, "comparisons": comparisons})
    common.atomic_json(out / "manifest.json", {
        "status": "complete", "frequency": frequency, "run_dir": b_dir.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "week_table_sha256": common.array_sha256(table), "init_all_zero": init_zero,
        "init_note": "stage B week starts at exact zeros; its zero spectrum and rank are not learned structure",
        "week_slot_encoding": "dow * 288 + tod; Monday 00:00 = 0, Sunday 23:55 = 2015",
        "candidates": len(rows), "replay_candidates": len(plan), "groups": list(GROUPS), "skipped": skipped,
        "references": comparisons, "original_parameters": int(table.size),
    })
    return {"status": "complete", "out": out.as_posix(), "candidates": len(rows), "replay": len(plan)}
