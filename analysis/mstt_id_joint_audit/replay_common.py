"""Conditions, ledgers, metric rows, and selection rules shared by the frozen-replay stages.

The ledger is append-only JSON lines keyed by (checkpoint hash, split, subset, condition name); a rerun reads
it and scores only what is missing, so an interrupted audit resumes without repeating a candidate. Selection
(thresholds, Pareto frontier, locked picks) uses validation numbers only; the test stage reads ``locked.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_id_joint_audit import common, scoring

SHUFFLE_SEEDS = (101, 102, 103)
RELATIVE_TOLERANCES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.10)
ABSOLUTE_TOLERANCES = (0.01, 0.02, 0.05, 0.10)  # inflow MAE units (vehicles per slot)
SECONDARY_FLOOR = 0.005
METRICS = ("mae", "rmse", "wape", "inflow_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias",
           "outflow_mae", "outflow_rmse", "outflow_wape", "outflow_signed_bias",
           "accumulation_start_mae", "accumulation_start_rmse", "accumulation_start_wape", "accumulation_start_signed_bias",
           "accumulation_end_mae", "accumulation_end_rmse", "accumulation_end_wape", "accumulation_end_signed_bias",
           "inflow_negative_fraction", "outflow_negative_fraction", "accumulation_start_negative_fraction",
           "accumulation_end_negative_fraction", "conservation_abs_residual_mean", "conservation_abs_residual_max")
FULL_VALIDATION_INTERVENTIONS = ("original", "nid_zero", "nid_mean", "nid_shuffle_s101", "tow_zero", "tow_mean", "tow_shuffle_s101",
                                 "tow_weekday_weekend_swap", "tow_shift_plus_1h", "tow_shift_plus_1day", "joint_zero", "joint_mean",
                                 "joint_shuffle_s101")


# ------------------------------------------------------------------ conditions
def row_mean(table: np.ndarray) -> np.ndarray:
    return np.tile(np.asarray(table, dtype=np.float64).mean(axis=0, keepdims=True), (table.shape[0], 1)).astype(np.float32)


def shifted(week: np.ndarray, slots: int) -> np.ndarray:
    return np.roll(week, -int(slots), axis=0)


def weekday_weekend_swap(week: np.ndarray) -> np.ndarray:
    cube = np.asarray(week, dtype=np.float64).reshape(7, 288, -1)
    weekday, weekend = cube[:5].mean(axis=0), cube[5:].mean(axis=0)
    swapped = cube.copy()
    swapped[:5] = weekend[None]
    swapped[5:] = weekday[None]
    return swapped.reshape(week.shape).astype(np.float32)


def interventions(road: np.ndarray, week: np.ndarray) -> list[tuple[str, dict, dict | None]]:
    """(name, meta, overrides). ``overrides`` maps 'road'/'week' to a replacement table."""
    items: list[tuple[str, dict, dict | None]] = [("original", {"table": "none", "kind": "original"}, None)]
    items += [("nid_zero", {"table": "nid", "kind": "zero"}, {"road": np.zeros_like(road)}),
              ("nid_mean", {"table": "nid", "kind": "global_mean"}, {"road": row_mean(road)}),
              ("tow_zero", {"table": "tow", "kind": "zero"}, {"week": np.zeros_like(week)}),
              ("tow_mean", {"table": "tow", "kind": "global_mean"}, {"week": row_mean(week)})]
    for seed in SHUFFLE_SEEDS:
        items.append((f"nid_shuffle_s{seed}", {"table": "nid", "kind": "shuffle", "seed": seed},
                      {"road": road[np.random.default_rng(seed).permutation(road.shape[0])]}))
    for seed in SHUFFLE_SEEDS:
        items.append((f"tow_shuffle_s{seed}", {"table": "tow", "kind": "shuffle", "seed": seed},
                      {"week": week[np.random.default_rng(seed).permutation(week.shape[0])]}))
    for name, slots in (("plus_1h", 12), ("plus_6h", 72), ("plus_12h", 144), ("plus_1day", 288)):
        items.append((f"tow_shift_{name}", {"table": "tow", "kind": "shift", "slots": slots}, {"week": shifted(week, slots)}))
    items.append(("tow_weekday_weekend_swap", {"table": "tow", "kind": "weekday_weekend_swap"}, {"week": weekday_weekend_swap(week)}))
    items.append(("joint_zero", {"table": "joint", "kind": "zero"}, {"road": np.zeros_like(road), "week": np.zeros_like(week)}))
    items.append(("joint_mean", {"table": "joint", "kind": "global_mean"}, {"road": row_mean(road), "week": row_mean(week)}))
    for seed in SHUFFLE_SEEDS:
        items.append((f"joint_shuffle_s{seed}", {"table": "joint", "kind": "shuffle", "seed": seed},
                      {"road": road[np.random.default_rng(seed).permutation(road.shape[0])],
                       "week": week[np.random.default_rng(seed + 1000).permutation(week.shape[0])]}))
    names = [name for name, _, _ in items]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate intervention names")
    return items


# ------------------------------------------------------------------ plans and libraries
class Library:
    """Candidate tables of one static stage, loaded lazily from the stage's npz libraries."""

    def __init__(self, static_dir: Path) -> None:
        self.directory = Path(static_dir)
        self.cache: dict[str, Any] = {}
        nid = common.read_json(self.directory / "candidates_nid.json", {})
        tow = common.read_json(self.directory / "candidates_tow.json", {})
        self.rows = {"nid": {row["cid"]: row for row in nid.get("candidates", [])},
                     "tow": {row["cid"]: row for row in tow.get("candidates", [])}}
        self.plan = {"nid": common.read_json(self.directory / "replay_plan_nid.json", {}).get("plan", []),
                     "tow": common.read_json(self.directory / "replay_plan_tow.json", {}).get("plan", [])}

    def table(self, which: str, cid: str) -> np.ndarray:
        row = self.rows[which][cid]
        if row["lib"] not in self.cache:
            self.cache[row["lib"]] = np.load(self.directory / row["lib"])
        return np.asarray(self.cache[row["lib"]][f"t{row['index']}"], dtype=np.float32)

    def static(self, which: str, cid: str) -> dict:
        return self.rows[which][cid]


def candidate_meta(which: str, row: dict) -> dict:
    return {"table": which, "kind": "candidate", "cid": row["cid"], "family": row["family"], "role": row["role"],
            "effective_params": row["effective_params"], "n_float": row["n_float"], "storage_bytes": row["storage_bytes"],
            "static_rel_frobenius": row["metrics"].get("rel_frobenius")}


# ------------------------------------------------------------------ ledger
class Ledger:
    def __init__(self, path: Path, checkpoint_hash: str, split: str, subset: str) -> None:
        self.path = Path(path)
        self.hash, self.split, self.subset = checkpoint_hash, split, subset
        self.items: dict[str, dict] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if (row.get("checkpoint_sha256"), row.get("split"), row.get("subset")) == (self.hash, self.split, self.subset):
                    self.items[row["name"]] = row

    def get(self, name: str) -> dict | None:
        return self.items.get(name)

    def put(self, name: str, meta: dict, payload: dict) -> dict:
        row = {"checkpoint_sha256": self.hash, "split": self.split, "subset": self.subset, "name": name, **meta, **payload}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(common.json_ready(row), ensure_ascii=False) + "\n")
        self.items[name] = row
        return row


def score_all(run, model, ledger: Ledger, work: list[tuple[str, dict, dict | None]], decile: np.ndarray, label: str,
              *, seconds_limit: float | None = None) -> None:
    import time

    started = time.time()
    for index, (name, meta, overrides) in enumerate(work):
        if ledger.get(name) is not None:
            continue
        payload = scoring.score_split(run, model, ledger.split, overrides, decile, subset=None if ledger.subset == "full" else ledger.subset)
        row = ledger.put(name, meta, {"per_seed": payload["per_seed"], "mean": payload["mean"], "buckets": payload["buckets"]})
        print(f"[joint-audit] {label} {ledger.split}/{ledger.subset} {index + 1}/{len(work)} {name} "
              f"inflow={row['mean']['inflow_mae']:.5f} elapsed={time.time() - started:.0f}s", flush=True)


# ------------------------------------------------------------------ rows
def metric_rows(split: str, subset: str, name: str, row: dict, baseline: dict) -> list[dict]:
    rows = []
    meta = {key: value for key, value in row.items() if key not in {"per_seed", "mean", "buckets", "checkpoint_sha256", "split", "subset", "name"}}
    entries = [*row["per_seed"].items(), ("mean", row["mean"])]
    for seed, metrics in entries:
        reference = baseline["mean"] if seed == "mean" else baseline["per_seed"][seed]
        out = {"split": split, "subset": subset, "condition": name, **meta, "seed": seed}
        for key in METRICS:
            out[key] = metrics.get(key)
        out["delta_inflow_mae"] = float(metrics["inflow_mae"]) - float(reference["inflow_mae"])
        out["relative_delta_inflow_mae"] = out["delta_inflow_mae"] / float(reference["inflow_mae"])
        out["delta_mae"] = float(metrics["mae"]) - float(reference["mae"])
        out["delta_inflow_signed_bias"] = float(metrics["inflow_signed_bias"]) - float(reference["inflow_signed_bias"])
        rows.append(out)
    return rows


def secondary_checks(row: dict, baseline: dict, tolerance: float) -> dict[str, Any]:
    """Other states, RMSE/WAPE/bias, high-flow roads, low-observation windows, worst weekday/hour, conservation, negatives."""
    limit = max(2.0 * float(tolerance), SECONDARY_FLOOR)
    checks: dict[str, Any] = {"secondary_tolerance": limit}
    mean, ref = row["mean"], baseline["mean"]
    worst = 0.0
    for state in common.STATES:
        delta = (mean[f"{state}_mae"] - ref[f"{state}_mae"]) / max(ref[f"{state}_mae"], 1e-12)
        checks[f"{state}_mae_rel_delta"] = delta
        worst = max(worst, delta)
    checks["rmse_rel_delta"] = (mean["rmse"] - ref["rmse"]) / max(ref["rmse"], 1e-12)
    checks["wape_delta"] = mean["wape"] - ref["wape"]
    checks["inflow_bias_delta"] = mean["inflow_signed_bias"] - ref["inflow_signed_bias"]
    checks["negative_fraction_delta"] = max(mean[f"{state}_negative_fraction"] - ref[f"{state}_negative_fraction"] for state in common.STATES)
    checks["conservation_residual_delta"] = mean["conservation_abs_residual_mean"] - ref["conservation_abs_residual_mean"]
    for family, index, label in (("decile", 9, "high_flow_decile9"), ("observation", 0, "zero_observation")):
        n0, _, a0 = scoring.pooled(baseline, family, index)
        n1, _, a1 = scoring.pooled(row, family, index)
        checks[f"{label}_rel_delta"] = ((a1 / n1) - (a0 / n0)) / max(a0 / n0, 1e-12) if n0 and n1 else None
    for family, count, label in (("weekday", 7, "worst_weekday"), ("hour", 24, "worst_hour")):
        deltas = []
        for index in range(count):
            n0, _, a0 = scoring.pooled(baseline, family, index)
            n1, _, a1 = scoring.pooled(row, family, index)
            if n0 and n1 and a0 > 0:
                deltas.append((a1 / n1 - a0 / n0) / (a0 / n0))
        checks[f"{label}_rel_delta"] = max(deltas) if deltas else None
    relative = [checks[key] for key in checks if key.endswith("_rel_delta") and checks[key] is not None]
    checks["worst_secondary_rel_delta"] = max(relative + [worst])
    checks["secondary_pass"] = bool(checks["worst_secondary_rel_delta"] <= limit and checks["negative_fraction_delta"] <= 0.01)
    return checks


# ------------------------------------------------------------------ selection (validation only)
def candidate_table_rows(ledger: Ledger, which: str, baseline: dict) -> list[dict]:
    rows = []
    reference = float(baseline["mean"]["inflow_mae"])
    for name, row in ledger.items.items():
        if row.get("kind") != "candidate" or row.get("table") != which or row.get("role") != "compression":
            continue
        mae = float(row["mean"]["inflow_mae"])
        rows.append({"cid": name, "family": row["family"], "effective_params": float(row["effective_params"]),
                     "storage_bytes": row.get("storage_bytes"), "inflow_mae": mae, "delta": mae - reference,
                     "relative_delta": (mae - reference) / reference})
    return rows


def pareto(rows: list[dict], x: str = "effective_params", y: str = "relative_delta") -> list[dict]:
    frontier, best = [], float("inf")
    for row in sorted(rows, key=lambda item: (item[x], item[y], item["cid"])):
        if row[y] < best - 1e-12:
            frontier.append(row)
            best = row[y]
    return frontier


def thresholds(rows: list[dict]) -> list[dict]:
    """Per relative/absolute tolerance, overall and per family: smallest effective parameter count within it."""
    out = []
    families = [None, *sorted({row["family"] for row in rows})]
    for family in families:
        pool = [row for row in rows if family is None or row["family"] == family]
        for kind, values in (("relative", RELATIVE_TOLERANCES), ("absolute", ABSOLUTE_TOLERANCES)):
            for tolerance in values:
                key = "relative_delta" if kind == "relative" else "delta"
                ok = [row for row in pool if row[key] <= tolerance + 1e-12]
                best = min(ok, key=lambda row: (row["effective_params"], row["inflow_mae"], row["cid"])) if ok else None
                out.append({"family": family or "all", "tolerance_kind": kind, "tolerance": tolerance,
                            "cid": None if best is None else best["cid"],
                            "effective_params": None if best is None else best["effective_params"],
                            "inflow_mae": None if best is None else best["inflow_mae"],
                            "delta_inflow_mae": None if best is None else best["delta"],
                            "relative_delta": None if best is None else best["relative_delta"],
                            "note": "no scored candidate within the tolerance" if best is None else ""})
    return out


def open_for_replay(run_dir: Path, device: str = "cpu"):
    run, model = scoring.open_run(run_dir, device)
    road = model.embedding.identity_parameter("road").detach().cpu().numpy().astype(np.float32)
    week = model.embedding.identity_parameter("week").detach().cpu().numpy().astype(np.float32)
    return run, model, road, week, scoring.deciles(run_dir)
