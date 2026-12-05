"""Turns the current ledger state into the next replay jobs. Pure function of the filesystem: safe to call repeatedly and after a crash."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit import ledger, pareto
from analysis.mstt_temporal_identity_compression_audit.common import VALIDATION_SEEDS, atomic_json, read_json, sub
from analysis.mstt_temporal_identity_compression_audit.frozen_replay import model_identity

FULL_CHUNK = 4
SCREEN_CHUNK = 20
PRIORITY = {"original": 0, "controls_full": 1, "screening": 1, "selected_full": 2, "intervention_seed42": 3, "test": 4, "intervention_rest": 5}
INTERVENTION_ROLE = "intervention"
SELECTION_CAP = {"A": 40, "B": 40, "C": 30}
TEST_REL = (0.01, 0.02, 0.05, 0.10)
TEST_ABS = (0.05,)


def is_control_full(cid: str) -> bool:
    return any(cid == p or (p.endswith("|") and cid.startswith(p)) for p in ledger.CONTROL_FULL_PREFIXES)


def _jobs(model_key: str, cids: list[str], split: str, seed: int, window: str, chunk: int, phase: str, inflight: set) -> list[dict[str, Any]]:
    cids = [c for c in cids if (model_key, split, seed, window, c) not in inflight]
    return [{"model_key": model_key, "split": split, "seed": int(seed), "window": window, "candidates": cids[i:i + chunk],
             "phase": phase, "priority": PRIORITY[phase], "chunk": i // chunk} for i in range(0, len(cids), chunk)]


def _rows(lib: dict[str, dict[str, Any]], pred) -> list[dict[str, Any]]:
    return [row for row in lib.values() if pred(row)]


def selection_path(group: str):
    return sub("state") / f"selection_{group}.json"


def test_selection_path(model_key: str):
    return sub("state") / f"test_selection_{model_key}.json"


def screening_delta(models: list[dict[str, Any]], libs: dict[str, dict[str, dict[str, Any]]], idents: dict[str, dict[str, Any]]):
    """Mean over the group's models of (candidate - original) screening inflow MAE, absolute and relative. None when incomplete."""
    delta_abs: dict[str, list[float]] = {}
    delta_rel: dict[str, list[float]] = {}
    for spec in models:
        key = spec["model_key"]
        ident = idents[key]
        base = ledger.load_result(ident, ident["table_sha256"], "validation", 42, "screen")
        if base is None:
            return None
        base_mae = float(base["metrics"]["inflow_mae"])
        for cid, row in libs[key].items():
            result = ledger.load_result(ident, row["table_sha256"], "validation", 42, "screen")
            if result is None:
                continue
            diff = float(result["metrics"]["inflow_mae"]) - base_mae
            delta_abs.setdefault(cid, []).append(diff)
            delta_rel.setdefault(cid, []).append(diff / base_mae)
    n = len(models)
    keep = {cid for cid, values in delta_abs.items() if len(values) == n}
    return ({c: float(np.mean(delta_abs[c])) for c in keep}, {c: float(np.mean(delta_rel[c])) for c in keep})


def build_plan(models: list[dict[str, Any]], inflight: set, dead: set) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Returns ``(jobs, status_rows)``. ``models``: discovery specs. ``inflight`` / ``dead``: sets of (model, split, seed, window, cid)."""
    jobs: list[dict[str, Any]] = []
    status: list[dict[str, Any]] = []
    ready, idents, libs = [], {}, {}
    for spec in models:
        if spec["status"] != "ready":
            continue
        key = spec["model_key"]
        try:
            ident = model_identity(key)
            lib = ledger.library(key)
        except Exception:  # noqa: BLE001  static stage not finished yet
            continue
        if not lib:
            continue
        ready.append(spec)
        idents[key], libs[key] = ident, lib

    def count(model_key: str, phase: str, split: str, seeds, window: str, rows) -> None:
        ident = idents[model_key]
        seen, total, done = set(), 0, 0
        for seed in seeds:
            seen.clear()
            for row in rows:
                if row["table_sha256"] in seen:
                    continue
                seen.add(row["table_sha256"])
                total += 1
                done += ledger.has_result(ident, row["table_sha256"], split, seed, window)
        status.append({"model_key": model_key, "phase": phase, "total": total, "done": done})

    def dedupe(cids_lib, cids):
        seen, out = set(), []
        for cid in cids:
            sha = cids_lib[cid]["table_sha256"]
            if sha not in seen:
                seen.add(sha)
                out.append(cid)
        return out

    def need(key: str, rows, split: str, seeds, window: str) -> dict[int, list[str]]:
        need_map = ledger.missing(idents[key], rows, split, seeds, window)
        return {s: [c for c in cids if (key, split, s, window, c) not in dead] for s, cids in need_map.items()}

    gate = {}
    for spec in ready:
        key = spec["model_key"]
        ident, lib = idents[key], libs[key]
        original = lib["original"]
        original_rows = [original]
        # phase: original (reproduction gate)
        for seed, cids in need(key, original_rows, "validation", VALIDATION_SEEDS, "all").items():
            jobs += _jobs(key, cids, "validation", seed, "all", 1, "original", inflight)
        for seed, cids in need(key, original_rows, "validation", (42,), "screen").items():
            jobs += _jobs(key, cids, "validation", seed, "screen", 1, "original", inflight)
        count(key, "original", "validation", VALIDATION_SEEDS, "all", original_rows)
        gate[key] = ledger.gate_state(ident, ident["table_sha256"])
        if gate[key]["state"] != "ok":
            continue
        controls = _rows(lib, lambda r: is_control_full(r["cid"]) and r["cid"] != "original")
        screening = _rows(lib, lambda r: r["role"] != INTERVENTION_ROLE and r["cid"] != "original")
        for seed, cids in need(key, controls, "validation", VALIDATION_SEEDS, "all").items():
            jobs += _jobs(key, cids, "validation", seed, "all", FULL_CHUNK, "controls_full", inflight)
        for seed, cids in need(key, screening, "validation", (42,), "screen").items():
            jobs += _jobs(key, cids, "validation", seed, "screen", SCREEN_CHUNK, "screening", inflight)
        count(key, "controls_full", "validation", VALIDATION_SEEDS, "all", controls)
        count(key, "screening", "validation", (42,), "screen", screening)
        interventions = _rows(lib, lambda r: r["role"] == INTERVENTION_ROLE)
        for seed, cids in need(key, interventions, "validation", (42,), "all").items():
            jobs += _jobs(key, cids, "validation", seed, "all", FULL_CHUNK, "intervention_seed42", inflight)
        rest = [s for s in VALIDATION_SEEDS if s != 42]
        for seed, cids in need(key, interventions, "validation", rest, "all").items():
            jobs += _jobs(key, cids, "validation", seed, "all", FULL_CHUNK, "intervention_rest", inflight)
        count(key, "intervention_seed42", "validation", (42,), "all", interventions)
        count(key, "intervention_rest", "validation", rest, "all", interventions)

    # phase: group selection, then selected full replays
    for group in sorted({spec["group"] for spec in ready}):
        members = [spec for spec in models if spec["group"] == group and spec["status"] == "ready"]
        usable = [spec for spec in members if spec["model_key"] in gate and gate[spec["model_key"]]["state"] == "ok"]
        if len(usable) != len(members) or not usable:
            continue
        selection = read_json(selection_path(group))
        if selection is None:
            delta = screening_delta(usable, libs, idents)
            if delta is None:
                continue
            first = usable[0]["model_key"]
            union_rows = [r for r in libs[first].values()]
            # candidates must exist for every model of the group (shared cids)
            shared = set.intersection(*[set(libs[s["model_key"]]) for s in usable])
            screened_all = all(
                all(ledger.has_result(idents[s["model_key"]], libs[s["model_key"]][cid]["table_sha256"], "validation", 42, "screen")
                    for cid in libs[s["model_key"]] if libs[s["model_key"]][cid]["role"] != INTERVENTION_ROLE)
                for s in usable)
            if not screened_all:
                continue
            rows = [r for r in union_rows if r["cid"] in shared]
            chosen = pareto.select_full(rows, delta[0], delta[1], max_candidates=SELECTION_CAP.get(group, 40))
            selection = {"group": group, "models": [s["model_key"] for s in usable], "rule": "validation screening (seed 42, fixed window subset) and storage budget only",
                         "screening_delta_abs": delta[0], "screening_delta_rel": delta[1], "selected": chosen}
            atomic_json(selection_path(group), selection)
        selected = [item["cid"] for item in selection["selected"]]
        for spec in usable:
            key = spec["model_key"]
            rows = [libs[key][c] for c in selected if c in libs[key]]
            for seed, cids in need(key, rows, "validation", VALIDATION_SEEDS, "all").items():
                jobs += _jobs(key, cids, "validation", seed, "all", FULL_CHUNK, "selected_full", inflight)
            count(key, "selected_full", "validation", VALIDATION_SEEDS, "all", rows)

    # phase: test split for candidates fixed beforehand from this model's complete validation results
    for spec in ready:
        key = spec["model_key"]
        group = spec["group"]
        selection = read_json(selection_path(group))
        if selection is None or gate.get(key, {}).get("state") != "ok":
            continue
        ident, lib = idents[key], libs[key]
        pool = [lib[c] for c in dict.fromkeys([item["cid"] for item in selection["selected"]] + [r["cid"] for r in lib.values() if is_control_full(r["cid"])]) if c in lib]
        if ledger.missing(ident, pool, "validation", VALIDATION_SEEDS, "all"):
            continue
        chosen = read_json(test_selection_path(key))
        if chosen is None:
            chosen = choose_test_candidates(key, ident, lib, pool)
            atomic_json(test_selection_path(key), chosen)
        rows = [lib[c["cid"]] for c in chosen["candidates"]]
        for seed, cids in need(key, rows, "test", VALIDATION_SEEDS, "all").items():
            jobs += _jobs(key, cids, "test", seed, "all", FULL_CHUNK, "test", inflight)
        count(key, "test", "test", VALIDATION_SEEDS, "all", rows)
    order = {spec["model_key"]: i for i, spec in enumerate(models)}
    # Group C (FFN96) never delays A or B: its jobs sort after every A/B job of any phase.
    def rank(job):
        return job["priority"] + (10 if job["model_key"].startswith("C_") else 0)

    jobs.sort(key=lambda job: (rank(job), job["chunk"], job["seed"], order.get(job["model_key"], 0)))
    return jobs, status


def choose_test_candidates(key: str, ident: dict[str, Any], lib: dict[str, dict[str, Any]], pool: list[dict[str, Any]]) -> dict[str, Any]:
    """Fixed from validation (5-seed mean inflow MAE) only. Never looks at test results."""
    base = ledger.mean_over_seeds(ident, ident["table_sha256"], "validation", "all", VALIDATION_SEEDS)
    points = []
    for row in pool:
        if not row["deployable"] or row["role"] != "compression":
            continue
        mae = ledger.mean_over_seeds(ident, row["table_sha256"], "validation", "all", VALIDATION_SEEDS)
        if math.isfinite(mae):
            points.append((float(row["storage_bytes"]) / 4.0, mae - base, (mae - base) / base, row["cid"]))
    chosen: dict[str, str] = {"original": "reference"}
    for cid in ("zero", "pca|r=4", "kmeans_centroid|K=4"):
        if cid in lib:
            chosen[cid] = "mandatory control"
    for kind, levels in (("rel", TEST_REL), ("abs", TEST_ABS)):
        for level in levels:
            best = pareto.minimal_budget(points, kind, level)
            if best is not None:
                chosen.setdefault(best["cid"], f"smallest budget within {kind} {level} on validation")
    budgets = np.array([p[0] for p in points])
    errors = np.array([p[1] for p in points])
    front = [points[i][3] for i in np.flatnonzero(pareto.pareto_mask(budgets, errors))]
    for cid in pareto.thin(sorted(front, key=lambda c: lib[c]["storage_bytes"]), 3):
        chosen.setdefault(cid, "validation Pareto front")
    return {"model_key": key, "rule": "fixed from the five-seed validation means before any test replay",
            "validation_original_inflow_mae": base, "candidates": [{"cid": c, "reason": r} for c, r in chosen.items()]}
