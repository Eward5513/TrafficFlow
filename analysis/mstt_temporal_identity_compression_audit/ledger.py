"""Read-side view of the replay ledger: one JSON per finished pass, indexed by (table hash, split, seed, window)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.common import (
    VALIDATION_SEEDS,
    read_json,
    sub,
)
from analysis.mstt_temporal_identity_compression_audit.frozen_replay import (
    REPLAY_VERSION,
    replay_dir,
    result_path,
    task_identity,
)
from analysis.mstt_temporal_identity_compression_audit.static_stage import load_library

# Controls that always get the full five-seed validation replay.
CONTROL_FULL_PREFIXES = ("original", "zero", "global_mean", "shuffle|", "pca|r=4", "kmeans_centroid|K=4", "kmeans_rep|K=4", "kmeans_rep|K=2")


def library(model_key: str) -> dict[str, dict[str, Any]]:
    payload = load_library(model_key)
    return {} if payload is None else {row["cid"]: row for row in payload["candidates"]}


def has_result(model: dict[str, Any], table_sha: str, split: str, seed: int, window: str) -> bool:
    return result_path(model["model_key"], task_identity(model, table_sha, split, seed, window)).is_file()


def load_result(model: dict[str, Any], table_sha: str, split: str, seed: int, window: str) -> dict[str, Any] | None:
    path = result_path(model["model_key"], task_identity(model, table_sha, split, seed, window))
    if not path.is_file():
        return None
    return read_json(path)


def missing(model: dict[str, Any], rows: Iterable[dict[str, Any]], split: str, seeds: Iterable[int], window: str) -> dict[int, list[str]]:
    """cids still to compute per seed. Identical tables share one result."""
    out: dict[int, list[str]] = {}
    for seed in seeds:
        seen: set[str] = set()
        need = []
        for row in rows:
            sha = row["table_sha256"]
            if sha in seen:
                continue
            seen.add(sha)
            if not has_result(model, sha, split, seed, window):
                need.append(row["cid"])
        if need:
            out[int(seed)] = need
    return out


def scalar(result: dict[str, Any] | None, key: str = "inflow_mae") -> float:
    if result is None:
        return float("nan")
    return float(result["metrics"][key])


def mean_over_seeds(model: dict[str, Any], table_sha: str, split: str, window: str, seeds: Iterable[int], key: str = "inflow_mae") -> float:
    values = []
    for seed in seeds:
        result = load_result(model, table_sha, split, seed, window)
        if result is None:
            return float("nan")
        values.append(float(result["metrics"][key]))
    return float(np.mean(values))


def gate_state(model: dict[str, Any], original_sha: str) -> dict[str, Any]:
    """Original reproduction on the full validation set, per seed. ok only when all five seeds are within the tolerance."""
    gaps, missing_seeds = {}, []
    for seed in VALIDATION_SEEDS:
        result = load_result(model, original_sha, "validation", seed, "all")
        if result is None:
            missing_seeds.append(seed)
            continue
        reconcile = result.get("reconcile") or {}
        gaps[seed] = reconcile.get("abs_gap")
        if not reconcile.get("ok", False):
            return {"state": "failed", "gaps": gaps, "missing": missing_seeds}
    if missing_seeds:
        return {"state": "pending", "gaps": gaps, "missing": missing_seeds}
    return {"state": "ok", "gaps": gaps, "missing": []}
