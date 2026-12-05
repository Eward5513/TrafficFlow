"""Stage 1: static analysis and candidate generation for one model. No MSTT forward runs here."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit import temporal_statistics as stats
from analysis.mstt_temporal_identity_compression_audit.candidate_core import Candidate, rebuild_candidate
from analysis.mstt_temporal_identity_compression_audit.candidates import GROUPS, build_group
from analysis.mstt_temporal_identity_compression_audit.common import (
    array_sha256,
    atomic_json,
    atomic_npy,
    atomic_npz,
    read_json,
    sub,
)
from analysis.mstt_temporal_identity_compression_audit.compression_metrics import static_metrics
from analysis.mstt_temporal_identity_compression_audit.fourier import full_fft_roundtrip_error
from analysis.mstt_temporal_identity_compression_audit.load_identity import (
    load_table,
    slot_mean_flow,
    support_for,
)

STATIC_VERSION = 3


def static_dir(model_key: str) -> Path:
    return sub("static", model_key)


def _context(spec: dict[str, Any]) -> dict[str, Any]:
    return {"train_flow": slot_mean_flow(spec), "support": support_for(spec)}


def _meta(candidate: Candidate, index: int, original: np.ndarray, support: dict[str, np.ndarray], kind: str) -> dict[str, Any]:
    table = np.asarray(candidate.table, dtype=np.float32)
    if table.shape != original.shape:
        raise RuntimeError(f"{candidate.cid}: shape {table.shape} != {original.shape}")
    if not np.isfinite(table).all():
        raise RuntimeError(f"{candidate.cid}: NaN or Inf in reconstruction")
    rebuilt = rebuild_candidate(candidate)
    reproduction = None if rebuilt is None else float(np.abs(rebuilt.astype(np.float64) - table.astype(np.float64)).max())
    row = {
        "index": index, "cid": candidate.cid, "family": candidate.family, "method": candidate.method, "sig": candidate.sig,
        "role": candidate.role, "deployable": bool(candidate.deployable), "n_float": candidate.n_float, "n_index": candidate.n_index,
        "index_bytes": candidate.index_bytes, "storage_bytes": candidate.storage_bytes, "effective_params": candidate.effective_params,
        "overhead": candidate.overhead, "table_sha256": array_sha256(table), "meta": candidate.meta,
        "recipe": candidate.recipe, "reproduction_max_abs_error": reproduction,
        "metrics": static_metrics(original, table, kind, support),
    }
    return row


def run_group(spec: dict[str, Any], group: str, *, force: bool = False) -> dict[str, Any]:
    directory = static_dir(spec["model_key"])
    marker = directory / f"lib_{group}.json"
    loaded = load_table(spec)
    existing = read_json(marker)
    if (not force and existing and existing.get("version") == STATIC_VERSION
            and existing.get("checkpoint_sha256") == loaded["checkpoint_sha256"]):
        return {"model_key": spec["model_key"], "group": group, "status": "cached", "candidates": len(existing["candidates"])}
    start = time.time()
    table = loaded["table"]
    kind = spec["kind"]
    ctx = _context(spec)
    candidates, skipped = build_group(group, kind, table, ctx)
    rows, arrays = [], {}
    for index, candidate in enumerate(candidates):
        rows.append(_meta(candidate, index, table, ctx["support"], kind))
        arrays[f"t{index}"] = np.asarray(candidate.table, dtype=np.float32)
        for name, value in candidate.coef.items():
            arrays[f"c{index}__{name}"] = np.asarray(value)
    atomic_npz(directory / f"lib_{group}.npz", **arrays)
    atomic_json(marker, {
        "version": STATIC_VERSION, "model_key": spec["model_key"], "group": group, "checkpoint_sha256": loaded["checkpoint_sha256"],
        "table_sha256": array_sha256(table), "candidates": rows, "skipped": skipped, "seconds": time.time() - start,
    })
    return {"model_key": spec["model_key"], "group": group, "status": "ok", "candidates": len(rows), "seconds": time.time() - start}


def run_stats(spec: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    directory = static_dir(spec["model_key"])
    marker = directory / "stats.json"
    loaded = load_table(spec)
    existing = read_json(marker)
    if not force and existing and existing.get("version") == STATIC_VERSION and existing.get("checkpoint_sha256") == loaded["checkpoint_sha256"]:
        return {"model_key": spec["model_key"], "group": "stats", "status": "cached"}
    start = time.time()
    kind = spec["kind"]
    key = spec["model_key"]
    table = loaded["table"]
    states = [("trained", table)] + ([("init", loaded["init"])] if loaded["init"] is not None else [])
    identity, continuity, spectra = [], [], []
    for label, values in states:
        row, pearson, spearman = stats.identity_row(key, label, values, kind)
        identity.append(row)
        rows, distance_map = stats.continuity_rows(key, label, values, kind)
        continuity.extend(rows)
        spectra.extend(stats.spectrum_rows(key, label, values, kind))
        atomic_npz(directory / f"structure_{label}.npz", distance_map=distance_map, pearson=pearson, spearman=spearman)
    anova = stats.anova_rows(key, table, kind)
    atomic_npy(directory / "table.npy", table)
    if loaded["init"] is not None:
        atomic_npy(directory / "init_table.npy", loaded["init"])
    ctx = _context(spec)
    atomic_npz(directory / "support.npz", **{name: np.asarray(value) for name, value in ctx["support"].items()}, train_flow=ctx["train_flow"])
    qc = {
        "fft_roundtrip_max_abs_error": full_fft_roundtrip_error(table),
        "table_shape": list(table.shape), "table_finite": bool(np.isfinite(table).all()),
        "initial_table": "present" if loaded["init"] is not None else "not stored in the run directory",
    }
    atomic_json(marker, {
        "version": STATIC_VERSION, "model_key": key, "checkpoint_sha256": loaded["checkpoint_sha256"], "epoch": loaded["epoch"],
        "table_sha256": array_sha256(table), "identity": identity, "continuity": continuity, "spectrum": spectra, "anova": anova, "qc": qc,
        "seconds": time.time() - start,
    })
    return {"model_key": key, "group": "stats", "status": "ok", "seconds": time.time() - start}


def run_task(task: tuple[dict[str, Any], str, bool]) -> dict[str, Any]:
    spec, group, force = task
    try:
        if group == "stats":
            return run_stats(spec, force=force)
        return run_group(spec, group, force=force)
    except Exception as error:  # noqa: BLE001 - recorded as a failed task
        return {"model_key": spec["model_key"], "group": group, "status": "failed", "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()}


def static_complete(spec: dict[str, Any]) -> bool:
    directory = static_dir(spec["model_key"])
    names = ["stats.json"] + [f"lib_{group}.json" for group in GROUPS]
    return all((directory / name).is_file() for name in names)


def merge_candidates(spec: dict[str, Any]) -> dict[str, Any]:
    """Join the group libraries into ``candidates.json`` and verify reproduction from the stored arrays."""
    directory = static_dir(spec["model_key"])
    rows, skipped = [], []
    for group in GROUPS:
        payload = read_json(directory / f"lib_{group}.json")
        if payload is None:
            raise RuntimeError(f"{spec['model_key']}: lib_{group}.json missing")
        for row in payload["candidates"]:
            row = dict(row)
            row["lib"] = f"lib_{group}.npz"
            row["group_name"] = group
            rows.append(row)
        skipped.extend(payload.get("skipped", []))
    ids = [row["cid"] for row in rows]
    if len(ids) != len(set(ids)):
        duplicated = sorted({item for item in ids if ids.count(item) > 1})
        raise RuntimeError(f"duplicate candidate ids {duplicated[:5]}")
    atomic_json(directory / "candidates.json", {"model_key": spec["model_key"], "candidates": rows, "skipped": skipped})
    return {"model_key": spec["model_key"], "candidates": len(rows)}


def load_library(model_key: str) -> dict[str, Any]:
    return read_json(static_dir(model_key) / "candidates.json")


def load_candidate_table(model_key: str, row: dict[str, Any], cache: dict[str, Any] | None = None) -> np.ndarray:
    path = static_dir(model_key) / row["lib"]
    cache = {} if cache is None else cache
    if row["lib"] not in cache:
        cache[row["lib"]] = np.load(path)
    return np.asarray(cache[row["lib"]][f"t{row['index']}"], dtype=np.float32)


def load_candidate_object(model_key: str, row: dict[str, Any]) -> Candidate:
    """Rebuild a Candidate (with stored coefficients) from the library files for exact reproduction checks."""
    payload = np.load(static_dir(model_key) / row["lib"])
    prefix = f"c{row['index']}__"
    coef = {key[len(prefix):]: payload[key] for key in payload.files if key.startswith(prefix)}
    return Candidate(cid=row["cid"], family=row["family"], method=row["method"], sig=row["sig"],
                     table=np.asarray(payload[f"t{row['index']}"], dtype=np.float32), n_float=row["n_float"],
                     recipe=row["recipe"], coef=coef, role=row["role"])
