"""Frozen NID interventions on checkpoints that already exist (no retraining): Adaptive0 and the standalone NID.

Scored on the fixed validation screening subset (sampling seed 42, 48 windows per day). The Adaptive0 road
table is an ordinary parameter of its embedding, so the intervention swaps the parameter data for the length
of the block and restores it afterwards; the checkpoint file is never written. Road deciles come from the
joint run (same dataset, same node order).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

from analysis.mstt_id_joint_audit import common, replay_common as rc, scoring


@contextlib.contextmanager
def _swap_parameter(model, tables):
    tensor = tables.get("road")
    if tensor is None:
        yield
        return
    parameter = model.embedding.node_embedding.weight
    saved = parameter.data.clone()
    try:
        parameter.data.copy_(tensor)
        yield
    finally:
        parameter.data.copy_(saved)


@contextlib.contextmanager
def _single_axis(model, tables):
    with model.embedding.override_identity(tables.get("road")):
        yield


def run_model(label: str, run_dir: Path, mode: str, out: Path, decile: np.ndarray, device: str = "cpu") -> list[dict]:
    run, model = scoring.open_run(Path(run_dir), device)
    parameter = model.embedding.node_embedding.weight if mode == "parameter" else model.embedding.identity_parameter()
    table = parameter.detach().cpu().numpy().astype(np.float32)
    checkpoint_hash = common.file_sha256(Path(run_dir) / "best_checkpoint.pt")
    ledger = rc.Ledger(out / f"ledger_{label}.jsonl", checkpoint_hash, "validation", "screen")
    context = _swap_parameter if mode == "parameter" else _single_axis
    work = [("original", {"table": "nid", "kind": "original"}, None),
            ("nid_zero", {"table": "nid", "kind": "zero"}, {"road": np.zeros_like(table)}),
            ("nid_mean", {"table": "nid", "kind": "global_mean"}, {"road": rc.row_mean(table)})]
    for seed in rc.SHUFFLE_SEEDS:
        work.append((f"nid_shuffle_s{seed}", {"table": "nid", "kind": "shuffle", "seed": seed},
                     {"road": table[np.random.default_rng(seed).permutation(table.shape[0])]}))
    with scoring.unchanged(model, Path(run_dir)):
        for index, (name, meta, overrides) in enumerate(work):
            if ledger.get(name) is not None:
                continue
            payload = scoring.score_split(run, model, "validation", overrides, decile, subset="screen", context=context)
            row = ledger.put(name, meta, {"per_seed": payload["per_seed"], "mean": payload["mean"], "buckets": payload["buckets"]})
            print(f"[joint-audit] supplement {label} {index + 1}/{len(work)} {name} inflow={row['mean']['inflow_mae']:.5f}", flush=True)
    baseline = ledger.get("original")
    rows = []
    for name, row in ledger.items.items():
        mean_row = rc.metric_rows("validation", "screen", name, row, baseline)[-1]
        mean_row.update({"model": label, "run_dir": Path(run_dir).as_posix(), "checkpoint_sha256": checkpoint_hash})
        rows.append(mean_row)
    return rows


def run(frequency: str, out: Path, decile: np.ndarray, device: str = "cpu") -> tuple[list[dict], list[dict]]:
    out = Path(out)
    outputs = []
    for label, mode, locate in (
            ("adaptive0", "parameter", lambda: common.find_run(frequency, common.ADAPTIVE0)),
            ("standalone_nid_ffn96", "single_axis", lambda: common.reference_run("ffn96", "road", frequency))):
        directory, status = locate()
        if directory is None:
            outputs.append([{"model": label, "split": "validation", "subset": "screen", "note": f"NA: {status}"}])
        else:
            outputs.append(run_model(label, directory, mode, out, decile, device))
    return outputs[0], outputs[1]
