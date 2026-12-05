"""Read one identity table from a finished checkpoint, plus init table and training-period support.

The checkpoint is hashed before and after the read and loaded with ``map_location="cpu"``.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.common import (
    FREQUENCIES,
    file_sha256,
)

LOW_HISTORY_THRESHOLD = 21  # same threshold as the FFN64 identity-support audit


def load_table(spec: dict[str, Any]) -> dict[str, Any]:
    import torch

    from analysis.mstt_temporal_identity_compression_audit.discovery import TABLE_SHAPE

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible inside a CPU-only audit process")
    path = Path(spec["run_dir"]) / "best_checkpoint.pt"
    before = file_sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    after = file_sha256(path)
    if before != after:
        raise RuntimeError(f"checkpoint hash changed while reading {path}")
    state = payload["model_state_dict"]
    key = spec["table_key"]
    table = state[key].detach().float().cpu().numpy().astype(np.float32)
    if tuple(table.shape) != tuple(TABLE_SHAPE[spec["kind"]]):
        raise RuntimeError(f"{spec['model_key']} table shape {table.shape} != {TABLE_SHAPE[spec['kind']]}")
    epoch = int(payload.get("epoch", -1))
    del payload, state
    init = None
    init_path = Path(spec["run_dir"]) / "monitoring/identity/tables/init.npy"
    if spec["kind"] == "tid" and init_path.is_file():
        init = np.load(init_path).astype(np.float32)
        if init.shape != table.shape:
            init = None
    return {"table": table, "epoch": epoch, "checkpoint_sha256": before, "init": init}


def _week_run_dir(frequency: str) -> Path:
    from analysis.mstt_temporal_identity_compression_audit.discovery import (
        GROUP_B_EXPERIMENT, GROUP_B_RUNS, run_directory,
    )

    return run_directory(f"variable_{frequency}_p5_p15", GROUP_B_EXPERIMENT, GROUP_B_RUNS[frequency])


def support_for(spec: dict[str, Any]) -> dict[str, np.ndarray]:
    """Training-period lookup counts of the identity rows.

    TID reads its own run's ``support_counts.npz``. TOD uses the FFN64 week run of the same
    dataset (same training windows), summed over weekdays: the TOD index of a history step is
    the slot of the week index.
    """
    if spec["kind"] == "tid":
        counts = np.load(Path(spec["run_dir"]) / "monitoring/identity/support_counts.npz")
        history = np.asarray(counts["history_hits"], dtype=np.float64)
        target = np.asarray(counts["target_hits"], dtype=np.float64)
        low = history < LOW_HISTORY_THRESHOLD
    else:
        counts = np.load(_week_run_dir(spec["frequency"]) / "monitoring/identity/support_counts.npz")
        history = np.asarray(counts["history_hits"], dtype=np.float64).reshape(7, 288).sum(axis=0)
        target = np.asarray(counts["target_hits"], dtype=np.float64).reshape(7, 288).sum(axis=0)
        threshold = float(np.quantile(history, 0.10))
        low = history <= threshold
    return {"history": history, "target": target, "low_support": low.astype(bool)}


def train_flow_by_slot(frequency: str) -> dict[str, np.ndarray]:
    """Train-only network inflow per date and slot, plus each date's weekday (Monday = 0).

    Read from the FFN64 week run's monitoring (the 20 training dates). Validation and test
    labels never enter.
    """
    directory = _week_run_dir(frequency) / "monitoring/identity"
    flow = np.load(directory / "train_network_inflow_by_date.npy").astype(np.float64)
    dates = [line.strip() for line in (directory / "train_dates.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if flow.shape != (len(dates), 288):
        raise RuntimeError(f"train network inflow {flow.shape} does not match {len(dates)} dates")
    weekdays = np.asarray([dt.date.fromisoformat(item.replace("_", "-")).weekday() for item in dates], dtype=np.int64)
    return {"flow": flow, "weekday": weekdays, "dates": np.asarray(dates)}


def slot_mean_flow(spec: dict[str, Any]) -> np.ndarray:
    """Mean training network inflow per identity row: [288] for TOD, [2016] for TID.

    A weekday slot that has no training day (not the case with 20 days) would fall back to the
    all-day mean of that TOD slot.
    """
    data = train_flow_by_slot(spec["frequency"])
    overall = data["flow"].mean(axis=0)
    if spec["kind"] == "tod":
        return overall
    rows = np.empty((7, 288), dtype=np.float64)
    for weekday in range(7):
        chosen = data["weekday"] == weekday
        rows[weekday] = data["flow"][chosen].mean(axis=0) if chosen.any() else overall
    return rows.reshape(-1)


__all__ = ["FREQUENCIES", "LOW_HISTORY_THRESHOLD", "load_table", "slot_mean_flow", "support_for", "train_flow_by_slot"]
