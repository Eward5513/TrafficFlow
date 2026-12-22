"""Find the finished checkpoints this audit may read.

Group A: Adaptive32 D TOD8 table. Group B: FFN64 week16 TID table. Group C: FFN96
week16 TID table, taken from the live scheduler state only after its job reports a
completed run with a closed checkpoint and a reconciled identity table.
Unfinished runs are recorded as ``pending`` and never opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.common import (
    FREQUENCIES,
    TID_SHAPE,
    TOD_SHAPE,
    array_sha256,
    file_sha256,
    operations_root,
    read_json,
    results_root,
    write_csv,
)

PHYSICAL = "physical_independent_fcd_v1"
LAYOUT = "MSTT/in_all_sp_c__out_all/p5_p15"

GROUP_A_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
GROUP_A_RUNS = {
    "30min": "20261203T051221_6051f452",
    "1h": "20261203T051221_2afe5701",
    "2h": "20261203T051221_2e04b5d5",
    "day": "20261203T051221_8b7a9dc1",
}
GROUP_B_EXPERIMENT = "pretrain_week16_value32_tsf48"
GROUP_B_RUNS = {
    "30min": "20261205T021805_9dc0e1c5",
    "1h": "20261205T021805_18805af1",
    "2h": "20261205T021805_4dc0e8c8",
    "day": "20261205T021805_6673e83e",
}
GROUP_C_EXPERIMENT = "pretrain_week16_value32_tsf48_ffn96"
GROUP_C_OPERATIONS = "mstt_id_pretrain_ffn96"

GROUP_INFO = {
    "A": {"kind": "tod", "experiment": GROUP_A_EXPERIMENT, "label": "Adaptive32 D TOD8", "key": "tod_embedding.weight"},
    "B": {"kind": "tid", "experiment": GROUP_B_EXPERIMENT, "label": "FFN64 week16 TID", "key": "week_embedding.weight"},
    "C": {"kind": "tid", "experiment": GROUP_C_EXPERIMENT, "label": "FFN96 week16 TID", "key": "week_embedding.weight"},
}
TABLE_KEY = {
    "tod": "embedding.tod_embedding.weight",
    "tid": "embedding.week_embedding.weight",
}
TABLE_SHAPE = {"tod": TOD_SHAPE, "tid": TID_SHAPE}


def run_directory(dataset_id: str, experiment_id: str, run_id: str) -> Path:
    from data_root import resolve_training
    return resolve_training(results_root() / "datasets" / dataset_id / PHYSICAL / LAYOUT / experiment_id / "seed_42" / run_id)


def model_key(group: str, frequency: str) -> str:
    return f"{group}_{frequency}"


def _spec(group: str, frequency: str, run_id: str | None, run_dir: Path | None, status: str, reason: str = "") -> dict[str, Any]:
    info = GROUP_INFO[group]
    return {
        "model_key": model_key(group, frequency),
        "group": group,
        "kind": info["kind"],
        "label": info["label"],
        "frequency": frequency,
        "dataset_id": f"variable_{frequency}_p5_p15",
        "experiment_id": info["experiment"],
        "run_id": run_id,
        "run_dir": None if run_dir is None else run_dir.as_posix(),
        "status": status,
        "reason": reason,
        "table_key": TABLE_KEY[info["kind"]],
    }


def closed_run_problem(run_dir: Path) -> str:
    """Empty string when the run directory is a finished run; otherwise why it is not."""
    needed = (
        "best_checkpoint.pt", "resolved_config.json", "validation_sampling_metrics.json",
        "test_sampling_metrics.json", "test_metrics.json", "run_metadata.json", "checkpoint_comparison.json",
    )
    missing = [name for name in needed if not (run_dir / name).is_file()]
    if missing:
        return "missing " + ",".join(missing)
    if (run_dir / "last_checkpoint.pt").exists():
        return "last_checkpoint.pt still present"
    return ""


def identity_reconciled(spec: dict[str, Any], table: np.ndarray) -> tuple[bool, str]:
    """TID: the monitored best_by_inflow table must equal the checkpoint table. TOD runs keep no sidecar."""
    if spec["kind"] != "tid":
        return True, "no identity sidecar for TOD tables"
    sidecar = Path(spec["run_dir"]) / "monitoring/identity/tables/best_by_inflow.npy"
    if not sidecar.is_file():
        return False, "best_by_inflow.npy missing"
    saved = np.load(sidecar)
    if saved.shape != table.shape or not np.array_equal(saved.astype(np.float32), table.astype(np.float32)):
        return False, "monitored best_by_inflow table differs from the checkpoint table"
    return True, "monitored table equals checkpoint table"


def discover(groups: tuple[str, ...] = ("A", "B", "C")) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if "A" in groups:
        for frequency in FREQUENCIES:
            run_dir = run_directory(f"variable_{frequency}_p5_p15", GROUP_A_EXPERIMENT, GROUP_A_RUNS[frequency])
            problem = closed_run_problem(run_dir)
            specs.append(_spec("A", frequency, GROUP_A_RUNS[frequency], run_dir, "ready" if not problem else "skipped", problem))
    if "B" in groups:
        for frequency in FREQUENCIES:
            run_dir = run_directory(f"variable_{frequency}_p5_p15", GROUP_B_EXPERIMENT, GROUP_B_RUNS[frequency])
            problem = closed_run_problem(run_dir)
            specs.append(_spec("B", frequency, GROUP_B_RUNS[frequency], run_dir, "ready" if not problem else "skipped", problem))
    if "C" in groups:
        state = read_json(operations_root() / GROUP_C_OPERATIONS / "state.json", {})
        jobs = {job.get("frequency"): job for job in state.get("jobs", []) if job.get("axis") == "week"
                and job.get("experiment_id") == GROUP_C_EXPERIMENT}
        for frequency in FREQUENCIES:
            job = jobs.get(frequency)
            if job is None:
                specs.append(_spec("C", frequency, None, None, "pending", "no FFN96 week job in the scheduler state"))
                continue
            if job.get("train_status") != "completed" or not job.get("run_directory"):
                specs.append(_spec("C", frequency, job.get("run_id"), None, "pending",
                                   f"train_status={job.get('train_status')}"))
                continue
            run_dir = Path(job["run_directory"])
            problem = closed_run_problem(run_dir)
            if problem:
                specs.append(_spec("C", frequency, job.get("run_id"), run_dir, "pending", problem))
                continue
            specs.append(_spec("C", frequency, job.get("run_id"), run_dir, "ready"))
    return specs


def inventory_rows(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Checkpoint inventory. Reads each ready checkpoint once for the identity table; no writes to the run."""
    from analysis.mstt_temporal_identity_compression_audit.load_identity import load_table

    rows = []
    for spec in specs:
        row = {key: spec.get(key) for key in ("model_key", "group", "kind", "frequency", "dataset_id", "experiment_id", "run_id", "status", "reason")}
        row["run_dir"] = spec.get("run_dir")
        if spec["status"] == "ready":
            loaded = load_table(spec)
            run_dir = Path(spec["run_dir"])
            reconciled, why = identity_reconciled(spec, loaded["table"])
            if not reconciled:
                spec["status"] = "skipped"
                spec["reason"] = why
                row["status"], row["reason"] = "skipped", why
            row.update({
                "checkpoint": "best_checkpoint.pt",
                "checkpoint_sha256": loaded["checkpoint_sha256"],
                "epoch": loaded["epoch"],
                "table_shape": list(loaded["table"].shape),
                "table_sha256": array_sha256(loaded["table"]),
                "config_sha256": file_sha256(run_dir / "resolved_config.json"),
                "identity_reconciliation": why,
                "initial_table": "present" if loaded["init"] is not None else "not stored",
                "selection": "best validation Inflow MAE (best_checkpoint.pt)",
            })
        rows.append(row)
    return rows


def write_inventory(path: Path, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = inventory_rows(specs)
    write_csv(path, rows)
    return rows
