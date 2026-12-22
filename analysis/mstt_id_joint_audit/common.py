"""Paths, run discovery, and shared helpers of the joint NID16 + TOW16 audit.

Large artifacts (candidate libraries, ledgers, tables, figures' data) go to
``DATA_ROOT/xuancheng26/training_results_3s/audits/mstt_id_joint``; this directory keeps code, light CSVs,
the reports, and meaningful figures. Reference runs that are not finished are reported as NA with their
status, never estimated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_staged_nid_tid_d80_ffn160.common import (  # noqa: F401  (re-exported)
    RECONCILE_ATOL,
    SEEDS,
    array_sha256,
    atomic_json,
    atomic_npy,
    atomic_npz,
    checkpoint_state,
    closed,
    file_sha256,
    force_cpu_environment,
    json_ready,
    num,
    read_csv,
    read_json,
    reference_run,
    results_root,
    write_csv,
)
from data_root import data_root

OPS_NAME = "mstt_id_joint"
EXPERIMENT = "joint_nid16_tow16_value32_tsf64_ffn176"
FREQUENCIES = ("30min", "1h", "2h", "day")
DATASET = {"30min": "variable_30min_p5_p15", "1h": "variable_1h_p5_p15", "2h": "variable_2h_p5_p15", "day": "variable_day_p5_p15"}
ROAD_KEY = "embedding.node_embedding.weight"
WEEK_KEY = "embedding.week_embedding.weight"
LOW_HISTORY_THRESHOLD = 21
REPO = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
REPORT_DIR = scratch("mstt_id_joint_audit")
ADAPTIVE0 = "state_aux_gate_adaptive0_projected_all_monitor"
ADAPTIVE32 = "state_aux_gate_adaptive32_projected_all_monitor"
K_GRID = (2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 256)
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def operations_root() -> Path:
    return results_root() / "operations"


def ops_dir() -> Path:
    return operations_root() / OPS_NAME


def audit_data_root() -> Path:
    path = results_root() / "audits" / OPS_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs() -> dict[str, dict[str, Any]]:
    state = read_json(ops_dir() / "state.json", {})
    return {job["frequency"]: job for job in state.get("jobs", [])}


def run_dir_of(frequency: str) -> Path | None:
    job = jobs().get(frequency)
    if not job or job.get("train_status") != "completed" or not job.get("run_directory"):
        return None
    return Path(job["run_directory"])


from data_root import training_glob


def find_run(frequency: str, experiment: str) -> tuple[Path | None, str]:
    """Latest finished run of ``experiment`` on this frequency's dataset (seed 42), with a status string."""
    root = results_root() / "datasets" / DATASET[frequency]
    found = [path for path in training_glob(root, f"physical_*/MSTT/*/*/{experiment}/seed_42/*")
             if "_smoke" not in path.parts and path.is_dir() and (path / "best_checkpoint.pt").is_file()]
    done = sorted(path for path in found if closed(path))
    if done:
        return done[-1], "completed"
    return None, "no finished run" if not found else "run exists but is not closed"


def table_of(run_dir: Path, key: str, name: str = "best_checkpoint.pt") -> np.ndarray | None:
    state = checkpoint_state(run_dir, name)["model_state_dict"]
    return None if key not in state else state[key].detach().cpu().numpy().astype(np.float32)


def road_edge_ids(run_dir: Path) -> list[str]:
    """Edge ids in NID row order from the run's own record."""
    for candidate in (Path(run_dir) / "monitoring/identity/road/nodes.csv", Path(run_dir) / "monitoring/identity/nodes.csv"):
        if candidate.is_file():
            rows = read_csv(candidate)
            return [str(row["edge_id"]) for row in sorted(rows, key=lambda row: int(row["node_index"]))]
    raise FileNotFoundError(f"no nodes.csv under {run_dir}")


def joint_dir(run_dir: Path) -> Path:
    return Path(run_dir) / "monitoring/identity/joint"


def stage_dir(root: Path, stage: str, frequency: str) -> Path:
    path = Path(root) / stage / frequency
    path.mkdir(parents=True, exist_ok=True)
    return path


def marker_ok(root: Path, stage: str, frequency: str, checkpoint_hash: str) -> bool:
    payload = read_json(Path(root) / "markers" / f"{stage}_{frequency}.done.json", {})
    return payload.get("status") == "complete" and payload.get("checkpoint_sha256") == checkpoint_hash
