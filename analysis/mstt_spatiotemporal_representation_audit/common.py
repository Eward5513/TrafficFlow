"""Paths, checkpoint reads, and CSV helpers for the spatiotemporal audit.

Checkpoints are hashed before and after each read. This module never writes
into a run directory and never sends work to a GPU.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_nid_deep_audit.common import (
    checkpoint_files,
    data_root,
    inventory,
    sha256_file,
)

CODE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_spatiotemporal_representation_audit")
PRIMARY_GROUP = "D"
PRIMARY_ROLE = "primary"
CLUSTER_SEEDS = (42, 43, 44, 45, 46)
TOD_K = (2, 3, 4, 5, 6, 8, 10, 12, 16)
ROAD_K = (2, 3, 4, 6, 8, 10, 12, 16)
PRIMARY_ROAD_REPS = (
    "nid",
    "A",
    "C_flat",
    "C_norm",
    "C_time_energy",
    "C_time_gram",
    "C_time_cosine",
)
OTHER_ROAD_REPS = ("nid", "A", "C_flat", "C_norm", "C_time_energy")
OTHER_ROAD_K = (2, 4, 8, 16)


def ensure_cpu_environment() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "4")


def cache_dir() -> Path:
    path = data_root() / "xuancheng26/training_results_3s/audits/mstt_spatiotemporal_representation_audit"
    path.mkdir(parents=True, exist_ok=True)
    return path


def fragment_dir(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    path = cache_dir() / "static_fragments" / digest
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_key(row: dict[str, Any], checkpoint_kind: str) -> str:
    return "|".join(
        [
            str(row.get("group")),
            str(row.get("role")),
            str(row.get("frequency")),
            str(row.get("penetration")),
            str(row.get("experiment_id")),
            str(row.get("run_id")),
            checkpoint_kind,
        ]
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"], lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    elif isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def load_tables(path: Path) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible during a CPU-only spatiotemporal audit")
    before = sha256_file(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    after = sha256_file(path)
    if before != after:
        raise RuntimeError(f"checkpoint hash changed while reading {path}")
    state = payload["model_state_dict"]

    def array(key: str) -> np.ndarray | None:
        if key not in state:
            return None
        return state[key].detach().float().cpu().numpy()

    tables = {
        "nid": array("embedding.node_embedding.weight"),
        "tod": array("embedding.tod_embedding.weight"),
        "dow": array("embedding.dow_embedding.weight"),
        "adaptive": array("adaptive.adaptive_embedding"),
        "epoch": int(payload.get("epoch", -1)),
        "sha256": before,
    }
    del payload, state
    return tables


def clock_time(slot: int) -> str:
    minute = int(slot) * 5
    return f"{minute // 60:02d}:{minute % 60:02d}"


def is_primary(row: dict[str, Any], checkpoint_kind: str) -> bool:
    return (
        str(row.get("role")) == PRIMARY_ROLE
        and str(row.get("group")) == PRIMARY_GROUP
        and checkpoint_kind == "best_by_inflow"
        and str(row.get("penetration")) == "p5_p15"
    )


__all__ = [
    "CLUSTER_SEEDS",
    "CODE",
    "OTHER_ROAD_K",
    "OTHER_ROAD_REPS",
    "OUT",
    "PRIMARY_ROAD_REPS",
    "ROAD_K",
    "TOD_K",
    "cache_dir",
    "checkpoint_files",
    "clock_time",
    "data_root",
    "ensure_cpu_environment",
    "fragment_dir",
    "inventory",
    "is_primary",
    "json_ready",
    "load_tables",
    "model_key",
    "read_csv",
    "sha256_file",
    "write_csv",
    "write_json",
]
