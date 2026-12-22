"""Paths, chain discovery, and reference runs for the staged NID -> TID audit.

Everything large goes to ``DATA_ROOT/.../audits/mstt_staged_nid_tid_d80_ffn160``; this directory keeps code,
the CSV tables, and the report. Reference runs (independent single-axis road and week tables) are read from
the finished FFN96 queue and, when named separately, the FFN64 queue. An unfinished reference is reported as
NA with its status, never estimated.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from data_root import data_root

OPS_NAME = "mstt_staged_nid_tid_d80_ffn160"
FREQUENCIES = ("30min", "1h", "2h", "day")
DATASET = {"30min": "variable_30min_p5_p15", "1h": "variable_1h_p5_p15", "2h": "variable_2h_p5_p15", "day": "variable_day_p5_p15"}
SEEDS = (42, 43, 44, 45, 46)
EXPERIMENT_A = "staged_nid_d80_ffn160_a"
EXPERIMENT_B = "staged_nid_tid_d80_ffn160_b"
ROAD_KEY = "embedding.node_embedding.weight"
WEEK_KEY = "embedding.week_embedding.weight"
RECONCILE_ATOL = 1e-3
LOW_HISTORY_THRESHOLD = 21
REPO = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
REPORT_DIR = scratch("mstt_staged_nid_tid_d80_ffn160")

REFERENCE_QUEUES = {
    "ffn96": ("mstt_id_pretrain_ffn96", "pretrain_{axis}16_value32_tsf48_ffn96"),
    "ffn64": ("mstt_id_pretrain", "pretrain_{axis}16_value32_tsf48"),
}


def operations_root() -> Path:
    return data_root() / "xuancheng26" / "training_results_3s" / "operations"


def ops_dir() -> Path:
    return operations_root() / OPS_NAME


def audit_data_root() -> Path:
    path = data_root() / "xuancheng26" / "training_results_3s" / "audits" / OPS_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_root() -> Path:
    return data_root() / "xuancheng26" / "training_results_3s"


def force_cpu_environment(threads: int | None = None) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if threads is not None:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
            os.environ[name] = str(int(threads))


# ------------------------------------------------------------------ io
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(array, dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(tuple(values.shape)).encode())
    digest.update(str(values.dtype).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def _cell(value: Any) -> Any:
    value = json_ready(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else value


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            fields.extend(key for key in row if key not in fields)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------ chains and references
def chain_jobs() -> dict[tuple[str, str], dict[str, Any]]:
    """(stage, frequency) -> scheduler job record for the eight formal trainings."""
    state = read_json(ops_dir() / "state.json", {})
    return {(job["stage"], job["frequency"]): job for job in state.get("jobs", [])}


from data_root import training_glob


def locate_run(dataset_id: str, experiment_id: str, run_id: str) -> Path | None:
    root = results_root() / "datasets" / dataset_id
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{experiment_id}/seed_42/{run_id}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def reference_run(batch: str, axis: str, frequency: str) -> tuple[Path | None, str]:
    """Independent single-axis run for ``axis`` in {'road','week'}; second item is its status or reason."""
    queue, pattern = REFERENCE_QUEUES[batch]
    state = read_json(operations_root() / queue / "state.json", {})
    experiment = pattern.format(axis=axis)
    for job in state.get("jobs", []):
        if job.get("axis") == axis and job.get("frequency") == frequency and job.get("experiment_id") == experiment:
            status = str(job.get("train_status"))
            directory = Path(job["run_directory"]) if job.get("run_directory") else locate_run(
                DATASET[frequency], experiment, str(job.get("run_id")))
            if status != "completed" or directory is None:
                return None, f"train_status={status}"
            return directory, "completed"
    return None, "no such job in the reference queue state"


def closed(run_dir: Path) -> bool:
    needed = ("best_checkpoint.pt", "resolved_config.json", "validation_sampling_metrics.json", "test_sampling_metrics.json",
              "run_metadata.json", "checkpoint_comparison.json")
    return all((Path(run_dir) / name).is_file() for name in needed) and not (Path(run_dir) / "last_checkpoint.pt").exists()


def checkpoint_state(run_dir: Path, name: str = "best_checkpoint.pt") -> dict[str, Any]:
    import torch

    payload = torch.load(Path(run_dir) / name, map_location="cpu", weights_only=False)
    return payload


def road_table(run_dir: Path, name: str = "best_checkpoint.pt") -> np.ndarray:
    """Road/NID table of a staged run or of an independent single-axis road run."""
    state = checkpoint_state(run_dir, name)["model_state_dict"]
    return state[ROAD_KEY].detach().cpu().numpy().astype(np.float32)


def week_table(run_dir: Path, name: str = "best_checkpoint.pt") -> np.ndarray:
    state = checkpoint_state(run_dir, name)["model_state_dict"]
    return state[WEEK_KEY].detach().cpu().numpy().astype(np.float32)


def road_edge_ids(run_dir: Path) -> list[str]:
    """Edge ids in table order, from the run's own monitoring record of the node mapping."""
    for candidate in (Path(run_dir) / "monitoring/identity/road/nodes.csv", Path(run_dir) / "monitoring/identity/nodes.csv"):
        if candidate.is_file():
            rows = read_csv(candidate)
            ordered = sorted(rows, key=lambda row: int(row["node_index"]))
            return [str(row["edge_id"]) for row in ordered]
    raise FileNotFoundError(f"no nodes.csv under {run_dir}")


def num(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
