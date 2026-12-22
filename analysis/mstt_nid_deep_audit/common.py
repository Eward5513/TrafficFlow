"""Shared paths, checkpoint inventory, and CSV writing for the NID audit.

This module does not train and does not touch GPU state. Checkpoint files are
read and hashed; they are not rewritten.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

CODE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_nid_deep_audit")

PRIMARY_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
PRIMARY_RUNS = {
    "30min": ("variable_30min_p5_p15", "20261203T051221_6051f452"),
    "1h": ("variable_1h_p5_p15", "20261203T051221_2afe5701"),
    "2h": ("variable_2h_p5_p15", "20261203T051221_2e04b5d5"),
    "day": ("variable_day_p5_p15", "20261203T051221_8b7a9dc1"),
}
P35_RUNS = {
    "30min": ("variable_30min_p5_p35", "20261203T234244_8e00da70"),
    "1h": ("variable_1h_p5_p35", "20261203T234244_f986bbfe"),
    "2h": ("variable_2h_p5_p35", "20261203T234244_177836b2"),
    "day": ("variable_day_p5_p35", "20261203T234244_ad2d0165"),
}
EXPERTS = {
    "E1": "ad32_roadclass4_expert_ffn",
    "E2": "ad32_roadclass4_expert_head",
    "E3": "ad32_roadclass4_expert_ffn_head",
    "E4": "ad32_roadclass4_expert_value_ffn_head",
}
FREQUENCIES = ("30min", "1h", "2h", "day")


def ensure_cpu_environment() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "4")


def data_root() -> Path:
    import sys

    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from data_root import data_root as root

    return root()


def cache_dir() -> Path:
    path = data_root() / "xuancheng26/training_results_3s/audits/mstt_nid_deep_audit"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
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


from data_root import training_glob


def run_directory(dataset_id: str, experiment_id: str, run_id: str) -> Path | None:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / dataset_id
    matches = [
        path
        for path in training_glob(root, f"physical_*/MSTT/*/*/{experiment_id}/seed_42/{run_id}")
        if path.is_dir() and "_smoke" not in path.parts
    ]
    return matches[0] if len(matches) == 1 else None


def _row(group: str, role: str, frequency: str, dataset_id: str, experiment_id: str, run_id: str, band: str) -> dict[str, Any] | None:
    directory = run_directory(dataset_id, experiment_id, run_id)
    if directory is None:
        return {
            "group": group,
            "role": role,
            "frequency": frequency,
            "dataset_id": dataset_id,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "penetration": band,
            "status": "missing_directory",
        }
    meta = read_json(directory / "run_metadata.json") or {}
    comparison = read_json(directory / "checkpoint_comparison.json") or {}
    return {
        "group": group,
        "role": role,
        "frequency": frequency,
        "dataset_id": dataset_id,
        "experiment_id": experiment_id,
        "run_id": run_id,
        "penetration": band,
        "status": meta.get("status") or "unknown",
        "directory": directory.as_posix(),
        "parameter_count": meta.get("parameter_count") or meta.get("trainable_parameter_count"),
        "epochs_executed": meta.get("epochs_executed"),
        "best_epoch": meta.get("best_epoch"),
        "same_epoch": comparison.get("same_epoch"),
        "did_not_use_test_for_selection": meta.get("did_not_use_test_for_selection"),
        "d_model": (read_json(directory / "resolved_config.json") or {}).get("d_model"),
        "node_embedding_dim": (read_json(directory / "resolved_config.json") or {}).get("node_embedding_dim"),
        "adaptive_embedding_dim": (read_json(directory / "resolved_config.json") or {}).get("adaptive_embedding_dim"),
        "num_nodes": (read_json(directory / "resolved_config.json") or {}).get("num_nodes"),
    }


def inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    from experiment_archive import evidence
    manifest = read_json(evidence("analysis/mstt_adaptive_capacity_heterogeneity_audit/manifest.json")) or {}
    for item in manifest.get("runs") or []:
        source = Path(item["source"])
        parts = source.parts
        seed_at = parts.index("seed_42")
        experiment_id = parts[seed_at - 1]
        dataset_id = next(part for part in parts if part.startswith("variable_"))
        band = "p5_p35" if "p5_p35" in parts else "p5_p15"
        role = "primary" if item["group"] == "D" and band == "p5_p15" else "capacity"
        row = _row(item["group"], role, item["frequency"], dataset_id, experiment_id, item["run_id"], band)
        if row is not None:
            rows.append(row)
    for frequency, (dataset_id, run_id) in P35_RUNS.items():
        row = _row("D", "penetration", frequency, dataset_id, PRIMARY_EXPERIMENT, run_id, "p5_p35")
        if row is not None:
            rows.append(row)
    state_path = data_root() / "xuancheng26/training_results_3s/operations/mstt_ad32_roadclass4_experts/state.json"
    state = read_json(state_path) or {}
    for job in state.get("jobs") or []:
        if job.get("status") != "completed" or not job.get("run_directory"):
            rows.append({
                "group": job.get("group"),
                "role": "expert",
                "frequency": job.get("frequency"),
                "dataset_id": job.get("dataset_id"),
                "experiment_id": job.get("experiment_id"),
                "run_id": job.get("run_id"),
                "penetration": "p5_p15",
                "status": job.get("status") or "not_completed",
                "directory": job.get("run_directory") or "",
            })
            continue
        row = _row(job["group"], "expert", job["frequency"], job["dataset_id"], job["experiment_id"], job["run_id"], "p5_p15")
        if row is not None:
            rows.append(row)
    return rows


def checkpoint_files(row: dict[str, Any]) -> list[tuple[str, Path]]:
    directory = Path(str(row.get("directory") or ""))
    if not directory.is_dir():
        return []
    best = directory / "best_checkpoint.pt"
    loss = directory / "best_by_loss_checkpoint.pt"
    found = []
    if best.is_file():
        found.append(("best_by_inflow", best))
    if loss.is_file():
        if row.get("same_epoch") is True and best.is_file():
            return found
        found.append(("best_by_loss", loss))
    return found


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible during a CPU-only NID audit")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    out: dict[str, np.ndarray] = {}
    if "embedding.node_embedding.weight" in state:
        out["nid"] = state["embedding.node_embedding.weight"].detach().float().cpu().numpy()
    if "adaptive.adaptive_embedding" in state:
        out["adaptive"] = state["adaptive.adaptive_embedding"].detach().float().cpu().numpy()
    out["epoch"] = np.asarray([payload.get("epoch", -1)])
    del payload
    return out


def finite_count(values: np.ndarray) -> int:
    return int(np.size(values) - np.isfinite(values).sum())
