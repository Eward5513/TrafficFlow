"""Adaptive-capacity and inflow-heterogeneity experiment matrix.

Twenty-four runs: six structures times four fluctuation frequencies. The 64-d
adaptive control is the finished reference and is not trained again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REFERENCE_EXPERIMENT = "state_aux_gate_d128_projected_all"
REFERENCE_CONFIG = Path(__file__).resolve().parent / "configs" / "all_sp_c_state_aux_gate_d128_projected_all.json"
CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "adaptive_capacity_heterogeneity"
REFERENCE_RUNS = {
    "30min": "20261117T144759_1e0955e2",
    "1h": "20261117T144759_4361df93",
    "2h": "20261117T144759_12c97223",
    "day": "20261117T144759_c9a19f09",
}
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
INPUT_WINDOW = 12
NUM_NODES = 1406
NUM_HEADS = 4
FFN_HIDDEN_DIM = 176

# Priority is the research order, not a GPU partition.
GROUP_ORDER = ("F", "D", "E", "A", "C", "B")
GROUPS: dict[str, dict[str, Any]] = {
    "A": {
        "experiment_id": "state_aux_gate_adaptive0_projected_all_monitor",
        "config_name": "adaptive0.json",
        "adaptive_dim": None,
        "use_adaptive_embedding": False,
        "daily_dim": 0,
        "hourly_dim": 0,
        "d_model": 64,
        "expected_adaptive_params": 0,
    },
    "B": {
        "experiment_id": "state_aux_gate_adaptive8_projected_all_monitor",
        "config_name": "adaptive8.json",
        "adaptive_dim": 8,
        "use_adaptive_embedding": True,
        "daily_dim": 0,
        "hourly_dim": 0,
        "d_model": 72,
        "expected_adaptive_params": INPUT_WINDOW * NUM_NODES * 8,
    },
    "C": {
        "experiment_id": "state_aux_gate_adaptive16_projected_all_monitor",
        "config_name": "adaptive16.json",
        "adaptive_dim": 16,
        "use_adaptive_embedding": True,
        "daily_dim": 0,
        "hourly_dim": 0,
        "d_model": 80,
        "expected_adaptive_params": INPUT_WINDOW * NUM_NODES * 16,
    },
    "D": {
        "experiment_id": "state_aux_gate_adaptive32_projected_all_monitor",
        "config_name": "adaptive32.json",
        "adaptive_dim": 32,
        "use_adaptive_embedding": True,
        "daily_dim": 0,
        "hourly_dim": 0,
        "d_model": 96,
        "expected_adaptive_params": INPUT_WINDOW * NUM_NODES * 32,
    },
    "E": {
        "experiment_id": "state_aux_gate_adaptive128_projected_all_monitor",
        "config_name": "adaptive128.json",
        "adaptive_dim": 128,
        "use_adaptive_embedding": True,
        "daily_dim": 0,
        "hourly_dim": 0,
        "d_model": 192,
        "expected_adaptive_params": INPUT_WINDOW * NUM_NODES * 128,
    },
    "F": {
        "experiment_id": "state_aux_gate_adaptive32_inflow_heterogeneity32_projected_all_monitor",
        "config_name": "adaptive32_inflow_heterogeneity32.json",
        "adaptive_dim": 32,
        "use_adaptive_embedding": True,
        "daily_dim": 16,
        "hourly_dim": 16,
        "d_model": 128,
        "expected_adaptive_params": INPUT_WINDOW * NUM_NODES * 32,
    },
}

# Fields this round is allowed to change relative to the finished 64-d reference.
AUTHORIZED_CONFIG_CHANGES = frozenset({
    "experiment_id",
    "d_model",
    "adaptive_embedding_dim",
    "use_adaptive_embedding",
    "use_inflow_statistics_embedding",
    "daily_statistics_embedding_dim",
    "hourly_statistics_embedding_dim",
    "inflow_statistics_path",
    "inflow_statistics_sha256",
    "monitor_enabled",
    "input_normalization_mode",
    "embedding_dropout_scope",
})
INHERITED_ENGINEERING_NOTES = {
    "monitor_enabled": "The reference runs predate monitor_enabled. This round turns the existing full monitor on. It does not change the loss or the inflow checkpoint rule.",
    "input_normalization_mode": "The reference resolved configs omitted the field. The loader treats that omission as zscore, and these configs set zscore explicitly.",
    "embedding_dropout_scope": "The reference resolved configs omitted the field. Legacy loading uses base, and these configs set base explicitly.",
    "best_by_loss_checkpoint": "The current trainer also keeps the validation-objective checkpoint. Primary results stay on best_checkpoint.pt, selected by mean validation inflow MAE. The reference runs have no loss-selected checkpoint; that comparison is N/A.",
}


def adaptive_parameter_count(group: str) -> int:
    spec = GROUPS[group]
    if not spec["use_adaptive_embedding"]:
        return 0
    return int(INPUT_WINDOW * NUM_NODES * int(spec["adaptive_dim"]))


def build_group_config(group: str, *, statistics_path: str = "", statistics_sha256: str = "") -> dict[str, Any]:
    """One flat training config. Training hyperparameters come from the reference file."""
    spec = GROUPS[group]
    config = json.loads(REFERENCE_CONFIG.read_text(encoding="utf-8"))
    config["experiment_id"] = spec["experiment_id"]
    config["d_model"] = int(spec["d_model"])
    config["num_heads"] = NUM_HEADS
    config["temporal_num_heads"] = None
    config["spatial_num_heads"] = None
    config["attention_head_dim"] = None
    config["ffn_hidden_dim"] = FFN_HIDDEN_DIM
    config["use_adaptive_embedding"] = bool(spec["use_adaptive_embedding"])
    config["base_embedding_dim"] = 64
    config["adaptive_embedding_dim"] = spec["adaptive_dim"]
    config["adaptive_embedding_fusion"] = "concat"
    config["embedding_fusion"] = "concat"
    config["embedding_dropout_scope"] = "base"
    config["input_normalization_mode"] = "zscore"
    config["monitor_enabled"] = True
    config["use_inflow_statistics_embedding"] = bool(spec["daily_dim"] or spec["hourly_dim"])
    config["daily_statistics_embedding_dim"] = int(spec["daily_dim"])
    config["hourly_statistics_embedding_dim"] = int(spec["hourly_dim"])
    if config["use_inflow_statistics_embedding"]:
        if not statistics_path or not statistics_sha256:
            raise ValueError("group F requires the train-only statistics path and sha256")
        config["inflow_statistics_path"] = statistics_path
        config["inflow_statistics_sha256"] = statistics_sha256
    else:
        config["inflow_statistics_path"] = ""
        config["inflow_statistics_sha256"] = ""
    if int(config["d_model"]) % NUM_HEADS != 0 or (int(config["d_model"]) // NUM_HEADS) % 2 != 0:
        raise ValueError(f"{group} head dimension is not an even RoPE width")
    return config


def config_sha256(config: dict[str, Any]) -> str:
    body = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def write_configs(directory: Path | None = None, *, statistics_path: str = "", statistics_sha256: str = "") -> list[Path]:
    destination = Path(directory or CONFIG_DIR)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for group in ("A", "B", "C", "D", "E", "F"):
        config = build_group_config(group, statistics_path=statistics_path, statistics_sha256=statistics_sha256)
        path = destination / GROUPS[group]["config_name"]
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def unauthorized_changes(reference: dict[str, Any], config: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Keys whose values differ and were not part of the capacity design."""
    changes = {}
    for key in sorted(set(reference) | set(config)):
        if key in AUTHORIZED_CONFIG_CHANGES:
            continue
        if reference.get(key) != config.get(key):
            changes[key] = (reference.get(key, "<missing>"), config.get(key, "<missing>"))
    return changes


def build_jobs() -> list[dict[str, str]]:
    """One shared queue. F, D, E, A, C, B, and 30min, 1h, 2h, day inside each group."""
    jobs = []
    for group in GROUP_ORDER:
        spec = GROUPS[group]
        for frequency, dataset_id in DATASETS:
            jobs.append(
                {
                    "job_key": f"{spec['experiment_id']}|{dataset_id}|42|42",
                    "group": group,
                    "experiment_id": spec["experiment_id"],
                    "dataset_id": dataset_id,
                    "frequency": frequency,
                    "config_name": spec["config_name"],
                    "model_seed": "42",
                    "train_sampling_seed": "42",
                }
            )
    if len(jobs) != 24 or len({job["job_key"] for job in jobs}) != 24:
        raise RuntimeError("the capacity queue must contain 24 distinct jobs")
    return jobs


def job_key(experiment_id: str, dataset_id: str, model_seed: int = 42, sampling_seed: int = 42) -> str:
    return f"{experiment_id}|{dataset_id}|{int(model_seed)}|{int(sampling_seed)}"
