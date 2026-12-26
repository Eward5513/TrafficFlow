"""Read lineage fields for the historical joint identity audit."""
from pathlib import Path
from typing import Any

from reimplementation.common.utils.hashing import sha256_file as file_sha256


def node_mapping_sha256(run) -> str:
    return file_sha256(Path(run.package["node_mapping"]))


def lineage_record(run, model) -> dict[str, Any]:
    cfg = run.config
    return {
        "stage": str(run.config.get("staged_id_stage", "none")),
        "experiment_id": cfg.get("experiment_id"),
        "run_id": cfg.get("run_id"),
        "dataset_id": cfg.get("dataset_id"),
        "penetration": run.rate,
        "task": run.task.name,
        "model_seed": int(cfg["model_seed"]),
        "train_sampling_seed": int(cfg["train_sampling_seed"]),
        "evaluation_sampling_seeds": [int(item) for item in cfg["evaluation_sampling_seeds"]],
        "physical_definition_version": cfg.get("physical_definition_version"),
        "state_normalization_sha256": run.package["state_normalization_sha256"],
        "split_manifest_sha256": run.package["split_manifest_sha256"],
        "graph_sha256": run.graph_info["graph_sha256"],
        "node_mapping_sha256": node_mapping_sha256(run),
        "data_file_sha256": getattr(run, "data_file_sha256", None),
        "input_normalization_mode": cfg.get("input_normalization_mode"),
        "input_normalization_sha256": cfg.get("input_normalization_sha256") or "",
        "parent_checkpoint": cfg.get("staged_parent_checkpoint") or "",
        "parent_sha256": cfg.get("staged_parent_sha256") or "",
        "parent_run_id": cfg.get("staged_parent_run_id") or "",
    }


_LINEAGE_MATCH = (
    "dataset_id", "penetration", "task", "model_seed", "train_sampling_seed", "evaluation_sampling_seeds",
    "physical_definition_version", "state_normalization_sha256", "split_manifest_sha256", "graph_sha256",
    "node_mapping_sha256", "data_file_sha256", "input_normalization_mode", "input_normalization_sha256",
)
