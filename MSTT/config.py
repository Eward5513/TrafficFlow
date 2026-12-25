"""Tasks, penetration rates, default configuration, and CLI overlays for MSTT.

Paths are resolved through ``data_root.py``. The four-state windows exist
only in the 3-second-phase package, so that package and its sibling results
root are the defaults, the same place the 9-task baselines read and write.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from data_root import bind_runtime_config, output_root

STATE_CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
# Input-only extension. It is not a prediction target and not a baseline state type.
ALL_SP_C_CHANNELS = STATE_CHANNELS + ("average_speed_raw", "speed_observation_count")
RATES = ("p05", "p10", "p20", "p30", "p40", "p50", "p70")


def summary_rate_sort_key(rate: str) -> tuple[int, int, str]:
    """Order summary rows without treating ``RATES`` as the set of legal keys.

    The seven fixed penetrations stay in their declared order. An observation
    key such as ``p10_p20`` is accepted by ``rate_tag`` from the dataset
    manifest and sorts by its text after those seven.
    """
    text = str(rate)
    if text in RATES:
        return (0, RATES.index(text), "")
    return (1, len(RATES), text)


@dataclass(frozen=True)
class TaskSpec:
    name: str
    input_type: str
    target_type: str

    @property
    def input_channels(self) -> tuple[str, ...]:
        if self.input_type == "afr_stack_inflow":
            return ("observed_inflow", "expert0_final_inflow", "expert1_final_inflow")
        if self.input_type == "all":
            return STATE_CHANNELS
        if self.input_type == "all_sp_c":
            return ALL_SP_C_CHANNELS
        return (self.input_type,)

    @property
    def output_channels(self) -> tuple[str, ...]:
        return STATE_CHANNELS if self.target_type == "all" else (self.target_type,)

    @property
    def in_channels(self) -> int:
        return len(self.input_channels)

    @property
    def out_channels(self) -> int:
        return len(self.output_channels)

    @property
    def baseline_leaf(self) -> str:
        """Directory name the baselines use for the same input/target pair."""
        return f"in_{self.input_type}__out_{self.target_type}"


TASKS: dict[str, TaskSpec] = {
    spec.name: spec
    for spec in (
        TaskSpec("I2I", "inflow", "inflow"),
        TaskSpec("O2O", "outflow", "outflow"),
        TaskSpec("AS2AS", "accumulation_start", "accumulation_start"),
        TaskSpec("AE2AE", "accumulation_end", "accumulation_end"),
        TaskSpec("All2All", "all", "all"),
        TaskSpec("All2I", "all", "inflow"),
        TaskSpec("All2O", "all", "outflow"),
        TaskSpec("All2AS", "all", "accumulation_start"),
        TaskSpec("All2AE", "all", "accumulation_end"),
        TaskSpec("AllSpC2All", "all_sp_c", "all"),
        TaskSpec("AllSpC2I", "all_sp_c", "inflow"),
    )
}


# Controller-only. Keep legacy CLI choices and loops over TASKS unchanged.
AFR_STACK = TaskSpec("AFRStack2I", "afr_stack_inflow", "inflow")


def task_spec(name: str) -> TaskSpec:
    if name == AFR_STACK.name:
        return AFR_STACK
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; choose from {list(TASKS)}")
    return TASKS[name]


def rate_tag(rate: str | int, *, allowed: tuple[str, ...] | list[str] | None = None) -> str:
    """Delegate to the shared checker so ``p10_p20`` is not parsed as an integer."""
    from reimplementation.common.data.r_only_npz_dataset import rate_tag as shared_rate_tag

    return shared_rate_tag(rate, allowed=allowed)


MODEL_DEFAULTS: dict[str, Any] = {
    "d_model": 64,
    "num_heads": 4,
    "temporal_num_heads": None,
    "spatial_num_heads": None,
    "attention_head_dim": None,
    "num_layers": 2,
    "input_window": 12,
    "ffn_hidden_dim": None,
    "dropout": 0.1,
    "attention_dropout": 0.1,
    "embedding_dropout": 0.1,
    "embedding_dropout_scope": "base",
    "use_qk_norm": True,
    "use_rope": True,
    "rope_base": 10000.0,
    "use_gated_attention": False,
    "spatial_attention": "sparse",
    "spatial_direction": "bidirectional",
    "use_edge_type_bias": True,
    "spatial_chunk_size": 64,
    "spatial_checkpoint": True,
    "use_tod": True,
    "use_dow": True,
    "use_node_embedding": True,
    "pretrain_id_axis": "none",
    "identity_init_seed": 42,
    "staged_id_stage": "none",
    "fixed_zero_tail_dim": 0,
    "functional_routing": "none",
    "time_layout": "tod_dow",
    "embedding_fusion": "concat",
    "value_embedding_mode": "joint_linear",
    "value_embedding_dim": 32,
    "node_embedding_dim": 16,
    "tod_embedding_dim": 8,
    "dow_embedding_dim": 8,
    "use_adaptive_embedding": False,
    "base_embedding_dim": None,
    "adaptive_embedding_dim": None,
    "adaptive_embedding_fusion": "add",
    "adaptive_embedding_index_mode": "relative_position",
    "use_inflow_statistics_embedding": False,
    "daily_statistics_embedding_dim": 0,
    "hourly_statistics_embedding_dim": 0,
    "ffn_placement": "after_spatial",
    "attention_order": "TS",
    "attention_layout": "factorized_ts",
    "steps_per_day": 288,
    "norm_eps": 1e-6,
    "head_type": "flatten",
    "conservation_mode": "none",
    "projection_mlp_hidden_dim": 32,
    "tsf_io_gate": False,
    "tsf_io_gate_hidden_dim": 32,
    "tsf_io_gate_init": "zero_last_sigmoid_half",
    "joint_obs_lower_bound": False,
    "count_projection": "E",
    "projection_weights": "dynamic",
    "road_class_routing_enabled": False,
    "road_class_count": 4,
    "road_class_definition": "",
    "road_class_sha256": "",
    "road_class_expert_value": False,
    "road_class_expert_ffn": False,
    "road_class_expert_head": False,
    "tsf_mode": "shared",
}

# Meaning of keys that older run directories never stored: v0.1 predates
# ``embedding_fusion`` (it summed), v0.1/v0.2 predate the adaptive embedding.
# A missing ``value_embedding_mode`` is the original joint Linear, including
# inside a nested ``model_config``. Fill these in before rebuilding an old
# model from its resolved_config.json.
LEGACY_DEFAULTS: dict[str, Any] = {
    "attention_order": "TS",
    "attention_layout": "factorized_ts",
    "temporal_num_heads": None, "spatial_num_heads": None,
    "attention_head_dim": None,
    "base_embedding_dim": None, "adaptive_embedding_dim": None,
    "adaptive_embedding_fusion": "add", "ffn_placement": "after_spatial",
    "adaptive_embedding_index_mode": "relative_position",
    "embedding_fusion": "add", "use_adaptive_embedding": False,
    "use_inflow_statistics_embedding": False,
    "daily_statistics_embedding_dim": 0,
    "hourly_statistics_embedding_dim": 0,
    "value_embedding_mode": "joint_linear",
    "embedding_dropout_scope": "base",
    "conservation_mode": "none", "projection_mlp_hidden_dim": 32,
    "tsf_io_gate": False,
    "tsf_io_gate_hidden_dim": 32,
    "tsf_io_gate_init": "zero_last_sigmoid_half",
    "joint_obs_lower_bound": False,
    "count_projection": "E",
    "projection_weights": "dynamic",
    "road_class_routing_enabled": False,
    "road_class_count": 4,
    "road_class_definition": "",
    "road_class_sha256": "",
    "road_class_expert_value": False,
    "road_class_expert_ffn": False,
    "road_class_expert_head": False,
    "pretrain_id_axis": "none",
    "identity_init_seed": 42,
    "staged_id_stage": "none",
    "fixed_zero_tail_dim": 0,
    "functional_routing": "none",
    "observation_mode": "none",
    "time_layout": "tod_dow",
    "tsf_mode": "shared",
}

TRAIN_DEFAULTS: dict[str, Any] = {
    "conservation_lambda": 0.1,
    "projection_raw_loss_weight": 0.5,
    "projection_consistency_weight": 0.0,
    "projection_supervision": "all",
    "seed": 42,
    "device": "auto",
    "batch_size": 16,
    "eval_batch_size": 32,
    "epochs": 100,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "lr_scheduler": "cosine",
    "lr_warmup_epochs": 5,
    "lr_warmup_init": 1e-6,
    "lr_min": 1e-6,
    "loss": "mae_raw",
    "huber_delta": 1.0,
    "channel_balance": "none",
    "selection_metric": "val_loss",
    "early_stop_patience": 20,
    "clip_grad_norm": 5.0,
    "amp": "none",
    "allow_tf32": False,
    "num_workers": 0,
    # ram keeps the concatenated loader. mapped is the read-only npy cache used by the time-layout queue.
    "window_storage": "ram",
    "result_write_mode": "staging",
    "validation_cache_gib": 0,
    "chunked_eval": False,
    "save_test_predictions": True,
    "save_validation_predictions": False,
    "max_train_batches": None,
    "max_eval_batches": None,
    # False keeps the historical logs. True collects the full monitoring suite
    # (former levels 1–4 together). monitor_level remains a legacy input.
    "monitor_enabled": False,
    "monitor_level": 0,
    "monitor_schema_version": 2,
    "monitor_source": "default",
    "monitor_legacy_level": None,
    "monitor_module_interval": 5,
    "monitor_mechanism_epochs": [1, 5, 20, 50, 100],
    "monitor_probe_size": 4,
    # Detail gradient and AdamW rows. This is not a second monitoring switch.
    "monitor_update_sample_interval": 25,
    # Stored NPZ Z-score. mixed_sqrt_log_zscore rebuilds all_sp_c from x_raw.
    "input_normalization_mode": "zscore",
    "input_normalization_parameters": "",
    "input_normalization_sha256": "",
    # Positive per-channel divisors for input_normalization_mode=fixed_divisor.
    "input_scale_divisors": [],
}

DATA_DEFAULTS: dict[str, Any] = {
    # baseline plus a conservation mode is stored as conservation_<mode>.
    # Any other id is kept, so a new run does not share that directory.
    "experiment_id": "baseline",
    "dataset_id": "fixed_uniform",
    "sampling_root": "xuancheng26/training_data_3s/datasets/fixed_uniform/sampling_seeds",
    "model_seed": 42,
    "train_sampling_seed": 42,
    "evaluation_sampling_seeds": [42, 43, 44, 45, 46],
    "data_root": "xuancheng26/training_data_3s/datasets/fixed_uniform/sampling_seeds/seed_42/flow/window_data",
    "graph_path": "xuancheng26/training_data_3s/graph/r_graph.npz",
    "r_nodes": "xuancheng26/training_data_3s/graph/r_nodes.csv",
    "output_root": "xuancheng26/training_results_3s/MSTT",
    "num_nodes": 1406,
    "target_mode": "last-observed-step",
    "inflow_statistics_path": "",
    "inflow_statistics_sha256": "",
    "road_class_path": "",
    "forecast_horizon": 0,
    "forecast_sample_protocol": "",
    "forecast_input_source": "",
    "reconstructor_run_id": "",
    "reference_config_path": "",
    # Stage B of the staged NID -> TID run starts from stage A's selected checkpoint.
    "staged_parent_checkpoint": "",
    "staged_parent_sha256": "",
    "staged_parent_run_dir": "",
    "staged_parent_run_id": "",
}


# Frozen from the completed best experiment, including its nonstandard FFN width.
_FROZEN = json.loads((Path(__file__).parent / "configs/default.json").read_text(encoding="utf-8"))
MODEL_DEFAULTS.update({k: v for k, v in _FROZEN.items() if k in MODEL_DEFAULTS})
TRAIN_DEFAULTS.update({k: v for k, v in _FROZEN.items() if k in TRAIN_DEFAULTS})

def default_config() -> dict[str, Any]:
    return copy.deepcopy({**DATA_DEFAULTS, **MODEL_DEFAULTS, **TRAIN_DEFAULTS})


def _legacy_monitor_enabled(level: object) -> bool:
    if isinstance(level, bool):
        raise ValueError(f"monitor_level must be an integer 0–4, got {level!r}")
    value = int(level)
    if value not in (0, 1, 2, 3, 4):
        raise ValueError(f"monitor_level must be an integer 0–4, got {level!r}")
    return value > 0


def _reject_monitor_conflict(payload: Mapping[str, Any], source: str) -> None:
    if "monitor_enabled" not in payload or "monitor_level" not in payload:
        return
    enabled = payload["monitor_enabled"]
    if isinstance(enabled, str):
        enabled = _parse_bool(enabled)
    if bool(enabled) != _legacy_monitor_enabled(payload["monitor_level"]):
        raise ValueError(
            f"{source} sets conflicting monitor_enabled={payload['monitor_enabled']!r} "
            f"and monitor_level={payload['monitor_level']!r}"
        )


def finalize_monitor(config: dict[str, Any], explicit: Mapping[str, Any]) -> None:
    """Turn the legacy level into the boolean switch.

    A new enabled run collects the whole former level-4 suite. The stored
    legacy level is kept as history and is not rewritten on old result files.
    """
    if "monitor_enabled" in explicit:
        enabled = bool(config["monitor_enabled"])
        source = "monitor_enabled"
        legacy = int(explicit["monitor_level"]) if "monitor_level" in explicit else None
    elif "monitor_level" in explicit:
        legacy = int(config["monitor_level"])
        enabled = _legacy_monitor_enabled(legacy)
        source = "legacy_monitor_level"
        print(
            f"[MSTT] monitor_level={legacy} is a legacy input; using monitor_enabled={str(enabled).lower()}",
            file=sys.stderr,
            flush=True,
        )
    else:
        enabled = bool(config.get("monitor_enabled", False))
        source = str(config.get("monitor_source") or "default")
        legacy = config.get("monitor_legacy_level")
    config["monitor_enabled"] = enabled
    config["monitor_source"] = source
    config["monitor_legacy_level"] = legacy
    config["monitor_schema_version"] = 2
    # Effective collection depth. Enabled means every former level, not level 1.
    config["monitor_level"] = 4 if enabled else 0


def load_config(path: Path | None) -> dict[str, Any]:
    config = default_config()
    if path is not None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        reject_retired_config(payload)
        unknown = sorted(set(payload) - set(config))
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {unknown}")
        _reject_monitor_conflict(payload, f"config file {path}")
        config.update(payload)
        finalize_monitor(config, payload)
    return bind_runtime_config(config)


def _parse_bool(text: str) -> bool:
    value = str(text).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {text!r}")


def _parse_optional_int(text: str) -> int | None:
    return None if str(text).lower() in {"none", "null", ""} else int(text)


_OPTIONAL_INT_KEYS = {"ffn_hidden_dim", "max_train_batches", "max_eval_batches", "early_stop_patience",
                      "base_embedding_dim", "adaptive_embedding_dim",
                      "temporal_num_heads", "spatial_num_heads", "attention_head_dim"}
_CHOICES = {
    "attention_order": ("TS",),
    "attention_layout": ("factorized_ts",),
    "adaptive_embedding_fusion": ("add", "concat"),
    "adaptive_embedding_index_mode": ("relative_position", "road_dow_tod", "road_tod"),
    "time_layout": ("tod_dow", "tod_daytype", "hour_daytype", "joint_slot", "joint_hour", "tod_jointhour"),
    "ffn_placement": ("after_spatial",),
    "conservation_mode": ("none", "soft", "projected"),
    "projection_supervision": ("all",),
    "count_projection": ("E", "N", "J2", "J4"),
    "projection_weights": ("dynamic", "identity", "uniform", "global", "signed"),
    "spatial_attention": ("sparse", "global"),
    "spatial_direction": ("forward", "backward", "bidirectional"),
    "head_type": ("flatten",),
    "embedding_fusion": ("add", "concat"),
    "value_embedding_mode": (
        "joint_linear",
        "separate_mlp",
        "state_aux_gate",
        "state_aux_gate_independent_mlp",
    ),
    "embedding_dropout_scope": ("base", "value_only", "full"),
    "pretrain_id_axis": ("none", "week", "road", "staged_nid_tid", "road_week"),
    "staged_id_stage": ("none", "nid", "tid"),
    "input_normalization_mode": ("zscore", "mixed_sqrt_log_zscore", "fixed_divisor"),
    "loss": ("mae_raw", "huber_raw", "mse_raw"),
    "channel_balance": ("none", "target_std"),
    "selection_metric": ("mean_validation_mae",),
    "amp": ("none", "bf16", "fp16"),
    "lr_scheduler": ("cosine", "none"),
    "tsf_mode": ("shared", "flow_stock_parallel", "flow_stock_ffn"),
}


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """One flag per config key, e.g. ``--d-model`` (``--d_model`` also works)."""
    for key, value in default_config().items():
        flags = [f"--{key.replace('_', '-')}"]
        if "_" in key:
            flags.append(f"--{key}")
        kwargs: dict[str, Any] = {"dest": key, "default": argparse.SUPPRESS}
        if key in _OPTIONAL_INT_KEYS:
            kwargs["type"] = _parse_optional_int
        elif isinstance(value, list):
            kwargs["type"] = int
            kwargs["nargs"] = "+"
        elif isinstance(value, bool):
            kwargs["type"] = _parse_bool
        elif isinstance(value, int):
            kwargs["type"] = int
        elif isinstance(value, float):
            kwargs["type"] = float
        else:
            kwargs["type"] = str
        if key in _CHOICES:
            kwargs["choices"] = _CHOICES[key]
        parser.add_argument(*flags, **kwargs)


def overlay_args(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    passed = [key for key in default_config() if hasattr(args, key)]
    cli_monitor = {key: getattr(args, key) for key in ("monitor_enabled", "monitor_level") if key in passed}
    _reject_monitor_conflict(cli_monitor, "CLI")
    for key in passed:
        config[key] = getattr(args, key)
    if cli_monitor:
        finalize_monitor(config, cli_monitor)
    config["explicit_path_keys"] = [key for key in passed if key in {"dataset_id", "sampling_root"}]
    if hasattr(args, "seed") and not hasattr(args, "model_seed"):
        config["model_seed"] = args.seed
    from data_root import SAMPLING_SEEDS
    from reimplementation.common.data.sampling_seeds import configure_sampling
    return configure_sampling(
        config,
        model_name="MSTT",
        allowed_train_sampling_seeds=SAMPLING_SEEDS,
    )


def resolve_ffn_hidden_dim(d_model: int, value: int | None) -> int:
    """SwiGLU default: 8/3 * d_model rounded up to a multiple of 8 (FFN params ~ 4d ReLU)."""
    if value is not None:
        return int(value)
    hidden = int(round(8 * int(d_model) / 3))
    return ((hidden + 7) // 8) * 8


def _statistics_extra_dim(config: Mapping[str, Any]) -> int:
    """Concatenated statistics width. Disabled runs stay at zero and skip the file."""
    enabled = bool(config.get("use_inflow_statistics_embedding", False))
    daily = int(config.get("daily_statistics_embedding_dim") or 0)
    hourly = int(config.get("hourly_statistics_embedding_dim") or 0)
    path = str(config.get("inflow_statistics_path") or "")
    digest = str(config.get("inflow_statistics_sha256") or "")
    if not enabled:
        if daily != 0 or hourly != 0:
            raise ValueError("statistics embedding dimensions must be 0 when the module is off")
        if path or digest:
            raise ValueError("inflow statistics path and sha256 must be empty when the module is off")
        return 0
    if daily < 1 or hourly < 1:
        raise ValueError("inflow statistics embedding requires positive daily and hourly widths")
    if str(config.get("embedding_fusion", "add")) != "concat" or str(config.get("adaptive_embedding_fusion", "add")) != "concat":
        raise ValueError("inflow statistics embedding requires concat base and adaptive fusion")
    if not bool(config.get("use_adaptive_embedding", False)):
        raise ValueError("inflow statistics embedding requires use_adaptive_embedding")
    if not bool(config.get("use_tod", False)):
        raise ValueError("inflow statistics embedding requires use_tod")
    from MSTT.data.inflow_statistics import verify_configured_statistics

    verify_configured_statistics(config)
    return daily + hourly


IDENTITY_FFN_WIDTHS = (64, 96)
STAGED_D_MODEL = 80
STAGED_FFN_WIDTH = 160


def _validate_staged_identity(config: Mapping[str, Any], base_dim: int) -> None:
    """Fixed 80-d staged layout: value 32 | NID 16 | TID 16 | STID 16, d_model=80, FFN 160."""
    from MSTT.model.embedding import STAGED_AXIS, embedding_widths

    if str(config.get("pretrain_id_axis")) != STAGED_AXIS:
        raise ValueError(f"pretrain_id_axis must be {STAGED_AXIS}")
    stage = str(config.get("staged_id_stage") or "none")
    if stage not in {"nid", "tid"}:
        raise ValueError(f"staged_id_stage must be nid or tid, got {stage!r}")
    if stage == "nid" and any(
        str(config.get(key) or "") for key in (
            "staged_parent_checkpoint", "staged_parent_sha256", "staged_parent_run_dir", "staged_parent_run_id",
        )
    ):
        raise ValueError("stage nid trains from scratch and carries no parent checkpoint")
    seed = config.get("identity_init_seed", 42)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"identity_init_seed must be a non-negative integer, got {seed!r}")
    if str(config.get("embedding_fusion")) != "concat":
        raise ValueError("staged identity requires embedding_fusion=concat")
    if str(config.get("value_embedding_mode")) != "state_aux_gate":
        raise ValueError("staged identity requires value_embedding_mode=state_aux_gate")
    if int(config.get("value_embedding_dim", 0)) != 32 or int(config.get("node_embedding_dim", 0)) != 16:
        raise ValueError("staged identity requires value_embedding_dim=32 and node_embedding_dim=16")
    if int(config["d_model"]) != STAGED_D_MODEL or int(base_dim) != STAGED_D_MODEL:
        raise ValueError(
            f"staged identity requires d_model=base_embedding_dim={STAGED_D_MODEL}, got {config['d_model']} / {base_dim}"
        )
    if config.get("ffn_hidden_dim") is None or int(config["ffn_hidden_dim"]) != STAGED_FFN_WIDTH:
        raise ValueError(
            f"staged identity requires an explicit ffn_hidden_dim={STAGED_FFN_WIDTH}, got {config.get('ffn_hidden_dim')!r}"
        )
    if int(config.get("num_heads", 0)) != 4:
        raise ValueError("staged identity requires num_heads=4")
    head_dim = config.get("attention_head_dim")
    if head_dim is not None and int(head_dim) != 20:
        raise ValueError("staged identity uses 4 heads of dimension 20; leave attention_head_dim null or set 20")
    for key in ("temporal_num_heads", "spatial_num_heads"):
        if config.get(key) is not None and int(config[key]) != 4:
            raise ValueError(f"{key} must stay null or 4 for the staged layout")
    if bool(config.get("use_adaptive_embedding", False)):
        raise ValueError("staged identity disables the adaptive table")
    if int(config.get("adaptive_embedding_dim") or 0) < 1:
        raise ValueError("disabled adaptive_embedding_dim must stay a positive unused placeholder")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("staged identity disables inflow statistics")
    if bool(config.get("tsf_io_gate", False)) or bool(config.get("joint_obs_lower_bound", False)):
        raise ValueError("staged identity disables the TSF gate and the joint lower bound")
    if bool(config.get("road_class_routing_enabled", False)) or any(
        bool(config.get(key, False)) for key in (
            "road_class_expert_value", "road_class_expert_ffn", "road_class_expert_head",
        )
    ):
        raise ValueError("staged identity disables road-class experts")
    if bool(config.get("use_tod", False)) or bool(config.get("use_dow", False)):
        raise ValueError("staged identity disables the separate TOD and DOW tables")
    if not bool(config.get("use_node_embedding", True)):
        raise ValueError("staged identity keeps the road table")
    if str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("staged identity drops the 80-d concatenation once (scope=base)")
    if str(config.get("spatial_attention")) != "global" or not bool(config.get("use_rope", False)):
        raise ValueError("staged identity keeps global spatial attention and temporal RoPE")
    if not bool(config.get("use_qk_norm", False)):
        raise ValueError("staged identity keeps QK-Norm")
    if str(config.get("conservation_mode")) != "projected" or int(config.get("projection_mlp_hidden_dim", 0)) != 32:
        raise ValueError("staged identity keeps the equality projection 84->32->4")
    if int(config.get("input_window", 0)) != 12:
        raise ValueError("staged identity reads 12 history steps")
    if int(config.get("steps_per_day", 288)) != 288:
        raise ValueError("staged identity expects 288 steps per day")
    embedding_widths(
        "concat", base_dim, 32, 16, config.get("tod_embedding_dim"), config.get("dow_embedding_dim"),
        identity_axis=STAGED_AXIS, identity_dim=16,
    )


JOINT_D_MODEL = 64
JOINT_FFN_WIDTH = 176


def _validate_joint_identity(config: Mapping[str, Any], base_dim: int) -> None:
    """Free joint layout this round: Value32 | NID16 | TOW16 = 64 on the Adaptive0 backbone, Adaptive off.

    The embedding itself only needs value + NID + TOW to equal the base width, so a later
    Value32 + NID16 + TOW16 + Adaptive32 model (base 64, d_model 96) is a different config, not a
    different embedding. This round's validator pins the Adaptive0 backbone and refuses Adaptive.
    """
    from MSTT.model.embedding import JOINT_AXIS, embedding_widths

    if str(config.get("pretrain_id_axis")) != JOINT_AXIS:
        raise ValueError(f"pretrain_id_axis must be {JOINT_AXIS}")
    if str(config.get("staged_id_stage") or "none") != "none":
        raise ValueError("staged_id_stage requires pretrain_id_axis=staged_nid_tid")
    if any(str(config.get(key) or "") for key in (
        "staged_parent_checkpoint", "staged_parent_sha256", "staged_parent_run_dir", "staged_parent_run_id",
    )):
        raise ValueError("joint identity trains from scratch and carries no parent checkpoint")
    seed = config.get("identity_init_seed", 42)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"identity_init_seed must be a non-negative integer, got {seed!r}")
    if str(config.get("embedding_fusion")) != "concat":
        raise ValueError("joint identity requires embedding_fusion=concat")
    if str(config.get("value_embedding_mode")) != "state_aux_gate":
        raise ValueError("joint identity keeps the Adaptive0 value_embedding_mode=state_aux_gate")
    if int(config.get("value_embedding_dim", 0)) != 32 or int(config.get("node_embedding_dim", 0)) != 16:
        raise ValueError("joint identity requires value_embedding_dim=32 and node_embedding_dim=16")
    if int(base_dim) != JOINT_D_MODEL or int(config["d_model"]) != JOINT_D_MODEL:
        raise ValueError(f"joint identity needs base width = d_model = {JOINT_D_MODEL}, got {base_dim} / {config['d_model']}")
    if config.get("ffn_hidden_dim") is None or int(config["ffn_hidden_dim"]) != JOINT_FFN_WIDTH:
        raise ValueError(f"joint identity requires an explicit ffn_hidden_dim={JOINT_FFN_WIDTH}, got {config.get('ffn_hidden_dim')!r}")
    if int(config.get("num_heads", 0)) != 4 or config.get("attention_head_dim") is not None:
        raise ValueError("joint identity keeps 4 heads of dimension 16 (attention_head_dim null)")
    for key in ("temporal_num_heads", "spatial_num_heads"):
        if config.get(key) is not None and int(config[key]) != 4:
            raise ValueError(f"{key} must stay null or 4")
    if bool(config.get("use_adaptive_embedding", False)):
        raise ValueError("this joint round forbids the adaptive embedding")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("joint identity disables inflow statistics")
    if bool(config.get("tsf_io_gate", False)) or bool(config.get("joint_obs_lower_bound", False)):
        raise ValueError("joint identity disables the TSF gate and the joint lower bound")
    if bool(config.get("road_class_routing_enabled", False)) or any(
        bool(config.get(key, False)) for key in ("road_class_expert_value", "road_class_expert_ffn", "road_class_expert_head")
    ):
        raise ValueError("joint identity disables road-class experts")
    if bool(config.get("use_tod", False)) or bool(config.get("use_dow", False)):
        raise ValueError("joint identity disables the separate TOD and DOW tables")
    if not bool(config.get("use_node_embedding", True)):
        raise ValueError("joint identity keeps the road table")
    if str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("joint identity drops the 64-d concatenation once (scope=base)")
    if str(config.get("spatial_attention")) != "global" or not bool(config.get("use_rope", False)):
        raise ValueError("joint identity keeps global spatial attention and temporal RoPE")
    if not bool(config.get("use_qk_norm", False)):
        raise ValueError("joint identity keeps QK-Norm")
    if str(config.get("conservation_mode")) != "projected" or int(config.get("projection_mlp_hidden_dim", 0)) != 32:
        raise ValueError("joint identity keeps the equality projection (hidden 32)")
    if int(config.get("input_window", 0)) != 12:
        raise ValueError("joint identity reads 12 history steps")
    if int(config.get("steps_per_day", 288)) != 288:
        raise ValueError("joint identity expects 288 steps per day")
    embedding_widths(
        "concat", base_dim, 32, 16, config.get("tod_embedding_dim"), config.get("dow_embedding_dim"),
        identity_axis=JOINT_AXIS, identity_dim=16,
    )


def _validate_identity_pretrain(config: Mapping[str, Any], base_dim: int) -> None:
    """Week/road pretraining is Value32 + one ID16 table, with the D gates kept and the other tables off."""
    from MSTT.model.embedding import embedding_widths

    axis = str(config.get("pretrain_id_axis") or "none")
    if axis not in {"week", "road"}:
        raise ValueError(f"pretrain_id_axis must be week or road, got {axis!r}")
    seed = config.get("identity_init_seed", 42)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"identity_init_seed must be a non-negative integer, got {seed!r}")
    if str(config.get("embedding_fusion")) != "concat":
        raise ValueError("identity pretraining requires embedding_fusion=concat")
    if str(config.get("value_embedding_mode")) != "state_aux_gate":
        raise ValueError("identity pretraining requires value_embedding_mode=state_aux_gate")
    if int(config.get("value_embedding_dim", 0)) != 32 or int(config.get("node_embedding_dim", 0)) != 16:
        raise ValueError("identity pretraining requires value_embedding_dim=32 and node_embedding_dim=16")
    if int(config["d_model"]) != 48 or int(base_dim) != 48:
        raise ValueError(f"identity pretraining requires d_model=base_embedding_dim=48, got {config['d_model']} / {base_dim}")
    if int(config.get("ffn_hidden_dim") or 0) not in IDENTITY_FFN_WIDTHS:
        raise ValueError(
            f"identity pretraining requires an explicit ffn_hidden_dim in {IDENTITY_FFN_WIDTHS}, "
            f"got {config.get('ffn_hidden_dim')!r}"
        )
    if int(config.get("num_heads", 0)) != 4:
        raise ValueError("identity pretraining requires num_heads=4")
    head_dim = config.get("attention_head_dim")
    if head_dim is not None and int(head_dim) != 12:
        raise ValueError("identity pretraining uses 4 heads of dimension 12; leave attention_head_dim null or set 12")
    if bool(config.get("use_adaptive_embedding", False)):
        raise ValueError("identity pretraining disables the adaptive table")
    if int(config.get("adaptive_embedding_dim") or 0) < 1:
        raise ValueError("disabled adaptive_embedding_dim must stay a positive unused placeholder")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("identity pretraining disables inflow statistics")
    if bool(config.get("tsf_io_gate", False)) or bool(config.get("joint_obs_lower_bound", False)):
        raise ValueError("identity pretraining disables the TSF gate and the joint lower bound")
    if bool(config.get("road_class_routing_enabled", False)) or any(
        bool(config.get(key, False)) for key in (
            "road_class_expert_value", "road_class_expert_ffn", "road_class_expert_head",
        )
    ):
        raise ValueError("identity pretraining disables road-class experts")
    if bool(config.get("use_tod", False)) or bool(config.get("use_dow", False)):
        raise ValueError("identity pretraining disables the separate TOD and DOW tables")
    if axis == "week" and bool(config.get("use_node_embedding", False)):
        raise ValueError("week pretraining disables the node table")
    if axis == "road" and not bool(config.get("use_node_embedding", True)):
        raise ValueError("road pretraining keeps the node table as its only identity")
    if str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("identity pretraining drops the value+id concatenation once (scope=base)")
    if str(config.get("spatial_attention")) != "global" or not bool(config.get("use_rope", False)):
        raise ValueError("identity pretraining keeps global spatial attention and temporal RoPE")
    if not bool(config.get("use_qk_norm", False)):
        raise ValueError("identity pretraining keeps QK-Norm")
    if str(config.get("conservation_mode")) != "projected" or int(config.get("projection_mlp_hidden_dim", 0)) != 32:
        raise ValueError("identity pretraining keeps the equality projection 52→32→4")
    embedding_widths(
        "concat", base_dim, 32, 16, config.get("tod_embedding_dim"), config.get("dow_embedding_dim"),
        identity_axis=axis, identity_dim=16,
    )


def _validate_road_dow_tod(config: Mapping[str, Any]) -> None:
    """Free road x day-of-week x time-of-day Adaptive32 table: only the index mode and table size change."""
    if str(config.get("adaptive_embedding_index_mode", "relative_position")) != "road_dow_tod":
        return
    if not bool(config.get("use_adaptive_embedding", False)) or str(config.get("adaptive_embedding_fusion")) != "concat":
        raise ValueError("road_dow_tod needs a concatenated adaptive embedding")
    if str(config.get("pretrain_id_axis") or "none") != "none":
        raise ValueError("road_dow_tod is a separate-TOD/DOW Adaptive32 variant; pretrain_id_axis must be none")
    if not bool(config.get("use_tod", False)) or not bool(config.get("use_dow", False)):
        raise ValueError("road_dow_tod keeps the independent TOD and DOW tables")
    if not bool(config.get("use_node_embedding", False)):
        raise ValueError("road_dow_tod keeps the independent road table")
    if int(config.get("steps_per_day", 288)) != 288 or int(config.get("input_window", 0)) != 12:
        raise ValueError("road_dow_tod expects 288 steps per day and a 12-step window")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("road_dow_tod does not combine with the inflow statistics embedding")
    seed = config.get("identity_init_seed", 42)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"identity_init_seed must be a non-negative integer, got {seed!r}")


def _validate_road_tod(config: Mapping[str, Any]) -> None:
    """Value32 | NID16 | TOD16 | RoadTOD32, d_model 96, no day-of-week parameter or placeholder channel."""
    if str(config.get("adaptive_embedding_index_mode", "relative_position")) != "road_tod":
        return
    expected = {
        "d_model": 96, "base_embedding_dim": 64, "adaptive_embedding_dim": 32, "value_embedding_dim": 32,
        "node_embedding_dim": 16, "tod_embedding_dim": 16, "dow_embedding_dim": 0,
        "steps_per_day": 288, "input_window": 12, "fixed_zero_tail_dim": 0,
    }
    wrong = {key: (config.get(key, MODEL_DEFAULTS.get(key)), value) for key, value in expected.items()
             if int(config.get(key, MODEL_DEFAULTS.get(key)) or 0) != value}
    if wrong:
        raise ValueError(f"road_tod layout mismatch (got, expected): {wrong}")
    if not bool(config.get("use_adaptive_embedding", False)) or str(config.get("adaptive_embedding_fusion")) != "concat":
        raise ValueError("road_tod needs a concatenated adaptive embedding")
    if str(config.get("pretrain_id_axis") or "none") != "none":
        raise ValueError("road_tod is a separate-NID/TOD Adaptive variant; pretrain_id_axis must be none")
    if not bool(config.get("use_tod", False)) or bool(config.get("use_dow", False)) or not bool(config.get("use_node_embedding", False)):
        raise ValueError("road_tod keeps the NID and TOD tables and removes the explicit DOW table (use_dow=false)")
    if str(config.get("embedding_fusion")) != "concat" or str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("road_tod needs concat fusion and base-scope embedding dropout")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("road_tod does not combine with the inflow statistics embedding")
    seed = config.get("identity_init_seed", 42)
    if isinstance(seed, bool) or int(seed) < 0:
        raise ValueError(f"identity_init_seed must be a non-negative integer, got {seed!r}")


def _validate_zero_tail(config: Mapping[str, Any]) -> None:
    """Independent NID32 layout: Value32 | NID32 | fixed zero 32. Only NID is learnable identity."""
    tail = int(config.get("fixed_zero_tail_dim", 0) or 0)
    if tail == 0:
        return
    expected = {
        "d_model": 96, "base_embedding_dim": 64, "value_embedding_dim": 32, "node_embedding_dim": 32,
        "tod_embedding_dim": 0, "dow_embedding_dim": 0, "fixed_zero_tail_dim": 32,
        "steps_per_day": 288, "input_window": 12,
    }
    wrong = {key: (config.get(key, MODEL_DEFAULTS.get(key)), value) for key, value in expected.items()
             if int(config.get(key, MODEL_DEFAULTS.get(key)) or 0) != value}
    if wrong:
        raise ValueError(f"fixed zero tail layout mismatch (got, expected): {wrong}")
    if bool(config.get("use_adaptive_embedding", False)) or bool(config.get("use_tod", False)) or bool(config.get("use_dow", False)):
        raise ValueError("a fixed zero tail replaces the adaptive, TOD and DOW tables; they must be disabled")
    if not bool(config.get("use_node_embedding", False)):
        raise ValueError("a fixed zero tail keeps the road (NID) table")
    if str(config.get("pretrain_id_axis") or "none") != "none":
        raise ValueError("fixed_zero_tail_dim needs pretrain_id_axis=none")
    if str(config.get("embedding_fusion")) != "concat" or str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("a fixed zero tail needs concat fusion and base-scope embedding dropout")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("a fixed zero tail does not combine with the inflow statistics embedding")


def _validate_time_layout(config: Mapping[str, Any]) -> None:
    """A–E replace the 16-d TOD+DOW block. ``tod_dow`` is the historical layout and is not checked here."""
    layout = str(config.get("time_layout") or "tod_dow")
    if layout == "tod_dow":
        return
    expected = {
        "d_model": 96, "base_embedding_dim": 64, "value_embedding_dim": 32, "node_embedding_dim": 16,
        "tod_embedding_dim": 0, "dow_embedding_dim": 0, "adaptive_embedding_dim": 32,
        "steps_per_day": 288, "input_window": 12, "fixed_zero_tail_dim": 0,
    }
    wrong = {key: (int(config.get(key, 0) or 0), value) for key, value in expected.items()
             if int(config.get(key, 0) or 0) != value}
    if wrong:
        raise ValueError(f"time layout {layout} width mismatch (got, expected): {wrong}")
    if bool(config.get("use_tod")) or bool(config.get("use_dow")):
        raise ValueError("a replacement time layout disables the separate TOD and DOW tables")
    if not bool(config.get("use_node_embedding")) or not bool(config.get("use_adaptive_embedding")):
        raise ValueError("a replacement time layout keeps NID16 and the relative-position Adaptive32")
    if str(config.get("adaptive_embedding_index_mode") or "relative_position") != "relative_position":
        raise ValueError("a replacement time layout keeps adaptive_embedding_index_mode=relative_position")
    if str(config.get("embedding_fusion")) != "concat" or str(config.get("embedding_dropout_scope", "base")) != "base":
        raise ValueError("a replacement time layout needs concat fusion and base-scope dropout")


def validate_config(config: Mapping[str, Any]) -> None:
    reject_retired_config(config)
    _validate_road_dow_tod(config)
    _validate_road_tod(config)
    _validate_zero_tail(config)
    _validate_time_layout(config)
    mode = config.get("observation_mode", "none")
    simple_weights = config.get("projection_weights", "dynamic") != "dynamic"
    aux = config.get("projection_aux")
    signed = config.get("signed_projection")
    if config.get("projection_weights") == "signed":
        if (not isinstance(signed, dict) or signed.get("alpha_proj") != 1.
                or signed.get("direction") not in ("off", "linear", "square", "weight_square")
                or signed.get("lambda_aux") != (None if signed["direction"] == "off" else 1.)
                or not signed.get("signature") or aux is not None or config.get("allow_tf32")
                or config.get("projection_mlp_hidden_dim") != 32 or config.get("clip_grad_norm") != 5.):
            raise ValueError("invalid signed projection protocol")
    elif signed is not None:
        raise ValueError("direction supervision requires signed projection")
    if aux is not None:
        if (aux.get("teacher") not in ("mse4", "mae4_inflow") or aux.get("lambda_aux") != 1.
                or aux.get("epsilon") != 1e-4 or not aux.get("signature") or simple_weights
                or config.get("count_projection") != "E" or config.get("clip_grad_norm") != 5.
                or config.get("projection_mlp_hidden_dim") != 32 or config.get("allow_tf32")):
            raise ValueError("invalid auxiliary projection protocol")
    if simple_weights and config.get("count_projection", "E") != "E":
        raise ValueError("simple projection weights require the continuous protocol")
    if simple_weights or config.get("count_projection", "E") != "E" or aux is not None:
        required = dict(conservation_mode="projected", joint_obs_lower_bound=False, loss="mae_raw",
                        projection_supervision="all", channel_balance="none", chunked_eval=True,
                        projection_raw_loss_weight=0.5, projection_consistency_weight=0.0,
                        functional_routing="none", tsf_mode="shared", road_class_routing_enabled=False,
                        amp="none", time_layout="tod_jointhour", input_normalization_mode="zscore")
        if mode != "none" or any(config.get(k) != v for k, v in required.items()):
            raise ValueError("projection variants require the shared four-state physical MAE protocol")
    if mode != "none":
        required = dict(time_layout="tod_jointhour", value_embedding_mode="state_aux_gate",
                        conservation_mode="projected", joint_obs_lower_bound=False,
                        use_inflow_statistics_embedding=False, tsf_io_gate=False,
                        functional_routing="none", projection_supervision="all",
                        projection_mlp_hidden_dim=32, input_normalization_mode="zscore",
                        projection_raw_loss_weight=0.5, projection_consistency_weight=0.0)
        if mode not in ("prior", "current", "innovation") or any(
                config.get(k) != v for k, v in required.items()):
            raise ValueError("invalid observation protocol")
    if config.get("functional_routing", "none") != "none":
        from MSTT.functional_routing import validate_protocol

        validate_protocol(config)
    elif config.get("result_write_mode", "staging") != "staging":
        raise ValueError("direct_final is reserved for AFR")
    if int(config["num_layers"]) != 1:
        raise ValueError("MSTT has exactly one block")
    layout = str(config.get("attention_layout", "factorized_ts"))
    if layout != "factorized_ts":
        raise ValueError(f"attention_layout must be factorized_ts, got {layout!r}")
    if config["attention_order"] != "TS" or config["ffn_placement"] != "after_spatial":
        raise ValueError("factorized_ts requires attention_order=TS and ffn_placement=after_spatial")
    for key, choices in _CHOICES.items():
        fallback = MODEL_DEFAULTS.get(key, TRAIN_DEFAULTS.get(key))
        if str(config.get(key, fallback)) not in choices:
            raise ValueError(f"{key}={config.get(key, fallback)!r} not in {choices}")
    if str(config.get("embedding_dropout_scope", "base")) == "value_only" and str(config.get("embedding_fusion", "add")) != "concat":
        raise ValueError("embedding_dropout_scope=value_only requires embedding_fusion=concat")
    for key in ("conservation_lambda", "projection_raw_loss_weight", "projection_consistency_weight"):
        value = float(config.get(key, TRAIN_DEFAULTS[key]))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    if int(config.get("projection_mlp_hidden_dim", 32)) < 1:
        raise ValueError("projection_mlp_hidden_dim must be positive")
    if config.get("conservation_mode", "none") != "none":
        mode = str(config.get("conservation_mode", "none"))
        allowed_loss = ("mae_raw", "mse_raw") if mode == "projected" else ("mae_raw",)
        if config["loss"] not in allowed_loss or config["channel_balance"] != "none":
            if mode == "projected":
                raise ValueError(
                    "projected requires unbalanced raw-scale mae_raw or mse_raw (channel_balance=none)"
                )
            raise ValueError("soft requires unbalanced raw-scale MAE (mae_raw, channel_balance=none)")
        if config["selection_metric"] not in ("mean_validation_mae",):
            raise ValueError("soft/projected selects mean_validation_mae")
        if config["embedding_fusion"] != "concat" or int(config["input_window"]) != 12:
            raise ValueError("soft/projected requires concat embeddings and a 12-step window")
        if config["spatial_attention"] not in ("sparse", "global"):
            raise ValueError("soft/projected spatial attention must be sparse or global")
        if config["use_adaptive_embedding"] and config.get("adaptive_embedding_fusion") != "concat":
            raise ValueError("soft/projected adaptive embedding must be concatenated, not added")
    horizon = int(config.get("forecast_horizon") or 0)
    if horizon not in (0, 1):
        raise ValueError(f"forecast_horizon must be 0 or 1, got {horizon}")
    if horizon == 0:
        if str(config["target_mode"]) != "last-observed-step":
            raise ValueError("MSTT reconstructs the last observed slot; target_mode must be last-observed-step")
        if str(config.get("forecast_sample_protocol") or "") or str(config.get("forecast_input_source") or ""):
            raise ValueError("forecast protocol fields require forecast_horizon=1")
    else:
        if str(config["target_mode"]) != "next-observed-step":
            raise ValueError("a one-step forecast requires target_mode=next-observed-step")
        if str(config.get("forecast_sample_protocol")) not in {"paired_h1", "base_h1"}:
            raise ValueError("forecast_sample_protocol must be paired_h1 or base_h1")
        if str(config.get("forecast_input_source")) not in {"partial_observation", "frozen_reconstruction"}:
            raise ValueError("forecast_input_source must be partial_observation or frozen_reconstruction")
        if str(config.get("forecast_input_source")) == "frozen_reconstruction":
            if not str(config.get("reconstructor_run_id") or ""):
                raise ValueError("frozen reconstruction requires reconstructor_run_id")
            if str(config.get("value_embedding_mode")) != "separate_mlp":
                raise ValueError("the reconstruction predictor uses separate_mlp on four reconstructed states")
    if bool(config.get("tsf_io_gate", False)):
        if int(config.get("tsf_io_gate_hidden_dim", 32)) < 1:
            raise ValueError("tsf_io_gate_hidden_dim must be positive")
        if str(config.get("tsf_io_gate_init") or "") != "zero_last_sigmoid_half":
            raise ValueError("tsf_io_gate_init must be zero_last_sigmoid_half")
    elif str(config.get("tsf_io_gate_init") or "zero_last_sigmoid_half") != "zero_last_sigmoid_half":
        raise ValueError("tsf_io_gate_init is only changed while tsf_io_gate is enabled")
    if bool(config.get("joint_obs_lower_bound", False)) and str(config.get("conservation_mode", "none")) != "projected":
        raise ValueError("joint_obs_lower_bound requires conservation_mode=projected")
    if int(config["d_model"]) % int(config["num_heads"]) != 0:
        raise ValueError("d_model must be divisible by num_heads")
    if bool(config["use_rope"]) and (int(config["d_model"]) // int(config["num_heads"])) % 2 != 0:
        raise ValueError("RoPE needs an even head dimension")
    for key in ("temporal_num_heads", "spatial_num_heads"):
        heads = attention_head_count(config, key)
        if heads < 1 or int(config["d_model"]) % heads != 0:
            raise ValueError(f"{key}={heads} must be a positive divisor of d_model={config['d_model']}")
    temporal_heads = attention_head_count(config, "temporal_num_heads")
    head_dim = config.get("attention_head_dim")
    if head_dim is not None and int(head_dim) < 1:
        raise ValueError("attention_head_dim must be positive")
    resolved_head_dim = int(config["d_model"]) // temporal_heads if head_dim is None else int(head_dim)
    if bool(config["use_rope"]) and resolved_head_dim % 2 != 0:
        raise ValueError("RoPE needs an even temporal head dimension")
    if int(config["input_window"]) < 1 or int(config["num_layers"]) < 1:
        raise ValueError("input_window and num_layers must be positive")
    if str(config["spatial_attention"]) == "global" and bool(config["use_edge_type_bias"]):
        raise ValueError("use_edge_type_bias does not apply to spatial_attention=global; pass --use-edge-type-bias 0")
    value_mode = str(config.get("value_embedding_mode", "joint_linear"))
    if value_mode == "separate_mlp":
        if str(config.get("embedding_fusion", "add")) != "concat":
            raise ValueError("value_embedding_mode=separate_mlp requires embedding_fusion=concat")
        value_dim = int(config.get("value_embedding_dim", 0))
        if value_dim < 1:
            raise ValueError("value_embedding_mode=separate_mlp requires a positive value_embedding_dim")
    elif value_mode in {"state_aux_gate", "state_aux_gate_independent_mlp"}:
        if str(config.get("embedding_fusion", "add")) != "concat":
            raise ValueError(f"value_embedding_mode={value_mode} requires embedding_fusion=concat")
        if int(config.get("value_embedding_dim", 0)) != 32:
            raise ValueError(f"value_embedding_mode={value_mode} requires value_embedding_dim=32")
    from MSTT.model.embedding import resolve_embedding_dims

    statistics_extra = _statistics_extra_dim(config)
    base_dim, _ = resolve_embedding_dims(
        config["d_model"], config.get("base_embedding_dim"), config.get("adaptive_embedding_dim"),
        adaptive=config["use_adaptive_embedding"], fusion=config.get("adaptive_embedding_fusion", "add"),
        extra_concat_dim=statistics_extra, zero_tail_dim=int(config.get("fixed_zero_tail_dim", 0) or 0),
    )
    if str(config["embedding_fusion"]) == "concat":
        from MSTT.model.embedding import embedding_widths

        axis = str(config.get("pretrain_id_axis") or "none")
        if axis == "none":
            if str(config.get("staged_id_stage") or "none") != "none":
                raise ValueError("staged_id_stage requires pretrain_id_axis=staged_nid_tid")
            embedding_widths(
                "concat",
                base_dim,
                config["value_embedding_dim"],
                config["node_embedding_dim"],
                config["tod_embedding_dim"],
                config["dow_embedding_dim"],
                time_dim=16 if str(config.get("time_layout") or "tod_dow") != "tod_dow" else 0,
            )
        elif axis == "staged_nid_tid":
            _validate_staged_identity(config, base_dim)
        elif axis == "road_week":
            _validate_joint_identity(config, base_dim)
        else:
            if str(config.get("staged_id_stage") or "none") != "none":
                raise ValueError("staged_id_stage requires pretrain_id_axis=staged_nid_tid")
            _validate_identity_pretrain(config, base_dim)
    elif str(config.get("pretrain_id_axis") or "none") == "staged_nid_tid":
        _validate_staged_identity(config, base_dim)
    elif str(config.get("pretrain_id_axis") or "none") == "road_week":
        raise ValueError("road_week requires embedding_fusion=concat")
    elif str(config.get("pretrain_id_axis") or "none") != "none":
        _validate_identity_pretrain(config, base_dim)
    level = config.get("monitor_level", 0)
    if isinstance(level, bool) or int(level) not in (0, 4):
        raise ValueError(f"resolved monitor_level must be 0 or 4, got {level!r}")
    if bool(config.get("monitor_enabled", False)) != (int(level) == 4):
        raise ValueError("monitor_enabled and the resolved monitor collection level disagree")
    clip_value = config.get("clip_grad_norm", 5.0)
    if isinstance(clip_value, bool) or not math.isfinite(float(clip_value)) or float(clip_value) < 0.0:
        raise ValueError(f"clip_grad_norm must be a finite value >= 0, got {clip_value!r}")
    if int(config.get("monitor_module_interval", 5)) < 1:
        raise ValueError("monitor_module_interval must be a positive integer")
    mechanism_epochs = config.get("monitor_mechanism_epochs", [1, 5, 20, 50, 100])
    if not isinstance(mechanism_epochs, (list, tuple)) or not mechanism_epochs:
        raise ValueError("monitor_mechanism_epochs must be a non-empty list of 1-based epoch numbers")
    if any(isinstance(item, bool) or int(item) < 1 for item in mechanism_epochs):
        raise ValueError(f"monitor_mechanism_epochs must be positive, got {mechanism_epochs!r}")
    if int(config.get("monitor_probe_size", 4)) < 1:
        raise ValueError("monitor_probe_size must be a positive integer")
    sample_interval = config.get("monitor_update_sample_interval", 25)
    if isinstance(sample_interval, bool) or int(sample_interval) < 1:
        raise ValueError(
            f"monitor_update_sample_interval must be a positive integer, got {sample_interval!r}"
        )
    mode = str(config.get("input_normalization_mode") or "zscore")
    divisors = config.get("input_scale_divisors") or []
    if mode == "fixed_divisor":
        from MSTT.data.input_normalization import parse_scale_divisors

        parse_scale_divisors(divisors)
    elif divisors:
        raise ValueError(f"input_scale_divisors is only used by fixed_divisor, got {divisors!r}")
    from MSTT.data.road_flow_classes import verify_configured_road_classes

    verify_configured_road_classes(config)
    validate_tsf_mode(config)


def attention_head_count(config: Mapping[str, Any], key: str) -> int:
    """Missing or null per-attention head counts keep the shared ``num_heads``."""
    value = config.get(key)
    return int(config["num_heads"] if value is None else value)


def with_legacy_defaults(saved: Mapping[str, Any]) -> dict[str, Any]:
    """A stored run config with the old meaning of keys it predates."""
    payload = dict(saved)
    payload.setdefault("result_write_mode", "staging")
    payload.setdefault("validation_cache_gib", 0)
    for key, value in LEGACY_DEFAULTS.items():
        payload.setdefault(key, value)
    if isinstance(payload.get("model_config"), Mapping):
        model = dict(payload["model_config"])
        for key, value in LEGACY_DEFAULTS.items():
            model.setdefault(key, value)
        payload["model_config"] = model
    return payload


_CONSERVATION_TASKS = frozenset({"All2All", "AllSpC2All"})


def validate_tsf_mode(config: Mapping[str, Any], task: TaskSpec | None = None) -> None:
    """``flow_stock_parallel`` is the 12→1 four-state projected reconstruction only.

    Without ``task``, the checks are the ones stored on the flat config. ``train.py``
    passes the task before it claims a GPU.
    """
    mode = str(config.get("tsf_mode") or "shared")
    if mode not in {"shared", "flow_stock_parallel", "flow_stock_ffn"}:
        raise ValueError(f"unsupported tsf_mode {mode!r}")
    if mode == "shared":
        return
    reasons = []
    if int(config.get("input_window") or 0) != 12:
        reasons.append(f"input_window={config.get('input_window')!r}, need 12")
    if str(config.get("target_mode") or "last-observed-step") != "last-observed-step":
        reasons.append(f"target_mode={config.get('target_mode')!r}, need 'last-observed-step'")
    if int(config.get("forecast_horizon") or 0) != 0:
        reasons.append("forecast_horizon must stay 0")
    if str(config.get("conservation_mode") or "none") != "projected":
        reasons.append(f"conservation_mode={config.get('conservation_mode')!r}, need 'projected'")
    if bool(config.get("joint_obs_lower_bound", False)):
        reasons.append("joint_obs_lower_bound")
    if bool(config.get("tsf_io_gate", False)):
        reasons.append("tsf_io_gate")
    if bool(config.get("road_class_routing_enabled", False)) or any(
        bool(config.get(key, False)) for key in (
            "road_class_expert_value", "road_class_expert_ffn", "road_class_expert_head",
        )
    ):
        reasons.append("road-class experts")
    if str(config.get("pretrain_id_axis") or "none") != "none" or str(config.get("staged_id_stage") or "none") != "none":
        reasons.append("identity pretraining or staged training")
    if task is not None:
        if task.name not in {"All2All", "AllSpC2All"}:
            reasons.append(f"task {task.name}, need All2All or AllSpC2All")
        if task.output_channels != STATE_CHANNELS:
            reasons.append(f"outputs {list(task.output_channels)}, need {list(STATE_CHANNELS)}")
    if reasons:
        raise ValueError(
            "flow_stock_parallel only supports All2All/AllSpC2All 12→1 four-state projected reconstruction; "
            "refusing " + ", ".join(reasons)
        )


def validate_conservation_task(config: Mapping[str, Any], task: TaskSpec) -> None:
    mode = config.get("conservation_mode", "none")
    if mode == "none":
        return
    if task.name not in _CONSERVATION_TASKS:
        raise ValueError(
            f"conservation_mode={mode} is only allowed for {sorted(_CONSERVATION_TASKS)}, got {task.name}"
        )
    if task.output_channels != STATE_CHANNELS:
        raise ValueError(
            "conservation requires four-state outputs "
            f"{list(STATE_CHANNELS)} in that order, got {list(task.output_channels)}"
        )


def validate_value_embedding_task(config: Mapping[str, Any], task: TaskSpec) -> None:
    """Channel count and order are known once the task is. Fusion stays in ``validate_config``."""
    mode = str(config.get("value_embedding_mode", "joint_linear"))
    if mode in {"state_aux_gate", "state_aux_gate_independent_mlp"}:
        if task.input_channels != ALL_SP_C_CHANNELS:
            raise ValueError(
                f"value_embedding_mode={mode} requires input channels "
                f"{list(ALL_SP_C_CHANNELS)}, task {task.name} has {list(task.input_channels)}"
            )
        return
    if mode != "separate_mlp":
        return
    allowed = (STATE_CHANNELS, ALL_SP_C_CHANNELS)
    if task.input_channels not in allowed:
        raise ValueError(
            "value_embedding_mode=separate_mlp requires input channels "
            f"{[list(item) for item in allowed]}, task {task.name} has {list(task.input_channels)}"
        )
    channels = len(task.input_channels)
    value_dim = int(config.get("value_embedding_dim", 0))
    if value_dim % channels != 0 or value_dim // channels < 1:
        raise ValueError(
            "value_embedding_mode=separate_mlp requires value_embedding_dim to be a positive "
            f"multiple of the {channels} input channels, got {value_dim}"
        )


def model_values_equal(left: Any, right: Any) -> bool:
    """Equal for checkpoint identity, including ``176`` and ``176.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def model_config_from_saved(saved: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the model identity stored in a resolved config.

    Nested ``model_config`` is the built model. A top-level field fills a key
    the nested config omitted. Keys missing from both take ``LEGACY_DEFAULTS``.
    An explicit disagreement raises. Current defaults are not used to invent a
    value the checkpoint never recorded.
    """
    from MSTT.model.mstt import MSTTConfig

    reject_retired_config(saved)
    names = set(MSTTConfig.__dataclass_fields__)
    raw_model = saved.get("model_config")
    if isinstance(raw_model, Mapping):
        conflicts = []
        for key in sorted(names):
            if key not in raw_model or key not in saved:
                continue
            if saved[key] is None or raw_model[key] is None:
                continue
            if not model_values_equal(saved[key], raw_model[key]):
                conflicts.append(f"{key}: top-level={saved[key]!r} model_config={raw_model[key]!r}")
        if conflicts:
            raise ValueError("saved model_config conflicts with top-level fields: " + "; ".join(conflicts))
        model = {key: raw_model[key] for key in names if key in raw_model}
        for key in names:
            if key not in model and key in saved and saved[key] is not None:
                model[key] = saved[key]
    else:
        model = {key: saved[key] for key in names if key in saved and saved[key] is not None}
        if "in_channels" not in model and saved.get("input_channels") is not None:
            model["in_channels"] = saved["input_channels"]
        if "out_channels" not in model and saved.get("output_channels") is not None:
            model["out_channels"] = saved["output_channels"]
        if "input_window" not in model and saved.get("n_his") is not None:
            model["input_window"] = saved["n_his"]
    for key, value in LEGACY_DEFAULTS.items():
        if key in names:
            model.setdefault(key, value)
    if model.get("ffn_hidden_dim") is None and model.get("d_model") is not None:
        model["ffn_hidden_dim"] = resolve_ffn_hidden_dim(int(model["d_model"]), None)
    missing = [key for key in sorted(names) if key not in model]
    if missing:
        raise ValueError(
            "saved model identity is incomplete; missing "
            f"{missing}. Refusing to fill them from the current defaults."
        )
    return model


def restore_saved_model_fields(config: dict[str, Any], raw_resolved: Mapping[str, Any]) -> None:
    """Copy the built model fields onto a flat config before evaluation rebuilds it."""
    for key, value in model_config_from_saved(raw_resolved).items():
        config[key] = value


def conservation_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Loss identity checked against checkpoints. A missing supervision key is original C (``all``)."""
    return {key: config.get(key, default_config()[key]) for key in (
        "conservation_mode", "conservation_lambda", "projection_raw_loss_weight",
        "projection_consistency_weight", "projection_supervision", "projection_mlp_hidden_dim",
        "joint_obs_lower_bound", "count_projection", "projection_weights",
    )}


def reject_retired_config(saved: Mapping[str, Any]) -> None:
    """Refuse a saved run that explicitly selected a removed structure.

    Inert leftovers on a live checkpoint are ignored: ``history_fusion_mode``
    ``none``, ``temporal_aux_enabled`` false, joint-attention defaults while
    ``attention_layout`` stays ``factorized_ts``, ``backbone_mode=shared``,
    ``state_context_sharing=independent``, ``state_node_sharing=independent``,
    and ``fusion_mlp_hidden_dim`` beside ``head_type=flatten``. A config that
    names a removed structure is not loaded as the current model.
    """
    sources: list[Mapping[str, Any]] = [saved]
    for key in ("model_config", "config"):
        nested = saved.get(key)
        if isinstance(nested, Mapping):
            sources.append(nested)
            inner = nested.get("model_config") if isinstance(nested, Mapping) else None
            if isinstance(inner, Mapping):
                sources.append(inner)
    for source in sources:
        layout = source.get("attention_layout")
        if layout is not None and str(layout) != "factorized_ts":
            raise ValueError(
                f"attention_layout={layout!r} was removed; refusing to load it as factorized_ts"
            )
        history = source.get("history_fusion_mode")
        if history is not None and str(history) != "none":
            raise ValueError(f"history_fusion_mode={history!r} was removed")
        if source.get("temporal_aux_enabled") is True:
            raise ValueError("temporal_aux_enabled was removed")
        scope = source.get("temporal_aux_scope")
        if scope is not None and str(scope) != "history_except_last":
            raise ValueError(f"temporal_aux_scope={scope!r} was removed")
        value_mode = source.get("value_embedding_mode")
        if value_mode is not None and str(value_mode) == "state_aux_gate_split_mlp":
            raise ValueError("value_embedding_mode='state_aux_gate_split_mlp' was removed")
        backbone = source.get("backbone_mode")
        if backbone is not None and str(backbone) != "shared":
            raise ValueError(f"backbone_mode={backbone!r} was removed")
        context_sharing = source.get("state_context_sharing")
        if context_sharing is not None and str(context_sharing) != "independent":
            raise ValueError(f"state_context_sharing={context_sharing!r} was removed")
        node_sharing = source.get("state_node_sharing")
        if node_sharing is not None and str(node_sharing) != "independent":
            raise ValueError(f"state_node_sharing={node_sharing!r} was removed")
        head = source.get("head_type")
        if head is not None and str(head) != "flatten":
            raise ValueError(f"head_type={head!r} was removed")
        supervision = source.get("projection_supervision")
        if supervision is not None and str(supervision) != "all":
            raise ValueError(f"projection_supervision={supervision!r} was removed")


def conservation_output_root(config: Mapping[str, Any], root: Path, *, explicit: bool = False) -> Path:
    """Opt-in experiment roots; an omitted switch preserves historical Mode A paths."""
    mode = config.get("conservation_mode", "none")
    root = Path(root).expanduser()
    if not root.is_absolute():
        root = output_root() / root
    base = output_root() / "xuancheng26" / "training_results_3s" / "MSTT"
    if (mode != "none" or explicit) and root.resolve() == base.resolve():
        root = root / f"v0.2_concat_A2A_{mode}"
    for part in root.parts:
        if part.startswith("v0.2_concat_A2A_") and part != f"v0.2_concat_A2A_{mode}":
            raise ValueError(f"output root {root} belongs to a different conservation mode")
        if mode != "none" and part.startswith(("v0.1", "v0.2", "v0.3", "v0.4")) and not part.startswith("v0.2_concat_A2A_"):
            raise ValueError(f"conservation experiments must not write into legacy experiment {root}")
    # Check the whole experiment root, including other rates/tasks, before any writes.
    for pattern in ("p*/*/seed_*/resolved_config.json", "p*/*/seed_*/*/resolved_config.json",
                    "p*/*/training/seed_*/*/resolved_config.json"):
        for path in root.glob(pattern):
            stored_mode = json.loads(path.read_text(encoding="utf-8")).get("conservation_mode", "none")
            if stored_mode != mode:
                raise ValueError(f"{root} already contains conservation_mode={stored_mode}; use an independent root")
    return root
