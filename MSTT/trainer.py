"""Fixed-backbone MSTT: default train sampling 42; select and evaluate on five samplings.

An explicit ``train_sampling_seed`` in 42–46 reads that published training
directory. Validation and test still cover seeds 42–46.

Each model keeps its own optimizer/loss. Validation selection uses the mean
physical-scale MAE, and the restored best checkpoint evaluates all five test inputs.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import io
import itertools
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch

from data_root import sampling_run_results_dir
from reimplementation.common.data.sampling_seeds import configure_sampling
from reimplementation.common.sampling_evaluation import evaluate_sampling, sampling_history, save_sampling_outputs

from MSTT import CODE_VERSION, MODEL_NAME
from MSTT.config import (
    STATE_CHANNELS,
    TaskSpec,
    rate_tag,
    resolve_ffn_hidden_dim,
    task_spec,
    validate_config,
    with_legacy_defaults,
    validate_conservation_task,
    validate_value_embedding_task,
    model_values_equal,
    model_config_from_saved,
    conservation_settings,
    conservation_output_root,
)
from MSTT.data.dataset import (
    build_loader,
    open_task_datasets,
    target_scaler,
    time_features,
    train_data_sha256,
    validate_state_package,
)
from MSTT.data.input_normalization import (
    ZSCORE_MODE,
    canonical_normalization_config,
    evaluate_sampling_normalized,
    load_input_normalization,
    summarize_model_input,
)
from MSTT.data.graph import load_r_graph
from MSTT.model import MSTT, MSTTConfig
from MSTT.utils.device import resolve_device
from MSTT.utils.losses import (
    RawScaleLoss,
    _objective_part_keys,
    conservation_objective,
    objective_description,
)
from MSTT.utils.conservation_evaluation import collect_conservation_predictions, save_mstt_predictions
from MSTT.utils.metrics import CORE, flat_core, raw_metrics
from reimplementation.common.data.r_only_npz_dataset import SPLITS
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.evaluation import collect_split_predictions
from reimplementation.common.experiment_protocol import (
    ExperimentClock,
    LibCityCosineLRScheduler,
    build_run_metadata,
    peak_memory_mb,
    reset_peak_memory,
)
from reimplementation.common.utils.atomic_io import atomic_write_json, atomic_write_text
from reimplementation.common.utils.checkpoint import assert_checkpoint_compatible, load_checkpoint, save_checkpoint
from reimplementation.common.utils.reproducibility import seed_everything
from reimplementation.common.utils.structured_logging import JsonlLogger, rewrite_jsonl, utc_now
from MSTT.reconstruction import protocol as reconstruction

def selects_inflow_mae(task: TaskSpec) -> bool:
    """Use the inflow winner slot for multivariate tasks predicting inflow."""
    return task.input_type in {"all", "all_sp_c", "afr_stack_inflow"} and "inflow" in task.output_channels


BATCH_KEYS = (
    "x", "y", "y_raw", "x_raw", "day_index", "window_start_slot", "history_end_slot", "target_slot", "sample_index",
    "day_type", "fixed_route_ids", "shrp2_slots",
)
CHECKPOINT_FORMAT = 2
BEST_BY_INFLOW_FILE = "best_checkpoint.pt"
BEST_BY_LOSS_FILE = "best_by_loss_checkpoint.pt"
PENDING_INFLOW_FILE = "best_checkpoint.pending.pt"
PENDING_LOSS_FILE = "best_by_loss_checkpoint.pt".replace(".pt", ".pending.pt")
LEGACY_REQUIRED_OUTPUTS = (
    "best_checkpoint.pt", "last_checkpoint.pt", "training_history.json",
    "validation_sampling_metrics.json", "test_sampling_metrics.json",
)
FORMAT2_REQUIRED_OUTPUTS = (
    "best_checkpoint.pt", "best_by_loss_checkpoint.pt", "training_history.json",
    "validation_sampling_metrics.json", "test_sampling_metrics.json", "checkpoint_comparison.json",
)
REQUIRED_OUTPUTS = LEGACY_REQUIRED_OUTPUTS


def run_directory(output_root: Path, rate: str, task: str, seed: int, config: Mapping[str, Any] | None = None) -> Path:
    spec = task_spec(task)
    cfg = dict(config or {})
    experiment = str(cfg.get("experiment_id") or "baseline")
    mode = str(cfg.get("conservation_mode") or "none")
    if mode != "none" and experiment == "baseline":
        experiment = f"conservation_{mode}"
    run_id = cfg.get("run_id")
    if not run_id:
        from data_root import new_run_id
        run_id = new_run_id("MSTT", str(cfg.get("dataset_id") or "fixed_uniform"))
        if isinstance(config, dict):
            config["run_id"] = run_id
    result = sampling_run_results_dir(
        output_root, spec.input_type, spec.target_type, rate_tag(rate), seed,
        physical_version=cfg.get("physical_definition_version"),
        dataset_id=str(cfg.get("dataset_id") or "") or None,
        model_name="MSTT",
        experiment_id=experiment,
        run_id=str(run_id), result_rel=cfg.get("result_rel"),
    )
    root = Path(output_root)
    if "_smoke" not in root.parts:
        return result
    # The canonical builder drops a trailing ``_smoke`` segment. Keep the
    # smoke run under that root so it cannot share an official experiment directory.
    parts = root.parts
    if "training_results_3s" not in parts:
        return result
    base = Path(*parts[: parts.index("training_results_3s") + 1])
    return root / result.relative_to(base)


def is_smoke(config: Mapping[str, Any]) -> bool:
    return config.get("max_train_batches") is not None or config.get("max_eval_batches") is not None


def _write_adaptive_initial_spectrum(model: MSTT, path: Path) -> None:
    """Record the initialization spectrum before any optimizer step."""
    from MSTT.model.adaptive_spectrum import summarize_adaptive_table

    if model.adaptive is None:
        payload = {
            "status": "absent",
            "reason": "adaptive embedding disabled",
            "parameter_count": 0,
            "shape": None,
        }
    elif model.adaptive.index_mode in ("road_dow_tod", "road_tod"):
        payload = {
            "status": "not_applicable",
            "reason": f"slot-indexed table; its initialization is recorded under monitoring/{model.adaptive.index_mode}",
            "parameter_count": int(model.adaptive.adaptive_embedding.numel()),
            "shape": [int(item) for item in model.adaptive.adaptive_embedding.shape],
        }
    else:
        table = model.adaptive.adaptive_embedding.detach().float().cpu().numpy()
        payload = summarize_adaptive_table(table)
        payload["phase"] = "initialization"
    atomic_write_json(Path(path), payload)


def model_reports(model: MSTT) -> dict[str, Any]:
    """Summaries written into the resolved config."""
    architecture = model.architecture_summary()
    return {
        "embedding": model.embedding_summary(),
        "spatial": model.spatial_summary(),
        "architecture": architecture,
    }


def run_is_complete(run_dir: Path) -> bool:
    meta_path = Path(run_dir) / "run_metadata.json"
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("status") != "completed":
        return False
    if int(meta.get("checkpoint_format", 1)) >= CHECKPOINT_FORMAT:
        if not all((Path(run_dir) / name).is_file() for name in FORMAT2_REQUIRED_OUTPUTS):
            return False
        comparison = json.loads((Path(run_dir) / "checkpoint_comparison.json").read_text(encoding="utf-8"))
        if comparison.get("status") != "complete":
            return False
        if meta.get("archive_protocol") == "chunked_monitor_v1":
            acceptance = Path(run_dir) / "archive_acceptance.json"
            if not acceptance.is_file():
                return False
            body = json.loads(acceptance.read_text(encoding="utf-8"))
            return body.get("status") == "ok"
        return True
    return all((Path(run_dir) / name).is_file() for name in LEGACY_REQUIRED_OUTPUTS)


def model_config(config: Mapping[str, Any], task: TaskSpec) -> MSTTConfig:
    validate_conservation_task(config, task)
    validate_value_embedding_task(config, task)
    return MSTTConfig.from_mapping(
        config,
        num_nodes=int(config["num_nodes"]),
        in_channels=task.in_channels,
        out_channels=task.out_channels,
        ffn_hidden_dim=resolve_ffn_hidden_dim(int(config["d_model"]), config.get("ffn_hidden_dim")),
    )


_CONCAT_WIDTH_KEYS = ("value_embedding_dim", "node_embedding_dim", "tod_embedding_dim", "dow_embedding_dim")


def _effective_model_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    """``add`` fusion ignores the concat widths, so they do not distinguish two ``add`` runs.

    ``value_embedding_mode`` stays in the compared dict. ``joint_linear``,
    ``separate_mlp``, ``state_aux_gate``, and ``state_aux_gate_independent_mlp`` build different value modules, so
    a run directory or checkpoint from one cannot be reused for another.
    ``projection_mlp_hidden_dim`` is inactive unless conservation is projected.
    """
    result = dict(payload)
    if result.get("conservation_mode", "none") != "projected":
        result.pop("projection_mlp_hidden_dim", None)
    if result.get("embedding_fusion") == "add":
        for key in _CONCAT_WIDTH_KEYS:
            result.pop(key, None)
    if not bool(result.get("tsf_io_gate", False)):
        result.pop("tsf_io_gate_hidden_dim", None)
        result.pop("tsf_io_gate_init", None)
    return result


def recorded_train_sampling_seed(payload: Mapping[str, Any]) -> int:
    """Historical runs omitted the field and trained on sampling seed 42."""
    if "train_sampling_seed" in payload and payload.get("train_sampling_seed") is not None:
        return int(payload["train_sampling_seed"])
    nested = payload.get("config")
    if isinstance(nested, Mapping) and nested.get("train_sampling_seed") is not None:
        return int(nested["train_sampling_seed"])
    return 42


def assert_run_dir_matches(run_dir: Path, config: Mapping[str, Any], task: TaskSpec) -> None:
    """Refuse to skip into or resume a run directory trained with another model config or batch size."""
    path = Path(run_dir) / "resolved_config.json"
    if not path.is_file():
        return
    raw = json.loads(path.read_text(encoding="utf-8"))
    stored = with_legacy_defaults(raw)
    if raw.get("flow_specialist") != config.get("flow_specialist"):
        raise ReimplementationError("different specialist run, parent or responsibility")
    if raw.get("high703") != config.get("high703"):
        raise ReimplementationError("different supervision or High703 run identity")
    if config.get("road_class_ffn_fusion", "none") != "none":
        from MSTT.data.road_flow_classes import resolve_softmix_classes

        config = dict(config)
        resolve_softmix_classes(config)
        if stored.get("loo_identity") != config.get("loo_identity"):
            raise ReimplementationError(f"{run_dir} has a different training role or parent")
        if stored.get("softmix_record_version", 1) != config.get("softmix_record_version", 1):
            raise ReimplementationError(f"{run_dir} has different softmix recording version")
        for key in ("road_class_identity", "run_id", "dataset_id", "experiment_id", "schedule_sha256",
                    "physical_definition_version", "normalization_sha256", "epochs", "lr_scheduler",
                    "learning_rate", "weight_decay", "lr_warmup_epochs", "amp", "chunked_eval", "window_storage"):
            if stored.get(key) != config.get(key):
                raise ReimplementationError(f"{run_dir} has different {key}")
    try:
        stored_identity = model_config_from_saved(raw)
    except ValueError as exc:
        raise ReimplementationError(f"{run_dir} resolved_config.json model identity is inconsistent: {exc}") from exc
    current = _effective_model_config(model_config(config, task).to_dict())
    stored_model = _effective_model_config(stored_identity)
    diff = {
        key: (stored_model.get(key), value)
        for key, value in current.items()
        if key not in stored_model or not model_values_equal(stored_model.get(key), value)
    }
    if int(stored.get("batch_size", -1)) != int(config["batch_size"]):
        diff["batch_size"] = (stored.get("batch_size"), int(config["batch_size"]))
    if config.get("conservation_mode", "none") != "none":
        for key, value in conservation_settings(config).items():
            if conservation_settings(stored)[key] != value:
                diff[key] = (conservation_settings(stored)[key], value)
    stored_train_seed = recorded_train_sampling_seed(stored)
    requested_train_seed = int(config.get("train_sampling_seed", 42))
    if stored_train_seed != requested_train_seed:
        diff["train_sampling_seed"] = (stored_train_seed, requested_train_seed)
    stored_model_seed = int(stored.get("model_seed", stored.get("seed", 42)))
    requested_model_seed = int(config.get("model_seed", config.get("seed", 42)))
    if stored_model_seed != requested_model_seed:
        diff["model_seed"] = (stored_model_seed, requested_model_seed)
    stored_eval = [int(item) for item in stored.get("evaluation_sampling_seeds", [42, 43, 44, 45, 46])]
    requested_eval = [int(item) for item in config.get("evaluation_sampling_seeds", [42, 43, 44, 45, 46])]
    if stored_eval != requested_eval:
        diff["evaluation_sampling_seeds"] = (stored_eval, requested_eval)
    stored_enabled = bool(stored.get("monitor_enabled", int(stored.get("monitor_level", 0) or 0) > 0))
    requested_enabled = bool(config.get("monitor_enabled", False))
    if stored_enabled != requested_enabled:
        diff["monitor_enabled"] = (stored_enabled, requested_enabled)
    stored_clip = float(stored.get("clip_grad_norm", 5.0) or 0.0)
    requested_clip = float(config.get("clip_grad_norm", 5.0) or 0.0)
    if stored_clip != requested_clip:
        diff["clip_grad_norm"] = (stored_clip, requested_clip)
    stored_norm = str(stored.get("input_normalization_mode") or ZSCORE_MODE)
    requested_norm = str(config.get("input_normalization_mode") or ZSCORE_MODE)
    if stored_norm != requested_norm:
        diff["input_normalization_mode"] = (stored_norm, requested_norm)
    stored_norm_sha = str(stored.get("input_normalization_sha256") or "")
    requested_norm_sha = str(config.get("input_normalization_sha256") or "")
    if stored_norm_sha != requested_norm_sha:
        diff["input_normalization_sha256"] = (stored_norm_sha, requested_norm_sha)
    stored_stats_sha = str(stored.get("inflow_statistics_sha256") or "")
    requested_stats_sha = str(config.get("inflow_statistics_sha256") or "")
    if stored_stats_sha != requested_stats_sha:
        diff["inflow_statistics_sha256"] = (stored_stats_sha, requested_stats_sha)
    stored_parent = str(stored.get("staged_parent_sha256") or "")
    requested_parent = str(config.get("staged_parent_sha256") or "")
    if stored_parent != requested_parent:
        diff["staged_parent_sha256"] = (stored_parent, requested_parent)
    for key in ("forecast_horizon", "forecast_sample_protocol", "forecast_input_source", "reconstructor_run_id"):
        stored_value = stored.get(key, 0 if key == "forecast_horizon" else "")
        requested_value = config.get(key, 0 if key == "forecast_horizon" else "")
        if str(stored_value) != str(requested_value):
            diff[key] = (stored_value, requested_value)
    if diff:
        raise ReimplementationError(
            f"{run_dir} holds a run with a different config (stored, requested): {diff}; "
            "use another --output-root for a new experiment, or --overwrite to replace it"
        )


def build_optimizer(model: torch.nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    """AdamW; matrices decay, while biases, norm scales, and edge-type logits do not."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim >= 2 and "edge_type_bias" not in name else no_decay).append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(config["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(config["learning_rate"]),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, config: Mapping[str, Any]) -> LibCityCosineLRScheduler | None:
    if str(config["lr_scheduler"]) == "none":
        return None
    return LibCityCosineLRScheduler(
        optimizer,
        t_initial=int(config["epochs"]),
        lr_min=float(config["lr_min"]),
        warmup_t=int(config["lr_warmup_epochs"]),
        warmup_lr_init=float(config["lr_warmup_init"]),
    )


def autocast_context(device: torch.device, amp: str):
    if amp == "none" or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: batch[key].to(device, non_blocking=True) for key in BATCH_KEYS if key in batch}


def _day_type(model, batch):
    from MSTT.time_calendar import day_type_from_batch

    if str(getattr(model.config, "time_layout", "tod_dow")) == "tod_dow":
        return None
    value = day_type_from_batch(batch, model.config.input_window)
    if value is None:
        raise ReimplementationError(f"time_layout={model.config.time_layout} requires day_type on the batch")
    return value.to(batch["x"].device)


def predict(model: MSTT, batch: Mapping[str, torch.Tensor], *, amp: str, device: torch.device) -> torch.Tensor:
    """Normalized prediction shaped like ``batch['y']``: ``[B, 1, N, C_out]``."""
    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    with autocast_context(device, amp):
        output = model(batch["x"], tod, dow, observed_raw=batch.get("x_raw"), day_type=_day_type(model, batch),
                       fixed_route_ids=batch.get("fixed_route_ids"))
    return output.float().unsqueeze(1)


def predict_with_aux(model, batch, *, amp, device, weight_sink=None):
    """Projected and raw predictions with a step axis, matching ``batch['y']``."""
    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    with autocast_context(device, amp):
        outputs = model.forward_with_aux(
            batch["x"], tod, dow, observed_raw=batch.get("x_raw"), day_type=_day_type(model, batch),
            fixed_route_ids=batch.get("fixed_route_ids"),
            **({"weight_sink": weight_sink} if weight_sink is not None else {}),
        )
    reconstruction.mark_forward(device)
    return {key: value.float().unsqueeze(1) for key, value in outputs.items() if torch.is_tensor(value)}


def assert_conservation_checkpoint(payload, config, *, normalization_sha256=None):
    saved_mode = payload.get("conservation_mode", payload.get("config", {}).get("conservation_mode", "none"))
    mode = config.get("conservation_mode", "none")
    if saved_mode != mode:
        raise ReimplementationError(f"checkpoint conservation_mode={saved_mode} != requested {mode}")
    if mode != "none":
        saved = conservation_settings(payload.get("config", {}))
        if saved != conservation_settings(config):
            raise ReimplementationError("checkpoint conservation coefficients/MLP config differ; start an independent run")
        if normalization_sha256 is not None and payload.get("normalization_sha256") != normalization_sha256:
            raise ReimplementationError("checkpoint target scaler SHA256 differs from state_normalization.json")
    expected_version = config.get("physical_definition_version")
    saved_version = payload.get("physical_definition_version")
    if saved_version is None and isinstance(payload.get("config"), Mapping):
        saved_version = payload["config"].get("physical_definition_version")
    if expected_version and saved_version != expected_version:
        raise ReimplementationError(
            f"checkpoint physical_definition_version {saved_version!r} does not match data {expected_version!r}"
        )
    saved_value_mode = checkpoint_value_embedding_mode(payload)
    requested_value_mode = str(config.get("value_embedding_mode", "joint_linear"))
    if saved_value_mode != requested_value_mode:
        raise ReimplementationError(
            f"checkpoint value_embedding_mode={saved_value_mode} != requested {requested_value_mode}"
        )


def checkpoint_model_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Model identity stored on a checkpoint, with legacy fields filled in."""
    config = payload.get("config") if isinstance(payload.get("config"), Mapping) else None
    if not isinstance(config, Mapping):
        raise ReimplementationError(
            "checkpoint has no config to determine model identity; refusing to assume current defaults"
        )
    try:
        return model_config_from_saved(config)
    except ValueError as exc:
        raise ReimplementationError(str(exc)) from exc


def assert_statistics_checkpoint(payload: Mapping[str, Any], run: TaskRun) -> None:
    """Refuse a resume whose statistics file, manifest identity, or buffers changed."""
    requested = str(run.config.get("inflow_statistics_sha256") or "")
    saved_config = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    saved = str(payload.get("inflow_statistics_sha256") or saved_config.get("inflow_statistics_sha256") or "")
    enabled = bool(run.config.get("use_inflow_statistics_embedding", False))
    if saved != requested:
        raise ReimplementationError(
            f"checkpoint inflow_statistics_sha256={saved or '<empty>'} != requested {requested or '<empty>'}"
        )
    state = payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ReimplementationError("checkpoint has no model_state_dict")
    has_daily = "inflow_statistics.daily_stats" in state
    has_hourly = "inflow_statistics.hourly_stats" in state
    if enabled != (has_daily and has_hourly) or has_daily != has_hourly:
        raise ReimplementationError("checkpoint statistics buffers do not match the requested module")
    if not enabled:
        return
    expected_daily = torch.as_tensor(run.inflow_statistics["daily_normalized"], dtype=torch.float32)
    expected_hourly = torch.as_tensor(run.inflow_statistics["hourly_normalized"], dtype=torch.float32)
    saved_daily = state["inflow_statistics.daily_stats"].detach().cpu()
    saved_hourly = state["inflow_statistics.hourly_stats"].detach().cpu()
    if not torch.equal(saved_daily, expected_daily) or not torch.equal(saved_hourly, expected_hourly):
        raise ReimplementationError("checkpoint statistics buffers differ from the declared train-only file")


def assert_road_class_checkpoint(payload: Mapping[str, Any], run: TaskRun) -> None:
    """Refuse a resume whose class file or stored class ids changed."""
    _check_class_state(payload, run.config, run.road_class_ids)
    if run.config.get("road_class_ffn_fusion", "none") != "none":
        if payload.get("graph_sha256") != run.graph_info["graph_sha256"] or payload.get("penetration_rate") != run.rate:
            raise ReimplementationError("softmix graph or observation key mismatch")
        for key, scaler in (("target_mean", run.mean_y), ("target_std", run.std_y)):
            saved = payload["model_state_dict"]["projection." + key].cpu()
            if not torch.equal(saved, torch.as_tensor(scaler, dtype=torch.float32)):
                raise ReimplementationError(f"changed projection buffer {key}")


def _check_class_state(payload, config, ids):
    requested = str(config.get("road_class_sha256") or "")
    saved_config = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    saved = str(payload.get("road_class_sha256") or saved_config.get("road_class_sha256") or "")
    enabled = bool(config.get("road_class_routing_enabled", False))
    if config.get("road_class_ffn_fusion", "none") != "none":
        assert_model_checkpoint_matches(payload, model_config(config, task_spec("AllSpC2All")).to_dict())
        assert_conservation_checkpoint(payload, config, normalization_sha256=config["normalization_sha256"])
        if saved_config.get("loo_identity") != config.get("loo_identity"):
            raise ReimplementationError("checkpoint belongs to a different training role or parent")
        if config.get("loo_role"):
            from MSTT.loo_training import check_frozen
            check_frozen(config, payload["model_state_dict"])
        if saved_config.get("softmix_record_version", 1) != config.get("softmix_record_version", 1):
            raise ReimplementationError("softmix checkpoint recording version mismatch")
        for key in ("road_class_identity", "run_id", "dataset_id", "experiment_id", "schedule_sha256",
                    "calendar_sha256", "train_sampling_seed", "model_seed", "evaluation_sampling_seeds"):
            if saved_config.get(key) != config.get(key):
                raise ReimplementationError(f"softmix checkpoint mismatch in {key}")
        if payload.get("task") != "AllSpC2All" or not requested or not config.get("road_class_identity"):
            raise ReimplementationError("missing softmix class identity or wrong checkpoint task")
    if not enabled and not requested and not saved:
        return
    if saved != requested:
        raise ReimplementationError(
            f"checkpoint road_class_sha256={saved or '<empty>'} != requested {requested or '<empty>'}"
        )
    state = payload.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise ReimplementationError("checkpoint has no model_state_dict")
    class_keys = [key for key in state if str(key).endswith("class_ids")]
    if enabled and not class_keys:
        raise ReimplementationError("checkpoint is missing road-class index buffers")
    if not enabled and class_keys:
        raise ReimplementationError("checkpoint has road-class buffers while routing is off")
    if not enabled:
        return
    expected = torch.as_tensor(ids, dtype=torch.long)
    if config.get("road_class_ffn_fusion", "none") != "none":
        key = "blocks.0.ffn.class_ids"
        if class_keys != [key] or state[key].dtype != expected.dtype or state[key].shape != expected.shape:
            raise ReimplementationError("invalid softmix class buffer")
    for key in class_keys:
        saved_ids = state[key].detach().cpu().long().view(-1)
        if not torch.equal(saved_ids, expected):
            raise ReimplementationError(f"checkpoint {key} differs from the declared road class file")


def check_softmix_files(directory: Path, config: Mapping[str, Any], names) -> None:
    """Check stopped runs before resuming, installing captures, replaying or publishing."""
    from data_root import bind_runtime_config
    from MSTT.data.road_flow_classes import resolve_softmix_classes
    from MSTT.time_calendar import calendar_sha256

    current = bind_runtime_config(dict(config))
    for key in ("schedule_sha256", "normalization_sha256"):
        current.pop(key, None)
    cfg = configure_sampling(current, model_name="MSTT")
    validate_config(cfg)
    table = resolve_softmix_classes(cfg)
    cfg["calendar_sha256"] = calendar_sha256()
    saved = _read_json_object(directory / "resolved_config.json")
    if (saved.get("penetration") != "p5_p15" or saved.get("task") != "AllSpC2All"
            or saved.get("calendar_sha256") != cfg["calendar_sha256"]
            or not cfg.get("schedule_sha256") or not cfg.get("normalization_sha256")):
        raise ReimplementationError("wrong softmix task, calendar or missing data identity")
    assert_run_dir_matches(directory, cfg, task_spec("AllSpC2All"))
    for name in names:
        payload = load_checkpoint(directory / name, map_location="cpu")
        _check_class_state(payload, cfg, table["road_class_id"])
        if payload.get("penetration_rate") != saved["penetration"]:
            raise ReimplementationError(f"{name} observation key mismatch")
        if payload.get("graph_sha256") != _file_sha256(Path(cfg["graph_path"])):
            raise ReimplementationError(f"{name} graph mismatch")
        if name == "last_checkpoint.pt" and not all(payload.get(k) for k in (
            "history", "rng_state", "optimizer_state_dict", "scheduler_state_dict"
        )):
            raise ReimplementationError("incomplete softmix resume checkpoint")


def assert_model_checkpoint_matches(payload: Mapping[str, Any], requested_model_config: Mapping[str, Any]) -> None:
    """Reject a checkpoint whose built model differs, before any weight load."""
    stored = _effective_model_config(checkpoint_model_config(payload))
    requested = _effective_model_config(dict(requested_model_config))
    diff = {}
    for key in sorted(set(stored) | set(requested)):
        if key not in stored or key not in requested or not model_values_equal(stored.get(key), requested.get(key)):
            diff[key] = (stored.get(key, "<missing>"), requested.get(key, "<missing>"))
    if diff:
        detail = ", ".join(f"{key}: stored={pair[0]!r} requested={pair[1]!r}" for key, pair in diff.items())
        raise ReimplementationError(f"checkpoint model_config does not match the requested model ({detail})")


def checkpoint_value_embedding_mode(payload: Mapping[str, Any]) -> str:
    """Old checkpoints omit the field and used the joint linear value projection."""
    config = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    model = config.get("model_config") if isinstance(config.get("model_config"), Mapping) else {}
    if "value_embedding_mode" in model:
        return str(model["value_embedding_mode"])
    if "value_embedding_mode" in config:
        return str(config["value_embedding_mode"])
    return "joint_linear"


def _limited(loader, limit: int | None) -> Iterable:
    return loader if limit is None else itertools.islice(loader, int(limit))


def effective_train_batches(loader, limit: int | None) -> int:
    """Batches ``_limited`` will yield, including a short final batch as one step."""
    count = len(loader)
    if limit is None:
        return int(count)
    return max(0, min(int(count), int(limit)))


class TaskRun:
    """Everything one (task, rate, seed) run needs, built once."""

    def __init__(self, config: Mapping[str, Any], *, task: str, rate: str, output_root: Path, splits=SPLITS) -> None:
        from data_root import SAMPLING_SEEDS

        reconstruction.guard(config, test="test" in splits)
        from MSTT.afr_runtime import direct
        softmix = config.get("road_class_ffn_fusion", "none") != "none"
        if softmix and direct():
            raise ReimplementationError("road FFN fusion requires ordinary staging without MSTT_AFR_DIRECT")
        if softmix or direct() or config.get("result_write_mode") == "direct_final" or task == "AFRStack2I":
            from data_root import bind_runtime_config
            config = bind_runtime_config(dict(config))
        official_output = dict(config).get("official_output_root")
        config = configure_sampling(config, model_name="MSTT", allowed_train_sampling_seeds=SAMPLING_SEEDS)
        validate_config(config)
        validate_conservation_task(config, task_spec(task))
        validate_value_embedding_task(config, task_spec(task))
        from MSTT.config import validate_tsf_mode

        validate_tsf_mode(config, task_spec(task))
        self.config = dict(config)
        self.config["output_root"] = str(official_output) if official_output else Path(output_root).as_posix()
        self.config.pop("official_output_root", None)
        self.task = task_spec(task)
        self.rate = rate_tag(rate)
        self.seed = int(config["seed"])
        self.output_root = Path(output_root)
        self.run_dir = run_directory(self.output_root, self.rate, self.task.name, self.seed, self.config)
        self.n_his = int(config["input_window"])
        self.num_nodes = int(config["num_nodes"])
        self.data_root = Path(config["data_root"])
        self.device, self.device_info = resolve_device(str(config["device"]))
        if self.device.type == "cuda":
            if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
                self.device_info.update(physical_gpu_index=None, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = bool(config["allow_tf32"])
            torch.backends.cudnn.allow_tf32 = bool(config["allow_tf32"])
        self.package = validate_state_package(self.data_root, num_nodes=self.num_nodes, n_his=self.n_his)
        self.graph, self.graph_info = load_r_graph(
            Path(config["graph_path"]),
            r_nodes_path=Path(config["r_nodes"]),
            window_node_mapping=Path(self.package["node_mapping"]),
            expected_nodes=self.num_nodes,
            direction=str(config["spatial_direction"]),
        )
        self.mean_y, self.std_y = target_scaler(self.data_root, self.task)
        if self.task.name == "AFRStack2I":
            from MSTT.data.afr_stack import Package

            self.input_normalization = Package(self)
        else:
            self.input_normalization = load_input_normalization(
                self.config, task=self.task, data_root=self.data_root, rate=self.rate,
            )
        self.config["input_normalization_mode"] = self.input_normalization.mode
        self.config["input_normalization_sha256"] = self.input_normalization.parameter_sha256 or ""
        self.config["input_normalization"] = self.input_normalization.record()
        load_start = time.monotonic()
        self.datasets = self._open_splits(tuple(splits))
        self.capture_predictions = False
        self.capture_root = None
        self.loaders = {
            split: build_loader(
                dataset,
                batch_size=int(config["batch_size"] if split == "train" else config["eval_batch_size"]),
                shuffle=split == "train",
                seed=self.seed,
                num_workers=int(config["num_workers"]),
            )
            for split, dataset in self.datasets.items()
        }
        self.validation_cache = None
        self.routing_monitor = None
        if direct():
            from MSTT.afr_runtime import ValidationCache
            self.validation_cache = ValidationCache(self, config.get("validation_cache_gib") or 128,
                                                    time.monotonic() - load_start)
        self.criterion = RawScaleLoss(
            self.mean_y,
            self.std_y,
            kind=str(config["loss"]),
            huber_delta=float(config["huber_delta"]),
            channel_balance=str(config["channel_balance"]),
        ).to(self.device)
        self.inflow_statistics = None
        if bool(self.config.get("use_inflow_statistics_embedding", False)):
            from MSTT.data.inflow_statistics import load_statistics

            loaded = load_statistics(
                self.config["inflow_statistics_path"],
                expected_sha256=str(self.config.get("inflow_statistics_sha256") or ""),
            )
            if loaded["road_ids"] != [str(item) for item in self.graph_info["node_ids"]]:
                raise ReimplementationError("inflow statistics road order differs from this run's node mapping")
            self.inflow_statistics = loaded
            self.config["inflow_statistics_path"] = loaded["path"]
            self.config["inflow_statistics_sha256"] = loaded["sha256"]
        self.road_class_ids = None
        if bool(self.config.get("road_class_routing_enabled", False)):
            from MSTT.data.road_flow_classes import default_class_path, load_road_classes

            path = Path(str(self.config.get("road_class_path") or default_class_path()))
            if softmix:
                from MSTT.data.road_flow_classes import resolve_softmix_classes

                loaded_classes = resolve_softmix_classes(self.config)
                if self.package["days"]["train"] != self.config["road_class_identity"]["train_dates"]:
                    raise ReimplementationError("road classes and windows use different train dates")
            else:
                loaded_classes = load_road_classes(path, expected_sha256=str(self.config.get("road_class_sha256") or ""))
            if loaded_classes["road_ids"] != [str(item) for item in self.graph_info["node_ids"]]:
                raise ReimplementationError("road class order differs from this run's node mapping")
            self.road_class_ids = loaded_classes["road_class_id"]
            self.config["road_class_path"] = loaded_classes["path"]
            self.config["road_class_sha256"] = loaded_classes["sha256"]
        self.model_config = model_config(self.config, self.task)
        self.high_index = None
        if reconstruction.active(self.config):
            self.high_index = torch.tensor(self.config["reconstruction"]["indices"], device=self.device)
            self.config.update(checkpoint_selection="I_G", secondary_selection="J_G",
                               metric_scope=self.config["reconstruction"]["role"])
        elif self.config.get("high703"):
            self.config.update(checkpoint_selection="I_H", secondary_selection="J_H", metric_scope="high703")
            from MSTT.high703.training import supervision
            self.high_index = supervision(self)
        elif self.config.get("flow_specialist"):
            from MSTT.flow_specialists.training import supervision
            self.config.update(checkpoint_selection="I_G", secondary_selection="J_G",
                               metric_scope=self.config["flow_specialist"]["scope"])
            self.high_index = supervision(self)

    @property
    def channel_names(self) -> tuple[str, ...]:
        return self.task.output_channels

    def scaler_args(self) -> tuple[Any, Any]:
        if self.mean_y.size == 1:
            return float(self.mean_y[0]), float(self.std_y[0])
        return self.mean_y, self.std_y

    def _open_splits(self, splits: tuple[str, ...]):
        if self.config.get("flow_specialist") and "test" in splits:
            from MSTT.flow_specialists.protocol import test_guard
            test_guard(self.config)
        reconstruction.guard(self.config, test="test" in splits)
        if self.config.get("high703") and "test" in splits:
            from MSTT.high703.protocol import test_guard
            test_guard(self.config)
        if self.task.name == "AFRStack2I":
            from MSTT.data.afr_stack import Windows
            from MSTT.time_calendar import digest_of_labels

            datasets = {s: Windows(self.input_normalization, s) for s in splits}
            self.config.setdefault("day_type_sha256", {}).update({s: digest_of_labels(d) for s, d in datasets.items()})
            return datasets
        from MSTT.data.forecast import RECON_SOURCE, NextStepForecastDataset, build_reconstruction_cache, forecast_enabled

        if not forecast_enabled(self.config):
            datasets = open_task_datasets(
                self.data_root,
                self.rate,
                self.task,
                n_his=self.n_his,
                num_nodes=self.num_nodes,
                sample_counts=self.package["sample_counts"],
                splits=splits,
                expected_train_sampling_seed=int(self.config["train_sampling_seed"]),
                normalization=self.input_normalization,
                storage=str(self.config.get("window_storage") or "ram"),
            )
            for dataset in datasets.values():
                reconstruction.check_cache(dataset, self.config)
            if str(self.config.get("time_layout") or "tod_dow") != "tod_dow":
                from MSTT.time_calendar import attach, calendar_sha256, digest_of_labels

                datasets = {split: attach(dataset, split) for split, dataset in datasets.items()}
                from MSTT.afr_runtime import direct
                if direct() or self.config.get("functional_routing", "none") != "none":
                    from MSTT.functional_routing import attach_routes

                    for split, dataset in datasets.items():
                        attach_routes(dataset, self.graph_info["node_ids"], self.package["days"][split],
                                      self.config.get("functional_routing", "none") not in ("none", "shared152"))
                self.config["calendar_sha256"] = calendar_sha256()
                self.config["day_type_sha256"] = {split: digest_of_labels(dataset) for split, dataset in datasets.items()}
            return datasets
        if str(self.config.get("forecast_input_source")) == RECON_SOURCE and "train" in splits:
            cache_info = build_reconstruction_cache(self.config, self.device)
            self.config["reconstructor_checkpoint_sha256"] = cache_info["checkpoint_sha256"]
            self.config["reconstructor_parameter_sha256"] = cache_info["parameter_sha256"]
        datasets = {}
        for split in splits:
            datasets[split] = NextStepForecastDataset(
                self.data_root,
                self.rate,
                split,
                protocol=str(self.config["forecast_sample_protocol"]),
                source=str(self.config["forecast_input_source"]),
                num_nodes=self.num_nodes,
                dataset_id=str(self.config.get("dataset_id") or ""),
                reconstructor_run_id=str(self.config.get("reconstructor_run_id") or ""),
                checkpoint_sha256=str(self.config.get("reconstructor_checkpoint_sha256") or ""),
            )
        return datasets

    def build_model(self, *, s1_parent=False) -> MSTT:
        config = self.model_config
        if s1_parent:
            from dataclasses import replace
            from MSTT.model.road_independent import INDEPENDENT
            if self.config.get("loo_role") != "S2":
                raise ValueError("only S2 can initialize from S1")
            config = replace(config,road_class_ffn_fusion=INDEPENDENT)
        statistics = None
        if self.inflow_statistics is not None:
            statistics = {
                "daily_normalized": self.inflow_statistics["daily_normalized"],
                "hourly_normalized": self.inflow_statistics["hourly_normalized"],
            }
        model = MSTT(
            config,
            self.graph,
            target_mean=self.mean_y,
            target_std=self.std_y,
            inflow_statistics=statistics,
            road_class_ids=self.road_class_ids,
        ).to(self.device)
        if self.config.get("loo_role") and not s1_parent:
            from MSTT.loo_training import freeze
            freeze(model, self.config["loo_role"])
        return model

    def evaluate(self, model: MSTT, split: str, limit: int | None = None):
        reconstruction.guard(self.config, test=split == "test")
        if split == "test" and self.validation_cache:
            self.validation_cache.clear()
        if split not in self.loaders:
            from MSTT.data.forecast import RECON_SOURCE, ensure_test_cache, forecast_enabled

            if forecast_enabled(self.config) and split == "test" and str(self.config.get("forecast_input_source")) == RECON_SOURCE:
                ensure_test_cache(self.config, self.device)
            datasets = self._open_splits((split,))
            self.datasets[split] = datasets[split]
            self.loaders[split] = build_loader(datasets[split], batch_size=int(self.config["eval_batch_size"]),
                                               shuffle=False, seed=self.seed, num_workers=int(self.config["num_workers"]))
        def one(loader):
            reconstruction.check_cache(loader.dataset, self.config)
            metrics, packed = self._evaluate_single(model, split, loader, limit)
            packed["metrics"] = metrics
            return packed
        if self.input_normalization.mode == ZSCORE_MODE:
            packed = evaluate_sampling(self.loaders[split], one)
        else:
            packed = evaluate_sampling_normalized(self.loaders[split], one, self.input_normalization)
        metrics = packed["metrics"]
        metrics.update(sampling_history(packed["sampling_metrics"]) if split == "validation" else {})
        if (self.config.get("loo_role") or self.high_index is not None) and split == "validation":
            for seed, values in packed["sampling_metrics"]["per_seed"].items():
                for field in ("inflow_mae", "objective_loss", "objective_raw", "objective_final", "effective_count"):
                    metrics[f"validation_seed_{seed}_{field}"] = values[field]
        return metrics, packed

    def _evaluate_single(self, model, split, loader, limit):
        model.eval()
        amp = str(self.config["amp"])
        mean, std = self.scaler_args()
        diagnostics = {}
        if (self.config.get("loo_role") or self.config.get("chunked_eval")) and self.task.name in {"All2All", "AllSpC2All"}:
            from MSTT.utils.conservation_evaluation import stream_conservation_metrics

            capture = None
            seed_number = _sampling_seed(loader)
            role = str(getattr(self, "capture_role", "inflow"))
            checkpoint_sha = str(getattr(self, "capture_sha", ""))
            if self.capture_predictions:
                from MSTT.prediction_archive import capture_path

                root = Path(self.capture_root) if self.capture_root else Path(self.run_dir) / "_capture"
                capture = capture_path(root, role, checkpoint_sha or "unspecified", split, seed_number)
            route_counts = [0, 0]
            routes = []

            def deployed(batch):
                if not getattr(model, "routed", False):
                    if self.config.get("loo_role") in ("S2", "R"):
                        out = predict_with_aux(model, batch, amp=amp, device=self.device,
                                               weight_sink=lambda w: routes.append(w.cpu()))
                        if self.capture_predictions:
                            out["router_weights"] = routes[-1]
                        return out
                    return predict_with_aux(model, batch, amp=amp, device=self.device)
                from MSTT.functional_routing import dual

                pair = dual(model, batch)
                ones = int(pair.route.sum())
                route_counts[0] += pair.route.numel() - ones
                route_counts[1] += ones
                return {k: v.float().unsqueeze(1) for k, v in pair.selected().items()}

            metrics, packed = stream_conservation_metrics(
                _limited(loader, limit),
                deployed,
                criterion=self.criterion, device=self.device, config=self.config, capture_path=capture,
                road_index=self.high_index,
                loo_ffn=model.blocks[0].ffn if self.config.get("loo_role") else None,
            )
            if routes:
                from MSTT.loo_training import route_summary, ROUTE_COLUMNS
                for values in route_summary(torch.cat(routes).numpy(), model.blocks[0].ffn.class_ids.cpu().numpy()):
                    c, e = map(int, values[:2])
                    metrics.update({f"branch_C{c}_F{e}_{k}": float(v) for k,v in zip(ROUTE_COLUMNS[2:],values[2:])})
            if getattr(model, "routed", False):
                if sum(route_counts) != self.num_nodes * int(packed["sample_count"]):
                    raise ValueError("inference route denominator")
                metrics.update(route_0=route_counts[0], route_1=route_counts[1])
            if capture is not None:
                from MSTT.prediction_archive import write_identity

                identity = {
                    "run_id": str(self.config.get("run_id") or ""),
                    "checkpoint_sha256": checkpoint_sha,
                    "checkpoint_role": role,
                    "split": split,
                    "seed": int(seed_number),
                    "sample_count": int(packed["sample_count"]),
                }
                if self.config.get("loo_role"):
                    identity.update(loo_identity=self.config["loo_identity"], prediction=metrics["prediction"],
                                    sha256=_file_sha256(capture))
                write_identity(capture, identity)
                packed.update(identity)
            metrics["loss_name"] = self.criterion.describe()
            metrics["conservation_mode"] = self.config.get("conservation_mode", "none")
            metrics["split"] = split
            return metrics, packed
        if self.task.name in {"All2All", "AllSpC2All"}:
            def _predict(batch):
                return predict_with_aux(model, batch, amp=amp, device=self.device)

            packed, diagnostics = collect_conservation_predictions(
                _limited(loader, limit),
                _predict,
                criterion=self.criterion, device=self.device,
            )
        else:
            packed = collect_split_predictions(
                _limited(loader, limit),
                lambda batch: predict(model, batch, amp=amp, device=self.device),
                mean_y=mean, std_y=std, device=self.device,
            )
        metrics = raw_metrics(packed["pred_raw"], packed["y_raw"], self.channel_names, self.std_y)
        metrics.update(diagnostics)
        metrics["conservation_mode"] = self.config.get("conservation_mode", "none")
        with torch.no_grad():
            final = torch.from_numpy(packed["y_pred_normalized"]).to(self.device)
            target = torch.from_numpy(packed["y_raw"]).to(self.device)
            loss = self.criterion(final, target)
            if "raw_pred_normalized" in packed:
                raw = torch.from_numpy(packed["raw_pred_normalized"]).to(self.device)
            else:
                raw = final
            total, parts = conservation_objective(
                self.criterion, {"final_pred": final, "raw_pred": raw}, target, self.config,
            )
        # ``loss`` stays the final-prediction criterion. ``objective_loss`` is the
        # training objective, including a pre-projection term only when that mode uses one.
        supervised_key, raw_key = _objective_part_keys(self.criterion)
        metrics["loss"] = float(loss)
        metrics["loss_name"] = self.criterion.describe()
        metrics["objective_loss"] = float(total.detach())
        metrics["objective_final"] = float(parts[supervised_key].detach())
        metrics["objective_raw"] = float(parts[raw_key].detach()) if raw_key in parts else 0.0
        metrics["objective_raw_weight"] = (
            float(self.config.get("projection_raw_loss_weight", 0.5))
            if self.config.get("conservation_mode", "none") == "projected"
            else 0.0
        )
        metrics["sample_count"] = int(packed["pred_raw"].shape[0])
        metrics["split"] = split
        if self.task.name == "AFRStack2I" and self.capture_predictions:
            from MSTT.data.afr_stack import capture

            packed = capture(self, loader, split, packed)
        return metrics, packed

    def selection_value(self, metrics: Mapping[str, Any]) -> float:
        """Checkpoint rule: smallest validation inflow MAE.

        Inputs that contain the four states and predict inflow, including
        ``all_sp_c``, use that rule when the training objective is ``mae_raw``
        or ``mse_raw``. After the five-seed aggregation this is the mean of
        the five inflow MAEs. ``metrics["loss"]`` is the criterion on the
        projected prediction and is not this value. Speed and snapshot count
        are not selection targets.
        """
        if self.config.get("loo_role") == "S1":
            return float(metrics["candidate_inflow_mae"])
        if selects_inflow_mae(self.task) and "inflow_mae" in metrics:
            return float(metrics["inflow_mae"])
        return float(metrics["mae"])


def _rng_state(loader) -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": loader.generator.get_state() if loader.generator is not None else None,
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Mapping[str, Any], loader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("loader") is not None and loader.generator is not None:
        loader.generator.set_state(state["loader"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def gradient_report(model: torch.nn.Module) -> dict[str, Any]:
    missing, nonfinite, zero = [], [], []
    for name, param in model.named_parameters():
        if param.grad is None:
            missing.append(name)
        elif not torch.isfinite(param.grad).all():
            nonfinite.append(name)
        elif float(param.grad.abs().max()) == 0.0:
            zero.append(name)
    return {"missing": missing, "nonfinite": nonfinite, "all_zero": zero}


def _scaler_found_inf(grad_scaler: torch.amp.GradScaler, optimizer: torch.optim.Optimizer) -> bool:
    if not grad_scaler.is_enabled():
        return False
    state = grad_scaler._per_optimizer_states.get(id(optimizer)) or {}
    found = state.get("found_inf_per_device") or {}
    return any(bool(tensor.item()) for tensor in found.values() if tensor is not None)


def validation_seed_report(packed: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-seed inflow MAE and window count from one evaluation payload."""
    report = packed.get("sampling_metrics") if isinstance(packed, Mapping) else None
    per_seed = report.get("per_seed") if isinstance(report, Mapping) else None
    extracted: dict[str, dict[str, Any]] = {}
    if not isinstance(per_seed, Mapping):
        return extracted
    for seed, metrics in per_seed.items():
        if not isinstance(metrics, Mapping):
            continue
        inflow = metrics.get("inflow_mae")
        count = metrics.get("sample_count")
        extracted[str(seed)] = {
            "inflow_mae": None if inflow is None else float(inflow),
            "sample_count": None if count is None else int(count),
        }
    return extracted


def commit_epoch_checkpoints(
    run_dir: Path,
    payload: Mapping[str, Any],
    *,
    improved: bool = False,
    inflow_payload: Mapping[str, Any] | None = None,
    loss_payload: Mapping[str, Any] | None = None,
) -> None:
    """Persist last only after this epoch's monitor rows exist, then install refreshed winners.

    ``improved`` remains the legacy inflow flag. A winner is staged first and replaces the
    published file only after ``last_checkpoint.pt`` is on disk.
    """
    run_dir = Path(run_dir)
    if improved and inflow_payload is None:
        inflow_payload = payload
    staged: list[tuple[Path, Mapping[str, Any]]] = []
    if inflow_payload is not None:
        staged.append((run_dir / PENDING_INFLOW_FILE, inflow_payload))
    if loss_payload is not None:
        staged.append((run_dir / PENDING_LOSS_FILE, loss_payload))
    from MSTT import afr_runtime
    save = afr_runtime.checkpoint if afr_runtime.direct() else save_checkpoint
    for path, body in staged:
        save(path, body)
    if payload.get("task") == "AFRStack2I" and "stack_training" in payload:
        # Bind the exact files before the last commit, including a pending epoch-99 winner.
        payload = dict(payload, stack_winners={
            "inflow": _file_sha256(run_dir / (PENDING_INFLOW_FILE if inflow_payload else BEST_BY_INFLOW_FILE)),
            "by_loss": _file_sha256(run_dir / (PENDING_LOSS_FILE if loss_payload else BEST_BY_LOSS_FILE)),
        })
    save(run_dir / "last_checkpoint.pt", payload)
    if reconstruction.active(payload["config"]):
        from MSTT.reconstruction.checkpoints import mark_committed
        mark_committed(run_dir, payload)
    if inflow_payload is not None:
        os.replace(run_dir / PENDING_INFLOW_FILE, run_dir / BEST_BY_INFLOW_FILE)
    if loss_payload is not None:
        os.replace(run_dir / PENDING_LOSS_FILE, run_dir / BEST_BY_LOSS_FILE)


def _recover_pending(run_dir: Path, pending_name: str, installed_name: str, epoch_field: str) -> str | None:
    pending = run_dir / pending_name
    if not pending.is_file():
        return None
    last_path = run_dir / "last_checkpoint.pt"
    if not last_path.is_file():
        pending.unlink()
        return f"removed staged {pending_name} because no committed last checkpoint exists"
    last = load_checkpoint(last_path, map_location="cpu")
    staged = load_checkpoint(pending, map_location="cpu")
    if int(staged.get("epoch", -1)) > int(last.get("epoch", -1)):
        pending.unlink()
        return f"removed staged {pending_name} from an uncommitted epoch"
    if int(staged.get("epoch", -1)) == int(last.get(epoch_field, -2)):
        os.replace(pending, run_dir / installed_name)
        return f"installed staged {installed_name} matching the committed epoch"
    pending.unlink()
    return f"removed staged {pending_name} that does not match the committed selection"


def recover_uncommitted_best(run_dir: Path) -> str | None:
    """Drop or install staged winners according to the committed last checkpoint."""
    run_dir = Path(run_dir)
    notes = [
        _recover_pending(run_dir, PENDING_INFLOW_FILE, BEST_BY_INFLOW_FILE, "best_epoch"),
        _recover_pending(run_dir, PENDING_LOSS_FILE, BEST_BY_LOSS_FILE, "best_by_loss_epoch"),
    ]
    kept = [note for note in notes if note]
    return "; ".join(kept) if kept else None


def earliest_minimum(rows: list[Mapping[str, Any]], key: str) -> Mapping[str, Any]:
    """Smallest finite value, then the earliest epoch."""
    finite = [row for row in rows if row.get(key) is not None and math.isfinite(float(row[key]))]
    if not finite:
        raise ReimplementationError(f"history has no finite {key}")
    return min(finite, key=lambda row: (float(row[key]), int(row["epoch"])))


def _check_reloaded_metric(name: str, observed: float, expected: float) -> None:
    tolerance = 1e-4 * max(1.0, abs(float(expected)))
    if abs(float(observed) - float(expected)) > tolerance:
        raise ReimplementationError(f"reloaded checkpoint {name} {observed} != history {expected}")


def release_resume_files(run_dir: Path) -> None:
    """A finished format-2 directory keeps the two winners and drops the resume file."""
    saved = _read_json_object(run_dir / "resolved_config.json")
    if reconstruction.active(saved) or saved.get("high703") or saved.get("flow_specialist"):
        return
    for name in ("last_checkpoint.pt", PENDING_INFLOW_FILE, PENDING_LOSS_FILE):
        path = Path(run_dir) / name
        if path.is_file():
            path.unlink()


_COMPARISON_FIELDS = (
    "inflow_mae", "mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae",
    "objective_loss", "rmse", "wape", "sample_count",
)


def _comparison_numbers(metrics: Mapping[str, Any], packed: Mapping[str, Any]) -> dict[str, Any]:
    report = packed.get("sampling_metrics") if isinstance(packed, Mapping) else None
    mean = report.get("mean") if isinstance(report, Mapping) else {}
    std = report.get("std") if isinstance(report, Mapping) else {}
    per_seed = report.get("per_seed") if isinstance(report, Mapping) else {}
    fields = [key for key in _COMPARISON_FIELDS if key in metrics or (isinstance(mean, Mapping) and key in mean)]
    return {
        "mean": {key: float(metrics.get(key, mean.get(key))) for key in fields},
        "std": {key: None if not isinstance(std, Mapping) or std.get(key) is None else float(std[key]) for key in fields},
        "per_seed": {
            str(seed): {key: float(row[key]) for key in fields if isinstance(row, Mapping) and key in row}
            for seed, row in (per_seed or {}).items()
        },
        "sample_count": None if metrics.get("sample_count") is None else float(metrics["sample_count"]),
    }


def write_checkpoint_comparison(
    run_dir: Path,
    *,
    history: list[Mapping[str, Any]],
    inflow_applicable: bool,
    inflow_validation: Mapping[str, Any],
    loss_validation: Mapping[str, Any],
    inflow_test: Mapping[str, Any],
    loss_test: Mapping[str, Any],
    inflow_test_packed: Mapping[str, Any],
    loss_test_packed: Mapping[str, Any],
    same_epoch: bool,
) -> None:
    """Test comparison after both winners are known. Deltas are loss minus inflow."""
    inflow_row = earliest_minimum(list(history), "selection_value")
    loss_row = earliest_minimum(list(history), "val_objective_loss")
    inflow_numbers = _comparison_numbers(inflow_test, inflow_test_packed)
    loss_numbers = _comparison_numbers(loss_test, loss_test_packed)
    if set(inflow_numbers["per_seed"]) != set(loss_numbers["per_seed"]):
        raise ReimplementationError("loss and inflow test seeds differ")
    for seed in inflow_numbers["per_seed"]:
        left = inflow_numbers["per_seed"][seed].get("sample_count")
        right = loss_numbers["per_seed"][seed].get("sample_count")
        if left != right:
            raise ReimplementationError(f"test sample count differs for seed {seed}: {left} vs {right}")
    shared = [key for key in inflow_numbers["mean"] if key in loss_numbers["mean"]]
    delta = {key: loss_numbers["mean"][key] - inflow_numbers["mean"][key] for key in shared}
    per_seed_delta = {
        seed: {
            key: loss_numbers["per_seed"][seed][key] - inflow_numbers["per_seed"][seed][key]
            for key in shared
            if key in loss_numbers["per_seed"][seed] and key in inflow_numbers["per_seed"][seed]
        }
        for seed in inflow_numbers["per_seed"]
    }
    payload = {
        "status": "complete",
        "same_epoch": bool(same_epoch),
        "inflow_rule": "applicable" if inflow_applicable else "not_applicable",
        "best_by_inflow": {
            "epoch_index": None if not inflow_applicable else int(inflow_row["epoch"]),
            "epoch_no": None if not inflow_applicable else int(inflow_row["epoch"]) + 1,
            "validation_inflow_mae": None if not inflow_applicable else float(inflow_row["selection_value"]),
            "validation_objective_loss": None if not inflow_applicable else float(inflow_row["val_objective_loss"]),
            "reloaded_validation_inflow_mae": None if not inflow_applicable else float(inflow_validation["inflow_mae"]),
            "test": None if not inflow_applicable else inflow_numbers,
        },
        "best_by_loss": {
            "epoch_index": int(loss_row["epoch"]),
            "epoch_no": int(loss_row["epoch"]) + 1,
            "validation_inflow_mae": None if "val_inflow_mae" not in loss_row else float(loss_row["val_inflow_mae"]),
            "validation_objective_loss": float(loss_row["val_objective_loss"]),
            "reloaded_validation_objective_loss": float(loss_validation["objective_loss"]),
            "test": loss_numbers,
        },
        "delta_loss_minus_inflow": delta,
        "per_seed_delta_loss_minus_inflow": per_seed_delta,
    }
    if "prediction" in inflow_validation:
        payload.update(prediction=inflow_validation["prediction"], selection=inflow_validation["selection"])
    atomic_write_json(Path(run_dir) / "checkpoint_comparison.json", payload)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([
        "rule", "epoch_index", "validation_objective_loss", "validation_inflow_mae",
        "test_inflow_mae", "test_mae", "test_objective_loss",
    ])
    def cell(block, key):
        if not block or not block.get("test"):
            return ""
        value = block["test"]["mean"].get(key)
        return "" if value is None else value
    for rule, block in (("best_by_inflow", payload["best_by_inflow"]), ("best_by_loss", payload["best_by_loss"])):
        writer.writerow([
            rule, block["epoch_index"], block["validation_objective_loss"], block["validation_inflow_mae"],
            cell(block, "inflow_mae"), cell(block, "mae"), cell(block, "objective_loss"),
        ])
    writer.writerow([
        "loss_minus_inflow", "", "", "",
        delta.get("inflow_mae", ""), delta.get("mae", ""), delta.get("objective_loss", ""),
    ])
    atomic_write_text(Path(run_dir) / "checkpoint_comparison.csv", buffer.getvalue())


def stamp_checkpoint(payload: Mapping[str, Any], rule: str, value: float | None) -> dict[str, Any]:
    stamped = dict(payload)
    epoch = int(payload["epoch"])
    stamped["selection_rule"] = rule
    stamped["selection_metric_value"] = None if value is None else float(value)
    stamped["epoch_index"] = epoch
    stamped["epoch_no"] = epoch + 1
    return stamped


def slot_table_monitor(model):
    """The monitor module of a slot-indexed Adaptive table (``road_dow_tod`` or ``road_tod``), else None."""
    from MSTT import road_dow_tod, road_tod

    if road_tod.active(model):
        return road_tod
    if road_dow_tod.active(model):
        return road_dow_tod
    return None


def global_grad_l2(parameters) -> float:
    """Read the global L2 gradient norm without changing any gradient."""
    squares = []
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        values = gradient.detach()
        if not torch.isfinite(values).all():
            return float("nan")
        squares.append(torch.sum(values.float() * values.float()))
    if not squares:
        return 0.0
    return float(torch.sqrt(torch.stack(squares).sum()).item())


def train_step(
    run: TaskRun,
    model: MSTT,
    batch: Mapping[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    grad_scaler: torch.amp.GradScaler,
    *,
    amp: str,
    clip: float,
    epoch: int,
    monitor: Any | None = None,
    step_index: int = 0,
) -> tuple[float, float]:
    """One optimizer step; returns (loss, pre-clip grad norm or 0.0 without clipping)."""
    batch = move_batch(batch, run.device)
    if int(epoch) == 0 and int(step_index) == 0 and hasattr(model, "_nzt"):
        model._nzt["armed"] = True
    mode = run.config.get("conservation_mode", "none")
    routing = getattr(run, "routing_monitor", None)
    evidence = getattr(run, "softmix_evidence", None)
    high = getattr(run, "high_evidence", None)
    if getattr(model, "routed", False):
        from MSTT.functional_routing import train_candidates
        loss, parts, outputs = train_candidates(run, model, batch, epoch)
    elif mode == "none":
        prediction = predict(model, batch, amp=amp, device=run.device)
        loss = run.criterion(prediction, batch["y_raw"])
        supervised_name = "supervised_mae" if run.criterion.describe() == "mae_raw" else "supervised_loss"
        parts = {supervised_name: loss, "total_loss": loss}
    else:
        outputs = predict_with_aux(model, batch, amp=amp, device=run.device,
                                   weight_sink=evidence.weights if evidence else None)
        if run.config.get("loo_role"):
            loss, parts = evidence.objective(outputs, batch, epoch, step_index)
        elif high is not None:
            loss, parts = high.objective(model, outputs, batch, epoch, step_index)
        elif reconstruction.active(run.config):
            subset, truth = reconstruction.supervised(outputs, batch["y_raw"], run.config)
            loss, parts = conservation_objective(run.criterion, subset, truth, run.config)
            if epoch == step_index == 0:
                from MSTT.reconstruction.roles import check_first_batch
                check_first_batch(run, model, batch, outputs, parts, loss)
        else:
            loss, parts = conservation_objective(run.criterion, outputs, batch["y_raw"], run.config)
    if not torch.isfinite(loss):
        raise ReimplementationError(f"non-finite training loss at epoch {epoch}: {float(loss)}")
    run.last_online_inflow_abs = None
    run.last_online_inflow_count = 0
    if monitor is not None and monitor.active() and "inflow" in tuple(run.channel_names):
        final = outputs["final_pred"] if mode != "none" else prediction
        inflow_index = tuple(run.channel_names).index("inflow")
        physical = run.criterion.denormalize(final.detach())
        observed = batch["y_raw"][..., inflow_index].detach().float()
        if run.config.get("loo_role") == "S1":
            physical = run.criterion.denormalize(outputs["candidate_final"].detach())
            observed = observed.unsqueeze(-1)
        error = (physical[..., inflow_index] - observed).abs()
        if high is not None or reconstruction.active(run.config):
            error = error.index_select(-1, run.high_index)
        run.last_online_inflow_abs = float(error.sum())
        run.last_online_inflow_count = int(error.numel())
    optimizer.zero_grad(set_to_none=True)
    grad_scaler.scale(loss).backward()
    if high is not None:
        high.before_clip(model)
    if routing:
        routing.before(model)
    observe = monitor is not None and monitor.begin_update_step(epoch, step_index)
    capture = monitor is not None and monitor.wants_capture(epoch, step_index)
    need_norm = clip > 0.0 or (monitor is not None and monitor.active())
    norm = 0.0
    skipped = False
    scale = 1.0
    from MSTT.identity_runtime import identity_active, joint_active

    identity_snap = None
    joint_tracking = joint_active(model)
    from MSTT import nid_zero_tail

    slot_monitor = slot_table_monitor(model)
    rdt_on = slot_monitor is not None
    rdt_snap = None
    nzt_on = nid_zero_tail.active(model)
    if need_norm or capture or observe or evidence:
        if grad_scaler.is_enabled():
            grad_scaler.unscale_(optimizer)
        if evidence:
            evidence.before(model, observe)
        if capture and monitor is not None:
            monitor.begin_capture(model)
        raw_grads = monitor.hold_preclip_grads(model) if observe else None
        if observe and hasattr(monitor, "hold_road_expert_preclip"):
            monitor.hold_road_expert_preclip(model)
        if nzt_on and int(epoch) == 0 and int(step_index) == 0:
            nid_zero_tail.assert_first_batch(run, model, optimizer, float(loss.detach()))
        if rdt_on:
            if int(epoch) == 0 and int(step_index) == 0:
                slot_monitor.assert_first_batch(run, model, batch, optimizer, float(loss.detach()))
            if observe or (int(epoch) == 0 and int(step_index) == 0):
                rdt_snap = slot_monitor.capture_preclip(model)
        if identity_active(model):
            from MSTT.identity_runtime import assert_first_identity_batch, capture_identity_preclip

            if int(epoch) == 0 and int(step_index) == 0:
                assert_first_identity_batch(run, model, batch, optimizer, float(loss.detach()))
            if joint_tracking:
                from MSTT import joint_identity

                joint_identity.track_preclip(model)
            if observe:
                identity_snap = capture_identity_preclip(model, optimizer)
        if clip > 0.0:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if reconstruction.active(run.config) and not math.isfinite(norm):
                raise ReimplementationError("nonfinite prior gradient")
            if math.isfinite(norm) and norm > 0.0:
                scale = min(1.0, float(clip) / (norm + 1e-6))
        else:
            norm = global_grad_l2(model.parameters())
            scale = 1.0
        if (getattr(model, "softmix", False) or high is not None) and not math.isfinite(norm):
            raise ReimplementationError(f"nonfinite gradient norm at epoch {epoch}, step {step_index}")
        if grad_scaler.is_enabled():
            skipped = _scaler_found_inf(grad_scaler, optimizer)
        if joint_tracking:
            joint_identity.track_postclip(model, scale, norm)
        if nzt_on and int(epoch) == 0 and int(step_index) == 0:
            nid_zero_tail.note_postclip(model)
        if rdt_snap is not None:
            slot_monitor.note_postclip(rdt_snap, model)
        if identity_snap is not None:
            from MSTT.identity_runtime import note_identity_postclip

            note_identity_postclip(identity_snap, model)
        if observe:
            monitor.observe_updates_before_step(
                model, optimizer, raw_grads,
                skipped=skipped, epoch=epoch, step_index=step_index,
                batch_size=int(batch["y_raw"].shape[0]),
                learning_rate=float(optimizer.param_groups[0]["lr"]),
            )
            if hasattr(monitor, "observe_road_expert_grads"):
                monitor.observe_road_expert_grads(
                    model, optimizer, epoch=epoch, step_index=step_index,
                    batch_size=int(batch["y_raw"].shape[0]), clip_scale=scale,
                    preclip_norm=norm, skipped=skipped,
                )
    try:
        if run.config.get("loo_role"):
            evidence.postclip()
        grad_scaler.step(optimizer)
        if high is not None:
            high.after_step(model, norm, scale)
        if routing:
            routing.after(model)
        if joint_tracking:
            from MSTT import joint_identity

            joint_identity.track_after_step(model)
        if nzt_on and int(epoch) == 0 and int(step_index) == 0:
            nid_zero_tail.record_first_update(run, model, skipped=skipped)
        if rdt_snap is not None:
            slot_monitor.record_update(
                run, model, optimizer, rdt_snap, epoch=epoch, step_index=step_index, skipped=skipped,
            )
            rdt_snap = None
        if capture and monitor is not None:
            monitor.finish_capture(model, skipped=skipped)
        if observe:
            monitor.observe_updates_after_step(model, skipped=skipped)
            if hasattr(monitor, "observe_road_expert_updates"):
                monitor.observe_road_expert_updates(model, optimizer, skipped=skipped)
            if identity_snap is not None:
                from MSTT.identity_runtime import record_identity_update

                record_identity_update(
                    run, model, identity_snap, epoch=epoch, step_index=step_index, skipped=skipped,
                )
    finally:
        if observe:
            monitor.release_update_scratch()
    grad_scaler.update()
    if evidence:
        evidence.after(model, batch, epoch, step_index, skipped, norm, scale, optimizer.param_groups[0]["lr"])
    if monitor is not None and monitor.active():
        sample_count = int(batch["y_raw"].shape[0])
        learning_rate = float(optimizer.param_groups[0]["lr"])
        monitor.note_train_step(
            norm,
            clip,
            skipped,
            scale=scale,
            sample_count=sample_count,
            loss=float(loss.detach()),
            parts={key: float(value.detach()) for key, value in parts.items()},
            learning_rate=learning_rate,
            epoch=epoch,
            step_index=step_index,
        )
    run.last_train_components = {key: float(value.detach()) for key, value in parts.items()}
    return float((parts["task_loss"] if routing and model.routed else loss).detach()), norm


def _write_time_first_step(run: TaskRun, model: MSTT, run_dir: Path, data_sha: str) -> None:
    """Physical card, table geometry, and proof the time rows moved on step 0."""
    tables = model.embedding.time_tables
    init_path = run_dir / "time_tables_init.npz"
    init = np.load(init_path) if init_path.is_file() else None
    rows = {}
    for name, parameter in tables.named_parameters():
        weight = parameter.detach().float().cpu().numpy()
        moved = None if init is None or name not in init else float(np.max(np.abs(weight - init[name])))
        rows[name] = {
            "shape": list(weight.shape),
            "parameters": int(weight.size),
            "requires_grad": bool(parameter.requires_grad),
            "max_abs_update": moved,
        }
    summary = model.embedding_summary()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuid = visible if visible.startswith("GPU-") else ""
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        )
        wanted = visible.split(",")[0].strip()
        for line in listed.stdout.splitlines():
            index, card = [part.strip() for part in line.split(",", 1)]
            if index == wanted:
                uuid = card
    except (OSError, subprocess.CalledProcessError, ValueError):
        uuid = ""
    train = run.datasets.get("train")
    example = {}
    if train is not None and len(train):
        starts = np.asarray(train.window_start_slot)
        kinds = np.asarray(getattr(train, "day_type", np.zeros(len(train), dtype=np.int64)))
        crossing = np.nonzero((starts % 12) == 11)[0]
        picked = int(crossing[0]) if crossing.size else 0
        slot = int(starts[picked])
        example = {
            "sample_index": picked,
            "window_start_slot": slot,
            "next_slot": slot + 1,
            "hour": slot // 12,
            "next_hour": (slot + 1) // 12,
            "day_type": int(kinds[picked]),
        }
    atomic_write_json(run_dir / "time_first_step.json", {
        "run_id": str(run.config.get("run_id") or ""),
        "gpu_uuid": uuid,
        "cuda_visible_devices": visible,
        "time_layout": str(run.config.get("time_layout") or ""),
        "tables": rows,
        "concat_widths": summary.get("concat_widths"),
        "time_slice": [48, 64],
        "slot_index_max": 287,
        "day_type_index_max": 1,
        "data_file_sha256": data_sha,
        "calendar_sha256": str(run.config.get("calendar_sha256") or ""),
        "day_type_sha256": run.config.get("day_type_sha256"),
        "mapping_example": example,
        "optimizer_step_completed": True,
    })


def _read_json_object(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return body if isinstance(body, dict) else {}


def _write_history(run_dir: Path, history: list[dict[str, Any]]) -> None:
    atomic_write_json(run_dir / "training_history.json", history)
    if not history:
        return
    fields = list(history[0].keys())
    for row in history[1:]:
        fields.extend(key for key in row if key not in fields)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(history)
    atomic_write_text(run_dir / "training_history.csv", buffer.getvalue())


_STAGE_INFLOW_KEYS = ("stage1_last_inflow_mae", "raw_inflow_mae", "inflow_mae")


def _branch_metric_keys(metrics: Mapping[str, Any]) -> list[str]:
    return [
        key for key in metrics
        if key.startswith(("branch_", "gate_")) or key in {"inflow_mae", "raw_inflow_mae", "stage1_last_inflow_mae"}
    ]


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sampling_seed(loader) -> int:
    root = getattr(getattr(loader, "dataset", None), "data_root", None)
    if root is not None:
        for part in Path(str(root)).parts:
            if part.startswith("seed_") and part[5:].isdigit():
                return int(part[5:])
    return 42


def _install_captured_predictions(root: Path, split: str, packed: Mapping[str, Any], *, checkpoint_sha: str) -> bool:
    """Install real captures under an explicit seed. A path with no arrays is not an archive."""
    from MSTT.prediction_archive import ArchiveError, install_capture

    report = packed.get("sampling_predictions") if isinstance(packed, Mapping) else None
    if not isinstance(report, Mapping) or not report:
        raise ArchiveError(f"{split} evaluation has no per-seed captures")
    for seed, body in report.items():
        if not isinstance(body, Mapping) or not body.get("prediction_file"):
            raise ArchiveError(f"{split} seed {seed} has no capture file")
        install_capture(
            Path(str(body["prediction_file"])),
            Path(root) / "predictions" / f"seed_{int(seed)}" / f"{split}.npz",
            seed=int(seed), checkpoint_sha=checkpoint_sha, split=split,
        )
    return True


def _save_split(
    run: TaskRun,
    split: str,
    metrics: dict[str, Any],
    packed: Mapping[str, np.ndarray],
    save_predictions: bool,
    *,
    output_dir: Path | None = None,
    seed_archives: bool = True,
) -> None:
    from MSTT.prediction_archive import has_memory_arrays

    root = Path(output_dir) if output_dir is not None else run.run_dir
    report = packed.get("sampling_metrics") if isinstance(packed, Mapping) else None
    monitor_required = bool(run.config.get("monitor_enabled")) and bool(run.config.get("chunked_eval"))
    need_archives = bool(seed_archives) and (bool(save_predictions) or monitor_required)
    captured = False
    if need_archives and not has_memory_arrays(packed):
        captured = _install_captured_predictions(
            root, split, packed, checkpoint_sha=str(getattr(run, "capture_sha", "")),
        )
    if seed_archives and has_memory_arrays(packed):
        save_sampling_outputs(root, split, packed)
    elif isinstance(report, Mapping):
        atomic_write_json(root / f"{split}_sampling_metrics.json", report)
    atomic_write_json(root / f"{split}_metrics.json", metrics)
    report = packed.get("sampling_metrics") if isinstance(packed, Mapping) else None
    if isinstance(report, Mapping) and isinstance(report.get("mean"), Mapping):
        keys = [key for key in _branch_metric_keys(report["mean"]) if key.startswith(("branch_", "gate_", "raw_"))]
        keys.extend(key for key in ("inflow_mae",) if key in report["mean"] and key not in keys)
        if any(key.startswith("branch_") for key in keys):
            atomic_write_json(
                root / f"{split}_branch_metrics.json",
                {
                    "mean": {key: report["mean"][key] for key in keys},
                    "std": {key: report["std"][key] for key in keys},
                    "per_seed": {
                        str(seed): {key: row[key] for key in keys if key in row}
                        for seed, row in report["per_seed"].items()
                    },
                },
            )
        stage_keys = [key for key in _STAGE_INFLOW_KEYS if key in report["mean"]]
        if "stage1_last_inflow_mae" in stage_keys:
            atomic_write_json(
                root / f"{split}_stage_inflow.json",
                {
                    "mean": {key: report["mean"][key] for key in stage_keys},
                    "std": {key: report["std"][key] for key in stage_keys},
                    "per_seed": {
                        str(seed): {key: row[key] for key in stage_keys if key in row}
                        for seed, row in report["per_seed"].items()
                    },
                },
            )
    if save_predictions and has_memory_arrays(packed):
        save_mstt_predictions(root / f"{split}_predictions.npz", packed)


def _saved_role(directory: Path) -> tuple[dict, dict, dict] | None:
    """Validation metrics, test metrics, and the test sampling report rebuilt from the files _save_split wrote."""
    validation = _read_json_object(Path(directory) / "validation_metrics.json")
    test = _read_json_object(Path(directory) / "test_metrics.json")
    report = _read_json_object(Path(directory) / "test_sampling_metrics.json")
    if not validation or not test or not report:
        return None
    return validation, test, {"sampling_metrics": report}


def _install_role_captures(run_dir: Path, *, role: str, sha: str, seeds: list[int], counts, destination: Path) -> None:
    from MSTT.prediction_archive import install_capture
    from MSTT.run_contract import installable_captures

    found, detail = installable_captures(run_dir, role=role, checkpoint_sha=sha, seeds=seeds, counts=counts)
    if not found:
        raise ReimplementationError(f"{role} captures cannot be installed: {detail}")
    for (split, seed), source in sorted(found.items()):
        install_capture(
            source, Path(destination) / "predictions" / f"seed_{seed}" / f"{split}.npz",
            seed=seed, checkpoint_sha=sha, split=split,
        )


def finalize_run(run_dir: Path, *, device: str | None = None, stack_run=None) -> dict[str, Any]:
    """Complete missing final artifacts after the training contract permits repair.

    The order follows the formal end of ``train_task``: archives for the inflow winner, the by_loss
    evaluation, ``checkpoint_comparison.json``, monitoring, then acceptance. Only missing pieces are
    produced. Pieces that already pass are read, never recomputed, and a second call is a no-op.
    """
    from MSTT import run_contract as contract

    run_dir = Path(run_dir)
    config = contract.read_object(run_dir / "resolved_config.json")
    reconstruction.check_native_result(run_dir, config)
    if reconstruction.active(config):
        from data_root import bind_runtime_config, parse_canonical_run
        config = bind_runtime_config(config)
        config["output_root"] = parse_canonical_run(run_dir)["results_root"]
    from MSTT.flow_specialists.protocol import reserved
    if reserved(config):
        raise ReimplementationError("specialist final evaluation requires the batch opening receipt and controller")
    if config.get("high703"):
        raise ReimplementationError("High703 final evaluation requires the batch opening receipt and controller")
    if config.get("road_class_ffn_fusion", "none") != "none":
        from data_root import parse_canonical_run

        identity = parse_canonical_run(run_dir)
        if any(identity[k] != config[k] for k in ("run_id", "dataset_id", "experiment_id", "physical_definition_version")):
            raise ReimplementationError("softmix finish directory disagrees with saved identity")
        check_softmix_files(run_dir, config, (contract.BEST, contract.LOSS))
        config["output_root"] = identity["results_root"]
    stack = config.get("task") == "AFRStack2I"
    if stack or stack_run is not None:
        from MSTT.data.afr_stack import FINISH_FIELDS, check, check_archives, check_resume, check_winner, initialization
        from MSTT.afr_runtime import flush as flush_stack
        started = time.perf_counter()
        check(stack and stack_run is not None and stack_run.run_dir == run_dir
              and stack_run.task.name == config["task"] and stack_run.input_normalization.test is not None
              and all(config[k] == stack_run.config[k] for k in (*FINISH_FIELDS, "run_id", "stack_sha256")),
              "use stage2 finish with authenticated receipts")
        seal = run_dir / "training_seal.json"
        check(_file_sha256(seal) == config["stack_selection"]["seal"], seal)
        training = contract.read_object(seal)["training"]
        check_archives(run_dir, config, complete=False)
    if config.get("result_write_mode") == "direct_final":
        from MSTT.afr_runtime import check_mount, direct, flush
        if not direct():
            raise RuntimeError("finish AFR through the batch scheduler")
        check_mount(run_dir)
        from data_root import bind_runtime_config
        config = bind_runtime_config(config)
    verdict = contract.assess_run(run_dir)
    if verdict["phase"] == "complete":
        return {"run_dir": run_dir.as_posix(), "status": "already_complete", "checkpoint_sha256": verdict.get("checkpoint_sha")}
    if verdict["phase"] != "finish" and not (
        stack and verdict["phase"] == "resume" and verdict["last_epoch"] == 99
    ):
        raise ReimplementationError(f"{run_dir.name}: cannot finish from phase {verdict['phase']}: {verdict.get('reason')}")
    rows = contract.history_rows(run_dir)
    meta = contract.read_object(run_dir / "run_metadata.json")
    epochs = int(config["epochs"])
    run_id = str(config.get("run_id") or "")

    def status_now(include_acceptance: bool = True, loo_run=None) -> dict[str, Any]:
        return contract.final_status(
            run_dir, config=config, meta=contract.read_object(run_dir / "run_metadata.json"), rows=rows,
            epochs=epochs, run_id=run_id, include_acceptance=include_acceptance, loo_run=loo_run,
        )

    status = status_now()
    seeds, counts = list(status["seeds"]), status["counts"]
    sha, loss_sha, same_epoch = str(status["checkpoint_sha"]), str(status["loss_sha"]), bool(status["same_epoch"])
    steps = contract.plan_steps(run_dir, status)
    loss_dir = run_dir / "by_loss"
    if stack:
        model = stack_run.build_model()
        optimizer = build_optimizer(model, config)
        initialization(run_dir, model, optimizer, verify_only=True)
        check(model.parameter_count() == meta["parameter_count"] == training["metadata"]["parameter_count"]
              and all(meta[k] == config[k] for k in FINISH_FIELDS), "sealed metadata")
        if (run_dir / contract.LAST).exists():
            last = load_checkpoint(run_dir / contract.LAST, map_location="cpu")
            check_resume(stack_run, last, optimizer, build_scheduler(optimizer, config))
            check(last["epoch"] == 99 and last["history"] == rows, "final committed epoch")
            model.load_state_dict(last["model_state_dict"], strict=True)
            del last
        del optimizer
        for role, name, identity in (("by_loss", contract.LOSS, loss_sha), ("inflow", contract.BEST, sha)):
            winner = load_checkpoint(run_dir / name, map_location="cpu")
            check_winner(stack_run, winner, role, identity)
            model.load_state_dict(winner["model_state_dict"], strict=True)
        del winner
    if steps["install_root"]:
        _install_role_captures(run_dir, role="inflow", sha=sha, seeds=seeds, counts=counts, destination=run_dir)
    if steps["install_loss"]:
        _install_role_captures(run_dir, role="by_loss", sha=loss_sha, seeds=seeds, counts=counts, destination=loss_dir)

    inflow_numbers = loss_numbers = None
    run = None
    device_name = str(device or config.get("device") or "cuda:0")
    if stack:
        run = stack_run
        cfg = run.config
    elif steps["eval_inflow"] or steps["eval_loss"]:
        cfg = dict(config)
        cfg.update({"chunked_eval": True, "monitor_enabled": bool(contract.monitor_enabled(config))})
        cfg.setdefault("window_storage", "mapped")
        cfg["device"] = device_name
        run = TaskRun(
            cfg, task=str(cfg["task"]), rate=str(cfg["penetration"]),
            output_root=Path(str(cfg["output_root"])), splits=("validation",),
        )
        if run.run_dir.resolve() != run_dir.resolve():
            raise ReimplementationError(f"finish resolved {run.run_dir} != {run_dir}")
        counts = {split: int(run.package["sample_counts"][split]) for split in ("validation", "test")}
        status["counts"] = counts
    if run is not None:
        applicable = str(rows[0].get("inflow_rule") or "applicable") == "applicable"
        expected_inflow = earliest_minimum(rows, "selection_value") if applicable else earliest_minimum(rows, "val_objective_loss")
        expected_loss = earliest_minimum(rows, "val_objective_loss")
        if not stack:
            model = run.build_model()
        run.capture_predictions = True
        limit = cfg.get("max_eval_batches")

        def evaluate_role(role: str, path: Path, role_sha: str, output_dir: Path | None, archives: bool, save_flags):
            checkpoint = load_checkpoint(path, map_location=run.device)
            if stack:
                check_winner(run, checkpoint, role, role_sha)
            if model.softmix:
                assert_road_class_checkpoint(checkpoint, run)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if reconstruction.active(cfg):
                assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
                model.eval().requires_grad_(False)
            run.capture_role, run.capture_sha = role, role_sha
            validation_metrics, validation_packed = run.evaluate(model, "validation", limit)
            if reconstruction.active(cfg):
                expected = expected_inflow if role == "inflow" else expected_loss
                for seed, values in validation_packed["sampling_metrics"]["per_seed"].items():
                    for field in ("inflow_mae", "objective_loss"):
                        gap = abs(values[field] - expected[f"validation_seed_{seed}_{field}"])
                        if not math.isfinite(gap) or gap > 2e-5:
                            raise ReimplementationError(f"{role} {seed} {field} gap {gap}")
            if role == "inflow" and applicable:
                _check_reloaded_metric("inflow_mae", float(validation_metrics["inflow_mae"]), float(expected_inflow["selection_value"]))
            if role == "by_loss" or (stack and same_epoch):
                _check_reloaded_metric("objective_loss", float(validation_metrics["objective_loss"]), float(expected_loss["val_objective_loss"]))
            if validation_metrics["sample_count"] != counts["validation"]:
                raise ReimplementationError(f"{role} validation evaluated {validation_metrics['sample_count']} != {counts['validation']}")
            _save_split(run, "validation", validation_metrics, validation_packed, save_flags[0], output_dir=output_dir, seed_archives=archives)
            test_metrics, test_packed = run.evaluate(model, "test", limit)
            _save_split(run, "test", test_metrics, test_packed, save_flags[1], output_dir=output_dir, seed_archives=archives)
            return validation_metrics, test_metrics, test_packed

        flags = (bool(cfg["save_validation_predictions"]), bool(cfg["save_test_predictions"]))
        if steps["eval_inflow"]:
            inflow_validation, inflow_test, inflow_packed = evaluate_role(
                "inflow", run_dir / BEST_BY_INFLOW_FILE, sha, None, True, flags,
            )
            inflow_numbers = (inflow_validation, inflow_test, inflow_packed)
            if same_epoch:
                loss_numbers = inflow_numbers
        if steps["eval_loss"]:
            loss_numbers = evaluate_role(
                "by_loss", run_dir / BEST_BY_LOSS_FILE, loss_sha, loss_dir, True, flags,
            )
    if same_epoch and ("loss_metrics" in status["missing"]):
        for name in contract.METRIC_FILES:
            atomic_write_json(loss_dir / name, contract.read_object(run_dir / name))
    if "comparison" in status["missing"]:
        inflow_numbers = inflow_numbers or _saved_role(run_dir)
        loss_numbers = loss_numbers or (_saved_role(run_dir) if same_epoch else _saved_role(loss_dir))
        if inflow_numbers is None or loss_numbers is None:
            raise ReimplementationError("checkpoint comparison needs both roles' saved test metrics")
        write_checkpoint_comparison(
            run_dir, history=rows,
            inflow_applicable=str(rows[0].get("inflow_rule") or "applicable") == "applicable",
            inflow_validation=inflow_numbers[0], loss_validation=loss_numbers[0],
            inflow_test=inflow_numbers[1], loss_test=loss_numbers[1],
            inflow_test_packed=inflow_numbers[2], loss_test_packed=loss_numbers[2],
            same_epoch=same_epoch,
        )
    if stack:
        check_archives(run_dir, config, complete=True)
        for root, metric, role in ((run_dir, "inflow_mae", "inflow"), (loss_dir, "objective_loss", "by_loss")):
            value = contract.read_object(root / "validation_metrics.json")[metric]
            check(math.isfinite(value), metric)
            _check_reloaded_metric(metric, value, config["stack_selection"][role]["value"])
    if stack and steps["monitoring"]:
        from MSTT.monitoring import RunMonitor

        winner = load_checkpoint(run_dir / contract.BEST, map_location="cpu")
        check_winner(run, winner, "inflow", _file_sha256(run_dir / contract.BEST))
        model.load_state_dict(winner["model_state_dict"], strict=True)
        monitor = RunMonitor(run, model, train_data_sha256=config["stack_sha256"])
        try:
            monitor.finish_stack(model, training["monitor"])
        finally:
            flush_stack()
            monitor.close()
    elif steps["monitoring"]:
        from MSTT.monitoring import replay_level4

        summary = replay_level4(run_dir, device=device_name)
        if config.get("result_write_mode") == "direct_final":
            flush()
        if summary.get("status") != "completed" or summary.get("associations_written") is not True:
            raise ReimplementationError(f"monitoring replay ended {summary.get('status')!r}, associations_written={summary.get('associations_written')}")
    after = status_now(include_acceptance=False, loo_run=run if config.get("loo_role") else None)
    if after["missing"]:
        raise ReimplementationError(
            f"{run_dir.name} is still incomplete: " + "; ".join(f"{key}: {value}" for key, value in sorted(after["missing"].items()))
        )
    if stack:
        from reimplementation.common.experiment_protocol import gpu_runtime_info

        flush_stack()
        after["counts"] = training["metadata"]["sample_counts"]
        # A crash between recording measurements and acceptance needs only acceptance.
        if steps["needs_model"] or "scoring_process_seconds" not in meta:
            seconds = time.perf_counter() - started
            meta.update(scoring_process_seconds=seconds,
                        scoring_resources={**gpu_runtime_info(run.device), **peak_memory_mb(run.device)},
                        total_experiment_wall_time_sec=training["metadata"]["total_experiment_wall_time_sec"] + seconds)
            atomic_write_json(run_dir / "run_metadata.json", meta)
    elif counts is not None and not config.get("loo_role"):
        after["counts"] = counts
    contract.accept_run(run_dir, config=config, rows=rows, status=after)
    return {"run_dir": run_dir.as_posix(), "status": "completed", "checkpoint_sha256": sha}


def _write_reference_config_diff(run_dir: Path, saved: Mapping[str, Any]) -> None:
    """Record how the resolved run differs from the named baseline config."""
    import hashlib

    raw_path = str(saved.get("reference_config_path") or "")
    if not raw_path:
        return
    path = Path(raw_path)
    if not path.is_file():
        path = Path(__file__).resolve().parents[1] / raw_path
    if not path.is_file():
        raise ReimplementationError(f"reference config {raw_path} does not exist")
    reference = json.loads(path.read_text(encoding="utf-8"))
    skip = {"model_config", "architecture", "embedding", "spatial", "smoke"}
    changes = []
    for key in sorted(set(reference) | set(k for k in saved if k not in skip)):
        if key in skip:
            continue
        if key not in reference:
            changes.append({"key": key, "reference": None, "actual": saved.get(key), "status": "added"})
        elif key not in saved:
            changes.append({"key": key, "reference": reference.get(key), "actual": None, "status": "removed"})
        elif reference.get(key) != saved.get(key):
            changes.append({"key": key, "reference": reference.get(key), "actual": saved.get(key), "status": "changed"})
    atomic_write_json(
        run_dir / "config_diff_vs_reference.json",
        {
            "reference_config_path": path.as_posix(),
            "reference_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "changes": changes,
        },
    )


def _stack_training_record(run, model, monitor, history, clock, previous_wall_seconds):
    """Commit fit measurements with epoch 99, before either process can disappear."""
    training = monitor.seal_stack_training()
    clock.mark_train_end()
    clock.mark_experiment_end()
    cfg = run.config
    best = earliest_minimum(history, "selection_value")
    meta = build_run_metadata(
        model=MODEL_NAME, penetration=run.rate, seed=run.seed, device=run.device,
        parameter_count=model.parameter_count(), training_loss=objective_description(run.criterion, cfg),
        optimizer="AdamW", initial_lr=cfg["learning_rate"], scheduler="libcity_cosine_warmup",
        max_epochs=cfg["epochs"], epochs_executed=len(history), best_epoch=best["epoch"],
        best_metric=best["selection_value"], early_stopping=False, early_stopping_patience=None,
        selection_metric=cfg["selection_metric"], clock=clock,
    )
    duration = sum(row["epoch_total_seconds"] for row in history)
    meta.update(
        status="weights_ready", archive_protocol="chunked_monitor_v1", checkpoint_format=CHECKPOINT_FORMAT,
        task=run.task.name, input_type=run.task.input_type, target_type=run.task.target_type,
        smoke=False, early_stopped=False, epochs_in_history=len(history), total_epochs_executed=len(history),
        train_wall_time_sec=duration, average_epoch_time_sec=duration / len(history),
        train_wall_scope="sum of recorded epoch durations including validation",
        total_experiment_wall_time_sec=previous_wall_seconds + meta["total_experiment_wall_time_sec"],
        code_version=CODE_VERSION, graph={k: v for k, v in run.graph_info.items() if k != "node_ids"},
        data_file_sha256=cfg["stack_sha256"], device_info=run.device_info,
        selection_prediction="final", effective_selection_metric="val_inflow_mae",
        **{k: cfg[k] for k in ("run_id", "dataset_id", "experiment_id", "physical_definition_version",
                              "input_normalization_sha256", "stack_manifest", "stack_sha256", "amp", "batch_size")},
        **{k: run.package[k] for k in ("sample_counts", "state_normalization_sha256", "split_manifest_sha256")},
        **conservation_settings(cfg), **model_reports(model),
    )
    for key in ("peak_gpu_memory_allocated_mb", "peak_gpu_memory_reserved_mb"):
        meta[key] = max([meta[key]] + [row[key] for row in history])
    return dict(monitor=training, metadata=meta, history_sha256=_file_sha256(run.run_dir / "training_history.json"))


def train_task(
    config: Mapping[str, Any],
    *,
    task: str,
    rate: str,
    output_root: Path,
    overwrite: bool = False,
    resume: Path | None = None,
    stack_resident=None,
) -> dict[str, Any]:
    reconstruction.guard(config, train=True)
    formal = reconstruction.active(config)
    if formal and (overwrite or resume is not None or stack_resident is not None):
        raise ReimplementationError("formal priors resume only their own committed last checkpoint")
    if not formal and config.get("observation_mode") == "prior":
        raise ReimplementationError("history prior requires MSTT.split_prior")
    config = canonical_normalization_config(dict(config))
    validate_config(config)
    validate_conservation_task(config, task_spec(task))
    validate_value_embedding_task(config, task_spec(task))
    from MSTT.config import validate_tsf_mode

    validate_tsf_mode(config, task_spec(task))
    output_root = conservation_output_root(config, output_root)
    planned_dir = run_directory(output_root, rate, task_spec(task).name, int(config["seed"]), config)
    from MSTT.flow_specialists.protocol import reserved
    if reserved(config):
        from MSTT.flow_specialists.training import guard_fit
        guard_fit(config, planned_dir, overwrite, resume)
    if config.get("experiment_id") == "timee_high703_full_v1" and not config.get("high703"):
        raise ReimplementationError("missing High703 supervision identity")
    if config.get("high703"):
        from MSTT.high703.training import guard_fit
        guard_fit(config, planned_dir, overwrite, resume)
    if task == "AFRStack2I" and ("stack_selection" in config or (planned_dir / "training_seal.json").exists()):
        raise ReimplementationError("sealed AFRStack2I training must use stage2 finish")
    from reimplementation.common.data.sampling_seeds import protect_historical_results
    protect_historical_results(planned_dir)
    stored_config = planned_dir / "resolved_config.json"
    if stored_config.is_file():
        stored = json.loads(stored_config.read_text(encoding="utf-8"))
        reconstruction.guard(stored, train=True)
        if stored.get("reconstruction") != config.get("reconstruction"):
            raise ReimplementationError("changed reconstruction identity")
        if stored.get("conservation_mode", "none") != config.get("conservation_mode", "none"):
            raise ReimplementationError("cannot overwrite a different conservation mode; use an independent output root")
    if not overwrite:
        assert_run_dir_matches(planned_dir, config, task_spec(task))
    if formal:
        from MSTT.reconstruction.checkpoints import resume_checkpoint, mark_committed
        committed = resume_checkpoint(planned_dir, config)
    if not formal and run_is_complete(planned_dir) and not overwrite and resume is None:
        if config.get("loo_role"):
            from MSTT.run_contract import assess_run
            verdict = assess_run(planned_dir, run_id=config["run_id"], epochs=config["epochs"])
            if verdict["phase"] != "complete":
                raise ReimplementationError(f"{planned_dir}: {verdict}")
        release_resume_files(planned_dir)
        print(f"[MSTT] skip completed {planned_dir}", flush=True)
        return summary_from_disk(planned_dir)
    clock = ExperimentClock()
    clock.mark_experiment_start()
    process_start = time.perf_counter()
    previous_wall_seconds = 0.0
    seed_everything(int(config["seed"]))
    run = TaskRun(config, task=task, rate=rate, output_root=output_root, splits=("train", "validation"))
    run_dir = run.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = run.config
    normalization_record = run.input_normalization.record()
    if run.input_normalization.mode != ZSCORE_MODE:
        normalization_record["model_input_distribution"] = {
            "source": f"dataset.x after {run.input_normalization.mode}; the training loader yields this tensor",
            "split": "train",
            "sampling_seed": int(cfg["train_sampling_seed"]),
            "parameter_fit_seed": None if run.input_normalization.mode == "fixed_divisor" else 42,
            "channels": summarize_model_input(run.datasets["train"].x),
        }
    atomic_write_json(run_dir / "input_normalization.json", normalization_record)
    smoke = is_smoke(cfg)
    stack = run.task.name == "AFRStack2I"
    data_sha = cfg["stack_sha256"] if stack else train_data_sha256(
        run.data_root, run.rate, run.task, run.package["days"]["train"])
    run.data_file_sha256 = data_sha
    from MSTT.identity_runtime import identity_active, joint_active, save_identity_initialization, staged_active

    resume_path = resume
    if formal:
        if run_dir != planned_dir:
            raise ReimplementationError("prior training location changed")
        resume_path = run_dir / "last_checkpoint.pt" if committed is not None else None
    elif resume_path is None and not overwrite and (run_dir / "last_checkpoint.pt").is_file():
        resume_path = run_dir / "last_checkpoint.pt"
    model = run.build_model(s1_parent=cfg.get("loo_role")=="S2" and resume_path is None)
    if formal:
        from MSTT.reconstruction.data import digest
        tag = cfg["reconstruction"]
        reconstruction.check_fields(tag, dict(data=data_sha, graph=run.graph_info["graph_sha256"],
                                     calendar=cfg["calendar_sha256"]), "native inputs")
        reconstruction.immutable(run_dir/"initialization.json", dict(
            identity=tag, supervised=tag["indices"], from_scratch=True, model_seed=run.seed,
            parameters={k: digest(t.detach().cpu().numpy()) for k, t in model.named_parameters()}))
    if cfg.get("flow_specialist"):
        from MSTT.flow_specialists.training import initialize
        initialize(run, model, resume_path)
    if cfg.get("loo_role"):
        from MSTT.loo_training import initialize
        initialize(run, model, resume_path)
    if staged_active(model):
        from MSTT import staged_identity

        # Stage B: validate the selected stage-A checkpoint, load it strictly, apply the freeze, and compare
        # both models on a real validation batch. All of this happens before the optimizer exists.
        staged_identity.prepare_child(run, model, cfg, run_dir, resuming=resume_path is not None)
        staged_identity.describe_structure(model, run_dir)
    if joint_active(model):
        from MSTT import joint_identity

        # Free joint NID + TOW run: widths, parameter groups, and table storage are checked on the built model.
        joint_identity.describe_structure(model, run_dir)
    if identity_active(model):
        save_identity_initialization(model, run_dir)
    from MSTT import nid_zero_tail

    slot_monitor = slot_table_monitor(model)
    if slot_monitor is not None:
        slot_monitor.describe_structure(model, run_dir)
        slot_monitor.save_initialization(model, run_dir)
    if nid_zero_tail.active(model):
        nid_zero_tail.describe_structure(model, run_dir)
    print(
        f"[MSTT] identity layout experiment={cfg.get('experiment_id')} monitor_enabled={bool(cfg.get('monitor_enabled', False))} "
        f"d_model={model.config.d_model} concat={json.dumps(model.embedding_summary()['concat_widths'])} "
        f"time_layout={getattr(model.config, 'time_layout', 'tod_dow')} "
        f"parameters={int(sum(item.numel() for item in model.parameters()))}",
        flush=True,
    )
    tables = getattr(model.embedding, "time_tables", None)
    if tables is not None and resume_path is None:
        payload = {name: parameter.detach().float().cpu().numpy() for name, parameter in tables.named_parameters()}
        np.savez(run_dir / "time_tables_init.npz", **payload)
        print(
            "[MSTT] time tables " + " ".join(f"{name}={tuple(value.shape)}" for name, value in payload.items())
            + f" calendar={cfg.get('calendar_sha256', '')[:12]}",
            flush=True,
        )
    if resume_path is None and not (run_dir / "adaptive_initial_spectrum.json").is_file():
        _write_adaptive_initial_spectrum(model, run_dir / "adaptive_initial_spectrum.json")
    if getattr(model, "road_expert_init", {}).get("enabled") and not (run_dir / "expert_initialization.json").is_file():
        atomic_write_json(run_dir / "expert_initialization.json", model.road_expert_init)
    saved_config = {
        **cfg,
        "task": run.task.name,
        "penetration": run.rate,
        "input_type": run.task.input_type,
        "target_type": run.task.target_type,
        "input_channels": run.task.in_channels,
        "output_channels": run.task.out_channels,
        "n_his": run.n_his,
        "output_steps": 1,
        "model_config": run.model_config.to_dict(),
        **model_reports(model),
        "smoke": smoke,
    }
    optimizer = build_optimizer(model, cfg)
    if formal:
        named = dict(model.named_parameters())
        fitted = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if (model.parameter_count() != 699464 or not all(p.requires_grad for p in named.values())
                or len(fitted) != len(set(fitted)) or set(fitted) != {id(p) for p in named.values()}):
            raise ReimplementationError("incomplete role optimizer")
        reconstruction.immutable(run_dir/"optimizer.json",dict(
            optimizer=type(optimizer).__name__,total=model.parameter_count(),
            shapes={k:list(p.shape) for k,p in named.items()},
            groups=[dict(decay=g["weight_decay"],names=[k for k,p in named.items()
                    if id(p) in {id(t) for t in g["params"]}]) for g in optimizer.param_groups]))
        from MSTT.reconstruction.roles import training_reference
        prior_reference = training_reference(run)
    scheduler = build_scheduler(optimizer, cfg)
    if cfg.get("high703") or cfg.get("flow_specialist"):
        if cfg.get("flow_specialist"):
            from MSTT.flow_specialists.training import Evidence
        else:
            from MSTT.high703.training import Evidence
        run.high_evidence = Evidence(run, model, optimizer)
    if stack:
        from MSTT.data.afr_stack import check_resume, check_winner, initialization
        from MSTT.model.functional_routing import digest as state_digest
        initialization(run_dir, model, optimizer)
        init_sha = _file_sha256(run_dir / "initialization.json")
    amp = str(cfg["amp"])
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16" and run.device.type == "cuda")
    train_loader = run.loaders["train"]
    history: list[dict[str, Any]] = []
    start_epoch, best_value, best_epoch, wait = 0, float("inf"), -1, 0
    best_loss_value, best_loss_epoch = float("inf"), -1
    inflow_applicable = selects_inflow_mae(run.task)
    if resume_path is not None:
        payload = committed if formal else load_checkpoint(Path(resume_path), map_location="cpu")
        reconstruction.guard(payload["config"], train=True)
        if cfg.get("high703") or cfg.get("flow_specialist"):
            run.high_evidence.resume(payload)
        if stack:
            check_resume(run, payload, optimizer, scheduler)
            if payload["epoch"] >= 99 or payload["stack_initialization_sha256"] != init_sha:
                raise ReimplementationError("AFRStack2I fit requires an unfinished checkpoint and matching initialization")
            progress = payload["stack_progress"]
        assert_conservation_checkpoint(payload, cfg, normalization_sha256=run.package["state_normalization_sha256"])
        assert_checkpoint_compatible(
            payload,
            penetration_rate=run.rate,
            graph_sha256=run.graph_info["graph_sha256"],
            data_file_sha256=data_sha,
            num_nodes=run.num_nodes,
            n_his=run.n_his,
            output_steps=1,
            input_channels=run.task.in_channels,
            output_channels=run.task.out_channels,
        )
        if payload.get("task") != run.task.name:
            raise ReimplementationError(f"checkpoint task {payload.get('task')} != {run.task.name}")
        assert_model_checkpoint_matches(payload, run.model_config.to_dict())
        checkpoint_train_seed = recorded_train_sampling_seed(payload)
        if checkpoint_train_seed != int(cfg["train_sampling_seed"]):
            raise ReimplementationError(
                f"checkpoint train_sampling_seed={checkpoint_train_seed} != requested "
                f"{int(cfg['train_sampling_seed'])}; refusing to continue a different training sample"
            )
        assert_statistics_checkpoint(payload, run)
        assert_road_class_checkpoint(payload, run)
        if str(payload.get("staged_parent_sha256") or "") != str(cfg.get("staged_parent_sha256") or ""):
            raise ReimplementationError(
                f"checkpoint staged_parent_sha256={payload.get('staged_parent_sha256')!r} != requested "
                f"{cfg.get('staged_parent_sha256')!r}; a staged run only resumes from its own parent"
            )
        if cfg.get("result_write_mode") == "direct_final":
            if (payload["config"].get("run_id") != cfg["run_id"]
                    or payload["config"].get("dataset_id") != cfg["dataset_id"]
                    or payload.get("scheduler_state_dict") is None or not payload.get("rng_state")
                    or payload.get("routing_phase") != payload["history"][-1]["phase"]):
                raise ReimplementationError("incomplete or mismatched AFR resume checkpoint")
        if model.softmix and not cfg.get("loo_role"):
            from MSTT.monitor_road_experts import _flat_expert

            run.softmix_initial = _flat_expert(model, "ffn", 0)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict"):
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("grad_scaler_state_dict"):
            grad_scaler.load_state_dict(payload["grad_scaler_state_dict"])
        start_epoch = int(payload["epoch"]) + 1
        best_value = float(payload["best_metric"])
        best_epoch = int(payload.get("best_epoch", -1))
        wait = int(payload.get("wait", 0))
        if "best_by_loss_epoch" in payload:
            best_loss_epoch = int(payload.get("best_by_loss_epoch", -1))
            best_loss_value = float(payload.get("best_by_loss_metric", float("inf")))
        saved_input = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
        saved_input_mode = str(saved_input.get("input_normalization_mode") or ZSCORE_MODE)
        requested_input_mode = str(cfg.get("input_normalization_mode") or ZSCORE_MODE)
        if saved_input_mode != requested_input_mode:
            raise ReimplementationError(
                f"checkpoint input_normalization_mode={saved_input_mode} != requested {requested_input_mode}"
            )
        saved_divisors = [float(item) for item in (saved_input.get("input_scale_divisors") or [])]
        requested_divisors = [float(item) for item in (cfg.get("input_scale_divisors") or [])]
        if saved_divisors != requested_divisors or str(saved_input.get("input_normalization_sha256") or "") != str(cfg.get("input_normalization_sha256") or ""):
            raise ReimplementationError("checkpoint input normalization divisors or identity differ from this run")
        history = list(payload.get("history", []))
        previous_wall_seconds = float(payload.get("cumulative_wall_seconds", sum(row["epoch_total_seconds"] for row in history)))
        _restore_rng(payload["rng_state"], train_loader)
        if formal:
            mark_committed(run_dir, payload)
        print(f"[MSTT] resume {resume_path} at epoch {start_epoch}", flush=True)
        _write_history(run_dir, history)
    recovery_note = recover_uncommitted_best(run_dir)
    if recovery_note:
        print(f"[MSTT] {recovery_note}", flush=True)
    from data_root import relativize_config_paths

    saved_config = relativize_config_paths(saved_config)
    atomic_write_json(run_dir / "resolved_config.json", saved_config)
    _write_reference_config_diff(run_dir, saved_config)
    param_count = model.parameter_count()
    epochs = int(cfg["epochs"])
    patience = cfg.get("early_stop_patience")
    clip = float(cfg["clip_grad_norm"])
    log_path = run_dir / "training_log.jsonl"
    if formal:
        rewrite_jsonl(log_path, [dict(stage="epoch", task=run.task.name, rate=run.rate, **row)
                                 for row in history])
    logger = JsonlLogger(log_path)
    # Training-end evidence belongs to the committed last epoch. A resumed run that still has epochs to
    # run drops any earlier "finished" record, and a stale weights_ready status stops describing it.
    committed_epoch = start_epoch - 1
    training_done = False
    if start_epoch < epochs:
        (run_dir / "training_finished.json").unlink(missing_ok=True)
        previous_meta = _read_json_object(run_dir / "run_metadata.json")
        if previous_meta.get("status") in {"weights_ready", "failed"}:
            previous_meta.update({"status": "resumed", "resumed_from_epoch": int(start_epoch)})
            previous_meta.pop("reason", None)
            atomic_write_json(run_dir / "run_metadata.json", previous_meta)

    def checkpoint_payload(epoch: int) -> dict[str, Any]:
        return {
            "model_state_dict": model.state_dict(),
            **(dict(stack_state_sha256=state_digest(model.state_dict().items()),
                    stack_initialization_sha256=init_sha, stack_progress=monitor.stack_progress()) if stack else {}),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
            "grad_scaler_state_dict": grad_scaler.state_dict() if grad_scaler.is_enabled() else None,
            "epoch": epoch,
            "best_metric": best_value,
            "best_epoch": best_epoch,
            "best_by_loss_metric": best_loss_value,
            "best_by_loss_epoch": best_loss_epoch,
            "inflow_rule": "applicable" if inflow_applicable else "not_applicable",
            "wait": wait,
            "history": history,
            **({"routing_phase": history[-1]["phase"]} if run.routing_monitor else {}),
            "cumulative_wall_seconds": previous_wall_seconds + time.perf_counter() - process_start,
            "rng_state": _rng_state(train_loader),
            "config": saved_config,
            "task": run.task.name,
            "conservation_mode": cfg.get("conservation_mode", "none"),
            "penetration_rate": run.rate,
            "seed": run.seed,
            "model_parameter_count": param_count,
            "graph_sha256": run.graph_info["graph_sha256"],
            "data_file_sha256": data_sha,
            "normalization_sha256": run.package["state_normalization_sha256"],
            "physical_definition_version": cfg.get("physical_definition_version"),
            "code_version": CODE_VERSION,
            "train_sampling_seed": int(cfg["train_sampling_seed"]),
            "model_seed": int(cfg["model_seed"]),
            "evaluation_sampling_seeds": [int(item) for item in cfg["evaluation_sampling_seeds"]],
            "inflow_statistics_sha256": str(cfg.get("inflow_statistics_sha256") or ""),
            "inflow_statistics_path": str(cfg.get("inflow_statistics_path") or ""),
            "road_class_sha256": str(cfg.get("road_class_sha256") or ""),
            "road_class_path": str(cfg.get("road_class_path") or ""),
            "staged_id_stage": str(cfg.get("staged_id_stage") or "none"),
            "staged_parent_sha256": str(cfg.get("staged_parent_sha256") or ""),
        }

    from MSTT.monitoring import RunMonitor
    from MSTT.identity_runtime import prepare_identity_support

    if identity_active(model):
        prepare_identity_support(run, model)
    if slot_monitor is not None:
        slot_monitor.prepare_support(run, model)
    from MSTT.model.road_experts import assert_expert_training_ready

    if cfg.get("loo_role"):
        from MSTT.loo_training import check_optimizer
        check_optimizer(model, optimizer, cfg)
    else:
        assert_expert_training_ready(model, optimizer)
    monitor = RunMonitor(run, model, train_data_sha256=data_sha)
    from MSTT import afr_runtime
    if afr_runtime.direct():
        from MSTT.monitor_functional_routing import RoutingMonitor
        run.routing_monitor = RoutingMonitor(run, model, history, resume_path)
    training_finalized = False
    stack_sealed = False
    reset_peak_memory(run.device)
    clock.mark_train_start()
    early_stopped = False
    epochs_this_process = 0
    from MSTT.model.ffn import SwiGLU

    ffn_widths = [int(module.w_gate.out_features) for module in model.modules() if isinstance(module, SwiGLU)]
    print(
        f"[MSTT] start {run.task.name} {run.rate} parameters={param_count} "
        f"ffn_hidden={ffn_widths} device={run.device} run_dir={run_dir}",
        flush=True,
    )
    try:
        interrupted = formal and monitor.directory.exists()
        monitor.prepare(snapshot_init=start_epoch == 0)
        if start_epoch > 0 or interrupted:
            monitor.truncate(start_epoch - 1)
            if cfg.get("high703") or cfg.get("flow_specialist"):
                monitor.resume_stack_progress(payload["high703_monitor"])
            if stack:
                monitor.resume_stack_progress(progress)
            if joint_active(model):
                joint_identity.on_resume(run, model, start_epoch)
            if slot_monitor is not None:
                slot_monitor.on_resume(run, model, start_epoch)
        if cfg.get("loo_role"):
            from MSTT.loo_training import Recorder
            run.softmix_evidence = Recorder(run, model, start_epoch)
        elif getattr(model, "softmix", False) and cfg.get("softmix_record_version") == 2:
            from MSTT.softmix_evidence import Evidence
            run.softmix_evidence = Evidence(run, model, start_epoch)
        for epoch in range(start_epoch, epochs):
            if afr_runtime.direct():
                afr_runtime.check_mount(run_dir)
            epoch_start = time.perf_counter()
            model.train()
            loss_sum, loss_batches, grad_norm_max = 0.0, 0, 0.0
            component_sums, train_samples = {}, 0
            online_inflow_abs, online_inflow_count = 0.0, 0
            monitor.begin_update_epoch(epoch, effective_train_batches(train_loader, cfg.get("max_train_batches")))
            order = []
            for step_index, batch in enumerate(_limited(train_loader, cfg.get("max_train_batches"))):
                if formal:
                    order.extend(batch["sample_index"].reshape(-1).tolist())
                loss_value, norm = train_step(
                    run, model, batch, optimizer, grad_scaler,
                    amp=amp, clip=clip, epoch=epoch, monitor=monitor, step_index=step_index,
                )
                grad_norm_max = max(grad_norm_max, norm)
                loss_sum += loss_value
                loss_batches += 1
                if epoch == start_epoch and loss_batches == 1:
                    print(f"[MSTT] first_step loss={loss_value:.5f}", flush=True)
                    if tables is not None and (not formal or epoch == 0):
                        _write_time_first_step(run, model, run_dir, data_sha)
                        if formal:
                            gate = {k:dict(gradient=float(p.grad.norm()) if p.grad is not None else None,
                                           after=digest(p.detach().cpu().numpy()))
                                    for k,p in named.items() if k.startswith("embedding.auxiliary_gate.")}
                            initial = _read_json_object(run_dir/"initialization.json")["parameters"]
                            if not any((v["gradient"] or 0)>0 and initial[k]!=v["after"] for k,v in gate.items()):
                                raise ReimplementationError("auxiliary gate did not update")
                            atomic_write_json(run_dir/"gate_first_step.json",dict(gate=gate,loss=loss_value,
                                              gradient_norm=norm,samples=order.copy(),uuid=os.environ["CUDA_VISIBLE_DEVICES"]))
                batch_samples = int(batch["x"].shape[0])
                train_samples += batch_samples
                for key, value in run.last_train_components.items():
                    component_sums[key] = component_sums.get(key, 0.0) + value * batch_samples
                if run.last_online_inflow_count:
                    online_inflow_abs += float(run.last_online_inflow_abs)
                    online_inflow_count += int(run.last_online_inflow_count)
            if identity_active(model):
                from MSTT.identity_runtime import flush_identity_epoch

                flush_identity_epoch(run, model, epoch)
            if joint_active(model):
                joint_identity.after_epoch(run, model, optimizer, epoch)
            if slot_monitor is not None:
                slot_monitor.flush_epoch(run, model, epoch)
            lr = float(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                scheduler.step(epoch + 1)
            train_seconds = time.perf_counter() - epoch_start
            if run.routing_monitor:
                afr_runtime.check_mount(run_dir)
            val_metrics, val_packed = run.evaluate(model, "validation", cfg.get("max_eval_batches"))
            validation_seeds = (val_packed["sampling_metrics"]["per_seed"] if formal
                                else validation_seed_report(val_packed))
            if stack:
                stack_validation = val_packed["sampling_metrics"]["per_seed"]
                if stack_resident is not None and epoch == start_epoch:
                    stack_resident()
            if run.routing_monitor:
                online_validation = val_packed["sampling_metrics"]["per_seed"]
            val_packed.pop("sampling_predictions", None)
            for packed_key in list(val_packed):
                if isinstance(val_packed.get(packed_key), np.ndarray):
                    del val_packed[packed_key]
            del val_packed
            value = run.selection_value(val_metrics)
            objective_value = float(val_metrics["objective_loss"])
            if not np.isfinite(value) or not np.isfinite(objective_value):
                raise ReimplementationError(f"non-finite validation selection at epoch {epoch}")
            inflow_value = float(val_metrics["inflow_mae"]) if inflow_applicable and "inflow_mae" in val_metrics else None
            improved = value < best_value
            if improved:
                best_value, best_epoch, wait = value, epoch, 0
            else:
                wait += 1
            loss_improved = objective_value < best_loss_value
            if loss_improved:
                best_loss_value, best_loss_epoch = objective_value, epoch
            row = {
                "epoch": epoch,
                "learning_rate": lr,
                "train_loss": loss_sum / max(loss_batches, 1),
                "train_batches": loss_batches,
                **{f"train_{key}": value / max(train_samples, 1) for key, value in component_sums.items()},
                "grad_norm_max": grad_norm_max,
                "val_loss": val_metrics["loss"],
                "val_objective_loss": objective_value,
                "val_objective_final": float(val_metrics["objective_final"]),
                "val_objective_raw": float(val_metrics["objective_raw"]),
                "val_objective_raw_weight": float(val_metrics["objective_raw_weight"]),
                "best_by_inflow_epoch": best_epoch if inflow_applicable else None,
                "best_by_inflow_value": best_value if inflow_applicable else None,
                "inflow_improved": bool(improved) if inflow_applicable else False,
                "inflow_rule": "applicable" if inflow_applicable else "not_applicable",
                "best_by_loss_epoch": best_loss_epoch,
                "best_by_loss_value": best_loss_value,
                "loss_improved": loss_improved,
                **{k: v for k, v in val_metrics.items() if k.startswith(("mean_validation_", "std_validation_", "validation_seed_"))},
                **{f"val_{key}": val_metrics[key] for key in CORE + ("scaled_mae",)},
                **{f"val_{name}_mae": val_metrics[f"{name}_mae"] for name in run.channel_names},
                **{f"val_{key}": value for key, value in val_metrics.items()
                   if key.startswith(("conservation_", "raw_", "negative_", "correction_", "projection_", "stage1_"))},
                **{f"val_{key}": value for key, value in val_metrics.items()
                   if key.startswith(("branch_", "gate_")) and isinstance(value, (int, float)) and not isinstance(value, bool)},
                "selection_value": value,
                "improved": improved,
                **(
                    {
                        "train_inflow_mae_online": online_inflow_abs / online_inflow_count,
                        "train_inflow_mae_online_scope": "train_mode_final_prediction_raw_vehicle_counts",
                    }
                    if online_inflow_count
                    else {}
                ),
                "epoch_train_seconds": train_seconds,
                "epoch_total_seconds": time.perf_counter() - epoch_start,
                **peak_memory_mb(run.device),
            }
            if cfg.get("high703") or cfg.get("flow_specialist"):
                run.high_evidence.epoch(row, train_samples, online_inflow_count)
            if cfg.get("loo_role"):
                row.update(loo_identity=cfg["loo_identity"], selection_name=val_metrics["selection"],
                           prediction=val_metrics["prediction"],val_effective_count=val_metrics["effective_count"],
                           **{"val_"+k:v for k,v in val_metrics.items() if k.startswith("equal_reference_")},
                           train_loss=component_sums["total_loss"]/train_samples,
                           train_inflow_mae_online_scope=val_metrics["selection"])
            if run.routing_monitor:
                for seed, values in online_validation.items():
                    fields = ("inflow_mae", "objective_loss", "sample_count")
                    for field in fields + (("route_0", "route_1") if model.routed else ()):
                        row[f"validation_seed_{seed}_{field}"] = values[field]
                run.routing_monitor.finish(model, row)
            if stack:
                for seed, metrics in stack_validation.items():
                    for field in ("rmse", "wape", "sample_count"):
                        row[f"validation_seed_{seed}_{field}"] = metrics[field]
            if formal:
                if set(validation_seeds) != {str(s) for s in cfg["evaluation_sampling_seeds"]} or any(
                        v["sample_count"] != run.package["sample_counts"]["validation"] or
                        not np.isfinite([v["objective_loss"], v["inflow_mae"]]).all()
                        for v in validation_seeds.values()):
                    raise ReimplementationError("invalid validation seed coverage")
                if sorted(order) != list(range(len(train_loader.dataset))):
                    raise ReimplementationError("invalid training permutation")
                expected_count = train_samples * len(cfg["reconstruction"]["indices"])
                if online_inflow_count != expected_count or not np.isfinite(grad_norm_max):
                    raise ReimplementationError("invalid specialist denominator or gradient")
                row.update(timestamp=utc_now(), order_sha256=digest(np.asarray(order, dtype="<i8")), train_samples=train_samples,
                           train_inflow_count=online_inflow_count)
                reconstruction.check_fields(row, prior_reference[epoch], "R sample order and schedule")
                for seed, values in validation_seeds.items():
                    row.update({f"validation_seed_{seed}_{k}": v for k, v in values.items()
                                if k in ("sample_count", "inflow_mae", "objective_loss", "effective_count",
                                         "full_inflow_mae", "full_objective", "objective_elements")})
            history.append(row)
            epochs_this_process += 1
            if monitor.active():
                monitor.on_epoch_end(
                    epoch,
                    row,
                    train_seconds=float(train_seconds),
                    val_seconds=max(0.0, float(row["epoch_total_seconds"]) - float(train_seconds)),
                    train_samples=int(train_samples),
                    validation_seeds=validation_seeds,
                )
            afr_runtime.flush()
            if run.routing_monitor:
                row["epoch_total_seconds"] = time.perf_counter() - epoch_start
            if not formal:
                _write_history(run_dir, history)
                logger.log({"stage": "epoch", "task": run.task.name, "rate": run.rate, **row})
            inflow_text = f" val_inflow={row['val_inflow_mae']:.5f}" if "val_inflow_mae" in row else ""
            if "train_inflow_mae_online" in row:
                inflow_text = f" train_inflow_online={row['train_inflow_mae_online']:.5f}" + inflow_text
            temporal_text = ""
            aux_text = ""
            if "train_inflow_final_mae" in row and "train_raw_conservation_mae" in row and "train_total_loss" in row:
                aux_text = (
                    f" inflow_final_mae={row['train_inflow_final_mae']:.5f}"
                    f" raw_conservation_mae={row['train_raw_conservation_mae']:.5f}"
                    f" total_loss={row['train_total_loss']:.5f}"
                )
            print(
                f"[MSTT] {run.task.name} {run.rate} epoch={epoch} lr={lr:.2e} train={row['train_loss']:.5f} "
                f"val_loss={row['val_loss']:.5f} val_objective={objective_value:.5f} "
                f"val_mae={row['val_mae']:.5f}{inflow_text}{temporal_text}{aux_text} "
                f"{'*' if improved else ''}{'L' if loss_improved else ''} {row['epoch_total_seconds']:.1f}s",
                flush=True,
            )
            if stack and epoch == epochs - 1:
                fit_record = _stack_training_record(run, model, monitor, history, clock, previous_wall_seconds)
                stack_sealed = True
            current_payload = checkpoint_payload(epoch)
            if cfg.get("high703") or cfg.get("flow_specialist"):
                current_payload["high703_monitor"] = monitor.stack_progress()
            if stack and epoch == epochs - 1:
                current_payload["stack_training"] = fit_record
            inflow_body = None
            loss_body = stamp_checkpoint(current_payload, "best_by_loss", objective_value) if loss_improved else None
            if inflow_applicable and improved:
                inflow_body = stamp_checkpoint(current_payload, "best_by_inflow", inflow_value)
            elif not inflow_applicable and loss_improved:
                inflow_body = stamp_checkpoint(current_payload, "best_by_loss", objective_value)
            if getattr(run, "softmix_evidence", None):
                run.softmix_evidence.end(model, epoch)
            commit_epoch_checkpoints(
                run_dir, current_payload, inflow_payload=inflow_body, loss_payload=loss_body,
            )
            committed_epoch = int(epoch)
            if formal:
                _write_history(run_dir, history)
                logger.log({"stage": "epoch", "task": run.task.name, "rate": run.rate, **row})
            if cfg.get("high703") or cfg.get("flow_specialist"):
                run.high_evidence.progress(row)
            if identity_active(model) and (inflow_body is not None or loss_body is not None):
                from MSTT.identity_runtime import save_identity_selected_tables

                save_identity_selected_tables(
                    run, model, epoch, inflow=inflow_body is not None, loss=loss_body is not None,
                )
            if slot_monitor is not None and (inflow_body is not None or loss_body is not None):
                slot_monitor.save_selected_tables(
                    run, model, epoch, inflow=inflow_body is not None, loss=loss_body is not None,
                )
            if patience is not None and wait >= int(patience):
                early_stopped = True
                break
        clock.mark_train_end()
        if not history:
            raise ReimplementationError("no epochs were run")
        if patience is None and [row["epoch"] for row in history] != list(range(epochs)):
            raise ReimplementationError("early stopping disabled but the complete epoch history is missing")
        if committed_epoch != int(history[-1]["epoch"]):
            raise ReimplementationError(
                f"committed epoch {committed_epoch} != history end {history[-1]['epoch']}; refusing to mark training finished"
            )
        if patience is None and committed_epoch != epochs - 1:
            raise ReimplementationError(f"committed epoch {committed_epoch} is not the final epoch {epochs - 1}")
        from MSTT.run_contract import write_training_finished

        write_training_finished(
            run_dir, run_id=str(cfg.get("run_id") or ""), committed_epoch=committed_epoch, epochs=epochs,
            early_stopped=early_stopped, history_epochs=len(history),
        )
        training_done = True
        if afr_runtime.direct():
            afr_runtime.check_mount(run_dir)
            run.routing_monitor.release_train_probes(monitor)
            del train_loader
        expected_inflow = earliest_minimum(history, "selection_value")
        expected_loss = earliest_minimum(history, "val_objective_loss")
        inflow_ckpt = load_checkpoint(run_dir / BEST_BY_INFLOW_FILE, map_location=run.device)
        loss_ckpt = load_checkpoint(run_dir / BEST_BY_LOSS_FILE, map_location=run.device)
        if model.softmix:
            for winner in (inflow_ckpt, loss_ckpt):
                assert_road_class_checkpoint(winner, run)
        if int(loss_ckpt["epoch"]) != int(expected_loss["epoch"]):
            raise ReimplementationError(
                f"loss checkpoint epoch {loss_ckpt['epoch']} != history {expected_loss['epoch']}"
            )
        if inflow_applicable and int(inflow_ckpt["epoch"]) != int(expected_inflow["epoch"]):
            raise ReimplementationError(
                f"inflow checkpoint epoch {inflow_ckpt['epoch']} != history {expected_inflow['epoch']}"
            )
        if not inflow_applicable and int(inflow_ckpt["epoch"]) != int(expected_loss["epoch"]):
            raise ReimplementationError(
                f"loss-only best checkpoint epoch {inflow_ckpt['epoch']} != history {expected_loss['epoch']}"
            )
        if formal:
            reconstruction.guard(cfg, train=True)
            model.load_state_dict(loss_ckpt["model_state_dict"], strict=True)
            model.load_state_dict(inflow_ckpt["model_state_dict"], strict=True)
            if monitor.active():
                monitor.on_best(model)
                monitor.finish(weights_ready=True)
            ready = dict(status="weights_ready", run_id=cfg["run_id"], task=task, penetration=run.rate,
                         parameter_count=param_count, input_type=run.task.input_type, target_type=run.task.target_type,
                         device_info=run.device_info, graph=run.graph_info, data_file_sha256=data_sha,
                         split_manifest_sha256=run.package["split_manifest_sha256"],
                         state_normalization_sha256=run.package["state_normalization_sha256"],
                         model_seed=run.seed, seed=run.seed, epochs_in_history=len(history), max_epochs=epochs,
                         evaluation_sampling_seeds=cfg["evaluation_sampling_seeds"], sample_counts=run.package["sample_counts"],
                         physical_definition_version=cfg["physical_definition_version"], checkpoint_format=2,
                         best_epoch=int(inflow_ckpt["epoch"]), best_by_loss_epoch=int(loss_ckpt["epoch"]),
                         archive_protocol="chunked_monitor_v1", train_sampling_seed=cfg["train_sampling_seed"],
                         wall_seconds=previous_wall_seconds + time.perf_counter() - process_start)
            atomic_write_json(run_dir/"run_metadata.json", ready)
            training_finalized = True
            return ready
        if cfg.get("high703") or cfg.get("flow_specialist"):
            if cfg.get("flow_specialist"):
                from MSTT.flow_specialists.training import selected
            else:
                from MSTT.high703.training import selected
            return selected(run, model, monitor, history, clock, previous_wall_seconds)
        if stack:
            for role, checkpoint, name in (("inflow", inflow_ckpt, BEST_BY_INFLOW_FILE),
                                           ("by_loss", loss_ckpt, BEST_BY_LOSS_FILE)):
                check_winner(run, checkpoint, role, _file_sha256(run_dir / name))
            return {"run_dir": str(run_dir), "status": "selection_ready"}
        limit = cfg.get("max_eval_batches")
        run.capture_predictions = bool(cfg.get("chunked_eval"))
        same_epoch = int(inflow_ckpt["epoch"]) == int(loss_ckpt["epoch"])
        run.capture_role = "inflow"
        inflow_sha = _file_sha256(run_dir / BEST_BY_INFLOW_FILE)
        run.capture_sha = inflow_sha
        run.inflow_capture_sha = inflow_sha
        model.load_state_dict(inflow_ckpt["model_state_dict"], strict=True)
        val_metrics, val_packed = run.evaluate(model, "validation", limit)
        if inflow_applicable:
            _check_reloaded_metric(
                "inflow_mae", float(val_metrics["inflow_mae"]), float(expected_inflow["selection_value"]),
            )
        _save_split(run, "validation", val_metrics, val_packed, bool(cfg["save_validation_predictions"]))
        expected_validation = int(run.package["sample_counts"]["validation"])
        if not smoke and val_metrics["sample_count"] != expected_validation:
            raise ReimplementationError(
                f"validation evaluated {val_metrics['sample_count']} != {expected_validation}"
            )
        test_metrics, test_packed = run.evaluate(model, "test", limit)
        _save_split(run, "test", test_metrics, test_packed, bool(cfg["save_test_predictions"]))
        if same_epoch:
            loss_val_metrics, loss_val_packed = val_metrics, val_packed
            loss_test_metrics, loss_test_packed = test_metrics, test_packed
            _check_reloaded_metric(
                "objective_loss", float(loss_val_metrics["objective_loss"]),
                float(expected_loss["val_objective_loss"]),
            )
        else:
            run.capture_role = "by_loss"
            run.capture_sha = _file_sha256(run_dir / BEST_BY_LOSS_FILE)
            model.load_state_dict(loss_ckpt["model_state_dict"], strict=True)
            loss_val_metrics, loss_val_packed = run.evaluate(model, "validation", limit)
            _check_reloaded_metric(
                "objective_loss", float(loss_val_metrics["objective_loss"]),
                float(expected_loss["val_objective_loss"]),
            )
            loss_test_metrics, loss_test_packed = run.evaluate(model, "test", limit)
        loss_dir = run_dir / "by_loss"
        _save_split(
            run, "validation", loss_val_metrics, loss_val_packed,
            bool(cfg["save_validation_predictions"]) and not same_epoch,
            output_dir=loss_dir, seed_archives=not same_epoch,
        )
        _save_split(
            run, "test", loss_test_metrics, loss_test_packed,
            bool(cfg["save_test_predictions"]) and not same_epoch,
            output_dir=loss_dir, seed_archives=not same_epoch,
        )
        # Root predictions and the monitor stay on the inflow checkpoint.
        model.load_state_dict(inflow_ckpt["model_state_dict"], strict=True)
        if staged_active(model):
            staged_identity.verify_final(run, model, run_dir)
        if joint_active(model):
            joint_identity.verify_final(run, model, run_dir)
        if slot_monitor is not None:
            slot_monitor.verify_final(run, model, run_dir)
        if nid_zero_tail.active(model):
            nid_zero_tail.verify_final(run, model, run_dir)
        write_checkpoint_comparison(
            run_dir,
            history=history,
            inflow_applicable=inflow_applicable,
            inflow_validation=val_metrics,
            loss_validation=loss_val_metrics,
            inflow_test=test_metrics,
            loss_test=loss_test_metrics,
            inflow_test_packed=test_packed,
            loss_test_packed=loss_test_packed,
            same_epoch=same_epoch,
        )
        clock.mark_experiment_end()
        metadata = build_run_metadata(
            model=MODEL_NAME,
            penetration=run.rate,
            seed=run.seed,
            device=run.device,
            parameter_count=param_count,
            training_loss=objective_description(run.criterion, cfg),
            optimizer="AdamW",
            initial_lr=float(cfg["learning_rate"]),
            scheduler=None if scheduler is None else "libcity_cosine_warmup",
            max_epochs=epochs,
            epochs_executed=max(epochs_this_process, 1),
            best_epoch=best_epoch,
            best_metric=best_value,
            early_stopping=patience is not None,
            early_stopping_patience=None if patience is None else int(patience),
            selection_metric=str(cfg["selection_metric"]),
            clock=clock,
            extra={
                "status": "weights_ready",
                "archive_protocol": "chunked_monitor_v1" if cfg.get("chunked_eval") and cfg.get("monitor_enabled") else "historical",
                "checkpoint_format": CHECKPOINT_FORMAT,
                "task": run.task.name,
                "input_type": run.task.input_type,
                "target_type": run.task.target_type,
                "smoke": smoke,
                "early_stopped": early_stopped,
                "epochs_in_history": len(history),
                "code_version": CODE_VERSION,
                "graph": {key: value for key, value in run.graph_info.items() if key != "node_ids"},
                "data_file_sha256": data_sha,
                "train_sampling_seed": int(cfg["train_sampling_seed"]),
                "model_seed": int(cfg["model_seed"]),
                "evaluation_sampling_seeds": [int(item) for item in cfg["evaluation_sampling_seeds"]],
                "dataset_id": cfg.get("dataset_id"),
                "experiment_id": cfg.get("experiment_id"),
                "run_id": cfg.get("run_id"),
                "state_normalization_sha256": run.package["state_normalization_sha256"],
                "split_manifest_sha256": run.package["split_manifest_sha256"],
                "sample_counts": run.package["sample_counts"],
                "device_info": run.device_info,
                "amp": amp,
                "batch_size": int(cfg["batch_size"]),
                **conservation_settings(cfg),
                "selection_prediction": "final",
                "effective_selection_metric": (
                    "val_inflow_mae" if selects_inflow_mae(run.task)
                    else ("val_mae" if cfg.get("conservation_mode", "none") != "none" else cfg["selection_metric"])
                ),
                **model_reports(model),
            },
        )
        if cfg.get("loo_role"):
            from MSTT.loo_training import check_frozen
            check_frozen(cfg, model.state_dict())
            metadata.update(loo_identity=cfg["loo_identity"], selection_prediction=(
                "individual_candidates" if cfg["loo_role"]=="S1" else "final"),
                archive_prediction=val_metrics["prediction"],effective_selection_metric=val_metrics["selection"])
        metadata["total_epochs_executed"] = len(history)
        metadata["total_experiment_wall_time_sec"] += previous_wall_seconds
        for key in ("peak_gpu_memory_allocated_mb", "peak_gpu_memory_reserved_mb"):
            metadata[key] = max([metadata.get(key) or 0.0] + [row.get(key) or 0.0 for row in history])
        atomic_write_json(run_dir / "run_metadata.json", metadata)
        if monitor.active():
            if monitor.level >= 3:
                monitor.on_best(model)
            if monitor.level >= 4:
                monitor.on_predictions_ready(model)
            monitor.finish()
        if metadata.get("archive_protocol") == "chunked_monitor_v1":
            from MSTT.prediction_archive import verify_seed_coverage
            from MSTT.run_contract import final_status

            seeds = [int(item) for item in cfg["evaluation_sampling_seeds"]]
            counts = {split: int(run.package["sample_counts"][split]) for split in ("validation", "test")}
            verify_seed_coverage(
                run_dir, seeds=seeds, splits=("validation", "test"),
                checkpoint_sha=str(run.inflow_capture_sha), counts=counts,
            )
            contract = final_status(
                run_dir, config=cfg, meta=metadata, rows=history, epochs=epochs,
                run_id=str(cfg.get("run_id") or ""), include_acceptance=False, loo_run=run if cfg.get("loo_role") else None,
            )
            if contract["missing"]:
                raise ReimplementationError(
                    "final artifacts are incomplete: "
                    + "; ".join(f"{key}: {value}" for key, value in sorted(contract["missing"].items()))
                )
            if cfg.get("loo_role"):
                metadata["sample_counts"] = contract["metadata_counts"]
            atomic_write_json(run_dir / "archive_acceptance.json", {
                "status": "ok",
                "protocol": "chunked_monitor_v1",
                "checkpoint_sha256": str(run.inflow_capture_sha),
                "seeds": seeds,
            })
        metadata["status"] = "completed"
        atomic_write_json(run_dir / "run_metadata.json", metadata)
        training_finalized = True
        release_resume_files(run_dir)
    except Exception as exc:
        if not training_finalized:
            if afr_runtime.direct():
                afr_runtime.flush()
            # Keep every metadata field already on disk. Two best files can exist from the earliest epochs,
            # so weights_ready is claimed only when the loop reached its end and that end was committed.
            failure = _read_json_object(run_dir / "run_metadata.json")
            failure.update({
                "status": "weights_ready" if training_done else "failed",
                "reason": repr(exc),
                "stage": "final_evaluation" if training_done else "training",
                "committed_epoch": int(committed_epoch),
                "task": run.task.name,
                "penetration": run.rate,
                "archive_protocol": "chunked_monitor_v1" if cfg.get("chunked_eval") and cfg.get("monitor_enabled") else None,
            })
            atomic_write_json(run_dir / "run_metadata.json", failure)
            if monitor.active() and not stack_sealed:
                monitor.fail(exc)
        raise
    finally:
        afr_runtime.flush()
        monitor.close()
        logger.close()
    summary = summary_from_disk(run_dir)
    if not afr_runtime.direct():
        merge_summary(output_root, [summary])
    print(
        f"[MSTT] done {run.task.name} {run.rate} best_epoch={best_epoch} "
        f"val_mae={val_metrics['mae']:.5f} val_wape={val_metrics['wape']:.3f}",
        flush=True,
    )
    return summary


SUMMARY_FIELDS = [
    "conservation_mode", "conservation_lambda", "projection_raw_loss_weight", "projection_consistency_weight",
    "projection_supervision",
    "task",
    "rate",
    "seed",
    "input_type",
    "target_type",
    "status",
    "smoke",
    "best_epoch",
    "epochs_in_history",
    "early_stopped",
    "parameter_count",
    "selection_metric",
    "best_metric",
    *[f"val_{key}" for key in CORE + ("scaled_mae",)],
    *[f"test_{key}" for key in CORE + ("scaled_mae",)],
    *[f"test_{name}_{key}" for name in STATE_CHANNELS for key in CORE],
    *[f"{split}_{key}" for split in ("val", "test") for key in (
        "conservation_mae", "conservation_max_abs", "raw_mae", "raw_conservation_mae",
        "raw_conservation_max_abs", "negative_fraction", "negative_mean_abs", "negative_max_abs",
    )],
    "train_wall_time_sec",
    "average_epoch_time_sec",
    "test_inference_sec",
    "peak_gpu_memory_allocated_mb",
    "run_dir",
    "experiment_id",
    "dataset_id",
    "train_sampling_seed",
    "model_seed",
    "evaluation_sampling_seeds",
]


def summary_from_disk(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    val = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    test_path = run_dir / "test_metrics.json"
    test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.is_file() else None
    channels = [] if test is None else test.get("channels", [])
    row = {
        "task": meta.get("task"),
        "rate": meta.get("penetration"),
        "seed": meta.get("seed"),
        "input_type": meta.get("input_type"),
        "target_type": meta.get("target_type"),
        "status": meta.get("status"),
        "smoke": meta.get("smoke"),
        "best_epoch": meta.get("best_epoch"),
        "epochs_in_history": meta.get("epochs_in_history"),
        "early_stopped": meta.get("early_stopped"),
        "parameter_count": meta.get("parameter_count"),
        "selection_metric": meta.get("selection_metric"),
        "best_metric": meta.get("best_metric"),
        "train_wall_time_sec": meta.get("train_wall_time_sec"),
        "average_epoch_time_sec": meta.get("average_epoch_time_sec"),
        "test_inference_sec": meta.get("test_inference_sec"),
        "peak_gpu_memory_allocated_mb": meta.get("peak_gpu_memory_allocated_mb"),
        "run_dir": run_dir.as_posix(),
        "experiment_id": "",
        "dataset_id": "",
    }
    resolved_path = run_dir / "resolved_config.json"
    if resolved_path.is_file():
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        row["experiment_id"] = str(resolved.get("experiment_id") or "")
        row["dataset_id"] = str(resolved.get("dataset_id") or "")
        row["train_sampling_seed"] = int(meta.get("train_sampling_seed", resolved.get("train_sampling_seed", 42)))
        row["model_seed"] = int(meta.get("model_seed", resolved.get("model_seed", row["seed"])))
        seeds = meta.get("evaluation_sampling_seeds", resolved.get("evaluation_sampling_seeds", [42, 43, 44, 45, 46]))
        row["evaluation_sampling_seeds"] = ",".join(str(int(item)) for item in seeds)
    if not row["experiment_id"] or not row["dataset_id"]:
        parts = run_dir.parts
        if not row["dataset_id"] and "datasets" in parts:
            index = parts.index("datasets")
            if index + 1 < len(parts):
                row["dataset_id"] = parts[index + 1]
        if not row["experiment_id"]:
            for index, part in enumerate(parts):
                if part.startswith("seed_") and index > 0:
                    row["experiment_id"] = parts[index - 1]
                    break
    if meta.get("loo_identity"):
        row.update(loo_role=meta["loo_identity"]["role"],selection_metric=meta["effective_selection_metric"],
                   archive_prediction=meta["archive_prediction"],selection_prediction=meta["selection_prediction"])
        for prefix, metrics in (("val",val),("test",test)):
            if metrics:
                row.update({prefix+"_"+k:v for k,v in metrics.items() if
                            k.startswith(("equal_reference_", "candidate_")) or k=="objective_loss"})
    row.update(flat_core(val, [], "val"))
    if test is not None:
        row.update(flat_core(test, channels, "test"))
    row.update(conservation_settings(meta))
    present = [("val", val)] if test is None else [("val", val), ("test", test)]
    for prefix, metrics in present:
        for key, value in metrics.items():
            if key.startswith(("conservation_", "raw_", "negative_", "correction_", "projection_")):
                row[f"{prefix}_{key}"] = value
    return row


def _summary_identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Separate experiments and datasets that share a task, rate, and seed.

    Rows written before those fields existed keep the historical three-part key.
    """
    experiment = str(row.get("experiment_id") or "")
    dataset = str(row.get("dataset_id") or "")
    base = (row["task"], row["rate"], int(row["seed"]))
    if experiment or dataset:
        return (*base, experiment, dataset)
    return base


def merge_summary(output_root: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Upsert rows under a file lock. Parallel runs keep each other's rows."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".summary.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            path = output_root / "overall_summary.json"
            existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
            keyed = {_summary_identity(row): row for row in existing}
            for row in rows:
                keyed[_summary_identity(row)] = row
            from MSTT.config import TASKS, summary_rate_sort_key

            order = {name: index for index, name in enumerate(TASKS)}
            merged = sorted(
                keyed.values(),
                key=lambda row: (summary_rate_sort_key(row["rate"]), order.get(row["task"], 99), row["seed"]),
            )
            atomic_write_json(path, merged)
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=SUMMARY_FIELDS, lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(merged)
            atomic_write_text(output_root / "overall_summary.csv", buffer.getvalue())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return merged
