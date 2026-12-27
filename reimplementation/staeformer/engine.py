"""Training engine for R-only STAEformer.

Each penetration trains (with the official early-stop rule), reloads the best
validation checkpoint, then runs official raw-scale test evaluation through
``reimplementation.common.evaluation``.
"""

from __future__ import annotations

import hashlib
import random
import sys
import time
from reimplementation.common.data.sampling_seeds import sampling_rate_dir
from reimplementation.common.sampling_evaluation import evaluate_sampling_predictor, sampling_history

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR

from reimplementation.common.data.r_only_npz_dataset import (
    SPLITS,
    ROnlyNPZDataset,
    build_dataloader,
    expected_split_counts,
    invert_target,
    loss_scale,
    load_json,
    rate_tag,
    read_target_scaler,
)
from reimplementation.common.data.state_windows import finalize_state_scaler, open_split_dataset
from reimplementation.common.evaluation import (
    assert_official_rate_outputs,
    evaluate_loader,
    reload_best_checkpoint,
    upsert_overall_summary,
)
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.experiment_protocol import (
    ExperimentClock,
    assert_official_rates,
    build_run_metadata,
    finalize_completed_rate,
    mark_rate_failed,
    reset_peak_memory,
    trainable_parameter_count,
)
from reimplementation.common.utils.atomic_io import atomic_write_json
from reimplementation.common.utils.checkpoint import (
    assert_checkpoint_compatible,
    load_checkpoint,
    save_checkpoint,
)
from reimplementation.common.utils.hashing import sha256_file, sha256_numpy
from reimplementation.common.utils.reproducibility import seed_everything
from reimplementation.common.utils.structured_logging import JsonlLogger
from reimplementation.stgcn.engine import resolve_device, resolve_path
from reimplementation.staeformer.data import assemble_history_and_indices
from reimplementation.staeformer.losses import HuberRawLoss
from reimplementation.staeformer.model.staeformer import CODE_VERSION, STAEformer
from reimplementation.staeformer.temporal_features import ORIGINAL_PEMS_NPZ_DOW, load_weekday_mapping
from reimplementation.staeformer.validation import (
    load_node_ids,
    validate_model_shapes,
    validate_no_graph_config,
    validate_node_order,
    validate_prepared_data,
    validate_train_npz_only,
)


def parameter_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        digest.update(name.encode("utf-8"))
        array = np.ascontiguousarray(param.detach().cpu().numpy())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _cpu_rss_bytes() -> float | None:
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    if sys.platform != "darwin":
        rss *= 1024.0
    return rss


def _move_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _day_args(config: Mapping[str, Any], data_root: Path) -> dict[str, Any]:
    mapping_value = config.get("weekday_mapping")
    mapping = None
    if mapping_value:
        mapping = load_weekday_mapping(resolve_path(Path(config.get("project_root", ".")), mapping_value))
    manifest = load_json(data_root / "split_manifest.json")
    return {
        "day_of_week_source": str(config.get("day_of_week_source", ORIGINAL_PEMS_NPZ_DOW)),
        "weekday_mapping": mapping,
        "all_days": [str(item) for item in manifest.get("all_days", [])],
    }


def assemble_batch_payload(
    batch: Mapping[str, torch.Tensor],
    config: Mapping[str, Any],
    *,
    day_of_week_source: str,
    weekday_mapping: Mapping[str, int] | None,
    all_days: list[str] | None,
) -> dict[str, torch.Tensor]:
    return assemble_history_and_indices(
        batch["x"],
        window_start_slot=batch["window_start_slot"],
        day_index=batch["day_index"],
        n_his=int(config.get("in_steps", config.get("n_his", 12))),
        input_dim=int(config.get("input_dim", 3)),
        tod_embedding_dim=int(config.get("tod_embedding_dim", 24)),
        dow_embedding_dim=int(config.get("dow_embedding_dim", 24)),
        day_of_week_source=day_of_week_source,
        weekday_mapping=weekday_mapping,
        all_days=all_days,
        target_slot=batch["target_slot"],
    )


def model_kwargs_from_payload(
    payload: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    kwargs: dict[str, torch.Tensor] = {
        "time_of_day_index": payload["time_of_day_index"].to(device),
    }
    if "day_of_week_index" in payload:
        kwargs["day_of_week_index"] = payload["day_of_week_index"].to(device)
    return kwargs


def build_optimizer(model: torch.nn.Module, config: Mapping[str, Any]) -> torch.optim.Optimizer:
    name = str(config.get("optimizer", "Adam")).lower()
    if name != "adam":
        raise ReimplementationError(f"original PeMS04 STAEformer optimizer is Adam, got {name}")
    return Adam(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.001)),
        weight_decay=float(config.get("weight_decay", 0.0005)),
        eps=float(config.get("adam_eps", 1e-8)),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> MultiStepLR | None:
    name = str(config.get("lr_scheduler", "MultiStepLR")).lower()
    if name in {"none", "off", "false"}:
        return None
    if name not in {"multisteplr", "multi_step", "multistep"}:
        raise ReimplementationError("original PeMS04 STAEformer scheduler is MultiStepLR")
    milestones = [int(item) for item in config.get("lr_milestones", [15, 30, 50])]
    return MultiStepLR(
        optimizer,
        milestones=milestones,
        gamma=float(config.get("lr_gamma", 0.1)),
    )


def build_model(config: Mapping[str, Any]) -> STAEformer:
    validate_no_graph_config(config)
    return STAEformer.from_config(config)


def build_train_dataloader(
    data_root: Path,
    rate: str,
    config: Mapping[str, Any],
    split_counts: Mapping[str, int],
) -> dict[str, Any]:
    tag = rate_tag(rate)
    dataset = open_split_dataset(
        data_root,
        tag,
        "train",
        config,
        n_his=int(config.get("in_steps", config.get("n_his", 12))),
        expected_count=int(split_counts["train"]),
    )
    loader = build_dataloader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config.get("num_workers", 0)),
        seed=int(config["seed"]),
    )
    return {"loader": loader, "dataset": dataset}


def build_dataloaders(
    data_root: Path,
    rate: str,
    config: Mapping[str, Any],
    split_counts: Mapping[str, int],
) -> dict[str, Any]:
    loaders = {}
    datasets = {}
    n_his = int(config.get("in_steps", config.get("n_his", 12)))
    for split in SPLITS:
        dataset = open_split_dataset(
            data_root,
            rate,
            split,
            config,
            n_his=n_his,
            expected_count=int(split_counts[split]),
        )
        datasets[split] = dataset
        loaders[split] = build_dataloader(
            dataset,
            batch_size=int(config["batch_size"]),
            shuffle=(split == "train"),
            num_workers=int(config.get("num_workers", 0)),
            seed=int(config["seed"]),
        )
    return {"loaders": loaders, "datasets": datasets}


def collect_smoke_data_info(data_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    from reimplementation.common.data.sampling_seeds import validate_sampling_package
    from reimplementation.common.data.state_windows import smoke_observation_rate
    rate = smoke_observation_rate(config, data_root)
    info = validate_sampling_package(
        data_root, n_his=int(config.get("n_his", 12)),
        num_nodes=int(config["num_nodes"]), rates=[rate], splits=("train",),
        input_type=str(config.get("input_type") or "inflow"),
    )
    info = finalize_state_scaler(info, config, data_root)
    info["all_days"] = load_json(data_root / "split_manifest.json").get("all_days", [])
    info["did_not_read_validation_or_test"] = True
    info["did_not_read_adjacency"] = True
    return info


def collect_data_info(
    data_root: Path,
    config: Mapping[str, Any],
    *,
    project_root: Path,
) -> dict[str, Any]:
    n_his = int(config.get("in_steps", config.get("n_his", 12)))
    data_info = validate_prepared_data(
        data_root,
        n_his=n_his,
        num_nodes=int(config["num_nodes"]),
        rates=[rate_tag(item) for item in config["rates"]],
        input_type=str(config.get("input_type") or "inflow"),
    )
    node_ids = validate_node_order(
        r_nodes_path=resolve_path(project_root, config["r_nodes"]),
        node_mapping=resolve_path(project_root, config["node_mapping"]),
        expected_nodes=int(config["num_nodes"]),
    )
    data_info["node_ids"] = node_ids
    data_info["did_not_read_adjacency"] = True
    return data_info


def _gradient_flags(model: STAEformer) -> dict[str, bool]:
    flags = {
        "feature_projection": False,
        "tod_embedding": False if model.tod_embedding_dim > 0 else True,
        "dow_embedding": False if model.dow_embedding_dim > 0 else True,
        "spatial_embedding": False if model.spatial_embedding_dim > 0 else True,
        "adaptive_embedding": False if model.adaptive_embedding_dim > 0 else True,
        "temporal_attention": False,
        "spatial_attention": False,
        "ffn": False,
        "output_projection": False,
    }
    for name, tensor in model.named_parameters():
        if tensor.grad is None or not torch.isfinite(tensor.grad).all():
            raise ReimplementationError(f"smoke missing or non-finite grad: {name}")
        max_abs = float(tensor.grad.abs().max().cpu())
        if max_abs <= 0.0:
            continue
        if name.startswith("input_proj"):
            flags["feature_projection"] = True
        if name.startswith("tod_embedding"):
            flags["tod_embedding"] = True
        if name.startswith("dow_embedding"):
            flags["dow_embedding"] = True
        if name.startswith("node_emb"):
            flags["spatial_embedding"] = True
        if name.startswith("adaptive_embedding"):
            flags["adaptive_embedding"] = True
        if name.startswith("attn_layers_t"):
            flags["temporal_attention"] = True
            if "feed_forward" in name:
                flags["ffn"] = True
        if name.startswith("attn_layers_s"):
            flags["spatial_attention"] = True
            if "feed_forward" in name:
                flags["ffn"] = True
        if "output_proj" in name or name.startswith("temporal_proj"):
            flags["output_projection"] = True
    required = {
        "feature_projection": True,
        "output_projection": True,
        "temporal_attention": True,
        "spatial_attention": True,
        "ffn": True,
        "tod_embedding": model.tod_embedding_dim > 0,
        "dow_embedding": model.dow_embedding_dim > 0,
        "adaptive_embedding": model.adaptive_embedding_dim > 0,
        "spatial_embedding": model.spatial_embedding_dim > 0,
    }
    missing = [key for key, need in required.items() if need and not flags[key]]
    if missing:
        raise ReimplementationError(f"smoke missing gradients: {missing}")
    return flags


def run_p70_smoke(
    config: Mapping[str, Any],
    *,
    data_root: Path,
    data_info: Mapping[str, Any],
    logger: JsonlLogger | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    validate_no_graph_config(config)
    from reimplementation.common.data.state_windows import smoke_observation_rate
    rate = smoke_observation_rate(config, data_root)
    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device("cpu")
    if project_root is not None:
        validate_node_order(
            r_nodes_path=resolve_path(project_root, config["r_nodes"]),
            node_mapping=resolve_path(project_root, config["node_mapping"]),
            expected_nodes=int(config["num_nodes"]),
        )
    train_pack = build_train_dataloader(data_root, rate, config, data_info["sample_counts"])
    model = build_model(config).to(device)
    init_hash = parameter_sha256(model)
    day = _day_args(config, data_root)
    probe = _move_batch(next(iter(train_pack["loader"])), device)
    payload_tensors = assemble_batch_payload(probe, config, **day)
    history = payload_tensors["history"].to(device)
    ids = model_kwargs_from_payload(payload_tensors, device)
    shape_info = validate_model_shapes(
        model,
        batch_size=int(history.size(0)),
        history=history,
        **ids,
    )
    optimizer = build_optimizer(model, config)
    criterion = HuberRawLoss(
        loss_scale(data_info["mean_y_full"]),
        loss_scale(data_info["std_y_full"]),
        delta=float(config.get("huber_delta", 1.0)),
    )
    model.train()
    pred, trace = model(history, return_trace=True, **ids)
    y = probe["y"]
    if pred.shape != y.shape:
        raise ReimplementationError(f"smoke prediction {tuple(pred.shape)} != target {tuple(y.shape)}")
    if not torch.isfinite(pred).all():
        raise ReimplementationError("smoke prediction is not finite")
    loss = criterion(pred, probe["y_raw"])
    if not torch.isfinite(loss):
        raise ReimplementationError(f"smoke loss is not finite: {loss}")
    before = {name: tensor.detach().cpu().clone() for name, tensor in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    flags = _gradient_flags(model)
    clip_grad = config.get("clip_grad", None)
    if clip_grad not in (None, False, 0, 0.0) or bool(config.get("clip_grad_norm", False)):
        max_norm = float(clip_grad if clip_grad not in (None, False, 0, 0.0) else config.get("max_grad_norm", 5.0))
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    changed = 0
    for name, tensor in model.named_parameters():
        if not torch.equal(tensor.detach().cpu(), before[name]):
            changed += 1
    if changed == 0:
        raise ReimplementationError("optimizer step did not change parameters")
    recovered = invert_target(probe["y"], loss_scale(data_info["mean_y_full"]), loss_scale(data_info["std_y_full"]))
    y_raw_match = bool(torch.allclose(recovered, probe["y_raw"], atol=1e-4, rtol=1e-4))
    payload = {
        "status": "ok",
        "penetration_rate": rate,
        "batch_size": int(probe["x"].size(0)),
        "device": str(device),
        "seed": seed,
        "input_shape": list(probe["x"].shape),
        "history_shape": list(history.shape),
        "tod_shape": list(ids["time_of_day_index"].shape),
        "dow_shape": list(ids["day_of_week_index"].shape) if "day_of_week_index" in ids else None,
        "target_shape": list(y.shape),
        "prediction_shape": list(pred.shape),
        "trace": trace,
        "training_loss": float(loss.detach().cpu()),
        "parameter_count": model.parameter_count(),
        "expected_parameter_count": model.expected_parameter_count(),
        "model_dim": model.model_dim,
        "init_parameter_sha256": init_hash,
        "parameters_changed": changed,
        "gradient_status": flags,
        "y_raw_roundtrip_ok": y_raw_match,
        "zero_targets_in_batch": bool((probe["y_raw"] == 0).any()),
        "used_adjacency": False,
        "spatial_embedding_dim": model.spatial_embedding_dim,
        "use_mixed_proj": model.use_mixed_proj,
        "attention_mask": model.attention_mask,
        "discarded_after_smoke": True,
        "did_not_write_official_checkpoint": True,
        "did_not_read_validation_or_test": True,
        "shape_info": shape_info,
        "cpu_memory_rss_bytes": _cpu_rss_bytes(),
        "code_version": CODE_VERSION,
        "day_of_week_source": day["day_of_week_source"],
        "task": "current-time full-flow reconstruction from a 12-step partially observed sequence",
    }
    if logger is not None:
        logger.log(
            {
                "stage": "smoke_testing",
                "model_name": "staeformer",
                "penetration_rate": rate,
                "seed": seed,
                "status": "ok",
                "training_loss": payload["training_loss"],
                "device": str(device),
            }
        )
    print(
        f"[staeformer] stage=smoke_testing rate={rate} loss={payload['training_loss']:.6f} status=ok",
        flush=True,
    )
    del model
    del optimizer
    del train_pack
    return payload


def run_single_rate(
    config: Mapping[str, Any],
    *,
    rate: str,
    data_root: Path,
    output_root: Path,
    data_info: Mapping[str, Any],
    logger: JsonlLogger,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    """Train one penetration, then evaluate the best validation checkpoint."""
    data_info = finalize_state_scaler(data_info, config, data_root)
    tag = rate_tag(rate)
    seed = int(config["seed"])
    seed_everything(seed)
    device = resolve_device(str(config.get("device", "cpu")))
    from reimplementation.common.data.sampling_seeds import protect_historical_results, sampling_rate_dir
    rate_dir = sampling_rate_dir(output_root, config, tag)
    protect_historical_results(rate_dir)
    rate_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(rate_dir / "resolved_config.json", dict(config))
    loaders_pack = build_dataloaders(data_root, tag, config, data_info["sample_counts"])
    model = build_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    criterion = HuberRawLoss(
        loss_scale(data_info["mean_y_full"]),
        loss_scale(data_info["std_y_full"]),
        delta=float(config.get("huber_delta", 1.0)),
    )
    start_epoch = 0
    best_mae = float("inf")
    best_epoch = -1
    best_hash = None
    init_hash = parameter_sha256(model)
    history: list[dict[str, Any]] = []
    train_generator = loaders_pack["loaders"]["train"].generator
    elapsed = 0.0
    wait = 0
    early_stop = int(config.get("early_stop", 20))
    train_hash = data_info["file_hashes"][f"{tag}/train.npz"]
    day = _day_args(config, data_root)
    clock = ExperimentClock()
    clock.mark_experiment_start()
    if resume_path is not None:
        payload = load_checkpoint(resume_path, map_location="cpu")
        assert_checkpoint_compatible(
            payload,
            penetration_rate=tag,
            graph_sha256="",
            data_file_sha256=train_hash,
            num_nodes=int(config["num_nodes"]),
            n_his=int(config.get("in_steps", 12)),
            output_steps=1,
            input_channels=int(config.get("input_channels", 1)),
            output_channels=int(config.get("output_channels", 1)),
        )
        if (payload["config"] != config or payload["normalization_sha256"] != data_info["normalization_sha256"]
                or payload["code_version"] != CODE_VERSION or "rng" not in payload):
            raise ReimplementationError("incompatible or incomplete STAEformer training state")
        start_epoch = int(payload["epoch"]) + 1
        history = payload["history"]
        best_epoch = int(payload["best_epoch"])
        best_mae = float(payload["best_metric"])
        best_hash = payload["best_parameter_sha256"]
        wait = int(payload["wait"])
        if (not history or [row["epoch"] for row in history] != list(range(start_epoch))
                or min(history, key=lambda row: row["val_mae"])["epoch"] != best_epoch
                or history[best_epoch]["val_mae"] != best_mae or wait != start_epoch - 1 - best_epoch):
            raise ReimplementationError("checkpoint history, selection or patience mismatch")
        if best_epoch == start_epoch - 1:
            # The last checkpoint is committed first. A crash may predate the best-file update.
            save_checkpoint(rate_dir / "best_checkpoint.pt", payload)
        best = load_checkpoint(rate_dir / "best_checkpoint.pt")
        if best["epoch"] != best_epoch or best["config"] != config or best["best_metric"] != best_mae:
            raise ReimplementationError("missing or inconsistent best checkpoint")
        model.load_state_dict(best["model_state_dict"])
        if parameter_sha256(model) != best_hash:
            raise ReimplementationError("best checkpoint weights changed")
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        init_hash = payload["init_parameter_sha256"]
        elapsed = float(payload["train_wall_time_sec"])
        rng = payload["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        train_generator.set_state(rng["shuffle"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
        del best, payload

    def checkpoint_payload(epoch: int) -> dict[str, Any]:
        algo, keys, *position = np.random.get_state()
        return {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_mae,
            "best_epoch": best_epoch,
            "wait": wait,
            "history": history,
            "init_parameter_sha256": init_hash,
            "best_parameter_sha256": best_hash,
            "train_wall_time_sec": time.perf_counter() - clock.train_start,
            "rng": {
                "python": random.getstate(),
                "numpy": (algo, keys.tolist(), *position),
                "torch": torch.get_rng_state(),
                "shuffle": train_generator.get_state(),
                "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
            "config": dict(config),
            "penetration_rate": tag,
            "seed": seed,
            "model_parameter_count": model.parameter_count(),
            "graph_sha256": "",
            "data_file_sha256": train_hash,
            "normalization_sha256": data_info["normalization_sha256"],
            "code_version": CODE_VERSION,
        }

    epochs = int(config.get("epochs", 300))
    stopped_epoch = start_epoch - 1
    param_count = trainable_parameter_count(model)
    early_stopped = bool(history) and wait >= early_stop
    reset_peak_memory(device)
    clock.mark_train_start()
    clock.train_start -= elapsed
    clock.experiment_start -= elapsed
    for epoch in range(start_epoch, start_epoch if early_stopped else epochs):
        stopped_epoch = epoch
        model.train()
        train_losses = []
        for batch in loaders_pack["loaders"]["train"]:
            batch = _move_batch(batch, device)
            packed = assemble_batch_payload(batch, config, **day)
            if not history and not train_losses and config.get("input_type") == "all_sp_c":
                def check_projection(layer, inputs):
                    features = inputs[0]
                    if not torch.equal(features[..., :6], batch["x"]) or features.shape[-1] != layer.in_features:
                        raise ReimplementationError("six observed channels did not reach input_proj intact")
                    logger.log(dict(stage="input_proj", sample_index=batch["sample_index"].tolist(),
                                    input_shape=list(batch["x"].shape), target_shape=list(batch["y"].shape),
                                    projected_from=list(features.shape), weight_shape=list(layer.weight.shape),
                                    features_sha256=sha256_numpy(features.detach().cpu().numpy())))

                with model.input_proj.register_forward_pre_hook(check_projection):
                    pred = model(packed["history"].to(device), **model_kwargs_from_payload(packed, device))
            else:
                pred = model(packed["history"].to(device), **model_kwargs_from_payload(packed, device))
            if pred.shape != batch["y"].shape:
                raise ReimplementationError("prediction/target shape mismatch")
            loss = criterion(pred, batch["y_raw"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad = config.get("clip_grad", None)
            if clip_grad not in (None, False, 0, 0.0) or bool(config.get("clip_grad_norm", False)):
                max_norm = float(
                    clip_grad if clip_grad not in (None, False, 0, 0.0) else config.get("max_grad_norm", 5.0)
                )
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        if scheduler is not None:
            scheduler.step()
        model.eval()
        def validation_predict(batch):
            packed = assemble_batch_payload(batch, config, **day)
            return model(packed["history"].to(device), **model_kwargs_from_payload(packed, device))
        val_sampling = evaluate_sampling_predictor(
            loaders_pack["loaders"]["validation"], validation_predict,
            mean_y=loss_scale(data_info["mean_y_full"]), std_y=loss_scale(data_info["std_y_full"]), device=device,
        )
        val_mae = val_sampling["metrics"]["mae"]
        val_huber = float(np.mean([
            float(criterion(torch.from_numpy(p["y_pred_normalized"]).to(device),
                            torch.from_numpy(p["y_raw"]).to(device)).detach().cpu())
            for p in val_sampling["sampling_predictions"].values()
        ]))
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_mae": val_mae, **sampling_history(val_sampling["sampling_metrics"]),
                "val_huber": val_huber,
            }
        )
        improved = val_mae < best_mae
        if improved:
            best_mae = val_mae
            best_epoch = epoch
            best_hash = parameter_sha256(model)
            wait = 0
        else:
            wait += 1
        state = checkpoint_payload(epoch)
        save_checkpoint(rate_dir / "last_checkpoint.pt", state)
        if improved:
            save_checkpoint(rate_dir / "best_checkpoint.pt", state)
        del state
        atomic_write_json(rate_dir / "training_history.json", history)
        logger.log(
            {
                "stage": "train_epoch",
                "model_name": "staeformer",
                "penetration_rate": tag,
                "epoch": epoch,
                "train_loss": history[-1]["train_loss"],
                "validation_mae_raw_all": val_mae,
                "validation_huber_delta_1": val_huber,
            }
        )
        if wait >= early_stop:
            early_stopped = True
            break
    clock.mark_train_end()
    atomic_write_json(rate_dir / "training_history.json", history)
    if not history:
        raise ReimplementationError("STAEformer training produced no epochs")
    hist_best = min(history, key=lambda row: float(row["val_mae"]))
    ckpt = reload_best_checkpoint(model, rate_dir / "best_checkpoint.pt", device)
    if int(ckpt["epoch"]) != int(hist_best["epoch"]):
        raise ReimplementationError(
            f"best checkpoint epoch {ckpt['epoch']} != history min-val epoch {hist_best['epoch']}"
        )
    best_epoch = int(ckpt["epoch"])
    if parameter_sha256(model) != best_hash:
        raise ReimplementationError("reloaded parameters differ from the selected weights")
    mean_y = loss_scale(data_info["mean_y_full"])
    std_y = loss_scale(data_info["std_y_full"])
    n_his = int(config.get("in_steps", config.get("n_his", 12)))
    counts = data_info["sample_counts"]
    model.eval()

    def _predict(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        packed = assemble_batch_payload(batch, config, **day)
        return model(packed["history"].to(device), **model_kwargs_from_payload(packed, device))

    logger.log({"stage": "validating", "model_name": "staeformer", "penetration_rate": tag, "status": "ok"})
    val_eval = evaluate_loader(
        loaders_pack["loaders"]["validation"],
        _predict,
        mean_y=mean_y,
        std_y=std_y,
        device=device,
        output_dir=rate_dir,
        split="validation",
        expected_count=int(counts["validation"]),
        n_his=n_his,
    )
    logger.log({"stage": "testing", "model_name": "staeformer", "penetration_rate": tag, "status": "ok"})
    test_eval = evaluate_loader(
        loaders_pack["loaders"]["test"],
        _predict,
        mean_y=mean_y,
        std_y=std_y,
        device=device,
        output_dir=rate_dir,
        split="test",
        expected_count=int(counts["test"]),
        n_his=n_his,
    )
    output_check = assert_official_rate_outputs(
        rate_dir,
        expected_test_count=int(counts["test"]),
        expected_val_count=int(counts["validation"]),
        n_his=n_his,
    )
    clock.mark_experiment_end()
    metadata = build_run_metadata(
        model="staeformer",
        penetration=tag,
        seed=seed,
        train_sampling_seed=int(config.get("train_sampling_seed", 42)),
        device=device,
        parameter_count=param_count,
        training_loss="huber_delta_1_raw",
        optimizer="Adam",
        initial_lr=float(config["learning_rate"]),
        scheduler="MultiStepLR_[15,30,50]_gamma_0.1",
        max_epochs=epochs,
        epochs_executed=len(history),
        best_epoch=best_epoch,
        best_metric=float(best_mae),
        early_stopping=True,
        early_stopping_patience=early_stop,
        selection_metric="mean_validation_mae",
        clock=clock,
        extra={
            "init_parameter_sha256": init_hash,
            "best_parameter_sha256": best_hash,
            "best_checkpoint_sha256": sha256_file(rate_dir / "best_checkpoint.pt"),
            "code_version": CODE_VERSION,
            "data_file_sha256": train_hash,
            "normalization_sha256": data_info["normalization_sha256"],
            "checkpoint_monitor": "mean_validation_mae",
            "early_stopped": early_stopped,
            "early_stopping_stop_rule": "wait_ge_patience",
            "weight_decay": float(config.get("weight_decay", 5e-4)),
            "huber_delta": float(config.get("huber_delta", 1.0)),
        },
    )
    output_check = finalize_completed_rate(
        rate_dir,
        metadata=metadata,
        history=history,
        expected_test_count=int(counts["test"]),
        expected_val_count=int(counts["validation"]),
        n_his=n_his,
        history_metric_key="val_mae",
        history_rule="lt",
    )
    result = {
        "status": "completed",
        "rate": tag,
        "best_epoch": best_epoch,
        "best_metric": float(best_mae),
        "early_stopped": early_stopped,
        "epochs": stopped_epoch + 1,
        "total_epochs": len(history),
        "epochs_executed": len(history),
        "early_stop": early_stop,
        "parameter_count": param_count,
        "init_parameter_sha256": init_hash,
        "init_reset_seed": seed,
        "validation_mae_raw": float(val_eval["metrics"]["mae"]),
        "validation_rmse_raw": float(val_eval["metrics"]["rmse"]),
        "validation_mape_nonzero": float(val_eval["metrics"]["mape_nonzero"]),
        "validation_wape": float(val_eval["metrics"]["wape"]),
        "test_mae_raw": float(test_eval["metrics"]["mae"]),
        "test_rmse_raw": float(test_eval["metrics"]["rmse"]),
        "test_mape_nonzero": float(test_eval["metrics"]["mape_nonzero"]),
        "test_wape": float(test_eval["metrics"]["wape"]),
        "did_not_use_test_for_selection": True,
        "checkpoint_monitor": "mean_validation_mae",
        "target_mode": "last-observed-step",
        "train_wall_time_sec": metadata["train_wall_time_sec"],
        "average_epoch_time_sec": metadata["average_epoch_time_sec"],
        "output_check": output_check,
    }
    logger.log(
        {
            "stage": "completed",
            "model_name": "staeformer",
            "penetration_rate": tag,
            "status": "ok",
            "best_epoch": best_epoch,
            "test_mae_raw": result["test_mae_raw"],
        }
    )
    print(
        (
            f"[staeformer] stage=rate_completed rate={tag} best_epoch={best_epoch} "
            f"val_mae={result['validation_mae_raw']:.6f} test_mae={result['test_mae_raw']:.6f}"
        ),
        flush=True,
    )
    return result


def run_all_rates(
    config: Mapping[str, Any],
    *,
    data_root: Path,
    output_root: Path,
    data_info: Mapping[str, Any],
    logger: JsonlLogger,
    resume_path: Path | None = None,
) -> dict[str, Any]:
    summaries = []
    rates = assert_official_rates(config["rates"])
    for rate in rates:
        try:
            summary = run_single_rate(
                config,
                rate=rate,
                data_root=data_root,
                output_root=output_root,
                data_info=data_info,
                logger=logger,
                resume_path=resume_path,
            )
            if str(summary.get("status")) != "completed":
                raise ReimplementationError(f"{summary.get('rate')} did not complete official test evaluation")
        except Exception as exc:
            mark_rate_failed(
                sampling_rate_dir(output_root, config, rate),
                reason=str(exc),
            )
            raise
        summaries.append(summary)
        upsert_overall_summary(output_root / "overall_summary.json", summaries)
    return {"rates": summaries}
