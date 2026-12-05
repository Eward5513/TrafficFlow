"""Training evidence for single-axis week and road identity pretraining.

Lookup counts, calendar checks, and row statistics are written under the run's
``monitoring/identity`` directory. Clustering and frozen replacement stay in
the post-training audit; this module only records what the training step sees.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from MSTT.config import ALL_SP_C_CHANNELS
from MSTT.data.dataset import time_features
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.atomic_io import atomic_write_json

IDENTITY_DIR = "monitoring/identity"
NEAR_ZERO_GRAD = 1e-12
ZERO_UPDATE = 1e-8
VALUE_PREFIXES = ("embedding.value_mlps", "embedding.auxiliary_gate")
IDENTITY_TABLE_INTERVAL = 10
HISTORY_UNIT = {
    "week": "week_slot_history_token_lookups_per_epoch (rows are the 2016 week slots)",
    "road": "road_row_history_token_lookups_per_epoch (every road, every history step, every window)",
}


def identity_active(model) -> bool:
    axis = str(getattr(getattr(model, "config", None), "pretrain_id_axis", "none"))
    return axis in {"week", "road", "staged_nid_tid", "road_week"}


def joint_active(model) -> bool:
    return str(getattr(getattr(model, "config", None), "pretrain_id_axis", "none")) == "road_week"


def staged_active(model) -> bool:
    return str(getattr(getattr(model, "config", None), "pretrain_id_axis", "none")) == "staged_nid_tid"


def identity_root(run_dir: Path) -> Path:
    return Path(run_dir) / IDENTITY_DIR


def save_identity_initialization(model, run_dir: Path) -> dict[str, Any]:
    """Record the construction-time table before a resume load replaces it."""
    if not identity_active(model):
        return {"enabled": False}
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.save_initialization(model, run_dir)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.save_initialization(model, run_dir)
    root = identity_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "tables" / "init.npy"
    embedding = model.embedding
    built = embedding.identity_parameter().detach().cpu().numpy().astype(np.float32, copy=False)
    shared_hash = shared_parameter_sha256(model)
    identity_hash = _array_sha256(built)
    wrote = False
    if table_path.is_file():
        saved = np.load(table_path)
        matches_table = saved.shape == built.shape and np.array_equal(saved, built)
    else:
        _atomic_npy(table_path, built)
        wrote = True
        matches_table = True
    payload = {
        "axis": embedding.identity_axis,
        "module": embedding.identity_module_name(),
        "shape": [int(built.shape[0]), int(built.shape[1])],
        "init": "trunc_normal_std_0.02_isolated_cpu_generator",
        "init_seed": int(embedding.identity_init_seed),
        "wrote_init": wrote,
        "construction_matches_saved_table": bool(matches_table),
        "table_sha256": identity_hash,
        "shared_parameter_sha256": shared_hash,
        "trainable_parameters": int(model.parameter_count()),
        "concat": embedding.identity_report(),
        "spectrum": centered_spectrum(built),
    }
    atomic_write_json(root / "identity_init.json", payload)
    if not matches_table:
        raise ReimplementationError(
            f"{table_path} does not match this process's identity initialization; "
            "refusing to mix two initial tables in one run directory"
        )
    return payload


def prepare_identity_support(run, model) -> dict[str, Any]:
    """Calendar, node order, and per-row support from the training split already in memory."""
    if not identity_active(model):
        return {"enabled": False}
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.prepare_support(run, model)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.prepare_support(run, model)
    dataset = run.datasets["train"]
    manifest = json.loads((Path(dataset.data_root) / "split_manifest.json").read_text(encoding="utf-8"))
    days = [str(day) for day in manifest["train"]]
    per_day = _read_day_index(dataset, days)
    _check_calendar(dataset, days, per_day, steps_per_day=int(model.config.steps_per_day))
    node_ids = [str(item) for item in run.graph_info["node_ids"]]
    _check_nodes(run, model, dataset, node_ids)
    slots = _week_slots(dataset, int(model.config.steps_per_day))
    report = _support_arrays(run, dataset, days, per_day, slots, node_ids, model.embedding.identity_axis)
    root = identity_root(run.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    _atomic_npy(root / "week_slots_per_window.npy", slots.astype(np.int64))
    atomic_write_json(root / "support_summary.json", report)
    return report


def assert_first_identity_batch(run, model, batch, optimizer, loss_value: float) -> None:
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.assert_first_batch(run, model, batch, optimizer, loss_value)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.assert_first_batch(run, model, batch, optimizer, loss_value)
    embedding = model.embedding
    if not math.isfinite(float(loss_value)):
        raise ReimplementationError(f"identity first batch loss is not finite: {loss_value}")
    parameter = embedding.identity_parameter()
    if parameter.grad is None or not torch.isfinite(parameter.grad).all():
        raise ReimplementationError("identity table gradient is missing or non-finite on the first batch")
    decay = [
        float(group["weight_decay"])
        for group in optimizer.param_groups
        for item in group["params"]
        if item is parameter
    ]
    if not decay:
        raise ReimplementationError("identity table is not an AdamW parameter")
    if float(run.config["weight_decay"]) not in decay:
        raise ReimplementationError(
            f"identity table weight decay {decay} != configured {run.config['weight_decay']}"
        )
    gradient = parameter.grad.detach()
    hit = embedding.last_hit_mask
    if hit is None or int(hit.shape[0]) != int(gradient.shape[0]):
        raise ReimplementationError("first-batch identity hit mask does not match the table")
    hit = hit.to(device=gradient.device)
    if not bool(hit.any()):
        raise ReimplementationError("first batch did not look up any identity row")
    if float(gradient[hit].abs().sum()) <= 0.0:
        raise ReimplementationError("looked-up identity rows received an all-zero gradient")
    unhit_max = None
    if embedding.identity_axis == "week" and bool((~hit).any()):
        unhit_max = float(gradient[~hit].abs().max())
        if unhit_max != 0.0:
            raise ReimplementationError(f"week rows absent from the first batch have gradient {unhit_max}")
        tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
        expected = dow * int(model.config.steps_per_day) + tod
        if embedding.last_slots is None or not torch.equal(embedding.last_slots, expected):
            raise ReimplementationError("week lookup is not day_of_week * steps_per_day + time_of_day")
        if int(batch["x"].shape[1]) != 12:
            raise ReimplementationError("identity pretraining reads 12 history steps")
    if int(batch["x"].shape[2]) != int(model.config.num_nodes):
        raise ReimplementationError("first batch node axis differs from the identity table")
    shape = embedding.last_output_shape
    if shape is None or int(shape[-1]) != int(model.config.d_model):
        raise ReimplementationError(f"identity backbone input {shape} != d_model {model.config.d_model}")
    payload = {
        "loss": float(loss_value),
        "finite_loss": True,
        "axis": embedding.identity_axis,
        "module": embedding.identity_module_name(),
        "in_optimizer_decay_group": True,
        "weight_decay": decay,
        "hit_rows": int(hit.sum()),
        "unhit_rows": int((~hit).sum()),
        "hit_grad_abs_sum": float(gradient[hit].abs().sum()),
        "unhit_grad_abs_max": unhit_max,
        "output_shape": list(shape),
        "node_axis": int(batch["x"].shape[2]),
        "batch": int(batch["x"].shape[0]),
    }
    atomic_write_json(identity_root(run.run_dir) / "first_batch.json", payload)
    print(
        f"[MSTT] identity_first_batch axis={embedding.identity_axis} loss={float(loss_value):.5f} "
        f"hit_rows={payload['hit_rows']} hit_grad_abs_sum={payload['hit_grad_abs_sum']:.3e}",
        flush=True,
    )


def capture_identity_preclip(model, optimizer=None) -> dict[str, Any]:
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.capture_preclip(model)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.capture_preclip(model, optimizer)
    embedding = model.embedding
    parameter = embedding.identity_parameter()
    gradient = parameter.grad.detach().float()
    hit = embedding.last_hit_mask.detach().to(device=gradient.device).bool()
    return {
        "hit": hit.cpu(),
        "preclip_row": gradient.norm(dim=1).cpu(),
        "weight": parameter.detach().float().cpu(),
        "value_weights": _prefixed_weights(model, VALUE_PREFIXES),
        "value_preclip": _prefixed_grad_norm(model, VALUE_PREFIXES),
        "id_preclip": float(gradient.norm()),
    }


def note_identity_postclip(snapshot: dict[str, Any], model) -> None:
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.note_postclip(snapshot, model)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.note_postclip(snapshot, model)
    gradient = model.embedding.identity_parameter().grad.detach().float()
    snapshot["postclip_row"] = gradient.norm(dim=1).cpu()
    snapshot["value_postclip"] = _prefixed_grad_norm(model, VALUE_PREFIXES)
    snapshot["id_postclip"] = float(gradient.norm())


def record_identity_update(run, model, snapshot: Mapping[str, Any], *, epoch: int, step_index: int, skipped: bool) -> None:
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.record_update(run, model, snapshot, epoch=epoch, step_index=step_index, skipped=skipped)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.record_update(run, model, snapshot, epoch=epoch, step_index=step_index, skipped=skipped)
    parameter = model.embedding.identity_parameter()
    updated = parameter.detach().float().cpu()
    delta = updated - snapshot["weight"]
    row_update = delta.norm(dim=1)
    hit = snapshot["hit"].bool()
    preclip = snapshot["preclip_row"]
    postclip = snapshot["postclip_row"]
    value_update = _weight_delta_norm(model, snapshot["value_weights"])
    payload = {
        "epoch": int(epoch),
        "epoch_no": int(epoch) + 1,
        "step_index": int(step_index),
        "skipped": bool(skipped),
        "sample_interval": int(run.config.get("monitor_update_sample_interval", 25)),
        "axis": model.embedding.identity_axis,
        "hit_rows": int(hit.sum()),
        "unhit_rows": int((~hit).sum()),
        "all_rows_in_forward": bool(hit.all()),
        "id_preclip_norm": float(snapshot["id_preclip"]),
        "id_postclip_norm": float(snapshot["id_postclip"]),
        "id_update_norm": float(delta.norm()),
        "value_preclip_norm": snapshot["value_preclip"],
        "value_postclip_norm": snapshot["value_postclip"],
        "value_update_norm": value_update,
        "hit": _row_group(preclip, postclip, row_update, snapshot["weight"].norm(dim=1), hit),
        "unhit": _row_group(preclip, postclip, row_update, snapshot["weight"].norm(dim=1), ~hit),
        "unhit_note": "movement of rows this batch did not look up is weight decay or Adam momentum, not this batch's supervision",
        "near_zero_grad_threshold": NEAR_ZERO_GRAD,
    }
    path = identity_root(run.run_dir) / "update_samples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def flush_identity_epoch(run, model, epoch: int) -> None:
    """Add this epoch's lookups to the running total and reconcile with the support file.

    The expected total is `epoch_no * per-epoch support` on the model's own identity axis.
    A shape difference is recorded and raised; nothing is truncated or broadcast.
    """
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.flush_epoch(run, model, epoch)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.flush_epoch(run, model, epoch)
    pulled = model.embedding.pull_lookup_counts()
    if pulled is None:
        raise ReimplementationError(f"identity epoch {epoch} produced no lookup counts")
    root = identity_root(run.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    axis = str(model.embedding.identity_axis)
    rows = int(model.embedding.identity_parameter().shape[0])
    history = pulled["history"].numpy().astype(np.int64)
    target = None if pulled["target"] is None else pulled["target"].numpy().astype(np.int64)
    cumulative_path = root / "lookup_cumulative.npz"
    if cumulative_path.is_file():
        previous = np.load(cumulative_path)
        if tuple(previous["history"].shape) != tuple(history.shape):
            raise ReimplementationError(
                f"{cumulative_path} history {previous['history'].shape} != this epoch's lookup counts {history.shape}"
            )
        history = previous["history"] + history
        if target is not None and "target" in previous.files:
            target = previous["target"] + target
    arrays = {"history": history}
    if target is not None:
        arrays["target"] = target
    _atomic_npz(cumulative_path, **arrays)
    epoch_no = int(epoch) + 1
    report: dict[str, Any] = {
        "epoch": int(epoch),
        "epoch_no": epoch_no,
        "identity_axis": axis,
        "identity_rows": rows,
        "count_unit": HISTORY_UNIT[axis],
        "actual_cumulative_shape": list(history.shape),
        "expected_cumulative_shape": None,
        "target_counted": target is not None,
        "max_abs_gap_vs_support": None,
        "status": "no_support_file",
    }
    support_path = root / "support_counts.npz"
    failure = None
    if support_path.is_file():
        support = np.load(support_path)
        support_axis = str(support["identity_axis"]) if "identity_axis" in support.files else None
        expected = support["history_hits"].astype(np.int64) * epoch_no
        report["expected_cumulative_shape"] = list(expected.shape)
        report["support_identity_axis"] = support_axis
        if support_axis is not None and support_axis != axis:
            failure = f"support file is for axis {support_axis!r}, the model uses {axis!r}"
        elif tuple(expected.shape) != tuple(history.shape) or int(history.shape[0]) != rows:
            failure = (
                f"{axis} lookup counts have shape {tuple(history.shape)}, support expects "
                f"{tuple(expected.shape)}, identity table has {rows} rows"
            )
        else:
            gap = int(np.max(np.abs(history - expected)))
            if target is not None:
                if "target_hits" not in support.files:
                    failure = "model counts target lookups but the support file has no target_hits"
                else:
                    wanted = support["target_hits"].astype(np.int64) * epoch_no
                    if tuple(wanted.shape) != tuple(target.shape):
                        failure = f"target counts {tuple(target.shape)} != support {tuple(wanted.shape)}"
                    else:
                        gap = max(gap, int(np.max(np.abs(target - wanted))))
            elif "target_hits" in support.files and axis != "week":
                failure = f"{axis} support carries target_hits that the model does not count"
            report["max_abs_gap_vs_support"] = gap
            report["status"] = "ok" if gap == 0 else "mismatch"
            if gap != 0 and failure is None:
                failure = f"{axis} identity lookup counts differ from the training-split support by {gap}"
        if failure is not None:
            report["status"] = "failed"
            report["failure"] = failure
    atomic_write_json(root / "lookup_epoch.json", report)
    with (root / "lookup_epoch_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False) + "\n")
    if failure is not None:
        raise ReimplementationError(f"identity epoch {epoch}: {failure}")
    epochs = {int(item) for item in run.config.get("monitor_mechanism_epochs", [1, 5, 20, 50, 100])}
    if epoch_no in epochs or epoch_no % IDENTITY_TABLE_INTERVAL == 0:
        save_identity_table(model, run.run_dir, f"epoch_{epoch_no:04d}")


def save_identity_selected_tables(run, model, epoch: int, *, inflow: bool, loss: bool) -> None:
    if staged_active(model):
        from MSTT import staged_identity

        return staged_identity.save_selected_tables(run, model, epoch, inflow=inflow, loss=loss)
    if joint_active(model):
        from MSTT import joint_identity

        return joint_identity.save_selected_tables(run, model, epoch, inflow=inflow, loss=loss)
    if inflow:
        save_identity_table(model, run.run_dir, "best_by_inflow", epoch=epoch)
    if loss:
        save_identity_table(model, run.run_dir, "best_by_loss", epoch=epoch)


def save_identity_table(model, run_dir: Path, stem: str, *, epoch: int | None = None) -> None:
    root = identity_root(run_dir)
    table = model.embedding.identity_parameter().detach().cpu().numpy().astype(np.float32, copy=False)
    path = root / "tables" / f"{stem}.npy"
    _atomic_npy(path, table)
    init = np.load(root / "tables" / "init.npy")
    delta = table.astype(np.float64) - init.astype(np.float64)
    distance = np.linalg.norm(delta, axis=1)
    magnitude = np.linalg.norm(table.astype(np.float64), axis=1)
    payload = {
        "stem": stem,
        "epoch": None if epoch is None else int(epoch),
        "table_sha256": _array_sha256(table),
        "rows": int(table.shape[0]),
        "displacement_p05": float(np.quantile(distance, 0.05)),
        "displacement_p50": float(np.quantile(distance, 0.50)),
        "displacement_p95": float(np.quantile(distance, 0.95)),
        "row_norm_p05": float(np.quantile(magnitude, 0.05)),
        "row_norm_p50": float(np.quantile(magnitude, 0.50)),
        "row_norm_p95": float(np.quantile(magnitude, 0.95)),
        "zero_update_fraction": float(np.mean(distance <= ZERO_UPDATE)),
        "zero_update_rows": int(np.sum(distance <= ZERO_UPDATE)),
        "zero_update_threshold": ZERO_UPDATE,
        "spectrum": centered_spectrum(table),
        "init_spectrum": centered_spectrum(init),
    }
    atomic_write_json(root / "tables" / f"{stem}.json", payload)


def shared_parameter_sha256(model) -> str:
    identity_name = model.embedding.identity_module_name() + ".weight"
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name == identity_name or not parameter.requires_grad:
            continue
        array = np.ascontiguousarray(parameter.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def centered_spectrum(matrix: np.ndarray) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = np.square(singular)
    total = float(energy.sum())
    shares = energy / total if total else np.zeros_like(energy)
    positive = shares[shares > 0]
    effective = float(np.exp(-(positive * np.log(positive)).sum())) if positive.size else 0.0
    cumulative = np.cumsum(shares) if shares.size else np.zeros(0)
    explained = {}
    for rank in (1, 2, 4, 8):
        if cumulative.size == 0:
            explained[f"pc{rank}"] = 0.0
        else:
            explained[f"pc{rank}"] = float(cumulative[min(rank, cumulative.size) - 1])
    return {
        "centered": True,
        "effective_rank": effective,
        "singular_values": [float(item) for item in singular],
        "explained_variance": explained,
        "mean_row_l2_from_init_not_included": True,
    }


def verify_identity_pair(week_path: Path, road_path: Path, baseline_path: Path) -> dict[str, Any]:
    """CPU construction check used before any GPU job is launched."""
    from reimplementation.common.utils.reproducibility import seed_everything

    seed_everything(42)
    week_config, week = _build_configured(week_path)
    seed_everything(42)
    road_config, road = _build_configured(road_path)
    nodes = int(week_config["num_nodes"])
    if int(road_config["num_nodes"]) != nodes:
        raise RuntimeError("week and road configs name different node counts")
    week_names = {name: parameter.detach() for name, parameter in week.named_parameters()}
    road_names = {name: parameter.detach() for name, parameter in road.named_parameters()}
    shared = sorted((set(week_names) - {"embedding.week_embedding.weight"}) & (set(road_names) - {"embedding.node_embedding.weight"}))
    mismatched = []
    for name in shared:
        if week_names[name].shape != road_names[name].shape or not torch.equal(week_names[name], road_names[name]):
            mismatched.append(name)
    if mismatched:
        raise RuntimeError(f"shared initialization differs: {mismatched[:8]}")
    week_only = sorted(set(week_names) - set(road_names))
    road_only = sorted(set(road_names) - set(week_names))
    if week_only != ["embedding.week_embedding.weight"] or road_only != ["embedding.node_embedding.weight"]:
        raise RuntimeError(f"unexpected parameter names week={week_only} road={road_only}")
    difference = int(week.parameter_count()) - int(road.parameter_count())
    expected = (7 * int(week_config["steps_per_day"]) - nodes) * 16
    if difference != expected:
        raise RuntimeError(f"parameter difference {difference} != {expected}")
    ffn_hidden = int(week_config["ffn_hidden_dim"])
    if int(road_config["ffn_hidden_dim"]) != ffn_hidden:
        raise RuntimeError(
            f"week ffn_hidden_dim {ffn_hidden} != road ffn_hidden_dim {road_config['ffn_hidden_dim']}"
        )
    _assert_built(week, axis="week", nodes=nodes, ffn_hidden=ffn_hidden)
    _assert_built(road, axis="road", nodes=nodes, ffn_hidden=ffn_hidden)
    _assert_synthetic_batch(week, nodes, axis="week")
    _assert_synthetic_batch(road, nodes, axis="road")
    _, baseline = _build_configured(baseline_path)
    baseline_summary = baseline.embedding_summary()
    if baseline.parameter_count() != 699_136:
        raise RuntimeError(f"legacy Adaptive32 parameter count changed to {baseline.parameter_count()}")
    if baseline_summary["concat_order"] != ["value", "node", "tod", "dow", "adaptive"]:
        raise RuntimeError(f"legacy concat order changed: {baseline_summary['concat_order']}")
    return {
        "nodes": nodes,
        "week_parameters": int(week.parameter_count()),
        "road_parameters": int(road.parameter_count()),
        "parameter_difference": difference,
        "expected_difference": expected,
        "shared_parameters": len(shared),
        "shared_init": "bitwise_equal_after_isolated_identity_rng",
        "week_table": list(week.embedding.week_embedding.weight.shape),
        "road_table": list(road.embedding.node_embedding.weight.shape),
        "week_concat": week.embedding_summary()["concat_order"],
        "road_concat": road.embedding_summary()["concat_order"],
        "ffn_hidden_dim": ffn_hidden,
        "ffn_parameters": 3 * int(week_config["d_model"]) * ffn_hidden,
        "week_architecture": _width_report(week),
        "road_architecture": _width_report(road),
        "legacy_adaptive32_parameters": int(baseline.parameter_count()),
        "init_seed": 42,
        "init_method": "trunc_normal_std_0.02_isolated_cpu_generator",
    }


def _build_configured(path: Path):
    from MSTT.config import load_config, task_spec, validate_config
    from MSTT.model.graph import build_spatial_graph
    from MSTT.model.mstt import MSTT
    from MSTT.trainer import model_config

    config = load_config(Path(path))
    validate_config(config)
    task = task_spec("AllSpC2All")
    built = model_config(config, task)
    nodes = int(config["num_nodes"])
    adjacency = np.zeros((nodes, nodes), dtype=np.uint8)
    graph = build_spatial_graph(adjacency, "bidirectional")
    model = MSTT(built, graph, target_mean=np.ones(4, dtype=np.float32), target_std=np.ones(4, dtype=np.float32))
    return config, model


def _assert_built(model, *, axis: str, nodes: int, ffn_hidden: int) -> None:
    """`ffn_hidden` is the width in the resolved config; FFN64 and FFN96 runs both pass."""
    report = _width_report(model)
    d_model = int(model.config.d_model)
    if report["ffn"] != [d_model, int(ffn_hidden), int(ffn_hidden), d_model] or report["head"] != [576, 4] or report["projection"] != [52, 32, 4]:
        raise RuntimeError(f"{axis} widths {report}")
    if report["heads"] != [4, 12, 4, 12] or report["d_model"] != 48:
        raise RuntimeError(f"{axis} attention {report}")
    if model.adaptive is not None or model.io_gate is not None or model.inflow_statistics is not None:
        raise RuntimeError(f"{axis} built a disabled module")
    names = [name for name, _parameter in model.named_parameters()]
    if any("tod_embedding" in name or "dow_embedding" in name or name.startswith("adaptive") for name in names):
        raise RuntimeError(f"{axis} still has a disabled table: {names}")
    summary = model.embedding_summary()
    if summary["concat_order"] != ["value", axis]:
        raise RuntimeError(f"{axis} concat {summary['concat_order']}")
    if axis == "week" and (model.embedding.node_embedding is not None or int(model.embedding.week_embedding.num_embeddings) != 7 * 288):
        raise RuntimeError("week table is not the 2016-row week slot table")
    if axis == "road" and (model.embedding.week_embedding is not None or int(model.embedding.node_embedding.num_embeddings) != nodes):
        raise RuntimeError("road table does not match the configured node count")


def _assert_synthetic_batch(model, nodes: int, *, axis: str) -> None:
    torch.manual_seed(0)
    model.train()
    values = torch.randn(1, 12, nodes, 6)
    tod = torch.arange(12).view(1, 12)
    dow = torch.zeros(1, 12, dtype=torch.long)
    output = model(values, tod, dow)
    if tuple(output.shape) != (1, nodes, 4) or not torch.isfinite(output).all():
        raise RuntimeError(f"{axis} synthetic output {tuple(output.shape)}")
    output.sum().backward()
    gradient = model.embedding.identity_parameter().grad
    hit = model.embedding.last_hit_mask
    if gradient is None or hit is None or float(gradient[hit].abs().sum()) <= 0.0:
        raise RuntimeError(f"{axis} synthetic lookup did not receive gradient")
    if axis == "week" and float(gradient[~hit].abs().max()) != 0.0:
        raise RuntimeError("synthetic unhit week rows received gradient")
    model.zero_grad(set_to_none=True)


def _width_report(model) -> dict[str, Any]:
    ffn = model.blocks[0].ffn
    first, last = model.projection.mlp[0], model.projection.mlp[-1]
    return {
        "d_model": int(model.config.d_model),
        "ffn": [int(ffn.w_gate.in_features), int(ffn.w_gate.out_features), int(ffn.w_out.in_features), int(ffn.w_out.out_features)],
        "head": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
        "projection": [int(first.in_features), int(first.out_features), int(last.out_features)],
        "heads": [
            int(model.blocks[0].temporal.num_heads), int(model.blocks[0].temporal.head_dim),
            int(model.blocks[0].spatial.num_heads), int(model.blocks[0].spatial.head_dim),
        ],
    }


def _read_day_index(dataset, days: list[str]) -> list[dict[str, Any]]:
    rows = []
    for day in days:
        path = Path(dataset.data_root) / dataset.rate / "train" / day / f"{dataset.input_type}.npz"
        with np.load(path, mmap_mode="r") as payload:
            rows.append({
                "date": day,
                "weekday": int(datetime.strptime(day, "%Y_%m_%d").weekday()),
                "day_index": np.array(payload["day_index"], copy=True),
                "window_start_slot": np.array(payload["window_start_slot"], copy=True),
                "target_slot": np.array(payload["target_slot"], copy=True),
            })
    stacked_index = np.concatenate([row["day_index"] for row in rows])
    stacked_start = np.concatenate([row["window_start_slot"] for row in rows])
    if not np.array_equal(stacked_index, dataset.day_index) or not np.array_equal(stacked_start, dataset.window_start_slot):
        raise ReimplementationError("training windows are not concatenated in split-manifest date order")
    return rows


def _check_calendar(dataset, days, per_day, *, steps_per_day: int) -> None:
    if int(steps_per_day) != 288:
        raise ReimplementationError(f"week identity expects 288 steps per day, got {steps_per_day}")
    if len(days) != 20:
        raise ReimplementationError(f"training split has {len(days)} days, the protocol uses 20")
    example = None
    monday = sunday = None
    for row in per_day:
        if int(row["window_start_slot"].shape[0]) != 277:
            raise ReimplementationError(f"{row['date']} has {row['window_start_slot'].shape[0]} windows, expected 277")
        if not np.all(row["day_index"] == row["weekday"]):
            raise ReimplementationError(f"{row['date']} day_index is not Python weekday Monday=0")
        if not np.array_equal(row["target_slot"], row["window_start_slot"] + 11):
            raise ReimplementationError(f"{row['date']} target is not the 12th history step")
        if int(row["window_start_slot"][0]) != 0 or int(row["target_slot"][-1]) != 287:
            raise ReimplementationError(f"{row['date']} does not cover slots 0 through 287")
        if len(np.unique(row["window_start_slot"])) != int(row["window_start_slot"].shape[0]):
            raise ReimplementationError(f"{row['date']} repeats a window start")
        if example is None:
            picked = int(np.flatnonzero(row["window_start_slot"] == 100)[0])
            example = (row["date"], int(row["window_start_slot"][picked]), row["weekday"])
        if row["weekday"] == 0 and monday is None:
            monday = row["date"]
        if row["weekday"] == 6 and sunday is None:
            sunday = row["date"]
    if monday is None or sunday is None or example is None:
        raise ReimplementationError("training days do not include both a Monday and a Sunday")
    dataset._identity_calendar = {
        "monday_date": monday,
        "monday_slot0_week_slot": 0,
        "sunday_date": sunday,
        "sunday_slot287_week_slot": 6 * 288 + 287,
        "example_date": example[0],
        "example_window_start": example[1],
        "example_week_slots": [example[2] * 288 + example[1] + offset for offset in range(12)],
        "encoding": "python_weekday_monday_0 plus each history step's own time of day",
    }


def _check_nodes(run, model, dataset, node_ids: list[str]) -> None:
    if len(node_ids) != int(model.config.num_nodes) or int(dataset.x.shape[2]) != len(node_ids):
        raise ReimplementationError(
            f"node counts config={model.config.num_nodes} graph={len(node_ids)} windows={dataset.x.shape[2]}"
        )
    path = Path(run.package["node_mapping"])
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if "edge_id" not in rows[0] or "node_index" not in rows[0]:
        raise ReimplementationError(f"{path} has no node_index and edge_id columns")
    indexes = [int(row["node_index"]) for row in rows]
    edges = [str(row["edge_id"]) for row in rows]
    if indexes != list(range(len(rows))) or edges != node_ids:
        raise ReimplementationError("node_mapping.csv is not the zero-based graph order")
    if len(rows) != 1406:
        raise ReimplementationError(
            f"node mapping has {len(rows)} data rows; refusing to invent or drop a row to force 1406"
        )


def identity_history_support(axis: str, week_history: np.ndarray, *, n_nodes: int, history_steps: int) -> np.ndarray:
    """Per-row lookup counts that `flush_identity_epoch` compares with the training counter.

    Week rows follow the 2016 week slots. Road rows are looked up on every node at
    every history step, so each of the `n_nodes` rows has the same count.
    """
    if axis == "week":
        return np.asarray(week_history, dtype=np.int64)
    if axis == "road":
        return np.full(int(n_nodes), int(history_steps), dtype=np.int64)
    raise ValueError(f"identity axis must be week or road, got {axis!r}")


def _week_slots(dataset, steps_per_day: int) -> np.ndarray:
    starts = np.asarray(dataset.window_start_slot, dtype=np.int64)
    weekday = np.asarray(dataset.day_index, dtype=np.int64) % 7
    offsets = np.arange(12, dtype=np.int64)
    slots = weekday[:, None] * int(steps_per_day) + starts[:, None] + offsets[None, :]
    if int(slots.min()) < 0 or int(slots.max()) >= 7 * int(steps_per_day):
        raise ReimplementationError(f"week slots leave 0..{7 * int(steps_per_day) - 1}")
    return slots


def _support_arrays(run, dataset, days, per_day, slots, node_ids, axis: str, root: Path | None = None) -> dict[str, Any]:
    history = np.bincount(slots.reshape(-1), minlength=7 * 288).astype(np.int64)
    target = np.bincount(slots[:, -1], minlength=7 * 288).astype(np.int64)
    lookup_history = identity_history_support(
        axis, history, n_nodes=len(node_ids), history_steps=int(slots.size),
    )
    dates = [set() for _ in range(7 * 288)]
    offset = 0
    for row in per_day:
        count = int(row["window_start_slot"].shape[0])
        for slot in np.unique(slots[offset:offset + count]):
            dates[int(slot)].add(row["date"])
        offset += count
    date_counts = np.asarray([len(item) for item in dates], dtype=np.int64)
    inflow = np.asarray(dataset.x_raw[..., 0], dtype=np.float64)
    observed = np.asarray(dataset.x_raw[..., ALL_SP_C_CHANNELS.index("speed_observation_count")], dtype=np.float64)
    truth = np.asarray(dataset.y_raw[:, 0, :, 0], dtype=np.float64)
    root = identity_root(run.run_dir) if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = int(lookup_history.shape[0])
    expected_rows = 7 * 288 if axis == "week" else len(node_ids)
    if rows != expected_rows:
        raise ReimplementationError(f"{axis} support has {rows} rows, the identity table has {expected_rows}")
    inflow_steps = (inflow > 0).sum(axis=(0, 1)).astype(np.int64)
    inflow_targets = (inflow[:, -1] > 0).sum(axis=0).astype(np.int64)
    speed_steps = (observed > 0).sum(axis=(0, 1)).astype(np.int64)
    speed_targets = (observed[:, -1] > 0).sum(axis=0).astype(np.int64)
    road_mean = truth.mean(axis=0).astype(np.float64)
    payload = {
        "identity_axis": np.asarray(axis),
        "identity_rows": np.asarray(rows, dtype=np.int64),
        # Lookups per epoch on the axis the model actually uses.
        "history_hits": lookup_history,
        # Road data statistics (training split). They are not lookup counts.
        "road_nonzero_inflow_steps": inflow_steps,
        "road_nonzero_inflow_targets": inflow_targets,
        "road_positive_speed_count_steps": speed_steps,
        "road_positive_speed_count_targets": speed_targets,
        "road_target_inflow_mean": road_mean,
        "nonzero_inflow_steps": inflow_steps,
        "nonzero_inflow_targets": inflow_targets,
        "positive_speed_count_steps": speed_steps,
        "positive_speed_count_targets": speed_targets,
    }
    if axis == "week":
        payload.update(
            target_hits=target,
            train_dates=date_counts,
            week_history_hits=history,
            week_target_hits=target,
            week_train_dates=date_counts,
        )
    else:
        payload.update(road_history_hits=lookup_history)
    _atomic_npz(root / "support_counts.npz", **payload)
    _write_curve(root, dataset, days, per_day, truth)
    _write_nodes(root, node_ids)
    positive = history[history > 0]
    low_cut = float(np.quantile(positive, 0.05)) if positive.size else 0.0
    calendar = dataset._identity_calendar
    _write_support_csv(
        root / "support_rows.csv",
        axis=axis,
        history=history,
        history_lookup=lookup_history,
        target=target,
        dates=date_counts,
        low_cut=low_cut,
        node_ids=node_ids,
        inflow_steps=inflow_steps,
        speed_steps=speed_steps,
        inflow_targets=inflow_targets,
        speed_targets=speed_targets,
        windows=int(slots.shape[0]),
    )
    summary: dict[str, Any] = {
        "axis": axis,
        "identity_axis": axis,
        "identity_rows": rows,
        "history_unit": HISTORY_UNIT[axis],
        "history_steps_per_window": int(slots.shape[1]),
        "windows": int(slots.shape[0]),
        "windows_per_day": 277,
        "train_days": len(days),
        "history_hits_min": int(lookup_history.min()),
        "history_hits_max": int(lookup_history.max()),
        "history_hits_total": int(lookup_history.sum()),
        "history_hit_rows": int(np.count_nonzero(lookup_history)),
        "history_unhit_rows": int(np.count_nonzero(lookup_history == 0)),
        "calendar": calendar,
        "channels": {
            "nonzero_inflow": "x_raw inflow > 0",
            "valid_speed_count": "x_raw speed_observation_count > 0",
            "truth_curve": "y_raw target inflow, one window per date and slot",
        },
    }
    if axis == "week":
        summary.update({
            "target_unhit_rows": int(np.count_nonzero(target == 0)),
            "low_history_threshold": low_cut,
            "low_history_rows": int(np.count_nonzero((history > 0) & (history <= low_cut))),
        })
    else:
        summary.update({
            "history_hits_per_road_per_epoch": int(lookup_history[0]),
            "target_counted": False,
            "road_zero_inflow_roads": int(np.count_nonzero(inflow_steps == 0)),
            "road_zero_speed_count_roads": int(np.count_nonzero(speed_steps == 0)),
            "note": "road rows are looked up at every history step; week-slot coverage is not a road support",
        })
    return summary


def _write_curve(root: Path, dataset, days, per_day, truth: np.ndarray) -> None:
    network = truth.sum(axis=1)
    curve = np.full((len(days), 288), np.nan, dtype=np.float64)
    offset = 0
    for index, row in enumerate(per_day):
        count = int(row["window_start_slot"].shape[0])
        curve[index, dataset.target_slot[offset:offset + count]] = network[offset:offset + count]
        offset += count
    _atomic_npy(root / "train_network_inflow_by_date.npy", curve.astype(np.float32))
    (root / "train_dates.txt").write_text("\n".join(days) + "\n", encoding="utf-8")


def _write_nodes(root: Path, node_ids: list[str]) -> None:
    path = root / "nodes.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["node_index", "edge_id"])
        writer.writeheader()
        for index, edge_id in enumerate(node_ids):
            writer.writerow({"node_index": index, "edge_id": edge_id})


def _write_support_csv(path, *, axis, history, history_lookup, target, dates, low_cut, node_ids, inflow_steps, speed_steps, inflow_targets, speed_targets, windows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        if axis == "week":
            writer = csv.DictWriter(
                handle,
                fieldnames=["row", "week_slot", "history_hits_per_epoch", "target_hits_per_epoch", "train_dates", "unhit", "never_target", "low_support"],
            )
            writer.writeheader()
            for row in range(int(history.shape[0])):
                writer.writerow({
                    "row": row,
                    "week_slot": row,
                    "history_hits_per_epoch": int(history[row]),
                    "target_hits_per_epoch": int(target[row]),
                    "train_dates": int(dates[row]),
                    "unhit": int(history[row] == 0),
                    "never_target": int(target[row] == 0),
                    "low_support": int(0 < history[row] <= low_cut),
                })
            return
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "row", "edge_id", "windows", "history_steps", "history_hits_per_epoch", "nonzero_inflow_steps", "nonzero_inflow_targets",
                "positive_speed_count_steps", "positive_speed_count_targets", "zero_inflow", "zero_speed_count",
            ],
        )
        writer.writeheader()
        for row, edge_id in enumerate(node_ids):
            writer.writerow({
                "row": row,
                "edge_id": edge_id,
                "windows": int(windows),
                "history_steps": int(windows) * 12,
                "history_hits_per_epoch": int(history_lookup[row]),
                "nonzero_inflow_steps": int(inflow_steps[row]),
                "nonzero_inflow_targets": int(inflow_targets[row]),
                "positive_speed_count_steps": int(speed_steps[row]),
                "positive_speed_count_targets": int(speed_targets[row]),
                "zero_inflow": int(inflow_steps[row] == 0),
                "zero_speed_count": int(speed_steps[row] == 0),
            })


def _row_group(preclip, postclip, update, weight_norm, mask) -> dict[str, Any] | None:
    mask = mask.bool()
    if not bool(mask.any()):
        return None
    chosen_weight = weight_norm[mask]
    chosen_update = update[mask]
    return {
        "rows": int(mask.sum()),
        "preclip_norm": float(preclip[mask].norm()) if preclip is not None else None,
        "postclip_norm": float(postclip[mask].norm()),
        "update_norm": float(chosen_update.norm()),
        "relative_update": float(chosen_update.norm() / (chosen_weight.norm() + 1e-12)),
        "near_zero_grad_fraction": float(torch.mean((preclip[mask] < NEAR_ZERO_GRAD).float())),
    }


def _prefixed_grad_norm(model, prefixes: tuple[str, ...]) -> float | None:
    squares = []
    for name, parameter in model.named_parameters():
        if not name.startswith(prefixes):
            continue
        if parameter.grad is None:
            return None
        squares.append(torch.sum(parameter.grad.detach().float() ** 2))
    if not squares:
        return None
    return float(torch.sqrt(torch.stack(squares).sum()))


def _prefixed_weights(model, prefixes: tuple[str, ...]) -> list[tuple[str, torch.Tensor]]:
    return [
        (name, parameter.detach().float().cpu().clone())
        for name, parameter in model.named_parameters()
        if name.startswith(prefixes)
    ]


def _weight_delta_norm(model, saved: list[tuple[str, torch.Tensor]]) -> float | None:
    if not saved:
        return None
    current = dict(model.named_parameters())
    squares = []
    for name, before in saved:
        delta = current[name].detach().float().cpu() - before
        squares.append(float(torch.sum(delta ** 2)))
    return float(math.sqrt(sum(squares)))


def _array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(tuple(values.shape)).encode())
    digest.update(str(values.dtype).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp.npy"
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp.npz"
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)
