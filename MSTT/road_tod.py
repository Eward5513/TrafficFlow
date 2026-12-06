"""Training evidence for the free road x time-of-day Adaptive32 table (``road_tod``).

The table is ``model.adaptive.adaptive_embedding`` with shape ``[288, N, 32]``
(``adaptive_embedding_index_mode=road_tod``): one vector per road and five-minute slot of the day, shared by every
date, weekday and window position. This module only records what the training step sees; it never changes a
gradient, the optimizer, an RNG, or checkpoint selection. The only whole-table copy is the construction-time
``tables/init.npy`` (1.55e7 floats = 49.7 MiB), reused for displacement statistics; per-epoch statistics reduce on
the GPU in the table's own layout without cloning it, and per-step tracking reads a fixed set of (slot, road) cells.

Everything is written under ``<run_dir>/monitoring/road_tod``:

- ``structure.json``, ``init.json``, ``tables/init.npy``: layout, parameter counts, RNG, bound, SHA256;
- ``support_counts.npz``, ``support_summary.json``: training-split support per slot (windows x 12 history lookups,
  target hits, independent dates, nonzero observation share), exact counts from the in-memory training windows;
- ``first_batch.json``: first formal batch assertions and the first optimizer displacement of hit rows;
- ``lookup_epoch_log.jsonl``: per-epoch row hits reconciled against the support in three units
  (window x history tokens, independent real 5-minute slices per date, optimizer steps);
- ``table_epoch_stats.jsonl``, ``cells/epoch_XXXX.npy``: exact whole-table statistics (RMS, row-norm and
  displacement quantiles) and the trajectory of a fixed stratified sample of (slot, road) cells (sampled);
- ``update_samples.jsonl``: gradient, clipping and measured AdamW displacement of those cells on sampled steps;
- ``selected_tables.jsonl``, ``final.json``: SHA256 of the table at each selected checkpoint and the closing check.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from MSTT.data.dataset import time_features
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.atomic_io import atomic_write_json

ROOT_NAME = "monitoring/road_tod"
CELL_SEED = 20261206
CELL_TIMES = tuple(range(0, 288, 12)) + (287,)
CELL_ROADS = 64
STEPS_PER_DAY = 288
SLOTS = STEPS_PER_DAY


def active(model) -> bool:
    adaptive = getattr(model, "adaptive", None)
    return adaptive is not None and getattr(adaptive, "index_mode", "relative_position") == "road_tod"


def rdt_root(run_dir: Path) -> Path:
    return Path(run_dir) / ROOT_NAME


def _table(model) -> torch.nn.Parameter:
    return model.adaptive.adaptive_embedding


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _tensor_sha256(tensor: torch.Tensor, chunk_rows: int = 128) -> str:
    """SHA256 of the float32 table in C order, streamed in row blocks (no full CPU copy)."""
    digest = hashlib.sha256()
    for start in range(0, int(tensor.shape[0]), chunk_rows):
        block = tensor[start:start + chunk_rows].detach().float().contiguous().cpu().numpy()
        digest.update(block.tobytes())
    return digest.hexdigest()


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)


def _append(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def shared_parameter_sha256(model) -> str:
    """Hash of every trainable parameter except the road x time-of-day table."""
    name = "adaptive.adaptive_embedding"
    digest = hashlib.sha256()
    for key, parameter in model.named_parameters():
        if key == name:
            continue
        array = np.ascontiguousarray(parameter.detach().cpu().numpy())
        digest.update(key.encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def module_parameter_counts(model) -> dict[str, int]:
    counts: dict[str, int] = {}
    for key, parameter in model.named_parameters():
        parts = key.split(".")
        group = ".".join(parts[:2]) if parts[0] in {"embedding", "blocks"} else parts[0]
        if key.startswith("embedding."):
            group = ".".join(parts[:2])
        counts[group] = counts.get(group, 0) + int(parameter.numel())
    counts["total"] = int(sum(item.numel() for item in model.parameters()))
    return counts


# ------------------------------------------------------------------ construction
def describe_structure(model, run_dir: Path) -> dict[str, Any]:
    table = _table(model)
    expected = (SLOTS, int(model.config.num_nodes), int(model.adaptive.d_model))
    if tuple(table.shape) != expected:
        raise ReimplementationError(f"road_tod table has shape {tuple(table.shape)}, expected {expected}")
    counts = module_parameter_counts(model)
    old_rows = int(model.config.input_window) * int(model.config.num_nodes) * int(model.adaptive.d_model)
    payload = {
        "index_mode": "road_tod",
        "table_shape": list(table.shape),
        "table_parameters": int(table.numel()),
        "relative_position_table_parameters": old_rows,
        "parameter_ratio_vs_relative_position": int(table.numel()) / old_rows,
        "physical_layout": "[slot, road, width] C-contiguous; slot 0 = 00:00, 287 = 23:55, shared by every date and weekday",
        "logical_axis_order": ["slot = time_of_day of the history step", "road (r_graph node order)", "width 32"],
        "gather": "index_select(0, tod.reshape(-1)).reshape(B, T, N, 32), then concat after Value32|NID16|TOD16",
        "parameter_ratio_vs_road_dow_tod_week_table": int(table.numel()) / (7 * STEPS_PER_DAY * int(table.shape[1]) * int(table.shape[2])),
        "identity_segments": {"value": [0, 32], "nid": [32, 48], "tod": [48, 64], "road_tod": [64, 96]},
        "explicit_dow_parameters": 0,
        "table_fp32_mib": table.numel() * 4 / 2 ** 20,
        "weights_grad_adamw_two_moments_gib": table.numel() * 4 * 4 / 2 ** 30,
        "module_parameters": counts,
        "total_parameters": counts["total"],
        "trainable_parameters": int(model.parameter_count()),
        "initialization": dict(model.adaptive.init_info),
        "concat_widths": model.embedding_summary()["concat_widths"],
    }
    atomic_write_json(rdt_root(run_dir) / "structure.json", payload)
    print(
        "[MSTT] road_tod structure segments=value[0:32) nid[32:48) tod[48:64) road_tod[64:96) table="
        f"{list(table.shape)} params={payload['table_parameters']} total={counts['total']} "
        f"modules={json.dumps({k: v for k, v in counts.items() if k != 'total'})}",
        flush=True,
    )
    return payload


def save_initialization(model, run_dir: Path) -> dict[str, Any]:
    """Record the construction-time table before a resume load replaces it."""
    root = rdt_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "tables" / "init.npy"
    built = _table(model).detach().cpu().numpy().astype(np.float32, copy=False)
    wrote = False
    if table_path.is_file():
        saved = np.load(table_path, mmap_mode="r")
        matches = saved.shape == built.shape and bool(np.array_equal(saved, built))
    else:
        _atomic_npy(table_path, built)
        wrote = True
        matches = True
    info = dict(model.adaptive.init_info)
    payload = {
        "table_sha256": _array_sha256(built),
        "shape": list(built.shape),
        "rms": float(np.sqrt(np.mean(np.square(built, dtype=np.float64)))),
        "mean": float(built.mean(dtype=np.float64)),
        "min": float(built.min()),
        "max": float(built.max()),
        "initialization": info,
        "wrote_init": wrote,
        "construction_matches_saved_table": bool(matches),
        "shared_parameter_sha256": shared_parameter_sha256(model),
        "locator": "tables/init.npy (float32, C order); regenerate with the recorded seed and bound",
    }
    atomic_write_json(root / "init.json", payload)
    if not matches:
        raise ReimplementationError(
            f"{table_path} does not match this process's table initialization; refusing to mix two initial tables"
        )
    return payload


# ------------------------------------------------------------------ support
def _date_counts_target(per_day: list[Mapping[str, Any]]) -> np.ndarray:
    counts = np.zeros(SLOTS, dtype=np.int64)
    for row in per_day:
        counts[np.unique(np.asarray(row["target_slot"], dtype=np.int64))] += 1
    return counts


def prepare_support(run, model) -> dict[str, Any]:
    """Calendar, node order and per-slot support from the training split already in memory (exact counts)."""
    from MSTT.identity_runtime import _atomic_npz, _check_calendar, _check_nodes, _read_day_index

    dataset = run.datasets["train"]
    manifest = json.loads((Path(dataset.data_root) / "split_manifest.json").read_text(encoding="utf-8"))
    days = [str(day) for day in manifest["train"]]
    per_day = _read_day_index(dataset, days)
    _check_calendar(dataset, days, per_day, steps_per_day=int(model.config.steps_per_day))
    node_ids = [str(item) for item in run.graph_info["node_ids"]]
    _check_nodes(run, model, dataset, node_ids)
    starts = np.asarray(dataset.window_start_slot, dtype=np.int64)
    slots = starts[:, None] + np.arange(int(model.config.input_window), dtype=np.int64)[None, :]  # [windows, 12]
    if int(slots.min()) < 0 or int(slots.max()) >= SLOTS:
        raise ReimplementationError(f"road_tod slots leave 0..{SLOTS - 1}")
    root = rdt_root(run.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    history = np.bincount(slots.reshape(-1), minlength=SLOTS).astype(np.int64)
    target = np.bincount(slots[:, -1], minlength=SLOTS).astype(np.int64)
    dates = np.zeros(SLOTS, dtype=np.int64)  # independent training dates that cover each slot as a history step
    offset = 0
    for row in per_day:
        count = int(row["window_start_slot"].shape[0])
        dates[np.unique(slots[offset:offset + count])] += 1
        offset += count
    if offset != int(slots.shape[0]):
        raise ReimplementationError("training windows do not match the per-day index")
    target_dates = _date_counts_target(per_day)
    inflow = np.asarray(dataset.x_raw[..., 0])
    nonzero_roads = (inflow > 0).sum(axis=2).astype(np.float64)  # [windows, 12]
    nonzero = np.bincount(slots.reshape(-1), weights=nonzero_roads.reshape(-1), minlength=SLOTS)
    nonzero_share = np.divide(nonzero, history.astype(np.float64) * int(model.config.num_nodes),
                              out=np.zeros(SLOTS), where=history > 0)
    truth = np.asarray(dataset.y_raw[:, 0, :, 0], dtype=np.float64)
    road_mean = truth.mean(axis=0)
    support = {
        "history_hits": history, "target_hits": target, "history_dates": dates, "target_dates": target_dates,
        "nonzero_inflow_share_by_slot": nonzero_share, "road_target_inflow_mean": road_mean,
        "windows": np.asarray(int(slots.shape[0]), dtype=np.int64),
        "history_steps_per_window": np.asarray(int(slots.shape[1]), dtype=np.int64),
    }
    _atomic_npz(root / "support_counts.npz", **support)
    steps = int(math.ceil(slots.shape[0] / int(run.config["batch_size"])))
    distinct = int(dates.sum())
    summary = {
        "identity_rows": SLOTS, "train_days": len(days),
        "units": {
            "window_history_tokens_per_epoch": int(slots.size),
            "windows_per_epoch": int(slots.shape[0]),
            "distinct_date_slot_slices_after_dedup": distinct,
            "window_hits_per_distinct_date_slot": float(slots.size) / max(distinct, 1),
            "optimizer_steps_per_epoch": steps,
            "history_hits_per_slot_min": int(history.min()), "history_hits_per_slot_max": int(history.max()),
            "independent_dates_per_slot_history_min": int(dates.min()),
            "independent_dates_per_slot_history_median": float(np.median(dates)),
            "independent_dates_per_slot_history_max": int(dates.max()),
            "independent_dates_per_slot_target_min": int(target_dates.min()),
            "independent_dates_per_slot_target_max": int(target_dates.max()),
            "weekday_dates": {str(d): int(sum(1 for row in per_day if row["weekday"] == d)) for d in range(7)},
        },
        "note": "a slot row is shared across all training weekdays; epochs and overlapping windows never raise the independent-date count",
    }
    atomic_write_json(root / "support_summary.json", summary)
    # fixed stratified cells
    order = np.argsort(road_mean, kind="stable")
    picks = np.unique(np.linspace(0, len(order) - 1, CELL_ROADS).round().astype(int))
    road_index = order[picks].astype(np.int64)
    slot_index = np.asarray(CELL_TIMES, dtype=np.int64)
    state = {
        "road_index": road_index.tolist(),
        "slot_index": slot_index.tolist(),
        "road_ids": [node_ids[int(i)] for i in road_index],
        "road_train_mean_inflow": road_mean[road_index].tolist(),
        "history_hits": history[slot_index].tolist(),
        "seed": CELL_SEED,
        "design": f"{len(road_index)} roads at train-mean-inflow quantiles x {len(slot_index)} slots of the day",
    }
    _atomic_npz(root / "cells.npz", road_index=road_index, slot_index=slot_index,
                road_train_mean_inflow=road_mean[road_index], history_hits=history[slot_index])
    (root / "cells.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    device = _table(model).device
    model._rdt = {
        "support": {key: value for key, value in support.items()},
        "roads": torch.as_tensor(road_index, device=device),
        "slots": torch.as_tensor(slot_index, device=device),
        "init": None,
        "epoch_steps": 0,
        "first": None,
        "history_support": torch.as_tensor(history, device="cpu"),
        "unhit_slots": torch.as_tensor(history == 0, device=device),
    }
    model._rdt["init"] = torch.from_numpy(np.load(root / "tables" / "init.npy")).to(device)
    model.adaptive.count_lookups = True
    return summary


def on_resume(run, model, start_epoch: int) -> None:
    """Drop epoch rows at or after the resume epoch so a rerun does not duplicate them."""
    root = rdt_root(run.run_dir)
    for name in ("lookup_epoch_log.jsonl", "table_epoch_stats.jsonl"):
        path = root / name
        if not path.is_file():
            continue
        kept = [line for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and int(json.loads(line)["epoch"]) < int(start_epoch)]
        path.write_text("".join(item + "\n" for item in kept), encoding="utf-8")
    cells = root / "cells"
    if cells.is_dir():
        for item in cells.glob("epoch_*.npy"):
            if int(item.stem.split("_")[1]) > int(start_epoch):
                item.unlink()


# ------------------------------------------------------------------ steps
def _group_for(optimizer, parameter) -> Mapping[str, Any]:
    for group in optimizer.param_groups:
        if any(item is parameter for item in group["params"]):
            return group
    raise ReimplementationError("road_tod table is not an optimizer parameter")


def _cells(model, tensor: torch.Tensor) -> torch.Tensor:
    state = model._rdt
    return tensor[state["slots"][:, None], state["roads"][None, :]]


def assert_first_batch(run, model, batch, optimizer, loss_value: float) -> None:
    table = _table(model)
    adaptive = model.adaptive
    if not math.isfinite(float(loss_value)):
        raise ReimplementationError(f"road_tod first batch loss is not finite: {loss_value}")
    if table.grad is None or tuple(table.grad.shape) != tuple(table.shape):
        raise ReimplementationError("road_tod table has no gradient of its own shape on the first batch")
    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    expected = tod
    if adaptive.last_slots is None or not torch.equal(adaptive.last_slots, expected):
        raise ReimplementationError("road_tod lookup is not the time of day of each history step")
    group = _group_for(optimizer, table)
    if float(group["weight_decay"]) != float(run.config["weight_decay"]):
        raise ReimplementationError(f"road_tod table weight decay {group['weight_decay']} != configured")
    grad = table.grad.detach()
    hit_slots = torch.unique(expected.reshape(-1))
    hit_mask = torch.zeros(SLOTS, dtype=torch.bool, device=grad.device)
    hit_mask[hit_slots] = True
    row_energy = grad.float().pow(2).sum(dim=(1, 2))
    if not torch.isfinite(row_energy).all():
        raise ReimplementationError("road_tod table gradient is non-finite")
    if float(row_energy[hit_mask].sum()) <= 0.0:
        raise ReimplementationError("hit road_tod slot rows received an all-zero gradient")
    unhit_max = float(row_energy[~hit_mask].max()) if bool((~hit_mask).any()) else 0.0
    if unhit_max != 0.0:
        raise ReimplementationError(f"road_tod slot rows absent from the first batch have gradient energy {unhit_max}")
    nonzero_roads = int((grad[hit_slots].float().pow(2).sum(dim=(0, 2)) > 0).sum())
    if nonzero_roads != int(model.config.num_nodes):
        raise ReimplementationError(f"only {nonzero_roads} of {model.config.num_nodes} roads have a gradient on hit rows")
    # channel RMS of the base embedding groups versus the new table (eval mode, no gradient, no RNG use)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        base = model.embedding(batch["x"], tod, dow)
    model.train(was_training)
    widths = model.embedding.widths
    pieces, cursor = {}, 0
    for name in ("value", "node", "tod", "dow"):
        width = int(widths.get(name, 0))
        if width:
            part = base[..., cursor:cursor + width].float()
            pieces[name] = float(part.pow(2).mean().sqrt())
            cursor += width
    new_rms = float(table.detach().float().pow(2).mean().sqrt())
    rows = hit_slots[:: max(1, int(hit_slots.numel()) // 16)][:16]
    sample_roads = torch.arange(0, int(table.shape[1]), max(1, int(table.shape[1]) // 8), device=table.device)[:8]
    chosen = (rows[:, None], sample_roads[None, :])
    model._rdt["first"] = {
        "rows": rows, "roads": sample_roads,
        "before": table.detach()[chosen].clone(),
        "grad": grad[chosen].clone(),
        "lr": float(group["lr"]), "weight_decay": float(group["weight_decay"]),
        "betas": [float(item) for item in group["betas"]], "eps": float(group["eps"]),
    }
    first = {
        "loss": float(loss_value),
        "finite_loss": True,
        "table_shape": list(table.shape),
        "in_optimizer_decay_group": True,
        "weight_decay": float(group["weight_decay"]),
        "batch": int(batch["x"].shape[0]),
        "history_lookups_in_batch": int(expected.numel()),
        "history_unique_slots": int(hit_slots.numel()),
        "target_lookups_in_batch": int(expected.shape[0]),
        "target_unique_slots": int(torch.unique(expected[:, -1]).numel()),
        "hit_rows": int(hit_mask.sum()),
        "unhit_rows": int((~hit_mask).sum()),
        "hit_grad_energy": float(row_energy[hit_mask].sum()),
        "unhit_grad_energy_max": unhit_max,
        "roads_with_gradient_on_hit_rows": nonzero_roads,
        "gathered_shape": [int(batch["x"].shape[0]), int(batch["x"].shape[1]), int(model.config.num_nodes), int(adaptive.d_model)],
        "channel_rms_eval_first_batch": {**pieces, "road_tod_table_init": new_rms},
        "slot_0000": 0,
        "slot_2355": SLOTS - 1,
        "dow_inputs_used_by_forward": False,
    }
    atomic_write_json(rdt_root(run.run_dir) / "first_batch.json", first)
    print(
        f"[MSTT] road_tod first_batch loss={float(loss_value):.5f} hit_rows={first['hit_rows']} "
        f"history_lookups={first['history_lookups_in_batch']} target_lookups={first['target_lookups_in_batch']} "
        f"channel_rms={json.dumps(first['channel_rms_eval_first_batch'])}",
        flush=True,
    )


def capture_preclip(model) -> dict[str, Any]:
    table = _table(model)
    grad = table.grad.detach()
    state = model._rdt
    cells_grad = _cells(model, grad).float()
    slots = model.adaptive.last_slots.reshape(-1)
    hit_cells = torch.isin(state["slots"], torch.unique(slots))
    return {
        "before": _cells(model, table.detach()).clone(),
        "pre_grad": cells_grad.clone(),
        "hit_slot": hit_cells,
        "table_grad_norm_pre": float(grad.float().norm()),
        "history_unique": int(torch.unique(slots).numel()),
    }


def note_postclip(snapshot: dict[str, Any], model) -> None:
    grad = _table(model).grad.detach()
    snapshot["post_grad"] = _cells(model, grad).float().clone()
    snapshot["table_grad_norm_post"] = float(grad.float().norm())


def record_update(run, model, optimizer, snapshot: Mapping[str, Any], *, epoch: int, step_index: int, skipped: bool) -> None:
    table = _table(model)
    state = model._rdt
    group = _group_for(optimizer, table)
    after = _cells(model, table.detach()).float()
    before = snapshot["before"].float()
    actual = after - before
    optimizer_state = optimizer.state.get(table, {})
    predicted_norm = None
    match = None
    if optimizer_state and "exp_avg" in optimizer_state and not skipped:
        step = float(optimizer_state["step"])
        beta1, beta2 = [float(item) for item in group["betas"]]
        m = _cells(model, optimizer_state["exp_avg"]).float()
        v = _cells(model, optimizer_state["exp_avg_sq"]).float()
        bias1, bias2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
        denom = v.sqrt() / math.sqrt(bias2) + float(group["eps"])
        predicted = -float(group["lr"]) * (float(group["weight_decay"]) * before + (m / bias1) / denom)
        predicted_norm = float(predicted.norm())
        match = float((predicted - actual).norm() / max(float(actual.norm()), 1e-30))
    hit = snapshot["hit_slot"]
    row = {
        "epoch": int(epoch), "epoch_no": int(epoch) + 1, "step_index": int(step_index), "skipped": bool(skipped),
        "lr": float(group["lr"]),
        "table_grad_norm_pre": snapshot["table_grad_norm_pre"],
        "table_grad_norm_post": snapshot["table_grad_norm_post"],
        "clip_scale": (snapshot["table_grad_norm_post"] / snapshot["table_grad_norm_pre"]) if snapshot["table_grad_norm_pre"] > 0 else None,
        "history_unique_slots_in_batch": snapshot["history_unique"],
        "cells": int(before.shape[0] * before.shape[1]),
        "cells_hit_slots": int(hit.sum()) * int(before.shape[1]),
        "cell_grad_norm_pre": float(snapshot["pre_grad"].norm()),
        "cell_grad_norm_post": float(snapshot["post_grad"].norm()),
        "cell_actual_move_norm": float(actual.norm()),
        "cell_predicted_adamw_move_norm": predicted_norm,
        "cell_predicted_vs_actual_relative_gap": match,
        "hit_cells_actual_move_norm": float(actual[hit].norm()) if bool(hit.any()) else None,
        "unhit_cells_actual_move_norm": float(actual[~hit].norm()) if bool((~hit).any()) else None,
        "unhit_note": "rows absent from this batch move through AdamW momentum and weight decay only",
    }
    _append(rdt_root(run.run_dir) / "update_samples.jsonl", row)
    first = state.get("first")
    if first is not None and not first.get("done"):
        chosen = (first["rows"][:, None], first["roads"][None, :])
        after_first = table.detach()[chosen]
        delta = (after_first - first["before"]).float()
        payload = json.loads((rdt_root(run.run_dir) / "first_batch.json").read_text(encoding="utf-8"))
        payload["first_step_selected_rows"] = {
            "rows": [int(item) for item in first["rows"].tolist()],
            "roads": [int(item) for item in first["roads"].tolist()],
            "actual_displacement_norm": float(delta.norm()),
            "grad_norm": float(first["grad"].float().norm()),
            "actual_displacement_nonzero": bool(float(delta.abs().max()) > 0.0),
            "predicted_adamw_move_norm": predicted_norm,
            "predicted_vs_actual_relative_gap": match,
        }
        if not skipped and not payload["first_step_selected_rows"]["actual_displacement_nonzero"]:
            raise ReimplementationError("road_tod table did not move on the first optimizer step")
        atomic_write_json(rdt_root(run.run_dir) / "first_batch.json", payload)
        first["done"] = True


# ------------------------------------------------------------------ epochs
def flush_epoch(run, model, epoch: int, optimizer=None) -> dict[str, Any]:
    state = model._rdt
    pulled = model.adaptive.pull_epoch_counts()
    root = rdt_root(run.run_dir)
    if pulled is None:
        raise ReimplementationError(f"road_tod epoch {epoch} produced no lookup counts")
    history = pulled["history"].numpy().astype(np.int64)
    target = pulled["target"].numpy().astype(np.int64)
    support = state["support"]
    gap_history = int(np.max(np.abs(history - support["history_hits"].astype(np.int64))))
    gap_target = int(np.max(np.abs(target - support["target_hits"].astype(np.int64))))
    unique = np.asarray(pulled["unique_slots_per_batch"], dtype=np.float64)
    hit_rows = int(np.count_nonzero(history))
    dates = support["history_dates"].astype(np.int64)
    report = {
        "epoch": int(epoch), "epoch_no": int(epoch) + 1,
        "status": "ok" if gap_history == 0 and gap_target == 0 else "mismatch",
        "max_abs_gap_history_vs_support": gap_history,
        "max_abs_gap_target_vs_support": gap_target,
        "unit_window_history_tokens": {
            "total": int(history.sum()), "per_hit_slot_min": int(history[history > 0].min()),
            "per_hit_slot_median": float(np.median(history[history > 0])), "per_hit_slot_max": int(history.max()),
            "hit_slots": hit_rows, "unhit_slots": int(SLOTS - hit_rows),
        },
        "unit_target_lookups": {
            "total": int(target.sum()), "hit_slots": int(np.count_nonzero(target)),
            "unhit_slots": int(SLOTS - np.count_nonzero(target)),
            "per_hit_slot_max": int(target.max()),
        },
        "unit_independent_dates": {
            "history_min": int(dates.min()), "history_median": float(np.median(dates[dates > 0])) if (dates > 0).any() else 0.0,
            "history_max": int(dates.max()),
            "target_min": int(support["target_dates"].min()), "target_max": int(support["target_dates"].max()),
            "distinct_date_slot_slices": int(dates.sum()),
            "note": "fixed by the 20 training dates; epochs and window overlap do not change it",
        },
        "unit_optimizer_steps": {
            "steps": int(unique.size),
            "unique_slots_per_batch_mean": float(unique.mean()) if unique.size else None,
            "unique_slots_per_batch_min": float(unique.min()) if unique.size else None,
            "unique_slots_per_batch_max": float(unique.max()) if unique.size else None,
        },
        "nonzero_inflow_share_of_hit_roads_weighted": float(
            (support["nonzero_inflow_share_by_slot"] * history).sum() / max(float(history.sum()), 1.0)
        ),
        "lookup_support_vs_supervision": "hit counts measure lookup support, not gradient strength; AdamW also moves unhit rows",
    }
    _append(root / "lookup_epoch_log.jsonl", report)
    atomic_write_json(root / "lookup_epoch.json", report)
    if report["status"] != "ok":
        print(f"[MSTT] road_tod epoch {epoch} lookup mismatch history={gap_history} target={gap_target}", flush=True)
    _table_stats(run, model, epoch, history)
    cells = _cells(model, _table(model).detach()).float().cpu().numpy()
    _atomic_npy(root / "cells" / f"epoch_{int(epoch) + 1:04d}.npy", cells.astype(np.float32))
    return report


@torch.no_grad()
def _table_stats(run, model, epoch: int, history: np.ndarray) -> None:
    table = _table(model).detach()
    init = model._rdt["init"]
    rows, roads, width = (int(item) for item in table.shape)
    row_norm = table.float().pow(2).sum(dim=-1).sqrt()  # [288, N]
    delta = (table.float() - init.float()).pow(2).sum(dim=-1).sqrt()
    probes = torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], device=table.device)

    def quantiles(values: torch.Tensor) -> list[float]:
        flat = values.reshape(-1).float()
        if flat.numel() > 16_000_000:
            flat = flat[:: int(math.ceil(flat.numel() / 16_000_000))]
        return [float(item) for item in torch.quantile(flat, probes).tolist()]

    hit_slots = torch.as_tensor(history > 0, device=table.device)
    unhit = ~hit_slots
    payload = {
        "epoch": int(epoch), "epoch_no": int(epoch) + 1,
        "element_rms": float(table.float().pow(2).mean().sqrt()),
        "element_mean": float(table.float().mean()),
        "init_rms": float(init.float().pow(2).mean().sqrt()),
        "row_norm_quantiles_p01_p05_p25_p50_p75_p95_p99": quantiles(row_norm),
        "displacement_row_norm_quantiles": quantiles(delta),
        "displacement_rms_per_element": float((table.float() - init.float()).pow(2).mean().sqrt()),
        "displacement_over_init_norm": float((table.float() - init.float()).norm() / max(float(init.float().norm()), 1e-30)),
        "displacement_hit_slots_mean_row_norm": float(delta[hit_slots].mean()) if bool(hit_slots.any()) else None,
        "displacement_unhit_slots_mean_row_norm": float(delta[unhit].mean()) if bool(unhit.any()) else None,
        "per_slot_mean_displacement_quantiles": quantiles(delta.mean(dim=1)),
        "per_road_mean_displacement_quantiles": quantiles(delta.mean(dim=0)),
        "rows_logical": rows * roads, "width": width,
    }
    _append(rdt_root(run.run_dir) / "table_epoch_stats.jsonl", payload)


def save_selected_tables(run, model, epoch: int, *, inflow: bool, loss: bool) -> None:
    """SHA256 of the table at each newly selected checkpoint (the table itself lives inside the checkpoint)."""
    digest = _tensor_sha256(_table(model))
    for flag, role in ((inflow, "best_by_inflow"), (loss, "best_by_loss")):
        if flag:
            _append(rdt_root(run.run_dir) / "selected_tables.jsonl",
                    {"epoch": int(epoch), "epoch_no": int(epoch) + 1, "role": role, "table_sha256": digest})


def verify_final(run, model, run_dir: Path) -> dict[str, Any]:
    root = rdt_root(run_dir)
    log = [json.loads(line) for line in (root / "lookup_epoch_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [row["epoch"] for row in log if row.get("status") != "ok"]
    sizes = {name: (Path(run_dir) / name).stat().st_size for name in
             ("last_checkpoint.pt", "best_checkpoint.pt", "best_by_loss_checkpoint.pt") if (Path(run_dir) / name).is_file()}
    payload = {
        "epochs_logged": len(log), "epochs_with_lookup_mismatch": bad,
        "reconciled": not bad, "checkpoint_bytes": sizes,
        "inflow_checkpoint_table_sha256": _tensor_sha256(_table(model)),
    }
    atomic_write_json(root / "final.json", payload)
    return payload
