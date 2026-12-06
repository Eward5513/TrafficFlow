"""Lightweight checks for the independent NID32 layout ``Value32 | NID32 | fixed zero 32``.

``fixed_zero_tail_dim=32`` means the backbone input is the 64-d base (four-state Value32 from the speed/count gate
and the one learnable road table ``embedding.node_embedding.weight[N, 32]``) after one base dropout, followed by 32
constant zeros built in ``MSTT._embed_shared``. The tail has no parameter and no optimizer state. This module only
observes: it never changes a gradient, the optimizer, an RNG, or checkpoint selection. It is the whole monitoring of
this group (``monitor_enabled=false`` keeps the heavy per-batch monitor off):

- ``structure.json``: segments, table shape, parameter counts, the absence of TOD, DOW, adaptive and tail parameters;
- ``first_batch.json``: first formal batch NID gradient norm (pre- and post-clip), the NID displacement after the first
  optimizer step, and the largest absolute value of the zero segment at the input of the first T block;
- ``final.json``: SHA256 of the final NID table and the zero-segment maximum seen on the last probe.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.atomic_io import atomic_write_json

ROOT_NAME = "monitoring/nid_zero_tail"
TABLE_KEY = "embedding.node_embedding.weight"


def active(model) -> bool:
    return int(getattr(getattr(model, "config", None), "fixed_zero_tail_dim", 0) or 0) > 0


def root(run_dir: Path) -> Path:
    return Path(run_dir) / ROOT_NAME


def _table(model) -> torch.nn.Parameter:
    return model.embedding.node_embedding.weight


def _sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(np.ascontiguousarray(tensor.detach().float().cpu().numpy()).tobytes()).hexdigest()


def describe_structure(model, run_dir: Path) -> dict[str, Any]:
    tail = int(model.config.fixed_zero_tail_dim)
    table = _table(model)
    nodes = int(model.config.num_nodes)
    if tuple(table.shape) != (nodes, 32) or tail != 32 or int(model.config.d_model) != 96:
        raise ReimplementationError(f"NID32 layout is {tuple(table.shape)} tail={tail} d_model={model.config.d_model}")
    names = [name for name, _ in model.named_parameters()]
    forbidden = [name for name in names if any(key in name for key in ("tod_embedding", "dow_embedding", "week_embedding", "adaptive", "zero_tail"))]
    if forbidden:
        raise ReimplementationError(f"NID32 has identity parameters other than the road table: {forbidden}")
    if model.adaptive is not None or model.embedding.tod_embedding is not None or model.embedding.dow_embedding is not None:
        raise ReimplementationError("NID32 must not build adaptive, TOD or DOW modules")
    total = int(sum(item.numel() for item in model.parameters()))
    init_path = root(run_dir) / "tables" / "init.npy"
    built = table.detach().cpu().numpy().astype(np.float32, copy=False)
    if init_path.is_file():
        saved = np.load(init_path)
        if saved.shape != built.shape or not np.array_equal(saved, built):
            raise ReimplementationError(f"{init_path} differs from this process's NID initialization")
    else:
        init_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(init_path, built)
    payload = {
        "init_table": "tables/init.npy (float32 [N, 32], C order)", "init_table_sha256": hashlib.sha256(np.ascontiguousarray(built).tobytes()).hexdigest(),
        "layout": "Value32 | NID32 | fixed_zero32",
        "segments": {"value": [0, 32], "nid": [32, 64], "fixed_zero": [64, 96]},
        "d_model": int(model.config.d_model), "ffn_hidden_dim": int(model.config.ffn_hidden_dim),
        "nid_table_key": TABLE_KEY, "nid_table_shape": [int(item) for item in table.shape],
        "nid_table_parameters": int(table.numel()),
        "zero_tail_parameters": 0, "zero_tail_optimizer_state": "none (a constant torch.zeros_like, not a Parameter)",
        "total_parameters": total,
        "identity_parameters": {"road_nid": int(table.numel()), "tod": 0, "dow": 0, "tow": 0, "road_tod": 0, "adaptive": 0},
        "initialization": "nn.init.trunc_normal_(std=0.02) from the global generator, model seed; independent of A and of any NID16 checkpoint",
        "concat_widths": model.embedding_summary()["concat_widths"],
    }
    atomic_write_json(root(run_dir) / "structure.json", payload)
    state = {"armed": False, "tail_max": None, "first": None, "hook": None}

    def pre_hook(_module, args):
        if state["armed"]:
            hidden = args[0]
            state["tail_max"] = float(hidden[..., 64:96].detach().abs().max())
            state["armed"] = False
            state["input_shape"] = [int(item) for item in hidden.shape]

    state["hook"] = model.blocks[0].register_forward_pre_hook(pre_hook)
    model._nzt = state
    print(
        "[MSTT] nid32 structure segments=value[0:32) nid[32:64) fixed_zero[64:96) "
        f"nid_table={payload['nid_table_shape']} nid_params={payload['nid_table_parameters']} total={total} "
        f"adaptive/tod/dow=none",
        flush=True,
    )
    return payload


def arm(model) -> None:
    """Record the zero segment at the input of the first T block on the next forward."""
    model._nzt["armed"] = True


def assert_first_batch(run, model, optimizer, loss_value: float) -> None:
    """After the first backward, before clipping."""
    state = model._nzt
    table = _table(model)
    if not math.isfinite(float(loss_value)):
        raise ReimplementationError(f"nid32 first batch loss is not finite: {loss_value}")
    if table.grad is None or tuple(table.grad.shape) != tuple(table.shape):
        raise ReimplementationError("nid32 table has no gradient of its own shape on the first batch")
    if state["tail_max"] is None:
        raise ReimplementationError("nid32 zero segment was not observed on the first forward")
    if state["tail_max"] != 0.0:
        raise ReimplementationError(f"nid32 zero segment is not zero at the T-block input: max |x| = {state['tail_max']}")
    grad = table.grad.detach().float()
    pre = float(grad.norm())
    if not math.isfinite(pre) or pre <= 0.0:
        raise ReimplementationError(f"nid32 table gradient norm is {pre}")
    group = next(item for item in optimizer.param_groups if any(p is table for p in item["params"]))
    state["first"] = {
        "before": table.detach().clone(), "grad_norm_pre": pre,
        "lr": float(group["lr"]), "weight_decay": float(group["weight_decay"]),
        "rows_with_gradient": int((grad.abs().sum(dim=1) > 0).sum()),
    }
    payload = {
        "loss": float(loss_value), "table_shape": list(table.shape), "table_parameters": int(table.numel()),
        "in_optimizer": True, "weight_decay": float(group["weight_decay"]), "lr_first_step": float(group["lr"]),
        "nid_grad_norm_pre_clip": pre, "rows_with_gradient": state["first"]["rows_with_gradient"],
        "zero_segment_max_abs_at_first_T_input": state["tail_max"],
        "t_block_input_shape": state.get("input_shape"),
        "zero_segment_slice": [64, 96],
    }
    atomic_write_json(root(run.run_dir) / "first_batch.json", payload)
    print(
        f"[MSTT] nid32 first_batch loss={float(loss_value):.5f} nid_table={list(table.shape)} "
        f"grad_norm={pre:.6g} rows_with_grad={payload['rows_with_gradient']} zero_segment_max_abs={state['tail_max']}",
        flush=True,
    )


def note_postclip(model) -> None:
    state = model._nzt
    first = state.get("first")
    if first is not None and "grad_norm_post" not in first:
        first["grad_norm_post"] = float(_table(model).grad.detach().float().norm())


def record_first_update(run, model, *, skipped: bool) -> None:
    state = model._nzt
    first = state.get("first")
    if first is None or first.get("done"):
        return
    table = _table(model)
    delta = (table.detach() - first["before"]).float()
    moved = float(delta.norm())
    path = root(run.run_dir) / "first_batch.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.update({
        "nid_grad_norm_post_clip": first.get("grad_norm_post"),
        "nid_displacement_norm_after_first_step": moved,
        "nid_displacement_max_abs": float(delta.abs().max()),
        "nid_displacement_relative_to_init_norm": moved / max(float(first["before"].float().norm()), 1e-30),
        "optimizer_step_skipped": bool(skipped),
    })
    if not skipped and moved <= 0.0:
        raise ReimplementationError("nid32 table did not move on the first optimizer step")
    atomic_write_json(path, payload)
    first["done"] = True
    print(f"[MSTT] nid32 first_update displacement_norm={moved:.6g} skipped={bool(skipped)}", flush=True)


@torch.no_grad()
def verify_final(run, model, run_dir: Path) -> dict[str, Any]:
    state = model._nzt
    state["armed"] = True
    was_training = model.training
    model.eval()
    batch = next(iter(run.loaders["validation"])) if hasattr(run, "loaders") and "validation" in getattr(run, "loaders", {}) else None
    tail = None
    if batch is not None:
        from MSTT.data.dataset import time_features

        x = batch["x"].to(run.device)
        tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
        model._encode(x, tod.to(run.device), dow.to(run.device))
        tail = state["tail_max"]
    model.train(was_training)
    state["armed"] = False
    payload = {
        "nid_table_sha256": _sha256(_table(model)),
        "zero_segment_max_abs_on_final_probe": tail,
        "probe": None if batch is None else "first validation batch, eval mode, final weights",
    }
    if tail is not None and tail != 0.0:
        raise ReimplementationError(f"nid32 zero segment is not zero at the end of training: {tail}")
    atomic_write_json(root(run_dir) / "final.json", payload)
    return payload
