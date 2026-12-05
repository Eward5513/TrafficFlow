"""Fixed-sample diagnostics of how the joint road_week model uses its NID and TOW tables.

Called once per epoch from ``joint_identity.after_epoch`` after the epoch's lookup reconciliation.
Every pass runs in eval mode on fixed windows (train windows for gradients, validation seed-42
windows for activations and hidden states), under ``fork_rng``, with the model's ``train()`` flag,
every ``.grad`` and every parameter left exactly as found. Diagnostics read the model; they never
call the optimizer or the scheduler and never touch the lookup counters (eval mode counts nothing).

Files (all under ``<run>/monitoring/identity/joint``; one row carries axis/stage, epoch, global_step,
run_id and the parameter hash of the model it describes):

* ``gradient_conflict.csv``  four-state gradient cosines per parameter group, norms, shares
* ``activation_epoch.csv``   Value/NID/TOW energy before and after dropout, gradient back to H0
* ``attention_contribution.csv``  Q/K/V linear contribution of each input group, per head
* ``attention_pattern.csv``  attention-distribution change when NID or TOW is replaced by its mean
* ``hidden_anova.csv``       road x real-time-of-day decomposition of hidden states per stage

Cadence: epochs 1-10 and every fifth epoch for the sample diagnostics; the hidden-state
decomposition on ``ANOVA_EPOCHS``. A failure of one component is recorded in
``diagnostic_errors.jsonl`` and does not stop the others or the training.
"""

from __future__ import annotations

import json
import math
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from MSTT.joint_identity import (
    SEGMENTS,
    TABLES,
    _append_csv,
    _append_jsonl,
    _run_id,
    _table,
    axis_root,
    joint_root,
    model_param_sha256,
)

GROUPS = ("road", "week", "value", "temporal_attention", "spatial_attention", "ffn", "head", "projection")
GROUP_LABEL = {"road": "NID", "week": "TOW", "value": "Value", "temporal_attention": "TemporalAttention",
               "spatial_attention": "SpatialAttention", "ffn": "FFN", "head": "PredictionHead", "projection": "ConservationProjection"}
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
ANOVA_EPOCHS = (1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
TRAIN_GRAD_BATCHES = 4
TRAIN_GRAD_BATCH_SIZE = 16
VALIDATION_BATCH = 32
CONTRIBUTION_WINDOWS = 8
PATTERN_WINDOWS = 8
SPATIAL_WINDOWS = 2
RANK_LEVELS = (1, 2, 4, 8, 16)
INPUT_GROUPS = ("value", "nid", "tow")


def diagnostics_due(epoch_no: int, total_epochs: int) -> bool:
    return epoch_no <= 10 or epoch_no % 5 == 0 or epoch_no == total_epochs


def anova_due(epoch_no: int, total_epochs: int) -> bool:
    return epoch_no in ANOVA_EPOCHS or epoch_no == total_epochs


# ------------------------------------------------------------------ fixed samples
def _even_indices(count: int, wanted: int) -> np.ndarray:
    wanted = min(int(wanted), int(count))
    return np.unique(np.round(np.linspace(0, count - 1, wanted)).astype(np.int64))


def _collate(dataset, indices) -> dict[str, torch.Tensor]:
    from reimplementation.common.data.r_only_npz_dataset import _collate_batch

    return _collate_batch([dataset[int(index)] for index in indices])


def _batches(dataset, indices: np.ndarray, size: int):
    for start in range(0, len(indices), size):
        yield _collate(dataset, indices[start:start + size])


def _fixed(run, model) -> dict[str, Any]:
    cached = getattr(model, "_joint_diag_fixed", None)
    if cached is not None:
        return cached
    train = run.datasets["train"]
    validation = run.datasets.get("validation")
    if validation is None:
        raise RuntimeError("validation windows are not open in this run")
    road_flow = np.load(axis_root(run.run_dir, "road") / "support_counts.npz")["road_target_inflow_mean"]
    order = np.argsort(road_flow, kind="mergesort")
    rank = np.empty(road_flow.shape[0], dtype=np.float64)
    rank[order] = np.arange(road_flow.shape[0])
    decile = np.minimum((rank * 10 / road_flow.shape[0]).astype(np.int64), 9)
    fixed = {
        "train_indices": _even_indices(len(train), TRAIN_GRAD_BATCHES * TRAIN_GRAD_BATCH_SIZE),
        "validation_indices": _even_indices(len(validation), 4 * VALIDATION_BATCH),
        "validation_all": np.arange(len(validation), dtype=np.int64),
        "decile": decile,
    }
    model._joint_diag_fixed = fixed
    atomic = {key: value.tolist() for key, value in fixed.items() if key != "decile"}
    (joint_root(run.run_dir) / "diagnostic_samples.json").write_text(json.dumps({
        "train_gradient_windows": atomic["train_indices"], "validation_activation_windows": atomic["validation_indices"],
        "validation_hidden_windows": "all validation windows of sampling seed 42",
        "rule": "evenly spaced positions through the split, identical in every epoch and every run of this dataset",
    }), encoding="utf-8")
    return fixed


def _move(batch, device):
    from MSTT.trainer import move_batch

    return move_batch(batch, device)


def _time(model, batch):
    from MSTT.data.dataset import time_features

    return time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)


@contextmanager
def _frozen_state(model):
    """Keep ``train()``, every ``.grad``, and the RNG exactly as the training loop left them."""
    was_training = model.training
    saved = {id(p): p.grad for p in model.parameters()}
    devices = [next(model.parameters()).device] if next(model.parameters()).device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            yield
    finally:
        for p in model.parameters():
            p.grad = saved[id(p)]
        model.train(was_training)


class _Taps:
    """Forward hooks on the stages of the single T -> S -> FFN block. Last-step slices unless a full tensor is asked for."""

    def __init__(self, model, full: tuple[str, ...] = ()) -> None:
        self.model = model
        self.full = set(full)
        self.data: dict[str, torch.Tensor] = {}
        self.handles: list[Any] = []

    def _keep(self, name: str, tensor: torch.Tensor, *, detach: bool = True) -> None:
        value = tensor.detach() if detach else tensor
        self.data[name] = value if name in self.full else value[:, -1]

    def __enter__(self):
        block = self.model.blocks[0]
        embedding, head = self.model.embedding, self.model.head

        def h0(_module, _args, output):
            self.data["h0_tensor"] = output
            self._keep("h0", output)

        def temporal(_module, args, output):
            self._keep("temporal_in", args[0])
            self._keep("temporal_out", output)

        def spatial(_module, args, output):
            self._keep("spatial_in", args[0])
            self._keep("spatial_out", output)

        def ffn(_module, args, output):
            self._keep("ffn_in", args[0])
            self._keep("ffn_out", output)

        def head_norm(_module, _args, output):
            self._keep("head_norm", output)

        for module, hook in ((embedding, h0), (block.temporal, temporal), (block.spatial, spatial), (block.ffn, ffn), (head.norm, head_norm)):
            self.handles.append(module.register_forward_hook(hook))
        return self

    def __exit__(self, *_exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.data.pop("h0_tensor", None)


def _forward(model, batch):
    tod, dow = _time(model, batch)
    return model.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"))


def _base(run, model, epoch: int, param_sha: str) -> dict[str, Any]:
    steps = getattr(model, "_joint_steps_per_epoch", None)
    return {"epoch": int(epoch), "epoch_no": int(epoch) + 1,
            "global_step": None if steps is None else (int(epoch) + 1) * int(steps),
            "run_id": _run_id(run), "model_param_sha256": param_sha}


def _effective_rank(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    total = values.sum()
    if total <= 0:
        return 0.0
    share = values / total
    share = share[share > 0]
    return float(np.exp(-(share * np.log(share)).sum()))


def _tail_fraction(eigen: np.ndarray, rank: int) -> float:
    eigen = np.sort(np.asarray(eigen, dtype=np.float64))[::-1]
    total = eigen.sum()
    if total <= 0:
        return 0.0
    return float(max(0.0, 1.0 - eigen[:rank].sum() / total))


# ------------------------------------------------------------------ gradient conflict and input gradients
CONFLICT_FIELDS = [
    "epoch", "epoch_no", "global_step", "run_id", "model_param_sha256", "group", "label", "state_a", "state_b",
    "cosine", "grad_norm_a", "grad_norm_b", "norm_share_a", "projection_share_a", "numel", "matrix_effective_rank_a",
    "total_grad_norm", "batches", "windows", "note",
]
ACTIVATION_FIELDS = [
    "epoch", "epoch_no", "global_step", "run_id", "model_param_sha256", "segment", "channels", "rms_pre_dropout",
    "mean_pre_dropout", "variance_pre_dropout", "energy_share_pre_dropout", "rms_post_dropout", "energy_share_post_dropout",
    "relative_change_by_dropout", "grad_h0_l2", "grad_h0_rms", "grad_h0_share", "windows", "note",
]


def _train_gradient_pass(run, model, epoch: int, param_sha: str, fixed: dict[str, Any]) -> None:
    device = next(model.parameters()).device
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    members: dict[str, list[str]] = {group: [] for group in GROUPS}
    for name in names:
        group = model.joint_parameter_group(name)
        if group in members:
            members[group].append(name)
    weight = float(run.config.get("projection_raw_loss_weight", 0.5))
    state_grad = {c: {g: None for g in GROUPS} for c in range(4)}
    h0_grad_sq = {c: {s: 0.0 for s in INPUT_GROUPS} for c in range(4)}
    h0_total_sq = {s: 0.0 for s in INPUT_GROUPS}
    windows = 0
    batches = 0
    for batch in _batches(run.datasets["train"], fixed["train_indices"], TRAIN_GRAD_BATCH_SIZE):
        batch = _move(batch, device)
        windows += int(batch["x"].shape[0])
        batches += 1
        for state in range(4):
            with _Taps(model) as taps:
                tod, dow = _time(model, batch)
                outputs = {key: value.float().unsqueeze(1) for key, value in
                           model.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw")).items() if torch.is_tensor(value)}
                final = run.criterion.elementwise(outputs["final_pred"], batch["y_raw"])
                raw = run.criterion.elementwise(outputs["raw_pred"], batch["y_raw"])
                loss = (final[..., state].mean() + weight * raw[..., state].mean()) / float(len(STATES))
                h0 = taps.data["h0_tensor"]
                flat = [params[name] for group in GROUPS for name in members[group]]
                grads = torch.autograd.grad(loss, flat + [h0], allow_unused=True)
            offset = 0
            for group in GROUPS:
                pieces = []
                for name in members[group]:
                    gradient = grads[offset]
                    offset += 1
                    pieces.append((torch.zeros_like(params[name]) if gradient is None else gradient).detach().double().reshape(-1))
                vector = torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.float64, device=device)
                state_grad[state][group] = vector if state_grad[state][group] is None else state_grad[state][group] + vector
            h0_gradient = grads[offset]
            if h0_gradient is not None:
                for segment, (start, stop) in SEGMENTS.items():
                    h0_grad_sq[state][segment] += float(h0_gradient[..., start:stop].detach().double().pow(2).sum())
            del grads, loss, outputs, final, raw
    base = _base(run, model, epoch, param_sha)
    rows = []
    for group in GROUPS:
        vectors = [state_grad[c][group] / float(batches) for c in range(4)]
        if vectors[0].numel() == 0:
            continue
        total = sum(vectors)
        total_norm = float(total.norm())
        norms = [float(v.norm()) for v in vectors]
        shape = None
        if group in TABLES:
            shape = tuple(_table(model, group).shape)
        ranks = []
        for v in vectors:
            if shape is None:
                ranks.append(None)
            else:
                singular = torch.linalg.svdvals(v.reshape(shape).float()).double().pow(2).cpu().numpy()
                ranks.append(_effective_rank(singular))
        for a in range(4):
            for b in range(4):
                cosine = None if norms[a] == 0 or norms[b] == 0 else float((vectors[a] * vectors[b]).sum() / (norms[a] * norms[b]))
                rows.append({
                    **base, "group": group, "label": GROUP_LABEL[group], "state_a": STATES[a], "state_b": STATES[b],
                    "cosine": cosine, "grad_norm_a": norms[a], "grad_norm_b": norms[b],
                    "norm_share_a": norms[a] / max(sum(norms), 1e-300),
                    "projection_share_a": None if total_norm == 0 else float((vectors[a] * total).sum() / total_norm ** 2),
                    "numel": int(vectors[a].numel()), "matrix_effective_rank_a": ranks[a], "total_grad_norm": total_norm,
                    "batches": batches, "windows": windows,
                    "note": "per-state loss = (final MAE_c + w_raw * raw MAE_c) / 4 on fixed train windows, eval mode; "
                            "shares sum to 1 over states",
                })
    for row in rows:
        _append_csv(joint_root(run.run_dir) / "gradient_conflict.csv", row, CONFLICT_FIELDS)
    # gradient reaching the three input groups (sum of the four state losses = the training objective)
    for segment in INPUT_GROUPS:
        h0_total_sq[segment] = sum(h0_grad_sq[c][segment] for c in range(4))
    return {"h0_grad_sq": h0_total_sq, "windows": windows}


def _activation_pass(run, model, epoch: int, param_sha: str, fixed: dict[str, Any], gradient: dict[str, Any] | None) -> None:
    device = next(model.parameters()).device
    dropout = float(model.embedding.dropout.p)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260605)
    sums = {s: {"sq": 0.0, "sum": 0.0, "count": 0, "post_sq": 0.0, "diff_sq": 0.0} for s in INPUT_GROUPS}
    windows = 0
    with torch.no_grad():
        for batch in _batches(run.datasets["validation"], fixed["validation_indices"], VALIDATION_BATCH):
            batch = _move(batch, device)
            windows += int(batch["x"].shape[0])
            tod, dow = _time(model, batch)
            hidden = model.embedding(batch["x"], tod, dow).detach()
            mask = (torch.rand(hidden.shape, generator=generator) >= dropout).to(device=device, dtype=hidden.dtype) / max(1.0 - dropout, 1e-12)
            dropped = hidden * mask
            for segment, (start, stop) in SEGMENTS.items():
                pre, post = hidden[..., start:stop].double(), dropped[..., start:stop].double()
                entry = sums[segment]
                entry["sq"] += float(pre.pow(2).sum())
                entry["sum"] += float(pre.sum())
                entry["count"] += int(pre.numel())
                entry["post_sq"] += float(post.pow(2).sum())
                entry["diff_sq"] += float((post - pre).pow(2).sum())
    total_pre = sum(entry["sq"] for entry in sums.values())
    total_post = sum(entry["post_sq"] for entry in sums.values())
    grad_total = None if gradient is None else sum(gradient["h0_grad_sq"].values())
    base = _base(run, model, epoch, param_sha)
    for segment, (start, stop) in SEGMENTS.items():
        entry = sums[segment]
        count = max(entry["count"], 1)
        mean = entry["sum"] / count
        row = {
            **base, "segment": segment, "channels": f"{start}:{stop}", "rms_pre_dropout": math.sqrt(entry["sq"] / count),
            "mean_pre_dropout": mean, "variance_pre_dropout": entry["sq"] / count - mean ** 2,
            "energy_share_pre_dropout": entry["sq"] / max(total_pre, 1e-300),
            "rms_post_dropout": math.sqrt(entry["post_sq"] / count),
            "energy_share_post_dropout": entry["post_sq"] / max(total_post, 1e-300),
            "relative_change_by_dropout": math.sqrt(entry["diff_sq"] / max(entry["sq"], 1e-300)),
            "windows": windows,
            "note": "grad_h0_* = sqrt of the sum over the 4 state losses and the fixed train batches of squared per-state input-channel gradients (eval mode); "
                    "activation energy is not predictive contribution; dropout mask drawn from a private generator (p=%.2f)" % dropout,
        }
        if gradient is not None:
            squared = gradient["h0_grad_sq"][segment]
            row.update(grad_h0_l2=math.sqrt(squared), grad_h0_rms=math.sqrt(squared / (4.0 * max(gradient["windows"] * model.config.input_window * model.config.num_nodes * (stop - start), 1))),
                       grad_h0_share=squared / max(grad_total, 1e-300))
        _append_csv(joint_root(run.run_dir) / "activation_epoch.csv", row, ACTIVATION_FIELDS)


# ------------------------------------------------------------------ attention
CONTRIBUTION_FIELDS = [
    "epoch", "epoch_no", "global_step", "run_id", "model_param_sha256", "projection", "head", "group", "condition_type",
    "condition", "weight_block_frobenius", "contribution_rms", "energy_share", "cosine_with_total", "cancellation_ratio",
    "decomposition_max_abs_error", "windows", "note",
]
PATTERN_FIELDS = [
    "epoch", "epoch_no", "global_step", "run_id", "model_param_sha256", "attention", "head", "intervention", "tv_distance",
    "entropy_original", "entropy_intervened", "expected_lag_original", "expected_lag_intervened", "windows", "note",
]


def _contribution_pass(run, model, epoch: int, param_sha: str, fixed: dict[str, Any]) -> None:
    device = next(model.parameters()).device
    attention = model.blocks[0].temporal
    heads, dim = int(attention.num_heads), int(attention.head_dim)
    width = int(attention.d_model)
    weight = attention.qkv.weight.detach().double()
    spans = dict(SEGMENTS)
    covered = max(stop for _, stop in spans.values())
    if covered < width:
        spans["other"] = (covered, width)
    indices = fixed["validation_indices"][:: max(1, len(fixed["validation_indices"]) // CONTRIBUTION_WINDOWS)][:CONTRIBUTION_WINDOWS]
    batch = _move(_collate(run.datasets["validation"], indices), device)
    with torch.no_grad(), _Taps(model, full=("temporal_in",)) as taps:
        _forward(model, batch)
        x = taps.data["temporal_in"].double()  # RMSNorm output: the actual input of qkv
    b, steps, nodes, _ = x.shape
    seq = x.permute(0, 2, 1, 3).reshape(b * nodes, steps, width)
    total = seq @ weight.T  # [M, T, 3*inner]
    pieces = {name: seq[..., start:stop] @ weight[:, start:stop].T for name, (start, stop) in spans.items()}
    err = float((sum(pieces.values()) - total).abs().max())
    decile = torch.from_numpy(fixed["decile"]).to(device)
    flow_tier = {"low30": decile <= 2, "mid40": (decile >= 3) & (decile <= 6), "high30": decile >= 7}
    base = _base(run, model, epoch, param_sha)
    note = ("linear Q/K/V contribution of the RMSNorm output split by input channel; the RMSNorm scale 1/rms(H0) is shared by all "
            "channels, so the groups are coupled through the normalization before this split")
    rows = []

    def split(tensor: torch.Tensor, kind: int) -> torch.Tensor:  # [M,T,3*inner] -> [M,T,H,dh]
        return tensor.reshape(tensor.shape[0], tensor.shape[1], 3, heads, dim)[:, :, kind]

    def emit(kind: int, head, name: str, ctype: str, condition: str, mask_m=None, mask_t=None) -> None:
        parts = {}
        for group, tensor in pieces.items():
            piece = split(tensor, kind)
            full = split(total, kind)
            if head != "all":
                piece, full = piece[:, :, int(head)], full[:, :, int(head)]
            if mask_m is not None:
                piece, full = piece[mask_m], full[mask_m]
            if mask_t is not None:
                piece, full = piece[:, mask_t], full[:, mask_t]
            parts[group] = (piece, full)
        energy = {g: float(p.pow(2).sum()) for g, (p, _) in parts.items()}
        sum_energy = sum(energy.values())
        full = next(iter(parts.values()))[1]
        full_energy = float(full.pow(2).sum())
        count = max(full.numel(), 1)
        for group, (piece, _) in parts.items():
            dot = float((piece * full).sum())
            rows.append({
                **base, "projection": name, "head": head, "group": group, "condition_type": ctype, "condition": condition,
                "weight_block_frobenius": None, "contribution_rms": math.sqrt(energy[group] / count),
                "energy_share": energy[group] / max(sum_energy, 1e-300),
                "cosine_with_total": dot / max(math.sqrt(energy[group] * full_energy), 1e-300),
                "cancellation_ratio": full_energy / max(sum_energy, 1e-300), "decomposition_max_abs_error": err,
                "windows": int(b), "note": note,
            })

    for kind, name in enumerate(("q", "k", "v")):
        for head in [*range(heads), "all"]:
            emit(kind, head, name, "all", "all")
        for position in range(steps):
            mask_t = torch.zeros(steps, dtype=torch.bool, device=device)
            mask_t[position] = True
            emit(kind, "all", name, "position", f"step_{position}", mask_t=mask_t)
        for tier, mask in flow_tier.items():
            mask_m = mask.repeat(b)
            emit(kind, "all", name, "flow_tier", tier, mask_m=mask_m)
        for group, (start, stop) in spans.items():
            block = weight[kind * heads * dim:(kind + 1) * heads * dim, start:stop]
            for head in range(heads):
                rows.append({**base, "projection": name, "head": head, "group": group, "condition_type": "weight",
                             "condition": "qkv_weight_block",
                             "weight_block_frobenius": float(block[head * dim:(head + 1) * dim].norm()), "decomposition_max_abs_error": err,
                             "windows": int(b), "note": "Frobenius norm of the qkv weight columns of this input group, one head"})
    for row in rows:
        _append_csv(joint_root(run.run_dir) / "attention_contribution.csv", row, CONTRIBUTION_FIELDS)


def _temporal_probs(attention, x: torch.Tensor) -> torch.Tensor:
    b, steps, nodes, width = x.shape
    heads, dim = int(attention.num_heads), int(attention.head_dim)
    seq = x.permute(0, 2, 1, 3).reshape(b * nodes, steps, width)
    q, k, _v = attention.qkv(seq).view(b * nodes, steps, 3, heads, dim).permute(2, 0, 3, 1, 4)
    if attention.q_norm is not None:
        q, k = attention.q_norm(q), attention.k_norm(k)
    if attention.rope is not None:
        q, k = attention.rope(q, k)
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dim), dim=-1)  # [M, H, T, T]


def _spatial_probs(attention, x_last: torch.Tensor) -> torch.Tensor:
    b, nodes, width = x_last.shape
    heads, dim = int(attention.num_heads), int(attention.head_dim)
    q, k, _v = attention.qkv(x_last).view(b, nodes, 3, heads, dim).permute(2, 0, 3, 1, 4)
    if attention.q_norm is not None:
        q, k = attention.q_norm(q), attention.k_norm(k)
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dim), dim=-1)  # [B, H, N, N]


def _pattern_pass(run, model, epoch: int, param_sha: str, fixed: dict[str, Any]) -> None:
    device = next(model.parameters()).device
    block = model.blocks[0]
    indices = fixed["validation_indices"][:: max(1, len(fixed["validation_indices"]) // PATTERN_WINDOWS)][:PATTERN_WINDOWS]
    batch = _move(_collate(run.datasets["validation"], indices), device)
    road = _table(model, "road").detach()
    week = _table(model, "week").detach()
    conditions = {
        "original": {},
        "nid_replaced_by_mean": {"road": road.mean(dim=0, keepdim=True).expand_as(road).contiguous()},
        "tow_replaced_by_mean": {"week": week.mean(dim=0, keepdim=True).expand_as(week).contiguous()},
    }
    temporal: dict[str, torch.Tensor] = {}
    spatial: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, tables in conditions.items():
            with model.embedding.override_identities(**tables), _Taps(model, full=("temporal_in",)) as taps:
                _forward(model, batch)
                temporal[name] = _temporal_probs(block.temporal, taps.data["temporal_in"]).float()
                spatial[name] = _spatial_probs(block.spatial, taps.data["spatial_in"][:SPATIAL_WINDOWS]).float()
    base = _base(run, model, epoch, param_sha)
    lags = torch.arange(temporal["original"].shape[-1], device=device, dtype=torch.float32)
    last = temporal["original"].shape[-1] - 1

    def entropy(p):
        return float(-(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean())

    rows = []
    for name in conditions:
        for head in range(int(block.temporal.num_heads)):
            p0, p1 = temporal["original"][:, head], temporal[name][:, head]
            lag0 = float(((last - lags) * p0).sum(-1).mean())
            lag1 = float(((last - lags) * p1).sum(-1).mean())
            rows.append({**base, "attention": "temporal", "head": head, "intervention": name,
                         "tv_distance": float(0.5 * (p0 - p1).abs().sum(-1).mean()), "entropy_original": entropy(p0),
                         "entropy_intervened": entropy(p1), "expected_lag_original": lag0, "expected_lag_intervened": lag1,
                         "windows": int(batch["x"].shape[0]),
                         "note": "over the 12 history steps of each road; whole network re-run with the table replaced"})
        for head in range(int(block.spatial.num_heads)):
            p0, p1 = spatial["original"][:, head], spatial[name][:, head]
            rows.append({**base, "attention": "spatial_last_step", "head": head, "intervention": name,
                         "tv_distance": float(0.5 * (p0 - p1).abs().sum(-1).mean()), "entropy_original": entropy(p0),
                         "entropy_intervened": entropy(p1), "windows": min(SPATIAL_WINDOWS, int(batch["x"].shape[0])),
                         "note": "road-to-road attention of the last history step; whole network re-run with the table replaced"})
    for row in rows:
        _append_csv(joint_root(run.run_dir) / "attention_pattern.csv", row, PATTERN_FIELDS)


# ------------------------------------------------------------------ hidden-state decomposition
ANOVA_FIELDS = [
    "epoch", "epoch_no", "global_step", "run_id", "model_param_sha256", "stage", "component", "width", "energy_fraction_total",
    "energy_fraction_centered", "effective_rank_feature", "tail_r1", "tail_r2", "tail_r4", "tail_r8", "time_effective_rank",
    "time_tail_r1", "time_tail_r2", "time_tail_r4", "time_tail_r8", "time_tail_r16", "slots", "windows", "roads", "balanced",
    "note",
]
STAGES = ("h0", "temporal_branch", "temporal_residual", "spatial_branch", "spatial_residual", "ffn_branch", "ffn_residual",
          "head_norm_input_is_ffn_residual", "head_norm_output", "raw_prediction", "projected_prediction")


def _hidden_anova_pass(run, model, epoch: int, param_sha: str, fixed: dict[str, Any]) -> None:
    device = next(model.parameters()).device
    nodes = int(model.config.num_nodes)
    slots = int(model.config.steps_per_day)
    accum: dict[str, dict[str, torch.Tensor]] = {}
    count = torch.zeros(slots, dtype=torch.float64)
    windows = 0

    def add(stage: str, index: torch.Tensor, tensor: torch.Tensor) -> None:
        value = tensor.detach().float().cpu()
        entry = accum.get(stage)
        if entry is None:
            entry = {"sum": torch.zeros(slots, nodes, value.shape[-1]), "sq": torch.zeros(slots, nodes, dtype=torch.float64)}
            accum[stage] = entry
        entry["sum"].index_add_(0, index, value)
        entry["sq"].index_add_(0, index, value.double().pow(2).sum(-1))

    with torch.no_grad():
        for batch in _batches(run.datasets["validation"], fixed["validation_all"], VALIDATION_BATCH):
            batch = _move(batch, device)
            index = batch["target_slot"].long().cpu()
            with _Taps(model) as taps:
                outputs = _forward(model, batch)
                h0 = taps.data["h0"]
                t_branch, s_branch, f_branch = taps.data["temporal_out"], taps.data["spatial_out"], taps.data["ffn_out"]
                res1 = h0 + t_branch
                res2 = res1 + s_branch
                res3 = res2 + f_branch
                stages = {
                    "h0": h0, "temporal_branch": t_branch, "temporal_residual": res1, "spatial_branch": s_branch,
                    "spatial_residual": res2, "ffn_branch": f_branch, "ffn_residual": res3,
                    "head_norm_output": taps.data["head_norm"],
                    "raw_prediction": run.criterion.denormalize(outputs["raw_pred"]),
                    "projected_prediction": run.criterion.denormalize(outputs["final_pred"]),
                }
                for stage, tensor in stages.items():
                    add(stage, index, tensor)
            count.index_add_(0, index, torch.ones(index.shape[0], dtype=torch.float64))
            windows += int(index.shape[0])
    valid = count > 0
    n_slots = int(valid.sum())
    per_cell = count[valid]
    balanced = bool(per_cell.min() == per_cell.max())
    n = float(per_cell.mean())
    base = _base(run, model, epoch, param_sha)
    rows = []
    for stage, entry in accum.items():
        cell_mean = entry["sum"][valid.nonzero(as_tuple=True)[0]] / per_cell.float().view(-1, 1, 1)  # [T,N,D]
        d = int(cell_mean.shape[-1])
        total_ss = float(entry["sq"].sum())
        mu = cell_mean.mean(dim=(0, 1))
        a = cell_mean.mean(dim=0) - mu
        b = cell_mean.mean(dim=1) - mu
        c = cell_mean - mu.view(1, 1, -1) - a.unsqueeze(0) - b.unsqueeze(1)
        ss = {
            "grand_mean": n * n_slots * nodes * float(mu.double().pow(2).sum()),
            "spatial_main": n * n_slots * float(a.double().pow(2).sum()),
            "temporal_main": n * nodes * float(b.double().pow(2).sum()),
            "interaction": n * float(c.double().pow(2).sum()),
        }
        ss["within_cell"] = total_ss - sum(ss.values())
        centered_total = max(total_ss - ss["grand_mean"], 1e-300)
        feature = {"spatial_main": a, "temporal_main": b, "interaction": c.reshape(-1, d)}
        for component in ("grand_mean", "spatial_main", "temporal_main", "interaction", "within_cell"):
            row = {**base, "stage": stage, "component": component, "width": d,
                   "energy_fraction_total": ss[component] / max(total_ss, 1e-300),
                   "energy_fraction_centered": None if component == "grand_mean" else ss[component] / centered_total,
                   "slots": n_slots, "windows": windows, "roads": nodes, "balanced": balanced,
                   "note": "time index = real time-of-day slot of the last history step (target slot), pooled over the validation days; "
                           "not the position 0-11 inside the window"}
            if component in feature:
                matrix = feature[component].double()
                gram = (matrix.T @ matrix).cpu().numpy()
                eigen = np.clip(np.linalg.eigvalsh(gram), 0.0, None)[::-1]
                row["effective_rank_feature"] = _effective_rank(eigen)
                for r in (1, 2, 4, 8):
                    row[f"tail_r{r}"] = _tail_fraction(eigen, r)
            if component == "interaction":
                time_matrix = c.reshape(n_slots, nodes * d)
                time_gram = (time_matrix @ time_matrix.T).double().cpu().numpy()
                time_eigen = np.clip(np.linalg.eigvalsh(time_gram), 0.0, None)[::-1]
                row["time_effective_rank"] = _effective_rank(time_eigen)
                for r in RANK_LEVELS:
                    row[f"time_tail_r{r}"] = _tail_fraction(time_eigen, r)
            rows.append(row)
    for row in rows:
        _append_csv(joint_root(run.run_dir) / "hidden_anova.csv", row, ANOVA_FIELDS)


# ------------------------------------------------------------------ entry point
def run_epoch(run, model, epoch: int) -> None:
    epoch_no = int(epoch) + 1
    total = int(run.config["epochs"])
    due, anova = diagnostics_due(epoch_no, total), anova_due(epoch_no, total)
    if not (due or anova):
        return
    fixed = _fixed(run, model)
    param_sha = model_param_sha256(model)
    root = joint_root(run.run_dir)
    components: list[tuple[str, Any]] = []
    gradient: dict[str, Any] = {}
    if due:
        def gradient_component():
            gradient.update(_train_gradient_pass(run, model, epoch, param_sha, fixed))

        components += [
            ("gradient_conflict", gradient_component),
            ("activation", lambda: _activation_pass(run, model, epoch, param_sha, fixed, gradient or None)),
            ("attention_contribution", lambda: _contribution_pass(run, model, epoch, param_sha, fixed)),
            ("attention_pattern", lambda: _pattern_pass(run, model, epoch, param_sha, fixed)),
        ]
    if anova:
        components.append(("hidden_anova", lambda: _hidden_anova_pass(run, model, epoch, param_sha, fixed)))
    before = [(name, p.detach().clone()) for name, p in model.named_parameters()]
    with _frozen_state(model):
        for name, function in components:
            try:
                function()
            except Exception as error:  # noqa: BLE001
                _append_jsonl(root / "diagnostic_errors.jsonl", {
                    "epoch": int(epoch), "epoch_no": epoch_no, "run_id": _run_id(run), "component": name,
                    "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
                })
                print(f"[MSTT] joint_diagnostic_failed {name} epoch={epoch_no}: {type(error).__name__}: {error}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    untouched = all(torch.equal(p.detach(), saved) for (_, saved), (_, p) in zip(before, model.named_parameters()))
    if not untouched:
        raise RuntimeError("a diagnostic changed model parameters")
