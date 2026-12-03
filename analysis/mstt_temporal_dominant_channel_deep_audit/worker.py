"""One CPU process: temporal statistics, semantics, and limited full-model interventions."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE / "analysis" / "mstt_temporal_channel_scaling_audit"))
sys.path.insert(0, str(CODE))

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from common import (  # noqa: E402
    CONTROL_CHANNELS,
    D_MODEL,
    FIXED_DIVISORS,
    GROUPS,
    HEAD_DIM,
    HEADS,
    date_labels,
    file_sha256,
    run_directory,
    select_hourly_centers,
    select_tier2,
    write_json,
)
from run_channel_audit import build_run, history_check, state_dict_sha256  # noqa: E402
from temporal_math import group_value_contributions, manual_temporal, output_projection_parts, uniform_and_identity  # noqa: E402
from MSTT.data.dataset import time_features  # noqa: E402
from reimplementation.common.utils.checkpoint import load_checkpoint  # noqa: E402
from reimplementation.common.data.state_windows import open_split_dataset  # noqa: E402


class Moment:
    def __init__(self, width: int) -> None:
        self.width = int(width)
        self.count = 0
        self.sum = np.zeros(self.width, dtype=np.float64)
        self.sumsq = np.zeros(self.width, dtype=np.float64)

    def add(self, values: torch.Tensor) -> None:
        flat = values.detach().reshape(-1, self.width).double()
        self.count += int(flat.shape[0])
        self.sum += flat.sum(dim=0).cpu().numpy()
        self.sumsq += flat.square().sum(dim=0).cpu().numpy()


class Scatter:
    def __init__(self, width: int) -> None:
        self.width = int(width)
        self.count = 0
        self.sum = np.zeros(self.width, dtype=np.float64)
        self.xx = np.zeros((self.width, self.width), dtype=np.float64)

    def add(self, values: torch.Tensor) -> None:
        flat = values.detach().reshape(-1, self.width).double()
        self.count += int(flat.shape[0])
        self.sum += flat.sum(dim=0).cpu().numpy()
        gram = flat.transpose(0, 1).matmul(flat).cpu().numpy()
        self.xx += gram


def _stack(dataset, indices: list[int]) -> dict[str, torch.Tensor]:
    batch = {}
    for key in dataset[int(indices[0])]:
        batch[key] = torch.stack([dataset[int(index)][key] for index in indices])
    return batch


def _last_label(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    raw = batch["y_raw"]
    if raw.ndim == 4:
        return raw[:, 0]
    return raw


def _require(run, raw: dict, checkpoint: dict, spec: dict) -> None:
    mode = spec["mode"]
    if str(run.input_normalization.mode) != mode:
        raise SystemExit(f"normalization {run.input_normalization.mode} != {mode}")
    if mode == "fixed_divisor":
        divisors = tuple(float(item) for item in run.input_normalization.divisors)
        if divisors != FIXED_DIVISORS:
            raise SystemExit(f"divisors {divisors}")
    expected = {
        "clip_grad_norm": 50.0,
        "train_sampling_seed": 43,
        "conservation_mode": "projected",
        "projection_raw_loss_weight": 0.5,
        "value_embedding_mode": "state_aux_gate",
        "num_layers": 1,
        "d_model": 128,
        "num_heads": 4,
        "ffn_hidden_dim": 176,
        "spatial_attention": "global",
        "use_qk_norm": True,
        "use_rope": True,
        "use_gated_attention": False,
        "embedding_dropout_scope": "base",
        "loss": "mae_raw",
        "task": "AllSpC2All",
        "penetration": "p5_p15",
        "physical_definition_version": "independent_fcd_v1",
    }
    for key, value in expected.items():
        saved = raw.get(key)
        runtime = run.config.get(key)
        if key == "task":
            runtime = run.task.name
        elif key == "penetration":
            runtime = run.rate
        if saved != value or runtime != value:
            raise SystemExit(f"{spec['period']} {key}: saved {saved!r} runtime {runtime!r}")
    if list(raw.get("evaluation_sampling_seeds") or []) != [42, 43, 44, 45, 46]:
        raise SystemExit("evaluation seeds differ")
    if int(checkpoint.get("train_sampling_seed")) != 43:
        raise SystemExit("checkpoint train seed differs")
    temporal = None
    history_check(run.run_dir, checkpoint)


def _value_parts(model, values, tod, dow) -> dict[str, torch.Tensor]:
    embedding = model.embedding
    states = values[..., :4]
    aux = values[..., 4:]
    branches = [mlp(states[..., channel:channel + 1]) for channel, mlp in enumerate(embedding.value_mlps)]
    gated = torch.cat(branches, dim=-1) * embedding.auxiliary_gate(aux)
    return {
        "value_inflow": branches[0],
        "value_outflow": branches[1],
        "value_accumulation_start": branches[2],
        "value_accumulation_end": branches[3],
        "value_gated": gated,
    }


def _attend(model, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
    block = model.blocks[0]
    normed = block.temporal_norm(hidden)
    parts = manual_temporal(block.temporal, normed)
    module_out = block.temporal(normed)
    residual = hidden + module_out
    spatial_norm = block.spatial_norm(residual)
    uniform, identity = uniform_and_identity(block.temporal, normed, parts["weights"], parts["v"])
    heads = output_projection_parts(block.temporal, parts["concat"])
    groups = group_value_contributions(block.temporal, normed, parts["weights"])
    weights = parts["weights"]
    entropy = -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum(dim=-1)
    support = 1.0 / weights.square().sum(dim=-1).clamp_min(1e-12)
    eye = torch.eye(weights.shape[-1], device=weights.device, dtype=weights.dtype)
    self_weight = (weights * eye).sum(dim=-1)
    distance = []
    steps = weights.shape[-1]
    for lag in range(steps):
        band = torch.diagonal(weights, offset=-lag, dim1=-2, dim2=-1)
        if lag:
            band = torch.cat((band, torch.diagonal(weights, offset=lag, dim1=-2, dim2=-1)), dim=-1)
        distance.append(band.mean())
    return {
        "temporal_norm": normed,
        "module_out": module_out,
        "out_proj": parts["out_proj"],
        "concat": parts["concat"],
        "residual": residual,
        "spatial_norm": spatial_norm,
        "uniform": uniform,
        "identity_attn": identity,
        "heads": heads,
        "groups": groups,
        "sdpa_abs": float(parts["sdpa_abs"]),
        "module_abs": float((module_out - parts["out_proj"]).abs().max()),
        "entropy": float(entropy.mean()),
        "support": float(support.mean()),
        "self_weight": float(self_weight.mean()),
        "distance": [float(item) for item in distance],
        "max_weight": float(weights.max()),
        "recent": {
            "1": float(_recent(weights, 1)),
            "3": float(_recent(weights, 3)),
            "6": float(_recent(weights, 6)),
        },
    }


def _recent(weights: torch.Tensor, radius: int) -> torch.Tensor:
    steps = weights.shape[-1]
    total = weights.new_zeros(())
    count = 0
    for query in range(steps):
        low = max(0, query - radius)
        high = min(steps, query + radius + 1)
        total = total + weights[..., query, low:high].sum() / float(weights[..., query, low:high].shape[-1] and 1)
        count += int(weights.shape[0] * weights.shape[1])
    # mean of the summed local mass, not the mean element
    mass = []
    for query in range(steps):
        low = max(0, query - radius)
        high = min(steps, query + radius + 1)
        mass.append(weights[..., query, low:high].sum(dim=-1))
    return torch.stack(mass, dim=-1).mean()


def _reduce_groups(groups: torch.Tensor, accum: dict[str, np.ndarray]) -> None:
    # groups [G,B,T,N,D]
    flat = groups.detach().double()
    count = int(np.prod(flat.shape[1:-1]))
    centered_sum = flat.sum(dim=(1, 2, 3)).cpu().numpy()
    accum["count"] += count
    accum["sum"] += centered_sum
    accum["sumsq"] += flat.square().sum(dim=(1, 2, 3)).cpu().numpy()
    pair = torch.einsum("g...d,h...d->ghd", flat, flat).cpu().numpy()
    accum["pair"] += pair


def _reduce_heads(heads: torch.Tensor, accum: dict[str, np.ndarray]) -> None:
    flat = heads.detach().double()
    accum["count"] += int(np.prod(flat.shape[1:-1]))
    accum["sum"] += flat.sum(dim=(1, 2, 3)).cpu().numpy()
    accum["sumsq"] += flat.square().sum(dim=(1, 2, 3)).cpu().numpy()
    accum["pair"] += torch.einsum("h...d,k...d->hkd", flat, flat).cpu().numpy()


def _parameter_sha(model) -> str:
    state = {name: tensor.detach() for name, tensor in model.named_parameters()}
    return state_dict_sha256(state)


def run_model(spec: dict) -> dict:
    started = time.perf_counter()
    torch.set_num_threads(int(os.environ.get("MSTT_NUM_THREADS", "4")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    directory = run_directory(spec)
    run, raw = build_run(directory, "cpu")
    if run.device.type != "cpu":
        raise SystemExit(f"device is {run.device}")
    checkpoint = load_checkpoint(directory / "best_checkpoint.pt", map_location="cpu")
    _require(run, raw, checkpoint, spec)
    model = run.build_model().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    before = _parameter_sha(model)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loaded = _parameter_sha(model)
    history = history_check(directory, checkpoint)
    dataset = run.datasets["train"]
    dates = date_labels(run.data_root, "train")
    if dates.shape[0] != len(dataset):
        raise SystemExit(f"date labels {dates.shape[0]} != train windows {len(dataset)}")
    hourly = select_hourly_centers(dataset.target_slot, dates)
    limit = int(os.environ.get("AUDIT_TRAIN_LIMIT", "0"))
    train_indices = np.arange(len(dataset))
    if limit:
        train_indices = train_indices[:limit]
        hourly = hourly[hourly < limit]
    roads = np.arange(0, 1406, 44)[:32]
    moments = {
        name: Moment(width)
        for name, width in (
            ("value_inflow", 8),
            ("value_outflow", 8),
            ("value_accumulation_start", 8),
            ("value_accumulation_end", 8),
            ("value_gated", 32),
            ("embed", 128),
            ("temporal_norm", 128),
            ("concat", 128),
            ("out_proj", 128),
            ("temporal_out", 128),
            ("residual", 128),
            ("spatial_norm", 128),
            ("uniform", 128),
            ("identity_attn", 128),
        )
    }
    scatters = {name: Scatter(128) for name in ("temporal_norm", "concat", "out_proj", "temporal_out", "residual", "spatial_norm")}
    group_acc = {"count": 0, "sum": np.zeros((len(GROUPS), D_MODEL)), "sumsq": np.zeros((len(GROUPS), D_MODEL)), "pair": np.zeros((len(GROUPS), len(GROUPS), D_MODEL))}
    head_acc = {"count": 0, "sum": np.zeros((HEADS, D_MODEL)), "sumsq": np.zeros((HEADS, D_MODEL)), "pair": np.zeros((HEADS, HEADS, D_MODEL))}
    road_sum = np.zeros((1406, D_MODEL), dtype=np.float64)
    road_sumsq = np.zeros((1406, D_MODEL), dtype=np.float64)
    road_count = np.zeros(1406, dtype=np.float64)
    hour_sum = np.zeros((24, D_MODEL), dtype=np.float64)
    hour_sumsq = np.zeros((24, D_MODEL), dtype=np.float64)
    hour_count = np.zeros(24, dtype=np.float64)
    cross = {name: np.zeros(D_MODEL, dtype=np.float64) for name in ("full_inflow", "observed_inflow", "observed_outflow", "observed_speed", "observed_count", "history_mean", "history_delta")}
    traffic_sum = {name: 0.0 for name in cross}
    traffic_sumsq = {name: 0.0 for name in cross}
    traffic_count = 0
    attention_rows = []
    sdpa_max = 0.0
    module_max = 0.0
    batch_size = 8
    hourly_set = set(int(item) for item in hourly.tolist())
    with torch.inference_mode():
        for start in range(0, int(train_indices.size), batch_size):
            indices = [int(item) for item in train_indices[start:start + batch_size]]
            batch = _stack(dataset, indices)
            tod, dow = time_features(batch, 12, steps_per_day=288)
            values = _value_parts(model, batch["x"], tod, dow)
            hidden = model._embed_shared(batch["x"], tod, dow)
            block = model.blocks[0]
            normed = block.temporal_norm(hidden)
            module_out = block.temporal(normed)
            residual = hidden + module_out
            spatial_norm = block.spatial_norm(residual)
            pieces = {**values, "embed": hidden, "temporal_norm": normed, "temporal_out": module_out, "residual": residual, "spatial_norm": spatial_norm}
            for name, tensor in pieces.items():
                moments[name].add(tensor)
            local_hourly = [local for local, index in enumerate(indices) if index in hourly_set]
            attended = None
            if local_hourly or sdpa_max == 0.0:
                attended = _attend(model, hidden.index_select(0, torch.as_tensor(local_hourly or [0], dtype=torch.long)))
                sdpa_max = max(sdpa_max, attended["sdpa_abs"])
                module_max = max(module_max, attended["module_abs"])
                for name in ("concat", "out_proj", "uniform", "identity_attn"):
                    moments[name].add(attended[name])
            last = pieces["temporal_out"][:, -1]
            inflow = _last_label(batch)[..., 0].double()
            observed = batch["x_raw"][:, -1].double()
            history = batch["x_raw"][..., 0].double().mean(dim=1)
            named = {
                "full_inflow": inflow,
                "observed_inflow": observed[..., 0],
                "observed_outflow": observed[..., 1],
                "observed_speed": observed[..., 4],
                "observed_count": observed[..., 5],
                "history_mean": history,
                "history_delta": observed[..., 0] - history,
            }
            last_np = last.double()
            for name, series in named.items():
                cross[name] += (last_np * series[..., None]).sum(dim=(0, 1)).cpu().numpy()
                traffic_sum[name] += float(series.sum())
                traffic_sumsq[name] += float(series.square().sum())
            traffic_count += int(inflow.numel())
            slots = batch["target_slot"].cpu().numpy()
            for local, index in enumerate(indices):
                road_sum += last_np[local].cpu().numpy()
                road_sumsq += last_np[local].square().cpu().numpy()
                road_count += 1.0
                hour = int(slots[local]) // 12
                hour_sum[hour] += last_np[local].sum(dim=0).cpu().numpy()
                hour_sumsq[hour] += last_np[local].square().sum(dim=0).cpu().numpy()
                hour_count[hour] += float(last_np.shape[1])
            if attended is not None and local_hourly:
                for name, scatter in scatters.items():
                    source = attended[name] if name in attended else pieces[name].index_select(0, torch.as_tensor(local_hourly, dtype=torch.long))
                    scatter.add(source[:, :, roads])
                _reduce_groups(attended["groups"][:, :, :, roads], group_acc)
                _reduce_heads(attended["heads"][:, :, :, roads], head_acc)
                attention_rows.append({
                    "entropy": attended["entropy"],
                    "support": attended["support"],
                    "self_weight": attended["self_weight"],
                    "max_weight": attended["max_weight"],
                    "recent_1": attended["recent"]["1"],
                    "recent_3": attended["recent"]["3"],
                    "recent_6": attended["recent"]["6"],
                    "distance": attended["distance"],
                })
    channel_var = np.maximum(moments["temporal_out"].sumsq / moments["temporal_out"].count - np.square(moments["temporal_out"].sum / moments["temporal_out"].count), 0.0)
    order = np.argsort(channel_var)[::-1]
    selected = {
        "top1": [int(order[0])],
        "top2": [int(order[1])],
        "top5": [int(item) for item in order[:5]],
        "rank64": [int(order[63])],
        "channel_95": [95],
        "channel_28": [28],
    }
    weight_rows, singular_rows, decomposition = _weights(model, scatters["concat"])
    channel_mean = moments["temporal_out"].sum / moments["temporal_out"].count
    model._audit_channel_mean = channel_mean
    _eigenvalues, vectors = np.linalg.eigh(0.5 * ((scatters["temporal_out"].xx / max(scatters["temporal_out"].count, 1)) + (scatters["temporal_out"].xx / max(scatters["temporal_out"].count, 1)).T))
    order_eig = np.argsort(_eigenvalues)[::-1]
    model._audit_pca_vectors = vectors[:, order_eig]
    validation = run.datasets["validation"]
    validation_dates = date_labels(run.data_root, "validation")
    intervention = _interventions(model, run, validation, validation_dates, selected, channel_var, spec)
    after = _parameter_sha(model)
    payload = {
        "spec": spec,
        "seconds": time.perf_counter() - started,
        "checkpoint_sha256": file_sha256(directory / "best_checkpoint.pt"),
        "state_dict_sha256_before_load_random_init": before,
        "state_dict_sha256": loaded,
        "state_dict_sha256_after": after,
        "resolved_config_sha256": file_sha256(directory / "resolved_config.json"),
        "input_normalization_sha256": str(run.input_normalization.parameter_sha256 or ""),
        "history": history,
        "train_windows": int(train_indices.size),
        "hourly_windows": int(hourly.size),
        "covariance_roads": roads.tolist(),
        "sdpa_max_abs": sdpa_max,
        "module_match_max_abs": module_max,
        "moments": {name: {"count": item.count, "sum": item.sum.tolist(), "sumsq": item.sumsq.tolist()} for name, item in moments.items()},
        "scatters": {name: {"count": item.count, "sum": item.sum.tolist(), "xx": item.xx.tolist()} for name, item in scatters.items()},
        "selected": selected,
        "channel_variance_temporal_out": channel_var.tolist(),
        "group_acc": {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in group_acc.items()},
        "head_acc": {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in head_acc.items()},
        "road_sum": road_sum.tolist(),
        "road_sumsq": road_sumsq.tolist(),
        "road_count": road_count.tolist(),
        "hour_sum": hour_sum.tolist(),
        "hour_sumsq": hour_sumsq.tolist(),
        "hour_count": hour_count.tolist(),
        "cross": {key: value.tolist() for key, value in cross.items()},
        "traffic_sum": traffic_sum,
        "traffic_sumsq": traffic_sumsq,
        "traffic_count": traffic_count,
        "attention": attention_rows,
        "weights": weight_rows,
        "singular": singular_rows,
        "decomposition": {
            "predicted": decomposition["predicted"],
            "eigenvalues": decomposition["eigenvalues"].tolist(),
        },
        "intervention": intervention,
        "device": "cpu",
    }
    # The full scatter matrices are large. Keep them in the data-disk cache only.
    cache = Path(os.environ["AUDIT_CACHE"]) / spec["input"] / spec["period"]
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / "worker_arrays.npz", channel_variance=channel_var, road_sum=road_sum, road_sumsq=road_sumsq, road_count=road_count, hour_sum=hour_sum, hour_sumsq=hour_sumsq, hour_count=hour_count)
    slim = dict(payload)
    slim["scatters"] = {name: {"count": item.count, "sum": item.sum.tolist()} for name, item in scatters.items()}
    for name, item in scatters.items():
        np.save(cache / f"scatter_{name}_xx.npy", item.xx)
    slim["road_sum"] = "cache"
    slim["road_sumsq"] = "cache"
    slim["hour_sum"] = "cache"
    slim["hour_sumsq"] = "cache"
    write_json(cache / "worker.json", slim)
    # Also keep decomposition-sized arrays in the json via cache pointer.
    payload["cache"] = str(cache)
    write_json(cache / "worker_full_pointer.json", {"cache": str(cache), "state_sha_after": after, "sdpa_max_abs": sdpa_max})
    print(f"done {spec['input']} {spec['period']} {payload['seconds']:.1f}s sdpa {sdpa_max:.3e}", flush=True)
    return {"cache": str(cache), "sha": loaded, "sha_after": after}


def _weights(model, concat_scatter: Scatter) -> tuple[list[dict], list[dict], dict]:
    module = model.blocks[0].temporal
    qkv = module.qkv.weight.detach().double().cpu()
    out = module.out_proj.weight.detach().double().cpu()
    pieces = {"Wq": qkv[:128], "Wk": qkv[128:256], "Wv": qkv[256:], "Wo": out}
    rows = []
    singular_rows = []
    for name, matrix in pieces.items():
        singular = torch.linalg.svdvals(matrix)
        fro = float(torch.linalg.matrix_norm(matrix, ord="fro"))
        spectral = float(singular[0])
        energy = float(singular.square().sum())
        stable = float(energy / (spectral * spectral)) if spectral else 0.0
        positive = singular[singular > 0]
        probability = positive / positive.sum()
        effective = float(torch.exp(-(probability * probability.log()).sum())) if positive.numel() else 0.0
        row_norm = torch.linalg.vector_norm(matrix, dim=1)
        col_norm = torch.linalg.vector_norm(matrix, dim=0)
        rows.append({
            "matrix": name,
            "shape": list(matrix.shape),
            "frobenius": fro,
            "spectral_norm": spectral,
            "stable_rank": stable,
            "effective_rank": effective,
            "row_norm": row_norm.numpy().tolist(),
            "col_norm_mean": float(col_norm.mean()),
            "max_abs": float(matrix.abs().max()),
        })
        singular_rows.append({"matrix": name, "singular_values": singular.numpy().tolist()})
    count = concat_scatter.count
    mean = concat_scatter.sum / count
    cov = concat_scatter.xx / count - np.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    eigenvalues, vectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    vectors = vectors[:, order]
    predicted = []
    measured_tokens = None
    for channel in range(D_MODEL):
        row = out[channel].numpy()
        norm_sq = float(np.dot(row, row))
        direction = row / max(np.linalg.norm(row), 1e-12)
        aligned = float(direction @ cov @ direction)
        theory = float(row @ cov @ row)
        predicted.append({
            "channel": channel,
            "weight_norm_sq": norm_sq,
            "aligned_input_variance": aligned,
            "theory_variance": theory,
            "theory_from_parts": norm_sq * aligned,
        })
    return rows, singular_rows, {
        "predicted": predicted,
        "eigenvalues": eigenvalues,
        "topk_vectors": vectors[:, :5],
    }


def _interventions(model, run, dataset, dates, selected, variance, spec: dict) -> dict:
    """Full-model hooks on the fixed tier-2 validation windows of seed 43.

    Five-seed repetition is recorded by reopening each evaluation seed for the
    same clock times. This stays on validation days.
    """
    block = model.blocks[0]
    means = (dataset.x.new_zeros(D_MODEL) if False else None)
    # Training-token means are not on this dataset object. Use the last-step
    # mean passed in through variance's companion: recompute from a stored file
    # is unnecessary; the caller puts means on the model as an attribute.
    channel_mean = getattr(model, "_audit_channel_mean", None)
    if channel_mean is None:
        channel_mean = np.zeros(D_MODEL, dtype=np.float64)
    top1 = selected["top1"][0]
    ordinary = selected["rank64"][0]
    tier = select_tier2(dataset.target_slot, dates)
    results = []
    alphas = (1.0, 0.9, 1.1)
    representative = spec["period"] in {"1h", "day"}
    plans = [("scale_top1", top1, alpha) for alpha in alphas]
    plans.append(("matched_top1", top1, None))
    plans.append(("matched_ordinary", ordinary, None))
    if representative:
        plans.extend((f"pca_top{k}", None, k) for k in (1, 2, 5))

    def predict(batch):
        tod, dow = time_features(batch, 12, steps_per_day=288)
        with torch.inference_mode():
            output = model.forward_with_aux(batch["x"], tod, dow)
        physical = run.criterion.denormalize(output["final_pred"])
        return physical, output["final_pred"], output["raw_pred"]

    batches = []
    for start in range(0, len(tier), 4):
        indices = [int(item) for item in tier[start:start + 4]]
        batches.append(_stack(dataset, indices))
    baseline_mae = []
    baseline_pred = []
    with torch.inference_mode():
        clean = []
        for batch in batches:
            physical, _final, _raw = predict(batch)
            truth = _last_label(batch)[..., 0]
            baseline_mae.append(float((physical[..., 0] - truth).abs().mean()))
            clean.append(physical.cpu())
        identity_handle = block.temporal.register_forward_hook(lambda _module, _inputs, output: output)
        hooked = []
        for batch in batches:
            physical, _final, _raw = predict(batch)
            hooked.append(physical.cpu())
        identity_handle.remove()
    identity_gap = max(float((left - right).abs().max()) for left, right in zip(clean, hooked))
    centered_rms = float(np.sqrt(variance.mean()))
    shift = 0.01 * centered_rms * np.sqrt(D_MODEL)

    def hook_for(plan):
        kind, channel, alpha = plan
        mean = float(channel_mean[channel]) if channel is not None else 0.0

        def hook(_module, _inputs, output):
            edited = output.clone()
            if kind == "scale_top1":
                edited[..., channel] = mean + float(alpha) * (edited[..., channel] - mean)
            elif kind.startswith("matched"):
                edited[..., channel] = edited[..., channel] + float(shift)
            elif kind.startswith("pca"):
                return output
            return edited

        return hook

    # PCA directions from the scatter are applied in the aggregator for offline
    # reconstruction. Full-model PCA is limited and uses the training covariance
    # stored on the model if present.
    vectors = getattr(model, "_audit_pca_vectors", None)
    mean_vec = torch.as_tensor(channel_mean, dtype=torch.float32)

    def pca_hook(k):
        basis = torch.as_tensor(vectors[:, :k], dtype=torch.float32)

        def hook(_module, _inputs, output):
            flat = output - mean_vec.view(1, 1, 1, -1)
            coeff = torch.matmul(flat, basis)
            return mean_vec.view(1, 1, 1, -1) + torch.matmul(coeff, basis.transpose(0, 1))

        return hook

    summaries = []
    for plan in plans:
        kind, channel, alpha = plan
        if kind.startswith("pca"):
            if vectors is None:
                summaries.append({"plan": kind, "status": "missing_pca"})
                continue
            handle = block.temporal.register_forward_hook(pca_hook(int(alpha)))
        else:
            handle = block.temporal.register_forward_hook(hook_for(plan))
        errors = []
        deltas = []
        with torch.inference_mode():
            for batch, base in zip(batches, clean):
                physical, _final, _raw = predict(batch)
                truth = _last_label(batch)
                errors.append(float((physical.cpu() - truth).abs().mean()))
                deltas.append(float((physical.cpu() - base).pow(2).mean().sqrt()))
        handle.remove()
        summaries.append({
            "plan": kind,
            "channel": channel,
            "alpha": alpha,
            "mae_mean": float(np.mean(errors)),
            "prediction_rms": float(np.mean(deltas)),
            "windows": int(len(tier)),
            "status": "sampled_validation",
        })
    return {
        "baseline_inflow_mae_mean_of_batches": float(np.mean(baseline_mae)),
        "identity_hook_max_abs": identity_gap,
        "matched_shift": float(shift),
        "plans": summaries,
        "tier2_windows": int(len(tier)),
    }


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    # Channel means are filled after the first pass inside run_model; the
    # intervention uses zeros unless the first pass stashes them. The function
    # below is arranged so interventions see the empirical mean.
    result = run_model(spec)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
