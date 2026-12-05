"""Hidden-state, attention, and frozen-intervention audit for Adaptive32.

Parameter interventions call the original ``forward_with_aux``. Hidden states
and path splits use ``replay`` and are accepted only after that replay matches
``MSTT._encode`` on a real batch. Validation labels are never used to choose
a cluster count, a rank, or an intervention.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from analysis.mstt_adaptive_embedding_deep_audit.decomposition import two_factor
from analysis.mstt_nid_deep_audit.cv_probes import fold_indices, regress
from analysis.mstt_nid_deep_audit.features import build_features
from analysis.mstt_spatiotemporal_representation_audit.calendar_features import build_calendar
from analysis.mstt_spatiotemporal_representation_audit.common import (
    cache_dir,
    clock_time,
    inventory,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)
from analysis.mstt_spatiotemporal_representation_audit.replay import (
    channel_slices,
    encode_hidden,
    run_block,
    spatial_query_weights,
    temporal_output,
    temporal_weights,
)
from analysis.mstt_spatiotemporal_representation_audit.spectrum import linear_cka

FULL_SEEDS = (42, 43, 44, 45, 46)
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def _install(parameter, values: np.ndarray) -> None:
    import torch

    tensor = torch.as_tensor(np.asarray(values), dtype=parameter.dtype, device=parameter.device)
    if tuple(tensor.shape) != tuple(parameter.shape):
        raise RuntimeError(f"{tuple(tensor.shape)} != {tuple(parameter.shape)}")
    parameter.copy_(tensor)


def _parameters(model) -> dict[str, Any]:
    return {
        "nid": model.embedding.node_embedding.weight,
        "tod": model.embedding.tod_embedding.weight,
        "dow": model.embedding.dow_embedding.weight,
        "adaptive": model.adaptive.adaptive_embedding,
    }


def _snapshot(model) -> dict[str, np.ndarray]:
    return {name: parameter.detach().float().cpu().numpy().copy() for name, parameter in _parameters(model).items()}


def _restore(model, originals: dict[str, np.ndarray]) -> None:
    for name, values in originals.items():
        _install(_parameters(model)[name], values)


def _apply(model, originals: dict[str, np.ndarray], edits: dict[str, np.ndarray]) -> None:
    _restore(model, originals)
    for name, values in edits.items():
        _install(_parameters(model)[name], values)


def _pca_keep(matrix: np.ndarray, rank: int) -> np.ndarray:
    mean = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean
    _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    width = min(int(rank), int(singular.size))
    return (_u[:, :width] * singular[:width]) @ vt[:width] + mean


def _balanced_labels(n_rows: int, k: int, seed: int) -> np.ndarray:
    labels = np.resize(np.arange(k), n_rows).astype(np.int64)
    np.random.default_rng(seed).shuffle(labels)
    return labels


def _centroids(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
    out = matrix.copy()
    for label in np.unique(labels):
        mask = labels == label
        out[mask] = matrix[mask].mean(axis=0)
    return out


def _permute_within(labels: np.ndarray, seed: int) -> np.ndarray:
    order = np.arange(labels.shape[0])
    rng = np.random.default_rng(seed)
    for label in np.unique(labels):
        index = np.flatnonzero(labels == label)
        order[index] = rng.permutation(index)
    return order


def _mode_low_rank(tensor: np.ndarray, mode: int, rank: int) -> np.ndarray:
    moved = np.moveaxis(tensor, mode, 0)
    flat = moved.reshape(moved.shape[0], -1)
    left, singular, right = np.linalg.svd(flat, full_matrices=False)
    width = min(int(rank), int(singular.size))
    recon = (left[:, :width] * singular[:width]) @ right[:width]
    recon = recon.reshape(moved.shape)
    return np.moveaxis(recon, 0, mode)


def _compose(parts: dict[str, np.ndarray], include: set[str], scales: dict[str, float] | None = None, c_index: np.ndarray | None = None, c_roads: np.ndarray | None = None) -> np.ndarray:
    scales = scales or {}
    interaction = parts["C"]
    steps, nodes, width = interaction.shape
    table = np.zeros((steps, nodes, width), dtype=np.float64)
    if "G" in include:
        table += parts["G"].reshape(1, 1, width) * scales.get("G", 1.0)
    if "A" in include:
        table += parts["A"].reshape(1, nodes, width) * scales.get("A", 1.0)
    if "B" in include:
        table += parts["B"].reshape(steps, 1, width) * scales.get("B", 1.0)
    if "C" in include:
        values = interaction
        if c_index is not None:
            values = values[c_index]
        if c_roads is not None:
            values = values[:, c_roads, :]
        table += values * scales.get("C", 1.0)
    return table.astype(np.float32)


def _edits(originals: dict[str, np.ndarray], classes: np.ndarray, inflow: np.ndarray) -> list[tuple[str, str, dict[str, np.ndarray]]]:
    from sklearn.cluster import KMeans

    nid = originals["nid"].astype(np.float64)
    tod = originals["tod"].astype(np.float64)
    dow = originals["dow"].astype(np.float64)
    adaptive = originals["adaptive"].astype(np.float64)
    parts = two_factor(adaptive)
    steps = adaptive.shape[0]
    nid_labels = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(nid)
    c_flat = parts["C"].transpose(1, 0, 2).reshape(parts["C"].shape[1], -1)
    c_labels = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(c_flat)
    tod_labels = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(tod)
    centered_inflow = inflow - inflow.mean()
    centered_tod = tod - tod.mean(axis=0, keepdims=True)
    projection = np.outer(centered_inflow, centered_inflow @ centered_tod) / np.dot(centered_inflow, centered_inflow)
    edits: list[tuple[str, str, dict[str, np.ndarray]]] = []

    def add(name: str, tier: str, **arrays: np.ndarray) -> None:
        edits.append((name, tier, {key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()}))

    add("nid_zero", "full", nid=np.zeros_like(nid))
    add("nid_mean", "full", nid=np.broadcast_to(nid.mean(axis=0), nid.shape).copy())
    add("nid_permute", "full", nid=nid[np.random.default_rng(42).permutation(nid.shape[0])])
    add("nid_pca8", "full", nid=_pca_keep(nid, 8))
    add("nid_pca4", "full", nid=_pca_keep(nid, 4))
    add("nid_class_centroid", "full", nid=_centroids(nid, classes))
    add("nid_kmeans4_centroid", "full", nid=_centroids(nid, nid_labels))
    add("tod_zero", "full", tod=np.zeros_like(tod))
    add("tod_mean", "full", tod=np.broadcast_to(tod.mean(axis=0), tod.shape).copy())
    add("tod_permute", "screen", tod=tod[np.random.default_rng(42).permutation(tod.shape[0])])
    for shift, minutes in ((6, 30), (12, 60), (36, 180), (72, 360), (144, 720)):
        tier = "full" if minutes in {60, 360} else "screen"
        add(f"tod_shift_{minutes}min", tier, tod=np.roll(tod, shift, axis=0))
    for rank in (1, 2, 4, 6):
        add(f"tod_pca{rank}", "full" if rank == 4 else "screen", tod=_pca_keep(tod, rank))
    add("tod_kmeans4_centroid", "full", tod=_centroids(tod, tod_labels))
    swapped = tod.copy()
    swapped[0::2], swapped[1::2] = tod[1::2], tod[0::2]
    add("tod_adjacent_swap", "screen", tod=swapped)
    centroids = np.stack([tod[tod_labels == label].mean(axis=0) for label in range(4)])
    shifted = centroids[(tod_labels + 1) % 4]
    add("tod_cross_cluster_centroid", "screen", tod=shifted)
    add("tod_keep_inflow_subspace", "screen", tod=tod.mean(axis=0) + projection)
    add("tod_remove_inflow_subspace", "full", tod=tod - projection)
    add("dow_zero", "full", dow=np.zeros_like(dow))
    add("dow_mean", "full", dow=np.broadcast_to(dow.mean(axis=0), dow.shape).copy())
    weekday_perm = dow.copy()
    weekday_perm[:5] = dow[:5][np.random.default_rng(42).permutation(5)]
    add("dow_permute_weekdays", "screen", dow=weekday_perm)
    swapped_dow = dow.copy()
    swapped_dow[[0, 1, 5, 6]] = dow[[5, 6, 0, 1]]
    add("dow_swap_weekday_weekend", "full", dow=swapped_dow)
    dow_centroid = dow.copy()
    dow_centroid[:5] = dow[:5].mean(axis=0)
    dow_centroid[5:] = dow[5:].mean(axis=0)
    add("dow_centroid", "full", dow=dow_centroid)
    add("dow_permute", "screen", dow=dow[np.random.default_rng(42).permutation(7)])
    add("adaptive_remove_A", "full", adaptive=_compose(parts, {"G", "B", "C"}))
    add("adaptive_remove_B", "full", adaptive=_compose(parts, {"G", "A", "C"}))
    add("adaptive_remove_C", "full", adaptive=_compose(parts, {"G", "A", "B"}))
    add("adaptive_only_A", "full", adaptive=_compose(parts, {"G", "A"}))
    add("adaptive_only_B", "screen", adaptive=_compose(parts, {"G", "B"}))
    add("adaptive_only_C", "full", adaptive=_compose(parts, {"G", "C"}))
    add("adaptive_only_G", "full", adaptive=_compose(parts, {"G"}))
    add("adaptive_zero", "full", adaptive=np.zeros_like(adaptive))
    for component in ("A", "C"):
        for alpha in (0.25, 0.5, 0.75, 1.25, 1.5):
            add(f"adaptive_scale_{component}_{alpha}", "screen", adaptive=_compose(parts, {"G", "A", "B", "C"}, {component: alpha}))
    add("C_time_reverse", "full", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_index=np.arange(steps)[::-1]))
    for shift in (1, 3, 6):
        add(f"C_time_shift_{shift}", "screen" if shift != 3 else "full", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_index=np.roll(np.arange(steps), shift)))
    roads = np.random.default_rng(42).permutation(nid.shape[0])
    add("C_permute_roads", "full", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_roads=roads))
    add("C_permute_within_class", "full", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_roads=_permute_within(classes, 42)))
    add("C_permute_within_nid", "full", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_roads=_permute_within(nid_labels, 42)))
    add("C_permute_within_C", "screen", adaptive=_compose(parts, {"G", "A", "B", "C"}, c_roads=_permute_within(c_labels, 42)))
    for k in (2, 4, 8, 16):
        labels = c_labels if k == 4 else KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(c_flat)
        replaced = parts["C"].copy()
        flat = _centroids(c_flat, labels).reshape(parts["C"].shape[1], steps, parts["C"].shape[2]).transpose(1, 0, 2)
        replaced[:] = flat
        edited = dict(parts)
        edited["C"] = replaced
        tier = "full" if k == 4 else "screen"
        add(f"C_centroid_k{k}", tier, adaptive=_compose(edited, {"G", "A", "B", "C"}))
        random_labels = _balanced_labels(nid.shape[0], k, 42 + k)
        random_flat = _centroids(c_flat, random_labels).reshape(parts["C"].shape[1], steps, parts["C"].shape[2]).transpose(1, 0, 2)
        edited = dict(parts)
        edited["C"] = random_flat
        add(f"C_random_centroid_k{k}", "screen" if k != 4 else "full", adaptive=_compose(edited, {"G", "A", "B", "C"}))
    for mode, rank, name in ((0, 1, "C_time_rank1"), (0, 2, "C_time_rank2"), (0, 4, "C_time_rank4"), (2, 4, "C_hidden_rank4"), (2, 8, "C_hidden_rank8"), (2, 16, "C_hidden_rank16")):
        edited = dict(parts)
        edited["C"] = _mode_low_rank(parts["C"], mode, rank)
        add(name, "screen", adaptive=_compose(edited, {"G", "A", "B", "C"}))
    add("combo_nid0_remove_A", "full", nid=np.zeros_like(nid), adaptive=_compose(parts, {"G", "B", "C"}))
    add("combo_tod0_dow0", "full", tod=np.zeros_like(tod), dow=np.zeros_like(dow))
    add("combo_tod0_remove_C", "full", tod=np.zeros_like(tod), adaptive=_compose(parts, {"G", "A", "B"}))
    add("combo_nid0_remove_C", "full", nid=np.zeros_like(nid), adaptive=_compose(parts, {"G", "A", "B"}))
    add("combo_nid0_adaptive0", "full", nid=np.zeros_like(nid), adaptive=np.zeros_like(adaptive))
    add("combo_nid0_tod0", "full", nid=np.zeros_like(nid), tod=np.zeros_like(tod))
    add("combo_nid0_tod0_dow0", "full", nid=np.zeros_like(nid), tod=np.zeros_like(tod), dow=np.zeros_like(dow))
    add(
        "combo_identities0",
        "full",
        nid=np.zeros_like(nid),
        tod=np.zeros_like(tod),
        dow=np.zeros_like(dow),
        adaptive=np.zeros_like(adaptive),
    )
    add("reference_labels_nid_k4", "meta", nid=nid.astype(np.float32))
    return edits, nid_labels, c_labels, tod_labels, parts


def _squeeze(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim == 4 and values.shape[1] == 1:
        return values[:, 0]
    return values


def _score_prediction(packed, diagnostics, std, dataset, profile, decile, labels: dict[str, np.ndarray]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from analysis.mstt_adaptive_embedding_deep_audit.evaluate_intervention import _metrics

    pred_full = np.asarray(packed["pred_raw"])
    true_full = np.asarray(packed["y_raw"])
    metrics = _metrics(pred_full, true_full, np.asarray(std), diagnostics)
    pred = _squeeze(pred_full)[..., 0].astype(np.float64)
    truth = _squeeze(true_full)[..., 0].astype(np.float64)
    absolute = np.abs(pred - truth)
    index = np.asarray(packed["sample_index"]).reshape(-1).astype(np.int64)
    slots = np.asarray(packed["target_slot"]).reshape(-1).astype(np.int64)
    days = np.remainder(np.asarray(packed["day_index"]).reshape(-1).astype(np.int64), 7)
    counts = np.asarray(dataset.x_raw[index, -1, :, 5], dtype=np.float64)
    hour = (slots // 12).reshape(-1, 1)
    hour_grid = np.broadcast_to(hour, truth.shape)
    decile_grid = np.broadcast_to(np.asarray(decile, dtype=np.int64).reshape(1, -1), truth.shape)
    expected = np.asarray(profile, dtype=np.float64)[np.arange(truth.shape[1])[None, :], slots[:, None]]
    deviation = truth - expected
    rows = []

    def add(kind: str, label: str, mask: np.ndarray) -> None:
        count = int(mask.sum())
        rows.append({
            "group_kind": kind,
            "group_label": label,
            "road_slot_count": count,
            "sum_abs_inflow": float(absolute[mask].sum()) if count else 0.0,
            "sum_truth": float(truth[mask].sum()) if count else 0.0,
            "mae": float(absolute[mask].mean()) if count else float("nan"),
        })

    for value in range(24):
        add("hour", f"{value:02d}", hour_grid == value)
    for value in range(10):
        add("flow_decile", str(value), decile_grid == value)
    add("true_inflow", "0", truth == 0)
    add("true_inflow", "1-4", (truth >= 1) & (truth <= 4))
    add("true_inflow", "5-19", (truth >= 5) & (truth <= 19))
    add("true_inflow", ">=20", truth >= 20)
    add("speed_observation_count", "0", counts == 0)
    add("speed_observation_count", "1-4", (counts >= 1) & (counts <= 4))
    add("speed_observation_count", ">=5", counts >= 5)
    add("historical_signed", "below", deviation < -1)
    add("historical_signed", "near", np.abs(deviation) <= 1)
    add("historical_signed", "above", deviation > 1)
    weekend = days >= 5
    add("weekday", "weekend", np.broadcast_to(weekend.reshape(-1, 1), truth.shape))
    add("weekday", "weekday", np.broadcast_to((~weekend).reshape(-1, 1), truth.shape))
    if "nid" in labels:
        grid = np.broadcast_to(labels["nid"].reshape(1, -1), truth.shape)
        for value in np.unique(labels["nid"]):
            add("nid_k4", str(int(value)), grid == value)
    if "C" in labels:
        grid = np.broadcast_to(labels["C"].reshape(1, -1), truth.shape)
        for value in np.unique(labels["C"]):
            add("C_k4", str(int(value)), grid == value)
    if "tod" in labels:
        slot_labels = labels["tod"][slots]
        grid = np.broadcast_to(slot_labels.reshape(-1, 1), truth.shape)
        for value in np.unique(labels["tod"]):
            add("tod_k4", str(int(value)), grid == value)
    return metrics, rows


def _predict_fn(model):
    from MSTT.trainer import predict_with_aux

    def predict(batch):
        return predict_with_aux(model, batch, amp="none", device=next(model.parameters()).device)

    return predict


def _evaluate(model, run, loaders, seeds: tuple[int, ...], profile, decile, labels, limit: int | None) -> list[dict[str, Any]]:
    import itertools

    import torch
    from MSTT.utils.conservation_evaluation import collect_conservation_predictions

    rows = []
    wanted = set(int(seed) for seed in seeds)
    for seed, dataset, loader in loaders:
        if int(seed) not in wanted:
            continue
        source = loader if limit is None else itertools.islice(loader, int(limit))
        with torch.no_grad():
            packed, diagnostics = collect_conservation_predictions(
                source,
                _predict_fn(model),
                criterion=run.criterion,
                device=run.device,
            )
        metrics, groups = _score_prediction(packed, diagnostics, run.std_y, dataset, profile, decile, labels)
        rows.append({"sampling_seed": int(seed), "metrics": metrics, "groups": groups})
    return rows


def _verify_replay(model, batch) -> float:
    import torch
    from MSTT.data.dataset import time_features

    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    x = batch["x"][:2]
    tod = tod[:2]
    dow = dow[:2]
    with torch.no_grad():
        official = model._encode(x, tod, dow)
        states = encode_hidden(model, x, tod, dow)
        normed = model.blocks[0].temporal_norm(states["h0"])
        branch = model.blocks[0].temporal(normed)
        replay = temporal_output(model.blocks[0].temporal, normed)
    hidden_gap = float((official - states["h_gate"]).abs().max())
    temporal_gap = float((branch - replay).abs().max())
    if hidden_gap > 1e-4 or temporal_gap > 1e-4:
        raise RuntimeError(f"replay diverges from the model: hidden {hidden_gap}, temporal {temporal_gap}")
    return max(hidden_gap, temporal_gap)


def _component_delta(parts: dict[str, np.ndarray], name: str):
    import torch

    if name == "C":
        values = parts["C"]
    elif name == "A":
        values = np.broadcast_to(parts["A"][None, :, :], parts["C"].shape).copy()
    else:
        raise ValueError(name)
    return torch.as_tensor(values, dtype=torch.float32)


def _path_predictions(model, batch, delta):
    import torch
    from MSTT.data.dataset import time_features

    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    x = batch["x"]
    observed = batch.get("x_raw")
    hidden = model._embed_shared(x, tod, dow)
    changed = hidden.clone()
    changed[..., -delta.shape[-1]:] = changed[..., -delta.shape[-1]:] - delta.to(hidden.device)
    block = model.blocks[0]
    identity = run_block(block, hidden)
    removed = run_block(block, changed)
    qk = run_block(block, hidden, temporal_qk=changed, temporal_v=hidden)
    value = run_block(block, hidden, temporal_qk=hidden, temporal_v=changed)
    temporal_only = run_block(block, hidden, temporal_hidden=changed)
    spatial_patch = dict(removed)
    spatial_patch["delta_s"] = identity["delta_s"]
    spatial_patch["hs"] = spatial_patch["ht"] + identity["delta_s"]
    spatial_patch["delta_f"] = block.dropout(block.ffn(block.ffn_norm(spatial_patch["hs"])))
    spatial_patch["hf"] = spatial_patch["hs"] + spatial_patch["delta_f"]
    ffn_patch = dict(removed)
    ffn_patch["delta_f"] = identity["delta_f"]
    ffn_patch["hf"] = ffn_patch["hs"] + identity["delta_f"]
    outputs = {}
    for name, states in {
        "input_remove": removed,
        "temporal_qk": qk,
        "temporal_v": value,
        "temporal_branch_input": temporal_only,
        "spatial_branch_patch": spatial_patch,
        "ffn_branch_patch": ffn_patch,
    }.items():
        if model.io_gate is None:
            states["h_gate"] = states["hf"]
        else:
            states["h_gate"], _gate = model.io_gate(states["h0"], states["hf"])
        states["h_norm"] = model.head.norm(states["h_gate"])
        _raw, final = __import__(
            "analysis.mstt_spatiotemporal_representation_audit.replay",
            fromlist=["predict_from_hidden"],
        ).predict_from_hidden(model, states, observed)
        outputs[name] = final
    return outputs


def _anova_hidden(mean: np.ndarray, count: np.ndarray) -> dict[str, float]:
    observed = np.flatnonzero(count > 0)
    values = mean[observed]
    global_mean = values.mean(axis=(0, 1))
    spatial = values.mean(axis=0) - global_mean
    temporal = values.mean(axis=1) - global_mean
    interaction = values - global_mean.reshape(1, 1, -1) - spatial.reshape(1, *spatial.shape) - temporal.reshape(temporal.shape[0], 1, temporal.shape[1])

    def energy(array: np.ndarray) -> float:
        return float(np.square(array).sum())

    total = energy(values)
    centered = energy(values - global_mean)
    spatial_energy = energy(np.broadcast_to(spatial.reshape(1, *spatial.shape), values.shape))
    temporal_energy = energy(np.broadcast_to(temporal.reshape(temporal.shape[0], 1, temporal.shape[1]), values.shape))
    return {
        "observed_slots": int(observed.size),
        "missing_slots": int(np.sum(count == 0)),
        "min_count": int(count[observed].min()) if observed.size else 0,
        "max_count": int(count[observed].max()) if observed.size else 0,
        "energy_total": total,
        "energy_centered": centered,
        "G_share": energy(np.broadcast_to(global_mean, values.shape)) / total if total else float("nan"),
        "S_share_centered": spatial_energy / centered if centered else float("nan"),
        "T_share_centered": temporal_energy / centered if centered else float("nan"),
        "I_share_centered": energy(interaction) / centered if centered else float("nan"),
        "spatial": spatial,
        "temporal": temporal,
        "interaction": interaction,
        "observed_index": observed,
    }


def run_frequency(spec: dict[str, Any]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MSTT_NUM_THREADS"] = "8"
    import torch
    from MSTT.data.dataset import build_loader, time_features
    from analysis.mstt_adaptive_embedding_deep_audit.evaluate_intervention import build_run, load_model, cache_loaders

    torch.set_num_threads(8)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible during a CPU-only intervention audit")
    frequency = spec["frequency"]
    print(f"dynamic start {frequency} limit={spec.get('limit_batches')}", flush=True)
    limit = spec.get("limit_batches")
    destination = cache_dir() / "dynamic" / frequency
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(spec["checkpoint"])
    before = sha256_file(checkpoint)
    run = build_run(Path(spec["directory"]), "cpu", ("train", "validation"))
    model, _payload = load_model(run, checkpoint)
    originals = _snapshot(model)
    features = build_features()
    calendar = build_calendar()
    classes = np.asarray(features["road_class_id"])
    profile = np.asarray(features["profile_288"])
    edits, nid_labels, c_labels, tod_labels, parts = _edits(originals, classes, calendar["net_mean"][:, 0])
    _restore(model, originals)
    loaders = cache_loaders(run, "validation")
    batch = next(iter(run.loaders["validation"]))
    replay_gap = _verify_replay(model, batch)
    labels = {"nid": nid_labels, "C": c_labels, "tod": tod_labels}
    summary = {"frequency": frequency, "replay_max_abs": replay_gap, "checkpoint_sha256": before}
    if not spec.get("skip_hidden"):
        _hidden_and_attention(model, run, parts, labels, classes, profile, destination, frequency, limit)
    if not spec.get("skip_interventions"):
        _interventions(model, run, loaders, originals, edits, labels, profile, features["flow_decile"], destination, frequency, limit, spec.get("tiers") or ("full", "screen"))
    if not spec.get("skip_paths"):
        _paths(model, run, loaders, parts, profile, features["flow_decile"], labels, destination, frequency, limit)
    after = sha256_file(checkpoint)
    if after != before:
        raise RuntimeError("checkpoint hash changed during the dynamic audit")
    summary["checkpoint_sha256_after"] = after
    write_json(destination / "summary.json", summary)
    return summary


def _hidden_and_attention(model, run, parts, labels, classes, profile, destination: Path, frequency: str, limit: int | None) -> None:
    import itertools

    import torch
    from MSTT.data.dataset import build_loader, time_features

    if (destination / "hidden_done.json").is_file() and limit is None:
        saved = json.loads((destination / "hidden_done.json").read_text(encoding="utf-8"))
        if int(saved.get("windows", 0)) >= 1000:
            return
    dataset = run.loaders["train"].dataset
    loader = build_loader(dataset, batch_size=32, shuffle=False, seed=42, num_workers=0)
    source = loader if limit is None else itertools.islice(loader, int(limit))
    width = int(model.config.d_model)
    nodes = int(model.config.num_nodes)
    layers = ("h0", "delta_t", "ht", "delta_s", "hs", "delta_f", "hf", "h_gate", "h_norm")
    sums = {name: np.zeros((288, nodes, width), dtype=np.float64) for name in layers}
    sumsq = {name: np.zeros((288, nodes), dtype=np.float64) for name in layers}
    counts = np.zeros(288, dtype=np.int64)
    weekend_sum = np.zeros((288, nodes, width), dtype=np.float64)
    weekend_count = np.zeros(288, dtype=np.int64)
    weekday_sum = np.zeros_like(weekend_sum)
    weekday_count = np.zeros_like(weekend_count)
    tau_sums = {tau: np.zeros((288, nodes, width), dtype=np.float64) for tau in (0, 5, 11)}
    tau_counts = {tau: np.zeros(288, dtype=np.int64) for tau in (0, 5, 11)}
    heads = int(model.blocks[0].temporal.num_heads)
    attention_sum = np.zeros((nodes, 12), dtype=np.float64)
    attention_count = 0
    matrix_sum = np.zeros((heads, 12, 12), dtype=np.float64)
    hour_sum = np.zeros((24, 12), dtype=np.float64)
    hour_count = np.zeros(24, dtype=np.int64)
    entropy_sum = np.zeros(nodes, dtype=np.float64)
    obs_entropy = np.zeros(3, dtype=np.float64)
    obs_count = np.zeros(3, dtype=np.int64)
    rng = np.random.default_rng(42)
    chosen = []
    for label in range(4):
        pool = np.flatnonzero(classes == label)
        chosen.append(rng.choice(pool, size=min(16, pool.size), replace=False))
    queries = np.sort(np.concatenate(chosen)).astype(np.int64)
    graph = np.load(run.config["graph_path"] if False else "") if False else None
    del graph
    from analysis.mstt_spatiotemporal_representation_audit.common import data_root
    with np.load(data_root() / "xuancheng26/training_data_3s/graph/r_graph.npz") as payload:
        adjacency = np.asarray(payload["adjacency"], dtype=np.float64)
    np.fill_diagonal(adjacency, 0.0)
    undirected = (adjacency + adjacency.T) > 0
    np.fill_diagonal(undirected, False)
    spatial_sum = np.zeros((queries.size, nodes), dtype=np.float64)
    spatial_count = 0
    query_tensor = torch.as_tensor(queries, dtype=torch.long)
    windows = 0
    for batch in source:
        tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
        with torch.no_grad():
            states = encode_hidden(model, batch["x"], tod, dow)
            weights = temporal_weights(model.blocks[0].temporal, model.blocks[0].temporal_norm(states["h0"]))
            spatial_input = model.blocks[0].spatial_norm(states["ht"])
            spatial = spatial_query_weights(model.blocks[0].spatial, spatial_input, query_tensor)
        last_slot = tod[:, -1].cpu().numpy().astype(np.int64)
        weekday = dow[:, 0].cpu().numpy().astype(np.int64)
        for name in layers:
            array = states[name][:, -1].float().cpu().numpy()
            for slot in np.unique(last_slot):
                mask = last_slot == slot
                sums[name][slot] += array[mask].sum(axis=0)
                sumsq[name][slot] += np.square(array[mask]).sum(axis=(0, -1))
        for slot in np.unique(last_slot):
            mask = last_slot == slot
            counts[slot] += int(mask.sum())
            weekend = mask & (weekday >= 5)
            week = mask & (weekday < 5)
            gate = states["h_gate"][:, -1].float().cpu().numpy()
            if weekend.any():
                weekend_sum[slot] += gate[weekend].sum(axis=0)
                weekend_count[slot] += int(weekend.sum())
            if week.any():
                weekday_sum[slot] += gate[week].sum(axis=0)
                weekday_count[slot] += int(week.sum())
        for tau in (0, 5, 11):
            slot = tod[:, tau].cpu().numpy().astype(np.int64)
            gate = states["h_gate"][:, tau].float().cpu().numpy()
            for value in np.unique(slot):
                mask = slot == value
                tau_sums[tau][value] += gate[mask].sum(axis=0)
                tau_counts[tau][value] += int(mask.sum())
        last = weights[:, :, :, -1, :].mean(dim=2).float().cpu().numpy()
        attention_sum += last.sum(axis=0)
        attention_count += int(last.shape[0])
        matrix_sum += weights.mean(dim=(0, 1)).float().cpu().numpy()
        entropy = -(np.clip(last, 1e-12, None) * np.log(np.clip(last, 1e-12, None))).sum(axis=-1)
        entropy_sum += entropy.sum(axis=0)
        hours = last_slot // 12
        for hour in np.unique(hours):
            mask = hours == hour
            hour_sum[hour] += last[mask].mean(axis=1).sum(axis=0)
            hour_count[hour] += int(mask.sum())
        obs = batch["x_raw"][:, -1, :, 5].numpy()
        bin_id = np.zeros(obs.shape, dtype=np.int64)
        bin_id[(obs >= 1) & (obs <= 4)] = 1
        bin_id[obs >= 5] = 2
        for bin_value in range(3):
            mask = bin_id == bin_value
            obs_entropy[bin_value] += float(entropy[mask].sum()) if mask.any() else 0.0
            obs_count[bin_value] += int(mask.sum())
        spatial_mean = spatial.mean(dim=(1, 2)).float().cpu().numpy().mean(axis=0)
        spatial_sum += spatial_mean
        spatial_count += 1
        windows += int(batch["x"].shape[0])
    means = {name: np.divide(sums[name], counts.reshape(-1, 1, 1), out=np.zeros_like(sums[name]), where=counts.reshape(-1, 1, 1) > 0) for name in layers}
    rows = []
    probe_rows = []
    for name in layers:
        stats = _anova_hidden(means[name], counts)
        residual = np.divide(sumsq[name], counts.reshape(-1, 1), out=np.zeros_like(sumsq[name]), where=counts.reshape(-1, 1) > 0)
        residual = residual - np.sum(np.square(means[name]), axis=-1)
        observed = counts > 0
        rows.append({
            "frequency": frequency,
            "layer": name,
            "windows": windows,
            "observed_slots": stats["observed_slots"],
            "missing_slots": stats["missing_slots"],
            "min_count": stats["min_count"],
            "max_count": stats["max_count"],
            "G_share_of_total": stats["G_share"],
            "S_share_of_centered": stats["S_share_centered"],
            "T_share_of_centered": stats["T_share_centered"],
            "I_share_of_centered": stats["I_share_centered"],
            "within_energy_mean": float(residual[observed].mean()) if observed.any() else float("nan"),
            "mean_norm": float(np.linalg.norm(means[name][observed], axis=-1).mean()) if observed.any() else float("nan"),
        })
        if name in {"h0", "ht", "hs", "h_gate"}:
            spatial = stats["spatial"]
            scores, _pred = regress(spatial, np.asarray(build_features()["mean"])[:, 0], fold_indices(nodes), kind="ridge")
            probe_rows.append({"frequency": frequency, "layer": name, "component": "spatial", "target": "inflow_mean", **scores})
    attention = attention_sum / max(attention_count, 1)
    matrix = matrix_sum / max(attention_count, 1)
    pattern_rows = []
    for head in range(matrix.shape[0]):
        for query in range(12):
            for key in range(12):
                pattern_rows.append({
                    "frequency": frequency,
                    "head": head,
                    "query": query,
                    "key": key,
                    "weight": float(matrix[head, query, key]),
                    "windows": windows,
                })
    for delay in range(12):
        pattern_rows.append({
            "frequency": frequency,
            "head": "mean",
            "query": 11,
            "key": 11 - delay,
            "delay": delay,
            "weight": float(attention[:, 11 - delay].mean()),
            "windows": windows,
        })
    alignment = []
    for feature_name, feature in {
        "nid": originals_from_labels(model)["nid"] if False else model.embedding.node_embedding.weight.detach().float().cpu().numpy(),
        "A": parts["A"],
        "C_pca16": parts["C"].transpose(1, 0, 2).reshape(nodes, -1),
    }.items():
        rank = 16 if feature_name == "C_pca16" else None
        column_scores = []
        for column in range(attention.shape[1]):
            scores, _pred = regress(feature, attention[:, column], fold_indices(nodes), kind="ridge", rank=rank)
            column_scores.append(scores["r2"])
        alignment.append({
            "frequency": frequency,
            "feature_set": feature_name,
            "target": "temporal_attention_last_query",
            "r2": float(np.nanmean(column_scores)),
            "windows": windows,
        })
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    attention_labels = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(attention)
    alignment.append({
        "frequency": frequency,
        "feature_set": "temporal_attention",
        "target": "ari_vs_nid_k4",
        "r2": float(adjusted_rand_score(labels["nid"], attention_labels)),
        "windows": windows,
    })
    alignment.append({
        "frequency": frequency,
        "feature_set": "temporal_attention",
        "target": "ari_vs_C_k4",
        "r2": float(adjusted_rand_score(labels["C"], attention_labels)),
        "windows": windows,
    })
    spatial_mean = spatial_sum / max(spatial_count, 1)
    spatial_rows = []
    hops = []
    for local, road in enumerate(queries):
        distance = _hops(undirected, int(road))
        weights = spatial_mean[local]
        upstream = adjacency[:, road] > 0
        downstream = adjacency[road] > 0
        spatial_rows.append({
            "frequency": frequency,
            "road_index": int(road),
            "road_class": int(classes[road]),
            "self_mass": float(weights[road]),
            "upstream_mass": float(weights[upstream].sum()),
            "downstream_mass": float(weights[downstream].sum()),
            "hop1_mass": float(weights[distance == 1].sum()),
            "hop2_mass": float(weights[distance == 2].sum()),
            "hop3plus_mass": float(weights[distance >= 3].sum()),
            "same_class_mass": float(weights[classes == classes[road]].sum()),
            "entropy": float(-(np.clip(weights, 1e-12, None) * np.log(np.clip(weights, 1e-12, None))).sum()),
            "windows": windows,
        })
        hops.append(distance)
    hour_rows = [{
        "frequency": frequency,
        "hour": hour,
        "count": int(hour_count[hour]),
        "mean_weight_newest": float(hour_sum[hour, 11] / hour_count[hour]) if hour_count[hour] else float("nan"),
        "mean_weight_oldest": float(hour_sum[hour, 0] / hour_count[hour]) if hour_count[hour] else float("nan"),
    } for hour in range(24)]
    obs_rows = [{
        "frequency": frequency,
        "observation_bin": label,
        "entropy_mean": float(obs_entropy[index] / obs_count[index]) if obs_count[index] else float("nan"),
        "count": int(obs_count[index]),
    } for index, label in enumerate(("0", "1-4", ">=5"))]
    tau_rows = []
    for tau, store in tau_sums.items():
        mean = np.divide(store, tau_counts[tau].reshape(-1, 1, 1), out=np.zeros_like(store), where=tau_counts[tau].reshape(-1, 1, 1) > 0)
        both = (tau_counts[tau] > 0) & (tau_counts[11] > 0)
        if tau != 11 and both.any():
            reference = np.divide(tau_sums[11], tau_counts[11].reshape(-1, 1, 1), out=np.zeros_like(tau_sums[11]), where=tau_counts[11].reshape(-1, 1, 1) > 0)
            gap = np.linalg.norm(mean[both] - reference[both], axis=-1).mean()
        else:
            gap = 0.0
        tau_rows.append({"frequency": frequency, "tau": tau, "observed_slots": int(np.sum(tau_counts[tau] > 0)), "mean_l2_vs_last": float(gap)})
    write_csv(destination / "hidden_layer_decomposition.csv", rows)
    write_csv(destination / "hidden_layer_statistical_probes.csv", probe_rows)
    write_csv(destination / "temporal_attention_patterns.csv", pattern_rows + hour_rows + obs_rows)
    write_csv(destination / "spatial_attention_patterns.csv", spatial_rows)
    write_csv(destination / "attention_representation_alignment.csv", alignment)
    write_csv(destination / "hidden_tau_comparison.csv", tau_rows)
    np.savez_compressed(
        destination / "hidden_means.npz",
        counts=counts,
        h0=means["h0"].astype(np.float32),
        ht=means["ht"].astype(np.float32),
        hs=means["hs"].astype(np.float32),
        h_gate=means["h_gate"].astype(np.float32),
        attention=attention.astype(np.float32),
        queries=queries,
    )
    _cluster_hidden(means["h_gate"], counts, labels, frequency, destination)
    write_json(destination / "hidden_done.json", {"windows": windows, "replay_checked": True})


def originals_from_labels(model):
    return {}


def _hops(undirected: np.ndarray, source: int) -> np.ndarray:
    distance = np.full(undirected.shape[0], -1, dtype=np.int16)
    distance[source] = 0
    frontier = np.asarray([source])
    step = 0
    while frontier.size and step < 8:
        step += 1
        neighbors = np.flatnonzero(undirected[frontier].any(axis=0))
        neighbors = neighbors[distance[neighbors] < 0]
        distance[neighbors] = step
        frontier = neighbors
    return distance


def _cluster_hidden(mean: np.ndarray, counts: np.ndarray, labels: dict[str, np.ndarray], frequency: str, destination: Path) -> None:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    observed = np.flatnonzero(counts > 0)
    values = mean[observed]
    global_mean = values.mean(axis=(0, 1))
    spatial = values.mean(axis=0) - global_mean
    temporal = values.mean(axis=1) - global_mean
    interaction = values - global_mean - spatial.reshape(1, *spatial.shape) - temporal.reshape(temporal.shape[0], 1, temporal.shape[1])
    road = interaction.transpose(1, 0, 2).reshape(interaction.shape[1], -1)
    road_z = StandardScaler().fit_transform(road)
    road_pca = PCA(n_components=16, random_state=42).fit_transform(road_z)
    time = interaction.reshape(interaction.shape[0], -1)
    time_pca = PCA(n_components=min(8, time.shape[0] - 1), random_state=42).fit_transform(StandardScaler().fit_transform(time))
    metrics = []
    assignments = []
    for k in (2, 4, 6, 8, 12, 16):
        road_labels = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(road_pca)
        time_labels = MiniBatchKMeans(n_clusters=min(k, time_pca.shape[0]), random_state=42, n_init=10).fit_predict(time_pca)
        metrics.append({
            "frequency": frequency,
            "scope": "road_interaction",
            "k": k,
            "ari_vs_nid_k4": float(adjusted_rand_score(labels["nid"], road_labels)) if k == 4 else "",
            "ari_vs_class_not_applicable": "",
            "size_min": int(np.bincount(road_labels).min()),
            "size_max": int(np.bincount(road_labels).max()),
        })
        metrics.append({
            "frequency": frequency,
            "scope": "tod_interaction",
            "k": k,
            "ari_vs_tod_embedding_k4": float(adjusted_rand_score(labels["tod"][observed], time_labels)) if k == 4 else "",
            "size_min": int(np.bincount(time_labels).min()),
            "size_max": int(np.bincount(time_labels).max()),
        })
        if k == 4:
            for road, label in enumerate(road_labels):
                assignments.append({"frequency": frequency, "scope": "road", "k": 4, "road_index": road, "cluster_id": int(label)})
            for position, label in enumerate(time_labels):
                slot = int(observed[position])
                assignments.append({"frequency": frequency, "scope": "tod", "k": 4, "tod_index": slot, "clock_time": clock_time(slot), "cluster_id": int(label)})
    cells = interaction.reshape(-1, interaction.shape[-1])
    cell_metrics = []
    for k in (2, 4, 8, 16, 32):
        cell_labels = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=4096, n_init=3).fit_predict(cells)
        cell_metrics.append({"frequency": frequency, "scope": "road_time_pair", "k": k, "rows": int(cells.shape[0])})
        if k == 4:
            reshaped = cell_labels.reshape(interaction.shape[0], interaction.shape[1])
            for position, slot in enumerate(observed):
                counts_per_cluster = np.bincount(reshaped[position], minlength=4)
                cell_metrics.append({
                    "frequency": frequency,
                    "scope": "tod_marginal_k4",
                    "tod_index": int(slot),
                    "clock_time": clock_time(int(slot)),
                    **{f"cluster_{index}": int(counts_per_cluster[index]) for index in range(4)},
                })
    write_csv(destination / "hidden_st_clustering_metrics.csv", metrics + cell_metrics)
    write_csv(destination / "hidden_st_cluster_assignments.csv", assignments)


def _interventions(model, run, loaders, originals, edits, labels, profile, decile, destination: Path, frequency: str, limit, tiers) -> None:
    rows = []
    groups = []
    for name, tier, arrays in edits:
        if tier == "meta" or tier not in tiers:
            continue
        marker = destination / f"intervention_{name}.json"
        if marker.is_file() and limit is None:
            saved = json.loads(marker.read_text(encoding="utf-8"))
            rows.extend(saved["metrics"])
            groups.extend(saved["groups"])
            continue
        seeds = FULL_SEEDS if tier == "full" and limit is None else (42,)
        started = time.perf_counter()
        _apply(model, originals, arrays)
        scored = _evaluate(model, run, loaders, seeds, profile, decile, labels, limit)
        _restore(model, originals)
        elapsed = time.perf_counter() - started
        metric_rows = []
        group_rows = []
        for item in scored:
            metric_rows.append({
                "frequency": frequency,
                "intervention_id": name,
                "tier": tier,
                "sampling_seed": item["sampling_seed"],
                "elapsed_sec": elapsed,
                "limit_batches": limit or "",
                **item["metrics"],
            })
            for group in item["groups"]:
                group_rows.append({"frequency": frequency, "intervention_id": name, "sampling_seed": item["sampling_seed"], **group})
        if limit is None:
            write_json(marker, {"metrics": metric_rows, "groups": group_rows})
        rows.extend(metric_rows)
        groups.extend(group_rows)
        print(f"intervention {frequency} {name} {elapsed:.1f}s", flush=True)
    _restore(model, originals)
    identity = _evaluate(model, run, loaders, FULL_SEEDS if limit is None else (42,), profile, decile, labels, limit)
    identity_rows = [{"frequency": frequency, "intervention_id": "identity", "tier": "full", "sampling_seed": item["sampling_seed"], **item["metrics"]} for item in identity]
    identity_groups = [{"frequency": frequency, "intervention_id": "identity", "sampling_seed": item["sampling_seed"], **group} for item in identity for group in item["groups"]]
    write_csv(destination / "frozen_intervention_results.csv", identity_rows + rows)
    write_csv(destination / "scenario_intervention_results.csv", identity_groups + groups)
    _nonadditive(identity_rows + rows, destination)


def _nonadditive(rows: list[dict[str, Any]], destination: Path) -> None:
    index = {(row["intervention_id"], int(row["sampling_seed"])): row for row in rows}
    pairs = (
        ("nid_zero", "adaptive_remove_A", "combo_nid0_remove_A"),
        ("tod_zero", "dow_zero", "combo_tod0_dow0"),
        ("tod_zero", "adaptive_remove_C", "combo_tod0_remove_C"),
        ("nid_zero", "adaptive_remove_C", "combo_nid0_remove_C"),
        ("nid_zero", "adaptive_zero", "combo_nid0_adaptive0"),
        ("nid_zero", "tod_zero", "combo_nid0_tod0"),
    )
    out = []
    seeds = sorted({int(row["sampling_seed"]) for row in rows})
    for left, right, both in pairs:
        for seed in seeds:
            if not all(key in index for key in (("identity", seed), (left, seed), (right, seed), (both, seed))):
                continue
            base = float(index[("identity", seed)]["inflow_mae"])
            out.append({
                "sampling_seed": seed,
                "left": left,
                "right": right,
                "both": both,
                "mae_identity": base,
                "mae_left": float(index[(left, seed)]["inflow_mae"]),
                "mae_right": float(index[(right, seed)]["inflow_mae"]),
                "mae_both": float(index[(both, seed)]["inflow_mae"]),
                "nonadditive_j": float(index[(both, seed)]["inflow_mae"]) - float(index[(left, seed)]["inflow_mae"]) - float(index[(right, seed)]["inflow_mae"]) + base,
            })
    write_csv(destination / "combined_intervention_results.csv", out)


def _paths(model, run, loaders, parts, profile, decile, labels, destination: Path, frequency: str, limit: int | None) -> None:
    import itertools

    import torch
    from MSTT.data.dataset import time_features

    if (destination / "paths_done.json").is_file() and limit is None:
        saved = json.loads((destination / "paths_done.json").read_text(encoding="utf-8"))
        if int(saved.get("windows", 0)) >= 1000:
            return
    rows = []
    for component in ("A", "C"):
        delta = _component_delta(parts, component)
        for seed, _dataset, loader in loaders:
            if int(seed) != 42:
                continue
            collected: dict[str, list] = {}
            truths = []
            source = loader if limit is None else itertools.islice(loader, int(limit))
            for batch in source:
                tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
                with torch.no_grad():
                    outputs = _path_predictions(model, batch, delta)
                    identity = model.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"))["final_pred"]
                truths.append(batch["y_raw"].detach().cpu().numpy())
                outputs = {"identity": identity, **outputs}
                for name, final in outputs.items():
                    physical = run.criterion.denormalize(final.float()).detach().cpu().numpy()
                    collected.setdefault(name, []).append(physical)
            truth = np.concatenate(truths, axis=0)
            if truth.ndim == 4 and truth.shape[1] == 1:
                truth = truth[:, 0]
            for name, pieces in collected.items():
                pred = np.concatenate(pieces, axis=0)
                error = pred - truth
                rows.append({
                    "frequency": frequency,
                    "component": component,
                    "path_id": name,
                    "sampling_seed": int(seed),
                    "window_count": int(pred.shape[0]),
                    "inflow_mae": float(np.mean(np.abs(error[..., 0]))),
                    "all_state_mae": float(np.mean(np.abs(error))),
                    "inflow_bias": float(error[..., 0].mean()),
                    "negative_prediction_fraction": float(np.mean(pred < 0)),
                    "meaning": "branch patches are out-of-distribution splices of two forwards; they are not retrained models",
                })
    write_csv(destination / "path_specific_intervention_results.csv", rows)
    write_json(destination / "paths_done.json", {"rows": len(rows), "windows": int(rows[0]["window_count"]) if rows else 0})


def run_dynamic(*, frequencies: tuple[str, ...] | None = None, workers: int = 4, limit_batches: int | None = None, tiers: tuple[str, ...] = ("full", "screen")) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    specs = []
    for row in inventory():
        if row.get("role") != "primary" or row.get("status") != "completed":
            continue
        if frequencies and row.get("frequency") not in frequencies:
            continue
        checkpoint = Path(row["directory"]) / "best_checkpoint.pt"
        specs.append({
            "frequency": row["frequency"],
            "directory": row["directory"],
            "checkpoint": str(checkpoint),
            "limit_batches": limit_batches,
            "tiers": tiers,
        })
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(specs)), mp_context=context) as pool:
        results = list(pool.map(_guarded, specs))
    _merge_dynamic()
    failed = [item for item in results if item.get("status") == "error"]
    print(json.dumps({"ok": len(results) - len(failed), "failed": failed}, ensure_ascii=False), flush=True)


def _guarded(spec: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"status": "completed", **run_frequency(spec)}
    except Exception as exc:
        import traceback
        destination = cache_dir() / "dynamic" / spec["frequency"]
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "error.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        return {"status": "error", "frequency": spec["frequency"], "error": repr(exc)}


def _merge_dynamic() -> None:
    from analysis.mstt_spatiotemporal_representation_audit.common import OUT

    mapping = {
        "hidden_layer_decomposition.csv": "hidden_layer_decomposition.csv",
        "hidden_layer_statistical_probes.csv": "hidden_layer_statistical_probes.csv",
        "hidden_st_clustering_metrics.csv": "hidden_st_clustering_metrics.csv",
        "hidden_st_cluster_assignments.csv": "hidden_st_cluster_assignments.csv",
        "temporal_attention_patterns.csv": "temporal_attention_patterns.csv",
        "spatial_attention_patterns.csv": "spatial_attention_patterns.csv",
        "attention_representation_alignment.csv": "attention_representation_alignment.csv",
        "frozen_intervention_results.csv": "frozen_intervention_results.csv",
        "scenario_intervention_results.csv": "scenario_intervention_results.csv",
        "combined_intervention_results.csv": "combined_intervention_results.csv",
        "path_specific_intervention_results.csv": "path_specific_intervention_results.csv",
    }
    root = cache_dir() / "dynamic"
    for source, dest in mapping.items():
        rows = []
        if root.is_dir():
            for path in sorted(root.iterdir()):
                rows.extend(read_csv(path / source))
        write_csv(OUT / dest, rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--frequencies", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--tiers", nargs="*", default=["full", "screen"])
    args = parser.parse_args()
    run_dynamic(
        frequencies=tuple(args.frequencies) if args.frequencies else None,
        workers=args.workers,
        limit_batches=args.limit_batches,
        tiers=tuple(args.tiers),
    )
