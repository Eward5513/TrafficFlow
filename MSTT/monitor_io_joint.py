"""Compact diagnostics for the TSF input-output gate and the joint lower bound.

Training keeps the existing forward. These helpers run under ``eval`` and
``no_grad`` on fixed probes or on a finished checkpoint, then keep reductions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from data_root import data_root
from MSTT.config import STATE_CHANNELS
from MSTT.data.dataset import time_features
from MSTT.model.conservation import (
    JOINT_FEASIBILITY_ATOL,
    conservation_residual,
    project_conservation,
    project_joint_lower_bound,
    slice_observed_states,
)
from MSTT.model.conservation import _select_active_set

_EPS = 1e-8
_GATE_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001)


def _stats(values: torch.Tensor) -> dict[str, Any]:
    flat = values.detach().float().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    if int(finite.numel()) == 0:
        return {"count": 0, "missing": True}
    quantiles = torch.quantile(finite.detach().float().cpu(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float32))
    return {
        "count": int(finite.numel()),
        "mean": float(finite.mean()),
        "std": float(finite.std(unbiased=False)),
        "rms": float(finite.square().mean().sqrt()),
        "p05": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "fraction_below_0.05": float((finite < 0.05).float().mean()),
        "fraction_above_0.95": float((finite > 0.95).float().mean()),
    }


def _rms(values: torch.Tensor) -> float:
    finite = values.detach().float()
    finite = finite[torch.isfinite(finite)]
    if int(finite.numel()) == 0:
        return float("nan")
    return float(finite.square().mean().sqrt())


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    denom = float(a.norm() * b.norm())
    if denom == 0.0 or not np.isfinite(denom):
        return float("nan")
    return float(torch.dot(a, b) / denom)


def _pearson(left: torch.Tensor, right: torch.Tensor) -> float | None:
    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    mask = torch.isfinite(a) & torch.isfinite(b)
    if int(mask.sum()) < 2:
        return None
    a = a[mask]
    b = b[mask]
    a = a - a.mean()
    b = b - b.mean()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return None
    return float(torch.dot(a, b) / denom)


def load_penetration_index(dataset_id: str) -> dict[str, Any]:
    path = (
        data_root()
        / "xuancheng26/training_data_3s/datasets"
        / dataset_id
        / "penetration_schedule.json"
    )
    if not path.is_file():
        return {"available": False, "reason": f"{path} is missing", "nominal_observation_key": "p5_p15"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    segment_seconds = int(payload["segment_seconds"])
    slots = segment_seconds // 300
    if slots < 1 or segment_seconds % 300 != 0:
        return {"available": False, "reason": f"segment_seconds={segment_seconds} is not a multiple of 300"}
    table: dict[tuple[str, int], float] = {}
    for row in payload["segments"]:
        table[(str(row["date"]), int(row["segment_index"]))] = float(row["p"])
    return {
        "available": True,
        "path": path.as_posix(),
        "schedule_sha256": payload.get("schedule_sha256"),
        "schedule_seed": payload.get("schedule_seed"),
        "mode": payload.get("mode"),
        "slots_per_segment": slots,
        "p_min": payload.get("p_min"),
        "p_max": payload.get("p_max"),
        "table": table,
        "note": "segment draw p from penetration_schedule.json; sampling seeds 42–46 share this schedule",
    }


def penetration_at(index: Mapping[str, Any], date: str, slot: int) -> dict[str, Any]:
    if not index.get("available"):
        return {"available": False, "reason": index.get("reason"), "nominal_observation_key": "p5_p15"}
    slots = int(index["slots_per_segment"])
    segment = int(slot) // slots
    value = index["table"].get((str(date), segment))
    if value is None:
        return {"available": False, "reason": f"no schedule row for {date} segment {segment}", "date": date, "slot": int(slot)}
    return {
        "available": True,
        "date": str(date),
        "slot": int(slot),
        "segment_index": segment,
        "p": value,
        "source": "penetration_schedule.json",
    }


def training_inflow_decile_edges(x_raw: np.ndarray) -> np.ndarray:
    """Per-road decile edges of the last observed inflow on the open training set."""
    inflow = np.asarray(x_raw[:, -1, :, 0], dtype=np.float64)
    return np.quantile(inflow, np.linspace(0.1, 0.9, 9), axis=0)


def _decile(value: torch.Tensor, edges: np.ndarray) -> torch.Tensor:
    limits = torch.as_tensor(edges, device=value.device, dtype=torch.float32)
    # edges: [9, N], value: [N]
    return torch.sum(value.unsqueeze(0) > limits, dim=0)


def neighbor_rms(hidden: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> float | None:
    if int(src.numel()) == 0:
        return None
    last = hidden[:, -1]
    difference = last[:, src] - last[:, dst]
    return _rms(difference)


def summarize_tsf_gate(
    h0: torch.Tensor,
    h1: torch.Tensor,
    gate: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    graph_src: torch.Tensor | None = None,
    graph_dst: torch.Tensor | None = None,
    decile_edges: np.ndarray | None = None,
    hourly_mean: np.ndarray | None = None,
    penetration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reductions of one probe batch. ``G`` is not written out in full."""
    delta = h1 - h0
    update = gate * delta
    hout = h0 + update
    report: dict[str, Any] = {
        "applicable": True,
        "field": "tsf_io_gate",
        "formula": "Hout = H0 + G * (H1 - H0)",
        "gate": _stats(gate),
        "time_step_mean": [float(gate[:, step].mean()) for step in range(int(gate.shape[1]))],
        "channel_mean": [float(item) for item in gate.mean(dim=(0, 1, 2)).detach().float().cpu().tolist()],
        "channel_std": [float(item) for item in gate.std(dim=(0, 1, 2), unbiased=False).detach().float().cpu().tolist()],
        "rms": {
            "H0": _rms(h0),
            "H1": _rms(h1),
            "delta": _rms(delta),
            "update": _rms(update),
            "Hout": _rms(hout),
        },
        "update_over_delta": _rms(update) / (_rms(delta) + _EPS),
        "update_over_h0": _rms(update) / (_rms(h0) + _EPS),
        "cosine_h0_h1": _cosine(h0, h1),
        "temporal_step_rms": {
            "H0": _rms(h0[:, 1:] - h0[:, :-1]),
            "H1": _rms(h1[:, 1:] - h1[:, :-1]),
            "Hout": _rms(hout[:, 1:] - hout[:, :-1]),
        },
    }
    report["gate_active_but_delta_small"] = bool(
        report["gate"]["std"] > 0.05 and report["rms"]["delta"] < 0.05 * max(report["rms"]["H0"], _EPS)
    )
    if graph_src is not None and graph_dst is not None:
        report["neighbor_representation_rms"] = {
            "H0": neighbor_rms(h0, graph_src, graph_dst),
            "H1": neighbor_rms(h1, graph_src, graph_dst),
            "Hout": neighbor_rms(hout, graph_src, graph_dst),
            "note": "RMS of last-step hidden differences across graph edges, self-loops excluded",
        }
    raw = batch.get("x_raw")
    if raw is None or int(raw.shape[-1]) < 6:
        report["observation"] = {"available": False, "reason": "x_raw does not contain speed and count"}
    else:
        count = raw[:, -1, :, 5].detach().float()
        speed = raw[:, -1, :, 4].detach().float()
        observed = count > 0
        last_gate = gate[:, -1].mean(dim=-1)
        inflow_change = (raw[:, -1, :, 0] - raw[:, -2, :, 0]).abs()
        report["observation"] = {
            "available": True,
            "units": "physical vehicle counts and km/h at the last input slot",
            "count_zero": {
                "roads": int((~observed).sum()),
                "gate_mean": None if int((~observed).sum()) == 0 else float(last_gate[~observed].mean()),
                "update_rms": None if int((~observed).sum()) == 0 else _rms(update[:, -1][~observed]),
            },
            "count_positive": {
                "roads": int(observed.sum()),
                "gate_mean": None if int(observed.sum()) == 0 else float(last_gate[observed].mean()),
                "update_rms": None if int(observed.sum()) == 0 else _rms(update[:, -1][observed]),
                "speed_mean": None if int(observed.sum()) == 0 else float(speed[observed].mean()),
            },
            "abs_inflow_change_pearson_with_gate": _pearson(inflow_change, last_gate),
        }
        if decile_edges is not None:
            inflow = raw[:, -1, :, 0].detach().float()
            # Probe batches are small. Average gate inside each global-road decile.
            bins = []
            for sample in range(int(inflow.shape[0])):
                labels = _decile(inflow[sample], decile_edges)
                for decile in range(10):
                    chosen = labels == decile
                    if int(chosen.sum()) == 0:
                        continue
                    bins.append((decile, float(last_gate[sample, chosen].mean()), int(chosen.sum())))
            merged: dict[int, list[float]] = {}
            counts: dict[int, int] = {}
            for decile, mean, roads in bins:
                merged.setdefault(decile, []).append(mean)
                counts[decile] = counts.get(decile, 0) + roads
            report["training_inflow_decile"] = {
                "source": "last-slot inflow quantiles of the open training sampling seed",
                "gate_mean": {str(key): float(np.mean(value)) for key, value in merged.items()},
                "roads": {str(key): counts[key] for key in counts},
            }
        if hourly_mean is not None and "target_slot" in batch:
            slot = int(batch["target_slot"].reshape(-1)[0])
            hour = slot // 12
            center = torch.as_tensor(hourly_mean[:, hour, 0], device=raw.device, dtype=torch.float32)
            deviation = raw[:, -1, :, 0].detach().float() - center
            report["historical_hour_deviation"] = {
                "source": "shared/inflow_statistics hourly_raw training mean; offline analysis only",
                "hour": hour,
                "pearson_with_gate": _pearson(deviation.abs(), last_gate),
                "mean_abs_deviation": float(deviation.abs().mean()),
            }
    if penetration is not None and "target_slot" in batch and batch.get("date") is not None:
        start = int(batch["window_start_slot"].reshape(-1)[0])
        end = int(batch["target_slot"].reshape(-1)[0])
        date = str(batch["date"])
        opened = penetration_at(penetration, date, start)
        closed = penetration_at(penetration, date, end)
        report["penetration"] = {
            "window_start": opened,
            "history_end": closed,
            "cross_segment": bool(
                opened.get("available") and closed.get("available") and opened.get("segment_index") != closed.get("segment_index")
            ),
        }
    elif penetration is not None:
        report["penetration"] = {"available": False, "reason": "probe batch has no date for the schedule join"}
    return report


def _error_summary(prediction: torch.Tensor, truth: torch.Tensor) -> dict[str, Any]:
    error = (prediction - truth).abs()
    signed = prediction - truth
    per_state = {}
    for index, name in enumerate(STATE_CHANNELS):
        per_state[name] = {
            "mae": float(error[..., index].mean()),
            "signed_bias": float(signed[..., index].mean()),
            "negative_fraction": float((prediction[..., index] < 0).float().mean()),
            "negative_fraction_atol_1e-4": float((prediction[..., index] < -1e-4).float().mean()),
        }
    return {"mae": float(error.mean()), "per_state": per_state, "roads": int(prediction.shape[0] * prediction.shape[1])}


def summarize_joint_projection(
    projection,
    features: torch.Tensor,
    raw_normalized: torch.Tensor,
    observed_raw: torch.Tensor,
    truth: torch.Tensor,
) -> dict[str, Any]:
    """Three physical stages for one already-aligned last-step batch."""
    if not projection.joint_obs_lower_bound:
        return {"applicable": False, "reason": "joint_obs_lower_bound is off"}
    with torch.autocast(device_type=raw_normalized.device.type, enabled=False):
        raw_fp32 = raw_normalized.float()
        weights = projection.mlp(torch.cat((features.float(), raw_fp32), dim=-1)).softmax(dim=-1)
        head = raw_fp32 * projection.target_std + projection.target_mean
        equality = project_conservation(head, weights)
        states = slice_observed_states(observed_raw).float()
        joint, info = project_joint_lower_bound(head, weights, states, caller="RunMonitor joint diagnostic")
        lower = states.clamp_min(0)
        choice, _feasible, _extra = _select_active_set(
            head.detach().double(), weights.detach().double(), lower.detach().double(), atol=JOINT_FEASIBILITY_ATOL,
        )
    truth = truth.float()
    head_error = (head - truth).abs()
    equality_error = (equality - truth).abs()
    joint_error = (joint - truth).abs()
    equality_feasible = (equality >= (lower - JOINT_FEASIBILITY_ATOL)).all(dim=-1) & (
        conservation_residual(equality).abs() <= JOINT_FEASIBILITY_ATOL
    )
    violated = ~equality_feasible
    improved = (joint_error < equality_error - 1e-6).float()
    same = (joint_error - equality_error).abs() <= 1e-6
    worse = (joint_error > equality_error + 1e-6).float()
    active = ((choice.unsqueeze(-1) >> torch.arange(4, device=choice.device)) & 1).bool()
    stuck = (joint - lower).abs() <= JOINT_FEASIBILITY_ATOL
    histogram = torch.bincount(choice.reshape(-1), minlength=16)
    per_state = {}
    for index, name in enumerate(STATE_CHANNELS):
        per_state[name] = {
            "stuck_fraction": float(stuck[..., index].float().mean()),
            "solver_active_fraction": float(active[..., index].float().mean()),
            "joint_minus_equality_on_violations": (
                None if int(violated.sum()) == 0 else float((joint_error - equality_error)[..., index][violated].mean())
            ),
            "improved_fraction_on_violations": None if int(violated.sum()) == 0 else float(improved[..., index][violated].mean()),
            "unchanged_fraction_on_violations": None if int(violated.sum()) == 0 else float(same[..., index][violated].float().mean()),
            "worse_fraction_on_violations": None if int(violated.sum()) == 0 else float(worse[..., index][violated].mean()),
        }
    observed_negative = states < 0
    return {
        "applicable": True,
        "field": "joint_obs_lower_bound",
        "units": "vehicle counts",
        "screening_atol": JOINT_FEASIBILITY_ATOL,
        "solver": {key: info[key] for key in info if not isinstance(info[key], torch.Tensor)},
        "stages": {
            "head": _error_summary(head, truth),
            "equality": _error_summary(equality, truth),
            "joint": _error_summary(joint, truth),
        },
        "below_observation_fraction": {
            "head": float((head < lower - JOINT_FEASIBILITY_ATOL).float().mean()),
            "equality": float((equality < lower - JOINT_FEASIBILITY_ATOL).float().mean()),
            "joint": float((joint < lower - JOINT_FEASIBILITY_ATOL).float().mean()),
        },
        "conservation_abs": {
            "head": {"mean": float(conservation_residual(head).abs().mean()), "max": float(conservation_residual(head).abs().max())},
            "equality": {"mean": float(conservation_residual(equality).abs().mean()), "max": float(conservation_residual(equality).abs().max())},
            "joint": {"mean": float(conservation_residual(joint).abs().mean()), "max": float(conservation_residual(joint).abs().max())},
        },
        "observed_negative_fraction": float(observed_negative.float().mean()),
        "observed_conservation_abs_mean": float(conservation_residual(states).abs().mean()),
        "lower_zero_fraction": float((lower == 0).float().mean()),
        "lower_positive_fraction": float((lower > 0).float().mean()),
        "equality_already_feasible_fraction": float(equality_feasible.float().mean()),
        "max_abs_joint_minus_equality_where_equality_feasible": (
            None if int(equality_feasible.sum()) == 0 else float((joint - equality).abs()[equality_feasible].max())
        ),
        "active_set_counts": [int(item) for item in histogram.tolist()],
        "stuck_channel_count_histogram": [int(item) for item in torch.bincount(stuck.sum(dim=-1).reshape(-1), minlength=5).tolist()],
        "per_state": per_state,
        "weight_summary": _stats(weights),
        "roads": int(head.shape[0] * head.shape[1]),
    }


class _ModeAccumulator:
    def __init__(self) -> None:
        self.abs = torch.zeros(4, dtype=torch.float64)
        self.count = 0
        self.inflow_abs = 0.0
        self.paired_inflow = {name: 0.0 for name in ("g0", "g05", "g1", "channel_mean")}

    def add(self, error: torch.Tensor) -> None:
        self.abs += error.sum(dim=(0, 1)).detach().double().cpu()
        self.count += int(error.shape[0] * error.shape[1])
        self.inflow_abs += float(error[..., 0].sum())

    def row(self) -> dict[str, Any]:
        if self.count == 0:
            return {"roads": 0, "missing": True}
        mean = self.abs / self.count
        return {
            "roads": self.count,
            "mae": float(mean.mean()),
            "inflow_mae": self.inflow_abs / self.count,
            "per_state_mae": {name: float(mean[index]) for index, name in enumerate(STATE_CHANNELS)},
        }


def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def replay_gate_modes(model, loader, run) -> dict[str, Any]:
    """Score fixed gates from one H0/H1 on validation seeds. Seed 42 calibrates the channel mean."""
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    device = run.device
    was_training = model.training
    channel_total = torch.zeros(int(model.config.d_model), device=device, dtype=torch.float64)
    channel_count = 0
    per_seed: dict[str, dict[str, _ModeAccumulator]] = {}
    buckets = {f"{_GATE_BINS[index]:.1f}-{_GATE_BINS[index + 1]:.1f}": {"roads": 0, "g0": 0.0, "g1": 0.0} for index in range(5)}
    try:
        model.eval()
        with torch.no_grad():
            for seed, single in iter_sampling_loaders(loader):
                if int(seed) != 42:
                    continue
                for batch in single:
                    moved = _move_batch(batch, device)
                    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
                    h0 = model._embed_shared(moved["x"], tod, dow)
                    h1 = model.blocks[0](h0)
                    _hidden, gate = model.io_gate(h0, h1)
                    channel_total += gate.detach().double().sum(dim=(0, 1, 2))
                    channel_count += int(gate.shape[0] * gate.shape[1] * gate.shape[2])
            if channel_count == 0:
                raise RuntimeError("validation seed 42 produced no TSF gate values")
            channel_mean = (channel_total / channel_count).to(dtype=next(model.parameters()).dtype)
            for seed, single in iter_sampling_loaders(loader):
                accum = {name: _ModeAccumulator() for name in ("learned", "g0", "g05", "g1", "channel_mean")}
                for batch in single:
                    moved = _move_batch(batch, device)
                    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
                    h0 = model._embed_shared(moved["x"], tod, dow)
                    h1 = model.blocks[0](h0)
                    _hidden, gate = model.io_gate(h0, h1)
                    modes = {
                        "learned": h0 + gate * (h1 - h0),
                        "g0": h0,
                        "g05": h0 + 0.5 * (h1 - h0),
                        "g1": h1,
                        "channel_mean": h0 + channel_mean.view(1, 1, 1, -1) * (h1 - h0),
                    }
                    truth = moved["y_raw"][:, -1].float()
                    predictions = {}
                    for name, hidden in modes.items():
                        raw = model.head(hidden)
                        final = model.projection(hidden, raw, observed_raw=moved.get("x_raw"))["final_pred"]
                        physical = run.criterion.denormalize(final).float()
                        error = (physical - truth).abs()
                        accum[name].add(error)
                        predictions[name] = error[..., 0]
                    learned_inflow = predictions["learned"]
                    for name in ("g0", "g05", "g1", "channel_mean"):
                        accum["learned"].paired_inflow[name] += float((learned_inflow - predictions[name]).sum())
                    labels = gate[:, -1].mean(dim=-1)
                    for index in range(5):
                        chosen = (labels >= _GATE_BINS[index]) & (labels < _GATE_BINS[index + 1])
                        key = f"{_GATE_BINS[index]:.1f}-{_GATE_BINS[index + 1]:.1f}"
                        count = int(chosen.sum())
                        if count == 0:
                            continue
                        buckets[key]["roads"] += count
                        buckets[key]["g0"] += float(predictions["g0"][chosen].sum())
                        buckets[key]["g1"] += float(predictions["g1"][chosen].sum())
                per_seed[str(seed)] = accum
    finally:
        model.train(was_training)
    seeds = {}
    for seed, accum in per_seed.items():
        row = {name: bucket.row() for name, bucket in accum.items()}
        roads = row["learned"].get("roads", 0)
        row["paired_inflow_learned_minus_fixed"] = {
            name: None if roads == 0 else accum["learned"].paired_inflow[name] / roads
            for name in accum["learned"].paired_inflow
        }
        row["channel_mean_fit"] = "seed_42_in_sample" if seed == "42" else "seed_42_calibration_scored_here"
        seeds[seed] = row
    for key, bucket in buckets.items():
        roads = bucket["roads"]
        bucket["g0_inflow_mae"] = None if roads == 0 else bucket.pop("g0") / roads
        bucket["g1_inflow_mae"] = None if roads == 0 else bucket.pop("g1") / roads
        if roads:
            bucket["g1_minus_g0"] = bucket["g1_inflow_mae"] - bucket["g0_inflow_mae"]
    return {
        "applicable": True,
        "checkpoint": "best_by_inflow",
        "calibration_sampling_seed": 42,
        "independent_sampling_seeds": [43, 44, 45, 46],
        "channel_mean_gate": None if channel_count == 0 else [float(item) for item in (channel_total / channel_count).cpu().tolist()],
        "per_seed": seeds,
        "gate_bins_g0_vs_g1": buckets,
        "note": "G=1 is this checkpoint's frozen TSF path, not the separately trained D run. All modes share one H0 and H1.",
    }


def replay_joint_stages(model, loader, run, *, checkpoint: str) -> dict[str, Any]:
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    device = run.device
    was_training = model.training
    per_seed = {}
    try:
        model.eval()
        with torch.no_grad():
            for seed, single in iter_sampling_loaders(loader):
                pieces = []
                for batch in single:
                    moved = _move_batch(batch, device)
                    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
                    hidden = model._encode(moved["x"], tod, dow)
                    raw = model.head(hidden)
                    pieces.append(summarize_joint_projection(
                        model.projection, hidden[:, -1], raw, moved["x_raw"], moved["y_raw"][:, -1],
                    ))
                per_seed[str(seed)] = _merge_joint(pieces)
    finally:
        model.train(was_training)
    return {"applicable": True, "checkpoint": checkpoint, "per_seed": per_seed, "units": "vehicle counts"}


def _merge_joint(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    if not pieces:
        return {"applicable": False, "reason": "no validation batches"}
    roads = sum(int(item["roads"]) for item in pieces)
    def weighted(path):
        total = 0.0
        for item in pieces:
            value = item
            for key in path:
                value = value[key]
            if value is None:
                return None
            total += float(value) * int(item["roads"])
        return total / roads
    stages = {}
    for stage in ("head", "equality", "joint"):
        per_state = {}
        for name in STATE_CHANNELS:
            per_state[name] = {
                "mae": weighted(("stages", stage, "per_state", name, "mae")),
                "negative_fraction": weighted(("stages", stage, "per_state", name, "negative_fraction")),
                "negative_fraction_atol_1e-4": weighted(("stages", stage, "per_state", name, "negative_fraction_atol_1e-4")),
            }
        stages[stage] = {"mae": weighted(("stages", stage, "mae")), "per_state": per_state}
    histogram = np.zeros(16, dtype=np.int64)
    for item in pieces:
        histogram += np.asarray(item["active_set_counts"], dtype=np.int64)
    return {
        "roads": roads,
        "stages": stages,
        "below_observation_fraction": {
            stage: weighted(("below_observation_fraction", stage)) for stage in ("head", "equality", "joint")
        },
        "conservation_abs_mean": {stage: weighted(("conservation_abs", stage, "mean")) for stage in ("head", "equality", "joint")},
        "conservation_abs_max": {stage: max(item["conservation_abs"][stage]["max"] for item in pieces) for stage in ("head", "equality", "joint")},
        "active_set_counts": [int(item) for item in histogram.tolist()],
        "solver_weight_floor_candidate_hits": int(sum(int(item["solver"]["weight_floor_candidate_hits"]) for item in pieces)),
        "solver_recomputed_roads": int(sum(int(item["solver"]["recomputed_roads"]) for item in pieces)),
        "equality_already_feasible_fraction": weighted(("equality_already_feasible_fraction",)),
    }


def module_grad_norms(model, batch, run) -> dict[str, Any]:
    """L2 of one probe loss, without writing ``parameter.grad``."""
    if str(getattr(model.config, "tsf_mode", "shared")) == "flow_stock_parallel":
        return {
            "applicable": False,
            "reason": "tsf_io_gate module gradients do not apply to flow_stock_parallel; branch FFN gradients are recorded separately",
        }
    names = {
        "tsf_io_gate": [name for name, _param in model.named_parameters() if name.startswith("io_gate.")],
        "auxiliary_speed_gate": [name for name, _param in model.named_parameters() if name.startswith("embedding.auxiliary_gate")],
        "tsf_block": [name for name, _param in model.named_parameters() if name.startswith("blocks.0.")],
    }
    params = dict(model.named_parameters())
    witness_key = "blocks.0.ffn.w_out.weight"
    if getattr(model, "softmix", False):
        witness_key = "blocks.0.ffn.experts.0.w_out.weight"
        names["tsf_block"] = [name for name in names["tsf_block"] if not name.startswith("blocks.0.ffn.")]
        for key in ["router", *(f"experts.{e}" for e in range(4))]:
            names[key] = [name for name in params if name.startswith(f"blocks.0.ffn.{key}.")]
    if getattr(model, "router_only", False):
        witness_key = "blocks.0.ffn.router.weight"
        names = {key: [n for n in group if params[n].requires_grad] for key, group in names.items()}
    witness = params[witness_key].grad
    witness = None if witness is None else witness.detach().flatten()[:8].cpu().clone()
    was_training = model.training
    device = run.device
    moved = _move_batch(batch, device)
    try:
        model.eval()
        with torch.enable_grad():
            tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
            from MSTT.trainer import _day_type

            outputs = model.forward_with_aux(moved["x"], tod, dow, observed_raw=moved.get("x_raw"),
                                             day_type=_day_type(model, moved))
            final = run.criterion.denormalize(outputs["final_pred"])
            raw = run.criterion.denormalize(outputs["raw_pred"])
            truth = moved["y_raw"][:, -1].float()
            if run.config.get("loo_role") == "S1":
                final = run.criterion.denormalize(outputs["candidate_final"])
                raw = run.criterion.denormalize(outputs["candidate_raw"])
                truth = truth.unsqueeze(2)
            coefficient = float(run.config.get("projection_raw_loss_weight", 0.5))
            loss = (final - truth).abs().mean() + coefficient * (raw - truth).abs().mean()
            targets = [params[name] for group in names.values() for name in group]
            grads = torch.autograd.grad(loss, targets, allow_unused=True)
    finally:
        model.train(was_training)
    after = params[witness_key].grad
    after = None if after is None else after.detach().flatten()[:8].cpu()
    if witness is None:
        unchanged = after is None
    else:
        unchanged = after is not None and torch.equal(witness, after)
    if not unchanged:
        raise RuntimeError("switch gradient diagnostic wrote into parameter.grad")
    cursor = 0
    report = {}
    for group, group_names in names.items():
        pieces = []
        for _name in group_names:
            grad = grads[cursor]
            cursor += 1
            if grad is not None:
                pieces.append(grad.detach().float().reshape(-1))
        if not pieces:
            report[group] = {"parameters": 0, "grad_l2": None}
            continue
        vector = torch.cat(pieces)
        if getattr(model, "softmix", False) and not torch.isfinite(vector).all():
            raise RuntimeError(f"nonfinite softmix probe gradient for {group}")
        report[group] = {"parameters": int(vector.numel()), "grad_l2": float(vector.norm()), "grad_rms": float(vector.square().mean().sqrt())}
    report["note"] = "one fixed training probe; physical MAE plus the configured raw-head weight; gradients were not written back"
    return report
