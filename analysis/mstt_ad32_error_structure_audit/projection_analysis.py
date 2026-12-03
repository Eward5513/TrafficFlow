"""Separate the projection map from the checkpoint that was trained with it.

D-post applies B's joint projection to D's saved head output and D's saved weights.
No parameter is updated.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from analysis.mstt_ad32_error_structure_audit.common import (
    ATOL,
    CHANNELS,
    base_row,
    fill_metric_row,
    metrics_from_flat,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData
from MSTT.model.conservation import (
    conservation_residual,
    project_conservation,
    project_joint_lower_bound,
)


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    stage_rows = []
    compare_rows = []
    active_rows = []
    feasibility_rows = []
    correction_rows = []
    paired_rows = []
    gradient_rows = []
    d_model = data.models.get(("D", "best_by_inflow"))
    b_model = data.models.get(("B", "best_by_inflow"))
    if d_model is None or d_model.raw is None:
        missing = [base_row(model_group="D", frequency=data.frequency, dataset_id=data.dataset_id, status="missing", slice_type="projection", note="raw head output was not saved")]
        return {name: missing for name in (
            "projection_offline_comparison.csv", "projection_stage_errors.csv", "projection_active_set_summary.csv",
            "projection_feasibility_summary.csv", "projection_correction_summary.csv", "projection_gradient_diagnostics.csv",
            "projection_vs_d_paired_errors.csv",
        )}
    equality, joint, eq_gap = _project_d(data, d_model)
    data.extra_dpost = joint
    stage_rows.extend(_stage_table(data, "D", d_model, {"head": d_model.raw, "equality": equality, "joint": joint, "saved_final": d_model.pred}))
    feasibility_rows.extend(_feasibility(data, "D-post", joint, data.obs_state[..., :4], d_model))
    active_rows.extend(_active(data, "D-post", joint, data.obs_state[..., :4], d_model))
    correction_rows.extend(_correction(data, "D", d_model.raw, d_model.pred, "saved_equality", d_model))
    correction_rows.extend(_correction(data, "D-post", d_model.pred, joint, "joint_minus_saved", d_model))
    compare_rows.append(base_row(
        model_group="D", experiment_id=d_model.experiment_id, dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="all", split="test",
        sampling_seed="42-46", aggregation="pooled_samples", slice_type="equality_replay",
        slice_name="max_abs", status="complete" if eq_gap <= 1e-3 else "fail",
        max_abs_error=eq_gap, count=int(d_model.pred.size),
        note="algebraic equality projection of the saved head and saved weights versus saved pred_raw",
    ))
    if b_model is not None and b_model.raw is not None:
        b_eq, b_joint, b_gap = _project_saved(b_model.raw, b_model.weights, data.obs_state[..., :4], joint=True, reference=b_model.pred)
        stage_rows.extend(_stage_table(data, "B", b_model, {"head": b_model.raw, "equality": b_eq, "joint": b_joint, "saved_final": b_model.pred}))
        compare_rows.append(base_row(
            model_group="B", experiment_id=b_model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", channel="all", split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="joint_replay",
            slice_name="max_abs", status="complete" if b_gap <= 1e-3 else "fail",
            max_abs_error=b_gap, count=int(b_model.pred.size),
            note="joint projection of B's saved head and weights versus B's saved final prediction",
        ))
        active_rows.extend(_active(data, "B", b_model.pred, data.obs_state[..., :4], b_model))
        paired_rows.extend(_paired(data, d_model.pred, joint, b_model.pred))
    else:
        compare_rows.append(base_row(model_group="B", frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type="joint_replay", note="B is not complete or raw head was not saved"))
        paired_rows.extend(_paired(data, d_model.pred, joint, None))
    gradient_rows.extend(_gradient(data, d_model))
    return {
        "projection_offline_comparison.csv": compare_rows + stage_rows,
        "projection_stage_errors.csv": stage_rows,
        "projection_active_set_summary.csv": active_rows,
        "projection_feasibility_summary.csv": feasibility_rows,
        "projection_correction_summary.csv": correction_rows,
        "projection_gradient_diagnostics.csv": gradient_rows,
        "projection_vs_d_paired_errors.csv": paired_rows,
    }


def _project_d(data: FrequencyData, model):
    equality = _map_projection(model.raw, model.weights, data.obs_state[..., :4], joint=False)
    joint = _map_projection(model.raw, model.weights, data.obs_state[..., :4], joint=True)
    gap = float(np.max(np.abs(equality - model.pred)))
    return equality, joint, gap


def _project_saved(raw, weights, observed, joint: bool, reference):
    equality = _map_projection(raw, weights, observed, joint=False)
    projected = _map_projection(raw, weights, observed, joint=True) if joint else equality
    gap = float(np.max(np.abs(projected - reference)))
    return equality, projected, gap


def _map_projection(raw: np.ndarray, weights: np.ndarray, observed: np.ndarray, joint: bool) -> np.ndarray:
    out = np.empty_like(raw)
    for seed in range(raw.shape[0]):
        for start in range(0, raw.shape[1], 24):
            stop = min(raw.shape[1], start + 24)
            physical = torch.from_numpy(np.ascontiguousarray(raw[seed, start:stop]))
            weight = torch.from_numpy(np.ascontiguousarray(weights[seed, start:stop]))
            if joint:
                obs = torch.from_numpy(np.ascontiguousarray(observed[seed, start:stop]))
                projected, _info = project_joint_lower_bound(physical, weight, obs, caller="error_structure_audit")
            else:
                projected = project_conservation(physical, weight)
            out[seed, start:stop] = projected.detach().cpu().numpy().astype(np.float32)
    return out


def _stage_table(data, group, model, stages: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for stage, pred in stages.items():
        for channel_index, channel in enumerate(CHANNELS):
            stats = metrics_from_flat(pred[..., channel_index], np.broadcast_to(data.truth[..., channel_index], pred.shape[:3]))
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="projection_stage",
                slice_name=stage, note="same head and weights; only the feasible set changes between equality and joint",
            )
            rows.append(fill_metric_row(row, stats))
    return rows


def _active(data, group, projected, observed, model) -> list[dict[str, Any]]:
    lower = np.maximum(observed, 0)
    hit = projected <= lower + ATOL
    raw_negative = None
    rows = []
    for channel_index, channel in enumerate(CHANNELS):
        rows.append(base_row(
            model_group=group, experiment_id=getattr(model, "experiment_id", ""), dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="lower_bound_contact",
            slice_name=channel, count=int(hit[..., channel_index].size), status="complete",
            sample_fraction=float(hit[..., channel_index].mean()),
            note="contact means the projected value is within 1e-4 of max(0, observation). This is a continuous projection, not an integer constraint.",
        ))
    mask_id = hit.reshape(-1, 4).astype(np.uint8)
    bits = mask_id[:, 0] + 2 * mask_id[:, 1] + 4 * mask_id[:, 2] + 8 * mask_id[:, 3]
    counts = np.bincount(bits, minlength=16)
    for index, count in enumerate(counts.tolist()):
        if count == 0:
            continue
        rows.append(base_row(
            model_group=group, dataset_id=data.dataset_id, frequency=data.frequency,
            checkpoint_type="best_by_inflow", channel="all", split="test", sampling_seed="42-46",
            aggregation="pooled_samples", slice_type="bound_contact_pattern", slice_name=f"{index:04b}",
            count=int(count), sample_fraction=count / int(bits.size), status="complete",
            note="bit order is inflow, outflow, accumulation_start, accumulation_end",
        ))
    return rows


def _feasibility(data, group, projected, observed, model) -> list[dict[str, Any]]:
    lower = np.maximum(observed, 0)
    residual = conservation_residual(torch.from_numpy(projected.astype(np.float64))).numpy()
    below = projected + 1e-4 < lower
    return [base_row(
        model_group=group, experiment_id=getattr(model, "experiment_id", ""), dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="all", split="test",
        sampling_seed="42-46", aggregation="pooled_samples", slice_type="feasibility", slice_name="joint",
        count=int(projected.shape[0] * projected.shape[1] * projected.shape[2]), status="complete",
        mean_abs_conservation_residual=float(np.mean(np.abs(residual))),
        max_abs_conservation_residual=float(np.max(np.abs(residual))),
        fraction_below_lower=float(below.mean()),
        fraction_negative=float((projected < -1e-4).mean()),
        note="float residual above 1e-4 is reported separately from a genuine infeasible result",
    )]


def _correction(data, group, before, after, name, model) -> list[dict[str, Any]]:
    delta = after - before
    rows = []
    high = np.broadcast_to((data.road_decile >= 8)[None, None, :], before.shape[:3])
    low_obs = data.obs_state[..., 0] <= 0
    for slice_name, mask in (("all", np.ones(before.shape[:3], dtype=bool)), ("D8-D10", high), ("obs_inflow_0", low_obs)):
        chosen = delta[mask]
        rows.append(base_row(
            model_group=group, experiment_id=getattr(model, "experiment_id", ""), dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", channel="inflow", split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="projection_correction",
            slice_name=f"{name}|{slice_name}", count=int(mask.sum()), status="complete",
            mean_abs_correction=float(np.mean(np.abs(chosen[..., 0]))) if chosen.size else None,
            mean_inflow_correction=float(chosen[..., 0].mean()) if chosen.size else None,
            fraction_changed=float((np.abs(chosen[..., 0]) > 1e-3).mean()) if chosen.size else None,
        ))
    return rows


def _paired(data, d_pred, d_post, b_pred) -> list[dict[str, Any]]:
    rows = []
    for name, pred in (("D-post", d_post), ("B", b_pred)):
        if pred is None:
            rows.append(base_row(model_group=name, frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type="minus_D", note="not complete"))
            continue
        for channel_index, channel in enumerate(CHANNELS):
            base = np.abs(d_pred[..., channel_index] - data.truth[..., channel_index])
            other = np.abs(pred[..., channel_index] - data.truth[..., channel_index])
            delta = other - base
            rows.append(base_row(
                model_group=name, dataset_id=data.dataset_id, frequency=data.frequency,
                checkpoint_type="best_by_inflow", channel=channel, split="test", sampling_seed="42-46",
                aggregation="pooled_samples", slice_type="minus_D", slice_name="all", count=int(delta.size),
                status="complete", mae=float(other.mean()), d_mae=float(base.mean()), delta_mae=float(delta.mean()),
                improved_ratio=float((delta < -1e-8).mean()), degraded_ratio=float((delta > 1e-8).mean()),
                note="D-post changes only the test-time projection. B also uses jointly trained weights.",
            ))
    return rows


def _gradient(data: FrequencyData, model) -> list[dict[str, Any]]:
    """Local Jacobian of the projection. Saved weights are frozen. This is not a training-step statistic."""
    raw = torch.from_numpy(np.ascontiguousarray(model.raw[0, :2].astype(np.float64))).requires_grad_(True)
    weight = torch.from_numpy(np.ascontiguousarray(model.weights[0, :2].astype(np.float64)))
    obs = torch.from_numpy(np.ascontiguousarray(data.obs_state[0, :2, :, :4].astype(np.float64)))
    truth = torch.from_numpy(np.ascontiguousarray(data.truth[:2].astype(np.float64)))
    equality = project_conservation(raw, weight)
    joint, _info = project_joint_lower_bound(raw, weight, obs, caller="error_structure_audit_grad")
    loss_eq = (equality - truth).abs().mean()
    loss_joint = (joint - truth).abs().mean()
    grad_eq = torch.autograd.grad(loss_eq, raw, retain_graph=True)[0]
    grad_joint = torch.autograd.grad(loss_joint, raw, retain_graph=True)[0]
    # Direct head loss, matching projection_raw_loss_weight. It does not pass through the projection.
    loss_head = (raw - truth).abs().mean()
    grad_head = torch.autograd.grad(loss_head, raw)[0]
    lower = obs.clamp_min(0)
    contact = joint.detach() <= lower + 1e-4
    rows = [base_row(
        model_group="D", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="all", split="test",
        sampling_seed=42, aggregation="two_windows", slice_type="projection_jacobian",
        slice_name="frozen_weights", status="complete", count=int(raw.shape[0] * raw.shape[1]),
        equality_grad_rms=float(grad_eq.square().mean().sqrt()),
        joint_grad_rms=float(grad_joint.square().mean().sqrt()),
        head_grad_rms=float(grad_head.square().mean().sqrt()),
        joint_near_zero_fraction=float((grad_joint.abs() < 1e-8).float().mean()),
        contact_grad_rms=float(grad_joint[contact].square().mean().sqrt()) if bool(contact.any()) else None,
        free_grad_rms=float(grad_joint[~contact].square().mean().sqrt()) if bool((~contact).any()) else None,
        projection_raw_loss_weight=model.resolved.get("projection_raw_loss_weight"),
        projection_consistency_weight=model.resolved.get("projection_consistency_weight"),
        note="two test windows, seed 42. Weights are constant, so this is the projection map, not the training-time active-set log. The raw-head term still has a gradient when the joint output is on a bound. Training-time active-set logs are not recoverable.",
    )]
    # Effective rank of a small output Jacobian: 8 roads, inflow output vs 4 raw inputs.
    roads = np.linspace(0, raw.shape[1] - 1, 8).astype(int)
    jacobian_rows = []
    for road in roads:
        grads = []
        for channel in range(4):
            scalar = joint[0, road, channel]
            grads.append(torch.autograd.grad(scalar, raw, retain_graph=True)[0][0, road].detach())
        matrix = torch.stack(grads, dim=0).numpy()
        singular = np.linalg.svd(matrix, compute_uv=False)
        energy = singular ** 2
        total = float(energy.sum())
        if total <= 0:
            rank = 0.0
        else:
            prob = energy / total
            rank = float(np.exp(-np.sum(prob * np.log(np.clip(prob, 1e-15, None)))))
        jacobian_rows.append(rank)
    rows.append(base_row(
        model_group="D", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="all", split="test",
        sampling_seed=42, aggregation="eight_roads", slice_type="jacobian_effective_rank",
        slice_name="joint_output_vs_raw", status="complete", count=8,
        mean_effective_rank=float(np.mean(jacobian_rows)),
        note="4x4 Jacobian of one road's joint output with respect to that road's raw head. Effective rank is exp(entropy of squared singular values).",
    ))
    rows.append(base_row(
        model_group="B", dataset_id=data.dataset_id, frequency=data.frequency, status="not_recoverable",
        slice_type="training_active_set", slice_name="quantile_device_mismatch",
        note="the training probe failed because quantile's q tensor stayed on CPU. The final checkpoint does not restore that training-time distribution.",
    ))
    return rows
