"""Five-seed stability. The decomposition changes the test sample, not the trained weights."""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    STD_FLOOR,
    base_row,
    beta_from,
    obs_inflow_code,
    penetration_code,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup
from analysis.mstt_ad32_error_structure_audit.historical_analysis import _expand


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    return {
        "cross_seed_prediction_variance.csv": _variance(data),
        "cross_seed_squared_error_decomposition.csv": _decomposition(data),
        "cross_seed_mae_ensemble_comparison.csv": _ensemble(data),
        "cross_seed_direction_consistency.csv": _direction(data),
        "cross_seed_observation_response.csv": _response(data),
    }


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        if checkpoint != "best_by_inflow":
            continue
        yield group, checkpoint, model


def _variance(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            center = pred.mean(axis=0)
            var = ((pred - center) ** 2).mean(axis=0)
            spread = pred.max(axis=0) - pred.min(axis=0)
            obs = data.obs_state[..., channel_index]
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="across_seeds_ddof0", slice_type="prediction_variance",
                slice_name="all", count=int(center.size), status="complete",
                mean_prediction_std=float(np.sqrt(var).mean()),
                median_prediction_std=float(np.median(np.sqrt(var))),
                mean_prediction_range=float(spread.mean()),
                mean_observation_std=float(obs.std(axis=0).mean()),
                note="std is the five-seed population std, ddof=0, averaged over road-time samples",
            ))
    return rows


def _decomposition(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index].astype(np.float64)
            truth = data.truth[..., channel_index].astype(np.float64)
            center = pred.mean(axis=0)
            mean_sq = ((pred - truth) ** 2).mean(axis=0)
            bias_sq = (center - truth) ** 2
            var = ((pred - center) ** 2).mean(axis=0)
            gap = float(np.max(np.abs(mean_sq - bias_sq - var)))
            total = float(mean_sq.sum())
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="mean_over_seeds_ddof0",
                slice_type="squared_error_decomposition", slice_name="all",
                count=int(mean_sq.size), status="complete" if gap < 1e-6 else "fail",
                mean_squared_error=float(mean_sq.mean()),
                mean_prediction_squared_error=float(bias_sq.mean()),
                within_seed_variance=float(var.mean()),
                stable_share=float(bias_sq.sum() / total) if total else None,
                sampling_share=float(var.sum() / total) if total else None,
                identity_max_abs=gap,
                note="mean_s (pred-y)^2 = (mean pred - y)^2 + mean_s (pred-mean pred)^2. This is not a training-run bias-variance split.",
            ))
            rows.extend(_slice_decomposition(data, model, group, checkpoint, channel, channel_index, mean_sq, bias_sq, var))
    return rows


def _slice_decomposition(data, model, group, checkpoint, channel, channel_index, mean_sq, bias_sq, var):
    rows = []
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., channel_index], std[..., channel_index]
    usable = sigma > STD_FLOOR
    truth = data.truth[..., channel_index]
    masks = {
        "below_history": usable & (truth < mu - sigma),
        "typical": usable & (np.abs(truth - mu) <= sigma),
        "above_history": usable & (truth > mu + sigma),
        "D1-D3": np.broadcast_to(data.road_decile <= 3, truth.shape),
        "D8-D10": np.broadcast_to(data.road_decile >= 8, truth.shape),
        "obs_seedmean_0": data.obs_state[..., channel_index].mean(axis=0) <= 0,
        "obs_seedmean_ge_10": data.obs_state[..., channel_index].mean(axis=0) >= 10,
    }
    for name, mask in masks.items():
        if not mask.any():
            continue
        total = float(mean_sq[mask].sum())
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
            sampling_seed="42-46", aggregation="mean_over_seeds_ddof0",
            slice_type="squared_error_decomposition", slice_name=name, count=int(mask.sum()), status="complete",
            mean_squared_error=float(mean_sq[mask].mean()),
            mean_prediction_squared_error=float(bias_sq[mask].mean()),
            within_seed_variance=float(var[mask].mean()),
            stable_share=float(bias_sq[mask].sum() / total) if total else None,
            sampling_share=float(var[mask].sum() / total) if total else None,
        ))
    return rows


def _ensemble(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            truth = data.truth[..., channel_index]
            individual = np.mean(np.abs(pred - truth), axis=0)
            mean_pred = pred.mean(axis=0)
            median_pred = np.median(pred, axis=0)
            mae_individual = float(individual.mean())
            mae_mean = float(np.mean(np.abs(mean_pred - truth)))
            mae_median = float(np.mean(np.abs(median_pred - truth)))
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="pooled_road_time", slice_type="mae_ensemble_diagnostic",
                slice_name="all", count=int(truth.size), status="complete",
                mae_mean_of_seeds=mae_individual,
                mae_of_seed_mean=mae_mean,
                mae_of_seed_median=mae_median,
                mean_ensemble_improvement=mae_individual - mae_mean,
                median_ensemble_improvement=mae_individual - mae_median,
                note="the five-seed mean is an offline diagnostic. A deployment sees one sampling seed.",
            ))
    return rows


def _direction(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        error = pred - truth
        positive = error > 1e-4
        negative = error < -1e-4
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
            sampling_seed="42-46", aggregation="across_seeds", slice_type="error_direction",
            slice_name="all", count=int(truth.size), status="complete",
            all_overestimate_ratio=float(positive.all(axis=0).mean()),
            all_underestimate_ratio=float(negative.all(axis=0).mean()),
            mixed_sign_ratio=float((positive.any(axis=0) & negative.any(axis=0)).mean()),
            note="all_over means every sampling seed is high by more than 1e-4",
        ))
    return rows


def _response(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    mean, std = prior_lookup(data, "hourly")
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0].astype(np.float64)
        obs = data.obs_state[..., 0].astype(np.float64)
        center_pred = pred.mean(axis=0)
        center_obs = obs.mean(axis=0)
        dx = obs - center_obs
        dy = pred - center_pred
        denom = float(np.sum(dx * dx))
        slope = float(np.sum(dx * dy) / denom) if denom > 0 else None
        corr = float(np.corrcoef(dx.reshape(-1), dy.reshape(-1))[0, 1]) if denom > 0 and dy.std() > 0 else None
        # More observations vs absolute error, within each road-time across seeds.
        abs_error = np.abs(pred - data.truth[..., 0])
        d_abs = abs_error - abs_error.mean(axis=0)
        denom_e = float(np.sum(dx * dx))
        error_slope = float(np.sum(dx * d_abs) / denom_e) if denom_e > 0 else None
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
            sampling_seed="42-46", aggregation="within_road_time_ddof0", slice_type="observation_response",
            slice_name="all", count=int(dx.size), status="complete",
            within_slope=slope, within_pearson=corr, observation_to_abs_error_slope=error_slope,
            note="dx and dy are demeaned across the five seeds inside each road-time. Negative error slope means more observed inflow goes with lower absolute error.",
        ))
        truth = data.truth[..., 0]
        usable = std[..., 0] > STD_FLOOR
        masks = {
            "above_history": usable & (truth > mean[..., 0] + std[..., 0]),
            "below_history": usable & (truth < mean[..., 0] - std[..., 0]),
            "D1-D3": np.broadcast_to(data.road_decile <= 3, truth.shape),
            "D8-D10": np.broadcast_to(data.road_decile >= 8, truth.shape),
            "low_penetration": np.broadcast_to((penetration_code(data.penetration) == 0)[:, None], truth.shape),
            "high_penetration": np.broadcast_to((penetration_code(data.penetration) == 3)[:, None], truth.shape),
        }
        for name, mask in masks.items():
            if not mask.any():
                continue
            part_dx = dx[:, mask]
            part_dy = dy[:, mask]
            part_denom = float(np.sum(part_dx * part_dx))
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="within_road_time_ddof0", slice_type="observation_response",
                slice_name=name, count=int(part_dx.size), status="complete",
                within_slope=float(np.sum(part_dx * part_dy) / part_denom) if part_denom else None,
                mean_prediction_std=float(pred[:, mask].std(axis=0).mean()),
                mean_observation_std=float(obs[:, mask].std(axis=0).mean()),
            ))
        # Quadrants of observation spread vs prediction spread.
        obs_std = obs.std(axis=0)
        pred_std = pred.std(axis=0)
        obs_cut = float(np.quantile(obs_std, 0.8))
        pred_cut = float(np.quantile(pred_std, 0.8))
        for name, mask in (
            ("obs_spread_high_pred_spread_low", (obs_std >= obs_cut) & (pred_std < np.quantile(pred_std, 0.2))),
            ("obs_spread_low_pred_spread_high", (obs_std <= np.quantile(obs_std, 0.2)) & (pred_std >= pred_cut)),
        ):
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="road_time", slice_type="spread_quadrant",
                slice_name=name, count=int(mask.sum()), status="complete",
                sample_fraction=float(mask.mean()),
                mean_abs_error=float(np.abs(pred[:, mask] - truth[mask]).mean()) if mask.any() else None,
                note=f"obs std cut p20/p80={float(np.quantile(obs_std, 0.2)):.4g}/{obs_cut:.4g}; pred std cut p20/p80={float(np.quantile(pred_std, 0.2)):.4g}/{pred_cut:.4g}",
            ))
    return rows
