"""Historical priors, deviation bins, response coefficients, and shrinkage."""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    STD_FLOOR,
    base_row,
    beta_from,
    fill_metric_row,
    metrics_from_flat,
    slice_rows,
    spearman,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, median_lookup, prior_lookup

Z_BINS = (
    ("z<-3", -np.inf, -3),
    ("-3<=z<-2", -3, -2),
    ("-2<=z<-1", -2, -1),
    ("-1<=z<-0.5", -1, -0.5),
    ("-0.5<=z<0.5", -0.5, 0.5),
    ("0.5<=z<1", 0.5, 1),
    ("1<=z<2", 1, 2),
    ("2<=z<3", 2, 3),
    ("z>=3", 3, np.inf),
)
COARSE = ("below_history", "typical", "above_history", "degenerate_std")
CURVE_EDGES = np.asarray([-80, -40, -20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 80], dtype=np.float64)


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    return {
        "historical_prior_baselines.csv": _baselines(data),
        "error_by_historical_deviation.csv": _deviation(data),
        "historical_response_coefficients.csv": _coefficients(data),
        "historical_shrinkage_summary.csv": _shrinkage(data),
        "historical_response_curve.csv": _curve(data),
    }


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        if checkpoint != "best_by_inflow":
            continue
        yield group, checkpoint, model


def _deviation(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    mean, std = prior_lookup(data, "hourly")
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            truth = np.broadcast_to(data.truth[..., channel_index], pred.shape)
            mu = mean[..., channel_index]
            sigma = std[..., channel_index]
            degenerate = sigma <= STD_FLOOR
            z = np.zeros(mu.shape, dtype=np.float64)
            valid = ~degenerate
            z[valid] = (data.truth[..., channel_index][valid] - mu[valid]) / sigma[valid]
            coarse = np.full(mu.shape, 3, dtype=np.int16)
            coarse[valid & (data.truth[..., channel_index] < mu - sigma)] = 0
            coarse[valid & (np.abs(data.truth[..., channel_index] - mu) <= sigma)] = 1
            coarse[valid & (data.truth[..., channel_index] > mu + sigma)] = 2
            rows.extend(slice_rows(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                slice_type="historical_deviation_hourly", names=list(COARSE), pred=pred, truth=truth,
                codes=coarse, note="mu and sigma are train-only road-hour inflow/state moments; degenerate std is separate",
            ))
            fine_names = [item[0] for item in Z_BINS] + ["degenerate_std"]
            fine = np.full(mu.shape, len(Z_BINS), dtype=np.int16)
            for index, (_name, low, high) in enumerate(Z_BINS):
                fine[valid & (z >= low) & (z < high)] = index
            rows.extend(slice_rows(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                slice_type="historical_z_hourly", names=fine_names, pred=pred, truth=truth, codes=fine,
                note="z uses the train road-hour std; std<=1e-8 is not pushed into a finite bin",
            ))
    return rows


def _coefficients(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    scopes = {
        "all": None,
        "above_history": "above",
        "below_history": "below",
        "decile_D1-D3": "low",
        "decile_D8-D10": "high",
    }
    for prior_name in ("daily", "hourly", "tod", "tod_week"):
        mean, std = prior_lookup(data, prior_name)
        for group, checkpoint, model in _models(data):
            for channel_index, channel in enumerate(CHANNELS):
                pred = model.pred[..., channel_index]
                truth = data.truth[..., channel_index]
                mu = mean[..., channel_index]
                sigma = std[..., channel_index]
                usable = sigma > STD_FLOOR
                delta_true = _expand(truth - mu, pred.shape)
                delta_pred = pred - mu
                for scope, kind in scopes.items():
                    mask = _expand(usable, pred.shape)
                    if kind == "above":
                        mask = mask & _expand(truth > mu + sigma, pred.shape)
                    elif kind == "below":
                        mask = mask & _expand(truth < mu - sigma, pred.shape)
                    elif kind == "low":
                        mask = mask & _expand(data.road_decile <= 3, pred.shape)
                    elif kind == "high":
                        mask = mask & _expand(data.road_decile >= 8, pred.shape)
                    left = _take(delta_true, mask)
                    right = _take(delta_pred, mask)
                    stats = beta_from(left, right)
                    row = base_row(
                        model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                        frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                        sampling_seed="42-46", aggregation="pooled_samples", slice_type=f"response_{prior_name}",
                        slice_name=scope, count=stats["count"], status="complete" if stats["beta"] is not None else "undefined",
                        beta=stats.get("beta"), regression_slope=stats.get("regression_slope"),
                        regression_intercept=stats.get("regression_intercept"), pearson=stats.get("pearson"),
                        std_ratio=stats.get("std_ratio"), rms_ratio=stats.get("rms_ratio"),
                        same_direction_ratio=stats.get("same_direction_ratio"),
                        spearman=spearman(left, right) if 2 < stats["count"] <= 400_000 else None,
                        note="beta = sum(dt*dp)/sum(dt^2) with no intercept; slope is the with-intercept fit. beta<1 is not by itself oversmoothing.",
                    )
                    rows.append(row)
    return rows


def _take(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)[mask]


def _expand(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values)
    while array.ndim < len(shape):
        array = array[None, ...]
    return np.broadcast_to(array, shape)


def _shrinkage(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    mean, std = prior_lookup(data, "hourly")
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        mu = mean[..., 0]
        sigma = std[..., 0]
        usable = sigma > STD_FLOOR
        for name, mask_2d in (
            ("below_history", usable & (truth < mu - sigma)),
            ("above_history", usable & (truth > mu + sigma)),
            ("typical", usable & (np.abs(truth - mu) <= sigma)),
        ):
            mask = _expand(mask_2d, pred.shape)
            dt = _expand(truth - mu, pred.shape)[mask]
            dp = (pred - mu)[mask]
            closer = np.abs(dp) + 1e-8 < np.abs(dt)
            between = (dp * dt > 0) & (np.abs(dp) <= np.abs(dt) + 1e-8)
            wrong = dp * dt < 0
            overshoot = (dp * dt > 0) & (np.abs(dp) > np.abs(dt) + 1e-8)
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="shrinkage_hourly",
                slice_name=name, count=int(mask.sum()), status="complete",
                closer_to_history_ratio=float(closer.mean()) if mask.any() else None,
                between_history_and_truth_ratio=float(between.mean()) if mask.any() else None,
                wrong_side_ratio=float(wrong.mean()) if mask.any() else None,
                overshoot_ratio=float(overshoot.mean()) if mask.any() else None,
                mean_truth_deviation=float(dt.mean()) if mask.any() else None,
                mean_prediction_deviation=float(dp.mean()) if mask.any() else None,
                mean_signed_error=float((dp - dt).mean()) if mask.any() else None,
                note="closer means |pred-mu| < |truth-mu|; between requires the same side",
            ))
    return rows


def _curve(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    mean, std = prior_lookup(data, "hourly")
    edges = CURVE_EDGES
    names = [f"[{edges[i]},{edges[i+1]})" for i in range(edges.size - 1)] + ["outside"]
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        mu = mean[..., 0]
        usable = std[..., 0] > STD_FLOOR
        dt = truth - mu
        code = np.full(dt.shape, edges.size - 1, dtype=np.int16)
        code[~usable] = edges.size - 1
        for index in range(edges.size - 1):
            code[usable & (dt >= edges[index]) & (dt < edges[index + 1])] = index
        # outside usable stays in the last name only when not in range; degenerate also lands there.
        # Split degenerate by overwriting after range assignment.
        code[~usable] = len(names) - 1
        dp = pred - mu
        flat_code = _expand(code, pred.shape)
        for index, name in enumerate(names):
            mask = flat_code == index
            if not mask.any():
                continue
            deviation = _expand(dt, pred.shape)[mask]
            response = dp[mask]
            order = np.argsort(response, kind="mergesort")
            def pct(q: float) -> float:
                return float(response[order[min(order.size - 1, int(round(q * (order.size - 1))))]])
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="response_curve_hourly",
                slice_name=name, count=int(mask.sum()), status="complete",
                mean_delta_true=float(deviation.mean()),
                mean_delta_pred=float(response.mean()),
                median_delta_pred=float(np.median(response)),
                p10_delta_pred=pct(0.10),
                p90_delta_pred=pct(0.90),
                low_support=int(mask.sum()) < 2000,
                note="bins are fixed vehicle-count edges, not test quantiles; degenerate std is outside",
            ))
    return rows


def _baselines(data: FrequencyData) -> list[dict[str, Any]]:
    """No-learning predictors. Fusion weight is chosen on validation and frozen."""
    rows = []
    alpha = _fusion_alpha(data)
    predictors = _predictors(data, alpha)
    for name, pred in predictors.items():
        for scope, mask in _baseline_masks(data).items():
            stats = metrics_from_flat(pred[mask], data.truth[..., 0][mask])
            row = base_row(
                model_group="baseline", experiment_id="none", dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type="not_applicable", channel="inflow", split="test",
                sampling_seed="42" if name.endswith("seed42_obs") else "42-46",
                aggregation="pooled_samples", slice_type="baseline_scope", slice_name=f"{name}|{scope}",
                status="complete", fusion_alpha=alpha if name.startswith("fusion") else "",
                note="obs/p is an oracle diagnostic using the generation schedule, not a deployable model",
            )
            rows.append(fill_metric_row(row, stats))
    return rows


def _predictors(data: FrequencyData, alpha: float) -> dict[str, np.ndarray]:
    hourly, _ = prior_lookup(data, "hourly")
    tod, _ = prior_lookup(data, "tod")
    week, _ = prior_lookup(data, "tod_week")
    daily = data.priors["daily_mean"][:, 0]
    obs = data.obs_state[0, ..., 0]
    p = np.clip(data.penetration, 1e-6, None)[:, None]
    scaled_oracle = obs / p
    scaled_fixed = obs / 0.10
    tod_mean = tod[..., 0]
    fusion = alpha * scaled_oracle + (1.0 - alpha) * tod_mean
    return {
        "daily_mean": np.broadcast_to(daily, data.truth.shape[:2]),
        "hourly_mean": hourly[..., 0],
        "tod_mean": tod_mean,
        "tod_median": median_lookup(data, "tod")[..., 0],
        "tod_week_mean": week[..., 0],
        "oracle_obs_over_p": scaled_oracle,
        "fixed_0.10_obs_over_p": scaled_fixed,
        "fusion_tod_and_oracle": fusion,
    }


def _baseline_masks(data: FrequencyData) -> dict[str, np.ndarray]:
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    usable = sigma > STD_FLOOR
    return {
        "all": np.ones(data.truth.shape[:2], dtype=bool),
        "typical": usable & (np.abs(data.truth[..., 0] - mu) <= sigma),
        "above_history": usable & (data.truth[..., 0] > mu + sigma),
        "below_history": usable & (data.truth[..., 0] < mu - sigma),
        "D1-D3": np.broadcast_to(data.road_decile <= 3, data.truth.shape[:2]),
        "D8-D10": np.broadcast_to(data.road_decile >= 8, data.truth.shape[:2]),
        "obs_0": data.obs_state[0, ..., 0] <= 0,
        "obs_ge_10": data.obs_state[0, ..., 0] >= 10,
    }


def _fusion_alpha(data: FrequencyData) -> float:
    slots = data.validation["slots"].astype(np.int64)
    tod = data.priors["tod_mean"][slots, :, 0]
    obs = data.validation["obs_inflow"][0]
    p = np.clip(data.validation["penetration"], 1e-6, None)
    oracle = obs / p[:, None]
    truth = data.validation["truth"][..., 0]
    best_alpha = 0.0
    best_mae = float("inf")
    for alpha in np.linspace(0, 1, 21):
        pred = alpha * oracle + (1.0 - alpha) * tod
        mae = float(np.mean(np.abs(pred - truth)))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(alpha)
    return best_alpha
