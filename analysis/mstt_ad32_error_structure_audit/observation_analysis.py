"""Observation count, coverage, sampling noise, and prior baselines on the test split."""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    OBS_INFLOW_BINS,
    PHYSICAL_FLAT,
    PHYSICAL_MOVE,
    STD_FLOOR,
    base_row,
    beta_from,
    fill_metric_row,
    metrics_from_flat,
    obs_inflow_code,
    quantile_code,
    slice_rows,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup
from analysis.mstt_ad32_error_structure_audit.historical_analysis import _expand, _fusion_alpha, _predictors


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    return {
        "error_by_observed_inflow.csv": _by_observed_inflow(data),
        "error_by_observation_count.csv": _by_count(data),
        "error_by_observation_coverage.csv": _by_coverage(data),
        "observation_prior_comparison.csv": _comparison(data),
        "observation_change_response.csv": _changes(data),
        "observation_oracle_baselines.csv": _oracle(data),
    }


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        if checkpoint != "best_by_inflow":
            continue
        yield group, checkpoint, model


def _by_observed_inflow(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    # Codes differ by seed. slice_rows expects one code grid, so pool inside the seed loop via a stacked code.
    codes = obs_inflow_code(data.obs_state[..., 0])
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            rows.extend(_seedwise_codes(
                data, model, group, checkpoint, channel, channel_index, codes, list(OBS_INFLOW_BINS),
                "observed_inflow", "current partial inflow count, not the full label",
            ))
    return rows


def _by_count(data: FrequencyData) -> list[dict[str, Any]]:
    positive = data.obs_count > 0
    code = np.zeros(data.obs_count.shape, dtype=np.int16)
    code[positive] = 1 + quantile_code(data.obs_count[positive], data.count_edges)
    names = ["0", "positive_q1", "positive_q2", "positive_q3", "positive_q4", "positive_q5"]
    rows = []
    for group, checkpoint, model in _models(data):
        rows.extend(_seedwise_codes(
            data, model, group, checkpoint, "inflow", 0, code, names, "observation_count",
            "0 is separate; positive bins use train seed-42 quintiles of speed_observation_count. "
            "That field counts 1-second FCD snapshots, including repeats of the same vehicle, not unique vehicles.",
        ))
    return rows


def _by_coverage(data: FrequencyData) -> list[dict[str, Any]]:
    coverage = data.hist_steps.astype(np.float64) / 12.0
    code = np.zeros(coverage.shape, dtype=np.int16)
    code[(coverage > 0) & (coverage <= 0.25)] = 1
    code[(coverage > 0.25) & (coverage <= 0.5)] = 2
    code[(coverage > 0.5) & (coverage <= 0.75)] = 3
    code[coverage > 0.75] = 4
    names = ["0", "(0,0.25]", "(0.25,0.5]", "(0.5,0.75]", "(0.75,1]"]
    rows = []
    for group, checkpoint, model in _models(data):
        rows.extend(_seedwise_codes(
            data, model, group, checkpoint, "inflow", 0, code, names, "observation_coverage",
            "fraction of the 12 input slots with speed_observation_count > 0",
        ))
    return rows


def _seedwise_codes(data, model, group, checkpoint, channel, channel_index, codes, names, slice_type, note):
    """``codes`` is (seeds, windows, roads)."""
    rows = []
    pred = model.pred[..., channel_index]
    truth = _expand(data.truth[..., channel_index], pred.shape)
    per = []
    for pos, seed in enumerate(model.seeds):
        from analysis.mstt_ad32_error_structure_audit.common import grouped_metrics

        grouped = grouped_metrics(pred[pos], truth[pos], codes[pos], len(names))
        per.append(grouped)
        for index, name in enumerate(names):
            if int(grouped[index].get("count") or 0) == 0:
                continue
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed=seed, aggregation="sampling_seed", slice_type=slice_type, slice_name=name, note=note,
            )
            rows.append(fill_metric_row(row, grouped[index], total=int(pred[pos].size)))
    pooled = __import__(
        "analysis.mstt_ad32_error_structure_audit.common", fromlist=["grouped_metrics"]
    ).grouped_metrics(pred, truth, codes, len(names))
    for index, name in enumerate(names):
        if int(pooled[index].get("count") or 0) == 0:
            continue
        row = base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type=slice_type, slice_name=name, note=note,
        )
        rows.append(fill_metric_row(row, pooled[index], total=int(pred.size)))
    return rows


def _comparison(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    alpha = _fusion_alpha(data)
    predictors = _predictors(data, alpha)
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    model_rows = {group: model for group, _checkpoint, model in _models(data)}
    scopes = {
        "all": np.ones(data.truth.shape[:2], dtype=bool),
        "obs_0": data.obs_state[0, ..., 0] <= 0,
        "obs_ge_10": data.obs_state[0, ..., 0] >= 10,
        "above_history": (std[..., 0] > STD_FLOOR) & (data.truth[..., 0] > mu + sigma),
        "below_history": (std[..., 0] > STD_FLOOR) & (data.truth[..., 0] < mu - sigma),
    }
    # Baselines use seed-42 observations. Compare them with each model's seed-42 prediction.
    for group, model in model_rows.items():
        pred = model.pred[0, ..., 0]
        for scope, mask in scopes.items():
            model_stats = metrics_from_flat(pred[mask], data.truth[..., 0][mask])
            for name, baseline in predictors.items():
                base_stats = metrics_from_flat(np.asarray(baseline)[mask], data.truth[..., 0][mask])
                rows.append(base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type="best_by_inflow", channel="inflow", split="test",
                    sampling_seed=42, aggregation="sampling_seed", slice_type="model_minus_baseline",
                    slice_name=f"{scope}|{name}", count=int(mask.sum()), status="complete",
                    mae=model_stats["mae"], baseline_mae=base_stats["mae"],
                    mae_minus_baseline=(None if model_stats["mae"] is None or base_stats["mae"] is None else model_stats["mae"] - base_stats["mae"]),
                    fusion_alpha=alpha if name.startswith("fusion") else "",
                    note="negative mae_minus_baseline means the model beats that baseline on seed 42",
                ))
    return rows


def _oracle(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    alpha = _fusion_alpha(data)
    rows.append(base_row(
        model_group="baseline", experiment_id="none", dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="not_applicable", channel="inflow", split="validation",
        sampling_seed=42, aggregation="grid_search", slice_type="fusion_alpha", slice_name=str(alpha),
        status="complete", fusion_alpha=alpha,
        note="alpha chosen on validation seed 42 by MAE of alpha*(obs/p)+(1-alpha)*tod_mean; grid 0,0.05,...,1",
    ))
    for name, pred in _predictors(data, alpha).items():
        stats = metrics_from_flat(pred, data.truth[..., 0])
        row = base_row(
            model_group="baseline", experiment_id="none", dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="not_applicable", channel="inflow", split="test",
            sampling_seed=42, aggregation="sampling_seed", slice_type="oracle_or_prior", slice_name=name,
            note="observed inflow / p uses the generation schedule. It is not an upper bound.",
        )
        rows.append(fill_metric_row(row, stats))
    return rows


def _changes(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    truth_now = data.truth[..., 0]
    # Previous truth comes from the same day's full label via the window's previous observed state only for obs.
    # Full previous truth is recovered from the ordered slots inside each date.
    prev_truth = _previous_truth(data)
    valid = data.slots >= 12
    delta_true = truth_now - prev_truth
    delta_obs = data.obs_state[..., 0] - data.prev_inflow
    rules = {
        "physical": (PHYSICAL_FLAT, PHYSICAL_MOVE),
        "train_quantile": (data.train_abs_delta_p50, data.train_abs_delta_p90),
    }
    for group, checkpoint, model in _models(data):
        delta_pred = model.pred[..., 0] - _previous_prediction(data, model)
        for rule, (flat, move) in rules.items():
            codes, names = _change_codes(delta_true, delta_obs, flat, move, valid)
            for pos, seed in enumerate(model.seeds):
                from analysis.mstt_ad32_error_structure_audit.common import grouped_metrics

                mask_windows = valid
                # Apply only where previous prediction exists. Codes already mark invalid as the last bin? 
                grouped = grouped_metrics(
                    model.pred[pos, mask_windows, :, 0],
                    truth_now[mask_windows],
                    codes[pos, mask_windows],
                    len(names),
                )
                for index, name in enumerate(names):
                    if int(grouped[index].get("count") or 0) == 0:
                        continue
                    row = base_row(
                        model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                        frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                        sampling_seed=seed, aggregation="sampling_seed", slice_type=f"adjacent_change_{rule}",
                        slice_name=name, note=f"flat < {flat}, clear move >= {move}; no cross-date pairs",
                    )
                    rows.append(fill_metric_row(row, grouped[index]))
            # Direction agreement of delta_pred and delta_true on clear true moves.
            clear = valid[:, None] & (np.abs(delta_true) >= move)
            clear_3d = _expand(clear, delta_pred.shape)
            if clear_3d.any():
                same = np.sign(delta_pred[clear_3d]) == np.sign(_expand(delta_true, delta_pred.shape)[clear_3d])
                rows.append(base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                    sampling_seed="42-46", aggregation="pooled_samples", slice_type=f"adjacent_direction_{rule}",
                    slice_name="true_move", count=int(clear_3d.sum()), status="complete",
                    same_direction_ratio=float(same.mean()),
                    beta=beta_from(_expand(delta_true, delta_pred.shape)[clear_3d], delta_pred[clear_3d]).get("beta"),
                    note="sign agreement of one-step prediction change and true change",
                ))
    return rows


def _previous_truth(data: FrequencyData) -> np.ndarray:
    out = np.full(data.truth.shape[:2], np.nan, dtype=np.float32)
    for day in dict.fromkeys(data.dates.tolist()):
        mask = data.dates == day
        slots = data.slots[mask]
        truth = data.truth[mask, :, 0]
        lookup = {int(slot): row for slot, row in zip(slots.tolist(), truth)}
        previous = np.full_like(truth, np.nan)
        for index, slot in enumerate(slots.tolist()):
            if int(slot) - 1 in lookup:
                previous[index] = lookup[int(slot) - 1]
        out[mask] = previous
    return out


def _previous_prediction(data: FrequencyData, model) -> np.ndarray:
    out = np.full(model.pred.shape[:3], np.nan, dtype=np.float32)
    for day in dict.fromkeys(data.dates.tolist()):
        mask = np.flatnonzero(data.dates == day)
        slots = data.slots[mask]
        lookup = {int(slot): position for position, slot in enumerate(slots.tolist())}
        for position, slot in enumerate(slots.tolist()):
            prev = lookup.get(int(slot) - 1)
            if prev is None:
                continue
            out[:, mask[position]] = model.pred[:, mask[prev], :, 0]
    return out


def _change_codes(delta_true, delta_obs, flat, move, valid):
    names = [
        "true_up_obs_up", "true_up_obs_down", "true_down_obs_up", "true_down_obs_down",
        "true_flat_obs_move", "true_move_obs_flat", "other",
    ]
    code = np.full(delta_obs.shape, 6, dtype=np.int16)
    true = _expand(delta_true, delta_obs.shape)
    usable = _expand(valid[:, None] & np.isfinite(delta_true), delta_obs.shape)
    up_t = true >= move
    down_t = true <= -move
    flat_t = np.abs(true) < flat
    move_t = np.abs(true) >= move
    up_o = delta_obs >= move
    down_o = delta_obs <= -move
    flat_o = np.abs(delta_obs) < flat
    move_o = np.abs(delta_obs) >= move
    code[usable & up_t & up_o] = 0
    code[usable & up_t & down_o] = 1
    code[usable & down_t & up_o] = 2
    code[usable & down_t & down_o] = 3
    code[usable & flat_t & move_o] = 4
    code[usable & move_t & flat_o] = 5
    code[~usable] = 6
    return code, names
