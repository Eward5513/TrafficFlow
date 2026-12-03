"""Joint slices. Marginal contributions are not added together.

The exclusive ranking uses one partition: road band x hourly deviation x observed-inflow band.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    LOW_SUPPORT,
    OBS_INFLOW_BINS,
    PENETRATION_BINS,
    STD_FLOOR,
    base_row,
    beta_from,
    fill_metric_row,
    grouped_metrics,
    obs_inflow_code,
    penetration_code,
    quantile_code,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup
from analysis.mstt_ad32_error_structure_audit.historical_analysis import _expand
from analysis.mstt_ad32_error_structure_audit.penetration_analysis import _nearest, _switch_table


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    deviation, deviation_names = _deviation_codes(data)
    decile = np.broadcast_to(data.road_decile - 1, data.truth.shape[:2])
    hour = np.broadcast_to((data.slots // 12)[:, None], data.truth.shape[:2])
    obs = obs_inflow_code(data.obs_state[..., 0])
    pen = np.broadcast_to(penetration_code(data.penetration)[:, None], data.truth.shape[:2])
    flow = quantile_code(data.truth[..., 0], data.flow_edges)
    flow = np.clip(flow, 0, 9)
    rows = {
        "error_by_road_and_deviation.csv": _pair(data, "road_decile", [f"D{i}" for i in range(1, 11)], decile, "hourly_deviation", deviation_names, deviation),
        "error_by_road_and_observation.csv": _pair(data, "road_decile", [f"D{i}" for i in range(1, 11)], decile, "observed_inflow", list(OBS_INFLOW_BINS), obs, seed_codes=True),
        "error_by_deviation_and_observation.csv": _pair(data, "hourly_deviation", deviation_names, deviation, "observed_inflow", list(OBS_INFLOW_BINS), obs, seed_codes=True),
        "error_by_deviation_and_penetration.csv": _pair(data, "hourly_deviation", deviation_names, deviation, "penetration", list(PENETRATION_BINS), pen),
        "error_by_true_flow_and_observation.csv": _pair(data, "train_flow_decile_of_sample", [f"Q{i}" for i in range(1, 11)], flow, "observed_inflow", list(OBS_INFLOW_BINS), obs, seed_codes=True),
        "error_by_penetration_and_observation.csv": _pair(data, "penetration", list(PENETRATION_BINS), pen, "observed_inflow", list(OBS_INFLOW_BINS), obs, seed_codes=True),
        "error_by_road_and_hour.csv": _pair(data, "road_decile", [f"D{i}" for i in range(1, 11)], decile, "hour", [str(i) for i in range(24)], hour),
        "error_by_deviation_and_hour.csv": _pair(data, "hourly_deviation", deviation_names, deviation, "hour", [str(i) for i in range(24)], hour),
        "error_by_switch_and_deviation.csv": _switch_deviation(data, deviation, deviation_names),
        "error_by_road_deviation_observation.csv": _triple(data, decile, deviation, obs),
        "joint_error_concentration.csv": _exclusive(data, deviation),
    }
    rows["joint_error_concentration.csv"].extend(_association(data))
    return rows


def _deviation_codes(data: FrequencyData):
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    usable = sigma > STD_FLOOR
    truth = data.truth[..., 0]
    code = np.full(truth.shape, 3, dtype=np.int16)
    code[usable & (truth < mu - sigma)] = 0
    code[usable & (np.abs(truth - mu) <= sigma)] = 1
    code[usable & (truth > mu + sigma)] = 2
    return code, ["below_history", "typical", "above_history", "degenerate_std"]


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        if checkpoint != "best_by_inflow":
            continue
        yield group, checkpoint, model


def _align(code, pred, seed_codes: bool):
    array = np.asarray(code)
    target = pred.shape[:3]
    if seed_codes:
        if array.shape != target:
            raise ValueError(f"seed-specific codes {array.shape} do not match predictions {target}")
        return array.astype(np.int16, copy=False)
    while array.ndim < len(target):
        array = np.expand_dims(array, 0)
    return np.broadcast_to(array, target)


def _pair(data, left_type, left_names, left, right_type, right_names, right, seed_codes: bool = False):
    rows = []
    names = [f"{a}|{b}" for a in left_names for b in right_names]
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        left_code = _align(left, pred, False)
        right_code = _align(right, pred, seed_codes)
        if np.any(left_code < 0) or np.any(right_code < 0):
            continue
        combined = left_code * len(right_names) + right_code
        truth = _expand(data.truth[..., 0], pred.shape)
        pooled = grouped_metrics(pred, truth, combined, len(names))
        mean, std = prior_lookup(data, "hourly")
        delta_true = _expand(data.truth[..., 0] - mean[..., 0], pred.shape)
        delta_pred = pred - mean[..., 0]
        seed_var = pred.var(axis=0)
        for index, name in enumerate(names):
            stats = pooled[index]
            if int(stats.get("count") or 0) == 0:
                continue
            mask = combined == index
            # variance is defined per road-time; average the seed-42 slice of that mask
            var_mask = mask[0] if mask.ndim == 3 else mask
            beta = beta_from(delta_true[mask], delta_pred[mask]) if int(stats["count"]) >= LOW_SUPPORT else {"beta": None}
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="pooled_samples",
                slice_type=f"{left_type}_x_{right_type}", slice_name=name,
                low_support=int(stats["count"]) < LOW_SUPPORT,
                beta=beta.get("beta"),
                prediction_variance=float(seed_var[var_mask].mean()) if var_mask.any() else None,
                note="low_support cells stay in the table and are not used as general claims",
            )
            rows.append(fill_metric_row(row, stats, total=int(pred.size)))
    return rows


def _triple(data, decile, deviation, obs):
    obs_band = np.zeros(obs.shape, dtype=np.int16)
    obs_band[(obs >= 1) & (obs <= 4)] = 1
    obs_band[obs >= 5] = 2
    road_band = np.zeros(decile.shape, dtype=np.int16)
    road_band[(decile >= 5) & (decile <= 6)] = 1
    road_band[decile >= 7] = 2
    road_names = ["D1-D5", "D6-D7", "D8-D10"]
    dev_names = ["below_history", "typical", "above_history", "degenerate_std"]
    obs_names = ["0", "1-4", ">=5"]
    return _pair(
        data, "road_band_x_deviation", [f"{r}|{d}" for r in road_names for d in dev_names],
        _expand(road_band, obs.shape) * 4 + _expand(deviation, obs.shape),
        "observed_inflow_band", obs_names, obs_band, seed_codes=True,
    )


def _switch_deviation(data, deviation, deviation_names):
    events = _switch_table(data)
    lag, direction, _event = _nearest(data, events)
    position = np.full(data.slots.shape[0], 4, dtype=np.int16)
    position[np.isin(lag, list(range(-6, 0)))] = 0
    position[lag == 0] = 1
    position[np.isin(lag, list(range(1, 7)))] = 2
    position[np.isin(lag, list(range(7, 13)))] = 3
    names = ["pre", "at", "post_1_6", "post_7_12", "outside"]
    return _pair(data, "nearest_switch", names, np.broadcast_to(position[:, None], deviation.shape), "hourly_deviation", deviation_names, deviation)


def _exclusive(data, deviation) -> list[dict[str, Any]]:
    rows = []
    obs = obs_inflow_code(data.obs_state[..., 0])
    obs_band = np.zeros(obs.shape, dtype=np.int16)
    obs_band[(obs >= 1) & (obs <= 4)] = 1
    obs_band[obs >= 5] = 2
    decile = data.road_decile
    road_band = np.zeros(decile.shape, dtype=np.int16)
    road_band[(decile >= 6) & (decile <= 7)] = 1
    road_band[decile >= 8] = 2
    road_names = ["D1-D5", "D6-D7", "D8-D10"]
    dev_names = ["below_history", "typical", "above_history", "degenerate_std"]
    obs_names = ["obs_0", "obs_1-4", "obs_ge_5"]
    code = _expand(road_band, obs.shape) * 12 + _expand(deviation, obs.shape) * 3 + obs_band
    names = [f"{r}|{d}|{o}" for r in road_names for d in dev_names for o in obs_names]
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = _expand(data.truth[..., 0], pred.shape)
        pooled = grouped_metrics(pred, truth, code, len(names))
        ranked = sorted(
            ((index, item) for index, item in enumerate(pooled) if int(item.get("count") or 0)),
            key=lambda item: -(item[1].get("abs_sum") or 0),
        )
        share = 0.0
        for rank, (index, stats) in enumerate(ranked, start=1):
            share += float(stats.get("abs_error_contribution") or 0)
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="exclusive_partition",
                slice_type="road_band_x_deviation_x_observation", slice_name=names[index],
                rank=rank, cumulative_abs_error_contribution=share,
                low_support=int(stats["count"]) < LOW_SUPPORT, status="complete",
                note="these cells are disjoint and their absolute-error contributions sum to 1",
            )
            rows.append(fill_metric_row(row, stats, total=int(pred.size)))
    return rows


def _association(data: FrequencyData) -> list[dict[str, Any]]:
    """Ridge of signed error on validation, scored on test. Association only."""
    model = data.models.get(("D", "best_by_inflow"))
    if model is None:
        return []
    rows = []
    x_test, y_test = _design(data, model.pred[0, ..., 0], data.truth[..., 0], data.obs_count[0], data.slots, data.penetration, data.penetration_delta)
    x_val, y_val = _validation_design(data)
    if x_val is None:
        return [base_row(model_group="D", frequency=data.frequency, status="missing", slice_type="ridge_association", slice_name="validation", note="validation design was not built")]
    beta, train_r2 = _ridge(x_val, y_val, x_val, y_val)
    _beta, test_r2 = _ridge(x_val, y_val, x_test, y_test)
    rows.append(base_row(
        model_group="D", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="inflow", split="test",
        sampling_seed=42, aggregation="held_out_association", slice_type="ridge_association",
        slice_name="signed_error", count=int(y_test.size), status="complete",
        validation_r2=train_r2, test_r2=test_r2,
        coefficient_log_flow=float(beta[0]), coefficient_hour=float(beta[1]),
        coefficient_obs_count=float(beta[2]), coefficient_z=float(beta[3]),
        coefficient_penetration=float(beta[4]), coefficient_penetration_delta=float(beta[5]),
        note="features are standardized on validation. Test R2 is held-out association, not a causal effect and not a model-selection score.",
    ))
    return rows


def _design(data, pred, truth, count, slots, penetration, delta):
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    z = np.zeros(truth.shape, dtype=np.float64)
    usable = sigma > STD_FLOOR
    z[usable] = (truth[usable] - mu[usable]) / sigma[usable]
    flow = np.log1p(data.priors["daily_mean"][:, 0])
    features = np.stack([
        np.broadcast_to(flow, truth.shape).reshape(-1),
        np.broadcast_to((slots // 12)[:, None], truth.shape).reshape(-1),
        count.reshape(-1),
        z.reshape(-1),
        np.broadcast_to(penetration[:, None], truth.shape).reshape(-1),
        np.broadcast_to(delta[:, None], truth.shape).reshape(-1),
    ], axis=1)
    target = (pred - truth).reshape(-1)
    finite = np.isfinite(features).all(axis=1) & np.isfinite(target)
    return features[finite], target[finite]


def _validation_design(data: FrequencyData):
    slots = data.validation["slots"].astype(np.int64)
    truth = data.validation["truth"][..., 0]
    # Validation predictions are not in FrequencyData. The association uses the test model error,
    # so the fit needs validation predictions. Load seed 42 validation predictions for D only.
    model = data.models[("D", "best_by_inflow")]
    path_root = __import__("pathlib").Path(model.directory) / "predictions" / "seed_42" / "validation.npz"
    if not path_root.is_file():
        return None
    with np.load(path_root) as payload:
        pred = np.asarray(payload["pred_raw"][:, 0, :, 0], dtype=np.float32)
        index = np.asarray(payload["sample_index"], dtype=np.int64)
    order = np.argsort(index, kind="mergesort")
    pred = pred[order]
    if pred.shape != truth.shape:
        return None
    count = data.validation["obs_count"][0]
    penetration = data.validation["penetration"]
    delta = np.zeros_like(penetration)
    delta[1:] = penetration[1:] - penetration[:-1]
    # Do not difference across dates.
    dates = data.validation["dates"]
    for index in range(1, delta.shape[0]):
        if dates[index] != dates[index - 1]:
            delta[index] = 0.0
    mean = data.priors["hourly_mean"][slots // 12, :, 0]
    std = data.priors["hourly_std"][slots // 12, :, 0]
    z = np.zeros(truth.shape, dtype=np.float64)
    usable = std > STD_FLOOR
    z[usable] = (truth[usable] - mean[usable]) / std[usable]
    flow = np.log1p(data.priors["daily_mean"][:, 0])
    features = np.stack([
        np.broadcast_to(flow, truth.shape).reshape(-1),
        np.broadcast_to((slots // 12)[:, None], truth.shape).reshape(-1),
        count.reshape(-1),
        z.reshape(-1),
        np.broadcast_to(penetration[:, None], truth.shape).reshape(-1),
        np.broadcast_to(delta[:, None], truth.shape).reshape(-1),
    ], axis=1)
    target = (pred - truth).reshape(-1)
    finite = np.isfinite(features).all(axis=1) & np.isfinite(target)
    return features[finite], target[finite]


def _ridge(x_train, y_train, x_score, y_score, lam: float = 1.0):
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    train = (x_train - center) / scale
    score = (x_score - center) / scale
    gram = train.T @ train + lam * np.eye(train.shape[1])
    beta = np.linalg.solve(gram, train.T @ y_train)
    pred = score @ beta
    ss = float(np.sum((y_score - y_score.mean()) ** 2))
    resid = float(np.sum((y_score - pred) ** 2))
    r2 = None if ss == 0 else 1.0 - resid / ss
    return beta, r2
