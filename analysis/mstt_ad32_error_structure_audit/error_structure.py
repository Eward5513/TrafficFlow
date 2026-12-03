"""Global error distribution, concentration, road deciles, and calendar slices."""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    CONCENTRATION_FRACTIONS,
    EXACT_ATOL,
    SERIOUS_NEGATIVE,
    base_row,
    concentration,
    fill_metric_row,
    lorenz_curve,
    mean_std,
    metrics_from_flat,
    quantile_code,
    slice_rows,
    spearman,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    return {
        "global_error_summary.csv": _global(data),
        "error_quantiles.csv": _quantiles(data),
        "error_concentration.csv": _concentration(data),
        "error_by_road.csv": _by_road(data),
        "error_by_road_decile.csv": _by_decile(data),
        "error_by_date.csv": _by_date(data),
        "error_by_hour.csv": _by_hour(data),
        "error_by_tod.csv": _by_tod(data),
        "error_by_date_hour.csv": _by_date_hour(data),
        "physical_violation_summary.csv": _violations(data),
    }


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        yield group, checkpoint, model


def _global(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            truth = np.broadcast_to(data.truth[..., channel_index], pred.shape)
            per = []
            for pos, seed in enumerate(model.seeds):
                stats = metrics_from_flat(pred[pos], truth[pos])
                per.append(stats)
                row = base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                    sampling_seed=seed, aggregation="sampling_seed", slice_type="global", slice_name="all",
                )
                rows.append(fill_metric_row(row, stats))
                if channel == "inflow" and checkpoint in model.official_per_seed:
                    official = model.official_per_seed[checkpoint].get(int(seed))
                    row["official_inflow_mae"] = official
                    row["mae_minus_official"] = None if official is None else float(stats["mae"]) - official
            pooled = metrics_from_flat(pred, truth)
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="global", slice_name="all",
            )
            rows.append(fill_metric_row(row, pooled))
            mean_mae, std_mae = mean_std(item["mae"] for item in per)
            mean_rmse, std_rmse = mean_std(item["rmse"] for item in per)
            mean_wape, std_wape = mean_std(item["wape"] for item in per)
            mean_signed, std_signed = mean_std(item["signed_error"] for item in per)
            summary = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="unweighted_mean_of_seed_metrics",
                slice_type="global", slice_name="all", count=int(pooled["count"]),
                mae=mean_mae, rmse=mean_rmse, wape=mean_wape, signed_error=mean_signed,
                status="complete", std_ddof=1, mae_std=std_mae, rmse_std=std_rmse,
                wape_std=std_wape, signed_error_std=std_signed,
                note="std is across five test sampling seeds, not five training runs",
            )
            rows.append(summary)
    return rows


def _quantiles(data: FrequencyData) -> list[dict[str, Any]]:
    levels = (50, 75, 90, 95, 99, 99.9)
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            absolute = np.abs(model.pred[..., channel_index] - data.truth[..., channel_index])
            for pos, seed in enumerate(model.seeds):
                values = absolute[pos].reshape(-1)
                qs = np.percentile(values, levels)
                row = base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                    sampling_seed=seed, aggregation="sampling_seed", slice_type="absolute_error_quantile",
                    slice_name="all", count=int(values.size), status="complete",
                    max_abs_error=float(values.max()),
                )
                for level, value in zip(levels, qs):
                    row[f"p{str(level).replace('.', '_')}"] = float(value)
                rows.append(row)
            flat = absolute.reshape(-1)
            qs = np.percentile(flat, levels)
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="absolute_error_quantile",
                slice_name="all", count=int(flat.size), status="complete", max_abs_error=float(flat.max()),
            )
            for level, value in zip(levels, qs):
                row[f"p{str(level).replace('.', '_')}"] = float(value)
            rows.append(row)
    return rows


def _concentration(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            error = model.pred[..., channel_index] - data.truth[..., channel_index]
            absolute = np.abs(error)
            squared = error * error
            levels = {
                "road_time": (absolute.reshape(-1), squared.reshape(-1), None),
                "road": (absolute.sum(axis=(0, 1)), squared.sum(axis=(0, 1)), data.road_decile),
                "date": _reduce_date(data, absolute, squared),
                "target_slot": _reduce_slot(data, absolute, squared),
            }
            for level, payload in levels.items():
                if level == "date":
                    values, squares, labels = payload
                elif level == "target_slot":
                    values, squares, labels = payload
                else:
                    values, squares, labels = payload
                shares = concentration(values, squares)
                order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
                top = order[: max(1, int(round(0.01 * order.size)))]
                profile = _top_profile(data, level, top, labels, channel_index, model, absolute)
                curve_x, curve_y = lorenz_curve(values)
                for share in shares:
                    row = base_row(
                        model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                        frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                        sampling_seed="42-46", aggregation="pooled_samples", slice_type=f"concentration_{level}",
                        slice_name=f"top_{share['fraction']}", count=share["count"], status="complete",
                        abs_error_contribution=share["abs_error_share"],
                        squared_error_contribution=share["squared_error_share"],
                    )
                    row.update(profile)
                    row["lorenz_population_fraction"] = ";".join(f"{item:.4f}" for item in curve_x[::10])
                    row["lorenz_error_fraction"] = ";".join(f"{item:.6f}" for item in curve_y[::10])
                    rows.append(row)
    return rows


def _reduce_date(data: FrequencyData, absolute: np.ndarray, squared: np.ndarray):
    dates = list(dict.fromkeys(data.dates.tolist()))
    values = []
    squares = []
    for day in dates:
        mask = data.dates == day
        values.append(float(absolute[:, mask].sum()))
        squares.append(float(squared[:, mask].sum()))
    return np.asarray(values), np.asarray(squares), np.asarray(dates)


def _reduce_slot(data: FrequencyData, absolute: np.ndarray, squared: np.ndarray):
    slots = np.unique(data.slots)
    values, squares = [], []
    for slot in slots:
        mask = data.slots == slot
        values.append(float(absolute[:, mask].sum()))
        squares.append(float(squared[:, mask].sum()))
    return np.asarray(values), np.asarray(squares), slots


def _top_profile(data, level, top, labels, channel_index, model, absolute) -> dict[str, Any]:
    if level != "road_time":
        return {"top_unit": level}
    flat_decile = np.broadcast_to(data.road_decile, model.pred.shape[:3]).reshape(-1)
    flat_truth = np.broadcast_to(data.truth[..., channel_index], model.pred.shape[:3]).reshape(-1)
    flat_count = data.obs_count.reshape(-1)
    flat_p = np.broadcast_to(data.penetration[None, :, None], model.pred.shape[:3]).reshape(-1)
    chosen_decile = flat_decile[top]
    return {
        "top_unit": "road_time",
        "top_fraction_within_level": 0.01,
        "top_mean_truth": float(flat_truth[top].mean()),
        "top_mean_observation_count": float(flat_count[top].mean()),
        "top_mean_penetration": float(flat_p[top].mean()),
        "top_decile_mode": int(np.bincount(chosen_decile).argmax()),
        "top_abs_error_mean": float(absolute.reshape(-1)[top].mean()),
    }


def _by_decile(data: FrequencyData) -> list[dict[str, Any]]:
    names = [f"D{index}" for index in range(1, 11)]
    codes = np.broadcast_to(data.road_decile - 1, data.truth.shape[:2])
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            truth = np.broadcast_to(data.truth[..., channel_index], pred.shape)
            part = slice_rows(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                slice_type="road_flow_decile", names=names, pred=pred, truth=truth, codes=codes,
                note="deciles use equal counts of training-day mean inflow; 1 is lowest",
            )
            rows.extend(part)
            if channel == "inflow":
                road_mae = np.mean(np.abs(pred - truth), axis=(0, 1))
                flow = data.priors["daily_mean"][:, 0]
                rows.append(base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                    sampling_seed="42-46", aggregation="road_level", slice_type="road_flow_correlation",
                    slice_name="train_daily_mean", count=int(flow.size), status="complete",
                    pearson=float(np.corrcoef(flow, road_mae)[0, 1]),
                    spearman=spearman(flow, road_mae),
                    note="one point per road; MAE pools windows and sampling seeds",
                ))
                high = data.road_decile >= 8
                top = data.road_decile == 10
                for name, mask in (("D8-D10", high), ("D6-D10", data.road_decile >= 6), ("D10", top), ("D1", data.road_decile == 1)):
                    stats = metrics_from_flat(pred[:, :, mask], truth[:, :, mask])
                    total = metrics_from_flat(pred, truth)
                    row = base_row(
                        model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                        frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                        sampling_seed="42-46", aggregation="pooled_samples", slice_type="road_flow_band",
                        slice_name=name,
                    )
                    stats["abs_error_contribution"] = stats["abs_sum"] / total["abs_sum"] if total["abs_sum"] else None
                    stats["squared_error_contribution"] = stats["sq_sum"] / total["sq_sum"] if total["sq_sum"] else None
                    stats["flow_contribution"] = stats["flow_abs_sum"] / total["flow_abs_sum"] if total["flow_abs_sum"] else None
                    rows.append(fill_metric_row(row, stats, total=int(pred.size)))
    return rows


def _by_road(data: FrequencyData) -> list[dict[str, Any]]:
    """Road-level inflow summary for D best_by_inflow. Full per-road dumps of every model stay out of git-sized tables; rank fields cover the tails."""
    rows = []
    for group, checkpoint, model in _models(data):
        if checkpoint != "best_by_inflow":
            continue
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        absolute = np.abs(pred - truth)
        road_mae = absolute.mean(axis=(0, 1))
        road_bias = (pred - truth).mean(axis=(0, 1))
        order = np.argsort(-road_mae, kind="mergesort")
        for rank, road in enumerate(order[:50], start=1):
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="road_level", slice_type="road",
                slice_name=data.road_ids[int(road)], count=int(absolute.shape[0] * absolute.shape[1]),
                mae=float(road_mae[road]), signed_error=float(road_bias[road]), status="complete",
                road_index=int(road), rank=rank, road_decile=int(data.road_decile[road]),
                train_daily_mean=float(data.priors["daily_mean"][road, 0]),
                note="top 50 roads by pooled MAE; not a sample of all 1406",
            ))
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
            sampling_seed="42-46", aggregation="road_level", slice_type="road_mae_summary",
            slice_name="all_roads", count=1406, status="complete",
            mae=float(road_mae.mean()), median_signed_error=float(np.median(road_bias)),
            signed_error=float(road_bias.mean()),
            note=f"road MAE p90={float(np.percentile(road_mae, 90)):.6g} max={float(road_mae.max()):.6g}",
        ))
    return rows


def _by_date(data: FrequencyData) -> list[dict[str, Any]]:
    names = list(dict.fromkeys(data.dates.tolist()))
    codes = np.empty(data.dates.shape[0], dtype=np.int16)
    for index, name in enumerate(names):
        codes[data.dates == name] = index
    return _calendar(data, "date", names, np.broadcast_to(codes[:, None], data.truth.shape[:2]))


def _by_hour(data: FrequencyData) -> list[dict[str, Any]]:
    hour = data.slots // 12
    present = [int(item) for item in np.unique(hour)]
    codes = np.full(hour.shape, -1, dtype=np.int16)
    for index, value in enumerate(present):
        codes[hour == value] = index
    return _calendar(data, "hour", [str(item) for item in present], np.broadcast_to(codes[:, None], data.truth.shape[:2]))


def _by_tod(data: FrequencyData) -> list[dict[str, Any]]:
    present = [int(item) for item in np.unique(data.slots)]
    codes = np.full(data.slots.shape, -1, dtype=np.int16)
    for index, value in enumerate(present):
        codes[data.slots == value] = index
    return _calendar(data, "tod", [str(item) for item in present], np.broadcast_to(codes[:, None], data.truth.shape[:2]), inflow_only=True)


def _by_date_hour(data: FrequencyData) -> list[dict[str, Any]]:
    hour = data.slots // 12
    key = np.char.add(np.char.add(data.dates.astype(str), "T"), hour.astype(str))
    names = list(dict.fromkeys(key.tolist()))
    lookup = {name: index for index, name in enumerate(names)}
    codes = np.asarray([lookup[item] for item in key.tolist()], dtype=np.int16)
    return _calendar(data, "date_hour", names, np.broadcast_to(codes[:, None], data.truth.shape[:2]), inflow_only=True)


def _calendar(data, slice_type, names, codes, inflow_only: bool = False):
    rows = []
    channels = ("inflow",) if inflow_only else CHANNELS
    for group, checkpoint, model in _models(data):
        for channel in channels:
            index = CHANNELS.index(channel)
            pred = model.pred[..., index]
            truth = np.broadcast_to(data.truth[..., index], pred.shape)
            rows.extend(slice_rows(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                slice_type=slice_type, names=names, pred=pred, truth=truth, codes=codes,
            ))
    return rows


def _violations(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            pred = model.pred[..., channel_index]
            truth = np.broadcast_to(data.truth[..., channel_index], pred.shape)
            observed = data.obs_state[..., channel_index]
            error = pred - truth
            absolute = np.abs(error)
            total = float(absolute.sum())
            tiny = pred < 0
            serious = pred < -SERIOUS_NEGATIVE
            zero_truth = np.abs(truth) <= EXACT_ATOL
            below = pred + EXACT_ATOL < observed
            for name, mask in (
                ("negative_any", tiny),
                ("negative_below_1e-3", serious),
                ("negative_and_truth_zero", serious & zero_truth),
                ("negative_and_truth_positive", serious & ~zero_truth),
                ("below_observation", below),
            ):
                chosen = absolute[mask]
                rows.append(base_row(
                    model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                    sampling_seed="42-46", aggregation="pooled_samples", slice_type="physical_violation",
                    slice_name=name, count=int(mask.sum()), status="complete",
                    sample_fraction=float(mask.mean()),
                    mae=float(chosen.mean()) if chosen.size else None,
                    abs_error_contribution=float(chosen.sum() / total) if total and chosen.size else 0.0,
                    mean_prediction=float(pred[mask].mean()) if mask.any() else None,
                    mean_truth=float(truth[mask].mean()) if mask.any() else None,
                    note="negative_any includes float dust; serious uses prediction < -0.001",
                ))
        residual = model.pred[..., 3] - model.pred[..., 2] - model.pred[..., 0] + model.pred[..., 1]
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="conservation", split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="conservation_residual",
            slice_name="N1-N0-I+O", count=int(residual.size), status="complete",
            mae=float(np.mean(np.abs(residual))),
            signed_error=float(residual.mean()),
            max_abs_error=float(np.max(np.abs(residual))),
            fraction_above_1em3=float((np.abs(residual) > 1e-3).mean()),
            fraction_above_1em2=float((np.abs(residual) > 1e-2).mean()),
            note="final saved prediction, not the pre-projection head",
        ))
    return rows
