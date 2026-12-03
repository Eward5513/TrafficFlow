"""Penetration bins and switch-centered event study.

The penetration value is the data-generation draw for the segment. It is shared
by sampling seeds. It is not the realized vehicle sampling ratio and not a
ratio the model receives as an input.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    PENETRATION_BINS,
    STD_FLOOR,
    base_row,
    beta_from,
    fill_metric_row,
    penetration_code,
    slice_rows,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup
from analysis.mstt_ad32_error_structure_audit.historical_analysis import _expand


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    return {
        "error_by_penetration.csv": _bins(data),
        "penetration_switch_event_study.csv": _events(data),
        "penetration_switch_direction.csv": _direction(data),
        "penetration_window_statistics.csv": _windows(data),
    }


def _models(data: FrequencyData):
    for (group, checkpoint), model in data.models.items():
        if checkpoint != "best_by_inflow":
            continue
        yield group, checkpoint, model


def _bins(data: FrequencyData) -> list[dict[str, Any]]:
    code = penetration_code(data.penetration)
    if int((code < 0).any()):
        names = list(PENETRATION_BINS) + ["outside"]
        code = code.copy()
        code[code < 0] = len(PENETRATION_BINS)
    else:
        names = list(PENETRATION_BINS)
    rows = []
    codes = np.broadcast_to(code[:, None], data.truth.shape[:2])
    for group, checkpoint, model in _models(data):
        for channel_index, channel in enumerate(CHANNELS):
            rows.extend(slice_rows(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel=channel, split="test",
                slice_type="penetration", names=names, pred=model.pred[..., channel_index],
                truth=_expand(data.truth[..., channel_index], model.pred.shape[:3]),
                codes=codes,
                note="left-closed bins; 15% is included in the last bin. Schedule p, not a realized ratio.",
            ))
    return rows


def _events(data: FrequencyData) -> list[dict[str, Any]]:
    """Overlapping event rows and a nearest-switch assignment that does not overlap."""
    events = _switch_table(data)
    lags = list(range(-6, 0)) + [0] + list(range(1, 13))
    rows = []
    nearest_lag, nearest_direction, nearest_event = _nearest(data, events)
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        # Overlapping: each (window, event) pair whose lag is in range.
        bucket_abs = {lag: [] for lag in lags}
        bucket_sq = {lag: [] for lag in lags}
        bucket_err = {lag: [] for lag in lags}
        bucket_n = {lag: 0 for lag in lags}
        unique_windows = {lag: set() for lag in lags}
        for event_index, event in enumerate(events):
            for window_index, lag in event["members"]:
                if lag not in bucket_abs:
                    continue
                error = pred[:, window_index] - truth[window_index]
                bucket_abs[lag].append(np.abs(error))
                bucket_sq[lag].append(error * error)
                bucket_err[lag].append(error)
                bucket_n[lag] += int(error.size)
                unique_windows[lag].add(int(window_index))
        for lag in lags:
            if not bucket_abs[lag]:
                continue
            absolute = np.concatenate([item.reshape(-1) for item in bucket_abs[lag]])
            signed = np.concatenate([item.reshape(-1) for item in bucket_err[lag]])
            rows.append(base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="event_overlapping", slice_type="switch_lag",
                slice_name=str(lag), count=int(absolute.size), status="complete",
                mae=float(absolute.mean()), signed_error=float(signed.mean()),
                unique_windows=len(unique_windows[lag]), event_count=len(events),
                note="a window inside two event windows is counted twice; unique_windows is the overlap-free count",
            ))
        # Exclusive nearest assignment.
        names = [str(lag) for lag in lags] + ["outside_window"]
        code = np.full(data.slots.shape[0], len(lags), dtype=np.int16)
        for index, lag in enumerate(nearest_lag):
            if lag in lags:
                code[index] = lags.index(int(lag))
        rows.extend(slice_rows(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
            slice_type="nearest_switch_lag", names=names, pred=pred,
            truth=_expand(truth, pred.shape), codes=np.broadcast_to(code[:, None], truth.shape),
            note="each window is assigned to the nearest switch; ties keep the earlier switch. outside_window has no switch within -6..+12",
        ))
    rows.append(base_row(
        model_group="schedule", experiment_id="none", dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="not_applicable", channel="penetration", split="test",
        sampling_seed="shared", aggregation="events", slice_type="switch_inventory",
        slice_name="all", count=len(events), status="complete",
        note="recovery time is not estimated; the lag curve is descriptive only",
    ))
    return rows


def _direction(data: FrequencyData) -> list[dict[str, Any]]:
    events = _switch_table(data)
    nearest_lag, nearest_direction, _nearest_event = _nearest(data, events)
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    rows = []
    for group, checkpoint, model in _models(data):
        pred = model.pred[..., 0]
        truth = data.truth[..., 0]
        for direction in ("up", "down"):
            for lag_name, lag_set in (("at", {0}), ("pre_1_6", set(range(-6, 0))), ("post_1_6", set(range(1, 7))), ("post_7_12", set(range(7, 13)))):
                mask = np.array([
                    nearest_direction[index] == direction and int(nearest_lag[index]) in lag_set
                    for index in range(data.slots.shape[0])
                ])
                if not mask.any():
                    continue
                local_delta = _local_delta(data)
                strata = {
                    "all": np.ones(truth.shape, dtype=bool),
                    "true_flat": np.abs(local_delta) <= 1,
                    "true_move": np.abs(local_delta) >= 5,
                    "above_history": (sigma > STD_FLOOR) & (truth > mu + sigma),
                    "D8-D10": np.broadcast_to(data.road_decile >= 8, truth.shape),
                }
                for stratum, extra in strata.items():
                    chosen = mask[:, None] & extra
                    selected = _expand(chosen, pred.shape)
                    if not selected.any():
                        continue
                    flat_pred = pred[selected]
                    flat_truth = _expand(truth, pred.shape)[selected]
                    flat_mu = _expand(mu, pred.shape)[selected]
                    rows.append(base_row(
                        model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                        frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                        sampling_seed="42-46", aggregation="pooled_samples",
                        slice_type=f"switch_{direction}", slice_name=f"{lag_name}|{stratum}",
                        count=int(flat_pred.size), status="complete",
                        mae=float(np.mean(np.abs(flat_pred - flat_truth))),
                        signed_error=float(np.mean(flat_pred - flat_truth)),
                        beta=beta_from(flat_truth - flat_mu, flat_pred - flat_mu).get("beta"),
                        note="stratified description, not a causal estimate of penetration",
                    ))
    return rows


def _windows(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    multi = data.multi_penetration.astype(bool)
    for group, checkpoint, model in _models(data):
        for name, mask in (("history_crosses_penetration", multi), ("history_single_penetration", ~multi)):
            pred = model.pred[..., 0][:, mask]
            truth = np.broadcast_to(data.truth[..., 0][mask], pred.shape)
            from analysis.mstt_ad32_error_structure_audit.common import metrics_from_flat

            stats = metrics_from_flat(pred, truth)
            total = metrics_from_flat(model.pred[..., 0], np.broadcast_to(data.truth[..., 0], model.pred.shape[:3]))
            stats["abs_error_contribution"] = stats["abs_sum"] / total["abs_sum"] if total["abs_sum"] else None
            row = base_row(
                model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
                sampling_seed="42-46", aggregation="pooled_samples", slice_type="history_penetration",
                slice_name=name, note="history_crosses means the 12 input slots contain more than one schedule p",
            )
            rows.append(fill_metric_row(row, stats, total=int(model.pred[..., 0].size)))
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type=checkpoint, channel="inflow", split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="steps_since_switch",
            slice_name="mean", count=int(data.steps_since_switch.size), status="complete",
            mean_steps=float(data.steps_since_switch.mean()),
            median_steps=float(np.median(data.steps_since_switch)),
            note="distance in 5-minute slots to the latest earlier change; the day start counts when no change has occurred",
        ))
    return rows


def _switch_table(data: FrequencyData) -> list[dict[str, Any]]:
    events = []
    for day in dict.fromkeys(data.dates.tolist()):
        indexes = np.flatnonzero(data.dates == day)
        slots = data.slots[indexes].astype(int)
        # Reconstruct the day series from the stored per-window penetration. Slots 11..287 cover every later slot.
        series = np.full(288, np.nan)
        series[slots] = data.penetration[indexes]
        # Slot 0..10 may be unseen. Use history of the first window.
        first = indexes[0]
        start = int(data.starts[first])
        series[start:start + 12] = data.history_penetration[first]
        changes = np.flatnonzero(np.diff(series[:288]) != 0)
        for change in changes:
            switch_slot = int(change + 1)
            direction = "up" if series[switch_slot] > series[switch_slot - 1] else "down"
            members = []
            for local, slot in enumerate(slots.tolist()):
                lag = int(slot) - switch_slot
                if -6 <= lag <= 12:
                    members.append((int(indexes[local]), lag))
            events.append({"date": day, "slot": switch_slot, "direction": direction, "members": members, "delta": float(series[switch_slot] - series[switch_slot - 1])})
    return events


def _nearest(data: FrequencyData, events: list[dict[str, Any]]):
    best_dist = np.full(data.slots.shape[0], 10_000, dtype=np.int32)
    best_lag = np.full(data.slots.shape[0], 10_000, dtype=np.int32)
    best_dir = np.full(data.slots.shape[0], "none", dtype="U8")
    best_event = np.full(data.slots.shape[0], -1, dtype=np.int32)
    for event_index, event in enumerate(events):
        for window_index, lag in event["members"]:
            dist = abs(int(lag))
            if dist < best_dist[window_index] or (dist == best_dist[window_index] and event["slot"] < 0):
                best_dist[window_index] = dist
                best_lag[window_index] = int(lag)
                best_dir[window_index] = event["direction"]
                best_event[window_index] = event_index
    best_lag[best_event < 0] = 10_000
    return best_lag, best_dir, best_event


def _local_delta(data: FrequencyData) -> np.ndarray:
    from analysis.mstt_ad32_error_structure_audit.observation_analysis import _previous_truth

    previous = _previous_truth(data)
    delta = data.truth[..., 0] - previous
    delta[~np.isfinite(delta)] = 0.0
    return delta
