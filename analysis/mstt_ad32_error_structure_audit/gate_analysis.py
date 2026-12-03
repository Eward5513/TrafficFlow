"""A versus D. H0 is the full input embedding, not a pure observation, and H1 is the TSF output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    STD_FLOOR,
    base_row,
    beta_from,
    fill_metric_row,
    grouped_metrics,
    metrics_from_flat,
    obs_inflow_code,
)
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup
from analysis.mstt_ad32_error_structure_audit.historical_analysis import _expand
from analysis.mstt_ad32_error_structure_audit.joint_analysis import _deviation_codes


def analyze(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    paired = _paired(data)
    return {
        "gate_training_evolution.csv": _evolution(data),
        "gate_observation_association.csv": _missing_probe(data, "observation", "full-test gate values were not saved; see representation replay"),
        "gate_penetration_association.csv": _missing_probe(data, "penetration", "full-test gate values were not saved"),
        "gate_historical_deviation_association.csv": _missing_probe(data, "historical_deviation", "monitoring z used partial inflow minus full historical mean when present; that is not a true-state z"),
        "representation_smoothing_summary.csv": [],
        "representation_scale_summary.csv": [],
        "prediction_smoothing_summary.csv": _prediction_smoothing(data),
        "gate_vs_d_paired_errors.csv": paired["pairs"],
        "gate_vs_d_error_contributions.csv": paired["contributions"],
        "gate_intervention_summary.csv": _interventions(data),
    }


def _missing_probe(data, kind, note):
    if ("A", "best_by_inflow") not in data.models:
        return [base_row(model_group="A", frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type=kind, slice_name="gate", note="A is not complete for this frequency")]
    return [base_row(
        model_group="A", experiment_id="ad32_tsf_io_gate", dataset_id=data.dataset_id,
        frequency=data.frequency, checkpoint_type="best_by_inflow", channel="gate", split="train",
        sampling_seed="", aggregation="monitoring", slice_type=kind, slice_name="saved_epochs",
        status="missing", note=note + "; tsf_io_gate_epochs.jsonl is not in the run directory",
    )]


def _evolution(data: FrequencyData) -> list[dict[str, Any]]:
    model = data.models.get(("A", "best_by_inflow"))
    if model is None:
        return [base_row(model_group="A", frequency=data.frequency, status="pending", slice_type="gate_epoch", note="A is not complete")]
    path = Path(model.directory) / "monitoring" / "tsf_io_gate_epochs.jsonl"
    if not path.is_file():
        return [base_row(
            model_group="A", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", split="validation",
            slice_type="gate_epoch", slice_name="missing", status="missing",
            note="tsf_io_gate_epochs.jsonl was not written. Epoch curves are not reconstructed from the final checkpoint.",
        )]
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            gate = record.get("gate") or {}
            rows.append(base_row(
                model_group="A", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type="training", split="validation",
                sampling_seed=record.get("sampling_seed", ""), aggregation="probe",
                slice_type="gate_epoch", slice_name=str(record.get("epoch_index")),
                status="complete", probe_id=record.get("probe_id"),
                gate_mean=(gate.get("mean") if isinstance(gate, dict) else None),
                note="copied from the saved epoch probe, not recomputed",
            ))
    return rows or [base_row(model_group="A", frequency=data.frequency, status="missing", slice_type="gate_epoch", note="file was empty")]


def _interventions(data: FrequencyData) -> list[dict[str, Any]]:
    model = data.models.get(("A", "best_by_inflow"))
    if model is None:
        return [base_row(model_group="A", frequency=data.frequency, status="pending", slice_type="gate_intervention")]
    path = Path(model.directory) / "monitoring" / "tsf_io_gate_interventions.jsonl"
    if not path.is_file():
        return [base_row(model_group="A", frequency=data.frequency, status="missing", slice_type="gate_intervention", note="intervention file missing")]
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            per_seed = record.get("per_seed") or {}
            items = per_seed.items() if isinstance(per_seed, dict) else [(row.get("sampling_seed"), row) for row in per_seed]
            for seed, seed_row in items:
                if not isinstance(seed_row, dict):
                    continue
                def _mae(block):
                    if isinstance(block, dict):
                        return block.get("inflow_mae")
                    return block
                rows.append(base_row(
                    model_group="A", experiment_id=model.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type=record.get("checkpoint", "best_by_inflow"),
                    channel="inflow", split="validation", sampling_seed=seed,
                    aggregation="monitoring_replay", slice_type="gate_mode", slice_name="learned_vs_constants",
                    status="complete",
                    learned_mae=_mae(seed_row.get("learned")),
                    g0_mae=_mae(seed_row.get("g0")),
                    g05_mae=_mae(seed_row.get("g05", seed_row.get("g0.5"))),
                    g1_mae=_mae(seed_row.get("g1")),
                    channel_mean_gate_mae=_mae(seed_row.get("channel_mean")),
                    note=str(record.get("note") or "G=1 is this checkpoint's frozen TSF path, not separately trained D"),
                ))
    return rows or [base_row(model_group="A", frequency=data.frequency, status="missing", slice_type="gate_intervention", note="no per-seed rows")]


def _paired(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    left = data.models.get(("A", "best_by_inflow"))
    right = data.models.get(("D", "best_by_inflow"))
    if left is None or right is None:
        note = "A or D is not complete"
        return {
            "pairs": [base_row(model_group="A", frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type="A_minus_D", note=note)],
            "contributions": [base_row(model_group="A", frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type="A_minus_D", note=note)],
        }
    pairs = []
    contributions = []
    deviation, dev_names = _deviation_codes(data)
    obs = obs_inflow_code(left.pred[..., 0] * 0 + data.obs_state[..., 0])
    obs_names = ["0", "1", "2", "3-4", "5-9", "10-19", ">=20"]
    decile = np.broadcast_to(data.road_decile - 1, data.truth.shape[:2])
    for channel_index, channel in enumerate(CHANNELS):
        err_a = np.abs(left.pred[..., channel_index] - data.truth[..., channel_index])
        err_d = np.abs(right.pred[..., channel_index] - data.truth[..., channel_index])
        delta = err_a - err_d
        global_delta = float(delta.mean())
        for pos, seed in enumerate(left.seeds):
            stats_a = metrics_from_flat(left.pred[pos, ..., channel_index], data.truth[..., channel_index])
            stats_d = metrics_from_flat(right.pred[pos, ..., channel_index], data.truth[..., channel_index])
            pairs.append(base_row(
                model_group="A", experiment_id=left.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
                sampling_seed=seed, aggregation="paired_sampling_seed", slice_type="A_minus_D", slice_name="all",
                status="complete", mae=stats_a["mae"], d_mae=stats_d["mae"],
                delta_mae=float(stats_a["mae"] - stats_d["mae"]),
                improved_ratio=float((err_a[pos] < err_d[pos] - 1e-8).mean()),
                degraded_ratio=float((err_a[pos] > err_d[pos] + 1e-8).mean()),
            ))
        pairs.append(base_row(
            model_group="A", experiment_id=left.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="A_minus_D", slice_name="all",
            status="complete", count=int(delta.size), mae=float(err_a.mean()), d_mae=float(err_d.mean()),
            delta_mae=global_delta,
            improved_ratio=float((delta < -1e-8).mean()),
            degraded_ratio=float((delta > 1e-8).mean()),
            improved_abs=float((-np.minimum(delta, 0)).sum()),
            degraded_abs=float(np.maximum(delta, 0).sum()),
        ))
        partitions = {
            "road_decile": (decile, [f"D{i}" for i in range(1, 11)], False),
            "hourly_deviation": (deviation, dev_names, False),
            "observed_inflow": (obs, obs_names, True),
        }
        for slice_type, (code, names, seed_codes) in partitions.items():
            used = code if seed_codes else _expand(code, delta.shape)
            grouped = _delta_groups(delta, used, len(names))
            reconstructed = 0.0
            for index, name in enumerate(names):
                item = grouped[index]
                if item["count"] == 0:
                    continue
                reconstructed += item["count"] / delta.size * item["mean"]
                contributions.append(base_row(
                    model_group="A", experiment_id=left.experiment_id, dataset_id=data.dataset_id,
                    frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
                    sampling_seed="42-46", aggregation="pooled_samples", slice_type=slice_type, slice_name=name,
                    status="complete", count=item["count"], sample_fraction=item["count"] / delta.size,
                    delta_mae=item["mean"], mae_contribution=item["count"] / delta.size * item["mean"],
                    improved_ratio=item["improved"], degraded_ratio=item["degraded"],
                    improved_abs=item["improved_abs"], degraded_abs=item["degraded_abs"],
                    low_support=item["count"] < 2000,
                ))
            contributions.append(base_row(
                model_group="A", experiment_id=left.experiment_id, dataset_id=data.dataset_id,
                frequency=data.frequency, checkpoint_type="best_by_inflow", channel=channel, split="test",
                sampling_seed="42-46", aggregation="identity_check", slice_type=slice_type, slice_name="sum",
                status="complete" if abs(reconstructed - global_delta) < 1e-8 else "fail",
                delta_mae=global_delta, reconstructed_delta_mae=reconstructed,
                identity_gap=reconstructed - global_delta,
                note="sum(count/total * group delta mae) must recover the pooled delta mae",
            ))
    return {"pairs": pairs, "contributions": contributions}


def _delta_groups(delta: np.ndarray, codes: np.ndarray, n_codes: int) -> list[dict[str, float]]:
    flat_d = delta.reshape(-1)
    flat_c = np.asarray(codes, dtype=np.int64).reshape(-1)
    count = np.bincount(flat_c, minlength=n_codes)
    sum_d = np.bincount(flat_c, weights=flat_d, minlength=n_codes)
    improved = np.bincount(flat_c, weights=(flat_d < -1e-8).astype(np.float64), minlength=n_codes)
    degraded = np.bincount(flat_c, weights=(flat_d > 1e-8).astype(np.float64), minlength=n_codes)
    improved_abs = np.bincount(flat_c, weights=np.maximum(-flat_d, 0), minlength=n_codes)
    degraded_abs = np.bincount(flat_c, weights=np.maximum(flat_d, 0), minlength=n_codes)
    rows = []
    for index in range(n_codes):
        n = int(count[index])
        rows.append({
            "count": n,
            "mean": float(sum_d[index] / n) if n else 0.0,
            "improved": float(improved[index] / n) if n else None,
            "degraded": float(degraded[index] / n) if n else None,
            "improved_abs": float(improved_abs[index]),
            "degraded_abs": float(degraded_abs[index]),
        })
    return rows


def _prediction_smoothing(data: FrequencyData) -> list[dict[str, Any]]:
    rows = []
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    usable = sigma > STD_FLOOR
    truth = data.truth[..., 0]
    above = usable & (truth > mu + sigma)
    below = usable & (truth < mu - sigma)
    for group in ("D", "A"):
        model = data.models.get((group, "best_by_inflow"))
        if model is None:
            rows.append(base_row(model_group=group, frequency=data.frequency, dataset_id=data.dataset_id, status="pending", slice_type="prediction_smoothing"))
            continue
        pred = model.pred[..., 0]
        dt = _expand(truth - mu, pred.shape)
        dp = pred - mu
        stats = beta_from(dt[:, usable], dp[:, usable])
        spatial = _spatial(data, pred, truth)
        temporal = _temporal(data, pred, truth)
        rows.append(base_row(
            model_group=group, experiment_id=model.experiment_id, dataset_id=data.dataset_id,
            frequency=data.frequency, checkpoint_type="best_by_inflow", channel="inflow", split="test",
            sampling_seed="42-46", aggregation="pooled_samples", slice_type="prediction_smoothing",
            slice_name="hourly_prior", status="complete", count=int(usable.sum() * pred.shape[0]),
            beta=stats.get("beta"), std_ratio=stats.get("std_ratio"), pearson=stats.get("pearson"),
            above_signed_error=float((pred[:, above] - truth[above]).mean()) if above.any() else None,
            below_signed_error=float((pred[:, below] - truth[below]).mean()) if below.any() else None,
            temporal_delta_ratio=temporal, spatial_delta_ratio=spatial,
            note="temporal/spatial ratios are RMS(pred difference) / RMS(truth difference) on adjacent slots or graph neighbors",
        ))
    return rows


def _temporal(data: FrequencyData, pred: np.ndarray, truth: np.ndarray) -> float | None:
    num = 0.0
    den = 0.0
    count = 0
    for day in dict.fromkeys(data.dates.tolist()):
        indexes = np.flatnonzero(data.dates == day)
        order = np.argsort(data.slots[indexes], kind="mergesort")
        indexes = indexes[order]
        if indexes.size < 2:
            continue
        d_pred = pred[:, indexes[1:]] - pred[:, indexes[:-1]]
        d_true = truth[indexes[1:]] - truth[indexes[:-1]]
        num += float(np.sum(d_pred ** 2))
        den += float(np.sum(d_true ** 2))
        count += int(d_true.size)
    if den <= 0 or count == 0:
        return None
    return float(np.sqrt(num / (pred.shape[0] * count)) / np.sqrt(den / count))


def _spatial(data: FrequencyData, pred: np.ndarray, truth: np.ndarray) -> float | None:
    src = data.neighbor_src
    dst = data.neighbor_dst
    if src.size == 0:
        return None
    # Subsample edges for speed, deterministic.
    step = max(1, src.size // 20000)
    src = src[::step]
    dst = dst[::step]
    d_pred = pred[:, :, src] - pred[:, :, dst]
    d_true = truth[:, src] - truth[:, dst]
    den = float(np.sum(d_true ** 2))
    if den <= 0:
        return None
    return float(np.sqrt(np.mean(d_pred ** 2)) / np.sqrt(np.mean(d_true ** 2)))
