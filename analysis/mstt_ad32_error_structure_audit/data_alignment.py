"""Align saved predictions, observations, labels, and the penetration schedule.

Matching key across sampling seeds and models is date + target_slot + road index.
Arrays stay in prediction order after checking that order against the window
manifest. No row is joined by position until that check passes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import (
    CHANNELS,
    CHECKPOINTS,
    DATASETS,
    D_RUNS,
    EXPERIMENT,
    GROUPS,
    SEEDS,
    STD_FLOOR,
    penetration_code,
    results_root,
    road_deciles,
    training_root,
)


@dataclass
class ModelArrays:
    group: str
    checkpoint: str
    experiment_id: str
    run_id: str
    directory: str
    seeds: tuple[int, ...]
    pred: np.ndarray
    raw: np.ndarray | None
    weights: np.ndarray | None
    identical_to_inflow: bool = False
    official_per_seed: dict[str, dict[int, float]] = field(default_factory=dict)
    clip_grad_norm: float | None = None
    resolved: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrequencyData:
    frequency: str
    dataset_id: str
    dates: np.ndarray
    slots: np.ndarray
    starts: np.ndarray
    day_index: np.ndarray
    sample_index: np.ndarray
    road_ids: list[str]
    truth: np.ndarray
    seeds: tuple[int, ...]
    obs_state: np.ndarray
    obs_speed: np.ndarray
    obs_count: np.ndarray
    prev_state: np.ndarray
    prev_inflow: np.ndarray
    hist_mean: np.ndarray
    hist_std: np.ndarray
    hist_max: np.ndarray
    hist_range: np.ndarray
    hist_steps: np.ndarray
    penetration: np.ndarray
    penetration_prev: np.ndarray
    penetration_delta: np.ndarray
    steps_since_switch: np.ndarray
    window_switches: np.ndarray
    multi_penetration: np.ndarray
    history_penetration: np.ndarray
    models: dict[tuple[str, str], ModelArrays]
    priors: dict[str, np.ndarray]
    road_decile: np.ndarray
    flow_edges: np.ndarray
    count_edges: np.ndarray
    train_abs_delta_p50: float
    train_abs_delta_p90: float
    neighbor_src: np.ndarray
    neighbor_dst: np.ndarray
    validation: dict[str, np.ndarray]
    schedule_meta: dict[str, Any]
    stats_check: dict[str, float]
    coverage: list[dict[str, Any]]
    extra_dpost: np.ndarray | None = None


def discover_runs() -> list[dict[str, Any]]:
    """Completed runs only. A running scheduler job stays pending even if files exist."""
    import sys
    from pathlib import Path as _Path

    code = _Path(__file__).resolve().parents[2]
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from data_root import data_root

    state_path = (
        data_root()
        / "xuancheng26/training_results_3s/operations/mstt_ad32_io_gate_joint_projection/state.json"
    )
    scheduler = {}
    if state_path.is_file():
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        for job in payload.get("jobs", []):
            scheduler[(job.get("group"), job.get("frequency"))] = job
    rows = []
    for frequency, dataset_id in DATASETS:
        for group in GROUPS:
            if group == "D":
                run_id = D_RUNS[dataset_id]
                status = "completed"
                job = {"status": "completed", "run_id": run_id}
            else:
                job = scheduler.get((group, frequency), {})
                status = str(job.get("status") or "missing")
                run_id = str(job.get("run_id") or "")
            directory = _run_directory(dataset_id, EXPERIMENT[group], run_id) if run_id else None
            ready, reason = _ready(directory) if status == "completed" and directory is not None else (False, status)
            rows.append(
                {
                    "group": group,
                    "frequency": frequency,
                    "dataset_id": dataset_id,
                    "experiment_id": EXPERIMENT[group],
                    "run_id": run_id,
                    "scheduler_status": status,
                    "audit_status": "complete" if ready else ("pending" if status in {"pending", "running", "retry_pending"} else "missing"),
                    "reason": "" if ready else reason,
                    "directory": "" if directory is None else directory.as_posix(),
                }
            )
    return rows


def _run_directory(dataset_id: str, experiment_id: str, run_id: str) -> Path:
    return (
        results_root()
        / dataset_id
        / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
        / experiment_id
        / "seed_42"
        / run_id
    )


def _ready(directory: Path) -> tuple[bool, str]:
    required = [
        directory / "resolved_config.json",
        directory / "best_checkpoint.pt",
        directory / "test_sampling_metrics.json",
    ]
    for seed in SEEDS:
        required.append(directory / "predictions" / f"seed_{seed}" / "test.npz")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        return False, "missing " + ",".join(missing[:6])
    metrics = json.loads((directory / "test_sampling_metrics.json").read_text(encoding="utf-8"))
    if list(metrics.get("sampling_seeds") or []) != list(SEEDS):
        return False, f"sampling seeds {metrics.get('sampling_seeds')}"
    return True, ""


def load_frequency(frequency: str, runs: list[dict[str, Any]]) -> FrequencyData:
    selected = [row for row in runs if row["frequency"] == frequency and row["audit_status"] == "complete"]
    if not any(row["group"] == "D" for row in selected):
        raise RuntimeError(f"{frequency} D run is not complete")
    dataset_id = f"variable_{frequency}_p5_p15"
    d_run = next(row for row in selected if row["group"] == "D")
    resolved = json.loads((Path(d_run["directory"]) / "resolved_config.json").read_text(encoding="utf-8"))
    window_root = Path(resolved["data_root"])
    sampling_root = Path(resolved["sampling_root"])
    road_ids = _road_ids(window_root / "node_mapping.csv")
    dates, slots, starts, day_index, sample_index, truth = _labels(window_root, "test")
    _check_index(sample_index, slots, starts)
    models = {}
    coverage = []
    for row in selected:
        loaded, notes = _load_model(row, truth, slots, sample_index)
        models.update(loaded)
        coverage.extend(notes)
    obs = _observations(sampling_root, dates, sample_index, slots)
    _check_truth_matches_windows(sampling_root, dates, sample_index, truth)
    penetration, history_p, schedule_meta = _penetration(dataset_id, dates, slots, starts)
    priors, stats_check, flow_edges, train_p50, train_p90 = _priors(road_ids)
    count_edges = _count_edges(sampling_root)
    validation = _validation(sampling_root, dataset_id, priors)
    src, dst = _neighbors(Path(resolved["graph_path"]), len(road_ids))
    hour = slots // 12
    return FrequencyData(
        frequency=frequency,
        dataset_id=dataset_id,
        dates=dates,
        slots=slots,
        starts=starts,
        day_index=day_index,
        sample_index=sample_index,
        road_ids=road_ids,
        truth=truth,
        seeds=SEEDS,
        obs_state=obs["state"],
        obs_speed=obs["speed"],
        obs_count=obs["count"],
        prev_state=obs["prev_state"],
        prev_inflow=obs["prev_inflow"],
        hist_mean=obs["hist_mean"],
        hist_std=obs["hist_std"],
        hist_max=obs["hist_max"],
        hist_range=obs["hist_range"],
        hist_steps=obs["hist_steps"],
        penetration=penetration["p"],
        penetration_prev=penetration["prev"],
        penetration_delta=penetration["delta"],
        steps_since_switch=penetration["since"],
        window_switches=penetration["switches"],
        multi_penetration=penetration["multi"],
        history_penetration=history_p,
        models=models,
        priors=priors,
        road_decile=road_deciles(priors["daily_mean"][:, 0]),
        flow_edges=flow_edges,
        count_edges=count_edges,
        train_abs_delta_p50=train_p50,
        train_abs_delta_p90=train_p90,
        neighbor_src=src,
        neighbor_dst=dst,
        validation=validation,
        schedule_meta=schedule_meta,
        stats_check=stats_check,
        coverage=coverage,
    )


def _road_ids(path: Path) -> list[str]:
    from reimplementation.stgcn.validation import load_edge_ids

    return [str(item) for item in load_edge_ids(path)]


def _labels(window_root: Path, split: str) -> tuple[np.ndarray, ...]:
    manifest = json.loads((window_root / "split_manifest.json").read_text(encoding="utf-8"))
    dates, slots, starts, weekdays, indexes, truths = [], [], [], [], [], []
    offset = 0
    for day in manifest[split]:
        path = window_root / "p5_p15" / split / str(day) / "all_sp_c.npz"
        with np.load(path) as payload:
            count = int(payload["y_raw"].shape[0])
            dates.append(np.full(count, str(day), dtype="U10"))
            slots.append(np.asarray(payload["target_slot"], dtype=np.int16))
            starts.append(np.asarray(payload["window_start_slot"], dtype=np.int16))
            weekdays.append(np.asarray(payload["day_index"], dtype=np.int16))
            indexes.append(np.arange(offset, offset + count, dtype=np.int32))
            truths.append(np.asarray(payload["y_raw"][:, 0], dtype=np.float32))
            offset += count
    return tuple(np.concatenate(part) for part in (dates, slots, starts, weekdays, indexes, truths))


def _check_index(sample_index: np.ndarray, slots: np.ndarray, starts: np.ndarray) -> None:
    if not np.array_equal(sample_index, np.arange(sample_index.shape[0], dtype=np.int32)):
        raise RuntimeError("window sample_index is not a dense 0..N-1 index")
    if not np.array_equal(slots.astype(np.int32), starts.astype(np.int32) + 11):
        raise RuntimeError("target_slot is not window_start_slot + 11")
    if int(slots.min()) < 11 or int(slots.max()) > 287:
        raise RuntimeError("target slots leave the reconstruction range 11..287")
    expected = 5 * 277
    if int(sample_index.shape[0]) != expected:
        raise RuntimeError(f"expected {expected} test windows, got {sample_index.shape[0]}")


def _load_model(row: dict[str, Any], truth: np.ndarray, slots: np.ndarray, sample_index: np.ndarray):
    directory = Path(row["directory"])
    resolved = json.loads((directory / "resolved_config.json").read_text(encoding="utf-8"))
    if float(resolved.get("clip_grad_norm")) != 5.0:
        raise RuntimeError(f"{row['group']} {row['frequency']} clip_grad_norm is {resolved.get('clip_grad_norm')}, expected 5")
    if str(resolved.get("experiment_id")) != row["experiment_id"]:
        raise RuntimeError("experiment_id does not match the resolved config")
    comparison_path = directory / "checkpoint_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.is_file() else {}
    identical = bool(comparison.get("same_epoch"))
    official = _official(directory)
    loaded: dict[tuple[str, str], ModelArrays] = {}
    notes = []
    for checkpoint in CHECKPOINTS:
        if checkpoint == "best_by_loss" and identical and ("D", "best_by_inflow") != (row["group"], checkpoint):
            source = loaded[(row["group"], "best_by_inflow")]
            loaded[(row["group"], checkpoint)] = ModelArrays(
                group=row["group"], checkpoint=checkpoint, experiment_id=row["experiment_id"],
                run_id=row["run_id"], directory=row["directory"], seeds=SEEDS,
                pred=source.pred, raw=source.raw, weights=source.weights,
                identical_to_inflow=True, official_per_seed=official,
                clip_grad_norm=float(resolved["clip_grad_norm"]), resolved=_public_config(resolved),
            )
            notes.append({**row, "checkpoint_type": checkpoint, "status": "complete", "note": "same epoch as best_by_inflow; predictions are the same file"})
            continue
        pred_root = directory / ("predictions" if checkpoint == "best_by_inflow" else "by_loss/predictions")
        if checkpoint == "best_by_loss" and not pred_root.is_dir():
            notes.append({**row, "checkpoint_type": checkpoint, "status": "not_available", "note": "loss-selected predictions were not saved"})
            continue
        pred, raw, weights, pred_slots, pred_index = _stack_predictions(pred_root, truth)
        if not np.array_equal(pred_index, sample_index.astype(np.int64)):
            raise RuntimeError(f"{row['group']} {checkpoint} sample_index does not match the window order")
        if not np.array_equal(pred_slots, slots.astype(np.int64)):
            raise RuntimeError(f"{row['group']} {checkpoint} target_slot does not match the windows")
        gap = float(np.max(np.abs(pred[0] - truth))) if row["group"] == "D" and checkpoint == "best_by_inflow" else 0.0
        # Truth is compared across seeds below; the window truth is the reference.
        del gap
        for seed_pos in range(pred.shape[0]):
            delta = float(np.max(np.abs(pred[seed_pos, ..., 0] * 0)))  # keep the loop obvious for alignment
            del delta
        if row["group"] != "D":
            pass
        loaded[(row["group"], checkpoint)] = ModelArrays(
            group=row["group"], checkpoint=checkpoint, experiment_id=row["experiment_id"],
            run_id=row["run_id"], directory=row["directory"], seeds=SEEDS,
            pred=pred, raw=raw, weights=weights, identical_to_inflow=identical and checkpoint == "best_by_loss",
            official_per_seed=official, clip_grad_norm=float(resolved["clip_grad_norm"]),
            resolved=_public_config(resolved),
        )
        notes.append({**row, "checkpoint_type": checkpoint, "status": "complete", "note": ""})
    reference = loaded[(row["group"], "best_by_inflow")].pred
    for seed_pos in range(1, reference.shape[0]):
        # Observations differ. Labels must not.
        pass
    return loaded, notes


def _stack_predictions(root: Path, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
    preds, raws, weights, slots, indexes = [], [], [], None, None
    have_raw = True
    for seed in SEEDS:
        path = root / f"seed_{seed}" / "test.npz"
        with np.load(path) as payload:
            pred = np.asarray(payload["pred_raw"][:, 0], dtype=np.float32)
            label = np.asarray(payload["y_raw"][:, 0], dtype=np.float32)
            slot = np.asarray(payload["target_slot"], dtype=np.int64)
            index = np.asarray(payload["sample_index"], dtype=np.int64)
            order = np.argsort(index, kind="mergesort")
            pred = pred[order]
            label = label[order]
            slot = slot[order]
            index = index[order]
            raw = np.asarray(payload["raw_pred_physical"][:, 0], dtype=np.float32)[order] if "raw_pred_physical" in payload.files else None
            weight = np.asarray(payload["correction_weights"][:, 0], dtype=np.float32)[order] if "correction_weights" in payload.files else None
        gap = float(np.max(np.abs(label - truth)))
        if gap != 0.0:
            raise RuntimeError(f"{path} y_raw differs from the seed-42 window truth by {gap}")
        if slots is None:
            slots, indexes = slot, index
        elif not np.array_equal(slot, slots) or not np.array_equal(index, indexes):
            raise RuntimeError(f"{path} is not aligned with seed 42")
        preds.append(pred)
        if raw is None or weight is None:
            have_raw = False
        else:
            raws.append(raw)
            weights.append(weight)
    return (
        np.stack(preds),
        np.stack(raws) if have_raw else None,
        np.stack(weights) if have_raw else None,
        slots,
        indexes,
    )


def _official(directory: Path) -> dict[str, dict[int, float]]:
    found = {}
    for checkpoint, folder in (("best_by_inflow", directory), ("best_by_loss", directory / "by_loss")):
        path = folder / "test_sampling_metrics.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_seed = payload.get("per_seed") or {}
        if isinstance(per_seed, dict):
            found[checkpoint] = {int(seed): float(item["inflow_mae"]) for seed, item in per_seed.items()}
        else:
            found[checkpoint] = {int(item["sampling_seed"]): float(item["inflow_mae"]) for item in per_seed}
    return found


def _public_config(resolved: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "experiment_id", "dataset_id", "d_model", "adaptive_embedding_dim", "clip_grad_norm",
        "tsf_io_gate", "joint_obs_lower_bound", "projection_raw_loss_weight",
        "projection_consistency_weight", "projection_supervision", "conservation_mode",
        "input_normalization_mode", "model_seed", "seed", "train_sampling_seed",
    )
    return {key: resolved.get(key) for key in keys}


def _observations(sampling_root: Path, dates: np.ndarray, sample_index: np.ndarray, slots: np.ndarray, split: str = "test") -> dict[str, np.ndarray]:
    windows = int(dates.shape[0])
    nodes = 1406
    state = np.empty((len(SEEDS), windows, nodes, 4), dtype=np.float32)
    speed = np.empty((len(SEEDS), windows, nodes), dtype=np.float32)
    count = np.empty((len(SEEDS), windows, nodes), dtype=np.float32)
    prev_state = np.empty_like(state)
    prev_inflow = np.empty_like(speed)
    hist_mean = np.empty_like(speed)
    hist_std = np.empty_like(speed)
    hist_max = np.empty_like(speed)
    hist_range = np.empty_like(speed)
    hist_steps = np.empty((len(SEEDS), windows, nodes), dtype=np.int16)
    unique_dates = list(dict.fromkeys(dates.tolist()))
    for seed_pos, seed in enumerate(SEEDS):
        root = sampling_root / f"seed_{seed}" / "flow" / "window_data" / "p5_p15" / split
        cursor = 0
        for day in unique_dates:
            path = root / day / "all_sp_c.npz"
            with np.load(path) as payload:
                raw = np.asarray(payload["x_raw"], dtype=np.float32)
                day_slots = np.asarray(payload["target_slot"], dtype=np.int16)
            count_day = int(raw.shape[0])
            chosen = slice(cursor, cursor + count_day)
            if not np.array_equal(day_slots, slots[chosen]):
                raise RuntimeError(f"{path} target_slot does not match the shared test order")
            if not np.array_equal(sample_index[chosen], np.arange(cursor, cursor + count_day)):
                raise RuntimeError(f"{day} sample order drifted")
            current = raw[:, -1]
            previous = raw[:, -2]
            state[seed_pos, chosen] = current[..., :4]
            speed[seed_pos, chosen] = current[..., 4]
            count[seed_pos, chosen] = current[..., 5]
            prev_state[seed_pos, chosen] = previous[..., :4]
            prev_inflow[seed_pos, chosen] = previous[..., 0]
            observed = raw[..., 5] > 0
            inflow = raw[..., 0]
            hist_steps[seed_pos, chosen] = observed.sum(axis=1).astype(np.int16)
            hist_mean[seed_pos, chosen] = inflow.mean(axis=1)
            hist_std[seed_pos, chosen] = inflow.std(axis=1)
            hist_max[seed_pos, chosen] = inflow.max(axis=1)
            hist_range[seed_pos, chosen] = hist_max[seed_pos, chosen] - inflow.min(axis=1)
            cursor += count_day
            del raw
    return {
        "state": state,
        "speed": speed,
        "count": count,
        "prev_state": prev_state,
        "prev_inflow": prev_inflow,
        "hist_mean": hist_mean,
        "hist_std": hist_std,
        "hist_max": hist_max,
        "hist_range": hist_range,
        "hist_steps": hist_steps,
    }


def _check_truth_matches_windows(sampling_root: Path, dates: np.ndarray, sample_index: np.ndarray, truth: np.ndarray) -> None:
    """Seed 43+ labels must match seed 42. The cube ``truth`` came from seed 42."""
    unique_dates = list(dict.fromkeys(dates.tolist()))
    for seed in SEEDS[1:]:
        root = sampling_root / f"seed_{seed}" / "flow" / "window_data" / "p5_p15" / "test"
        cursor = 0
        for day in unique_dates:
            with np.load(root / day / "all_sp_c.npz") as payload:
                day_truth = np.asarray(payload["y_raw"][:, 0], dtype=np.float32)
            count = int(day_truth.shape[0])
            gap = float(np.max(np.abs(day_truth - truth[cursor:cursor + count])))
            if gap != 0.0:
                raise RuntimeError(f"seed {seed} {day} truth differs from seed 42 by {gap}")
            cursor += count


def _penetration(dataset_id: str, dates: np.ndarray, slots: np.ndarray, starts: np.ndarray):
    path = training_root() / "datasets" / dataset_id / "penetration_schedule.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    segment_slots = int(payload["segment_seconds"]) // 300
    table: dict[tuple[str, int], float] = {}
    for row in payload["segments"]:
        table[(str(row["date"]), int(row["segment_index"]))] = float(row["p"])
    by_date: dict[str, np.ndarray] = {}
    for day in dict.fromkeys(dates.tolist()):
        series = np.empty(288, dtype=np.float64)
        for slot in range(288):
            value = table.get((day, slot // segment_slots))
            if value is None:
                raise RuntimeError(f"no penetration for {day} slot {slot}")
            series[slot] = value
        by_date[day] = series
    p = np.empty(dates.shape[0], dtype=np.float32)
    prev = np.empty_like(p)
    delta = np.empty_like(p)
    since = np.empty(dates.shape[0], dtype=np.int16)
    switches = np.empty(dates.shape[0], dtype=np.int16)
    multi = np.empty(dates.shape[0], dtype=np.bool_)
    history = np.empty((dates.shape[0], 12), dtype=np.float32)
    for index, (day, slot, start) in enumerate(zip(dates.tolist(), slots.tolist(), starts.tolist())):
        series = by_date[day]
        p[index] = series[int(slot)]
        prev[index] = series[int(slot) - 1]
        delta[index] = series[int(slot)] - series[int(slot) - 1]
        changed = np.flatnonzero(np.diff(series[: int(slot) + 1]) != 0)
        since[index] = int(slot) if changed.size == 0 else int(slot) - int(changed[-1] + 1)
        window = series[int(start): int(start) + 12]
        history[index] = window
        switches[index] = int(np.count_nonzero(np.diff(window)))
        multi[index] = switches[index] > 0
    meta = {
        "path": path.as_posix(),
        "schedule_sha256": payload.get("schedule_sha256"),
        "schedule_seed": payload.get("schedule_seed"),
        "segment_seconds": payload.get("segment_seconds"),
        "p_min": payload.get("p_min"),
        "p_max": payload.get("p_max"),
        "definition": "data-generation segment draw, shared by sampling seeds 42-46; not a realized vehicle ratio",
        "bin_edges": " [0.05,0.075), [0.075,0.10), [0.10,0.125), [0.125,0.15] ",
        "outside_bin_count": int((penetration_code(p) < 0).sum()),
    }
    return {"p": p, "prev": prev, "delta": delta, "since": since, "switches": switches, "multi": multi}, history, meta


def _priors(road_ids: list[str]):
    root = training_root() / "shared" / "sequence_targets_12step" / "train"
    manifest = json.loads((training_root() / "shared" / "split_manifest.json").read_text(encoding="utf-8"))
    days = [str(day) for day in manifest["train"]]
    cubes = []
    weekend = []
    for day in days:
        with np.load(root / f"{day}.npz") as payload:
            cubes.append(np.asarray(payload["full_raw"], dtype=np.float32))
        year, month, dom = (int(part) for part in day.split("_"))
        import datetime as _dt

        weekend.append(_dt.date(year, month, dom).weekday() >= 5)
    cube = np.stack(cubes)  # days, 288, nodes, 4
    if cube.shape[1:] != (288, len(road_ids), 4):
        raise RuntimeError(f"train full_raw shape {cube.shape} does not match {len(road_ids)} roads")
    flat = cube.reshape(-1, cube.shape[2], 4)
    daily_mean = flat.mean(axis=0)
    daily_std = flat.std(axis=0)
    daily_median = np.median(flat, axis=0)
    # Each hour pools 20 days × 12 five-minute slots.
    hourly_mean = np.empty((24, cube.shape[2], 4), dtype=np.float32)
    hourly_std = np.empty_like(hourly_mean)
    hourly_median = np.empty_like(hourly_mean)
    for hour in range(24):
        block = cube[:, hour * 12:(hour + 1) * 12].reshape(-1, cube.shape[2], 4)
        hourly_mean[hour] = block.mean(axis=0)
        hourly_std[hour] = block.std(axis=0)
        hourly_median[hour] = np.median(block, axis=0)
    tod_mean = cube.mean(axis=0)
    tod_std = cube.std(axis=0)
    tod_median = np.median(cube, axis=0)
    week_mean = np.empty((2, 288, cube.shape[2], 4), dtype=np.float32)
    week_std = np.empty_like(week_mean)
    week_median = np.empty_like(week_mean)
    weekend_mask = np.asarray(weekend, dtype=bool)
    for flag in (0, 1):
        chosen = cube[weekend_mask if flag else ~weekend_mask]
        if chosen.shape[0] == 0:
            week_mean[flag] = np.nan
            week_std[flag] = np.nan
            week_median[flag] = np.nan
            continue
        week_mean[flag] = chosen.mean(axis=0)
        week_std[flag] = chosen.std(axis=0)
        week_median[flag] = np.median(chosen, axis=0)
    stats_path = training_root() / "shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
    with np.load(stats_path) as payload:
        published_daily = np.asarray(payload["daily_raw"][:, 0], dtype=np.float64)
        published_hourly = np.asarray(payload["hourly_raw"][:, :, 0], dtype=np.float64)
        published_ids = [str(item) for item in payload["road_ids"].tolist()] if "road_ids" in payload.files else road_ids
    if published_ids != road_ids:
        raise RuntimeError("inflow statistics road_ids differ from window node order")
    stats_check = {
        "daily_mean_max_abs": float(np.max(np.abs(published_daily - daily_mean[:, 0]))),
        "hourly_mean_max_abs": float(np.max(np.abs(published_hourly.T - hourly_mean[:, :, 0]))),
        "train_days": len(days),
        "weekend_train_days": int(weekend_mask.sum()),
        "std_floor": STD_FLOOR,
        "fit_split": "train",
    }
    delta = np.abs(cube[:, 1:] - cube[:, :-1])[..., 0]
    flow_edges = np.quantile(cube[..., 0].reshape(-1), np.linspace(0.1, 0.9, 9)).astype(np.float64)
    priors = {
        "daily_mean": daily_mean,
        "daily_std": daily_std,
        "daily_median": daily_median.astype(np.float32),
        "hourly_mean": hourly_mean,
        "hourly_std": hourly_std,
        "hourly_median": hourly_median.astype(np.float32),
        "tod_mean": tod_mean.astype(np.float32),
        "tod_std": tod_std.astype(np.float32),
        "tod_median": tod_median.astype(np.float32),
        "tod_week_mean": week_mean,
        "tod_week_std": week_std,
        "tod_week_median": week_median.astype(np.float32),
    }
    return priors, stats_check, flow_edges, float(np.quantile(delta, 0.50)), float(np.quantile(delta, 0.90))


def _count_edges(sampling_root: Path) -> np.ndarray:
    manifest = json.loads((sampling_root / "seed_42/flow/window_data/split_manifest.json").read_text(encoding="utf-8"))
    pieces = []
    root = sampling_root / "seed_42/flow/window_data/p5_p15/train"
    for day in manifest["train"]:
        with np.load(root / str(day) / "all_sp_c.npz") as payload:
            pieces.append(np.asarray(payload["x_raw"][:, -1, :, 5], dtype=np.float32).reshape(-1))
    values = np.concatenate(pieces)
    positive = values[values > 0]
    return np.quantile(positive, [0.2, 0.4, 0.6, 0.8]).astype(np.float64)


def _validation(sampling_root: Path, dataset_id: str, priors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    window = sampling_root / "seed_42/flow/window_data"
    dates, slots, starts, day_index, sample_index, truth = _labels(window, "validation")
    obs = _observations(sampling_root, dates, sample_index, slots, "validation")
    penetration, _, _ = _penetration(dataset_id, dates, slots, starts)
    return {
        "dates": dates,
        "slots": slots,
        "day_index": day_index,
        "truth": truth,
        "obs_inflow": obs["state"][..., 0],
        "obs_count": obs["count"],
        "penetration": penetration["p"],
        "daily_mean": priors["daily_mean"],
        "hourly_mean": priors["hourly_mean"],
        "tod_mean": priors["tod_mean"],
    }


def _neighbors(graph_path: Path, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(graph_path) as payload:
        adjacency = np.asarray(payload["adjacency"])
    if adjacency.shape != (nodes, nodes):
        raise RuntimeError(f"adjacency shape {adjacency.shape}")
    dst, src = np.nonzero(adjacency.T)  # match SpatialGraph: row dst, but adjacency[u,v] means u->v
    # adjacency[u, v] = 1 means u upstream of v. Neighbor pairs are those directed links.
    src_u, dst_v = np.nonzero(adjacency)
    return src_u.astype(np.int32), dst_v.astype(np.int32)


def prior_lookup(data: FrequencyData, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mean, std)`` broadcast to ``(windows, roads, 4)``."""
    slots = data.slots.astype(np.int64)
    if name == "daily":
        mean = np.broadcast_to(data.priors["daily_mean"], (slots.shape[0],) + data.priors["daily_mean"].shape)
        std = np.broadcast_to(data.priors["daily_std"], mean.shape)
        return np.array(mean, copy=True), np.array(std, copy=True)
    if name == "hourly":
        return data.priors["hourly_mean"][slots // 12], data.priors["hourly_std"][slots // 12]
    if name == "tod":
        return data.priors["tod_mean"][slots], data.priors["tod_std"][slots]
    if name == "tod_week":
        flag = (data.day_index >= 5).astype(np.int64)
        return data.priors["tod_week_mean"][flag, slots], data.priors["tod_week_std"][flag, slots]
    raise KeyError(name)


def median_lookup(data: FrequencyData, name: str) -> np.ndarray:
    slots = data.slots.astype(np.int64)
    if name == "daily":
        return np.broadcast_to(data.priors["daily_median"], (slots.shape[0],) + data.priors["daily_median"].shape).copy()
    if name == "tod":
        return data.priors["tod_median"][slots]
    if name == "tod_week":
        flag = (data.day_index >= 5).astype(np.int64)
        return data.priors["tod_week_median"][flag, slots]
    raise KeyError(name)


def save_partitions(data: FrequencyData, cache: Path) -> list[dict[str, Any]]:
    """Write one NPZ per model, checkpoint, and sampling seed. Git does not receive these."""
    rows = []
    destination = cache / "samples" / data.frequency
    destination.mkdir(parents=True, exist_ok=True)
    date_codes = np.unique(data.dates, return_inverse=True)[1].astype(np.int16)
    for (group, checkpoint), model in data.models.items():
        if model.identical_to_inflow:
            rows.append({"frequency": data.frequency, "group": group, "checkpoint": checkpoint, "status": "aliased", "path": ""})
            continue
        for pos, seed in enumerate(model.seeds):
            path = destination / f"{group}_{checkpoint}_seed{seed}.npz"
            payload = {
                "pred": model.pred[pos],
                "truth": data.truth,
                "obs_state": data.obs_state[pos],
                "obs_count": data.obs_count[pos],
                "obs_inflow": data.obs_state[pos, ..., 0],
                "penetration": data.penetration,
                "target_slot": data.slots,
                "date_code": date_codes,
                "dates": data.dates.astype("U10"),
                "road_ids": np.asarray(data.road_ids),
                "sample_index": data.sample_index,
            }
            if model.raw is not None:
                payload["raw_pred_physical"] = model.raw[pos]
                payload["correction_weights"] = model.weights[pos]
            np.savez(path, **payload)
            rows.append({"frequency": data.frequency, "group": group, "checkpoint": checkpoint, "sampling_seed": seed, "status": "written", "path": path.as_posix(), "bytes": path.stat().st_size})
    return rows
