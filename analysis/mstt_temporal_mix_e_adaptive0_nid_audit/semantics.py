"""Q7. Train-set road profiles and, when they exist, validation error profiles.

Full-state train targets are read once. A date that repeats across sampling
seeds is not in those files. Official ``arranged_rest`` is the day type.
Test predictions are never opened.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    CHANNELS,
    EVAL_SEEDS,
    N_NODES,
    atomic_json,
    atomic_npz,
    done_matches,
    file_sha256,
    mark_done,
    read_json,
    canonical_sha,
)


SLOTS = 288
MORNING = (7 * 12, 9 * 12)
EVENING = (17 * 12, 19 * 12)


def train_cache(destination: Path, roads: dict[str, Any], train_dates: list[str], *, rerun: bool = False) -> dict[str, Any]:
    """Read full-state targets for the verified Adaptive0 train dates. The calendar supplies ``arranged_rest`` only."""
    requested = [str(day) for day in train_dates]
    fingerprint = canonical_sha({
        "roads": roads["road_ids_sha256"], "channels": CHANNELS, "day_type": "arranged_rest",
        "train_dates": requested,
    })
    marker = destination / "done.json"
    if not rerun and done_matches(marker, fingerprint) and (destination / "roads.npz").is_file() and (destination / "adjacency.npy").is_file():
        cached = read_json(destination / "coverage.json", {})
        if isinstance(cached, dict) and cached.get("status") == "complete":
            return cached
    from MSTT.time_calendar import load_calendar

    calendar = load_calendar()
    root = _target_root()
    files = {path.stem: path for path in sorted(root.glob("*.npz"))} if root.is_dir() else {}
    missing = [date for date in requested if date not in files or date not in calendar]
    skipped = [name for name in files if name not in set(requested)]
    if not requested or len(missing) == len(requested):
        payload = {
            "status": "missing",
            "reason": f"verified train targets missing under {root}",
            "verified_train_dates": requested,
            "train_dates": [],
            "missing_dates": missing,
        }
        atomic_json(destination / "coverage.json", payload)
        return payload
    sum_state = np.zeros((N_NODES, 4), dtype=np.float64)
    sumsq = np.zeros((N_NODES, 4), dtype=np.float64)
    count = np.zeros(N_NODES, dtype=np.int64)
    curve = np.zeros((2, SLOTS, N_NODES, 4), dtype=np.float64)
    curve_days = np.zeros(2, dtype=np.int64)
    used = []
    for date in requested:
        path = files.get(date)
        if path is None or date not in calendar:
            continue
        with np.load(path) as payload:
            if "edge_ids" not in payload.files or "full_raw" not in payload.files:
                raise RuntimeError(f"{path.name} has no edge_ids/full_raw")
            edge_ids = [str(item) for item in payload["edge_ids"].tolist()]
            if edge_ids != [str(item) for item in roads["road_ids"]]:
                raise RuntimeError(f"{path.name} edge order differs from the proven node order")
            values = np.asarray(payload["full_raw"], dtype=np.float64)
        if values.shape != (SLOTS, N_NODES, 4) or not np.isfinite(values).all():
            raise RuntimeError(f"{path.name} full_raw shape or values are unusable")
        day_type = int(calendar[date]["arranged_rest"])
        if day_type not in (0, 1):
            raise RuntimeError(f"{date} arranged_rest={day_type}")
        sum_state += values.sum(axis=0)
        sumsq += np.square(values).sum(axis=0)
        count += SLOTS
        curve[day_type] += values
        curve_days[day_type] += 1
        used.append(date)
    mean = sum_state / np.maximum(count[:, None], 1)
    variance = sumsq / np.maximum(count[:, None], 1) - np.square(mean)
    variance = np.maximum(variance, 0.0)
    std = np.sqrt(variance)
    destination.mkdir(parents=True, exist_ok=True)
    attributes = _static_attributes(roads)
    atomic_npz(
        destination / "roads.npz",
        mean=mean, std=std, count=count, curve=curve, curve_days=curve_days,
        length=attributes["length"], static_speed=attributes["static_speed"],
        in_degree=attributes["in_degree"], out_degree=attributes["out_degree"],
    )
    store_adjacency(destination, roads)
    coverage = {
        "status": "complete",
        "fingerprint": fingerprint,
        "target_root": root.as_posix(),
        "verified_train_dates": requested,
        "train_dates": used,
        "missing_dates": missing,
        "skipped_non_train_files": skipped,
        "work_days": int(curve_days[0]),
        "rest_days": int(curve_days[1]),
        "day_type": "arranged_rest from the official calendar for the verified Adaptive0 train dates; the calendar train list is not the date source",
        "count_policy": "one full-state file per train date; sampling seeds are not repeated",
        "cv_definition": "population std/mean; null when the mean is 0",
        "observed_speed": "unavailable; sequence targets have no speed channel",
        "static_speed": "r_nodes.speed, the static attribute, not an observed speed",
        "graph_direction": roads.get("adjacency_definition"),
        "zero_norm_dates": missing,
    }
    atomic_json(destination / "coverage.json", coverage)
    mark_done(marker, fingerprint, {"dates": len(used)})
    return coverage


def class_profiles(cache: Path, labels: np.ndarray, *, preprocess: str, k: int, frequency_scope: str) -> list[dict[str, Any]]:
    with np.load(cache / "roads.npz") as payload:
        mean = np.asarray(payload["mean"])
        std = np.asarray(payload["std"])
        curve = np.asarray(payload["curve"])
        curve_days = np.asarray(payload["curve_days"])
        length = np.asarray(payload["length"])
        speed = np.asarray(payload["static_speed"])
        in_degree = np.asarray(payload["in_degree"])
        out_degree = np.asarray(payload["out_degree"])
    graph = _adjacency(cache)
    rows = []
    inflow = mean[:, 0]
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        size = int(members.size)
        row: dict[str, Any] = {
            "preprocess": preprocess,
            "k": int(k),
            "label_source": frequency_scope,
            "class_id": int(label),
            "size": size,
            "fraction": size / N_NODES,
            "small_class": int(size < max(1, round(0.01 * N_NODES))),
        }
        for channel_index, channel in enumerate(CHANNELS):
            values = mean[members, channel_index]
            row[f"{channel}_mean"] = float(values.mean()) if size else None
            row[f"{channel}_variance_across_roads"] = float(values.var()) if size else None
            row[f"{channel}_p10"] = float(np.quantile(values, 0.10)) if size else None
            row[f"{channel}_p50"] = float(np.quantile(values, 0.50)) if size else None
            row[f"{channel}_p90"] = float(np.quantile(values, 0.90)) if size else None
            row[f"{channel}_mean_within_road_std"] = float(std[members, channel_index].mean()) if size else None
            row[f"{channel}_cv"] = _cv(float(values.mean()), float(values.std())) if size else None
        work = _curve(curve, curve_days, 0, members, 0)
        rest = _curve(curve, curve_days, 1, members, 0)
        row.update(_shape("work", work))
        row.update(_shape("rest", rest))
        row["length_mean"] = float(length[members].mean()) if size else None
        row["static_speed_mean"] = float(speed[members].mean()) if size else None
        row["in_degree_mean"] = float(in_degree[members].mean()) if size else None
        row["out_degree_mean"] = float(out_degree[members].mean()) if size else None
        same, cross, outgoing = _edge_mix(graph, labels, members)
        row["outgoing_edges"] = outgoing
        row["same_class_outgoing_fraction"] = same
        row["cross_class_outgoing_fraction"] = cross
        dispersion = _shape_dispersion(curve, curve_days, members)
        row["shape_dispersion_work_inflow"] = dispersion["value"]
        row["shape_dispersion_roads"] = dispersion["roads_used"]
        row["shape_dispersion_definition"] = (
            "workday inflow, each road divided by its own 288-slot mean, "
            "then the cross-road std at each slot averaged over slots; zero-mean roads are dropped"
        )
        row["work_days"] = int(curve_days[0])
        row["rest_days"] = int(curve_days[1])
        row["zero_mean_inflow_roads"] = int(np.count_nonzero(inflow[members] == 0.0))
        rows.append(row)
    return rows


def flow_quantile_labels(cache: Path, k: int) -> np.ndarray:
    """Equal-count bins of train mean inflow. Ties keep the smaller node index."""
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import renumber_by_min_index

    with np.load(cache / "roads.npz") as payload:
        inflow = np.asarray(payload["mean"][:, 0], dtype=np.float64)
    order = np.argsort(inflow, kind="mergesort")
    labels = np.empty(N_NODES, dtype=np.int64)
    labels[order] = np.minimum((np.arange(N_NODES) * int(k)) // N_NODES, int(k) - 1)
    return renumber_by_min_index(labels)


def load_validation_seeds(run_dir: Path, checkpoint_sha: str, frequency: str, validation_dates: list[str]) -> dict[str, Any]:
    """Per-seed road error sums. A missing seed stays missing and is not added into a pooled denominator."""
    seeds: dict[str, Any] = {}
    gaps = []
    for seed in EVAL_SEEDS:
        opened = _open_validation_seed(Path(run_dir), checkpoint_sha, int(seed), validation_dates)
        if opened["status"] != "ready":
            gaps.append({"seed": int(seed), "reason": opened["reason"]})
            continue
        error = opened["prediction"] - opened["truth"]
        windows = int(error.shape[0])
        seeds[str(seed)] = {
            "seed": int(seed),
            "windows": windows,
            "absolute": np.abs(error).sum(axis=0),
            "signed": error.sum(axis=0),
            "under": (error < 0).sum(axis=0).astype(np.float64),
            "over": (error > 0).sum(axis=0).astype(np.float64),
            "count": np.full((N_NODES, 4), windows, dtype=np.float64),
        }
    return {
        "status": "ready" if len(seeds) == len(EVAL_SEEDS) else "partial",
        "frequency": frequency,
        "run_dir": Path(run_dir).as_posix(),
        "checkpoint_sha256": checkpoint_sha,
        "validation_dates": [str(item) for item in validation_dates],
        "seeds": seeds,
        "gaps": gaps,
        "used_test": False,
        "denominator": "validation windows x roads in that seed; pooled sums those seeds only when every seed is present",
    }


def class_error_tables(bundle: dict[str, Any], labels: np.ndarray, *, preprocess: str, k: int, model: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Class rows are per seed and, when every seed loaded, one pooled row. Network rows are a separate口径."""
    class_rows: list[dict[str, Any]] = []
    network_rows: list[dict[str, Any]] = []
    pooled = {name: np.zeros((N_NODES, 4), dtype=np.float64) for name in ("absolute", "signed", "under", "over", "count")}
    for seed, part in bundle["seeds"].items():
        class_rows.extend(_class_channel_rows(
            part, labels, preprocess=preprocess, k=k, frequency=bundle["frequency"], model=model, seed=str(seed),
        ))
        network_rows.extend(_network_channel_rows(part, frequency=bundle["frequency"], model=model, seed=str(seed), checkpoint=bundle["checkpoint_sha256"]))
        for name in pooled:
            pooled[name] += part[name]
    if not bundle["gaps"]:
        pooled_part = {"windows": sum(int(part["windows"]) for part in bundle["seeds"].values()), **pooled}
        class_rows.extend(_class_channel_rows(
            pooled_part, labels, preprocess=preprocess, k=k, frequency=bundle["frequency"], model=model, seed="pooled",
        ))
        network_rows.extend(_network_channel_rows(
            pooled_part, frequency=bundle["frequency"], model=model, seed="pooled", checkpoint=bundle["checkpoint_sha256"],
        ))
    return class_rows, network_rows


def pair_validation(
    left: dict[str, Any],
    right: dict[str, Any],
    labels: np.ndarray,
    *,
    preprocess: str,
    k: int,
    road_order_sha256: str,
) -> list[dict[str, Any]]:
    """Same-frequency Adaptive0 minus E on windows whose truth matches. Test archives are not read."""
    rows = []
    paired_parts = []
    for seed in EVAL_SEEDS:
        key = str(seed)
        if key not in left["seeds"] or key not in right["seeds"]:
            missing = "adaptive0" if key not in left["seeds"] else "e"
            reason = next((item["reason"] for item in left["gaps"] + right["gaps"] if int(item["seed"]) == int(seed)), "archive missing")
            rows.append({
                "frequency": left["frequency"], "seed": int(seed), "preprocess": preprocess, "k": int(k),
                "status": "unavailable", "reason": f"{missing} {left['frequency']} seed {seed}: {reason}",
                "model_pair": "adaptive0-e",
            })
            continue
        opened_left = _open_validation_seed(Path(left["run_dir"]), left["checkpoint_sha256"], int(seed), left["validation_dates"])
        opened_right = _open_validation_seed(Path(right["run_dir"]), right["checkpoint_sha256"], int(seed), right["validation_dates"])
        if opened_left["status"] != "ready" or opened_right["status"] != "ready":
            reason = opened_left.get("reason") if opened_left["status"] != "ready" else opened_right.get("reason")
            rows.append({
                "frequency": left["frequency"], "seed": int(seed), "preprocess": preprocess, "k": int(k),
                "status": "unavailable", "reason": reason, "model_pair": "adaptive0-e",
            })
            continue
        paired = _pair_seed(opened_left, opened_right)
        if paired["status"] != "ready":
            rows.append({
                "frequency": left["frequency"], "seed": int(seed), "preprocess": preprocess, "k": int(k),
                "status": "unavailable", "reason": paired["reason"], "model_pair": "adaptive0-e",
            })
            continue
        paired_parts.append(paired)
        rows.extend(_pair_class_rows(paired, labels, preprocess=preprocess, k=k, frequency=left["frequency"], seed=str(seed), road_order_sha256=road_order_sha256))
    if len(paired_parts) == len(EVAL_SEEDS):
        combined = {
            "windows": sum(int(part["windows"]) for part in paired_parts),
            "truth_max_abs": max(float(part["truth_max_abs"]) for part in paired_parts),
        }
        for name in ("absolute", "signed", "count"):
            combined[name] = sum(part[name] for part in paired_parts)
            combined[f"e_{name}"] = sum(part[f"e_{name}"] for part in paired_parts)
        rows.extend(_pair_class_rows(combined, labels, preprocess=preprocess, k=k, frequency=left["frequency"], seed="pooled", road_order_sha256=road_order_sha256))
    return rows


def _open_validation_seed(run_dir: Path, checkpoint_sha: str, seed: int, validation_dates: list[str]) -> dict[str, Any]:
    path = run_dir / "predictions" / f"seed_{seed}" / "validation.npz"
    identity = path.with_suffix(".identity.json")
    if not path.is_file() or not identity.is_file():
        return {"status": "missing", "reason": f"validation archive for seed {seed} is absent"}
    meta = read_json(identity, {})
    if str(meta.get("checkpoint_sha256") or "") != checkpoint_sha or str(meta.get("split") or "") != "validation":
        return {"status": "missing", "reason": f"seed {seed} archive is not the inflow checkpoint validation split"}
    if int(meta.get("seed") or -1) != int(seed):
        return {"status": "missing", "reason": f"seed {seed} archive identity says seed {meta.get('seed')}"}
    with np.load(path) as payload:
        missing = [key for key in ("pred_raw", "y_raw", "sample_index", "window_start_slot", "target_slot", "day_index") if key not in payload.files]
        if missing:
            return {"status": "missing", "reason": f"seed {seed} archive is missing {missing}"}
        pred = _squeeze_time(np.asarray(payload["pred_raw"], dtype=np.float64))
        truth = _squeeze_time(np.asarray(payload["y_raw"], dtype=np.float64))
        sample_index = np.asarray(payload["sample_index"]).reshape(-1)
        window_start = np.asarray(payload["window_start_slot"]).reshape(-1)
        target_slot = np.asarray(payload["target_slot"]).reshape(-1)
        day_index = np.asarray(payload["day_index"]).reshape(-1)
    if pred.shape != truth.shape or pred.shape[1:] != (N_NODES, 4):
        return {"status": "missing", "reason": f"seed {seed} prediction shape {pred.shape}"}
    if not (len(sample_index) == len(window_start) == len(target_slot) == len(day_index) == pred.shape[0]):
        return {"status": "missing", "reason": f"seed {seed} window keys do not match the prediction rows"}
    if len(set(int(item) for item in sample_index.tolist())) != len(sample_index):
        return {"status": "missing", "reason": f"seed {seed} sample_index values are not unique"}
    try:
        dates = _dates_from_windows(sample_index, window_start, validation_dates)
    except RuntimeError as exc:
        return {"status": "missing", "reason": f"seed {seed}: {exc}"}
    if not _weekdays_match(dates, day_index):
        return {"status": "missing", "reason": f"seed {seed} day_index does not match the weekday of the split date"}
    keys = list(zip(
        (int(item) for item in sample_index.tolist()),
        (str(item) for item in dates.tolist()),
        (int(item) for item in window_start.tolist()),
        (int(item) for item in target_slot.tolist()),
    ))
    if len(set(keys)) != len(keys):
        return {"status": "missing", "reason": f"seed {seed} window keys are not unique"}
    return {"status": "ready", "prediction": pred, "truth": truth, "keys": keys}


def _dates_from_windows(sample_index: np.ndarray, window_start: np.ndarray, validation_dates: list[str]) -> np.ndarray:
    """Date from the validation split order after sorting by ``sample_index``. ``day_index`` is not a date."""
    order = np.argsort(np.asarray(sample_index), kind="mergesort")
    starts = np.asarray(window_start, dtype=np.int64)[order]
    position_sorted = np.concatenate([[0], np.cumsum(starts[1:] <= starts[:-1])]).astype(np.int64)
    position = np.empty(len(order), dtype=np.int64)
    position[order] = position_sorted
    if int(position.min()) < 0 or int(position.max()) >= len(validation_dates):
        raise RuntimeError(
            f"window day position {int(position.min())}..{int(position.max())} is outside {len(validation_dates)} validation dates"
        )
    return np.asarray([validation_dates[int(item)] for item in position], dtype=object)


def _weekdays_match(dates: np.ndarray, day_index: np.ndarray) -> bool:
    from MSTT.time_calendar import load_calendar

    calendar = load_calendar()
    for date, weekday in zip(dates.tolist(), np.asarray(day_index).reshape(-1).tolist()):
        row = calendar.get(str(date))
        if row is None or int(row["dow"]) != int(weekday) % 7:
            return False
    return True


def _pair_seed(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    right_at = {key: index for index, key in enumerate(right["keys"])}
    common = [index for index, key in enumerate(left["keys"]) if key in right_at]
    if not common:
        return {"status": "unavailable", "reason": "no common validation window after aligning sample_index, date, start slot, and target slot"}
    left_index = np.asarray(common, dtype=np.int64)
    right_index = np.asarray([right_at[left["keys"][index]] for index in common], dtype=np.int64)
    truth_gap = float(np.max(np.abs(left["truth"][left_index] - right["truth"][right_index])))
    if truth_gap > 1e-4:
        return {"status": "unavailable", "reason": f"aligned validation truth differs by {truth_gap:.6g}"}
    error = left["prediction"][left_index] - left["truth"][left_index]
    other = right["prediction"][right_index] - right["truth"][right_index]
    windows = int(left_index.size)
    count = np.full((N_NODES, 4), windows, dtype=np.float64)
    return {
        "status": "ready",
        "windows": windows,
        "truth_max_abs": truth_gap,
        "absolute": np.abs(error).sum(axis=0),
        "signed": error.sum(axis=0),
        "count": count,
        "e_absolute": np.abs(other).sum(axis=0),
        "e_signed": other.sum(axis=0),
        "e_count": count.copy(),
    }


def _class_channel_rows(part, labels, *, preprocess, k, frequency, model, seed) -> list[dict[str, Any]]:
    rows = []
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        for channel_index, channel in enumerate(CHANNELS):
            total = float(part["count"][members, channel_index].sum())
            abs_sum = float(part["absolute"][members, channel_index].sum())
            signed_sum = float(part["signed"][members, channel_index].sum())
            under_sum = float(part["under"][members, channel_index].sum()) if "under" in part else None
            over_sum = float(part["over"][members, channel_index].sum()) if "over" in part else None
            rows.append({
                "model": model,
                "frequency": frequency,
                "preprocess": preprocess,
                "k": int(k),
                "class_id": int(label),
                "class_size": int(members.size),
                "channel": channel,
                "seed": seed,
                "split": "validation",
                "status": "ready",
                "windows": int(part["windows"]),
                "count": total,
                "abs_sum": abs_sum,
                "signed_sum": signed_sum,
                "under_count": under_sum,
                "over_count": over_sum,
                "mae": abs_sum / total if total else None,
                "signed_error": signed_sum / total if total else None,
                "under_fraction": under_sum / total if total and under_sum is not None else None,
                "over_fraction": over_sum / total if total and over_sum is not None else None,
            })
    return rows


def _network_channel_rows(part, *, frequency, model, seed, checkpoint) -> list[dict[str, Any]]:
    rows = []
    for channel_index, channel in enumerate(CHANNELS):
        total = float(part["count"][:, channel_index].sum())
        abs_sum = float(part["absolute"][:, channel_index].sum())
        signed_sum = float(part["signed"][:, channel_index].sum())
        rows.append({
            "model": model,
            "frequency": frequency,
            "seed": seed,
            "split": "validation",
            "channel": channel,
            "windows": int(part["windows"]),
            "count": total,
            "abs_sum": abs_sum,
            "signed_sum": signed_sum,
            "mae": abs_sum / total if total else None,
            "signed_error": signed_sum / total if total else None,
            "checkpoint_sha256": checkpoint,
            "scope": "all_roads",
        })
    return rows


def _pair_class_rows(part, labels, *, preprocess, k, frequency, seed, road_order_sha256) -> list[dict[str, Any]]:
    rows = []
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        for channel_index, channel in enumerate(CHANNELS):
            total = float(part["count"][members, channel_index].sum())
            other_total = float(part["e_count"][members, channel_index].sum())
            if total != other_total:
                raise RuntimeError("paired denominators differ inside one class")
            left_mae = float(part["absolute"][members, channel_index].sum()) / total if total else None
            right_mae = float(part["e_absolute"][members, channel_index].sum()) / total if total else None
            left_signed = float(part["signed"][members, channel_index].sum()) / total if total else None
            right_signed = float(part["e_signed"][members, channel_index].sum()) / total if total else None
            rows.append({
                "frequency": frequency,
                "seed": seed,
                "preprocess": preprocess,
                "k": int(k),
                "class_id": int(label),
                "class_size": int(members.size),
                "channel": channel,
                "split": "validation",
                "status": "ready",
                "model_pair": "adaptive0-e",
                "common_windows": int(part["windows"]),
                "count": total,
                "adaptive0_mae": left_mae,
                "e_mae": right_mae,
                "mae_delta": None if left_mae is None or right_mae is None else left_mae - right_mae,
                "adaptive0_signed": left_signed,
                "e_signed": right_signed,
                "signed_delta": None if left_signed is None or right_signed is None else left_signed - right_signed,
                "truth_max_abs": part.get("truth_max_abs"),
                "road_order_sha256": road_order_sha256,
            })
    return rows


def _target_root() -> Path:
    from data_root import data_root

    return data_root() / "xuancheng26" / "training_data_3s" / "shared" / "sequence_targets_12step" / "train"


def _static_attributes(roads: dict[str, Any]) -> dict[str, np.ndarray]:
    import csv

    ids = [str(item) for item in roads["road_ids"]]
    length = np.full(N_NODES, np.nan)
    speed = np.full(N_NODES, np.nan)
    with Path(roads["r_nodes"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["edge_id"] for row in rows] != ids:
        raise RuntimeError("r_nodes.csv order differs from the proven node order")
    if "length" not in rows[0] or "speed" not in rows[0]:
        raise RuntimeError("r_nodes.csv has no length/speed columns")
    for index, row in enumerate(rows):
        length[index] = float(row["length"])
        speed[index] = float(row["speed"])
    graph_path = Path(roads["graph_path"])
    with np.load(graph_path) as payload:
        edge_ids = [str(item) for item in payload["edge_ids"].tolist()]
        if edge_ids != ids:
            raise RuntimeError("r_graph edge order differs from the proven node order")
        adjacency = np.asarray(payload["adjacency"], dtype=np.float64)
    if adjacency.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"adjacency shape {adjacency.shape}")
    np.fill_diagonal(adjacency, 0.0)
    roads["_adjacency"] = adjacency
    return {
        "length": length,
        "static_speed": speed,
        "in_degree": adjacency.sum(axis=0),
        "out_degree": adjacency.sum(axis=1),
    }


def _adjacency(cache: Path) -> np.ndarray:
    path = cache / "adjacency.npy"
    if not path.is_file():
        raise RuntimeError("train cache has no adjacency.npy")
    adjacency = np.load(path)
    if adjacency.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"cached adjacency shape {adjacency.shape}")
    return adjacency


def _member_slots(curve: np.ndarray, day_type: int, members: np.ndarray, channel: int) -> np.ndarray:
    """Day-type and channel with basic indexes, then the road axis. Shape is ``[288, n_roads]``."""
    block = np.asarray(curve[int(day_type), :, :, int(channel)])
    if block.shape != (SLOTS, N_NODES):
        raise RuntimeError(f"diurnal block shape {block.shape} != {(SLOTS, N_NODES)}")
    return block[:, np.asarray(members, dtype=np.int64)]


def _curve(curve: np.ndarray, days: np.ndarray, day_type: int, members: np.ndarray, channel: int) -> np.ndarray:
    if int(days[day_type]) <= 0 or members.size == 0:
        return np.full(SLOTS, np.nan)
    selected = _member_slots(curve, day_type, members, channel)
    return selected.sum(axis=1) / (float(days[day_type]) * float(members.size))


def _shape(name: str, curve: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(curve).all():
        return {f"{name}_peak_slot": None, f"{name}_peak_trough": None, f"{name}_morning": None, f"{name}_evening": None, f"{name}_normalized_peak_slot": None}
    peak = int(np.argmax(curve))
    scale = float(curve.mean())
    normalized_peak = None if scale == 0.0 else int(np.argmax(curve / scale))
    return {
        f"{name}_peak_slot": peak,
        f"{name}_peak_trough": float(curve.max() - curve.min()),
        f"{name}_morning": float(curve[MORNING[0]:MORNING[1]].mean()),
        f"{name}_evening": float(curve[EVENING[0]:EVENING[1]].mean()),
        f"{name}_normalized_peak_slot": normalized_peak,
    }


def _shape_dispersion(curve: np.ndarray, days: np.ndarray, members: np.ndarray) -> dict[str, Any]:
    empty = {"value": None, "roads_used": 0}
    if int(days[0]) <= 0 or members.size < 2:
        return empty
    per_road = _member_slots(curve, 0, members, 0).T / float(days[0])
    if per_road.shape != (members.size, SLOTS):
        raise RuntimeError(f"per-road diurnal shape {per_road.shape} != {(members.size, SLOTS)}")
    scale = per_road.mean(axis=1)
    keep = scale > 0
    if int(keep.sum()) < 2:
        return empty
    normalized = per_road[keep] / scale[keep, None]
    return {"value": float(normalized.std(axis=0).mean()), "roads_used": int(keep.sum())}


def diurnal_curve_rows(cache: Path, labels: np.ndarray, *, preprocess: str, k: int, label_source: str) -> list[dict[str, Any]]:
    """One row per slot. ``raw_mean`` is the class mean; ``scale_free_mean`` divides that curve by its own mean."""
    with np.load(cache / "roads.npz") as payload:
        curve = np.asarray(payload["curve"])
        curve_days = np.asarray(payload["curve_days"])
    rows = []
    for label in range(int(k)):
        members = np.flatnonzero(labels == label)
        for day_type, name in ((0, "work"), (1, "rest")):
            series = _curve(curve, curve_days, day_type, members, 0)
            finite = bool(np.isfinite(series).all())
            scale = float(series.mean()) if finite else None
            for slot, raw in enumerate(series.tolist()):
                raw_value = None if not np.isfinite(raw) else float(raw)
                rows.append({
                    "preprocess": preprocess,
                    "k": int(k),
                    "label_source": label_source,
                    "class_id": int(label),
                    "day_type": name,
                    "arranged_rest": day_type,
                    "slot": int(slot),
                    "raw_mean": raw_value,
                    "scale_free_mean": None if raw_value is None or not scale else raw_value / scale,
                    "n_days": int(curve_days[day_type]),
                    "n_roads": int(members.size),
                })
    return rows


def _edge_mix(adjacency: np.ndarray, labels: np.ndarray, members: np.ndarray) -> tuple[float | None, float | None, int]:
    outgoing = int(adjacency[members].sum())
    if outgoing == 0:
        return None, None, 0
    same = 0.0
    for node in members.tolist():
        targets = np.flatnonzero(adjacency[node] > 0)
        if targets.size == 0:
            continue
        same += float(np.count_nonzero(labels[targets] == labels[node]) )
    return same / outgoing, 1.0 - same / outgoing, outgoing


def _cv(mean: float, std: float) -> float | None:
    if mean == 0.0:
        return None
    return std / abs(mean)


def _squeeze_time(values: np.ndarray) -> np.ndarray:
    if values.ndim == 4 and values.shape[1] == 1:
        return values[:, 0]
    if values.ndim == 3:
        return values
    raise RuntimeError(f"prediction array rank {values.ndim} shape {values.shape}")


def store_adjacency(cache: Path, roads: dict[str, Any]) -> None:
    adjacency = roads.get("_adjacency")
    if adjacency is None:
        return
    path = cache / "adjacency.npy"
    temporary = path.with_name(f".adjacency.{Path(cache).stat().st_ino}.tmp.npy")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(adjacency))
    temporary.replace(path)
    roads.pop("_adjacency", None)


def archive_sha(path: Path) -> str:
    return file_sha256(path)
