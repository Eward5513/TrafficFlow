"""Pair every archive against a common dated window index and accumulate additive moments."""
from collections import defaultdict
from contextlib import contextmanager
from io import BytesIO

import numpy as np

from MSTT.class_time_data import INPUT_REL, require

from .common import MAIN, LOSS, SEEDS, SPLITS, STATES, check, package_key, read, roles, rows
from .prepare import PERIODS, open_data

SUMS = ("absolute_error_sum", "squared_error_sum", "signed_error_sum", "target_abs_sum", "count")
METRICS = ("mae", "rmse", "signed_bias", "wape")


def moments(pred, truth):
    check(pred.shape == truth.shape, f"prediction {pred.shape} != paired target {truth.shape}")
    delta = pred.astype(float) - truth
    check(np.isfinite(delta).all(), "nonfinite paired record")
    return np.stack([abs(delta), delta**2, delta, abs(truth), np.ones_like(delta)], -1)


def metrics(sums):
    a, sq, signed, y, n = np.moveaxis(sums, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([a/n, np.sqrt(sq/n), signed/n, np.where(y > 0, 100*a/y, np.nan)], -1)


def aggregate(values):
    # [seed, group, channel, statistic]. Missing seed support makes equal-seed estimates NA.
    per_seed = metrics(values)
    pooled = values.sum(0)
    for seed, raw, metric in zip(SEEDS, values, per_seed):
        yield str(seed), raw, metric
    yield "pooled", pooled, metrics(pooled)
    yield "mean", None, per_seed.mean(0)
    yield "std", None, per_seed.std(0, ddof=1)


def numbers(vector):
    return {k: float(v) if np.isfinite(v) else None for k, v in zip(METRICS, vector)}


def output_rows(values, names, references=None):
    refs = {name: {s: m for s, _, m in aggregate(v)} for name, v in (references or {}).items()}
    support = (values[..., 4] > 0).sum(0)
    for seed, raw, metric in aggregate(values):
        for i, label in enumerate(names):
            for j, state in enumerate(STATES):
                row = dict(sampling_seed=seed, group=label, state=state, seeds_supported=int(support[i, j]),
                           **numbers(metric[i, j]))
                if raw is not None:
                    row.update(zip(SUMS, raw[i, j]))
                for ref, stats in refs.items():
                    other = stats[seed][i, j]
                    row.update({ref + "_" + k: v for k, v in numbers(other).items()})
                    row.update({"delta_" + ref + "_" + k: v
                                for k, v in numbers(metric[i, j] - other).items()})
                yield row


@contextmanager
def archive(audit, key, role, split, seed, data, save_validation):
    path = audit.run(key)
    job = audit.sources[key]
    base = path if role == MAIN else path / "by_loss"
    file = base / f"predictions/seed_{seed}/{split}.npz"
    sidecar = file.with_suffix(".identity.json")
    if sidecar.exists():
        identity = read(sidecar)
        for field, value in dict(run_id=job["run_id"], seed=seed, split=split, sample_count=len(data),
                                 checkpoint_role="inflow" if role == MAIN else "by_loss",
                                 checkpoint_sha256=job["checkpoints"][role]).items():
            require(identity[field], value, f"{file} {field}")
        grade = "bound_sidecar"
    else:
        check(not package_key(job) and not job["chunked"], sidecar)
        grade = "legacy_without_sidecar"
    with np.load(file) as src:
        for field in ("day_index", "target_slot", "window_start_slot", "sample_index"):
            expected = np.arange(len(data)) if field == "sample_index" else getattr(data, field)
            check(np.array_equal(src[field].reshape(-1), expected), f"{file} {field}")
        # A seed is bounded by the verified split size. Keep ordinary arrays in
        # RAM, close the ZIP before yielding, and never unlink a mapped view on NFS.
        arrays = {}
        fields = ["pred_raw", "y_raw"]
        if (save_validation or getattr(audit, "d80", False) or getattr(audit, "share96", False)) and (
                "raw_pred_physical" in src.files or job.get("gpu_audit") or not getattr(audit, "dual", False)):
            fields.append("raw_pred_physical")
        for field in fields:
            size = src.zip.getinfo(field + ".npy").file_size
            check(size <= min(256 * 2**20, len(data)*1406*4*8 + 65536), (file, field, size))
            blob = src.zip.read(field + ".npy")
            with BytesIO(blob) as stream:
                arr = np.load(stream, allow_pickle=False)
            check(arr.shape in ((len(data), 1, 1406, 4), (len(data), 1406, 4)), (file, arr.shape))
            if save_validation and field != "y_raw":
                save_validation.mkdir(parents=True, exist_ok=True)
                (save_validation / f"{field}.npy").write_bytes(blob)
            del blob
            arrays[field] = arr.reshape(len(data), 1406, 4)
    try:
        yield arrays, grade
    finally:
        arrays.clear()


def grouped(pred, data, records, thresholds, road_bins, labels):
    result = {}
    count_edges = thresholds["count"]
    hour = np.array([int(r["hour"]) for r in records])
    day = np.array([int(r["day_type"]) for r in records])
    periods = np.array([PERIODS.index(r["period"]) for r in records])
    schedule = np.searchsorted(thresholds["schedule"], [float(r["schedule_p"]) for r in records])
    roads = np.zeros((1406, 4, 5))
    times = np.zeros((len(records), 4, 5))
    observed = np.zeros((1 + len(count_edges), 4, 5))
    target_bins = np.zeros((1 + len(thresholds.get("target", [])), 4, 5))
    classes = {k: np.zeros((len(records), int(ids.max())+1, 4, 5)) for k, ids in labels.items()}
    for start in range(0, len(data), 32):
        sl = slice(start, start+32)
        truth = data.y_raw[sl, 0]
        check(np.array_equal(truth, pred["y_raw"][sl]), f"unpaired y_raw at {start}")
        m = moments(pred["pred_raw"][sl], truth)
        roads += m.sum(0)
        times[sl] = m.sum(1)
        bins = np.searchsorted(count_edges, data.x_raw[sl, -1, :, 5])
        for b in range(len(observed)):
            observed[b] += m[bins == b].sum(0)
        if "target" in thresholds:
            target = np.searchsorted(thresholds["target"], truth[..., 0])
            for b in range(len(target_bins)):
                target_bins[b] += m[target == b].sum(0)
        for k, ids in labels.items():
            for c in range(classes[k].shape[1]):
                classes[k][sl, c] = m[:, ids == c].sum(1)
    result.update(all=roads.sum(0, keepdims=True), road=roads, count=observed)

    def group(name, values, index, size):
        dest = np.zeros((size, *values.shape[1:]))
        np.add.at(dest, index, values)
        result[name] = dest.reshape(-1, 4, 5)

    group("inflow", roads, road_bins, 1+len(thresholds["inflow"]))
    group("schedule", times, schedule, 1+len(thresholds["schedule"]))
    group("hour", times, hour, 24)
    if "target" in thresholds:
        group("slot", times, np.array([int(r["target_slot"]) for r in records]), 288)
        result["target"] = target_bins
    group("day_type", times, day, 2)
    group("period", times, periods, 5)
    for key, values in classes.items():
        result[key + ":class"] = values.sum(0)
        group(key + ":hour_class", values, hour, 24)
        group(key + ":day_class", values, day, 2)
        # q is the target step's official rest/work hour. Export class-major 48*c+q.
        joint = np.zeros((48, *values.shape[1:]))
        np.add.at(joint, day*24 + hour, values)
        result[key + ":joint_class"] = joint.swapaxes(0, 1).reshape(-1, 4, 5)
    return result


def physical_diagnostics(arrays):
    from MSTT.utils.conservation_evaluation import negative_statistics

    stats = {}
    for field, prefix in (("pred_raw", ""), ("raw_pred_physical", "raw_")):
        if field not in arrays:
            continue
        x = arrays[field]
        residual = np.abs(x[..., 3] - x[..., 2] - x[..., 0] + x[..., 1])
        values = negative_statistics(x)
        for channel, metrics_by_channel in values.pop("negative_by_channel").items():
            for metric, value in metrics_by_channel.items():
                values[f"{channel}_negative_{metric}"] = value
        values.update(conservation_mae=float(residual.mean(dtype=float)),
                      conservation_max_abs=float(residual.max()))
        stats.update({prefix+k: v for k, v in values.items()})
    return stats


def score(audit, key, out):
    job = audit.sources[key]
    freq = job["frequency"]
    prep = audit.prep(freq)
    path = audit.run(key)
    package = package_key(job)
    dual = LOSS in roles(job)
    rep = getattr(audit, "dual", False)
    details = read(prep / "data.json")
    thresholds = details["thresholds"]
    index = defaultdict(list)
    for row in rows(prep / "index.csv"):
        index[row["split"], int(row["sampling_seed"])].append(row)
    with np.load(audit.cache / "traffic.npz") as traffic:
        bins = np.searchsorted(thresholds["inflow"], traffic["mean"])
    labels = {}
    for candidate, status in details["packages"].items():
        if package and package != candidate:
            continue
        if status["status"] == "verified_input":
            labels[candidate] = np.load(getattr(audit, "packages", audit.input / INPUT_REL) / candidate / "road_class_ids.npy")
    qc, diagnostics = [], []
    if dual:
        same = read(path / "checkpoint_comparison.json")["same_epoch"]
        if package:
            errors = read(path / "class_time_errors.json")["roles"]
            require(errors[LOSS].get("same_predictions_as"), MAIN if same else None, "prediction reference")
    for split in SPLITS:
        for role in roles(job):
            base = path if role == MAIN else path / "by_loss"
            official = read(base / f"{split}_sampling_metrics.json")
            require(official["sampling_seeds"], list(SEEDS), "metric seeds")
            require(official["std_ddof"], 1, "seed std")
            result = defaultdict(list)
            physical = []
            for pos, seed in enumerate(SEEDS):
                if role == LOSS and same:
                    for name, groups in main.items():
                        result[name].append(groups[pos])
                    if getattr(audit, "d80", False):
                        physical.append(main_physical[pos])
                    grade = "same_predictions_as:" + MAIN
                else:
                    data = open_data(audit, freq, split, seed)
                    gpu = job.get("gpu_audit", job["kind"] == "stage2")
                    keep = out / f"seed_{seed}" if gpu and split == "validation" and role == MAIN else None
                    if rep and (gpu or not getattr(audit, "d80", False)):
                        keep = out / role / split / f"seed_{seed}"
                    with archive(audit, key, role, split, seed, data, keep) as (src, grade):
                        if getattr(audit, "d80", False):
                            physical.append(physical_diagnostics(src))
                        if role == MAIN or job.get("source_id"):
                            groups = grouped(src, data, index[split, seed], thresholds, bins, labels)
                            if rep and "raw_pred_physical" in src:
                                raw = grouped(dict(pred_raw=src["raw_pred_physical"], y_raw=src["y_raw"]),
                                              data, index[split, seed], thresholds, bins, labels)
                                groups.update({"raw_"+name: value for name, value in raw.items()})
                            if package:
                                for record, sums in zip(errors[role][split]["per_seed"][str(seed)], groups[package+":class"]):
                                    check(np.allclose(sums[:, 0], [record["absolute_error_sum"][s] for s in STATES],
                                                      rtol=1e-6), "class absolute sums")
                                    check(np.all(sums[:, 4] == record["count_per_channel"]), "class support")
                            for name, group in groups.items():
                                result[name].append(group)
                        else:
                            total = np.zeros((1, 4, 5))
                            for i in range(0, len(data), 32):
                                sl = slice(i, i+32)
                                check(np.array_equal(src["y_raw"][sl], data.y_raw[sl, 0]), "loss targets")
                                total[0] += moments(src["pred_raw"][sl], src["y_raw"][sl]).sum((0, 1))
                            result["all"].append(total)
                qc.append(dict(split=split, role=role, seed=seed, windows=len(index[split, seed]), evidence=grade))
            if role == MAIN:
                main = result
                main_physical = physical
            if physical:
                require(len(physical), len(SEEDS), "physical coverage")
                fields = sorted(set.intersection(*(set(r) for r in physical)))
                for seed, row in zip(SEEDS, physical):
                    diagnostics.append(dict(role=role, split=split, sampling_seed=str(seed), **row))
                for label in ("mean", "std"):
                    values = {k: [r[k] for r in physical] for k in fields}
                    diagnostics.append(dict(role=role, split=split, sampling_seed=label, **{
                        k: float(np.mean(v) if label == "mean" else np.std(v, ddof=1)) for k, v in values.items()}))
            for label, _, values in aggregate(np.stack(result["all"])):
                if label == "pooled":
                    continue
                saved = official[label] if label in ("mean", "std") else official["per_seed"][label]
                for state, scores in zip(STATES, values[0]):
                    for metric, value in numbers(scores).items():
                        expected = saved[f"{state}_{metric}"]
                        check(value is not None and abs(expected-value) <= 1e-4,
                              (role, split, label, state, metric, expected, value))
            np.savez(out / f"{role}_{split}.npz", **{k: np.stack(v) for k, v in result.items() if len(v) == len(SEEDS)})
    if diagnostics:
        from .common import csv_table
        csv_table(out/"physical_diagnostics.csv", diagnostics)
    return dict(archives=qc)
