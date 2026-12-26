"""Build only the direct H1 labels and row indices, from immutable published windows."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import socket
import time

import numpy as np

import data_root as dr
import experiment_archive as ar
from experiment_archive import read, require, sha
from MSTT.data import base_h1 as h1
from MSTT.reconstruction.data import inspect_package
from MSTT.reconstruction.preprocessing import digest, zscore
from MSTT.reconstruction.protocol import check_fields, immutable


def file_info(base, path):
    return dict(path=str(path.relative_to(base)), bytes=path.stat().st_size, sha256=sha(path))


def write_npz(base, name, arrays):
    path = ar.safe(base, name)
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    body = stream.getvalue()
    if path.exists() and path.read_bytes() != body:
        path.rename(path.with_name(path.name + f".invalid-{time.time_ns()}"))
    if not path.exists():
        ar.atomic(path, body)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays) and all(np.array_equal(saved[k], v) for k, v in arrays.items()), path)
    return file_info(base, path)


def package(dataset_id):
    _, freq, key = dataset_id.split("_", 2)
    source = dr.xuancheng26_training_3s_root()
    config = dr.code_root()/"dataset/xuancheng26/model_prep/configs"/f"variable_{key}.json"
    spec = read(config)
    case = dict(dataset_id=dataset_id, frequency=freq, observation_key=key, train_sampling_seed=42,
                model_seed=42, schedule_seed=42, validation_sampling_seeds=h1.SEEDS, test_sampling_seeds=h1.SEEDS)
    info, scaler, window = inspect_package(case)
    require(info["days"] == h1.DAYS and info["windows"] == 277 and info["history"] == 12, dataset_id)
    directory = source/"datasets"/dataset_id
    dataset = read(directory/"dataset_manifest.json")
    check_fields(dataset, next(d for d in spec["datasets"] if d["dataset_id"] == dataset_id), dataset_id)
    check_fields(dataset, {k: v for k, v in spec.items() if k != "datasets"}, dataset_id)
    check_fields(dataset, dict(fit_sampling_seed=42, sampling_seeds=h1.SEEDS), dataset_id)
    schedule = read(directory/"penetration_schedule.json")
    seconds = dataset["segment_seconds"]
    segments = [(date, i, start, start+seconds) for date in schedule["dates"]
                for i, start in enumerate(range(0, 86400, seconds))]
    require([(v["date"], v["segment_index"], v["start_s"], v["end_s"]) for v in schedule["segments"]] == segments
            and all(dataset["p_min"] <= v["p"] <= dataset["p_max"] for v in schedule["segments"]), dataset_id)
    check_fields(read(source/"shared/physical_definition.json"), dict(physical_definition_version=info["version"]), dataset_id)
    check_fields(read(dr.sequence_targets_dir()/"sequence_manifest.json"),
                 dict(complete=True, steps_per_day=288, num_nodes=1406, channels=info["outputs"]), dataset_id)
    paths = [source/"shared"/f for f in ("node_mapping.csv", "split_manifest.json", "target_normalization.json",
                                         "physical_definition.json", "sequence_targets_12step/sequence_manifest.json")]
    paths += [directory/f for f in ("dataset_manifest.json", "penetration_schedule.json", "all_sp_c_ready.json",
                                    "all_sp_c_normalization.json", "shared/state_normalization.json",
                                    "shared/state_window_manifest.json", "shared/validation_summary.json")]
    paths += [source/"graph"/f for f in ("r_graph.npz", "r_nodes.csv")]
    metadata = {str(p.relative_to(source)): sha(p) for p in paths}
    labels = {s: digest(np.concatenate([h1.axes(s, d, info["calendar"])["day_type"] for d in days]))
              for s, days in h1.DAYS.items()}
    info.pop("files")
    info.update(h1.MODE, observation_key=key, frequency=freq, segment_seconds=seconds, sampling_seeds=h1.SEEDS,
                schedule_seed=42, fit_sampling_seed=42, metadata=metadata, scaler_sha=scaler, config_sha=sha(config),
                day_type_sha256=labels, source_target_mode="last-observed-step", bin_seconds=300)
    return info, dr.sampling_root_from_window(window)


def targets(base, info):
    result = {}
    for split, days in h1.DAYS.items():
        for date in days:
            path = dr.sequence_targets_dir()/split/f"{date}.npz"
            with np.load(path, allow_pickle=False) as z:
                full = z["full_raw"]
                require(str(z["date"]) == date and str(z["split"]) == split
                        and int(z["day_index"]) == info["calendar"][date]["dow"]
                        and z["edge_ids"].tolist() == info["edges"] and z["channels"].tolist() == info["outputs"]
                        and np.array_equal(z["time_bin"], np.arange(288))
                        and np.array_equal(z["start_time"], np.arange(288)*300)
                        and full.shape == (288, 1406, 4) and full.dtype == np.float32
                        and np.isfinite(full).all() and full.min() >= 0, path)
            idx = h1.axes(split, date, info["calendar"])
            raw = full[idx["target_slot"], None]
            y = zscore(raw, info, "target")
            file = write_npz(base, f"shared/{split}/{date}.npz", dict(
                date=date, split=split, target_slot=idx["target_slot"], y=y, y_raw=raw))
            result[date] = dict(file=file, source=file_info(dr.xuancheng26_training_3s_root(), path),
                                y=digest(y), y_raw=digest(raw), count=len(raw))
    return result


def check_arrays(files, info, date, split, labels):
    with np.load(files["source"]) as obs, np.load(files["reference"]) as ref, np.load(files["daily"]) as daily:
        start = np.arange(277)
        for z in (obs, ref):
            require(np.array_equal(z["window_start_slot"], start) and np.array_equal(z["target_slot"], start+11)
                    and np.array_equal(z["day_index"], np.full(277, info["calendar"][date]["dow"])), (date, split))
        x, raw, y, target = obs["x"], obs["x_raw"], ref["y"], ref["y_raw"]
        require(x.shape == raw.shape == (277, 12, 1406, 6) and y.shape == target.shape == (277, 1, 1406, 4)
                and all(a.dtype == np.float32 and np.isfinite(a).all() for a in (x, raw, y, target))
                and obs["channels"].tolist() == info["inputs"] and raw.min() >= 0
                and np.array_equal(ref["x_raw"], raw[..., :4]) and np.array_equal(ref["x"], x[..., :4])
                and np.array_equal(obs["y_raw"], target) and np.array_equal(obs["y"], y), files["source"])
        require(np.all(raw[..., 4][raw[..., 5] == 0] == 0) and np.array_equal(raw[1:, :-1], raw[:-1, 1:]),
                files["source"])
        for channel, name in enumerate(info["inputs"][4:], 4):
            values = daily[name]
            require(np.array_equal(raw[:, -1, :, channel], values[11:])
                    and np.array_equal(raw[0, :, :, channel], values[:12]), files["daily"])
        x_gap = 0.
        for lo in range(0, 277, 32):
            x_gap = max(x_gap, float(np.max(np.abs(x[lo:lo+32] - zscore(raw[lo:lo+32], info)))))
        y_gap = float(np.max(np.abs(y - zscore(target, info, "target"))))
        label_gap = float(np.max(np.abs(target[1:] - labels["y_raw"])))
        require(x_gap == y_gap == label_gap == 0 and np.array_equal(y[1:], labels["y"]), (files, x_gap, y_gap, label_gap))
    return dict(x_normalization_max=x_gap, y_normalization_max=y_gap, label_max=label_gap)


def one_day(base, info, sampling, key):
    seed, split, date = key
    source = dr.xuancheng26_training_3s_root()
    dataset_id, obs = info["dataset_id"], info["observation_key"]
    folder = dr.sampling_window_root(sampling, seed)/obs/split/date
    files = dict(source=folder/"all_sp_c.npz", reference=folder/"all.npz", identity=folder/"day_identity.json",
                 vehicle=dr.sampled_vehicle_root(sampling, seed)/obs/f"{date}.csv",
                 daily=dr.traffic_observation_feature_path(source, dataset_id, seed, obs, date))
    sources = {k: file_info(source, path) for k, path in files.items()}
    expected = dict(dataset_id=dataset_id, sampling_seed=seed, observation_key=obs, date=date,
                    node_order_sha256=info["node_sha"], vehicle_list_sha256=sources["vehicle"]["sha256"])
    check_fields(read(files["identity"]), dict(**expected, split=split, schedule_sha256=info["schedule_sha"],
                 physical_definition_version=info["version"], definition_sha256=info["definition_sha"],
                 scaler_sha256=info["scaler_sha"]), folder)
    with np.load(files["source"]) as z:
        fields = dict(**expected, scaler_sha256=info["extra_sha"], definition_version=info["feature_version"],
                      daily_feature_sha256=sources["daily"]["sha256"], source_all_sha256=sources["reference"]["sha256"])
        check_fields({k: z[k].item() for k in fields}, fields, folder)
    name = f"{dataset_id}/seed_{seed}/{split}/{date}"
    receipt = ar.safe(base, name+".json")
    axes = h1.axes(split, date, info["calendar"])
    labels = info["targets"][date]
    binding = dict(**sources, seed=seed, split=split, date=date, targets=labels["file"]["sha256"],
                   metadata=ar.identifier(info["metadata"]), calendar=info["calendar_sha"])
    if receipt.exists():
        saved = read(receipt)
        check_fields(saved, binding, receipt)
        index = ar.safe(base, saved["index"]["path"])
        if index.is_file() and sha(index) == saved["index"]["sha256"]:
            h1.read_day(base, info, saved)
            return saved
    with np.load(h1.checked_path(base, labels["file"])) as target:
        errors = check_arrays(files, info, date, split, target)
    slots = axes["target_slot"]
    bounds = int(np.count_nonzero((slots >= 288) | (slots < 12) | (axes["history_end_slot"]+1 != slots)))
    duplicate = len(slots)-len(np.unique(slots))
    missing = len(set(range(12, 288))-set(slots))
    require(bounds == duplicate == missing == 0, name)
    fields = dict(dataset_id=dataset_id, date=date, split=split, sampling_seed=seed, source=sources["source"]["path"],
                  source_sha256=sources["source"]["sha256"], labels_sha256=binding["targets"])
    index = write_npz(base, name+".npz", dict(**axes, **fields))
    row = dict(**binding, **errors, index=index, count=len(slots), duplicate=duplicate, missing=missing,
               invalid=bounds, first=int(slots.min()), last=int(slots.max()), delta=np.unique(
                   slots-axes["history_end_slot"]).tolist())
    h1.read_day(base, info, row)
    immutable(receipt, row)
    return row


def prepare(plan, progress):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "data preparation must be CPU only")
    base = h1.root(plan["version"])
    require(base.is_relative_to(ar.cpu_root()), base)
    workers = min(8, max(1, len(os.sched_getaffinity(0))//4))
    print(f"CPU preparation host={socket.gethostname()} pid={os.getpid()} workers={workers} root={base}", flush=True)
    bindings, common = {}, None
    keys = [(seed, s, d) for seed in h1.SEEDS for s, dates in h1.DAYS.items() for d in dates]
    with ar.locked(base/"prepare.lock"), ThreadPoolExecutor(workers) as pool:
        for dataset_id in h1.DATASETS:
            info, sampling = package(dataset_id)
            if common is None:
                common = (info, targets(base, info))
            check_fields(info, {k: common[0][k] for k in ("edges", "target_sha", "target_scaler", "calendar_sha")}, dataset_id)
            info.update(version_id=plan["version"], code=plan["code"], batch=plan["batch"], targets=common[1])
            rows = []
            for row in pool.map(lambda key: one_day(base, info, sampling, key), keys):
                rows.append(row)
                if len(rows) % 10 == 0 or len(rows) == len(keys):
                    print(dataset_id, len(rows), "days", sum(r["count"] for r in rows), "windows", flush=True)
                    progress(dataset_id, len(rows))
            counts = {str(seed): {s: sum(r["count"] for r in rows if r["split"] == s and r["seed"] == seed)
                                  for s in h1.DAYS} for seed in h1.SEEDS}
            require(all(v == h1.COUNTS for v in counts.values()), counts)
            path = base/dataset_id/"ready.json"
            immutable(path, dict(**info, status="ready", rows=rows, by_seed=counts, sample_counts=counts["42"]))
            binding = dict(version=plan["version"], dataset_id=dataset_id, manifest=file_info(base, path))
            h1.manifest(binding)
            bindings[dataset_id] = binding
    return bindings
