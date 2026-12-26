"""Read the released base_h1 view. Only verified partial observations enter the local cache."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import io
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
from experiment_archive import identifier, read, record, require, sha
import task_runtime as rt

MODULE = "staeformer_forecast_h1"
EXPERIMENT = MODULE + "_direct"
MODE = dict(target_mode="next-observed-step", forecast_horizon=1, forecast_sample_protocol="base_h1",
            forecast_input_source="partial_observation", reconstructor_run_id="")
SEEDS = list(dr.SAMPLING_SEEDS)
DAYS = {s: [f"2023_04_{i:02}" for i in days if i != 9] for s, days in
        (("train", range(1, 22)), ("validation", range(22, 26)), ("test", range(26, 31)))}
COUNTS = {s: len(days)*276 for s, days in DAYS.items()}
FREQ = {"30min": 1800, "1h": 3600, "2h": 7200, "day": 86400}
BANDS = ("p5_p15", "p5_p35")
DATASETS = [f"variable_{freq}_{key}" for key in BANDS for freq in FREQ]
PRIMARY = "mean_validation_inflow_mae"
NATIVE = "mean_validation_mae"


def fields(actual, expected, label):
    for key, value in expected.items():
        require(key in actual and actual[key] == value, f"{label} mismatch: {key}")


def pin(path, value):
    if path.exists():
        require(read(path) == value, f"identity changed: {path}")
    else:
        record(path, value)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def base(version):
    return ar.safe(dr.xuancheng26_training_3s_root(), Path("forecast_h1/base_h1")/dr.result_component(version))


def receipt_for(rel):
    root = ar.cpu_root()
    marker = ar.safe(root, ar.REGISTRY/"objects"/identifier(str(rel))/"verified.json")
    return dict(path=str(rel), receipt=str(marker.relative_to(root)), sha256=sha(marker))


def release(version, dataset):
    """Pin the producer's signed-off data object, independent of TimeE training."""
    _, freq, key = dataset.split("_", 2)
    path = base(version)/dataset/"ready.json"
    info = read(path)
    fields(info, dict(**MODE, status="ready", version_id=version, dataset_id=dataset,
                      frequency=freq, observation_key=key, segment_seconds=FREQ[freq],
                      version=dr.PHYSICAL_DEFINITION_VERSION, schedule_seed=42, fit_sampling_seed=42,
                      sampling_seeds=SEEDS, days=DAYS, sample_counts=COUNTS, history=12,
                      bin_seconds=300, windows=277, source_target_mode="last-observed-step",
                      counts={s: len(d)*277 for s, d in DAYS.items()}, by_seed={str(s): COUNTS for s in SEEDS}), path)
    require(version == "v1_"+info["batch"], path)
    binding = dict(version=version, dataset_id=dataset, manifest=dict(
        path=f"{dataset}/ready.json", bytes=path.stat().st_size, sha256=sha(path)))
    exp = dr.experiment_dir(ar.RESULTS, dataset, info["version"], "MSTT", "all_sp_c", "all", key,
                            "timee_forecast_h1_direct")
    receipt = receipt_for(dr.audit_generation_dir(exp, "base_h1_data", info["batch"], "v1"))
    qc = ar.verify(receipt)
    fields(read(qc/"qc.json"), dict(binding=binding, combinations=145, windows=40020, counts=info["by_seed"],
                                   invalid=0, duplicate=0, missing=0, label_max=0), qc)
    require(read(qc/"manifest.json") == info and read(ar.cpu_root()/receipt["receipt"])["identity"] == binding, qc)
    return info, binding, receipt


def manifest(cfg):
    binding = cfg["forecast_data"]
    item = binding["manifest"]
    path = ar.safe(base(binding["version"]), item["path"])
    require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], path)
    info = read(path)
    fields(info, dict(**MODE, dataset_id=cfg["dataset_id"], observation_key=cfg["observation_key"],
                      version_id=binding["version"], batch=cfg["producer_batch"], status="ready"), path)
    keys = [(seed, split, date) for seed in SEEDS for split, days in DAYS.items() for date in days]
    require([(r["seed"], r["split"], r["date"]) for r in info["rows"]] == keys, path)
    return info


def validate_package(info):
    from MSTT.time_calendar import calendar_sha256, load_calendar
    from reimplementation.common.data.state_windows import (
        ALL_SP_C_CHANNELS, CHANNELS, read_all_sp_c_input_scaler, read_state_target_scaler,
    )
    from .validation import validate_node_order

    root = dr.xuancheng26_training_3s_root()
    ds, key = info["dataset_id"], info["observation_key"]
    package = dr.resolve_xuancheng_dataset(dataset_id=ds)
    require(package["observation_keys"] == (key,) and package["schedule_sha256"] == info["schedule_sha"], ds)
    for rel, checksum in info["metadata"].items():
        require(sha(ar.safe(root, rel)) == checksum, rel)
    fields(read(root/"shared/split_manifest.json"), DAYS, ds)
    fields(read(root/"shared/physical_definition.json"), dict(physical_definition_version=info["version"]), ds)
    require(calendar_sha256() == info["calendar_sha"], "calendar changed")
    calendar = load_calendar()
    dates = sum(DAYS.values(), [])
    require(set(info["targets"]) == set(info["calendar"]) == set(dates), ds)
    for split, days in DAYS.items():
        for date in days:
            day = calendar[date]
            require(day["split"] == split and info["calendar"][date] == dict(
                dow=datetime.strptime(date, "%Y_%m_%d").weekday(), arranged_rest=int(day["arranged_rest"])), date)
    nodes = validate_node_order(r_nodes_path=root/"graph/r_nodes.csv", node_mapping=root/"shared/node_mapping.csv",
                                expected_nodes=1406)
    require(nodes == info["edges"] and len(set(nodes)) == 1406 and all(isinstance(x, str) and x for x in nodes), ds)
    recipe = dr.code_root()/"dataset/xuancheng26/model_prep/configs"/f"variable_{key}.json"
    spec = read(recipe)
    require(sha(recipe) == info["config_sha"], recipe)
    meta = read(package["manifest_path"])
    fields(meta, {k: v for k, v in spec.items() if k != "datasets"}, ds)
    fields(meta, next(v for v in spec["datasets"] if v["dataset_id"] == ds), ds)
    fields(meta, dict(dataset_status="ready", physical_definition_version=info["version"],
                      sampling_seeds=SEEDS, fit_sampling_seed=42, schedule_seed=42), ds)
    schedule = read(package["dataset_root"]/"penetration_schedule.json")
    width = info["segment_seconds"]
    fields(schedule, dict(dates=dates, schedule_sha256=info["schedule_sha"], dataset_id=ds, observation_key=key,
                          segment_seconds=width, schedule_seed=42), ds)
    require([(v["date"], v["segment_index"], v["start_s"], v["end_s"]) for v in schedule["segments"]] ==
            [(d, i, s, s+width) for d in dates for i, s in enumerate(range(0, 86400, width))]
            and all(meta["p_min"] <= v["p"] <= meta["p_max"] for v in schedule["segments"]), ds)
    target = read(root/"shared/target_normalization.json")
    fields(target, dict(training_days=DAYS["train"], fit_split="train", channels=list(CHANNELS)), ds)
    for seed in SEEDS:
        window = dr.sampling_window_root(package["sampling_root"], seed)
        for name, checksum in (("node_mapping", info["node_sha"]), ("state_normalization", info["normalization_sha"]),
                               ("split_manifest", info["metadata"]["shared/split_manifest.json"])):
            file = window/(name+(".csv" if name == "node_mapping" else ".json"))
            require(sha(file) == checksum, file)
        fields(read(window/"state_normalization.json"), dict(dataset_id=ds, fit_sampling_seed=42,
               training_days=DAYS["train"], target=target["target"], target_source_sha256=info["target_sha"]), ds)
        require(np.array_equal(read_all_sp_c_input_scaler(window, key), info["input_scaler"])
                and np.array_equal(read_state_target_scaler(window, "all"), info["target_scaler"]), window)
    fields(info, dict(inputs=list(ALL_SP_C_CHANNELS), outputs=list(CHANNELS)), ds)


def checked(root, item, expected):
    path = ar.safe(root, item["path"])
    require(path == expected and path.stat().st_size == item["bytes"], path)
    body = path.read_bytes()
    require(hashlib.sha256(body).hexdigest() == item["sha256"], path)
    return io.BytesIO(body)


def axes(info, split, date):
    rows = np.arange(276)
    day = info["calendar"][date]
    return dict(input_row=rows, window_start_slot=rows, history_end_slot=rows+11, target_slot=rows+12,
                forecast_target_slot=rows+12, sample_index=DAYS[split].index(date)*276+rows,
                day_index=np.full_like(rows, day["dow"]), day_type=np.full_like(rows, day["arranged_rest"]))


def scalars(z, expected, label):
    fields({k: z[k].item() for k in expected}, expected, label)


def read_day(info, row):
    """The only target reader for fitting, evaluation and audit. No shift of published y."""
    root = base(info["version_id"])
    ds, date, split, seed = info["dataset_id"], row["date"], row["split"], row["seed"]
    labels = info["targets"][date]
    fields(row, dict(count=276, first=12, last=287, delta=[1], missing=0, invalid=0, duplicate=0,
                     calendar=info["calendar_sha"], targets=labels["file"]["sha256"],
                     metadata=identifier(info["metadata"])), (seed, date))
    path = root/ds/f"seed_{seed}"/split/f"{date}.npz"
    with np.load(checked(root, row["index"], path), allow_pickle=False) as index:
        scalars(index, dict(dataset_id=ds, date=date, split=split, sampling_seed=seed,
                            source=row["source"]["path"], source_sha256=row["source"]["sha256"],
                            labels_sha256=labels["file"]["sha256"]), path)
        data = {}
        for k, expected in axes(info, split, date).items():
            data[k] = index[k]
            require(data[k].dtype.kind in "iu" and np.array_equal(data[k], expected), (path, k))
    path = root/"shared"/split/f"{date}.npz"
    with np.load(checked(root, labels["file"], path), allow_pickle=False) as z:
        scalars(z, dict(date=date, split=split), path)
        require(np.array_equal(z["target_slot"], data["target_slot"]), path)
        for k in ("y", "y_raw"):
            a = z[k]
            require(a.dtype == np.float32 and a.shape == (276, 1, 1406, 4)
                    and np.isfinite(a).all() and digest(a) == labels[k], (path, k))
            data[k] = a
    mean, std = np.asarray(info["target_scaler"], dtype=np.float32)
    require(np.array_equal((data["y_raw"]-mean)/std, data["y"]), path)
    data["date"] = np.full(276, date)
    return data


def cache_path(cfg, row):
    return rt.task_cache_dir(cfg["run_id"])/("partial_"+row["source"]["sha256"]+".npz")


def verify_day(cfg, info, row):
    from reimplementation.common.utils.atomic_io import atomic_write_npz

    root = dr.xuancheng26_training_3s_root()
    ds, key = info["dataset_id"], info["observation_key"]
    date, split, seed = row["date"], row["split"], row["seed"]
    day = read_day(info, row)
    sampling = Path(cfg["sampling_root"])
    folder = dr.sampling_window_root(sampling, seed)/key/split/date
    labels = info["targets"][date]
    sequence = dr.sequence_targets_dir()/split/f"{date}.npz"
    with np.load(checked(root, labels["source"], sequence), allow_pickle=False) as z:
        scalars(z, dict(date=date, split=split, day_index=int(day["day_index"][0])), sequence)
        full = z["full_raw"]
        require(z["edge_ids"].tolist() == info["edges"] and z["channels"].tolist() == info["outputs"]
                and full.shape == (288, 1406, 4) and np.array_equal(z["time_bin"], np.arange(288))
                and np.array_equal(z["start_time"], np.arange(288)*300)
                and np.array_equal(full[12:], day["y_raw"][:, 0]), sequence)
    identity = folder/"day_identity.json"
    vehicle = dr.sampled_vehicle_root(sampling, seed)/key/f"{date}.csv"
    daily = dr.traffic_observation_feature_path(root, ds, seed, key, date)
    for kind, path in (("identity", identity), ("vehicle", vehicle), ("daily", daily)):
        checked(root, row[kind], path)
    common = dict(dataset_id=ds, sampling_seed=seed, observation_key=key, date=date,
                  node_order_sha256=info["node_sha"], vehicle_list_sha256=row["vehicle"]["sha256"])
    fields(read(identity), dict(**common, split=split, schedule_sha256=info["schedule_sha"],
           physical_definition_version=info["version"], definition_sha256=info["definition_sha"],
           scaler_sha256=info["scaler_sha"]), folder)
    source = checked(root, row["source"], folder/"all_sp_c.npz")
    reference = checked(root, row["reference"], folder/"all.npz")
    with np.load(source, allow_pickle=False) as obs, np.load(reference, allow_pickle=False) as ref:
        scalars(obs, dict(**common, scaler_sha256=info["extra_sha"], definition_version=info["feature_version"],
                daily_feature_sha256=row["daily"]["sha256"], source_all_sha256=row["reference"]["sha256"]), folder)
        for z in (obs, ref):
            require(np.array_equal(z["window_start_slot"], np.arange(277))
                    and np.array_equal(z["target_slot"], np.arange(277)+11)
                    and np.array_equal(z["day_index"], np.full(277, day["day_index"][0])), folder)
        x, raw = obs["x"], obs["x_raw"]
        require(x.shape == raw.shape == (277, 12, 1406, 6) and x.dtype == raw.dtype == np.float32
                and obs["channels"].tolist() == info["inputs"] and np.isfinite(x).all()
                and np.array_equal(ref["y_raw"][1:], day["y_raw"]) and np.array_equal(ref["y"][1:], day["y"])
                and np.array_equal(raw[1:, :-1], raw[:-1, 1:]) and np.array_equal(x[1:, :-1], x[:-1, 1:]), folder)
    mean, std = np.asarray(info["input_scaler"], dtype=np.float32)
    for i in range(0, 277, 32):
        require(np.array_equal((raw[i:i+32]-mean)/std, x[i:i+32]), (folder, i))
    # Cache a compact lossless view of the verified input rows, never a second label set.
    # The first 12 slots and the remaining last slots recover the original overlapping windows.
    rows = day["input_row"]
    compact = {k: np.concatenate((a[rows[0]], a[rows[1:], -1])) for k, a in (("x", x), ("x_raw", raw))}
    boundary = {0, 275}
    for interval in (12, info["segment_seconds"]//300):
        for t in range(interval, 288, interval):
            boundary.update(i for i in (t-12, t-11, t-1) if 0 <= i <= 275)
    for k, a in (("x", x), ("x_raw", raw)):
        require(np.array_equal(compact[k][rows[:, None]+np.arange(12)], a[:276]), (folder, k))
    result = dict(date=date, split=split, seed=seed, count=276, source_sha256=row["source"]["sha256"],
                  index_sha256=row["index"]["sha256"], labels_sha256=row["targets"], starts=sorted(boundary),
                  x_sha256=digest(x[:276]), raw_sha256=digest(raw[:276]), max_label_gap=0, max_zscore_gap=0)
    if seed == 42 or split != "train":
        atomic_write_npz(cache_path(cfg, row), **compact)
        result["cache_sha256"] = sha(cache_path(cfg, row))
    return result


def preflight(cfg, run):
    info = manifest(cfg)
    validate_package(info)
    pin(run/"source_manifest.json", info)
    cache = rt.task_cache_dir(cfg["run_id"])
    def one(row):
        token = identifier([cfg["forecast_data"], row])
        path = cache/(token+".json")
        if path.is_file():
            entry = read(path)
            if "cache_sha256" not in entry or (cache_path(cfg, row).is_file()
                    and sha(cache_path(cfg, row)) == entry["cache_sha256"]):
                return entry
        entry = verify_day(cfg, info, row)
        record(path, entry)
        return entry

    checks = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, entry in enumerate(pool.map(one, info["rows"]), 1):
            checks.append(entry)
            print(cfg["dataset_id"], "verified", i, entry["seed"], entry["date"], flush=True)
    require(len(checks) == 145 and sum(r["count"] for r in checks) == 40020, "incomplete data check")
    for date in sum(DAYS.values(), []):
        require(len({e["x_sha256"] for e in checks if e["date"] == date}) == 5, date)
    pin(run/"preflight.json", dict(config=identifier(cfg), days=checks, counts=info["by_seed"],
                                   missing=0, duplicate=0, invalid=0, status="passed"))


class PublishedH1:
    """A seed-specific split. The common sampling iterator always reopens this class."""
    def __init__(self, cfg, info, qc, split, window):
        import torch

        self.cfg, self.info, self.qc = cfg, info, qc
        self.data_root, self.split = Path(window), split
        self.seed = int(window.parents[1].name.removeprefix("seed_"))
        require(window == dr.sampling_window_root(cfg["sampling_root"], self.seed), window)
        self.rows = [r for r in info["rows"] if r["split"] == split and r["seed"] == self.seed]
        require([r["date"] for r in self.rows] == DAYS[split], window)
        pieces, self.partial = [], []
        checks = {(r["seed"], r["date"]): r for r in qc["days"]}
        for row in self.rows:
            day = read_day(info, row)
            entry = checks[self.seed, row["date"]]
            path = cache_path(cfg, row)
            require(sha(path) == entry["cache_sha256"] and entry["source_sha256"] == row["source"]["sha256"], path)
            with np.load(path, allow_pickle=False) as z:
                x, raw = z["x"], z["x_raw"]
            require(x.shape == raw.shape == (287, 1406, 6), path)
            self.partial.append((torch.from_numpy(x), torch.from_numpy(raw)))
            pieces.append(day)
        for key in pieces[0]:
            setattr(self, key, np.concatenate([p[key] for p in pieces]))
        require(np.array_equal(self.sample_index, np.arange(COUNTS[split]))
                and digest(self.day_type) == info["day_type_sha256"][split], window)

    def reopen(self, window):
        return PublishedH1(self.cfg, self.info, self.qc, self.split, window)

    def __len__(self):
        return len(self.sample_index)

    def __getitem__(self, i):
        import torch

        d, s = divmod(i, 276)
        row = int(self.input_row[i])
        require(row == s and self.date[i] == self.rows[d]["date"], i)
        x = self.partial[d][0][row:row+12]
        result = {k: torch.as_tensor(getattr(self, k)[i]) for k in
                  ("sample_index", "day_index", "window_start_slot", "history_end_slot", "target_slot", "y", "y_raw")}
        return dict(x=x, **result)
