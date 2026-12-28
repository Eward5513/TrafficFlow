"""Read a published direct H1 view. Source windows retain their reconstruction axes."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import struct
import zipfile

import numpy as np
import torch

import data_root as dr
from experiment_archive import identifier, read, require, safe, sha
from MSTT.data.forecast import (
    BASE_PER_DAY, BASE_PROTOCOL, HISTORY, NextStepForecastDataset, PARTIAL_SOURCE, expected_count, keep_mask,
)
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields
from MSTT.time_calendar import attach, calendar_sha256, digest_of_labels, load_calendar

EXPERIMENT = "timee_forecast_h1_direct"
EXPERIMENTS = dict(T=EXPERIMENT, H="timee_forecast_h1_high703", L="timee_forecast_h1_low703")
MODE = dict(target_mode="next-observed-step", forecast_horizon=1, forecast_sample_protocol=BASE_PROTOCOL,
            forecast_input_source=PARTIAL_SOURCE, reconstructor_run_id="")
FREQUENCIES = ("30min", "1h", "2h", "day")
KEYS = ("p5_p15", "p5_p35")
DAYS = {s: [f"2023_04_{i:02}" for i in days if i != 9] for s, days in
        (("train", range(1, 22)), ("validation", range(22, 26)), ("test", range(26, 31)))}
COUNTS = {s: expected_count(s, BASE_PROTOCOL) for s in DAYS}
SEEDS = list(dr.SAMPLING_SEEDS)
DATASETS = [f"variable_{freq}_{key}" for key in KEYS for freq in FREQUENCIES]


def root(version):
    return safe(dr.xuancheng26_training_3s_root(), Path("forecast_h1")/BASE_PROTOCOL/dr.result_component(version))


def axes(split, date, calendar):
    start = np.arange(277, dtype=np.int64)
    rows = np.flatnonzero(keep_mask(start, BASE_PROTOCOL))
    begin = DAYS[split].index(date) * BASE_PER_DAY
    day = calendar[date]
    require(day["dow"] == datetime.strptime(date, "%Y_%m_%d").weekday(), date)
    return dict(input_row=rows, window_start_slot=start[rows], history_end_slot=rows+HISTORY-1,
                target_slot=rows+HISTORY, forecast_target_slot=rows+HISTORY,
                sample_index=begin+rows, day_index=np.full_like(rows, day["dow"]),
                day_type=np.full_like(rows, day["arranged_rest"]))


def checked_path(base, item):
    path = safe(base, item["path"])
    require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], path)
    return path


def read_day(base, info, row):
    split, date = row["split"], row["date"]
    labels = info["targets"][date]
    with np.load(checked_path(base, row["index"]), allow_pickle=False) as index:
        expected = axes(split, date, info["calendar"])
        fields = dict(dataset_id=info["dataset_id"], date=date, split=split, sampling_seed=row["seed"],
                      source=row["source"]["path"], source_sha256=row["source"]["sha256"],
                      labels_sha256=labels["file"]["sha256"])
        check_fields({k: index[k].item() for k in fields}, fields, date)
        data = {k: index[k] for k in expected}
        require(all(np.array_equal(data[k], v) for k, v in expected.items()), row["index"])
    with np.load(checked_path(base, labels["file"]), allow_pickle=False) as target:
        require(str(target["date"]) == date and str(target["split"]) == split
                and np.array_equal(target["target_slot"], data["target_slot"]), date)
        for key in ("y_raw", "y"):
            array = target[key]
            require(array.shape == (BASE_PER_DAY, 1, 1406, 4) and array.dtype == np.float32
                    and digest(array) == labels[key], (date, key))
            data[key] = array
    return data


def manifest(binding):
    base = root(binding["version"])
    path = checked_path(base, binding["manifest"])
    info = read(path)
    check_fields(info, dict(**MODE, version_id=binding["version"], dataset_id=binding["dataset_id"],
                            days=DAYS, sample_counts=COUNTS, calendar_sha=calendar_sha256(),
                            version=dr.PHYSICAL_DEFINITION_VERSION, status="ready"), path)
    actual = [(r["seed"], r["split"], r["date"]) for r in info["rows"]]
    require(actual == [(seed, s, day) for seed in SEEDS for s, dates in DAYS.items() for day in dates], path)
    return info


def supervision(role, edges, classes, table_sha):
    """Keep the training role separate from the shared, published data binding."""
    from MSTT.data.road_flow_classes import DEFINITION

    classes = np.asarray(classes, dtype="<i2")
    require(len(set(edges)) == 1406 and classes.shape == (1406,)
            and np.bincount(classes).tolist() == [421, 282, 281, 422], "road axis")
    mask = {"H": classes >= 2, "L": classes < 2, "T": np.ones(1406, bool)}[role]
    return dict(role=role, definition=DEFINITION, table_sha256=table_sha,
                edge_ids_sha256=identifier(edges), class_sha256=digest(classes),
                mask_sha256=digest(mask), indices=np.flatnonzero(mask).tolist())


def supervised_roads(cfg):
    tag = cfg.get("forecast_supervision")
    return len(tag["indices"]) if tag else cfg["num_nodes"]


def paired(cfg):
    return "four" in cfg.get("forecast_data", {})


def sample_counts(cfg):
    if paired(cfg):
        from .four_h1 import COUNTS as paired_counts
        return paired_counts
    return COUNTS


def parameter_count(cfg):
    # All2All drops the 2 -> 32 -> 32 gate, including both biases.
    return 699464 - (3*32 + 33*32) if paired(cfg) else 699464


def completion_metadata(cfg):
    """Override the common metadata writer's current-step default, also on finish-only recovery."""
    info = manifest(cfg["forecast_data"])
    mode = {k: cfg[k] for k in MODE} if paired(cfg) else MODE
    return dict(**mode, forecast_data=cfg["forecast_data"], source_sample_counts=info["counts"],
                data_file_sha256=identifier(cfg["forecast_data"]), state_normalization_sha256=info["normalization_sha"],
                split_manifest_sha256=info["metadata"]["shared/split_manifest.json"],
                **{k: cfg[k] for k in ("dataset_id", "experiment_id", "model_seed", "train_sampling_seed",
                                       "forecast_supervision", "physical_definition_version")})


def bind(run):
    cfg = run.config
    if paired(cfg):
        from .four_h1 import bind as bind_four
        return bind_four(run)
    binding = cfg["forecast_data"]
    tag = cfg.get("forecast_supervision")
    role = tag["role"] if tag else "T"
    check_fields(cfg, dict(**MODE, experiment_id=EXPERIMENTS[role], dataset_id=binding["dataset_id"],
                           observation_keys=[run.rate], observation_mode="full", chunked_eval=True,
                           conservation_mode="projected", projection_supervision="all",
                           train_sampling_seed=42, model_seed=42, evaluation_sampling_seeds=SEEDS,
                           time_layout="tod_jointhour", window_storage="mapped",
                           input_normalization_mode="zscore"), "TimeE forecast")
    require(run.task.name == "AllSpC2All" and run.rate in KEYS and "reconstruction" not in cfg, run.task)
    info = manifest(binding)
    require(info["dataset_id"] == f"variable_{info['frequency']}_{run.rate}", binding)
    if tag:
        from MSTT.data.road_flow_classes import default_class_path, load_road_classes

        table = load_road_classes(default_class_path(), expected_sha256=tag["table_sha256"])
        require(table["road_ids"] == info["edges"]
                and tag == supervision(role, info["edges"], table["road_class_id"], table["sha256"]),
                "H1 training mask changed")
    check_fields(info, dict(days=run.package["days"], counts=run.package["sample_counts"],
                            normalization_sha=run.package["state_normalization_sha256"],
                            graph_sha=run.graph_info["graph_sha256"], edges=run.graph_info["node_ids"],
                            schedule_sha=cfg["schedule_sha256"], observation_key=run.rate), "source view")
    for rel, checksum in info["metadata"].items():
        require(sha(dr.xuancheng26_training_3s_root()/rel) == checksum, rel)
    run.forecast_info = info
    cfg.update(calendar_sha256=info["calendar_sha"], day_type_sha256=info["day_type_sha256"],
               forecast_sample_counts=info["sample_counts"])
    run.package["source_sample_counts"] = run.package["sample_counts"]
    run.package["sample_counts"] = info["sample_counts"]


def check_checkpoint(payload, config):
    if "forecast_data" not in config:
        return
    fields = ("forecast_data", "forecast_sample_counts", "dataset_id", "run_id", "result_rel",
              "experiment_id", "model_seed", "train_sampling_seed", "evaluation_sampling_seeds",
              "calendar_sha256", "day_type_sha256", "observation_keys", "batch_id",
              "schedule_sha256", "normalization_sha256", "forecast_code", *MODE)
    require(config.get("forecast_supervision") == payload["config"].get("forecast_supervision"),
            "H1 checkpoint supervision mismatch")
    check_fields(payload["config"], {k: config[k] for k in fields}, "forecast checkpoint")
    rate, = config["observation_keys"]
    role = config.get("forecast_supervision", {}).get("role", "T")
    task = "AllSpC2All"
    if paired(config):
        from .four_h1 import TASK, check_config
        check_config(payload["config"])
        task = TASK
    else:
        require(rate in KEYS and config["dataset_id"].endswith("_"+rate)
                and config["experiment_id"] == EXPERIMENTS[role], "H1 checkpoint role")
    check_fields(payload, dict(data_file_sha256=identifier(config["forecast_data"]), task=task,
                               model_parameter_count=parameter_count(config), penetration_rate=rate,
                               normalization_sha256=config["normalization_sha256"]), "forecast identity")


def _mapped_input(path, key):
    """NumPy writes uncompressed ZIP members with a variable local header (including ZIP64)."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        member = archive.getinfo(key+".npy")
        require(member.compress_type == zipfile.ZIP_STORED, path)
        stream.seek(member.header_offset + 26)
        name, extra = struct.unpack("<HH", stream.read(4))
        start = stream.tell() + name + extra
        stream.seek(start)
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1, 0), path)
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
        offset = stream.tell()
        require(not fortran and shape == (277, HISTORY, 1406, 6) and dtype == np.float32
                and offset + np.prod(shape)*4 == start + member.file_size, (path, key, shape))
    return np.memmap(path, mode="r", shape=shape, offset=offset, dtype=dtype)


class _Days:
    """Integer sample lookup for the loader and split-wide slices for monitoring."""
    def __init__(self, parts):
        self.parts = parts
        self.per_day = len(parts[0])
        self.shape = (len(parts)*self.per_day, *parts[0].shape[1:])

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            day, local = divmod(int(index), self.per_day)
            return self.parts[day][local]
        first, *rest = index if isinstance(index, tuple) else (index,)
        return np.concatenate([a[(slice(None), *rest)] for a in self.parts])[first]


class PublishedH1(NextStepForecastDataset):
    """Bounded read-only day maps, reopened once per evaluation seed in each split."""
    def __init__(self, window, split, info):
        self.data_root, self.split, self.info = Path(window), split, info
        self.dataset_id, self.rate = info["dataset_id"], info["observation_key"]
        self.input_type, self.target_type, self.n_his = "all_sp_c", "all", HISTORY
        self.protocol, self.source = BASE_PROTOCOL, PARTIAL_SOURCE
        base = root(info["version_id"])
        seed_name = self.data_root.parents[1].name
        self.seed = int(seed_name.removeprefix("seed_"))
        self._others = {}
        self.spans = []
        pieces = []
        inputs = {"x": [], "x_raw": []}
        for row in info["rows"]:
            if row["seed"] != self.seed or row["split"] != split:
                continue
            date = row["date"]
            data = read_day(base, info, row)
            path = checked_path(dr.xuancheng26_training_3s_root(), row["source"])
            require(path == self.data_root/self.rate/split/date/"all_sp_c.npz", path)
            rows = data["input_row"]
            require(np.array_equal(rows, np.arange(BASE_PER_DAY)), date)
            for key in inputs:
                inputs[key].append(_mapped_input(path, key)[rows[0]:rows[-1]+1])
            data["date"] = np.full(len(rows), date)
            self.spans.append(dict(date=date, start=int(data["sample_index"][0]), count=len(rows),
                                   **{k: data[k] for k in ("day_index", "window_start_slot", "target_slot")}))
            pieces.append(data)
        require([s["date"] for s in self.spans] == DAYS[split], (split, seed_name))
        self.x, self.x_raw = _Days(inputs["x"]), _Days(inputs["x_raw"])
        for key in pieces[0]:
            setattr(self, key, np.concatenate([day[key] for day in pieces]))
        require(len(self) == COUNTS[split] and np.array_equal(self.sample_index, np.arange(len(self)))
                and digest(self.day_type) == info["day_type_sha256"][split], split)

    def reopen(self, data_root):
        path = Path(data_root)
        if path not in self._others:
            require(len(self._others) < len(SEEDS)-1, path)
            self._others[path] = PublishedH1(path, self.split, self.info)
        return self._others[path]


def open_split(window, split, info):
    if "four" in info:
        from .four_h1 import open_split as open_four
        return open_four(window, split, info)
    dataset = attach(PublishedH1(window, split, info), split)
    require(digest_of_labels(dataset) == info["day_type_sha256"][split], split)
    return dataset


def probe_windows(info):
    """Check the loader, including reopening seeds, without constructing or evaluating a model."""
    from MSTT.data.dataset import time_features
    from MSTT.time_calendar import day_type_from_batch

    samples = []
    sampling = dr.resolve_xuancheng_dataset(dataset_id=info["dataset_id"])["sampling_root"]
    calendar = load_calendar()
    interval = info["segment_seconds"] // 300
    for split in DAYS:
        original = open_split(dr.sampling_window_root(sampling, 42), split, info)
        for seed in SEEDS:
            root_path = dr.sampling_window_root(sampling, seed)
            ds = original if seed == 42 else original.reopen(root_path)
            for span in ds.spans:
                date = span["date"]
                rows = {0, 11, BASE_PER_DAY-1}
                for width in (12, interval):
                    for slot in range(width, 288, width):
                        rows.update(r for r in (slot-12, slot-11, slot-1) if 0 <= r < BASE_PER_DAY)
                indices = sorted(rows)
                daily = root_path/ds.rate/split/date
                with np.load(daily/"all_sp_c.npz") as obs, np.load(daily/"all.npz") as truth:
                    x, raw = obs["x"], obs["x_raw"]
                    y, physical = truth["y"], truth["y_raw"]
                joint = []
                for i in indices:
                    j = span["start"]+i
                    item = ds[j]
                    batch = {k: v.unsqueeze(0) for k, v in item.items()}
                    slots, _ = time_features(batch, HISTORY)
                    kind = day_type_from_batch(batch, HISTORY)
                    require(ds.seed == seed and str(ds.date[j]) == date and int(item["sample_index"]) == j
                            and np.array_equal(item["x"].numpy(), x[i])
                            and np.array_equal(item["x_raw"].numpy(), raw[i])
                            and np.array_equal(item["y_raw"].numpy(), physical[i+1])
                            and np.array_equal(item["y"].numpy(), y[i+1])
                            and torch.equal(slots[0], torch.arange(i, i+HISTORY))
                            and torch.all(kind == int(calendar[date]["arranged_rest"])), (split, seed, date, i))
                    joint.append((kind*24 + slots//12)[0].tolist())
                samples.append(dict(seed=seed, split=split, date=date, offset=span["start"],
                                    starts=indices, joint_hour=joint))
        del ds, original
    return samples


def record_initialization(run, model):
    from MSTT.reconstruction.protocol import immutable
    from MSTT.time_tables import shapes

    tables = {k: tuple(v.shape) for k, v in model.embedding.time_tables.named_parameters()}
    require(model.parameter_count() == parameter_count(run.config) and tables == shapes("tod_jointhour"), tables)
    if paired(run.config):
        require(len(model.embedding.value_mlps) == 4 and model.embedding.value_branch_dim == 8
                and not hasattr(model.embedding, "auxiliary_gate"), "four-state Value32")
    immutable(run.run_dir/"forecast_init.json", dict(
        run_id=run.config["run_id"], model_seed=run.seed, identity_init_seed=run.config["identity_init_seed"],
        parameter_count=model.parameter_count(), tables=tables, supervised_roads=supervised_roads(run.config),
        **(dict(forward_roads=run.num_nodes, supervision=run.config["forecast_supervision"])
           if "forecast_supervision" in run.config else {}),
        train_data=run.data_file_sha256, from_scratch=True,
        parameters={k: digest(v.detach().cpu().numpy()) for k, v in model.named_parameters()}))


def check_first_batch(run, batch):
    from MSTT.data.dataset import time_features
    from MSTT.reconstruction.protocol import immutable

    ds = run.datasets["train"]
    slots, _ = time_features(batch, HISTORY)
    records = []
    for i, j in enumerate(batch["sample_index"].tolist()):
        item = ds[j]
        require(all(torch.equal(batch[k][i].cpu(), v) for k, v in item.items()), j)
        records.append(dict(sample_index=j, date=str(ds.date[j]), history=slots[i].tolist(),
                            target=int(item["target_slot"]), day_type=int(item["day_type"]),
                            jointhour=(24*item["day_type"]+slots[i].cpu()//12).tolist(),
                            **{k: digest(item[k].numpy()) for k in ("x", "x_raw", "y", "y_raw")}))
    immutable(run.run_dir/"first_batch.json", dict(sampling_seed=ds.seed, records=records))


def check_validation(seeds, row, counts=COUNTS):
    require(set(seeds) == set(map(str, SEEDS))
            and all(s["sample_count"] == counts["validation"] for s in seeds.values()), seeds)
    for key, field in (("inflow_mae", "selection_value"), ("objective_loss", "val_objective_loss")):
        mean = np.mean([seeds[str(s)][key] for s in SEEDS])
        require(np.isfinite(mean) and mean == row[field], (mean, row[field]))


def lock_selection(directory, cfg, history, inflow, loss):
    from MSTT.reconstruction.protocol import immutable

    require([r["epoch"] for r in history] == list(range(100)), "incomplete H1 training")
    selected = dict(run_id=cfg["run_id"], forecast_sha256=identifier(cfg["forecast_data"]))
    if paired(cfg):
        selected.update(config=sha(directory/"resolved_config.json"), history=sha(directory/"training_history.json"),
                        first_batch=sha(directory/"first_batch.json"))
    if "forecast_supervision" in cfg:
        from MSTT.reconstruction.checkpoints import recovery_record

        selected.update(supervision_sha256=identifier(cfg["forecast_supervision"]),
                        recovery=recovery_record(directory, read(directory/"resolved_config.json"), history))
    for name, checkpoint, field in (("best_checkpoint.pt", inflow, "selection_value"),
                                    ("best_by_loss_checkpoint.pt", loss, "val_objective_loss")):
        check_checkpoint(checkpoint, cfg)
        winner = min(history, key=lambda r: (r[field], r["epoch"]))
        require(checkpoint["epoch"] == winner["epoch"], name)
        selected[name] = dict(epoch=winner["epoch"], value=winner[field], sha256=sha(directory/name))
    immutable(directory/"forecast_selection.json", selected)
