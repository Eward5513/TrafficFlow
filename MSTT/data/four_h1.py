"""A signed four-state day per draw, with a separate release for each split."""
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
from experiment_archive import identifier, read, require, sha
from MSTT.data import base_h1 as h1
from MSTT.data.forecast import CHANNELS, PAIRED_PROTOCOL, RECON_SOURCE, NextStepForecastDataset, expected_count
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields
from MSTT.time_calendar import attach, digest_of_labels

EXPERIMENT = "timee_forecast_h1_from_four"
EXPERTS = {"H": EXPERIMENT+"_high703", "L": EXPERIMENT+"_low703"}
TASK = "All2All"
COUNTS = {s: expected_count(s, PAIRED_PROTOCOL) for s in h1.DAYS}
MODE = dict(target_mode="next-observed-step", forecast_horizon=1,
            forecast_sample_protocol=PAIRED_PROTOCOL, forecast_input_source=RECON_SOURCE)


def root(version, dataset):
    return ar.safe(dr.xuancheng26_training_3s_root(), Path("forecast_h1")/PAIRED_PROTOCOL/version/dataset)


def labels(info):
    return {s: digest(np.repeat([info["calendar"][d]["arranged_rest"] for d in dates], 265).astype("<i8"))
            for s, dates in h1.DAYS.items()}


def axes(info, split, date):
    u = np.arange(23, 288, dtype="<i8")
    n = h1.DAYS[split].index(date)
    calendar = info["calendar"][date]
    return dict(sample_index=n*265+u-23, base_sample_index=n*276+u-12,
                target_slot=u, window_start_slot=u-12, history_end_slot=u-1,
                base_row=u-12, source_label_row=u-11, first_q_row=u-23, last_q_row=u-12,
                first_observation=u-23, last_observation=u-1,
                day_type=np.full_like(u, calendar["arranged_rest"]), day_index=np.full_like(u, calendar["dow"]))


def normalization(info):
    return dict(mode="zscore", model_input="(four - shared target mean) / shared target std",
                channels=list(CHANNELS), x_raw_preserved=True, target_scaler_modified=False,
                fit_seed=42, fit_split="train", scaler=info["target_scaler"], sha256=info["target_sha"])


def check_config(cfg):
    binding = cfg["forecast_data"]
    source = binding["four"]
    consumer = binding.get("consumer")
    if consumer is not None:
        from .road_flow_classes import default_class_path, load_road_classes
        tag = cfg["forecast_supervision"]
        role = tag["role"]
        experiment = EXPERTS[role]
        table = load_road_classes(default_class_path(), expected_sha256=tag["table_sha256"])
        require(consumer["batch"] == cfg["batch_id"] != source["batch"] and consumer["role"] == role
                and consumer["producer"] == source["batch"] and consumer["run"] == cfg["run_id"]
                and identifier(table["road_ids"]) == source["edges"]
                and tag == h1.supervision(role, table["road_ids"], table["road_class_id"], table["sha256"]),
                "wrong Q consumer or half")
    else:
        experiment = EXPERIMENT
        require(source["batch"] == cfg["batch_id"]
                and cfg["forecast_supervision"] == dict(role="B", indices=list(range(1406))), "wrong B role")
    check_fields(cfg, dict(**MODE, experiment_id=experiment, dataset_id=binding["dataset_id"],
                 reconstructor_run_id=source["batch"]+"_"+source["case"], observation_keys=["p5_p15"],
                 observation_mode="full", chunked_eval=True, train_sampling_seed=42, identity_init_seed=42,
                 model_seed=42, evaluation_sampling_seeds=h1.SEEDS, time_layout="tod_jointhour",
                 input_normalization_mode="zscore", window_storage="mapped", value_embedding_mode="separate_mlp",
                 joint_obs_lower_bound=False, conservation_mode="projected", projection_supervision="all",
                 projection_raw_loss_weight=.5, projection_consistency_weight=0., amp="none", allow_tf32=False,
                 max_train_batches=None, max_eval_batches=None, epochs=100, batch_size=16, eval_batch_size=32,
                 monitor_level=4, early_stop_patience=None), "paired H1 config")
    require("reconstruction" not in cfg and source["dataset_id"] == cfg["dataset_id"]
            and source["endpoint"] == "four", "wrong upstream")


def verify_selection(directory, cfg, selection, *, opened):
    check_config(cfg)
    check_fields(selection, dict(run_id=cfg["run_id"], forecast_sha256=identifier(cfg["forecast_data"]),
                 config=sha(directory/"resolved_config.json"), history=sha(directory/"training_history.json"),
                 first_batch=sha(directory/"first_batch.json")), directory)
    for name in ("best_checkpoint.pt", "best_by_loss_checkpoint.pt"):
        require(selection[name]["sha256"] == sha(directory/name), name)
    if opened:
        gate = read(directory/"paired_opening.json")
        check_fields(gate, dict(run_id=cfg["run_id"], selection=sha(directory/"forecast_selection.json"),
                     passed=True, replay=sha(directory/"paired_replay.json")), directory)
        require(set(read(directory/"paired_replay.json")) == {"inflow", "by_loss"}, directory)
        return sha(directory/"paired_opening.json")


def bind(run):
    cfg = run.config
    check_config(cfg)
    binding = cfg["forecast_data"]
    info = h1.manifest(binding)
    source = binding["four"]
    require(run.task.name == TASK and run.rate == "p5_p15" and set(binding["learning"]) == {"train", "validation"}
            and run.task.input_channels == run.task.output_channels == CHANNELS, run.task)
    check_fields(info, dict(days=run.package["days"], counts=run.package["sample_counts"],
                 normalization_sha=run.package["state_normalization_sha256"], graph_sha=run.graph_info["graph_sha256"],
                 edges=run.graph_info["node_ids"], schedule_sha=cfg["schedule_sha256"], observation_key=run.rate,
                 target_scaler=[v.tolist() for v in (run.mean_y, run.std_y)], target_sha=source["target_sha"],
                 calendar_sha=source["calendar_sha"]), "paired H1 source view")
    require(identifier(info["edges"]) == source["edges"], "road order")
    for rel, checksum in info["metadata"].items():
        require(sha(dr.xuancheng26_training_3s_root()/rel) == checksum, rel)
    cfg.update(calendar_sha256=info["calendar_sha"], day_type_sha256=labels(info), forecast_sample_counts=COUNTS)
    run.forecast_info = dict(info, four=source, releases=binding["learning"], directory=run.run_dir, cfg=cfg)
    run.package["source_sample_counts"] = run.package["sample_counts"]
    run.package["sample_counts"] = COUNTS


def published(info, split, receipt, opening):
    """Check a producer release. Authorization to consume test is checked separately."""
    source = info["four"]
    folder = root(source["version"], info["dataset_id"])/split
    require(folder == dr.data_root()/receipt["path"], folder)
    marker = ar.safe(dr.data_root(), receipt["receipt"])
    require(sha(marker) == receipt["sha256"], marker)
    body = read(marker)
    check_fields(body, dict(path=receipt["path"], identity=dict(four=identifier(source), split=split, opening=opening)),
                 marker)
    require(body["files"]["ready.json"]["sha256"] == sha(folder/"ready.json"), folder)
    ready = read(folder/"ready.json")
    check_fields(ready, dict(source=source, split=split, opening=opening, day_type=labels(info)[split]), folder)
    return folder, ready


def release(info, split):
    if split != "test":
        return published(info, split, info["releases"][split], None)
    directory = info["directory"]
    opening = verify_selection(directory, info["cfg"], read(directory/"forecast_selection.json"), opened=True)
    receipt = read(directory/"paired_test.json")
    consumer = info["cfg"]["forecast_data"].get("consumer")
    if consumer is not None:
        check_fields(receipt, dict(consumer_opening=opening, producer_opening=consumer["opening"],
                                   release=consumer["test"]), directory)
        return published(info, split, consumer["test"], consumer["opening"])
    return published(info, split, receipt, opening)


def load_day(path, item, source, info, key):
    check_fields(item, dict(key=key, source=identifier(source), bytes=path.stat().st_size, sha256=sha(path)), path)
    expected = axes(info, key["split"], key["date"])
    with np.load(path, allow_pickle=False) as z:
        require(all(np.array_equal(z[k], v) for k, v in expected.items())
                and np.array_equal(z["slots"], np.arange(11, 288)) and z["binding"].item() == identifier([source, key])
                and z["edge_ids"].tolist() == info["edges"] and z["channels"].tolist() == list(CHANNELS), path)
        q = z["Q"]
    require(q.dtype == np.float64 and q.shape == (277, 1406, 4) and np.isfinite(q).all()
            and digest(q) == item["content"] and item["four_Q"] == item["content"], path)
    return q, expected


def history_view(q):
    # A strided view. Exclude slot 287 before forming windows, even for the final target.
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(q[:-1], 12, axis=0), -1, 1)


class Paired(NextStepForecastDataset):
    def __init__(self, window, split, info):
        self.data_root, self.split, self.info = Path(window), split, info
        self.dataset_id, self.rate = info["dataset_id"], info["observation_key"]
        self.input_type, self.target_type, self.n_his = "all", "all", 12
        self.protocol, self.source = PAIRED_PROTOCOL, RECON_SOURCE
        self.seed = int(self.data_root.parents[1].name.removeprefix("seed_"))
        sampling = dr.resolve_xuancheng_dataset(dataset_id=self.dataset_id)["sampling_root"]
        require(self.seed in ([42] if split == "train" else h1.SEEDS)
                and self.data_root == dr.sampling_window_root(sampling, self.seed), self.data_root)
        folder, ready = release(info, split)
        mean, std = np.asarray(info["target_scaler"], dtype=np.float64)
        self._others, self.spans, self.content = {}, [], []
        pieces, raw, normalized = [], [], []
        for row in info["rows"]:
            if (row["seed"], row["split"]) != (self.seed, split):
                continue
            date = row["date"]
            name = f"{split}_{self.seed}_{date}"
            item = ready["days"][name]
            key = dict(name=name, seed=self.seed, date=date, split=split, observation=row["source"],
                       index=row["index"], label=info["targets"][date]["file"])
            q, data = load_day(folder/(name+".npz"), item, info["four"], info, key)
            self.content.append(item["content"])
            raw.append(history_view(q.astype("f4")))
            normalized.append(history_view(((q-mean)/std).astype("f4")))
            base = h1.read_day(h1.root(info["version_id"]), info, row)
            ix = data["base_row"]
            require(np.array_equal(base["target_slot"][ix], data["target_slot"]), name)
            data.update(date=np.full(265, date), y=base["y"][ix], y_raw=base["y_raw"][ix])
            self.spans.append(dict(date=date, start=int(data["sample_index"][0]), count=265,
                                   **{k: data[k] for k in ("day_index", "window_start_slot", "target_slot")}))
            pieces.append(data)
        require([s["date"] for s in self.spans] == h1.DAYS[split], (split, self.seed))
        self.x, self.x_raw = h1._Days(normalized), h1._Days(raw)
        for k in pieces[0]:
            setattr(self, k, np.concatenate([d[k] for d in pieces]))
        require(self.x.shape == (COUNTS[split], 12, 1406, 4) and self.y.shape == (COUNTS[split], 1, 1406, 4)
                and np.array_equal(self.sample_index, np.arange(len(self)))
                and digest(self.day_type) == ready["day_type"], split)

    def reopen(self, data_root):
        path = Path(data_root)
        if path == self.data_root:
            return self
        if path not in self._others:
            require(self.split != "train" and len(self._others) < 4, path)
            other = Paired(path, self.split, self.info)
            require(all(other.seed != x.seed and all(a != b for a, b in zip(other.content, x.content))
                        for x in [self, *self._others.values()]), "duplicate evaluation draw")
            self._others[path] = other
        return self._others[path]


def open_split(window, split, info):
    ds = attach(Paired(window, split, info), split)
    require(digest_of_labels(ds) == labels(info)[split], split)
    return ds
