"""Last-step reconstruction on compact, authenticated offline physical sequences."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from data_root import SAMPLING_SEEDS, resolve_role_path, sampling_window_root, xuancheng26_shared_root
from MSTT.config import AFR_STACK
from MSTT.time_calendar import calendar_sha256, load_calendar
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.hashing import sha256_file

WINDOWS = 266
NODES = 1406
PROTOCOL = "afr_stack_inflow_12_last_v1"
FINISH_FIELDS = ("stack_selection", "stack_test_manifest", "stack_test_sha256")


def check(ok, detail):
    if not ok:
        raise ReimplementationError(f"AFRStack2I identity mismatch: {detail}")


def restore(config, saved):
    # TaskRun rebinds the standard paths and configure_sampling restores the schedule.
    config.update({k: v for k, v in saved.items() if k.startswith("stack_")})


def read_day(folder, record):
    path = folder/(record["block"]+".npz")
    buf = path.read_bytes()
    check(hashlib.sha256(buf).hexdigest() == record["sha256"], path)
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        check(set(data.files) == {"z", "y"}, path)
        z, y = data["z"], data["y"]
    check(z.shape == (277, NODES, 3) and y.shape == (277, NODES, 1)
          and all(a.dtype == np.float32 and np.isfinite(a).all() for a in (z, y)), path)
    return z, y


class Package:
    mode = "zscore"

    def __init__(self, run):
        cfg = run.config
        self.root = Path(cfg["sampling_root"])
        self.days = run.package["days"]
        self.calendar = load_calendar()
        self.path, doc = self.manifest(cfg, "stack")
        self.job = job = doc["job"]
        self.scaler = scaler = doc["scaler"]
        self.parameter_sha256 = doc["scaler_sha256"]
        self.nodes = doc["nodes"]
        self.test = None
        self.doc = doc
        check(run.rate == job["observation_key"] == "p5_p15" and run.task.name == job["task"]
              and all(job[k] == cfg[k] for k in ("dataset_id", "run_id", "experiment_id", "model_seed",
                    "train_sampling_seed", "evaluation_sampling_seeds", "physical_definition_version"))
              and cfg["schedule_sha256"] == doc["schedule_sha256"]
              and cfg["input_normalization_mode"] == "zscore"
              and cfg["input_normalization_sha256"] == self.parameter_sha256
              and cfg["value_embedding_mode"] == "joint_linear" and cfg["conservation_mode"] == "none"
              and cfg["functional_routing"] == "none" and cfg["time_layout"] == "tod_jointhour"
              and run.n_his == 12 and run.num_nodes == NODES, "task")
        check(doc["dates"] == self.days and [len(self.days[s]) for s in ("train", "validation", "test")] == [20, 4, 5]
              and self.nodes == list(run.graph_info["node_ids"]) and all(isinstance(n, str) for n in self.nodes)
              and doc["node_order_sha256"] == sha256_file(Path(run.package["node_mapping"]))
              and doc["hashes"]["calendar.csv"] == calendar_sha256(), "dates, nodes, calendar")
        for path in (Path(cfg["graph_path"]), Path(cfg["r_nodes"]), run.data_root/"state_normalization.json",
                     run.data_root/"split_manifest.json", xuancheng26_shared_root()/"target_normalization.json"):
            check(sha256_file(path) == doc["hashes"][path.name], path)
        path = self.path.parent/"scaler.json"
        check(sha256_file(path) == self.parameter_sha256 and json.loads(path.read_text(encoding="utf-8")) == scaler
              and scaler["target_sha256"] == doc["hashes"]["target_normalization.json"]
              and scaler["target"]["mean"] == run.mean_y[0] and scaler["target"]["std"] == run.std_y[0]
              and tuple(scaler["channels"]) == AFR_STACK.input_channels
              and scaler["count_per_channel"] == 20*277*NODES and scaler["sampling_seed"] == 42
              and scaler["fit_split"] == "train" and scaler["slots"] == [11, 287]
              and np.all(np.asarray(scaler["std"]) > 0), "scaler")
        self.check_days(doc, ("train", "validation"))
        if any(k in cfg for k in FINISH_FIELDS):
            path, test = self.manifest(cfg, "stack_test")
            h = hashlib.sha256(json.dumps(doc, sort_keys=True, allow_nan=False).encode()).hexdigest()
            check(test["package_sha"] == h and test["job"] == job
                  and test["selection"] == cfg["stack_selection"] and test["view_sha"] == doc["view_sha"]
                  and test["selection"]["package"] == cfg["stack_sha256"]
                  and test["selection"]["run_id"] == job["run_id"]
                  and test["checkpoint_sha"] == doc["checkpoint_sha"]
                  and test["scaler_sha256"] == self.parameter_sha256, "test lock")
            self.check_days(test, ("test",))
            self.test = path, test
        cfg["calendar_sha256"] = calendar_sha256()
        run.package["sample_counts"] = {s: len(d)*WINDOWS for s, d in self.days.items()}

    @staticmethod
    def manifest(cfg, prefix):
        path = resolve_role_path(cfg[prefix+"_manifest"], role="output", parameter=prefix)
        check(sha256_file(path) == cfg[prefix+"_sha256"], path)
        doc = json.loads(path.read_text(encoding="utf-8"))
        check(doc["protocol"] == PROTOCOL and doc["units"] == "vehicles"
              and doc["feature_slots"] == [11, 287] and doc["target_slots"] == [22, 287], path)
        return path, doc

    def check_days(self, doc, splits):
        expected = [(s, seed, d) for s in splits for seed in ((42,) if s == "train" else SAMPLING_SEEDS)
                    for d in self.days[s]]
        for row, (s, seed, date) in zip(doc["days"], expected, strict=True):
            check(row["block"] == f"{s}_{seed}_{date}" and (row["split"], row["seed"], row["date"]) == (s, seed, date)
                  and row["day_type"] == int(self.calendar[date]["arranged_rest"])
                  and row["weekday"] == int(self.calendar[date]["dow"])
                  and row["rows"] == WINDOWS*NODES and row["windows"] == WINDOWS, row["block"])

    def record(self):
        return dict(self.scaler, parameter_sha256=self.parameter_sha256, protocol=PROTOCOL)

    def spans(self, split):
        return [dict(date=date, start=i*WINDOWS, count=WINDOWS, target_slot=np.arange(22, 288),
                     window_start_slot=np.arange(11, 277), day_index=np.full(WINDOWS, int(self.calendar[date]["dow"])))
                for i, date in enumerate(self.days[split])]


class Windows(torch.utils.data.Dataset):
    """Retain each seed's 277 physical steps once. Slice the 12-step inputs on demand."""

    def __init__(self, package, split, seed=42):
        self.package, self.split, self.seed = package, split, seed
        self.data_root = sampling_window_root(package.root, seed)
        self.others = {}
        if split == "test":
            check(package.test is not None, "test data unavailable before selection")
            path, doc = package.test
        else:
            path, doc = package.path, package.doc
        days = [d for d in doc["days"] if d["split"] == split and d["seed"] == seed]
        check([d["date"] for d in days] == package.days[split], split)
        self.dates = np.repeat([d["date"] for d in days], WINDOWS)
        self.day_index = np.repeat([d["weekday"] for d in days], WINDOWS)
        self.day_type = np.repeat([d["day_type"] for d in days], WINDOWS)
        self.target_slot = np.tile(np.arange(22, 288), len(days))
        self.window_start_slot = self.target_slot-11
        self.z = []
        self.y_raw = np.empty((len(self), 1, NODES, 1), dtype=np.float32)
        scaler = package.scaler
        mu, std = (np.asarray(scaler[k], dtype=np.float32) for k in ("mean", "std"))
        for i, day in enumerate(days):
            z, y = read_day(path.parent, day)
            x = (z-mu)/std
            check(np.isfinite(x).all(), day["block"])
            self.z.append((torch.from_numpy(z), torch.from_numpy(x)))
            self.y_raw[i*WINDOWS:(i+1)*WINDOWS, 0] = y[11:]
        target = scaler["target"]
        self.y = (self.y_raw-np.float32(target["mean"]))/np.float32(target["std"])

    def reopen(self, path):
        seed, = [s for s in SAMPLING_SEEDS if sampling_window_root(self.package.root, s) == path]
        if seed not in self.others:
            self.others[seed] = Windows(self.package, self.split, seed)
        return self.others[seed]

    def __len__(self):
        return len(self.target_slot)

    def __getitem__(self, index):
        day, start = divmod(index, WINDOWS)
        raw, x = self.z[day]
        return dict(x=x[start:start+12], x_raw=raw[start:start+12], y=torch.from_numpy(self.y[index]),
                    y_raw=torch.from_numpy(self.y_raw[index]), window_start_slot=torch.tensor(self.window_start_slot[index]),
                    target_slot=torch.tensor(self.target_slot[index]), sample_index=torch.tensor(index),
                    day_index=torch.tensor(self.day_index[index]), day_type=torch.tensor(self.day_type[index]))


def capture(run, loader, split, packed):
    from MSTT.prediction_archive import capture_path, write_arrays, write_identity

    ds = loader.dataset
    check(np.array_equal(packed["sample_index"], np.arange(len(ds)))
          and np.array_equal(packed["target_slot"], ds.target_slot)
          and np.array_equal(packed["y_raw"], ds.y_raw), split)
    path = capture_path(run.capture_root or run.run_dir/"_capture", run.capture_role, run.capture_sha, split, ds.seed)
    write_arrays(path, dict(packed, dates=ds.dates, day_type=ds.day_type, nodes=np.asarray(ds.package.nodes)))
    identity = archive_identity(run.config, run.capture_role, split, ds.seed)
    check(identity["checkpoint_sha256"] == run.capture_sha and identity["sample_count"] == len(ds), path)
    write_identity(path, identity)
    return dict(identity, prediction_file=str(path))


def archive_identity(cfg, role, split, seed):
    lock = cfg["stack_selection"]
    return dict(run_id=cfg["run_id"], checkpoint_sha256=lock[role]["sha256"], checkpoint_role=role,
                split=split, seed=seed, sample_count={"validation": 1064, "test": 1330}[split],
                stack_sha256=cfg["stack_sha256"], stack_test_sha256=cfg["stack_test_sha256"],
                training_seal_sha256=lock["seal"])


def check_archives(directory, cfg, *, complete):
    from MSTT.prediction_archive import capture_path

    lock = cfg["stack_selection"]
    for role, root in (("inflow", directory), ("by_loss", directory/"by_loss")):
        if role == "by_loss" and lock[role]["epoch"] == lock["inflow"]["epoch"]:
            continue
        for split in ("validation", "test"):
            for seed in SAMPLING_SEEDS:
                expected = archive_identity(cfg, role, split, seed)
                source = capture_path(directory/"_capture", role, expected["checkpoint_sha256"], split, seed)
                dest = root/"predictions"/f"seed_{seed}"/f"{split}.npz"
                for path in (source, dest):
                    side = path.with_suffix(".identity.json")
                    if side.exists() or (complete and path == dest):
                        check(json.loads(side.read_text(encoding="utf-8")) == expected, side)


def initialization(run_dir, model, optimizer, *, verify_only=False):
    from MSTT.model.functional_routing import digest
    from reimplementation.common.utils.atomic_io import atomic_write_json

    params = dict(model.named_parameters())
    optimized = [id(p) for g in optimizer.param_groups for p in g["params"]]
    check(not model.routed and model.projection is None and all(p.requires_grad for p in params.values())
          and sorted(optimized) == sorted(map(id, params.values()))
          and tuple(model.head.proj.weight.shape) == (1, 1152)
          and tuple(model.adaptive.adaptive_embedding.shape) == (12, NODES, 32)
          and all(p.dtype == torch.float32 for p in params.values())
          and tuple(model.embedding.value_projection.weight.shape) == (32, 3), "trainable parameters")
    identity = dict(model_seed=42, state_sha256=digest(model.state_dict().items()),
                    total=sum(p.numel() for p in params.values()),
                    parameters={k: dict(shape=list(p.shape), count=p.numel(), dtype=str(p.dtype),
                                        sha256=digest([(k, p)])) for k, p in params.items()})
    path = run_dir/"initialization.json"
    if verify_only or path.exists():
        check(identity == json.loads(path.read_text(encoding="utf-8")), "initialization changed")
    else:
        atomic_write_json(path, identity)


def check_identity(run, payload):
    from MSTT.model.functional_routing import digest
    from MSTT.trainer import assert_model_checkpoint_matches

    cfg = run.config
    saved = payload["config"]
    check(payload["task"] == AFR_STACK.name and payload["graph_sha256"] == run.graph_info["graph_sha256"]
          and payload["penetration_rate"] == run.rate and payload["seed"] == run.seed
          and payload["stack_initialization_sha256"] == sha256_file(run.run_dir/"initialization.json")
          and payload["stack_state_sha256"] == digest(payload["model_state_dict"].items())
          and payload["data_file_sha256"] == cfg["stack_sha256"]
          and payload["normalization_sha256"] == run.package["state_normalization_sha256"], "checkpoint inputs")
    for k in ("stack_manifest", "stack_sha256", "input_normalization_sha256", "calendar_sha256",
              "schedule_sha256", "run_id", "dataset_id", "experiment_id", "physical_definition_version",
              "train_sampling_seed", "evaluation_sampling_seeds", "model_seed", "epochs", "batch_size",
              "eval_batch_size", "learning_rate", "weight_decay", "loss", "clip_grad_norm", "amp", "allow_tf32",
              "lr_scheduler", "lr_warmup_epochs", "lr_warmup_init", "lr_min", "early_stop_patience"):
        check(saved[k] == cfg[k], k)
    assert_model_checkpoint_matches(payload, run.model_config.to_dict())


def check_winner(run, payload, role, sha):
    check_identity(run, payload)
    check(payload["selection_rule"] == {"inflow": "best_by_inflow", "by_loss": "best_by_loss"}[role], role)
    lock = run.config.get("stack_selection")
    if lock:
        check(lock[role]["sha256"] == sha and payload["epoch"] == lock[role]["epoch"]
              and payload["selection_metric_value"] == lock[role]["value"]
              and payload["stack_initialization_sha256"] == lock["initialization"], role)


def check_resume(run, payload, optimizer, scheduler):
    check_identity(run, payload)
    rows = payload["history"]
    n = payload["epoch"]+1
    check(0 < n <= 100 and [r["epoch"] for r in rows] == list(range(n)), "epoch")
    if "stack_selection" in run.config:
        check(n == 100, "test lock requires completed training")
    for field, epoch, best in (("selection_value", "best_epoch", "best_metric"),
                               ("val_objective_loss", "best_by_loss_epoch", "best_by_loss_metric")):
        winner = min(rows, key=lambda r: r[field])
        check(winner["epoch"] == payload[epoch] and winner[field] == payload[best], field)
    check(payload["wait"] == n-1-payload["best_epoch"]
          and payload["scheduler_state_dict"] == dict(scheduler.state_dict(), last_epoch=n)
          and all(payload["rng_state"].get(k) is not None for k in ("numpy", "python", "torch", "cuda", "loader")),
          "scheduler, RNG or selection")
    state = payload["optimizer_state_dict"]
    for a, b, live in zip(state["param_groups"], optimizer.state_dict()["param_groups"],
                          optimizer.param_groups, strict=True):
        check(all(a[k] == b[k] for k in ("params", "weight_decay", "betas", "eps"))
              and a["lr"] == scheduler.get_lr(n), "AdamW groups")
        for idx, parameter in zip(a["params"], live["params"], strict=True):
            values = state["state"][idx]
            check(int(values["step"]) == n*333 and all(
                values[k].shape == parameter.shape and torch.isfinite(values[k]).all()
                for k in ("exp_avg", "exp_avg_sq")), "AdamW state")
