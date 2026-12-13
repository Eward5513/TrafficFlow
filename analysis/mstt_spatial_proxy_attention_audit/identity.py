"""Bind the four jobs, published winners and manifest dates to the active data package."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data_root import sampling_window_root
from MSTT import train, trainer
from MSTT.config import ALL_SP_C_CHANNELS, load_config, model_config_from_saved, overlay_args, validate_config
from MSTT.data.dataset import input_scaler, train_data_sha256, validate_state_package
from MSTT.run_contract import assess_run
from MSTT.time_calendar import load_calendar
from reimplementation.common.data.state_windows import all_sp_c_normalization_file, assert_physical_package
from reimplementation.common.utils.checkpoint import load_checkpoint

from .protocol import (CONFIG, DAYS, HINTS, PARENT, PERIODS, RATE, SEEDS, TASK, VERSION,
                       digest, donors, freeze, read, require, sha)
from .replay import fingerprint


def arguments(job, parent=False):
    return ["--config", str(PARENT if parent else CONFIG), "--task", TASK, "--penetration", RATE,
            "--dataset-id", job["dataset_id"], "--run-id", job["run_id"], "--device", "cuda:0",
            "--defer-publish"]


def resolved(job, parent=False):
    args = train.build_parser().parse_args(arguments(job, parent))
    cfg = train.apply_explicit_run_id(overlay_args(load_config(args.config), args), args)
    validate_config(cfg)
    require(cfg["physical_definition_version"] == VERSION and cfg["observation_keys"] == [RATE], "data protocol")
    require(cfg["model_seed"] == cfg["train_sampling_seed"] == 42 and
            tuple(cfg["evaluation_sampling_seeds"]) == SEEDS, "seed protocol")
    return cfg


def locations(job):
    cfg = resolved(job)
    parent = resolved(job, True)
    diff = {k for k in cfg.keys() | parent.keys() if cfg.get(k) != parent.get(k)}
    require(diff == {"experiment_id", "spatial_attention", "spatial_proxy_num"}, f"parent drift: {diff}")
    return train.mstt_locations(cfg, TASK, RATE, train.resolve_output_root(cfg))


def freeze_inputs(base, job):
    """Lock train and evaluation sources before allocating or resuming a training run."""
    cfg = resolved(job)
    paths = [Path(cfg["graph_path"]), Path(cfg["r_nodes"]), all_sp_c_normalization_file(Path(cfg["data_root"]))]
    for seed in SEEDS:
        root = sampling_window_root(cfg["sampling_root"], seed)
        assert_physical_package(root)
        package = validate_state_package(root, num_nodes=1406, n_his=12)
        paths.extend(root / name for name in ("split_manifest.json", "state_window_manifest.json",
                                             "state_normalization.json", "node_mapping.csv", "validation_summary.json"))
        for split, days in package["days"].items():
            if split != "train" or seed == 42:
                paths.extend(root / RATE / split / date / kind for date in days for kind in ("all_sp_c.npz","all.npz"))
    from MSTT.time_calendar import CALENDAR
    paths.append(CALENDAR)
    freeze(base / "manifests/inputs.json", {str(path): sha(path) for path in paths})


def check_config(actual, cfg):
    paths = {"graph_path", "r_nodes", "data_root", "sampling_root", "output_root",
             "split_manifest", "normalization", "data_validation", "node_mapping", "device"}
    differences = {k: (v, actual.get(k)) for k, v in cfg.items()
                   if k not in paths and actual.get(k) != v}
    require(not differences, f"resolved config mismatch {differences}")
    require(actual["task"] == TASK and actual["penetration"] == RATE and not actual["smoke"], "task mismatch")
    built = trainer.model_config(cfg, trainer.task_spec(TASK)).to_dict()
    require(model_config_from_saved(actual) == built, "nested model config mismatch")


def load_winner(run, job, path, train_hash, parent=False):
    cfg = resolved({**job, "run_id": path.name}, parent)
    verdict = assess_run(path, run_id=path.name)
    require(verdict["phase"] == "complete", f"{path}: {verdict.get('reason')}")
    meta = read(path / "run_metadata.json")
    saved = read(path / "resolved_config.json")
    check_config(saved, cfg)
    require(meta["split_manifest_sha256"] == run.package["split_manifest_sha256"] and
            meta["effective_selection_metric"] == "val_inflow_mae" and meta["selection_prediction"] == "final"
            and meta["epochs_in_history"] == 100, "selection or split mismatch")
    payload = load_checkpoint(path / "best_checkpoint.pt", map_location="cpu")
    check_config(payload["config"], cfg)
    require(payload["graph_sha256"] == run.graph_info["graph_sha256"] and
            payload["data_file_sha256"] == train_hash and payload["selection_rule"] == "best_by_inflow"
            and payload["epoch"] == meta["best_epoch"], "graph/data/selection mismatch")
    trainer.assert_conservation_checkpoint(payload, cfg, normalization_sha256=run.package["state_normalization_sha256"])
    config = trainer.model_config(cfg, run.task)
    trainer.assert_model_checkpoint_matches(payload, config.to_dict())
    model = trainer.MSTT(config, run.graph, target_mean=run.mean_y, target_std=run.std_y)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    require(model.parameter_count() == payload["model_parameter_count"], "parameter ledger mismatch")
    require(sum(p.numel() for p in model.blocks[0].spatial.parameters()) == (36912 if parent else 85848),
            "spatial parameter count")
    for tensor, expected in ((model.projection.target_mean, run.mean_y), (model.projection.target_std, run.std_y)):
        require(np.array_equal(tensor.flatten().numpy(), expected.astype(np.float32)), "checkpoint scaler")
    validation = read(path / "validation_sampling_metrics.json")
    values = [validation["per_seed"][str(seed)]["inflow_mae"] for seed in SEEDS]
    require(np.isclose(np.mean(values), meta["best_metric"], atol=1e-5), "selection value mismatch")
    identity = dict(path=str(path), epoch=meta["best_epoch"], checkpoint=sha(path / "best_checkpoint.pt"),
                    config=sha(path / "resolved_config.json"), inventory=model.trainable_parameter_report(),
                    parameters=model.parameter_count(), role="E" if parent else "SPA", archive="CPU2_VERIFIED")
    return model.to(run.device).eval(), identity


def winners(job, official):
    cfg = resolved(job)
    run = trainer.TaskRun(cfg, task=TASK, rate=RATE, output_root=train.resolve_output_root(cfg))
    require(run.run_dir == official, "unexpected canonical path")
    train_hash = train_data_sha256(run.data_root, RATE, run.task, run.package["days"]["train"])
    spa, record = load_winner(run, job, official, train_hash)
    models, records = {"SPA": spa}, {"SPA": record}
    parent_dir = official.parents[2] / read(PARENT)["experiment_id"] / "seed_42"
    hint = HINTS[job["frequency"]]
    failures = {}
    for path in sorted(parent_dir.glob("*"), key=lambda p: (p.name != hint, p.name)):
        if not path.is_dir() or path.is_symlink():
            continue
        try:
            models["E"], records["E"] = load_winner(run, job, path, train_hash, True)
            break
        except (ValueError, KeyError, OSError, RuntimeError, TypeError) as exc:
            failures[path.name] = str(exc)
    return run, models, dict(models=records, train_hash=train_hash, rejected=failures,
                             baseline="MATCHED" if "E" in models else "BASELINE_MISSING")


def samples(run):
    calendar = load_calendar()
    rows, data, sources = [], {}, {}
    labels = {}
    require(tuple(run.task.input_channels) == ALL_SP_C_CHANNELS, "channel order")
    mean, std = input_scaler(run.data_root, RATE, run.task)
    nodes = sha(run.package["node_mapping"])
    for split, count in DAYS.items():
        days = run.package["days"][split]
        require(len(set(days)) == len(days) == count, "date count")
        for seed in ((42,) if split == "train" else SEEDS):
            root = sampling_window_root(run.config["sampling_root"], seed)
            pack = validate_state_package(root, num_nodes=1406, n_his=12)
            require(pack["days"] == run.package["days"] and sha(pack["node_mapping"]) == nodes and
                    pack["state_normalization_sha256"] == run.package["state_normalization_sha256"], "seed package")
            ds = run.datasets[split] if seed == 42 else run.datasets[split].reopen(root)
            require(Path(ds.data_root) == root and list(ds.manifest["days"]) == days, "mapped window source")
            sources[f"{split}_{seed}"] = ds.manifest["sources"]
            starts = np.asarray(ds.window_start_slot)
            targets = np.asarray(ds.target_slot)
            indices = np.r_[0, np.cumsum(starts[1:] <= starts[:-1])]
            require(indices.max() + 1 == count and np.array_equal(targets, starts + 11), "history")
            for day_index, day in enumerate(days):
                dates = indices == day_index
                require(np.array_equal(starts[dates], np.arange(277)), "incomplete date")
                cal = calendar[day]
                for period, (first, stop, anchor) in PERIODS.items():
                    legal = np.flatnonzero(dates & (starts >= first) & (targets < stop))
                    i = int(min(legal, key=lambda x: (abs(targets[x] - anchor), targets[x])))
                    sample = ds[i]
                    target = int(targets[i])
                    require(int(ds.day_type[i]) == int(cal["arranged_rest"]) and
                            int(ds.day_index[i]) % 7 == int(cal["dow"]), "calendar")
                    x, raw = sample["x"].numpy(), sample["x_raw"].numpy()
                    require(x.shape == (12, 1406, 6) and np.allclose(x * std + mean, raw, atol=1e-3), "inputs")
                    y = sample["y_raw"]
                    label = fingerprint(y)
                    require(label == labels.setdefault((day, target), label), "seed labels differ")
                    uid = f"{run.config['dataset_id']}_{split}_{day}_{target}_{seed}"
                    data[uid] = sample
                    rows.append(dict(uid=uid, date=day, period=period, split=split, seed=seed, row=i,
                                     target=target, start=int(starts[i]), day_type=int(ds.day_type[i]),
                                     calendar=cal, label=label, x=fingerprint(sample["x"]),
                                     x_raw=fingerprint(sample["x_raw"]), anchor=day_index == 0 and seed == 42))
    return rows, data, sources


def bind(base, job, official):
    run, models, identity = winners(job, official)
    rows, data, sources = samples(run)
    locked = read(base / "manifests/inputs.json")
    require(all(locked[item["path"]] == item["sha256"] for items in sources.values() for item in items),
            "mapped source has changed")
    identity.update(job=job, graph=run.graph_info["graph_sha256"], calendar=run.config["calendar_sha256"],
                    inputs=digest(locked),
                    package=run.package, input_scaler=sha(all_sp_c_normalization_file(run.data_root)),
                    nodes=run.graph_info["node_ids"], controls=digest(donors(rows)), sources=sources,
                    rows=rows, channels=ALL_SP_C_CHANNELS, state=state_hashes(models))
    freeze(base / "manifests/identity.json", identity)
    freeze(base / "manifests/donors.json", donors(rows))
    return run, models, identity, data


def state_hashes(models):
    return {role: digest({k: fingerprint(v) for k, v in m.state_dict().items()}) for role, m in models.items()}


def check_frozen(models, identity):
    require(state_hashes(models) == identity["state"], "model changed")
    for info in identity["models"].values():
        require(sha(Path(info["path"]) / "best_checkpoint.pt") == info["checkpoint"], "checkpoint changed")
