"""Manifest resolution and separate observation / score readers. Never unpickle a window."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

import data_root as dr
from experiment_archive import identifier, read, require, sha
from MSTT.config import load_config, overlay_args, task_spec, validate_config
from MSTT.data import inflow_statistics as stats, road_flow_classes as roads
from MSTT.data.dataset import input_scaler, target_scaler, train_data_sha256, validate_state_package
from MSTT.data.graph import load_r_graph
from MSTT.time_calendar import calendar_sha256, load_calendar
from . import main6
from .preprocessing import digest, zscore
from .protocol import PARENT, TASK, check_fields


@lru_cache(maxsize=4096)
def _digest_file(path, identity):
    value = sha(path)
    require(identity == _stat(path), f"input changed while reading {path}")
    return value


def _stat(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def file_digest(path):
    # Only immutable source digests are cached. Opening starts a new scan.
    return _digest_file(path, _stat(path))


def parent(case):
    paths = {}
    if "setting" in case:
        paths["sampling_root"] = str(dr.resolve_xuancheng_dataset(dataset_id=case["dataset_id"])["sampling_root"])
    cfg = overlay_args(load_config(PARENT), argparse.Namespace(
        **paths, dataset_id=case["dataset_id"], model_seed=case["model_seed"],
        train_sampling_seed=case["train_sampling_seed"]))
    validate_config(cfg)
    require(cfg["physical_definition_version"] == dr.PHYSICAL_DEFINITION_VERSION, "physical definition")
    return cfg


def groups(case, days, edges, slots):
    loaded = stats.load_train_inflow(expected_nodes=len(edges), expected_train_days=len(days),
                                     datasets=(case["dataset_id"],))
    require(loaded["road_ids"] == edges and loaded["train_days"] == days
            and loaded["physical_definition_version"] == dr.PHYSICAL_DEFINITION_VERSION, "training sequence")
    cube = loaded["train_inflow"]
    require(cube.shape == (len(days), slots, len(edges)), "full-day inflow axes")
    means = cube.mean((0, 1), dtype=np.float64)
    deciles = roads.flow_deciles(means.astype("f4"))
    classes = roads.class_ids_from_deciles(deciles)
    counts = np.bincount(classes, minlength=4).tolist()
    low, high = classes < 2, classes >= 2
    require(counts == [421, 282, 281, 422] and low.sum() == high.sum() == 703
            and np.all(low ^ high) and np.array_equal(low, deciles <= 5), "road partition")
    current = dict(definition=roads.DEFINITION, train_dates=days, source_split="train",
                   split_manifest_sha256=loaded["split_manifest_sha256"],
                   road_id_order_sha256=loaded["road_mapping_sha256"],
                   class_array_sha256=digest(classes), class_counts=counts,
                   uses_validation_or_test_labels=False)
    sp, cp = stats.default_statistics_path(), roads.default_class_path()
    if sp.exists() or stats.default_manifest_path().exists():
        saved = stats.load_statistics(sp)
        check_fields(saved["manifest"], dict(train_dates=days, source_file_sha256=loaded["file_hashes"],
                     split_manifest_sha256=loaded["split_manifest_sha256"], statistics_channel="inflow",
                     road_mapping_sha256=loaded["road_mapping_sha256"],
                     physical_definition_version=dr.PHYSICAL_DEFINITION_VERSION), "statistics")
        require(saved["road_ids"] == edges and np.array_equal(saved["daily_raw"][:, 0], means.astype("f4")),
                "saved train mean differs")
        current["source_sha256"] = saved["sha256"]
    if cp.exists() or cp.with_name(roads.MANIFEST_NAME).exists():
        require("source_sha256" in current, "class table has no matching statistics")
        table = roads.load_road_classes(cp)
        current["npz_sha256"] = table["sha256"]
        check_fields(read(cp.with_name(roads.MANIFEST_NAME)),
                     {k: v for k, v in current.items() if k != "split_manifest_sha256"}, "classes")
        require(table["road_ids"] == edges and np.array_equal(table["road_class_id"], classes)
                and np.array_equal(table["train_mean_inflow"].astype("f4"), means.astype("f4")), "class source")
    # The portable table is also the fallback in a clean package. Never mutate shared inputs.
    return dict(**current, values=classes.tolist(), means=means.tolist(), deciles=deciles.tolist(),
                sources=loaded["file_hashes"], slots_per_day=slots), cube


def panel(case, info, split):
    seeds = [case["train_sampling_seed"]] if split == "train" else case[split+"_sampling_seeds"]
    for seed in seeds:
        for i, day in enumerate(info["days"][split]):
            yield dict(case=case["key"], split=split, seed=seed, date=day,
                       offset=i*info["windows"], name=f"{split}_{seed}_{day}")


def directory(case, key):
    spec = dr.resolve_xuancheng_dataset(dataset_id=case["dataset_id"])
    return (dr.sampling_window_root(spec["sampling_root"], key["seed"])
            / case["observation_key"] / key["split"] / key["date"])


def fingerprints(folder):
    return {k: file_digest(folder/(k+".npz")) for k in ("all_sp_c", "all")}


def _axes(z, key, info):
    starts = np.arange(info["windows"])
    dow = info["calendar"][key["date"]]["dow"]
    for field, ref in (("day_index", np.full_like(starts, dow)), ("window_start_slot", starts),
                       ("target_slot", starts+info["history"]-1)):
        require(np.array_equal(z[field].reshape(-1), ref), (key, field))


def _checked(case, info, key, access):
    split = key["split"]
    if split == "test":
        from .bundle import require_access
        require_access(access, case, info)
    else:
        require(split in ("train", "validation"), split)
    require(key in list(panel(case, info, split)), key)
    folder = directory(case, key)
    require(sha(folder/"day_identity.json") == info["identities"][key["name"]], key)
    return folder, info["files"][key["name"]]


def observations(case, info, key, access=None):
    folder, files = _checked(case, info, key, access)
    source = folder/"all_sp_c.npz"
    require(file_digest(source) == files["all_sp_c"], source)
    with np.load(source, allow_pickle=False) as z:
        _axes(z, key, info)
        fields = dict(dataset_id=case["dataset_id"], sampling_seed=key["seed"], date=key["date"],
                      observation_key=case["observation_key"], definition_version=info["feature_version"],
                      target_source="all.npz", node_order_sha256=info["node_sha"],
                      vehicle_list_sha256=read(folder/"day_identity.json")["vehicle_list_sha256"],
                      scaler_sha256=info["extra_sha"], source_all_sha256=files["all"])
        check_fields({k: z[k].item() for k in fields}, fields, source)
        raw = z["x_raw"]
        require(z["channels"].tolist() == info["inputs"] and raw.dtype == np.float32
                and raw.shape == (info["windows"], info["history"], len(info["edges"]), 6)
                and np.isfinite(raw).all() and (raw[..., :4] >= 0).all() and (raw[..., 5] >= 0).all()
                and np.all(raw[..., 4][raw[..., 5] == 0] == 0)
                and np.array_equal(z["x"], zscore(raw, info)), f"physical/z-score inputs {source}")
    return raw


def targets(case, info, key, access=None):
    folder, files = _checked(case, info, key, access)
    require(fingerprints(folder) == files, folder)
    with np.load(folder/"all.npz", allow_pickle=False) as z, np.load(folder/"all_sp_c.npz", allow_pickle=False) as six:
        _axes(z, key, info)
        y = z["y_raw"]
        require(y.shape == (info["windows"], 1, len(info["edges"]), 4) and y.dtype == np.float32
                and np.isfinite(y).all()
                and (y >= 0).all() and np.array_equal(z["y"], zscore(y, info, "target"))
                and np.array_equal(y, six["y_raw"]) and np.array_equal(z["x_raw"], six["x_raw"][..., :4])
                and np.all(six["x_raw"][:, -1, :, :4] <= y[:, 0]), f"targets {folder}")
        return y[:, 0]


def _inspect_inputs(case):
    cfg = parent(case)
    task = task_spec(TASK)
    spec = dr.resolve_xuancheng_dataset(dataset_id=case["dataset_id"])
    training = spec["training_root"]
    shared = training/"shared"
    window = Path(cfg["data_root"])
    manifest = read(spec["manifest_path"])
    obs, version = case["observation_key"], dr.PHYSICAL_DEFINITION_VERSION
    fixed = case.get("kind") == "fixed"
    formal = "setting" in case or case["key"].startswith("p5_")
    if fixed:
        rates = list(dr.FIXED_OBSERVATION_KEYS)
        require(obs in ("p10", "p20") and case["schedule_seed"] is None and spec["schedule_sha256"] is None
                and case["frequency"] == "fixed", case["key"])
        check_fields(manifest, dict(dataset_id="fixed_uniform", kind="fixed_uniform", observation_keys=rates,
                     sampling_seeds=main6.SEEDS, dataset_status="ready", physical_definition_version=version,
                     algorithm_version="xuancheng26_3s_multi_seed_v2"), "fixed dataset")
        pins = spec["sampling_root"]/"vehicle_sampling_manifest_v2.json"
        check_fields(read(pins), dict(data_version=manifest["algorithm_version"], seeds=main6.SEEDS,
                     rates=rates, splits=main6.DAYS, algorithm_version="sha256_sampling_seed_date_v1"), pins)
        schedule_sha = None
    else:
        rates = [obs]
        schedule = read(spec["dataset_root"]/"penetration_schedule.json")
        encoded = json.dumps({k: v for k, v in schedule.items() if k != "schedule_sha256"},
                             sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        schedule_sha = hashlib.sha256(encoded).hexdigest()
        common = dict(dataset_id=case["dataset_id"], schedule_seed=case["schedule_seed"],
                      mode=case["frequency"], schedule_sha256=schedule_sha)
        check_fields(manifest, dict(**common, dataset_status="ready", observation_keys=[obs],
                                    physical_definition_version=version), "dataset")
        check_fields(schedule, dict(**common, observation_key=obs, **{k: manifest[k] for k in
                     ("segment_seconds","p_min","p_max","algorithm_version")}), "schedule")
        require(dr.observation_key(manifest["p_min"], manifest["p_max"]) == obs, "observation interval")
    n, history, slots = cfg["num_nodes"], cfg["input_window"], cfg["steps_per_day"]
    package = validate_state_package(window, num_nodes=n, n_his=history)
    days = package["days"]
    if formal:
        require(window == dr.sampling_window_root(spec["sampling_root"],case["train_sampling_seed"])
                and (n,history,slots)==(1406,12,288), "training seed path or geometry")
        dates = [f"2023_04_{i:02}" for i in range(1,31) if i != 9]
        require(days == dict(train=dates[:20],validation=dates[20:24],test=dates[24:]), "April split")
        if not fixed:
            recipe = read(dr.code_root()/"dataset/xuancheng26/model_prep/configs"/f"variable_{obs}.json")
            check_fields(manifest,{k:v for k,v in recipe.items() if k!="datasets"},obs)
            check_fields(manifest,next(v for v in recipe["datasets"] if v["dataset_id"]==case["dataset_id"]),obs)
            require(manifest["fit_sampling_seed"]==42 and manifest["sampling_seeds"]==list(dr.SAMPLING_SEEDS),
                    "published sampling panel")
    all_days = sum((days[k] for k in ("train","validation","test")), [])
    require(all_days == sorted(set(all_days)) and (fixed or all_days == schedule["dates"]) and all(days.values())
            and package["split_manifest_sha256"] == sha(shared/"split_manifest.json"), "split")
    count = slots-history+1
    require(all(package["sample_counts"][s] == len(d)*count for s, d in days.items()), "target counts")
    seeds = manifest["sampling_seeds"]
    require(set([case["train_sampling_seed"], *case["validation_sampling_seeds"],
                 *case["test_sampling_seeds"]]) <= set(seeds), "unpublished sampling seed")
    for seed in seeds:
        root = dr.sampling_window_root(spec["sampling_root"], seed)
        for name in ("state_normalization.json","split_manifest.json","node_mapping.csv","state_window_manifest.json"):
            require(sha(root/name) == sha(window/name), (name, seed))
    state = read(window/"state_normalization.json")
    fit = state["fit_sampling_seed"] if fixed else manifest["fit_sampling_seed"]
    window_identity = {} if fixed else dict(schedule_sha256=schedule_sha, definition_sha256=manifest["definition_sha256"])
    check_fields(read(window/"state_window_manifest.json"), dict(**days, dataset_id=case["dataset_id"],
                 rates=rates, physical_definition_version=version, sampling_seeds=seeds,
                 samples_per_day=count, output_steps=1, fit_sampling_seed=fit, **window_identity), "window manifest")
    extra = dr.all_sp_c_normalization_path(training, case["dataset_id"], obs)
    ready = read(dr.all_sp_c_ready_path(training, case["dataset_id"], obs))
    binding = dict(dataset_id=case["dataset_id"], observation_key=obs, fit_split="train", fit_sampling_seed=fit)
    check_fields(ready, dict(**binding, feature="all_sp_c", status="ready", normalization_sha256=sha(extra),
                            sampling_seeds=seeds, window_files=len(seeds)*len(all_days)), "all_sp_c_ready")
    check_fields(read(extra), dict(**binding, training_days=days["train"],
                                  definition_version=ready["definition_version"]), extra)
    target = shared/"target_normalization.json"
    shared_target = read(target)
    check_fields(shared_target, dict(physical_definition_version=version,
                 definition_sha256=manifest["definition_sha256"]), target)
    if "training_days" in shared_target:
        require(shared_target["training_days"] == days["train"], target)
    state_identity = dict(binding, target_source_sha256=sha(target), schedule_sha256=schedule_sha)
    if fixed:
        state_identity = dict(dataset_id=case["dataset_id"], fit_split="train", fit_sampling_seed=42,
                              target_source="shared/target_normalization.json")
        require(set(state["input"]) == set(rates) and fit == 42, "fixed state normalization")
    check_fields(state, dict(**state_identity, physical_definition_version=version,
                 definition_sha256=manifest["definition_sha256"], training_days=days["train"],
                 target=shared_target["target"]), "state scaler")
    _, graph = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                            window_node_mapping=Path(package["node_mapping"]), expected_nodes=n,
                            direction=cfg["spatial_direction"])
    edges = graph["node_ids"]
    require(len(set(edges)) == n and all(isinstance(v,str) and v for v in edges), "road IDs")
    table, cube = groups(case, days["train"], edges, slots)
    if formal:
        require(table["means"].count(0.) == 254 and np.array_equal(
            roads.flow_deciles(np.asarray(table["means"])),table["deciles"]), "zero roads or unstable ties")
    calendar = load_calendar()
    dates = {day: {k: int(calendar[day][k]) for k in ("dow","arranged_rest")} for day in all_days}
    require(all(v["dow"] == datetime.strptime(day, "%Y_%m_%d").weekday()
                and v["arranged_rest"] in (0,1) for day, v in dates.items()), "calendar mismatch")
    info = dict(days=days, counts=package["sample_counts"], history=history, windows=count,
                dataset_id=case["dataset_id"], manifest_sha=sha(spec["manifest_path"]),
                window_manifest_sha=sha(window/"state_window_manifest.json"),
                ready_sha=sha(dr.all_sp_c_ready_path(training, case["dataset_id"], obs)), **main6.identity(case),
                graph_nodes_sha=sha(Path(cfg["r_nodes"])), schedule_file_sha=None if fixed else sha(spec["dataset_root"]/"penetration_schedule.json"),
                schedule_sha=schedule_sha, version=version, definition_sha=manifest["definition_sha256"],
                node_sha=sha(shared/"node_mapping.csv"), graph_sha=graph["graph_sha256"], edges=edges,
                groups=table, calendar=dates, calendar_sha=calendar_sha256(), inputs=list(task.input_channels),
                outputs=list(task.output_channels), unit="vehicles/road/5min", target_mode=cfg["target_mode"],
                fit_seed=binding["fit_sampling_seed"], feature_version=ready["definition_version"],
                extra_sha=sha(extra), normalization_sha=package["state_normalization_sha256"], target_sha=sha(target),
                input_scaler=[v.tolist() for v in input_scaler(window, obs, task)],
                target_scaler=[v.tolist() for v in target_scaler(window, task)], files={})
    info["identities"] = {}
    scalar_hash = identifier({k:state[k] for k in ("input","target","definition_sha256")})
    for split in days:
        for key in panel(case,info,split):
            folder = directory(case,key)
            path = folder/"day_identity.json"
            if formal:
                members = dr.sampled_vehicle_root(spec["sampling_root"],key["seed"])/obs/(key["date"]+".csv")
                require(file_digest(members)==read(path)["vehicle_list_sha256"], members)
            proof = dict(schedule_sha256=schedule_sha)
            if fixed:
                day_seed = hashlib.sha256(f"{key['seed']}_{key['date']}".encode()).digest()[:8]
                proof = dict(sampling_manifest_sha256=file_digest(pins), daily_seed=str(int.from_bytes(day_seed,"big")),
                             source_all_sha256=file_digest(folder/"all.npz"), target_source_sha256=info["target_sha"],
                             algorithm_version="sha256_sampling_seed_date_v1")
            check_fields(read(path), dict(dataset_id=case["dataset_id"], split=split, sampling_seed=key["seed"],
                         date=key["date"], observation_key=obs, **proof,
                         physical_definition_version=version, definition_sha256=info["definition_sha"],
                         scaler_sha256=scalar_hash, node_order_sha256=info["node_sha"]), path)
            info["identities"][key["name"]] = sha(path)
            info["files"][key["name"]] = fingerprints(folder)
    info["train_sha"] = train_data_sha256(window, obs, task, days["train"])
    return info, cube


def verify_inputs(case, locked):
    """Rehash current upstream bytes before opening. Never decode any test window here."""
    current, _ = _inspect_inputs(case)
    original = {k:v for k,v in locked.items() if k not in ("training","validation_truth","fit_id")}
    changed = [k for k in sorted(current.keys() | original.keys())
               if k not in current or k not in original or identifier(current[k]) != identifier(original[k])]
    require(not changed, f"{case['key']} input source changed before opening: {changed}")


def prepare(case):
    info, cube = _inspect_inputs(case)
    history, n = info["history"], len(info["edges"])
    stats_rows = []
    for day, key in enumerate(panel(case, info, "train")):
        x = observations(case, info, key)[:, -1, :, 0]
        y = targets(case, info, key)[..., 0]
        require(np.array_equal(y, cube[day, history-1:]) and np.all(x <= y), key)
        stats_rows.append(dict(day=key["date"], SX=float(x.sum(dtype="f8")), SY=float(y.sum(dtype="f8")),
                               points=y.size, X=digest(x), Y=digest(y)))
    sums = {k: sum(d[k] for d in stats_rows) for k in ("SX","SY","points")}
    require(sums["SY"] > 0 and 0 <= sums["SX"] <= sums["SY"]
            and sums["points"] == info["counts"]["train"]*n, "missing fraction")
    truth = {}
    for key in panel(case, info, "validation"):
        observations(case, info, key)
        values = digest(targets(case, info, key))
        require(truth.setdefault(key["date"], values) == values, f"validation truth mismatch {key}")
    info["validation_truth"] = truth
    info["training"] = dict(**sums, rows=stats_rows, seed=case["train_sampling_seed"])
    info["fit_id"] = identifier({k:v for k,v in info.items() if k not in ("files","identities")} |
                                {"windows_sha": {k:v for k,v in info["files"].items() if not k.startswith("test_")},
                                 "day_id": {k:v for k,v in info["identities"].items() if not k.startswith("test_")},
                                 "model_seed": case["model_seed"], "validation": case["validation_sampling_seeds"]})
    return info


def compare_inputs(plan, records):
    """Compare training draws separately from the common evaluation panel."""
    require(records.keys()==plan["cases"].keys(), "input coverage")
    shared, by_dataset, seen = {}, {}, set()
    for key,info in records.items():
        case = plan["cases"][key]
        seed = case["train_sampling_seed"]
        require(info["training"]["seed"]==seed and info["fit_seed"]==42 and
                info["counts"]==dict(train=5540,validation=1108,test=1385), key)
        fixed = identifier([info[k] for k in ("graph_sha","calendar_sha","edges","groups","days",
                            "target_sha","validation_truth","target_scaler","definition_sha")] +
                           [[d["Y"] for d in info["training"]["rows"]]])
        require(shared.setdefault("truth",fixed)==fixed, f"different shared inputs {key}")
        common = identifier([info["normalization_sha"],info["extra_sha"],info["schedule_sha"],
                             {k:v for k,v in info["files"].items() if not k.startswith("train_")}])
        label = case.get("setting", case["dataset_id"])
        require(by_dataset.setdefault(label,common)==common, f"panel changed {key}")
        draw = (label,identifier([d["X"] for d in info["training"]["rows"]]))
        require(draw not in seen, f"duplicate training observations {key}")
        seen.add(draw)
    if main6.selected(plan):
        main6.verify_panel(plan, records)
        require(len(seen)==30 and len(by_dataset)==len(set(by_dataset.values()))==6 and
                len({v for _,v in seen})==30, "main6 sampling matrix")
        return
    require(len(seen)==40 and len(by_dataset)==8 and len(set(by_dataset.values()))==8,"draw matrix")
