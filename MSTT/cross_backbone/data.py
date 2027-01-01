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
from reimplementation.common.utils.atomic_io import atomic_write_npz
from .preprocessing import digest, zscore
from .protocol import (PARENT, TASK, check_fields, freeze, product, scratch, unit, require_access, information)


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
    cfg = overlay_args(load_config(PARENT), argparse.Namespace(
        dataset_id=case["dataset_id"], model_seed=case["model_seed"],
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
    schedule = read(spec["dataset_root"]/"penetration_schedule.json")
    encoded = json.dumps({k: v for k, v in schedule.items() if k != "schedule_sha256"},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    schedule_sha = hashlib.sha256(encoded).hexdigest()
    obs, version = case["observation_key"], dr.PHYSICAL_DEFINITION_VERSION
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
    if case["observation_key"] == "p5_p15":
        require(window == dr.sampling_window_root(spec["sampling_root"],case["train_sampling_seed"])
                and (n,history,slots)==(1406,12,288), "training seed path or geometry")
        dates = [f"2023_04_{i:02}" for i in range(1,31) if i != 9]
        require(days == dict(train=dates[:20],validation=dates[20:24],test=dates[24:]), "April split")
        recipe = read(dr.code_root()/"dataset/xuancheng26/model_prep/configs"/f"variable_{obs}.json")
        check_fields(manifest,{k:v for k,v in recipe.items() if k!="datasets"},obs)
        check_fields(manifest,next(v for v in recipe["datasets"] if v["dataset_id"]==case["dataset_id"]),obs)
        require(manifest["fit_sampling_seed"]==42 and manifest["sampling_seeds"]==list(dr.SAMPLING_SEEDS),
                "published sampling panel")
    all_days = sum((days[k] for k in ("train","validation","test")), [])
    require(all_days == sorted(set(all_days)) == schedule["dates"] and all(days.values())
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
    check_fields(read(window/"state_window_manifest.json"), dict(**days, dataset_id=case["dataset_id"],
                 schedule_sha256=schedule_sha, rates=[obs], physical_definition_version=version, sampling_seeds=seeds,
                 samples_per_day=count, output_steps=1, fit_sampling_seed=manifest["fit_sampling_seed"],
                 definition_sha256=manifest["definition_sha256"]), "window manifest")
    state = read(window/"state_normalization.json")
    extra = dr.all_sp_c_normalization_path(training, case["dataset_id"])
    ready = read(dr.all_sp_c_ready_path(training, case["dataset_id"]))
    binding = dict(dataset_id=case["dataset_id"], observation_key=obs, fit_split="train",
                   fit_sampling_seed=manifest["fit_sampling_seed"])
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
    check_fields(state, dict(**binding, physical_definition_version=version,
                 definition_sha256=manifest["definition_sha256"], training_days=days["train"],
                 target=shared_target["target"], target_source_sha256=sha(target),
                 schedule_sha256=schedule_sha), "state scaler")
    _, graph = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                            window_node_mapping=Path(package["node_mapping"]), expected_nodes=n,
                            direction=cfg["spatial_direction"])
    edges = graph["node_ids"]
    require(len(set(edges)) == n and all(isinstance(v,str) and v for v in edges), "road IDs")
    table, cube = groups(case, days["train"], edges, slots)
    if case["observation_key"] == "p5_p15":
        require(table["means"].count(0.) == 254 and np.array_equal(
            roads.flow_deciles(np.asarray(table["means"])),table["deciles"]), "zero roads or unstable ties")
    calendar = load_calendar()
    dates = {day: {k: int(calendar[day][k]) for k in ("dow","arranged_rest")} for day in all_days}
    require(all(v["dow"] == datetime.strptime(day, "%Y_%m_%d").weekday()
                and v["arranged_rest"] in (0,1) for day, v in dates.items()), "calendar mismatch")
    info = dict(days=days, counts=package["sample_counts"], history=history, windows=count,
                dataset_id=case["dataset_id"], manifest_sha=sha(spec["manifest_path"]),
                window_manifest_sha=sha(window/"state_window_manifest.json"),
                ready_sha=sha(dr.all_sp_c_ready_path(training, case["dataset_id"])),
                graph_nodes_sha=sha(Path(cfg["r_nodes"])), schedule_file_sha=sha(spec["dataset_root"]/"penetration_schedule.json"),
                schedule_sha=schedule_sha, version=version, definition_sha=manifest["definition_sha256"],
                node_sha=sha(shared/"node_mapping.csv"), graph_sha=graph["graph_sha256"], edges=edges,
                groups=table, calendar=dates, calendar_sha=calendar_sha256(), inputs=list(task.input_channels),
                outputs=list(task.output_channels), unit="vehicles/road/5min", target_mode=cfg["target_mode"],
                fit_seed=binding["fit_sampling_seed"], feature_version=ready["definition_version"],
                extra_sha=sha(extra), normalization_sha=package["state_normalization_sha256"], target_sha=sha(target),
                input_scaler=[v.tolist() for v in input_scaler(window, obs, task)],
                target_scaler=[v.tolist() for v in target_scaler(window, task)], files={})
    info["identities"] = {}
    info["sequences"] = {day: file_digest(shared/"sequence_targets_12step"/split/(day+".npz"))
                         for split, dates_in_split in days.items() for day in dates_in_split}
    scalar_hash = identifier({k:state[k] for k in ("input","target","definition_sha256")})
    for split in days:
        for key in panel(case,info,split):
            folder = directory(case,key)
            path = folder/"day_identity.json"
            if case["observation_key"] == "p5_p15":
                members = dr.sampled_vehicle_root(spec["sampling_root"],key["seed"])/obs/(key["date"]+".csv")
                require(file_digest(members)==read(path)["vehicle_list_sha256"], members)
            check_fields(read(path), dict(dataset_id=case["dataset_id"], split=split, sampling_seed=key["seed"],
                         date=key["date"], observation_key=obs, schedule_sha256=schedule_sha,
                         physical_definition_version=version, definition_sha256=info["definition_sha"],
                         scaler_sha256=scalar_hash, node_order_sha256=info["node_sha"]), path)
            info["identities"][key["name"]] = sha(path)
            info["files"][key["name"]] = fingerprints(folder)
    info["gwn"] = graph_supports(info)[1]
    require(shared_target["fit_split"] == "train" and sha(window/"node_mapping.csv") == info["node_sha"], "shared axes")
    info["train_sha"] = train_data_sha256(window, obs, task, days["train"])
    return info, cube


def verify_inputs(case, locked):
    """Rehash current upstream bytes before opening. Never decode any test window here."""
    current, _ = _inspect_inputs(case)
    original = {k:v for k,v in locked.items() if k not in ("training","validation_truth","fit_id","cache")}
    changed = [k for k in sorted(current.keys() | original.keys())
               if k not in current or k not in original or identifier(current[k]) != identifier(original[k])]
    require(not changed, f"{case['key']} input source changed before opening: {changed}")



def graph_supports(info):
    from reimplementation.graph_wavenet.graph import load_gwn_graph
    root = dr.xuancheng26_training_3s_root() / "graph"
    graph = load_gwn_graph(root / "dcrnn_weighted_adjacency.npy", pickle_path=root / "dcrnn_adj_mx.pkl",
                           expected_nodes=1406, node_ids=info["edges"], adjtype="doubletransition")
    w = graph["adjacency"]
    with np.load(root / "r_graph.npz", allow_pickle=False) as a:
        require(not np.allclose(w, w.T) and (w >= 0).all() and not np.any((w > 0) & (a["adjacency"] == 0)),
                "directed topology")
    for support, weights in zip(graph["supports"], (w, w.T), strict=True):
        sums = weights.sum(1, keepdims=True)
        require(np.allclose(support, weights / np.where(sums == 0, 1., sums), atol=1e-6), "transition")
    return graph["supports"], dict(sha256=graph["graph_sha256"], positive=int((w > 0).sum()),
                                    pickle=sha(root / "dcrnn_adj_mx.pkl"), direction="A[source,destination]",
                                    support_sha256=[digest(v) for v in graph["supports"]])


def cache_file(freq, split):
    root = scratch() / "cache" if split == "train" else product(split) / "targets"
    return root / f"{freq}_{split}.npz"


def build_cache(freq, info, split, access=None):
    """Verify all overlapping slots before retaining one copy of each raw day."""
    case = unit(freq)
    if split == "test":
        require_access(access, case, info)
    keys = list(panel(case, info, split))
    raw = np.empty((len(keys), 288, 1406, 6), "f4")
    y = np.empty((len(keys), 277, 1406, 4), "f4")
    truth = {}
    for index, key in enumerate(keys):
        day = key["date"]
        windows = observations(case, info, key, access)
        raw[index, :11], raw[index, 11:] = windows[0, :11], windows[:, -1]
        for t in range(12):
            require(np.array_equal(windows[:, t], raw[index, t:t+277]), (key, t))
        y[index] = targets(case, info, key, access)
        label = dr.xuancheng26_shared_root() / "sequence_targets_12step" / split / (day + ".npz")
        require(sha(label) == info["sequences"][day], label)
        with np.load(label, allow_pickle=False) as z:
            require(z["date"].item() == day and z["split"].item() == split and
                    z["edge_ids"].tolist() == info["edges"] and z["channels"].tolist() == info["outputs"]
                    and np.array_equal(y[index], z["full_raw"][11:]), key)
        h = digest(y[index])
        require(truth.setdefault(day, h) == h, key)
    path = cache_file(freq, split)
    axes = dict(edges=np.asarray(info["edges"]), slot=np.arange(11, 288), date=np.asarray([k["date"] for k in keys]),
                seed=np.asarray([k["seed"] for k in keys]), weekday=np.asarray([info["calendar"][k["date"]]["dow"]
                    for k in keys]), channels=np.asarray(info["inputs"]), states=np.asarray(info["outputs"]),
                split=np.asarray(split), dataset_id=np.asarray(case["dataset_id"]))
    if not path.exists():
        atomic_write_npz(path, raw=raw, Y=y, **axes)
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(z["raw"], raw) and np.array_equal(z["Y"], y)
                and all(np.array_equal(z[k], v) for k, v in axes.items()), path)
    return dict(sha256=sha(path), keys=keys, truth=truth, windows=len(keys)*277, points=len(keys)*277*1406)


def prepare(freq):
    case = unit(freq)
    info, cube = _inspect_inputs(case)
    info["cache"] = {s:build_cache(freq, info, s) for s in ("train", "validation")}
    with np.load(cache_file(freq, "train"), allow_pickle=False) as z:
        x, y = z["raw"][:, 11:, :, 0], z["Y"][..., 0]
    require(np.array_equal(y, cube[:, 11:]) and np.all(x <= y), case)
    rows = [dict(day=day, SX=float(x[i].sum(dtype="f8")), SY=float(y[i].sum(dtype="f8")),
                 points=y[i].size, X=digest(x[i]), Y=digest(y[i])) for i, day in enumerate(info["days"]["train"])]
    totals = {k:sum(row[k] for row in rows) for k in ("SX", "SY", "points")}
    require(totals["SY"] > 0 and 0 <= totals["SX"] <= totals["SY"] and totals["points"] == 5540 * 1406
            and info["cache"]["validation"]["points"] == 7789240, case)
    info["training"] = dict(**totals, rows=rows, seed=42)
    info["validation_truth"] = info["cache"]["validation"]["truth"]
    info["fit_id"] = identifier([info["dataset_id"], info["cache"], info["groups"],
                                 info["input_scaler"], info["target_scaler"], info["gwn"]])
    freeze(product("plan") / freq / "data.json", info)
    return info


def test_cache(freq, access):
    info = information(freq)
    require_access(access, unit(freq), info)
    path = product("test") / "targets" / (freq + ".json")
    if not path.exists():
        identity = build_cache(freq, info, "test", access)
        require(identity["points"] == 9736550, freq)
        freeze(path, identity)
    return read(path)


def load_cache(freq, info, split, access=None):
    if split == "test":
        require_access(access, unit(freq), info)
        meta = read(product("test") / "targets" / (freq + ".json"))
    else:
        meta = info["cache"][split]
    path = cache_file(freq, split)
    require(meta["keys"] == list(panel(unit(freq), info, split)) and file_digest(path) == meta["sha256"], path)
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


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
        require(by_dataset.setdefault(case["dataset_id"],common)==common, f"panel changed {key}")
        draw = (case["dataset_id"],identifier([d["X"] for d in info["training"]["rows"]]))
        require(draw not in seen, f"duplicate training observations {key}")
        seen.add(draw)
    require(len(seen)==4 and len(by_dataset)==4 and len(set(by_dataset.values()))==4,"draw matrix")
