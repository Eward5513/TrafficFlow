"""Chicago identities, paths, schedules and the public scene reader. No model imports."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import data_root as dr
from dataset.xuancheng26.model_prep.variable_penetration import (
    map_probability, schedule_sha256, stable_unit, validate_dataset_spec,
)
from experiment_archive import read, require, sha

STATES = "inflow outflow accumulation_start accumulation_end".split()
GROUPS = {"A": ["01", "06"], "B": ["02", "07"], "C": ["03", "08"], "E": ["05", "10"]}

CONFIG = read(Path(__file__).with_name("config.json"))
SEEDS = CONFIG["sampling_seeds"]
MODES = CONFIG["segments"]
SPLITS = {k: ["day_" + d for d in v] for k, v in CONFIG["splits"].items()}
SPLIT = {d: k for k, days in SPLITS.items() for d in days}
DAYS = sorted(SPLIT)
N = CONFIG["num_nodes"]
END = CONFIG["time_seconds"][1]
BINS = END // CONFIG["slot_seconds"]
H = CONFIG["history"]
W = BINS - H + 1
SLOTS = np.arange(BINS, dtype=np.int32)
START = np.arange(W, dtype=np.int32)
HISTORY = START[:, None] + np.arange(H, dtype=np.int32)
EXTRA = ["average_speed_raw", "speed_observation_count"]
KINDS = {**{k: [k] for k in STATES}, "all": STATES, "all_sp_c": STATES + EXTRA}
IDS = np.asarray([str(i) for i in range(N)])
PHYSICAL = dict(physical_definition_version=CONFIG["physical_definition_version"],
                source="SHRP2 L38 Chicago, USDOT 5js8-2ffg, AMS network.dat link block, zero based",
                channels=STATES, time_seconds=[0, END], slot_seconds=300, tick_seconds=6,
                units=["passages", "passages", "active passages", "active passages"],
                predicates=["a<=s<b", "a<=e<b", "s<a<=e", "s<b<=e"],
                feature_version=CONFIG["feature_version"], speed_unit="km/h",
                speed="sampled exits in [a,b), mean(3.6 * length_m / (6 * (e_tick-s_tick)))",
                count="completed sampled passages with positive finite length and positive duration",
                empty="speed and count both zero", calendar_known=False, day_index=-1, day_type=0)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


IDENTITY = dict(source=CONFIG["source"], training_root=CONFIG["training_root"],
                physical_definition_version=CONFIG["physical_definition_version"],
                definition_sha256=digest(PHYSICAL), config_sha256=digest(CONFIG),
                node_order_sha256=sha256("\n".join(IDS).encode()).hexdigest(),
                split_sha256=digest(SPLITS), time_seconds=[0, END], schema_version=CONFIG["schema_version"])


def schedule(mode, seconds, lo, hi):
    dataset = dr.variable_dataset_id(mode, lo, hi)
    key = validate_dataset_spec(dataset, mode, lo, hi, seconds)
    result = dict(**IDENTITY, dataset_id=dataset, kind="variable_" + mode, mode=mode,
                  observation_key=key, observation_keys=[key], p_min=lo, p_max=hi,
                  segment_seconds=seconds, schedule_seed=CONFIG["schedule_seed"],
                  sampling_seeds=SEEDS, fit_sampling_seed=CONFIG["fit_sampling_seed"],
                  algorithm_version=CONFIG["algorithm_version"], distribution="uniform_continuous")
    scenes = {}
    for day in DAYS:
        rows = []
        for j, a in enumerate(range(0, END, seconds)):
            u = stable_unit(result["algorithm_version"], result["schedule_seed"], mode, day, j)
            rows.append(dict(segment_index=j, start_second=a, end_second=min(END, a+seconds),
                             u=u, p=map_probability(u, lo, hi)))
        scenes[day] = rows
    body = dict(**result, scenes=scenes)
    result["schedule_sha256"] = schedule_sha256(body)
    return result, dict(**result, scenes=scenes)


PAIRS = [schedule(m, s, lo, hi) for lo, hi in CONFIG["ranges"] for m, s in MODES.items()]
SPECS = {x["dataset_id"]: x for x, _ in PAIRS}
SCHEDULES = {x["dataset_id"]: y for x, y in PAIRS}
UNITS = [(dataset, seed, day) for dataset in SPECS for seed in SEEDS for day in DAYS]


def plan():
    groups = {g: ["day_"+d for d in GROUPS[g]] for g in "ABCE"}
    require(SPLITS == dict(train=sorted(groups["A"]+groups["C"]), validation=groups["B"],
                           test=groups["E"]) and len(DAYS) == 8 and len(UNITS) == 480
            and SEEDS == list(range(42, 47)) and len(SPECS) == 12
            and CONFIG["fit_sampling_seed"] == CONFIG["schedule_seed"] == 42
            and (BINS, H, N, END) == (200, 12, 4805, 60000), CONFIG)
    for dataset, spec in SPECS.items():
        rows = SCHEDULES[dataset]["scenes"]
        n, tail = {"30min": (34, 10), "1h": (17, 40), "2h": (9, 40), "day": (1, 1000)}[spec["mode"]]
        require(all(len(r) == n and r[-1]["start_second"] == END - tail*60 for r in rows.values()), spec)
    return dict(config=CONFIG, identity=IDENTITY, datasets=SPECS, groups=groups,
                shared=["AMS graph", "split", "full_flow", "sequence_targets_12step", "target_normalization",
                        "inflow_statistics", "road_classes"],
                combinations=[[d, s] for d in SPECS for s in SEEDS], units=UNITS, files=list(KINDS),
                depends="source + shared + scene permutation + schedule -> observations -> train/42 fit -> windows",
                samples={k: len(v)*W*len(SEEDS)*len(SPECS) for k, v in SPLITS.items()})


def paths(root, dataset, seed, day):
    key = SPECS[dataset]["observation_key"]
    sampling = root / "datasets" / dataset / "sampling_seeds"
    base = dr.sampling_seed_root(sampling, seed)
    return (base/"sampled_vehicle"/key/(day+".csv"), base/"flow/partial_flow"/key/day,
            base/"model_prepared/traffic_observations"/key/(day+".npz"),
            dr.sampling_window_root(sampling, seed)/key/SPLIT[day]/day)


def links(root):
    for dataset in SPECS:
        base = root/"datasets"/dataset
        for name in ("split_manifest.json", "node_mapping.csv", "physical_definition.json",
                     "target_normalization.json", "sequence_targets_12step"):
            yield base/"shared"/name, root/"shared"/name
        for seed in SEEDS:
            s = dr.sampling_seed_root(base/"sampling_seeds", seed)
            yield s/"graph", root/"graph"
            for name in ("split_manifest.json", "state_normalization.json", "state_window_manifest.json",
                         "validation_summary.json", "node_mapping.csv", "target_normalization.json",
                         "physical_definition.json", "sequence_targets_12step"):
                yield s/"flow/window_data"/name, base/"shared"/name


def verify_links(root):
    found = {}
    for link, dest in links(root):
        require(link.is_symlink() and os.readlink(link) == os.path.relpath(dest, link.parent)
                and link.resolve(strict=True) == dest.resolve(strict=True)
                and dest.resolve().is_relative_to(root), link)
        found[str(link.relative_to(root))] = os.readlink(link)
    return found


def metadata(dataset, seed, day):
    spec = SPECS[dataset]
    return dict(**IDENTITY, dataset_id=dataset, observation_key=spec["observation_key"],
                schedule_sha256=spec["schedule_sha256"], sampling_seed=np.int16(seed),
                scene=day, date=day, split=SPLIT[day], calendar_known=False)


def time_index():
    return dict(day_index=np.full(W, -1, np.int32), day_type=np.zeros(W, np.int32),
                window_start_slot=START, target_slot=START+H-1, time_of_day=HISTORY,
                hour=HISTORY//12, relative_position=np.arange(H, dtype=np.int32))


def match(data, fields, label):
    for k, v in fields.items():
        require(k in data and np.array_equal(data[k], v), (label, k))


def read_scene(*, source, dataset_id, observation_key, sampling_seed, split, scene,
               input_type, target_type, indices=None):
    """Read one scene or selected windows, without constructing weekday features."""
    root = dr.shrp2_training_root()
    require(source == "shrp2" and root.resolve() == root, root)
    receipt = read(root/"verified.json")
    require(receipt["status"] == "ready" and receipt["identity"] == IDENTITY
            and receipt["manifest_sha256"] == sha(root/"manifest.json"), "unsealed package")
    require(dataset_id in SPECS and input_type in KINDS and target_type in STATES+["all"]
            and scene in DAYS and sampling_seed in SEEDS, "unsupported selection")
    manifest = read(root/"manifest.json")
    folder = paths(root, dataset_id, sampling_seed, scene)[3]
    base = root/"datasets"/dataset_id
    for path in (base/"dataset_manifest.json", base/"all_sp_c_ready.json", folder/(input_type+".npz"),
                 folder/(target_type+".npz")):
        info = manifest["files"][str(path.relative_to(root))]
        require(path.resolve() == path and path.stat().st_size == info["bytes"] and sha(path) == info["sha256"], path)
    return _load(root, dataset_id, observation_key, sampling_seed, split, scene, input_type, target_type, indices)


def _load(root, dataset, key, seed, split, day, inputs, targets, indices):
    spec = SPECS[dataset]
    require(key == spec["observation_key"] and seed in SEEDS and SPLIT[day] == split
            and inputs in KINDS and targets in STATES+["all"], (dataset, key, seed, day, split))
    base = root/"datasets"/dataset
    manifest = read(base/"dataset_manifest.json")
    require(all(manifest[k] == v for k, v in spec.items()) and manifest["dataset_status"] == "ready"
            and read(base/"penetration_schedule.json") == SCHEDULES[dataset], dataset)
    ready = read(base/"all_sp_c_ready.json")
    require(ready["status"] == "ready" and ready["definition_version"] == CONFIG["feature_version"]
            and ready["dataset_id"] == dataset and ready["observation_key"] == key, ready)
    folder = paths(root, dataset, seed, day)[3]
    shared = folder.parents[2]
    for name, actual, expected in (
        ("target", shared/"target_normalization.json", root/"shared/target_normalization.json"),
        ("split", shared/"split_manifest.json", root/"shared/split_manifest.json"),
        ("nodes", shared/"node_mapping.csv", root/"shared/node_mapping.csv"),
        ("state", shared/"state_normalization.json", base/"shared/state_normalization.json"),
        ("extra", base/"all_sp_c_normalization.json", base/"all_sp_c_normalization.json"),
        ("graph", shared.parents[1]/"graph/r_graph.npz", root/"graph/r_graph.npz"),
    ):
        require(actual.resolve(strict=True) == expected and sha(expected) == manifest["hashes"][name], actual)
    take = slice(None) if indices is None else np.atleast_1d(np.asarray(indices, dtype=np.intp))
    expected = dict(**metadata(dataset, seed, day), **time_index(),
                    state_scaler_sha256=manifest["hashes"]["state"], target_scaler_sha256=manifest["hashes"]["target"])
    result = {}
    for kind, prefix in ((inputs, "x"), (targets, "y")):
        path = folder/(kind+".npz")
        require(path.resolve() == path, path)
        with np.load(path, allow_pickle=False) as data:
            match(data, dict(**expected, channels=KINDS[kind]), path)
            if kind == "all_sp_c":
                match(data, dict(scaler_sha256=manifest["hashes"]["extra"],
                                 definition_version=CONFIG["feature_version"]), path)
            for k in (prefix, prefix+"_raw"):
                arr = data[k]
                require(arr.dtype == np.float32 and arr.shape == (W, H if prefix == "x" else 1, N, len(KINDS[kind])), k)
                result[k] = arr[take]
    result.update({k: v if k == "relative_position" else v[take] for k, v in time_index().items()})
    return result
