"""Frozen CPU2 batch contract and paths. No model or simulator entry points."""
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import data_root as dr
from MSTT.config import task_spec, ALL_SP_C_CHANNELS
from dataset.xuancheng26.model_prep import independent_states as physical

# The upstream schedule module imports its sibling by its standalone name.
sys.path.insert(0, str(Path(physical.__file__).parent))
import variable_penetration as variable
import vehicle_sampling as sampling
sys.path.pop(0)

BASE = "b7a5870a6decfba9b668a3b26db9ef9e5f284a65"
BRANCH = "exp/mstt-observation-model"
SOURCES = {
    "dongguan": dict(
        version="20261229T1254Z_R9_1532b3ae379d_6cb445c21b70", revision="R9",
        network="6cb445c21b7088c64a9e65bcec1ac2a0762da18e0b732c6c96efefda0ad727c6",
        manifest="e2cb951b6ed9d16abc328f48fc3321f982d9ad1798075327b5338ebe5a9fd8c6",
        receipt="164f4a84a12a02b8171c5b20944e830517c6aeb9be2680efccd3a10f90d11e2a",
        external_roads=1889, seen=656, inserted=7151778, arrived=7148721, running=3057,
        frames=1728000, empty_frames=0, records=1929966051, external=1829887375,
        internal=100078676, boundaries=5760, multiple_exits_extra=30953,
        trip_split=[5039484, 1055807, 1056487], weekday_pairs=[[10, 4], [2, 1], [2, 1]],
        selected=[715170, 1430348, 694043, 1366975, 1388098], units=[980, 210, 210]),
    "tartu": dict(
        version="20261228T2013Z_R8_full_R8_bb3daa9eaf_78e1a6ce88e4", revision="R8",
        network="78e1a6ce88e4070634939e99a6aa3e5ef0f680fb33755b821db0d2a7312f8b09",
        manifest="d56b29a6c6f79b41150d3b7ed0c93df80bd10a7d6b6daddc17a9947ef164eadb",
        receipt="b21bc70e15781ea55ebe953bd62da5d785a3673ee483485e9a01b14bf74435c1",
        external_roads=6133, seen=4208, inserted=908149, arrived=907295, running=854,
        frames=864000, empty_frames=43, records=423497660, external=372771959,
        internal=50725701, boundaries=2880, multiple_exits_extra=69227,
        trip_split=[569069, 178088, 160992], weekday_pairs=[[5, 1], [1, 1], [1, 1]],
        selected=[90811, 181626, 96407, 198417, 192821], units=[420, 140, 140]),
}
SPLITS = ("train", "validation", "test")
DATES = {
    city: {split: [f"2023_{month:02}_{i:02}" for i in days]
           for split, days in zip(SPLITS, parts, strict=True)}
    for city, month, parts in (
        ("dongguan", 3, (range(1, 15), [15, 16, 18], [17, 19, 20])),
        ("tartu", 6, ([1, 3, 5, 6, 7, 9], [10, 13], [11, 14])),
    )
}
SEEDS = dr.SAMPLING_SEEDS
CHANNELS = physical.CHANNELS
EXTRA = ALL_SP_C_CHANNELS[4:]
TASKS = {name: task_spec(name).baseline_leaf for name in ("AllSpC2All", "I2I")}
FILES = ("all", "inflow", "all_sp_c")
SPEED = "all_sp_c_raw_mean_v1"
SETTINGS = [("fixed_uniform", "p10", "fixed", .1, .1),
            ("fixed_uniform", "p20", "fixed", .2, .2)] + [
    (dr.variable_dataset_id(mode, lo, hi), dr.observation_key(lo, hi), mode, lo, hi)
    for lo, hi in ((.05, .15), (.05, .35), (.1, .3)) for mode in dr.VARIABLE_MODES]
GROUPS = [(i, s) for i in range(len(SETTINGS)) for s in SEEDS]
STAGES = ("network", "scan", "shared", "observations", "fit", "windows", "audit", "publish", "readback", "archive")
TOL = dict(raw_integer=0, normalized=0, speed_float32_atol=1e-5, fit_atol=1e-9,
           inverse_atol=2e-5, inverse_rtol=3e-7)
# Include every day, all groups and all roads. Empty frames and first witnessed
# special cases add their containing slots deterministically.
SPOTS = (0, 5, 6, 11, 12, 23, 24, 144, 287)


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def dates(city):
    return sorted(sum(DATES[city].values(), []))


def split_of(city, day):
    (split,) = [s for s, days in DATES[city].items() if day in days]
    return split


def weekday(day):
    return datetime.strptime(day, "%Y_%m_%d").weekday()


def schedule(city, i):
    ds, key, mode, lo, hi = SETTINGS[i]
    if mode == "fixed":
        return dict(dataset_id=ds, observation_key=key, probability=lo, mode=mode,
                    algorithm_version=physical.FIXED_SAMPLING_VERSION, schedule_seed=None)
    return variable.build_schedule(dataset_id=ds, mode=mode, p_min=lo, p_max=hi,
                                   segment_seconds=variable.SEGMENT_SECONDS[mode],
                                   dates=dates(city), schedule_seed=42, observation_key=key)


def spec(city):
    expected = SOURCES[city]
    require(len(GROUPS) == len(set(GROUPS)) == 70 and len({s[0] for s in SETTINGS}) == 13, city)
    require(TASKS == {"AllSpC2All": "in_all_sp_c__out_all", "I2I": "in_inflow__out_inflow"}, TASKS)
    require(len(set(dates(city))) == len(dates(city)), city)
    require([70 * len(DATES[city][s]) for s in SPLITS] == expected["units"], city)
    require([[sum((weekday(d) >= 5) == weekend for d in DATES[city][s]) for weekend in (0, 1)]
             for s in SPLITS] == expected["weekday_pairs"], city)
    units = [[SETTINGS[i][0], SETTINGS[i][1], seed, split_of(city, d), d] for d in dates(city)
             for i, seed in GROUPS]
    return dict(city=city, batch=batch(), generation="g01", branch=BRANCH, source=expected,
                dates=DATES[city], settings=SETTINGS, sampling_seeds=SEEDS, fit_sampling_seed=42,
                schedule_seed=42, tasks=TASKS, required_files=FILES, units=units,
                physical_windows=277 * len(dates(city)), windows_per_format=277 * len(units),
                windows_by_split=[n * 277 for n in expected["units"]], models=0,
                physical_definition_version=physical.PHYSICAL_VERSION,
                definition_sha256=physical.definition_sha256(), speed=SPEED,
                road_selection="train_inflow_positive_xml_order_v1", tolerances=TOL,
                spots=SPOTS, extra_slots="all empty frames and first special examples in each day",
                stages=STAGES, order="network, day scans, train axis, observations, fit, windows, "
                "independent audit, publish, final adapter, audit seal")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def batch():
    name = os.environ["TRAFFICFLOW_BATCH_ID"]
    require(re.fullmatch(r"\d{8}T\d{4,6}Z", name), name)
    return name


def work():
    return dr.tmp_root() / "trafficflow/tasks" / ("city-training-" + batch())


def source(city):
    return dr.data_root() / city / "simulation_data/versions" / SOURCES[city]["version"]


def official(city, audit=False):
    require(city in SOURCES, city)
    base = dr.data_root() / city
    return base / "audits/training_data" / batch() / "g01" if audit else base / "training_data"


def step(city, stage, key="city"):
    return work() / city / stage / key


def unit(day, g):
    return f"{day}-{g:02}"


def paths(root, city, day, g):
    i, seed = GROUPS[g]
    ds, key = SETTINGS[i][:2]
    base = root / "datasets" / ds / "sampling_seeds"
    return (dr.sampled_vehicle_root(base, seed) / key / f"{day}.csv",
            dr.sampling_partial_flow_root(base, seed) / key / day,
            dr.traffic_observation_feature_path(root, ds, seed, key, day),
            dr.sampling_window_root(base, seed) / key / split_of(city, day) / day)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def info(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}")
    part.write_bytes(encode(obj))
    os.replace(part, path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
