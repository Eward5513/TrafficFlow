"""One immutable, checked daily view per city, dataset, seed, split, date and task pair."""
import csv
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from dataset.city_training.contract import SEEDS, SOURCES, TASKS, dates, split_of, weekday, info
from dataset.city_training.reader import resolve, task_arrays
from dataset.city_training.windows import verify_arrays
from experiment_archive import identifier, read, record, require, sha, locked
from reimplementation.common.utils.atomic_io import atomic_write_npz
from .protocol import (DATES, WIDE, windows, AUDITS, DIGEST, FREQ, GEN, KEY, N, PHYSICAL, RELEASE, SPEED, UPPER, WINDOWS,
                       cache, package, work)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(None)
def inventory(city, audit=False):
    base = package(city, audit)
    seal = read(base/"receipt.json")
    value = (AUDITS if audit else DIGEST)[city]
    require(sha(base/"manifest.json") == value == seal["sha256"] and seal["city"] == city
            and seal["generation"] == GEN and seal["batch"] == RELEASE and seal["status"] == "verified"
            and seal["host"] == "cpu2" and seal["path"] == str(base.relative_to(package(city).parents[1])), base)
    doc = read(base/"manifest.json")
    ident = doc["identity"]
    require(doc["kind"] == seal["kind"] == ("audit" if audit else "training_data")
            and ident["city"] == city and ident["batch"] == RELEASE and ident["dates"] == DATES[city]
            and ident["physical_definition_version"] == PHYSICAL and ident["speed"] == SPEED
            and ident["source"] == SOURCES[city] and ident["schedule_seed"] == ident["fit_sampling_seed"] == 42
            and seal["files"] == len(doc["files"]) and seal["bytes"] == sum(x["bytes"] for x in doc["files"].values()),
            base)
    return doc["files"]


def verified(city, path, audit=False):
    base = package(city, audit)
    path = Path(path)
    name = str(path.relative_to(base))
    require(path.resolve(strict=True).is_relative_to(base), path)
    expected = inventory(city, audit)[name]
    if path.is_symlink():
        require(str(path.readlink()) == expected["symlink"], name)
        return verified(city, path.resolve(), audit)
    require(info(path) == expected, path)
    return path


@lru_cache(None)
def city_meta(city):
    root = package(city)
    if city == "shrp2":
        from . import chicago
        meta = chicago.verify_metadata()
        hashes = next(iter(meta["datasets"].values()))["hashes"]
        return dict(identity=dict(meta["identity"], split_sha256=hashes["split"]), ids=chicago.p.IDS.tolist(),
                    calendar={d:dict(day_index=-1,day_type=0,calendar_known=False) for d in chicago.p.DAYS},
                    graph_sha256=hashes["graph"], target_sha256=hashes["target"])
    shared = root/"shared"
    for name in ("identity.json", "calendar.json", "node_mapping.csv", "split_manifest.json",
                 "units.csv", "units.json", "target_normalization.json", *[k+".json" for k in TASKS]):
        verified(city, shared/name)
    identity = read(shared/"identity.json")
    split = read(shared/"split_manifest.json")
    calendar = read(shared/"calendar.json")
    source = SOURCES[city]
    require(identity["batch"] == RELEASE and identity["city"] == city and identity["network_sha256"] == source["network"]
            and identity["source_version"] == source["version"] and identity["source_receipt_sha256"] == source["receipt"]
            and identity["physical_definition_version"] == PHYSICAL and split["num_nodes"] == N[city]
            and split["city"] == city and split["target_mode"] == "last-observed-step"
            and (split["n_his"],split["output_steps"],split["samples_per_day"]) == (12,1,277), city)
    for k, days in DATES[city].items():
        require(split[k] == days and split["actual_sample_counts"][k] == len(days)*WINDOWS, k)
    require(sorted(calendar) == dates(city) and len(set(dates(city))) == len(dates(city)), city)
    for day,clock in calendar.items():
        require(clock["date"] == day and clock["day_index"] == weekday(day)
                and clock["day_type"] == int(weekday(day) >= 5) and clock["split"] == split_of(city, day), day)
    for task,leaf in TASKS.items():
        doc = read(shared/(task+".json"))
        require(doc["identity"] == identity and doc["task"] == task and doc["leaf"] == leaf
                and doc["units_sha256"] == sha(shared/"units.json"), task)
    nodes = rows(shared/"node_mapping.csv")
    ids = [r["edge_id"] for r in nodes]
    graph = root/"graph"
    require([int(r["node_index"]) for r in nodes] == list(range(N[city]))
            and len(set(ids)) == N[city] and [r["edge_id"] for r in rows(verified(city, graph/"r_nodes.csv"))] == ids,
            "node order")
    with np.load(verified(city, graph/"r_graph.npz")) as data:
        adj = data["adjacency"]
        require(data["city"] == city and data["network_sha256"] == source["network"]
                and data["edge_ids"].tolist() == ids and adj.shape == (N[city],)*2
                and not adj.trace() and adj.sum() == {"dongguan":1061,"tartu":11233}[city], graph)
    target = read(shared/"target_normalization.json")
    require(target["city"] == city and target["fit_split"] == "train"
            and target["training_days"] == split["train"] and target["slots"] == [11,287], "target fit")
    return dict(identity=identity, ids=ids, calendar=calendar, graph_sha256=sha(graph/"r_graph.npz"),
                target_sha256=sha(shared/"target_normalization.json"))


@lru_cache(None)
def dataset(city, ds, freq):
    meta = city_meta(city)
    root = package(city)
    base = root/"datasets"/ds
    for name in ("dataset_manifest.json","all_sp_c_ready.json","penetration_schedule.json",
                 "shared/state_normalization.json","shared/state_window_manifest.json","all_sp_c_normalization.json"):
        verified(city, base/name)
    schedule = read(base/"penetration_schedule.json")
    require(schedule["dates"] == dates(city) and schedule["mode"] == freq and schedule["dataset_id"] == ds
            and schedule["schedule_seed"] == 42 and schedule["observation_key"] == KEY
            and (schedule["p_min"],schedule["p_max"]) == (.05,UPPER), ds)
    length = 86400//FREQ[freq]
    require([(r["date"],r["start_s"],r["end_s"]) for r in schedule["segments"]] ==
            [(d,i,i+length) for d in dates(city) for i in range(0,86400,length)]
            and all(.05 <= r["p"] <= UPPER for r in schedule["segments"]), ds)
    state = read(base/"shared/state_normalization.json")
    extra = read(base/"all_sp_c_normalization.json")
    for doc in (state,extra):
        require(doc["city"] == city and doc["dataset_id"] == ds and doc["fit_sampling_seed"] == 42
                and doc["training_days"] == DATES[city]["train"] and doc["fit_split"] == "train"
                and doc["observation_keys"] == [KEY] and doc["schedule_sha256"] == schedule["schedule_sha256"], ds)
    require(extra["definition_version"] == SPEED and state["target_source_sha256"] == meta["target_sha256"]
            and state["target"] == read(root/"shared/target_normalization.json")["target"], ds)
    matched = [r for r in rows(root/"shared/units.csv") if r["dataset_id"] == ds and r["observation_key"] == KEY]
    catalog = [r for r in read(root/"shared/units.json") if r["dataset_id"] == ds and r["observation_key"] == KEY]
    require(matched == [{k:str(v) for k,v in r.items()} for r in catalog],"unit catalog mismatch")
    units = {(int(r["sampling_seed"]),r["date"]): r for r in matched}
    require(len(matched) == len(units) and set(units) == {(s,d) for s in SEEDS for d in dates(city)}, ds)
    return units, schedule["schedule_sha256"]


def extract(job, split, seed, day):
    city,ds,freq = job["city"],job["dataset_id"],job["frequency"]
    if city == "shrp2":
        from . import chicago
        return chicago.extract(job, split, seed, day)
    root = package(city)
    units,schedule = dataset(city,ds,freq)
    unit = units[seed,day]
    ctx = resolve(city,ds,KEY,seed,split,day,root=root)
    folder = ctx["folder"]
    require(unit["city"] == city and unit["split"] == split and unit["samples"] == "277"
            and int(unit["group"]) == ctx["g"] and ctx["n"] == N[city] and folder == root/unit["folder"]
            and ctx["vehicle"] == root/unit["vehicles"] and ctx["feature"] == root/unit["features"]
            and ctx["partial"] == root/unit["partial"], unit)
    for name in ("state_window_manifest.json","validation_summary.json","node_mapping.csv",
                 "split_manifest.json","state_normalization.json"):
        verified(city, folder.parents[2]/name)
    vehicle = sha(verified(city, ctx["vehicle"]))
    for name in ("all","inflow","all_sp_c"):
        verified(city, folder/(name+".npz"))
    files = {}
    six = task_arrays(ctx,"AllSpC2All",files)
    one = task_arrays(ctx,"I2I",files)
    require(all(v["vehicle_list_sha256"] == vehicle for v in files.values()), (city,ds,day,seed))
    raw = np.concatenate((six["x_raw"][0,:11],six["x_raw"][:,-1]))
    x = np.concatenate((six["x"][0,:11],six["x"][:,-1]))
    with np.load(verified(city, ctx["feature"])) as features:
        require(features["vehicle_list_sha256"] == vehicle and features["definition_version"] == SPEED
                and features["edge_ids"].tolist() == city_meta(city)["ids"]
                and np.array_equal(raw[...,4],features["average_speed_raw"])
                and np.array_equal(raw[...,5],features["speed_observation_count"]), day)
    with np.load(verified(city, root/f"shared/sequence_targets_12step/{split}/{day}.npz")) as truth:
        y = truth["full_raw"]
        require(truth["edge_ids"].tolist() == city_meta(city)["ids"]
                and truth["date"] == day and truth["city"] == city,day)
    integer = y.astype(np.int64)
    require(np.array_equal(integer,y) and not (integer[...,3]-integer[...,2]-integer[...,0]+integer[...,1]).any(), day)
    inv = verify_arrays(six,raw,y,(ctx["sx"],ctx["sy"]),day,6,4)
    for k in ("day_index","target_slot","window_start_slot"):
        require(np.array_equal(six[k],one[k]),k)
    for k in ("x","x_raw","y","y_raw"):
        for i in range(0,WINDOWS,32):
            require(np.array_equal(six[k][i:i+32,...,:1],one[k][i:i+32]),(day,k,i))
    # Every window was checked above, including both sides of each schedule boundary.
    step = 288//FREQ[freq]
    meta = dict(**ctx["metadata"], schedule_sha256=schedule, tasks=TASKS, vehicle_sha256=vehicle,
                inverse_max=inv, starts=[0,138,276], targets=[11,149,287], boundaries=list(range(step,288,step)),
                windows=WINDOWS, input_digest=digest(one["x"]), target_digest=digest(one["y_raw"]),
                pairing_max=0, label_residual=0, calendar=ctx["calendar"])
    return dict(x=x,x_raw=raw,y=six["y"][:,0],y_raw=six["y_raw"][:,0]), meta


def scaling(job):
    root = package(job["city"])
    if job["city"] == "shrp2":
        from . import chicago
        h = job["hashes"]
        require(chicago.verify_metadata()["datasets"][job["dataset_id"]]["hashes"] == h, job["run_id"])
        return (*chicago.scales(root/"datasets"/job["dataset_id"], KEY),
                dict(state_scaler_sha256=h["state"], target_scaler_sha256=h["target"], scaler_sha256=h["extra"]))
    from dataset.city_training.windows import scales
    result = scales(root, job["dataset_id"], KEY)
    require(not WIDE or result[2] == job["hashes"], job["run_id"])
    return result


def day_unit(job, split, seed, day, *, create=False):
    if split == "test":
        require((work(job)/"test_open.json").is_file(), "test gate")
        if WIDE:
            d = work(job)
            reload = read(d/"validation_reload.json")
            require(reload["passed"] and reload["strict"] and reload["selection_sha256"] == sha(d/"selection.json")
                    and read(d/"selection.json")["seal"]["run_id"] == job["run_id"]
                    and read(d/"test_open.json")["validation"] == sha(d/"validation_reload.json")
                    and read(d/"test_open.json")["schedule_sha256"] == job["test_schedule_sha256"], d)
            if job["test_schedule_seed"] != 42:
                from . import span
                return span.read_day(job, seed, day)
    base = cache(job)/"AllSpC2All_I2I"/split/str(seed)
    marker = base/(day+".json")
    path = base/(day+".npz")
    if create and not marker.exists():
        with locked(base/(day+".lock")):
            if not marker.exists():
                arrays, meta = extract(job,split,seed,day)
                if WIDE:
                    meta["grid"] = {k:digest(v) for k,v in arrays.items()}
                atomic_write_npz(path, **arrays)
                record(marker, dict(identity=meta, file=info(path), package=job["package_sha256"]))
    evidence = read(marker)
    meta = evidence["identity"]
    require(evidence["package"] == job["package_sha256"] and info(path) == evidence["file"]
            and (meta["city"], meta["dataset_id"],meta["observation_key"], meta["split"],meta["sampling_seed"],
                 meta["date"],meta["tasks"]) == (job["city"], job["dataset_id"], KEY, split,seed,day,TASKS), path)
    if WIDE:
        require(meta["schedule_sha256"] == job["schedule_sha256"] and meta["windows"] == windows(job["city"]), path)
    return path,meta


def read_arrays(job, split, seed, day, create=False):
    source, meta = day_unit(job, split, seed, day, create=create)
    if isinstance(source, dict):
        arrays = source
    else:
        with np.load(source) as a:
            arrays = {k:a[k] for k in ("x","x_raw","y","y_raw")}
        if WIDE:
            require({k:digest(v) for k,v in arrays.items()} == meta["grid"], source)
    if WIDE:
        require(digest(arrays["y_raw"][...,0]) == meta["target_digest"]
                and digest(np.lib.stride_tricks.sliding_window_view(arrays["x"][...,0],12,axis=0).transpose(0,2,1))
                == meta["input_digest"], (day,seed))
    return arrays,meta


def prepare(job):
    city = job["city"]
    if city == "shrp2":
        city_meta(city)
    else:
        dataset(city,job["dataset_id"],job["frequency"])
    data = {}
    for split,seeds in (("train",[42]),("validation",SEEDS)):
        for s in seeds:
            for day in DATES[city][split]:
                path,meta = day_unit(job,split,s,day,create=True)
                data[str(path.relative_to(cache(job)))] = meta
            print(city, job["frequency"], split, s, "checked", len(data), flush=True)
    record(cache(job)/"ready.json",dict(package=job["package_sha256"], days=data, digest=identifier(data)))


class Windows:
    """Keep original slots per day in RAM. Slices expose the exact checked NPZ values."""
    def __init__(self, job, split, seed):
        import torch
        self.city = job["city"]
        self.days = DATES[self.city][split]
        self.width = windows(self.city)
        self.arrays, self.evidence = [], []
        self.seed = seed
        for day in self.days:
            a,meta = read_arrays(job,split,seed,day,create=split=="test")
            self.evidence.append(meta)
            self.arrays.append({k:torch.from_numpy(np.ascontiguousarray(
                    a[k][...,:len(job["input_channels"] if k.startswith("x") else job["target_channels"])]))
                    for k in ("x","x_raw","y","y_raw")})

    def __len__(self):
        return self.width * len(self.days)

    def __getitem__(self,index):
        day,start = divmod(int(index), self.width)
        clock = self.evidence[day]["calendar"]
        end = start+11
        a = self.arrays[day]
        extra = dict(shrp2_slots=np.arange(start,end+1,dtype=np.int32)) if self.city == "shrp2" else {}
        return dict(**extra, x=a["x"][start:end+1], x_raw=a["x_raw"][start:end+1],
                    y=a["y"][start:start+1], y_raw=a["y_raw"][start:start+1],
                    sample_index=int(index), window_start_slot=start, target_slot=end,
                    day_index=clock["day_index"], day_type=clock["day_type"], date_index=day)
