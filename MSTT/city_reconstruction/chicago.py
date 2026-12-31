"""Read the sealed scenes once. Validate every stored window before caching its shared slots."""
import csv
from hashlib import sha256
import os
from functools import lru_cache

import numpy as np

import data_root as dr
from dataset.SHRP2.training import package as p
from dataset.city_training.contract import info as entry, TASKS
from dataset.SHRP2.training.windows import LAYOUT, raw_day, scales, sequence
from experiment_archive import read, require, sha
from .protocol import KEY, FREQ

DATA = "4f0bfff56bfa30761e6a861d681f45687b15d5c0c9fb2b3a3800d2d15cbbdcb7"
QC = "16e5a38d2a2a55cd084a4e0bf26456af2a8a8b652504ac2143a79e9d00cda79b"
SESSION = "ab48ea6d785dd529f03be9b49dfa229a615dd48f66f322d2ab29d30026d5beca"
N, H, W = p.N, p.H, p.W


def digest(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def exact(actual, expected, label):
    require(actual.shape == expected.shape, (label, actual.shape, expected.shape))
    if not np.array_equal(actual, expected):
        first = np.unravel_index((actual != expected).argmax(), actual.shape)
        raise ValueError(f"{label} first={first} max_abs={np.abs(actual-expected).max()}")


@lru_cache(None)
def verify_metadata():
    root = dr.shrp2_training_root()
    receipt = read(root/"verified.json")
    require(sha(root/"manifest.json") == receipt["manifest_sha256"] == DATA and
            receipt["batch"] == "chicago_1000_v1" and receipt["generation"] == "g01"
            and receipt["status"] == "ready" and receipt["identity"] == p.IDENTITY
            and all(receipt[k] for k in ("four_state", "all_sp_c", "shared")), receipt)
    manifest = read(root/"manifest.json")
    files = manifest["files"]
    require(manifest["identity"] == p.IDENTITY and len(files) == receipt["files"]
            and sum(v["bytes"] for v in files.values()) == receipt["bytes"], DATA)
    qc = dr.output_root()/"shrp2/audits/training_data/chicago_1000_v1"
    main = qc/"receipts/g01"
    for folder, verified, h in ((qc/"products/report/all/g01", main, QC),
                                (main/"session", main/"session", SESSION)):
        ref = read(verified/"verified.json")
        index = folder/"manifest.json"
        require(ref["verified"] and sha(index) == h and ref["manifest"] == entry(index)
                and ref["code"] == receipt["code"], folder)
        members = read(index)["files"]
        require(len(members) == ref["files"] and sum(v["bytes"] for v in members.values()) == ref["bytes"], index)
    ref = read(main/"verified.json")
    require(ref["qc"] == "complete" and ref["package_receipt"] == entry(root/"verified.json"), main)
    p.plan()
    require(p.SPLITS == dict(train=["day_01","day_03","day_06","day_08"],
                             validation=["day_02","day_07"], test=["day_05","day_10"]), p.SPLITS)

    def verify(path):
        item = files[str(path.relative_to(root))]
        require(path.resolve() == path and entry(path) == item, path)
        return item["sha256"]

    shared = root/"shared"
    common = {k: verify(path) for k, path in dict(nodes=shared/"node_mapping.csv",
              graph=root/"graph/r_graph.npz", split=shared/"split_manifest.json",
              target=shared/"target_normalization.json").items()}
    verify(shared/"physical_definition.json")
    require(read(shared/"physical_definition.json") == dict(**p.PHYSICAL, definition_sha256=p.IDENTITY["definition_sha256"]),
            shared)
    p.match(read(shared/"split_manifest.json"), LAYOUT, "split")
    with (shared/"node_mapping.csv").open(encoding="utf-8") as f:
        roads = list(csv.DictReader(f))
    require([r["edge_id"] for r in roads] == p.IDS.tolist(), "AMS order")
    with np.load(root/"graph/r_graph.npz", allow_pickle=False) as g:
        p.match(g, dict(edge_ids=p.IDS, num_nodes=N, num_graph_edges=16255,
                        upnode=[r["from_junction"] for r in roads], downnode=[r["to_junction"] for r in roads]), "AMS")
        a = g["adjacency"]
        require(a.shape == (N, N) and a.sum() == 16255 and not a.diagonal().any(), "graph")
    datasets = {}
    for freq in FREQ:
        ds = f"variable_{freq}_{KEY}"
        base = root/"datasets"/ds
        for path in ("dataset_manifest.json", "all_sp_c_ready.json", "penetration_schedule.json",
                     "shared/state_window_manifest.json", "shared/validation_summary.json"):
            verify(base/path)
        meta = read(base/"dataset_manifest.json")
        status = read(base/"shared/validation_summary.json")
        aux = read(base/"all_sp_c_ready.json")
        hashes = dict(**common, state=verify(base/"shared/state_normalization.json"),
                      extra=verify(base/"all_sp_c_normalization.json"))
        for obj in (meta, status, aux, read(base/"shared/state_window_manifest.json")):
            p.match(obj, p.SPECS[ds], ds)
        require(meta["dataset_status"] == status["dataset_status"] == aux["status"] == "ready"
                and status["overall_validation_passed"] and meta["hashes"] == hashes == status["hashes"]
                and aux["normalization_sha256"] == hashes["extra"]
                and aux["definition_version"] == "shrp2_completed_speed_v1"
                and meta["algorithm_version"] == "shrp2_chicago_variable_v1"
                and read(base/"penetration_schedule.json") == p.SCHEDULES[ds], ds)
        scales(base, KEY)
        for link, dest in p.links(root):
            if link.is_relative_to(base):
                require(link.is_symlink() and link.resolve(strict=True) == dest.resolve(strict=True)
                        and os.readlink(link) == os.path.relpath(dest, link.parent)
                        == manifest["links"][str(link.relative_to(root))], link)
        datasets[ds] = dict(hashes=hashes, schedule=meta["schedule_sha256"])
    return dict(data=DATA, qc=QC, session=SESSION, receipt=sha(root/"verified.json"),
                identity=p.IDENTITY, datasets=datasets, splits=p.SPLITS)


@lru_cache(None)
def manifest_files():
    return read(dr.shrp2_training_root()/"manifest.json")["files"]


def verify_scene(cfg, seed, split, day):
    ds, kind = cfg["dataset_id"], cfg["input_type"]
    target_kind = cfg["target_type"]
    require((kind, target_kind) in {("inflow","inflow"), ("all","all"), ("all_sp_c","all")}, cfg["task"])
    root = dr.shrp2_training_root()
    files = manifest_files()
    members, raw, feature, folder = p.paths(root, ds, seed, day)
    label = sequence(root, day)
    refs = {}
    for path in dict.fromkeys([members, feature, label, *(raw/(name+".csv") for name in p.STATES),
                               folder/(target_kind+".npz"), folder/(kind+".npz")]):
        key = str(path.relative_to(root))
        require(path.resolve() == path and entry(path) == files[key], path)
        refs[key] = files[key]["sha256"]
    stored = p.read_scene(source=cfg["source"], dataset_id=ds, observation_key=KEY, sampling_seed=seed,
                          split=split, scene=day, input_type=kind, target_type=target_kind)
    p.match(stored, p.time_index(), day)
    with np.load(folder/(kind+".npz"), allow_pickle=False) as z:
        p.match(z, dict(edge_ids=p.IDS, vehicle_list_sha256=sha(members)), day)
        if kind == "all_sp_c":
            p.match(z, dict(source_all_sha256=sha(folder/"all.npz"), daily_feature_sha256=sha(feature)), day)
    with np.load(label, allow_pickle=False) as z:
        p.match(z, dict(edge_ids=p.IDS, channels=p.STATES, scene=day, split=split, day_index=-1,
                        day_type=0, calendar_known=False, time_bin=p.SLOTS, hour=p.SLOTS//12), label)
        target = z["full_raw"][11:, None]
    observed = raw_day(root, ds, seed, day)
    for cube in (observed, target):
        require(np.isfinite(cube).all() and not (cube[...,3]-cube[...,2]-cube[...,0]+cube[...,1]).any(), day)
    missing = observed[...,5] == 0
    require(missing.any() and (observed[...,4][missing] == 0).all(), day)
    width = len(p.KINDS[kind])
    outputs = len(p.KINDS[target_kind])
    xpar, ypar = scales(root/"datasets"/ds, KEY)
    cache = {k: stored[k] for k in p.time_index()}
    checks = {}
    for k, cube, params, count in (("x", observed, xpar, width), ("y", target, ypar, outputs)):
        ref = cube[..., :count]
        mean, std = (v[:count] for v in params)
        require(mean.shape == std.shape == (count,) and (std > 0).all(), (day,k))
        normalized = ((ref-mean)/std).astype(np.float32)
        diff = np.abs(normalized*std+mean-ref)
        require((diff <= 2e-6+2e-7*abs(ref)).all(), (day, k, diff.max()))
        checks[k+"_inverse_max"] = float(diff.max())
        for field, values in ((k, normalized), (k+"_raw", ref)):
            tensor = stored[field]
            if k == "x":
                # Keep the exact common storage of overlapping windows after checking every occurrence.
                grid = np.concatenate((tensor[0,:11], tensor[:,-1]))
                exact(grid, values[...,:width], (day, seed, field))
                for start in range(0, W, 12):
                    steps = p.HISTORY[start:start+12]
                    exact(tensor[start:start+12], grid[steps], (day, seed, field, start))
                cache[field] = grid
                checks[field+"_common"] = digest(grid[...,:4])
            else:
                exact(tensor, values, (day, seed, field))
                cache[field] = tensor
            checks[field] = digest(cache[field])
    checks.update(first_difference=None, max_abs=0, windows=W, points=W*N, references=refs,
                  missing_speed=int(missing.sum()), missing_example=list(map(int,np.unravel_index(missing.argmax(),missing.shape))),
                  slots=stored["target_slot"][[0,94,188]].tolist(), conservation_max=0,
                  boundaries=[r["start_second"]//300 for r in p.SCHEDULES[ds]["scenes"][day]],
                  time_sha256=digest(stored["time_of_day"]))
    return cache, checks


@lru_cache(None)
def audit_files():
    from .protocol import package
    path = package("shrp2", True)/"manifest.json"
    require(sha(path) == QC, path)
    return read(path)["files"]


def audit_file(name):
    from .protocol import package
    path = package("shrp2", True)/name
    require(path.resolve() == path and entry(path) == audit_files()[name], path)
    return path


def sampling(ds, seed, day):
    from dataset.xuancheng26.model_prep.vehicle_sampling import daily_seed
    doc = read(audit_file(f"stages/draw/{seed}-{day}.json"))["statistics"]
    stats = doc["datasets"][ds]
    schedule = p.SCHEDULES[ds]
    require(doc["day"] == day and doc["seed"] == seed and doc["daily_seed"] == daily_seed(day,seed)
            and doc["reproduced"] and doc["nesting"] and stats["schedule_sha256"] == schedule["schedule_sha256"],
            (seed,day))
    for row, reference in zip(stats["segments"], schedule["scenes"][day], strict=True):
        require(all(row[k] == v for k,v in reference.items()) and len(row["prefix_sha256"]) == 64
                and row["selected"] == int(row["eligible"]*row["p"]), row)
    require(all(sum(r[k] for r in stats["segments"]) == stats[k] for k in ("eligible","selected")), ds)
    return stats, doc["permutation_sha256"]


def extract(job, split, seed, day):
    ds = job["dataset_id"]
    stats, permutation = sampling(ds, seed, day)
    main, ref = verify_scene(dict(job,input_type="all_sp_c",target_type="all"),seed,split,day)
    one, ref_one = verify_scene(dict(job,input_type="inflow",target_type="inflow"),seed,split,day)
    for k in (*p.time_index(), "x", "x_raw", "y", "y_raw"):
        exact(main[k][..., :1] if main[k].ndim == 4 or k in ("x","x_raw") else main[k], one[k], (day,k))
    path = p.paths(dr.shrp2_training_root(),ds,seed,day)[0]
    key = str(path.relative_to(dr.shrp2_training_root()))
    vehicle = ref["references"][key]
    audit = read(audit_file(f"stages/observe/{ds}-{seed}-{day}.json"))
    require(vehicle == ref_one["references"][key] == audit["files"]["candidate/"+key]["sha256"], key)
    with path.open(encoding="utf-8") as f:
        ids = [r["vehicle_id"] for r in csv.DictReader(f)]
    require(ids == sorted(set(ids)) and len(ids) == stats["selected"], day)
    meta = dict(city="shrp2", dataset_id=ds, observation_key=KEY, split=split, sampling_seed=seed,
                date=day, tasks=TASKS, windows=W, schedule_sha256=stats["schedule_sha256"], vehicle_sha256=vehicle,
                permutation_sha256=permutation, calendar=dict(day_index=-1,day_type=0,calendar_known=False),
                input_digest=digest(one["x"][p.HISTORY]), target_digest=digest(one["y_raw"]),
                pairing_max=0, label_residual=0, six=ref, one=ref_one, hashes=job["hashes"])
    return dict(x=main["x"],x_raw=main["x_raw"],y=main["y"][:,0],y_raw=main["y_raw"][:,0]), meta
