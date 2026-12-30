"""CPU-only inventory, missing data production and independent acceptance of main6 inputs.

Run inventory first, then build with the same batch. This is the only pre-opening
code that decodes all splits. No model or selection routine consumes QC values.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import csv
import gzip
import hashlib
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from xml.parsers import expat

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import data_root as dr
import experiment_archive as ar
from experiment_archive import require, read, record, sha
import experiment_index as index
import task_runtime as rt
from MSTT.reconstruction import main6 as m, workspace
from MSTT.time_calendar import CALENDAR, load_calendar
import generate_r_level_full_flow as full
import generate_r_level_windows as windows
import independent_states as states
import prepare_all_sp_c as extra
import variable_penetration as variable
import vehicle_sampling as vehicles

CHANNELS = tuple(windows.CHANNELS)
GIB = 1 << 30


def fingerprint(path):
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    require(before.st_size and (before.st_size, before.st_mtime_ns, before.st_ino) ==
            (after.st_size, after.st_mtime_ns, after.st_ino), f"empty or changing input {path}")
    return dict(path=str(path), bytes=before.st_size, sha256=digest)


def fixed(row):
    return row["kind"] == "fixed"


def files(root, row, seed, split, day):
    ds, key = row["dataset_id"], row["observation_key"]
    sampling = root/"datasets"/ds/"sampling_seeds"
    base = dr.sampling_window_root(sampling, seed)/key/split/day
    partial = dr.sampling_partial_flow_root(sampling, seed)/key/day
    return dict(members=dr.sampled_vehicle_root(sampling, seed)/key/(day+".csv"),
                **{name:partial/(name+".csv") for name in CHANNELS},
                all=base/"all.npz", identity=base/"day_identity.json",
                daily=dr.traffic_observation_feature_path(root, ds, seed, key, day),
                six=base/"all_sp_c.npz")


def metadata(root, row):
    ds, key = row["dataset_id"], row["observation_key"]
    base = root/"datasets"/ds
    result = dict(state=base/"shared/state_normalization.json", manifest=base/"dataset_manifest.json",
                  validation=base/"shared/validation_summary.json", windows=base/"shared/state_window_manifest.json",
                  scaler=dr.all_sp_c_normalization_path(root, ds, key), ready=dr.all_sp_c_ready_path(root, ds, key))
    if not fixed(row):
        result["schedule"] = base/"penetration_schedule.json"
    return result


def shared(root):
    paths = [root/"shared"/n for n in ("split_manifest.json", "physical_definition.json",
             "node_mapping.csv", "target_normalization.json")]
    paths.extend([root/"graph/r_graph.npz", root/"graph/r_nodes.csv", m.network(), CALENDAR,
                  root/"dataset_metadata.json"])
    sampling = root/"datasets/fixed_uniform/sampling_seeds"
    paths.extend(sampling/n for n in ("vehicle_sampling_manifest_v2.json", "vehicle_sampling_validation_v2.json",
                                       "flow_generation_manifest_v2.json"))
    return {p.name:fingerprint(p) for p in paths}


def state_values(folder, edges):
    cube = np.stack([full.read_flow_csv(folder/(k+".csv"), edges) for k in CHANNELS], axis=-1)
    require(not cube[0, :, 2].any() and np.array_equal(cube[1:, :, 2], cube[:-1, :, 3]), folder)
    return cube, states.summarize_residual(cube[..., 3]-cube[..., 2]-cube[..., 0]+cube[..., 1])


def scale(table, names):
    return tuple(np.asarray([table[k][field] for k in names], dtype="f4") for field in ("mean", "std"))


def four(paths, day, partial, truth, state, key, repair):
    idx = np.arange(277, dtype="i4")
    x = partial[idx[:, None]+np.arange(12)[None, :]].astype("f4")
    y = truth[11:, None].astype("f4")
    mx, sx = scale(state["input"][key], CHANNELS)
    my, sy = scale(state["target"], CHANNELS)
    arrays = dict(window_start_slot=idx, target_slot=idx+11, day_index=np.full(277, windows.weekday_index(day), "i4"),
                  x_raw=x, x=(x-mx)/sx, y_raw=y, y=(y-my)/sy)
    path = paths["all"]
    if repair and not path.exists():
        windows.write_npz(path, arrays)
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as z:
        for field, a in arrays.items():
            value = z[field]
            require(value.dtype == a.dtype and np.array_equal(value, a) and np.isfinite(value).all(),
                    (path, field, value.shape, value.dtype, a.shape, a.dtype))
    return dict(x=list(x.shape), y=list(y.shape), truth=hashlib.sha256(y.tobytes()).hexdigest())


def independent_snapshot(path, lanes, arrivals):
    """Two complete bins with string IDs. Separate from both production FCD parsers."""
    active, readings = {}, {}
    stamp = -1

    class End(Exception):
        pass

    def start(tag, attrs):
        nonlocal stamp
        if tag == "timestep":
            stamp += 1
            require(stamp == float(attrs["time"]), path)
            if stamp == 600:
                raise End
        elif tag == "vehicle":
            vid = attrs["id"]
            node = lanes.get(attrs["lane"])
            old = active.get(vid)
            slot = stamp // 300
            points = readings.setdefault(vid, [])
            if old != node:
                if old is not None:
                    points.append((slot, old, 1, 1))
                if node is not None:
                    points.append((slot, node, 0, 1))
            active[vid] = node
            if node is None:
                return
            if stamp % 300 == 299:
                points.append((slot, node, 3, 1))
            speed = float(attrs["speed"])
            if math.isfinite(speed) and speed >= 0:
                points.append((slot, node, 4, speed))
                points.append((slot, node, 5, 1))

    parser = expat.ParserCreate()
    parser.StartElementHandler = start
    try:
        with gzip.open(path, "rb") as stream:
            parser.ParseFile(stream)
    except End:
        pass
    require(stamp == 600 and readings, path)
    for vid, node in active.items():
        end = arrivals.get(vid)
        if node is not None and end is not None and 0 <= end < 600:
            readings[vid].append((int(end//300), node, 1, 1))
    return readings


def check_fragment(readings, selected, counts, speeds, partial):
    cube = np.zeros((2, 1406, 6), dtype="f8")
    for vid, values in readings.items():
        if vid in selected:
            for slot, node, channel, value in values:
                cube[slot, node, channel] += value
    cube[1, :, 2] = cube[0, :, 3]
    n = cube[..., 5]
    v = np.divide(cube[..., 4]*3.6, n, out=np.zeros_like(n), where=n>0)
    require(np.array_equal(cube[..., :4], partial[:2]) and np.array_equal(n, counts[:2])
            and np.allclose(v, speeds[:2], atol=1e-5, rtol=0), "independent FCD fragment")
    return dict(seconds=[0, 600], snapshots=int(n.sum()), observed_bins=int((n>0).sum()))


def schedule(row):
    return variable.build_schedule(dataset_id=row["dataset_id"], mode=row["frequency"], p_min=.1, p_max=.3,
                                   segment_seconds=variable.SEGMENT_SECONDS[row["frequency"]],
                                   dates=m.DATES, schedule_seed=42, observation_key=row["observation_key"])


def check_six(paths, row, seed, day, edges, source, scaler, partial, selected, fragment, node_sha):
    key = row["observation_key"]
    group = dict(dataset_id=row["dataset_id"], date=day, key=key, sampling_seed=seed, node_order_sha256=node_sha,
                 members=str(paths["members"]), members_sha256=sha(paths["members"]))
    require(extra.daily_current(paths["daily"], group, edges=edges, source_fcd=source, node_sha=node_sha),
            paths["daily"])
    with np.load(paths["daily"], allow_pickle=False) as z:
        speed, count = (z[k] for k in extra.EXTRA_CHANNELS)
        require(np.all(speed >= 0) and count.sum() == z["used_record_count"].item()
                and z["physical_definition_version"].item() == states.PHYSICAL_VERSION, paths["daily"])
        proof = check_fragment(fragment, selected, count, speed, partial)
        moments = [windows._moment(a) for a in (speed, count)]
    require(extra.window_current(paths["six"], all_path=paths["all"], daily_path=paths["daily"],
                                 scaler=scaler, group=group), paths["six"])
    return proof, moments


def verify_day(task):
    root, fcd, dest, day, split, phase, settings = task
    out = dest/phase/(day+".json")
    require(root.stat().st_dev == ar.cpu_root().stat().st_dev, root)
    edges, lane_map, _ = full.load_network(m.network())
    edge_index = {e:i for i, e in enumerate(edges)}
    with (root/"shared/node_mapping.csv").open(encoding="utf-8") as handle:
        require([r["edge_id"] for r in csv.DictReader(handle)] == edges and len(edge_index)==1406, "edges")
    node_sha = sha(root/"shared/node_mapping.csv")
    samples = root/"datasets/fixed_uniform/sampling_seeds"
    vehicle_manifest = read(samples/"vehicle_sampling_manifest_v2.json")
    pins = {(r["rate"], r["sampling_seed"]):r for r in vehicle_manifest["records"] if r["date"] == day}
    trip = fcd/day/f"tripinfo_{day}.xml.gz"
    source = fcd/day/f"fcd_{day}.xml.gz"
    trip_hash = fingerprint(trip)
    require(trip_hash["sha256"] == next(r["sha256"] for r in vehicle_manifest["tripinfo_sources"]
            if Path(r["path"]).name == trip.name), trip)
    pop = variable.population_from_tripinfo(trip)
    require(not pop["conflicts"] and vehicles.load_eligible_ids(trip)==pop["ids"], day)
    require(all(isinstance(v, str) and v for v in pop["all_ids"]), "empty vehicle identity")
    total = len(pop["ids"])
    directory = root/"full_flow/r-level"/day
    truth, residual = state_values(directory, edges)
    proof = read(directory/"event_breakdown.json")
    require(proof["full_residual"] == residual and proof["definition_sha256"] == states.definition_sha256(), day)
    labels = root/"shared/sequence_targets_12step"/split/(day+".npz")
    with np.load(labels, allow_pickle=False) as z:
        require(np.array_equal(z["full_raw"], truth), labels)
    full_hash = {name:fingerprint(directory/(name+".csv")) for name in CHANNELS}
    data = dict(day=day, split=split, tripinfo=trip_hash, labels=fingerprint(labels),
                fcd=fingerprint(source), trip_counts=pop["counts"], full=full_hash, residual=residual,
                physical_proof=fingerprint(directory/"event_breakdown.json"), units=[])
    final = phase == "checked"
    if final:
        before = read(dest/"inventory"/(day+".json"))
        require(all(data[n] == before[n] for n in data if n != "units"), f"changed source {day}")
        fragment = independent_snapshot(source, {k:edge_index[v] for k,v in lane_map.items()}, full.load_arrivals(trip))
    shared_target = read(root/"shared/target_normalization.json")
    for seed in m.SEEDS:
        derived = vehicles.daily_seed(day, seed)
        permutation = vehicles.permute(pop["ids"], derived)
        lower = None
        for row in settings:
            ds, key = row["dataset_id"], row["observation_key"]
            paths = files(root, row, seed, split, day)
            for path in paths.values():
                require(path.resolve() == path and (not path.exists() or path.is_file()), path)
            unit = dict(setting=m.setting(row), dataset_id=ds, observation_key=key, sampling_seed=seed,
                        date=day, split=split, status="missing", files={}, eligible=total, all_vehicles=len(pop["all_ids"]),
                        daily_seed=str(derived))
            data["units"].append(unit)
            if not fixed(row) and not final and not any(p.exists() for p in paths.values()):
                unit["files"] = dict.fromkeys(paths)
                continue
            meta = metadata(root, row)
            if fixed(row):
                pin = pins[key, seed]
                p = dict(vehicles.RATES)[key]
                expected = permutation[:int(total*p)]
                if lower is not None:
                    require(lower <= set(expected), "fixed prefixes")
                lower = set(expected)
                unit["probability"] = p
                require(pin["eligible_vehicle_count"] == total and pin["sample_count"] == len(expected)
                        and int(pin["daily_seed"]) == derived and pin["split"] == split, pin)
                if phase == "repair" and not paths["members"].exists():
                    vehicles.write_ids(paths["members"], expected)
            else:
                plan = schedule(row)
                require(read(meta["schedule"]) == plan, ds)
                expected, segments = variable.sample_permutation(permutation, pop["depart"],
                    variable.segments_for_date(plan, day), segment_seconds=plan["segment_seconds"])
                unit["segments"] = segments
            if paths["members"].is_file():
                members = vehicles.read_ids(paths["members"])
                require(members == sorted(expected) and len(members) == len(set(members)), paths["members"])
                if fixed(row):
                    require(sha(paths["members"]) == pin["sha256"], paths["members"])
                unit["selected"] = len(members)
            have_flow = all(paths[k].is_file() for k in CHANNELS)
            if have_flow:
                partial, res = state_values(paths["inflow"].parent, edges)
                require(np.all(partial <= truth), paths)
                unit["residual"] = res
                if fixed(row):
                    group = next(r for r in proof["groups"] if r["name"] == f"fixed:{seed}:{key}")
                    require(group["residual"] == res, paths)
                if meta["state"].exists():
                    state = read(meta["state"])
                    require(state["target"] == shared_target["target"] and state["training_days"] == m.DAYS["train"]
                            and state["fit_sampling_seed"] == 42 and state["definition_sha256"] == states.definition_sha256(),
                            meta["state"])
                    unit["axes"] = four(paths, day, partial, truth, state, key, phase == "repair")
                    if final:
                        require(unit["axes"] and paths["members"].is_file(), paths)
                        unit["six"] = [277, 12, 1406, 6]
                        scaler = dict(read(meta["scaler"]), sha256=sha(meta["scaler"]))
                        unit["fragment"], ex = check_six(paths, row, seed, day, edges, source, scaler, partial,
                                                         set(expected), fragment, node_sha)
                        if seed == 42 and split == "train":
                            windows_idx = np.arange(277)[:, None]+np.arange(12)[None, :]
                            unit["fit"] = [windows._moment(partial[..., i][windows_idx]) for i in range(4)] + ex
                            unit["target_fit"] = [windows._moment(truth[11:, :, i]) for i in range(4)]
                        binding = dict(dataset_id=ds, observation_key=key, sampling_seed=seed, date=day, split=split,
                                       physical_definition_version=states.PHYSICAL_VERSION,
                                       definition_sha256=states.definition_sha256(), vehicle_list_sha256=sha(paths["members"]),
                                       node_order_sha256=node_sha, partial_csv_sha256={k:sha(paths[k]) for k in CHANNELS},
                                       scaler_sha256=ar.identifier({k:state[k] for k in ("input","target","definition_sha256")}))
                        if fixed(row):
                            binding.update(algorithm_version=vehicle_manifest["algorithm_version"],
                                           sampling_manifest_sha256=sha(samples/"vehicle_sampling_manifest_v2.json"),
                                           daily_seed=str(derived), target_source_sha256=sha(root/"shared/target_normalization.json"),
                                           source_all_sha256=sha(paths["all"]))
                            if not paths["identity"].exists():
                                record(paths["identity"], binding)
                        else:
                            binding["schedule_sha256"] = plan["schedule_sha256"]
                        current = read(paths["identity"])
                        require(all(current.get(k)==v for k,v in binding.items()), paths["identity"])
                        unit["status"] = "verified"
                    elif unit["axes"] and paths["members"].is_file():
                        unit["status"] = "four_verified"
            unit["files"] = {k:fingerprint(p) if p.is_file() else None for k,p in paths.items()}
            if final:
                require(unit["status"] == "verified" and all(unit["files"].values()), paths)
                previous = before["units"][len(data["units"])-1]
                require(all(not v or unit["files"][k] == v for k,v in previous["files"].items()), paths)
            elif unit["status"] == "missing" and any(unit["files"].values()):
                unit["status"] = "partial"
    require(len(data["units"]) == len(settings)*5, day)
    require(root.stat().st_dev == ar.cpu_root().stat().st_dev, root)
    record(out, data)
    return day

def days(root, fcd, dest, phase, settings, workers, dates=m.DATES):
    todo = [(root, fcd, dest, day, split, phase, settings) for split, dates_in_split in m.DAYS.items()
            for day in dates_in_split if day in dates]
    with ProcessPoolExecutor(max_workers=min(len(todo), workers)) as pool:
        futures = {pool.submit(verify_day, t): t[3] for t in todo}
        errors = []
        for f in as_completed(futures):
            try:
                print(phase, f.result(), flush=True)
            except Exception:
                failure = traceback.format_exc()
                record(dest/"conflicts"/f"{phase}_{futures[f]}_{time.time_ns()}.json",
                       dict(day=futures[f], error=failure))
                errors.append(failure)
        if errors:
            raise RuntimeError(f"{len(errors)} days failed, first error {errors[0]}")
    return [read(dest/phase/(t[3]+".json")) for t in todo]


def capacity(root, work, inventory, workers):
    # Estimate from a real same-format specimen, excluding all already present components.
    template = dict(dataset_id="variable_30min_p5_p35", observation_key="p5_p35")
    ref = files(root, template, 42, "train", m.DATES[0])
    sizes = {k:p.stat().st_size for k,p in ref.items()}
    new = Counter()
    for data in inventory:
        for unit in data["units"]:
            for name, size in sizes.items():
                if not unit["files"].get(name):
                    new[name] += size
            if unit["setting"].startswith("p10_p30") and not unit["files"].get("all"):
                new["singles"] += sum((ref["all"].parent/(n+".npz")).stat().st_size for n in CHANNELS)
    combined = sum(new.values()) + workers * (sizes["six"]+sizes["all"]) + 16*GIB
    points = 277 * 1406
    model = 768 << 20
    roles = 120 * (2*model + 4*45*(points*80+277*32))
    joint = 30 * (points*(20*448+25*304) + (128 << 20))
    remote = int(1.15*(combined+roles+joint+8*GIB))
    local = 20*GIB + 8*(model + 65*sizes["six"]) + 4*GIB
    result = dict(sample=sizes, missing=new, data_with_staging=combined, snapshots_and_native=roles,
                  joint=joint, workers=workers, quota="effective statvfs f_bavail and f_favail")
    for name, path, need in (("local", work, local), ("cpu2", root, remote)):
        st = os.statvfs(path)
        result[name] = dict(available=st.f_frsize*st.f_bavail, inodes=st.f_favail,
                            required=need, device=path.stat().st_dev)
        require(st.f_frsize*st.f_bavail > need and st.f_favail > 100000, result)
    return result


def event(batch, stage, scope, receipt=None, failure=None):
    item = index.event("audit", ["mstt_reconstruction", "data_v1", stage], batch)
    item.update(identity="mstt_reconstruction / data_v1 / "+stage, time=index.timestamp(),
                conditions="fixed_uniform p10、p20 · p10_p30 四频 · s42–46 · independent_fcd_v1 · AllSpC2All",
                runs="数据准备", scope=scope)
    if receipt:
        item["archive"] = receipt
    if failure:
        item["failure"] = failure
    index.update(item, commit=False)


def fit_checks(settings, checked, root):
    summary = {}
    for spec in settings:
        label = m.setting(spec)
        units = [u for d in checked for u in d["units"] if u["setting"] == label]
        require(len(units) == 145 and len({(u["sampling_seed"],u["date"]) for u in units}) == 145, label)
        eligible = [u for u in units if u.get("fit")]
        require([u["date"] for u in eligible] == m.DAYS["train"] and all(u["sampling_seed"]==42 for u in eligible),
                "fit scope")
        paths = metadata(root,spec)
        state, scaler = read(paths["state"]), read(paths["scaler"])
        require(state["dataset_status"] == "ready" and read(paths["manifest"])["dataset_status"] == "ready", label)
        tables = [*state["input"][spec["observation_key"]].items()]
        require(set(dict(tables)) == set(CHANNELS), label)
        fitted = {}
        for key, names, expected in (("fit", extra.ALL_SP_C_CHANNELS, {**dict(tables), **scaler["input"]}),
                                     ("target_fit", CHANNELS, state["target"])):
            for i, name in enumerate(names):
                totals = np.array([u[key][i] for u in eligible], dtype="f8").sum(0)
                mean, std = windows._mean_std(*totals)
                ref = expected[name]
                require(np.allclose([mean,std], [ref["mean"],ref["std"]], atol=1e-10, rtol=0), (label,key,name))
                fitted[key+"_"+name] = dict(mean=mean, std=std, cells=int(totals[2]))
        summary[label] = fitted
    return summary


def build(args, root, fcd, dest, settings, work):
    batch = args.batch
    initial = read(dest/"inventory.json")
    require(initial["shared"] == shared(root) and initial["settings"] == settings, "source changed")
    inventory = [read(dest/"inventory"/(d+".json")) for d in m.DATES]
    require(initial["digests"] == [ar.identifier(d) for d in inventory], "inventory changed")
    capacity(root, work, inventory, args.workers)
    variables = [s["dataset_id"] for s in settings if not fixed(s)]
    ids = ["fixed_uniform", *variables]
    common = ["--workers", str(args.workers), "--training-root", str(root), "--fcd-root", str(fcd),
              "--net-file", str(m.network())]
    require(not (ar.cpu_root()/".trafficflow-snapshots"/batch/"identity.json").exists(), "batch has started")
    for ds in variables:
        ds_dir = root/"datasets"/ds
        if not ds_dir.is_dir():
            continue
        require((ds_dir/"dataset_manifest.json").is_file() or
                set(p.name for p in ds_dir.iterdir()) <= {"penetration_schedule.json"}, ds_dir)
    missing = {u["date"] for d in inventory for u in d["units"] if u["setting"].startswith("fixed_")
               and u["status"] != "four_verified"}
    if missing:
        with ar.locked(root/"datasets/fixed_uniform/sampling_seeds/.multi_seed_v2.lock"):
            pair = settings[:2]
            repaired = days(root, fcd, dest, "repair", pair, args.workers, missing)
            for row in pair:
                for seed in m.SEEDS:
                    subset = [d["day"] for d in repaired for u in d["units"]
                              if u["setting"]==m.setting(row) and u["sampling_seed"]==seed
                              and any(not u["files"][k] for k in CHANNELS)]
                    if subset:
                        spec = dict(row, sampling_seeds=[seed], schedule_sha256=None)
                        require(not states.scan_selected(training_root=root, fcd_root=fcd, net_file=m.network(),
                                specs=[spec], dates=subset, workers=args.workers), "fixed partial repair")
            days(root, fcd, dest, "repair", pair, args.workers, missing)
    commands = {
        "states":[str(m.PRODUCTION/"generate_variable_penetration_datasets.py"), "--config", str(m.RANGE),
                  "--stage", "all", "--execute", "--preserve", *common],
        "features":[str(m.PRODUCTION/"prepare_all_sp_c.py"), "--dataset-ids", *ids, "--fixed-keys", "p10", "p20",
                    "--fcd-format", "gz", "--preserve", "--defer-ready", *common]}
    for stage, argv in commands.items():
        path = dest/(stage+".json")
        command = [sys.executable, "-B", "-u", *argv]
        if path.exists():
            previous = read(path)
            require(previous["command"]==command and previous["returncode"]==0 and
                    previous["log_sha256"]==sha(dest/previous["log"]), path)
        else:
            require(ar.cpu_root()==dr.data_root() and root.stat().st_dev==dest.stat().st_dev, root)
            started = time.time()
            log = dest/f"{stage}_{time.time_ns()}.log"
            print(" ".join(command), "log", log, flush=True)
            event(batch, stage, f"执行中，生产记录 {m.evidence(batch)}/{log.name}")
            with log.open("xb") as stream:
                result = subprocess.run(command, cwd=m.ROOT, stdout=stream, stderr=subprocess.STDOUT)
                os.fsync(stream.fileno())
            record(path if not result.returncode else log.with_suffix(".failed.json"),
                   dict(command=command, start=started, end=time.time(), code=index.head(), log=log.name,
                        log_sha256=sha(log), returncode=result.returncode))
            result.check_returncode()
        event(batch, stage, f"生产记录 {m.evidence(batch)}/{path.name}，待全量验收")
    specs = extra.resolve_dataset_specs(root, ids, ["p10", "p20"])
    with ExitStack() as locks:
        for path in sorted(metadata(root,r)["ready"] for r in settings):
            locks.enter_context(ar.locked(path.with_suffix(".lock")))
        for path in (root/"datasets/.variable_penetration.lock",root/"datasets/fixed_uniform/sampling_seeds/.multi_seed_v2.lock"):
            locks.enter_context(ar.locked(path))
        require(shared(root) == initial["shared"], "protected inputs changed")
        event(batch,"QC","核对 870 个种子日期单元和源快照")
        checked = days(root,fcd,dest,"checked",settings,args.workers)
        units = [u for d in checked for u in d["units"]]
        counts = Counter(u["split"] for u in units)
        require(counts == m.SPLITS and len(units) == 870 and all(
            len({u["axes"]["truth"] for u in d["units"]}) == 1 for d in checked), "coverage or shared truth")
        record(dest/"normalization.json", fit_checks(settings,checked,root))
        scalers = {}
        for spec in specs:
            token = (spec["dataset_id"], spec["observation_key"])
            path = dr.all_sp_c_normalization_path(root,*token)
            scalers[token] = dict(read(path), sha256=sha(path))
            extra.assert_scaler_matches_days(root, spec, m.DAYS["train"], scalers[token])
        require(len({v["sha256"] for v in scalers.values()})==6 and ar.cpu_root()==dr.data_root(), "scalers")
        extra.write_ready(root, m.DAYS, scalers, specs, preserve=True)
        tally, products, integrity = {}, {}, {}
        for row in settings:
            label = m.setting(row)
            originals = [u for d in inventory for u in d["units"] if u["setting"]==label]
            tally[label] = {}
            products[label] = {k:fingerprint(p) for k,p in metadata(root,row).items()}
            fields = dict(normalization_sha="state", extra_sha="scaler", ready_sha="ready",
                          manifest_sha="manifest", window_manifest_sha="windows")
            integrity[label] = dict(metadata={k:products[label][v]["sha256"] for k,v in fields.items()},
                days={f"{u['split']}_{u['sampling_seed']}_{u['date']}":
                      dict(all=u["files"]["all"]["sha256"], all_sp_c=u["files"]["six"]["sha256"],
                           identity=u["files"]["identity"]["sha256"]) for u in units if u["setting"] == label})
            marker = read(metadata(root,row)["ready"])
            require(marker["observation_key"]==row["observation_key"] and marker["daily_files"]==marker["window_files"]==145
                    and marker["normalization_sha256"]==products[label]["scaler"]["sha256"], label)
            for field in units[0]["files"]:
                reused = sum(bool(u["files"].get(field)) for u in originals)
                tally[label][field] = dict(reused=reused, generated=145-reused)
            for field in ("scaler","ready"):
                reused = int(bool(initial["metadata"][label][field]))
                tally[label][field] = dict(reused=reused, generated=1-reused)
        require(shared(root)==initial["shared"] and ar.cpu_root()==dr.output_root(), "source or mount changed")
        record(dest/"integrity.json", integrity)
        record(dest/"accepted.json", dict(settings=settings, units=len(units), splits=counts, batch=batch,
               root=str(root), code=index.head(), products=products, actions=tally, time=index.timestamp(),
               digests=[ar.identifier(d) for d in checked]))
    print("verified", counts, tally, flush=True)


def inventory_stage(args, root, fcd, dest, settings, work):
    batch = args.batch
    if not (dest/"inventory.json").exists():
        event(batch, "inventory", "逐日检查来源、现有名单、四态与六通道输入")
        frozen = shared(root)
        require(read(root/"shared/physical_definition.json") == states.definition_document(), "physical definition")
        split = read(root/"shared/split_manifest.json")
        require(all(split[k]==v for k,v in m.DAYS.items()) and split["target_mode"]=="last-observed-step", "split")
        calendar = load_calendar()
        require(all(int(calendar[d]["dow"])==windows.weekday_index(d) and int(calendar[d]["arranged_rest"]) in (0,1)
                    for d in m.DATES), "calendar")
        with np.load(root/"graph/r_graph.npz", allow_pickle=False) as g:
            require(g["edge_ids"].tolist() == full.load_network(m.network())[0], "graph vs network")
        existing = {m.setting(r):{k:fingerprint(p) if p.is_file() else None for k,p in metadata(root,r).items()}
                    for r in settings}
        rows = days(root,fcd,dest,"inventory",settings,args.workers)
        plan = capacity(root, work, rows, args.workers)
        require(shared(root)==frozen, "inventory source changed")
        record(dest/"inventory.json",dict(batch=batch, settings=settings, shared=frozen, metadata=existing,
               status=Counter(u["status"] for d in rows for u in d["units"]), space=plan,
               digests=[ar.identifier(d) for d in rows], time=index.timestamp()))
    data = read(dest/"inventory.json")
    print("inventory",data["status"],data["space"],flush=True)
    event(batch, "inventory", f"库存 {data['status']}，清单 {m.evidence(batch)}/inventory.json")


def run(args, work, root, dest):
    batch = args.batch
    settings = m.recipe()["settings"]
    fcd = dr.data_root()/"xuancheng26/simulation_data/fcd_data_3s"
    require(root.resolve()==root and fcd.resolve()==fcd and root.stat().st_dev==fcd.stat().st_dev==ar.cpu_root().stat().st_dev,
            "CPU2 input mount")
    source = m.sources()
    m.committed(source)
    binding = dict(batch=batch, stage="data_v1", sources=source)
    identity = dict(**binding, local=workspace.mount(work), remote=workspace.mount(root),
                    workspace=str(m.ROOT), lock=str(rt.gpu_lock_dir()), network=fingerprint(m.network()))
    marker = work/"owner.json"
    if marker.is_file():
        require(read(marker)==identity, "changed build or location")
    else:
        require(args.stage=="inventory" and not dest.exists(), "require fresh inventory")
        record(marker,identity)
    stamp = work/"data_receipt.json"
    if stamp.is_file():
        require(read(stamp)==m.receipt(batch), "existing data receipt changed")
        return
    if not (dest/"accepted.json").is_file():
        record(dest/"attempts"/(str(time.time_ns())+".json"),dict(**identity,code=index.head(),time=index.timestamp(),
               argv=sys.argv,python=sys.executable,pid=os.getpid(),stage_requested=args.stage))
        inventory_stage(args,root,fcd,dest,settings,work)
        if args.stage=="inventory":
            return
        build(args,root,fcd,dest,settings,work)
    receipt = ar.archive(dest,m.evidence(batch),binding)
    require(receipt == m.receipt(batch), "data receipt mismatch")
    event(batch,"QC","已逐项验收 6 × 5 × 29，训练、验证、测试分别 600、120、150 个单元",receipt=receipt)
    record(stamp,receipt)
    print("accepted",receipt,flush=True)


def retire(batch, work):
    from MSTT.reconstruction.transfer import private_tree, release_files
    cpu = ar.cpu_root()
    rel = m.evidence(batch).with_name("data_control_v1")
    path = ar.safe(cpu, Path(".trafficflow-snapshots")/batch/"data_cleanup.json")
    if not path.exists():
        require(read(work/"owner.json")["batch"]==batch and read(work/"data_receipt.json")==m.receipt(batch), work)
        members = private_tree(work)
        permitted = {"owner.json", "data_receipt.json", "prep.lock"}
        require(all(p in permitted or p.startswith("delivery/") or
                    (p.startswith("prep-") and p.endswith(".log")) or p.startswith("runtime/") for p in members), members)
        receipt = ar.archive(work,rel,dict(batch=batch,stage="data_control_v1"))
        require(ar.verify(receipt)==cpu/rel and private_tree(work)==members, work)
        record(path,dict(batch=batch,work=str(work),receipt=receipt,members=members))
    decision = read(path)
    require(decision["batch"]==batch and decision["work"]==str(work) and ar.verify(decision["receipt"])==cpu/rel, path)
    if work.exists():
        release_files(work,read(cpu/decision["receipt"]["receipt"])["files"],decision["members"])
    print("released",batch,decision["receipt"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("inventory","build","retire"))
    parser.add_argument("--batch",required=True)
    parser.add_argument("--scratch-root",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=29)
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    base = args.scratch_root
    work = ar.safe(base,batch+"-prep")
    cpu = ar.cpu_root()
    require(socket.gethostname().split(".")[0]=="gpu1" and index.ref()=="main" and base.name=="trafficflow-main_exp"
            and base.stat().st_uid==os.getuid() and workspace.mount(base)["kind"] not in ("tmpfs","nfs","nfs4")
            and workspace.mount(base)["target"]!="/" and cpu==dr.data_root()==dr.output_root()
            and cpu.is_relative_to("/mnt") and base.stat().st_dev!=cpu.stat().st_dev, "main6 environment")
    os.environ.update(MSTT_RECONSTRUCTION_WORK=str(work), TRAFFICFLOW_BATCH_ID=work.name)
    if args.stage=="retire":
        return retire(batch,work)
    require(rt.private_batch()==work and 1<=args.workers<=29, work)
    workspace.set_temp(work/"runtime")
    with (work/"prep.lock").open("a") as lock:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args,work,dr.xuancheng26_training_3s_root(),ar.safe(cpu,m.evidence(batch)))
        except Exception as exc:
            detail = traceback.format_exc()
            record(work/"delivery"/f"failure_{time.time_ns()}.json",dict(error=detail,code=index.head()))
            event(batch, f"failed_{time.time_ns()}", "保留现场，按同一数据身份恢复",failure=type(exc).__name__)
            raise


if __name__ == "__main__":
    main()
