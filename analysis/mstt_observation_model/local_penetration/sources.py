"""Identify published inputs. Never enter a generator, vehicle list or window tensor."""
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

import data_root as paths
from .common import FREQ, N, SEEDS, STATES, require, sha

PREP = Path(__file__).resolve().parents[3] / "dataset/xuancheng26/model_prep"
# The generator modules use sibling imports.
sys.path.insert(0, str(PREP))
from independent_states import definition_document, definition_sha256, residual, summarize_residual
from variable_penetration import (ALGORITHM_VERSION, SCHEMA_VERSION, schedule_sha256,
                                  segments_for_date, stable_unit, map_probability, validate_dates)
from vehicle_sampling import daily_seed
sys.path.pop(0)


def expect(obj, label, **expected):
    for name, value in expected.items():
        require(obj.get(name) == value, f"{label}: {name}={obj.get(name)!r}, expected {value!r}")


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Inventory:
    def __init__(self):
        self.root = paths.xuancheng26_training_3s_root()
        self.files = {}
        self.optional = {}
        self.inodes = set()

    def present(self, path):
        key = str(path.relative_to(self.root))
        self.optional[key] = path.exists()
        require(path.exists() or not path.is_symlink(), f"broken link {path}")
        return self.optional[key]

    def add(self, path, **identity):
        key = str(path.relative_to(self.root))
        before = stamp(path)
        digest = sha(path)
        require(before == stamp(path) and before[2] > 0, f"changed or empty {path}")
        if identity.get("kind") in ("partial", "full"):
            inode = tuple(before[:2])
            require(inode not in self.inodes, f"reused state file {key}")
            self.inodes.add(inode)
        self.files[key] = dict(size=before[2], sha256=digest, stamp=before, **identity)
        return digest

    def json(self, path):
        self.add(path)
        return json.loads(self.checked_bytes(path).decode("utf-8"))

    def checked_bytes(self, path):
        raw = path.read_bytes()
        record = self.files[str(path.relative_to(self.root))]
        require(hashlib.sha256(raw).hexdigest() == record["sha256"], f"source changed {path}")
        return raw

    def verify(self):
        for name, row in self.files.items():
            path = self.root / name
            require(stamp(path) == row["stamp"] and sha(path) == row["sha256"]
                    and stamp(path) == row["stamp"], f"source changed {name}")
        for name, present in self.optional.items():
            require((self.root / name).exists() == present, f"presence changed {name}")


def vehicle_groups(doc, dataset, schedules, populations):
    dates = sorted(schedules)
    require(doc["complete_dataset"] is True and sorted(doc["dates"]) == dates
            and sorted(row["date"] for row in doc["rows"]) == dates, dataset)
    evidence = {}
    for row in doc["rows"]:
        date = row["date"]
        label = f"{dataset}/{date}"
        require(row["ok"] and row["eligible_count"] == populations.setdefault(date, row["eligible_count"])
                == row["trip_counts"]["within_day"], label)
        groups = [g for g in row["groups"] if g["dataset_id"] == dataset]
        require(sorted(g["sampling_seed"] for g in groups) == list(SEEDS)
                and len({g["sha256"] for g in groups}) == 5, f"vehicle seed coverage {label}")
        totals = None
        for g in groups:
            seed = g["sampling_seed"]
            expect(g, label, algorithm_version=ALGORITHM_VERSION, derived_seed=daily_seed(date, seed))
            counts = []
            require(len(g["segments"]) == len(schedules[date]), label)
            for s, seg in zip(g["segments"], schedules[date]):
                n = s["eligible_count"]
                require(type(n) is int and n >= 0, label)
                take = math.floor(n * seg["p"])
                expect(s, f"{label}/{seed}/{seg['segment_index']}", target_p=seg["p"],
                       selected_count=take, realized_ratio=take/n if n else None,
                       **{k: seg[k] for k in ("segment_index", "start_s", "end_s")})
                counts.append(n)
            require(sum(counts) == row["eligible_count"] and (totals is None or totals == counts)
                    and sum(s["selected_count"] for s in g["segments"]) == g["selected_count"], label)
            totals = counts
            evidence[f"{date}/{seed}"] = dict(vehicle_list_sha256=g["sha256"], eligible=counts,
                                               selected_by_segment=[s["selected_count"] for s in g["segments"]],
                                               selected=g["selected_count"])
    return evidence


def schedule(inv, root, f, dates, populations):
    seconds = FREQ[f]
    dataset = f"variable_{f}_p5_p15"
    folder = root / "datasets" / dataset
    manifest = inv.json(folder / "dataset_manifest.json")
    doc = inv.json(folder / "penetration_schedule.json")
    resolved = paths.resolve_xuancheng_dataset(dataset_id=dataset)
    digest = schedule_sha256(doc)
    common = dict(dataset_id=dataset, mode=f, p_min=.05, p_max=.15, segment_seconds=seconds,
                  schedule_seed=42, algorithm_version=ALGORITHM_VERSION,
                  distribution="uniform_continuous", schedule_sha256=digest)
    expect(manifest, dataset, **common, kind=f"variable_{f}", observation_keys=["p5_p15"],
           sampling_seeds=list(SEEDS), fit_sampling_seed=42, schema_version=SCHEMA_VERSION,
           sampling_algorithm_version=ALGORITHM_VERSION, dataset_status="ready",
           physical_definition_version="independent_fcd_v1", definition_sha256=definition_sha256())
    if "dates" in manifest:
        require(sorted(manifest["dates"]) == dates, dataset)
    expect(doc, dataset, **common, observation_key="p5_p15", day_seconds=86400, dates=dates)
    expect(resolved, dataset, schedule_sha256=digest, observation_keys=("p5_p15",))
    require(resolved["sampling_root"] == folder / "sampling_seeds"
            and len(doc["segments"]) == len(dates) * (86400 // seconds), dataset)
    segments = {date: segments_for_date(doc, date) for date in dates}
    for date, rows in segments.items():
        for i, seg in enumerate(rows):
            u = stable_unit(ALGORITHM_VERSION, 42, f, date, i)
            expect(seg, f"{dataset}/{date}/{i}", start_s=i*seconds, end_s=(i+1)*seconds,
                   segment_index=i, u=u, p=map_probability(u, .05, .15))
    stage = folder / "audit/stage_vehicles.json"
    evidence = vehicle_groups(inv.json(stage), dataset, segments, populations) if inv.present(stage) else {}
    return resolved["sampling_root"], manifest, segments, evidence


def matrices(directory, edges, inv):
    arrays = []
    for name in STATES:
        path = directory / f"{name}.csv"
        with io.StringIO(inv.checked_bytes(path).decode("utf-8")) as stream:
            header = next(csv.reader(stream))
            columns = {edge: i for i, edge in enumerate(header[2:])}
            require(header[:2] == ["time_bin", "start_time"] and len(header) == N + 2
                    and columns.keys() == set(edges), f"columns {path}")
            raw = np.loadtxt(stream, delimiter=",", dtype=np.float64, comments=None)
        require(raw.shape == (288, N + 2) and np.array_equal(raw[:, 0], np.arange(288))
                and np.array_equal(raw[:, 1], np.arange(288)*300), f"time axis {path}")
        values = raw[:, 2:][:, [columns[e] for e in edges]]
        require(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 2**31-1
                and np.array_equal(values, np.rint(values)), f"counts {path}")
        arrays.append(values.astype(np.int32))
    inflow, outflow, start, end = arrays
    require(not start[0].any() and np.array_equal(start[1:], end[:-1]), f"snapshots {directory}")
    return np.stack(arrays), summarize_residual(residual(start, end, inflow, outflow))


def inventory(tick):
    inv = Inventory()
    root = inv.root
    shared = root / "shared"
    split = inv.json(shared / "split_manifest.json")
    expect(split, "split", n_his=12, samples_per_day=277, num_nodes=N,
           output_steps=1, target_mode="last-observed-step")
    splits = {k: split[k] for k in ("train", "validation", "test")}
    dates = sorted(validate_dates(sum(splits.values(), [])))
    require(list(map(len, splits.values())) == [20, 4, 5], "split sizes")
    physical = inv.json(shared / "physical_definition.json")
    expect(physical, "physical", **definition_document())
    if "definition_sha256" in physical:
        expect(physical, "physical", definition_sha256=definition_sha256())
    mapping = shared / "node_mapping.csv"
    node_sha = inv.add(mapping)
    with io.StringIO(inv.checked_bytes(mapping).decode("utf-8")) as handle:
        edges = [r["edge_id"] for r in csv.DictReader(handle)]
    graph = root / "graph/r_graph.npz"
    inv.add(graph)
    with np.load(graph, allow_pickle=False) as z:
        require(len(edges) == len(set(edges)) == N and all(edges) and z["num_nodes"].item() == N
                and z["edge_ids"].tolist() == edges, "graph/node order")
    split_of = {d: k for k, days in splits.items() for d in days}
    full, residuals, manifests, segments, vehicles, populations = {}, {}, {}, {}, {}, {}
    for date in dates:
        base = root / "full_flow/r-level" / date
        for name in STATES:
            inv.add(base / f"{name}.csv", kind="full", date=date, state=name)
        full[date], residuals[date] = matrices(base, edges, inv)
        full[date].flags.writeable = False
        target = shared / "sequence_targets_12step" / split_of[date] / f"{date}.npz"
        if inv.present(target):
            inv.add(target, kind="full_raw", date=date)
            with np.load(target, allow_pickle=False) as z:
                require(np.array_equal(z["full_raw"], full[date].transpose(1, 2, 0)), str(target))
        tick()
    tasks = {}
    for f in FREQ:
        sampling, m, segments[f], evidence = schedule(inv, root, f, dates, populations)
        manifests[f], vehicles[f] = m, evidence
        for date in dates:
            folders, digests, members = [], set(), set()
            for seed in SEEDS:
                folder = paths.sampling_partial_flow_root(sampling, seed) / "p5_p15" / date
                folders.append(folder)
                hashes = {k: inv.add(folder / f"{k}.csv", kind="partial", dataset_id=m["dataset_id"],
                                     date=date, state=k, seed=seed) for k in STATES}
                digests.add(tuple(hashes.values()))
                identity = (paths.sampling_window_root(sampling, seed) / "p5_p15" /
                            split_of[date] / date / "day_identity.json")
                if inv.present(identity):
                    obj = inv.json(identity)
                    expect(obj, identity, date=date, sampling_seed=seed, split=split_of[date],
                           dataset_id=m["dataset_id"], observation_key="p5_p15", node_order_sha256=node_sha,
                           physical_definition_version="independent_fcd_v1", definition_sha256=definition_sha256(),
                           schedule_sha256=m["schedule_sha256"])
                    if "partial_csv_sha256" in obj:
                        expect(obj, identity, partial_csv_sha256=hashes)
                    inv.files[str(identity.relative_to(root))]["csv_link"] = "partial_csv_sha256" in obj
                    if evidence:
                        expect(obj, identity, vehicle_list_sha256=evidence[f"{date}/{seed}"]["vehicle_list_sha256"])
                    require(obj["vehicle_list_sha256"] not in members, f"seed reuse {identity}")
                    members.add(obj["vehicle_list_sha256"])
            require(len(digests) == 5, f"duplicate four-state source {f}/{date}")
            tasks[f"{f}_{date}"] = (f, date, folders)
            tick()
    for kind, count in (("full", 116), ("partial", 2320)):
        require(sum(r.get("kind") == kind for r in inv.files.values()) == count, kind)
    require(len(tasks) == 116, "task coverage")
    return inv, full, tasks, dict(dates=dates, splits=splits, edges=edges, full_residuals=residuals,
                                  manifests=manifests, segments=segments, vehicles=vehicles,
                                  sources=inv.files, optional=inv.optional)
