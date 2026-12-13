"""Read-only acceptance shared by initial sealing, resume and report reconstruction."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from MSTT.time_calendar import load_calendar
from .capture import edit_paths, prediction_subset
from .identity import verify_sources
from .protocol import DAYS, PERIODS, RULES, SEEDS, digest, read, require, roster, verified
from .scores import verify_references
from .statistics import check_sampling, strata


ROAD = (12, 4, 1406, 24)
SLOT = (12, 4, 8, 24)
TRACE = {"P": (8, 96), "Z": (12, 8, 96), "Q1": SLOT, "K1": ROAD, "V1": ROAD, "U": SLOT,
         "Q2": ROAD, "K2": SLOT, "V2": SLOT, "J": ROAD, "C": (12, 4, 8, 1406), "B": (12, 4, 1406, 8),
         "directions": (12, 4, 8, 96), **{k: (12, 1406, 96) for k in ("H", "residual", "update")}}
PRED = (2, 1406, 4)
ANCHOR = ("C", "B", "U", "K2", "V2", "directions", "Q1", "J", "update")


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def check_rows(base, identity):
    """Reconstruct legal targets from the locked dates, independently of captured rows."""
    calendar = load_calendar()
    dataset = identity["job"]["dataset_id"]
    rows = identity["rows"]
    expected, labels = [], {}
    for split, count in DAYS.items():
        days = identity["package"]["days"][split]
        require(len(set(days)) == len(days) == count, f"{base} {split} date coverage")
        for seed in ((42,) if split == "train" else SEEDS):
            directory = Path(identity["sources"][f"{split}_{seed}"])
            root = Path(read(directory / "manifest.json")["data_root"])
            require(days == read(root / "split_manifest.json")[split], f"{directory} split mismatch")
            maps = {k: np.load(directory / f"{k}.npy", mmap_mode="r") for k in ("x", "x_raw", "y_raw")}
            for day_index, day in enumerate(days):
                cal = calendar[day]
                for period, (first, stop, anchor) in PERIODS.items():
                    target = min(range(first + 11, stop), key=lambda t: (abs(t - anchor), t))
                    i = day_index * 277 + target - 11
                    uid = f"{dataset}_{split}_{day}_{target}_{seed}"
                    label = fingerprint(maps["y_raw"][i])
                    require(label == labels.setdefault((day, target), label), f"{uid} cross-seed label")
                    with np.load(base / f"arrays/native/{uid}.npz") as native:
                        require(np.array_equal(native["observed"], maps["x_raw"][i, -1]), f"{uid} observed input")
                    expected.append(dict(uid=uid, date=day, period=period, split=split, seed=seed, row=i,
                                         start=target-11, target=target, calendar=cal, day_type=int(cal["arranged_rest"]),
                                         anchor=day_index == 0 and seed == 42, label=label,
                                         x=fingerprint(maps["x"][i]), x_raw=fingerprint(maps["x_raw"][i])))
    require(len(rows) == len(expected) == len({r["uid"] for r in rows}) == 195, f"{base} UID coverage")
    for row, wanted in zip(rows, expected):
        require(row == wanted, f"{base} expected {wanted}, got {row}")
    uids = {r["uid"] for r in rows}
    anchors = {r["uid"] for r in rows if r["anchor"]}
    edits = {r["uid"] for r in rows if r["split"] != "train"}
    receipts = uids | {"edit_" + u for u in edits} | {"parameters", "benchmark", "references"}
    require(len(anchors) == 9 and len(edits) == 135, f"{base} anchor/edit coverage")
    for name, keys, ext in (("cache", uids, "npz"), ("arrays/native", uids, "npz"),
                            ("arrays/anchors", anchors, "npz"), ("arrays/interventions", edits, "npz"),
                            ("arrays/windows", uids, "npz"), ("arrays/descriptive", uids, "npz"),
                            ("manifests/operations", edits, "json"), ("receipts", receipts, "json")):
        actual = {p.stem for p in (base / name).glob(f"*.{ext}")}
        require(actual == keys, f"{base}/{name}: missing {keys-actual}, unexpected {actual-keys}")


def check_qc(qc, names, uid):
    for name in names:
        check = qc[name]
        require(check["passed"] is True and 0 <= check["mae"] <= check["max"] < np.inf
                and (check["relative"] is None or 0 <= check["relative"] < np.inf), f"{uid} failed QC {name}")


def close(actual, expected, scope):
    require(actual.shape == expected.shape and np.allclose(actual.astype(float), expected.astype(float),
            atol=RULES["physical_atol"], rtol=RULES["rtol"]), f"{scope} prediction mismatch")


def check_native(base, row, official):
    uid = row["uid"]
    record = read(base / f"receipts/{uid}.json")
    anchor = row["anchor"]
    require(record["full"] == len(official) + 3 * anchor and record["suffix"] == 1 + 2 * anchor
            and record["schema"] == {k: list(shape) for k, shape in TRACE.items()}, f"{uid} native receipt")
    checks = ["identity", "readout", "stage1", "stage2", "update", "output_sum"]
    if anchor:
        checks.extend(("norm_Q1", "norm_K1", "norm_Q2", "norm_K2", "permutation", "unaffected_history",
                       "hook_last", "hook_all", "self_P", "self_C", "self_B", "self_Z"))
    if row["split"] != "train":
        checks.extend("official_" + role for role in official)
    check_qc(record["qc"], checks, uid)
    with np.load(base / f"cache/{uid}.npz") as a:
        trace = dict(a)
    require(trace.keys() == TRACE.keys(), f"{uid} cache fields")
    for key, shape in TRACE.items():
        x = trace[key]
        require(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(), f"{uid} invalid {key}")
        if key in ("C", "B"):
            require(0 <= record["qc"]["row_error"][key] <= RULES["probability_atol"]
                    and x.min() >= 0 and x.max() <= 1
                    and np.max(abs(x.sum(-1, dtype=float)-1)) <= RULES["probability_atol"], f"{uid} {key} mass")
    if anchor:
        with np.load(base / f"arrays/anchors/{uid}.npz") as a:
            require(set(a.files) == set(ANCHOR) and all(np.array_equal(a[k], trace[k]) for k in ANCHOR),
                    f"{uid} anchor differs from cache")
    with np.load(base / f"arrays/native/{uid}.npz") as a:
        native = dict(a)
    shapes = dict(P=TRACE["P"], Z=TRACE["Z"], y=(1406, 4), observed=(1406, 6), **{k: PRED for k in official})
    require(native.keys() == shapes.keys() and fingerprint(native["y"]) == row["label"]
            and all(np.array_equal(native[k], trace[k]) for k in ("P", "Z")), f"{uid} native binding")
    for key, shape in shapes.items():
        require(native[key].shape == shape and np.isfinite(native[key]).all(), f"{uid} invalid native {key}")
    if row["split"] != "train":
        for role, predictions in official.items():
            close(native[role], predictions[uid], f"{uid} {role}")
    return native, {k: fingerprint(trace[k]) for k in ("P", "C", "B", "Z", "J", "update", "Q2", "K2", "V1", "V2")}


def check_edit(base, row, native, fingerprints, upstream, links, specs):
    uid = row["uid"]
    paths = edit_paths(base, uid)
    require(verified(base, "edit_" + uid, upstream, paths), f"{uid} edit receipt missing")
    record = read(base / f"receipts/edit_{uid}.json")
    check_qc(record["qc"], ("identity",), uid)
    manifest = read(paths[1])
    logs = manifest["operations"]
    expected = [s.key for s in specs]
    require(len(set(expected)) == len(specs) == (403 if row["seed"] == 42 else 60), f"{uid} roster drift")
    require(manifest["uid"] == uid and manifest["sources"] == links and manifest["label"] == row["label"]
            and manifest["recipient"] == {k: fingerprints[k] for k in ("V1", "V2", "Q2", "K2")},
            f"{uid} donor/recipient mismatch")
    require(record["suffix"] == len(logs) == len(expected)
            and record["batches"] == len({log["suffix_batch"] for log in logs}), f"{uid} edit counts")
    with np.load(paths[0]) as a:
        keys, pred = a["keys"].tolist(), a["predictions"]
    require(len(keys) == len(expected) and pred.shape == (len(expected), *PRED)
            and pred.dtype == np.float32 and np.isfinite(pred).all(), f"{uid} edit predictions or keys")
    for i, (spec, log) in enumerate(zip(specs, logs)):
        key = expected[i]
        require(log["key"] == keys[i] == key and log["before"] == fingerprints[spec.stage],
                f"{uid} index {i}: expected {key}, got {log['key']} / {keys[i]} or stale recipient")
        shape = (12, 8, 96) if spec.operation == "current_step" else TRACE[spec.stage]
        support = len(spec.history) * (len(spec.heads) if spec.stage in ("C", "B", "J") else 1)
        require(log["shape"] == list(shape) and log["support"] == support and len(log["after"]) == 64,
                f"{uid} {key} wrong scope or missing edit fingerprint")
        if spec.stage in ("B", "C"):
            require(0 <= log["row_error"] <= RULES["probability_atol"], f"{uid} {key} probability")
        if spec.operation == "identity" or (spec.operation == "keep" and spec.reference.endswith("_8")):
            require(log["after"] == log["before"], f"{uid} {key} retained B changed")
            close(pred[i], native["SPA"], f"{uid} {key}")
    return keys


def check_split(base, identity, split, groups, official, upstream, donors):
    rows = [r for r in identity["rows"] if r["split"] == split]
    specs = {seed: list(roster(seed)) for seed in SEEDS} if split != "train" else {}
    baseline = ["E"] if "E" in official else []
    keys = ["SPA", *(s.key for s in specs.get(42, [])), *baseline]
    counts = np.zeros(len(keys), dtype=int)
    support = None
    edits = 0
    for row in rows:
        uid = row["uid"]
        native, hashes = check_native(base, row, official)
        subset = [] if split == "train" else check_edit(base, row, native, hashes, upstream, donors[uid], specs[row["seed"]])
        edits += len(subset)
        local = ["SPA", *subset, *baseline]
        indices = [keys.index(k) for k in local]
        names, masks = strata(groups, native["observed"])
        if support is None:
            support = np.zeros((len(keys), len(names), 1, 1))
        actual = masks.sum(-1)[:, None, None]
        counts[indices] += 1
        support[indices] += actual
        with np.load(base / f"arrays/windows/{uid}.npz") as window:
            require(window["uid"].item() == uid and window["keys"].tolist() == local
                    and window["strata"].tolist() == names and np.array_equal(window["support"], actual)
                    and window["scores"].shape == (len(local), len(names), 2, 4, 3), f"{uid} window support")
    for file in ("scores", "node_metrics"):
        path = base / f"arrays/{file}_{split}.npz"
        with np.load(path) as a:
            require(a["keys"].tolist() == keys and np.array_equal(a["windows"], counts), f"{path} key/window coverage")
            if file == "scores":
                require(a["uids"].tolist() == [r["uid"] for r in rows] and a["strata"].tolist() == names
                        and np.array_equal(a["support"], support), f"{path} aggregate support")
            else:
                require(a["scores"].shape == (len(keys), 2, 1406, 4, 3), f"{path} node metrics")
    if split != "train":
        with np.load(base / f"arrays/sampling_{split}.npz") as a:
            check_sampling(a, split)
            require(a["states"].tolist() == [f"{r['date']}_{r['period']}" for r in rows if r["seed"] == 42],
                    f"{base} {split} sampling groups")
    for period in PERIODS:
        with np.load(base / f"arrays/roads/{split}_{period}.npz") as a:
            require(a["count"].item() == sum(r["period"] == period for r in rows), f"{base} {split} {period}")
    return edits


def coverage(base):
    identity = read(base / "manifests/identity.json")
    verify_sources(base, identity)
    check_rows(base, identity)
    for name in ("parameter_inventory", "cost_and_storage", "training_monitor_summary", "official_training_metrics"):
        table = base / f"tables/{name}.csv"
        require(table.is_file() and table.stat().st_size > 0, f"missing aggregate {table}")
    source, controls = verify_references(base, identity)
    donors = read(base / "manifests/donors.json")
    official = {role: prediction_subset(info, identity["rows"]) for role, info in identity["models"].items()}
    require(read(base / "manifests/classes.json")["nid"] == identity["nid"]["status"], f"{base} NID status")
    with np.load(base / "arrays/labels.npz") as a:
        groups = {k: a[k] for k in a.files if k not in ("thresholds", "flow_mean")}
    require(("nid" in groups) == (identity["nid"]["status"] == "verified"), f"{base} NID coverage")
    if "nid" in groups:
        require(groups["nid"].tolist() == read(identity["job"]["nid"]["path"])["labels"], f"{base} NID labels")
    upstream = digest([source, controls])
    edits = sum(check_split(base, identity, split, groups, official, upstream, donors) for split in DAYS)
    require(edits == 17361, f"{base} expected 17361 edits, got {edits}")
    rows = identity["rows"]
    return dict(windows=len(rows), anchors=sum(r["anchor"] for r in rows), edits=edits,
                edit_windows=sum(r["split"] != "train" for r in rows), source=source,
                controls=digest(controls), checks="verified")
