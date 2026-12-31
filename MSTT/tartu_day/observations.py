"""R8 two-day reconstruction with the unmodified 70-bit production scanner."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

import data_root as dr
import experiment_index as idx
from experiment_archive import read, record, require, sha, identifier
from dataset.city_training import contract as c, extract, matrices, windows
from MSTT.city_reconstruction import inputs
from MSTT.city_reconstruction.protocol import package
from .protocol import (DAYS, DS, KEY, MODULE, N, MODELS, ROLL, SEEDS, SOURCE, SPEED,
                       run_path, scratch, sim, truth, mount)
from .sources import source_inventory

CELLS = np.dtype([("sum", "<f8"), ("count", "<i4"), ("inflow", "<i4"), ("outflow", "<i4"), ("end", "<i4")])
GROUPS = len(c.GROUPS)
SCANNER = Path(extract.__file__).with_name("scan.cpp")


def audited(name):
    return inputs.verified("tartu", package("tartu", True) / name, True)


def probabilities():
    lo, hi = 0.05, 0.15
    delta = (hi - lo) / 3
    first = DAYS[0]
    algorithm = "xuancheng26_variable_penetration_v1"
    direction = "tartu_day_span_sign_v1"
    u = c.variable.stable_unit(algorithm, ROLL, "day", first, 0)
    v = c.variable.stable_unit(direction, ROLL, "day", first, 0)
    p11 = c.variable.map_probability(u, lo, hi)
    sign = 1 if v < 0.5 else -1
    if not lo <= p11 + sign * delta <= hi:
        sign = -sign
    p14 = p11 + sign * delta
    require(sign == -1 and lo <= p11 <= hi and lo <= p14 <= hi and abs(abs(p14-p11)-delta) < 1e-14
            and (p11, p14) == (0.09275585416966778, 0.059422520836334446), (u, v, p11, p14))
    return dict(name=MODULE, roll_seed=ROLL, algorithm=algorithm, direction_algorithm=direction, sign=sign,
                u=u, v=v, first=first, mode="day", segment_index=0, delta=delta, limits=[lo, hi],
                probabilities=dict(zip(DAYS, [p11, p14])), selection="sorted SUMO IDs, daily_seed, permute, floor(N*p)",
                departures="[0,86400)", sampling_seeds=list(SEEDS))


def roster(day, p, old_p, out):
    life = extract.population(sim(), day)
    ids = sorted(life)
    n = len(ids)
    old, new = int(old_p*n), int(p*n)
    require((n, old, new) == [(72581, 7510, 6732), (88411, 9423, 5253)][DAYS.index(day)], day)
    groups = read(audited(f"sampling/{day}.json"))["groups"]
    units, _ = inputs.dataset("tartu", DS, "day")
    mask = np.zeros((n, GROUPS), np.uint8)
    records = []
    for i, seed in enumerate(SEEDS):
        derived = c.sampling.daily_seed(day, seed)
        order = c.sampling.permute(range(n), derived)
        require(sorted(order) == list(range(n)) and [ids[k] for k in order] == c.sampling.permute(ids, derived), seed)
        unit = units[seed, day]
        g = int(unit["group"])
        old_path = inputs.verified("tartu", package("tartu") / unit["vehicles"])
        previous = [r["vehicle_id"] for r in inputs.rows(old_path)]
        require(g == 25+i and groups[g]["sha256"] == sha(old_path)
                and groups[g]["derived_seed"] == derived and groups[g]["segments"][0]["p"] == old_p
                and previous == sorted(ids[k] for k in order[:old]), (day, seed, "original prefix"))
        selected = [ids[k] for k in order[:new]]
        require(len(set(selected)) == new and set(selected) < set(previous), (day, seed))
        target = out / f"seed_{seed}.csv"
        c.sampling.write_ids(target, selected)
        require([r["vehicle_id"] for r in inputs.rows(target)] == sorted(selected), target)
        mask[order[:old], g] = 1
        mask[order[:new], i] = 1
        records.append(dict(date=day, seed=seed, derived_seed=derived, order_sha256=identifier([ids[k] for k in order]),
            population=n, old_p=old_p, p=p, selected=new, excluded=n-new, removed=old-new, old_selected=old,
            old_excluded=n-old, realized=new/n, old_realized=old/n, old_sha256=sha(old_path), old_path=unit["vehicles"],
            sha256=sha(target), column=i, old_column=g, strict_subset=True))
    with (out / "roster.tsv").open("x", encoding="utf-8") as f:
        for k, bits in zip(ids, (mask + ord("0")).view("S70").ravel(), strict=True):
            print(k, *life[k], bits.decode(), sep="\t", file=f)
    return dict(date=day, ids_sha256=identifier(ids), records=records, roster=c.info(out / "roster.tsv"))


def axis():
    net = read(audited("network/network.json"))
    rows = inputs.rows(inputs.verified("tartu", package("tartu") / "shared/road_selection.csv"))
    cols = [int(r["full_col"]) for r in rows if r["model_col"] != ""]
    require(len(rows) == SOURCE["external_roads"] and net["source"] == SOURCE
            and [r["edge_id"] for r in rows] == [r["edge_id"] for r in net["nodes"]]
            and [int(r["full_col"]) for r in rows] == list(range(len(rows)))
            and [int(rows[i]["model_col"]) for i in cols] == list(range(N))
            and [rows[i]["edge_id"] for i in cols] == inputs.city_meta("tartu")["ids"], "XML axis")
    return net, cols


def scan(day, folder, binary, net, lock_fd, schedule_hash):
    dest = scratch() / ("scan_" + day + "_" + schedule_hash)
    if dest.exists():
        seal = read(dest / "scan.json")
        require(seal["cells"] == c.info(dest / "cells.bin") and seal["scanner"] == sha(SCANNER)
                and seal["schedule"] == schedule_hash, dest)
        return dest
    work = Path(tempfile.mkdtemp(prefix=day + "-", dir=scratch()))
    os.link(folder / "roster.tsv", work / "roster.tsv")
    (work / "roads.txt").write_text("".join(n["edge_id"]+"\n" for n in net["nodes"]))
    with (work / "lanes.txt").open("x") as f:
        for lid, row in net["lanes"].items():
            print(lid, row["full_col"], *[v for pair in net["via"].get(lid, []) for v in pair], file=f)
    data = sim() / "fcd_data" / day
    cmd = [binary, sim() / f"trip_data/refined/refined_routes_{day}.rou.xml",
           data / f"vehroute_{day}.xml", data / f"fcd_{day}.xml"]
    with (work / "scan.log").open("xb") as f:
        proc = subprocess.Popen(cmd, cwd=work, pass_fds=(lock_fd,), stdout=f, stderr=subprocess.STDOUT)
        print("scanner", day, proc.pid, work, flush=True)
        record(work / "start.json", dict(pid=proc.pid, command=cmd, started=idx.timestamp(), code=idx.head()))
        require(proc.wait() == 0, work)
    cells = work / "cells.bin"
    require(GROUPS == 70 and CELLS.itemsize == 24 and cells.stat().st_size == 288*6133*71*24, cells)
    record(work / "scan.json", dict(cells=c.info(cells), scanner=sha(SCANNER), binary=sha(binary),
                                   schedule=schedule_hash, ended=idx.timestamp(), exit_code=proc.returncode))
    work.rename(dest)
    return dest


def cube(cell, cols, full):
    states = matrices.states(cell)
    count = cell["count"]
    residual = matrices.residual(states)
    require((states <= full).all() and 0 <= count.min() and count.max() < 2**24
            and states.max() < 2**24 and np.isfinite(cell["sum"]).all() and cell["sum"].min() >= 0
            and not cell["sum"][count == 0].any(), "cell bounds")
    speed = np.divide(cell["sum"] * 3.6, count, out=np.zeros(count.shape), where=count > 0)
    arr = np.concatenate((states[:, cols], speed[:, cols, None], count[:, cols, None]), axis=-1)
    return np.ascontiguousarray(arr, dtype=np.float32), states, residual


def coverage(day, seed, arm, x, y):
    rows = []
    for start in (0, 11):
        obs, full = x[start:, :, 0].astype(np.int64), y[start:, :, 0].astype(np.int64)
        positive = int((full > 0).sum())
        missed = int(((full > 0) & (obs == 0)).sum())
        rows.append(dict(date=day, seed=seed, arm=arm, start_slot=start, last_slot=287,
                         cells=full.size, observed=int(obs.sum()), full=int(full.sum()), positive=positive,
                         missed=missed, inflow_ratio=float(obs.sum()/full.sum()) if full.sum() else None,
                         missed_ratio=missed/positive if positive else None))
    return rows


def check_views(raw, y, day):
    sx, sy, _ = windows.scales(package("tartu"), DS, KEY)
    x = windows.normalize(raw, sx)
    labels = windows.normalize(y[11:], sy)
    start = np.arange(277, dtype=np.int32)
    clock = inputs.city_meta("tartu")["calendar"][day]
    arrays = dict(x_raw=np.lib.stride_tricks.sliding_window_view(raw, 12, axis=0).transpose(0, 3, 1, 2),
                  x=np.lib.stride_tricks.sliding_window_view(x, 12, axis=0).transpose(0, 3, 1, 2),
                  y_raw=y[11:, None], y=labels[:, None], day_index=np.full(277, clock["day_index"], np.int32),
                  target_slot=start+11, window_start_slot=start)
    error = windows.verify_arrays(arrays, raw, y, (sx, sy), day, 6, 4)
    i2i = {k: v[..., :1] if v.ndim == 4 else v for k, v in arrays.items()}
    windows.verify_arrays(i2i, raw, y, (sx, sy), day, 1, 1)
    return x, dict(inverse_max=error, calendar=clock, input_digest=inputs.digest(i2i["x"]),
                   target_digest=inputs.digest(i2i["y_raw"]), x_day=inputs.digest(x), raw_day=inputs.digest(raw),
                   y_day=inputs.digest(y[11:]), first=[0, 11], last=[276, 287], windows=277)


def reconstruct(day, folder, work, cols, schedule_hash, group):
    for name in ("cases.tsv", "multiple.tsv", "route_difference.tsv", "frames.tsv", "counts.tsv"):
        require(c.info(work / name) == c.info(audited(f"sources/{day}/{name}")), (day, name))
    for name in ("scan.log", "scan.json", "start.json", "counts.tsv", "frames.tsv", "external.bin", "visits.bin"):
        os.link(work / name, folder / name)
    external = np.fromfile(work / "external.bin", "<i4")
    mask = np.frombuffer(b"".join(line.rstrip().rsplit(b"\t", 1)[1] for line in
                         (folder / "roster.tsv").read_bytes().splitlines()), "S1").reshape(-1, 70) == b"1"
    visits = np.fromfile(work / "visits.bin", "<i4").reshape(-1, 3)
    keep = np.zeros(6133, bool)
    keep[cols] = True
    require(np.array_equal(np.bincount(visits[:, 0], weights=visits[:, 2], minlength=len(mask)), external), day)
    modeled = np.bincount(visits[:, 0], weights=visits[:, 2]*keep[visits[:, 1]], minlength=len(mask))
    # One sequential read, then keep only the eleven active columns in RAM.
    data = np.fromfile(work / "cells.bin", dtype=CELLS).reshape(288, 6133, 71)
    current = {g: np.ascontiguousarray(data[:, :, g]) for g in [*range(5), *range(25, 30), 70]}
    del data
    with np.load(audited(f"physical/{day}/full.npz")) as a:
        full = matrices.states(current[70])
        matrices.residual(full)
        require(np.array_equal(a["states"], full) and np.array_equal(a["count"], current[70]["count"])
                and np.array_equal(a["speed_sum_ms"], current[70]["sum"])
                and current[70]["count"].sum() == external.sum(), day)
    with np.load(inputs.verified("tartu", truth(day))) as a:
        y = a["full_raw"]
        require(a["edge_ids"].tolist() == inputs.city_meta("tartu")["ids"] and np.array_equal(y, full[:, cols])
                and np.array_equal(a["time_bin"], np.arange(288)) and a["day_index"] == c.weekday(day), day)
    job = read(run_path("MSTT") / "resolved_config.json")
    checks, rates = [], []
    for row in group["records"]:
        seed, g, old_g = row["seed"], row["column"], row["old_column"]
        previous, cell = current[old_g], current[g]
        old, old_states, _ = cube(previous, cols, full)
        with np.load(audited(f"physical/{day}/group_{old_g:02}.npz")) as ref:
            require(ref["vehicle_list_sha256"] == row["old_sha256"] and ref["sampling_seed"] == seed
                    and ref["dataset_id"] == DS and np.array_equal(ref["states"], old_states)
                    and np.array_equal(ref["count"], previous["count"]) and
                    np.array_equal(ref["speed_sum_ms"], previous["sum"]), (day, seed, "old cells"))
        original, meta = inputs.extract(job, "test", seed, day)
        require(np.array_equal(old, original["x_raw"]) and np.array_equal(y[11:], original["y_raw"])
                and all(read(run_path(m) / f"inputs/test_{seed}.json")[DAYS.index(day)] == meta
                        for m in MODELS), (day, seed, "formal windows"))
        raw, states, residual = cube(cell, cols, full)
        count = cell["count"]
        selected = mask[:, g]
        require((states <= old_states).all() and (count <= previous["count"]).all()
                and (previous["count"] <= current[70]["count"]).all() and selected.sum() == row["selected"]
                and external[selected].sum() == count.sum() and modeled[selected].sum() == count[:, cols].sum()
                and not np.array_equal(raw, old), (day, seed, "subset counts"))
        x, check = check_views(raw, y, day)
        require(check["target_digest"] == meta["target_digest"] and check["input_digest"] != meta["input_digest"], day)
        path = folder / f"seed_{seed}.npz"
        matrices.npz(path, x_raw=raw, x=x, speed_sum_ms=cell["sum"][:, cols],
            channels=c.CHANNELS + c.EXTRA, edge_ids=inputs.city_meta("tartu")["ids"],
            schedule_sha256=schedule_hash, date=day, seed=seed, vehicle_sha256=row["sha256"],
            window_start_slot=np.arange(277, dtype=np.int32), target_slot=np.arange(11, 288, dtype=np.int32))
        zero = raw[..., 5] == 0
        require(not raw[..., 4][zero].any(), day)
        checks.append(dict(**check, date=day, seed=seed, vehicle_sha256=row["sha256"], schedule_sha256=schedule_hash,
            file=c.info(path), old_input=identifier(meta), residual=residual, old_cell_mismatches=0, full_mismatches=0,
            empty=int(zero.sum()), stopped_only=int((~zero & (raw[..., 4] == 0)).sum()),
            last_stock=int(states[-1, :, 3].sum()), observations=int(raw[..., 5].sum(dtype=np.float64)),
            truth=str(truth(day).relative_to(dr.output_root())), truth_sha256=sha(truth(day))))
        for arm, arr in (("old", old), ("new", raw)):
            rates.extend(coverage(day, seed, arm, arr, y))
        print("paired cells and windows verified", day, seed, flush=True)
    record(folder / "units.json", checks)
    return rates


def build(out, lock_fd):
    pins = source_inventory()
    net, cols = axis()
    old = read(package("tartu") / "datasets" / DS / "penetration_schedule.json")
    require(old == c.schedule("tartu", c.GROUPS[25][0]), DS)
    previous = {r["date"]: r["p"] for r in old["segments"] if r["date"] in DAYS}
    spec = probabilities()
    groups = {d: roster(d, spec["probabilities"][d], previous[d], out / d) for d in DAYS}
    sx, sy, fit = windows.scales(package("tartu"), DS, KEY)
    spec.update(days=groups, original_schedule_sha256=old["schedule_sha256"], fit=fit, raw=pins,
                time_step=300, source_scanner=sha(SCANNER), physical=c.physical.PHYSICAL_VERSION, speed=SPEED)
    pin = scratch() / "schedule.json"
    if not pin.exists():
        record(pin, spec)
    require(read(pin) == spec and probabilities()["probabilities"] == spec["probabilities"], "schedule changed")
    shutil.copyfile(pin, out / "schedule.json")
    key = sha(pin)
    print("sealed schedule", key, spec["probabilities"], flush=True)
    binary = scratch() / ("scanner_" + sha(SCANNER))
    if not binary.exists():
        tmp = binary.with_suffix(f".{os.getpid()}")
        subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", SCANNER, "-lz", "-o", tmp],
                       pass_fds=(lock_fd,), check=True)
        tmp.rename(binary)
    record(out / "parameters.json", dict(sx=[a.tolist() for a in sx], sy=[a.tolist() for a in sy], **fit,
           columns=cols, scanner=sha(binary), scanner_stride=71*24, full_column=70, active=[*range(5), *range(25, 30)]))
    mount()
    def make(day):
        work = scan(day, out / day, binary, net, lock_fd, key)
        return reconstruct(day, out / day, work, cols, key, groups[day])
    with ThreadPoolExecutor(2) as pool:
        rates = sum(pool.map(make, DAYS), [])
    require(len(rates) == 40, "coverage")
    c.table(out / "coverage.csv", rates)
    record(out / "qc.json", dict(passed=True, schedule_sha256=key, days=DAYS, seeds=SEEDS, units=10,
           old_reproduced=10, full_reproduced=2, slots=[11, 287], roads=N, first_channel_mismatches=0,
           truth_mismatches=0, residual=0, train=0, validation=0))
