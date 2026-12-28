"""Verify the recovery chain, reconstruct complete paths, count intervals and completed speeds."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import data_root as dr
from dataset.xuancheng26.model_prep.vehicle_sampling import daily_seed, permute, read_ids, write_ids
from ..common import CFG, FIELDS, STATES, TOL, csvin, csvout, describe, norm, read, require, sha
from .package import (BINS, CONFIG, DAYS, END, EXTRA, IDENTITY, IDS, MODES, N, SCHEDULES,
                      SLOTS, SPECS, SPLIT, digest, match, metadata, paths)
from .storage import entry

LIMIT = END // 6
SIZE = BINS*N


def verify_sources(source):
    base = dr.data_root()/"shrp2/audits/trajectory_network"/CONFIG["audit_batch"]
    versions = {}
    evidence = {}
    with ThreadPoolExecutor(12) as pool:
        for generation in ("g02", CONFIG["audit_generation"]):
            receipt = base/"receipts"/generation/"verified.json"
            accepted = read(receipt)
            folder = dr.data_root()/accepted["path"]
            index = folder/"manifest.json"
            require(accepted["verified"] and accepted["qc"] == "complete"
                    and accepted["manifest"] == describe(index)
                    and folder == base/"products/report/all"/generation, receipt)
            manifest = read(index)
            files = manifest["files"]
            require(manifest["generation"] == generation and manifest["code"] == accepted["code"]
                    and len(files) == accepted["files"] and sum(v["bytes"] for v in files.values()) == accepted["bytes"]
                    and len(manifest["external"]) == accepted["external"], receipt)
            require(dict(zip(files, pool.map(entry, [folder/k for k in files]))) == files, index)
            versions[generation] = manifest
            evidence[generation] = dict(receipt=describe(receipt), **accepted)
        g = CONFIG["audit_generation"]
        qc = read(folder/"qc.json")
        require(sha(index) == CONFIG["audit_manifest_sha256"] and qc["execution"] == "complete"
                and qc["supplied_by"] == "g02" and qc["science_code"] == versions["g02"]["code"]
                and not qc["failures"] and qc["reference"] == "AMS", qc)
        history = next(x for x in read(folder/"recovery_history.json") if x["generation"] == "g02")
        require(history["receipt"] == evidence["g02"]["receipt"]
                and history["manifest"] == evidence["g02"]["manifest"], history)
        external = manifest["external"]
        require(external == versions["g02"]["external"]
                and list(pool.map(describe, (Path(x["path"]) for x in external))) == external, g)
    table = read(folder/"official.json")
    require(table["rowsUpdatedAt"] == CFG["rowsUpdatedAt"] and table["table"] == CFG["dataset"], table)
    extracted = source/"extracted/manifest.json"
    by_day = read(extracted)
    require(by_day == read(folder/"extraction_manifest.json"), extracted)
    network = read(source/"network/manifest.json")
    for key in ("static", "source"):
        require(network[key] in external, key)
    static = read(Path(network["static"]["path"]))
    require(static == read(folder/"ams_tables.json"), network)
    for name, value in CFG["members"].items():
        require(sha(source/"network/ams"/name) == value, name)
    records = {}
    for day in DAYS:
        number = day[-2:]
        info = by_day["days"][number]
        path = Path(info["csv"]["path"])
        require(info["csv"] in external and info["gzip"] in external and info["status"] == "verified"
                and info["crc_eof"] and info["stream_sha256"] == info["csv"]["sha256"]
                and info["header"] == FIELDS and path.is_relative_to(source)
                and read(path.parent/"verified.json") == info
                and info["records"] == table["catalog"][number] == CFG["reference_rows"][number], day)
        for key in ("states.npz", "summary.json", "vehicles.csv", "triples.csv"):
            require(files[number+"/"+key] == versions["g02"]["files"][number+"/"+key], key)
        records[day] = dict(csv=info["csv"], gzip=info["gzip"], records=info["records"],
                            states=files[number+"/states.npz"], vehicles=files[number+"/vehicles.csv"])
    require(sum(v["records"] for v in records.values()) == 107469885, records)
    return dict(audit=str(folder), versions=evidence, network=network, static=static["root"],
                source=str(source), extracted=describe(extracted), days=records,
                rowsUpdatedAt=table["rowsUpdatedAt"], external_verified=len(external))


def graph(out, sources):
    root = out.root
    folder = Path(sources["static"])
    rows = list(csvin(folder/"links.csv"))
    nodes = list(csvin(folder/"nodes.csv"))
    ordered = list(csvin(Path(sources["audit"])/"link_index.csv"))
    dat = (Path(sources["source"])/"network/ams/network.dat").read_text().splitlines()
    require(dat[0].split()[:3] == ["218", "1578", "4805"] and len(nodes) == 1578
            and len(ordered) == len(rows) == N, dat[0])
    node_ids = {v["node_id"] for v in nodes}
    adjacency = np.zeros((N, N), np.uint8)
    successors = {}
    mapping = []
    for i, row in enumerate(rows):
        raw = dat[1+len(nodes)+i].split()
        a, b = row["upnode"], row["downnode"]
        require(ordered[i]["link_id"] == row["link_id"] == IDS[i] == ordered[i]["index"]
                and ordered[i]["ams"] == "1" and raw[:2] == [a, b] and {a, b} <= node_ids
                and float(raw[4]) == float(row["length_ft"])
                and float(raw[4])*0.3048 == float(row["length_m"]) > 0
                and float(raw[5]) == float(row["lanes"]) and float(raw[8]) == float(row["posted_mph"]), row)
        successors.setdefault(a, []).append(i)
        mapping.append((i, "R::"+row["link_id"], "R", row["link_id"], a, b, row["lanes"],
                        row["length_m"], float(row["posted_kmh"])/3.6, "", "", i+1))
    for i, row in enumerate(rows):
        adjacency[i, successors.get(row["downnode"], [])] = 1
    reference = {(x["from_link"], x["to_link"]) for x in csvin(folder/"link_adjacency.csv")}
    require({(IDS[i], IDS[j]) for i, j in zip(*np.nonzero(adjacency))} == reference
            and len(reference) == 16255, "AMS topology")
    for name in ("links.csv", "nodes.csv", "link_adjacency.csv"):
        out.put(root/"graph"/name, lambda p: shutil.copyfile(folder/name, p))
    names = "node_index node_id node_type edge_id from_junction to_junction num_lanes length speed priority edge_type ams_row_1based"
    out.put(root/"shared/node_mapping.csv", lambda p: csvout(p, names.split(), mapping))
    out.json(root/"shared/sources.json", sources)
    edges = dict(edge_ids=IDS, adjacency=adjacency, num_nodes=N, num_graph_edges=len(reference),
                 length_m=np.array([float(r["length_m"]) for r in rows]),
                 upnode=[r["upnode"] for r in rows], downnode=[r["downnode"] for r in rows])
    target = root/"graph/r_graph.npz"
    out.npz(target, **edges)
    with np.load(target) as obj:
        match(obj, edges, target)
    require([r["edge_id"] for r in csvin(root/"shared/node_mapping.csv")] == IDS.tolist(), "order")
    return dict(nodes=len(nodes), roads=N, pairs=len(reference), self_loops=int(adjacency.trace()),
                min_length_m=float(edges["length_m"].min()), max_length_m=float(edges["length_m"].max()))


def grid(key):
    return np.bincount(key, minlength=SIZE).reshape(BINS, N).astype(np.int32)


def states(s, e, road):
    """Count each crossed boundary directly, including exactly e=10000."""
    a, b = s//50, e//50
    inside, completed = s < LIMIT, e < LIMIT
    x = np.empty((BINS, N, 4), np.int32)
    x[:, :, 0] = grid(a[inside]*N + road[inside])
    x[:, :, 1] = grid(b[completed]*N + road[completed])
    keys = []
    for left in range(0, len(s), 500000):
        right = left + 500000
        steps = np.minimum(b[left:right], BINS) - np.minimum(a[left:right], BINS)
        ix = np.repeat(np.arange(left, min(len(s), right)), steps)
        boundary = np.minimum(b[ix], BINS) + np.arange(1, len(ix)+1) - np.repeat(steps.cumsum(), steps)
        require(((s[ix] < boundary*50) & (boundary*50 <= e[ix])).all(), "boundary membership")
        keys.append((boundary-1)*N+road[ix])
    x[:, :, 3] = grid(np.concatenate(keys) if keys else np.empty(0, np.int32))
    x[0, :, 2] = 0
    x[1:, :, 2] = x[:-1, :, 3]
    return x


def physics(x, full, s, e):
    i, o, a, b = x.transpose(2, 0, 1)
    residual = b-a-i+o
    totals = [int(v.sum()) for v in (i, o, a[0], b[-1])]
    delta = int((x-full).max())
    require(x.dtype.kind in "iu" and x.min() >= 0 and not residual.any() and delta <= 0
            and np.array_equal(a[1:], b[:-1]) and totals == [
                int((s < LIMIT).sum()), int((e < LIMIT).sum()), 0, int(((s < LIMIT) & (e >= LIMIT)).sum())]
            and totals[0]-totals[1] == totals[3], (totals, delta, np.argwhere(residual)[:3]))
    return dict(cells=SIZE, inflow=totals[0], outflow=totals[1], start=totals[2], end=totals[3],
                min=int(x.min()), max_residual=int(abs(residual).max()), max_partial_minus_full=delta,
                discontinuities=int((a[1:] != b[:-1]).sum()), zero_in=int((i == 0).sum()),
                full_positive=int((full[..., 0] > 0).sum()),
                missed_positive=int(((full[..., 0] > 0) & (i == 0)).sum()),
                full_inflow=int(full[..., 0].sum()), exit_at_limit=int(((s < LIMIT) & (e == LIMIT)).sum()),
                after_limit=int((s >= LIMIT).sum()))


HEADER = "time_bin,start_time," + ",".join(IDS)


def load_flow(folder):
    columns = []
    for name in STATES:
        with (folder/(name+".csv")).open() as stream:
            require(stream.readline().strip() == HEADER, folder)
            values = np.loadtxt(stream, delimiter=",", dtype=np.int32)
        require(values.shape == (BINS, N+2) and np.array_equal(values[:, 0], SLOTS)
                and np.array_equal(values[:, 1], SLOTS*300), folder)
        columns.append(values[:, 2:])
    return np.stack(columns, -1)


def save_flow(out, folder, x):
    for j, name in enumerate(STATES):
        columns = np.column_stack((SLOTS, SLOTS*300, x[:, :, j]))
        out.put(folder/(name+".csv"), lambda p: np.savetxt(p, columns, delimiter=",", fmt="%d",
                                                            header=HEADER, comments=""))
    require(np.array_equal(load_flow(folder), x), folder)


def sequence(root, day):
    return dr.sequence_targets_dir(root)/SPLIT[day]/(day+".npz")


def reconstruct(out, day, sources):
    info = sources["days"][day]
    audit = Path(sources["audit"])/day[-2:]
    summary = read(audit/"summary.json")
    n = info["records"]
    require(n == summary["valid"] == summary["raw"] and summary["abnormal_vehicles"] == 0, day)
    # The verified vehicle table fixes identity and supplies an independent check
    # of the grouping. The complete CSV supplies every actual passage.
    table = pd.read_csv(audit/"vehicles.csv", dtype={"vehid": str}, na_filter=False)
    table = table.set_index("vehid", verify_integrity=True).sort_index()
    ids = table.index.to_numpy(dtype=str)
    require(len(ids) == summary["vehicles"] and all(a < b for a, b in zip(ids, ids[1:])), day)
    with np.load(out.root/"graph/r_graph.npz") as g:
        nodes = sorted(set(g["upnode"]) | set(g["downnode"]))
        up, down = [pd.Index(nodes).get_indexer(g[k]) for k in ("upnode", "downnode")]
    lookup = {}
    for name, keys in (("upnode", nodes), ("downnode", nodes), ("link_id", IDS)):
        indices = {k: i for i, k in enumerate(keys)}
        lookup[name] = {r["raw"]: indices[norm(r["raw"])] for r in csvin(audit/(name+"_values.csv"))}
    vehicle, road, s, e = [np.empty(n, np.int32) for _ in range(4)]
    mismatch = np.empty(n, bool)
    pos = 0
    worst = max_tick_error = 0.0
    positive_tt = 0
    path = Path(info["csv"]["path"])
    for block in pd.read_csv(path, dtype={k: str for k in FIELDS[:4]+["day_id"]}, na_filter=False,
                             float_precision="round_trip", chunksize=500000):
        loc = slice(pos, pos+len(block))
        pos += len(block)
        require(block.columns.tolist() == FIELDS and {norm(v) for v in block.day_id.unique()} == {norm(day[-2:])},
                (day, pos))
        vehicle[loc] = table.index.get_indexer(block.vehid)
        require(vehicle[loc].min() >= 0, (day, pos, "unknown vehicle"))
        r, u, v = [block[k].map(lookup[k]).to_numpy() for k in ("link_id", "upnode", "downnode")]
        require(r.dtype.kind in "iu" and np.array_equal(up[r], u) and np.array_equal(down[r], v), (day, pos))
        road[loc] = r
        a, b, tt = (block[k].to_numpy(dtype=np.float64) for k in FIELDS[4:7])
        require(np.isfinite(block[FIELDS[4:7]+FIELDS[8:]].to_numpy(dtype=np.float64)).all()
                and (a >= -TOL).all() and (b >= a).all(), (day, pos))
        for dest, values in ((s, a), (e, b)):
            dest[loc] = np.rint(values*10)
            max_tick_error = max(max_tick_error, float(abs(values-dest[loc]/10).max()))
        gap = abs(b-a-tt)
        worst = max(worst, float(gap.max()))
        mismatch[loc] = gap > .1+TOL
        positive_tt += int(((s[loc] == e[loc]) & (tt > 0)).sum())
    require(pos == n and describe(path) == info["csv"] and max_tick_error <= TOL
            and mismatch.sum() == summary["anomalies"]["tt_discrepancy_gt_tick"]["rows"], day)
    order = np.lexsort((e, s, vehicle))  # stable, ties retain logical source record order
    vehicle = vehicle[order]
    s, e, road, mismatch = (v[order] for v in (s, e, road, mismatch))
    starts = np.r_[0, np.flatnonzero(vehicle[1:] != vehicle[:-1])+1]
    sizes = np.diff(np.r_[starts, n])
    first, last = s[starts], e[starts+sizes-1]
    require(np.array_equal(sizes, table.rows) and np.array_equal(first, table.first_tick)
            and np.array_equal(last, table.last_tick) and 9950 <= first.max() < LIMIT and first.min() >= 0, day)
    same = vehicle[1:] == vehicle[:-1]
    require(not (same & ((e[:-1] != s[1:]) | (down[road[:-1]] != up[road[1:]]))).any()
            and not (same & (s[:-1] == s[1:]) & (e[:-1] == e[1:]) & (order[:-1] > order[1:])).any(), day)
    for k, arr in dict(ids=ids, sizes=sizes, first=first, last=last, road=road, s=s, e=e,
                       mismatch=mismatch, record=(order+1).astype(np.int32)).items():
        out.put(out.cache/day/(k+".npy"), lambda p: np.save(p, arr, allow_pickle=False))
    x = states(s, e, road)
    with np.load(audit/"states.npz") as z:
        select = (z["minutes"] >= 0) & (z["minutes"] < END//60)
        require(np.array_equal(z["minutes"][select], SLOTS*5) and z["valid"][select].all()
                and z["recommended"][select].all() and z["channels"].tolist() == STATES
                and np.array_equal(IDS, z["link_ids"]), day)
        full = z["counts"][select]
    err = int(abs(x-full).max())
    require(err == 0, (day, "all selected", err))
    qc = physics(x, full, s, e)
    save_flow(out, out.root/"full_flow/r-level"/day, full)
    label = sequence(out.root, day)
    arrays = dict(full_raw=full.astype(np.float32), edge_ids=IDS, channels=STATES, time_bin=SLOTS,
                  start_time=SLOTS*300, hour=SLOTS//12, day_index=np.int32(-1), day_type=np.int32(0),
                  date=day, scene=day, split=SPLIT[day], calendar_known=False, **IDENTITY)
    out.npz(label, **arrays)
    with np.load(label) as z:
        match(z, arrays, label)
    return dict(scene=day, split=SPLIT[day], records=n, vehicles=len(ids), consecutive_pairs=int(same.sum()),
                discontinuous_pairs=0, first_min=int(first.min()), first_max=int(first.max()),
                single=int((sizes == 1).sum()), zero_duration=int((s == e).sum()),
                positive_tt_zero_duration=positive_tt, tt_mismatch=int(mismatch.sum()), worst_tt_min=worst,
                max_tick_error_min=max_tick_error, all_selection_max_abs=err, **qc)


def cached(out, day, *names):
    return [np.load(out.cache/day/(name+".npy"), mmap_mode="r") for name in names]


def choice(day, dataset, seed):
    return Path(day)/str(seed)/(dataset+".npy")


def draw(out, day, seed):
    ids, first, last = cached(out, day, "ids", "first", "last")
    seconds = first*6
    derived = daily_seed(day, seed)
    order = np.asarray(permute(list(range(len(ids))), derived))
    # Reproduce on the literal sorted strings, check membership and permutation.
    require(np.array_equal(ids[order], permute(ids.tolist(), daily_seed(day, seed)))
            and np.array_equal(np.sort(order), np.arange(len(ids))), day)
    stats = {}
    for mode, step in MODES.items():
        group = seconds//step
        ranked = order[np.argsort(group[order], kind="stable")]
        size = np.bincount(group, minlength=(END+step-1)//step)
        offset = np.r_[0, size.cumsum()[:-1]]
        choices = []
        unit = None
        for dataset, spec in SPECS.items():
            if spec["mode"] != mode:
                continue
            rows = SCHEDULES[dataset]["scenes"][day]
            values = [row["u"] for row in rows]
            require(unit is None or unit == values, "u differs across ranges")
            unit = values
            mask = np.zeros(len(ids), bool)
            segments = []
            for j, row in enumerate(rows):
                n = int(size[j])
                count = int(n*row["p"])
                chosen = ranked[offset[j]:offset[j]+count]
                mask[chosen] = True
                reference = order[group[order] == j]
                require(np.array_equal(reference[:count], chosen) and len(reference) == n
                        and ((seconds[reference] >= row["start_second"])
                             & (seconds[reference] < row["end_second"])).all(), (day, dataset, seed, j))
                segments.append(dict(**row, eligible=n, selected=count, observed=count/n if n else None,
                                     prefix_sha256=sha256(chosen.astype("<i8").tobytes()).hexdigest(),
                                     cross_segment=int((last[chosen]*6 >= row["end_second"]).sum()),
                                     exact_start=int((seconds[reference] == row["start_second"]).sum())))
            chosen = np.flatnonzero(mask)
            require(np.array_equal(np.bincount(group[chosen], minlength=len(rows)),
                                   [r["selected"] for r in segments]), dataset)
            choices.append((mask, np.array([r["p"] for r in rows])))
            target = out.cache/choice(day, dataset, seed)
            out.put(target, lambda p: np.save(p, chosen, allow_pickle=False))
            stats[dataset] = dict(segments=segments, eligible=len(ids), selected=len(chosen),
                                  schedule_sha256=spec["schedule_sha256"],
                                  crossing_cutoff=int((last[chosen]*6 >= END).sum()))
        low, wide, middle = choices
        require(np.all(~low[0] | (wide[0] & middle[0])), "low prefix")
        wide_smaller = (wide[1] <= middle[1])[group]
        require(not np.where(wide_smaller, wide[0] & ~middle[0], middle[0] & ~wide[0]).any(), "crossing prefix")
    return dict(day=day, seed=seed, daily_seed=derived, reproduced=True, nesting=True,
                permutation_sha256=sha256(order.astype("<i8").tobytes()).hexdigest(), datasets=stats)


def completed(s, e, r, lengths, mismatch, rows, outflow):
    dt = e-s
    length = lengths[r]
    valid_length = np.isfinite(length) & (length > 0)
    valid = (e < LIMIT) & (dt > 0) & valid_length
    slots = e[valid]//50
    key = slots*N + r[valid]
    v = 3.6 * length[valid] / (6*dt[valid])
    count = grid(key)
    sums = np.bincount(key, weights=v, minlength=SIZE).reshape(BINS, N)
    speed = (sums/np.maximum(count, 1)).astype(np.float32)
    # Independent check using the cut points at the right edges, including ties.
    end_slot = np.searchsorted((SLOTS+1)*50, e, side="right")
    ix = np.flatnonzero((s < e) & (end_slot < BINS) & valid_length)
    require(np.array_equal(ix, np.flatnonzero(valid)) and np.array_equal(slots, end_slot[ix])
            and ((slots*50 <= e[ix]) & (e[ix] < (slots+1)*50)).all(), "exit causality")
    checked = np.zeros_like(sums)
    distance_km = length[ix] / 1000.
    duration_hours = dt[ix] / 600.
    np.add.at(checked, (end_slot[ix], r[ix]), distance_km / duration_hours)
    reference = (checked/np.maximum(count, 1)).astype(np.float32)
    worst = float(abs(speed-reference).max())
    missing = (e < LIMIT) & ((dt == 0) | ~valid_length)
    require(np.allclose(speed, reference, rtol=2e-7, atol=0.),
            ("completed speed (km/h)", worst, np.unravel_index(abs(speed-reference).argmax(), speed.shape)))
    require(np.isfinite(speed).all()
            and count.min() >= 0 and not speed[count == 0].any() and np.all(speed[count > 0] > 0)
            and np.array_equal(outflow-count, grid(end_slot[missing]*N+r[missing]))
            and np.all(count <= outflow) and count.sum() == len(ix), "speed/count discrepancy")
    cross = ix[s[ix]//50 < end_slot[ix]]
    _, example = np.unique(end_slot[cross], return_index=True)
    examples = [dict(record=int(rows[k]), s=int(s[k]), e=int(e[k]), link_id=str(IDS[r[k]]),
                     slot=int(end_slot[k]), speed=float(length[k]*.6/dt[k])) for k in cross[example]]
    positive = outflow > 0
    peak = ix[v.argmax()]
    stats = dict(valid=len(ix), completed=int(outflow.sum()), occupied=int(positive.sum()),
                 available=int((count > 0).sum()), equal=int(((outflow == count) & positive).sum()),
                 deficit=int((outflow-count).sum()), max_deficit=int((outflow-count).max()),
                 invalid_length=int(((e < LIMIT) & ~valid_length).sum()),
                 zero_duration=int(((e < LIMIT) & (s == e)).sum()),
                 tt_discrepant_used=int(mismatch[ix].sum()), tt_discrepant_zero=int(mismatch[missing].sum()),
                 speed_kmh_p0_25_50_75_95_99_100=np.percentile(v, [0, 25, 50, 75, 95, 99, 100]).tolist(),
                 cell_kmh_p0_50_95_99_100=np.percentile(speed[count > 0], [0, 50, 95, 99, 100]).tolist(),
                 peak_record=int(rows[peak]), peak_road=str(IDS[r[peak]]), peak_length_m=float(length[peak]),
                 peak_ticks=int(dt[peak]), max_reference_error=worst, cross_slot=len(cross),
                 cross_slot_examples=examples, counts_per_slot=count.sum(axis=1).tolist())
    return speed, count, stats


def observe(out, dataset, seed, day):
    vehicle_file, folder, feature, _ = paths(out.root, dataset, seed, day)
    ids, sizes, s, e, r, mismatch, records = cached(out, day, "ids", "sizes", "s", "e", "road", "mismatch", "record")
    chosen = np.load(out.cache/choice(day, dataset, seed))
    require((np.diff(chosen) > 0).all() and chosen[0] >= 0 and chosen[-1] < len(ids), vehicle_file)
    names = ids[chosen].tolist()
    h = out.put(vehicle_file, lambda p: write_ids(p, names))
    require(read_ids(vehicle_file) == names and len(set(names)) == len(names), vehicle_file)
    keep = np.zeros(len(ids), bool)
    keep[chosen] = True
    mask = np.repeat(keep, sizes)
    # Check every vehicle's retained passage count against its complete path.
    require(np.array_equal(np.add.reduceat(mask, np.r_[0, sizes.cumsum()[:-1]]), sizes*keep), vehicle_file)
    s, e, r, mismatch, records = (a[mask] for a in (s, e, r, mismatch, records))
    x = states(s, e, r)
    with np.load(sequence(out.root, day)) as z:
        full = z["full_raw"].astype(np.int32)
    stats = physics(x, full, s, e)
    save_flow(out, folder, x)
    with np.load(out.root/"graph/r_graph.npz") as g:
        speed, count, quality = completed(s, e, r, g["length_m"], mismatch, records, x[..., 1])
    payload = dict(**metadata(dataset, seed, day), average_speed_raw=speed, speed_observation_count=count,
                   edge_ids=IDS, time_bins=SLOTS, hour=SLOTS//12, day_type=np.int32(0),
                   vehicle_list=str(vehicle_file.relative_to(out.root)), vehicle_list_sha256=h,
                   definition_version=CONFIG["feature_version"], speed_unit="km/h", channels=EXTRA,
                   count_unit="valid_completed_passage", used_record_count=quality["valid"],
                   empty_bin_count=int((count == 0).sum()), complete_day=np.int8(1))
    out.npz(feature, **payload)
    with np.load(feature) as z:
        match(z, payload, feature)
    return dict(scene=day, split=SPLIT[day], dataset=dataset, seed=seed, records=len(s),
                eligible=len(ids), selected=len(names), list_sha256=h, speed=quality, **stats)
