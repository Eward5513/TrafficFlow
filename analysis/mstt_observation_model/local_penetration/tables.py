"""Deterministic reduction of checked daily shards and paired whole-day draws."""
import csv
import gzip
from collections import defaultdict
from itertools import combinations

import numpy as np

from .common import (AXES, BINS, BOOT, FREQ, N, RNG, SEEDS, STATES, WEIGHTS,
                     check, ratio, require, sha)
from .moments import FIELDS, spatial

METRICS = ("H", "N", "T", "H_pct", "N_pct", "naive_pct")
BANDS = ("first", "0-9", "10-19", "20-29", "30+")
CLASSES = ("zero", "low", "middle", "high")
JUMPS = ("[0,2)", "[2,5)", "[5,10]")


def csv_value(x):
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "NA"
    if isinstance(x, (float, np.floating)):
        require(np.isfinite(x), "infinite table entry")
    return x


def write_table(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows([csv_value(row.get(k)) for k in names] for row in rows)


def metrics(t):
    w, h, n, total, b, _, _ = t.T
    return np.stack((ratio(h, w), ratio(n, w), ratio(total, w),
                     ratio(100*h, total), ratio(100*n, total), ratio(100*b, total)), axis=-1)


def intervals(row, names, values):
    for name, data in zip(names, values.T):
        finite = data[np.isfinite(data)]
        lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
        row[name+"_lo"], row[name+"_hi"], row[name+"_n"] = lo, hi, len(finite)


def sqrt(x):
    return np.sqrt(x) if x >= 0 else np.nan


def summarize(key, daily, overall, roads, draws=None, cells=None):
    t = daily.sum(axis=0)
    row = {**key, **dict(zip(FIELDS, t)), **dict(zip(METRICS, metrics(t)))}
    row.update(days=int((daily[:, 5] > 0).sum()), roads=int(roads),
               zero_y=cells-t[5] if cells is not None else None,
               correction_pp=row["naive_pct"]-row["H_pct"],
               reason="no_valid" if not t[5] else "zero_TT" if not t[3] else "ok")
    for i, name in enumerate("HNT", 1):
        row[name+"_rms_pp"] = 100*sqrt(row[name])
        row[name+"_overall_pct"] = float(ratio(100*t[i], overall))
        if key.get("weight") == "Y2":
            row[name+"_count2"] = float(ratio(t[i], t[5]))
            row[name+"_count_rms"] = sqrt(row[name+"_count2"])
    if draws is not None:
        intervals(row, METRICS, metrics(draws @ daily))
    return row


def difference(key, a, b, draws):
    row = dict(key)
    point = metrics(a.sum(axis=0))-metrics(b.sum(axis=0))
    row.update(zip(METRICS, point))
    row["reason"] = "ok" if np.isfinite(point[3]) else "missing_support_or_zero_TT"
    intervals(row, METRICS, metrics(draws @ a)-metrics(draws @ b))
    return row


def load_days(folder, run, f, qc):
    parts = defaultdict(list)
    for date in run["dates"]:
        key = f"{f}_{date}"
        path = folder / f"{key}.npz"
        require(sha(path) == run["shards"][key]["sha256"], f"changed shard {key}")
        with np.load(path, allow_pickle=False) as z:
            for name, expected in dict(key=key, signature=run["tasks"][key], edge_ids=run["edges"],
                                       seeds=SEEDS, states=STATES, fields=FIELDS).items():
                require(np.array_equal(z[name], expected), f"{key} {name}")
            for name in ("road", "sum_d", "within", "total", "slot", "noise", "valid_bits",
                         "city_x", "flow", "flow_roads", "omit"):
                parts[name].append(z[name])
    data = {k: np.stack(v) for k, v in parts.items()}
    total = data["total"]
    rebuilt = data["road"].sum(axis=-2)
    require(np.array_equal(rebuilt[..., [0, 5, 6]], total[..., [0, 5, 6]]), "road denominators")
    check(qc, "road_to_total", rebuilt, total, total[..., 3:4])
    check(qc, "total_closure", total[..., 1]+total[..., 2], total[..., 3])
    check(qc, "flow_bins", data["flow"].sum(axis=1), total[:, 0, 0, 0], total[:, 0, 0, 0, 3:4])
    for i, start in enumerate(AXES.values()):
        s = data["slot"][:, :, start:]
        check(qc, "slots", s.sum(axis=2), total[:, :, i, 0], total[:, :, i, 0, 3:4])
        require(s.shape == (29, 4, 288-start, 7)
                and 29*s.shape[2]*N == (11742912, 11294398)[i], "axis coverage")
        require(np.array_equal(s[..., 5].sum(axis=2), total[:, :, i, 1, 0]), "valid coverage")
        require(np.array_equal(s[..., 0].sum(axis=2), total[:, :, i, 0, 0]), "exposure coverage")
    return data


def schedule_grid(run, f, tables, data):
    starts = np.zeros((29, 288), bool)
    p = np.empty((29, 288))
    offset = np.empty((29, 288), int)
    delta = np.full_like(p, np.nan)
    for j, date in enumerate(run["dates"]):
        old = None
        for row in run["segments"][f][date]:
            t, end = row["start_s"]//300, row["end_s"]//300
            starts[j, t] = True
            p[j, t:end] = row["p"]
            offset[j, t:end] = np.arange(end-t)
            if old is not None:
                delta[j, t:end] = row["p"]-old
            tables["schedule"].append(dict(freq=f, date=date, segment=row["segment_index"],
                                           start=t, stop=end, p=row["p"], delta=delta[j, t],
                                           exposure=data["slot"][j, 0, t:end, 0].sum()))
            old = row["p"]
    return starts, p, offset, delta


def city(writer, f, dates, k, data, grid):
    _, p, pos, delta = grid
    for j, date in enumerate(dates):
        for slot, y in enumerate(data["slot"][j, k, :, 0]):
            nominal, change = p[j, slot], delta[j, slot]
            for seed, x in zip(SEEDS, data["city_x"][j, k, :, slot]):
                r = x/y if y else np.nan
                writer.writerow([f, date, STATES[k], slot, seed, int(y), int(x), nominal,
                                 pos[j, slot], csv_value(change), csv_value(r), csv_value(r-nominal),
                                 csv_value(np.sign(change)*(r-nominal)), "ok" if y else "empty_city"])


def control_days(tables, run, data, f, k):
    """Trace empty-network controls to individual day, seed and published prefix."""
    for clock, sec in FREQ.items():
        if f not in (clock, "day"):
            continue
        for j, date in enumerate(run["dates"]):
            y = data["slot"][j, k, :sec//300, 0]
            x = data["city_x"][j, k, :, :sec//300]
            t = data["slot"][j, k, :sec//300].sum(axis=0)
            for seed, obs in zip(SEEDS, x):
                vehicle = run["vehicles"][f].get(f"{date}/{seed}")
                n = vehicle["eligible"][0] if vehicle else None
                taken = vehicle["selected_by_segment"][0] if vehicle else None
                rate = taken/n if n else np.nan
                city_rate = float(ratio(obs.sum(), y.sum()))
                tables["control_days"].append(dict(
                    freq=f, clock=clock, state=STATES[k], date=date, seed=seed, eligible=n, selected=taken,
                    realized=rate, city_rate=city_rate, gap=city_rate-rate, empty_slots=int((y == 0).sum()),
                    exposure=y.sum(), H_pct_five=metrics(t)[3],
                    center_max=run["shards"][f"{f}_{date}"]["qc"]["errors"]["center"]["max_abs"]))


def slot_groups(tables, f, k, data, grid, valid, draws, qc, comparisons):
    starts, _, pos, delta = grid
    slot = data["slot"][:, k]
    overall = slot[..., 3].sum()
    key = dict(freq=f, state=STATES[k], axis="all288", scope="all", weight="Y")

    def add(table, mask, **labels):
        daily = np.einsum("dt,dtm->dm", mask, slot)
        roads = valid[mask].any(axis=0).sum()
        row = summarize(dict(key, **labels, slots=int(mask.sum())), daily, overall, roads,
                        draws, int(mask.sum())*N)
        tables[table].append(row)
        return daily

    if k == 0:
        for hour in range(24):
            add("hours", np.broadcast_to(np.arange(288)//12 == hour, starts.shape), hour=hour)
    for other, sec in FREQ.items():
        if f in (other, "day"):
            daily = add("controls", np.broadcast_to(np.arange(288) < sec//300, starts.shape), clock=other)
            comparisons[("control_"+STATES[k], other)][f] = daily
    if f == "day":
        return
    first = np.isnan(delta)
    bands = [first, ~first & (pos < 2), ~first & (pos >= 2) & (pos < 4),
             ~first & (pos >= 4) & (pos < 6), ~first & (pos >= 6)]
    require((np.sum(bands, axis=0) == 1).all(), f"overlapping bands {f}")
    exclusive = [add("bands", mask, band=b) for b, mask in zip(BANDS, bands)]
    check(qc, "bands", sum(exclusive), slot.sum(axis=1), slot.sum(axis=1)[:, 3:4])
    tables["boundary_differences"].append(difference(
        dict(key, contrast="0-9 minus 20-29", jump="all"), exclusive[1], exclusive[3], draws))
    for i in range(FREQ[f]//300):
        add("positions", first & (pos == i), direction="first", jump="NA", relative=i)
    direction = {"all": ~first, "up": delta > 0, "down": delta < 0, "flat": delta == 0}
    amplitude = np.searchsorted([2., 5.], 100*np.abs(delta), side="right")
    jump_masks = {"all": ~first, **{b: ~first & (amplitude == i) for i, b in enumerate(JUMPS)}}
    early = {}
    for sign, direct in direction.items():
        for jump, size in jump_masks.items():
            mask = direct & size
            labels = dict(direction=sign, jump=jump)
            for i in range(-2, FREQ[f]//300):
                if i < 0:
                    # Only internal boundaries, so the previous two slots are in this day.
                    selected = np.roll(mask & starts, i, axis=1)
                else:
                    selected = mask & (pos == i)
                    add("positions", selected, **labels, relative=i)
                if i < 6:
                    add("events", selected, **labels, relative=i)
            if sign == "all":
                pre = np.roll(mask & starts, -2, axis=1) | np.roll(mask & starts, -1, axis=1)
                before = np.einsum("dt,dtm->dm", pre, slot)
                after = add("early", mask & (pos < 2), jump=jump)
                early[jump] = after
                tables["boundary_differences"].append(difference(
                    dict(key, contrast="0-9 minus pre", jump=jump), after, before, draws))
                if k == 0:
                    comparisons[("early", jump)][f] = after
    tables["boundary_differences"].append(difference(
        dict(key, contrast="large minus small at 0-9", jump="extremes"),
        early[JUMPS[-1]], early[JUMPS[0]], draws))


def inflow_groups(tables, f, data, run, classes, means, draws, qc):
    road = data["road"][:, 0, 0, 0]
    total = data["total"][:, 0, 0, 0]
    overall = total[:, 3].sum()
    key = dict(freq=f, state="inflow", weight="Y", axis="all288", scope="all")
    for j, edge in enumerate(run["edges"]):
        tables["roads"].append(summarize(dict(key, edge_id=edge, train_mean=means[j],
                                              group=CLASSES[classes[j]]), road[:, j], overall,
                                         (road[:, j, 5] > 0).any(), cells=29*288))
    for table, labels in (("road_groups", CLASSES), ("flow_bins", BINS)):
        parts = []
        for j, label in enumerate(labels):
            if table == "road_groups":
                subset = road[:, classes == j]
                daily = subset.sum(axis=1)
                roads = (subset[:, :, 5] > 0).any(axis=0).sum()
                cells = subset.shape[1]*29*288
            else:
                daily = data["flow"][:, j]
                roads = data["flow_roads"][:, j].any(axis=0).sum()
                cells = daily[:, 5].sum()
            parts.append(daily)
            labels_key = dict(key, group=label)
            if table == "road_groups":
                labels_key["assigned_roads"] = subset.shape[1]
            tables[table].append(summarize(labels_key, daily, overall, roads, draws, cells))
        check(qc, table, sum(parts), total, total[:, 3:4])
        tables["concentration"].append(difference(dict(key, grouping=table, contrast="highest minus rest"),
                                                  parts[-1], sum(parts[:-1]), draws))
    point = metrics(total.sum(axis=0))
    for j, seed in enumerate(SEEDS):
        row = summarize(dict(key, omitted=seed), data["omit"][:, j], overall,
                        (road[:, :, 5] > 0).any(axis=0).sum(), cells=11742912)
        for name, value in zip(METRICS, point):
            row["original_"+name] = value
            row["change_"+name] = row[name]-value
        tables["leave_seed"].append(row)


def totals(tables, f, k, data, run, indices, samples, qc, comparisons):
    for i, (axis, start) in enumerate(AXES.items()):
        for scope, idx in indices.items():
            key = dict(freq=f, state=STATES[k], axis=axis, scope=scope)
            draws = samples[scope]
            road = data["road"][idx, k, i, 0]
            roads = (road[..., 5] > 0).any(axis=0).sum()
            for j, weight in enumerate(WEIGHTS):
                daily = data["total"][idx, k, i, j]
                overall = daily[:, 3].sum()
                labels = dict(key, weight=weight)
                row = summarize(labels, daily, overall, roads, draws, len(idx)*(288-start)*N)
                tables["summary"].append(row)
                for loc, day in enumerate(idx):
                    arr = daily[loc:loc+1]
                    tables["dates"].append(summarize(
                        dict(labels, date=run["dates"][day]), arr, overall,
                        (road[loc, :, 5] > 0).sum(), cells=(288-start)*N))
                    if j == 0:
                        keep = np.arange(len(idx)) != loc
                        rest = daily[keep]
                        tables["leave_date"].append(summarize(
                            dict(labels, omitted=run["dates"][day]), rest, rest[:, 3].sum(),
                            (road[keep, :, 5] > 0).any(axis=0).sum(), cells=len(rest)*(288-start)*N))
                if j != 0:
                    continue
                if not i and not k and scope == "all":
                    comparisons[("main", "all")][f] = daily
                raw, common = data["noise"][idx, k, start:].sum(axis=(0, 1))
                alt = row["TH"]+raw
                check(qc, "pooled_raw", raw, row["TN"]+common)
                row.update(raw_sum=raw, common_sum=common, raw=float(ratio(raw, row["W"])),
                           common=float(ratio(common, row["W"])), alternate_total=alt,
                           alternate_H_pct=float(ratio(100*row["TH"], alt)),
                           alternate_raw_pct=float(ratio(100*raw, alt)))
                if i and k:
                    continue
                blocks, t = spatial(road[..., 0], data["sum_d"][idx, k, i],
                                    data["within"][idx, k, i], daily,
                                    draws if not k else draws[:0], qc)
                shares = ratio(100*blocks[:, :, 0], t[:, 3:4])
                spatial_row = dict(labels, W=row["W"], TT=overall, TN=row["TN"], N_pct=row["N_pct"],
                                   valid=row["valid"], reason=row["reason"])
                for suffix in ("lo", "hi", "n"):
                    spatial_row["N_pct_"+suffix] = row["N_pct_"+suffix]
                for n, component in enumerate("UVL"):
                    spatial_row[component+"_pct"] = shares[0, n]
                    for col, field in enumerate(("TH", "TN", "TT")):
                        spatial_row[field+"_"+component] = blocks[0, n, col]
                if not k:
                    intervals(spatial_row, ["U_pct", "V_pct", "L_pct"], shares[1:])
                    intervals(spatial_row, ["H_U", "H_V", "H_L"],
                              ratio(blocks[1:, :, 0], t[1:, :1]))
                spatial_row.update({f"H_{c}": float(ratio(blocks[0, n, 0], row["W"]))
                                    for n, c in enumerate("UVL")})
                tables["spatial"].append(spatial_row)


def aggregate(folder, run, qc):
    tables = defaultdict(list)
    comparisons = defaultdict(dict)
    dates = run["dates"]
    indices = {name: np.array([dates.index(d) for d in days])
               for name, days in dict(all=dates, **run["splits"]).items()}
    rng = np.random.default_rng(RNG)
    samples = {}
    for scope, idx in indices.items():
        picks = rng.integers(len(idx), size=(BOOT, len(idx)))
        samples[scope] = np.eye(len(idx))[picks].sum(axis=1)
    np.savez_compressed(folder / "details/draws.npz", **samples)
    draws = samples["all"]
    with gzip.open(folder / "tables/city.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["freq", "date", "state", "slot", "seed", "city_y", "city_x", "p", "position",
                         "delta", "R", "R_minus_p", "aligned_lag", "reason"])
        for f in FREQ:
            data = load_days(folder / "details", run, f, qc)
            grid = schedule_grid(run, f, tables, data)
            if f == "30min":
                means = data["road"][indices["train"], 0, 0, 0, :, 0].sum(axis=0)/(20*288)
                require((means > 0).any(), "no train inflow")
                cuts = np.quantile(means[means > 0], [.5, .9])
                classes = (means > 0).astype(int)+(means > cuts[0])+(means > cuts[1])
                run["positive_road_quantiles"] = cuts.tolist()
                reference = data["total"][..., [0, 5, 6]].copy()
            require(np.array_equal(reference, data["total"][..., [0, 5, 6]]), "full mismatch")
            inflow_groups(tables, f, data, run, classes, means, draws, qc)
            for k, state in enumerate(STATES):
                valid = np.unpackbits(data["valid_bits"][:, k], count=N, axis=-1).astype(bool)
                require(np.array_equal(valid.sum(axis=2), data["slot"][:, k, :, 5]), "valid bits")
                city(writer, f, dates, k, data, grid)
                control_days(tables, run, data, f, k)
                totals(tables, f, k, data, run, indices, samples, qc, comparisons)
                slot_groups(tables, f, k, data, grid, valid, draws, qc, comparisons)
            del data
    for (group, jump), values in comparisons.items():
        for left, right in combinations(values, 2):
            tables["paired"].append(difference(dict(group=group, jump=jump, left=left, right=right),
                                                values[left], values[right], draws))
    for name, rows in tables.items():
        for row in rows:
            if "TH" in row:
                check(qc, "group_closure", row["TH"]+row["TN"], row["TT"])
        write_table(folder / "tables" / f"{name}.csv", rows)
    interval_rows = []
    for source in ("summary", "spatial", "controls", "paired", "boundary_differences"):
        for i, row in enumerate(tables[source]):
            for col in row:
                if col.endswith("_lo"):
                    field = col[:-3]
                    interval_rows.append(dict(source=source, row=i+1, field=field, point=row[field],
                                              lo=row[col], hi=row[field+"_hi"], n=row[field+"_n"]))
    tables["intervals"] = interval_rows
    write_table(folder / "tables/intervals.csv", interval_rows)
    return tables
