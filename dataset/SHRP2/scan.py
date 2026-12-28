"""Scene-wide row reconciliation and trajectory checks on dictionary-encoded CSV."""
from collections import Counter
import csv
import re

import numpy as np

from .common import FIELDS, TOL, csvout, distribution, norm, num, progress, read, record, require
from .states import frequency, joint, states


def duplicates(raw):
    # Three necessary keys narrow the search. Compare all eleven raw strings, including
    # time spelling, and count only copies after the first CSV record.
    order = np.lexsort((raw[:, 5], raw[:, 4], raw[:, 0]))
    same = np.ones(len(order)-1, dtype=bool)
    for col in (0, 4, 5):
        val = raw[order, col]
        same &= val[1:] == val[:-1]
    result = np.zeros(len(order), bool)
    result[order[1:][same]] = result[order[:-1][same]] = True
    candidates = np.flatnonzero(result)
    if len(candidates):
        _, first = np.unique(raw[candidates], axis=0, return_index=True)
        result[candidates[first]] = False
    return result


def raw_checks(folder, enc, day):
    schema = read(enc / "schema.json")
    raw = np.memmap(enc / "codes.bin", dtype="<u4", mode="r", shape=(schema["records"], len(FIELDS)))
    names = {k: read(enc / (k+".json")) for k in FIELDS}
    raw_names = [names[k] for k in FIELDS]
    stats = dict(day=day, schema=schema, fields={}, anomalies={})
    valid = np.ones(len(raw), bool)
    reasons = np.zeros(len(raw), np.uint32)
    bad = np.zeros(len(raw), bool)
    bad[[int(r)-1 for r in schema["bad_records"]]] = True
    if schema["missing"] or schema["duplicate_columns"]:
        bad[:] = True
    codes = {}
    detail = folder / "diagnostics"
    detail.mkdir()

    def mark(label, mask, reject=False):
        loc = np.flatnonzero(mask)
        stats["anomalies"][label] = dict(rows=len(loc), denominator=len(raw), quarantine=reject,
            examples=[dict(record=int(i+1), fields=[values[j] for values, j in zip(raw_names, raw[i])])
                      for i in loc[:3]])
        if len(loc):
            np.save(detail / f"{label}.npy", (loc+1).astype(np.uint32))
        if reject:
            valid[mask] = False
            codes[label] = 1 << len(codes)
            reasons[mask] |= codes[label]

    mark("bad_record", bad, True)
    ids = {}
    values = {}
    for j, field in enumerate(FIELDS):
        lookup = names[field]
        column = raw[:, j]
        counts = frequency(column, len(lookup))
        mark("blank_"+field, np.array([not v.strip() for v in lookup])[column], True)
        fieldstats = stats["fields"][field] = dict(distinct=int(np.count_nonzero(counts)), empty=int(counts[0]))
        if field == "vehid":
            fieldstats.update(lengths=dict(Counter(map(len, lookup[1:]))),
                              leading_zero_ids=sum(v.startswith("0") for v in lookup[1:]))
            for label, func in [("scientific_id", lambda v: re.fullmatch(r"[+-]?\d+\.?\d*[Ee][+-]?\d+", v)),
                                ("whitespace_id", lambda v: v.strip() != v)]:
                mark(label, np.array([bool(func(v)) for v in lookup])[column])
            continue
        if field in ("upnode", "downnode", "link_id", "day_id"):
            keys = [norm(v) for v in lookup]
            mark("noninteger_"+field, np.array([bool(v) and not k for k, v in zip(keys, lookup)])[column], True)
            mark("leading_zero_"+field, np.array([bool(re.match(r"^[+-]?0\d", v)) for v in lookup])[column])
            aliases = Counter(k for k in keys if k)
            fieldstats["many_to_one"] = sum(n > 1 for n in aliases.values())
            mark("alias_"+field, np.array([aliases[k] > 1 for k in keys])[column])
            ids[field] = keys
            if field == "day_id":
                mark("wrong_day", np.array([k != norm(day) for k in keys])[column], True)
        else:
            numbers = np.array([num(v) for v in lookup])
            mark("nonfinite_"+field, (~np.isfinite(numbers) & (np.arange(len(lookup)) != 0))[column], True)
            series = values[field] = numbers[column]
            fieldstats["value"] = distribution(series)
            if field in ("start_time", "end_time", "link_tt"):
                for step in ((.1, .01, .001, .0001) if field == "link_tt" else (.1,)):
                    delta = np.abs(series-np.rint(series/step)*step)
                    fieldstats[str(step)] = dict(deviation=distribution(delta),
                                                 above_tolerance=int((delta > TOL).sum()))
                if field != "link_tt":
                    mark("off_tick_"+field, delta > TOL, True)
        csvout(folder / (field+"_values.csv"), ["raw", "integer_text", "rows"],
               ((v, ids[field][i] if field in ids else "", counts[i]) for i, v in enumerate(lookup) if counts[i]))
    s, e, tt = (values[k] for k in FIELDS[4:7])
    elapsed = e-s
    diff = elapsed-tt
    stats["duration_min"] = distribution(elapsed)
    stats["tt_delta_min"] = distribution(diff)
    stats["tt_abs_delta_min"] = distribution(np.abs(diff))
    mark("negative_duration", e < s, True)
    mark("negative_tt", tt < 0)
    mark("outside_origin", s < -TOL, True)
    mark("tt_discrepancy_gt_tick", np.abs(diff) > .1+TOL)
    mark("longer_than_30min", elapsed > 30+TOL)
    mark("zero_with_positive_tt", (np.rint(e*10) == np.rint(s*10)) & (tt > 0))
    mark("duplicate", dup := duplicates(raw))
    pattern, counts = np.unique(reasons, return_counts=True)
    stats.update(reason_bits=codes, reason_intersections=dict(zip(map(str, pattern), counts.tolist())),
                 valid=int(valid.sum()), quarantined=int((~valid).sum()), raw=len(raw))
    require(stats["valid"] + stats["quarantined"] == len(raw) and valid.any(), "no usable rows")
    if not valid.all():
        np.save(detail / "reasons.npy", reasons)
    # Include every raw triple in network checks, even for invalid time or vehicle fields.
    (a, b, c), count = joint(tuple(raw[:, j] for j in (3, 1, 2)), [len(raw_names[j]) for j in (3, 1, 2)])
    csvout(folder / "triples.csv", ["link_id", "upnode", "downnode", "records"],
           ((ids["link_id"][i], ids["upnode"][j], ids["downnode"][k], n)
            for i, j, k, n in zip(a, b, c, count)))
    node_order = sorted(set(ids["upnode"]+ids["downnode"])-{""})
    order = sorted(set(ids["link_id"])-{""}, key=lambda v: (len(v), v))

    def translate(field, positions):
        table = {k: i for i, k in enumerate(positions)}
        mapping = np.array([table.get(k, -1) for k in ids[field]], dtype=np.int32)
        return mapping[raw[valid, FIELDS.index(field)]]

    return stats, names["vehid"], order, dict(
        row=(np.flatnonzero(valid)+1).astype(np.uint32), vehicle=raw[valid, 0],
        link=translate("link_id", order), up=translate("upnode", node_order), down=translate("downnode", node_order),
        s=np.rint(s[valid]*10).astype(np.int64), e=np.rint(e[valid]*10).astype(np.int64),
        duplicate=dup[valid], weather=raw[valid, 8:], weather_keys=raw_names[8:])


def overlaps(folder, x, order):
    """Enumerate positive intersections, including nested intervals, stopping at prefix maxima."""
    sel = order[x["e"][order] > x["s"][order]]
    veh, start, end = [x[k][sel] for k in ("vehicle", "s", "e")]
    width = int(end.max(initial=0))+1
    base = veh.astype(np.int64)*width
    prefix = np.maximum.accumulate(end+base)
    hit = np.flatnonzero(start[1:]+base[1:] < prefix[:-1])+1
    later = np.zeros(len(order), bool)
    later[sel[hit]] = True
    counts = Counter()
    involved = np.zeros(len(order), bool)
    samples = []
    with (folder / "positive_overlaps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["earlier_record", "later_record", "different_link", "intersection_ticks"])
        for j in hit:
            i = j-1
            while i >= 0 and prefix[i] > start[j]+base[j]:
                if end[i] > start[j]:
                    a, b = sel[i], sel[j]
                    different = bool(x["link"][a] != x["link"][b])
                    counts[different] += 1
                    involved[a] = involved[b] = True
                    item = [int(x["row"][a]), int(x["row"][b]), int(different), int(min(end[i], end[j])-start[j])]
                    writer.writerow(item)
                    if len(samples) < 5:
                        samples.append(item)
                i -= 1
    sizes = frequency(veh, int(x["vehicle"].max())+1)
    return later, dict(different_link=counts[True], same_link=counts[False],
        possible_positive_pairs=int((sizes*(sizes-1)//2).sum()), affected_records=int(involved.sum()),
        affected_vehicles=len(np.unique(veh[hit])), examples=samples)


def paths(folder, stats, ids, links, x):
    veh, s, e, up, down, link, rn = [x[k] for k in ("vehicle", "s", "e", "up", "down", "link", "row")]
    order = np.lexsort((e, s, veh))  # stable sort, input already in logical record order
    first = np.r_[True, np.diff(veh[order]) != 0]
    starts = np.flatnonzero(first)
    vehicles = veh[order[starts]]
    sizes = np.diff(np.r_[starts, len(order)])
    begin = s[order[starts]]
    finish = np.maximum.reduceat(e[order], starts)
    later, overlap = overlaps(folder, x, order)
    stats.update(vehicles=len(vehicles), segments_per_vehicle=distribution(sizes),
                 observed_minutes=distribution((finish-begin)/10), single_link=int((sizes == 1).sum()),
                 positive_overlaps=overlap, pairs=len(order)-len(vehicles),
                 zero_duration=int((s == e).sum()))
    suspicious = np.zeros(len(ids), bool)
    uncertain = np.zeros(len(ids), bool)
    flags = folder / "diagnostics"

    def compare(sort, label):
        a = sort[:-1][~first[1:]]
        b = sort[1:][~first[1:]]
        require(len(a) == stats["pairs"] and np.array_equal(veh[a], veh[b]), "vehicle boundary")
        gap = s[b]-e[a]
        broken = down[a] != up[b]
        reverse = ~broken & (up[a] == down[b])
        anomalies = broken | (gap != 0)
        data = dict(gap_ticks=distribution(gap))
        counters, amounts = np.unique(gap, return_counts=True)
        csvout(folder / f"gaps_{label}.csv", ["ticks", "pairs"], zip(counters, amounts))

        def evidence(key, mask):
            left, right = a[mask], b[mask]
            data[key] = dict(pairs=len(left), vehicles=len(np.unique(veh[right])),
                             records=len(np.unique(np.r_[left, right])),
                             examples=np.column_stack((rn[left[:3]], rn[right[:3]])).tolist())
            if len(left):
                np.save(flags / f"{label}_{key}.npy", np.column_stack((rn[left], rn[right])))

        evidence("disconnected", broken)
        evidence("positive_gap", gap > 0)
        evidence("negative_gap", gap < 0)
        evidence("abnormal", anomalies)
        evidence("tied_start", s[a] == s[b])
        evidence("tied_both", (s[a] == s[b]) & (e[a] == e[b]))
        evidence("zero_chain", (s[a] == e[a]) & (s[b] == e[b]) & (gap == 0))
        evidence("reverse", reverse)
        evidence("order_inversion", s[a] > s[b])
        stats[label] = data
        if label == "sorted":
            suspicious[veh[b[anomalies]]] = True
            uncertain[veh[b[(s[a] == s[b]) & (e[a] == e[b])]]] = True
            (u, v, connected, continuous), counts = joint(
                (link[a], link[b], (~broken).astype(int), (gap == 0).astype(int)),
                (len(links), len(links), 2, 2))
            csvout(folder / "observed_turns.csv", ["from_link", "to_link", "connected", "time_contiguous", "n"],
                   ((links[i], links[j], k, t, n) for i, j, k, t, n in zip(u, v, connected, continuous, counts)))
            require(int(counts.sum()) == stats["pairs"], "lost turns")

    original = np.argsort(veh, kind="stable")
    compare(original, "original")
    compare(order, "sorted")
    changed = original != order
    by_link = np.lexsort((link, veh))
    repeat = by_link[1:][(np.diff(veh[by_link]) == 0) & (np.diff(link[by_link]) == 0)]
    if len(repeat):
        np.save(flags / "repeat_link.npy", rn[repeat])
    suspicious[veh[later | x["duplicate"]]] = True
    stats.update(reordered_vehicles=len(np.unique(veh[order[changed]])), repeated_visits=len(repeat),
                 revisit_vehicles=len(np.unique(veh[repeat])), ambiguous_vehicles=int(uncertain.sum()),
                 abnormal_vehicles=int(suspicious.sum()), abnormal_vehicle_rows=int(suspicious[veh].sum()),
                 abnormal_fraction=float(suspicious.sum()/len(vehicles)))
    csvout(folder / "vehicles.csv", ["vehid", "rows", "first_tick", "last_tick", "anomaly", "tied_both"],
           ((ids[i], n, a, b, int(suspicious[i]), int(uncertain[i])) for i, n, a, b in zip(
               vehicles, sizes, begin, finish)))
    return begin, finish


def scan(day, enc, folder, version):
    progress(folder, "fields", day=day)
    stats, ids, links, x = raw_checks(folder, enc, day)
    stats["code"] = version
    progress(folder, "paths", day=day, raw=stats["raw"], valid=stats["valid"])
    begin, finish = paths(folder, stats, ids, links, x)
    progress(folder, "intervals", day=day, vehicles=stats["vehicles"], pairs=stats["pairs"])
    states(folder, stats, links, x, begin, finish)
    progress(folder, "complete", day=day, qc=stats["qc"])
    record(folder / "summary.json", stats)
    return stats
