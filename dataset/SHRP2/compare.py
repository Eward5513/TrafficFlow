"""Network join, aligned audit matrices, exhaustive matched-time comparisons and group views."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import re

import networkx as nx
import numpy as np

from .common import CFG, STATES, coverage, csvin, csvout, distribution, log, read, record, require
from .states import check_states


def graph_metrics(graph):
    weak = sorted(map(len, nx.weakly_connected_components(graph)), reverse=True)
    strong = sorted(map(len, nx.strongly_connected_components(graph)), reverse=True)
    return dict(vertices=len(graph), arcs=graph.number_of_edges(), weak=len(weak), strong=len(strong),
                weak_sizes=weak, strong_sizes=strong, isolates=sorted(nx.isolates(graph)))


def adjacency(endpoints):
    start = defaultdict(list)
    for k, (a, b) in endpoints.items():
        start[a].append(k)
    return {(i, j) for i, (_, b) in endpoints.items() for j in start[b]}


def triple_table(folder):
    counts = Counter()
    for r in csvin(folder / "triples.csv"):
        counts[r["link_id"], r["upnode"], r["downnode"]] += int(r["records"])
    return counts


def network_check(out, counts, ref, order, known):
    observed = defaultdict(set)
    volume = Counter()
    reasons = Counter()
    issues = []
    for (i, a, b), n in sorted(counts.items()):
        observed[i].add((a, b))
        volume[i] += n
        status = ("unverified" if not known else "unknown" if i not in ref else
                  "match" if ref[i] == (a, b) else "reverse" if ref[i] == (b, a) else "wrong_endpoints")
        reasons[status] += n
        if status != "match":
            issues.append((i, a, b, n, status))
    physical = nx.DiGraph()
    physical.add_edges_from((a, b) for _, a, b in counts if a and b)
    consistent = {i: next(iter(p)) for i, p in observed.items() if i and len(p) == 1}
    road = nx.DiGraph()
    road.add_nodes_from(observed)
    road.add_edges_from(adjacency(consistent))
    missing = [k for k in order if k not in volume]
    conflicts = {k: sorted(p) for k, p in observed.items() if len(p) > 1}
    match = sum(k in ref and ref[k] == p for k, p in consistent.items())
    csvout(out / "unobserved.csv", ["link_id"], ((k,) for k in missing))
    csvout(out / "network_issues.csv", ["link_id", "upnode", "downnode", "n", "classification"], issues)
    csvout(out / "link_counts.csv", ["link_id", "records"], ((i, volume[i]) for i in order))
    result = dict(links=len(observed), nodes=len(physical), rows=sum(volume.values()), row_classes=dict(reasons),
        conflicts=conflicts, missing=missing, matches=match if known else None,
        unmatched_ids=sorted(set(observed)-set(ref)) if known else None,
        link_rate=match/len(observed) if known and observed else None,
        row_rate=reasons["match"]/sum(volume.values()) if known and volume else None,
        physical=graph_metrics(physical), road=graph_metrics(road),
        zero=len(missing), one_to_ten=sum(1 <= n <= 10 for n in volume.values()),
        eleven_to_100=sum(11 <= n <= 100 for n in volume.values()),
        volume=distribution([volume[k] for k in order]))
    record(out / "network.json", result)
    return result


def turn_check(out, turns, topo, moves, endpoints):
    classes = defaultdict(Counter)
    details = []
    for (a, b, connected, continuous), n in sorted(turns.items()):
        pair = (a, b)
        reverse = a in endpoints and b in endpoints and endpoints[a] == endpoints[b][::-1]
        flags = {"all": True, "time_contiguous": continuous, "connected": connected,
                 "topology": pair in topo, "unreachable": pair not in topo, "reverse": reverse,
                 "listed": pair in moves, "other_unlisted": pair in topo and pair not in moves and not reverse}
        for key, include in flags.items():
            if include:
                classes[key][pair] += n
        details.append((a, b, int(connected), int(continuous), n, int(pair in topo), int(reverse), int(pair in moves)))
    csvout(out / "turn_join.csv", "from to connected time_contiguous rows topology reverse listed".split(), details)
    stats = {k: dict(types=len(v), occurrences=sum(v.values())) for k, v in classes.items()}
    record(out / "turns.json", stats)
    return stats


def vehicle_forms(folder, stats):
    """Audit the original spelling, without inferring an ID from its components."""
    ids = set()
    counts = defaultdict(Counter)
    unusual = []
    conventional = re.compile(r"[0-9]+_[0-9]+")
    for row in csvin(folder / "vehicles.csv"):
        key = row["vehid"]
        ids.add(key)
        kind = ("digit_underscore_digit" if conventional.fullmatch(key) else "digits" if key.isdecimal()
                else "trailing_underscore" if key.endswith("_") else "other")
        counts[kind].update(vehicles=1, rows=int(row["rows"]), abnormal=int(row["anomaly"]))
        if kind != "digit_underscore_digit":
            unusual.append((key, kind, row["rows"], row["first_tick"], row["last_tick"], row["anomaly"]))
    csvout(folder / "unusual_ids.csv", ["vehid", "form", "rows", "first_tick", "last_tick", "anomaly"], unusual)
    stats["id_forms"] = dict(counts)
    stats["unusual_examples"] = unusual[:3]
    require(len(ids) == stats["vehicles"] and sum(v["rows"] for v in counts.values()) == stats["valid"],
            "vehicle table collision or missing rows")
    return ids


def align(folder, order, stats):
    with np.load(folder / "intervals.npz", allow_pickle=False) as data:
        raw = data["counts"]
        axis = data["link_ids"].tolist()
        mask, core = data["valid"], data["recommended"]
    index = {k: i for i, k in enumerate(order)}
    cube = np.zeros((len(raw), len(order), 4), dtype=np.int32)
    require(raw.max() <= np.iinfo(np.int32).max and len(axis) == len(set(axis)), "inconsistent axis")
    cols = [index[k] for k in axis]
    cube[:, cols, :] = raw
    path = folder / "states.npz"
    np.savez_compressed(path, counts=cube, link_ids=order, minutes=np.arange(len(cube))*5,
                        channels=STATES, valid=mask, recommended=core)
    check_states(path, stats)
    with np.load(path, allow_pickle=False) as data:
        require(data["link_ids"].tolist() == order and np.array_equal(data["counts"][:, cols], raw),
                "matrix readback mismatch")
    ids = vehicle_forms(folder, stats)
    weather = defaultdict(set)
    for item in csvin(folder / "weather.csv"):
        weather[int(item["tick"])].add(tuple(item[k] for k in ("vis", "snow", "prec")))
    stats["weather_start"] = sorted(weather[min(weather)])
    stats["weather_end"] = sorted(weather[max(weather)])
    stats["weather_positive"] = {}
    for j, field in enumerate(("vis", "snow", "prec")):
        ticks = [k for k, options in weather.items() if any(float(v[j]) > 0 for v in options)]
        stats["weather_positive"][field] = dict(ticks=len(ticks), first=min(ticks, default=None),
                                                last=max(ticks, default=None))
    bins = list(csvin(folder / "five_minutes.csv"))
    stats["loading"] = dict(last_first_vehicle_bin=max(int(r["minute"]) for r in bins if int(r["first"])),
        first_bin_entries=int(bins[0]["inflow"]), final_bin_entries=int(bins[-1]["inflow"]),
        final_bin_exits=int(bins[-1]["outflow"]), no_entries_core=sum(
            r["recommended"] == "1" and r["inflow"] == "0" for r in bins),
        no_entries_full=sum(r["valid"] == "1" and r["inflow"] == "0" for r in bins))
    return dict(cube=cube, mask=mask, core=core, ids=ids, weather=weather)


def compare_pair(a, b, views, order):
    left, right = views[a], views[b]
    n = min(len(left["mask"]), len(right["mask"]))
    mask = left["mask"][:n] & right["mask"][:n]
    x, y = left["cube"][:n][mask], right["cube"][:n][mask]
    f, g = (v[:, :, 0].sum(axis=1) for v in (x, y))
    same = x == y
    used = (x != 0) | (y != 0)
    full = mask.copy()
    full[mask] = same.all(axis=(1, 2))
    identical_runs = coverage(full)
    duplicates = []
    for start, end in identical_runs["runs"]:
        if end-start < 60:
            continue
        segment = left["cube"][start//5:end//5]
        duplicates.append(dict(start=start, end=end, sums=segment.sum(axis=(0, 1)).tolist(),
                               active_links=[order[i] for i in np.flatnonzero(segment.any(axis=(0, 2)))]))
    group = next((k for k, v in CFG["hypotheses"].items() if v == [a, b]), "")
    weather_ticks = sorted(k for k in left["weather"].keys() & right["weather"].keys()
                           if k//50 < n and mask[k//50])
    mismatches = [k for k in weather_ticks if left["weather"][k] != right["weather"][k]]
    common_ids = left["ids"] & right["ids"]
    row = dict(day1=a, day2=b, hypothesis=group, common=coverage(mask), identical=identical_runs,
               identical_core=coverage(full & left["core"][:n] & right["core"][:n]), duplicate_detail=duplicates,
               corr=float(np.corrcoef(f, g)[0, 1]) if len(f) and f.std() and g.std() else None,
               in1=int(f.sum()), in2=int(g.sum()), diff=int(g.sum()-f.sum()),
               l1=int(np.abs(g-f).sum()), shared_ids=len(common_ids), id_examples=sorted(common_ids)[:3],
               weather_ticks=len(weather_ticks), weather_mismatch=len(mismatches),
               weather_examples=mismatches[:5], first_min=int(np.flatnonzero(mask)[0]*5) if mask.any() else None,
               first_in_equal=bool(len(x) and same[0, :, 0].all()),
               first_different_links=int((~same[0, :, 0]).sum()) if len(x) else None,
               first_l1=int(np.abs(x[0, :, 0]-y[0, :, 0]).sum()) if len(x) else None)
    if len(x) and not same.all():
        t, road, k = (int(i) for i in np.unravel_index((~same).argmax(), same.shape))
        row["first_difference"] = [int(np.flatnonzero(mask)[t])*5, road, STATES[k], int(x[t, road, k]), int(y[t, road, k])]
    for k, channel in enumerate(STATES):
        eq = same[:, :, k]
        nz = used[:, :, k]
        row[channel] = dict(cells=eq.size, equal=int(eq.sum()), rate=float(eq.mean()) if eq.size else None,
                            active=int(nz.sum()), active_equal=int((eq & nz).sum()),
                            active_rate=float(eq[nz].mean()) if nz.any() else None)
    return row


def group_view(days, stats, views):
    result = dict(days=days, raw=sum(stats[d]["raw"] for d in days),
                  valid=sum(stats[d]["valid"] for d in days), vehicles=sum(stats[d]["vehicles"] for d in days),
                  abnormal=sum(stats[d]["abnormal_vehicles"] for d in days),
                  full_windows=sum(stats[d]["full"]["windows"] for d in days),
                  core_windows=sum(stats[d]["core"]["windows"] for d in days))
    periods = []
    for a, b in CFG["periods_min"]:
        totals = []
        shares = []
        count = 0
        for d in days:
            data = views[d]
            f = data["cube"][:, :, 0].sum(axis=1)
            t = np.arange(len(f))*5
            mask = data["core"] & (t >= a) & (t < b)
            count += int(mask.sum())
            totals.append(int(f[mask].sum()))
            shares.append(float(f[mask].sum()/max(1, f[data["core"]].sum())))
        periods.append(dict(start=a, end=b, bins=count, inflow=sum(totals), mean=float(np.mean(totals)),
                            mean_share=float(np.mean(shares)), totals=totals, shares=shares))
    result["periods"] = periods
    return result


def summarize(root, days, network):
    stats = {d: read(root / d / "summary.json") for d in days}
    triples = {d: triple_table(root / d) for d in days}
    union = sum(triples.values(), Counter())
    common_links = set.intersection(*({i for i, a, b in triples[d]} for d in days))
    common_nodes = set.intersection(*({v for _, a, b in triples[d] for v in (a, b)} for d in days))
    observed = defaultdict(set)
    for i, a, b in union:
        observed[i].add((a, b))
    unambiguous = {i: next(iter(p)) for i, p in observed.items() if i and len(p) == 1}
    if network:
        base = Path(network["root"])
        links = list(csvin(base / "links.csv"))
        reference = {r["link_id"]: (r["upnode"], r["downnode"]) for r in links}
        lengths = {r["link_id"]: float(r["length_m"]) for r in links}
        moves = {(r["from_link"], r["to_link"]) for r in csvin(base / "movement.csv")}
        roads = list(reference)
    else:
        reference, moves, roads = unambiguous, set(), []
        csvout(root / "observed_only.csv", ["link_id", "upnode", "downnode", "records"],
               ((*k, n) for k, n in sorted(union.items())))
    topo = adjacency(reference)
    order = roads + sorted(set(observed)-set(roads)-{""}, key=lambda v: (len(v), v))
    csvout(root / "link_index.csv", ["index", "link_id", "ams"], ((i, k, int(i < len(roads))) for i, k in enumerate(order)))
    both = root / "intersection"
    both.mkdir()
    intersection = network_check(both, Counter({k: n for k, n in union.items() if k[0] in common_links}),
                                 reference, order, bool(network))
    intersection["common_physical_nodes"] = len(common_nodes)
    overall = network_check(root, union, reference, order, bool(network))
    record(root / "common_nodes.json", sorted(common_nodes))
    if network:
        require(len(topo) == 16255 and len(moves) == 12163 and moves <= topo, "AMS readback")
        for graph, arcs in [("topology", topo), ("movement", moves)]:
            graph_obj = nx.DiGraph()
            graph_obj.add_nodes_from(roads)
            graph_obj.add_edges_from(arcs)
            overall[graph] = graph_metrics(graph_obj)
        physical = nx.DiGraph()
        physical.add_nodes_from(r["node_id"] for r in csvin(base / "nodes.csv"))
        physical.add_edges_from(reference.values())
        overall["ams_physical"] = graph_metrics(physical)
    views = {}
    all_turns = Counter()
    for d, st in stats.items():
        folder = root / d
        log("align", d)
        st["network"] = network_check(folder, triples[d], reference, order, bool(network))
        require(st["network"]["rows"] == st["raw"], "triple count")
        if network and st["raw"] == st["valid"] and st["network"]["row_rate"] == 1:
            km = sum(n*lengths[k] for (k, _, _), n in triples[d].items())/1000
            minutes = st["duration_min"]["mean"]*st["raw"]
            if minutes > 0:
                st["time_scale"] = dict(model_km=km, interval_minutes=minutes,
                                        kmh_if_minute=60*km/minutes, kmh_if_second=3600*km/minutes)
        turns = Counter()
        for row in csvin(folder / "observed_turns.csv"):
            turns[row["from_link"], row["to_link"], row["connected"] == "1", row["time_contiguous"] == "1"] += int(row["n"])
        all_turns.update(turns)
        st["turns"] = turn_check(folder, turns, topo, moves, reference)
        views[d] = align(folder, order, st)
        record(folder / "audit.json", st)
    overall["turns"] = turn_check(root, all_turns, topo, moves, reference)
    pairs = [compare_pair(a, b, views, order) for a, b in combinations(days, 2)]
    record(root / "pairs.json", pairs)
    record(root / "priority_pairs.json", [p for p in pairs if p["hypothesis"]])
    csvout(root / "pairs.csv", ["a", "b", "group", "bins", "correlation", "difference", "equal_bins",
                                "longest_min", "windows", *[x+k for k in STATES for x in ("all_", "nonzero_")]],
           ((p["day1"], p["day2"], p["hypothesis"], p["common"]["bins"], p["corr"], p["diff"],
             p["identical"]["bins"], p["identical"]["longest_min"], p["identical"]["windows"],
             *[p[k][key] for k in STATES for key in ("rate", "active_rate")]) for p in pairs))
    special = CFG["hypotheses"]["D"]
    groups = {k: group_view(v, stats, views) for k, v in
              [("all", days), ("candidate", [d for d in days if d not in special]),
               ("D", [d for d in days if d in special])] if v}
    record(root / "groups.json", groups)
    record(root / "combined.json", dict(union=overall, intersection=intersection))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    for d, v in views.items():
        t = np.arange(len(v["mask"]))*5
        f = v["cube"][:, :, 0].sum(axis=1).astype(float)
        for ax, y in zip(axes, (f, f/max(1, f[v["core"]].sum()))):
            ax.plot(t, np.where(v["mask"], y, np.nan), "--" if d in special else "-", label=d)
            ax.axvline(1080, c="grey", lw=.4)
    axes[0].set_ylabel("Entries per 5 min")
    axes[1].set_ylabel("Fraction of core volume")
    axes[1].set_xlabel("Simulation minute")
    axes[0].legend(ncol=5)
    fig.savefig(root / "inflow.png", dpi=150)
    plt.close(fig)
    return stats, pairs, groups, overall, intersection
