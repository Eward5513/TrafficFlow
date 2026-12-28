"""Apply direct SUMO edge and lane-path decisions to every original Tartu trip."""
import argparse
import csv
import gzip
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from experiment_archive import read, safe, sha

from .acquire import FILES
from .common import context, layout, log, now, write_json
from .network import connections, geometry, read_net
from .scan import EXPECTED, blocks, require, tables


def read_counts(folder, day, kind):
    with (folder / f"{day}_{kind}.csv").open(encoding="utf-8", newline="") as stream:
        if kind == "edges":
            return {r["edge_id"]: (int(r["events"]), int(r["trips"])) for r in csv.DictReader(stream)}
        return {(r["from_edge"], r["to_edge"]): (int(r["transfers"]), int(r["trips"]))
                for r in csv.DictReader(stream)}


def decisions(out, folder, net, geo, links):
    edges = net[0]
    edge_flags, pair_flags = {}, {}
    counts = read_counts(folder, "ALL", "edges")
    with (out / "edges.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_id", "events", "trips", "present", "direction", "passenger", "issues"])
        for k, (n, t) in counts.items():
            present = k in edges
            g = geo.get(k, {})
            direction = present and g["nodes"] and g["forward"] and g["same"]
            allowed = present and g["passenger"]
            reasons = []
            if not present:
                reasons.append("missing_edge")
            else:
                if not g["nodes"]:
                    reasons.append("node_mismatch")
                if not g["forward"]:
                    reasons.append("reverse_or_ambiguous")
                if not g["same"]:
                    reasons.append("geometry_mismatch")
                if not allowed:
                    reasons.append("edge_forbidden")
            edge_flags[k] = (present, direction, allowed, tuple(reasons))
            writer.writerow([k, n, t, present, direction, allowed, " ".join(reasons)])
    used = Counter()
    with (out / "pairs.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["from", "to", "transfers", "trips", "endpoints", "declared", "resolved",
                         "allowed", "via", "multiple_via", "issues"])
        for pair, (n, t) in read_counts(folder, "ALL", "pairs").items():
            a, b = pair
            joined = a in edges and b in edges and edges[a]["to"] == edges[b]["from"]
            c = links.get(pair, Counter())
            legal = joined and c["resolved"] > 0
            allowed = legal and c["allowed"] > 0
            reasons = []
            if not joined:
                reasons.append("disconnected")
            if not c["declared"]:
                reasons.append("no_connection")
            elif not c["resolved"]:
                reasons.append("broken_lane_path")
            elif not c["allowed"]:
                reasons.append("turn_forbidden")
            pair_flags[pair] = (joined, legal, allowed, tuple(reasons))
            used.update(c)
            writer.writerow([a, b, n, t, joined, c["declared"], c["resolved"], c["allowed"],
                             c["via"], c["multiple_via"], " ".join(reasons)])
    return edge_flags, pair_flags, used


def check_day(day, raw, out, folder, edge_flags, pair_flags):
    expected_edges = read_counts(folder, day, "edges")
    expected_pairs = read_counts(folder, day, "pairs")
    events, transfers, edge_trips, pair_trips = (Counter() for _ in range(4))
    trips = Counter(trips=0, events=0, single=0, single_present=0, single_direction=0,
                    single_passenger=0, present=0, direction=0, connected=0, passenger=0, failed=0)
    reasons = Counter()
    with (zipfile.ZipFile(raw / "data.zip") as z,
          gzip.open(out / (day+"_trips.csv.gz"), "xt", encoding="utf-8", newline="") as g,
          gzip.open(out / (day+"_failures.csv.gz"), "xt", encoding="utf-8", newline="") as bad,
          gzip.open(folder / (day+"_trips.csv.gz"), "rt", encoding="utf-8", newline="") as prior):
        w, detail = csv.writer(g), csv.writer(bad)
        w.writerow(["first_data_row", "events", "all_edges", "all_directions", "all_connections",
                    "all_passenger", "original_class", "issues"])
        detail.writerow(["first_data_row", "event_row", "edge_or_from", "to", "reason"])
        for group, old in zip(blocks(z, day), csv.DictReader(prior), strict=True):
            seq = [row[1] for row in group]
            first = trips["events"]+1
            require((first, len(seq)) == (int(old["first_data_row"]), int(old["events"])),
                    "Trip boundaries changed")
            pairs = list(pairwise(seq))
            unique_edges, unique_pairs = set(seq), set(pairs)
            events.update(seq)
            transfers.update(pairs)
            edge_trips.update(unique_edges)
            pair_trips.update(unique_pairs)
            e = [edge_flags[k] for k in unique_edges]
            p = [pair_flags[k] for k in unique_pairs]
            present = all(x[0] for x in e)
            directed = present and all(x[1] for x in e)
            connected = directed and all(x[1] for x in p)
            allowed = connected and all(x[2] for x in e) and all(x[2] for x in p)
            issues = set()
            if not allowed:
                for i, key in enumerate(seq):
                    for reason in edge_flags[key][3]:
                        detail.writerow([first, first+i, key, "", reason])
                        issues.add(reason)
                for i, pair in enumerate(pairs):
                    for reason in pair_flags[pair][3]:
                        detail.writerow([first, first+i, *pair, reason])
                        issues.add(reason)
                require(issues, "Unexplained trip failure")
                reasons.update(issues)
            w.writerow([first, len(seq), int(present), int(directed), int(connected), int(allowed),
                        "unknown", " ".join(sorted(issues))])
            trips["trips"] += 1
            trips["events"] += len(seq)
            trips["present"] += present
            trips["direction"] += directed
            trips["connected"] += connected
            trips["passenger"] += allowed
            trips["failed"] += not allowed
            if len(seq) == 1:
                trips["single"] += 1
                trips["single_present"] += present
                trips["single_direction"] += directed
                trips["single_passenger"] += allowed
    require((trips["trips"], trips["events"]) == EXPECTED[day], day)
    require({k: (n, edge_trips[k]) for k, n in events.items()} == expected_edges and
            {k: (n, pair_trips[k]) for k, n in transfers.items()} == expected_pairs, "Counts differ")
    return trips, reasons


def metric(passed, denominator, unknown=0):
    require(0 <= passed+unknown <= denominator and min(passed, unknown) >= 0, "Metric bounds")
    return dict(passed=passed, denominator=denominator, unknown=unknown,
                failed=denominator-passed-unknown,
                percent=100*passed/denominator if denominator and unknown != denominator else None)


def summarize(folder, day, trips, reasons, edge_flags, pair_flags):
    edges = read_counts(folder, day, "edges")
    pairs = read_counts(folder, day, "pairs")
    n, s = trips["trips"], trips["single"]
    m = {}
    for kind, counts, flags, labels in (
            ("edge", edges, edge_flags, ("present", "direction", "passenger")),
            ("pair", pairs, pair_flags, ("endpoints", "connection", "passenger"))):
        occurrences = "events" if kind == "edge" else "transfers"
        total = sum(v[0] for v in counts.values())
        require(total == trips["events"] - (n if kind == "pair" else 0), "Event conservation")
        for idx, label in enumerate(labels):
            good = [k for k in counts if flags[k][idx]]
            m[f"{kind}_{label}"] = metric(len(good), len(counts))
            m[f"{occurrences}_{label}"] = metric(sum(counts[k][0] for k in good), total)
        m[f"{kind}_original_class"] = metric(0, len(counts), len(counts))
        m[f"{occurrences}_original_class"] = metric(0, total, total)
    for k in ("present", "direction", "connected", "passenger"):
        m["trips_"+k] = metric(trips[k], n)
    for k in ("single_present", "single_direction", "single_passenger"):
        m[k] = metric(trips[k], s)
    m["trips_original_class"] = metric(0, n, trips["connected"])
    m["single_original_class"] = metric(0, s, trips["single_direction"])
    require(trips["failed"] == m["trips_passenger"]["failed"], "Trip failure union")
    return dict(date=day, metrics=m, failures_by_reason=dict(sorted(reasons.items())),
                affected_trips=trips["failed"], unknown_vehicle_class=n)


def main(calibration, trajectory=None):
    raw, _, audit = layout()
    cal = safe(audit / "calibration", calibration)
    package = read(cal / "package.json")
    prior = read(cal / "config.json")["prior_receipt"]
    if prior["status"] == "verified":
        require(trajectory, "Specify the new scan generation with --trajectory")
        folder = safe(audit / "trajectory", trajectory)
        require(read(folder / "config.json")["batch"] == audit.name and
                read(folder / "summary.json")["qc"] == "pass", "Incomplete current scan")
    else:
        require(not trajectory, "A partial delivery already pins the original trajectory scan")
        folder = Path(prior["trajectory"])
    net_path = Path(package["network_path"])
    require(sha(net_path) == package["extracted"][0]["sha256"], "Network changed")
    for name in ("data.zip", "edgeinfo.csv", "tartu_edge.csv"):
        require(sha(raw / name) == FILES[name][1], "CSV inputs changed")
    out = audit / "network" / now().replace(":", "")
    out.mkdir(parents=True)
    write_json(out / "config.json", dict(**context(), calibration=str(cal), trajectory=str(folder),
               network=str(net_path), network_sha256=sha(net_path), proj=shutil.which("proj"),
               class_assumption="passenger", original_class="unknown", workers=5,
               matching="exact directed IDs, ordered nodes and cm shape; at least one valid lane chain per turn"))
    info, ref = tables(raw)
    net = read_net(net_path)
    geo, reports = geometry(out, net, info, ref)
    links = connections(out, net)
    edge_flags, pair_flags, used = decisions(out, folder, net, geo, links)
    require(set(edge_flags) == set(info), "Trajectory edge set changed")
    write_json(out / "network.json", dict(**net[-1], geometry=reports, used_lane_paths=used,
                                          all_lane_paths=sum(links.values(), Counter())))
    log(out / "progress.jsonl", stage="network", edges=len(edge_flags), pairs=len(pair_flags),
        bad_edges=sum(bool(v[3]) for v in edge_flags.values()),
        bad_pairs=sum(bool(v[3]) for v in pair_flags.values()), **used)
    results, totals, issues = [], Counter(), Counter()
    with ProcessPoolExecutor(max_workers=5) as pool:
        tasks = {d: pool.submit(check_day, d, raw, out, folder, edge_flags, pair_flags) for d in EXPECTED}
        for day, task in tasks.items():
            trips, reasons = task.result()
            results.append(summarize(folder, day, trips, reasons, edge_flags, pair_flags))
            totals.update(trips)
            issues.update(reasons)
            log(out / "progress.jsonl", stage="day", date=day, **trips)
    results.append(summarize(folder, "ALL", totals, issues, edge_flags, pair_flags))
    with (out / "metrics.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "metric", "passed", "denominator", "percent", "unknown", "failed"])
        for result in results:
            for label, m in result["metrics"].items():
                w.writerow([result["date"], label, m["passed"], m["denominator"], m["percent"],
                            m["unknown"], m["failed"]])
    write_json(out / "summary.json", dict(qc="pass", daily_and_total=results))
    log(out / "progress.jsonl", stage="complete", generation=out.name, **totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration")
    parser.add_argument("--trajectory")
    args = parser.parse_args()
    main(args.calibration, args.trajectory)
