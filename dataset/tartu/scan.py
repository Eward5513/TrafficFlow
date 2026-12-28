"""Read the pinned Tartu trajectory release once per day, in physical CSV order."""
import csv
import gzip
import io
import json
import math
import re
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, pairwise
from operator import itemgetter

from .acquire import FILES
from .common import check_file, context, layout, log, now, write_json

EXPECTED = {
    "2023-06-01": (101023, 5048101), "2023-06-03": (78873, 3974476),
    "2023-06-05": (99409, 4971951), "2023-06-06": (95665, 4775238),
    "2023-06-07": (92727, 4632569), "2023-06-09": (101373, 5071553),
    "2023-06-10": (79813, 4018481), "2023-06-11": (72581, 3658016),
    "2023-06-13": (98275, 4907062), "2023-06-14": (88411, 4428731),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, fields):
    seen = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        require(reader.fieldnames == fields.split(), "Unexpected table header")
        for row in reader:
            key = row["edge_id"]
            require(all(row.values()) and key not in seen, "Empty field or duplicate edge")
            shape = row["shape"]
            require(shape.startswith("LINESTRING (") and shape.endswith(")"), "Invalid WKT")
            points = tuple(tuple(map(float, s.split())) for s in shape[12:-1].split(","))
            require(len(points) >= 2 and all(-180 <= x <= 180 and -90 <= y <= 90
                                           for x, y in points), "Invalid lon/lat")
            seen[key] = dict(row, points=points)
    return seen


def tables(raw):
    return (table(raw / "edgeinfo.csv", "edge_id source target shape"),
            table(raw / "tartu_edge.csv", "edge_id shape"))


def compare_tables(out, edges, ref):
    shared = edges.keys() & ref.keys()
    exact = {k for k in shared if edges[k]["shape"] == ref[k]["shape"]}
    geometry = {k for k in shared if edges[k]["points"] == ref[k]["points"]}
    with (out / "table_differences.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_id", "in_edgeinfo", "in_tartu_edge", "same_ordered_points"])
        for k in sorted((edges.keys() | ref.keys()) - exact):
            writer.writerow([k, int(k in edges), int(k in ref), int(k in geometry) if k in shared else ""])
    return dict(edgeinfo=len(edges), tartu_edge=len(ref), duplicate_ids=[0, 0],
                distinct_ordered_shapes=[len({row["points"] for row in t.values()})
                                         for t in (edges, ref)],
                shared=len(shared), edgeinfo_only=len(edges) - len(shared),
                reference_only=len(ref) - len(shared), identical_wkt=len(exact),
                identical_ordered_points=len(geometry))


def blocks(archive, day):
    with archive.open(f"data/{day}_count.csv") as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""), strict=True)
        require(next(reader) == ["vehicle_id", "edge_id", "time", "hour"], "Unexpected event header")
        # groupby consumes a continuous iterator across text and ZIP buffers.
        # Fail closed if a vehicle recurs, so no second block can inflate trip counts.
        seen = set()
        for vehicle, events in groupby(reader, itemgetter(0)):
            require(vehicle and vehicle not in seen, f"Empty or recurring vehicle block on {day}")
            seen.add(vehicle)
            yield events


def scan_day(day, raw, out, endpoints, reference):
    stats = Counter(trips=0, events=0, transfers=0, single=0, backward=0, backward_trips=0,
                    equal_time=0, same_second=0, hour_mismatch=0, hour_mod24_mismatch=0,
                    events_ge_86400=0, noncontiguous_ids=0, all_edges_in_both=0,
                    all_edges_in_info=0, all_edges_in_ref=0, all_pairs_join=0,
                    all_tables_pass=0, single_pass=0, between_block_decreases=0)
    edge_count, pair_count, edge_trips, pair_trips = (Counter() for _ in range(4))
    tmin, tmax, hmin, hmax = math.inf, -math.inf, math.inf, -math.inf
    previous = None
    with (zipfile.ZipFile(raw / "data.zip") as z,
          gzip.open(out / (day + "_trips.csv.gz"), "xt", encoding="utf-8", newline="") as g):
        writer = csv.writer(g)
        writer.writerow(["first_data_row", "events", "first_event_s", "last_event_s",
                         "backward", "same_time", "missing_info", "missing_ref", "unjoined"])
        for rows in blocks(z, day):
            seq, times = [], []
            for _, edge, time, hour in rows:
                t, h = float(time), int(hour)
                require(edge and math.isfinite(t), "Invalid edge or time")
                seq.append(edge)
                times.append(t)
                tmin, tmax = min(tmin, t), max(tmax, t)
                hmin, hmax = min(hmin, h), max(hmax, h)
                if h != t // 3600:
                    stats["hour_mismatch"] += 1
                if h != (t // 3600) % 24:
                    stats["hour_mod24_mismatch"] += 1
                if t >= 86400:
                    stats["events_ge_86400"] += 1
            pairs = list(pairwise(seq))
            unique_edges, unique_pairs = set(seq), set(pairs)
            edge_count.update(seq)
            pair_count.update(pairs)
            edge_trips.update(unique_edges)
            pair_trips.update(unique_pairs)
            missing_info = {e for e in unique_edges if e not in endpoints}
            missing_ref = unique_edges.difference(reference)
            disconnected = sum(1 for a, b in pairs if a not in endpoints or b not in endpoints
                               or endpoints[a][1] != endpoints[b][0])
            backward = tied = same_second = 0
            for a, b in pairwise(times):
                backward += b < a
                tied += b == a
                same_second += int(b) == int(a)
            writer.writerow([stats["events"] + 1, len(seq), times[0], times[-1], backward,
                             tied, len(missing_info), len(missing_ref), disconnected])
            stats["trips"] += 1
            stats["events"] += len(seq)
            stats["transfers"] += len(pairs)
            stats["backward"] += backward
            stats["backward_trips"] += backward > 0
            stats["between_block_decreases"] += previous is not None and times[0] < previous
            previous = times[-1]
            stats["equal_time"] += tied
            stats["same_second"] += same_second
            stats["all_edges_in_info"] += not missing_info
            stats["all_edges_in_ref"] += not missing_ref
            stats["all_edges_in_both"] += not (missing_info or missing_ref)
            stats["all_pairs_join"] += not disconnected
            passed = not (disconnected or missing_info or missing_ref)
            stats["all_tables_pass"] += passed
            stats["single"] += len(seq) == 1
            stats["single_pass"] += len(seq) == 1 and passed
    require((stats["trips"], stats["events"]) == EXPECTED[day], f"Daily totals differ on {day}")
    limits = dict(min_s=tmin, max_s=tmax, min_hour=hmin, max_hour=hmax)
    return stats, limits, edge_count, pair_count, edge_trips, pair_trips


def ratio(matched, total):
    return dict(numerator=matched, denominator=total,
                percent=100 * matched / total if total and matched is not None else None,
                unknown=total if matched is None else 0)


def summarize(out, day, result, endpoints, ref):
    s, limits, edges, pairs, edge_trips, pair_trips = result
    require(sum(edges.values()) == s["events"] and sum(pairs.values()) == s["transfers"]
            == s["events"] - s["trips"], f"Conservation failed on {day}")
    valid = {e for e in edges if e in endpoints and e in ref}
    joined = {(a, b) for a, b in pairs if a in endpoints and b in endpoints
              and endpoints[a][1] == endpoints[b][0]}
    with (out / f"{day}_edges.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_id", "events", "trips", "in_edgeinfo", "in_tartu_edge"])
        for k in sorted(edges, key=lambda k: (k in valid, -edge_trips[k], k)):
            w.writerow([k, edges[k], edge_trips[k], int(k in endpoints), int(k in ref)])
    with (out / f"{day}_pairs.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["from_edge", "to_edge", "transfers", "trips", "target_equals_source"])
        for k in sorted(pairs, key=lambda k: (k in joined, -pair_trips[k], k)):
            w.writerow([*k, pairs[k], pair_trips[k], int(k in joined)])
    metrics = dict(edges=ratio(len(valid), len(edges)),
                   events=ratio(sum(edges[k] for k in valid), s["events"]),
                   pairs=ratio(len(joined), len(pairs)),
                   transfers=ratio(sum(pairs[k] for k in joined), s["transfers"]),
                   trips_all_edges=ratio(s["all_edges_in_both"], s["trips"]),
                   trips_connected=ratio(s["all_tables_pass"], s["trips"]),
                   single=ratio(s["single_pass"], s["single"]))
    return dict(date=day, **limits, **s, edges=len(edges), pairs=len(pairs), tables=metrics,
                sumo_unchecked={k: ratio(None, m["denominator"]) for k, m in metrics.items()})


def main():
    raw, _, audit = layout()
    out = audit / "trajectory" / now().replace(":", "")
    out.mkdir(parents=True)
    inputs = {}
    for name in ("data.zip", "aggregated.zip", "edgeinfo.csv", "tartu_edge.csv"):
        inputs[name] = check_file(raw / name)
        require((inputs[name]["bytes"], inputs[name]["sha256"]) == FILES[name], name)
    with zipfile.ZipFile(raw / "data.zip") as z:
        require(sorted(n for n in z.namelist() if not n.endswith("/")) ==
                [f"data/{d}_count.csv" for d in EXPECTED], "Trajectory member set differs")
    with zipfile.ZipFile(raw / "aggregated.zip") as z:
        hourly = sorted(m[1] for n in z.namelist() if
                        (m := re.fullmatch(r"aggregated/([0-9-]+)_aggregated.csv", n)))
    dates = dict(trajectory=list(EXPECTED), hourly=hourly, common=sorted(set(hourly) & EXPECTED.keys()),
                 trajectory_only=sorted(EXPECTED.keys() - set(hourly)),
                 hourly_only=sorted(set(hourly) - EXPECTED.keys()))
    require(len(hourly) == len(set(hourly)) == 9 and len(dates["common"]) == 8, "Hourly dates")
    info, ref = tables(raw)
    comparison = compare_tables(out, info, ref)
    require((len(info), len(ref)) == (4718, 6760), "Reference table counts")
    endpoints = {k: (r["source"], r["target"]) for k, r in info.items()}
    write_json(out / "config.json", dict(**context(), expected=EXPECTED, inputs=inputs, workers=5,
                                         order="CSV record; day + exact vehicle_id; no sorting",
                                         identity="first_data_row is one-based, header excluded"))
    log(out / "progress.jsonl", stage="tables", dates=dates, **comparison)
    totals, results = [Counter() for _ in range(6)], []
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = {day: pool.submit(scan_day, day, raw, out, endpoints, set(ref)) for day in EXPECTED}
        for day, future in futures.items():
            result = future.result()
            results.append(summarize(out, day, result, endpoints, ref))
            for i, counter in enumerate(result):
                if i != 1:
                    totals[i].update(counter)
            log(out / "progress.jsonl", stage="day", date=day, **result[0])
    totals[1] = {k: (min if k.startswith("min") else max)(r[k] for r in results)
                 for k in ("min_s", "max_s", "min_hour", "max_hour")}
    total = summarize(out, "ALL", totals, endpoints, ref)
    require([total[k] for k in ("trips", "events", "edges", "transfers", "pairs", "single")] ==
            [908150, 45486178, 4718, 44578028, 6886, 33], "Release totals differ")
    results.append(total)
    with (out / "daily.csv").open("x", encoding="utf-8", newline="") as f:
        fields = [k for k in total if k not in ("tables", "sumo_unchecked")]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    write_json(out / "summary.json", dict(qc="pass", finished=now(), dates=dates, tables=comparison,
                                          daily_and_total=results))
    complete(out)


def complete(out):
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    require(summary["qc"] == "pass" and
            [r["date"] for r in summary["daily_and_total"]] == [*EXPECTED, "ALL"],
            "Incomplete daily summary")
    log(out / "progress.jsonl", stage="complete", generation=out.name,
        **summary["daily_and_total"][-1])


if __name__ == "__main__":
    main()
