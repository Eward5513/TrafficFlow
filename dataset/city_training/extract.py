"""Verify the frozen simulation, sample whole SUMO journeys, and count all roads."""
import csv
import gzip
import os
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict
from xml.parsers import expat

import numpy as np

from .contract import (SOURCES, SETTINGS, GROUPS, SEEDS, dates, source, paths, step, require,
                       schedule, sampling, variable, load, save, info, sha, table, work)


def catalog(city):
    v = source(city)
    fixed = SOURCES[city]
    require(sha(v / "manifest.json") == fixed["manifest"] and
            sha(v / "receipt.json") == fixed["receipt"], v)
    manifest, receipt = load(v / "manifest.json"), load(v / "receipt.json")
    rows = manifest["files"]
    require(receipt["status"] == "verified" and sum(f["bytes"] for f in rows.values()) == receipt["bytes"], city)
    if city == "dongguan":
        meta = manifest["identity"]["release"]
        require(receipt["release"] == meta and meta["status"] == "accepted" and
                receipt["count"] == len(rows) and receipt["manifest"] == info(v / "manifest.json")
                and meta["version"] == v.name and meta["network"] == fixed["network"], city)
    else:
        meta = manifest
        require(receipt["version_id"] == meta["version_id"] == v.name and
                receipt["files"] == len(rows) and receipt["fcd_complete"] and
                receipt["sha256"] == fixed["manifest"] and meta["net_sha256"] == fixed["network"], city)
    require(meta["dates"] == dates(city) and meta["revision"] == fixed["revision"]
            and sorted(p.name for p in (v / "fcd_data").iterdir()) == dates(city), city)
    return rows


def verify(city, names):
    v = source(city)
    rows = catalog(city)
    result = {}
    for rel in names:
        path = v / rel
        require(path.resolve() == path and path.is_file() and info(path) == rows[rel], path)
        result[rel] = rows[rel]
    return result


def topology(path):
    nodes, index, lanes, pairs, connections = [], {}, {}, {}, []
    for _, el in ET.iterparse(path):
        if el.tag == "edge":
            edge = el.attrib["id"]
            ext = not edge.startswith(":") and el.get("function") != "internal"
            ls = el.findall("lane")
            if ext:
                require(edge not in index and ls, edge)
                index[edge] = len(nodes)
                nodes.append(dict(node_index=len(nodes), node_id="R::" + edge, node_type="R", edge_id=edge,
                                  from_junction=el.get("from"), to_junction=el.get("to"), num_lanes=len(ls),
                                  length=float(ls[0].get("length")), speed=float(ls[0].get("speed")),
                                  priority=el.get("priority"), edge_type=el.get("type", "")))
            for lane in ls:
                lid = lane.attrib["id"]
                require(lid not in lanes, lid)
                lanes[lid] = dict(edge_id=edge, full_col=index.get(edge, -1), **lane.attrib)
                pairs[edge, lane.attrib["index"]] = lid
        elif el.tag == "connection":
            connections.append(el.attrib.copy())
        if el.tag != "lane":
            el.clear()
    via, cont, links = defaultdict(list), {}, set()
    for c in connections:
        src, dst = pairs[c["from"], c["fromLane"]], pairs[c["to"], c["toLane"]]
        if c["from"] not in index:
            require((src, dst) not in cont, src)
            cont[src, dst] = c.get("via")
    for c in connections:
        a, b = c["from"], c["to"]
        if a not in index:
            continue
        require(b in index, c)
        links.add((a, b))
        lane, dst = c.get("via"), pairs[b, c["toLane"]]
        chain = set()
        while lane:
            require(lane not in chain and lanes[lane]["full_col"] == -1, lane)
            chain.add(lane)
            via[lane].append((a, b))
            lane = cont[lane, dst]
    return nodes, lanes, via, sorted(links)


def network(city, key, out):
    v, a = source(city), out / "A/network"
    a.mkdir(parents=True)
    name = "network/osm.net.xml"
    require(verify(city, [name])[name]["sha256"] == SOURCES[city]["network"], v)
    nodes, lanes, via, links = topology(v / name)
    require(len(nodes) == SOURCES[city]["external_roads"], (city, len(nodes)))
    save(a / "network.json", dict(source=SOURCES[city], nodes=nodes, lanes=lanes, via=via, links=links))
    (out / "roads.txt").write_text("".join(n["edge_id"] + "\n" for n in nodes))
    with (out / "lanes.txt").open("x") as f:
        for lid, row in lanes.items():
            print(lid, row["full_col"], *[v for pair in via[lid] for v in pair], file=f)
    for i, setting in enumerate(SETTINGS):
        ds, k, mode = setting[:3]
        name = f"sampling_{k}.json" if mode == "fixed" else "penetration_schedule.json"
        save(out / "T/datasets" / ds / name, schedule(city, i))
    return dict(edges=len(nodes), lanes=len(lanes), links=len(links))


def xml_rows(path, tag, callback):
    parser = expat.ParserCreate()
    parser.StartElementHandler = lambda name, attrs: callback(attrs) if name == tag else None
    with sampling.open_input(path) as f:
        parser.ParseFile(f)


def population(v, day):
    life = {}

    def add(row):
        k = row["id"]
        d, a, delay = (float(row[x]) for x in ("depart", "arrival", "departDelay"))
        require(k and k not in life and 0 <= d < 86400 and (a == -1 or d < a < 86400)
                and all(x.is_integer() for x in (d, a, delay)) and 0 <= delay <= d
                and row["rerouteNo"] == "0", (day, k, d, a, delay))
        life[k] = (int(d), int(a), int(d - delay))

    xml_rows(v / f"fcd_data/{day}/tripinfo_{day}.xml", "tripinfo", add)
    seen = set()
    with gzip.open(v / f"trip_data/id_map/{day}.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = row["sumo_id"]
            require(row["date"] == day and k not in seen and k in life, (day, k))
            seen.add(k)
    require(seen == life.keys() and "veh_20230603_000078872" not in seen, day)
    return life


def sample(city, day, life, out):
    ids = sorted(life)
    n = len(ids)
    dep, arr, plan = np.asarray([life[k] for k in ids], np.int32).T
    # Dense positions are reversible through this exact sorted string roster.
    membership = np.zeros((n, len(GROUPS)), np.uint8)
    records = []
    curves = []
    for i in range(len(SETTINGS)):
        sc = schedule(city, i)
        curves.append(([x for x in sc["segments"] if x["date"] == day] if "segments" in sc
                       else [dict(segment_index=0, start_s=0, end_s=86400, p=sc["probability"])]))
    for seed in SEEDS:
        derived = sampling.daily_seed(day, seed)
        perm = np.array(sampling.permute(range(n), derived), np.int32)
        orders = {}
        for i, (ds, key, mode, _, _) in enumerate(SETTINGS):
            g = GROUPS.index((i, seed))
            width = variable.SEGMENT_SECONDS.get(mode, 86400)
            if width not in orders:
                seg = dep[perm] // width
                parts = np.bincount(seg, minlength=86400 // width)
                orders[width] = np.split(perm[np.argsort(seg, kind="stable")], parts.cumsum()[:-1])
            rows = []
            for part, curve in zip(orders[width], curves[i], strict=True):
                count = int(len(part) * curve["p"])
                membership[part[:count], g] = 1
                rows.append(dict(**curve, population=len(part), selected=count,
                                 realized=count / len(part) if len(part) else None))
            dest = paths(out / "T", city, day, g)[0]
            selected = np.flatnonzero(membership[:, g])
            sampling.write_ids(dest, [ids[j] for j in selected])
            records.append(dict(group=g, dataset_id=ds, observation_key=key, sampling_seed=seed,
                                derived_seed=derived, population=n, selected=len(selected), realized=len(selected)/n,
                                sha256=sha(dest), segments=rows))
    with (out / "roster.tsv").open("xb") as f:
        bits = (membership + ord("0")).view("S70").ravel()
        for k, mask in zip(ids, bits, strict=True):
            f.write(("%s\t%d\t%d\t%d\t" % (k, *life[k])).encode() + mask.tobytes() + b"\n")
    save(out / f"A/sampling/{day}.json", dict(date=day, population=n,
         delayed=int((dep != plan).sum()), at_zero=int((dep == 0).sum()), latest=int(dep.max()),
         unfinished=int((arr == -1).sum()), groups=sorted(records, key=lambda x:x["group"])))
    return dep, arr


def cells(city, day):
    dtype = np.dtype([("sum","<f8"), ("count","<i4"), ("inflow","<i4"), ("outflow","<i4"), ("end","<i4")])
    return np.memmap(step(city, "scan", day) / "cells.bin", dtype=dtype, mode="r",
                     shape=(288, SOURCES[city]["external_roads"], 71))


def scan(city, day, out):
    v = source(city)
    prefix = f"fcd_data/{day}/"
    refined = f"trip_data/refined/refined_routes_{day}.rou.xml"
    id_map = f"trip_data/id_map/{day}.csv.gz"
    files = verify(city, [prefix + f for f in ("acceptance.json", "quality.json", "undeparted.json",
                   f"tripinfo_{day}.xml", f"vehroute_{day}.xml", f"summary_full_{day}.xml",
                   f"fcd_{day}.xml")] + [id_map, refined, f"fcd_configs/{day}.sumocfg"])
    data, audit = v / prefix, out / "A/sources" / day
    audit.mkdir(parents=True)
    acc, quality = load(data / "acceptance.json"), load(data / "quality.json")
    facts = acc.get("binding", acc.get("inputs"))
    accepted = acc.get("fcd", acc.get("counts"))
    require(facts.get("day", facts.get("date")) == day and acc.get("day", acc.get("date")) == day
            and facts["network"] == SOURCES[city]["network"] and facts["revision"] == SOURCES[city]["revision"]
            and facts["route"] == files[refined]["sha256"] and facts.get("id_map", files[id_map]["sha256"])
            == files[id_map]["sha256"] and (acc.get("verified") or (acc["hard"] and acc["status"] == "accepted"))
            and not load(data / "undeparted.json")["waiting"], (day, facts))
    q = quality.get("traffic", quality)
    require(all(q[k] == 0 for k in ("waiting", "collisions", "teleports", "emergency")), day)
    save(audit / "input.json", dict(city=city, version=v.name, date=day, files=files, acceptance=acc))
    print("verified", city, day, sum(f["bytes"] for f in files.values()), flush=True)
    dep, arr = sample(city, day, population(v, day), out)
    print("sampled", day, len(dep), flush=True)
    for f in ("roads.txt", "lanes.txt"):
        os.link(step(city, "network") / f, out / f)
    subprocess.run([work() / os.environ["CITY_SCANNER"], v / refined, data / f"vehroute_{day}.xml",
                    data / f"fcd_{day}.xml"], cwd=out, check=True, pass_fds=(int(os.environ["CITY_LOCK"]),))
    counts = {k:int(val) for k, val in csv.reader((out / "counts.tsv").read_text().splitlines(), delimiter="\t")}
    for k in ("frames", "records", "empty_frames", "external", "internal", "stopped", "boundaries",
              "inserted", "multiple_exits_extra"):
        require(counts[k] == accepted[k], (day, k, counts[k], accepted[k]))
    require(all(counts[k] == q[k] for k in ("inserted", "arrived", "running"))
            and counts["inserted"] == len(dep) == accepted["unique"] == q["loaded"], counts)
    seconds, offsets, actual, ext = np.loadtxt(out / "frames.tsv", skiprows=1, dtype=np.int64, unpack=True)
    ins = np.bincount(dep, minlength=86400).cumsum()
    done = np.bincount(arr[arr>=0], minlength=86400).cumsum()
    require(np.array_equal(seconds, np.arange(86400)) and np.array_equal(actual, ins-done)
            and ext.sum() == counts["external"] and actual[-1]-ext[-1] == counts["last_internal"]
            and actual[0] == accepted["first_count"] and actual[-1] == accepted["last_count"], day)
    summaries = []

    def compare(row):
        t = len(summaries)
        require(float(row["time"]) == t and int(row["running"]) == actual[t] and
                int(row["inserted"]) == ins[t] and int(row["arrived"]) == done[t] and
                int(row["teleports"]) == int(row["collisions"]) == 0, (day, t))
        summaries.append(t)

    xml_rows(data / f"summary_full_{day}.xml", "step", compare)
    require(len(summaries) == 86400 and (out / "cells.bin").stat().st_size ==
            288*SOURCES[city]["external_roads"]*71*24, day)
    for name in ("cases.tsv", "multiple.tsv", "route_difference.tsv", "frames.tsv", "counts.tsv"):
        os.link(out / name, audit / name)
    save(audit / "counts.json", dict(**counts, date=day, empty_seconds=seconds[actual==0].tolist(),
         unknown_lane=0, unmatched_id=0, duplicate=0, gaps=0, bad_speed=0, summary_rows=len(summaries)))
    return counts
