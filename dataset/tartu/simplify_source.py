"""Read only the pinned input cohorts. CSV order is authoritative, never vehroute order."""
import csv
import gzip
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import data_root
from experiment_archive import read, sha
from .common import log, write_json
from .scan import EXPECTED, blocks, require
from .simulation import vid

VERSION = "20261228T1724Z_C12_F2_f27a7dc472_be0331760037"
F2_CODE = "f27a7dc472630da49cc42cac6992ca4de57c0cb5"
F2_NET = "be0331760037361a88f3f44cea6d5a0ff7c48ed7bcb3a161a70a5fd6423e9bf9"
RAW_NET = "f3a9b48db01f12fb37512ad70caacc1c42bc2bd4a0f995708e6c2969bd0a42bc"
PINS = {"match": "d270ee19adc0b9a552995db3bf1fdd8d1da3219eae7845dfe27f8e083ce61cdc",
        "audit": "3ea1a3e2f4c0ab7807c452952a3085e5791023225c0d7413c251d5648d4dc630",
        "release": "8cb878847b63b04561f19d05b32bfdd521a8cfd4802ec54ef72564751d9f0b03"}
DAYS = [d.replace("-", "_") for d in EXPECTED]
OLD = "223138927#0 -29980955 29980955 919352324"
NEW = "223138927#0 919352324"


def roots():
    base = data_root()
    p = base / "tartu"
    return base.parent / "Tartu", p, p / "simulation_data/versions" / VERSION


def fingerprint(file):
    require(file.resolve() == file and file.is_file(), str(file))
    before = file.stat()
    digest = sha(file)
    after = file.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), str(file))
    return dict(bytes=after.st_size, sha256=digest)


def bind():
    raw, p, v = roots()
    src = read(p/"source.json")
    a = p/"audits/sumo_fcd/20261228T1724Z"
    m = p/"audits/network_match/20261228T1703Z"
    paths = {"match": m, "audit": a, "release": v}
    inputs = {}
    manifest = {}
    require(src["audit"] == str(m) and src["raw"] == str(raw) and src["batch"] == m.name, "Catalog")
    for k, folder in paths.items():
        doc, rec = folder/"manifest.json", folder/"receipt.json"
        r = read(rec)
        inputs[doc], inputs[rec] = fingerprint(doc), fingerprint(rec)
        require(inputs[doc]["sha256"] == r["sha256"] == PINS[k] and r["status"] == "verified", k)
        obj = manifest[k] = read(doc)
        if k == "match":
            inputs[p/"source.json"] = fingerprint(p/"source.json")
            require(inputs[p/"source.json"]["sha256"] == r["source_sha256"] and
                    r["path"] == str(m) and r["checks"]["metrics"]["trips_passenger"]["passed"] == 908150,
                    "Original receipt")
        else:
            require(obj["version_id"] == r["version_id"] == VERSION and obj["simulation"] == "F2"
                    and obj["revision"] == "C12" and obj["simulation_code"] == F2_CODE
                    and obj["static_manifest"] == PINS["match"] and obj["dates"] == DAYS
                    and r["fcd_complete"] and obj["net_sha256"] == F2_NET and len(obj["files"]) == r["files"]
                    and sum(f["bytes"] for f in obj["files"].values()) == r["bytes"], k)
    audit, version = manifest["audit"], manifest["release"]
    require(audit["official_sha256"] == PINS["release"] and audit["official_manifest"] == str(v/"manifest.json")
            and audit["official_receipt_sha256"] == inputs[v/"receipt.json"]["sha256"]
            and version["audit"] == str(a) and version["NET_FILE"] == str(v/"network/osm.net.xml"), "F2 chain")
    raw_net = Path(src["network"])
    expected = {}
    for file in [raw_net, raw/"data.zip", raw/"edgeinfo.csv", raw/"tartu_edge.csv"]:
        expected[file] = manifest["match"]["groups"][str(raw)][str(file.relative_to(raw))]
    require(expected[raw_net]["sha256"] == src["network_sha256"] == RAW_NET, "Calibration")
    files = ["network/osm.net.xml", "trip_data/insertion/changes.json", "trip_data/edits/changes.json"]
    for d in DAYS:
        files += [f"trip_data/{x}/{d}.csv.gz" for x in ("id_map", "estimates", "edits", "insertion")]
        files += [f"trip_data/{x}/refined_routes_{d}.rou.xml" for x in ("original", "refined")]
        files += [f"fcd_data/{d}/{x}" for x in ("day_result.json", "events.json", f"vehroute_{d}.xml.gz")]
    for key in files:
        expected[v/key] = version["files"][key]
    with ThreadPoolExecutor(6) as pool:
        for path, got in zip(expected, pool.map(fingerprint, expected), strict=True):
            require(got == expected[path], str(path))
            inputs[path] = got
    require(inputs[v/"network/osm.net.xml"]["sha256"] == F2_NET, "F2 net")
    with zipfile.ZipFile(raw/"data.zip") as z:
        require(sorted(n for n in z.namelist() if not n.endswith("/")) ==
                [f"data/{d}_count.csv" for d in EXPECTED], "ZIP members")
    return dict(pins=PINS, version=VERSION, raw_net=str(raw_net), relative_to=str(raw.parent),
                files={str(p.relative_to(raw.parent)): h for p, h in sorted(inputs.items())})


def dump(path, obj):
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=2) as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def records(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, strict=True)


def vehicles(path):
    with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as f:
        parser = ET.iterparse(f, events=("start", "end"))
        _, root = next(parser)
        for ev, el in parser:
            if ev == "end" and el.tag == "vehicle":
                require(len(el) == 1 and el[0].tag == "route", el.get("id"))
                yield el.attrib, el[0].attrib
                root.clear()
            if ev == "end" and el.tag == "vType":
                raise ValueError("Review unexpected vehicle class")


def paired(d):
    trip = roots()[2]/"trip_data"
    return zip(*(vehicles(trip/k/f"refined_routes_{d}.rou.xml") for k in ("original", "refined")),
               records(trip/"estimates"/(d+".csv.gz")), strict=True)


def keyed(path):
    result = {}
    for row in records(path):
        i = row["sumo_id"]
        require(i not in result, i)
        result[i] = row
    return result


def scan_day(out, d, inventory):
    raw, _, v = roots()
    iso = d.replace("_", "-")
    folder = v/"trip_data"
    detail = read(v/"fcd_data"/d/"day_result.json")
    collisions = read(v/"fcd_data"/d/"events.json")
    require(detail["day"] == d and detail["run"] == "F2" and detail["execution_code"] == F2_CODE
            and detail["inputs"]["network"] == F2_NET and detail["status"] == "SUCCESS"
            and detail["mapping_rows"] == EXPECTED[iso][0] and detail["fcd_complete"], d)
    edits = keyed(folder/"edits"/(d+".csv.gz"))
    insertion = keyed(folder/"insertion"/(d+".csv.gz"))
    s = Counter(edits=len(edits), insertion=len(insertion), teleport=len(collisions))
    require(s["edits"] == read(folder/"edits/changes.json")["days"][d]["changes"]
            == detail["traffic"]["diversions"] and s["teleport"] == detail["traffic"]["teleports"]
            and s["insertion"] == read(folder/"insertion/changes.json")["counts"][d]["count"], d)
    od, end = Counter(), Counter()
    pairs = [Counter(), Counter()]
    edges = [Counter(), Counter()]
    data = {}
    with zipfile.ZipFile(raw/"data.zip") as z:
        for idx, (block, row) in enumerate(zip(blocks(z, iso), records(folder/"id_map"/(d+".csv.gz")), strict=True)):
            rows = list(block)
            seq = tuple(sys.intern(r[1]) for r in rows)
            times = [float(r[2]) for r in rows]
            i, orig = row["sumo_id"], rows[0][0]
            first = s["events"]+1
            require(i == vid(d, idx) and row["date"] == d and row["original_vehicle_id"] == orig
                    and row["source_index"] == str(idx) and row["source_first_row"] == str(first)
                    and 0 <= times[0] <= times[-1] < 86400 and all(x <= y for x, y in pairwise(times))
                    and all(t.is_integer() and int(r[3]) == t//3600 for r, t in zip(rows, times)), i)
            data[i] = (orig, first, seq, int(times[0]), int(times[-1]))
            s["events"] += len(seq)
            s["ties"] += sum(x == y for x, y in pairwise(times))
            s["single"] += len(seq) == 1
            s["late"] += times[-1] >= 85500
            s["csv_span_300"] += times[0]//300 != times[-1]//300
            od[seq[0]] += 1
            end[seq[-1]] += 1
            if idx % 25000 == 0:
                log(out/"progress.jsonl", day=d, source=idx+1, events=s["events"])
    s["trips"] = len(data)
    require((len(data), s["events"]) == EXPECTED[iso], d)
    members = defaultdict(set)
    for a in inventory:
        if a["eligible"]:
            for e in a["edges"]:
                members[e].add(a["id"])
    contained = {}
    exceptions = []
    last = -1
    with gzip.open(out/"identity.csv.gz", "xt", encoding="utf-8", newline="", compresslevel=2) as f:
        w = csv.writer(f)
        w.writerow("original_id sumo_id first_row planned first_event last_event origin destination n0 n2 hash0 hash2".split())
        for (aa, ra), (ab, rb), row in paired(d):
            i = aa["id"]
            original, first, seq, start, finish = data.pop(i)
            t = int(row["planned"])
            require(aa == dict(id=i, depart=str(t), departLane="free", departSpeed="max", departPos="0",
                               arrivalPos="max") and last <= t <= start and seq[0] == row["first_edge"]
                    and seq[-1] == row["last_edge"] and row["sumo_id"] == i
                    and (start, finish, int(finish >= 85500)) ==
                    tuple(int(row[k]) for k in ("first_event", "last_event", "possible_truncation"))
                    and ra == {"edges": " ".join(seq)}, i)
            last = t
            policy = "free"
            if i in insertion:
                ins = insertion.pop(i)
                policy = ins["to_lane_policy"]
                require(ins["from_lane_policy"] == "free" and policy != "free" and
                        (rb["edges"]+" ").startswith(ins["prefix"]+" "), i)
            other = tuple(rb["edges"].split())
            require(ab == dict(aa, departLane=policy) and other and (seq[0], seq[-1]) == (other[0], other[-1]), i)
            if i in edits:
                ed = edits.pop(i)
                j = int(ed["start_index"])
                require(ed["old"] == OLD and ed["new"] == NEW and " ".join(seq[j:j+4]) == OLD
                        and other == seq[:j+1]+seq[j+3:] and ed["reason"] == "median_reversal", i)
                exceptions.append([original, i, j, OLD, NEW])
            else:
                require(seq == other and " "+OLD+" " not in " "+ra["edges"]+" ", i)
            for h, route in enumerate((seq, other)):
                pairs[h].update(pairwise(route))
                edges[h].update(route)
                if route[0] in members and route[-1] in members:
                    for k in sorted(members[route[0]].intersection(*(members.get(e, ()) for e in route[1:]))):
                        key = (k, tuple(sorted(set(route))))
                        contained.setdefault(key, [k, list(key[1]), i, h, 0])[4] += 1
            w.writerow([original, i, first, t, start, finish, seq[0], seq[-1], len(seq), len(other),
                        *(hashlib.sha256(r["edges"].encode()).hexdigest() for r in (ra, rb))])
    require(not (data or insertion or edits), "Unmatched mapping "+d)
    s["f2_events"] = sum(edges[1].values())
    require(s["events"]-s["f2_events"] == 2*s["edits"], d)
    dump(out/"counts.json.gz", dict(origin=od, destination=end, edges=edges,
         pairs=[{" ".join(k): n for k, n in c.items()} for c in pairs], contained=list(contained.values())))
    write_json(out/"day.json", dict(day=d, stats=s, collisions=collisions, changes=exceptions,
                                    expected_running=detail["traffic"]["running"]))


def combine(scans):
    s, start, end = Counter(), Counter(), Counter()
    edges, pairs = [Counter(), Counter()], [Counter(), Counter()]
    contained = defaultdict(list)
    for d, folder in scans.items():
        s.update(read(folder/"day.json")["stats"])
        r = load(folder/"counts.json.gz")
        start.update(r["origin"])
        end.update(r["destination"])
        for h in (0, 1):
            edges[h].update(r["edges"][h])
            pairs[h].update(r["pairs"][h])
        for k, group, i, h, count in r["contained"]:
            contained[k].append([group, i, h, count])
    require([s[k] for k in ("trips", "events", "f2_events", "edits", "single", "late", "ties", "teleport",
                            "insertion")] == [908150, 45486178, 45485674, 252, 33, 5555, 402890, 5, 12166]
            and edges[0].keys() == edges[1].keys() and len(edges[0]) == 4718
            and list(map(len, pairs)) == [6886, 6885] and sum(pairs[0].values()) == 44578028
            and sum(pairs[1].values()) == 45485674-908150, str(s))
    return dict(stats=s, origin=start, destination=end, edges=edges, pairs=pairs, contained=contained)
