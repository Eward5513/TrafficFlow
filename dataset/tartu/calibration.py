"""Inspect the verified Zenodo case without executing any SUMO software."""
import argparse
import csv
import gzip
import io
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.parsers import expat

from experiment_archive import read, safe, sha, snapshot

from .acquire import FILES, ZIP
from .common import check_file, context, layout, lock, log, now, part, publish, write_json
from .scan import EXPECTED, blocks, require

DAY = "2023-06-01"
PREFIX = ZIP[:-4] + "/"
UPLOAD = "84597a4bed6f634d34b0499bc4363731f271617dff81f0016e0169d9ca8b357a"


def prior_files(prior, raw, project, out):
    """Verify the previous partial or complete delivery and save its exact catalog."""
    receipt = read(prior / "receipt.json")
    manifest = prior / "manifest.json"
    require(sha(manifest) == receipt["sha256"] and receipt["path"] == str(prior)
            and receipt["batch"] == prior.name and receipt["status"] in ("partial", "verified"),
            "Prior receipt")
    groups = read(manifest)["groups"]
    files = groups[str(raw)]
    if receipt["status"] == "verified":
        require(set(FILES) <= files.keys() and snapshot(raw) == files, "Previous originals")
    else:
        require(set(files) == set(FILES) - {ZIP}, "Prior four files")
    for name in sorted(set(FILES) - {ZIP}):
        facts = files[name]
        require((facts["bytes"], facts["sha256"]) == FILES[name], name)
        if receipt["status"] == "partial":
            require(sha(safe(raw, name)) == facts["sha256"], name)
    evidence = snapshot(prior)
    for name in ("receipt.json", "manifest.json"):
        evidence.pop(name)
    require(evidence == groups[str(prior)], "Prior evidence")
    catalog = project / "source.json"
    require(sha(catalog) == receipt["source_sha256"], "Prior catalog changed")
    old = out / "prior_source.json"
    write_json(old, read(catalog))
    require(sha(old) == sha(catalog), "Preserved catalog")
    return receipt


def extract(z, path, item):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = part(path)
        with temp.open("xb") as dest, z.open(item["path"]) as src:
            shutil.copyfileobj(src, dest, length=1 << 20)
        require(check_file(temp)["sha256"] == item["sha256"], "Member before publication")
        publish(temp, path)
        action = "extracted"
    else:
        action = "reuse"
    facts = check_file(path)
    require(all(item[k] == v for k, v in facts.items()), "Member readback")
    return dict(member=item["path"], path=str(path), action=action, **facts)


def inspect(z, members, raw, project):
    roots, configs, csvs, headers = {}, {}, {}, {}
    for name in sorted(members):
        if name.endswith("/"):
            continue
        with z.open(name) as stream:
            if name.endswith(".csv"):
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""))
                intervals, nodes = Counter(), set()
                rows = 0
                for row in reader:
                    rows += 1
                    if "interval" in row:
                        intervals[row["interval"]] += 1
                        nodes.add(row["edge"])
                csvs[name] = dict(columns=reader.fieldnames, rows=rows,
                                  intervals=intervals, sensor_edges=len(nodes) if intervals else None)
                continue
            # This pinned version contains only ordinary XML and CSV members.
            require(name.endswith(".xml"), "Review new member format")
            header = stream.read(16384)
            root = next(ET.iterparse(io.BytesIO(header), events=("start",)))[1]
            roots[name] = root.tag
            config = re.search(rb"<configuration\b.*?</configuration>", header, re.S)
            if config and root.tag != "net":
                stamp = re.search(rb"generated on (\d{4}-\d\d-\d\d).*?by Eclipse SUMO sumo Version ([\d.]+)", header)
                require(stamp, "Review output provenance")
                headers[name] = dict(generated=stamp[1].decode(), version=stamp[2].decode())
                configs[name] = {node.tag: node.get("value") for node in
                                 ET.fromstring(config[0]).iter() if "value" in node.attrib}
    nets = [n for n in roots if roots[n] == "net"]
    require(len(nets) == 1 and len(configs) == 5 and
            all(c == next(iter(configs.values())) for c in configs.values()), "Network selection")
    config = next(iter(configs.values()))
    dates = sorted(set(re.findall(r"\d{4}-\d\d-\d\d", " ".join([*members, *config.values()]))))
    require(dates == [DAY] and all(h == next(iter(headers.values())) for h in headers.values()),
            "Review calibration dates and versions")
    header = next(iter(headers.values()))
    additional = next(n for n, tag in roots.items() if tag == "additional")
    with z.open(additional) as stream:
        additional_tags = Counter(el.tag for _, el in ET.iterparse(stream))
    require(set(additional_tags) == {"additional", "edgeData"}, "Review additional vehicle inputs")
    require(Path(config["net-file"]).name == Path(nets[0]).name and
            Path(config["additional-files"]).name == Path(additional).name and
            not any(Path(n).name == Path(config["route-files"]).name for n in members),
            "Review referenced files")
    # Keep one small output bearing the exact embedded configuration comment.
    # Do not synthesize routes.xml, rewrite paths, or invent a standalone sumocfg.
    selected = [nets[0], additional, PREFIX + "output/statistic_output.xml", *csvs]
    with lock(project, "zenodo_8125656"):
        copies = [extract(z, safe(raw / "zenodo_8125656", n), members[n]) for n in selected]
    return dict(roots=roots, csv=csvs, embedded_configs=configs, network_candidates=nets,
                selected_member=nets[0], network_path=copies[0]["path"], extracted=copies,
                selection="sole net root; net-file basename agrees in all five SUMO output headers",
                case_date=dates[0], generation_date=header["generated"], simulator="SUMO " + header["version"],
                output_headers=headers, additional_tags=additional_tags,
                standalone_config=False, referenced_routes_xml=False,
                explicit_vtype_definitions=False, explicit_vclass=False,
                random=config["random"], original_seed=config.get("seed"))


def children(z, name):
    """Stream top-level children, retaining nested routes until their vehicle ends."""
    with z.open(PREFIX + "output/" + name + ".xml") as src:
        it = ET.iterparse(src, events=("start", "end"))
        _, root = next(it)
        depth = 0
        for event, elem in it:
            if event == "start":
                depth += 1
            else:
                if depth == 1:
                    yield elem
                    root.clear()
                depth -= 1


def compare(z, raw, out):
    trips, types, arrivals = {}, Counter(), Counter()
    for element in children(z, "trip_info"):
        a = element.attrib
        key = a["id"]
        require(element.tag == "tripinfo" and key and key not in trips and "vClass" not in a,
                "Review tripinfo identity or class")
        trips[key] = (float(a["depart"]), float(a["arrival"]))
        types[a["vType"]] += 1
        arrivals[a.get("vaporized", "") or "none"] += 1
    routes, sequences, finished, route_types = {}, Counter(), Counter(), Counter()
    counts = Counter()
    counts.update(dict(negative_exit_times=0, tripinfo_depart_difference=0,
                       tripinfo_arrival_difference=0, last_exit_difference=0,
                       nonmonotone_positive_times=0))
    for element in children(z, "vehroute_output"):
        key = element.attrib["id"]
        require(element.tag == "vehicle" and key not in routes and key in trips and
                "vClass" not in element.attrib and
                len(element) == 1 and element[0].tag == "route", "Unexpected route structure")
        route_types[element.get("type", "(omitted)")] += 1
        seq = tuple(map(sys.intern, element[0].attrib["edges"].split()))
        exits = list(map(float, element[0].attrib["exitTimes"].split()))
        depart = float(element.attrib["depart"])
        arrival = float(element.get("arrival", "-1"))
        require(seq and len(seq) == len(exits) and depart >= 0, "Route time fields")
        routes[key] = seq
        sequences[seq] += 1
        if arrival >= 0:
            finished[seq] += 1
            counts["last_exit_difference"] += exits[-1] != arrival
        counts["route_edges"] += len(seq)
        counts["routes_with_negative_exit"] += min(exits) < 0
        counts["negative_exit_times"] += sum(t < 0 for t in exits)
        counts["tripinfo_depart_difference"] += depart != trips[key][0]
        counts["tripinfo_arrival_difference"] += arrival != trips[key][1]
        previous = depart
        for t in exits:
            if t >= 0:
                counts["nonmonotone_positive_times"] += t < previous
                previous = t
    require(trips.keys() == routes.keys(), "Tripinfo/vehroute identity")
    csv_sequences = Counter()
    common_ids = same_id_route = events = 0
    with zipfile.ZipFile(raw / "data.zip") as data:
        for rows in blocks(data, DAY):
            vehicle, first, _, _ = next(rows)
            seq = (sys.intern(first), *(sys.intern(row[1]) for row in rows))
            csv_sequences[seq] += 1
            events += len(seq)
            common_ids += vehicle in routes
            same_id_route += routes.get(vehicle) == seq
    require((csv_sequences.total(), events) == EXPECTED[DAY], "CSV identity")
    common = csv_sequences & sequences
    with gzip.open(out / "route_multiplicity.csv.gz", "xt", encoding="utf-8", newline="",
                   compresslevel=3) as f:
        writer = csv.writer(f)
        writer.writerow(["ordered_edges", "csv", "vehroute_all", "vehroute_arrived"])
        for seq in sorted(csv_sequences.keys() | sequences.keys()):
            writer.writerow([" ".join(seq), csv_sequences[seq], sequences[seq], finished[seq]])
    return dict(vehicles=len(routes), unique_ids=len(routes), arrived=finished.total(),
                no_arrival=len(routes)-finished.total(), same_id_tripinfo=len(trips),
                tripinfo_types=types, vehroute_types=route_types, vaporized=arrivals, with_depart=len(routes),
                depart_range_s=[min(v[0] for v in trips.values()), max(v[0] for v in trips.values())],
                with_aligned_exitTimes=len(routes), **counts, csv_trips=csv_sequences.total(),
                csv_events=events, csv_distinct_routes=len(csv_sequences), xml_distinct_routes=len(sequences),
                common_distinct_routes=len(common), multiset_intersection=common.total(),
                csv_unmatched=(csv_sequences-sequences).total(), xml_unmatched=(sequences-csv_sequences).total(),
                equal_multiplicity=sum(csv_sequences[s] == sequences[s] for s in common),
                multiset_intersection_arrived=(csv_sequences & finished).total(),
                shared_id_strings=common_ids, same_id_and_full_route=same_id_route,
                time_definition="CSV event semantics unconfirmed; no cross-release departure assignment")


def fcd_summary(z, out):
    # One streaming pass over the 4 GB XML. No vehicle identifiers in outputs.
    steps = count = 0
    first = last = None

    def start(tag, attrs):
        nonlocal steps, first, last, count
        if tag == "timestep":
            last = float(attrs["time"])
            require(last == steps, "Non-contiguous FCD time")
            if not steps:
                first = last
            steps += 1
            if steps % 21600 == 0:
                log(out / "progress.jsonl", stage="FCD", steps=steps, time_s=last)
        elif tag == "vehicle":
            require("vClass" not in attrs, "Review FCD class evidence")
            count += 1

    parser = expat.ParserCreate()
    parser.StartElementHandler = start
    with z.open(PREFIX + "output/fcd_output.xml") as f:
        parser.ParseFile(f)
    return dict(steps=steps, first_s=first, last_s=last, records=count)


def main(prior_batch):
    raw, project, audit = layout()
    prior = safe(audit.parent, prior_batch)
    out = audit / "calibration" / now().replace(":", "")
    out.mkdir(parents=True)
    old = prior_files(prior, raw, project, out)
    record, = (audit / "acquisition").glob("*/" + ZIP + ".json")
    upload = read(record)
    facts = check_file(raw / ZIP)
    require(upload["status"] == "verified" and upload["verified"]["crc"] == "pass" and
            facts["md5"] == FILES[ZIP][1] and facts["sha256"] == UPLOAD and
            all(upload["verified"][k] == v for k, v in facts.items()), "Uploaded ZIP")
    write_json(out / "config.json", dict(**context(), prior_receipt=old,
                                         acquisition=str(record), calibration=facts))
    with zipfile.ZipFile(raw / ZIP) as z:
        members = {item["path"]: item for item in upload["verified"]["members"]}
        require(sorted(members) == sorted(z.namelist()), "ZIP member list")
        package = inspect(z, members, raw, project)
        write_json(out / "package.json", package)
        log(out / "progress.jsonl", stage="extracted", network=package["network_path"])
        stats = {el.tag: el.attrib for el in children(z, "statistic_output")}
        hours = [(el.get("begin"), el.get("end"), len(el)) for el in children(z, "aggregated")]
        comparison = compare(z, raw, out)
        require(int(stats["vehicles"]["inserted"]) == comparison["vehicles"], "Inserted vehicles")
        write_json(out / "comparison.json", comparison)
        log(out / "progress.jsonl", stage="routes", **comparison)
        fcd = fcd_summary(z, out)
        write_json(out / "outputs.json", dict(statistics=stats, aggregated_intervals=hours, fcd=fcd))
    log(out / "progress.jsonl", stage="complete", generation=out.name, **fcd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prior_batch")
    main(parser.parse_args().prior_batch)
