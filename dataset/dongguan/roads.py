"""Static city extract and reference checks. Retain the unedited Osmium result."""
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter

from .acquire import CITY_PAGE, ODBL, PAPER, TOWN_REFERENCE
from .common import (AUDIT, CHINA, CITY, PREP, check, digest, event, publish,
                     read, save, stage, temporary, write)

# Natural Resources Bureau, 113°31' to 114°15', 22°39' to 23°09'.
# Outward round plus >= 0.05 degree on each side for approaches.
CITY_EXTENT = [113+31/60, 22+39/60, 114+15/60, 23+9/60]
BOX = [113.46, 22.59, 114.31, 23.21]
# A search window only. Cross-check the town name inside it against the PBF.
WINDOW = [113.90, 22.97, 114.05, 23.09]
KEYS = ["name", "ref", "oneway", "lanes", "maxspeed", "turn:lanes", "surface",
        "access", "junction", "bridge", "tunnel", "layer", "motor_vehicle"]
STREETS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
           "residential", "living_street", "service", "road", "motorway_link", "trunk_link",
           "primary_link", "secondary_link", "tertiary_link"}


def contains(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def extent():
    w, s, e, n = BOX
    check(contains(BOX, *CITY_EXTENT[:2]) and contains(BOX, *CITY_EXTENT[2:]), "City bounds")
    info = dict(source=CITY_PAGE, reported_extent=CITY_EXTENT, source_datum="not stated",
                bbox_wgs84=BOX, padding="outwards at least 0.05 degrees, not a legal boundary",
                study_area=PAPER, search_window=WINDOW, search_basis=TOWN_REFERENCE,
                meaning="Search rectangle includes neighbouring towns", license=ODBL)
    write(PREP / "extent.geojson", dict(type="Feature", properties=info,
          geometry=dict(type="Polygon", coordinates=[[[w,s],[e,s],[e,n],[w,n],[w,s]]])))
    save(PREP / "OSM_LICENSE.txt", (ODBL + "\nhttps://opendatacommons.org/licenses/odbl/1-0/\n"
         "https://download.geofabrik.de/asia/china/china-230101.osm.pbf\n").encode())


def command(*args):
    cmd = ["osmium", *map(str, args)]
    event("roads", command=cmd)
    result = subprocess.run(cmd, capture_output=True, text=True)
    event("roads", exit_code=result.returncode, stdout=result.stdout[:3000], stderr=result.stderr[:3000])
    result.check_returncode()
    return result.stdout + result.stderr


def stats():
    return dict(highway_ways=0, classes=Counter(), highway_key_present=Counter(),
                street_ways=0, street_key_present=Counter(), signals=0, signal_tag_keys=Counter(),
                restriction_relations=0, restriction_values=Counter())


def count_way(s, tags):
    s["highway_ways"] += 1
    s["classes"][tags["highway"]] += 1
    keys = {k: int(k in tags) for k in KEYS}
    s["highway_key_present"].update(keys)
    if tags["highway"] in STREETS:
        s["street_ways"] += 1
        s["street_key_present"].update(keys)


def objects(path):
    """Stream OSM XML from the PBF decoder. No intermediate XML on disk."""
    with subprocess.Popen(["osmium", "cat", str(path), "-f", "osm"], stdout=subprocess.PIPE) as p:
        try:
            it = ET.iterparse(p.stdout, events=("start", "end"))
            _, root = next(it)
            check(root.tag == "osm", "Not OSM data")
            for ev, obj in it:
                if ev == "end" and obj.tag in ("node", "way", "relation"):
                    yield obj
                    root.clear()
        finally:
            p.stdout.close()
        check(p.wait() == 0, "OSM decoder exit")


def inspect(path):
    # Full ID sets are needed for reference checks, geometry only within WINDOW.
    ids = {key: set() for key in ("node", "way", "relation")}
    city, local = stats(), stats()
    coordinates, ways, points, relations = {}, {}, {}, []
    missing_nodes = total_refs = inside = 0
    bounds = [180, 90, -180, -90]
    for obj in objects(path):
        kind, key = obj.tag, obj.attrib["id"]
        check(key not in ids[kind], "Duplicate OSM identity")
        ids[kind].add(key)
        tags = {t.attrib["k"]: t.attrib["v"] for t in obj.iterfind("tag")}
        if kind == "node":
            x, y = float(obj.attrib["lon"]), float(obj.attrib["lat"])
            bounds = [min(bounds[0], x), min(bounds[1], y), max(bounds[2], x), max(bounds[3], y)]
            inside += contains(BOX, x, y)
            here = contains(WINDOW, x, y)
            if here:
                coordinates[key] = [x, y]
                if "place" in tags or "highway" in tags or "traffic_signals" in tags:
                    points[key] = tags
            if tags.get("highway") == "traffic_signals":
                for s in ([city, local] if here else [city]):
                    s["signals"] += 1
                    s["signal_tag_keys"].update(tags.keys())
        elif kind == "way":
            refs = [nd.attrib["ref"] for nd in obj.iterfind("nd")]
            missing_nodes += sum(i not in ids["node"] for i in refs)
            total_refs += len(refs)
            if "highway" in tags:
                count_way(city, tags)
                if any(i in coordinates for i in refs):
                    count_way(local, tags)
                    ways[key] = dict(tags=tags, nodes=refs)
        else:
            members = [(m.get("type"), m.get("ref"), m.get("role")) for m in obj.iterfind("member")]
            relations.append((key, members, tags))
    incomplete, missing = Counter(), Counter()
    restrictions = []
    for key, members, tags in relations:
        kind = tags.get("type", "unknown")
        absent = [(t, i) for t, i, _ in members if i not in ids[t]]
        if absent:
            incomplete[kind] += 1
            missing[kind] += len(absent)
        if kind.split(":")[0] == "restriction" or "restriction" in tags:
            here = any((t == "way" and i in ways) or (t == "node" and i in coordinates)
                       for t, i, _ in members)
            for s in ([city, local] if here else [city]):
                s["restriction_relations"] += 1
                s["restriction_values"][tags.get("restriction", "(other)")] += 1
            restrictions.append(dict(id=key, tags=tags, members=members, missing=absent, in_window=here,
                                     missing_roles=sorted({"from","via","to"}-{r for _, _, r in members})))
    meta = dict(extent=BOX, observed_bounds=bounds, inside_nodes=inside,
                outside_nodes=len(ids["node"])-inside, search_window=WINDOW,
                count={k: len(v) for k, v in ids.items()}, way_node_refs=total_refs,
                missing_way_nodes=missing_nodes, incomplete_by_type=incomplete, absent_by_type=missing,
                restrictions_missing_refs=sum(bool(x["missing"]) for x in restrictions),
                restrictions_missing_roles=sum(bool(x["missing_roles"]) for x in restrictions),
                extract=city, window=local, street_classes=sorted(STREETS))
    required = {n for w in ways.values() for n in w["nodes"]} | points.keys()
    reference = dict(window=WINDOW, coordinates={n: xy for n, xy in coordinates.items() if n in required},
                     points=points, ways=ways, note="Only vertices in the search window have coordinates")
    return meta, restrictions, reference


def main():
    check(digest(CHINA) == read(AUDIT / "sources" / "china.json")["file"], "China input mismatch")
    extent()
    command("--version")
    if not CITY.exists():
        part = temporary(CITY)
        command("extract", "-b", ",".join(map(str, BOX)), "-s", "smart",
                "-S", "types=restriction,restriction:motorcar,restriction:hgv,multipolygon",
                CHINA, "-o", part)
        command("check-refs", part)
        publish(part, CITY)
    raw_info = command("fileinfo", "-e", "-j", CITY)
    write(AUDIT / "city_fileinfo.json", json.loads(raw_info))
    command("check-refs", CITY)
    event("roads", action="xml_reference_scan", command=["osmium", "cat", str(CITY), "-f", "osm"])
    meta, restrictions, reference = inspect(CITY)
    write(AUDIT / "roads.json", meta)
    write(AUDIT / "restrictions.json", restrictions)
    write(AUDIT / "window.json", reference)
    check(meta["missing_way_nodes"] == meta["restrictions_missing_refs"] == 0, "Incomplete references")
    check(meta["window"]["street_ways"] and meta["inside_nodes"], "Empty local extract")
    event("roads", city=digest(CITY), counts=meta["count"], local=meta["window"]["highway_ways"])


if __name__ == "__main__":
    with stage("roads"):
        main()
