"""Re-read the finished CPU2 snapshot and seal its exact contents in place."""
import csv
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from . import observations as obs
from . import roads
from .common import (AUDIT, BATCH, CHINA, CITY, LPR, PREP, PROJECT, RAW, REV,
                     check, digest, event, now, read, safe, stage, table, write)
from .locate import keyed
from .register import FOLDER, pixels, rows

MANIFEST = AUDIT / "manifest.json"
RECEIPT = AUDIT / "receipt.json"
BASE = PROJECT.parent.parent
PREVIOUS = PROJECT / "source.json"


def catalog():
    old = obs.inventory()
    check(digest(PREVIOUS) == digest(AUDIT / "previous_source.json"), "Changed legacy record")
    sources = []
    for r in old["files"]:
        sources.append(dict(path=r["path"], url=r["url"], license=old["license"], version=REV,
            file={k: r[k] for k in ("bytes", "sha256")}, status="reused",
            original_download_utc=None, prior_check=old["verified_at_utc"],
            rechecked_utc=json.loads((AUDIT / "unpack.jsonl").read_text().splitlines()[-1])["utc"]))
    for p in sorted((AUDIT / "sources").glob("*.json")):
        r = read(p)
        path = safe(Path(r["path"]))
        check(path.is_relative_to(RAW / "sources") and digest(path) == r["file"]
              and r["license"] and r["url"].startswith("https://") and r["version"]
              and (r.get("utc") or r.get("acquired_utc")), f"Source changed {p}")
        if path.suffix == ".json":
            read(path)
        if path.suffix == ".xml":
            root = ET.parse(path).getroot()
            check(root.tag.endswith("}full-text-retrieval-response") and
                  [k.tag.split("}")[-1] for k in root] == ["coredata"], "Check publisher XML")
        if path.suffix == ".pdf":
            pdf = path.read_bytes()
            pointer = int(pdf.rsplit(b"startxref", 1)[-1].split()[0])
            check(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
                  and pdf[pointer:].startswith(b"xref"), "Check planning PDF")
        if path.name == "tree.json":
            files = {w["path"]: w for w in read(path)}
            check(all(files[k]["size"] == size for k, (size, _) in obs.PINS.items())
                  and files[obs.ARCHIVE.name]["lfs"]["oid"] == obs.PINS[obs.ARCHIVE.name][1], "Author tree")
        sources.append(r)
    check(len({r["path"] for r in sources}) == len(sources), "Duplicate source")
    bundle = dict(batch=BATCH, prior_path=str(PREVIOUS), prior_copy="previous_source.json",
                  release=old["release_page"], revision=REV, originals=sources,
                  snapshot_utc=read(AUDIT / "china_fileinfo.json")["header"]["option"]["timestamp"],
                  dated_queries=read(AUDIT / "locations.json")["name_sources"],
                  public_search="search.md", gaps="materials.csv")
    write(AUDIT / "source.json", bundle)
    return len(sources)


def check_zip():
    entries = read(AUDIT / "members.json")["entries"]
    with zipfile.ZipFile(obs.ARCHIVE) as z:
        files = obs.central(z)
        check(len(files) == 23 and z.testzip() is None, "Archive CRC")
        for info, r in zip(z.infolist(), entries, strict=True):
            path = safe(PREP / info.filename)
            check(info.filename == r["path"] and info.file_size == r["bytes"]
                  and info.compress_size == r["compressed_bytes"] and f"{info.CRC:08x}" == r["crc32"],
                  "ZIP directory differs")
            if info.is_dir():
                check(path.is_dir(), r["path"])
            else:
                check(digest(path) == {k: r[k] for k in ("bytes", "sha256")}, r["path"])
    return dict(crc="passed", entries=len(entries), files=len(files),
                expanded_bytes=sum(r["bytes"] for r in entries))


def check_detections():
    totals = read(AUDIT / "totals.json")
    ids = totals["ids"]
    check(len(set(ids)) == len(ids) == 34, "Site count")
    daily, coverage, hourly = [], [], []
    sites, types = Counter(), Counter()
    for date in obs.DATES:
        actual = obs.day(date)
        check(actual == read(AUDIT / "days" / (date+".json")), f"Changed values {date}")
        s = actual["summary"]
        check(sorted(actual["sites"]) == ids and sum(actual["sites"].values()) == s["rows"]
              and sum(actual["types"].values()) == s["rows"], date)
        daily.append({k: str(v) for k, v in s.items()})
        types.update(actual["types"])
        sites.update(actual["sites"])
        for key in ids:
            h = actual["hours"][key]
            check(len(h) == 24 and sum(h) == actual["sites"][key], key)
            base = dict(date=date, intersection_id=key, file_present="True")
            coverage.append(dict(**base, rows=str(sum(h)), zero_hours=str(h.count(0))))
            hourly.extend(dict(**base, hour=f"{t:02}", rows=str(n)) for t, n in enumerate(h))
        event("readback", date=date, rows=s["rows"], sites=len(ids), vehicles=s["vehicles"])
    check(daily == rows(AUDIT / "daily.csv") and coverage == rows(AUDIT / "daily_coverage.csv")
          and hourly == rows(AUDIT / "hourly.csv"), "Daily/hourly exports")
    check(rows(PREP / "intersections.csv") ==
          [dict(intersection_id=i, days_present=str(len(daily)), rows=str(sites[i])) for i in ids],
          "Site table")
    vehicles = sum(int(d["vehicles"]) for d in daily)
    zero = sum(h["rows"] == "0" for h in hourly)
    check(totals["dates"] == len(daily) == 20 and totals["vehicle_days"] == vehicles == 2614334
          and totals["rows"] == sum(sites.values()) == 40616159 and totals["zero_hours"] == zero
          and totals["all_days_same_sites"] and totals["unassigned"] == 0, "Totals")
    aux = read(AUDIT / "auxiliary.json")
    with (LPR / "vehicle_type_mapping.csv").open(encoding="gb18030", newline="") as f:
        mapping = list(csv.DictReader(f))
    mapped = {r["vehicle_type"] for r in mapping}
    check(mapping == rows(PREP / "vehicle_type_mapping_utf8.csv")
          and aux["vehicle_types"]["records"] == dict(types)
          and sorted(types.keys()-mapped) == aux["vehicle_types"]["unmapped"]
          and sorted(mapped-types.keys()) == aux["vehicle_types"]["unused"], "Type mapping")
    raw = rows(LPR / "distance.csv")
    distances = {(r["intersection_id"], r["intersection_id_y"]): float(r["distance/m"]) for r in raw}
    check(len(raw) == len(distances) == len(ids)**2 and all(
        distances[i, j] == distances[j, i] and (distances[i, j] == 0 if i == j else distances[i, j] > 0)
        for i in ids for j in ids), "Distance table")
    pairs = rows(FOLDER / "distances.csv")
    check({frozenset((r["a"], r["b"])) for r in pairs} ==
          {frozenset((a,b)) for a,b in distances if a != b} and len(pairs) == 561
          and all(distances[r["a"], r["b"]] == float(r["published_m"]) for r in pairs), "Pair join")
    return dict(**totals, daily_sites=len(coverage), site_hours=len(hourly), pairs=len(pairs))


def check_maps():
    compare = read(AUDIT / "object_comparison.json")
    check(digest(CITY) == compare["city"] and digest(CHINA) == compare["original"]
          and compare["source_selected"] == compare["extract"], "PBF comparison")
    ledger = AUDIT / "ranges.json"
    if ledger.exists():
        transfer = read(ledger)
        with CHINA.open("rb") as f:
            for r in [transfer["prefix"], *transfer["ranges"]]:
                check(f.tell() == r.get("start", 0)
                      and hashlib.sha256(f.read(r["bytes"])).hexdigest() == r["sha256"]
                      and f.tell() == r.get("stop", r["bytes"]), "Transfer range")
            check(not f.read(1), "Extra PBF data")
    for name, path in (("china", CHINA), ("city", CITY)):
        cmd = ["osmium", "fileinfo", "-e", "-j", str(path)]
        event("readback", command=cmd)
        actual = json.loads(subprocess.check_output(cmd))
        expected = read(AUDIT / f"{name}_fileinfo.json")
        for item in (actual, expected):
            item["data"].pop("buffers", None)
        check(actual == expected, f"PBF metadata and full CRC32 {name}")
        event("readback", name=name, crc32=actual["data"]["crc32"], exit=0)
    event("readback", action="city_xml_stream")
    meta, restrictions, window = roads.inspect(CITY)
    check(json.loads(json.dumps(restrictions)) == read(AUDIT / "restrictions.json")
          and meta == read(AUDIT / "roads.json") and window == read(AUDIT / "window.json")
          and not meta["missing_way_nodes"] and not meta["restrictions_missing_refs"]
          and sum(meta["count"].values()) == compare["extract"]["objects"], "Road scan")
    bbox = read(PREP / "extent.geojson")
    check(bbox["properties"]["bbox_wgs84"] == roads.BOX and bbox["geometry"]["type"] == "Polygon"
          and "OpenStreetMap" in (PREP / "OSM_LICENSE.txt").read_text(), "Extract provenance")
    return dict(count=meta["count"], object_comparison=compare["extract"], missing_way_nodes=0,
                missing_restriction_refs=0, missing_roles=meta["restrictions_missing_roles"],
                local_missing_roles=sum(bool(r["missing_roles"]) and r["in_window"] for r in restrictions),
                incomplete_other_relations=sum(meta["incomplete_by_type"].values()),
                full_pbf_readback=["china", "city"])


def check_locations(ids):
    data = read(AUDIT / "locations.json")
    check(sorted(k for group in data["classes"].values() for k in group) == ids == sorted(pixels()[0])
          and data["review"] == digest(FOLDER / "review.csv")
          and read(FOLDER / "fit.json")["image"] == digest(obs.MAP), "Site classes")
    for image in [obs.MAP] + [FOLDER / f"alignment_{i}.png" for i in range(4)]:
        with Image.open(image) as src:
            check(src.format == "PNG", image.name)
            src.load()
    decisions = keyed(FOLDER / "review.csv", ids)
    markers = keyed(FOLDER / "markers.csv", ids)
    sites = keyed(PREP / "intersection_locations.csv", ids)
    coords = read(AUDIT / "window.json")["coordinates"]
    names = defaultdict(set)
    for item in rows(FOLDER / "street_evidence.csv"):
        if float(item["gap_m"]) <= 35 and item["name"]:
            names[item["intersection_id"], item["layer"]].add(item["name"])
    leads = []
    for key, r in sites.items():
        decision = decisions[key]
        check(key in data["classes"][r["status"]] and r["status"] == decision["status"]
              and r["node_hypotheses"] == decision["nodes"] and r["visual_evidence"] == decision["reason"]
              and all(r[k] == v for k, v in markers[key].items())
              and roads.contains(roads.BOX, float(r["estimated_lon"]), float(r["estimated_lat"])), key)
        nodes = r["node_hypotheses"].replace("|", " ").split()
        check(all(roads.contains(roads.BOX, *coords[n]) for n in nodes), "Anchor outside extract")
        for axis, col in enumerate(("junction_group_mean_lon", "junction_group_mean_lat")):
            if r["status"] == "已确认":
                check(abs(float(r[col])-sum(coords[n][axis] for n in nodes)/len(nodes)) < 1e-7, col)
            else:
                check(not r[col], "Unverified junction mean")
        leads.append(dict(intersection_id=key, status=r["status"],
            **{"within_35m_"+layer: " / ".join(sorted(names[key, layer]))
               for layer in ("230101", "20230310", "later")}))
    table(PREP / "street_name_leads.csv", leads)
    check(rows(PREP / "street_name_leads.csv") == leads, "Name evidence")
    return dict(classes=data["classes"], coverage=len(sites), sensor_positions=0,
                later_name_leads=sum(bool(r["within_35m_later"]) for r in leads))


def artifacts():
    # Limit source scope to the two original files, this batch's source
    # directories and the named historical snapshot. Do not bind unrelated work.
    originals = {safe(Path(r["path"])): r["file"] for r in read(AUDIT / "source.json")["originals"]}
    selected = {PREVIOUS: "legacy", **{p: "original" for p in originals}}
    folders = [(PREP, "prepared"), (AUDIT, "audit")]
    for group in ("geofabrik", "references", "supplement", "geography"):
        folders.append((RAW / "sources" / group / BATCH, "excluded_response"))
    for folder, kind in folders:
        for p in safe(folder).rglob("*"):
            if safe(p).is_dir() or p in (MANIFEST, RECEIPT) or p in originals:
                continue
            check(p.is_file() and (kind != "excluded_response" or p.name.startswith(".")),
                  f"Unclassified source {p}")
            selected[p] = kind
    output = []
    for p, role in sorted(selected.items()):
        actual = digest(p)
        check(actual["bytes"] == p.stat().st_size and (p not in originals or actual == originals[p]),
              f"File changed {p}")
        output.append(dict(path=str(p.relative_to(BASE)), role=role, **actual))
    return output


def build(ctx):
    check(not RECEIPT.exists(), "Receipt without manifest")
    required = ["references", "geofabrik", "unpack", "summarize", "roads", "compare",
                "register", "supplement", "locate"]
    versions = {}
    for name in required + ["geography"]:
        log = AUDIT / (name + ".jsonl")
        if name not in required and not log.exists():
            continue
        final = json.loads(log.read_text().splitlines()[-1])
        check(final.get("action") == "done" and final["exit"] == 0, f"Check last {name} attempt")
        versions[name] = final["code"]
    check((AUDIT / "search.md").stat().st_size > 0, "Public search notes")
    materials = rows(AUDIT / "materials.csv")
    check({r["category"] for r in materials} == {"已有", "补取", "缺失", "待核实"}
          and all(len(r) == 6 and all(r.values()) for r in materials), "Gap table")
    summary = dict(sources=catalog(), materials=len(materials), archive=check_zip())
    event("readback", **summary)
    summary["detections"] = check_detections()
    summary["locations"] = check_locations(summary["detections"]["ids"])
    summary["maps"] = check_maps()
    event("readback", action="checks_passed", code=ctx["code"])
    files = artifacts()
    write(MANIFEST, dict(batch=BATCH, host=ctx["host"], base=str(BASE), created_utc=now(), code=ctx["code"],
          stage_versions=versions, revision=REV, prepared=str(PREP), audit=str(AUDIT),
          checks=summary, files=files, excludes=["manifest.json", "receipt.json"]))


def verify(publish=False):
    manifest = read(MANIFEST)
    bound = digest(MANIFEST)
    check(manifest["base"] == str(BASE) and manifest["batch"] == BATCH and manifest["revision"] == REV
          and manifest["host"] == "cpu2" and manifest["prepared"] == str(PREP)
          and manifest["audit"] == str(AUDIT), "Batch identity")
    files = artifacts()
    check(files == manifest["files"] and digest(MANIFEST) == bound, "Final path, inventory or SHA-256")
    receipt = dict(batch=BATCH, host=manifest["host"], code=manifest["code"], manifest=str(MANIFEST),
        manifest_digest=bound, count=len(files), bytes=sum(r["bytes"] for r in files),
        by_role=dict(Counter(r["role"] for r in files)), verification="path set, bytes and SHA-256",
        archive="CPU2 in place", status="static_files_verified", checks=manifest["checks"],
        limitations="Partial junction identification. No measured sensor coordinates or timed signal plans. No simulation.")
    if publish and not RECEIPT.exists():
        write(RECEIPT, dict(verified_utc=now(), **receipt))
    saved = read(RECEIPT)
    check(saved.pop("verified_utc") and saved == receipt, "Receipt mismatch")
    print(json.dumps(dict(verified=len(files), bytes=receipt["bytes"], manifest=bound,
                          receipt=digest(RECEIPT)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    action, = sys.argv[1:]
    check(action in ("seal", "verify"), "Choose seal or verify")
    with stage("seal") as ctx:
        if action == "seal" and not MANIFEST.exists():
            event("readback", action="start", **ctx)
            try:
                build(ctx)
            except BaseException as exc:
                if not MANIFEST.exists():
                    event("readback", action="failed", error=str(exc)[:300], exit=1)
                raise
        verify(publish=action == "seal")
