"""Reconcile the independent CSV audit and seal its CPU2 evidence in place."""
import argparse
import csv
import gzip
import json
from collections import Counter

from experiment_archive import read, safe, sha, snapshot

from .acquire import FILES, ZIP, source, verify
from .common import context, layout, lock, now, write_json
from .scan import EXPECTED, ratio, require, tables


def reconcile(folder, raw):
    summary = read(folder / "summary.json")
    rows = summary["daily_and_total"]
    require(summary["qc"] == "pass" and [r["date"] for r in rows] == [*EXPECTED, "ALL"], "Dates")
    progress = [json.loads(s) for s in (folder / "progress.jsonl").read_text().splitlines()]
    require(progress[-1]["stage"] == "complete" and
            [r["date"] for r in progress if r["stage"] == "day"] == list(EXPECTED), "Progress")
    with (folder / "daily.csv").open(encoding="utf-8", newline="") as f:
        for record, row in zip(csv.DictReader(f), rows, strict=True):
            require(all(str(row[k]) == v for k, v in record.items()), "Daily CSV")
    info, ref = tables(raw)
    require(len(info) == 4718 and len(ref) == 6760 and info.keys() <= ref.keys()
            and all(info[k]["points"] == ref[k]["points"] for k in info), "Tables")
    with (folder / "table_differences.csv").open(encoding="utf-8", newline="") as f:
        require([r["edge_id"] for r in csv.DictReader(f)] == sorted(ref.keys() - info.keys()),
                "Reference-only IDs")

    edge_totals, pair_totals = Counter(), Counter()
    for r in rows:
        day = r["date"]
        if day != "ALL":
            require((r["trips"], r["events"]) == EXPECTED[day], day)
            events = trips = single = tied = backward = failures = 0
            with gzip.open(folder / f"{day}_trips.csv.gz", "rt", encoding="utf-8", newline="") as f:
                for start, n, first, last, back, same, mi, mr, gap in list_after_header(f):
                    require(int(start) == events + 1 and int(n) > 0, "Trip row coverage")
                    require(r["min_s"] <= float(first) <= r["max_s"] and
                            r["min_s"] <= float(last) <= r["max_s"], "Event time limits")
                    events += int(n)
                    trips += 1
                    single += int(n) == 1
                    tied += int(same)
                    backward += int(back)
                    failures += any(map(int, (mi, mr, gap)))
            require((events, trips, single, tied, backward, trips - failures) ==
                    tuple(r[k] for k in ("events", "trips", "single", "equal_time", "backward",
                                          "all_tables_pass")), "Trip rollup")
        for kind, field, totals in (("edges", "events", edge_totals),
                                    ("pairs", "transfers", pair_totals)):
            counts = Counter()
            with (folder / f"{day}_{kind}.csv").open(encoding="utf-8", newline="") as f:
                for line in csv.DictReader(f):
                    if kind == "edges":
                        key = line["edge_id"]
                        require(key in info and key in ref and
                                line["in_edgeinfo"] == line["in_tartu_edge"] == "1", "Edge inclusion")
                    else:
                        a, b = key = line["from_edge"], line["to_edge"]
                        require(info[a]["target"] == info[b]["source"] and
                                line["target_equals_source"] == "1", "Directed pair")
                    count, trips = int(line[field]), int(line["trips"])
                    require(0 < trips <= min(r["trips"], count) and (field, key) not in counts, "Counts")
                    counts[field, key] = count
                    counts["trips", key] = trips
            require(len(counts) == 2 * r[kind] and
                    sum(v for (metric, _), v in counts.items() if metric == field) == r[field], field)
            if day == "ALL":
                require(totals == counts, f"Union of daily {kind}")
            else:
                totals.update(counts)
        require(r["events"] == r["trips"] + r["transfers"], "Transitions")
    for field in ("events", "trips", "transfers", "single", "equal_time", "backward",
                  "all_tables_pass", "noncontiguous_ids", "single_pass"):
        require(sum(r[field] for r in rows[:-1]) == rows[-1][field], field)
    require([rows[-1][k] for k in ("trips", "events", "edges", "transfers", "pairs", "single")] ==
            [908150, 45486178, 4718, 44578028, 6886, 33], "Overall totals")
    return summary


def list_after_header(stream):
    reader = csv.reader(stream, strict=True)
    require(next(reader) == ["first_data_row", "events", "first_event_s", "last_event_s",
                             "backward", "same_time", "missing_info", "missing_ref", "unjoined"],
            "Trip detail schema")
    return reader


def originals(raw, audit):
    records = {}
    for name in FILES:
        attempts = sorted((audit / "acquisition").glob("*/" + name + ".json"))
        history = [read(p) for p in attempts]
        require(history and all(h["path"] == str(raw / name) for h in history), name)
        valid = [h for h in history if h["status"] == "verified"]
        if not valid:
            require(name == ZIP and not (raw / name).exists(), "Missing or unregistered data")
            records[name] = dict(path=str(raw / name), status="missing", source=source(name),
                                 attempts=[str(p.relative_to(audit)) for p in attempts],
                                 responses=[h.get("transfer") for h in history])
            continue
        actual = verify(raw / name, name)
        require(all(h["verified"] == actual for h in valid), "Acquisition differs from CPU2")
        first = valid[0]
        if first["action"] == "download":
            t = first["transfer"]
            require(t["curl_exit"] == 0 and t["statuses"][-1] == "200" and
                    (t["bytes"], t["sha256"]) == (actual["bytes"], actual["sha256"]), name)
        records[name] = {**first, "rechecked_utc": now(),
                         "attempts": [str(p.relative_to(audit)) for p in attempts]}
    return records


def unchecked(summary, raw):
    fields = {
        "edges": ["external_edge_id", "from_to_direction", "projected_geometry",
                  "edge_original_class", "edge_passenger"],
        "events": ["events_edge_present", "events_direction", "events_passenger"],
        "pairs": ["endpoints", "connection_and_via", "original_class", "passenger"],
        "transfers": ["endpoints", "connection_and_via", "original_class", "passenger"],
        "trips": ["all_edges", "all_directions", "all_connections", "all_original_class",
                  "all_passenger", "depart", "exitTimes"],
        "single": ["edge", "direction", "original_class", "passenger"],
    }
    metrics = {}
    for r in summary["daily_and_total"]:
        metrics[r["date"]] = {f"{unit}.{name}": ratio(None, r[unit])
                              for unit, names in fields.items() for name in names}
    return dict(status="unverified", reason="No verified calibration ZIP or original network",
                network_root=str(raw / "zenodo_8125656"), candidate_count=None,
                published_case="2023-06-01 (filename), 24 hours (record description)",
                actual_dates=None, other_dates_in_linked_release=None,
                contents={k: "unverified" for k in (
                    "directories", "net", "net-file", "OD", "sensor_counts", "vehicle_types",
                    "vehicle_ids", "ordered_routes", "depart", "exitTimes", "configuration",
                    "additional_files", "output", "June_1_route_multiset", "June_1_time_identity")},
                time_policy="The first CSV event does not establish a departure.",
                reference_geometry=ratio(None, summary["tables"]["tartu_edge"]),
                daily_and_total=metrics)


def seal(generation):
    raw, project, audit = layout()
    folder = safe(audit / "trajectory", generation)
    receipt_file = audit / "receipt.json"
    manifest_file = audit / "manifest.json"
    status_file = audit / "network_status.json"
    catalog = project / "source.json"
    require(not receipt_file.exists(), "This delivery already has a receipt")
    meta = context()
    require(meta["host"].split(".")[0] == "cpu2", "CPU2 delivery only")
    summary = reconcile(folder, raw)
    records = originals(raw, audit)
    require(records[ZIP]["status"] == "missing", "Network available, complete XML checks before sealing")
    config = read(folder / "config.json")
    for name, hashes in config["inputs"].items():
        require(all(records[name]["verified"][k] == v for k, v in hashes.items()), "Scan inputs")
    status = unchecked(summary, raw)
    if not status_file.exists():
        write_json(status_file, status)
    require(read(status_file) == status, "Network status conflict")
    with lock(project, "source"):
        if not catalog.exists():
            write_json(catalog, dict(**meta, audit=str(audit), raw=str(raw), files=records,
                                     dates=summary["dates"], network=status["network_root"],
                                     network_status=status["status"], scan_code=config["code"]))
        existing = read(catalog)
        require(existing["audit"] == str(audit) and existing["dates"] == summary["dates"]
                and all(existing["files"][k].get("verified") == v.get("verified")
                        for k, v in records.items()), "Preserve earlier source catalog")
    evidence = snapshot(audit)
    evidence.pop(manifest_file.name, None)
    files = snapshot(raw)
    require(set(files) == {n for n, r in records.items() if r["status"] == "verified"} and
            all(records[n]["verified"][k] == v for n, h in files.items() for k, v in h.items()),
            "Raw directory differs from validated files")
    source_facts = dict(bytes=catalog.stat().st_size, sha256=sha(catalog))
    groups = {str(raw): files, str(audit): evidence}
    if not manifest_file.exists():
        write_json(manifest_file, dict(**meta, generation=generation, groups=groups,
                                       catalog={str(catalog): source_facts}))
    manifest = read(manifest_file)
    require(manifest["generation"] == generation and manifest["groups"] == groups and
            manifest["catalog"] == {str(catalog): source_facts}, "Manifest conflict")
    check = snapshot(audit)
    check.pop(manifest_file.name)
    require(check == manifest["groups"][str(audit)] and snapshot(raw) == files and
            source_facts == dict(bytes=catalog.stat().st_size, sha256=sha(catalog)), "Archive reread")
    payload = [*files.values(), *evidence.values(), source_facts]
    result = write_json(receipt_file, dict(
        **meta, verified_utc=now(), path=str(audit), receipt=str(manifest_file),
        sha256=sha(manifest_file), source=str(catalog), source_sha256=source_facts["sha256"],
        files=len(payload), bytes=sum(f["bytes"] for f in payload),
        originals=len(files), evidence_files=len(evidence), status="partial",
        complete=["trajectory", "tables", "hourly_inventory", "CPU2_verified_available_files"],
        unverified=["calibration", "original_network", "SUMO_static", "reproduction"],
        checks=summary["daily_and_total"][-1]["tables"], trajectory=str(folder),
        scan_code=config["code"], recovery="TRAFFICFLOW_BATCH_ID=" + meta["batch"] +
        f"_resume python -B -m dataset.tartu.acquire {ZIP}"))
    require(result["sha256"] == sha(manifest_file) and read(receipt_file) == result, "Receipt")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seal the CSV-only fallback if the official ZIP is unavailable")
    parser.add_argument("generation")
    seal(parser.parse_args().generation)
