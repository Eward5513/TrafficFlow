"""Verify the resumed Tartu audit in place, retaining the previous source catalog."""
import argparse
import csv
import gzip
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from experiment_archive import read, safe, sha, snapshot

from .acquire import FILES, ZIP, verify
from .calibration import DAY
from .common import check_file, context, layout, lock, now, part, write_json
from .scan import EXPECTED, require
from .seal import originals, reconcile as reconcile_scan


def reconcile(cal, net, trajectory):
    comparison = read(cal / "comparison.json")
    outputs = read(cal / "outputs.json")
    for folder in (cal, net):
        lines = (folder / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        end = json.loads(lines[-1])
        require(end["stage"] == "complete" and end["generation"] == folder.name, "Incomplete stage")
    require([(int(float(b)), int(float(e))) for b, e, _ in outputs["aggregated_intervals"]] ==
            [(i*3600, (i+1)*3600) for i in range(24)] and outputs["fcd"]["steps"] == 86400,
            "Output intervals")
    counts = Counter()
    with gzip.open(cal / "route_multiplicity.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            n, m, finished = (int(row[k]) for k in ("csv", "vehroute_all", "vehroute_arrived"))
            length = len(row["ordered_edges"].split())
            counts.update(csv_trips=n, vehicles=m, arrived=finished, csv_events=length*n,
                          route_edges=length*m, multiset_intersection=min(n, m),
                          common_distinct_routes=int(min(n, m) > 0),
                          equal_multiplicity=int(n == m and n > 0))
    require(all(comparison[k] == v for k, v in counts.items()), "Route multiplicities")
    rows = read(net / "summary.json")["daily_and_total"]
    original = read(trajectory / "summary.json")["daily_and_total"]
    require([r["date"] for r in rows] == [*EXPECTED, "ALL"], "Missing dates")
    summed = Counter()
    for r, source in zip(rows, original, strict=True):
        day, metrics = r["date"], r["metrics"]
        require(day == source["date"], "Date order")
        for label, item in metrics.items():
            unit = label.split("_")[0]
            denominator = source[{"edge": "edges", "pair": "pairs"}.get(unit, unit)]
            require(item["passed"]+item["unknown"]+item["failed"] == item["denominator"] ==
                    denominator, "Metric denominator")
        if day == "ALL":
            require(all(metrics[k]["passed"] == v for k, v in summed.items()), "Daily sums")
            continue
        actual = Counter()
        with gzip.open(net / (day+"_trips.csv.gz"), "rt", encoding="utf-8", newline="") as f:
            events = failures = 0
            for row in csv.DictReader(f):
                length = int(row["events"])
                require(int(row["first_data_row"]) == events+1, "Event coverage")
                events += length
                failures += bool(row["issues"])
                flags = [int(row[k]) for k in ("all_edges", "all_directions", "all_connections",
                                               "all_passenger")]
                require(flags == sorted(flags, reverse=True), "Nested trip results")
                for key, value in zip(("present", "direction", "connected", "passenger"), flags):
                    actual["trips_"+key] += value
                    if length == 1 and key != "connected":
                        actual["single_"+key] += value
        require(events == source["events"] and failures == r["affected_trips"] ==
                metrics["trips_passenger"]["failed"] and
                all(metrics[k]["passed"] == n for k, n in actual.items()), "Trip details")
        with gzip.open(net / (day+"_failures.csv.gz"), "rt", encoding="utf-8", newline="") as f:
            require(len({x["first_data_row"] for x in csv.DictReader(f)}) == failures, "Failure union")
        summed.update({k: m["passed"] for k, m in metrics.items()
                       if k.startswith(("trips_", "events_", "transfers_", "single_"))})
    return rows[-1], comparison


def update_catalog(project, saved, body):
    target = project / "source.json"
    with lock(project, "source"):
        if sha(target) == sha(saved):
            temp = part(target)
            write_json(temp, body)
            os.replace(temp, target)
            fd = os.open(project, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        current = read(target)
        require(all(current[k] == v for k, v in body.items() if k != "updated_utc"),
                "Conflicting catalog")
    return target


def recheck(raw, audit, trajectory, prior_catalog):
    """Reconcile the current scan and acquisition without changing acquisition history."""
    config = read(trajectory / "config.json")
    require(config["batch"] == audit.name, "Wrong scan batch")
    summary = reconcile_scan(trajectory, raw)
    require(dict(summary["dates"], calibration=[DAY]) == prior_catalog["dates"], "Release dates")
    records = originals(raw, audit)
    for name, item in records.items():
        original = prior_catalog["files"][name]
        require(item["action"] == "reuse" and item["verified"] == original["verified"]
                and item["source"] == original["source"], "Changed original " + name)
        if name != ZIP:
            require(all(item["verified"][k] == v for k, v in config["inputs"][name].items()),
                    "Scan input " + name)
        # The receipt timestamps the final recheck. Keep the saved catalog
        # reproducible if publication stops between the catalog and receipt.
        item.pop("rechecked_utc")
        for key in ("acquisition_batch", "provided_by_user", "observed_utc",
                    "file_mtime_utc", "acquired_utc"):
            if key in original:
                item[key] = original[key]
        item["original_action"] = original.get("original_action", original["action"])
        print("Reverified", name, item["verified"]["bytes"], flush=True)
    return records, config["code"]


def main(generation):
    raw, project, audit = layout()
    net = safe(audit / "network", generation)
    meta = context()
    require(meta["host"].split(".")[0] == "cpu2" and not (audit / "receipt.json").exists(),
            "Use the unsealed CPU2 generation")
    cfg = read(net / "config.json")
    cal = safe(audit / "calibration", Path(cfg["calibration"]).name)
    cc, package = read(cal / "config.json"), read(cal / "package.json")
    prior = cc["prior_receipt"]
    previous = safe(audit.parent, prior["batch"])
    repeat = prior["status"] == "verified"
    trajectory = (safe(audit / "trajectory", Path(cfg["trajectory"]).name) if repeat
                  else Path(prior["trajectory"]))
    require(str(cal) == cfg["calibration"] and cfg["trajectory"] == str(trajectory) and
            read(previous / "receipt.json") == prior and sha(previous / "manifest.json") == prior["sha256"],
            "Dependency identity")
    saved = cal / "prior_source.json"
    require(sha(saved) == prior["source_sha256"], "Preserved catalog")
    old = read(saved)
    evidence = snapshot(previous)
    for name in ("receipt.json", "manifest.json"):
        evidence.pop(name)
    require(evidence == read(previous / "manifest.json")["groups"][str(previous)], "Prior evidence")
    total, comparison = reconcile(cal, net, trajectory)
    if repeat:
        records, scan_code = recheck(raw, audit, trajectory, old)
    else:
        scan_code = prior["scan_code"]
        records = old["files"]
        records[ZIP] = read(Path(cc["acquisition"]))
        records[ZIP].update(provided_by_user=True, observed_utc=records[ZIP]["verified_utc"],
                            file_mtime_utc=datetime.fromtimestamp((raw/ZIP).stat().st_mtime, timezone.utc).isoformat())
        for name in FILES:
            item = records[name]
            require(item["path"] == str(raw/name) and item["status"] == "verified" and
                    verify(raw / name, name) == item["verified"], "Rechecking " + name)
            item["acquisition_batch"] = audit.name if name == ZIP else previous.name
            item["resume_action"] = "reuse"
            print("Verified", name, item["verified"]["bytes"], flush=True)
    members = {m["path"]: m for m in records[ZIP]["verified"]["members"]}
    for item in package["extracted"]:
        path = safe(raw / "zenodo_8125656", item["member"])
        require(str(path) == item["path"] and all(item[k] == members[item["member"]][k] == v
                for k, v in check_file(path).items()), "Extracted member")
    require(package["network_path"] == cfg["network"] and
            sha(Path(cfg["network"])) == cfg["network_sha256"], "Candidate identity")
    versions = dict(trajectory=scan_code, acquisition=read(Path(cc["acquisition"]).parent /
                    "context.json")["code"], calibration=cc["code"], network=cfg["code"])
    body = dict(batch=audit.name, host=meta["host"], branch=meta["branch"], updated_utc=now(),
                code=meta["code"], versions=versions, audit=str(audit), raw=str(raw), files=records,
                dates={**old["dates"], "calibration": [DAY]}, network=cfg["network"],
                network_status="verified", network_sha256=cfg["network_sha256"],
                extracted=package["extracted"], selection=package["selection"],
                previous=dict(batch=previous.name, catalog=str(saved), sha256=sha(saved),
                              receipt=str(previous / "receipt.json"), manifest_sha256=prior["sha256"],
                              issue=None if repeat else "HTTP 403; user supplied v1"))
    catalog = update_catalog(project, saved, body)
    roots = (raw, audit) if repeat else (raw, previous, audit)
    groups = {str(folder): snapshot(folder) for folder in roots}
    groups[str(audit)].pop("manifest.json", None)
    require(set(groups[str(raw)]) == set(FILES) |
            {str(Path(i["path"]).relative_to(raw)) for i in package["extracted"]}, "Raw scope")
    facts = dict(bytes=catalog.stat().st_size, sha256=sha(catalog))
    manifest = audit / "manifest.json"
    if not manifest.exists():
        write_json(manifest, dict(**meta, versions=versions, generation=generation,
                                  groups=groups, catalog={str(catalog): facts}))
    saved_manifest = read(manifest)
    require(saved_manifest["groups"] == groups and saved_manifest["catalog"] == {str(catalog): facts}
            and saved_manifest["generation"] == generation and sha(catalog) == facts["sha256"],
            "Manifest or catalog changed")
    for root, contents in groups.items():
        check = snapshot(Path(root))
        if root == str(audit):
            check.pop("manifest.json")
        require(check == contents, "Evidence readback")
    payload = [facts] + [item for group in groups.values() for item in group.values()]
    receipt = write_json(audit / "receipt.json", dict(
        **meta, verified_utc=now(), versions=versions, path=str(audit), receipt=str(manifest),
        sha256=sha(manifest), source=str(catalog), source_sha256=facts["sha256"],
        groups={k: len(v) for k, v in groups.items()}, files=len(payload),
        bytes=sum(i["bytes"] for i in payload), status="verified", originals=len(FILES),
        extracted=len(package["extracted"]), calibration=str(cal), network=str(net),
        actions=dict(Counter(r["action"] for r in records.values())),
        dates=body["dates"], previous=body["previous"],
        trajectory=str(trajectory), network_file=cfg["network"], network_sha256=cfg["network_sha256"],
        checks=total, june_1=comparison, class_assumption="passenger", original_class="unknown",
        reproduction="Insufficient for ten days; no confirmed CSV departures or original routes.xml"))
    require(sha(manifest) == receipt["sha256"], "Receipt readback")
    print({k: receipt[k] for k in ("status", "files", "bytes", "groups", "sha256", "source_sha256")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("generation")
    main(parser.parse_args().generation)
