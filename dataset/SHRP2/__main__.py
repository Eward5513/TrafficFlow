"""CPU2 controller. One immutable publication per generation, independent row and join caches."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing
from pathlib import Path
import re
import resource
import shutil
import socket
import sys
import tempfile
import time
import traceback
from urllib.parse import urlencode

import numpy as np
import psutil

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from .common import (CFG, check_external, describe, fetch, log, norm, read, record, require, safe,
                     sha, snapshot, timestamp)
from .compare import summarize
from .extract import extract, inventory, official
from .network import derive, obtain
from .report import render
from .scan import scan

MODULE = Path(__file__).resolve().parent
GIB = 1 << 30


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--days", default="01-10")
    cli.add_argument("--network", default="auto", help="auto, official, local AMS directory or ZIP")
    cli.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    cli.add_argument("--batch", required=True)
    cli.add_argument("--generation", required=True)
    cli.add_argument("--stage", choices=("all", "network", "counts", "deliver"), default="all")
    cli.add_argument("--from-generation", help="verified generation to supplement with official counts")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.stage == "counts":
        require(args.resume and args.from_generation and args.from_generation != args.generation
                and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", args.from_generation),
                "counts needs --resume and a distinct --from-generation")
    require(all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,80}", v) for v in [args.batch, args.generation]), "bad id")
    chosen = set()
    for part in args.days.split(","):
        require(re.fullmatch(r"\d{1,2}(-\d{1,2})?", part), part)
        ends = part.split("-")
        lo, hi = int(ends[0]), int(ends[-1])
        require(1 <= lo <= hi <= 25, part)
        chosen.update(f"{i:02d}" for i in range(lo, hi+1))
    args.days = sorted(chosen)
    args.source = args.source.resolve(strict=True)
    return args


def one_day(src, day, listing, work, code, cache_key, network_only):
    resource.setrlimit(resource.RLIMIT_AS, (40*GIB, 40*GIB))
    day_root = work / day
    day_root.mkdir(exist_ok=True)
    info = {}
    try:
        # Keep network-only recovery independent of the CSV interpreter and encoding scratch.
        task = day_root / "receipt.json"
        if network_only:
            info = read(task)
            require(str(info["gzip"]["path"]) == listing["path"], "source changed")
            check_external([info[k] for k in ("csv", "gzip", "receipt")])
            info["action"] = "reused"
        else:
            with ar.locked(safe(src, f"extracted/day{day}/extract.lock")):
                info = extract(src, day, listing, day_root, code)
                record(task, info)
        identity = ar.identifier([cache_key, day, info["csv"]["sha256"]])
        cache = day_root / (identity + ".json")
        if cache.exists():
            details = read(cache)
            folder = safe(day_root, details["folder"])
            if snapshot(folder) == details["files"]:
                return info, details, "reused", None
        require(not network_only, f"independent scan missing for {day}, resume all")
        folder = Path(tempfile.mkdtemp(dir=day_root, prefix="scan-"))
        stats = scan(day, day_root / "encoding", folder, code)
        require(stats["raw"] == info["records"], "CSV count drift")
        details = dict(folder=folder.name, code=code, files=snapshot(folder), identity=identity)
        record(cache, details)
        return info, details, "new", None
    except Exception:
        return info, None, "failed", traceback.format_exc()


def link_files(folder, dest, files):
    dest.mkdir()
    for name in sorted(files):
        target = safe(dest, name)
        target.parent.mkdir(exist_ok=True, parents=True)
        os.link(safe(folder, name), target)
    require(snapshot(dest) == files, "cache changed")


def verify_counts(days, history):
    """Keep good catalog evidence. Use narrower Socrata counts after a failed grouped query."""
    catalog_url = f'https://data.transportation.gov/api/views/{CFG["dataset"]}'
    api = history[-1]["official"] if history else official(days)
    if set(api["counts"]) == set(days):
        return api
    try:
        before = fetch(catalog_url, json.load)
        require(before["rowsUpdatedAt"] == CFG["rowsUpdatedAt"] and before["id"] == CFG["dataset"],
                "USDOT version mismatch")
        previous = api.pop("errors", [])
        api.setdefault("previous_errors", []).extend(previous)
        api.update(errors=[], rowsUpdatedAt=before["rowsUpdatedAt"])
        top = next(c for c in before["columns"] if c["fieldName"] == "day_id")["cachedContents"]["top"]
        counts = {norm(str(v["item"])).zfill(2): int(v["count"]) for v in top}
        api["catalog"] = {d: counts[d] for d in days if d in counts}
        missing = sorted(set(days)-api["counts"].keys(), key=lambda d: (d in counts, d))
        queries = api.setdefault("per_day_queries", {})
        for day in missing:
            query = urlencode({"$select": "count(*) as n", "$where": "day_id="+norm(day)})
            queries[day] = f'https://data.transportation.gov/resource/{CFG["dataset"]}.json?{query}'

        def count(day):
            log("USDOT count", day)
            rows = fetch(queries[day], json.load, attempts=1, timeout=180)
            require(len(rows) == 1 and int(rows[0]["n"]) > 0, "missing count")
            return int(rows[0]["n"])

        fresh = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(0, len(missing), 2):
                jobs = {day: pool.submit(count, day) for day in missing[i:i+2]}
                for day, future in jobs.items():
                    try:
                        fresh[day] = future.result()
                        log("USDOT count confirmed", day, fresh[day])
                    except Exception as exc:
                        api["errors"].append(f"{day}: {exc}")
                if not any(d in fresh for d in jobs):
                    break
        after = fetch(catalog_url, json.load)
        require(after["rowsUpdatedAt"] == before["rowsUpdatedAt"], "changed during count")
        api["counts"].update(fresh)
    except Exception as exc:
        api.setdefault("errors", []).append(str(exc))
    return api


def update(item, status, failure=None, reports=None):
    item.update(scope=status, time=timestamp())
    if failure:
        item["failure"] = failure
    else:
        item.pop("failure", None)
    idx.update(item, reports)


def seal(dest, marker, item, report_name):
    manifest = dest / "manifest.json"
    payload = read(manifest)
    actual = snapshot(dest)
    require(actual.pop("manifest.json")["sha256"] == sha(manifest) and actual == payload["files"],
            "CPU2 file verification failed")
    check_external(payload["external"])
    root = ar.cpu_root()
    require(dest.stat().st_dev == root.stat().st_dev and payload["path"] == str(dest.relative_to(root))
            and payload["batch"] == item["batch"] and payload["generation"] == item["generation"],
            "CPU2 path or task identity mismatch")
    qc = read(dest / "qc.json")
    receipt = dict(path=payload["path"], files=len(actual), bytes=sum(v["bytes"] for v in actual.values()),
                   external=len(payload["external"]), manifest=describe(manifest), verified=True,
                   code=payload["code"], training="not_applicable", qc=qc["execution"])
    if marker.exists():
        previous = read(marker)
        require(all(previous.get(k) == v for k, v in receipt.items()), "receipt conflict")
    else:
        record(marker, dict(time=timestamp(), **receipt))
    require(read(marker)["manifest"] == describe(manifest), "receipt readback")
    item.update(archive=dict(path=receipt["path"], files=receipt["files"], bytes=receipt["bytes"],
                             receipt=str(marker.relative_to(root)), sha256=sha(marker)),
                code=payload["code"])
    body = (dest / "report.md").read_bytes()
    item["time"] = read(marker)["time"]
    item["scope"] = (f'{qc["execution"]}，场景 {len(qc["days"])}/{len(qc["planned"])}，'
                     f'{qc["pair_count"]} 对，路网 {qc["reference"]}。清单 {receipt["path"]}/manifest.json。'
                     f'{qc["science"]}。开始 {payload["start"]}')
    item.pop("failure", None)
    idx.update(item, {report_name: body})
    require(sha(dr.code_root()/report_name) == sha(dest/"report.md") and
            idx.describe(item) in (dr.code_root()/idx.INDEX).read_text(encoding="utf-8"), "delivery readback")
    log("CPU2 verified", marker, receipt, qc)
    return 0 if qc["execution"] == "complete" else 2


def capacity(src, work, planned, workers):
    # Conservative headroom for decoded CSV, dictionary arrays, details, versioned products and merge.
    rows = sum((item.get("download_rows") or item.get("historical_rows") or 20_000_000)
               for item in planned.values())
    need = max(rows*640, sum(i.get("bytes", 0) for i in planned.values())*48)+16*GIB
    while True:
        free = min(shutil.disk_usage(p).free for p in (src, work))
        mem = psutil.virtual_memory().available
        limit = min(workers, (mem-16*GIB)//(40*GIB), max(1, len(os.sched_getaffinity(0))//4))
        log("resources", dict(free=free, required=need, available_ram=mem, workers=limit))
        if limit > 0 and free > need and min(os.statvfs(p).f_favail for p in (src, work)) > 10000:
            return limit
        time.sleep(45)


def supplement(args, work, stage, dest, marker, item, report_name):
    """Reconcile a late count response without touching the previous scientific generation."""
    prior = safe(dest.parent, args.from_generation)
    receipt = safe(marker.parent.parent, args.from_generation+"/verified.json")
    accepted = read(receipt)
    require(accepted["verified"] and accepted["manifest"] == describe(prior/"manifest.json"), receipt)
    manifest = read(prior/"manifest.json")
    files = snapshot(prior)
    files.pop("manifest.json")
    require(files == manifest["files"] and manifest["batch"] == args.batch
            and manifest["generation"] == args.from_generation, "unverified source")
    params, qc = read(prior/"parameters.json"), read(prior/"qc.json")
    require(qc["execution"] == "complete" and qc["days"] == args.days and params["source"] == str(args.source)
            and params["protocol"] == CFG, "counts-only recovery requires a matching scientific QC")
    update(item, f"已原位重核 {args.from_generation}，补交官方计数")
    # All reused files remain immutable. Replace only metadata and narrative in this new stage.
    skip = {"official.json", "report.md", "qc.json", "parameters.json", "recovery_history.json",
            "extraction.json", "execution.log"}
    for name in sorted(files):
        if name in skip or name.startswith("official-group/"):
            continue
        path = safe(stage, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(safe(prior, name), path)
    history = read(prior/"recovery_history.json")
    history.append(dict(generation=args.from_generation, qc=read(prior/"qc.json"), official=read(prior/"official.json"),
                        manifest=accepted["manifest"], receipt=describe(receipt)))
    for run in history:
        generation = dr.result_component(run["generation"])
        archive = safe(dest.parent, generation)
        old_receipt = safe(marker.parent.parent, generation+"/verified.json")
        require(read(old_receipt)["manifest"] == run["manifest"] == describe(archive/"manifest.json"),
                f"prior receipt mismatch: {generation}")
        run["receipt"] = describe(old_receipt)
        lineage = safe(stage, "history/"+generation)
        lineage.mkdir(parents=True, exist_ok=True)
        for name in ("execution.log", "parameters.json", "official.json", "qc.json"):
            shutil.copyfile(safe(archive, name), lineage/name)
        for suffix in ("status.json", "exit", "launch.log"):
            path = safe(work, generation+"."+suffix)
            if path.exists():
                shutil.copyfile(path, lineage/path.name)
    record(stage/"recovery_history.json", history)
    api = read(prior/"official.json")
    api.setdefault("previous_errors", []).extend(api.pop("errors", []))
    api["errors"] = []
    folder = safe(work, "official-group")
    require(not folder.exists() or (folder/"exit").is_file(), "group query still pending")
    if (folder/"exit").is_file():
        target = stage/"official-group"
        target.mkdir()
        for name in ("before.json","after.json","counts.json","result.log","error.log","start","finish","exit","pid"):
            if safe(folder, name).is_file():
                shutil.copyfile(folder/name, target/name)
        if (target/"exit").read_text().strip() == "0":
            result = (target/"result.log").read_text().split()
            require(result[:2] == ["200", api["query"]] and int(result[2]) == (target/"counts.json").stat().st_size,
                    "unexpected count response")
            for name in ("before.json", "after.json"):
                meta = read(target/name)
                require(meta["id"] == CFG["dataset"] and meta["rowsUpdatedAt"] == CFG["rowsUpdatedAt"],
                        "wrong count snapshot")
            rows = read(target/"counts.json")
            counts = {norm(str(r["day_id"])).zfill(2): int(r["n"]) for r in rows}
            require(len(rows) == len(args.days) and set(counts) == set(args.days)
                    and all(counts[k] == v for k,v in api["counts"].items()), "inconsistent USDOT counts")
            api.update(counts=counts, grouped=True)
    # A missing entry in both the official catalog and API warrants a final focused retry.
    missing = set(args.days)-api["counts"].keys()-api.get("catalog", {}).keys()
    if missing:
        catalog = f'https://data.transportation.gov/api/views/{CFG["dataset"]}'
        for d in sorted(missing):
            try:
                before = fetch(catalog, json.load)
                require(before["rowsUpdatedAt"] == CFG["rowsUpdatedAt"], "changed snapshot")
                query = urlencode({"$select": "count(*) as n", "$where": "day_id="+norm(d)})
                url = f'https://data.transportation.gov/resource/{CFG["dataset"]}.json?{query}'
                log("late count", d, url)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    query_job = pool.submit(fetch, url, json.load, attempts=1, timeout=420)
                    while not wait([query_job], timeout=20).done:
                        record(work/f"{args.generation}.status.json",
                               dict(time=timestamp(), pid=os.getpid(), stage="late count", day=d))
                        log("heartbeat", "late count", d)
                    rows = query_job.result()
                after = fetch(catalog, json.load)
                require(after["rowsUpdatedAt"] == before["rowsUpdatedAt"] and len(rows) == 1, "snapshot drift")
                api["counts"][d] = int(rows[0]["n"])
                api.setdefault("per_day_queries", {})[d] = url
                record(stage/f"count_{d}.json", dict(rows=rows, version=after["rowsUpdatedAt"], url=url))
            except Exception as exc:
                api["errors"].append(f"{d}: {exc}")
    extraction = read(prior/"extraction.json")
    for day, info in extraction["days"].items():
        info["row_comparisons"]["official"] = api["counts"].get(day)
        info["action"] = "reused"
        require(all(v is None or v == info["records"] for v in info["row_comparisons"].values()),
                f"count discrepancy {day}")
    record(stage/"extraction.json", extraction)
    record(stage/"official.json", api)
    combined = read(stage/"combined.json")
    summary = ({d: read(stage/d/"audit.json") for d in args.days}, read(stage/"pairs.json"),
               read(stage/"groups.json"), combined["union"], combined["intersection"])
    qc.update(scan_actions=dict.fromkeys(args.days, "reused"), extraction=dict.fromkeys(args.days, "reused"),
              official_counts=len(api["counts"]), supplied_by=args.from_generation,
              science_code=manifest["code"], supplement_finished=timestamp())
    catalog_only = set(api.get("catalog", {}))-api["counts"].keys()
    qc["science"] += (f'，官方聚合计数 {len(api["counts"])}/{len(args.days)}，'
                      f'另有 {len(catalog_only)} 个场景仅核到同版目录计数')
    params.update(code=idx.head(), generation=args.generation, stage="counts", entry=sys.argv,
                  science_code=manifest["code"], supplement_pid=os.getpid())
    record(stage/"parameters.json", params)
    return publish(args, work, stage, dest, marker, item, report_name, params, qc, extraction["days"],
                   read(stage/"ams_tables.json"), api, summary, manifest["external"])


def run(args, work, dest, marker, item, report_name):
    code = idx.head()
    src = args.source
    status = work / f"{args.generation}.status.json"
    if dest.exists():
        require(args.resume, "existing generation requires --resume")
        return seal(dest, marker, item, report_name)
    work_dir = work / "staging" / args.generation
    if (work_dir / "manifest.json").is_file() and args.resume:
        dest.parent.mkdir(parents=True, exist_ok=True)
        work_dir.rename(dest)
        return seal(dest, marker, item, report_name)
    require(args.stage != "deliver", "no sealed generation for delivery")
    if work_dir.exists():
        require(args.resume, "incomplete generation requires --resume")
        work_dir.rename(work_dir.with_name(f"{work_dir.name}.interrupted-{time.time_ns()}"))
    work_dir.mkdir(parents=True)
    if args.stage == "counts":
        return supplement(args, work, work_dir, dest, marker, item, report_name)
    os.environ["MPLCONFIGDIR"] = str(work / "mpl")
    os.environ["TMPDIR"] = str(work / "tmp")
    Path(os.environ["TMPDIR"]).mkdir(exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"]
    start = timestamp()
    listings = inventory(src, args.days)
    record(work_dir / "inventory.json", listings)
    history = []
    for previous in sorted(dest.parent.glob("*/qc.json")):
        folder = previous.parent
        history.append(dict(generation=folder.name, qc=read(previous), official=read(folder/"official.json"),
                            manifest=describe(folder/"manifest.json")))
    record(work_dir / "recovery_history.json", history)
    limit = capacity(src, work, listings, args.workers)
    cache_key = {k: sha(MODULE/k) for k in ("protocol.json", "common.py", "scan.py", "states.py", "extract.py")}
    params = dict(batch=args.batch, generation=args.generation, days=args.days, host=socket.gethostname(),
                  source=str(src), code=code, branch=idx.ref(), start=start, entry=sys.argv,
                  python=sys.executable, version=sys.version, numpy=np.__version__, workers=limit,
                  root=str(dr.code_root()), output=str(dr.output_root()), scratch=str(work), pid=os.getpid(),
                  scan_key=cache_key, protocol=CFG, stage=args.stage, training="not_applicable")
    record(work_dir / "parameters.json", params)
    update(item, f"输入已清点，CPU 并发 {limit}，解压与逐场景核验中")
    time.sleep(2)
    failures, accepted, extracts, rebuilt, external = {}, {}, {}, {}, []
    network = None
    evidence = {}
    with ProcessPoolExecutor(max_workers=limit, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {pool.submit(one_day, src, d, listings[d], work, code, cache_key, args.stage == "network"): d
                   for d in args.days}
        try:
            with ar.locked(safe(src, "network/ams.lock")):
                evidence = obtain(src, args.network, code)
                record(work_dir / "ams_source.json", evidence)
                network = derive(src, code)
                record(work_dir / "ams_tables.json", network)
                external.append(describe(src / "network/source.json"))
                external.append(read(src / "network/manifest.json")["static"])
                external += [m["file"] for m in evidence["members"]]
                external += [dict(path=str(Path(network["root"])/name), **v) for name, v in network["files"].items()]
            log("AMS verified", network["checks"])
        except Exception:
            failures["network"] = traceback.format_exc()
            log("network unavailable", failures["network"])
        with ThreadPoolExecutor(max_workers=1) as checks:
            query = checks.submit(verify_counts, args.days, history)
            while not wait([query], timeout=20).done:
                record(status, dict(time=timestamp(), pid=os.getpid(), stage="USDOT counts",
                                    individual_done=sorted(day for f, day in pending.items() if f.done())))
                log("heartbeat", "USDOT counts", "individual jobs exited", sum(f.done() for f in pending))
            api = query.result()
            record(work_dir / "official.json", api)
        while pending:
            done, _ = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda f: pending[f]):
                day = pending.pop(future)
                try:
                    info, details, rebuilt[day], failure = future.result()
                    if info:
                        extracts[day] = info
                        external.extend(info[k] for k in ("gzip", "csv", "receipt"))
                        comparisons = dict(log=listings[day]["download_rows"], historical=listings[day]["historical_rows"],
                                           catalog=api.get("catalog", {}).get(day), official=api["counts"].get(day))
                        info["row_comparisons"] = comparisons
                        if info["action"] == "review" or any(
                                n != info["records"] for n in comparisons.values() if n is not None):
                            failures["review_"+day] = "source or count discrepancy"
                    if failure:
                        failures[day] = failure
                        log("failed", day, failure)
                    else:
                        link_files(work / day / details["folder"], work_dir / day, details["files"])
                        accepted[day] = details["code"]
                        log("accepted", day, info["records"], rebuilt[day])
                except Exception:
                    failures[day] = traceback.format_exc()
                    log(day, failures[day])
            record(status, dict(time=timestamp(), pid=os.getpid(), pending=sorted(pending.values()),
                                accepted=accepted, failures=failures, stage="individual"))
            if done:
                update(item, f"解压验收 {len(extracts)}，逐场景 {len(accepted)}/{len(args.days)}，异常 {len(failures)}")
            else:
                log("heartbeat", sorted(pending.values()), "accepted", sorted(accepted))
    extracted = safe(src, "extracted/manifest.json")
    with ar.locked(extracted.with_suffix(".lock")):
        previous = read(extracted) if extracted.exists() else {"schema": "shrp2_csv_v1", "days": {}}
        require(previous.get("schema") == "shrp2_csv_v1", "foreign extraction manifest")
        previous["days"].update({k: read(Path(v["receipt"]["path"])) for k, v in extracts.items()
                                 if v["action"] != "review"})
        if not extracted.exists() or read(extracted) != previous:
            record(extracted, previous)
        record(work_dir / "extraction.json", dict(manifest=describe(extracted), days=extracts))
        record(work_dir / "extraction_manifest.json", previous)
    record(work_dir / "failures.json", failures)
    days = sorted(accepted)
    require(days, "no complete scene, inspect failures.json")
    update(item, f"已验收 {len(days)} 个场景，正在核对路网与全部无序对")
    summary = summarize(work_dir, days, network)
    stats, pairs, groups, overall, intersection = summary
    require(len(pairs) == len(days)*(len(days)-1)//2 and
            sum(bool(p["hypothesis"]) for p in pairs) ==
            sum(set(v) <= set(days) for v in CFG["hypotheses"].values()), "comparison coverage")
    qc = dict(planned=args.days, days=days, versions=accepted, scan_actions=rebuilt, failures=failures,
              extraction={d: v["action"] for d, v in extracts.items()}, pair_count=len(pairs),
              reference="AMS" if network else "未完成，观测子图", execution="partial" if failures else "complete",
              science=f'有效记录 {groups["all"]["valid"]}/{groups["all"]["raw"]}，异常车 {groups["all"]["abnormal"]}，四态代数检查通过',
              training="not_applicable", finished=timestamp())
    return publish(args, work, work_dir, dest, marker, item, report_name, params, qc, extracts, network,
                   api, summary, external)


def publish(args, work, work_dir, dest, marker, item, report_name, params, qc, extracts, network, api,
            summary, external):
    code, start = params["code"], params["start"]
    record(work_dir / "qc.json", qc)
    require(idx.head() == code and idx.ref() == params["branch"], "checkout changed during run")
    report = render(params, qc, extracts, network, api, summary, dest, marker, work_dir)
    ar.atomic(work_dir / "report.md", report.encode("utf-8"))
    update(item, f'科学核对结束，{qc["execution"]}，CPU2 原位核验中')
    log("sealing", qc)
    shutil.copyfile(work / (args.generation+".log"), work_dir / "execution.log")
    payload = dict(batch=args.batch, generation=args.generation, code=code, start=start,
                   files=snapshot(work_dir), external=sorted(external, key=lambda v: v["path"]),
                   path=str(dest.relative_to(dr.output_root())))
    record(work_dir / "manifest.json", payload)
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(not dest.exists() and dest.parent.stat().st_dev == work.stat().st_dev, dest)
    work_dir.rename(dest)
    return seal(dest, marker, item, report_name)


def main():
    args = parse()
    dr.assert_code_and_data_separated()
    root = ar.cpu_root()
    require(socket.gethostname().split(".")[0].lower() == "cpu2" and root == dr.output_root(), "requires CPU2")
    work = safe(dr.tmp_root(), "trafficflow/tasks/shrp2-"+args.batch)
    for path in (args.source, root, work):
        dr.assert_not_code_root_output(path)
    require(root.stat().st_dev == dr.tmp_root().stat().st_dev == args.source.stat().st_dev, "verify CPU2 disk")
    require(dr.code_root() == Path.cwd() and not idx.git("status", "--porcelain", "--", "dataset/SHRP2",
                                                        "data_root.py", "experiment_archive.py", "experiment_index.py"),
            "use committed checkout")
    work.mkdir(parents=True, exist_ok=True)
    base = safe(root, f"shrp2/audits/trajectory_network/{args.batch}")
    dest = base / "products/report/all" / args.generation
    marker = base / "receipts" / args.generation / "verified.json"
    report_name = f"analysis/shrp2/{args.batch}/report.md"
    with (work / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(source=str(args.source), days=args.days, output=str(base),
                        branch=idx.ref(), checkout=str(dr.code_root()))
        pin = work / "identity.json"
        if pin.exists():
            require(args.resume and read(pin) == identity, "batch exists or identity changed")
        else:
            record(pin, identity)
        logfile = work / (args.generation+".log")
        status = work / f"{args.generation}.status.json"
        with logfile.open("a", encoding="utf-8") as handle:
            os.dup2(handle.fileno(), 1)
            os.dup2(handle.fileno(), 2)
        log("start", idx.head(), identity, sys.argv)
        item = idx.event("audit", ["shrp2/trajectory_network", args.batch], args.batch)
        item.update(identity="SHRP2 Chicago / trajectory_network / "+args.generation, code=idx.head(),
                    runs="训练不适用", conditions="USDOT 5js8-2ffg · AMS Chicago · 场景 "+",".join(args.days),
                    generation=args.generation, commit="manual")
        item.pop("archive", None)
        rc = 1
        try:
            rc = run(args, work, dest, marker, item, report_name)
        except Exception:
            log(traceback.format_exc())
            update(item, "中断，保留现场", f"见批次控制记录 {args.generation}.log")
        finally:
            record(status, dict(time=timestamp(), pid=os.getpid(), exit=rc, stage="exited",
                                receipt=str(marker) if marker.exists() else None))
            log("exit", rc)
        return rc


if __name__ == "__main__":
    sys.exit(main())
