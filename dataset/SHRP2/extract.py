"""Lossless extraction. Build a reusable dictionary encoding while counting CSV records."""
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from urllib.parse import urlencode

import numpy as np

from .common import (BLOCK, CFG, FIELDS, describe, fetch, log, norm, progress, read, record,
                     require, safe, sha, snapshot, timestamp)


def official(days):
    url = "https://data.transportation.gov"
    table = CFG["dataset"]
    result = dict(table=table, snapshot=CFG["rowsUpdatedAt"], counts={}, errors=[])
    try:
        meta = fetch(f"{url}/api/views/{table}", json.load, attempts=2, timeout=25)
        require(meta["id"] == table and [c["fieldName"] for c in meta["columns"]] == FIELDS,
                "catalog schema changed")
        result["rowsUpdatedAt"] = meta["rowsUpdatedAt"]
        require(meta["rowsUpdatedAt"] == CFG["rowsUpdatedAt"], "catalog version changed")
        top = meta["columns"][7]["cachedContents"]["top"]
        counts = {norm(str(item["item"])).zfill(2): int(item["count"]) for item in top}
        result["catalog"] = {d: counts[d] for d in days if d in counts}
        query = urlencode({"$select": "day_id,count(*) as n", "$group": "day_id",
                           "$where": "day_id in (" + ",".join(norm(d) for d in days) + ")"})
        result["query"] = f"{url}/resource/{table}.json?{query}"
        rows = fetch(result["query"], json.load, attempts=2, timeout=75)
        after = fetch(f"{url}/api/views/{table}", json.load, attempts=2, timeout=25)
        require(after["rowsUpdatedAt"] == meta["rowsUpdatedAt"], "table changed during request")
        result["counts"] = {norm(str(r["day_id"])).zfill(2): int(r["n"]) for r in rows}
    except Exception as exc:
        result["errors"].append(str(exc))
    log("USDOT", result)
    return result


def inventory(src, days):
    result = {}
    logfile = src / "download.log"
    text = logfile.read_text(encoding="utf-8", errors="replace") if logfile.is_file() else ""
    for day in days:
        path = safe(src, f"shrp2_day{day}.csv.gz")
        rows = re.findall(rf"^Day {day}: ([0-9,]+) records\s*$", text, re.M)
        result[day] = dict(path=str(path), download_rows=int(rows[-1].replace(",", "")) if rows else None,
                           historical_rows=CFG["reference_rows"].get(day))
        if path.is_file():
            st = path.stat()
            result[day].update(bytes=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino)
    return result


def encode(path, work, day):
    # The code is the position of a raw string in the corresponding dictionary.
    # Row position + 1 is the logical CSV record number, including malformed rows.
    dictionaries = [dict.fromkeys([""], 0) for _ in FIELDS]
    chunk = np.empty((250000, len(FIELDS)), dtype="<u4")
    n = 0
    faults = {}
    with path.open(encoding="utf-8-sig", newline="") as src, (work / "codes.bin").open("xb") as codes:
        reader = csv.reader(src, strict=True)
        header = next(reader)
        missing = [k for k in FIELDS if k not in header]
        extra = [k for k in header if k not in FIELDS]
        reindex = [header.index(k) if header.count(k) == 1 else None for k in FIELDS]
        standard = header == FIELDS
        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as exc:
                faults[str(n+1)] = [reader.line_num, str(exc)]
                row = []
            if len(row) != len(header):
                faults.setdefault(str(n+1), [reader.line_num, f"{len(row)} fields"])
            if not standard or len(row) != len(header):
                row = [row[i] if i is not None and i < len(row) else "" for i in reindex]
            chunk[n % len(chunk)] = [m.setdefault(v, len(m)) for m, v in zip(dictionaries, row)]
            n += 1
            if n % len(chunk) == 0:
                chunk.tofile(codes)
            if n % 2000000 == 0:
                progress(work, "csv", day=day, rows=n)
        chunk[:n % len(chunk)].tofile(codes)
    require(n and (work / "codes.bin").stat().st_size == n*len(FIELDS)*4, "invalid CSV count")
    for field, mapping in zip(FIELDS, dictionaries):
        record(work / f"{field}.json", list(mapping))
    schema = dict(header=header, missing=missing, extra=extra, order_changed=not standard,
                  duplicate_columns=len(header)-len(set(header)), bad_records=faults, records=n)
    record(work / "schema.json", schema)
    return schema


def inflate(path, folder, work, day):
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as src, tempfile.NamedTemporaryFile(
            dir=folder, prefix=f".day{day}-", suffix=".pending", delete=False) as out:
        while block := src.read(BLOCK):
            digest.update(block)
            out.write(block)
            if out.tell() % (256 << 20) == 0:
                progress(work, "inflate", day=day, bytes=out.tell())
                require(shutil.disk_usage(folder).free > 4 << 30, "low space")
        out.flush()
        os.fsync(out.fileno())
        return folder / out.name, digest.hexdigest()


def extract(src, day, listing, work, code):
    from pathlib import Path
    path = Path(listing["path"])
    folder = safe(src, f"extracted/day{day}")
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = safe(folder, f"shrp2_day{day}.csv")
    receipt = safe(folder, "verified.json")
    work.mkdir(parents=True, exist_ok=True)
    progress(work, "inspect", day=day)
    before = describe(path)
    st = path.stat()
    require((st.st_size, st.st_mtime_ns, st.st_ino) ==
            (listing["bytes"], listing["mtime_ns"], listing["inode"]), f"unstable source: {day}")
    prior = read(receipt) if receipt.is_file() else {}
    reused = (prior.get("status") == "verified" and prior["gzip"] == before and csv_path.is_file()
              and prior["csv"] == describe(csv_path) and prior["stream_sha256"] == prior["csv"]["sha256"])
    if reused:
        candidate, digest = csv_path, prior["stream_sha256"]
    else:
        candidate, digest = inflate(path, folder, work, day)
        require(sha(candidate) == digest, f"stream/disk mismatch: {day}")
    cache = work / "encoding"
    signature = dict(csv_sha256=digest, reader=sha(Path(__file__)))
    marker = work / "encoded.json"
    if marker.is_file() and read(marker)["signature"] == signature and cache.is_dir() and (
            read(marker)["files"] == snapshot(cache)):
        schema = read(cache / "schema.json")
    else:
        temp = Path(tempfile.mkdtemp(dir=work, prefix="encode-"))
        schema = encode(candidate, temp, day)
        progress(temp, "counted", day=day, records=schema["records"])
        if cache.exists():
            cache.rename(work / f"prior-{time.time_ns()}")
        temp.rename(cache)
        record(marker, dict(signature=signature, files=snapshot(cache), code=code))
    require(before == describe(path) and st.st_mtime_ns == path.stat().st_mtime_ns
            and st.st_ino == path.stat().st_ino, f"source changed: {day}")
    action = "reused" if reused else "new"
    if not reused:
        if csv_path.exists() and sha(csv_path) != digest:
            review = folder / "review" / digest
            review.mkdir(parents=True, exist_ok=True)
            csv_path = safe(review, csv_path.name)
            receipt = safe(review, "verified.json")
            action = "review"
        if not csv_path.exists():
            os.link(candidate, csv_path)
        else:
            require(sha(csv_path) == digest, f"collision: {csv_path}")
            if action != "review":
                action = "revalidated"
        candidate.unlink()  # only this worker's temporary hard link
    info = dict(day=day, gzip=before, csv=describe(csv_path), stream_sha256=digest,
                records=schema["records"], header=schema["header"], status="verified",
                crc_eof=True, code=code, time=timestamp(), action=action)
    require(info["csv"]["sha256"] == digest, "CSV changed")
    if reused:
        require(prior["records"] == info["records"] and prior["header"] == info["header"], "receipt drift")
    else:
        if receipt.exists() and read(receipt) != info:
            receipt = safe(receipt.parent, f"verified-{digest}.json")
        if not receipt.exists():
            record(receipt, info)
        require(read(receipt)["csv"] == info["csv"], "foreign receipt")
    info["receipt"] = describe(receipt)
    progress(work, "extracted", day=day, records=info["records"], bytes=info["csv"]["bytes"], action=action)
    return info
