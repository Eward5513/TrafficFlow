"""Verify the pinned ZIP, unpack without replacement and count original detections."""
import csv
import hashlib
import math
import stat
import sys
import zipfile
from collections import Counter
from contextlib import nullcontext
from pathlib import PurePosixPath, PureWindowsPath

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image

from .common import (AUDIT, LPR, PINS, PREP, PROJECT, RAW, REV, check, digest,
                     event, publish, read, safe, save, stage, table, temporary, write)

DATES = [f"2023-03-{i:02d}" for i in range(1, 21)]
ARCHIVE = RAW / "UrbanLPR-Dataset.zip"
MAP = LPR / "intersection_map.png"
COLUMNS = ["vehicle_id", "timestamp", "intersection_id", "vehicle_type"]


def inventory():
    old = read(PROJECT / "source.json")
    check(old["revision"] == REV, "Different author revision")
    files = {row["name"]: row for row in old["files"]}
    for name, (size, sha) in PINS.items():
        row = files[name]
        check(row["path"] == str(RAW / name) and row["bytes"] == size and row["sha256"] == sha
              and digest(RAW / name) == {"bytes": size, "sha256": sha}, f"Check {name} version")
    return old


def central(z):
    paths, files = set(), set()
    for item in z.infolist():
        name = item.filename
        p = PurePosixPath(name)
        mode = stat.S_IFMT(item.external_attr >> 16)
        check(item.orig_filename == name and "\\" not in name and not p.is_absolute()
              and p.parts and ".." not in p.parts and not PureWindowsPath(name).drive
              and p not in paths and str(p) + ("/" if item.is_dir() else "") == name
              and mode in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG)
              and not item.flag_bits & 1, f"Unsafe, encrypted or duplicate member {name}")
        paths.add(p)
        if not item.is_dir():
            files.add(p)
    check(not any(set(p.parents) & files for p in paths), "ZIP file shadows directory")
    return files


def unpack():
    inventory()
    save(AUDIT / "previous_source.json", (PROJECT / "source.json").read_bytes())
    members = []
    with zipfile.ZipFile(ARCHIVE) as z:
        files = central(z)
        for item in z.infolist():
            dest = safe(PREP / item.filename)
            if item.is_dir():
                dest.mkdir(exist_ok=True, parents=True)
            part = None if dest.exists() else temporary(dest)
            h, size = hashlib.sha256(), 0
            # ZipExtFile checks the full CRC at EOF. Compare existing files to this
            # member's bytes, independently of any previous extraction receipt.
            with z.open(item) as src, (part.open("xb") if part else nullcontext()) as out:
                while block := src.read(2**20):
                    h.update(block)
                    size += len(block)
                    if out:
                        out.write(block)
            check(size == item.file_size, item.filename)
            if part:
                publish(part, dest)
            row = dict(path=item.filename, crc32=f"{item.CRC:08x}", bytes=size,
                       compressed_bytes=item.compress_size, sha256=h.hexdigest(), kind="directory")
            if not item.is_dir():
                check(digest(dest) == dict(bytes=size, sha256=h.hexdigest()), item.filename)
                if dest.suffix == ".parquet":
                    pq.ParquetFile(dest).schema_arrow
                    row["kind"] = "Parquet"
                elif dest == MAP:
                    with Image.open(dest) as img:
                        row.update(kind=img.format, size_px=img.size, metadata_keys=sorted(img.info))
                        img.verify()
                elif dest.suffix == ".csv":
                    with dest.open(encoding="gb18030") as src:
                        row.update(kind="CSV", fields=next(csv.reader(src)))
                else:
                    raise ValueError(f"Unclassified member preserved at {dest}")
                event("unpack", member=item.filename, reused=not part, bytes=size)
            members.append(row)
    check(len(files) == 23 and sorted(p.stem for p in files if p.suffix == ".parquet") == DATES,
          "Unexpected author package")
    write(AUDIT / "members.json", dict(regular=len(files), entries=members, crc="passed",
          duplicates=0, unsafe=0, symlinks=0, nested_archives=0, xml_or_vector_layers=0))


def counts(array):
    return {str(r["values"]): r["counts"] for r in pc.value_counts(array).to_pylist()
            if r["values"] is not None}


def day(date):
    path = LPR / (date + ".parquet")
    source = pq.ParquetFile(path)
    schema = source.schema_arrow
    check(set(schema.names) == set(COLUMNS) and len(schema) == 4, "Inspect changed schema")
    time_type = schema.field("timestamp").type
    check(pa.types.is_timestamp(time_type), "Inspect timestamp representation")
    vehicles, nulls, types, locations, pairs = set(), Counter(), Counter(), Counter(), Counter()
    times, rows, outside = [], 0, 0
    for batch in source.iter_batches(batch_size=131072, use_threads=False):
        rows += batch.num_rows
        for name in schema.names:
            nulls[name] += batch.column(name).null_count
        vehicles.update(pc.unique(pc.cast(batch.column("vehicle_id"), pa.string())).to_pylist())
        types.update(counts(pc.cast(batch.column("vehicle_type"), pa.string())))
        ids = pc.cast(batch.column("intersection_id"), pa.string())
        locations.update(counts(ids))
        ts = batch.column("timestamp")
        if len(ts) > ts.null_count:
            times.extend(pc.min_max(ts).as_py().values())
        ok = pc.equal(pc.strftime(ts, format="%Y-%m-%d"), date)
        outside += pc.sum(pc.invert(ok)).as_py() or 0
        valid = pc.and_(ok, pc.is_valid(ids))
        hours = pc.hour(pc.filter(ts, valid))
        groups = pa.table({"id": pc.filter(ids, valid), "h": hours}).group_by(
            ["id", "h"], use_threads=False).aggregate([("id", "count")])
        for r in groups.to_pylist():
            pairs[(r["id"], r["h"])] += r["id_count"]
    vehicles.discard(None)
    check(rows == source.metadata.num_rows, "Parquet row count")
    summary = dict(date=date, rows=rows, first=min(times).isoformat(), last=max(times).isoformat(),
                   vehicles=len(vehicles), intersections=len(locations), outside_date=outside,
                   **{f"null_{name}": nulls[name] for name in COLUMNS},
                   unassigned_hour=rows-sum(pairs.values()))
    return dict(summary=summary, types=dict(sorted(types.items())), sites=dict(sorted(locations.items())),
                hours={key: [pairs[key, hour] for hour in range(24)] for key in sorted(locations)},
                schema={col.name: str(col.type) for col in schema}, time_unit=time_type.unit,
                timezone=time_type.tz, parquet=str(source.schema).splitlines()[1:],
                row_groups=source.num_row_groups, input=digest(path), pyarrow=pa.__version__)


def auxiliary(ids, types):
    with (LPR / "distance.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = "distance/m"
    d = {(r["intersection_id"], r["intersection_id_y"]): float(r[key]) for r in rows}
    check(len(d) == len(rows) and all(math.isfinite(v) for v in d.values()), "Distance keys/values")
    reverse = [(a, b) for a, b in d if a < b and (b, a) in d]
    distance = dict(unit="m", fields=list(rows[0]), entries=len(d), duplicates=len(rows)-len(d),
                    rows=sorted({a for a, b in d}), columns=sorted({b for a, b in d}),
                    missing=sorted({(a, b) for a in ids for b in ids} - d.keys()),
                    negative=sum(v < 0 for v in d.values()), diagonal=sum(a == b for a, b in d),
                    nonzero_diagonal=sum(d[a, b] != 0 for a, b in d if a == b),
                    off_diagonal_zero=sum(d[a, b] == 0 for a, b in d if a != b),
                    min_off_diagonal=min(v for (a, b), v in d.items() if a != b), max_m=max(d.values()),
                    paired=len(reverse), unequal=sum(d[a, b] != d[b, a] for a, b in reverse),
                    max_delta_m=max(abs(d[a, b]-d[b, a]) for a, b in reverse))
    with (LPR / "vehicle_type_mapping.csv").open(encoding="gb18030", newline="") as f:
        mapping = list(csv.DictReader(f))
    mapped = {r["vehicle_type"] for r in mapping}
    check(len(mapped) == len(mapping), "Repeated mapping ID")
    table(PREP / "vehicle_type_mapping_utf8.csv", mapping)
    write(AUDIT / "auxiliary.json", dict(distance=distance, vehicle_types=dict(
        source_decoder="gb18030", rows=len(mapping), records=dict(sorted(types.items())),
        unmapped=sorted(types.keys()-mapped), unused=sorted(mapped-types.keys()))))


def summarize():
    days, types = [], Counter()
    for date in DATES:
        checkpoint = AUDIT / "days" / (date + ".json")
        reuse = checkpoint.exists()
        if not reuse:
            write(checkpoint, day(date))
        item = read(checkpoint)
        check(item["input"] == digest(LPR / (date + ".parquet")), "Changed daily input")
        days.append(item)
        types.update(item["types"])
        event("summarize", reused=reuse, **item["summary"])
    ids = sorted({i for item in days for i in item["sites"]})
    coverage, hourly, sites = [], [], []
    for i in ids:
        sites.append(dict(intersection_id=i, days_present=sum(i in d["sites"] for d in days),
                          rows=sum(d["sites"].get(i, 0) for d in days)))
    for item in days:
        for i in ids:
            count = item["sites"].get(i, 0)
            base = dict(date=item["summary"]["date"], intersection_id=i, file_present=True)
            values = item["hours"].get(i, [0]*24)
            coverage.append(dict(**base, rows=count, zero_hours=values.count(0)))
            for hour, n in enumerate(values):
                hourly.append(dict(**base, hour=f"{hour:02}", rows=n))
    daily = [d["summary"] for d in days]
    table(AUDIT / "daily.csv", daily)
    table(AUDIT / "daily_coverage.csv", coverage)
    table(AUDIT / "hourly.csv", hourly)
    table(PREP / "intersections.csv", sites)
    auxiliary(ids, types)
    totals = dict(dates=len(days), rows=sum(d["rows"] for d in daily),
                  vehicle_days=sum(d["vehicles"] for d in daily), ids=ids,
                  all_days_same_sites=all(sorted(d["sites"]) == ids for d in days),
                  unassigned=sum(d["unassigned_hour"] for d in daily),
                  zero_hours=sum(h["rows"] == 0 for h in hourly))
    write(AUDIT / "totals.json", totals)
    check((totals["dates"], len(ids), totals["rows"], totals["vehicle_days"]) ==
          (20, 34, 40616159, 2614334) and totals["all_days_same_sites"], "Investigate historical delta")


if __name__ == "__main__":
    operation = {"unpack": unpack, "summarize": summarize}[sys.argv[1]]
    with stage(operation.__name__):
        operation()
