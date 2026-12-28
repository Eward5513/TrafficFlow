"""Shared file and numeric conventions for the standalone Chicago audit."""
import csv
import os
from pathlib import Path
import ssl
import time
import urllib.request
from decimal import Decimal, InvalidOperation

import numpy as np

from experiment_archive import atomic, read, record, require, safe, sha, snapshot
from experiment_index import timestamp

CFG = read(Path(__file__).with_name("protocol.json"))
FIELDS = "vehid upnode downnode link_id start_time end_time link_tt day_id vis snow prec".split()
STATES = "inflow outflow accumulation_start accumulation_end".split()
CORE = CFG["core_end_min"] // 5
TOL = CFG["minute_tolerance"]
BLOCK = 4 << 20


def log(*args):
    print(timestamp(), os.getpid(), *args, flush=True)


def progress(folder, stage, **details):
    record(folder / "progress.json", dict(pid=os.getpid(), time=timestamp(), stage=stage, **details))
    log(folder.name, stage, details)


def describe(path):
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), f"changing file: {path}")
    return dict(path=str(path), bytes=after.st_size, sha256=digest)


def check_external(entries):
    for entry in entries:
        path = Path(entry["path"])
        require(path.resolve() == path and describe(path) == entry, f"external file changed: {path}")


def csvout(path, names, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(rows)


def csvin(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def norm(raw):
    """Integer *text* for comparisons only. Never applied to a vehicle ID."""
    try:
        v = Decimal(raw)
        if v.is_finite() and v == v.to_integral_value() and v.adjusted() < 64:
            return format(v, ".0f") if v else "0"
    except InvalidOperation:
        pass
    return ""


def num(raw):
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def distribution(x):
    x = np.asarray(x)
    if x.dtype.kind == "f":
        x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    out = dict(zip(("min", "p01", "p25", "p50", "p75", "p95", "p99", "max"),
                   np.percentile(x, [0, 1, 25, 50, 75, 95, 99, 100]).tolist()))
    return dict(n=len(x), mean=float(np.mean(x)), **out)


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(a)*5, int(b)*5] for a, b in edges.reshape(-1, 2)]


def coverage(mask):
    runs = segments(mask)
    return dict(bins=int(sum(mask)), minutes=int(sum(mask))*5, runs=runs,
                longest_min=max((b-a for a, b in runs), default=0),
                windows=sum(max(0, (b-a)//5-11) for a, b in runs))


def fetch(url, consume, headers=None, attempts=3, timeout=40):
    """Only use verified HTTPS, including the machine's system trust store."""
    ctx = ssl.create_default_context()
    ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if ca.is_file():
        ctx.load_verify_locations(cafile=str(ca))
    for k in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"Accept-Encoding": "identity", **(headers or {})})
            with urllib.request.urlopen(request, timeout=timeout, context=ctx) as result:
                require(result.url.startswith("https://"), "insecure redirect")
                return consume(result)
        except (OSError, EOFError) as exc:
            log("HTTPS", url.split("?")[0], k+1, exc)
            if k + 1 == attempts:
                raise
            time.sleep(2**k)
