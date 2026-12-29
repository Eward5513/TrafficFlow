"""Immutable CPU2 batches for static Dongguan source preparation."""
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from data_root import assert_not_code_root_output, data_root, runtime_roots

REV = "cef5cd428eaf097e52bb488d0d1b27c4392e171a"
PINS = {
    "UrbanLPR-Dataset.zip": (1233167790, "423da4819229a3dc98ce93333ba4ce469e756118e8c17d83178b31dbb13133de"),
    "README.md": (3359, "64f88a9a2dbd40b97dac200263741aef6f834476b4184edc8f04936b7d8a453b"),
}
BATCH = os.environ["TRAFFICFLOW_BATCH_ID"]
if not re.fullmatch("[a-zA-Z0-9_-]+", BATCH):
    raise ValueError("Invalid batch")
ROOTS = runtime_roots()
RAW = data_root().parent / "Dongguan"
PROJECT = data_root() / "dongguan"
AUDIT = PROJECT / "audits" / "source_preparation" / BATCH
PREP = PROJECT / "prepared" / f"{REV[:12]}_{BATCH}"
LPR = PREP / "UrbanLPR-Dataset"
CHINA = RAW / "sources" / "geofabrik" / "230101" / "china-230101.osm.pbf"
CITY = PREP / "dongguan_buffer.osm.pbf"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def safe(p):
    check(p.resolve() == p and not p.is_symlink(), f"Noncanonical path {p}")
    return p


def digest(p):
    h = hashlib.sha256()
    with safe(p).open("rb") as f:
        while block := f.read(2**20):
            h.update(block)
        return {"bytes": f.tell(), "sha256": h.hexdigest()}


def publish(part, dest):
    """Atomic no-clobber publication on the same disk, including after restart."""
    with safe(part).open("rb") as f:
        os.fsync(f.fileno())
    if safe(dest).exists():
        check(digest(dest) == digest(part), f"Preserved differing {dest} and {part}")
    else:
        os.link(part, dest)
    part.unlink()
    fd = os.open(dest.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def temporary(dest):
    safe(dest).parent.mkdir(parents=True, exist_ok=True)
    return dest.with_name(f".{uuid.uuid4().hex}.{dest.name}")


def save(p, data):
    part = temporary(p)
    with part.open("xb") as f:
        f.write(data)
    publish(part, p)
    check(p.read_bytes() == data, f"Readback failed {p}")


def write(p, obj):
    save(p, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def read(p):
    return json.loads(safe(p).read_bytes())


def table(p, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    save(p, buf.getvalue().encode())


def event(stage, **info):
    line = json.dumps(dict(utc=now(), **info), ensure_ascii=False)
    print(line, flush=True)
    with safe(AUDIT / (stage + ".jsonl")).open("a", encoding="utf-8") as f:
        print(line, file=f, flush=True)
        os.fsync(f.fileno())


def context():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    return dict(host=socket.gethostname(), roots=ROOTS, batch=BATCH, pid=os.getpid(),
                start_ticks=Path("/proc/self/stat").read_text().split()[21],
                branch=git("branch", "--show-current"), code=git("rev-parse", "HEAD"),
                python=sys.executable, version=sys.version, argv=sys.argv)


@contextmanager
def stage(name):
    ctx = context()
    check(ctx["host"] == "cpu2" and ctx["branch"] == "exp/mstt-observation-model"
          and ROOTS["data_root"] == ROOTS["output_root"] and RAW.is_dir()
          and PROJECT.is_dir() and RAW.stat().st_dev == PROJECT.stat().st_dev
          and RAW.stat().st_dev != Path("/").stat().st_dev, "Check CPU2 mount, branch and roots")
    for path in (RAW, PREP, AUDIT, CHINA):
        assert_not_code_root_output(safe(path))
    locks = safe(PROJECT / ".locks")
    locks.mkdir(exist_ok=True)
    with safe(locks / "source_preparation").open("a") as batch_lock, \
            safe(locks / name).open("a") as task_lock:
        mode = fcntl.LOCK_EX if name == "seal" else fcntl.LOCK_SH
        fcntl.flock(batch_lock, mode | fcntl.LOCK_NB)
        fcntl.flock(task_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not (AUDIT / "manifest.json").exists() or name == "seal", "Batch frozen")
        AUDIT.mkdir(parents=True, exist_ok=True)
        PREP.mkdir(parents=True, exist_ok=True)
        if name != "seal":
            event(name, action="start", **ctx)
        try:
            yield ctx
        except BaseException as e:
            if name != "seal":
                event(name, action="failed", error=type(e).__name__, message=str(e)[:300], exit=1)
            raise
        if name != "seal":
            event(name, action="done", code=ctx["code"], exit=0)
