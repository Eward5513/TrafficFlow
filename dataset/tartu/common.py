"""CPU2 storage and verification for the standalone Tartu audit."""
import fcntl
import hashlib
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


def now():
    return datetime.now(timezone.utc).isoformat()


def version():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def layout():
    roots = runtime_roots()
    base = data_root()
    raw, project = base.parent / "Tartu", base / "tartu"
    batch = os.environ["TRAFFICFLOW_BATCH_ID"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", batch):
        raise ValueError("Invalid batch")
    audit = project / "audits" / "network_match" / batch
    for path in (raw, audit):
        assert_not_code_root_output(path)
        if path.resolve() != path or roots["output_root"] != str(base):
            raise ValueError("Check CPU2 dataset roots")
    return raw, project, audit


def context():
    return dict(host=socket.gethostname(), pid=os.getpid(), code=version(),
                branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                batch=os.environ["TRAFFICFLOW_BATCH_ID"], roots=runtime_roots(),
                python=sys.executable, version=sys.version, utc=now())


def digests(stream):
    sha, md5, size = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
    while block := stream.read(1024 * 1024):
        sha.update(block)
        md5.update(block)
        size += len(block)
    return dict(bytes=size, sha256=sha.hexdigest(), md5=md5.hexdigest())


def check_file(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("Symlink in data path")
    with path.open("rb") as stream:
        return digests(stream)


def part(path):
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")


def publish(temp, final):
    # link(2) fails atomically on EEXIST. Never replace an original.
    with temp.open("rb") as f:
        os.fsync(f.fileno())
    os.link(temp, final)
    temp.unlink()
    fd = os.open(final.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, obj):
    temp = part(path)
    payload = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    with temp.open("xb") as f:
        f.write(payload)
    publish(temp, path)
    if path.read_bytes() != payload:
        raise OSError("JSON readback failed")
    return json.loads(payload)


@contextmanager
def lock(project, key):
    directory = project / ".locks"
    directory.mkdir(exist_ok=True)
    if directory.resolve() != directory:
        raise ValueError("Lock directory points elsewhere")
    with (directory / key).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def log(path, **record):
    line = json.dumps(dict(utc=now(), **record), ensure_ascii=False)
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
