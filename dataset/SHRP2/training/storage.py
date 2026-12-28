"""Per-stage receipts cover only files owned by that stage in the private candidate."""
import os
import resource
import time
import uuid

import numpy as np

from ..common import describe, read, record, require, timestamp
from .package import IDENTITY, digest


def entry(path):
    item = describe(path)
    item.pop("path")
    return item


class Output:
    def __init__(self, control, name):
        self.control = control
        self.name = name
        self.root = control/"candidate"
        self.cache = control/"cache"
        self.files = {}
        self.work = control/"writing"/name
        self.work.mkdir(parents=True, exist_ok=True)

    def put(self, path, write):
        # A previous interrupted attempt is evidence. Never replace user files or
        # any published version. All destinations are private to the locked batch.
        require(path.resolve() == path and (path.is_relative_to(self.root) or path.is_relative_to(self.cache)), path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.work/(uuid.uuid4().hex+path.suffix)
        write(tmp)
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        info = entry(tmp)
        if path.exists():
            if entry(path) == info:
                tmp.unlink()
            else:
                retain(self.control, path)
        if tmp.exists():
            tmp.rename(path)
        key = str(path.relative_to(self.control))
        require(key not in self.files, key)
        self.files[key] = info
        return info["sha256"]

    def json(self, path, data):
        return self.put(path, lambda p: record(p, data))

    def npz(self, path, **data):
        return self.put(path, lambda p: np.savez(p, **data))


def retain(control, path):
    dest = control/"history"/str(time.time_ns())/path.relative_to(control)
    dest.parent.mkdir(parents=True, exist_ok=True)
    path.rename(dest)


def perform(job):
    control, name, handler, arguments, dependency, code, force = job
    marker = control/"qc"/"stages"/(name+".json")
    fingerprint = digest([IDENTITY, name, dependency])
    started = time.monotonic()
    if marker.is_file():
        prior = read(marker)
        if not force and prior["dependency"] == fingerprint and all(
            (control/k).is_file() and (control/k).resolve() == control/k and entry(control/k) == v
            for k, v in prior["files"].items()
        ):
            return name, True, time.monotonic()-started, prior["peak_rss"]
        retain(control, marker)
    out = Output(control, name)
    statistics = handler(out, *arguments)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    elapsed = time.monotonic()-started
    record(marker, dict(time=timestamp(), code=code, name=name, dependency=fingerprint,
                        inputs=dependency, files=out.files, statistics=statistics, peak_rss=rss,
                        seconds=elapsed, pid=os.getpid()))
    return name, False, elapsed, rss
