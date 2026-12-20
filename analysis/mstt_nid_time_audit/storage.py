"""Immutable blocks on the CPU2 mount. Only receipts and liveness live locally."""

import os
from pathlib import Path
import time
import uuid

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write
from data_root import tmp_root

from . import BATCH, SPEC, STAGES, T


def control():
    return tmp_root() / "trafficflow/control" / BATCH


def coverage(stage, dates):
    per_day = len(SPEC["panel_slots"]) if stage == "panel" else T
    return dict(stage=stage, completed_dates=dates, windows=len(dates)*per_day)


def seal(path, payload):
    write(path, {"payload": payload, "sha256": digest(payload)})


def unseal(path):
    item = read(path)
    check(digest(item["payload"]) == item["sha256"], f"receipt hash {path}")
    return item["payload"]


def bind(path, value):
    if path.exists():
        check(digest(unseal(path)) == digest(value), f"identity changed {path}")
    else:
        seal(path, value)


def guard(root):
    """Reject a disappearing mount, link substitution or a nested local filesystem."""
    bulk = Path(os.environ["TRAFFICFLOW_BULK_ROOT"])
    device = int(os.environ["NID_BULK_DEVICE"])
    check(root.is_relative_to(bulk) and root == root.resolve(), root)
    if not root.is_dir() or not bulk.is_dir() or root.stat().st_dev != device or bulk.stat().st_dev != device:
        from analysis.mstt_temporal_mix_e_rep_audit.share96.runtime import MountWait
        raise MountWait(f"CPU2 device changed at {root}")


def record(path):
    import numpy as np

    size = path.stat().st_size
    check(not path.is_symlink() and 0 < size < SPEC["file_limit"], (path, size))
    info = dict(bytes=size, sha256=sha(path))
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        check(arr.flags.c_contiguous, path)
        info.update(shape=list(arr.shape), dtype=str(arr.dtype), order="C", data_bytes=arr.nbytes)
    return info


def stage_key(identity, freq, stage, previous):
    return digest([identity, freq, stage, previous])


def verify_block(path, key, *, content=True):
    check(path.resolve() == path, path)
    data = unseal(path / "block.json")
    check(data["key"] == key and data["name"] == path.name, path)
    check(set(p.name for p in path.iterdir()) == set(data["files"]) | {"block.json"}, path)
    if content:
        for name, item in data["files"].items():
            file = path / name
            check(not file.is_symlink() and file.stat().st_size == item["bytes"] and sha(file) == item["sha256"], file)
    return digest(data)


def verify_stage(path, key, *, content=True):
    receipt = unseal(path / "complete.json")
    check(receipt["key"] == key and receipt["blocks"], path)
    check({p.name for p in path.iterdir()} == set(receipt["blocks"]) | {"complete.json"}, path)
    for name, checksum in receipt["blocks"].items():
        check(verify_block(path / name, key, content=content) == checksum, path / name)
    return digest(receipt)


def chain(base, identity, freq, stages=STAGES, *, content=True):
    result = {}
    for name in stages:
        key = stage_key(identity, freq, name, result)
        result[name] = verify_stage(base / freq / name, key, content=content)
    return result


class Stage:
    def __init__(self, root, freq, name, key, token):
        self.root, self.freq, self.name = root, freq, name
        self.base = root / "evidence" / freq
        self.path = self.base / name
        self.key, self.token = key, token
        guard(root)
        self.path.mkdir(exist_ok=True, parents=True)
        guard(self.path)
        self.blocks = {}
        self.days = []
        self.progress()

    def progress(self, **extra):
        write(control() / "attempts" / self.token / "progress.json",
              dict(time=time.time(), **coverage(self.name, self.days), blocks=len(self.blocks), **extra))

    def block(self, name, produce, *, day=None):
        """Re-enumeration by the producer is also the expected coverage list."""
        check(name not in self.blocks and Path(name).name == name, name)
        final = self.path / name
        guard(self.path)
        local = control() / "blocks" / self.freq / self.name / (name + ".json")
        if final.exists():
            checksum = verify_block(final, self.key)
        else:
            check(not local.exists(), f"missing accepted block {final}")
            temp = self.root / "pending" / uuid.uuid4().hex
            temp.mkdir(parents=True)
            guard(temp)
            produce(temp)
            guard(temp)
            files = {p.name: record(p) for p in sorted(temp.iterdir())}
            check(files, final)
            data = dict(key=self.key, name=name, files=files)
            seal(temp / "block.json", data)
            os.rename(temp, final)
            checksum = digest(data)
        bind(local, {"key": self.key, "sha256": checksum})
        self.blocks[name] = checksum
        if day is not None:
            check(day not in self.days, day)
            self.days.append(day)
        self.progress()
        return final

    def complete(self):
        guard(self.path)
        check(self.blocks and set(p.name for p in self.path.iterdir()) - {"complete.json"} == set(self.blocks),
              f"unexpected or missing block {self.path}")
        data = dict(key=self.key, blocks=self.blocks, completed_dates=self.days)
        final = self.path / "complete.json"
        if final.exists():
            bind(final, data)
        else:
            # A crash while flushing the last receipt must not leave debris inside an otherwise valid stage.
            pending = self.root / "pending" / (uuid.uuid4().hex+".json")
            seal(pending, data)
            os.rename(pending, final)
        return digest(data)
