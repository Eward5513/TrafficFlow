"""Immutable file references, per-attempt progress and canonical daily blocks."""
from contextlib import contextmanager
import os
from pathlib import Path
import resource
import time
from uuid import uuid4

from ..protocol import FREQ, SEEDS, SIZE, W, digest, read, require, sha, write

PROTOCOL = "frozen_train_router_v2"
LEGACY = "legacy_validation_lodo_v1"
BATCH = "timee_afr_v2_frozen_router_cpu2"
KEYS = [g+"_"+f for g in "CE" for f in FREQ]
METHODS = ["linear96", "mlp96", "hgb96"]
SIDES = ("train", "validation", "test")


class IdentityError(RuntimeError):
    """A conflicting identity is not recoverable cache damage."""


def same_identity(record, expected):
    for key, value in expected.items():
        if key in record and record[key] != value:
            raise IdentityError(f"conflicting {key} in {expected}")
        require(key in record, f"missing {key}")


def seal(path, record):
    write(path, dict(record, receipt_sha=digest(record)))


def unseal(path, expected):
    record = read(path)
    require(isinstance(record, dict), path)
    same_identity(record, expected)
    checksum = record.pop("receipt_sha", None)
    require(checksum == digest(record), f"corrupt receipt {path}")
    return record


def quarantine(path, attempt, error):
    """Move only our own broken index. The referenced generation remains untouched."""
    batch = next(p.parent for p in attempt.parents if p.name == "operations")
    require(path.suffix == ".json" and any(path.is_relative_to(batch/area)
            for area in ("state", "features", "classifiers")), "outside generated indexes")
    require(path.resolve() == path and attempt.resolve() == attempt, "symlink in recovery path")
    dest = attempt/"failed"/uuid4().hex
    dest.mkdir(parents=True)
    write(dest/"reason.json", dict(path=str(path), error=repr(error), time=time.time()))
    if path.exists():
        require(path.is_file() and not path.is_symlink(), path)
        path.rename(dest/path.name)
    print("quarantined", path, dest, repr(error), flush=True)


def check_index(path, expected, identity, repair):
    """A sealed parent manifest can restore a missing index for an intact data file."""
    try:
        saved = unseal(path, identity)
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        if repair is None:
            raise
        quarantine(path, repair, exc)
        seal(path, expected)
    else:
        if saved != expected:
            raise IdentityError(f"conflicting signed generation at {path}")


def layout(job):
    seen = set()
    for split, expected in zip(SIDES, (20, 4, 5)):
        spec = job["samples"][split]
        days = spec["dates"]
        require(len(set(days)) == len(days) == expected and not seen.intersection(days)
                and spec["slots"] == [11, 287] and spec["count"] == len(days)*W, split)
        seen.update(days)
        for seed in ((42,) if split == "train" else SEEDS):
            for i, day in enumerate(days):
                yield dict(split=split, seed=seed, date=day, first=i*W, end=(i+1)*W, rows=SIZE)


def tag(block):
    return f"{block['split']}_{block['seed']}_{block['date']}"


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("."+path.name+"."+uuid4().hex)
    with tmp.open("xb") as file:
        yield file
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def ref(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def checked(item):
    path = Path(item["path"])
    require(path.is_file() and item["bytes"] == path.stat().st_size and sha(path) == item["sha256"],
            f"missing or changed {path}")
    return path


def arrays(path, values):
    import numpy as np
    schema = {}
    for k, v in values.items():
        require(len(v) == SIZE and v.dtype.kind in "fiub" and np.isfinite(v).all(), k)
        schema[k] = [list(v.shape), str(v.dtype)]
    with atomic(path) as file:
        np.savez(file, **values)
    return dict(**ref(path), arrays=schema)


def load(block, fields=None):
    import numpy as np
    with np.load(block["file"]["path"], allow_pickle=False) as z:
        return {key: z[key] for key in (fields or z.files)}


def progress(req, **values):
    write(Path(req["attempt"])/"progress.json", dict(time=time.time(), **values))
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= req["memory_bytes"], "RSS over budget")


def stopped(req):
    return Path(req["stop"]).exists()


def validate_manifest(path):
    data = read(path)
    require(data["sha256"] == digest(data["dataset"]), "dataset manifest identity")
    return data["dataset"]
