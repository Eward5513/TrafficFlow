"""Audit constants, strict I/O and numerical checks."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

FREQ = {"30min": 1800, "1h": 3600, "2h": 7200, "day": 86400}
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
SEEDS = (42, 43, 44, 45, 46)
AXES = {"all288": 0, "target277": 11}
WEIGHTS = ("Y", "one", "Y2")
BINS = ("1", "2", "3-4", "5-9", "10-19", "20-49", "50+")
N = 1406
BOOT = 2000
RNG = 20261220
SCHEMA = "local_penetration_v1"
ATOL, RTOL = 5e-12, 2e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ratio(a, b, missing=np.nan):
    out = np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), missing, dtype=np.float64)
    return np.divide(a, b, out=out, where=np.asarray(b) != 0)


def check(qc, key, a, b, scale=0):
    error = np.abs(a - b)
    ref = np.maximum(np.maximum(np.abs(a), np.abs(b)), scale)
    scaled = error / (ATOL + RTOL * ref)
    record = qc.setdefault(key, dict(max_abs=0., max_scaled=0.))
    peak = float(scaled.max())
    require(peak <= 1, f"{key}: abs={error.max()} scaled={peak} index={np.argmax(scaled)}")
    record["max_abs"] = max(record["max_abs"], float(error.max()))
    record["max_scaled"] = max(record["max_scaled"], peak)
