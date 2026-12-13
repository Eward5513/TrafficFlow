"""Frozen SPA8 design. All directions are recipient <- donor."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

from MSTT.run_time_decomposition import FREQS

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "MSTT/configs/time_decomposition/tod_jointhour.json"
CONFIG = ROOT / "MSTT/configs/spatial_proxy_attention/spa8.json"
REPORT = Path(__file__).resolve().parent / "report/gpu4"
TASK, RATE = "AllSpC2All", "p5_p15"
VERSION = "independent_fcd_v1"
SEEDS = (42, 43, 44, 45, 46)
RANDOM = (42, 174, 2026)
PERIODS = {"morning": (84, 108, 96), "offpeak": (120, 192, 156), "evening": (204, 240, 216)}
DAYS = {"train": 20, "validation": 4, "test": 5}
HINTS = dict(zip(FREQS, ("20261208T170949_d053eed0_e", "20261208T170949_cb11c8bc_e",
                         "20261208T170949_925ad5a3_e", "20261208T170949_c53c3cc0_e")))
SLOTS = tuple(range(8))
HEADS = tuple(range(4))
ALL = tuple(range(12))
RULES = dict(periods_start_stop_anchor=PERIODS, tie="earliest legal target", readout="t11 broadcast",
             match="30min vs others, train only, cosine of concatenated unit |W|, C and B profiles",
             keep="descending train mean output contribution norm", random_seeds=RANDOM,
             atol=1e-5, rtol=1e-4, physical_atol=1e-3, probability_atol=1e-5,
             observations="last speed_observation_count and inflow independently",
             ring="recipient 42 <- 43 <- 44 <- 45 <- 46 <- 42", sampling="LOO excludes recipient",
             scale="vehicles, WAPE and relative change in percent", warmup=1, repeats=5,
             evidence="paired final inflow MAE vs identity tolerance, validation and test separately",
             legacy_r2="UID equivalence unverified, independent manifest")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    with tmp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def write(path, obj):
    atomic(path, lambda f: f.write(encode(obj) + b"\n"))


def freeze(path, obj):
    if path.exists():
        require(digest(read(path)) == digest(obj), f"frozen identity changed: {path}")
    else:
        write(path, obj)


def match_files(scope, expected, actual):
    """Compare exact inventories, reporting the first divergent file and both records."""
    for name in sorted(expected.keys() | actual.keys()):
        if name not in actual or name not in expected or actual[name] != expected[name]:
            raise ValueError(f"{scope} {name}: expected {expected.get(name)}, actual {actual.get(name)}")


def file_record(path):
    path = Path(path)
    require(path.is_absolute() and path.is_file(), f"missing or unbound source: {path}")
    return dict(path=str(path.resolve(strict=True)), bytes=path.stat().st_size, sha256=sha(path))


def published_files(path):
    return {str(p.relative_to(path)): file_record(p) for p in sorted(path.rglob("*")) if p.is_file()}


def read_published(entry, name):
    """Parse exactly the bytes whose hash was frozen, even during a long report build."""
    path = Path(entry["path"]) / name
    data = path.read_bytes()
    actual = dict(path=str(path.resolve(strict=True)), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    match_files(path, entry["files"][name], actual)
    return json.loads(data)


def arrays(path, **values):
    import numpy as np
    atomic(path, lambda f: np.savez_compressed(f, **values))


def receipt(base, key, identity, paths, **stats):
    files = {str(p.relative_to(base)): sha(p) for p in paths}
    write(base / "receipts" / f"{key}.json", dict(key=key, upstream=digest(identity), files=files,
                                                  time=time.time(), **stats))


def verified(base, key, identity, paths):
    path = base / "receipts" / f"{key}.json"
    if not path.exists():
        return False
    r = read(path)
    require(r["key"] == key and r["upstream"] == digest(identity),
            f"{path}: expected {key} upstream {digest(identity)}, got {r['key']} {r['upstream']}")
    match_files(path, r["files"], {str(p.relative_to(base)): sha(p) for p in paths})
    return True


@dataclass(frozen=True)
class InterventionSpec:
    operation: str
    stage: str
    slots: tuple = SLOTS
    heads: tuple = HEADS
    history: tuple = ALL
    reference: str = ""
    mixing: float = 0.0

    @property
    def key(self):
        return digest(asdict(self))[:24]

    def record(self):
        rule = "unchanged"
        if self.stage == "B":
            rule = ("recipient masked softmax (all unchanged, singleton one-hot)"
                    if self.operation in ("remove", "only", "keep")
                    else "r on slot, (1-r) times recipient masked softmax on others"
                    if self.slots != SLOTS else "whole row")
        return dict(**asdict(self), key=self.key, normalization=rule, fallback="error",
                    extra_observation=self.operation in ("loo", "ring", "swap"),
                    content_oracle=self.stage == "Z")


def roster(seed):
    spec = InterventionSpec
    yield spec("identity", "B")
    yield spec("uniform", "B")
    yield spec("zero_update", "update")
    for j in SLOTS:
        for op, stage in (("remove", "B"), ("zero", "J"), ("only", "B")):
            yield spec(op, stage, (j,))
    for stage in "PCB":
        for weight in (0., .5):
            yield spec("loo", stage, reference="others", mixing=weight)
        for j in SLOTS:
            yield spec("loo", stage, (j,), reference="others")
        yield spec("ring", stage, reference="ring")
    if seed != 42:
        return
    for j in SLOTS:
        for head in HEADS:
            yield spec("remove", "B", (j,), (head,))
            yield spec("zero", "J", (j,), (head,))
        for t in (0, 5, 11):
            yield spec("remove", "B", (j,), history=(t,))
        for k in (32, 128):
            for source in ("top", *RANDOM):
                yield spec("readout_drop", "P", (j,), reference=f"{source}_{k}")
    for pair in combinations(SLOTS, 2):
        yield spec("remove", "B", pair)
    for k in (1, 2, 4, 6, 8):
        for source in ("rank", *RANDOM):
            yield spec("keep", "B", reference=f"{source}_{k}")
    yield spec("current_step", "P")
    for slots in (*[(j,) for j in SLOTS], SLOTS):
        for stage in "PCBZ":
            yield spec("mean", stage, slots, reference="train")
            for donor in ("period_swap", "date_swap"):
                yield spec("swap", stage, slots, reference=donor)
        yield spec("mean", "P", slots, reference="period")
        yield spec("uniform", "C", slots)
        if slots != SLOTS:
            yield spec("uniform", "B", slots)
    for head in HEADS:
        for stage in "CB":
            yield spec("mean", stage, heads=(head,), reference="train")


def plan():
    full, base = list(roster(42)), list(roster(43))
    require(len({s.key for s in full}) == len(full) == 403 and len(base) == 60, "roster drift")
    return dict(frequencies=FREQS, training_jobs=4, sampling_seeds=SEEDS, model_seed=42,
                train_fit=240, validation=240, test=300, anchors=36, states=108,
                native_spa=780, native_E_max=780, anchor_full=108, qc_suffix=852,
                benchmark_full_per_model_max=14, main=27 * 540, sampling=33 * 540,
                mechanisms=343 * 108, suffix_candidates=540 * len(base) + 108 * (len(full) - len(base)),
                scopes=[dict(**s.record(), sampling_seeds=SEEDS if s in base else [42]) for s in full])


def donors(rows):
    by_key = {(r["split"], r["date"], r["period"], r["seed"]): r["uid"] for r in rows}
    require(len(by_key) == len(rows) == 195, "non-unique or missing windows")
    result = {}
    for r in rows:
        split, day, period, seed = (r[k] for k in ("split", "date", "period", "seed"))
        if split == "train":
            continue
        days = sorted({x["date"] for x in rows if x["split"] == split})
        other = days[(days.index(day) + 1) % len(days)]
        target = "morning" if period == "evening" else "evening"
        result[r["uid"]] = dict(
            others=[by_key[split, day, period, s] for s in SEEDS if s != seed],
            ring=by_key[split, day, period, SEEDS[(SEEDS.index(seed) + 1) % 5]],
            date_swap=by_key[split, other, period, seed],
            period_swap=by_key[split, day, target, seed],
        )
    return result
