"""Shared axes and small, read-only day arrays. No targets in Visible."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read, table
from .design import DATES, GROUPS, N, Q, SEEDS, SIZE, W, check

SLOT = np.arange(11, 288)
HOUR = SLOT//12


def masks(dec):
    return dict(zip((*GROUPS, "ALL"), (dec <= 3, (dec > 3) & (dec <= 7), dec >= 8, dec > 0), strict=True))


def draws(day):
    return (42,) if day in DATES["train"] else SEEDS


def side(day):
    return next(s for s, d in DATES.items() if day in d)


def load(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class Visible:
    b: np.ndarray
    obs: np.ndarray
    steps: np.ndarray
    rest: int
    dec: np.ndarray
    mean: np.ndarray
    hour_mean: np.ndarray
    M: np.ndarray | None = None
    D: np.ndarray | None = None
    Dh: np.ndarray | None = None

    @property
    def q(self):
        return Q*np.sqrt(np.maximum(self.b, 0))


@dataclass(frozen=True)
class Labels:
    y: np.ndarray


class Store:
    def __init__(self, spec, out):
        self.parents = {k: Path(p) for k, p in spec["deps"].items()}
        self.out, self.freq = out, spec["freq"]
        self.doc = read(Path(spec["document"]))
        self.dec = np.array(self.doc["decile"])
        self.mask = masks(self.dec)
        self.rest = self.doc["view"]["daytypes"]
        self.tables = {}
        self.history = self.parents.get("history", out)

    def path(self, day, seed):
        return self.parents[f"{side(day)}-{seed}"]/day

    def visible(self, day, seed, arm="T"):
        root = self.path(day, seed)
        b = load(root/"b.npy")
        extra = {}
        if arm != "T":
            a, c = load(root/(arm+".npy"))
            extra.update(M=(a+c)*.5-b, D=abs(a-c), Dh=load(self.history/(arm+"Dh.npy"))[HOUR])
        return Visible(b, load(root/"obs.npy"), load(root/"steps.npy"), self.rest[day], self.dec,
                       np.array(self.doc["means"]), load(self.history/"levels.npy")[HOUR], **extra)

    def labels(self, day, seed):
        return Labels(load(self.path(day, seed)/"y.npy")[..., 0])

    def emit(self, table_name, **values):
        self.tables.setdefault(table_name, []).append(dict(freq=self.freq, **values))

    def flush(self):
        for name, rows in self.tables.items():
            table(self.out/(name+".csv"), rows)

    def detail(self, name, **data):
        path = self.out/"detail"/(name+".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        check(not path.exists() and all(np.asarray(v).dtype.kind != "O" for v in data.values()), path)
        np.savez_compressed(path, **data)


def ratio(num, den):
    return num/den if den else None


def close(a, b, where, tol=1e-8):
    check(np.allclose(a, b, atol=tol, rtol=tol), where, a, b)


def exact(a, b, where):
    a, b = np.asarray(a), np.asarray(b)
    check(a.shape == b.shape, where, a.shape, b.shape)
    if not np.array_equal(a, b):
        first = tuple(np.unravel_index((a != b).argmax(), a.shape))
        check(False, where, first, a[first], b[first], abs(a.astype(float)-b).max())
