"""Compare accepted aggregates at a common denominator, without refitting historical systems."""
import numpy as np

import experiment_archive as ar
from MSTT.frozen.protocol import PRIOR, PRIOR_RECEIPT
from MSTT.high703.protocol import FREQ, SEEDS, read, require, sha
from analysis.mstt_timee_frozen.score import PARTS, RULES
from .score import N

FROZEN = ar.RESULTS/"audits/mstt_timee_frozen/20261223T022723_bf4b21a1/products/report/all/20261222T182723Z_bc4c3d676a"
FROZEN_SHA = "9b4185c35dc31655252ca9642b78bc6899a38ebbc451f9aefd61345291dd2ba2"


def members(rel, digest):
    root = ar.cpu_root()
    path = root/ar.REGISTRY/"objects"/ar.identifier(str(rel))/"verified.json"
    require(sha(path) == digest and read(path)["path"] == str(rel), path)
    files = read(path)["files"]

    def get(name):
        member = root/rel/name
        row = files[name]
        require(member.stat().st_size == row["bytes"] and sha(member) == row["sha256"], name)
        return np.load(member)
    return get


def compare(paired):
    old, frozen = members(PRIOR, PRIOR_RECEIPT), members(FROZEN, FROZEN_SHA)
    rows = []
    for i, f in enumerate(FREQ):
        for j, seed in enumerate(SEEDS):
            v = paired["test"][i, :, j]
            for label in ("A", "B"):
                with frozen(f"scores/{label}-{f}/test/{seed}.npz") as data:
                    errors = data["parts"]/N
                    require(np.all(data["counts"][:, PARTS.index("high")] == N//2), label)
                for mode, name, matched in ((0, "EQ", 2), (0, "FIX", 3), (1, "EQ", 6),
                                            (1, "FIX", 7), (2, "FIX", 8)):
                    for floor in (0, 1):
                        baseline = errors[:, mode, RULES.index("E"), floor]
                        current = errors[:, mode, RULES.index(name), floor]
                        require(abs(baseline[:, 0]-v[:, 0 if mode == 0 else 4, floor]).max() < 2e-5, f)
                        rows.append(dict(f=f, seed=seed, method=label, matched=matched, floor=floor,
                            all=float(current[:, 0].mean()), high=float(2*current[:, PARTS.index("high")].mean()),
                            contribution=float((baseline-current)[:, PARTS.index("high")].mean()),
                            gain=float((baseline-current)[:, 0].mean())))
            with old(f"test_{f}_{seed}.npz") as data:
                keys = list(map(tuple, data["keys"].tolist()))
                sums, cells, counts = (data[k] for k in ("sums", "cells", "count"))
            require(np.all(counts[:, 3:6].sum(-1) == N//2), f)
            for target, suffix, matched in (("E", "", 3), ("B", "fromE", 7), ("B", "", 8)):
                for method, key in (("S2", "R1"), ("J1", "J1")):
                    if (target, key+suffix) not in keys:
                        continue
                    idx = keys.index((target, key+suffix))
                    baseline = sums[:, idx, 1]/N
                    require(abs(baseline-v[:, 0 if target == "E" else 4, 0]).max() < 2e-5, (method, f))
                    # Bins 1..5 are C0,C1,C2,C3 with X<5,C3 with X>=5. Cells store net gains.
                    high = cells[:, idx, 3:6].sum(-1)/N
                    error = sums[:, idx, 0]/N
                    require(abs(baseline-error-cells[:, idx, 1:6].sum(-1)/N).max() < 1e-9, key)
                    rows.append(dict(f=f, seed=seed, method=method, matched=matched, floor=0,
                                     all=float(error.mean()), contribution=float(high.mean()),
                                     gain=float((baseline-error).mean())))
    for name, anchor in (("S2", 2.364822277), ("J1", 2.364710438)):
        scores = [r["all"] for r in rows if r["method"] == name and r["matched"] == 8]
        require(len(scores) == 20 and abs(np.mean(scores)-anchor) < 2e-5, name)
    return dict(rows=rows, frozen=str(FROZEN), frozen_sha=FROZEN_SHA, old=str(PRIOR), old_sha=PRIOR_RECEIPT)
