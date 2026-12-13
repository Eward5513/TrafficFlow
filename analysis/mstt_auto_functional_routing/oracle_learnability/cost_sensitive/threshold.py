"""Exploratory appendix. No model calls and no test-dependent cutoffs."""
from collections import defaultdict

import numpy as np

from ..frozen.classifiers import classification
from ..frozen.store import checked, load, progress, stopped, tag
from ..protocol import SIZE, digest, read, records, require, table, write
from .design import MAE, NEW, REFERENCE


def panel(req, source, decisions, split, methods):
    columns = defaultdict(list)
    for i, b in enumerate(source["dataset"]["blocks"]):
        if b["split"] != split:
            continue
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase="threshold inputs", split=split, block=tag(b))
        checked(b["file"])
        for k, v in load(b, ["delta", "inflow", "error"]).items():
            columns[k].append(v)
        entry = decisions["files"][i]
        require(entry["block"] == tag(b), "threshold block")
        checked(entry["file"])
        for method in methods:
            part = entry
            snap = "original" if method == "router" else MAE
            name = method
            if method == REFERENCE and decisions["historical"]:
                part = decisions["historical"][i]
                require(part["block"] == tag(b), "P_CE alignment")
                checked(part["file"])
                name = "mlp96"
            prefix = name+"_"+snap+"_"
            p, route = load(part, [prefix+"probability", prefix+"route"]).values()
            require(np.array_equal(route, p.argmax(1)) and np.array_equal(route, p[:, 1] > .5),
                    "score threshold differs from argmax")
            columns[method].append(p[:, 1].copy())
    data = {k: np.concatenate(v) for k, v in columns.items()}
    require(len(data["delta"]) == (20 if split == "validation" else 25)*SIZE and
            np.array_equal(data["delta"], data["error"][:, 1]-data["error"][:, 0]), split)
    return data


def scan(score, delta, y):
    # Start at force1. Moving a tied group to 0 subtracts its signed delta.
    order = np.argsort(score, kind="stable")
    sorted_p = score[order]
    ends = np.r_[0, np.flatnonzero(sorted_p[1:] != sorted_p[:-1])+1, len(order)]
    counts = np.r_[0, np.cumsum(y[order], dtype=np.int64)][ends]
    costs = -np.r_[0., np.cumsum(delta[order], dtype=np.float64)][ends]
    default = int(np.searchsorted(sorted_p, .5, side="right"))
    grid = np.r_[-np.inf, sorted_p[ends[1:]-1], .5, np.inf]
    def choose(values, minimize):
        candidates = np.r_[values, values[np.searchsorted(ends, default)], values[-1]]
        best = np.min(candidates) if minimize else np.max(candidates)
        tied = grid[candidates == best]
        t = float(tied[np.lexsort((tied, np.abs(tied-.5)))[0]])
        return t if np.isfinite(t) else ("force0" if t > 0 else "force1")
    n1 = int(counts[-1])
    n0 = len(y)-n1
    ba = choose((ends-counts)*n1+(n1-counts)*n0, False) if n1 and n0 else None
    return dict(default=.5, force0="force0", force1="force1",
                best_inflow_mae=choose(costs, True), best_inflow_ba=ba)


def measure(data, thresholds, split, key):
    result = []
    y, errors = data["inflow"], data["error"]
    for method, mapping in thresholds.items():
        for purpose, t in mapping.items():
            if t is None:
                continue
            route = np.full(len(y), int(t == "force1"), np.uint8) if isinstance(t, str) else (
                data[method] > t).astype(np.uint8)
            matrix = np.bincount(2*y+route, minlength=4).reshape(2, 2)
            mae = errors[np.arange(len(y)), route].mean()
            result.append(dict(key=key, split=split, method=method, threshold=t, purpose=purpose,
                               inflow_mae=float(mae), **classification(matrix, None)))
    return result


def threshold(req, folder):
    source = read(checked(req["dataset"]))
    decisions = read(checked(req["decisions"]))
    lock = read(checked(decisions["selection"]))
    require(decisions["dataset_sha"] == digest(source["dataset"]) == lock["dataset_sha"] and
            req["key"] == lock["key"], "threshold source")
    methods = ["router"]+[m for m in [REFERENCE, *NEW] if MAE in lock["methods"][m]["best"]]
    val = panel(req, source, decisions, "validation", methods)
    thresholds, bins = {}, []
    for m in methods:
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase="threshold scan", method=m)
        p, d, y = val[m], val["delta"], val["inflow"]
        thresholds[m] = scan(p, d, y)
        cuts = np.unique(np.quantile(p, np.arange(1, 10)/10))
        indices = np.searchsorted(cuts, p)
        for i in range(len(cuts)+1):
            mask = indices == i
            n = int(mask.sum())
            bins.append(dict(key=req["key"], method=m, split="validation", bin=i, support=n,
                             lower_exclusive=cuts[i-1] if i else None, upper_inclusive=cuts[i] if i < len(cuts) else None,
                             mean_delta=d[mask].mean() if n else None, mean_gap=np.abs(d[mask]).mean() if n else None,
                             winner1=y[mask].mean() if n else None))
    rows = measure(val, thresholds, "validation", req["key"])
    del val, p, d, y
    selection = folder/"threshold_lock.json"
    write(selection, dict(key=req["key"], selection=decisions["selection"], decisions=req["decisions"],
                          thresholds=thresholds, validation=rows))
    locked = read(selection)["thresholds"]
    require(locked == thresholds, "threshold lock")
    test = panel(req, source, decisions, "test", methods)
    rows.extend(measure(test, locked, "test", req["key"]))
    baseline = {(r["method"], r["split"]): r for r in records(checked(req["metrics"]))
                if r["snapshot"] in ("original", MAE)}
    for r in rows:
        if r["purpose"] == "default":
            old = baseline[r["method"], r["split"]]
            require(np.isclose(r["inflow_mae"], float(old["inflow_mae"]), atol=1e-10, rtol=1e-10)
                    and all(r[f] == int(old["inflow_"+f]) for f in ("n00", "n01", "n10", "n11")),
                    "default threshold must reproduce locked hard routing")
    require(read(selection)["thresholds"] == locked, "threshold lock changed during scoring")
    table(folder/"threshold_selection.csv", [dict(key=req["key"], method=m, purpose=k, threshold=t)
                                             for m in methods for k, t in locked[m].items()])
    table(folder/"threshold_metrics.csv", rows)
    table(folder/"score_gap_bins.csv", bins)
