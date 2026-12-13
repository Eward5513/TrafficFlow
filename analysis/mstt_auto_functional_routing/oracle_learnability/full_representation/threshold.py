"""Validation-only cutoff choice. Keep the deployed logit comparison at the 0.5 boundary."""
from collections import defaultdict

import numpy as np

from ..cost_sensitive.threshold import measure, scan
from ..frozen.store import checked, load, progress, stopped
from ..protocol import SIZE, read, records, require, table, write
from .design import MAE


def panel(req, entries, methods, split):
    parts = defaultdict(list)
    for entry in entries:
        if not entry["block"].startswith(split+"_"):
            continue
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase=split, block=entry["block"])
        checked(entry["file"])
        z = load(entry)
        for field in ("delta", "error", "inflow"):
            parts[field].append(z[field])
        for m in methods:
            prefix = m+"_"+MAE+"_"
            logits, route = z[prefix+"logits"], z[prefix+"route"]
            score = z[prefix+"probability"][:, 1].copy()
            require(np.array_equal(logits.argmax(1), route), "saved argmax")
            # FP64 p1 can round to 0.5 for distinct FP32 logits. Break only those
            # rounded ties using the original strict comparison, never the winner.
            tied = score == .5
            score[tied & (logits[:, 1] > logits[:, 0])] = np.nextafter(.5, 1.)
            require(np.array_equal(score > .5, route), "default deployment")
            parts[m].append(score)
    data = {k: np.concatenate(v) for k, v in parts.items()}
    require(len(data["delta"]) == SIZE*(20 if split == "validation" else 25)
            and np.array_equal(data["delta"], data["error"][:, 1]-data["error"][:, 0]), split)
    return data


def threshold(req, folder):
    inp = req["inputs"]
    decisions = read(checked(inp["decisions"]))
    lock = read(checked(decisions["selection"]))
    methods = [m for m, slot in lock["methods"].items() if MAE in slot["best"]]
    require(lock["key"] == req["key"] and methods, "no threshold source")
    val = panel(req, decisions["files"], methods, "validation")
    thresholds = {m: scan(val[m], val["delta"], val["inflow"]) for m in methods}
    rows = measure(val, thresholds, "validation", req["key"])
    path = folder/"threshold_lock.json"
    write(path, dict(key=req["key"], decisions=inp["decisions"], thresholds=thresholds, validation=rows,
                     score="p1 > t, FP64 rounded 0.5 with positive logit margin mapped to nextafter(0.5,1)"))
    locked = read(path)["thresholds"]
    require(locked == thresholds, "threshold lock")
    del val
    test = panel(req, decisions["files"], methods, "test")
    rows.extend(measure(test, locked, "test", req["key"]))
    baseline = {(r["split"], r["method"]): r for r in records(checked(inp["metrics"])) if r["snapshot"] == MAE}
    for r in rows:
        if r["purpose"] == "default":
            old = baseline[r["split"], r["method"]]
            require(abs(r["inflow_mae"]-float(old["inflow_mae"])) < 1e-10 and all(
                r[f] == int(old["inflow_"+f]) for f in ("n00", "n01", "n10", "n11")), "default route replay")
    require(read(path)["thresholds"] == locked, "changed threshold choices")
    table(folder/"threshold_metrics.csv", rows)
