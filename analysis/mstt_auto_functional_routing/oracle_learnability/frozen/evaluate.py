"""Replay stored physical candidates, with additive sufficient statistics for all pooled scores."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..protocol import SIZE, STATES, digest, read, require, table, write
from ..samples import pick
from .classifiers import ce, classification, probabilities, restore
from .store import METHODS, SIDES, arrays, checked, layout, load, progress, stopped, tag, validate_manifest

TARGETS = ("production", "exact", "inflow")
MASKS = ("all", "non_exact", "non_near")
SPACE_EPS = 1e-10


def classified(x, route, prob):
    result = {}
    for name in TARGETS:
        prefix = "inflow" if name == "inflow" else "task"
        for subset, keep in zip(MASKS, (slice(None), ~x[prefix+"_tie"], ~x[prefix+"_near"])):
            y = x[name][keep]
            matrix = np.bincount(y*2+route[keep], minlength=4).reshape(2, 2)
            result[name, subset] = (matrix, ce(prob[keep], y) if prob is not None else None)
    return result


def auc(prob1, labels):
    # Rank-sum AUC with average ranks for ties. Only production / all, no threshold search.
    n1 = int(labels.sum())
    n0 = len(labels)-n1
    if not n1 or not n0 or prob1 is None:
        return None
    order = np.argsort(prob1, kind="stable")
    values = prob1[order]
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(values)]
    ranks = np.repeat((edges[1:]+edges[:-1]+1)*.5, np.diff(edges))
    return float((ranks[labels[order] == 1].sum()-n1*(n1+1)/2)/(n0*n1))


def decisions(lock, models, x):
    exp = np.exp(x["logits"].astype(float)-x["logits"].max(1, keepdims=True))
    yield "router", "original", x["route"], exp/exp.sum(1, keepdims=True)
    for name in ("majority", "fixed"):
        yield name, "control", np.full(SIZE, lock["constants"][name], np.uint8), None
    yield "oracle_inflow", "diagnostic", x["inflow"], None
    yield "oracle_task", "diagnostic", x["exact"], None
    for name, a in (("mean", .5), ("blend", lock["constants"]["blend"])):
        yield name, "control", a, None
    for name in METHODS:
        slot = lock["methods"][name]
        if slot["status"] == "degenerate_target":
            r = np.full(SIZE, slot["constant"], np.uint8)
            yield name, "degenerate_target", r, np.eye(2)[r]
        seen = {}
        for purpose, best in slot["best"].items():
            sha = best["file"]["sha256"]
            if sha not in seen:
                seen[sha] = probabilities(name, models[name, sha], x["mean96"])
            prob = seen[sha]
            yield name, purpose, prob.argmax(1).astype(np.uint8), prob


def statistics(x, route, prob, q75):
    hard = isinstance(route, np.ndarray)
    if hard:
        require(route.shape == (SIZE,) and (route <= 1).all(), "binary decision")
        final = x["final"][np.arange(SIZE), route].astype(float)
    else:
        final = (1-route)*x["final"][:, 0].astype(float)+route*x["final"][:, 1].astype(float)
    err = np.abs(final-x["y"])
    sums = dict(n=SIZE, absolute=err.sum(0), squared=(err[:, 0]**2).sum(),
                denominator=np.abs(x["y"][:, 0]).sum(dtype=float), oracle=x["error"].min(1).sum())
    if hard:
        wrong = route != x["inflow"]
        gap = np.abs(x["delta"])
        regret = gap*wrong
        big = gap > q75
        require(np.array_equal(err[:, 0], pick(x["error"], route)) and
                np.allclose(err[:, 0], x["error"].min(1)+regret, atol=1e-10, rtol=1e-10), "MAE/regret identity")
        sums.update(regret=regret.sum(), gap=gap.sum(), high_n=big.sum(), high_wrong=(wrong & big).sum(),
                    high_cost=regret[big].sum(), mismatch=(x["production"] != x["inflow"]).sum(),
                    task_correct_cost=regret[route == x["production"]].sum())
    return sums, classified(x, route, prob) if hard else {}


def combine(pieces):
    sums = {k: sum(p[0][k] for p in pieces) for k in pieces[0][0]}
    n, absolute = sums["n"], sums["absolute"]
    row = dict(rows=n, overall_mae=absolute.sum()/(n*4), inflow_rmse=np.sqrt(sums["squared"]/n),
               inflow_wape=100*absolute[0]/sums["denominator"] if sums["denominator"] else None,
               oracle_mae=sums["oracle"]/n, **{k+"_mae": v/n for k, v in zip(STATES, absolute)})
    if "regret" in sums:
        require(np.isclose(row["inflow_mae"], (sums["oracle"]+sums["regret"])/n, atol=1e-10, rtol=1e-10),
                "pooled regret")
        row.update(regret=sums["regret"]/n, gap_weighted_accuracy=1-sums["regret"]/sums["gap"] if sums["gap"] else None,
                   high_n=sums["high_n"], high_error_rate=sums["high_wrong"]/sums["high_n"] if sums["high_n"] else None,
                   high_regret=sums["high_cost"]/sums["high_n"] if sums["high_n"] else None,
                   task_inflow_disagreement=sums["mismatch"]/n, task_correct_regret=sums["task_correct_cost"]/n)
    confusion = []
    for key in pieces[0][1]:
        matrices, losses = zip(*(p[1][key] for p in pieces))
        result = classification(sum(matrices), sum(losses) if None not in losses else None)
        confusion.append(dict(target=key[0], subset=key[1], **result))
        if key == ("production", "all"):
            require(result["support"] == n, "pooled classification support")
            row.update(result)
    return row, confusion


def comparisons(rows, controls):
    reference = {r["method"]: r["inflow_mae"] for r in rows if r["method"] in ("router", "fixed")}
    space = reference["fixed"]-rows[0]["oracle_mae"]
    reference.update(controls)
    for r in rows:
        for name, baseline in reference.items():
            r["vs_"+name] = r["inflow_mae"]-baseline
            r["baseline_"+name] = baseline
        if "regret" in r:
            r["space"] = space
            r["recovery"] = -r["vs_fixed"]/space if space > SPACE_EPS else None
            r["required_to_beat_base"] = ((reference["fixed"]-reference["Base"])/space
                                          if "Base" in reference and space > SPACE_EPS else None)


def evaluate(req, folder):
    lock = read(checked(req["selection"]))
    ds = validate_manifest(checked(req["manifest"]))
    require(digest(ds) == lock["dataset_sha"] and lock["plan_sha"] == digest(req["plan"]) and
            ds["key"] == lock["key"] == req["key"], "evaluation lock")
    require(all(expected == {k: b[k] for k in expected}
                for expected, b in zip(layout(ds["source"]["job"]), ds["blocks"], strict=True)), "row keys")
    models = {}
    for name, slot in lock["methods"].items():
        for best in slot["best"].values():
            key = name, best["file"]["sha256"]
            if key not in models:
                models[key] = restore(name, best)
    tables = defaultdict(list)
    files = []
    controls = {(r["reference"], r["date"], int(r["seed"])): float(r["final_inflow_mae"]) for r in req["controls"]}
    completed = 0
    for split in SIDES:
        blocks = [b for b in ds["blocks"] if b["split"] == split]
        buckets = defaultdict(list)
        outcomes = defaultdict(list)
        truth = []
        for block in blocks:
            if stopped(req):
                raise InterruptedError("STOP")
            progress(req, split=split, seed=block["seed"], date=block["date"], completed=completed,
                     total=len(ds["blocks"]))
            checked(block["file"])
            x = load(block)
            truth.append(x["production"])
            day = {}
            for method, purpose, route, prob in decisions(lock, models, x):
                key = method, purpose
                piece = statistics(x, route, prob, lock["constants"]["gap_q75"])
                buckets[key].append(piece)
                if prob is not None:
                    outcomes[key].append(prob[:, 1].copy())
                if method in METHODS:
                    day[method+"_"+purpose+"_probability"] = prob
                    day[method+"_"+purpose+"_route"] = route
            if day:
                files.append(dict(block=tag(block), file=arrays(folder/"decisions"/(tag(block)+".npz"), day)))
            completed += 1
        labels = np.concatenate(truth)
        scores = {k: np.concatenate(v) for k, v in outcomes.items()}
        groupings = [("daily", [i]) for i in range(len(blocks))]
        groupings += [("seed", [i for i, b in enumerate(blocks) if b["seed"] == seed])
                      for seed in sorted({b["seed"] for b in blocks})]
        groupings += [("date", [i for i, b in enumerate(blocks) if b["date"] == date])
                      for date in sorted({b["date"] for b in blocks})]
        groupings.append(("pooled", list(range(len(blocks)))))
        for scope, indices in groupings:
            first = blocks[indices[0]]
            meta = dict(key=req["key"], split=split, scope=scope,
                        date=first["date"] if scope in ("date", "daily") else "",
                        seed=first["seed"] if scope in ("seed", "daily") else "")
            refs = {}
            if split != "train":
                for refname in ("Base", "random"):
                    refs[refname] = np.mean([controls[refname, blocks[i]["date"], blocks[i]["seed"]] for i in indices])
            rows = []
            for key, parts in buckets.items():
                require(len(parts) == len(blocks), "daily decision coverage")
                row, confusions = combine([parts[i] for i in indices])
                spec = dict(**meta, method=key[0], snapshot=key[1])
                if key in scores and scope in ("pooled", "daily"):
                    sl = slice(indices[0]*SIZE, (indices[-1]+1)*SIZE)
                    row["production_auc"] = auc(scores[key][sl], labels[sl])
                if scope == "pooled":
                    days = [r for r in tables["metrics_by_day_seed"] if r["split"] == split and
                            r["method"] == key[0] and r["snapshot"] == key[1] and r["scope"] == "date"]
                    for field in ("inflow_mae", "inflow_rmse", "inflow_wape", "balanced_accuracy"):
                        if all(r.get(field) is not None for r in days):
                            row["day_macro_"+field] = np.mean([r[field] for r in days])
                    if split == "validation" and key[0] in METHODS and key[1].startswith("best_"):
                        expected = lock["methods"][key[0]]["best"][key[1]]["validation"]
                        for field in ("inflow_mae", "accuracy", "balanced_accuracy"):
                            if expected[field] is not None:
                                require(np.isclose(row[field], expected[field], atol=1e-5, rtol=1e-5),
                                        f"snapshot replay {key} {field}")
                rows.append(dict(**spec, **row))
                tables["confusion_matrices"].extend(dict(**spec, **c) for c in confusions)
            comparisons(rows, refs)
            tables["classifier_metrics" if scope == "pooled" else "metrics_by_day_seed"].extend(rows)
            tables["route_regret"].extend(r for r in rows if "regret" in r)
    require(len(files) == (65 if any(v["status"] != "blocked" for v in lock["methods"].values()) else 0),
            "probability coverage")
    checked(req["selection"])
    write(folder/"decision_manifest.json", dict(dataset_sha=lock["dataset_sha"], lock=req["selection"], files=files))
    for name, rows in tables.items():
        table(folder/(name+".csv"), rows)
