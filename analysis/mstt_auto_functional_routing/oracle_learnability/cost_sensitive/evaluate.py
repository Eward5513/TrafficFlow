"""One pass over each sealed day, full hard-route evaluation, no backbone."""
from collections import defaultdict
import json

import numpy as np
import torch

from ..frozen.classifiers import restore
from ..frozen.evaluate import combine, statistics
from ..frozen.store import SIDES, arrays, checked, load, progress, stopped, tag
from ..protocol import SIZE, STATES, digest, read, records, require, table, write
from .design import MAE, REFERENCE, archive
from .source import validated


def ratio(a, b):
    return a/b if b > 0 else None


@torch.inference_mode()
def hard_mlp(model, features):
    prob = np.empty((SIZE, 2), dtype=np.float64)
    route = np.empty(SIZE, dtype=np.uint8)
    for start in range(0, SIZE, 65536):
        sl = slice(start, start+65536)
        logits = model(torch.from_numpy(features[sl]))
        require(torch.isfinite(logits).all().item(), "nonfinite logits")
        route[sl] = logits.argmax(1).numpy()
        prob[sl] = logits.double().softmax(1).numpy()
    return prob, route


def predict(x, lock, models, historical):
    const = lock["constants"]
    logits = x["logits"].astype(float)
    exp = np.exp(logits-logits.max(1, keepdims=True))
    yield "router", "original", x["route"], exp/exp.sum(1, keepdims=True)
    for m in ("majority", "inflow_majority", "fixed", "force0", "force1"):
        bit = int(m[-1]) if m.startswith("force") else const[m]
        yield m, "control", np.full(SIZE, bit, np.uint8), None
    for m, field in (("fixed_bit", "fixed"), ("oracle_inflow", "inflow"), ("oracle_task", "exact")):
        yield m, "control", x[field], None
    yield "blend", "control", const["blend"], None
    for m, slot in lock["methods"].items():
        if slot["status"] == "degenerate_target":
            yield m, "constant", np.full(SIZE, slot["constant"], np.uint8), None
        cache = {}
        for snap, best in slot["best"].items():
            if m == REFERENCE and historical:
                prefix = "mlp96_"+snap
                p = historical[prefix+"_probability"]
                route = historical[prefix+"_route"]
            else:
                h = best["file"]["sha256"]
                if h not in cache:
                    cache[h] = hard_mlp(models[h], x["mean96"])
                p, route = cache[h]
            require(p.shape == (SIZE, 2) and p.dtype == np.float64 and np.isfinite(p).all()
                    and (p >= 0).all() and np.allclose(p.sum(1), 1., atol=1e-12, rtol=1e-12)
                    and np.array_equal(route, p.argmax(1)), "snapshot probabilities")
            yield m, snap, route, p


def day_stats(x, route, p, constants):
    sums, conf = statistics(x, route, p, constants["gap_q75"])
    hard = isinstance(route, np.ndarray)
    for name in ("final", "raw"):
        v = x[name]
        pred = (v[np.arange(SIZE), route].astype(float) if hard else
                (1-route)*v[:, 0].astype(float)+route*v[:, 1].astype(float))
        residual = np.abs(pred[:, 3]-pred[:, 2]-pred[:, 0]+pred[:, 1])
        sums[name+"_residual"] = residual.sum()
        sums[name+"_peak"] = residual.max()
        sums[name+"_negative"] = (pred < 0).sum()
        if name == "raw":
            sums["raw_absolute"] = np.abs(pred-x["y"]).sum(0)
    if hard:
        gap = np.abs(x["delta"])
        wrong = route != x["inflow"]
        regret = gap*wrong
        fixed = x["error"][:, constants["fixed"]]
        gain = fixed-x["error"][np.arange(SIZE), route]
        cuts = constants["cuts"]
        ids = np.searchsorted(cuts, gap, side="left")
        for field, weights in (("count", None), ("error", wrong), ("cost", regret), ("gain", gain), ("gap", gap)):
            sums["bin_"+field] = np.bincount(ids, weights=weights, minlength=len(cuts)+1)
        sums["high_gain"] = gain[gap > constants["gap_q75"]].sum()
        sums["task_correct_inflow_wrong"] = ((route == x["production"]) & wrong).sum()
        if p is not None:
            expected = gap*p[np.arange(SIZE), 1-x["inflow"]]
            require(np.allclose(expected+x["error"].min(1), (p*x["error"]).sum(1),
                                rtol=1e-10, atol=1e-10), "expected regret")
            sums["expected"] = expected.sum()
    return sums, conf


def pool(parts, constants, spec, tables):
    r, matrices = combine(parts)
    n = r["rows"]
    def total(name):
        return sum(p[0][name] for p in parts)
    raw = total("raw_absolute")/n
    r.update({"raw_"+k+"_mae": v for k, v in zip(STATES, raw)})
    r.update(raw_mae=raw.mean(), objective=r["overall_mae"]+.5*raw.mean(),
             inflow_wape_denominator=total("denominator"))
    for name in ("final", "raw"):
        r[name+"_conservation_mae"] = total(name+"_residual")/n
        r[name+"_conservation_max"] = max(p[0][name+"_peak"] for p in parts)
        r[name+"_negative_rate"] = total(name+"_negative")/(4*n)
    if "regret" in r:
        r.update(high_contribution=total("high_cost")/n, high_gain=total("high_gain")/n,
                 task_correct_inflow_wrong=total("task_correct_inflow_wrong"),
                 task_incorrect_regret=r["regret"]-r["task_correct_regret"], gap_sum=total("gap"))
        if "expected" in parts[0][0]:
            r.update(expected_regret=total("expected")/n, expected_error=(total("expected")+total("oracle"))/n)
        count, wrong, cost, gain, gap = [total("bin_"+a) for a in ("count", "error", "cost", "gain", "gap")]
        require(count.sum() == n and np.isclose(cost.sum()/n, r["regret"], atol=1e-10, rtol=1e-10)
                and np.isclose(r["regret"]+r["oracle_mae"], r["inflow_mae"], atol=1e-10, rtol=1e-10),
                "cost decomposition")
        cuts = constants["cuts"]
        for j, support in enumerate(count):
            tables["gap_cost_bins"].append(dict(**spec, bin=j, bins=len(count), high=j == len(cuts),
                lower_exclusive=cuts[j-1] if j else None, upper_inclusive=cuts[j] if j < len(cuts) else None,
                support=support, rows=n, wrong=wrong[j], error_rate=ratio(wrong[j], support), gap_sum=gap[j],
                weighted_error=ratio(cost[j], gap[j]), regret_sum=cost[j], conditional_regret=ratio(cost[j], support),
                contribution=cost[j]/n, gain_vs_fixed=ratio(gain[j], support), gain_contribution=gain[j]/n))
    require(all(v is None or np.isfinite(v) for v in r.values()), "nonfinite physical score")
    return r, matrices


def probability_metrics(score, labels, matrices):
    # One stable ordering per scope and snapshot. Filtering preserves all tied groups.
    order = np.argsort(score, kind="stable")
    for row in matrices:
        target, subset = row["target"], row["subset"]
        prefix = "inflow" if target == "inflow" else "task"
        indices = order if subset == "all" else order[~labels[prefix+("_near" if subset == "non_near" else "_tie")][order]]
        p, y = score[indices], labels[target][indices]
        n = len(y)
        require(n == row["support"] and y.sum() == row["support1"], "score coverage")
        if not n:
            continue
        n1, n0 = row["support1"], row["support0"]
        if n0 and n1:
            edge = np.r_[0, np.flatnonzero(p[1:] != p[:-1])+1, n]
            positives = np.add.reduceat(y, edge[:-1], dtype=np.int64)
            ranks = (edge[1:]+edge[:-1]+1)*.5
            row["auc"] = (float(ranks @ positives)-n1*(n1+1)/2)/(n0*n1)
        row["brier"] = np.mean((p-y)**2)
        for q in (.01, .1, .25, .5, .75, .9, .99):
            row[f"p1_q{int(q*100):02d}"] = p[int(round((n-1)*q))]
        ids = np.minimum((p*10).astype(np.int32), 9)
        counts = np.bincount(ids, minlength=10)
        pos = np.bincount(ids, weights=y, minlength=10)
        sums = np.bincount(ids, weights=p, minlength=10)
        row["calibration"] = json.dumps([[int(c), ratio(a, c), ratio(b, c)]
                                         for c, a, b in zip(counts, sums, pos)], allow_nan=False)


def groups(blocks):
    for i in range(len(blocks)):
        yield "daily", [i]
    for field in ("seed", "date"):
        for v in sorted({b[field] for b in blocks}):
            yield field, [i for i, b in enumerate(blocks) if b[field] == v]
    yield "pooled", list(range(len(blocks)))


def references(rows, controls):
    bases = {r["method"]: r["inflow_mae"] for r in rows if r["snapshot"] in (MAE, "original", "control", "constant")}
    bases.update(controls)
    for r in rows:
        for m in ("router", "fixed", "Base", "random", REFERENCE, "I_CE"):
            if m in bases:
                r["baseline_"+m] = bases[m]
                r["vs_"+m] = r["inflow_mae"]-bases[m]
        r["oracle_task_minus_inflow"] = bases["oracle_task"]-bases["oracle_inflow"]
        if "regret" in r:
            space = bases["fixed"]-bases["oracle_inflow"]
            r.update(space=space, recovery=ratio(-r["vs_fixed"], space),
                     required_2_1=ratio(bases["fixed"]-2.1, space),
                     required_TimeE=ratio(bases["fixed"]-bases["Base"], space) if "Base" in bases else None)


def describe(lock, method, snap, plan):
    slot = lock["methods"].get(method, {})
    return dict(method=method, snapshot=snap, origin=slot.get("origin", "control" if not slot else "v3"),
                target_definition=plan["targets"].get(method), scale=lock["constants"]["scale"],
                step=slot.get("best", {}).get(snap, {}).get("step"), status=slot.get("status", "control"),
                deployed=lock["deployment"] == method and snap == MAE,
                dataset_sha=lock["dataset_sha"], checkpoint_sha=lock["checkpoint_sha"])


def evaluate(req, folder):
    source = read(checked(req["dataset"]))
    ds, previous = source["dataset"], source["previous"]
    lock = read(checked(req["selection"]))
    require(lock["key"] == req["key"] == source["key"] and lock["plan_sha"] == digest(req["plan"])
            and lock["dataset_sha"] == digest(ds) and lock["checkpoint_sha"] == source["checkpoint_sha"]
            and lock["fit_blocks"] == [tag(b) for b in ds["blocks"] if b["split"] != "test"], "selection lock")
    barrier = read(checked(req["barrier"]))
    require(barrier[req["key"]] == req["selection"], "selection barrier")
    models = {}
    for m, slot in lock["methods"].items():
        if previous and m == REFERENCE:
            continue
        for best in slot["best"].values():
            h = best["file"]["sha256"]
            if h not in models:
                models[h] = restore("mlp96", best)
    historical = {(r["split"], r["snapshot"]): r for r in records(archive()/"classifier_metrics.csv")
                  if r["key"] == req["key"] and r["method"] == "mlp96"}
    controls = {(r["reference"], r["date"], int(r["seed"])): float(r["final_inflow_mae"]) for r in req["controls"]}
    tables, files = defaultdict(list), []
    for split in SIDES:
        blocks = [b for b in ds["blocks"] if b["split"] == split]
        parts, scores, labels = defaultdict(list), defaultdict(list), defaultdict(list)
        for b in blocks:
            if stopped(req):
                raise InterruptedError("STOP")
            progress(req, phase="predict", split=split, completed=len(files), total=65, block=tag(b))
            x = validated(b)
            for name in ("production", "exact", "inflow", "task_tie", "task_near", "inflow_tie", "inflow_near"):
                labels[name].append(x[name])
            old, save = {}, {}
            if previous:
                entry = previous["decisions"][len(files)]
                require(entry["block"] == tag(b), "historical decision order")
                checked(entry["file"])
                old = load(entry, ["mlp96_"+s+"_"+f for s in (MAE, "best_balanced_accuracy")
                                   for f in ("route", "probability")])
                for k, v in old.items():
                    require([list(v.shape), str(v.dtype)] == entry["file"]["arrays"][k], k)
            for m, snap, route, prob in predict(x, lock, models, old):
                parts[m, snap].append(day_stats(x, route, prob, lock["constants"]))
                if prob is not None:
                    scores[m, snap].append(prob[:, 1].copy())
                    if not (m == REFERENCE and previous):
                        save[m+"_"+snap+"_probability"] = prob
                        save[m+"_"+snap+"_route"] = route
            files.append(dict(block=tag(b), file=arrays(folder/"decisions"/(tag(b)+".npz"), save)))
            del x, old, save
        for scope, ids in groups(blocks):
            if stopped(req):
                raise InterruptedError("STOP")
            meta = dict(key=req["key"], split=split, scope=scope,
                        date=blocks[ids[0]]["date"] if scope in ("daily", "date") else "",
                        seed=blocks[ids[0]]["seed"] if scope in ("daily", "seed") else "")
            progress(req, phase="statistics", **meta)
            refs = {m: np.mean([controls[m, blocks[i]["date"], blocks[i]["seed"]] for i in ids])
                    for m in ("Base", "random")} if split != "train" else {}
            truth = {k: np.concatenate([v[i] for i in ids]) for k, v in labels.items()}
            rows = []
            for (m, snap), daily in parts.items():
                spec = dict(**meta, **describe(lock, m, snap, req["plan"]))
                r, conf = pool([daily[i] for i in ids], lock["constants"], spec, tables)
                require(r["rows"] == SIZE*len(ids) and len(conf) == (0 if m == "blend" else 9), "metric support")
                if (m, snap) in scores:
                    probability_metrics(np.concatenate([scores[m, snap][i] for i in ids]), truth, conf)
                for c in conf:
                    c.update(precision0=ratio(c["n00"], c["n00"]+c["n10"]),
                             precision1=ratio(c["n11"], c["n01"]+c["n11"]))
                    tables["confusion_matrices"].append(dict(**spec, **c))
                    if c["subset"] == "all":
                        r.update({c["target"]+"_"+k: v for k, v in c.items()
                                  if k not in ("subset", "target", "calibration")})
                if scope == "pooled" and snap.startswith("best_"):
                    if split == "validation":
                        expected = lock["methods"][m]["best"][snap]["validation"]
                        for field in ("inflow_mae", "accuracy", "balanced_accuracy"):
                            if expected[field] is not None:
                                require(np.isclose(r[field], expected[field], rtol=1e-10, atol=1e-10), (m, field))
                    if m == REFERENCE and previous:
                        expected = historical[split, snap]
                        for field in ("n00", "n01", "n10", "n11", "inflow_mae", "production_auc", "ce"):
                            require(np.isclose(r[field], float(expected[field]), atol=1e-10, rtol=1e-10),
                                    ("historical MLP replay", field))
                rows.append(dict(**spec, **r))
            references(rows, refs)
            name = "classifier_metrics" if scope == "pooled" else "metrics_by_day_seed"
            tables[name].extend(rows)
            tables["route_regret"].extend(r for r in rows if "regret" in r)
            for control, value in refs.items():
                tables[name].append(dict(**meta, method=control, snapshot="historical", rows=SIZE*len(ids),
                                         inflow_mae=value, origin="GPU4 daily MAE"))
    require(len(files) == 65, "decision coverage")
    checked(req["selection"])
    checked(req["barrier"])
    write(folder/"decision_manifest.json", dict(dataset_sha=lock["dataset_sha"], selection=req["selection"],
                                               historical=previous and previous["decisions"], files=files))
    for name, rows in tables.items():
        table(folder/(name+".csv"), rows)
