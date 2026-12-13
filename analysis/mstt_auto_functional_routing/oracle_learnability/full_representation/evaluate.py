"""Hard decisions and paired comparisons after the all-object selection barrier."""
from collections import defaultdict

import numpy as np
import torch

from MSTT.model.input_router import InputRouter
from ..cost_sensitive.evaluate import day_stats, groups, pool, probability_metrics, ratio
from ..frozen.store import SIDES, arrays, checked, progress, stopped, tag
from ..protocol import N, SIZE, read, records, require, table, write
from ..samples import array_sha
from .design import MAE, review
from .inference import Batches, predict
from .source import context, prefetch

BASELINES = ("fixed", "router", "I_CE", "I_GAP_CE", "P_CE", "blend",
             "force0", "force1", "oracle_inflow", "oracle_task")


def historical(view):
    index = {}
    for file in ("classifier_metrics", "metrics_by_day_seed"):
        for r in records(review()/(file+".csv")):
            if r["key"] != view["key"] or r["snapshot"] not in (MAE, "original", "control", "historical"):
                continue
            if r["method"] not in (*BASELINES, "Base", "random"):
                continue
            if r["snapshot"] != "historical":
                require(r["dataset_sha"] == view["dataset_sha"] and r["checkpoint_sha"] == view["checkpoint_sha"],
                        "paired historical rows")
            key = (r["split"], r["scope"], r["date"], r["seed"], r["method"])
            require(key not in index, key)
            index[key] = r
    return index


def conditions(x, b, lock):
    row = np.arange(SIZE)
    tod = row//N+11
    yield "TOD", tod
    yield "hour", tod//12
    yield "day_type", np.full(SIZE, b["daytype"])
    yield "road", row % N
    for j, name in enumerate(("inflow", "speed", "count")):
        yield "observed_"+name, np.searchsorted(lock["observed_cuts"][name], x["x"][:, j])


def by_group(dest, x, b, lock, route):
    e = x["error"][np.arange(SIZE), route]
    fixed = x["error"][:, lock["constants"]["fixed"]]
    high = np.abs(x["delta"]) > lock["constants"]["gap_q75"]
    for field, ids in conditions(x, b, lock):
        width = {"TOD": 288, "hour": 24, "day_type": 2, "road": N}.get(field, 4)
        sums = np.stack([np.bincount(ids, weights=w, minlength=width)
                         for w in (None, route, x["inflow"], e, fixed-e, high, high*(fixed-e))])
        if field not in dest:
            dest[field] = np.zeros_like(sums)
        dest[field] += sums


def compare(r, spec, index):
    prefix = tuple(str(spec[k]) for k in ("split", "scope", "date", "seed"))
    controls = BASELINES if spec["split"] == "train" else (*BASELINES, "Base", "random")
    for name in controls:
        ref = index[(*prefix, name)]
        require(int(ref["rows"]) == r["rows"], "unpaired support")
        base = float(ref["inflow_mae"])
        r["baseline_"+name] = base
        r["vs_"+name] = r["inflow_mae"]-base
        if ref["high_contribution"]:
            r["high_vs_"+name] = r["high_contribution"]-float(ref["high_contribution"])
    space = r["baseline_fixed"]-r["oracle_mae"]
    require(abs(r["baseline_oracle_inflow"]-r["oracle_mae"]) < 1e-10, "oracle alignment")
    # Expected MAE if a random assignment used exactly this expert mix.
    marginal = (1-r["route1"])*r["baseline_force0"]+r["route1"]*r["baseline_force1"]
    r.update(space=space, recovery=ratio(-r["vs_fixed"], space),
             low_gain=-r["vs_fixed"]-r["high_gain"], route0=1-r["route1"],
             gain_over_same_mix=marginal-r["inflow_mae"])
    if "Base" in controls:
        r["required_TimeE"] = ratio(r["baseline_fixed"]-r["baseline_Base"], space)


def summarize(tables, blocks, parts, scores, labels, lock, index, req):
    split = blocks[0]["split"]
    for scope, ids in groups(blocks):
        if stopped(req):
            raise InterruptedError("STOP")
        meta = dict(key=req["key"], split=split, scope=scope,
                    date=blocks[ids[0]]["date"] if scope in ("daily", "date") else "",
                    seed=blocks[ids[0]]["seed"] if scope in ("daily", "seed") else "")
        truth = {k: np.concatenate([v[i] for i in ids]) for k, v in labels.items()}
        for (m, snap), daily in parts.items():
            best = lock["methods"][m]["best"][snap]
            spec = dict(**meta, method=m, snapshot=snap, best_epoch=best["step"],
                        epochs=lock["methods"][m]["step"], deployed=m == lock["deployment"] and snap == MAE)
            r, conf = pool([daily[i] for i in ids], lock["constants"], spec, tables)
            require(r["rows"] == len(ids)*SIZE and len(conf) == 9, "metric coverage")
            p = np.concatenate([scores[m, snap][i] for i in ids])
            probability_metrics(p, truth, conf)
            for c in conf:
                c.update(precision0=ratio(c["n00"], c["n00"]+c["n10"]),
                         precision1=ratio(c["n11"], c["n01"]+c["n11"]))
                tables["confusion_matrices"].append(dict(**spec, **c))
                if c["subset"] == "all":
                    r.update({c["target"]+"_"+k: v for k, v in c.items()
                              if k not in ("subset", "target", "calibration")})
            for f in ("inflow_tie", "inflow_near", "task_tie", "task_near"):
                r[f] = truth[f].sum()
            if scope == "pooled" and split == "validation":
                expected = best["validation"]
                require(abs(r["inflow_mae"]-expected["inflow_mae"]) < 1e-10 and all(
                    r["inflow_"+k] == expected["inflow"][k] and r["production_"+k] == expected["production"][k]
                    for k in ("n00", "n01", "n10", "n11")), "snapshot replay")
            # The inherited unprefixed classification fields use production. Keep explicit names only.
            for k in ("accuracy", "balanced_accuracy", "recall0", "recall1", "ce", "support", "support0",
                      "support1", "n00", "n01", "n10", "n11"):
                r.pop(k)
            compare(r, spec, index)
            name = "classifier_metrics" if scope == "pooled" else "metrics_by_day_seed"
            tables[name].append(dict(**spec, **r))
            if scope == "pooled":
                cuts = np.unique(np.quantile(p, np.arange(1, 10)/10))
                bin_id = np.searchsorted(cuts, p)
                for i in range(len(cuts)+1):
                    mask = bin_id == i
                    d = truth["delta"][mask]
                    tables["score_gap_bins"].append(dict(**spec, bin=i, support=len(d),
                        lower_exclusive=cuts[i-1] if i else None, upper_inclusive=cuts[i] if i < len(cuts) else None,
                        winner1=truth["inflow"][mask].mean() if len(d) else None,
                        mean_gap=np.abs(d).mean() if len(d) else None, mean_delta=d.mean() if len(d) else None))


def evaluate(req, folder):
    inp = req["inputs"]
    require(read(checked(inp["barrier"]))[req["key"]] == inp["selection"], "global selection barrier")
    lock = read(checked(inp["selection"]))
    view = read(checked(inp["dataset"]))
    require(view["key"] == lock["key"] == req["key"] and view["dataset_sha"] == lock["dataset_sha"]
            and lock["fit_blocks"] == list(map(tag, view["blocks"][:40])), "dataset lock")
    models = {}
    for method, slot in lock["methods"].items():
        for snap, best in slot["best"].items():
            model = InputRouter()
            model.load_state_dict(torch.load(checked(best["file"]), map_location="cpu", weights_only=True), strict=True)
            models[method, snap] = model.to("cuda:0").eval()
    require(models, "no eligible snapshot")
    index = historical(view)
    ctx, batches = context(view), Batches()
    files, tables = [], defaultdict(list)
    for split in SIDES:
        blocks = [b for b in view["blocks"] if b["split"] == split]
        parts, scores, labels, strata = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(dict)
        for b, (sequence, x) in zip(blocks, prefetch(req, view, ctx, blocks), strict=True):
            if stopped(req):
                raise InterruptedError("STOP")
            progress(req, phase="predict", split=split, completed=len(files), block=tag(b))
            data = dict(x=sequence, kinds=np.array([b["daytype"]]))
            for k in ("production", "exact", "inflow", "task_tie", "inflow_tie", "task_near", "inflow_near", "delta"):
                labels[k].append(x[k])
            save = dict(inflow=x["inflow"], error=x["error"], delta=x["delta"])
            for (m, snap), model in models.items():
                logits, p, route = predict(model, data, batches)
                prefix = m+"_"+snap+"_"
                save.update({prefix+"logits": logits, prefix+"probability": p, prefix+"route": route})
                parts[m, snap].append(day_stats(x, route, p, lock["constants"]))
                scores[m, snap].append(p[:, 1].copy())
                if split != "train":
                    by_group(strata[m, snap], x, b, lock, route)
            files.append(dict(block=tag(b), sequence_sha=array_sha(sequence), target_sha=b["target_sha"],
                              candidate_sha=b["file"]["sha256"],
                              file=arrays(folder/"decisions"/(tag(b)+".npz"), save)))
        progress(req, phase="aggregate", split=split)
        summarize(tables, blocks, parts, scores, labels, lock, index, req)
        for (m, snap), data in strata.items():
            for field, sums in data.items():
                require(sums[0].sum() == SIZE*len(blocks), field)
                for j, (n, sent, y, e, gain, high, high_gain) in enumerate(sums.T):
                    if n:
                        tables["conditional"].append(dict(key=req["key"], split=split, method=m, snapshot=snap,
                            field=field, group=view["nodes"][j] if field == "road" else j, support=int(n),
                            route1=sent/n, winner1=y/n, mae=e/n, gain_vs_fixed=gain/n,
                            high_support=int(high), high_gain_contribution=high_gain/n))
    require(len(files) == 65, "daily decisions")
    write(folder/"decision_manifest.json", dict(selection=inp["selection"], dataset_sha=view["dataset_sha"],
                                                barrier=inp["barrier"], files=files))
    for name, rows in tables.items():
        table(folder/(name+".csv"), rows)
