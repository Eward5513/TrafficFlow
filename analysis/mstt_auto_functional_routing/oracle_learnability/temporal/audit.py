"""CPU-only audits on an immutable object/split scoring receipt."""
from collections import defaultdict

import numpy as np

from ..cost_sensitive.evaluate import day_stats, groups, pool, ratio
from ..frozen.store import checked, progress, tag
from ..full_representation.evaluate import by_group, historical
from ..protocol import SIZE, STATES, read, records, require, table, write
from .cache import candidates, verified_arrays
from .design import boundary, MAE, review4

PAIRS = [("F16", "M16"), ("F64", "M64"), ("M64", "M16"), ("F64", "F16"),
         ("F64-MAE", "F64"), ("T-MAE", "F64-MAE"), ("T-CE", "F64"), ("T-MAE", "T-CE")]


def decisions(x, saved, lock):
    for m in lock["methods"]:
        prefix = m+"_"+MAE+"_"
        route, p = saved[prefix+"route"], saved[prefix+"probability"]
        require(np.array_equal(route, saved[prefix+"logits"].argmax(1)) and np.allclose(p.sum(1), 1), m)
        yield m, route, p
    for m, i in (("force0", 0), ("force1", 1), ("fixed", lock["constants"]["fixed"])):
        yield m, np.full(SIZE, i, np.uint8), None
    for m, field in (("router", "route"), ("fixed_bit", "fixed"), ("oracle_task", "exact"),
                     ("oracle_inflow", "inflow")):
        yield m, x[field], None
    yield "blend", lock["constants"]["blend"], None


def part(x, route, p, constants):
    sums, conf = day_stats(x, route, p, constants)
    sums["state_den"] = np.abs(x["y"]).sum(0, dtype=float)
    if conf:
        loss = x["loss"].astype(float)
        gap = np.abs(loss[:, 1]-loss[:, 0])
        cost = gap*(route != x["exact"])
        selected = loss[np.arange(SIZE), route]
        oracle = loss.min(1)
        require(np.allclose(selected, oracle+cost, rtol=1e-12, atol=1e-12), "task regret identity")
        cuts = constants["task_cuts"]
        bins = np.searchsorted(cuts, gap)
        for k, weights in (("count", None), ("cost", cost), ("wrong", route != x["exact"]), ("gap", gap)):
            sums["task_bin_"+k] = np.bincount(bins, weights=weights, minlength=len(cuts)+1)
        sums.update(task_min=oracle.sum(), task_cost=cost.sum(), task_selected=selected.sum())
        for k in ("inflow_tie", "inflow_near", "task_tie", "task_near"):
            sums[k] = int(x[k].sum())
    return sums, conf


def aggregate(parts, lock, meta, tables):
    r, matrices = pool(parts, lock["constants"], meta, tables)
    def total(k):
        return sum(p[0][k] for p in parts)

    for k, den in zip(STATES, total("state_den"), strict=True):
        for prefix in ("", "raw_"):
            r[prefix+k+"_wape"] = ratio(100*r[prefix+k+"_mae"]*r["rows"], den)
    if matrices:
        n = r["rows"]
        r.update(task_oracle=total("task_min")/n, task_regret=total("task_cost")/n,
                 task_selected=total("task_selected")/n, route0=1-r["route1"])
        require(len(matrices) == 9 and abs(r["task_selected"]-r["task_oracle"]-r["task_regret"]) < 1e-10
                and np.isclose(r["objective"], r["task_selected"], atol=1e-5, rtol=1e-5), "objective replay")
        for k in ("inflow_tie", "inflow_near", "task_tie", "task_near"):
            r[k] = total(k)
        cuts = lock["constants"]["task_cuts"]
        count, cost, wrong, gap = [total("task_bin_"+k) for k in ("count", "cost", "wrong", "gap")]
        require(count.sum() == n and abs(cost.sum()/n-r["task_regret"]) < 1e-10, "task gap bins")
        r["task_high_contribution"] = cost[-1]/n
        for j, support in enumerate(count):
            tables["task_gap_cost_bins"].append(dict(**meta, bin=j, support=support, rows=n,
                lower_exclusive=cuts[j-1] if j else None, upper_inclusive=cuts[j] if j < len(cuts) else None,
                wrong=wrong[j], error_rate=ratio(wrong[j], support), gap_sum=gap[j],
                weighted_error=ratio(cost[j], gap[j]), regret_sum=cost[j], contribution=cost[j]/n))
        for matrix in matrices:
            tables["confusion_matrices"].append(dict(**meta, **matrix))
            if matrix["subset"] == "all":
                r.update({matrix["target"]+"_"+k: v for k, v in matrix.items() if k not in ("target", "subset")})
    return r


def comparisons(rows, meta, index, lock, tables):
    fixed = rows["fixed"]["inflow_mae"]
    space = fixed-rows["oracle_inflow"]["inflow_mae"]
    old = ["P_CE", "FULL_I_CE"]
    if meta["split"] != "train":
        old.extend(["Base", "random"])
    prefix = tuple(str(meta[k]) for k in ("split", "scope", "date", "seed"))
    refs = {name: index[(*prefix, name)] for name in old}
    require(all(int(r["rows"]) == rows["router"]["rows"] for r in refs.values()), "unpaired history")
    pairs = list(PAIRS)
    for m, r in rows.items():
        if "regret" in r:
            same = r["route0"]*rows["force0"]["inflow_mae"]+r["route1"]*rows["force1"]["inflow_mae"]
            task_same = r["route0"]*rows["force0"]["task_selected"]+r["route1"]*rows["force1"]["task_selected"]
            task_fixed = rows["fixed"]["task_selected"]
            task_space = task_fixed-r["task_oracle"]
            r.update(task_gain_over_same_mix=task_same-r["task_selected"],
                     task_recovery=ratio(task_fixed-r["task_selected"], task_space) if task_space > 1e-10 else None)
            r.update(gain_over_same_mix=same-r["inflow_mae"], space=space,
                     recovery=ratio(fixed-r["inflow_mae"], space) if space > 1e-10 else None,
                     low_gain=fixed-r["inflow_mae"]-r["high_gain"])
        if m in lock["methods"]:
            pairs.extend((m, name) for name in [*old, *[k for k in rows if k not in lock["methods"]]])
    for left, right in pairs:
        if left not in rows or right not in rows and right not in refs:
            continue
        a, b = rows[left], rows.get(right, refs.get(right))
        pair = dict(**meta, method=left, baseline=right, rows=a["rows"], baseline_mae=float(b["inflow_mae"]))
        for name in ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae",
                     "overall_mae", "raw_mae", "objective", "regret", "high_contribution",
                     "production_balanced_accuracy", "inflow_balanced_accuracy", "route1"):
            if a.get(name) is not None and b.get(name) not in ("", None):
                pair["delta_"+name] = a[name]-float(b[name])
        a["vs_"+right] = pair["delta_inflow_mae"]
        tables["paired_comparisons"].append(pair)
    if meta["scope"] == "pooled" and meta["split"] == "test":
        winner = min(("force0", "force1"), key=lambda k: rows[k]["inflow_mae"])
        tables["posthoc_fixed"].append(dict(**meta, diagnostic_only=winner, inflow_mae=rows[winner]["inflow_mae"],
                                            validation_choice=lock["constants"]["fixed"]))


def audit(req, folder):
    doc = read(checked(req["inputs"]["decisions"]))
    lock = read(checked(doc["selection"]))
    view = read(checked(lock["dataset"]))
    cache = read(checked(doc["cache"]))
    key, split = lock["key"], doc["split"]
    index = historical(view)
    for file in ("classifier_metrics", "metrics_by_day_seed"):
        for r in records(review4()/(file+".csv")):
            if r["key"] == key and r["method"] == "FULL_I_CE" and r["snapshot"] == MAE:
                index[r["split"], r["scope"], r["date"], r["seed"], r["method"]] = r
    blocks = [b for b in view["blocks"] if b["split"] == split]
    cached = {row["block"]: row for row in cache["blocks"]}
    parts, strata, tables = defaultdict(list), defaultdict(dict), defaultdict(list)
    for i, (b, entry) in enumerate(zip(blocks, doc["files"], strict=True)):
        boundary(req)
        progress(req, phase="audit", block=tag(b), completed=i)
        row = cached[tag(b)]
        require(entry["block"] == tag(b) and entry["candidate_sha"] == row["file"]["sha256"]
                and entry["sequence_sha"] == row["sequence_sha"] and entry["target_sha"] == b["target_sha"],
                "decision pairing")
        x = candidates(row, b)
        saved = verified_arrays(entry["file"])
        require(all(np.array_equal(x[k], saved[k]) for k in ("error", "delta", "inflow")), "threshold panel")
        for m, route, p in decisions(x, saved, lock):
            parts[m].append(part(x, route, p, lock["constants"]))
            if m in lock["methods"]:
                by_group(strata[m], x, b, lock, route)
                if m.startswith("F"):
                    effects = entry["interventions"][m]
                    require([v["slot"] for v in effects] == list(range(12)), "intervention coverage")
                    baseline = parts[m][-1][0]["absolute"][0]/SIZE
                    for effect in effects:
                        require(abs(effect["base_mae"]-baseline) < 1e-10, "intervention baseline")
                        tables["temporal_intervention"].append(dict(key=key, split=split, date=b["date"],
                                                               seed=b["seed"], method=m, **effect))
    for m, data in strata.items():
        for field, sums in data.items():
            require(sums[0].sum() == SIZE*len(blocks), field)
            for j, (n, sent, y, e, gain, high, high_gain) in enumerate(sums.T):
                if n:
                    tables["conditional"].append(dict(key=key, split=split, method=m, snapshot=MAE,
                        field=field, group=view["nodes"][j] if field == "road" else j, support=int(n),
                        route1=sent/n, winner1=y/n, mae=e/n, gain_vs_fixed=gain/n,
                        high_support=int(high), high_gain_contribution=high_gain/n))
    for scope, ids in groups(blocks):
        boundary(req)
        meta = dict(key=key, split=split, scope=scope, date=blocks[ids[0]]["date"] if scope in ("daily", "date") else "",
                    seed=blocks[ids[0]]["seed"] if scope in ("daily", "seed") else "")
        rows = {}
        for m, daily in parts.items():
            spec = dict(**meta, method=m, snapshot=MAE if m in lock["methods"] else "control")
            r = aggregate([daily[i] for i in ids], lock, spec, tables)
            require(r["rows"] == SIZE*len(ids), "scope support")
            if m in lock["methods"] and scope == "pooled" and split == "validation":
                best = read(checked(lock["methods"][m]))["best"][MAE]
                require(abs(best["validation"]["inflow_mae"]-r["inflow_mae"]) < 1e-10,
                        f"validation replay {m}")
            rows[m] = dict(**spec, **r)
        comparisons(rows, meta, index, lock, tables)
        tables["classifier_metrics" if scope == "pooled" else "metrics_by_day_seed"].extend(rows.values())
    for name, data in tables.items():
        table(folder/(name+".csv"), data)


def threshold(req, folder):
    from ..cost_sensitive.threshold import measure, scan
    from ..full_representation.threshold import panel

    inp = req["inputs"]
    val = read(checked(inp["validation"]))
    lock = read(checked(val["selection"]))
    methods = list(lock["methods"])
    data = panel(req, val["files"], methods, "validation")
    rules = {}
    for m in methods:
        boundary(req)
        rules[m] = scan(data[m], data["delta"], data["inflow"])
    rows = measure(data, rules, "validation", req["key"])
    del data
    path = folder/"threshold_lock.json"
    write(path, dict(selection=val["selection"], methods=methods, thresholds=rules, validation=rows))
    locked = read(path)["thresholds"]
    test = read(checked(inp["test"]))
    require(locked == rules and val["selection"] == test["selection"], "threshold identity")
    data = panel(req, test["files"], methods, "test")
    rows.extend(measure(data, locked, "test", req["key"]))
    base = {(r["split"], r["method"]): r for side in ("validation", "test")
            for r in records(checked(inp[side+"_metrics"])) if r["snapshot"] == MAE}
    for r in rows:
        if r["purpose"] == "default":
            old = base[r["split"], r["method"]]
            require(abs(r["inflow_mae"]-float(old["inflow_mae"])) < 1e-10 and all(
                    r[f] == int(old["inflow_"+f]) for f in ("n00", "n01", "n10", "n11")), "threshold replay")
    table(folder/"threshold_metrics.csv", rows)
