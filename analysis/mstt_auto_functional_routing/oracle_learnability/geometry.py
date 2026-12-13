"""Full-population residual geometry and fit-day-only counterfactual controls."""
from itertools import combinations

import numpy as np

from .protocol import DAYS, GRID, N, SEEDS, SIZE, STATES, VAL, W, folds, require
from .samples import evaluate, join, labels, load, near, permute, pick


def calibrate(cache, base, days):
    require(set(days) <= set(VAL), "control leakage")
    pieces = []
    for day in days:
        for seed in SEEDS:
            x = load(cache, day, seed)
            p = x["final"][:, :, 0].astype(float)
            piece = dict(p=p, y=x["y"][:, 0].copy(), loss=x["loss"].copy(), fixed=x["fixed"].copy())
            if base:
                piece["b"] = load(base, day, seed)["final"][:, 0].copy()
            pieces.append(piece)
    v = join(pieces)
    del pieces
    p, y = v["p"], v["y"]
    e = np.abs(p-y[:, None])
    d = e[:, 1]-e[:, 0]
    m = p.mean(1)
    scores = [np.abs(p[:, 0]*(1-a)+p[:, 1]*a-y).mean() for a in GRID]
    result = dict(fit=days, majority=int(np.where(d == 0, v["fixed"], d < 0).mean() > .5),
                  fixed=int(d.mean() < 0), fixed_task=int(v["loss"].mean(0, dtype=float).argmin()),
                  blend=GRID[int(np.argmin(scores))], grid_mae=scores,
                  median_m=float(np.median(np.abs(y-m))), spacing=float(np.abs(p[:, 1]-p[:, 0]).mean()/2))
    if base:
        result["median_b"] = float(np.median(np.abs(y-v["b"].astype(float))))
    return result


def controls(x, day, cal, base):
    z = labels(x)
    r = dict(actual=x["route"], fixed_bit=x["fixed"], permuted=permute(x["route"], day),
             oracle_task=z["task"], oracle_inflow=z["inflow"], mean=.5, blend=cal["blend"])
    for k in ("majority", "fixed", "fixed_task"):
        r[k] = np.full(SIZE, cal[k], np.uint8)
    r.update(force_0=np.zeros(SIZE, np.uint8), force_1=np.ones(SIZE, np.uint8))
    if base is not None:
        r["Base"] = base
    return r


def offsets(tables, row, x, base, cal):
    p = x["final"][:, :, 0].astype(float)
    y = x["y"][:, 0]
    m, s = p.mean(1), np.abs(p[:, 1]-p[:, 0])/2
    oracle = np.abs(np.abs(y-m)-s)
    fixed = np.abs(p[:, cal["fixed"]]-y).mean()
    require(np.allclose(oracle, np.abs(p-y[:, None]).min(1), atol=1e-10, rtol=1e-10), "offset identity")
    centers = {"m": m}
    if base is not None:
        centers["b"] = base["final"][:, 0].astype(float)
    for name, center in centers.items():
        residual = np.abs(y-center)
        for rule, a in (("median", cal["median_"+name]), ("matched", cal["spacing"]), ("expert_spacing", s)):
            control = np.abs(residual-a).mean()
            tables["oracle_offset_controls"].append(dict(
                **row, center=name, rule=rule, support=len(y), mean_a=np.mean(a), center_mae=residual.mean(),
                control_oracle=control, real_oracle=oracle.mean(), control_minus_real=control-oracle.mean(),
                fixed_mae=fixed, fixed_to_mid=fixed-np.abs(y-m).mean(),
                mid_to_oracle=np.abs(y-m).mean()-oracle.mean(), offset_gain=residual.mean()-control,
                fraction_of_fixed_space=(fixed-control)/(fixed-oracle.mean()) if fixed > oracle.mean() else None))


def quantiles(x):
    return dict(zip(("q05", "q25", "median", "q75", "q95"), np.quantile(x, [.05, .25, .5, .75, .95])))


def flip(a, b):
    valid = (a != 0) & (b != 0)
    return (a[valid] != b[valid]).mean() if valid.any() else None


def geometry(tables, row, x):
    z = labels(x)
    e, t, w = z["e"], z["task"], z["inflow"]
    p = x["final"].astype(float)
    a, b = p[:, 0, 0], p[:, 1, 0]
    y = x["y"][:, 0]
    m, d = (a+b)/2, (b-a)/2
    s, r = np.abs(d), y-m
    oracle = e.min(1)
    require(np.allclose(oracle, np.abs(np.abs(r)-s), rtol=1e-10, atol=1e-10) and
            np.array_equal(oracle, pick(e, w)) and np.array_equal(pick(x["loss"], t), x["loss"].min(1)),
            "oracle identities")
    mask = (a != b) & (e[:, 0] != e[:, 1])
    require(np.array_equal(w[mask] == (b > a)[mask], (r > 0)[mask]), "high/low orientation")
    for k in range(2):
        for i, state in enumerate(STATES):
            err = p[:, k, i]-x["y"][:, i]
            tables["signed_error_bins"].append(dict(
                **row, expert=k, state=state, support=len(err), bias=err.mean(), mae=np.abs(err).mean(),
                rmse=np.sqrt((err**2).mean()), positive=(err > 0).mean(), negative=(err < 0).mean(),
                zero=(err == 0).mean(), **quantiles(err)))
    values = np.column_stack((a, b, m, d, s, np.abs(r), x["x"]))
    names = ["p0", "p1", "m", "d", "s", "abs_r", "obs", "speed", "count"]
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(values, rowvar=False)
    for i, j in combinations(range(len(names)), 2):
        tables["candidate_correlations"].append(dict(**row, left=names[i], right=names[j], support=len(a),
                                                    pearson=corr[i, j] if np.isfinite(corr[i, j]) else None))
    order = np.sign(d).reshape(-1, W, N)
    over, under = np.minimum(a, b) > y, np.maximum(a, b) < y
    for name, keep in dict(all=np.ones(len(a), bool), both_over=over, both_under=under,
                           bracket=~(over | under), equal=s == 0, tie=z["delta"] == 0).items():
        entry = dict(**row, subset=name, support=keep.sum(), share=keep.mean())
        if keep.any():
            q = (b-a)[keep]
            entry.update(mae0=e[keep, 0].mean(), mae1=e[keep, 1].mean(), oracle=oracle[keep].mean(),
                         midpoint=np.abs(r[keep]).mean(), spacing_gain=(np.abs(r[keep])-oracle[keep]).mean(),
                         higher1=(q > 0).mean(), higher0=(q < 0).mean(), equal=(q == 0).mean(),
                         mean_difference=q.mean(), mean_abs_difference=np.abs(q).mean(), **quantiles(q))
        if name == "all":
            entry.update(flip_date=flip(order[:-1], order[1:]), flip_slot=flip(order[:, :-1], order[:, 1:]),
                         flip_node_order=flip(order[:, :, :-1], order[:, :, 1:]))
        tables["candidate_geometry"].append(entry)
    loss = x["loss"]
    for name, keep in dict(all=np.ones(len(w), bool), non_near=~(near(e) | near(loss)),
                           non_exact=(z["delta"] != 0) & (loss[:, 0] != loss[:, 1])).items():
        rec = dict(**row, subset=name, support=keep.sum())
        for label, v, target in (("inflow", e, w), ("task", loss, t)):
            rec[label+"_exact"] = ((v[:, 0] == v[:, 1]) & keep).sum()
            rec[label+"_near_inclusive"] = (near(v) & keep).sum()
            if keep.any():
                rec[label+"_accuracy"] = (x["route"][keep] == target[keep]).mean()
        for i in range(2):
            for j in range(2):
                rec[f"task{i}_inflow{j}"] = ((t == i) & (w == j) & keep).sum()
        if keep.any():
            rec.update(task_inflow_cost=(pick(e, t)-oracle)[keep].mean(),
                       inflow_objective=pick(loss, w)[keep].mean(dtype=float),
                       task_objective=loss.min(1)[keep].mean(dtype=float))
        tables["winner_target_alignment"].append(rec)


def describe(cache, base, nodes, out):
    from collections import defaultdict
    from .protocol import table, write
    from .semantics import boundaries, conditions, stability, transfer
    tables = defaultdict(list)
    cals = {f["id"]: calibrate(cache, base, f["fit"]) for f in folds()}
    bins = boundaries(cache, cals["refit"]["fit"])
    write(out / "calibration.json", dict(controls=cals, bins=bins))
    daily = {}
    for split, days in DAYS.items():
        stacks = []
        for seed in SEEDS:
            row = dict(split=split, seed=seed)
            blocks = []
            for day in days:
                block = load(cache, day, seed)
                blocks.append(block)
                ref = load(base, day, seed) if base else None
                cal = cals[day if split == "validation" else "refit"]
                dayrow = dict(**row, date=day)
                offsets(tables, dayrow, block, ref, cal)
                for method, route in controls(block, day, cal, ref).items():
                    tables["blend_metrics"].append(dict(**dayrow, method=method, **evaluate(block, route)))
            x = join(blocks)
            del blocks
            geometry(tables, row, x)
            stacks.append(conditions(tables, row, x, days, nodes, bins, daily, out))
        stability(tables, split, days, stacks, bins, cache)
    transfer(tables, daily)
    require(len(tables["blend_metrics"]) == 45*(12+int(bool(base))) and
            len(tables["oracle_offset_controls"]) == 45*3*(1+int(bool(base))), "control coverage")
    for name, rows in tables.items():
        table(out / (name+".csv"), rows)
