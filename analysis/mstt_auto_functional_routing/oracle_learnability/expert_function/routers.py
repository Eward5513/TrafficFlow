"""Separate intrinsic error, harmful switches and opportunities left on the road."""
import math

import numpy as np
import pandas as pd

from ..protocol import N, SIZE, W, records, require
from .design import TAILS, review
from .experts import aggregate, dimensions, position, spatial, transitions
from .panel import band, close, mean_by, ratio, ranks


def comparisons(p, method):
    if p.key == "C_day" and method == "T-CE":
        return ("T-MAE", "F16", "F64")
    if p.key == "E_day" and method == "F16":
        return ("M16", "F64", "T-MAE")
    return ()


def increment(metrics, method, base_name, route, base, save):
    p = metrics.p
    cost = p.cost["inflow"]
    gain = cost.select(base)-cost.select(route)
    changed = base != route
    high = cost.gap > metrics.spec["gap_bins"]["inflow"][0]
    meta = dict(**metrics.meta, method=method, baseline=base_name)
    values = dict(switch=changed, win=gain > 0, loss=gain < 0, benefit=np.maximum(gain, 0),
                  harm=np.maximum(-gain, 0), net=gain, high=high, high_net=gain*high)
    groups = {k: p.index[k] for k in ("road", "tod", "period", "zero", "observed")}
    groups.update(geometry=position(p), high=high.astype(int), date=np.repeat(p.day, SIZE),
                  date_zero=np.repeat(p.day, SIZE)*2+p.index["zero"])
    if method in p.scores and base_name in p.scores:
        values["confidence_change"] = np.abs(p.scores[method]-.5)-np.abs(p.scores[base_name]-.5)
    parts = []
    for field, ids in groups.items():
        frame = dimensions(aggregate(ids, values, p.n), field, p)
        if field.startswith("date"):
            frame["date"] = p.dates[frame.group if field == "date" else frame.group//2]
        for k in ("benefit", "harm", "net", "high_net"):
            frame[k+"_contribution"] = frame[k]*frame.fraction
        parts.append(frame)
    save("increment_"+method+"_"+base_name, pd.concat(parts, ignore_index=True).assign(**meta), csv=True)
    metrics.tables["pair_switching"].append(dict(**meta, support=p.n,
        **{k: v.mean(dtype=float) for k, v in values.items()}))


def ranking(metrics, method, name, frame, regret):
    p = metrics.p
    order = np.asarray(ranks(p, regret)[name])
    locked = np.asarray(metrics.spec["ranks"][method][name])
    if p.split == "validation":
        require(np.array_equal(locked, order), "validation rank")
    frame["regret_rank"] = np.argsort(order)+1
    frame["oracle_rank"] = np.argsort(np.argsort(-frame.oracle.to_numpy(), kind="stable"))+1
    frame["val_rank"] = np.argsort(locked)+1
    cube = regret.reshape(-1, W, N)
    sums = cube.sum(axis=1 if name == "road" else 2)
    for basis, indices in (("posthoc", order), ("validation", locked)):
        for top in TAILS:
            ids = indices[:math.ceil(len(indices)*top)]
            pick = frame.iloc[ids]
            for (scope, date, seed), blocks in metrics.scopes:
                if scope not in ("date", "pooled"):
                    continue
                total = sums[blocks].sum()
                cost = sums[blocks][:, ids].sum()
                n = SIZE*len(blocks)
                support = int(pick.support.sum())*len(blocks)//len(p.blocks)
                if scope == "pooled":
                    close(cost/n, pick.regret_contribution.sum(), "concentration")
                metrics.tables["error_concentration"].append(dict(**metrics.meta, method=method,
                    axis=name, basis=basis, top=top, groups=len(ids), scope=scope, date=date, support=support,
                    fraction=support/n, risk=cost/support, contribution=cost/n, share=ratio(cost, total)))


def entropy(rate):
    p = rate.to_numpy()
    return sum(-v*np.log2(np.maximum(v, 1e-300)) for v in (p, 1-p))


def localize(metrics, method, route, save):
    p = metrics.p
    c = p.cost["inflow"]
    fixed, base = metrics.defaults["inflow"].values()
    loss, regret = c.evaluate(route)
    fixed_cost, base_cost = c.select(fixed), c.select(base)
    gain, fixed_gain = base_cost-loss, fixed_cost-loss
    missed = (base == route) & (c.winner != route)
    high = c.gap > metrics.spec["gap_bins"]["inflow"][0]
    score = p.scores[method]
    meta = dict(**metrics.meta, method=method)
    values = dict(e0=c.a, e1=c.b, oracle=c.oracle, fixed=fixed_cost, road_cost=base_cost, mae=loss,
                  route1=route, winner1=c.winner, wrong=c.winner != route, regret=regret, D=c.d, gap=c.gap,
                  switch=base != route, beneficial=gain > 0, harmful=gain < 0,
                  benefit=np.maximum(gain, 0), harm=np.maximum(-gain, 0), net=gain, missed=missed,
                  opportunity=c.gap*missed, fixed_gain=fixed_gain, fixed_benefit=np.maximum(fixed_gain, 0),
                  fixed_harm=np.maximum(-fixed_gain, 0), high=high, high_regret=high*regret,
                  high_wrong=high & (route != c.winner), high_gain=high*gain,
                  score=score, task_D=p.cost["task"].d)
    close(values["opportunity"]+values["harm"], regret, method)
    def frame_for(name, ids, data=values):
        f = dimensions(aggregate(ids, data, p.n), name, p)
        close(f.mae, f.oracle+f.regret, name)
        close(f.road_cost-f.mae, f.net, name)
        close(f.benefit-f.harm, f.net, name)
        for k in ("regret", "mae", "opportunity", "benefit", "harm", "net", "fixed_gain", "high_gain",
                  "high_regret", "fixed_benefit", "fixed_harm"):
            if k in f:
                f[k+"_contribution"] = f[k]*f.fraction
        f["regret_share"] = f.regret_contribution/regret.mean() if regret.mean() > 1e-10 else np.nan
        f["high_n"] = (f.high*f.support).round().astype(int)
        f["high_error_rate"] = f.high_wrong/f.high.where(f.high > 0)
        if "route1" in f:
            f["majority"] = (f.route1 > .5).astype(int)
            f["entropy"] = entropy(f.route1)
        return f.assign(**meta)

    def fields():
        yield from spatial(p)
        yield "road*zero", p.index["road"]*2+p.index["zero"]
        for name in ("speed", "count", "outflow", "accumulation_start", "accumulation_end",
                     "count_change", "count_sd", "inflow_zero_fraction", "flow_sd", "disagreement"):
            yield name, p.condition(name, p.features[name], metrics.spec)
        yield "true_inflow", p.condition("true_inflow", p.x["y"][:, 0], metrics.spec)
        yield "geometry", position(p)
        yield "high", high.astype(int)
        yield "gap", band(c.gap, metrics.spec["gap_bins"]["inflow"])
        yield "score", band(score, metrics.spec["score_bins"][method])
    time, conditions = [], []
    for field, ids in fields():
        f = frame_for(field, ids)
        if field in ("road", "tod"):
            ranking(metrics, method, field, f, regret)
            if method != "router":
                old = metrics.strata[method, "road" if field == "road" else "TOD"]
                previous = {r["group"]: r for r in old}
                keys = f.road_id if field == "road" else f.tod
                require(len(previous) == len(f), "v5 conditional support")
                for col in ("support", "mae", "route1", "winner1"):
                    close(f[col], [float(previous[str(k)][col]) for k in keys], "v5 "+field+" "+col)
        if field == "road":
            f["default1"] = np.asarray(metrics.spec["road_d"]["inflow"]) > 0
            f["vote1"] = metrics.spec["votes"]["inflow"]
            f["wrong_default_cost"] = f.road_cost-np.minimum(f.e0, f.e1)
            f["within_space"] = np.minimum(f.e0, f.e1)-f.oracle
            f["majority_match"] = f.majority == (f.winner1 > .5)
            f["fixed90"] = np.maximum(f.route1, 1-f.route1) >= .9
            f["score_sd"] = np.sqrt(mean_by(ids, (score-f.score.to_numpy()[ids])**2))
            centered = c.d-f.D.to_numpy()[ids]
            sd = np.sqrt(mean_by(ids, centered**2))
            cov = mean_by(ids, centered*(score-f.score.to_numpy()[ids]))
            den = f.score_sd*sd
            f["within_corr"] = cov/den.where(den > 1e-12)
            metrics.tables["road_preferences"].append(dict(**meta, roads=len(f), fixed90=int(f.fixed90.sum()),
                majority_match=f.majority_match.mean(), entropy=f.entropy.mean(), score_sd=f.score_sd.mean(),
                varying_no_cross=int(((f.score_sd > 1e-6) & f.route1.isin([0., 1.])).sum()),
                within_corr=ratio(cov.mean(), np.sqrt((sd**2).mean()*(f.score_sd**2).mean())),
                default1=f.default1.mean(), vote1=f.vote1.mean(), default_error=f.wrong_default_cost.mean(),
                within_space=f.within_space.mean()))
            save("road_errors_"+method, f, csv=True)
        elif field in ("tod", "hour", "rest", "period"):
            time.append(f)
        elif field == "score":
            save("score_cost_relationship_"+method, f, csv=True)
        elif "*" in field:
            save("road_time_errors_"+method+"_"+field.replace("*", "_"), f)
            if field == "road*zero":
                for zero in (0, 1):
                    sub = f[f.zero == zero]
                    for baseline, col in (("GLOBAL", "fixed_gain"), ("ROAD-COST", "net")):
                        pos = np.maximum(sub[col+"_contribution"].to_numpy(), 0)
                        metrics.tables["zero_concentration"].append(dict(**meta, zero=zero,
                            baseline=baseline, roads=len(sub), positive_roads=(pos > 0).sum(),
                            net=sub[col+"_contribution"].sum(),
                            top5_positive_share=ratio(np.sort(pos)[-math.ceil(.05*N):].sum(), pos.sum())))
        else:
            conditions.append(f)
    save("time_errors_"+method, pd.concat(time, ignore_index=True), csv=True)
    save("condition_switching_"+method, pd.concat(conditions, ignore_index=True), csv=True)
    compact = {k: values[k] for k in ("mae", "oracle", "road_cost", "regret", "benefit", "harm", "net",
               "opportunity", "missed", "high", "high_wrong", "high_regret", "high_gain", "wrong")}
    joint = p.index["road"]*288+p.index["tod"]
    f = frame_for("road*tod", joint, compact)
    # Supported cells are compacted in road-major order, unlike the slot-major day blocks.
    require(len(f) == SIZE and (f.support == len(p.blocks)).all()
            and np.array_equal(f.road_id, np.repeat(p.nodes, W))
            and np.array_equal(f.tod, np.tile(np.arange(11, 288), N)), "road x TOD")
    save("road_time_errors_"+method+"_road_tod", f)
    indices = np.argsort(-f.regret.to_numpy(), kind="stable")[:20]
    for (scope, date, _), blocks in metrics.scopes:
        if scope != "date":
            continue
        require(len(blocks) == (1 if p.split == "train" else 5)
                and all(p.blocks[i]["date"] == date for i in blocks)
                and len({p.blocks[i]["seed"] for i in blocks}) == len(blocks), "hotspot date coverage")
        for axis, pos in (("road", 1), ("tod", 2), ("road*tod", None)):
            def collapse(v):
                cube = v.reshape(-1, W, N)[blocks]
                return (cube.mean(axis=(0, pos)) if pos is not None else cube.mean(axis=0).T.ravel()[indices])
            a, b = collapse(regret), collapse(high*regret)
            selected = (indices if pos is None else np.argsort(-a, kind="stable")[:20])
            if pos is not None:
                # Carry both split and date ranks, and the frozen validation set.
                overall = regret.reshape(-1, W, N).mean(axis=(0, pos))
                selected = np.unique(np.r_[selected, np.argsort(-overall, kind="stable")[:20],
                                           metrics.spec["ranks"][method][axis][:20]])
                a, b = a[selected], b[selected]
            n = len(blocks)*({1: W, 2: N, None: 1}[pos])
            for i, risk, h in zip(selected, a, b, strict=True):
                metrics.tables["hotspots_by_date"].append(dict(**meta, axis=axis, date=date,
                    road_id=f.road_id.iat[i] if pos is None else (p.nodes[i] if axis == "road" else ""),
                    tod=f.tod.iat[i] if pos is None else (i+11 if axis == "tod" else ""),
                    support=n, risk=risk, high_risk=h,
                    contribution=risk*n/(SIZE*len(blocks))))
    for t in p.cost:
        transitions(metrics, method, route, t)


def audit(metrics, save, tick):
    p = metrics.p
    deep = {"M16", "F16", "F64-MAE", "T-MAE", "T-CE", "router", metrics.spec["v5"]}
    if p.key.endswith("_day"):
        deep.add("F64")
    high = p.cost["inflow"].gap > metrics.spec["gap_bins"]["inflow"][0]
    for m, route in p.routers():
        tick("router "+m)
        metrics.record(m, "archive", route, "v5")
        metrics.decompose(m, route)
        c = p.cost["inflow"]
        _, regret = c.evaluate(route)
        old = metrics.old[m, "pooled", "", ""]
        require(int(old["high_n"]) == high.sum(), m)
        close(regret[high].sum()/p.n, float(old["high_contribution"]), m)
        for t, cost in p.cost.items():
            base = cost.select(metrics.defaults[t]["ROAD-COST"])
            err, extra = cost.evaluate(route)
            for field, ids in (("high_inflow", high.astype(int)), ("gap", band(cost.gap, metrics.spec["gap_bins"][t]))):
                f = aggregate(ids, dict(wrong=route != cost.winner, gap=cost.gap, regret=extra,
                              gain=base-err, mae=err), p.n)
                for k in ("gain", "regret"):
                    f[k+"_contribution"] = f[k]*f.fraction
                metrics.tables["gap_errors"].extend(f.assign(**metrics.meta, target=t, method=m,
                                                             field=field).to_dict("records"))
        if m in deep:
            localize(metrics, m, route, save)
        for other in comparisons(p, m):
            increment(metrics, m, other, route, p.scores[other] > .5, save)
    if p.key == "E_day":
        index = {(r["method"], r["purpose"]): r for r in records(review()/"threshold_metrics.csv")
                 if r["key"] == p.key and r["split"] == p.split}
        for m, rules in p.source["thresholds"].items():
            for purpose in ("best_inflow_mae", "best_inflow_ba"):
                t = rules[purpose]
                if t is None:
                    continue
                route = np.full(p.n, t == "force1", bool) if isinstance(t, str) else p.scores[m] > t
                name = m+"-"+purpose
                pooled = metrics.record(name, "archive", route, "threshold")
                if p.split != "train":
                    old = index[m, purpose]
                    close(pooled["inflow"], float(old["inflow_mae"]), name)
                    require(all(int(old[k]) == pooled["inflow_"+k] for k in ("n00", "n01", "n10", "n11")), name)
                increment(metrics, name, m, route, p.scores[m] > .5, save)
