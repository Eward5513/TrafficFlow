"""Candidate functions, conditional costs and physical-scene replication."""
import numpy as np
import pandas as pd

from ..protocol import N, SIZE, STATES, W, require
from .panel import band, close, grouped, ratio


def aggregate(ids, values, n):
    """Emit only supported cells, retaining their integer keys and additive contributions."""
    counts = grouped(ids)
    keep = counts > 0
    size = counts[keep]
    require(size.sum() == n, "partition support")
    result = dict(group=np.flatnonzero(keep), support=size, fraction=size/n)
    for k, v in values.items():
        total = grouped(ids, v)[keep]
        close(total.sum()/n, v.mean(dtype=float), k)
        result[k] = total/size
    return pd.DataFrame(result)


def dimensions(frame, name, p):
    frame["field"] = name
    fields = name.split("*")
    group = frame["group"].to_numpy()
    for field in reversed(fields):
        width = {"tod": 288, "hour": 24, "rest": 2, "observed": 3, "period": 4,
                 "road": N, "zero": 2}.get(field)
        if width:
            frame["road_id" if field == "road" else field] = p.nodes[group % N] if field == "road" else group % width
            group = group//width
    return frame


def spatial(p):
    z = p.index
    for name in ("road", "tod", "hour", "rest", "period", "observed", "zero", "density", "trend"):
        yield name, z[name]
    for name, width in (("hour", 24), ("rest", 2), ("period", 4), ("observed", 3)):
        yield "road*"+name, z["road"]*width+z[name]
    yield "road*hour*observed", (z["road"]*24+z["hour"])*3+z["observed"]


def geometry(metrics):
    p, spec = metrics.p, metrics.spec
    for part in ("raw", "final"):
        for j, state in enumerate(STATES):
            y = p.x["y"][:, j].astype(float)
            a, b = p.x[part][:, :, j].astype(float).T
            slope, offset = spec["affine"][part][j]
            residual = b-(slope or 0)*a-offset
            diff = b-a
            meta = dict(**metrics.meta, part=part, state=state)
            for expert, v in enumerate((a, b)):
                err = v-y
                q = np.quantile(v, [.05, .25, .5, .75, .95])
                metrics.tables["candidate_geometry"].append(dict(**meta, expert=expert, support=p.n,
                    prediction=v.mean(), sd=v.std(), p05=q[0], q25=q[1], median=q[2], q75=q[3], p95=q[4],
                    zero=(v == 0).mean(), diff=diff.mean(), abs_diff=np.abs(diff).mean(),
                    correlation=ratio(np.mean((a-a.mean())*(b-b.mean())), a.std()*b.std()),
                    projection=np.abs(p.x["final"][:, expert, j].astype(float)-p.x["raw"][:, expert, j]).mean(),
                    bias=err.mean(), positive=np.maximum(err, 0).mean(), negative=np.minimum(err, 0).mean(),
                    mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)), wape=ratio(100*np.abs(err).sum(), np.abs(y).sum()),
                    over=(err > 0).mean(), under=(err < 0).mean(), between=((a-y)*(b-y) <= 0).mean(),
                    both_over=((a > y) & (b > y)).mean(), both_under=((a < y) & (b < y)).mean(),
                    closer=(np.abs(err) < np.abs((a if expert else b)-y)).mean(),
                    D=(np.abs(a-y)-np.abs(b-y)).mean(), slope=slope, intercept=offset,
                    affine_mae=np.abs(residual).mean(), affine_rmse=np.sqrt(np.mean(residual**2))))
            fields = {"true_"+state: p.condition("true_"+state, y, spec),
                      "true_zero": (y == 0).astype(int), "observed": p.index["observed"],
                      "density": p.index["density"], "speed": p.condition("speed", p.features["speed"], spec)}
            values = dict(y=y, pred0=a, pred1=b, bias0=a-y, bias1=b-y, mae0=np.abs(a-y), mae1=np.abs(b-y),
                          over0=a > y, over1=b > y, between=(a-y)*(b-y) <= 0, both_over=(a > y) & (b > y),
                          both_under=(a < y) & (b < y), residual=residual, abs_residual=np.abs(residual),
                          abs_diff=np.abs(diff), closer1=np.abs(b-y) < np.abs(a-y))
            for name, ids in fields.items():
                frame = aggregate(ids, values, p.n)
                frame["D"] = frame.mae0-frame.mae1
                metrics.tables["response"].extend(frame.assign(**meta, field=name).to_dict("records"))


def conditional(metrics, save):
    p, spec = metrics.p, metrics.spec
    x = p.x
    values = dict(production=x["production"], bias0=x["final"][:, 0, 0].astype(float)-x["y"][:, 0],
                  bias1=x["final"][:, 1, 0].astype(float)-x["y"][:, 0])
    for t, c in p.cost.items():
        fixed, road = metrics.defaults[t].values()
        centered = c.d-np.asarray(spec["road_d"][t])[p.index["road"]]
        values.update({t+"_"+k: v for k, v in dict(e0=c.a, e1=c.b, D=c.d, gap=c.gap,
                      winner=c.winner, positive=np.maximum(c.d, 0), negative=np.maximum(-c.d, 0),
                      within=centered, fixed_space=c.select(fixed)-c.oracle, road_space=c.select(road)-c.oracle,
                      oracle=c.oracle, tie=c.gap == 0).items()})
    def groups():
        yield from spatial(p)
        yield "road*hour*rest", (p.index["road"]*24+p.index["hour"])*2+p.index["rest"]
        for k in ("indegree", "outdegree"):
            yield k, p.index[k]
        for k, vals in spec["history"].items():
            yield k, band(np.asarray(vals)[p.index["road"]], spec["cuts"][k])
        for name, v in p.exposures():
            yield name, p.condition(name, v, spec)
        for t, c in p.cost.items():
            yield "gap_"+t, band(c.gap, spec["gap_bins"][t])
            yield "oracle_"+t, c.winner.astype(int)
        yield "geometry", position(p)
    small = []
    for field, ids in groups():
        frame = dimensions(aggregate(ids, values, p.n), field, p)
        for t in p.cost:
            for k in ("positive", "negative", "road_space", "fixed_space"):
                frame[t+"_"+k+"_contribution"] = frame[t+"_"+k]*frame.fraction
        frame["availability"] = ("posthoc" if field.startswith(("true_", "gap_", "oracle_", "schedule",
                                  "realized", "geometry", "mean_flow")) else
                                  "candidate" if field in ("prediction0", "prediction1", "difference",
                                  "disagreement", "projection0", "projection1") else "input")
        if "*" in field:
            save("expert_conditional_"+field.replace("*", "_"), frame)
        else:
            small.append(frame)
    save("expert_conditional", pd.concat(small, ignore_index=True), csv=True)


def position(p):
    a, b = p.x["final"][:, :, 0].T
    y = p.x["y"][:, 0]
    return np.select([(a > y) & (b > y), (a < y) & (b < y), a <= b], [0, 1, 2], 3)


def upper_bounds(metrics):
    p = metrics.p
    for name, ids in [("global", np.zeros(p.n, np.int32)), *spatial(p),
                      ("road*tod", p.index["road"]*288+p.index["tod"])]:
        n = grouped(ids)
        n = n[n > 0]
        for t, c in p.cost.items():
            cost = np.minimum(grouped(ids, c.a), grouped(ids, c.b)).sum()/p.n
            require(cost >= c.oracle.mean()-1e-9, "group oracle")
            metrics.tables["posthoc_oracle"].append(dict(**metrics.meta, field=name, target=t, groups=len(n),
                minimum=n.min(), q25=np.quantile(n, .25), median=np.median(n), maximum=n.max(),
                support=n.sum(), cost=cost, remaining=cost-c.oracle.mean()))


def sampling(metrics):
    p = metrics.p
    if p.split == "train":
        return
    for (scope, date, _), blocks in metrics.scopes:
        if scope != "date":
            continue
        require([p.blocks[i]["seed"] for i in blocks] == list(range(42, 47)), date)
        def panel(v):
            return v.reshape(len(p.blocks), SIZE)[blocks]
        signals = {k: panel(p.features[k]).std(0, dtype=float) for k in
                   ("count", "valid_fraction", "inflow", "prediction0", "prediction1")}
        for t, c in p.cost.items():
            d = panel(c.d)
            plus, minus = (d > 0).sum(0), (d < 0).sum(0)
            ties = 5-plus-minus
            high = np.abs(d) > metrics.spec["gap_bins"][t][0]
            category = np.where(ties > 0, 0, np.maximum(plus, minus))
            group = category*6+high.sum(0)
            frame = aggregate(group, dict(plus=plus, minus=minus, ties=ties, strongest=np.maximum(plus, minus)/5,
                D=d.mean(0), sd=d.std(0), gap=np.abs(d).mean(0), high_support=high.sum(0),
                high_flip=((high & (d > 0)).any(0) & (high & (d < 0)).any(0)),
                shared_oracle=np.minimum(panel(c.a).mean(0), panel(c.b).mean(0)),
                oracle=panel(c.oracle).mean(0), **signals), SIZE)
            frame["agreement"] = frame.group//6
            frame["high_draws"] = frame.group%6
            metrics.tables["sampling_stability"].extend(frame.assign(**metrics.meta, date=date, target=t).to_dict("records"))
            # Compare matched draws directly. A pair with a zero difference belongs
            # to the tie category even if its production bit happens to agree.
            draws = {k: panel(p.features[k]) for k in ("inflow", "count", "valid_fraction")}
            for i in range(5):
                for j in range(i):
                    product = np.sign(d[i])*np.sign(d[j])
                    ids = (product.astype(int)+1)*3+high[i].astype(int)+high[j]
                    delta = {k: np.abs(v[i].astype(float)-v[j]) for k, v in draws.items()}
                    pairs = aggregate(ids, dict(delta_D=np.abs(d[i]-d[j]),
                                      gap=(np.abs(d[i])+np.abs(d[j]))/2, **delta), SIZE)
                    pairs["sign_product"] = pairs.group//3-1
                    pairs["high_draws"] = pairs.group%3
                    metrics.tables["sampling_pairs"].extend(pairs.assign(**metrics.meta, target=t, date=date,
                        left=p.blocks[blocks[i]]["seed"], right=p.blocks[blocks[j]]["seed"]).to_dict("records"))
            for name in ("observed", "density", "period"):
                ids = panel(p.index[name])
                stable = (plus == 5) | (minus == 5)
                detail = aggregate(ids.ravel(), dict(stable=np.tile(stable, 5), tied=np.tile(ties > 0, 5),
                    high_stable=(high & stable).ravel(), high_variable=(high & ~stable).ravel(),
                    stable_space=(high*stable*np.abs(d)).ravel(), variable_space=(high*~stable*np.abs(d)).ravel(),
                    D=d.ravel()), SIZE*5)
                metrics.tables["sampling_conditions"].extend(detail.assign(**metrics.meta, target=t,
                    date=date, field=name).to_dict("records"))


def transitions(metrics, method, route, target):
    p = metrics.p
    c = p.cost[target]
    def pair(values):
        x = values.reshape(-1, W, N)
        return x[:, :-1], x[:, 1:]
    a, b = pair(route)
    u, v = pair(np.sign(c.d))
    g, h = pair(c.gap)
    prev, winner = pair(c.winner)
    high = h > metrics.spec["gap_bins"][target][0]
    # Exact winners use the fixed bit at ties. A strict sign flip excludes both tie endpoints.
    values = dict(route_change=a != b, sign_change=u != v, strict_sign_flip=u*v < 0, ties=(u == 0) | (v == 0),
                  winner_change=prev != winner, gap=h, abs_gap_change=np.abs(h-g),
                  high=high, high_change=high & (prev != winner),
                  high_missed=high & (a == b) & (prev != winner) & (b != winner),
                  regret=h*(b != winner), regret_after_change=h*(b != winner)*(a != b),
                  gap_on_change=h*(a != b), gain_on_change=h*((a != winner).astype(float)-(b != winner)))
    meta = dict(**metrics.meta, method=method, target=target)
    for axis, ids, axes in (("road", p.nodes, (0, 1)), ("daily", [None]*len(p.blocks), (1, 2))):
        support = (W-1)*(len(p.blocks) if axis == "road" else N)
        frame = pd.DataFrame({k: v.mean(axis=axes, dtype=float) for k, v in values.items()})
        require(len(frame)*support == len(p.blocks)*(W-1)*N, axis)
        if axis == "daily":
            for k in ("date", "seed"):
                frame[k] = [b[k] for b in p.blocks]
        metrics.tables["within_road_stability"].extend(frame.assign(**meta, scope=axis, support=support,
                                                                    road_id=ids).to_dict("records"))
