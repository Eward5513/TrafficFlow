"""Direct signed-cost lookup and fixed-effects ridge. No fitted target encodings as inputs."""
import numpy as np

from ..protocol import GRID, require, write
from .design import COVER, DEFAULTS, OPTIONS, POINT_IDS, POST, PRE, RIDGE, TABLES, TARGETS
from .panel import Panel, combine, defaults, grouped, mean_by, ranks


def hierarchy(p, target, widths, option):
    minimum, shrink, tail = OPTIONS[option]
    d = p.cost[target].d
    cap = float(np.quantile(np.abs(d), tail)) if tail else None
    y = np.clip(d, -cap, cap) if tail else d
    cells = {}
    for fields in TABLES.values():
        for i in range(1, len(fields)+1):
            names = fields[:i]
            if names in cells:
                continue
            idx, size = combine(p.index, names, widths)
            n = grouped(idx, width=size)
            prior = (np.repeat(cells[names[:-1]][0], widths[names[-1]]) if i > 1
                     else np.full(size, y.mean()))
            estimate = (grouped(idx, y, size)+shrink*prior)/(n+shrink)
            cells[names] = (np.where(n >= minimum, estimate, prior), n)
    return cap, cells


def design(p, sl, fields):
    return np.column_stack([p.features[k][sl] for k in fields]).astype(float)


def fit_ridge(p, target):
    # Within transformation eliminates the road indicators jointly, without using a label as a feature.
    fields = (*PRE, *POST)
    road = p.index["road"]
    mu = np.stack([mean_by(road, p.features[k]) for k in fields], axis=1)
    y = p.cost[target].d
    intercept = mean_by(road, y)
    xx = np.zeros((len(fields), len(fields)))
    xy = np.zeros(len(fields))
    for start in range(0, p.n, 100000):
        sl = slice(start, start+100000)
        x = design(p, sl, fields)-mu[road[sl]]
        xx += x.T@x
        xy += x.T@(y[sl]-intercept[road[sl]])
    result = {}
    for name, size in zip(RIDGE, (len(PRE), len(fields))):
        gram = xx[:size, :size]
        scale = np.sqrt(np.maximum(gram.diagonal()/p.n, 1e-12))
        coef = np.linalg.solve(gram+1000*np.diag(scale**2), xy[:size])
        result[name] = dict(fields=fields[:size], scale=scale.tolist(), coef=coef.tolist(),
                            intercept=(intercept-mu[:, :size]@coef).tolist())
    return result


def estimate(p, model):
    prediction = np.asarray(model["intercept"])[p.index["road"]]
    for k, v in zip(model["fields"], model["coef"], strict=True):
        prediction += v*p.features[k].astype(float)
    require(np.isfinite(prediction).all(), "ridge output")
    return prediction


def score(p, target, name, spec, arrays):
    if name in RIDGE:
        return estimate(p, spec["ridge"][target][name])
    if name == "ROAD-COST":
        return np.asarray(spec["road_d"][target])[p.index["road"]]
    fields = TABLES[name]
    idx, _ = combine(p.index, fields, spec["widths"])
    option = spec["option"][target][name]
    return arrays[f"{target}_{option}_{'_'.join(fields)}"][idx]


def fixed_rules(p, target, spec):
    road = p.index["road"]
    yield from defaults(p, target, spec).items()
    yield "GLOBAL-train", np.full(p.n, spec["global_train"][target], bool)
    yield "GLOBAL-task-val", np.full(p.n, spec["global_task_val"], bool)
    yield "ROAD-VOTE", np.asarray(spec["votes"][target])[road]
    yield "ROAD-production", np.asarray(spec["votes"]["production"])[road]
    for j in (0, 1):
        yield "force"+str(j), np.full(p.n, j, bool)


def benefit(pred, default):
    return np.where(default, -pred, pred)


def thresholds(value):
    inner = np.quantile(value, 1-np.asarray(COVER[1:-1]))
    return ["none", *inner.tolist(), "all", 0.]


def points(rule):
    """Keep distinct identities even when a validation quantile equals the fixed zero cut."""
    require(tuple(rule["point_ids"]) == POINT_IDS, "threshold protocol")
    result = {}
    for i, (name, cut, requested) in enumerate(zip(POINT_IDS, rule["thresholds"], (*COVER, None), strict=True)):
        if name in ("none", "all"):
            require(cut == name, name)
            sign = name
        else:
            require(np.isfinite(cut) and (name != "zero" or cut == 0.), name)
            sign = "negative" if cut < 0 else "positive" if cut > 0 else "zero"
        result[name] = dict(point_id=name, index=i, requested=requested, threshold=cut,
                            threshold_sign=sign, allows_nonpositive=sign in ("negative", "all"))
    require(len(rule["validation_gain"]) == len(result), "threshold gains")
    return result


def switched(value, cut):
    if isinstance(cut, str):
        return np.full(len(value), cut == "all", bool)
    return value > cut


def fit(train, val, folder, tick):
    spec = train.boundaries()
    spec["widths"] = train.encode(spec)
    val.encode(spec)
    c = val.source["constants"]
    a, b = val.x["final"][:, :, 0].astype(float).T
    grid = [np.abs((1-w)*a+w*b-val.x["y"][:, 0]).sum() for w in GRID]
    require(c["fixed"] == np.argmin([grid[0], grid[-1]]) and c["blend"] == GRID[np.argmin(grid)],
            "v5 validation constants")
    road = train.index["road"]
    spec.update(global_task_val=bool(val.cost["task"].d.mean() > 0),
                global_train={}, votes={}, road_d={}, affine={}, option={}, caps={}, ridge={},
                candidate_costs={}, selection={}, curves={}, score_bins={}, gap_bins={}, ranks={})
    for name in ("raw", "final"):
        fits = []
        for j in range(4):
            u, v = train.x[name][:, :, j].astype(float).T
            slope = float(np.mean((u-u.mean())*(v-v.mean()))/u.var()) if u.var() > 1e-12 else None
            fits.append([slope, float(v.mean()-(slope or 0)*u.mean())])
        spec["affine"][name] = fits
    for target, label in (("task", "exact"), ("production", "production"), ("inflow", "inflow")):
        spec["votes"][target] = (mean_by(road, train.x[label]) > .5).tolist()
    arrays = {}
    for target in TARGETS:
        tick("fit "+target)
        y, z = train.cost[target], val.cost[target]
        spec["global_train"][target] = bool(y.d.mean() > 0)
        spec["road_d"][target] = mean_by(road, y.d).tolist()
        spec["gap_bins"][target] = [c["gap_q75"] if target == "inflow" else c["task_cuts"][-1],
                                    *np.quantile(z.gap, [.9, .95, .99]).tolist()]
        require(np.all(np.diff(spec["gap_bins"][target]) >= 0), "gap boundaries")
        spec["ridge"][target] = fit_ridge(train, target)
        spec["caps"][target] = []
        candidates = {name: [] for name in TABLES}
        for option in range(len(OPTIONS)):
            cap, cells = hierarchy(train, target, spec["widths"], option)
            spec["caps"][target].append(cap)
            for names, (values, n) in cells.items():
                stem = f"{target}_{option}_{'_'.join(names)}"
                arrays[stem], arrays[stem+"_n"] = values, n
            for name, fields in TABLES.items():
                idx, _ = combine(val.index, fields, spec["widths"])
                candidates[name].append(float(z.select(cells[fields][0][idx] > 0).mean()))
        spec["option"][target] = {name: int(np.argmin(vals)) for name, vals in candidates.items()}
        costs = {name: min(vals) for name, vals in candidates.items()}
        costs.update({name: float(z.select(estimate(val, model) > 0).mean())
                      for name, model in spec["ridge"][target].items()})
        spec["candidate_costs"][target] = dict(validation=costs, options=candidates)
        selected = spec["selection"][target] = {}
        for stage, post in (("pre", False), ("post", True)):
            selected[stage] = min((m for m in costs if m.startswith("+") == post), key=costs.get)
        base = defaults(val, target, spec)
        curves = spec["curves"][target] = {}
        for stage in ("pre", "post"):
            # Compare the selected joint lookup and the continuous within-road model even
            # when a static/clock-only rule won the unconditional validation comparison.
            names = dict.fromkeys([selected[stage], *(
                ("ROAD-TIME-OBS", "ROAD-OBS", RIDGE[0], "ROAD-COST") if stage == "pre"
                else ("+CANDIDATE", RIDGE[1]))])
            for name in names:
                tick(f"validate {target} {name}")
                pred = score(val, target, name, spec, arrays)
                for baseline, route in base.items():
                    value = benefit(pred, route)
                    limits = thresholds(value)
                    actual = benefit(z.d, route)
                    gains = [float(actual[switched(value, t)].sum()/val.n) for t in limits]
                    curves[baseline+"/"+name] = dict(stage=stage, default=baseline, name=name, point_ids=POINT_IDS,
                        thresholds=limits, validation_gain=gains, baseline_loss=float(z.select(route).mean()))
            for baseline in (*DEFAULTS, "any"):
                choices = [(row["baseline_loss"]-gain, k, i) for k, row in curves.items()
                           if row["stage"] == stage and baseline in ("any", row["default"])
                           for i, gain in enumerate(row["validation_gain"])]
                cost, curve, index = min(choices, key=lambda x: x[0])
                rule = curves[curve]
                point = points(rule)[rule["point_ids"][index]]
                selected[stage+"_"+baseline] = dict(curve=curve, default=rule["default"], name=rule["name"],
                                                     validation_cost=cost, **point)
    for m, route in val.routers():
        tick("validation rank "+m)
        spec["score_bins"][m] = np.quantile(val.scores[m], np.arange(1, 10)/10).tolist()
        loss, regret = val.cost["inflow"].evaluate(route)
        spec["ranks"][m] = ranks(val, regret)
        if m != "router":
            require(abs(loss.mean()-val.source["snapshots"][m]["validation"]) < 1e-10, m)
    spec["v5"] = min(val.source["snapshots"], key=lambda m: val.source["snapshots"][m]["validation"])
    np.savez_compressed(folder/"parameters.npz", **arrays)
    return spec


def lock(key, prepared, folder, tick):
    from ..protocol import read, sha
    source = read(prepared/"source.json")
    train, val = [Panel(key, s, source, prepared, tick) for s in ("train", "validation")]
    spec = fit(train, val, folder, tick)
    spec.update(key=key, source_sha=sha(prepared/"source.json"), parameters_sha=sha(folder/"parameters.npz"),
                v5_constants=source["constants"], v5_thresholds=source["thresholds"],
                fitted_on=["train"], selected_on=["validation"])
    write(folder/"selection.json", spec)
