"""Visible-only columns, physical-key sampling and nested whole-date residualization."""
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from analysis.mstt_afr_conditional_tendency_audit.conditional import edges
from analysis.mstt_afr_conditional_tendency_audit.probes import sample
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import write
from .blocks import HOUR, SLOT, draws, load, masks
from .design import (BASE_COLUMNS, BASIC, CLOCK, CURRENT, EXTRA, GROUPS, N, PLAN, SIZE, SOURCES, STEP,
                     TARGET, TRAIN, VAL, W, check)


def history(db):
    # All-day official means/deciles stay fixed. These hour tables use reconstructed slots only.
    support = np.bincount(HOUR)
    arrays = {"levels": [], "CDh": [], "EDh": []}
    cuts = {}
    if db.doc["train"]:
        cuts["b"] = edges(np.concatenate([load(db.path(d, 42)/"b.npy").ravel() for d in TRAIN]))
    for arm in "CE":
        pool = []
        for day in TRAIN:
            a, c = load(db.path(day, 42)/(arm+".npy"))
            width = abs(a-c)
            pool.append(width[width != 0])
            arrays[arm+"Dh"].append(hourly(width))
            if arm == "C":
                arrays["levels"].append(hourly(db.labels(day, 42).y))
            if db.doc["train"]:
                arrays.setdefault(arm+"Mh", []).append(hourly((a+c)*.5-load(db.path(day, 42)/"b.npy")))
        cuts[arm] = edges(np.concatenate(pool), 4)
    for k, values in arrays.items():
        np.save(db.out/k, np.mean(values, axis=0))
        np.save(db.out/(k+"_daily"), values)
    days = TRAIN+VAL
    p = SimpleNamespace(nodes=np.asarray(db.doc["view"]["nodes"]), blocks=[dict(date=d) for d in days])
    idx = sample(p).reshape(len(days), -1) % SIZE
    check(idx.shape == (len(days), PLAN["cap"]) and (np.diff(idx, axis=1) > 0).all(), "sample")
    np.save(db.out/"sample", idx)
    write(db.out/"history.json", dict(cuts=cuts, dates=TRAIN, samples=days,
                                      support=(support*len(TRAIN)).tolist(), slots=[11, 287]))


def hourly(x):
    return np.add.reduceat(x, np.flatnonzero(np.r_[True, np.diff(HOUR) != 0]), axis=0)/np.bincount(HOUR)[:, None]


def fit_visible(db, day, seed, arm):
    v = db.visible(day, seed, arm)
    if day not in TRAIN:
        return v

    def other(name):
        return ((len(TRAIN)*load(db.history/(name+".npy")) -
                 load(db.history/(name+"_daily.npy"))[TRAIN.index(day)])/(len(TRAIN)-1))[HOUR]
    return replace(v, hour_mean=other("levels"), Dh=None if arm == "T" else other(arm+"Dh"))


def clock(rest):
    phase = SLOT*2*np.pi/288
    return dict(sin=np.sin(phase), cos=np.cos(phase), hour=HOUR, rest=np.full(W, rest))


def point(v):
    num = v.obs[..., 0]-.10*v.b
    den = 1+abs(v.b)
    cols = [v.dec, v.mean, v.hour_mean, v.b, *(a[:, None] for a in clock(v.rest).values()),
            *v.obs.transpose(2, 0, 1), num/den, num, den, den == 1]
    return {k: np.broadcast_to(x, (W, N)) for k, x in zip(PLAN["columns"]["conditional"], cols, strict=True)}


def ridge(x, y, weight=None):
    weight = np.ones(len(x)) if weight is None else weight
    p = weight/weight.sum()
    mean, bias = p@x, p@y
    std = np.sqrt(p@np.square(x-mean))
    constant = np.ptp(x, axis=0) == 0
    std[constant] = 1.
    z = (x-mean)/std
    z[:, constant] = 0
    xt = z.T*p
    coef = np.linalg.solve(xt@z + PLAN["ridge"]*np.eye(z.shape[1]), xt@(y-bias))
    return dict(mean=mean, scale=std, constant=constant, bias=bias, coef=coef)


def apply(model, x):
    return (x-model["mean"])/model["scale"]@model["coef"]+model["bias"]


def shrink(stats, dec):
    # stats[day,hour,road,channel], one entry per physical slot after averaging draws.
    means, rest = stats
    n = np.bincount(HOUR)
    group = np.where(dec <= 3, 0, np.where(dec <= 7, 1, 2))
    road = np.average(means, axis=1, weights=n).mean(0)
    root = road.mean(0)
    hits = {}
    k = PLAN["priors"]["k"]

    def smooth(level, sums, support, days, parent):
        valid = (support >= 20) & (days >= 2)
        hits[level] = float(np.mean(valid))
        return np.where(np.asarray(valid)[..., None], (sums+k*parent)/(np.asarray(support)[..., None]+k), parent)

    points = W*len(rest)
    g = np.stack([smooth("group", road[group == j].sum(0)*points, (group == j).sum()*points,
                         len(rest), root) for j in range(3)])
    r = smooth("road", road*points, points, len(rest), g[group])
    count = n[:, None]*len(rest)
    h = smooth("hour", means.mean(0)*count[..., None], count, len(rest), r)
    result = []
    for t in (0, 1):
        m = rest == t
        count = n[:, None]*m.sum()
        result.append(smooth(f"rest{t}", means[m].sum(0)*n[:, None, None], count, m.sum(), h))
    return np.stack(result), hits


def transform(db, arm, days, indices):
    """Fit one transform per inner exclusion and one for the sealed scoring side."""
    stats, samples = [], {}
    for day in days:
        parts = []
        rows = np.unravel_index(indices[day], (W, N))
        for seed in draws(day):
            v = fit_visible(db, day, seed, arm)
            values = np.stack((v.M, np.log1p(v.D)), -1)
            parts.append(np.stack([hourly(values[..., j]) for j in range(2)], -1))
            x = np.column_stack([a[rows] for a in point(v).values()])
            samples[day, seed] = (x, values[rows])
        stats.append(np.mean(parts, 0))
    stats = np.asarray(stats)
    rest = np.array([db.rest[d] for d in days])
    result = {}
    for hold in [*days, "score"]:
        keep = np.array([day != hold for day in days])
        prior, hits = shrink((stats[keep], rest[keep]), db.dec)
        x, y, m = [], [], []
        for (day, seed), (cols, target) in samples.items():
            if day == hold:
                continue
            t, i = np.unravel_index(indices[day], (W, N))
            x.append(cols)
            y.append(target-prior[db.rest[day], HOUR[t], i])
            m.append(target[:, 0])
        x, y = np.vstack(x), np.vstack(y)
        fit = [day for day in days if day != hold]
        fixed = db.doc["train"] and days != TRAIN
        result[hold] = dict(prior=prior, hits=hits, fallback={k: 1-v for k, v in hits.items()}, fit=fit,
                            Mh=load(db.history/(arm+"Mh.npy")) if fixed else stats[keep, ..., 0].mean(0),
                            support=np.bincount(HOUR)*len(TRAIN if fixed else fit), base=ridge(x, y),
                            joint=ridge(np.column_stack((x, np.concatenate(m))), y[:, 1]))
    return result


def expert(v, params):
    # The D-only path is independent of M, including the conditional residual.
    mu = params["prior"][v.rest, HOUR]
    m, d, dh = v.M, v.D, v.Dh
    data = dict(M=m, Mh=params["Mh"][HOUR], D=d, Dh=dh, Dd=d-dh, Dr=(d-dh)/(1+dh))
    b1 = point(v)
    # Blockwise evaluation keeps the transient predictor matrix bounded.
    ma, da, dma = (np.empty_like(m) for _ in range(3))
    for j in range(0, W, 32):
        sl = slice(j, j+32)
        x = np.column_stack([c[sl].ravel() for c in b1.values()])
        pred = apply(params["base"], x).reshape(-1, N, 2)+mu[sl]
        ma[sl] = m[sl]-pred[..., 0]
        da[sl] = np.log1p(d[sl])-pred[..., 1]
        conditional = apply(params["joint"], np.column_stack((x, m[sl].ravel()))).reshape(-1, N)
        dma[sl] = np.log1p(d[sl])-mu[sl, :, 1]-conditional
    return dict(data, Ma=ma, Da=da, Dma=dma)


def summaries(v, extra):
    p = point(v)
    result = {"clock": clock(v.rest)}
    for index, (name, mask) in enumerate(masks(v.dec).items()):
        row = {}
        for k, col in {**p, **extra}.items():
            if k in (*CLOCK, "numerator", "denominator", "relative", "zero_support", "speed"):
                continue
            x = col[:, mask]
            row[k] = x.mean(1)
            if k == "b" or k in extra:
                for q, val in zip((25, 50, 75, 90), np.percentile(x, [25, 50, 75, 90], axis=1), strict=True):
                    row[f"{k}.{q}"] = val
        row.update(zip(STEP, v.steps[index].T, strict=True))
        num = p["numerator"][:, mask].sum(1)
        den = 1+abs(v.b[:, mask]).sum(1)
        row.update(numerator=num, denominator=den, relative=num/den, zero_support=den == 1, speed=row["speed11"])
        result[name] = row
    return result


def columns(src, level):
    target = TARGET[src]
    feature = level.split("@")[0]
    check(feature in BASIC or feature in EXTRA, src, level)
    sources = SOURCES[src]
    result = [("clock", k) for k in CLOCK]
    for group in dict.fromkeys([target, *sources]):
        names = list(BASE_COLUMNS) if group == target or feature != "B0" else []
        if group in sources and feature != "B0":
            names.extend((*CURRENT, *STEP))
            if not level.endswith("@H") or group == "H":
                names.extend(EXTRA.get(feature, ()))
        for k in names:
            result.append((group, k))
            if k == "b" or k in EXTRA.get(feature, ()):
                result.extend((group, f"{k}.{q}") for q in (25, 50, 75, 90))
    if feature != "B0":
        result.extend(("difference", a+"-"+b) for a, b in combinations(sources, 2))
    return result


def window(summary, src, level):
    cols = columns(src, level)
    def value(group, k):
        if group != "difference":
            return summary[group][k]
        a, b = k.split("-")
        return summary[a]["relative"]-summary[b]["relative"]
    return [g+"/"+k for g, k in cols], np.column_stack([value(g, k) for g, k in cols])


def road_matrix(values, summary, level, idx):
    names = [*BASE_COLUMNS, *(() if level == "B0" else CURRENT), *EXTRA.get(level, ())]
    keys, win = window(summary, "groups", level)
    t, i = np.unravel_index(idx, (W, N))
    return names+keys, np.column_stack([*(values[k][t, i] for k in names), win[t]])
