"""Physical geometry. Keep all target-based masks outside the prediction API."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, W, SIZE, require
from analysis.mstt_auto_functional_routing.oracle_learnability.samples import near


def attach(p):
    p.a, p.b = p.x["final"][:, :, 0].astype(float).T
    p.y = p.x["y"][:, 0].astype(float)
    p.mid, p.width = (p.a+p.b)/2, abs(p.b-p.a)
    p.order = np.sign(p.b-p.a).astype(np.int8)
    p.r = p.y-p.mid
    c = p.cost["inflow"]
    p.D = dict(id=c.d, hi=abs(np.minimum(p.a, p.b)-p.y)-abs(np.maximum(p.a, p.b)-p.y))
    p.g = c.gap
    p.strict = p.g > 0
    p.non_near = p.g > 1e-6*(1+np.maximum(c.a, c.b))
    tolerance = 32*np.finfo(float).eps*(1+np.maximum(c.a, c.b))
    error = abs(p.D["hi"]-np.clip(2*p.r, -p.width, p.width))
    wrong = p.strict & ((p.D["hi"] > 0) != (p.r > 0))
    require(np.array_equal(p.D["hi"], p.order*c.d) and np.array_equal(p.g, abs(p.D["hi"]))
            and np.all(error <= tolerance) and np.all(p.g <= p.width+tolerance)
            and np.all(p.g[wrong] <= tolerance[wrong]) and not np.any(p.strict & (p.order == 0))
            and not np.any(p.non_near & ~p.strict), "physical identities")
    obs = p.features["inflow"]
    require(np.all(p.y >= 0) and np.all(obs >= 0), "negative physical inflow")
    p.lower = bool(np.all(obs <= p.y))
    p.bound = p.mid < (obs if p.lower else 0)
    p.qc = dict(max_clip_error=float(error.max()), nonexact_clip=int((error > 0).sum()),
                sign_discrepancies=int(wrong.sum()), observed_exceeds=int((obs > p.y).sum()),
                non_integer=int((p.y != np.rint(p.y)).sum()), tolerance="32*eps*(1+max(e0,e1))")
    p.draws = len(p.blocks)//len(p.dates)
    p.physical = np.repeat(p.day.astype(np.int32), SIZE)*SIZE + np.tile(
        np.arange(SIZE, dtype=np.int32), len(p.blocks))
    require(np.all(np.bincount(p.physical) == p.draws), "physical slots")
    from .design import old
    p.visible = {**{k: p.features[k] for k in old.PRE},
                 **{k: p.index[k] for k in ("road", "hour", "tod", "rest", "period", "observed")},
                 "a": p.a, "b": p.b, "mid": p.mid, "width": p.width, "order": p.order}
    return p


def high(p1, order):
    return np.where(order > 0, p1, np.where(order < 0, 1-p1, .5))


def route(score, direction, order, fixed, threshold):
    positive = score > threshold
    if direction == "hi":
        positive = np.where(order == 0, fixed, positive == (order > 0))
    return np.where(score == threshold, fixed, positive).astype(bool)


def geometry(p, emit, root, cuts):
    a, b, y = p.a, p.b, p.y
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    c, obs = p.cost["inflow"], p.features["inflow"]
    regions = dict(below=y < lo, between=(lo <= y) & (y <= hi), above=y > hi)
    require(sum(v.sum() for v in regions.values()) == p.n, "region partition")
    flags = dict(all=np.ones(p.n, bool), **regions, endpoint_lo=y == lo, endpoint_hi=y == hi,
                 opposite=(lo < 0) & (hi > 0), zero=y == 0, positive=y > 0, obs_zero=obs == 0,
                 m_negative=p.mid < 0, below_obs=p.mid < obs, determined=p.bound, remaining=~p.bound,
                 negative0=a < 0, negative1=b < 0, tiny=p.width <= 1e-6,
                 same=p.order == 0, midpoint=(p.order != 0) & (y == p.mid),
                 other_exact=(p.order != 0) & (y != p.mid) & ~p.strict,
                 approx=p.strict & ~p.non_near, task_near=near(p.x["loss"]),
                 task_exact=p.cost["task"].gap == 0)
    for name in ("mid", "width"):
        v = getattr(p, name)
        idx = np.where(v == 0, 0, 1+np.searchsorted(cuts[name], v))
        for j in np.unique(idx):
            flags[f"{name}_{j}"] = idx == j
    for name, mask in flags.items():
        n = mask.sum()
        good = mask & p.strict
        r = p.r[mask]
        extra = {}
        for var, x in (("r", r), ("gap", p.g[mask])):
            levels = (1, 10, 25, 50, 75, 90, 99)
            values = np.percentile(x, levels) if n else [None]*len(levels)
            extra.update({f"{var}{q}": value for q, value in zip(levels, values, strict=True)})
        emit("geometry", group=name, rows=n, share=n/p.n, strict=good.sum(), bound_obs=p.lower,
             high=ratio((p.D["hi"][mask] > 0).sum(), good.sum()), non_near=p.non_near[mask].sum(),
             high_error=abs(hi[mask]-y[mask]).sum(),
             low_error=abs(lo[mask]-y[mask]).sum(), D_hi=p.D["hi"][mask].sum(), D_id=c.d[mask].sum(),
             expert0=ratio((c.d[mask] < 0).sum(), good.sum()),
             expert1=ratio((c.d[mask] > 0).sum(), good.sum()),
             r_negative=(r < 0).sum(), r_positive=(r > 0).sum(), r_zero=(r == 0).sum(),
             r_mean=ratio(r.sum(), n), width_sum=p.width[mask].sum(), oracle_sum=c.oracle[mask].sum(),
             a_lower=(a[mask] < b[mask]).sum(), b_lower=(a[mask] > b[mask]).sum(),
             equal=(a[mask] == b[mask]).sum(), bias0=ratio((a[mask]-y[mask]).sum(), n),
             bias1=ratio((b[mask]-y[mask]).sum(), n), error0=c.a[mask].sum(), error1=c.b[mask].sum(),
             mae0=ratio(c.a[mask].sum(), n), mae1=ratio(c.b[mask].sum(), n), **extra)
    order = p.order.reshape(-1, W, N)
    product = order[:, :-1]*order[:, 1:]
    pairs = np.zeros_like(order)
    pairs[:, 1:] = product
    for field in ("road", "period", "hour"):
        ids = p.index[field]
        out = {k: np.bincount(ids, v.ravel()).astype(np.int64) for k, v in
               dict(plus=order > 0, minus=order < 0, equal=order == 0,
                    comparable=pairs != 0, flip=pairs < 0).items()}
        require((out["flip"] <= out["comparable"]).all(), field)
        out["rate"] = np.divide(out["flip"], out["comparable"], where=out["comparable"] > 0,
                                out=np.full(len(out["flip"]), np.nan))
        np.savez_compressed(root/("order_"+field+".npz"), **out)
