"""Seed axis first. Zero-denominator cells have zero mass in every reduction."""
from itertools import combinations

import numpy as np

from .common import AXES, N, SEEDS, STATES, check, ratio, require

FIELDS = ("W", "TH", "TN", "TT", "TB", "valid", "exposure")


def components(d, qc=None, key="D"):
    m = len(d)
    b2 = d.mean(axis=0)**2
    noise = d.var(axis=0, ddof=1)
    signal = b2 - noise/m
    total = np.mean(d*d, axis=0)
    if qc is not None:
        h, n = np.zeros_like(total), np.zeros_like(total)
        for x, y in combinations(d, 2):
            h += x*y
            n += (x-y)**2
        check(qc, key+"_pair_H", signal, h/(m*(m-1)/2), total)
        check(qc, key+"_pair_N", noise, n/(m*(m-1)), total)
        check(qc, key+"_closure", signal+noise, total)
    return np.stack((signal, noise, total, b2), axis=-1)


def mass(y, values, w):
    return np.concatenate((w[..., None], w[..., None]*values,
                           (y > 0)[..., None], y[..., None]), axis=-1)


def channel(y, x, qc, inflow):
    city_y = y.sum(axis=1)
    city_x = x.sum(axis=2)
    r = ratio(city_x, city_y, 0.)
    p = ratio(x, y, 0.)
    valid = y > 0
    d = (p-r[:, :, None])*valid
    c = x - r[:, :, None]*y
    check(qc, "center", c.sum(axis=2), 0., np.abs(c).sum(axis=2))
    check(qc, "count_residual", c, y*d)
    values = components(d, qc)
    count = components(c, qc, "C")
    check(qc, "count_Y2", (y*y)[..., None]*values, count, count[..., 2:3])
    raw = (y*p.var(axis=0, ddof=1)).sum(axis=1)
    common = city_y*r.var(axis=0, ddof=1)
    weighted = mass(y, values, y)
    slots = weighted.sum(axis=1)
    check(qc, "raw_noise", raw, slots[:, 2]+common)
    result = dict(slot=slots, city_x=city_x, noise=np.stack((raw, common), axis=-1),
                  valid_bits=np.packbits(valid, axis=1))
    roads, sums, local, totals = [], [], [], []
    for start in AXES.values():
        s = slice(start, None)
        w = y[s].sum(axis=0)
        sd = (d[:, s]*y[s]).sum(axis=1)
        mean = ratio(sd, w, 0.)
        within = components((d[:, s]-mean[:, None, :])*valid[s], qc, "L")
        l = (within*y[s, :, None]).sum(axis=0)
        road, total = [], []
        for weights in (y[s], valid[s], y[s]**2):
            cells = mass(y[s], values[s], weights)
            road.append(cells.sum(axis=0))
            total.append(cells.sum(axis=1).sum(axis=0))
        check(qc, "daily_projection", road[0][:, 1:5],
              l+w[:, None]*components(mean, qc, "daily"), road[0][:, 3:4])
        check(qc, "count_total", total[2][1:5], count[s].sum(axis=1).sum(axis=0), total[2][3])
        roads.append(road)
        sums.append(sd.T)
        local.append(l)
        totals.append(total)
    result.update(road=np.asarray(roads), sum_d=np.asarray(sums), within=np.asarray(local),
                  total=np.asarray(totals))
    if inflow:
        bins = np.searchsorted([1, 2, 4, 9, 19, 49], y)
        masks = [(bins == j) & valid for j in range(7)]
        result["flow"] = np.stack([weighted[mask].sum(axis=0) for mask in masks])
        result["flow_roads"] = np.stack([mask.any(axis=0) for mask in masks])
        result["omit"] = np.stack([
            mass(y, components(np.delete(d, j, axis=0), qc, "m4"), y).sum(axis=1).sum(axis=0)
            for j in range(5)])
    return result


def compute(full, partial, key, signature, edges):
    errors = {}
    records = [channel(y.astype(np.float64), x.astype(np.float64), errors, i == 0)
               for i, (y, x) in enumerate(zip(full, partial.transpose(1, 0, 2, 3)))]
    arrays = {k: np.stack([r[k] for r in records]) for k in records[-1]}
    arrays.update({k: records[0][k] for k in ("flow", "flow_roads", "omit")})
    require(all(np.isfinite(a).all() for a in arrays.values()), key)
    arrays.update(key=key, signature=signature, seeds=SEEDS, edge_ids=edges, states=STATES,
                  fields=FIELDS)
    return arrays, errors


def spatial(w, sd, within, daily, draws, qc):
    """Refit road effects with integer day multiplicities, including the point estimate."""
    require(w.shape[1] == N, "road axis")
    a_day = ratio(sd, w[..., None], 0.)
    between_daily = (w[..., None]*components(a_day.transpose(2, 0, 1))).sum(axis=1)
    factors = np.vstack((np.ones(len(w)), draws))
    u = []
    for start in range(0, len(factors), 128):
        block = factors[start:start+128]
        weight = block @ w
        sums = (block @ sd.reshape(len(w), -1)).reshape(len(block), N, 5)
        a = ratio(sums, weight[..., None], 0.)
        u.append((weight[..., None]*components(a.transpose(2, 0, 1))).sum(axis=1))
    u = np.concatenate(u)
    # Weighted orthogonality applies to every quadratic form, including H.
    v = factors @ between_daily - u
    l = factors @ within.sum(axis=1)
    mean = ratio(sd.sum(axis=0), w.sum(axis=0)[:, None], 0.)
    direct = components((a_day-mean).transpose(2, 0, 1), qc, "V")
    check(qc, "V_direct", v[0], (w[..., None]*direct).sum(axis=(0, 1)), daily[:, 3].sum())
    check(qc, "U_direct", u[0], (w.sum(axis=0)[:, None]*components(mean.T, qc, "U")).sum(axis=0))
    total = factors @ daily
    check(qc, "UVL", u+v+l, total[:, 1:5], total[:, 3:4])
    return np.stack((u, v, l), axis=1), total
