"""Exact block contrasts and sufficient statistics, without saving method predictions."""
import ctypes as ct
import io

import numpy as np

import experiment_archive as ar
from ..compact_io import DAYS, N, need, seeds
from ..kalman_effects import PARAMETERS
from . import fit
from .inputs import EL, VALID, fields, matrix

SUM = ("error base vs0 vs1 benefit harm better tie worse bias sq negative below shortfall "
       "outer inner alpha adjustment best argbest worst argworst n0 n1 n2 n3 maxw effective "
       "formula endpoint mass final0 final1 final2 final3 raw0 raw1 raw2 raw3 con maxcon fail abscon").split()
PART = dict(main=5, cx=20, speed=5, period=5, rest=2, truth=3, gap=4, span=4, peak=4, low=30,
            cxgap=80, cxspan=80, cxpeak=80, V1=3, V2=3, V3=3)
AXES = dict(sums=SUM, roads=["net", "benefit", "harm"], partitions=PART, order_from_one=list(PART),
            use=["active", "internal", "final", "tiny"], directions=["n", "benefit", "harm", "net"],
            cross=["n", "kalman", "increment", "same_on_E", "erased", "recovered", "beats_E", "loses_E", "interaction"],
            oracle=["n", "vertex", "hull", "below", "above", "low_gap", "high_gap", "width", "error", "regret"],
            response=["own", "swap", "R4", "A4", "R0", "D1", "D2"],
            response_groups=["all", "C3", "C3low", "spanQ4", "C3low_spanQ4"],
            mechanisms=["n", "under", "over", "sameE", "span", "Eunder", "Bunder", "E", "B", "Y", "X",
                        "s1under", "s2under", "allUnderEB", "sameB"])
SIDES = ("oof", "full", "test")


def packed(path, arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    ar.atomic(path, buf.getvalue())


def partitions(d, c, q):
    def count(v):
        return np.searchsorted([1, 3, 5, 10], v, side="right")

    x = count(d["X"])
    period = np.searchsorted([72, 120, 192, 240], d["slot"], side="right")
    rest = d["rest"].astype(int)
    low = (c == 3) & (x < 3)
    cx = 5*c+x
    bins = dict(main=c+((c == 3) & ~low), cx=cx, speed=count(d["V"]), period=period, rest=rest,
                truth=np.searchsorted([1, 30], d["Y"], side="right"))
    for k in ("gap", "span", "peak"):
        bins[k] = np.searchsorted(q[k], d[k], side="right")
        bins["cx"+k] = cx*4+bins[k]
    bins["low"] = np.where(low, (x*5+period)*2+rest, -1)
    for key in ("V1", "V2", "V3"):
        bins[key] = fit.indexer(d, c, key)
    idx = np.empty((N, len(PART)), np.uint16)
    start = 1
    for i, (key, size) in enumerate(PART.items()):
        cell = bins[key]
        need(cell.max() < size and cell.min() >= (-1 if key == "low" else 0), key)
        idx[:, i] = np.where(cell >= 0, start+cell.astype(int), 0)
        start += size
    return idx, np.bincount(idx.ravel(), minlength=start), bins


def weights(key, d, c, plan, cache, fb):
    if key in cache:
        return cache[key]
    if key in plan["weights"]:
        m = np.asarray(plan["weights"][key]).T
    elif key == "offset":
        m = np.zeros((3, 4))
    elif key in ("R0", "R2"):
        m = np.full((3, 4), 1/3) if key == "R0" else np.asarray(plan["R2"]).T
    elif key in ("R1", "R3", "R4"):
        m = np.stack([d[p] for p in {"R1": ["w0", "w1", "w2"], "R3": ["r0", "r1", "r2"],
                                     "R4": ["t0", "t1", "t2"]}[key]])
    elif key == "M":
        idx = np.argmax(np.stack([d["M"] == d[f"f{i}"] for i in range(3)]), axis=0)
        m = np.eye(3)[idx].T
    elif key.startswith("del1"):
        m, fb[key] = fit.dyn_removed(d, c, int(key[-1]))
    else:
        def ref(k):
            return weights(k, d, c, plan, cache, fb)

        if key in ("D1", "D2"):
            v = ref("R4") if key == "D2" else 1/3
            t = plan["shrink"][key]["t"]
            m = (1-t)*v+t*ref("R1")
        else:
            need(key in ("D3", "D4"), key)
            m = np.where((c < 2) == (key == "D3"), ref("R1"), 1/3)
    m = np.ascontiguousarray(m, dtype=float)
    need(m.shape in ((3, N), (3, 4)) and m.min() >= 0, key)
    cache[key] = m
    return m


def counterfactual(folder, f, day, seed, d, c, plan, bins):
    high = c == 3
    low = bins["main"] == 3
    large = bins["span"] == 3
    mask = [np.ones(N, bool), high, low, large, low & large]
    ff = np.array([d[f"f{j}"] for j in range(3)])
    swap = []
    for s in seeds(VALID):
        if s != seed:
            w = matrix(folder, f, day, s)[13:16]
            swap.append((ff*w).sum(0))
    result = np.empty((3, 5, 8))
    a4 = fit.value("A4", d, c, plan["weights"], plan["shrink"])
    candidates = [d["R1"], None, d["R4"], a4, d["R0"],
                  *[fit.value(k, d, c, plan["weights"], plan["shrink"]) for k in ("D1", "D2")]]
    for i, target in enumerate(fit.TARGETS):
        t = plan["methods"][target]["R1"]["a"][0]*(1-PARAMETERS[f][2] if target == "B" else 1.)
        def error(v):
            return abs((v if not i else d[target]+t*(v-d["E"]))-d["Y"])

        scores = [error(v) if v is not None else np.mean([error(p) for p in swap], axis=0) for v in candidates]
        for j, m in enumerate(mask):
            result[i, j] = [m.sum(), *(a[m].sum() for a in scores)]
    return result


def diagnostics(d, c, bins):
    y = d["Y"]
    ff = np.stack([d[f"f{j}"] for j in range(3)])
    r = ff-y
    under, over = r.max(0) < 0, r.min(0) > 0
    def same(model):
        return (under & (d[model] < y)) | (over & (d[model] > y))

    stats = [np.ones(N), under, over, same("E"), d["span"], d["E"] < y, d["B"] < y,
             d["E"], d["B"], y, d["X"], d["R0"] < y, d["R1"] < y,
             under & (d["E"] < y) & (d["B"] < y), same("B")]
    return np.stack([np.bincount(bins["main"], v, minlength=5) for v in stats], axis=1)


def candidates(folder, f, split):
    # Exactly pool all draws and dates within frequency, without treating them as replicates.
    a = np.concatenate([matrix(folder, f, day, s)[[0, 7, 10, 11, 12]] for day in DAYS[split]
                        for s in seeds(split)], axis=1)
    rows = []
    for c in range(4):
        y, _, *ff = a[:, a[1] == c]
        r = np.array(ff)-y
        err = abs(r)
        low = np.sort(err, axis=0)
        gap = low[1]-low[0]
        info = []
        for j in range(3):
            win = err[j] == low[0]
            sole = win & (gap > 0)
            info.append(dict(global_id=EL[c, j], mae=err[j].mean(), bias=r[j].mean(), wins=win.sum(),
                             sole=sole.sum(), clear=(win & (gap > 1)).sum(), lead=gap[sole].sum()))
        rows.append(dict(n=len(y), cls=c, tie=int((gap == 0).sum()), branches=info,
                         span=np.quantile(np.ptp(r, axis=0), [.1, .5, .9, .99]).tolist(),
                         pairs=[dict(pair=EL[c, [j, k]].tolist(), distance=abs(r[j]-r[k]).mean(),
                                     correlation=np.corrcoef(r[j], r[k])[0, 1], opposite=(r[j]*r[k] < 0).mean())
                                for j, k in fit.PAIRS]))
    return rows


def check(z):
    sums, cells, rd, o = (z[k] for k in ("sums", "cells", "road", "oracle"))
    need(all(np.isfinite(v).all() for v in z.values()) and (sums[:, 6:9].sum(1) == N).all(), "count")
    net = sums[:, 1]-sums[:, 0]
    errors = dict(sign=net-sums[:, 4]+sums[:, 5], roads=net-rd[:, :, 0].sum(1),
                  mass=rd[:, :, 0]-rd[:, :, 1]+rd[:, :, 2], parts=sums[:, 2]-sums[:, 14]-sums[:, 15])
    start = 1
    for k, n in PART.items():
        goal = (cells[:, 4], z["count"][4]) if k == "low" else (net, N)
        need(z["count"][start:start+n].sum() == goal[1], k)
        errors[k] = goal[0]-cells[:, start:start+n].sum(1)
        start += n
    for label, a, b in (("cross", z["cross"], 2), ("direction", z["direction"], 3)):
        r = a.reshape(len(net), -1, a.shape[-1]).sum(1)
        hit = r[:, 0] > 0
        need((r[hit, 0] == N).all(), label)
        errors[label] = net[hit]-r[hit, b]
    need(o[..., -1].min() >= -1e-6 and (o[..., 1]-o[..., 2]).min() >= -1e-6, "oracle")
    diff = {k: np.max(abs(v), initial=0.)/N for k, v in errors.items()}
    need(max(diff.values()) < 1e-9 and sums[:, 28:31].max() < 1e-10
         and abs(sums[:, 31]-sums[:, 0])[sums[:, 31] > 0].max(initial=0.) < N*1e-10, diff)
    return diff


def score(folder, path, f, side, seed, fits):
    days = DAYS["test" if side == "test" else VALID]
    keys = sorted((target, k) for target in fit.TARGETS for k in fits[f]["full"]["methods"][target])
    n = len(keys)
    arrays = dict(sums=(len(SUM),), road=(1406, 3), cells=(1+sum(PART.values()),), cross=(9, 9),
                  direction=(5, 27, 4), use=(4, 4), oracle=(2, 5, 10))
    errors = np.empty((n, len(days), N))
    result = {k: [] for k in (*arrays, "count", "response", "mechanisms")}
    checks, back, cases = [], [], []
    for day_no, day in enumerate(days):
        plan = fits[f][day if side == "oof" else "full"]
        x, vec = matrix(folder, f, day, seed), matrix(folder, f, day, seed, True)
        d = fields(x)
        c = d["cls"].astype(np.int8)
        groups, counts, bins = partitions(d, c, plan["quantiles"])
        z = {k: np.zeros((n, *shape)) for k, shape in arrays.items()}
        z.update(count=counts, response=counterfactual(folder, f, day, seed, d, c, plan, bins),
                 mechanisms=diagnostics(d, c, bins))
        references, cache, fb = {}, {}, {}
        for target in fit.TARGETS:
            scale = 1-PARAMETERS[f][2] if target == "B" else 1.
            references[target] = [abs((d[k] if target == "S" else
                                      d[target]+scale*plan["methods"][target][k]["a"][0]*(d[k]-d["E"]))-d["Y"])
                                  for k in ("R0", "R1")]
        for i, (target, key) in enumerate(keys):
            m = plan["methods"][target][key]
            w = weights(m["i"], d, c, plan, cache, fb)
            t = np.atleast_1d(fit.alpha(d, c, m)).astype(float, copy=False)
            scale = 1-PARAMETERS[f][2] if target == "B" else 1.
            off = m["i"] == "offset"
            need(len(t) in (1, N) and (off or (t.min() >= 0 and t.max() <= 1)), key)
            detail = int(off or key in fit.MAIN or key in fit.JOINT or key in ("V1", "V2", "V3", "C3")
                         or key.endswith(("h", "c", "pool")))
            fit.DLL.reduce_block(N, fit.TARGETS.index(target), detail, len(PART), int(w.shape[1] == 4),
                                 int(len(t) == 1), int(off), ct.c_double(scale),
                                 *map(fit.ptr, [x, vec, w, t, *references[target], groups, z["sums"][i],
                                                errors[i, day_no], *[z[k][i] for k in list(arrays)[1:]]]))
            if detail and side != "oof":
                for col in (18, 20):
                    idx = int(z["sums"][i, col+1])
                    a = t[0 if len(t) == 1 else idx]
                    ww = w[:, c[idx] if w.shape[1] == 4 else idx]
                    ff = x[10:13, idx]
                    q = a if off else scale*a*(ww@ff-d["E"][idx])
                    cases.append([i, day_no, idx, z["sums"][i, col], a, q, *ww, *ff, *x[:10, idx]])
        checks.append(check(z))
        back.append(fb)
        for k in result:
            result[k].append(z[k])
    final = {k: np.stack(v) for k, v in result.items()}
    final.update(keys=np.array(keys), cases=np.array(cases),
                 tails=np.quantile(errors.reshape(n, -1), [.9, .99], axis=1).T)
    packed(path, final)
    return dict(key=path.name, sha256=ar.sha(path), days=days, closures=checks, fallbacks=back)
