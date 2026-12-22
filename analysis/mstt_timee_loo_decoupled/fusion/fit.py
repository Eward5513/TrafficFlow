"""Nested date fits. The only raw arrays this module can open are validation arrays."""
import ctypes as ct
from itertools import combinations, product
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from ..compact_io import DAYS, FREQ, need, seeds
from ..kalman_effects import PARAMETERS
from .inputs import EL, VALID, fields, matrix

MAIN = "R0 R1 R2 R3 R4 R5 A1 A2 A3 A4 L1 L2 L3 G2 G3 M D1 D2 D3 D4".split()
EXPLORE = ["V1", "D3", "D4"]
OUTER = ["R0", "R1", "L3", "A4"]
JOINT = ["J1", "J2", "J3", "J4", "J5"]
PAIRS = list(combinations(range(3), 2))
SPLITS = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]
FOLDS = ("full", *DAYS[VALID])
TARGETS = ("S", "E", "B")
TOL = 2e-8
TIE = 5e-8
GROUPS = {"all": 1, "half": 2, "class": 4, "C3": 2, "V1": 3, "V2": 2, "V3": 2}
DLL = None


def library(file):
    global DLL
    DLL = ct.CDLL(str(file))
    for name in ("line", "tangent", "reduce_block"):
        getattr(DLL, name).restype = None


def ptr(arr):
    need(arr.flags.c_contiguous, "non-contiguous")
    return ct.c_void_p(arr.ctypes.data)


def line(y, d, fallback=0.):
    need(y.shape == d.shape and y.dtype == d.dtype == np.float64, "line")
    y, d = np.ascontiguousarray(y), np.ascontiguousarray(d)
    ans = np.empty(6)
    DLL.line(len(y), ptr(y), ptr(d), ct.c_double(fallback), ptr(ans))
    a, score, left, right, mass, used = ans
    n = max(len(y), 1)
    need(0 <= a <= 1 and score <= min(left, right)+1e-9*n, ("line endpoints", ans))
    return dict(t=a, mae=score/n, left=left/n, right=right/n, n=len(y),
                used=int(used), mass=mass, fallback=not used)


def best(rows):
    return min(range(len(rows)), key=lambda i: (rows[i]["mae"], i))


def convex(y, x, starts):
    """Minimize over nonnegative coordinates with sum <= 1.

    For any probability mixture of tangent planes, its minimum over the
    vertices is a lower bound. Recheck this certificate independently of LP
    feasibility, using the dual masses clipped and renormalized.
    """
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    k, n = x.shape
    need(y.shape == (n,) and k in (2, 3) and n and x.dtype == y.dtype == float, "convex data")
    cuts, upper, lower, weights = [], np.inf, 0., None

    def sample(w):
        nonlocal upper, weights
        z = np.maximum(w, 0.)
        z /= max(1., z.sum())
        val = np.empty(4)
        DLL.tangent(n, k, ptr(y), ptr(x), ptr(z), ptr(val))
        g = val[1:k+1]
        cuts.append([*g, val[0]-g@z])
        if val[0] < upper:
            upper, weights = val[0], z
        return val[0]

    initial = [sample(np.array(z, dtype=float)) for z in
               [np.zeros(k), *np.eye(k), np.full(k, 1/(k+1)), np.full(k, 1/k), *starts]]
    for iteration in range(180):
        a = np.asarray(cuts)
        lhs = np.vstack([np.column_stack([a[:, :k], -np.ones(len(a))]), [*[1]*k, 0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            lp = linprog([*[0]*k, 1], A_ub=lhs, b_ub=np.r_[-a[:, -1], 1.],
                         bounds=[(0, None)]*k+[(None, None)], method="highs-ds",
                         options=dict(threads=1, primal_feasibility_tolerance=1e-10,
                                      dual_feasibility_tolerance=1e-10))
        need(lp.success, lp.message)
        dual = np.maximum(0., -lp.ineqlin.marginals[:-1])
        plane = (dual/dual.sum())@a
        lower = max(lower, plane[-1]+min(0., plane[:-1].min()))
        if upper-lower <= TOL:
            break
        sample(lp.x[:-1])
    recomputed = abs(weights@x-y).mean()
    need(-1e-9 <= recomputed-lower <= TOL+1e-9 and recomputed <= min(initial)+1e-9
         and abs(recomputed-upper) < 1e-9, (lower, recomputed, upper))
    return dict(w=weights.tolist(), mae=recomputed, lower=lower, gap=recomputed-lower, n=n,
                starts=initial, steps=len(cuts), cuts=cuts, dual=(dual/dual.sum()).tolist())


def sub(d, i):
    return np.array([d[f"f{j}"][i] for j in range(3)])


def pair_fit(y, ff, j, k):
    row = line(y-ff[k], ff[j]-ff[k], .5)
    w = np.zeros(3)
    w[j], w[k] = row["t"], 1-row["t"]
    row.update(w=w.tolist(), pair=[j, k])
    return row


def slots(c, which):
    return [int(np.flatnonzero(EL[c] == j)[0]) for j in which]


def pure(d, cls, fixed, log):
    y = d["Y"]
    weights = {"R5": np.eye(3)[fixed], **{f"A{i}": np.zeros((4, 3)) for i in range(1, 5)}}
    eye = np.eye(3)
    for c in range(4):
        mask = cls == c
        ff, z = sub(d, mask), y[mask]
        single = [dict(mae=abs(z-row).mean(), w=eye[i].tolist()) for i, row in enumerate(ff)]
        pairs = [dict(mae=abs(z-(ff[j]+ff[k])/2).mean(), w=((eye[j]+eye[k])/2).tolist()) for j, k in PAIRS]
        edges = [pair_fit(z, ff, j, k) for j, k in PAIRS]
        face = convex(z-ff[2], ff[:2]-ff[2], [r["w"][:2] for r in edges])
        w = face["w"]
        face["w"] = w+[max(0., 1-sum(w))]
        need(face["mae"] <= min(e["mae"] for e in edges)+1e-9, "A4 boundary")
        for i, table in enumerate([single, pairs, edges, [face]], 1):
            weights[f"A{i}"][c] = table[best(table)]["w"]
        log[f"C{c}"] = dict(single=single, pairs=pairs, edges=edges, face=face)
    for p, halves in enumerate(SPLITS):
        prefix = ("L", "X", "Z")[p]
        for i in (1, 2, 3):
            weights[prefix+str(i)] = np.zeros((4, 3))
        for h, half in enumerate(halves):
            rest = sorted(set(range(4))-set(half))
            mask = np.isin(cls, half)
            z = y[mask]
            vv = np.empty((2, len(z)))
            for c in half:
                vv[:, cls[mask] == c] = sub(d, cls == c)[slots(c, rest)]
            single = [abs(z-row).mean() for row in vv]
            t = line(z-vv[1], vv[0]-vv[1], .5)
            log[prefix+str(h)] = dict(classes=half, support=rest, single=single, fit=t)
            for c in half:
                j, k = slots(c, rest)
                weights[prefix+"1"][c] = eye[[j, k][np.argmin(single)]]
                weights[prefix+"2"][c] = (eye[j]+eye[k])/2
                weights[prefix+"3"][c] = t["t"]*eye[j]+(1-t["t"])*eye[k]
        if not p:
            for j, k in product((2, 3), (0, 1)):
                weights[f"L_{j}{k}"] = np.array([eye[slots(c, [j if c < 2 else k])[0]] for c in range(4)])
    for size in (2, 3):
        for keep in combinations(range(4), size):
            w = np.isin(EL, keep).astype(float)
            weights["G_"+"".join(map(str, keep))] = w/w.sum(1, keepdims=True)
    for i in range(4):
        w = (EL != i).astype(float)
        weights[f"del0{i}"] = w/w.sum(1, keepdims=True)
    return {k: v.tolist() for k, v in weights.items()}


def indexer(d, c, mode):
    if mode == "class":
        return c
    if mode == "half":
        return c//2
    if mode == "C3":
        return (c == 3).astype(int)
    if mode == "V1":
        return np.where(c < 3, 0, 1+(d["X"] >= 5))
    diff = d["R0"]-d["E"]
    if mode == "V3":
        diff *= d["H"]-d["E"]
    need(mode in ("V2", "V3"), mode)
    return np.where(diff == 0, 2, (diff > 0).astype(int))


def alpha(d, c, m):
    if m["mode"] == "all":
        return m["a"][0]
    return np.array(m["a"])[indexer(d, c, m["mode"])]


def outer(y, delta, d, cls, mode, parent):
    idx = indexer(d, cls, mode)
    rows = [line(y[idx == i], delta[idx == i], parent) for i in range(GROUPS[mode])]
    a = [v["t"] for v in rows]
    if mode in ("V2", "V3"):
        a.append(0. if mode == "V2" else parent)
    return dict(mode=mode, a=a, fits=rows, n=np.bincount(idx, minlength=len(a)).tolist())


def dyn_removed(d, c, j):
    w = np.stack([d["w"+str(i)] for i in range(3)])
    for i in range(3):
        w[i, EL[:, i][c] == j] = 0
    mass = w.sum(0)
    zero = mass == 0
    if zero.any():
        w[:, zero] = (EL[c[zero]] != j).T*.5
        mass[zero] = 1.
    w[:, c != j] /= mass[c != j]
    return w, int(zero.sum())


def value(key, d, c, weights, coef):
    if key in d:
        return d[key]
    if key in weights:
        w = np.asarray(weights[key])
        return sum(d[f"f{i}"]*w[:, i][c] for i in range(3))
    if key.startswith("del1"):
        w, _ = dyn_removed(d, c, int(key[-1]))
        return sum(d[f"f{i}"]*w[i] for i in range(3))
    if key in ("D3", "D4"):
        return np.where((c < 2) == (key == "D3"), d["R1"], d["R0"])
    k = "R0" if key == "D1" else "R4"
    return d[k]+coef[key]["t"]*(d["R1"]-d[k])


def joint(target, d, c, base, scale, weights, methods, log):
    """J1/J2 are additive by half, J3/J4/J5 by class. Keep every restricted fit."""
    for mode, parts, labels in (("half", SPLITS[0], JOINT[:2]), ("class", [(i,) for i in range(4)], JOINT[2:])):
        beta = {k: np.zeros((4, 3)) for k in labels}
        for h, group in enumerate(parts):
            mask = np.isin(c, group)
            rest = sorted(set(range(4))-set(group))
            x = np.empty((len(rest), mask.sum()))
            for g in group:
                x[:, c[mask] == g] = sub(d, c == g)[slots(g, rest)]
            x = (x-d["E"][mask])*scale
            y = d["Y"][mask]-base[mask]
            one = [line(y, v) for v in x]
            j = best(one)
            b = np.zeros(len(x))
            b[j] = one[j]["t"]
            solutions = [b]
            step, suffix = ("L3", "h") if mode == "half" else ("A4", "c")
            w = np.array(weights[step])[group[0], slots(group[0], rest)]
            step_b = w*methods[step+suffix]["a"][h]
            pairs = []
            for j, k in combinations(range(len(x)), 2):
                edge = pair_fit(y, x, j, k)
                starts = [[one[j]["t"], 0.], [0., one[k]["t"]], [edge["t"], 1-edge["t"]],
                          step_b[[j, k]]]
                if len(x) == 3:
                    a3 = log["inner"][f"C{h}"]["edges"][len(pairs)]
                    v = np.array(a3["w"])
                    t = line(y, v@x)
                    starts.append(t["t"]*v[[j, k]])
                sol = convex(y, x[[j, k]], starts)
                b = np.zeros(len(x))
                b[[j, k]] = sol["w"]
                pairs.append(dict(**sol, edge=edge, beta=b.tolist(), pair=[j, k]))
            two = pairs[best(pairs)]
            solutions.append(two["beta"])
            table = dict(one=one, pairs=pairs, support=rest, step=step_b.tolist(), n=len(y))
            need(two["mae"] <= one[best(one)]["mae"]+1e-9, "nested pair")
            if len(x) == 3:
                three = convex(y, x, [step_b, *[v["beta"] for v in pairs],
                                      *[v["edge"]["w"] for v in pairs], solutions[0]])
                need(three["mae"] <= two["mae"]+1e-9, "nested triple")
                table["three"] = three
                solutions.append(three["w"])
            log[target+mode+str(h)] = table
            for key, sol in zip(labels, solutions, strict=True):
                for g in group:
                    beta[key][g, slots(g, rest)] = sol
        for key in labels:
            b = beta[key]
            a = b.sum(1)
            need(b.min() >= 0 and a.max() <= 1+1e-12, key)
            a = np.minimum(1., a)
            w = np.divide(b, a[:, None], out=np.zeros_like(b), where=a[:, None] > 0)
            weights[target+key] = w.tolist()
            methods[key] = dict(i=target+key, mode=mode, a=[a[g[0]] for g in parts], beta=b.tolist(),
                                unidentified=np.flatnonzero(a == 0).tolist())


def validation(folder, f, hold):
    return np.concatenate([matrix(folder, f, date, s) for date in DAYS[VALID] if date != hold
                           for s in seeds(VALID)], axis=1)


def fit(folder, f, hold, fixed):
    d = fields(validation(folder, f, hold))
    cls, y = d["cls"].astype(np.int8), d["Y"]
    log = dict(inner={})
    w = pure(d, cls, fixed, log["inner"])
    co = {k: line(y-d[i], d["R1"]-d[i], .5) for k, i in (("D1", "R0"), ("D2", "R4"))}
    q = {k: np.quantile(d[k], [.25, .5, .75]).tolist() for k in ("gap", "span", "peak")}
    choices = {}
    for n in (2, 3):
        tab = {k: abs(value(k, d, cls, w, co)-y).mean() for k in w if k.startswith("G_") and len(k) == n+2}
        choice = min(tab, key=tab.get)
        choices["G"+str(n)] = dict(selected=choice, scores=tab)
        w["G"+str(n)] = w[choice]
    keys = list(dict.fromkeys([*MAIN, *w, *(f"del1{j}" for j in range(4))]))
    methods = {"S": {k: dict(i=k, mode="all", a=[1.]) for k in keys}, "E": {}, "B": {}}
    for key in keys:
        s = value(key, d, cls, w, co)
        for target, scale in (("E", 1.), ("B", 1-PARAMETERS[f][2])):
            ms, r, delta = methods[target], y-d[target], scale*(s-d["E"])
            row = line(r, delta)
            ms[key] = dict(i=key, mode="all", a=[row["t"]], fits=[row])
            if key in OUTER:
                for mode in ("half", "class"):
                    ms[key+mode[0]] = dict(i=key, **outer(r, delta, d, cls, mode, row["t"]))
            if key == "R0":
                for mode in (["C3", "V1", "V2"]+(["V3"] if target == "B" else [])):
                    ms[mode] = dict(i=key, **outer(r, delta, d, cls, mode, row["t"]))
            if key in ("R0", "R1"):
                adj = row["t"]*delta
                ms["mean"+key] = dict(i="offset", mode="class", a=[adj[cls == i].mean() for i in range(4)])
    for target in ("E", "B"):
        ms = methods[target]
        ms["base"] = dict(i="R0", mode="all", a=[0.])
        for mode in ("all", "half", "class"):
            idx = np.zeros_like(cls) if mode == "all" else indexer(d, cls, mode)
            r = d["Y"]-d[target]
            # Unconstrained lower median, including even counts.
            vals = []
            for i in range(GROUPS[mode]):
                v = r[idx == i]
                pos = (len(v)-1)//2
                vals.append(np.partition(v, pos)[pos])
            ms["bias"+mode[0]] = dict(i="offset", mode=mode, a=vals)
        joint(target, d, cls, d[target], 1. if target == "E" else 1-PARAMETERS[f][2], w, ms, log)
        for key in MAIN:
            ms[key+"@0"] = dict(i=key, mode="all", a=ms["R0"]["a"])
        for key in ("R0", "R1", "R4", "A4", "D1", "D2", "D3", "D4"):
            ms[key+"@1"] = dict(i=key, mode="all", a=ms["R1"]["a"])
        for k in (0, 1):
            for j in range(4):
                key = f"del{k}{j}"
                ms[key+"lock"] = dict(i=key, mode="all", a=ms[f"R{k}"]["a"])
    for k in JOINT:
        methods["B"][k+"fromE"] = methods["E"][k]
    methods["B"]["R1fromE"] = dict(i="R1", mode="all", a=methods["E"]["R1"]["a"])
    return dict(freq=f, hold=hold, n=len(y), weights=w, shrink=co, choices=choices, quantiles=q,
                methods=methods, log=log)


def common(folder, hold, target, k):
    r, delta = [], []
    for f in FREQ:
        d = fields(validation(folder, f, hold))
        r.append(d["Y"]-d[target])
        delta.append((d[k]-d["E"])*(1. if target == "E" else 1-PARAMETERS[f][2]))
    row = line(np.concatenate(r), np.concatenate(delta))
    return dict(i=k, mode="all", a=[row["t"]], fits=[row])
