"""Validation only. Minimize raw inflow L1, with a separate certificate for each problem."""
from concurrent.futures import ThreadPoolExecutor
import math
import time

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_info

from experiment_archive import require
from . import DATES, N, SEEDS, TOL
from .sources import arrays, terms

VERTICES = np.array([[0.,0,0,0], [1.,0,0,0], [1.,8,0,0], [0.,0,1,0], [0.,0,1,8]])
SIZE = N*20
MARGIN = 5e-11


def load(entry, c):
    (u,h,x,y,F,di), _ = arrays(entry)
    require(all(np.array_equal(v,np.rint(v)) and (v>=0).all() and
                not (v[3]-v[2]-v[0]+v[1]).any() for v in (x,y)) and (x<=y).all(),entry["key"])
    ui,vi,uo,vo = z = terms(u,h,x,c["p"])
    a,b = c["alpha"],c["beta"]
    require(np.max(abs(u[0]+a*ui+b*vi-F)) <= TOL and np.array_equal(F-u[0], di), entry["key"])
    do = a*uo+b*vo
    return np.stack([*z, u[0], y[0], F, di, do])


def median(e, d):
    nz = d != 0
    if not nz.any():
        return [0.,1.]
    pos, weights = -e[nz]/d[nz], abs(d[nz])
    order = np.argsort(pos, kind="stable")
    pos, weights = pos[order], weights[order]
    # Locate the crossing in extended precision. Resolve close/tied prefixes
    # with an exact sum of the dyadic weights, independent of sort stability.
    cw = np.cumsum(weights, dtype=np.longdouble)
    mid = cw[-1]/2
    i = int(cw.searchsorted(mid))
    if min(abs(cw[i]-mid), abs(cw[i-1]-mid) if i else mid) < cw[-1]*1e-11:
        counts = {}
        for v in weights.tolist():
            n, den = v.as_integer_ratio()
            counts[den] = counts.get(den, 0)+n
        scale = max(counts)
        aim = sum(n*(scale//den) for den,n in counts.items())
        total = 0
        for i, v in enumerate(weights.tolist()):
            n,den = v.as_integer_ratio()
            total += 2*n*(scale//den)
            if total >= aim:
                break
        flat = total == aim
    else:
        flat = False
    return np.clip([pos[i], pos[i+int(flat)]], 0, 1).tolist()


def one_dim(data):
    u, y, F, di, do = [np.concatenate([block[j] for block in data]) for j in range(4,9)]
    e, d = F-y, do-di
    lo,hi = median(e,d)

    def at(t):
        # Count knots by their breakpoint, including points exactly at t.
        # Direction at 0 is also recalculated directly from the residual.
        direction = np.zeros_like(d)
        nz = d != 0
        knots = -e[nz]/d[nz]
        direction[nz] = np.sign(t-knots)*abs(d[nz])
        jump = float(abs(d[direction == 0]).sum()/SIZE)
        slope = float(direction.mean())
        return dict(t=t, left=slope-jump, right=slope+jump, loss=float(abs(e+t*d).mean()))

    fixed = [at(t) for t in (0.,.5,1.)]
    for row,pred in zip(fixed, (F, u+(di+do)/2, u+do)):
        err = float(abs(F+row["t"]*d-pred).max())
        row["max_replay"] = err
        require(err <= TOL and abs(row["loss"]-abs(pred-y).mean()) <= TOL, row)
    start,end = at(lo), at(hi)
    right = float(np.where(e==0, abs(d), np.sign(e)*d).mean())
    require(abs(right-fixed[0]["right"]) <= 1e-12 and abs(start["loss"]-end["loss"]) <= 1e-12
            and start["loss"] <= min(v["loss"] for v in fixed)+1e-12, "D replay")
    for item in (start,end):
        require((item["t"] == 0 or item["left"] <= 1e-12) and
                (item["t"] == 1 or item["right"] >= -1e-12), item)
    return dict(weight=lo, interval=[lo,hi], identifiable=bool((d!=0).any() and lo==hi),
                zero=int((d==0).sum()), fixed=fixed, endpoints=[start,end],
                right=right, objective=start["loss"])


def plane(block, q):
    z = block[:4]
    base = block[4]-block[5]
    e = base+q[0]*z[0]+q[1]*z[1]+q[2]*z[2]+q[3]*z[3]
    sign = np.sign(e)
    return [abs(e).sum(), (base*sign).sum(), *((a*sign).sum() for a in z)]


def feasible(q):
    a,b,c,d = q
    return 0 <= a and 0 <= c and a+c <= 1 and 0 <= b <= 8*a and 0 <= d <= 8*c


def simplex(w):
    w = np.maximum(w,0.)
    w /= w.sum()
    a,b,c,d = w@VERTICES
    a = min(1., float(a))
    c = min(float(c), 1.-a)
    return [a, min(float(b),8*a), c, min(float(d),8*c)]


def master(cuts, origin):
    # Combine nonnegative dual weights, then explicitly minimize the resulting
    # affine minorant at the five extreme points. No reliance on solver status
    # or the accuracy of its dual objective for the certificate.
    scaled = (np.array(cuts)-origin)*1e4
    res = linprog([0.]*5+[1.], A_ub=np.column_stack([scaled,-np.ones(len(cuts))]),
                  b_ub=np.zeros(len(cuts)), A_eq=[[1.]*5+[0.]], b_eq=[1.],
                  bounds=[(0,None)]*5+[(None,None)], method="highs-ds",
                  options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9,
                               presolve=False, threads=1, parallel=False, random_seed=42))
    require(res.success, res.message)
    weights = np.maximum(-res.ineqlin.marginals, 0.)
    require(weights.sum() > 0, weights)
    weights /= weights.sum()
    values = [math.fsum(col*weights) for col in np.array(cuts).T]
    return simplex(res.x[:5]), dict(weights=weights.tolist(), vertices=values, lower=min(values)-MARGIN)


def solve(z, start, parallel, progress):
    q = start
    trace, cuts = [], []
    best = (math.inf, None)
    for iteration in range(512):
        require(feasible(q), q)
        rows = parallel(lambda block: plane(block,q), z)
        loss, intercept, *g = [math.fsum(col)/SIZE for col in zip(*rows)]
        require(abs(intercept+np.dot(q,g)-loss) <= 1e-11, "support")
        cuts.append((intercept+VERTICES@g).tolist())
        best = min(best, (loss,q))
        next_q, cert = master(cuts, trace[0]["loss"] if trace else loss)
        gap = best[0]-cert["lower"]
        trace.append(dict(q=q, loss=loss, intercept=intercept, gradient=g, cut=cuts[-1],
                          upper=best[0], lower=cert["lower"], gap=gap))
        require(gap >= 0, trace[-1])
        if iteration % 5 == 0 or gap <= TOL:
            progress(dict(iteration=iteration+1, gap=gap, lower=cert["lower"], upper=best[0], q=best[1]))
        if gap <= TOL:
            break
        q = next_q
    else:
        raise RuntimeError(str(trace[-1]))
    loss,q = best
    a,b,c,d = q
    return dict(q=q, total=a+c, out_share=c/(a+c) if a+c else None,
                K=[b/a if a else None, d/c if c else None], slack=[a,c,1-a-c,b,8*a-b,d,8*c-d],
                lower=cert["lower"], upper=loss, gap=gap, margin=MARGIN,
                objective=loss, iterations=len(trace), certificate=cert, trace=trace)


def replay(block, weight, q):
    ui,vi,uo,vo,u,y,F,di,do = block
    a,b,c,d = q
    require(min(a,c,b,d,1.-(a+c),8*a-b,8*c-d) >= 0, q)
    values = [F,u+do,u+(di+do)/2,u+(di+weight*(do-di)),u+((a*ui+b*vi)+(c*uo+d*vo))]
    return [float(np.sum(abs(v-y))) for v in values]


def fit(manifest, limit, progress):
    f, entries, c = (manifest[k] for k in ("frequency","entries","constants"))
    require([r["key"] for r in entries] ==
            [[f,"validation",s,date] for s in SEEDS for date in DATES["validation"]], f)
    require(all(e["path"].endswith("/validation/"+str(e["key"][2])+"/"+e["key"][3]) for e in entries), f)
    start = time.time()
    with ThreadPoolExecutor(30) as pool:
        def parallel(fn, jobs):
            result = []
            while len(result) < len(jobs):
                width = limit()
                if width <= 0:
                    time.sleep(.5)
                    continue
                result.extend(pool.map(fn, jobs[len(result):len(result)+width]))
            return result
        parts = parallel(lambda e: load(e,c), entries)
        for part in parts:
            part.flags.writeable = False
        require(all(v.shape == (9,N) for v in parts), f)
        D = one_dim(parts)
        progress(dict(D=D, loaded=len(parts)))
        w,a,b = D["weight"],c["alpha"],c["beta"]
        embedded = [(1-w)*a,(1-w)*b,w*a,w*b]
        require(feasible(embedded), embedded)
        blocks = [z for p in parts for z in np.array_split(p,3,axis=1)]
        E = solve(blocks, embedded, parallel, progress)
        losses = parallel(lambda v: replay(v,w,E["q"]),parts)
        checks = dict(zip("ABCDE",[math.fsum(v)/SIZE for v in zip(*losses)]))
        gram = sum(parallel(lambda v: v[:4]@v[:4].T,parts))/SIZE
        norm = np.sqrt(np.diag(gram))
        condition = float(np.linalg.cond(gram/np.outer(norm,norm))**.5) if norm.min() else None
    require(all(p["num_threads"] == 1 for p in threadpool_info()), "BLAS")
    for name, expected in zip("ACBDE", [v["loss"] for v in D["fixed"]]+[D["objective"],E["upper"]]):
        require(abs(checks[name]-expected) <= 1e-11, (name, checks, expected))
    require(checks["E"] <= checks["D"]+TOL and checks["D"] <= min(checks[k] for k in "ABC")+TOL
            and 0 <= checks["E"]-E["lower"] <= TOL and E["gap"] <= TOL, checks)
    return dict(start=start, timestamp=time.time(), frequency=f, constants=c, n=SIZE,
                D=D, embedded=embedded, E=E, checked=checks, day_sums=losses,
                gram=gram.tolist(), condition=condition if condition is not None and math.isfinite(condition) else None,
                tolerance=TOL, rule="left median, E starts at D, HiGHS dual simplex, min(loss,q) among iterates")
