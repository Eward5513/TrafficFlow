"""Validation-only LAD. Fit gamma in the direction of zero, report beta in retention units."""
from pathlib import Path
import subprocess

import numpy as np

from analysis.mstt_timee_frozen.calibration import solve
from analysis.mstt_timee_loo_decoupled.fusion import fit
from .protocol import (ALPHA, BETA, DAYS, FOLDS, N, SEEDS, TIE, keys, maximum, require, sha)
from .sources import old_seal


def kernel(work):
    source = Path(fit.__file__).with_name("kernel.cpp")
    lib = work/"lad.so"
    subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-ffp-contract=off",
                    str(source),"-o",str(lib)],check=True)
    fit.library(lib)
    return sha(source)


def domain(blocks, cls, name):
    require(set(blocks)==set(keys("validation")), "validation keys")
    groups = (ALPHA | BETA)[name]
    idx = np.flatnonzero(np.isin(cls,groups))
    result = {}
    for day in DAYS["validation"]:
        residuals, directions = [], []
        for seed in SEEDS:
            v = blocks[day,seed]
            y = v["y"][:,idx,0].astype(float)
            if name in BETA:
                mask = v["x"][:,idx]==0
                b = v["BK"][:,idx][mask]
                residuals.append(y[mask]-b)
                directions.append(-b)
            else:
                e = v["E"][:,idx,0,0].astype(float)
                t = v["A" if groups[0]<2 else "S"][:,idx,0,0].astype(float)
                residuals.append((y-e).ravel())
                directions.append((t-e).ravel())
        result[day] = (np.concatenate(residuals),np.concatenate(directions))
    return result


def losses(r,d,t,beta):
    if not len(r):
        return None
    return float(abs(r-(1-t if beta else t)*d).mean())


def fit_scope(name, parts):
    beta = name in BETA
    rows = {}
    for fold in FOLDS:
        dates = [day for day in DAYS["validation"] if day!=fold]
        r,d = [np.concatenate([parts[day][k] for day in dates]) for k in range(2)]
        raw = solve(r,d) if len(d) else dict(t=0.,used=0,n=0,mass=0.,zero=0,fallback=True,mae=None)
        lo = float(raw["t"])
        hi = 1-float(fit.line(r-d,-d)["t"]) if raw["used"] else 1.
        require(hi+TIE>=lo and raw["used"]+raw["zero"]==len(r),name)
        hi = max(lo,hi)
        interval = [1-hi,1-lo] if beta else [lo,hi]
        t = interval[1] if beta else interval[0]
        curve = [losses(r,d,i/10,beta) for i in range(11)]
        value = losses(r,d,t,beta)
        if len(r):
            require(max(abs(losses(r,d,p,beta)-value) for p in interval)<=TIE and
                    value<=min(curve)+TIE and abs(raw["mae"]-value)<=TIE,(name,fold))
        row = dict(scope=name, classes=(ALPHA|BETA)[name], zero_X_only=beta, dates=dates, seeds=SEEDS,
                   fold=fold, n=len(r), zero=raw["zero"], used=raw["used"], mass=float(raw["mass"]),
                   identifiable=bool(raw["used"]), t=t, E=None if beta else 1-t, interval=interval,
                   boundary=t in (0.,1.), mae=value, curve=curve, left=curve[0], equal=curve[5], right=curve[-1],
                   certificate=raw, coordinate="gamma=1-beta" if beta else "alpha")
        if fold!="full":
            y,v = parts[fold]
            row.update(held_n=len(y), held=losses(y,v,t,beta), held_grid=[losses(y,v,a,beta) for a in (0,.5,1)])
        rows[fold]=row
    return rows


def direct(f, blocks, cls, log):
    old = old_seal()["fits"][f]["I"]
    results, nested, previous = {}, {}, {}
    for name in ALPHA:
        rows = fit_scope(name,domain(blocks,cls,name))
        results[name] = rows
        key = {"aL":"A","aH":"S"}.get(name)
        if f=="30min" and name in ("a2","a3"):
            key = "LS4_"+name[1]
        if key:
            for fold, row in rows.items():
                ref = old[key][fold]
                require(row["n"]==ref["n"] and ref["dates"]==row["dates"],name)
                fields = ["t","mae"]+([] if fold=="full" else ["held"])
                previous[name+"/"+fold] = maximum([ref[k]-row[k] for k in fields])
        log(f,name,rows["full"]["t"])
    for fold in FOLDS:
        def loss(names, field="mae"):
            return sum(results[k][fold][field]*results[k][fold]["n"] for k in names)
        n = N*5*len(results["aL"][fold]["dates"])
        a,b,c,d = [v/n for v in (loss(["aL","aH"]),loss(["a0","a1","aH"]),
                                  loss(["a0","a1","a2","a3"]),loss(["aL"],"right")+loss(["aH"],"equal"))]
        require(c<=b+TIE and b<=a+TIE and a<=d+TIE,(f,fold,a,b,c,d))
        nested[fold] = dict(A2=a,B3=b,C4=c,D0=d,n=n)
    return dict(alpha=results,nested=nested,legacy=previous)


def shrinkage(blocks,cls):
    # Whitelist the three allowed fields, including truth only for the validation objective.
    subset = {key:{k:v[k] for k in ("BK","x","y")} for key,v in blocks.items()}
    return {name:fit_scope(name,domain(subset,cls,name)) for name in BETA}
