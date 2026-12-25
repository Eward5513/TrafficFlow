"""Equal sampling draws and frequencies. Keep each daily matrix in its original order."""
import math

import numpy as np

import data_root as dr
from experiment_archive import read, require
from ..kalman_io_bounds.reduce import ROOTS, comparison, panel, ratio
from ..kalman_io_bounds.science import FIELDS
from . import ARMS, DATES, FOCUS, FREQ, GROUPS, MODES, N, PAIRS, SEEDS, STATES, TOL
from .science import METRICS, PARTS, SIGNALS, STRATA


def quantiles(name, sources):
    result = {}
    for f in FREQ:
        values = np.empty(len(sources[f])*N, dtype="<f8")
        for i,(path,(offset,size)) in enumerate(sources[f]):
            with path.open("rb") as stream:
                stream.seek(8*offset)
                require(size == N and stream.readinto(values[i*N:(i+1)*N]) == 8*N, (name,path))
        result[f] = values
    result["all"] = np.concatenate(list(result.values()))
    return {k:dict(zip(("p50","p95","p99","max"), np.quantile(v,[.5,.95,.99,1],
                         overwrite_input=True).tolist())) for k,v in result.items()}


def panels(rows, freqs, s):
    expected = [[f,s,seed,date] for f in freqs for seed in SEEDS for date in DATES[s]]
    require([r["key"] for r in rows] == expected and all(r["n"] == N for r in rows),s)
    result = {}
    for a in ("U",*ARMS):
        table = {}
        for k in (*FIELDS,"r"):
            v = np.array([r["sums"][a+"."+k]/N for r in rows]).reshape(len(freqs),5,len(DATES[s]))
            table[k] = panel(v)
        for k,source in ROOTS.items():
            table[k] = {j:np.sqrt(v) for j,v in table[source].items()}
        result[a] = {}
        for k,v in table.items():
            item = {j:arr.mean(0).tolist() for j,arr in v.items()}
            item["sd"] = float(np.std(item["seeds"],ddof=1))
            result[a][k] = item
    return result


def reconcile(f,s,p,plan,locks):
    src = read(dr.output_root()/plan["summaries"][f]["path"]/"summary.json")[s]["panels"]
    checks = {}
    for a,b in [("U","U"),("A","KIO"),("A-X4","KIO-X4")]:
        for k,cell in p[a].items():
            for col,v in cell.items():
                checks[".".join([a,k,col])] = float(np.max(abs(np.asarray(v)-src[b][k][col])))
    if s=="validation":
        for i,a in enumerate(GROUPS):
            ref = np.mean([np.asarray(locks[v]["day_sums"])[:,i].reshape(5,4)/N
                           for v in (FREQ if f=="all" else [f])],0)
            checks["fit."+a] = float(np.max(abs(np.array(p[a]["I"]["matrix"])-ref)))
    require(max(checks.values()) <= TOL, (f,s,max(checks.items(),key=lambda it:it[1])))
    return checks


def distributions(m):
    result = {}
    for key in SIGNALS:
        x,y,xx,yy,xy,ax,ay = [m[key+"."+v] for v in ("x","y","xx","yy","xy","ax","ay")]
        sx,sy = math.sqrt(max(0,xx-x*x)),math.sqrt(max(0,yy-y*y))
        cov = xy-x*y
        result[key] = dict(x=x,y=y,sx=sx,sy=sy,ax=ax,ay=ay,cov=cov,corr=ratio(cov,sx*sy))
    return result


def merge(rows):
    layers = {}
    for k,table in rows[0]["panels"].items():
        layers[k] = {v:[math.fsum(col) for col in zip(*(r["panels"][k][v] for r in rows))] for v in table}
    cases = {}
    for r in rows:
        for name,case in r["cases"].items():
            if name not in cases or case["value"] > cases[name]["value"]:
                cases[name] = case
    return layers,cases


def close(layers, n, m):
    checks = {}
    for key, values in layers.items():
        require(sum(values["n"])==n,key)
        layer, pair = key.split(".")
        mode = pair[2:]
        a,b = pair[0]+mode,pair[1]+mode
        fields = METRICS if layer in STRATA else ("I","O") if layer=="joint" else ("I",)
        for k in fields:
            ref,alt = m[a+"."+k],m[b+"."+k]
            full = ref-alt
            if layer=="joint":
                checks[key+k] = abs(math.fsum(values[k])/n-full)
                continue
            prefix = k+"." if layer in STRATA else ""
            plus,minus,net = [np.array(values[prefix+t])/n for t in ("plus","minus","net")]
            checks[key+k] = max(abs(net.sum()-full),float(abs(plus-minus-net).max()))
            if layer in STRATA:
                left,right = [np.array(values[prefix+t])/n for t in ("left","right")]
                checks[key+k+".mae"] = max(abs(left.sum()-ref),abs(right.sum()-alt),
                                           float(abs(left-right-net).max()))
            else:
                checks[key+".sq"] = abs(sum(values["square"])/n-(m["A.I2"]-m[b+".I2"]))
    for a,names in PARTS.items():
        checks[a+".parts"] = abs(sum(m[a+".part."+k+".net"] for k in names)-(m["A.I"]-m[a+".I"]))
    require(max(checks.values())<=TOL,max(checks.items(),key=lambda it:it[1]))
    return {k:float(v) for k,v in checks.items()}


def aggregate(f,s,rows,tails,plan,locks):
    freqs = FREQ if f=="all" else (f,)
    p = panels(rows,freqs,s)
    n = N*len(rows)
    require(all(all(r[k].keys()==rows[0][k].keys() for k in ("sums","qc","offsets","panels"))
                and r["offsets"].keys()==tails.keys() for r in rows), f)
    sums = {k:math.fsum(r["sums"][k] for r in rows) for k in rows[0]["sums"]}
    m = {k:v/n for k,v in sums.items()}
    qc = {k:max((r["qc"][k] for r in rows),key=lambda v:v["max"]) for k in rows[0]["qc"]}
    require(all(v["over"]==0 for v in qc.values()),f)
    layers,cases = merge(rows)
    closure = close(layers,n,m)
    checks = reconcile(f,s,p,plan,locks)
    if s=="validation":
        require(abs(m["slope"]-np.mean([locks[v]["D"]["right"] for v in freqs]))<=TOL,f)
    for a in ("U",*ARMS):
        for k in (*FIELDS,"r"):
            require(abs(p[a][k]["mean"]-m[a+"."+k])<=TOL,(a,k))
        if a.endswith("-X4"):
            require(all(m[a+"."+k+"."+st]==0 for st in STATES for k in ("negative","below"))
                    and m[a+".four"] <= m[a[0]+".four"]+TOL and
                    all(abs(m[a[0]+"."+k]-m[a+"."+k]-m[a+".lift."+k])<=TOL for k in ("I","O")),a)
    contrasts = {pair+mode:comparison(p[pair[0]+mode],p[pair[1]+mode]) for pair in PAIRS for mode in MODES}
    contrasts["UA"] = comparison(p["U"],p["A"])
    interaction = {pair:{k:contrasts[pair+"-X4"][k]["gain"]-contrasts[pair][k]["gain"]
                         for k in (*STATES,"four")} for pair in FOCUS}
    return dict(n=n,days=len(rows),sums=sums,mean=m,tails=tails,cases=cases,signals=distributions(m),
                panels=p,contrasts=contrasts,interaction=interaction,layers=layers,qc=qc,
                closure=closure,reconciliation=checks)
