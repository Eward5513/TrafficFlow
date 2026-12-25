"""Exact pooled tails and paired macro means, including synchronized deletions."""
import math

import numpy as np

import data_root as dr
from experiment_archive import read, require
from ..kalman_io_bounds.reduce import panel
from ..kalman_io_bounds.science import residual
from . import DATES, FIELDS, FREQ, LAYERS, N, POLICIES, SEEDS, SOURCE_TOL, STAGES, TOL
from .science import GROUP
from .sources import old


def quantiles(name,files):
    """One endpoint per task. Never fold a block percentile into a population percentile."""
    count = len(files[FREQ[0]])*N
    values = np.empty((4,count*4))
    res = np.empty(count*4)
    for i,f in enumerate(FREQ):
        for j,path in enumerate(files[f]):
            sl = slice(count*i+N*j,count*i+N*(j+1))
            data = old.members(path,["y",name])
            values[:,sl] = data[name]-data["y"]
            res[sl] = abs(residual(data[name]))
    extra = (values[0]-values[1],(values[0]+values[1])/2)
    result = {}
    for i,f in enumerate((*FREQ,"all")):
        sl = slice(count*i,count*(i+1)) if i<4 else slice(None)
        fields = [*values[:,sl],values[:,sl],*(a[sl] for a in extra),res[sl]]
        result[f] = {k:np.quantile(abs(a),[.95,.99],overwrite_input=True).tolist()
                     for k,a in zip((*FIELDS,"res"),fields,strict=True)}
    return result


def wins(x,tol):
    return [int((x>tol).sum()),int((abs(x)<=tol).sum()),int((x< -tol).sum())]


def paired(rows,name,freqs,s):
    shape = (len(freqs),5,len(DATES[s]))
    a,c = [np.array([r["mae"][name+k] for r in rows]).reshape(shape) for k in "AC"]
    g = np.array([r["gain"][name] for r in rows]).reshape(shape)/N
    require(abs(a-c-g).max()<=TOL,name)
    result = {}
    for label,v in (("A",a),("C",c),("G",g)):
        item = {k:val.mean(0).tolist() for k,val in panel(v).items()}
        item["sd"] = float(np.std(item["seeds"],ddof=1))
        item["by_frequency"] = v.mean((1,2)).tolist()
        require(abs(item["mean"]-math.fsum(v.ravel())/v.size)<=TOL,label)
        result[label] = item
    require(abs(result["A"]["mean"]-result["C"]["mean"]-result["G"]["mean"])<=TOL,name)
    result["relative"] = 100*result["G"]["mean"]/result["A"]["mean"]
    result["positive_frequencies"] = int((g.mean((1,2))>0).sum())
    result["omissions"] = {}
    result["wins"] = {}
    for label,arr in (("days",g.mean((0,1))),("seeds",g.mean((0,2))),("frequency",g.mean((1,2))),
                      ("synchronous",g.mean(0)),("blocks",g)):
        result["wins"][label] = [wins(arr,0.),wins(arr,TOL)]
        if arr.ndim==1 and arr.size>1:
            omit = (arr.sum()-arr)/(arr.size-1)
            result["omissions"][label] = dict(values=omit.tolist(),range=[float(omit.min()),float(omit.max())],
                 flip=bool(np.any(np.sign(omit)!=np.sign(g.mean()))))
    i = int(g.argmin())
    result["worst"] = [rows[i]["key"],float(g.ravel()[i])]
    result["point_counts"] = np.sum([v["wins"][name] for v in rows],0).tolist()
    result["layers"] = {}
    for k,names in LAYERS.items():
        sums = np.sum([r["layer"][name][k] for r in rows],0)
        total = N*len(rows)
        require(sums[:,0].sum()==total and abs(sums[:,7].sum()/total-g.mean())<=TOL
                and np.array_equal(sums[:,[3,4,8,9]].sum(0),result["point_counts"])
                and abs(sums[:,1].sum()/total-a.mean())<=TOL and abs(sums[:,2].sum()/total-c.mean())<=TOL,k)
        layer = {}
        for v,lbl in zip(sums,names,strict=True):
            d = dict(zip(GROUP,v.tolist()))
            n = d["n"]
            d.update(share=n/total,A=d["A"]/n if n else None,C=d["C"]/n if n else None)
            for key in ("positive","negative","gain"):
                d[key] /= total
            layer[lbl] = d
        result["layers"][k] = layer
    road = np.array([r["road"][name] for r in rows]).reshape(*shape,1406).mean((1,2))/N
    require(abs(road.sum(1)-g.mean((1,2))).max()<=TOL,name)
    avg = road.mean(0)
    order = np.argsort(-avg,kind="stable")
    worst = np.argsort(avg,kind="stable")
    result["roads"] = dict(mean=avg.tolist(),positive=int((avg>0).sum()),always=int((road>0).all(0).sum()),
        negative=int((avg<0).sum()),top=order[:10].tolist(),bottom=worst[:10].tolist(),
        top10=float(avg[order[:10]].sum()),bottom10=float(avg[worst[:10]].sum()),
        drop10=float(avg[order[10:]].sum()*1406/1396),
        single_range=[float((avg.sum()-b)*1406/1405) for b in (avg.max(),avg.min())])
    return result


def reconcile(plan,f,s,rows):
    old_scores = read(dr.output_root()/plan["bare"]["summaries"][f]["path"]/"summary.json")[s]["panels"]
    scores = {}
    for k in ("A","C","A-X4","C-X4"):
        matrix = np.array([r["bare"][k] for r in rows]).reshape(-1,5,len(DATES[s])).mean(0)
        require(abs(matrix-old_scores[k]["I"]["matrix"]).max()<=TOL,(f,k))
        scores[k] = float(matrix.mean())
    for row in rows:
        for w in POLICIES:
            for step,ref in row["history"][w].items():
                require(abs(ref-row["mae"][w+"."+step])<=SOURCE_TOL["identity"],(row["key"],step))
    return scores


def extrema(tables,keys):
    # Only the 30min origin has a Coop5 comparison. Require every applicable
    # check, including a complete set on each date and draw of that frequency.
    names = set().union(*(v.keys() for v in tables))
    common = {k for k in names if not k.startswith(("coop_", "AS_coop_"))}
    for v,key in zip(tables,keys,strict=True):
        require(set(v)==(names if key[0]=="30min" else common),key)
    result = {}
    for name in sorted(names):
        values = [v[name] for v in tables if name in v]
        result[name] = dict(max(values,key=lambda r:r["max"]),
                            first=next((r["first"] for r in values if r["first"]),None))
    return result


def aggregate(plan,f,s,rows,reads,tails):
    freqs = FREQ if f=="all" else [f]
    keys = [[v,s,seed,date] for v in freqs for seed in SEEDS for date in DATES[s]]
    require(keys==[r["key"] for r in rows]==[r["key"] for r in reads] and
            all(r["inputs"]==u["inputs"] and u["outputs"]==8 and u["points"]==N
                for r,u in zip(rows,reads,strict=True)),(s,f))
    for date in DATES[s]:
        require(len({r["truth"] for r in rows if r["key"][-1]==date})==1,date)
    metrics,diagnostics,cases = {},{},{}
    for row in rows:
        for name,v in row["cases"].items():
            if name not in cases or cases[name]["value"]<v["value"]:
                cases[name] = v
    for name in sorted(rows[0]["metrics"]):
        raw = np.array([r["metrics"][name] for r in rows])
        by_freq = raw.reshape(len(freqs),5,len(DATES[s]),len(FIELDS),3).mean(1).mean(1)
        require(abs(by_freq.mean(0)-raw.mean(0)).max()<=TOL,name)
        values = by_freq.mean(0)
        rmse = np.sqrt(by_freq[:,:,1]).mean(0)
        metrics[name] = {field:dict(mae=float(v[0]),mse=float(v[1]),rmse=float(rmse[j]),bias=float(v[2]),
                              p95=tails[name][f][field][0],p99=tails[name][f][field][1])
                         for j,(v,field) in enumerate(zip(values,FIELDS,strict=True))}
        rec = diagnostics[name] = {}
        for field in ("res","adjacent","negative","below","comp"):
            a = np.asarray([r["diagnostics"][name][field] for r in rows])
            b = a.sum(0)
            if a.ndim==2:
                b[1] = a[:,1].max()
            else:
                b[:,2] = a[:,:,2].max(0)
            rec[field] = b.tolist()
        rec["p99"] = tails[name][f]["res"][1]
    pairs = {w+"."+st:paired(rows,w+"."+st,freqs,s) for w in POLICIES for st in "QRZ"}
    for n,v in pairs.items():
        for k in "AC":
            require(abs(v[k]["mean"]-metrics[n+k]["I"]["mae"])<=TOL,n)
    return dict(frequency=f,split=s,blocks=len(rows),n=len(rows)*N,outputs=len(rows)*8,keys=keys,
        metrics=metrics,diagnostics=diagnostics,cases=cases,pairs=pairs,bare=reconcile(plan,f,s,rows),
        qc=extrema([v["qc"] for v in rows],keys),readback=extrema([v["checks"] for v in reads],keys),
        readback_stats=max(v["stats"] for v in reads))
