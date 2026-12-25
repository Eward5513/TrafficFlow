"""Reduce matched draws after readback, including synchronized deletions and historical checks."""
import numpy as np

import data_root as dr
from experiment_archive import read, require
from ..kalman_io_bounds.reduce import panel
from ..high703_r2_ac.reduce import wins
from . import DATES, FREQ, LAYERS, N, POLICIES, SEEDS, STAGES, TOL


def macro(x):
    v = {k:a.mean(0).tolist() for k,a in panel(x).items()}
    v["sd"] = float(np.std(v["seeds"],ddof=1))
    require(abs(v["mean"]-x.mean())<=TOL,"macro")
    return v


def paired(rows,name,shape,values):
    x,y = values[:,:2,0].T.reshape(2,*shape)
    g = np.array([r["gains"][name] for r in rows]).reshape(shape)
    require(abs(x-y-g).max()<=TOL,name)
    a,b,gain = map(macro,(x,y,g))
    result = dict(two=a,three=b,G=gain,relative=100*gain["mean"]/a["mean"],
                  metrics=values.reshape(*shape,2,6).mean(1).mean(1).mean(0).tolist())
    result["wins"],result["strict"],result["omit"] = {},{},{}
    for k,v in (("blocks",g),("sync",g.mean(0)),("days",g.mean((0,1))),
                ("seeds",g.mean((0,2))),("frequency",g.mean((1,2)))):
        result["wins"][k] = wins(v,TOL)
        result["strict"][k] = wins(v,0)
        if v.ndim==1 and v.size>1:
            omitted = (v.sum()-v)/(v.size-1)
            result["omit"][k] = [float(omitted.min()),float(omitted.max())]
    for k,j in (("worst",int(g.argmin())),("best",int(g.argmax()))):
        result[k] = [rows[j]["key"],float(g.ravel()[j])]
    layers = result["layers"] = {}
    total = N*len(rows)
    low = np.sum([r["layers"][name]["half"][0] for r in rows],axis=0)
    for group,labels in LAYERS.items():
        cells = np.sum([r["layers"][name][group] for r in rows],axis=0)
        require(cells[:,0].sum()==(total if group=="half" else total//2)
                and abs(cells[:,3].sum()/total-gain["mean"])<=TOL,(name,group))
        if group=="half":
            require(abs(cells[:,1].sum()/total-a["mean"])<=TOL and
                    abs(cells[:,2].sum()/total-b["mean"])<=TOL and cells[1,3]==0,name)
        else:
            require(np.max(abs(cells.sum(0)-low))/total<=TOL,(name,group))
        layers[group] = {}
        for label,(n,left,right,net) in zip(labels,cells,strict=True):
            require(abs(left-right-net)/max(n,1)<=TOL,(name,group,label))
            layers[group][label] = dict(n=int(n),two=float(left/n) if n else None,three=float(right/n) if n else None,
                    G=float(net/n) if n else None,contribution=float(net/total))
    require(abs(layers["half"]["低半"]["G"]/2-gain["mean"])<=TOL,name)
    return result


def controls(plan,f,s,pairs):
    base = read(dr.output_root()/plan["ac"]["summaries"][s][f]["path"]/"summary.json")
    result = {}
    for w in POLICIES:
        for stage in STAGES:
            name = w+"."+stage
            error = abs(pairs[name]["two"]["mean"]-base["metrics"][name]["I"]["mae"])
            require(error<=TOL,(f,s,name,error))
            result[name] = error
        if s=="validation" and f!="all":
            value = pairs[w+".P"]["layers"]["half"]["低半"]["three"]
            require(abs(value-plan["locks"][f]["validation_low"][w])<=TOL,(f,w,value))
    if s=="test":
        # Published display precision only. No reference value is used for a prediction.
        i = (*FREQ,"all").index(f)
        tests = [
            ("EQ.ZC","two",("2.3773181372","2.4139266437","2.3629929070","2.2759620244","2.3575499281")[i]),
            ("FIX.ZC","two",("2.3785990626","2.4113832705","2.3629852624","2.2761845409","2.3572880341")[i]),
            ("EQ.QA","three",("2.38235455","2.42088469","2.36733671","2.27951148","2.36252186")[i]),
            ("FIX.QA","three",("2.38342122","2.41800805","2.36707186","2.27956009","2.36201530")[i])]
        if f=="all":
            tests.extend([("EQ.RC","two","2.3581153409"),("FIX.RC","two","2.3578490172")])
        if f=="30min":
            tests.extend([("EQ.RA","two","2.379286904"),("EQ.RA","three","2.378428218"),
                          ("EQ.ZA","two","2.379120809"),("EQ.ZA","three","2.378323843")])
        for name,arm,display in tests:
            v = pairs[name][arm]["mean"]
            require(round(v,len(display.split(".")[1]))==float(display),(f,name,arm,v,display))
            result[name+"."+arm+".display"] = display
    return result


def aggregate(plan,f,s,rows,reads):
    freqs = FREQ if f=="all" else [f]
    keys = [[v,s,seed,date] for v in freqs for seed in SEEDS for date in DATES[s]]
    shape = (len(freqs),5,len(DATES[s]))
    require(keys==[r["key"] for r in rows]==[r["key"] for r in reads] and all(
        r["inputs"]==u["inputs"] and u["outputs"]==4 and u["pairs"]==2 and u["points"]==N
        and u["stages"]==list(STAGES) for r,u in zip(rows,reads,strict=True)),(s,f))
    for date in DATES[s]:
        require(len({r["truth"] for r in rows if r["key"][-1]==date})==1,date)
    pairs,steps,attribution = {},{},{}
    for w in POLICIES:
        g = {}
        for stage in STAGES:
            name = w+"."+stage
            values = np.asarray([[r["metrics"][w+"."+n+"."+stage] for n in ("2","3")] for r in rows])
            pairs[name] = paired(rows,name,shape,values)
            g[stage] = pairs[name]["G"]["mean"]
        changes = [g["P"],g["QC"]-g["P"],g["RC"]-g["QC"],g["ZC"]-g["RC"]]
        require(abs(sum(changes)-g["ZC"])<=TOL,w)
        steps[w] = dict(changes=changes,Q_C_minus_A=g["QC"]-g["QA"],Z_C_minus_A=g["ZC"]-g["ZA"])
        att = np.mean([r["attribution"][w] for r in rows],axis=0)
        require(abs(att[0]+att[1]-g["QC"])<=TOL,w)
        attribution[w] = att.tolist()
    cases = {k:(max if k.endswith("best") else min)((r["cases"][k] for r in rows),key=lambda v:v["gain"])
             for k in rows[0]["cases"]}
    source,identity = {},0.
    for k in rows[0]["qc"]:
        values = [r["qc"][k] for r in rows]
        if k.startswith("source."):
            peak = max(values,key=lambda v:v["max"])
            source[k] = dict(peak=peak["max"],at=peak["at"],first=next((v["first"] for v in values if v["first"]),None),
                             **{v:sum(z[v] for z in values) for v in ("count","different","total","above_1e_10","above_1e_6")})
        elif not k.endswith("native"):
            identity = max(identity,max(v["max"] for v in values))
    back = max(max(v["max"] for k,v in r["checks"].items() if not k.startswith("source.")) for r in reads)
    flow = max(max(r["flow"].values()) for r in rows)
    require(max(identity,back)<=TOL,(identity,back))
    return dict(frequency=f,split=s,keys=keys,n=N*len(rows),outputs=len(rows)*4,comparisons=len(rows)*2,
                pairs=pairs,steps=steps,attribution=attribution,cases=cases,source=source,identity=identity,
                readback=back,recount=max(r["stats"] for r in reads),flow=flow,controls=controls(plan,f,s,pairs))
