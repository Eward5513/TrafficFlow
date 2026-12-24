"""Paired score ledgers. All masks and replays are ex post and share the frozen key order."""
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
from MSTT.model.conservation import project_conservation
from MSTT.signed_projection_protocol import (ARMS, NEW, PAIRS, QC, SEEDS, group, joint, product,
                                              read, require, seal, write)
from ..counts.calibrate import correct
from ..counts.replay import DAYS, SIZE
from .replay import pack

TIE = QC["tie"]
QUANTILES = [.05,.25,.5,.75,.95,.99]
STATES = ("I","O","N0","N1")
SIGNS = (1.,-1.,1.,-1.)
CATEGORIES = ("short","hit","cross_better","cross_tie","cross_worse","reverse","still","correct_moved","correct_still")
READOUTS = ("U","F","V","four","F4","V4","R","Q","R4","Q4")


def residual(z):
    return z[:,3]-z[:,2]-z[:,0]+z[:,1]


def distribution(a):
    return dict(mean=float(a.mean()), sd=float(a.std()), q=np.quantile(a,QUANTILES).tolist(),
                min=float(a.min()), max=float(a.max()))


def conserved(r):
    a = abs(r)
    return dict(mean=float(a.mean()), p99=float(np.quantile(a,.99)), maximum=float(a.max()),
                over=int((a>1e-4).sum()), largest_index=int(a.argmax()))


def panel(errors):
    cube = errors.reshape(5,-1,SIZE).mean(2)
    seeds, daily = cube.mean(1), cube.mean(0)
    return dict(mean=float(seeds.mean()), sd=float(seeds.std(ddof=1)), seeds=seeds.tolist(),
                days=daily.tolist(), matrix=cube.tolist())


def arrays(source, a, key):
    values = []
    for seed in SEEDS:
        path = pack(source["dirs"][a.split("_")[0]],a,seed) if a else Path(source["shared"])/f"{seed}.npz"
        with np.load(path) as d:
            values.append(d[key])
    return np.concatenate(values,axis=0)


def metrics(p,y):
    e = abs(p-y)
    return dict(mae=e.mean(0).tolist(), four=float(e.mean()), rmse=float(np.sqrt((e[:,0]**2).mean())),
                inflow=panel(e[:,0]), states=panel(e.mean(1)), residual=conserved(residual(p)))


def paired(left,right):
    result = {}
    for k in ("seeds","days","matrix","mean"):
        x,y = np.asarray(left[k]),np.asarray(right[k])
        require((y>0).all() and x.shape==y.shape,k)
        diff = x-y
        result[k] = diff.tolist()
        result[k+"_pct"] = (100*diff/y).tolist()
        result[k+"_wins"] = [int((diff<0).sum()),int((diff==0).sum()),int((diff>0).sum())]
    require(all(abs(np.mean(result[k])-result["mean"])<1e-10 for k in ("days","matrix","seeds")),result)
    return result


def pairs(models):
    result = {}
    for a,b in PAIRS:
        left,right = models[a]["series"],models[b]["series"]
        diff = {k:paired(left[k],right[k]) for k in READOUTS}
        for native,suffix in (("U",""),("four","4")):
            r,q,u = [diff[k]["mean"] for k in ("R"+suffix,"Q"+suffix,native)]
            diff["decomp"+suffix] = [r,q-r,u-q,u]
            require(abs(sum(diff["decomp"+suffix][:3])-u)<1e-10,(a,b,native))
        result[a+"-"+b] = diff
    return result


def classes(d, budget):
    # Zero residual has no sign. Keep it distinct from the nonzero tiny bin.
    return np.select([budget==0,d*budget<0,abs(d)>abs(budget)],[3,0,1],default=2).astype("i1")


def strata(cls, bands, err, gain):
    def by(code, size):
        counts = np.bincount(code,minlength=size)
        totals = np.bincount(code,weights=err,minlength=size)
        net = np.bincount(code,weights=gain,minlength=size)
        require(counts.sum()==len(err) and abs(net.sum()/len(err)-gain.mean())<1e-9
                and abs(totals.sum()/len(err)-err.mean())<1e-8, "strata reconciliation")
        return [dict(n=int(n),mae=float(x/n) if n else None,gain=float(g/n) if n else None,
                     contribution=float(g/len(err))) for n,x,g in zip(counts,totals,net)]
    return dict(reach=by(cls,4),bands=by(bands,7),joint=by(7*cls+bands,28))


def direction(z,w,p,y,budget,cls,bands,common):
    d,delta = y-z,p-z
    n = len(y)
    err = abs(p-y)
    gain = abs(d)-err
    same, opposite = d*delta>0,d*delta<0
    moved, needed = delta!=0,d!=0
    # Direction and no movement are exact. Tolerance only partitions same-direction moves.
    short = same & (err>TIE) & (abs(delta)<abs(d))
    crossed = same & (err>TIE) & ~short
    masks = [short, same&(err<=TIE), crossed&(gain>TIE),
             crossed&(abs(gain)<=TIE), crossed&(gain < -TIE),
             opposite,needed&~moved,~needed&moved,~needed&~moved]
    require(np.all(sum(mask.astype("i1") for mask in masks)==1),"direction partition")
    ledger = {}
    for name,mask in zip(CATEGORIES,masks):
        g = gain[mask]
        ledger[name] = dict(n=len(g),fraction=len(g)/n,mean=float(g.mean()) if g.size else None,
                            benefit=float(g[g>0].sum()),damage=float(-g[g<0].sum()),
                            net=float(g.sum()),contribution=float(g.sum()/n))
    net = sum(v["contribution"] for v in ledger.values())
    require(abs(net-(abs(d).mean()-err.mean()))<1e-10 and
            abs(ledger["reverse"]["damage"]-abs(delta[opposite]).sum())<1e-6,"gain reconciliation")
    negative = w<0
    negative_need = cls==0
    match = negative & negative_need
    lo,hi = np.minimum(0,budget),np.maximum(0,budget)
    best = abs(d-np.clip(d,lo,hi))
    edge_gain = best-err
    def beyond(mask):
        select = mask & (edge_gain>TIE)
        return dict(n=int(select.sum()),vehicles=float(edge_gain[select].sum()),
                    contribution=float(edge_gain[select].sum()/n))
    def neg(v):
        values = -v[v<0]
        return dict(n=len(values),rate=len(values)/n,vehicles=float(values.sum()),
                    mean=float(values.mean()) if len(values) else None,max=float(values.max(initial=0.)))
    return dict(n=n,needed=int(needed.sum()),moved=int((needed&moved).sum()),same=int(same.sum()),
                opposite=int(opposite.sum()),still=int((needed&~moved).sum()),
                reverse_vehicles=float(abs(delta[opposite]).sum()),correct=int((~needed).sum()),
                tiny_moved=int((moved&(abs(delta)<=QC["small"])).sum()),
                tiny_same=int((same&(abs(delta)<=QC["small"])).sum()),
                tiny_reverse=int((opposite&(abs(delta)<=QC["small"])).sum()),
                ledger=ledger, gain=net, strict_positive=int((gain>0).sum()), strict_negative=int((gain<0).sum()),
                positive_vehicles=float(gain[gain>0].sum()),negative_vehicles=float(-gain[gain<0].sum()),
                negative=int(negative.sum()),above_one=int((w>1).sum()),near_zero=int((abs(w)<=QC["small"]).sum()),
                need_negative=int(negative_need.sum()),detected=int(match.sum()),misused=int((negative&~negative_need).sum()),
                weights=distribution(w),raw_negative=neg(z),native_negative=neg(p),allocation=distribution(abs(delta)),
                old_bound=float(best.mean()),beat_negative=beyond(negative&negative_need),
                beat_large=beyond((w>1)&(cls==1)),beat_all=beyond(np.ones(n,dtype=bool)),
                own=strata(cls,bands,err,gain),common=strata(*common,err,gain))


def extreme(a, data, split, z, w, p, y, r):
    i = int(a.argmax())
    panel_no,cell = divmod(i,SIZE)
    seed,day = divmod(panel_no,DAYS[split])
    window,road = divmod(cell,1406)
    return dict(index=i,seed=SEEDS[seed],day=data["days"][split][day],slot=11+window,
                road=data["edges"][road],z=z[i].tolist(),w=w[i].tolist(),p=p[i].tolist(),y=y[i].tolist(),
                r=float(r[i]),value=float(a[i]))


def compare_one(source,a,y,h,innov,data,lock,path,frozen,shared):
    split = source["split"]
    z,w,p = (arrays(source,a,k).reshape(-1,4) for k in ("z","w","native"))
    mean,std = [torch.tensor(v,dtype=torch.float32) for v in data["scales"][2:]]
    def replay(weights):
        q = project_conservation(torch.from_numpy(z),weights)
        return (((q-mean)/std)*std+mean).numpy().astype("f8")
    uniform = replay(torch.full_like(torch.from_numpy(w),.25))
    soft = replay(torch.from_numpy(w).softmax(-1)) if a in NEW else None
    z,w,p = (x.astype("f8") for x in (z,w,p))
    r = residual(z)
    require(np.array_equal(r,arrays(source,a,"r").ravel()) and p.shape==y.shape, a)
    results = {k:metrics(v,y) for k,v in (("U",p),("R",z),("Q",uniform))}
    if soft is not None:
        results["softmax"] = metrics(soft,y)
    adjusted = {}
    for mode,coeff in (("F",lock["cells"]["E0"]),("V",lock["cells"][a])):
        value = correct(p[:,0],h,innov,coeff)
        require(np.isfinite(value).all(),mode)
        adjusted[mode] = value
        changed = p.copy()
        changed[:,0] = value
        results[mode] = metrics(changed,y)
        require(np.allclose(results[mode]["mae"][1:],results["U"]["mae"][1:],atol=1e-12,rtol=0.),mode)
    if a=="E0":
        require(np.array_equal(adjusted["F"],adjusted["V"]),a)
    if split=="validation":
        require(abs(results["V"]["mae"][0]-lock["cells"][a]["objective"])<1e-9,a)
    series = {k:results[k]["inflow"] for k in ("R","Q","U","F","V")}
    series.update({("four" if k=="U" else k+"4"):results[k]["states"] for k in ("R","Q","U","F","V")})
    if frozen["last"]:
        end = p if frozen["epoch"]==99 else arrays(source,a+"_100","native").reshape(-1,4).astype("f8")
        results["last"] = metrics(end,y)
        if split=="validation":
            require(abs(results["last"]["mae"][0]-frozen["tail_val"])<1e-5,a)
    secondary = read(ar.cpu_root()/frozen["path"]/"by_loss"/f"{split}_sampling_metrics.json")
    require(set(secondary["per_seed"])==set(map(str,SEEDS)),a)
    fields = ("inflow_mae","outflow_mae","accumulation_start_mae","accumulation_end_mae","mae","inflow_rmse")
    by_loss = {k:[secondary["per_seed"][str(s)][k] for s in SEEDS] for k in fields}
    require(all(abs(np.mean(v)-secondary["mean"][k])<1e-8 for k,v in by_loss.items()),a)
    bands = np.searchsorted(QC["bins"],abs(r)).astype("i1")
    bands[r==0] = 6
    reach = np.column_stack([classes(y[:,j]-z[:,j],s*r) for j,s in enumerate(SIGNS)])
    if a=="E0":
        shared.update(reach=reach,bands=bands)
    ledger = {}
    for i,(state,s) in enumerate(zip(STATES,SIGNS)):
        ledger[state] = direction(z[:,i],w[:,i],p[:,i],y[:,i],r*s,reach[:,i],bands,
                                  (shared["reach"][:,i],shared["bands"]))
    l1 = abs(w).sum(1)
    alloc = abs(p-z).sum(1)
    exact = abs(r[:,None]*w).sum(1)
    error = abs(exact-abs(r)*l1)
    require(error.max()<=QC["algebra_atol"],(a,"L1"))
    diag = dict(nonnegative=float((w>=0).all(1).mean()),weight_sum=conserved(w.sum(1)-1),
                exact_l1_error=float(error.max()),native_l1_error=distribution(abs(alloc-abs(r)*l1)))
    for k,v in (("L1",l1),("Linf",abs(w).max(1)),("allocation",alloc),("residual",abs(r)),
                ("negative_count_magnitude",np.maximum(-p.min(1),0.)),("cancellation",alloc-abs(r))):
        diag[k] = dict(**distribution(v),case=extreme(v,data,split,z,w,p,y,r))
    for i,seed in enumerate(SEEDS):
        sl = slice(i*len(y)//5,(i+1)*len(y)//5)
        np.savez(pack(path,split+"_"+a,seed),reach=reach[sl],bands=bands[sl],
                 **{k:v[sl] for k,v in adjusted.items()})
    return dict(series=series,readouts=results,diagnostics=diag,channels=ledger,secondary=by_loss,
                calibration={k:paired(series[k],series["U"]) for k in ("F","V")})


def run(batch,f,req):
    path = joint(req)
    frozen = product("freeze",f)
    fit = product("fit",f)
    file = ar.verify(fit["archive"])/"lock.json"
    lock = read(file)
    require(ar.sha(file)==fit["sha"] and set(lock["cells"])==set(ARMS) and lock["frequency"]==f
            and lock["validation"]==product("validation",f),file)
    report = dict(frequency=f,request=req,frozen=frozen,lock=lock,thresholds=QC,
                  formulas="delta=p-z, r=z3-z2-z0+z1, Q and softmax(w) use the native FP32 scaler round trip")
    for split in ("validation","test"):
        source = product(split,f)
        for obj in [*source["archives"],source["keys"]]:
            ar.verify(obj)
        require(source["frequency"]==f and source["split"]==split,split)
        y = arrays(source,None,"y").reshape(-1,4).astype("f8")
        x = arrays(source,None,"x").ravel().astype("f8")
        h = arrays(source,"H","native").reshape(-1,4)[:,0].astype("f8")
        require(len(y)==len(x)==len(h)==5*DAYS[split]*SIZE and not residual(y).any(),split)
        models, shared = {}, {}
        for a in ARMS:
            models[a] = compare_one(source,a,y,h,x-(1-lock["c"])*h,batch["data"][f],lock,path,
                                    frozen["models"][a],shared)
            print("scored",f,split,a,models[a]["series"]["U"]["mean"],flush=True)
        report[split] = dict(models=models,pairs=pairs(models),n=len(y),source=source)
    write(path/"scores.json",report)
    return dict(archive=seal(path,group(batch,f).values(),f"{f} 五模型双划分、10 组配对、方向与净收益核算"))
