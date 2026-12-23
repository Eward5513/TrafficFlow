"""Physical diagnostics only on sealed, keyed readouts. The two oracles never feed calibration."""
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
from MSTT.model.conservation import project_conservation
from MSTT.model.projection_teacher import allocation, geometry
from MSTT.projection_aux_protocol import (ARMS, FREQ, PAIRS, SEEDS, SPEC, group, joint, product,
                                           read, require, seal, write)
from ..counts.calibrate import correct
from ..counts.replay import DAYS, SIZE
from .replay import pack

TIE = 1e-8
BINS = [SPEC["epsilon"],1e-3,1e-2,1e-1,1.]
QUANTILES = [.05,.25,.5,.75,.95,.99]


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


def difference(left,right):
    matrix = np.asarray(left["matrix"])-right["matrix"]
    days = matrix.mean(0)
    seeds = matrix.mean(1)
    gain = left["mean"]-right["mean"]
    require(abs(gain-days.mean()) < 1e-10 and abs(gain-seeds.mean()) < 1e-10, "pairing")
    return dict(mean=gain, percent=100*gain/left["mean"], sd=float(seeds.std(ddof=1)),
                days=days.tolist(), seeds=seeds.tolist(), matrix=matrix.tolist(),
                positive_days=int((days>0).sum()), positive_seeds=int((seeds>0).sum()),
                leave_day_out=((days.sum()-days)/(len(days)-1)).tolist())


def task_scores(z,y,mask=None):
    if mask is not None:
        if not mask.any():
            return None
        z,y = z[mask],y[mask]
    e = abs(z-y)
    return dict(n=len(e), channels=e.mean(0).tolist(), inflow=float(e[:,0].mean()), mae=float(e.mean()),
                negative=(z<0).mean(0).tolist(), negative_rate=float((z<0).mean()),
                rmse=float(np.sqrt(np.mean(e[:,0]**2))), residual=conserved(residual(z)))


def weight_scores(w,wa,wb,m,mask):
    if not mask.any():
        return dict(n=0)
    out = dict(n=int(mask.sum()))
    for name,v in (("native",w),("A",wa),("B",wb)):
        out[name] = [dict(**distribution(c), low=float((c<.01).mean()), high=float((c>.99).mean()))
                     for c in v[mask].T]
    for actual,v in (("native",w),("uniform",.25)):
        for target,t in (("A",wa),("B",wb)):
            e = abs((v-t)[mask])
            out[actual+"_"+target] = dict(mse=float(np.mean(e**2)),mae=float(e.mean()),
                                          channel_mse=(e**2).mean(0).tolist(), channel_mae=e.mean(0).tolist(),
                                          vehicles=(e*m[mask,None]).mean(0).tolist())
    return out


def teachers(z,y,native):
    """No weights assigned in the guard band. Full-population scores use the native fallback."""
    n = len(y)
    wa,wb = np.zeros_like(z),np.zeros_like(z)
    multiple,variable,disagree,improve = [np.zeros(n,dtype=bool) for _ in range(4)]
    width = np.zeros(n)
    pred_a,pred_b = native.copy(),native.copy()
    errors = {}
    for start in range(0,n,SIZE):
        sl = slice(start,start+SIZE)
        raw,truth = torch.from_numpy(z[sl]),torch.from_numpy(y[sl])
        r,m,d,s = geometry(raw,truth)
        valid = m[:,0] > BINS[0]
        if not valid.any():
            continue
        i = start+valid.nonzero().flatten().numpy()
        r,m,d,raw,truth = [v[valid] for v in (r,m,d,raw,truth)]
        a,b = allocation(d,m,"mse4"),allocation(d,m,"mae4_inflow")
        va,vb = a/m,b/m
        pa,pb = raw+r.sign()*s*a, raw+r.sign()*s*b
        ea,eb = (pa-truth).abs(),(pb-truth).abs()
        capacity = d.clamp_min(0)
        low = (m-(capacity.sum(-1,keepdim=True)-capacity)).clamp_min(0)
        high = torch.minimum(m,capacity)
        span = high-low
        width[i] = span[:,0].numpy()
        multiple[i] = (span.max(-1).values > TIE).numpy()
        variable[i] = (span[:,0] > TIE).numpy()
        disagree[i] = ((va-vb).abs().amax(-1)>TIE).numpy()
        improve[i] = (ea[:,0]-eb[:,0] > TIE).numpy()
        optimum = 2*(-d).clamp_min(0).sum(-1)
        end = raw[:,0]+r[:,0]
        distance = (torch.minimum(raw[:,0],end)-truth[:,0]).clamp_min(0)+(truth[:,0]-torch.maximum(raw[:,0],end)).clamp_min(0)
        def record(name,value):
            maximum = float(value.abs().amax())
            require(np.isfinite(maximum) and maximum <= TIE,(name,start,maximum))
            errors[name] = max(errors.get(name,0.),maximum)
        record("sum_d",d.sum(-1,keepdim=True)-m)
        record("mse_order",(ea.square().mean(-1)-eb.square().mean(-1)).clamp_min(0))
        record("inflow_order",(eb[:,0]-ea[:,0]).clamp_min(0))
        record("interval_distance",eb[:,0]-distance)
        for tag,p,v,x,e in (("A",pa,va,a,ea),("B",pb,vb,b,eb)):
            record(tag+"_simplex",v.sum(-1)-1.)
            record(tag+"_mass",x.sum(-1,keepdim=True)-m)
            record(tag+"_bounds",torch.maximum(low-x,x-high).clamp_min(0))
            record(tag+"_direction",p-raw-r*s*v)
            record(tag+"_conservation",(p*s).sum(-1))
            record(tag+"_mae",e.sum(-1)-optimum)
            require((v>=0).all() and torch.isfinite(p).all(),tag)
        wa[i],wb[i] = va.numpy(),vb.numpy()
        pred_a[i],pred_b[i] = pa.numpy(),pb.numpy()
    r = residual(z)
    m = abs(r)
    valid = m>BINS[0]
    diff = abs(pred_a[:,0]-y[:,0])-abs(pred_b[:,0]-y[:,0])
    need = np.sign(r)*(y[:,0]-z[:,0])
    flags = dict(multiple=multiple, variable=variable, disagree=disagree, improve=improve,
                 material=(diff>=.01), reachable=(need>=-TIE)&(need<=m+TIE), reverse=need < -TIE,
                 short=need > m+TIE)
    counts = {k:int((v&valid).sum()) for k,v in flags.items()}
    n_valid = int(valid.sum())
    require(sum(counts[k] for k in ("reachable","reverse","short")) == n_valid,"interval coverage")
    stats = dict(n=n, valid=n_valid, protected=n-n_valid, zero=int((m==0).sum()), near=int((m<=.001).sum()),
                 positive=int((r>0).sum()), negative=int((r<0).sum()), maximum_errors=errors, counts=counts,
                 rates={k:v/n_valid if n_valid else None for k,v in counts.items()},
                 width=distribution(width[valid]) if n_valid else None, gain=distribution(diff[valid]) if n_valid else None)
    return stats,wa,wb,pred_a,pred_b,dict(**flags,valid=valid,width=width,band=np.searchsorted(BINS,m).astype("u1"))


def strata(band,disagree,valid,columns):
    rows = {}
    for name,mask in [(f"bin_{i}",band==i) for i in range(6)]+[("disagree",disagree),("other",~disagree)]:
        item = dict(n=int(mask.sum()),share=float(mask.mean()),valid=int((mask&valid).sum()))
        for k,v in columns.items():
            part = v[mask&valid if k.startswith("weight") else mask]
            item[k] = float(part.mean()) if len(part) else None
            item[k+"_contribution"] = float(part.sum()/len(mask))
        rows[name] = item
    return rows


def arrays(source, a, key):
    values = []
    for seed in SEEDS:
        path = pack(source["dirs"][a.split("_")[0]],a,seed) if a else Path(source["shared"])/f"{seed}.npz"
        with np.load(path) as d:
            values.append(d[key])
    return np.concatenate(values,axis=0)


def one(source, a, y, h, innovation, data, lock, path, frozen, shared):
    z,w,native = (arrays(source,a,k).reshape(-1,4) for k in ("z","w","native"))
    mean,std = [torch.tensor(v,dtype=torch.float32) for v in data["scales"][2:]]
    q = project_conservation(torch.from_numpy(z),torch.full_like(torch.from_numpy(w),.25))
    uniform = (((q-mean)/std)*std+mean).numpy().astype("f8")
    z,w,native = (x.astype("f8") for x in (z,w,native))
    r = residual(z)
    require(np.array_equal(r,arrays(source,a,"r").ravel()),a)
    theory,wa,wb,pa,pb,flags = teachers(z,y,native)
    valid,div = flags["valid"],flags["disagree"]
    predictions = dict(raw=z,uniform=uniform,native=native,teacher_A=pa,teacher_B=pb)
    observed = {k:task_scores(p,y) for k,p in predictions.items()}
    guard = {k:task_scores(p,y,~valid) for k,p in predictions.items()}
    strict = {k:task_scores(p,y,valid) for k,p in predictions.items()}
    differing = {k:task_scores(p,y,div) for k,p in predictions.items()}
    weights = weight_scores(w,wa,wb,abs(r),valid)
    subset = weight_scores(w,wa,wb,abs(r),div)
    err = abs(native-y)
    inflow = native[:,0]
    u = err[:,0]
    series = dict(U=panel(u),four=panel(err.mean(1)))
    residuals = {"U":observed["native"]["residual"]}
    adjusted = {}
    for mode,coeff in (("F",lock["cells"]["E0"]),("V",lock["cells"][a])):
        corrected = correct(inflow,h,innovation,coeff)
        require(np.isfinite(corrected).all(),mode)
        series[mode] = panel(abs(corrected-y[:,0]))
        residuals[mode] = conserved(residual(native)-(corrected-inflow))
        adjusted[mode] = corrected
    if a=="E0":
        require(np.array_equal(adjusted["F"],adjusted["V"]),a)
    if source["split"]=="validation":
        require(abs(series["V"]["mean"]-lock["cells"][a]["objective"]) < 1e-9, a)
    tail = None
    if source["split"]=="test" and frozen["last"]:
        end = native if frozen["epoch"] == 99 else arrays(source,a+"_100","native").reshape(-1,4).astype("f8")
        tail = dict(scores=task_scores(end,y),inflow=panel(abs(end[:,0]-y[:,0])))
    cols = dict(native=u, native4=err.mean(1), oracle_gain=u-abs(pb[:,0]-y[:,0]),
                uniform_gain=abs(uniform[:,0]-y[:,0])-u, gap=abs(pa[:,0]-y[:,0])-abs(pb[:,0]-y[:,0]),
                weight_AB=abs(wa-wb).mean(1), weight_A=abs(w-wa).mean(1), weight_B=abs(w-wb).mean(1))
    if a=="E0":
        shared.update(band=flags["band"],disagree=div,baseline=u)
    cols["gain_vs_E0"] = shared["baseline"]-u
    own = strata(flags["band"],div,valid,cols)
    common = strata(shared["band"],shared["disagree"],valid,cols)
    for seed,sl in zip(SEEDS,np.array_split(np.arange(len(y)),5)):
        sel = slice(int(sl[0]),int(sl[-1])+1)
        # Keep only genuine oracle weights. valid locates them in the dense population.
        np.savez(pack(path,source["split"]+"_"+a,seed), A=wa[sel][valid[sel]], B=wb[sel][valid[sel]],
                 **{k:v[sel] for k,v in {**flags,**adjusted}.items()})
    bad = np.flatnonzero(abs(residual(native))>1e-4)
    if len(bad):
        write(path/f"violations_{source['split']}_{a}.json",[
            dict(index=int(i),z=z[i].tolist(),w=w[i].tolist(),native=native[i].tolist()) for i in bad])
        raise ValueError(("native residual exceeds 1e-4",a,len(bad),int(bad[0])))
    return dict(theory=theory, full=observed, valid=strict, guard=guard, different=differing, weights=weights,
                disagreement_weights=subset, series=series, residuals=residuals, tail=tail, own=own, common=common,
                calibration={l+"-"+r:difference(series[l],series[r]) for l,r in (("U","F"),("U","V"),("F","V"))})


def compare(models):
    pairs = {}
    for left,right in PAIRS:
        a,b = models[left],models[right]
        out = pairs[left+"-"+right] = {k:difference(a["series"][k],b["series"][k]) for k in ("U","F","V","four")}
        out["channels"] = (np.array(a["full"]["native"]["channels"])-b["full"]["native"]["channels"]).tolist()
        out["gain_change"] = {k:out[k]["mean"]-out["U"]["mean"] for k in ("F","V")}
        for metric,mode in (("inflow","U"),("mae","four")):
            def parts(m):
                r,q,n = [m["full"][k][metric] for k in ("raw","uniform","native")]
                return np.array([r,q-r,n-q])
            accounting = parts(a)-parts(b)
            require(abs(accounting.sum()-out[mode]["mean"]) < 1e-10,(left,right,mode))
            out[mode]["components"] = accounting.tolist()
        if a["tail"] and b["tail"]:
            out["last"] = difference(a["tail"]["inflow"],b["tail"]["inflow"])
        out["common"] = {}
        for k,x in a["common"].items():
            v = b["common"][k]
            require(x["n"] == v["n"],k)
            out["common"][k] = dict(n=x["n"],share=x["share"],
                                    gain=x["native"]-v["native"] if x["n"] else None,
                                    contribution=x["native_contribution"]-v["native_contribution"])
        require(abs(sum(out["common"][f"bin_{i}"]["contribution"] for i in range(6))-out["U"]["mean"]) < 1e-10,left)
    return pairs


def run(batch,f,req):
    path = joint(req)
    fit = product("fit",f)
    lock_file = ar.verify(fit["archive"])/"lock.json"
    require(ar.sha(lock_file) == fit["sha"], f)
    lock = read(lock_file)
    frozen = product("freeze",f)
    result = dict(frequency=f,models=frozen["models"],fit=lock,request=req,sources={},freeze=frozen["archive"])
    for split in ("validation","test"):
        src = product(split,f)
        result["sources"][split] = src
        for obj in src["archives"]+[src["keys"]]:
            ar.verify(obj)
        y = arrays(src,None,"y").reshape(-1,4).astype("f8")
        x = arrays(src,None,"x").ravel().astype("f8")
        h = arrays(src,"H","native")[...,0].ravel().astype("f8")
        require(len(y) == len(x) == len(h) == DAYS[split]*SIZE*5 and np.isfinite(h).all(),f)
        innovation = x-(1-lock["c"])*h
        shared,models = {},{}
        for a in ARMS:
            models[a] = one(src,a,y,h,innovation,batch["data"][f],lock,path,frozen["models"][a],shared)
            print("scored",split,f,a,models[a]["series"]["U"]["mean"],flush=True)
        result[split] = dict(models=models,pairs=compare(models),points=len(y))
    check = [2.4433833,2.4399553,2.4094137,2.3548150][FREQ.index(f)]
    require(abs(result["test"]["models"]["E0"]["series"]["U"]["mean"]-check)<1e-6,(f,"E0 provenance"))
    write(path/"scores.json",result)
    write(path/"qc.json",dict(tie=TIE,bins=BINS,quantiles=QUANTILES,fit=fit,request=req,
                              layout="A/B FP64 oracle weights at valid indices only. F/V are inflows. Dense order follows split keys."))
    return dict(archive=seal(path,group(batch,f).values(),f"{f} 两划分理论标签、逐点配对及 U/F/V 验收"))
