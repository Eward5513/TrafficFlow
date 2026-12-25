"""Read only sealed choices. Keep calibration, model swaps and post-processing distinct."""
from pathlib import Path

import numpy as np

import experiment_archive as ar
from experiment_archive import read, record, require, sha
from analysis.mstt_timee_as_fusion4.protocol import pack
from analysis.mstt_timee_fusion4.audit import block_values, paired
from analysis.mstt_timee_fusion4.continuation_points import ANCHORS, PARTITIONS, slices, measure
from analysis.mstt_timee_fusion4.metrics import physical, dimensions
from MSTT.frozen.protocol import DAYS, FREQ, SEEDS, digest
from MSTT.fusion4.protocol import progress
from MSTT.fjs.protocol import (GROUPS, JOBS, archive, checked, ctl, local, name, opened, product, receipt)
from MSTT.fjs.publication import independent
from MSTT.fjs.sources import load
from MSTT.fjs.training import mix

TIE = 1e-10


def experts(s,z,f,g,split):
    if g=="A":
        return None
    key = name(f,g)
    sel = z["training"][g]["P" if g=="J3" else "Q"]
    if split=="validation":
        path = product(s,key+"-training")/sel["target"]/"validation.npz"
        require(sha(path)==sel["replay"]["validation"],path)
    else:
        path = local(s,f)/(g+"-test")/"experts.npz"
    with np.load(path) as v:
        require(int(v["step"])==sel["step"] and str(v["digest"])==sel["digest"] and
                v["coef"].tolist()==(sel["coef"] if split=="validation" else z["params"][g]),path)
        return {k:v[k] for k in "HL"}


def shrink(d,beta):
    cls = d["cls"]
    require(beta[0]==0 and 0<=beta[1]<=1,beta)
    return np.where((d["x"]==0)&(cls<2),np.take(beta,np.minimum(cls,1)),1.)


def terminal(s,f,g):
    z = opened(s)["selected"][f]
    d = load(s,f,"test")
    root = local(s,f)/(g+"-test")
    root.mkdir(exist_ok=True)
    key = name(f,g)
    pair = experts(s,z,f,g,"test") if g in JOBS else {}
    overrides = {k:v[...,0,0] for k,v in pair.items()} if pair else None
    p,q = mix(d,z["params"][g],z["ref"]["c"],overrides)
    r2 = q*shrink(d,z["ref"]["historical"]["beta"])
    pack(root/"physical.npz",P=p,Q=q,R2=r2)
    record(root/"blocks.json",{k:block_values(v-d["y"],"test").tolist() for k,v in dict(P=p,Q=q,R2=r2).items()})
    archive(s,key+"-test",root,dict(selection=z["training"][g],training=receipt(key+"-training"),
            validation=receipt(key+"-validation"),source=receipt(name(f,"origin")),seal=receipt("seal"),
            runs=[s["jobs"][key]["result_rel"]]))


def specs(z):
    c = z["ref"]["c"]
    for m,v in z["params"].items():
        yield m,v,c,m if m in JOBS else "",False
    hist = z["ref"]["historical"]
    old,k,w = hist["kalman"]
    yield "T",[0,0,1,0],c,"",False
    yield "P_equal",[.5,.5,1,0],c,"",False
    yield "3_old",[.5,0,k,w],old,"",False
    yield "3_alpha",[hist["alpha"],0,k,w],old,"",False
    yield "0_cal",[.5,.5,*z["ref"]["origin"]],c,"",False
    for m in ("A","A_cal"):
        yield m,[.5,.5,*z["ref"][m]],c,"A",False
    for g in JOBS:
        v = z["params"][g]
        for mask in ("H","L","HL"):
            yield g+"_back"+mask,v,c,g,mask
        yield g+"_neutral",[.5,.5,1,.5],c,g,False
        yield g+"_omitL",[v[0],0,*v[2:]],c,g,False


def stats(p,x,y,groups):
    result = dict(U=measure(p,x,y,y.size))
    e = p-y
    ae = abs(e)
    for label,mask in groups.items():
        if label=="U":
            continue
        n = int(mask.sum())
        if not n:
            continue
        loss = np.sum(ae,where=mask)
        result[label] = dict(n=n,share=n/y.size,mae=loss/n,contribution=loss/y.size,bias=np.sum(e,where=mask)/n)
    for part in PARTITIONS:
        require(sum(result[k]["n"] for k in part)==y.size and
                abs(sum(result[k]["contribution"] for k in part)-result["U"]["mae"])<TIE,part)
    require(result["C3small"]["n"]+result["C3large"]["n"]==result["C3"]["n"],"C3")
    return result


def physics(pair,x):
    return {tag:physical(pair[...,i,:].astype(float).reshape(-1,4),x.ravel())
            for i,tag in enumerate(("final","raw"))}


def analyze(s,f,z,split,folder):
    folder.mkdir(parents=True,exist_ok=True)
    d = load(s,f,split,verify=True)
    x,y = d["x"].astype(float),d["y"].astype(float)
    cls,roads = d["cls"],d["roads"]
    high = cls>=2
    require(len(set(roads))==1406 and (x>=0).all() and (x<=y).all() and
            all(np.array_equal(v,y[:len(v)]) for v in np.split(y,5)),split)
    pack(folder/"axes.npz",x=x,y=y,cls=cls,road_id=roads,days=DAYS[split],seeds=SEEDS,slot=d["slot"],
         rest=d["rest"],dow=d["dow"],sample=np.tile(np.arange(len(y)//5),5))
    groups = dict(slices(x,y,cls,split))
    beta = z["ref"]["historical"]["beta"]
    weights = shrink(d,beta)
    pool = {"":{k:d[k] for k in "HL"},"A":{k:d["A"+k] for k in "HL"}}
    pool.update({g:experts(s,z,f,g,split) for g in JOBS})
    ph = {k:physics(d[k],x) for k in "TR"}
    cancel,branches = {},{}
    for g,pair in pool.items():
        for k in "HL":
            ph[g+k] = physics(pair[k],x)
            axis = high if k=="H" else ~high
            v = pair[k][:,axis,0,0].astype(float)
            branches[g+k] = dict(mae=abs(v-y[:,axis]).mean(),drift=abs(v-d[k][:,axis,0,0]).mean(),
                                  average=v.mean(),std=v.std(),negative=(v<0).mean())
        for scope in ("C0","C0_zero","C0_miss","C1_zero","L_zero"):
            mask = groups[scope]
            t,l = d["T"][...,0,0][mask].astype(float),pair["L"][...,0,0][mask].astype(float)
            cancel[(g or "parent")+"_"+scope] = dict(n=t.size,T=t.mean(),L=l.mean(),negative=(l<0).mean(),
                opposite=(t*l<0).mean(),cancellation=(abs(t)+abs(l)-abs(t+l)).mean()/2)
    require(all(v["final"]["maximum"]<1e-3 for v in ph.values()),"final/raw")
    blocks,metrics,quality,roads_mae = {},{},{},{}
    for m,coef,c,g,back in specs(z):
        progress(f,phase="paired replay",split=split,method=m)
        pair = {k:pool["" if back and k in back else g][k] for k in "HL"}
        inflow = {k:v[...,0,0] for k,v in pair.items()}
        p,q = mix(d,coef,c,inflow)
        pp,qq = independent(d,coef,c,inflow)
        r2 = weights*q
        other = qq.copy()
        for i,b in enumerate(beta):
            other[:,cls==i] *= np.where(x[:,cls==i]==0,b,1.)
        delta = max(abs(p-pp).max(),abs(q-qq).max(),abs(r2-other).max())
        require(delta<TIE,m)
        quality[m] = dict(delta=delta,coef=coef,c=c,experts=g,back=back)
        if m in z["params"]:
            if split=="validation":
                require(abs(abs(q-y).mean()-z["scores"][m])<TIE,m)
            elif m in GROUPS:
                path = product(s,name(f,m)+"-test")
                with np.load(path/"physical.npz") as v:
                    require(max(abs(v[k]-a).max() for k,a in dict(P=pp,Q=qq,R2=other).items())<TIE,path)
                require(not g or sha(path/"experts.npz")==sha(local(s,f)/(m+"-test")/"experts.npz"),m)
            if split=="validation" or m not in GROUPS:
                pack(folder/(m+".npz"),P=p,Q=q,R2=r2)
        core = m in z["params"]
        if core:
            t4 = d["T"][...,0,:].astype(float)
            s4 = np.where(high[None,:,None],pair["H"][...,0,:],pair["L"][...,0,:])
            states = t4+np.where(high,*coef[:2])[None,:,None]*(s4-t4)
            require(abs(states[...,0]-p).max()<TIE,m)
            ph[m] = {}
        for kind,v in (("P",p),("Q",q),("R2",r2),("Qbound",np.maximum(q,x)),("R2bound",np.maximum(r2,x))):
            k = m+"_"+kind
            blocks[k] = block_values(v-y,split)
            slow = np.array([[abs(v[i:i+277]-y[i:i+277]).sum()/389462 for i in range(j,len(v),len(v)//5)]
                             for j in range(0,len(v)//5,277)])
            require(np.max(abs(slow-blocks[k]))<TIE,k)
            if not core:
                continue
            states[...,0] = v
            ph[m][kind] = physical(states.reshape(-1,4),x.ravel())
            if kind=="P":
                require(ph[m][kind]["maximum"]<1e-3,k)
            if kind in ("Q","R2"):
                metrics[k] = stats(v,x,y,groups)
                road,hours,days = dimensions(v,y,d["slot"],np.ones(1406,bool))
                pack(folder/"axes"/(k+".npz"),roads=road,hours=hours,days=days,
                     fields=["n","signed","absolute","under10","over10","p90","p99"])
                roads_mae[k] = road[:,2]/road[:,0]
                require(abs(metrics[k]["U"]["mae"]-blocks[k].mean())<TIE
                        and max(abs(t[:,2].sum()/y.size-blocks[k].mean()) for t in (road,hours,days))<TIE,k)
    if split=="test":
        require(abs(blocks["3_alpha_R2"].mean()-ANCHORS[f][2])<1e-9,(f,"old"))
        if f=="30min":
            require(abs(blocks["S1_val_Q"].mean()-2.384152137)<1e-9 and
                    abs(blocks["S1_val_R2"].mean()-2.379196079)<1e-9,"30min")
    pairs = {}
    for comparison in s["plan"]["pairs"]:
        left,right = comparison.split("-")
        for kind in ("Q","R2"):
            l,r = left+"_"+kind,right+"_"+kind
            report = pairs[comparison+"_"+kind] = paired(blocks[l],blocks[r],split)
            report.update(left=blocks[l].mean(),right=blocks[r].mean())
            if l in metrics:
                change = roads_mae[l]-roads_mae[r]
                report.update(roads=counts(change),contributions={
                    k:v["contribution"]-metrics[r][k]["contribution"] for k,v in metrics[l].items()})
                require(abs(sum(report["contributions"][k] for k in ("zero","miss","seen"))-report["mean"])<TIE,l)
    pack(folder/"blocks.npz",**blocks)
    record(folder/"review.json",dict(pairs=pairs,metrics=metrics,physics=ph,quality=quality,branches=branches,
                                    cancel=cancel,axis=digest(roads),n=y.size))


def review(s,f):
    z = opened(s)["selected"][f]
    folder = local(s,f)/"review"
    for split in ("validation","test"):
        if not (folder/split/"review.json").exists():
            analyze(s,f,z,split,folder/split)
    archive(s,name(f,"review"),folder,dict(seal=receipt("seal"),source=receipt(name(f,"origin")),
            runs={g:receipt(name(f,g)+"-test") for g in GROUPS},selected=z,prior=s["old"][f]))


def counts(v):
    return [int(mask.sum()) for mask in (v>TIE,abs(v)<=TIE,v<-TIE)]


def summarize(s,split):
    b = {}
    for f in FREQ:
        with np.load(product(s,name(f,"review"))/split/"blocks.npz") as data:
            b[f] = {k:data[k] for k in data.files}
    stacks = {k:np.stack([b[f][k] for f in FREQ]) for k in b[FREQ[0]]}
    require(all(a.shape==(4,len(DAYS[split]),5) and np.isfinite(a).all() for a in stacks.values()),split)
    table = {}
    for k,a in stacks.items():
        values = a.mean((1,2))
        require(abs(values.mean()-a.mean())<TIE,k)
        table[k] = dict(values=values.tolist(),mean=values.mean(),draws=a.mean((0,1)).tolist(),
                        std=a.mean((0,1)).std(ddof=1),days=a.mean((0,2)).tolist())
    pairs = {}
    for pair in s["plan"]["pairs"]:
        left,right = pair.split("-")
        for kind in ("Q","R2"):
            l,r = left+"_"+kind,right+"_"+kind
            a,b = stacks[l],stacks[r]
            delta = a-b
            i,j,k = np.unravel_index(delta.argmin(),delta.shape)
            rows = paired(a.mean(0),b.mean(0),split)
            omit = [np.delete(delta,i,axis=0).mean() for i in range(4)]
            rows.update(left=table[l]["mean"],right=table[r]["mean"],freq=delta.mean((1,2)).tolist(),
                        omit=omit,all_blocks=counts(delta),worst_block=[FREQ[i],DAYS[split][j],SEEDS[k],delta.min()],
                        delta_std=delta.mean((0,1)).std(ddof=1))
            require(abs(rows["mean"]-(rows["left"]-rows["right"]))<TIE and
                    sum(rows["count"])==len(DAYS[split])*5 and sum(rows["all_blocks"])==delta.size,pair)
            pairs[pair+"_"+kind] = rows
    return dict(table=table,pairs=pairs)


def summary(s):
    freeze = opened(s)
    folder = local(s,"summary")
    folder.mkdir(exist_ok=True)
    both = {split:summarize(s,split) for split in ("validation","test")}
    require(all(abs(both["validation"]["table"][m+"_Q"]["mean"]-v)<TIE for m,v in freeze["means"].items())
            and abs(both["test"]["table"]["3_alpha_R2"]["mean"]-2.360030206)<1e-9,"summary checks")
    refs = {}
    for k in s["paths"]:
        if k=="summary":
            continue
        rec = refs[k] = receipt(k)
        require(ar.verify(rec)==product(s,k),k)
        progress("all",phase="reverified",key_name=k,bytes=rec["bytes"])
    record(folder/"summary.json",both)
    record(folder/"dispatch.json",s)
    for path in [Path(s["scratch"])/"telemetry.jsonl",*sorted((Path(s["scratch"])/"logs").glob("*.log")),
                 *sorted(ctl().glob("controller_error*")),*sorted(ctl().glob("evacuate/*"))]:
        ar.atomic(folder/"logs"/path.name,path.read_bytes())
    archive(s,"summary",folder,dict(sources=refs,rank=freeze["rank"],choice=freeze["choice"]))
