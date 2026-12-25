"""Keep the Cartesian key order seed, date, slot, road. All reductions use float64."""
from collections import defaultdict
import csv
import math

import numpy as np

from MSTT.timee_bounds import OUT, DAYS, SPLITS, SEEDS, read, write, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_npz
from .replay import N

CHANNELS = ("I","O","N0","N1")
BASIS = ("imbalance","flow_common","stock_common","contrast")
CUTS = (0.,1e-4,.001,.01,.1,1.)
LIMITS = (.01,.1,1.)
QUANTILES = (.5,.9,.95,.99,.999,1.)
MAIN = ("E0_E","E0_J","M_E","M_J")
PAIRS = [("M_J","E0_E"),("M_J","E0_J"),("M_E","E0_E"),("M_R","E0_R"),("M_J","E0_R"),
         ("L_J","M_J"),("L_R","M_R"),("L_E","M_E"),("M_F","E0_F"),("M_V","E0_V")]
for arm in ("E0","M"):
    PAIRS.extend((arm+"_"+i,arm+"_"+j) for i,j in (("E","R"),("N","E"),("J","N"),("J","E"),
                                                      ("E","Q"),("J","QJ"),("J","R"),("F","E" if arm=="E0" else "J"),
                                                      ("V","E" if arm=="E0" else "J")))


def csv_table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def residual(v):
    return v[:,3]-v[:,2]-v[:,0]+v[:,1]


def stats(a):
    if not len(a):
        return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()), **dict(zip(("p50","p90","p95","p99","p999","max"),
                                                         np.quantile(a,QUANTILES).tolist())))


def distribution(v):
    return dict(**stats(v), positive=int((v>0).sum()), gt1e6=int((v>1e-6).sum()),
                gt1e4=int((v>1e-4).sum()), gt1e3=int((v>1e-3).sum()),
                fraction=float((v>0).mean()), fraction_1e4=float((v>1e-4).mean()),
                fraction_1e3=float((v>1e-3).mean()), conditional_mean=float(v.sum()/max(1,(v>0).sum())))


def error_terms(pred, truth):
    e = pred-truth
    i,o,s,t = e.T
    parts = ((-i+o-s+t)**2/16,(i+o)**2/8,(s+t)**2/8,(i-o-s+t)**2/16)
    result = dict(zip(BASIS,parts))
    for j,ch in enumerate(CHANNELS):
        result[ch+"_mae"] = abs(e[:,j])
        result[ch+"_mse"] = e[:,j]**2
        result[ch+"_bias"] = e[:,j]
    result["mae"] = sum(result[k+"_mae"] for k in CHANNELS)/4
    result["mse"] = sum(result[k+"_mse"] for k in CHANNELS)/4
    require(np.allclose(sum(parts),result["mse"],atol=1e-10,rtol=1e-12), "orthogonal decomposition")
    return result


def metric_rows(terms, nd):
    blocks = {k:v.reshape(5,nd,N).mean(2) for k,v in terms.items()}
    means = {}
    for k,b in blocks.items():
        means[k] = dict(all=float(b.mean()), **{f"s{s}":float(v) for s,v in zip(SEEDS,b.mean(1))},
                        **{f"d{j}":float(v) for j,v in enumerate(b.mean(0))},
                        **{f"omit{j}":float((b.sum()-b[:,j].sum())/(5*(nd-1))) for j in range(nd)},
                        **{f"s{s}d{j}":float(b[i,j]) for i,s in enumerate(SEEDS) for j in range(nd)})
    for name in (*CHANNELS,""):
        k = name+"_" if name else ""
        means[k+"rmse"] = {g:math.sqrt(v) for g,v in means[k+"mse"].items()}
    return means


def summarize(groups):
    s = [groups["s"+str(i)] for i in SEEDS]
    days = [v for k,v in groups.items() if k.startswith("d")]
    loo = [v for k,v in groups.items() if k.startswith("omit")]
    return dict(pooled=groups["all"],mean=float(np.mean(s)),sd=float(np.std(s,ddof=1)),
                seeds=s,days=days,seed_wins=sum(v<0 for v in s),day_wins=sum(v<0 for v in days),
                seed_losses=sum(v>0 for v in s),day_losses=sum(v>0 for v in days),omit=[min(loo),max(loo)])


def comparisons(root, scores, nd):
    rows, summary = [], {}
    deltas = {l+"-"+r:{k:{g:v-scores[r][k][g] for g,v in groups.items()} for k,groups in scores[l].items()}
              for l,r in PAIRS}
    for name,metrics in {**scores,**deltas}.items():
        summary[name] = {k:summarize(groups) for k,groups in metrics.items()}
        for group in metrics["mae"]:
            n = (5*nd if group=="all" else 5*(nd-1) if group.startswith("omit") else
                 5 if group.startswith("d") else 1 if "d" in group else nd)*N
            rows.append(dict(series=name,group=group,n=n,**{k:v[group] for k,v in metrics.items()}))
        for field in ("mean","sd"):
            rows.append(dict(series=name,group="seed_"+field,**{k:v[field] for k,v in summary[name].items()}))
    csv_table(root/"metrics.csv",rows)
    closure = []
    for k,groups in scores["M_J"].items():
        for g,v in groups.items():
            def diff(a,b):
                return scores[a][k][g]-scores[b][k][g]
            total = v-scores["E0_E"][k][g]
            a,b = diff("E0_J","E0_E"),diff("M_J","E0_J")
            c,d = diff("M_E","E0_E"),diff("M_J","M_E")
            h,m,e = diff("M_R","E0_R"),diff("M_J","M_R"),diff("E0_E","E0_R")
            errors = dict(first=total-(a+b),second=total-(c+d),heads=total-(h+m-e))
            require(max(map(abs,errors.values())) < 1e-10,"path closure")
            closure.append(dict(metric=k,group=g,total=total,switch_E0=a,models_at_J=b,models_at_E=c,
                                switch_M=d,raw_heads=h,last_M=m,last_E0=e,**errors))
    csv_table(root/"closure.csv",closure)
    return summary, max(abs(v[k]) for v in closure for k in ("first","second","heads"))


def coordinates(split,edges,index):
    block, pos = divmod(int(index),N)
    seed, day = divmod(block,len(DAYS[split]))
    slot, road = divmod(pos,1406)
    return dict(split=split,seed=SEEDS[seed],date=DAYS[split][day],slot=slot+11,road=edges[road])


def physical(split,edges,p,x):
    residuals = abs(residual(p))
    discontinuity = abs(p.reshape(-1,277,1406,4)[:,:-1,:,3]-p.reshape(-1,277,1406,4)[:,1:,:,2]).ravel()
    info = dict(residual=distribution(residuals), continuity=stats(discontinuity),
                worst=coordinates(split,edges,residuals.argmax()))
    for name,lower in (("negative",0),("below",x)):
        gaps = np.maximum(lower-p,0)
        info[name] = {ch:distribution(gaps[:,j]) for j,ch in enumerate(CHANNELS)}
        info[name]["any"] = distribution(gaps.max(1))
    return info


def sign_pair(p,y):
    a,b = (p[:,:2]-y[:,:2]).T
    return np.select([(a>0)&(b>0),(a<0)&(b<0),(a==0)|(b==0)],[0,1,3],default=2)


def classes(p,x):
    return np.where((p<0).any(1),1,np.where((p<x).any(1),2,0))


def stratify(root, arms, y,x, nd):
    n = len(y)
    by_flow = np.searchsorted([0,4,19],y[:,0])
    flow_labels = ["0","1–4","5–19","20+"]
    sign_labels = ["++","--","mixed","zero"]
    bounds = ["feasible","negative","below_X"]
    bins = ["0","(0,1e-4]","(1e-4,.001]","(.001,.01]","(.01,.1]","(.1,1]","1+"]
    labels = dict(flow=(by_flow,flow_labels),observed=((x[:,0]>0).astype(int),["zero","positive"]),
                  sign_E0=(sign_pair(arms["E0_E"],y),sign_labels),
                  flow_sign_E0=(by_flow*4+sign_pair(arms["E0_E"],y),[f+s for f in flow_labels for s in sign_labels]))
    for arm in ("E0","M"):
        labels["bounds_"+arm] = classes(arms[arm+"_E"],x),bounds
        labels["residual_"+arm] = np.searchsorted(CUTS,abs(residual(arms[arm+"_R"]))),bins
    rows, joint = [], []
    for name,p in arms.items():
        a,b = (p[:,:2]-y[:,:2]).T
        mask = (by_flow==3)&(a<0)&(b<0)
        joint.append(dict(series=name,n_high=int((by_flow==3).sum()),both_low=int(mask.sum()),
                          fraction=float(mask.sum()/(by_flow==3).sum()),I_bias=float(a[mask].sum()/max(1,mask.sum())),
                          O_bias=float(b[mask].sum()/max(1,mask.sum()))))
    csv_table(root/"underestimate.csv",joint)
    # Each grouping is held fixed across all readouts and both models.
    summary = defaultdict(dict)
    for label,(codes,names) in labels.items():
        nb = len(names)
        key = codes.astype(np.int64) + np.repeat(np.arange(5*nd)*nb,N)
        def count(w=None):
            return np.bincount(key,weights=w,minlength=nb*5*nd).reshape(5,nd,nb)
        counts = count()
        totals = counts.sum((0,1))
        results = {}
        for name,p in arms.items():
            sums = {}
            for j,c in enumerate(CHANNELS):
                v = p[:,j]-y[:,j]
                sums[c+"_mae"] = count(abs(v))
                sums[c+"_mse"] = count(v*v)
            for unit in ("mae","mse"):
                sums[unit] = sum(sums[c+"_"+unit] for c in CHANNELS)/4
            results[name] = sums
        for a,b in PAIRS:
            keyname = a+"-"+b
            for i,category in enumerate(names):
                values = {k:float(v[:,:,i].sum()/totals[i]) if totals[i] else None for k,v in results[a].items()}
                base = {k:float(v[:,:,i].sum()/totals[i]) if totals[i] else None for k,v in results[b].items()}
                r = dict(group=label,level=category,series=keyname,n=int(totals[i]),share=float(totals[i]/n))
                for k in values:
                    delta = (results[a][k]-results[b][k])[:,:,i]
                    r.update({k:values[k],"control_"+k:base[k],"delta_"+k:float(delta.sum()/totals[i]) if totals[i] else None,
                              "net_"+k:float(delta.sum()/n)})
                    if k in ("I_mae","mse","O_mae","I_mse","O_mse","N0_mse","N1_mse"):
                        r.update({f"{k}_s{s}":float(v/(nd*N)) for s,v in zip(SEEDS,delta.sum(1))})
                        r.update({f"{k}_d{j}":float(v/(5*N)) for j,v in enumerate(delta.sum(0))})
                rows.append(r)
                if keyname in ("M_J-E0_E","M_J-E0_J","M_J-M_QJ","E0_J-E0_QJ","M_J-M_E","E0_J-E0_E"):
                    summary[keyname].setdefault(label,[]).append(r)
        require(int(totals.sum()) == n,label)
    csv_table(root/"strata.csv",rows)
    return dict(summary),joint


def moves(root,split,edges,arrays,arms,y,x):
    out,examples,pointwise = {},[],{}
    n = len(y)
    for left,right in PAIRS:
        a,b = arms[left],arms[right]
        delta = abs(a[:,0]-y[:,0])-abs(b[:,0]-y[:,0])
        key = left+"-"+right
        gain = np.minimum(delta,0).sum()/n
        harm = np.maximum(delta,0).sum()/n
        require(abs(gain+harm-delta.mean()) < 1e-10,key)
        rec = dict(improved=int((delta<0).sum()),worse=int((delta>0).sum()),ties=int((delta==0).sum()),
                   gain=float(gain), harm=float(harm),net=float(delta.mean()))
        for cut in LIMITS:
            rec[f"improve{cut}"]=float((delta < -cut).mean())
            rec[f"worsen{cut}"]=float((delta > cut).mean())
        if left.endswith("_J") and right.split("_")[1] in ("R","E","QJ","J") and left[:1] != "L":
            displacement = abs(a-b)
            for label,value in zip((*CHANNELS,"max4","sum4"),(*displacement.T,displacement.max(1),displacement.sum(1))):
                rec[label] = dict(stats(value),**{f"gt{c}":float((value>c).mean()) for c in LIMITS})
            pointwise[key] = delta
            small = abs(residual(arms[left.split("_")[0]+"_R"]))<=.01
            rec["small_r"] = int(small.sum())
            rec["small_moved"] = int((small & (displacement.max(1)>.1)).sum())
            good = np.flatnonzero(delta<0)
            typical = good[abs(delta[good]-np.median(delta[good])).argmin()] if len(good) else None
            mask = arrays[left+"_mask"]>0
            for tag,ind in (("typical_improvement",typical),("largest_harm",delta.argmax()),
                            ("largest_improvement",delta.argmin()),
                            ("bound_active",np.where(mask,displacement.max(1),-1).argmax() if mask.any() else None)):
                if ind is not None:
                    examples.append(dict(series=key,kind=tag,delta=float(delta[ind]),
                                         **coordinates(split,edges,ind),
                                         values={k:v[ind].tolist() for k,v in arrays.items()}))
        out[key] = rec
    atomic_write_npz(root/"signed_inflow_changes.npz",**pointwise)
    write(root/"examples.json",examples)
    return out


def load_blocks(split, data, source, qc):
    n = 5*len(DAYS[split])*N
    arrays = {}
    for i,seed in enumerate(SEEDS):
        for j,day in enumerate(DAYS[split]):
            path = source/f"{split}_{seed}_{day}.npz"
            require(sha(path)==qc["blocks"][path.name]["sha256"],path)
            start = (i*len(DAYS[split])+j)*N
            with np.load(path,allow_pickle=False) as block:
                require(block["edges"].tolist()==data["edges"] and str(block["split"])==split
                        and int(block["seed"])==seed and str(block["date"])==day
                        and np.array_equal(block["slots"],np.arange(11,288)),path)
                for k in set(block.files)-{"edges","slots","split","seed","date"}:
                    v = block[k]
                    require(v.shape[:2]==(277,1406) and np.isfinite(v).all(),(path,k))
                    if k not in arrays:
                        require(start==0,k)
                        arrays[k] = np.empty((n,*v.shape[2:]), dtype="u1" if k.endswith("_mask") else "f8")
                    arrays[k][start:start+N] = v.reshape(N,*v.shape[2:])
                require(len(block.files)==len(arrays)+5,path)
            print("paired",split,seed,day,flush=True)
    return arrays


def analyze_split(root,split,batch,source,qc,fit,prior):
    root.mkdir()
    data = batch["data"]
    edges = data["edges"]
    arrays = load_blocks(split,data,source,qc)
    nd = len(DAYS[split])
    y,x,h = (arrays[k] for k in ("y","x","h"))
    n = len(y)
    require(n == (7789240 if split=="validation" else 9736550) and
            all(np.array_equal(a,y[:nd*N]) for a in np.split(y,5)), "truth keys")
    checks = {}
    feasible = (y>=np.maximum(x,0)).all(1) & (residual(y)==0)
    for name,bad in (("negative_y",(y<0).any(1)),("negative_x",(x<0).any(1)),("above",(x>y).any(1)),
                     ("imbalance",residual(y)!=0), ("infeasible",~feasible)):
        checks[name]=int(bad.sum())
        if bad.any():
            atomic_write_npz(root/(name+".npz"),indices=np.flatnonzero(bad),x=x[bad],y=y[bad])
    arms = {k:v for k,v in arrays.items() if "_" in k and k.split("_")[1] in ("R","E","N","J","Q","QJ")
            and k.count("_")==1}
    if qc["same_epoch"]:
        arms.update({"L_"+k:arms["M_"+k] for k in ("R","E","J")})
    for arm,base in (("E0","E0_E"),("M","M_J")):
        for label,params in (("F",fit["F"]),("V",fit["V"][arm])):
            v = arms[base].copy()
            v[:,0] += params["alpha"]*(h-v[:,0])+params["beta"]*(x[:,0]-(1-fit["c"])*h)
            arms[arm+"_"+label] = v
    scores, physics = {},{}
    for name,v in sorted(arms.items()):
        print("reductions",split,name,flush=True)
        require(np.isfinite(v).all(), name)
        scores[name] = metric_rows(error_terms(v,y),nd)
        phys = physical(split,edges,v,x)
        physics[name] = phys
        mode = name.split("_")[1]
        if mode in ("J","QJ","N","E","Q"):
            require(phys["residual"]["max"] <= .001,(name,phys["worst"]))
        if mode in ("J","QJ","N"):
            require(phys["negative"]["any"]["max"] <= .001,name)
        if mode in ("J","QJ"):
            require(phys["below"]["any"]["max"] <= .001,name)
        if mode == "QJ":
            arm = name.split("_")[0]
            excess = ((v-y)**2-(arms[arm+"_R"]-y)**2).sum(1)
            high = arrays[name+"_excess64"]
            # Align the numerical allowance with actual squared-error roundoff.
            bad = feasible & ((high>1e-6) | (excess>1e-4))
            checks[arm+"_QJ"] = dict(eligible=int(feasible.sum()),positive=int(((excess>0)&feasible).sum()),
                                      above=int(bad.sum()),max64=float(high[feasible].max()),
                                      max32=float(excess[feasible].max()),
                                      worst=coordinates(split,edges,np.where(feasible,excess,-np.inf).argmax()))
            if bad.any():
                atomic_write_npz(root/(arm+"_QJ_exceptions.npz"),indices=np.flatnonzero(bad),excess=excess[bad],
                                 excess64=high[bad],y=y[bad],x=x[bad],qj=v[bad],z=arms[arm+"_R"][bad])
            require(not (feasible & (high>1e-4)).any(), (name,"FP64 QJ excess",checks[arm+"_QJ"]))
    physics["Y"] = physical(split,edges,y,x)
    summary, max_closure = comparisons(root,scores,nd)
    for k in ("F","V"):
        score = prior[split]["models"]["E0"]["series"][k]
        require(abs(summary["E0_"+k]["I_mae"]["mean"]-score["mean"]) < 1e-4, "historical calibration score")
    for name in ("E0","M"):
        if split=="validation":
            require(abs(summary[name+"_V"]["I_mae"]["mean"]-fit["V"][name]["objective"])<1e-10,name)
    print("strata",split,flush=True)
    strata,under = stratify(root,arms,y,x,nd)
    changes = moves(root,split,edges,arrays,arms,y,x)
    for name,rec in changes.items():
        require(abs(rec["net"]-summary[name]["I_mae"]["mean"]) < 1e-10,name)
    for pair,groups in strata.items():
        for label,rows in groups.items():
            for k in ("mae","mse","I_mae","O_mae","N0_mae","N1_mae"):
                require(abs(sum(r["net_"+k] for r in rows)-summary[pair][k]["mean"])<1e-9,(pair,label,k))
    write(root/"scores.json",summary)
    write(root/"physics.json",physics)
    write(root/"groups.json",strata)
    write(root/"movement.json",changes)
    return dict(n=n,nd=nd,checks=checks,max_closure=max_closure,underestimate=under,series=len(arms),
                blocks=5*nd,dates=DAYS[split],e0_ref=prior[split]["models"]["E0"]["series"]["F"]["mean"])


def analyze(root,batch,source):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    qc,fit = read(source/"QC.json"),read(source/"frozen.json")
    require(qc["freeze_sha"]==sha(source/"frozen.json"),"coefficient seal")
    prior = read(OUT/batch["old"]["score"]["path"]/"scores.json")
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    result = {}
    for split,ax in zip(SPLITS,axes):
        result[split]=analyze_split(root/split,split,batch,source,qc,fit,prior)
        rows=read(root/split/"scores.json")
        for panel,key in zip(ax,("I_mae","mse")):
            for name in ("M_J-E0_E","M_J-E0_J","M_E-E0_E","M_R-E0_R"):
                panel.plot([d[-2:] for d in DAYS[split]],rows[name][key]["days"],marker="o",label=name)
            panel.axhline(0,color="gray",lw=.75)
            panel.set_title(split+" / "+key)
            panel.set_xlabel("April 2023")
            panel.legend(fontsize=8)
    fig.savefig(root/"daily.png",dpi=150)
    plt.close(fig)
    return result
