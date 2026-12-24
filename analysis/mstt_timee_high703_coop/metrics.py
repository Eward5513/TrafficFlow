"""Every pair uses the same dates, samples, slots and original road order."""
import numpy as np

from MSTT.coop.protocol import DAYS, SEEDS, progress, read, record, require
from analysis.mstt_timee_as_fusion4.protocol import SLOTS, keys, maximum, pack
from analysis.mstt_timee_as_fusion4.score import without_a

ARMS = "0ABCDE"
STAGES = ("direct","K","R2","floor")
COMPARISONS = ["DE","EA","DA","BC",*["0"+g for g in "ABCDE"],*["A"+g for g in "BCDE"]]
CELLS = ["all","L","H","C0","C1","C2","C3","C3_small","C3_large","zero","miss","seen","positive","Ypos"]
N = 389462
TIE = 1e-10


def methods(z):
    for g in ARMS:
        for mode,a in (("T",0.),("S",1.),("EQ",.5),("FIX",z["fits"][g]["full"]["t"])):
            yield g+"."+mode,g,g,a
        if g!="0":
            yield g+".newS","0",g,.5
            yield g+".newT",g,"0",.5


def masks(cls,x,y):
    lo = cls<2
    road = [np.broadcast_to(v,x.shape) for v in (cls>=0,lo,~lo,*(cls==g for g in range(4)))]
    cells = [*road,(cls==3)&(x<5),(cls==3)&(x>=5),lo&(y==0),lo&(y>0)&(x==0),lo&(x>0),lo&(y>0),y>0]
    require(np.all(sum(m.astype(int) for m in cells[9:12])==lo)
            and np.array_equal(cells[7]|cells[8],road[6]),"strata")
    return np.stack(cells).reshape(len(cells),-1).astype(float)


def compute(v,cls,z):
    x,y = v["x"],v["y"][...,0].astype(float)
    mask = masks(cls,x,y)
    counts = mask.sum(1)
    measures = {}
    inflows = []
    for label,i,j,a in methods(z):
        t,s = v["T"+i].astype(float),v["S"+j].astype(float)
        direct,h,bk,q,r,m = without_a(t,s,x,v["hist"],cls,z["kalman"],a,z["beta"])
        maximum(h-v["H"])
        if i=="0":
            maximum(bk-v["BK"])
        require(np.array_equal(q[~m],r[~m]) and np.array_equal(m,(x==0)&(cls<2))
                and np.array_equal(q,without_a(t,s,x,v["hist"],cls,z["kalman"],a,[1.,1.])[4]),label)
        p = direct[...,0,0]
        carry = direct[...,0,3]-direct[...,0,2]+direct[...,0,1]
        lower = np.maximum(r,x)
        maximum(abs(r-y)-abs(lower-y)-np.maximum(x-r,0))
        channels = abs(direct-v["y"][...,None,:]).mean((0,1))
        for stage,u in zip(STAGES,(p,q,r,lower),strict=True):
            err = u-y
            mag = abs(err)
            residual = abs(carry-u)
            require(np.isfinite(u).all() and (stage!="direct" or residual.max()<=1e-3),label)
            sums = mask @ np.stack([mag,err,err<=-z["plan"]["severe_error"],mag>=z["plan"]["severe_error"],
                                    np.maximum(-err,0)]).reshape(5,-1).T
            maximum(sums[0]/N-sums[3:7].sum(0)/N)
            maximum(sums[0]/N-sums[[9,10,11,5,7,8]].sum(0)/N)
            code = label+"."+stage
            measures[code] = dict(sums=sums,mae=mag.mean(),constraints=[(u<0).mean(),(u<x).mean(),
                             np.maximum(x-u,0).mean(),residual.mean(),residual.max()],
                             road=mag.mean(0),hour=np.bincount(SLOTS//12,weights=mag.sum(1)),
                             channels=channels)
            inflows.append(u)
    return measures,counts,np.stack(inflows)


def describe(series):
    daily = series.mean(1)
    draws = series.mean(0)
    return dict(mean=float(draws.mean()),std=float(draws.std(ddof=1)),daily=daily.tolist(),
                draws=draws.tolist(),blocks=series.tolist())


def contrast(a,b,split):
    gains = a-b
    data = describe(gains)
    d,i = np.unravel_index(gains.argmin(),gains.shape)
    daily = gains.mean(1)
    omitted = (daily.sum()-daily)/(len(daily)-1)
    data.update(relative=float(gains.mean()/a.mean()),wins=[int((gains>TIE).sum()),int((abs(gains)<=TIE).sum()),
                int((gains< -TIE).sum())],worst=[DAYS[split][d],SEEDS[i],float(gains.min())],
                omission=omitted.tolist(),range=[float(omitted.min()),float(omitted.max())])
    return data


def endpoints(blocks,cls,z,split,summary):
    high = cls>=2
    lam = z["kalman"][2]
    decomposition = {}
    for g in ARMS:
        t,s,y,h = [np.concatenate([v[key][:,high] if key=="H" else
                   v[key][:,high,0] if key=="y" else v[key][:,high,0,0] for v in
                   (blocks[p] for p in keys(split))]).astype(float).ravel() for key in ("T"+g,"S"+g,"y","H")]
        for stage in ("direct","K","R2"):
            if stage=="R2":
                decomposition[g+".R2"] = decomposition[g+".K"]
                continue
            if stage=="K":
                t,s = [(1-lam)*p+lam*h for p in (t,s)]
            u,v = t-y,s-y
            mt,ms = abs(u).mean(),abs(v).mean()
            result = dict(T=mt,S=ms,Tbias=u.mean(),Sbias=v.mean(),corr=np.corrcoef(u,v)[0,1],
                          gap=abs(t-s).mean(),over=((u>0)&(v>0)).mean(),under=((u<0)&(v<0)).mean(),
                          bracket=(u*v<0).mean(),equal=((u==0)|(v==0)).mean(),
                          T_tail=np.quantile(abs(u),[.9,.99]).tolist(),S_tail=np.quantile(abs(v),[.9,.99]).tolist())
            require(abs(sum(result[k] for k in ("over","under","bracket","equal"))-1)<TIE,g)
            for name,a in (("EQ",.5),("FIX",z["fits"][g]["full"]["t"])):
                err = abs(t+a*(s-t)-y)
                mp = err.mean()
                precision,cancel = a*(mt-ms), (1-a)*mt+a*ms-mp
                maximum([mt-mp-precision-cancel,mp-summary[g+"."+name+"."+stage]["slices"]["H"]["mae"]])
                require(cancel>=-TIE,g)
                result[name] = dict(a=a,mae=mp,precision=precision,cancel=cancel,gain=mt-mp,
                                    tail=np.quantile(err,[.9,.99]).tolist())
            decomposition[g+"."+stage] = result
    return decomposition


def summarize(blocks,cls,roads,split,z,out):
    rows = []
    counts = []
    for pos in keys(split):
        day,seed = pos
        v = blocks[pos]
        measures,n,values = compute(v,cls,z)
        rows.append(measures)
        counts.append(n)
        pack(out/"points"/day/(str(seed)+".npz"),methods=list(measures),p=values,x=v["x"],y=v["y"],
             prior=v["hist"],day=day,seed=seed,slot=SLOTS,road=roads,cls=cls)
        if seed==46:
            progress("all",phase="all methods",split=split,day=day,blocks=len(rows))
    n = np.sum(counts,0)
    require(n[0]==N*len(rows)==(7789240 if split=="validation" else 9736550) and np.all(n>0),n)
    series,summary = {},{}
    road,hour = {},{}
    for key in rows[0]:
        a = series[key] = np.array([v[key]["mae"] for v in rows]).reshape(-1,5)
        result = summary[key] = describe(a)
        sums = sum(v[key]["sums"] for v in rows)
        result["slices"] = {name:dict(n=int(count),mae=fields[0]/count,bias=fields[1]/count,
                                      severe=fields[2]/count,large=fields[3]/count,deficit=fields[4]/count,
                                      contribution=fields[0]/n[0])
                            for name,count,fields in zip(CELLS,n,sums,strict=True)}
        constraints = np.array([v[key]["constraints"] for v in rows])
        result["constraints"] = [*constraints[:,:4].mean(0).tolist(),float(constraints[:,4].max())]
        result["channels"] = np.mean([r[key]["channels"] for r in rows],0).tolist()
        road[key] = np.mean([v[key]["road"] for v in rows],0)
        hour[key] = np.mean([v[key]["hour"] for v in rows],0)/(np.bincount(SLOTS//12)*1406)
        maximum([a.mean()-sums[0,0]/n[0],road[key].mean()-a.mean(),
                 np.average(hour[key],weights=np.bincount(SLOTS//12))-a.mean()])
    pack(out/"dimensions.npz",road_id=roads,hour=np.arange(24),methods=list(summary),
         by_road=np.stack(list(road.values())),by_hour=np.stack(list(hour.values())),count=counts,cells=CELLS)
    contrasts,swaps = {},{}
    def paired(a,b):
        m = contrast(series[a],series[b],split)
        m["slices"] = {cell:summary[a]["slices"][cell]["contribution"]-summary[b]["slices"][cell]["contribution"]
                       for cell in CELLS}
        for subset in (("L","H"),CELLS[3:7],("zero","miss","seen","C2","C3_small","C3_large")):
            maximum([sum(m["slices"][c] for c in subset)-m["mean"]])
        for key,delta,ids in (("roads",road[a]-road[b],roads),("hours",hour[a]-hour[b],np.arange(24))):
            m[key] = dict(improved=int((delta>TIE).sum()),worse=int((delta< -TIE).sum()),
                          worst=[[str(ids[i]),float(delta[i])] for i in np.argsort(delta)[:5]],
                          best=[[str(ids[i]),float(delta[i])] for i in np.argsort(-delta)[:5]])
        contrasts[a+"-"+b] = m
    for stage in STAGES:
        for pair in COMPARISONS:
            for method in ("T","S","EQ","FIX"):
                paired(*(g+"."+method+"."+stage for g in pair))
        for g in ARMS:
            paired("0.FIX."+stage,g+".EQ."+stage)
            if g=="0":
                continue
            cells = swaps[g+"."+stage] = {}
            for cell in ("all","H","L"):
                base,ns,nt,both = [summary[label+"."+stage]["slices"][cell]["mae"] for label in
                                   ("0.EQ",g+".newS",g+".newT",g+".EQ")]
                cells[cell] = dict(origin=base,newS=ns,newT=nt,both=both,gain0=base-ns,
                                   gainI=nt-both,dependence=(nt-both)-(base-ns))
    for g in ARMS:
        net = [series[g+"."+m+".K"]-series[g+"."+m+".R2"] for m in ("EQ","FIX","T","S")]
        for delta in net[1:]:
            maximum(delta-net[0])
        for method in ("EQ","FIX","T","S"):
            require(np.all(series[g+"."+method+".floor"]<=series[g+"."+method+".R2"]+TIE),"floor")
        if split=="validation":
            folds = z["fits"][g]
            maximum([summary[g+".FIX.direct"]["slices"]["H"]["mae"]-folds["full"]["mae"]])
    decomp = endpoints(blocks,cls,z,split,summary)
    record(out/"stats.json",dict(split=split,n=int(n[0]),days=DAYS[split],seeds=SEEDS,summary=summary,
           pairs=contrasts,swaps=swaps,endpoints=decomp,methods=list(summary),tolerance=TIE))
    return {k:v["mean"] for k,v in summary.items()}


def independent(blocks,cls,z,split,folder):
    """Use training arrays, a second LAD algorithm and convex sums instead of differences."""
    high = cls>=2
    data = read(folder/"stats.json")
    methods_axis = data["methods"]
    deltas,errors,checks = [],[],{}
    if split=="validation":
        for g in ARMS:
            for held,fit in z["fits"][g].items():
                def parts(hold):
                    for pos in keys(split):
                        if (pos[0]==held)!=hold:
                            continue
                        row = blocks[pos]
                        u,v = [row[k+g][:,high,0,0].astype(float) for k in "TS"]
                        yield row["y"][:,high,0]-u,v-u
                r,d = (np.concatenate(a).ravel() for a in zip(*parts(False)))
                valid = d!=0
                t = 0.
                if valid.any():
                    x = r[valid]/d[valid]
                    order = np.argsort(x,kind="stable")
                    mass = np.cumsum(abs(d[valid][order]))
                    t = float(np.clip(x[order[np.searchsorted(mass,mass[-1]*.5)]],0,1))
                delta = [t-fit["t"],abs(r-t*d).mean()-fit["mae"]]
                if held!="full":
                    delta.append(np.mean([abs(y-t*p).mean() for y,p in parts(True)])-fit["held"])
                checks[g+held] = maximum(delta)
    for pos in keys(split):
        day,seed = pos
        row = blocks[pos]
        with np.load(folder/"points"/day/(str(seed)+".npz")) as f:
            require(f["methods"].tolist()==methods_axis and np.array_equal(f["x"],row["x"]) and
                    np.array_equal(f["y"],row["y"]) and np.array_equal(f["prior"],row["hist"]),pos)
            reference = f["p"]
        x,y = row["x"],row["y"][...,0]
        lam = z["kalman"][2]
        for label,i,j,a in methods(z):
            t,b = row["T"+i][...,0,0].astype(float),row["S"+j][...,0,0].astype(float)
            p = np.where(high,(1-a)*t+a*b,t)
            q = p+lam*(row["H"]-p)
            r = np.where(x==0,q*np.array([*z["beta"],1.,1.])[cls],q)
            for stage,u in zip(STAGES,(p,q,r,np.maximum(r,x)),strict=True):
                name = label+"."+stage
                deltas.append(abs(u-reference[methods_axis.index(name)]).max())
                errors.append(abs(abs(u-y).mean()-data["summary"][name]["blocks"][DAYS[split].index(day)][seed-42]))
        if seed==46:
            progress("all",phase="independent",split=split,day=day)
    require(len(deltas)==len(keys(split))*len(methods_axis) and max(deltas+errors)<TIE, split)
    return dict(median=checks,values=float(max(deltas)),mae=float(max(errors)),blocks=len(keys(split)),
                methods=len(methods_axis),points=N*len(keys(split)))
