"""Point, road, time, and direction accounting in physical vehicles/5 min."""
import numpy as np

from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import DAYS, SEEDS, digest
from analysis.mstt_timee_as_fusion4.protocol import pack

ARMS = "0ABCD"
NETWORK = ("U","L","H")
LEVELS = (*NETWORK,"C0","C1","C2","C3")


def masks(cls,x,y):
    high = cls>=2
    yield "U",np.ones_like(x,bool)
    yield "L",np.broadcast_to(~high,x.shape)
    yield "H",np.broadcast_to(high,x.shape)
    for i in range(4):
        yield "C"+str(i),np.broadcast_to(cls==i,x.shape)
    yield "X0",x==0
    yield "X1-4",(x>0)&(x<5)
    yield "X5+",x>=5
    yield "C3small",(cls==3)&(x<5)
    yield "C3large",(cls==3)&(x>=5)
    yield "Lzero",~high&(y==0)
    yield "Lmiss",~high&(x==0)&(y>0)
    yield "Lseen",~high&(x>0)
    yield "positive",y>0
    for k in range(2):
        for key,mask in zip(("zero","miss","seen"),(y==0,(x==0)&(y>0),x>0)):
            yield f"C{k}_{key}",(cls==k)&mask


def direction(p,q,x,y,cls,lam):
    e,f = p-y,q-y
    cross = e*f<0
    nz = (e!=0)&(f!=0)&(lam!=1.)
    gain = abs(e)-abs(f)
    categories = dict(same=nz&~cross,closer=nz&cross&(gain>0),farther=nz&cross&(gain<0),
                      equal=nz&cross&(gain==0),degenerate=~nz)
    require(np.all(sum(mask.astype(np.int8) for mask in categories.values())==1),"direction partition")
    result = {}
    def rows():
        for name,m in masks(cls,x,y):
            yield name,m
            if name=="X5+":
                break
        for d in range(len(p)//277):
            yield f"day{d}",slice(d*277,(d+1)*277)
    for key,mask in rows():
        n = int(mask.sum()) if not isinstance(mask,slice) else 277*1406
        paired = int(nz[mask].sum())
        counts = {k:int(v[mask].sum()) for k,v in categories.items()}
        total = float(gain[mask].sum())
        sums = {k:float(gain[mask][v[mask]].sum()) for k,v in categories.items()}
        require(sum(counts.values())==n and abs(sum(sums.values())-total)<1e-10*max(1,n),key)
        result[key] = dict(n=n,cross=int(cross[mask].sum()),nonzero=paired,conflict=int((cross[mask]&nz[mask]).sum()),
                           Pzero=int((e[mask]==0).sum()),Qzero=int((f[mask]==0).sum()),
                           counts=counts,gain_sum=sums,total=total)
    return result


def half_stats(rows):
    a,b = [np.asarray([v["branches"][k]["half"] for v in rows]) for k in "LH"]
    g = (a+b)/2
    check = np.asarray([v["scalar"]["grad"] for v in rows])
    require(np.max(abs(check-g))<2e-5,"half reduction")
    size = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    valid = size>0
    angles = np.rad2deg(np.arccos(np.clip((a*b).sum(1)[valid]/size[valid],-1,1)))
    p = np.asarray([v["scalar"]["proposed"] for v in rows])
    z = np.asarray([v["scalar"]["end"] for v in rows])
    both = (a!=0)&(b!=0)
    energy = (abs(a)+abs(b))*.5
    return dict(n=len(a),signed=[u.mean(0).tolist() for u in (a,b,g)],
                absolute=[abs(u).mean(0).tolist() for u in (a,b,g)],opposite=(a*b<0).mean(0).tolist(),
                nonzero=both.sum(0).tolist(),cancel=(energy-abs(g)).mean(0).tolist(),
                angle=float(angles.mean()) if len(angles) else None,angle_n=len(angles),
                clipped=(p!=z).sum(0).tolist(),boundary=((z==0)|(z==[8,1])).sum(0).tolist(),
                effective=((1-z[:,1])*.5).mean(),start=rows[0]["scalar"]["start"],end=z[-1].tolist(),
                minimum=z.min(0).tolist(),maximum=z.max(0).tolist(),missing=rows[0]["branches"],
                mean_loss={k:sum(r[k]*r["n"] for r in rows)/sum(r["n"] for r in rows) for k in ("F","F1","loss")})


def trajectory(s,g,root,out):
    from MSTT.fusion4.protocol import progress,inputs
    history = [read(root/"epoch_zero.json"),*read(root/"training_history.json")]
    ident = inputs(s)
    result,steps = [],[]
    for e,h in enumerate(history):
        if e:
            rows = read(root/f"monitoring/steps_{e}.json")
            steps.extend(rows)
            scalar = half_stats(rows)
            require(scalar["end"]==h["gains"],e)
            with np.load(root/f"monitoring/order_{e}.npz") as v:
                require(digest(v["order"])==h["order"] and np.array_equal(np.sort(v["order"]),np.arange(5540)),e)
                if e in (1,5,10):
                    require(v["order"][:16].tolist()==read(root/f"monitoring/probe_{e}.json")["samples"],g)
        else:
            scalar = {}
        trace,draws = {},[]
        for seed in SEEDS:
            with np.load(root/f"epochs/{e:02d}/seed_{seed}.npz") as a:
                x,y = a["x"].astype(float),a["y"][...,0].astype(float)
                t,r,l,b = [a[k][...,0,0].astype(float) for k in "TRLH"]
                cls = a["cls"]
                require(digest(cls>=2)==ident["high_mask"] and int(a["epoch"])==e and int(a["seed"])==seed
                        and a["gains"].tolist()==h["gains"] and str(a["group"])==g,e)
                K,w = h["gains"]
                p = .5*t+.5*np.where(cls<2,l,b)
                q = p+w*(r-p)+(w*K)*(x-(1-float(a["c"]))*r)
                draws.append(float(abs(q-y).mean()))
                trace[seed] = direction(p,(1-w)*p+w*(r+K*(x-(1-float(a["c"]))*r)),x,y,cls,w)
        require(abs(np.mean(draws)-h["I"])<1e-10 and abs(np.std(draws,ddof=1)-h["I_std"])<1e-10,g)
        result.append(dict(epoch=e,direction=trace,scalar=scalar,draws=draws))
        record(out/"trajectory.json",result)
        progress(g,phase="validation audit",epoch=e,I=h["I"])
    record(out/"scalar.json",half_stats(steps))


def summarize(e,x,p):
    return np.array([len(e),abs(e).sum(),e@e,e.sum(),(p<0).sum(),(p<x).sum(),np.maximum(x-p,0).sum(),
                     (e<=-10).sum(),(e>=10).sum(),(abs(e)>=10).sum()],float)


def stats(p,x,y,cls,scope="U"):
    rows = {}
    for name,mask in masks(cls,x,y):
        if scope!="U":
            mask = mask&((cls>=2)==(scope=="H"))
        if not mask.any():
            continue
        v = p[mask]
        e = v-y[mask]
        n,ab,sq,bias,neg,below,gap,under,over,big = summarize(e,x[mask],v)
        rows[name] = dict(n=int(n),mae=ab/n,rmse=np.sqrt(sq/n),bias=bias/n,volume=bias,negative=neg/n,
                          below=below/n,gap=gap/n,conditional_gap=gap/below if below else None,
                          under10=under/n,over10=over/n,big10=big/n,share=n/y.size,contribution=ab/y.size,
                          tail=np.percentile(abs(e),[90,99]).tolist())
    for group in (("L","H"),("C0","C1","C2","C3"),("X0","X1-4","X5+")):
        require(abs(sum(rows[n]["contribution"] for n in group if n in rows)-rows["U"]["contribution"])<1e-10,group)
    return rows


def physical(a,x):
    p = a[...,0]
    residual = abs(a[...,3]-a[...,2]-a[...,0]+a[...,1])
    return dict(mean=residual.mean(),maximum=residual.max(),negative=(p<0).mean(),below=(p<x).mean(),
                gap=np.maximum(x-p,0).mean(),negative_by_channel=(a<0).mean(0).tolist())


def complement(u,v,z,w,y):
    a,b = u-y,v-y
    ma,mb,mz = [abs(t-y).mean() for t in (u,v,z)]
    quality,diversity = w*(ma-mb),(1-w)*ma+w*mb-mz
    require(abs(quality+diversity-ma+mz)<1e-10 and diversity>=-1e-10,"triangle")
    return dict(correlation=float(np.corrcoef(a,b)[0,1]) if a.std()*b.std() else None,
                bracket=(a*b<0).mean(),same=(a*b>0).mean(),quality=quality,diversity=diversity,gain=ma-mz)


def dimensions(p,y,slots,scope):
    # Each matrix keeps exact cell counts, signed/absolute totals, both tails and severe counts.
    e = p-y
    def summary(a,axis):
        return np.stack([np.full_like(a.sum(axis),a.shape[axis]),a.sum(axis),abs(a).sum(axis),
                         (a<=-10).sum(axis),(a>=10).sum(axis),*np.percentile(abs(a),[90,99],axis=axis)],-1)
    road = summary(e,0)
    hours = np.stack([summary(e[slots//12==h][:,scope].ravel(),0) for h in range(24)])
    days = np.stack([summary(a[:,scope].ravel(),0) for a in np.split(e,len(e)//277)])
    return road,hours,days


def details(out,g,arrays,gains,x,y,cls,slots,c,beta):
    K,w = gains
    t,r,h,l = [arrays[k][...,0,:].astype(float) for k in "TRHL"]
    s = np.where((cls>=2)[None,:,None],h,l)
    p = (s+t)/2
    v = {k:a[...,0] for k,a in zip("TRHL",(t,r,h,l))}
    v["P"] = p[...,0]
    v["corr"] = v["R"]+K*(x-(1-c)*v["R"])
    v["Q"] = (1-w)*v["P"]+w*v["corr"]
    v["R2"] = np.where((x==0)&(cls<2),v["Q"]*np.take(beta,np.minimum(cls,1)),v["Q"])
    v["bound"] = np.maximum(x,v["R2"])
    result = dict(direction=direction(v["P"],v["Q"],x,y,cls,w),metrics={},physics={},convex={},increment={})
    dims = {}
    for key,a in v.items():
        domain = key if key in ("H","L") else "U"
        scope = (cls>=2) if key=="H" else (cls<2) if key=="L" else np.ones(1406,bool)
        m = result["metrics"][key] = stats(a,x,y,cls,domain)
        for subset,idx in zip(NETWORK,(np.ones(1406,bool),cls<2,cls>=2)):
            ix = scope&idx
            if not ix.any():
                continue
            samples = []
            for ap,xp,yp in zip(*(np.split(v,5) for v in (a,x,y))):
                pred,obs,truth = (v[:,ix].ravel() for v in (ap,xp,yp))
                n,ab,sq,bias,neg,below,gap,*_ = summarize(pred-truth,obs,pred)
                samples.append([ab/n,np.sqrt(sq/n),bias/n,bias,neg/n,below/n,gap/n])
            require(abs(np.mean(samples,axis=0)[0]-m[subset]["mae"])<1e-10,key)
            m[subset].update(seeds=samples,mu=np.mean(samples,axis=0).tolist(),
                             std=np.std(samples,axis=0,ddof=1).tolist())
        for dim,d in zip(("roads","hours","days"),dimensions(a,y,slots,scope)):
            dims[key+"_"+dim] = d
    pack(out/(g+"_dimensions.npz"),**dims)
    states = {"P":p}
    for k in "TRHL":
        states[k] = arrays[k][...,0,:].astype(float)
        states[k+"_raw"] = arrays[k][...,1,:].astype(float)
    for name in ("Q","R2","bound"):
        states[name] = p.copy()
        states[name][...,0] = v[name]
    for key,mask in masks(cls,x,y):
        if key not in LEVELS:
            continue
        result["physics"][key] = {n:physical(a[mask],x[mask]) for n,a in states.items()}
        require(max(result["physics"][key][k]["maximum"] for k in ("T","R","H","L","P"))<1e-3,key)
        result["convex"][key] = dict(first=complement(v["T"][mask],s[...,0][mask],v["P"][mask],.5,y[mask]),
                                      second=complement(v["P"][mask],v["corr"][mask],v["Q"][mask],w,y[mask]))
    for name,mask in masks(cls,x,y):
        result["increment"][name] = [float((abs(v[a]-y)-abs(v[b]-y))[mask].sum()/y.size)
                                     for a,b in (("Q","R2"),("R2","bound"))]
    return result
