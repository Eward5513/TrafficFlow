"""FP64 LAD on a pair of disjoint road masks, with verifiable vertex lower bounds."""
import time
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import DAYS, digest
from MSTT.fusion4.protocol import progress
from MSTT.fjs.protocol import FITS, local, name, prior, archive
from MSTT.fjs.sources import load
from analysis.mstt_timee_as_fusion4.calibrate import kernel
from analysis.mstt_timee_fusion4.calibration import solve, certificate, line

VERTICES = np.array([[0,0,0,0],[0,0,1,0],[0,0,0,1],[0,0,1,1],[1,0,0,0],[1,8,0,0]],float)
TOL = 1e-10


def physical(v):
    a,b,h,l = v
    return [h/(1-a) if a<1 else .5,l/(1-a) if a<1 else .5,b/a if a else 1.,a]


def effective(coef):
    h,l,k,a = coef
    return np.array([a,k*a,h*(1-a),l*(1-a)])


def simplex(weights):
    w = np.maximum(0.,weights)
    require(w.sum()>0 and np.isfinite(w).all(),w)
    return w/w.sum()


def direct(t,r,x,y,h,l,high,c):
    return t-y,r-t,x-(1-c)*r,np.where(high,h-t,0.),np.where(high,0.,l-t)


def residual(basis,v):
    z,u,r,h,l = basis
    a,b,w1,w2 = v
    return z+a*u+b*r+w1*h+w2*l


def plane(basis,v):
    e = residual(basis,v)
    sign = np.sign(e)
    offset,*grad = [(sign*d).mean() for d in basis]
    return abs(e).mean(),offset+VERTICES@grad


def joint(basis,starts):
    # Simplex over six vertices. A feasible primal and the normalized dual mixture
    # are checked from the actual samples, independent of the LP status/tolerances.
    vertices,cuts,values,trace = [],[],[],[]
    def sample(v):
        score,cut = plane(basis,v)
        vertices.append(v.tolist())
        cuts.append(cut)
        values.append(score)
    for z in starts:
        sample(effective(z))
    for _ in range(260):
        best = int(np.argmin(values))
        scale = 1e4
        rows = (np.array(cuts)-values[best])*scale
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",OptimizeWarning)
            fit = linprog([0.]*6+[1.],A_ub=np.c_[rows,-np.ones(len(rows))],b_ub=np.zeros(len(rows)),
                          A_eq=[[1.]*6+[0.]],b_eq=[1.],bounds=[(0.,1.)]*6+[(None,None)],
                          method="highs-ds",options=dict(primal_feasibility_tolerance=1e-9,
                                                        dual_feasibility_tolerance=1e-9))
        require(fit.success,fit.message)
        dual = simplex(-fit.ineqlin.marginals)
        lower = (dual@np.array(cuts)).min()
        gap = values[best]-lower
        trace.append([values[best],lower,gap])
        if gap<=3e-9:
            break
        v = simplex(fit.x[:6])@VERTICES
        # Project only floating-point residue at a facet.
        a,b,h,l = v
        a = np.clip(a,0.,1.)
        sample(np.array([a,np.clip(b,0,8*a),np.clip(h,0,1-a),np.clip(l,0,1-a)]))
    require(-TOL<=gap<=1e-8,trace[-1])
    v = vertices[best]
    coef = np.clip(physical(v),0.,[1,1,8,1]).tolist()
    return dict(coef=coef,vector=v,mae=values[best],identifiable=dict(K=v[0]!=0,alpha=v[0]!=1),
                cuts=np.array(cuts).tolist(),points=vertices,weights=dual.tolist(),trace=trace,
                lower=lower,gap=gap,iterations=len(trace))


def half(y,d):
    y,d = y.ravel(),d.ravel()
    a = line(y,d,fallback=.5)
    t = a["t"]
    err = d*t-y
    # Dual subgradient at weighted median, including flat directions and boundary optima.
    hit = abs(err)<=1e-12*(1+abs(d))
    sign = np.sign(err)
    sign[hit] = 0.
    mass = abs(d[hit]).sum()
    if mass:
        sign[hit] = np.sign(d[hit])*np.clip(-(d*sign).sum()/mass,-1.,1.)
    cut = [(-sign*y).mean(),(sign*(d-y)).mean()]
    gap = abs(err).mean()-min(cut)
    require(-TOL<=gap<=TOL and abs(a["mae"]-abs(err).mean())<TOL,a)
    return dict(a,gap=gap,vertices=cut,kinks=int(hit.sum()),tie="lower median, flat 0.5")


def data(s,f,fold):
    split = "train" if fold=="train" else "validation"
    d = load(s,f,split)
    ids = np.arange(len(d["x"]))
    if fold not in ("train","val"):
        keep = ids//277%4!=int(fold)-22
        ids = ids[keep]
    return ([d[k][ids,:,0,0].astype(float) for k in "TRHL"]+
            [d[k][ids].astype(float) for k in ("x","y")]+[d["cls"]>=2,ids])


def fit(s,f,fold):
    folder = local(s,f)/"solve"/fold
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"result.json").exists():
        return
    kernel_sha = kernel(folder)
    t,r,h,l,x,y,hi,ids = data(s,f,fold)
    c = read(local(s,f)/"reuse/source.json")["ref"]["c"]
    result = dict(fold=fold,rows=digest(ids),n=t.size,kernel=kernel_sha,c=c)
    require(t.size==(7789240 if fold in ("train","val") else 5841930),fold)
    for method in ("S1","S2","S3"):
        progress(f,phase="LAD",method=method,fold=fold)
        path = folder/(method+".json")
        if path.exists():
            result[method] = read(path)
            continue
        start = time.monotonic()
        if method=="S3":
            row = joint(direct(t,r,x,y,h,l,hi,c),[result[k]["coef"] for k in ("S1","S2")])
        else:
            layers = [half(y[:,mask]-t[:,mask],v[:,mask]-t[:,mask]) for mask,v in ((hi,h),(~hi,l))] if method=="S2" else []
            alpha = [v["t"] for v in layers] or [.5,.5]
            p = t+np.where(hi,*alpha)*(np.where(hi,h,l)-t)
            q = solve(p,r,x,y,c,certify=True)
            row = dict(coef=[*alpha,*q["gains"]],P=abs(p-y).mean(),mae=q["mae"],halves=layers,fit=q,
                       gap=q["certificate"]["gap"],lower=q["certificate"]["lower"])
        row["seconds"] = time.monotonic()-start
        record(path,row)
        result[method] = row
    record(folder/"result.json",result)


def check(s,f,fold,result):
    t,r,h,l,x,y,hi,ids = data(s,f,fold)
    c = read(local(s,f)/"reuse/source.json")["ref"]["c"]
    require(result["c"]==c and result["rows"]==digest(ids) and result["n"]==x.size,fold)
    basis = direct(t,r,x,y,h,l,hi,c)
    held = {}
    for m in ("S1","S2","S3"):
        row = result[m]
        ah,al,k,a = row["coef"]
        violation = max(0.,-ah,-al,-k,-a,ah-1,al-1,k-8,a-1)
        p = np.where(hi,(1-ah)*t+ah*h,(1-al)*t+al*l)
        q = (1-a)*p+a*(r+k*(x-(1-c)*r))
        error = abs(q-y).mean()
        identity = abs(residual(basis,effective(row["coef"]))-(q-y)).max()
        if m=="S3":
            # Rebuild the weighted sign vector. No use of the solver's intercepts.
            weights = simplex(np.array(row["weights"]))
            sign = np.zeros_like(y)
            for w,v in zip(weights,row["points"],strict=True):
                if w:
                    sign += w*np.sign(residual(basis,v))
            np.clip(sign,-1.,1.,out=sign)
            bound = min((sign*residual(basis,v)).mean() for v in VERTICES)
            require(abs(np.array(row["vector"])-effective(row["coef"])).max()<TOL and
                    error<=min(result[k]["mae"] for k in ("S1","S2"))+1e-8,fold)
        else:
            bound = certificate(p.ravel(),r.ravel(),x.ravel(),y.ravel(),c,[k,a])["lower"]
            if m=="S2":
                for item,mask,tau,expert in zip(row["halves"],(hi,~hi),(ah,al),(h,l),strict=True):
                    # Rebuild both directional derivatives directly at the fitted P.
                    # Only observations at a kink may contribute either sign.
                    slope = expert[:,mask]-t[:,mask]
                    err = p[:,mask]-y[:,mask]
                    atom = abs(err)<=1e-12*(1+abs(slope))
                    signed = np.sum(slope*np.sign(err),where=~atom)/err.size
                    free = np.sum(abs(slope),where=atom)/err.size
                    left,right = signed-free,signed+free
                    require((tau==0 or left<=TOL) and (tau==1 or right>=-TOL)
                            and np.count_nonzero(slope)==item["used"],(fold,m,tau,left,right))
                    item["directional"] = [left,right]
                    require(abs(item["mae"]-abs(p[:,mask]-y[:,mask]).mean())<TOL and
                            tau==item["t"] and item["gap"]<=TOL,item)
            require(abs(row["P"]-abs(p-y).mean())<TOL,m)
        require(violation==0 and identity<TOL and abs(row["mae"]-error)<TOL and
                -TOL<=error-bound<=(1e-8 if m=="S3" else TOL),(m,fold,error,bound,identity))
        row["review"] = dict(loss=error,P=abs(p-y).mean(),violation=violation,identity=identity,
                             gap=error-bound,lower=bound)
        if fold not in ("train","val"):
            d = load(s,f,"validation")
            val = np.flatnonzero(np.arange(5540)//277%4==int(fold)-22)
            require(not np.intersect1d(ids,val).size and len(val)==5*277,fold)
            u,v,hh,ll = (d[key][val,:,0,0].astype(float) for key in "TRHL")
            pp = u+np.where(hi,ah,al)*(np.where(hi,hh,ll)-u)
            qq = pp+a*(v+k*(d["x"][val]-(1-c)*v)-pp)
            held[m] = dict(day=DAYS["validation"][int(fold)-22],rows=digest(val),
                           blocks=abs(qq-d["y"][val]).reshape(5,-1).mean(1).tolist())
    return held


def combine(s,f):
    folder = local(s,f)/"solve"
    results,held = {},{}
    for fold in FITS:
        progress(f,phase="independent LAD certificate",fold=fold)
        z = results[fold] = read(folder/fold/"result.json")
        held[fold] = check(s,f,fold,z)
    ref = read(local(s,f)/"reuse/source.json")["ref"]
    for split,old in (("train",read(prior(s,f,"initial")/"initial.json")["fit"]["gains"]),("val",ref["origin"])):
        require(np.max(abs(np.array(results[split]["S1"]["coef"][2:])-old))<1e-8,(split,old))
    oof = {m:float(np.mean([held[k][m]["blocks"] for k in FITS[2:]])) for m in ("S1","S2","S3")}
    record(folder/"certified.json",dict(solutions=results,held=held,oof=oof))
    archive(s,name(f,"solve"),folder,dict(input_sha=s["inputs"][f],sources=s["old"][f],
                                        result=sha(folder/"certified.json")))
