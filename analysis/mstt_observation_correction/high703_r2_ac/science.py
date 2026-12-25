"""Shared daily computation. Targets enter only after the predictors have been constructed."""
import numpy as np

from experiment_archive import require
from ..kalman_io_bounds.science import lift, gap, residual, digest
from ..dual_kalman_fusion.science import endpoint, pair_digest
from . import FIELDS, LAYERS, N, POLICIES, SOURCE_TOL, STAGES, STATES, TOL
from .sources import Check, historical, point

METRICS = ("mae","mse","bias")
DIAG = ("count","sum","max","abs_cost","squared_cost")
GROUP = ("n","A","C","win","loss","positive","negative","gain","tol_win","tol_loss")


def predict(t,s,h,x,cls,lock,check):
    c,k,lam = (lock[v] for v in ("c","K","lam"))
    p = 1-c
    prior = h[:2]+k*(x[:2]-p*h[:2])
    bk = (1-lam)*t[0]+lam*prior[0]
    trigger = (cls<2)&(x[0]==0)
    r = np.where(trigger,np.array([*lock["beta"],1.,1.])[cls],1.)
    out = dict(r=r,trigger=trigger)
    low = cls<2
    for w in POLICIES:
        weight = np.where(low,0.,lock[w])
        base = t+weight*(s-t)
        delta = lam*(prior-base[:2])
        di,do = delta
        diff = do-di
        dh = h[0]-h[1]
        a = endpoint(base,di)
        dual = endpoint(base,(di+do)/2)
        old = base.copy()
        old[0] += di
        check(w+".native",residual(base),SOURCE_TOL["conservation"])
        check(w+".old_mix",a[0]-((1-lam)*base[0]+lam*prior[0]))
        check(w+".old_BK",a[0]-(bk+(1-lam)*weight*(s[0]-t[0])))
        check(w+".difference",diff-lam*(base[0]-base[1]-dh+k*(x[1]-x[0]+p*dh)))
        check(w+".shift",dual[:2]-a[:2]-diff/2)
        check(w+".stocks",dual[2:]-a[2:],0)
        check(w+".net",dual[0]-dual[1]-(a[0]-a[1]))
        v = dict(P=base,delta=delta)
        for path,q in (("old",old),("A",a),("C",dual)):
            name = w+"."+path
            after = q.copy()
            after[0] *= r
            b,d,rho,z = lift(after,x)
            check(name+".Q",residual(q)-residual(base)+(di if path=="old" else 0))
            check(name+".R",residual(after)-residual(q)+after[0]-q[0])
            check(name+".Z",residual(z)-residual(after))
            require(np.all(z>=x) and np.array_equal(z[:2],np.maximum(after[:2],x[:2])),name)
            v.update({"Q"+path:q,"R"+path:after,"Z"+path:z})
        check(w+".Rgap",v["RC"][0]-v["RA"][0]-r*diff/2)
        for stage in "QRZ":
            check(w+".old_equal_"+stage,v[stage+"old"][0]-v[stage+"A"][0],0)
        dist = lambda st: abs(v[st+"A"][0]-v[st+"C"][0])
        require((dist("Z")<=dist("R")+TOL).all() and not dist("Z")[r==0].any(),w)
        for key,vec in v.items():
            if w=="FIX":
                require(np.array_equal(vec[:,low],out["EQ."+key][:,low]),key)
            out[w+"."+key] = vec
    return out


def labels(cls,x,y,delta,trigger,changes,gi,go):
    diff = delta[1]-delta[0]
    trade = (gi>0)&(go<0)
    return dict(half=cls>=2,cls=cls,trigger=trigger,changed=2*changes[0]+changes[1],
                observed=2*(x[0]>0)+(x[1]>0),truth=np.searchsorted([0,4,19],y[0]),
                sign=np.sign(diff).astype(int)+1,spread=np.searchsorted([0,.01,.1,1],abs(diff)),
                trade=trade,only_out=trade&(x[0]==0)&(x[1]>0))


def strata(codes,a,c,g):
    result = {}
    fields = [None,a,c,g>0,g<0,np.maximum(g,0),np.minimum(g,0),g,g>TOL,g< -TOL]
    for k,names in LAYERS.items():
        values = np.stack([np.bincount(codes[k],weights=v,minlength=len(names)) for v in fields],axis=1)
        require(values.shape==(len(names),len(GROUP)) and values[:,0].sum()==N and
                abs(values[:,7].sum()/N-g.mean())<=TOL and np.max(abs(values[:,7]-values[:,5]-values[:,6]))/N<=TOL,k)
        result[k] = values.tolist()
    return result


def metrics(v,y):
    err = v-y
    fields = [*err,err.ravel(),v[0]-v[1]-(y[0]-y[1]),(v[0]+v[1]-y[0]-y[1])/2]
    return [[float(abs(e).mean()),float(np.mean(e*e)),float(e.mean())] for e in fields]


def diagnostics(v,x,y):
    r = abs(residual(v))
    g = abs(gap(v))
    b,d,rho,z = lift(v,x)
    def effect(step,base):
        e = base-y
        change = e+step
        return np.stack([(step!=0).sum(1),step.sum(1),step.max(1),
                         (abs(change)-abs(e)).sum(1),(change*change-e*e).sum(1)],axis=1).tolist()
    return dict(res=[float(r.sum()),float(r.max()),int((r!=0).sum()),int((r>1e-4).sum())],
                adjacent=[float(g.sum()),float(g.max()),int((g>1e-4).sum())],
                negative=effect(np.maximum(-v,0),v),below=effect(d,v),comp=effect(z-b,b))


def example(key,edges,j,value,w,arr,h,x,y,cls):
    z = {k:arr[w+"."+k][:,j].tolist() for k in (*STAGES,"delta")}
    return dict(key=point(key,edges,j),value=float(value),cls=int(cls[j]),r=float(arr["r"][j]),
                H=h[:,j].tolist(),X=x[:,j].tolist(),y=y[:,j].tolist(),**z)


def compute(plan,key,data,check):
    t,s,h,x,y,extra = data
    f = key[0]
    info = plan["frequencies"][f]
    cls = np.tile(info["cls"],277)
    arr = predict(t,s,h,x,cls,plan["locks"][f],check)
    history = historical(plan,key,check,arr,extra,t,s,x,y,cls)
    row = dict(key=key,n=N,truth=digest(y),inputs=digest(t,s,h,x,y),bare=extra["bare"],history=history,
               mae={},metrics={},diagnostics={},layer={},road={},cases={},hashes={},gain={},wins={})
    arr["y"] = y
    for w in POLICIES:
        v = {k:arr[w+"."+k] for k in (*STAGES,"delta")}
        changes = [v["R"+k][0]!=v["Q"+k][0] for k in "AC"]
        def save(label,values,eligible=None):
            if eligible is not None and not eligible.any():
                return
            j = int(np.argmax(values if eligible is None else np.where(eligible,values,-np.inf)))
            row["cases"][w+"."+label] = example(key,info["edges"],j,values[j],w,arr,h,x,y,cls)
        for stage in STAGES:
            name = w+"."+stage
            p = v[stage]
            row["metrics"][name] = m = metrics(p,y)
            row["mae"][name] = m[0][0]
            row["diagnostics"][name] = diagnostics(p,x,y)
            if stage.startswith("R"):
                b,d,rho,z = lift(p,x)
                require((abs(z[:2]-y[:2])<=abs(p[:2]-y[:2])+TOL).all(),name)
                row["hashes"][name+".lift"] = digest(b,d,rho)
                if stage!="Rold":
                    cost = (abs(z[2:]-y[2:])-abs(b[2:]-y[2:])).sum(0)
                    save(stage+".comp",cost,rho!=0)
        for stage in "QRZ":
            name = w+"."+stage
            a,c = v[stage+"A"],v[stage+"C"]
            ea,ec = abs(a-y),abs(c-y)
            gain = ea-ec
            gi,go = gain[:2]
            row["hashes"][name+".pair"] = pair_digest(a,c,y)
            row["gain"][name] = float(gi.sum())
            row["wins"][name] = [int((gi>0).sum()),int((gi<0).sum()),int((gi>TOL).sum()),int((gi< -TOL).sum())]
            require(abs(gi.mean()-row["mae"][name+"A"]+row["mae"][name+"C"])<=TOL,name)
            codes = labels(cls,x,y,v["delta"],arr["trigger"],changes,gi,go)
            row["layer"][name] = strata(codes,ea[0],ec[0],gi)
            row["road"][name] = gi.reshape(277,1406).sum(0).tolist()
            if stage!="Q":
                arr[name+".I_gain"] = gi
                save(stage+".best",gi)
                save(stage+".harm",-gi)
                save(stage+".trade",-go,codes["trade"])
                save(stage+".only_out",gi,codes["observed"]==1)
    row["qc"] = check.rows
    row["hashes"]["arrays"] = {k:digest(v) for k,v in arr.items()}
    return arr,row
