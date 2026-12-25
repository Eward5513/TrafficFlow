"""Paired four-state endpoints. No target enters predict()."""
import numpy as np

from experiment_archive import read, require
from ..kalman_io_bounds.science import digest, lift, residual
from . import LAYERS, N, POLICIES, SOURCE_TOL, STAGES, TOL
from .inputs import flow_checks, parent_path, point


def predict(t,s,l,h,x,cls,lock,w,check):
    lo = cls<2
    high = ~lo
    p2 = t+np.where(lo,0.,lock[w])*(s-t)
    d = np.where(lo,.5 if w=="EQ" else lock["low_fixed"],0.)*(l-t)
    lam = lock["lam"]
    j = h[:2]+lock["K"]*(x[:2]-(1-lock["c"])*h[:2])
    r = np.where(lo & (x[0]==0),np.array([*lock["beta"],1.,1.])[cls],1.)

    def path(p,arm):
        delta = lam*(j-p[:2])
        v = dict(P=p,delta=delta)
        check(w+arm+".native",residual(p),SOURCE_TOL["conservation"])
        for mode,shift in (("A",delta[0]),("C",delta.mean(0))):
            name = w+arm+mode
            q = p.copy()
            q[:2] += shift
            after = q.copy()
            after[0] *= r
            _,_,_,z = lift(after,x)
            check(name+".net",q[0]-q[1]-(p[0]-p[1]))
            check(name+".sync",residual(q)-residual(p))
            check(name+".shrink",residual(after)-residual(q)+after[0]-q[0])
            check(name+".X4",residual(z)-residual(after))
            require(np.all(z>=x) and np.array_equal(z[:2],np.maximum(after[:2],x[:2])),name)
            v.update({"Q"+mode:q,"R"+mode:after,"Z"+mode:z})
        return v

    a,b = path(p2,"2"),path(p2+d,"3")
    for stage in (*STAGES,"delta"):
        require(np.array_equal(a[stage][:,high],b[stage][:,high]),(w,stage,"high"))
    check(w+".D",b["P"]-a["P"]-d)
    via_i,via_o = (1-lam/2)*d[0],-lam/2*d[1]
    for mode,shift in (("A",(1-lam)*d[0]),("C",via_i+via_o)):
        q,after,z = (k+mode for k in "QRZ")
        gap = b[q][0]-a[q][0]
        check(w+q,gap-shift)
        check(w+after,b[after][0]-a[after][0]-r*gap)
        expected = np.maximum(b[after][0],x[0])-np.maximum(a[after][0],x[0])
        check(w+z,b[z][0]-a[z][0]-expected)
        zero = (cls==0)&(x[0]==0)
        require(not r[zero].any() and all(not v[k][0,zero].any() for k in (after,z) for v in (a,b)),w)
    return a,b,r,via_i,via_o


def metrics(v,y):
    errors = abs(v-y)
    return [*errors.mean(1).tolist(),float(errors.mean()),float(abs(residual(v)).mean())]


def strata(a,b,cls,x,y,stage):
    mode = "A" if stage.endswith("A") else "C"
    lo = cls<2
    zero = x[0]==0
    floors = 2*(a["R"+mode][0]<x[0])+(b["R"+mode][0]<x[0])
    truth = np.where(y[0]==0,0,np.where(zero,1,2))
    code = dict(half=~lo, **{"class":cls}, zero=zero, floor=floors, truth=truth, cross=3*cls+truth)
    ea,eb = (abs(v[stage][0]-y[0]) for v in (a,b))
    gain = ea-eb
    result = {}
    for k,labels in LAYERS.items():
        mask = slice(None) if k=="half" else lo
        values = [np.bincount(code[k][mask],None if v is None else v[mask],minlength=len(labels))
                  for v in (None,ea,eb,gain)]
        sums = np.stack(values,axis=1)
        require(sums.shape==(len(labels),4) and sums[:,0].sum()==(N if k=="half" else N//2)
                and abs(sums[:,3].sum()/N-gain.mean())<=TOL,(stage,k))
        result[k] = sums.tolist()
    low,high = result["half"]
    require(high[3]==0 and abs(low[3]/low[0]/2-gain.mean())<=TOL,stage)
    return gain,result


def example(key,edges,j,gain,a,b,r,cls,data):
    return dict(key=point(key,edges,j),gain=float(gain[j]),cls=int(cls[j]),r=float(r[j]),
                inputs={k:v[:,j].tolist() for k,v in zip(("T","S","L","H","X","y"),data[:6],strict=True)},
                paths=[{k:v[:,j].tolist() for k,v in path.items()} for path in (a,b)])


def compute(plan,key,data,check):
    t,s,l,h,x,y,files = data
    info = plan["frequencies"][key[0]]
    cls = np.tile(info["cls"],277)
    lock = plan["locks"][key[0]]
    base = parent_path(plan,key)
    ref = read(base/"statistics.json")
    require(ref["key"]==key and ref["inputs"]==digest(t,s,h,x,y) and ref["truth"]==digest(y),key)
    row = dict(key=key,n=N,truth=digest(y),inputs=digest(*data[:6]),sources=files,
               metrics={},layers={},gains={},cases={},hashes={},attribution={},parent=ref["inputs"])
    saved = {}
    with np.load(base/"points.npz",allow_pickle=False) as previous:
        for w in POLICIES:
            a,b,r,via_i,via_o = predict(t,s,l,h,x,cls,lock,w,check)
            require(np.array_equal(previous["r"],r),w)
            # The first endpoint is already immutable at the parent. Keep a reference and exact digests.
            for k in (*STAGES,"delta"):
                name = w+"."+k
                require(np.array_equal(previous[name],a[k]) and
                        digest(a[k])==ref["hashes"]["arrays"][name],(key,name))
                saved[name] = b[k]
            for stage in STAGES:
                name = w+"."+stage
                for arm,v in (("2",a),("3",b)):
                    row["metrics"][w+"."+arm+"."+stage] = metrics(v[stage],y)
                gain,groups = strata(a,b,cls,x,y,stage)
                row["layers"][name] = groups
                row["gains"][name] = float(gain.mean())
                row["hashes"][name] = digest(a[stage],b[stage],abs(a[stage]-y)-abs(b[stage]-y))
                require(abs(row["metrics"][w+".2."+stage][0]-ref["mae"][name])<=TOL,name)
                if stage in ("ZC","RC"):
                    saved[name+".gain"] = gain
                    for tag,idx in (("best",gain.argmax()),("worst",gain.argmin())):
                        row["cases"][name+"."+tag] = example(key,info["edges"],int(idx),gain,a,b,r,cls,data)
            err = a["QC"][0]-y[0]
            step_i = abs(err)-abs(err+via_i)
            step_o = abs(err+via_i)-abs(err+via_i+via_o)
            check(w+".attribution",step_i+step_o-(abs(err)-abs(b["QC"][0]-y[0])))
            row["attribution"][w] = [float(v.mean()) for v in (step_i,step_o,abs(via_i),abs(via_o))]
    row["flow"] = flow_checks(plan,key,row["metrics"])
    row["qc"] = check.rows
    row["saved"] = {k:digest(v) for k,v in saved.items()}
    return saved,row
