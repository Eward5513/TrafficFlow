"""Independent affine reconstruction and mask-based recount of all paired endpoints."""
import numpy as np

from experiment_archive import require
from ..kalman_io_bounds.science import digest
from . import N, POLICIES, STAGES, TOL
from .inputs import parent_path


def rebuild(t,s,l,h,x,cls,lock,policy):
    rate = lock[policy]
    p = t.copy()
    high = cls>=2
    p[:,high] = (1-rate)*t[:,high]+rate*s[:,high]
    if l is not None:
        w = lock["low_fixed"] if policy=="FIX" else .5
        p[:,~high] = (1-w)*t[:,~high]+w*l[:,~high]
    c,k,lam = lock["c"],lock["K"],lock["lam"]
    delta = lam*(h[:2]-p[:2])+lam*k*(x[:2]-(1-c)*h[:2])
    result = dict(P=p,delta=delta)
    for tag,shift in (("A",delta[0]),("C",delta[0]*.5+delta[1]*.5)):
        q = p.copy()
        q[0] += shift
        q[1] += shift
        a = q.copy()
        for i in (0,1):
            a[0,(cls==i)&(x[0]==0)] *= lock["beta"][i]
        z = np.where(a<x,x,a)
        d = z-a
        change = (d[3]+d[1])-(d[0]+d[2])
        z[2,change>0] += change[change>0]
        z[3,change<0] -= change[change<0]
        result.update({"Q"+tag:q,"R"+tag:a,"Z"+tag:z})
    return result


def recount(cls,x,y,left,right,a,b,groups):
    low = cls<2
    truth = (y[0]==0,(y[0]>0)&(x[0]==0),x[0]>0)
    masks = {"half":[low,~low], "class":[cls==0,cls==1], "zero":[low&(x[0]>0),low&(x[0]==0)],
             "floor":[low&(left==i)&(right==j) for i in (False,True) for j in (False,True)],
             "truth":[low&m for m in truth], "cross":[(cls==g)&m for g in (0,1) for m in truth]}
    worst = 0.
    require(masks.keys()==groups.keys(),"layers")
    for layer,parts in masks.items():
        for m,sums in zip(parts,groups[layer],strict=True):
            u,v = a[m],b[m]
            require(len(u)==sums[0],layer)
            diff = abs(np.array([u.sum(),v.sum(),(u-v).sum()])-sums[1:])/max(1,len(u))
            worst = max(worst,float(diff.max()))
    return worst


def verify(plan,key,data,check,path,row):
    t,s,l,h,x,y,files = data
    f = key[0]
    lock = plan["locks"][f]
    cls = np.asarray(plan["frequencies"][f]["cls"]*277)
    require(row["key"]==key and row["n"]==N and row["sources"]==files and
            row["inputs"]==digest(t,s,l,h,x,y) and row["truth"]==digest(y),path)
    worst = 0.
    with np.load(parent_path(plan,key)/"points.npz") as before, np.load(path/"points.npz") as after:
        expected = {w+"."+k for w in POLICIES for k in (*STAGES,"delta","ZC.gain","RC.gain")}
        require(set(after.files)==set(row["saved"])==expected and len(after.files)==len(expected),path)
        for w in POLICIES:
            paths = []
            for arm,source,low in (("2",before,None),("3",after,l)):
                ref = rebuild(t,s,low,h,x,cls,lock,w)
                actual = {}
                for stage,v in ref.items():
                    name = w+"."+stage
                    p = actual[stage] = source[name]
                    if arm=="3":
                        require(digest(p)==row["saved"][name],name)
                    require(p.shape==v.shape and p.dtype==np.float64 and np.isfinite(p).all(),name)
                    check(w+arm+stage,p-v)
                    if stage!="delta":
                        err = abs(y-p)
                        res = (p[3]+p[1])-(p[0]+p[2])
                        stats = [*err.sum(1)/N,err.sum()/(4*N),abs(res).sum()/N]
                        diff = np.asarray(stats)-row["metrics"][w+"."+arm+"."+stage]
                        worst = max(worst,float(abs(diff).max()))
                paths.append(actual)
            a,b = paths
            for stage in STAGES:
                name = w+"."+stage
                u,v = a[stage],b[stage]
                e2,e3 = abs(y-u),abs(y-v)
                gain = e2-e3
                require(np.array_equal(u[:,cls>=2],v[:,cls>=2]) and
                        digest(u,v,gain)==row["hashes"][name] and
                        abs(gain[0].sum()/N-row["gains"][name])<=TOL,name)
                if stage in ("RC","ZC"):
                    saved = after[name+".gain"]
                    require(digest(saved)==row["saved"][name+".gain"] and np.array_equal(saved,gain[0]),name)
                    for tag,j in (("best",gain[0].argmax()),("worst",gain[0].argmin())):
                        case = row["cases"][name+"."+tag]
                        require(case["key"] == [*key,int(j//1406)+11,plan["frequencies"][f]["edges"][j%1406]]
                                and case["gain"]==gain[0,j],case["key"])
                mode = "A" if stage.endswith("A") else "C"
                flags = [z["Z"+mode][0]>z["R"+mode][0] for z in paths]
                worst = max(worst,recount(cls,x,y,*flags,e2[0],e3[0],row["layers"][name]))
    require(worst<=TOL,(key,worst))
    return dict(key=key,inputs=row["inputs"],stats=worst,checks=check.rows,outputs=4,pairs=2,
                points=N,stages=list(STAGES))
