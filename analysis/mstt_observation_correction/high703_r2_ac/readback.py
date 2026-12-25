"""Audit all saved endpoints from original sources using affine forms and direct masks."""
import numpy as np

from experiment_archive import require
from ..kalman_io_bounds.science import digest
from . import LAYERS, N, POLICIES, STAGES, TOL


def recount(row,name,a,c,y,x,cls,delta,changed):
    ea,ec = a-y,c-y
    g = abs(ea)-abs(ec)
    require(row["hashes"][name+".pair"]==digest(g,ea**2-ec**2),name)
    d = delta[1]-delta[0]
    i = g[0]
    ok = (i>0)&(g[1]<0)
    seen = (x[0]==0)&(x[1]>0)
    trigger = (x[0]==0)&(cls<=1)
    code = dict(half=cls//2,cls=cls,trigger=trigger,changed=changed,
                observed=np.where(x[0]==0,0,2)+(x[1]!=0),
                truth=(y[0]>0).astype(int)+(y[0]>=5)+(y[0]>=20),
                sign=np.where(d==0,1,np.where(d>0,2,0)),
                spread=sum((abs(d)>b).astype(int) for b in (0,.01,.1,1)),
                trade=ok,only_out=seen&ok)
    require(abs(i.mean()-row["gain"][name]/N)<=TOL and
            np.array_equal(i.reshape(-1,1406).sum(0),row["road"][name]) and
            row["wins"][name]==[np.count_nonzero(test) for test in (i>0,i<0,i>TOL,i< -TOL)],name)
    worst = 0.
    for layer,names in LAYERS.items():
        for j in range(len(names)):
            m = code[layer]==j
            v = i[m]
            expected = [v.size,abs(ea[0,m]).sum(),abs(ec[0,m]).sum(),(v>0).sum(),(v<0).sum(),
                        v[v>0].sum(),v[v<0].sum(),v.sum(),(v>TOL).sum(),(v< -TOL).sum()]
            err = abs(np.array(expected)-row["layer"][name][layer][j])
            require(not err[[0,3,4,8,9]].any() and err.max()/N<=TOL,(name,layer,j,err))
            worst = max(worst,float(err.max()/N))
    return worst


def verify(plan,key,data,check,path,row):
    t,s,h,x,y = data
    info = plan["frequencies"][key[0]]
    lock = plan["locks"][key[0]]
    cls = np.asarray(info["cls"]*277)
    require(row["key"]==key and row["inputs"]==digest(t,s,h,x,y) and row["truth"]==digest(y),path)
    r = np.ones(N)
    for g in (0,1):
        r[(cls==g)&(x[0]==0)] = lock["beta"][g]
    k,alpha = lock["K"],lock["lam"]
    beta = alpha*k
    innovation = x[:2]-(1-lock["c"])*h[:2]
    with np.load(path/"points.npz",allow_pickle=False) as archive:
        hashes = row["hashes"]["arrays"]
        require(len(archive.files)==len(hashes) and set(hashes)==set(archive.files),path)
        v = {n:archive[n] for n in archive.files}
        require({n:digest(b) for n,b in v.items()}==hashes and np.array_equal(y,v["y"])
                and np.array_equal(r,v["r"]) and np.array_equal(v["trigger"],(cls<2)&(x[0]==0)),path)
    worst = 0.
    for w in POLICIES:
        a = lock[w]
        p = t.copy()
        p[:,cls>1] = (1-a)*t[:,cls>1]+a*s[:,cls>1]
        diff = alpha*(h[:2]-p[:2])+beta*innovation
        check(w+".delta",v[w+".delta"]-diff)
        expected = {"P":p}
        for mode in ("old","A","C"):
            q = p.copy()
            if mode=="C":
                q[:2] += diff.mean(0)
            else:
                q[0] = (1-alpha)*p[0]+alpha*((1-k*(1-lock["c"]))*h[0]+k*x[0])
                if mode=="A":
                    q[1] += diff[0]
            after = q.copy()
            after[0] *= r
            z = np.where(after<x,x,after)
            d = z-after
            rho = (d[3]+d[1])-(d[0]+d[2])
            z[2,rho>0] += rho[rho>0]
            z[3,rho<0] -= rho[rho<0]
            expected.update({"Q"+mode:q,"R"+mode:after,"Z"+mode:z})
            saved = v[w+".R"+mode]
            b = np.maximum(saved,x)
            step = b-saved
            charge = step[3]-step[2]-step[0]+step[1]
            require(digest(b,step,charge)==row["hashes"][w+".R"+mode+".lift"],mode)
        for stage in STAGES:
            name = w+"."+stage
            actual = v[name]
            check(name,expected[stage]-actual)
            e = actual-y
            fields = [*e,e,e[0]-e[1],(e[0]+e[1])*.5]
            metrics = [[np.sum(abs(z))/z.size,(z*z).sum()/z.size,z.sum()/z.size] for z in fields]
            require(np.max(abs(np.array(metrics)-row["metrics"][name]))<=TOL,name)
            worst = max(worst,float(abs(abs(expected[stage]-y).mean(1)[0]-row["mae"][name])))
        changed = 2*(v[w+".RA"][0]!=v[w+".QA"][0])+(v[w+".RC"][0]!=v[w+".QC"][0])
        for st in "QRZ":
            n = w+"."+st
            left,right = v[n+"A"],v[n+"C"]
            check(n+".gap",(right[0]-left[0])-(expected[st+"C"][0]-expected[st+"A"][0]))
            if st!="Q":
                require(np.array_equal(v[n+".I_gain"],abs(left[0]-y[0])-abs(right[0]-y[0])),n)
            worst = max(worst,recount(row,n,left,right,y,x,cls,v[w+".delta"],changed))
    require(worst<=TOL,path)
    return dict(key=key,checks=check.rows,stats=worst,inputs=row["inputs"],outputs=8,points=N)
