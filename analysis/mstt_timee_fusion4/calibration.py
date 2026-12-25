"""Deterministic binary64 LAD on 0 <= b <= 8a <= 8."""
import numpy as np

from experiment_archive import require
from analysis.mstt_timee_loo_decoupled.fusion.fit import line

TOL = 1e-10


def certificate(p,r,x,y,c,gains):
    """Independent lower bound from convex combinations of supporting planes.

    Every sign vector in [-1,1]^n gives a global affine minorant. Recompute
    the bound on the three vertices after normalizing the LP weights.
    """
    from scipy.optimize import linprog
    K,a = gains
    u,v,z = r-p,x-(1-c)*r,p-y
    b = K*a
    err = z+a*u+b*v
    score = float(abs(err).mean())
    planes = []
    for d in (1e-7,1e-9,1e-11):
        for i,j in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)):
            sign = np.sign(err+d*(i*u+j*v))
            f,g,h = ((sign*t).mean() for t in (z,u,v))
            planes.append([f,f+g,f+g+8*h])
    cuts = np.array(planes)
    # Maximize the minimum over vertices. The LP guides selection only.
    A = (score-cuts.T)*1e6
    res = linprog([0.]*len(cuts)+[1.],A_ub=np.c_[A, -np.ones(3)],b_ub=np.zeros(3),
                  A_eq=[[*np.ones(len(cuts)),0]],b_eq=[1.],bounds=[(0.,None)]*len(cuts)+[(None,None)],
                  method="highs-ds")
    require(res.success,res.message)
    mass = np.maximum(0.,res.x[:-1])
    mass /= mass.sum()
    lower = float((mass@cuts).min())
    proof = dict(planes=planes,weights=mass.tolist(),lower=lower,gap=score-lower)
    if score-lower>TOL and 0<a<1 and 0<K<8:
        # The eight sampled directions can miss a narrow sector at a kink.
        # For an interior solution, seek a zero-slope minorant by choosing
        # individual dual coordinates near the kink. Never change a or b.
        active = abs(err)<=1e-9*(1+abs(u)+abs(v))
        sign = np.sign(err)
        sign[active] = 0.
        matrix = np.stack((u[active],v[active]))
        rhs = -np.array([(sign*t).sum() for t in (u,v)])
        require(matrix.shape[1]>0, ("no active residuals",proof["gap"]))
        dual = linprog(-err[active]*1e9,A_eq=matrix,b_eq=rhs,
                       bounds=(-1.,1.),method="highs-ds")
        require(dual.success,dual.message)
        # Any vector in the box gives a global lower bound, even when the
        # near-zero residuals are nonzero or the LP equalities are inexact.
        sign[active] = np.clip(dual.x,-1.,1.)
        f,g,h = ((sign*t).mean() for t in (z,u,v))
        vertices = [f,f+g,f+g+8*h]
        lower = float(min(vertices))
        proof.update(sampled_gap=proof["gap"],sampled_weights=mass.tolist(),
                     active=np.flatnonzero(active).tolist(),dual=sign[active].tolist(),
                     planes=planes+[vertices],weights=[0.]*len(planes)+[1.],
                     lower=lower,gap=score-lower)
    return proof


def solve(p,r,x,y,c,*,certify=False):
    p,r,x,y = [np.ascontiguousarray(t,dtype=np.float64).ravel() for t in (p,r,x,y)]
    u,v,z = r-p,x-(1-c)*r,y-p
    n = len(z)
    require(n and all(a.shape==(n,) and np.isfinite(a).all() for a in (u,v,z)),n)
    trace = []

    def profile(a):
        # Minimize along the segment b in [0,8a]. Equal minima take the lower median.
        target = z-a*u
        b = 8*a*line(target,8*a*v)["t"] if a else 0.
        err = b*v-target
        s = np.sign(err)
        hit = abs(err)<=2e-13
        s[hit] = 0
        da,db = float((u*s).sum()),float((v*s).sum())
        # At a median choose a zero-residual subgradient cancelling d/db.
        # At an active bound the remaining normal enters the envelope slope.
        if hit.any():
            w,t = v[hit],u[hit]
            weight = abs(w).sum()
            if weight:
                factor = np.clip(-db/weight,-1.,1.)
                da += float(factor*(t*np.sign(w)).sum())
                db += float(factor*weight)
        if 0<b<8*a:
            require(abs(db)/n<2e-11,(a,b,db/n))
        slope = (da+(8*db if b==8*a and db<0 else 0.))/n
        row = [float(a),float(b),float(abs(err).mean()),float(slope)]
        trace.append(row)
        return row

    left,right = 0.,1.
    zero,one = profile(0.),profile(1.)
    for _ in range(39):
        a = (left+right)*.5
        if profile(a)[3] < -1e-14:
            left = a
        else:
            right = a
    row = profile(0. if left==0 else right)
    a,b,score,_ = row
    K = b/a if a else 1.
    original = (1-a)*p+a*(r+K*v)
    identity = float(abs(original-(p+a*u+b*v)).max())
    edges = [zero[2],one[2],line(z,u)["mae"],line(z,u+8*v)["mae"]]
    local = [float(abs(z-aa*u-np.clip(b+db,0.,8*aa)*v).mean())
             for da in (-1e-5,0,1e-5) for db in (-1e-5,0,1e-5) for aa in [np.clip(a+da,0.,1.)]]
    require(0<=a<=1 and 0<=K<=8 and identity<TOL and right-left<2e-12 and
            score<=min(*local,*edges,*(t[2] for t in trace))+TOL and abs(abs(original-y).mean()-score)<TOL,
            (row,edges,identity))
    result = dict(n=n,gains=[K,a],a=a,b=b,identifiable=bool(a),mae=score,zero_r=int((v==0).sum()),
                  zero_loss=float(abs((z-a*u)[v==0]).sum()/n),identity=identity,
                  boundary=edges,nearby=local,interval=[left,right],trace=trace,tolerance=TOL)
    if certify:
        proof = certificate(p,r,x,y,c,[K,a])
        require(-TOL<=proof["gap"]<=TOL,proof["gap"])
        result["certificate"] = proof
    return result
