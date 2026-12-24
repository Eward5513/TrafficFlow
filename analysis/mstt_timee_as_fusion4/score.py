"""Pure prediction functions have no target argument. R2 shares only the High703 scalar."""
import numpy as np

from .protocol import (CELLS, DAYS, FIELDS, FIX, METHODS, N, ORIGINAL, PAIR_ID, SLOTS, SPLITS, TIE, TOL,
                       TRANSFER, WEIGHTS, keys, maximum, pack, pairs, require)
from .sources import K


def without_a(e, s, x, hist, cls, params, high_weight, beta):
    c,k,lam = params
    high = cls>=2
    h = hist+k*(x-(1-c)*hist)
    bk = (1-lam)*e[...,0,0]+lam*h
    n = e.copy()
    n[:,high] += high_weight*(s[:,high]-e[:,high])
    nk = bk.copy()
    nk[:,high] += (1-lam)*high_weight*(s[:,high,0,0]-e[:,high,0,0])
    mask = (x==0)&~high
    r2 = nk.copy()
    for g in (0,1):
        select = mask & (cls==g)
        r2[select] = beta[g]*bk[select]
    return n, h, bk, nk, r2, mask


def predict(e, s, a, x, hist, cls, params, scalars):
    beta = [scalars["b0"],scalars["b1"]]
    n,h,bk,nk,r2,mask = without_a(e,s,x,hist,cls,params,scalars["aH"],beta)
    require(np.array_equal(without_a(e,s,x,hist,cls,params,scalars["aH"],[1.,1.])[4],nk),"beta identity")
    direct = {"E":e,"N":n}
    transfer = {"BK":bk,"NK":nk,"R2K":r2}
    delta = s-e
    low = cls<2
    delta[:,low] = a[:,low]-e[:,low]
    lam = params[2]
    for name in ORIGINAL:
        w = np.array([scalars.get(key,key) for key in WEIGHTS[name]])[cls]
        direct[name] = e+w[None,:,None,None]*delta
        transfer[name+"K"] = bk+(1-lam)*w*delta[...,0,0]
    checks = {}
    for name in FIX:
        pair = direct[name]
        corrected = transfer["BK" if name=="E" else name+"K"]
        checks["formula_"+name] = maximum((1-lam)*pair[...,0,0]+lam*h-corrected)
        final = pair[...,0,:]
        checks["conserve_"+name] = maximum(final[...,3]-final[...,2]-final[...,0]+final[...,1],TOL["conservation"])
    for left,right,sel in (("A2","N",~low),("B3","A2",~low),("B3","C4",low)):
        require(np.array_equal(direct[left][:,sel],direct[right][:,sel]) and
                np.array_equal(transfer[left+"K"][:,sel],transfer[right+"K"][:,sel]),(left,right))
    require(np.array_equal(n[:,low],e[:,low]) and np.array_equal(nk[:,low],bk[:,low])
            and np.array_equal(nk[~mask],r2[~mask]) and np.array_equal(nk[mask & (bk<=0)].clip(0),r2[mask & (bk<=0)].clip(0)),
            "R2 support")
    factor = np.array([*beta,1.,1.])[cls]
    checks["shrink"] = maximum(nk-r2-np.where(mask,(1-factor)*bk,0))
    p = np.stack([direct[m][...,0,0] for m in FIX]+[transfer[m] for m in TRANSFER])
    # Other states are inherited by construction, including N's three components for R2.
    carry = np.stack([v[...,0,3]-v[...,0,2]+v[...,0,1] for v in direct.values()])
    other = carry[[*range(6),*range(6),1]]
    return direct, p, other, h, mask, checks


def partitions(cls,x,y,bk):
    low = cls<2
    masks = [np.ones(x.shape,bool),np.broadcast_to(low,x.shape),np.broadcast_to(~low,x.shape)]
    groups = [np.broadcast_to(cls==g,x.shape) for g in range(4)]
    masks.extend(groups)
    for g,m in enumerate(groups):
        bins = [y==0,(y>0)&(x==0),x>0] if g<2 else [x<5,x>=5]
        masks.extend(m & condition for condition in bins)
    for m in groups[:2]:
        zero = m & (x==0)
        miss = zero & (y>0)
        masks.extend([zero,zero&(bk<0),zero&(bk==0),zero&(bk>0),
                      miss&(bk<y),miss&(bk==y),miss&(bk>y)])
    require(len(masks)==len(CELLS) and np.all(np.sum(masks[7:17],axis=0)==1),"slice coverage")
    return np.stack(masks)


def statistics(v, cls, params, scalars, out, test):
    x,y = v["x"],v["y"][...,0].astype(float)
    direct,p,other,h,mask,qc = predict(*(v[k].astype(float) for k in "ESA"),x,v["hist"],cls,params,scalars)
    qc.update(history=maximum(h-v["H"]), baseline=maximum(p[6]-v["BK"]))
    zero = (y==0)&mask
    beta = np.array([scalars["b0"],scalars["b1"],1.,1.])[cls]
    qc["true_zero"] = maximum(np.where(zero,abs(p[6])-abs(p[12])-(1-beta)*abs(p[6]),0))
    gap = np.maximum(x-p,0)
    floored = np.maximum(p,x)
    qc["floor"] = maximum(abs(p-y)-abs(floored-y)-gap)
    values = np.stack([p,floored],axis=1)
    err = abs(values-y)
    masks = partitions(cls,x,y,p[6])
    mat = masks.reshape(len(CELLS),-1).astype(float)
    count = mat.sum(1)
    sums = np.empty((len(METHODS),2,len(CELLS),len(FIELDS)))
    residual = np.empty((len(METHODS),2))
    for i,row in enumerate(values):
        for j,u in enumerate(row):
            signed = u-y
            res = abs(other[i]-u)
            fields = [err[i,j],signed,u>y,u<y,np.maximum(-signed,0),u<0,u<x,np.maximum(x-u,0),res]
            sums[i,j,:,0] = count
            sums[i,j,:,1:] = mat @ np.stack(fields).reshape(len(fields),-1).T
            residual[i,j] = res.max()
    gains = np.empty((len(PAIR_ID),2,len(CELLS),4))
    for i,(l,r) in enumerate(PAIR_ID):
        for j in range(2):
            delta = err[l,j]-err[r,j]
            fields = [delta>TIE,delta < -TIE,np.maximum(delta,0),np.minimum(delta,0)]
            gains[i,j] = mat @ np.stack(fields).reshape(4,-1).T
    ab = sums[...,1]/N
    left,right = np.array(PAIR_ID).T
    qc["pairs"] = maximum(ab[left]-ab[right]-gains[...,2:].sum(-1)/N)
    qc["classes"] = maximum(ab[:,:,0]-ab[:,:,3:7].sum(2))
    qc["parts"] = maximum(ab[:,:,0]-ab[:,:,7:17].sum(2))
    qc["nested"] = maximum((ab[[2,8]]-ab[[4,10]])-(ab[[2,8]]-ab[[3,9]])-(ab[[3,9]]-ab[[4,10]]))
    qc["low_only"] = maximum((ab[7]-ab[[8,9,12]])[:,:,0]-(ab[7]-ab[[8,9,12]])[:,:,1])
    qc["trigger_only"] = maximum((ab[7]-ab[12])[:,0]-(ab[7]-ab[12])[:,[7,8,10,11]].sum(1))
    triggered = np.array([[m.sum(),(m&(p[12]!=p[7])).sum()] for m in [mask&(cls==g) for g in (0,1)]])
    q = p[0]+(1-params[2])*(p[:6]-p[0])
    qsum = abs(q-y).reshape(6,-1) @ mat.T
    # A2, C4 and D0 span all distinct full-state outputs. B3 takes C4 low and A2 high.
    # N takes E low and A2 high. R2 takes N except for corrected inflow.
    channels = np.stack([abs(u-v["y"][...,None,:]).sum((0,1)) for u in direct.values()])
    pack(out, p=p, shrink=p[7]-p[12], mask=mask, **{m:direct[m] for m in ("A2","C4","D0")})
    arrays = dict(sums=sums,residual=residual,gains=gains,triggered=triggered,channels=channels,qsum=qsum)
    if test:
        roads,hours = [],[]
        for m in (masks[0],masks[16]):
            roads.append(np.concatenate([m.sum(0)[None],(err[:,0]*m).sum(1)]))
            by_slot = np.concatenate([m.sum(1)[None],(err[:,0]*m).sum(2)])
            hours.append(np.stack([np.bincount(SLOTS//12,weights=row,minlength=24) for row in by_slot]))
        arrays.update(roads=np.stack(roads),hours=np.stack(hours))
        return arrays,qc,(err,masks[[8,11,16]])
    return arrays,qc,None


def table(out, side, entries):
    k = keys(SPLITS[side])
    require(set(entries)==set(k),side)
    arrays = {}
    for name in entries[k[0]]:
        data = np.stack([entries[item][name] for item in k])
        require(np.isfinite(data).all(),name)
        arrays[name] = data.reshape(-1,5,*data.shape[1:])
    mae = arrays["sums"][...,0,1]/N
    pack(out/(side+".npz"),**arrays,mae=mae,methods=METHODS,cells=CELLS,fields=FIELDS,
         days=DAYS[SPLITS[side]],seeds=[s for _,s in k[:5]])
    pack(out/(side+"_pairs.npz"),**pairs(mae[None]))
    return mae


def score(f, blocks, cls, fits, out, split, log):
    sides = ("test",) if split=="test" else ("full","oof")
    entries = {side:{} for side in sides}
    qc, tails = {}, []
    for day, seed in keys(split):
        v = blocks[day,seed]
        for side in sides:
            fold = day if side=="oof" else "full"
            scalars = {name:rows[fold]["t"] for name,rows in fits.items()}
            rel = f"{side}/{day}_{seed}.npz"
            item, qc[rel], tail = statistics(v,cls,K[f],scalars,out/rel,split=="test")
            entries[side][day,seed] = item
            if tail:
                tails.append(tail)
        if seed==46:
            log(f,"score",split,len(entries[sides[0]]))
    scores = {side:table(out,side,entries[side]) for side in sides}
    if split=="validation":
        require(np.array_equal(scores["full"][:,:,[5,11]],scores["oof"][:,:,[5,11]]),"D0 changed")
    else:
        pack(out/"tails.npz",quantiles=quantiles(tails))
    return qc,tails


def quantiles(tails):
    # Concatenate all points of each requested domain before selecting quantiles.
    result = np.empty((len(METHODS),2,4,2))
    for i,j in np.ndindex(len(METHODS),2):
        for g in range(4):
            a = np.concatenate([err[i,j].ravel() if g==0 else err[i,j][masks[g-1]] for err,masks in tails])
            result[i,j,g] = np.quantile(a,[.90,.99],overwrite_input=True)
    return result
