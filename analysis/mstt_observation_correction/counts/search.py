"""Independent FP64 validation search, not used to select a readout or train."""
import math
import numpy as np

from MSTT.model.count_projection import TIE, WEIGHT_FLOOR
from MSTT.count_protocol import require


def exact(z, w, local, nearest, integer):
    # Every possibly improving flow lies in this box. Enumerate its superset
    # of net flows. For fixed d, inflow and stock have independent scalar minima.
    w = np.maximum(w,WEIGHT_FLOOR)
    upper = float(.5*np.sum((local-z)**2/w))
    radius = np.sqrt(2*w[:2]*(upper+TIE))
    lo = np.maximum(0,np.floor(np.nextafter(z[:2]-radius,-np.inf))).astype("i8")
    hi = np.ceil(np.nextafter(z[:2]+radius,np.inf)).astype("i8")
    left, right = int(lo[0]-hi[1]), int(hi[0]-lo[1])
    best = upper
    proposals = []
    for start in range(left, right+1, 32768):
        d = np.arange(start,min(right+1,start+32768),dtype="f8")
        center = np.maximum(np.maximum(0,d),(w[1]*z[0]+w[0]*(z[1]+d))/(w[0]+w[1]))
        i = np.concatenate([np.floor(center),np.ceil(center)])
        d = np.tile(d,2)
        s = np.maximum(np.maximum(0,-d),(w[3]*z[2]+w[2]*(z[3]-d))/(w[2]+w[3]))
        if integer:
            s = np.rint(s)
        points = np.stack([i,i-d,s,s+d],1)
        costs = .5*np.sum((points-z)**2/w,axis=1)
        best = min(best, float(costs.min()))
        for k in np.flatnonzero(costs <= best+TIE):
            proposals.append((float(costs[k]),points[k]))
    viable = [(cost,x) for cost,x in proposals if cost <= best+TIE]
    cost,x = min(viable,key=lambda item:(not np.array_equal(item[1][:2],nearest),*item[1][:2]))
    require(math.isfinite(cost) and cost <= upper+TIE+1e-10, "inconsistent wider search")
    return dict(U=upper, minimum=best, cost=cost, exact=x.tolist(), span=right-left+1,
                missed=upper>best+TIE, gap=upper-best, changed=not np.array_equal(x[:2],local[:2]))


def selected(aux):
    """Return the FP64 minimizer before the native FP32 output cast."""
    return aux["candidates"].gather(-2,aux["choice"][...,None,None].expand(-1,1,4)).squeeze(-2)


def sample(records, key, z, w, y, predictions, info, bands, edges):
    boundary = (predictions["N"]==0).any(-1)
    local_solutions = [selected(info[p]) for p in ("J2","J4")]
    for band in range(4):
        for hit in (False,True):
            ids = ((bands==band) & (boundary==hit)).nonzero().flatten()
            if not len(ids):
                continue
            positions = np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)
            chosen = ids[positions.tolist()]
            arrays = [v[chosen].double().cpu().numpy() for v in
                      (z,w,y,predictions["R+"],*local_solutions)]
            for idx, (a,b,t,r,c,d) in zip(chosen.tolist(),zip(*arrays)):
                for mode,local in (("J2",c),("J4",d)):
                    row = exact(a,b,local,r[:2],mode=="J4")
                    row.update(**key, mode=mode, band=band, boundary=hit, population=len(ids),
                               slot=idx//1406+11, road=edges[idx%1406], z=a.tolist(), w=b.tolist(),
                               y=t.tolist(), local=local.tolist(),
                               gain=float(abs(local[0]-t[0])-abs(row["exact"][0]-t[0])))
                    records.append(row)
