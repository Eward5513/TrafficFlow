"""Pointwise hindsight bounds for three already projected branches."""
from itertools import combinations

import torch

from analysis.mstt_timee_loo_ffn_softmix.common import require

FEASIBILITY = 1e-10


def interval(a, y):
    lo, hi = a.amin(-1), a.amax(-1)
    target = y.clamp(min=lo,max=hi)
    eye = torch.eye(3,dtype=a.dtype,device=a.device)
    vertices = [eye[i].expand_as(a) for i in range(3)]
    valid = [a[:,i] == target for i in range(3)]
    for i,j in combinations(range(3),2):
        diff = a[:,i]-a[:,j]
        # A flat optimum edge is already represented by both of its endpoints.
        t = (target-a[:,j])/torch.where(diff == 0,1.,diff)
        vertices.append(t[:,None]*eye[i]+(1-t[:,None])*eye[j])
        valid.append((diff != 0) & (t >= 0) & (t <= 1))
    weights = torch.stack(vertices,1)
    mask = torch.stack(valid,1)[...,None]
    lower = weights.masked_fill(~mask,torch.inf).amin(1)
    upper = weights.masked_fill(~mask,-torch.inf).amax(1)
    require(((lower >= 0) & (upper <= 1) & (lower <= upper)).all(),"empty I minimizer set")
    kind = torch.where(lo == hi,3,torch.where(upper.amax(1) < 1,2,
                       torch.where(lower.amax(1)==1,0,1)))
    return dict(I_mix=(target-y).abs(),w_min=lower,w_max=upper,I_kind=kind.byte())


def piecewise(residual):
    """Enumerate the bounded arrangement of 8 residual zero lines and 3 edges in (u,v)."""
    a,b,c = residual.unbind(1)
    lines = torch.stack((a-c,b-c,c),-1)
    edges = lines.new_tensor([[1,0,0],[0,1,0],[1,1,-1]])
    lines = torch.cat((edges.expand(len(a),-1,-1),lines),1)
    i,j = torch.triu_indices(11,11,1,device=a.device)
    x,y,z = torch.linalg.cross(lines[:,i],lines[:,j]).unbind(-1)
    singular = z == 0
    denom = z.masked_fill(singular,1)
    u,v = x/denom,y/denom
    w = torch.stack((u,v,1-u-v),-1)
    feasible = ~singular & (w.amin(-1) >= -FEASIBILITY) & w.isfinite().all(-1)
    w = w.masked_fill(~feasible[...,None],0).clamp_min(0)
    w = w/w.sum(-1,keepdim=True).clamp_min(.5)
    # Each residual already carries the channel and raw/final coefficient.
    cost = torch.bmm(w,residual).abs().sum(-1).masked_fill(~feasible,torch.inf)
    best, index = cost.min(1)
    solution = w[torch.arange(len(a),device=a.device),index]
    error = torch.einsum("bi,bi->b",solution,residual[:,:,0]).abs()*4
    require(best.isfinite().all() and (solution.sum(-1)-1).abs().max() <= FEASIBILITY and
            solution.min() >= 0 and (best <= residual.abs().sum(-1).amin(-1)+FEASIBILITY).all(),"J feasibility")
    return dict(J_mix=best,J_w=solution,J_I=error,degenerate=singular.sum(-1).byte())


def bounds(pair, truth, learned=None):
    shape = truth.shape[:-1]
    results = []
    for p,y in zip(pair.reshape(-1,3,2,4).split(8192),truth.reshape(-1,4).split(8192)):
        p,y = p.double(),y.double()
        err = (p-y[:,None,None,:])*p.new_tensor([.25,.125])[:,None]
        row = interval(p[:,:,0,0],y[:,0])
        row.update(piecewise(err.flatten(2)),I_single=err[:,:,0,0].abs().amin(1)*4,
                   J_single=err.abs().sum((2,3)).amin(1))
        results.append(row)
    out = {k:torch.cat([r[k] for r in results]).reshape(*shape,*v.shape[1:]) for k,v in results[0].items()}
    require((out["I_single"] >= out["I_mix"]-FEASIBILITY).all(),"I vertex bound")
    if learned is not None:
        ae = (learned.double()-truth[...,None,:]).abs()
        j = ae[...,0,:].mean(-1)+.5*ae[...,1,:].mean(-1)
        require((out["I_mix"] <= ae[...,0,0]+2e-4).all() and (out["J_mix"] <= j+2e-4).all(),
                "learned post-projection prediction violates convex bound")
    return out
