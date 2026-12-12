import torch
from .common import require


def top(a,k,tail=False,idx=None):
    n=len(a)
    if k==n:
        return a.clone(),None
    if idx is None:
        idx=a.argsort(dim=1,descending=True,stable=True)[:,:k]
    weight=a.gather(1,idx)
    mass=weight.sum(1,keepdim=True)
    if tail:
        bg=(1-mass)/(n-k)
        hat=bg.expand_as(a).clone().scatter_(1,idx,weight)
        return hat,(idx,weight-bg,bg)
    weight=weight/mass
    return torch.zeros_like(a).scatter_(1,idx,weight),(idx,weight,None)


def membership(labels,dtype):
    p=torch.nn.functional.one_hot(labels).to(dtype)
    size=p.sum(0)
    require(bool((size>0).all()),'empty cluster')
    return p,p/size


def grouping(a,klabels,qlabels=None):
    pk,avg=membership(klabels,a.dtype)
    mass=a@pk
    if qlabels is None:
        return mass@avg.T,(mass,avg.T)
    pq,qavg=membership(qlabels,a.dtype)
    core=qavg.T@mass
    return (pq@core)@avg.T,(pq,core,avg.T)

