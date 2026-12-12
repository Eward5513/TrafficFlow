"""One Matrix object per recipient, history step and head.

Dense operators are transient. A structure is (low-rank chain, sparse correction).
"""
from functools import cached_property
import time
import math
import warnings
import numpy as np
import torch
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

from .common import (N, SV,CL,CE,NM,TK,TT,HY,KG,BG,UV,PC,PCP,seed,require,shard)
from .capture import attention
from .protocol import SWAPS
from .artifacts import artifact
from .operators import top,grouping
from .spectra import factor
from .bases import angles


def renorm(x):
    mass=x.sum(1,keepdim=True)
    bad=mass<=0
    return torch.where(bad,1/N,x/mass),int(bad.sum())


def nmf(a,r,cfg,state,restart):
    params=cfg['nmf_solver'].copy()
    if restart:
        params['init']='random'
    solver=NMF(n_components=r,random_state=state,**params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        f=torch.from_numpy(solver.fit_transform((a*N).numpy()))
    g=torch.from_numpy(solver.components_)/N
    d=f@g.sum(1,keepdim=True)
    count=int((d<=0).sum())
    fg=f/d.clamp_min(1e-30)
    y=fg@g
    if count:
        y[d[:,0]<=0]=1/N
    err=solver.reconstruction_err_/N
    return y,((fg,g),None) if not count else None,dict(
        n_iter=solver.n_iter_,converged=not any(issubclass(x.category,ConvergenceWarning) for x in caught)
        and solver.n_iter_<params['max_iter'],warnings=[str(x.message) for x in caught],
        objective=float(.5*err**2),reconstruction_error=float(err),init=params['init'],
        fallback_count=count,state=state)


def largest(x,k):
    # Re-sort only rows with a tie crossing the support boundary.
    values,idx=x.topk(k+1,1)
    ties=values[:,k]==values[:,k-1]
    if ties.any():
        idx[ties,:k]=x[ties].argsort(dim=1,descending=True,stable=True)[:,:k]
    return idx[:,:k]


def sparse(x,k,idx=None):
    if idx is None:
        idx=largest(x.abs(),k)
    vals=x.gather(1,idx)
    return torch.zeros_like(x).scatter_(1,idx,vals),(idx,vals,None)


def pcp_certificate(x, l, weights, dual, lam, rules):
    """Feasible upper bound uses S'=A-L only here, never in interventions."""
    scale=max(1., float(torch.linalg.matrix_norm(dual,ord=2)), float(dual.abs().max()/lam))
    y=dual/scale
    feasibility=max(0., float(torch.linalg.matrix_norm(y,ord=2))-1., float(y.abs().max()/lam)-1.)
    lower=float((x*y).sum())
    upper=float(weights.sum()+lam*(x-l).abs().sum())
    tol=rules['tolerance']
    denom=max(abs(upper),abs(lower),rules['denominator_floor'])
    gap=(upper-lower)/denom
    reasons=[]
    if not all(math.isfinite(v) for v in (lower,upper,feasibility,gap,scale)):
        reasons.append('NONFINITE_CERTIFICATE')
    if feasibility>tol:
        reasons.append('DUAL_INFEASIBLE')
    if gap < -tol:
        reasons.append('REVERSED_BOUNDS')
    valid=not reasons
    if gap>rules['relative_gap']:
        reasons.append('GAP_EXCEEDS_THRESHOLD')
    return dict(dual_scale=scale,dual_violation=feasibility,lower_bound=lower,upper_bound=upper,
                gap_denominator=denom,relative_gap=gap,certificate_valid=valid,
                optimality_verified=not reasons,certificate_reasons=reasons,thresholds=rules)


def pcp(a,cfg,certificate_rules):
    """Lin, Chen & Ma inexact ALM. Exact full singular-value thresholding."""
    x=a.double()
    lam=N**-.5
    norm=x.norm()
    op=torch.linalg.matrix_norm(x,ord=2)
    dual=x/max(op,x.abs().max()/lam)
    mu=1.25/op
    cap=mu*1e7
    s=torch.zeros_like(x)
    history=[]
    for step in range(cfg['max_iter']):
        u,d,v=torch.linalg.svd(x-s+dual/mu,full_matrices=False)
        rank=int((d>1/mu).sum())
        weights=d[:rank]-1/mu
        l=(u[:,:rank]*weights)@v[:rank]
        prev=s
        z=x-l+dual/mu
        s=z.sign()*(z.abs()-lam/mu).clamp_min_(0)
        err=x-l-s
        primal=float(err.norm()/norm)
        dual_res=float(mu*(s-prev).norm()/norm)
        history.append([primal,dual_res,rank])
        dual+=mu*err
        if primal<=cfg['tol']:
            break
        mu=min(mu*1.5,cap)
    w=weights/weights.sum()
    trunc=(u[:,:16]*weights[:16])@v[:16] if rank>=16 else l
    cert=pcp_certificate(x,l,weights,dual,lam,certificate_rules)
    meta=dict(primal_feasible_at_tol=primal<=cfg['tol'],primal=primal,dual_iteration_residual=dual_res,
              certificate=cert,optimality_status='GAP_VERIFIED' if cert['optimality_verified']
              else 'OPTIMALITY_NOT_VERIFIED',n_iter=step+1,
              rank=rank,effective_rank=float((-torch.special.xlogy(w,w).sum()).exp()),
              density=float((s!=0).double().mean()),lambda_value=lam,history=history,
              combined_bytes=8*N*rank+12*int((s!=0).sum()))
    return dict(zip(PCP,[y.float() for y in [l,l+s,trunc,trunc+sparse(s,8)[0],trunc+sparse(s,32)[0]]])),meta


def aggregate(rep,v):
    factors,supp=rep
    result=None
    if factors:
        result=v
        for x in reversed(factors):
            result=x@result
    if supp:
        idx,vals,bg=supp
        extra=torch.bmm(vals.unsqueeze(1),v[idx]).squeeze(1)
        if bg is not None:
            extra+=bg*v.sum(0)
        result=extra if result is None else result+extra
    return result


class Matrix:
    def __init__(self,ctx,w,t,h,a,b,donors=None,stored=None):
        self.ctx,self.cfg,self.cat=ctx,ctx['config'],ctx['cat']
        self.w,self.t,self.h=w,t,h
        self.a,self.b,self.mu=a,b,b['mean'][t]
        self.donors=donors or {}
        self.stored=stored or {}
        self.logs={}
        self.svd={}
        self.support={}
        self.coefficients={}

    def random(self,*keys):
        return seed(self.cfg['random_seed'],self.w['uid'],self.t,self.h,*keys)

    def factors(self,view):
        if view in self.svd:
            return self.svd[view]
        start=time.perf_counter()
        paths=self.ctx['paths'].get(self.w['split']+'_geometry',{})
        key=shard(self.w)+'_'+str(self.h)
        if view in self.stored:
            values=self.stored[view]
        elif self.t==11 and key in paths:
            file=artifact(paths[key], self.w['uid']+view+'.pt')
            values=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
        else:
            x=self.a if view=='A' else self.a-1/N
            values=factor(x,(self.w['uid'],self.t,self.h,view),self.cfg,self.ctx['levels'][view])
            self.logs[view+'_solve_seconds']=time.perf_counter()-start
        u,s,v=values
        self.svd[view]=(u[:,:128].float().contiguous(),s[:128].float().clone(),v[:128].float().contiguous())
        return self.svd[view]

    @cached_property
    def robust(self):
        return pcp(self.a,self.cfg['pcp'],self.cfg['pcp_certificate'])

    def random_idx(self,k,draw):
        if draw not in self.support:
            rng=np.random.default_rng(self.random('support',draw))
            size=max(self.cfg['topk'])
            # Independent permutations, nested prefixes within each draw.
            self.support[draw]=torch.from_numpy(rng.permuted(
                np.broadcast_to(np.arange(N),(N,N)),axis=1)[:,:size].copy())
        return self.support[draw][:,:k]

    def source(self,variant):
        if variant in ('','random1','random2'):
            return self.a
        require(variant in SWAPS and variant in self.donors, 'MISSING_DONOR', self.w['uid'], variant)
        donor=self.donors[variant]
        require(donor['recipient_uid']==self.w['uid'] and donor['donor_uid']!=self.w['uid']
                and donor['direction']==variant, 'donor mismatch',variant)
        q,k=donor['cache']['qkv'][:2,self.t,self.h]
        return attention(q,k)

    def build(self,cid):
        name,_,variant=cid.partition('~')
        draw=variant[-1] if variant.startswith('random') else ''
        a,b,t=self.a,self.b,self.t
        meta={}
        rep=None
        if name in PCP:
            data,info=self.robust
            return data[name],None,info
        if name in ['native','explicit_identity']:
            return a,None,meta
        if name=='self_only':
            return torch.eye(N),None,meta
        if name=='train_mean_only':
            return self.mu,None,meta
        if name in ('uniform_only','sample_column_marginal','train_column_marginal'):
            p=torch.full((1,N),1/N) if name=='uniform_only' else (
                    a if name.startswith('sample') else self.mu).mean(0,keepdim=True)
            return p.expand(N,N),( (torch.ones(N,1),p),None),meta
        spec=self.cat[name]
        f=spec['family']
        _,r,k=spec['order']
        allowed={UV:('', 'constant', 'random1','random2', *SWAPS),
                 PC:('', 'constant', *SWAPS), NM:('', 'restart1','restart2'),
                 HY:('', 'clip','random1','random2')}
        if f==NM and variant and variant=='cd'+str(self.cfg.get('nmf_diagnostic_max_iter')):
            limit=self.cfg['nmf_diagnostic_max_iter']
            require(self.w['split']=='train' and self.t==11 and limit>300,'diagnostic scope')
            cfg=dict(self.cfg,nmf_solver=dict(self.cfg['nmf_solver'],max_iter=limit))
            return nmf(a,r,cfg,self.random('nmf',r,''),False)
        require(variant in allowed.get(f, ('','random1','random2') if f in (TK,TT,KG,BG) else ('',)),
                'unknown variant',cid)
        if f in [SV,CL,HY,CE]:
            u,s,v=self.factors('minus_J' if f==CE else 'A')
            d=r-int(f==CE)
            left=u[:,:d]*s[:d]
            right=v[:d]
            if f==CE:
                right=right-right.mean(1,keepdim=True)
                left=torch.cat([torch.ones(N,1),left],1)
                right=torch.cat([torch.full((1,N),1/N),right])
            x=left@right
            supp=None
            if f==HY:
                dx,supp=sparse(a-x,k,self.random_idx(k,draw) if draw else None)
                x+=dx
                links=self.ctx['links'].gather(1,supp[0]).reshape(-1)
                meta['topology']=torch.bincount(links.long(),minlength=5).tolist()
            rep=((left,right),supp)
            if f==CL or variant=='clip':
                x,meta['fallback_count']=renorm(x.clamp_min(0))
                rep=None
        elif f==NM:
            return nmf(a,r,self.cfg,self.random('nmf',r,variant),variant.startswith('restart'))
        elif f in (TK,TT):
            idx=self.random_idx(r,draw) if draw else largest(a,r)
            x,supp=top(a,r,f==TT,idx)
            meta['retained_mass']=float(a.gather(1,idx).sum(1).mean())
            rep=(None,supp)
        elif f in (KG,BG):
            suffix=str(r)+('_'+draw if draw else '')
            x,chain=grouping(a,b['k'+suffix],b['q'+suffix] if f==BG else None)
            rep=(chain,None)
        elif f==UV:
            d=r-1
            u=b['U'+draw][:,:d]
            v=b['V'+draw][:,:d]
            core=b['constant'][t,:d,:d] if variant=='constant' else u.T@(self.source(variant)-1/N)@v
            self.coefficients[cid]=core.contiguous().clone()
            x=1/N+(u@core)@v.T
            # Include the uniform background explicitly in the structured product.
            left=torch.cat([torch.ones(N,1),u],1)
            right=torch.cat([torch.full((1,N),1/N),v.T])
            rep=((left,torch.block_diag(torch.ones(1,1),core),right),None)
            if not variant and t==11:
                l,_,rt=self.factors('minus_J')
                meta['angles']=[angles(u,l[:,:d]),angles(v,rt[:d].T)]
        elif f==PC:
            patterns=b['patterns'][:r]
            alpha=torch.zeros(r) if variant=='constant' else patterns@(self.source(variant)-self.mu).flatten()
            self.coefficients[cid]=alpha
            x=self.mu+(alpha@patterns).reshape(N,N)
            meta['alpha']=alpha.tolist()
            meta['explained_current']=float(1-(x-a).square().sum()/((a-self.mu).square().sum()+1e-12))
        else:
            raise ValueError(cid)
        return x,rep,meta
