"""Exact anchors, calibrated truncated spectra, no inferred tail ranks."""
import time
from pathlib import Path
import torch
from .bases import basis
from .capture import attention
from .common import N, seed, require
from .worker import load_window

VIEWS=('A','minus_J','minus_column','minus_train')


def views(a,mu):
    return dict(zip(VIEWS,[a,a-1/N,a-a.mean(0),a-mu]))


def factor(x,key,cfg,level):
    rank=max(cfg['ranks'])
    if level==2:
        return torch.linalg.svd(x.double(),full_matrices=False)
    extra,it=cfg['svd'][level]
    rng=torch.Generator().manual_seed(seed(cfg['random_seed'],key,'range'))
    probe=torch.randn(len(x),rank+extra,dtype=x.dtype,generator=rng)
    qr=lambda a:torch.linalg.qr(a).Q
    q=qr(x@probe)
    for _ in range(it):
        q=qr(x@qr(x.T@q))
    u,s,vt=torch.linalg.svd(q.T@x,full_matrices=False)
    return q@u[:,:rank],s[:rank],vt[:rank]


def summarize(x,s):
    energy=x.double().square().sum()
    vals=s.double()
    cum=vals.square().cumsum(0)/energy
    exact=len(vals)==N
    result=dict(exact=exact,limit=len(s),energy=float(energy),sigma=vals.tolist(),
                stable_rank=float(energy/vals[0]**2),cumulative=cum.tolist())
    if exact:
        p=vals/vals.sum()
        result['effective_rank']=float((-torch.special.xlogy(p,p).sum()).exp())
    for threshold in (90,95,99):
        met=torch.where(cum>=threshold/100)[0]
        name=('' if exact else 'approx_')+'r'+str(threshold)
        result[name]=int(met[0])+1 if len(met) else 'threshold_not_reached_by_approximation'
    return result


def anchors(job,ctx,out,progress):
    h=job['head']
    b=basis(ctx['paths'],job['frequency'],h)
    rows=[]
    cfg=ctx['config']
    for i,w in enumerate(job['windows']):
        q,k,_=load_window(ctx['paths'],w)['qkv'][:,11,h]
        a=attention(q,k)
        for name,x in views(a,b['mean'][11]).items():
            start=time.perf_counter()
            exact=factor(x,None,cfg,2)
            spec=summarize(x,exact[1])
            trials=[]
            for level in (0,1):
                u,s,v=factor(x,(w['uid'],11,h,name),cfg,level)
                en=s.double().square().cumsum(0)/spec['energy']
                diffs=[]
                for r in cfg['ranks']:
                    opt=max(0,1-spec['cumulative'][r-1])**.5
                    err=float((x.double()-(u[:,:r].double()*s[:r])@v[:r].double()).norm())/spec['energy']**.5
                    diffs.append([r,float(abs(en[r-1]-spec['cumulative'][r-1])),err-opt,
                                  (err-opt)/opt if opt>cfg['zero'] else None])
                good=all(de<=.001 and (dr<=.05 if dr is not None else da<=.001) for _,de,da,dr in diffs)
                trials.append(dict(level=level,passed=good,errors=diffs))
                if good:
                    break
            rows.append(dict(uid=w['uid'],head=h,view=name,level=level if good else 2,
                             trials=trials,seconds=time.perf_counter()-start,**spec))
            progress(i, len(rows))
    return rows


def geometry(job,ctx,out,progress):
    h=job['head']
    b=basis(ctx['paths'],job['frequency'],h)
    rows=[]
    for i,w in enumerate(job['windows']):
        q,k,_=load_window(ctx['paths'],w)['qkv'][:,11,h]
        a=attention(q,k)
        for name,x in views(a,b['mean'][11]).items():
            level=ctx['levels'][name]
            u,s,v=factor(x,(w['uid'],11,h,name),ctx['config'],level)
            if name in VIEWS[:2]:
                torch.save((u[:,:128].contiguous(),s[:128].clone(),v[:128].contiguous()),
                           out/(w['uid']+name+'.pt'))
            rows.append(dict(uid=w['uid'],view=name,head=h,level=level,**summarize(x,s)))
            progress(i+1,len(rows))
    return rows
