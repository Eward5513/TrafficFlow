"""Isolated batch-one CPU timing. No geometry cache or prior factors on the solve path."""
import time
import statistics
from pathlib import Path
import torch
from .common import FREQS,PCP,N,require
from .scheduler import job_for
from .capture import frozen,attention,replay,predict
from .worker import load_window
from .bases import basis
from .decompositions import Matrix,aggregate
from .interventions import links


def costs(p):
    freeze=__import__('json').loads((p.report/'FROZEN_SELECTION.json').read_text())
    jobs=[]
    for f in FREQS:
        w=next(w for w in p.ws['anchors'] if w['frequency']==f and w['split']=='validation' and w['period']=='morning')
        ids=list(p.ctx['cat']) if f=='30min' else freeze['representatives'][f]
        jobs.append(job_for([w],candidate_ids=ids,expected_rows=len(ids)+1,scope='t11/head0'))
    w=next(w for w in p.ws['anchors'] if w['frequency']=='30min' and w['split']=='train' and w['period']=='morning')
    jobs.append(job_for([w],candidate_ids=[PCP[1]],expected_rows=2,scope='t11/head0'))
    p.stage('cost','cost',jobs,['cost.py'])
    from .common import write
    write(p.root/'runtime.json',dict(start=p.start,res=p.res,plan=p.plan,upstream=p.upstream))


def measure(job,ctx,out,progress):
    w=job['windows'][0]
    f=job['frequency']
    clock=time.perf_counter
    start=clock()
    run,m=frozen(ctx['identity']['runs'][f]['run_dir'])
    z=load_window(ctx['paths'],w)
    b=basis(ctx['paths'],f,0)
    sp=m.blocks[0].spatial
    x=m.blocks[0].spatial_norm(z['h1'])
    local=dict(ctx,paths={},links=links(ctx))
    q,k,v=z['qkv'][:,11,0]
    load=clock()-start
    def one(fn):
        t0=clock()
        val=fn()
        return val,clock()-t0
    def record(cid,timings,**extra):
        from collections import defaultdict
        data=defaultdict(list)
        for row in timings[1:]:
            for key,value in row.items():
                if value is not None:
                    data[key].append(value)
        return dict(uid=w['uid'],frequency=f,candidate_id=cid,
            samples=dict(data),median={k:statistics.median(x) for k,x in data.items()},
            ranges={k:[min(x),max(x)] for k,x in data.items()},**extra)
    base=[]
    for _ in range(6):
        _,full=one(lambda:predict(run,m,z['batch']))
        _,spatial=one(lambda:sp(x))
        _,sdpa=one(lambda:torch.nn.functional.scaled_dot_product_attention(*z['qkv']))
        logits,logit_sec=one(lambda:(q@k.T)*(24**-.5))
        a,softmax=one(lambda:logits.softmax(-1))
        _,suffix=one(lambda:replay(m,z,z['context']))
        _,dense=one(lambda:a@v)
        base.append(dict(full=full,spatial=spatial,sdpa=sdpa,logits=logit_sec,
                         softmax=softmax,suffix=suffix,dense=dense))
    rows=[record('native',base,load_sec=load,storage_bytes=N*N*4)]
    for i,cid in enumerate(job['candidate_ids']):
        timings=[]
        errors=[]
        for rep in range(6):
            t0=clock()
            a=attention(q,k)
            sample=Matrix(local,w,11,0,a,b)
            (hat,structure,meta),solve=one(lambda:sample.build(cid))
            value,dense=one(lambda:hat@v)
            c=z['context'].clone()
            c[11,0]=value
            _,suffix=one(lambda:replay(m,z,c))
            total=clock()-t0
            fast=None
            if structure is not None:
                got,fast=one(lambda:aggregate(structure,v))
                error=float((got-value).norm()/(value.norm()+1e-12))
                errors.append(error)
                require(error<1e-5 and torch.allclose(got,value,atol=1e-5,rtol=1e-4),
                        cid,'factor AV',error,float((got-value).abs().max()))
            timings.append(dict(construct=solve,dense=dense,factor=fast,suffix=suffix,total=total))
            progress(i,6*i+rep+1)
        storage=ctx['cat'][cid]['storage_bytes'] if cid in ctx['cat'] else meta['combined_bytes']
        rows.append(record(cid,timings,storage_bytes=storage,max_relative_error=max(errors,default=None)))
    return rows
