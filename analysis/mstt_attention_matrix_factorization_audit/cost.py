"""Isolated batch-one CPU timing. No geometry cache or prior factors on the solve path."""
import time
import statistics
import resource
import torch
from .common import FREQS,N,require,digest,NM,read,write
from .scheduler import job_for
from .capture import frozen,attention,replay,predict
from .worker import load_window
from .bases import basis
from .decompositions import Matrix,aggregate
from .interventions import links


def costs(p):
    freeze=read(p.report/'FROZEN_SELECTION.json')
    jobs=[]
    for f in FREQS:
        w=next(w for w in p.ws['anchors'] if w['frequency']==f and w['split']=='validation' and w['period']=='morning')
        ids=sorted(set(freeze['representatives'][f]) |
                   ({k for k,v in p.ctx['cat'].items() if v['family']!=NM} if f=='30min' else set()))
        jobs.append(job_for([w],candidate_ids=ids,expected_rows=len(ids)+1,scope='t11/head0'))
    p.stage('cost','cost',jobs,['cost.py'])
    write(p.root/'runtime.json',dict(start=p.start,res=p.res,plan=p.plan,upstream=p.upstream,
                                      freeze_hash=digest(freeze)))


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
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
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
    rows=[record('native',base,load_sec=load,dynamic_bytes=0,fixed_bytes=0,dense_A_bytes=N*N*4)]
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
        spec=ctx['cat'][cid]
        rows.append(record(cid,timings,max_relative_error=max(errors,default=None),
                    amortized_135_windows=spec['dynamic_bytes']+spec['fixed_bytes']/(135*12),
                    **{k:spec[k] for k in ('dynamic_bytes','fixed_bytes','dense_A_bytes','one_use_bytes',
                                          'legacy_pairing_bytes','sparse_index_dtype')}))
    return rows
