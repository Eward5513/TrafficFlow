"""Shared recipient context cache. No candidate attention is persisted at full size."""
import time
from pathlib import Path
import numpy as np
import torch

from .common import (N,LAST,require,shard,encode)
from .worker import load_window
from .capture import attention, frozen, replay
from .bases import basis
from .decompositions import Matrix
from .metrics import physical, matrix


def links(ctx):
    with np.load(ctx['identity']['common']['graph']) as g:
        adj=torch.from_numpy(g['adjacency']).float()
    # [i,j] reads j. i -> j is downstream. Prefer downstream for bidirectional links.
    undirected=((adj+adj.T)>0).float()
    two=(undirected@undirected)>0
    rel=torch.full((N,N),4,dtype=torch.uint8)
    rel[two]=3
    rel[adj.T>0]=2
    rel[adj>0]=1
    rel.fill_diagonal_(0)
    return rel


def previous(job,ctx,w):
    old={}
    factors={}
    for stage in job['reuse']:
        path=ctx['paths'][stage].get(shard(w))
        if not path:
            continue
        data=torch.load(Path(path)/(w['uid']+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        factors.update(data['factors'])
        for key,entry in data['contexts'].items():
            old.setdefault(key,{}).update(entry)
    return old,factors


def diagnostic(m,out,cid,head,t,a,b):
    # Block-average thumbnails in both orders. A common train-flow order is used across heads.
    if t!=11 or head!=0 or cid not in ('svd_raw_16','nmf_stochastic_16','topk_uniform_tail_32',
                                     'svd_sparse_residual_16_8','shared_uv_16','sample_pattern_pca_4'):
        return
    perm=m.b['flow'].argsort(stable=True)
    pool=lambda x:torch.nn.functional.adaptive_avg_pool2d(x[None,None],(128,128))[0,0].numpy()
    np.savez(out/(m.w['uid']+'_'+cid+'.npz'),permutation=perm.numpy(),
             native=pool(a),approx=pool(b),native_sorted=pool(a[perm][:,perm]),approx_sorted=pool(b[perm][:,perm]))


def matrix_set(m,z,bases,t,h,keys,out,stream,road,contexts,updates,cache,job):
    ref=m.a@z['qkv'][2,t,h]
    v=z['qkv'][2,t,h]
    weight=updates[:,h*24:h*24+24]
    for cid in keys:
        started=time.perf_counter()
        x,rep,extra=m.build(cid)
        x=x.contiguous()
        built=time.perf_counter()
        c=x@v
        dense=time.perf_counter()-built
        geom,detail=matrix(m.ctx,m.a,x,ref,c,weight)
        spec=m.cat.get(cid.split('~')[0],{})
        valid=bool(spec.get('bound_valid',False) and not extra.get('fallback_count',0))
        if cid in ('uniform_only','sample_column_marginal','train_column_marginal'):
            spec=dict(algebraic_rank_bound=1,nonnegative_guarantee=True,row_stochastic_guarantee=True)
            valid=True
        if cid.endswith('~clip') or cid in ('native','explicit_identity','self_only','train_mean_only'):
            spec=dict(spec,nonnegative_guarantee=True,row_stochastic_guarantee=True)
        row=dict(uid=m.w['uid'],candidate_id=cid,t=t,h=h,construct_sec=built-started,dense_sec=dense,
                 nonnegative_guarantee=spec.get('nonnegative_guarantee',False),
                 row_stochastic_guarantee=spec.get('row_stochastic_guarantee',False),
                 requested_budget=spec.get('requested_budget'),algebraic_rank_bound=spec.get('algebraic_rank_bound'),
                 bound_valid=valid,postprocess='clip_row' if cid.endswith('~clip') else spec.get('postprocess'),
                 supports_fast_matvec=rep is not None,fallback_count=0,
                 **geom)
        row.update(extra)
        stream.write(encode(row)+b'\n')
        detail.tofile(road)
        small={k:float(row[k]) for k in ('e_A','e_AV','e_head_out','negative_mass','row_sum_max','construct_sec')}
        small.update(prob=geom['attention_probability_valid'],converged=bool(extra.get('converged',True)),
                     fallback_count=extra.get('fallback_count',0))
        contexts[cid][t,h]=(c,small)
        if job['stage']=='discovery' and m.w['date']==m.ctx['first_val'] and m.w['period']=='morning':
            diagnostic(m,out,cid,h,t,m.a,x)
    if job['stage'] in ('depth','extension') and t!=11:
        cache['factors'][t,h]={k:v for k,v in m.svd.items() if k not in m.stored}
    cache['coeff'][t,h]=m.coefficients
    return m.logs


def window(job,ctx,w,run,model,bases,out,progress,index):
    z=load_window(ctx['paths'],w)
    old,stored=previous(job,ctx,w)
    donors={k:load_window(ctx['paths'],v) for k,v in job.get('donors',{}).get(w['uid'],{}).items()}
    scopes=job['scopes']
    positions=job['positions']
    keys=sorted(set(scopes)-{'zero_spatial_update'})
    new={cid:{} for cid in keys}
    cache=dict(contexts=new,coeff={},factors={})
    uid=w['uid']
    count=0
    svd_logs=[]
    with (out/(uid+'.jsonl')).open('wb') as stream,(out/(uid+'.f32')).open('wb') as road:
        for t in positions:
            for h in range(4):
                missing=[cid for cid in keys if (t,h) not in old.get(cid,{})]
                if missing:
                    a=attention(*z['qkv'][:2,t,h])
                    m=Matrix(ctx,w,t,h,a,bases[h],donors,stored.get((t,h)))
                    log=matrix_set(m,z,bases,t,h,missing,out,stream,road,new,
                            model.blocks[0].spatial.out_proj.weight,cache,job)
                    if log:
                        svd_logs.append(log)
                    count+=len(missing)
                progress(index,index*job['applications']//3+count)
    torch.save(cache,out/(uid+'.pt'))
    rows=[]
    for cid,requested in scopes.items():
        values={**old.get(cid,{}),**new.get(cid,{})}
        zero=cid=='zero_spatial_update'
        for scope in requested:
            merged=z['context'].clone()
            times=[11] if scope==LAST else [int(scope.split('/')[-1])] if scope.startswith('single_history') else range(12)
            heads=[int(scope.split('/')[-1])] if scope.startswith('all_history_single') else range(4)
            metrics=[]
            if not zero:
                for t in times:
                    for h in heads:
                        c,g=values[t,h]
                        if cid!='native':
                            merged[t,h]=c
                        metrics.append(g)
            start=time.perf_counter()
            if cid=='native':
                output,update=z['native'],z['update']
            else:
                output,update=replay(model,z,merged,zero)
            duration=time.perf_counter()-start
            row=dict(uid=uid,candidate_id=cid,scope=scope,frequency=w['frequency'],date=w['date'],
                    sampling_seed=w['sampling_seed'],split=w['split'],period=w['period'],day_type=w['day_type'],
                    suffix=int(cid!='native'),suffix_sec=duration,
                    out_proj_error=float((update-z['update']).norm()/z['update'].norm()),
                    attention_probability_valid=all(d['prob'] for d in metrics) if metrics else None,
                    nonconverged=sum(not d['converged'] for d in metrics),
                    fallbacks=sum(d['fallback_count'] for d in metrics),
                    **physical(run,z,output,bases[0],ctx['config']))
            for key in ['e_A','e_AV','e_head_out','negative_mass','row_sum_max','construct_sec']:
                row[key]=float(np.mean([d[key] for d in metrics])) if metrics else None
            rows.append(row)
    require(count==job['applications']//3,job['key'],uid,count,job['applications'])
    rows[0].update(applications=count,svd_logs=svd_logs)
    progress(index+1,(index+1)*count)
    return rows


def evaluate(job,ctx,out,progress):
    f=job['frequency']
    run,model=frozen(ctx['identity']['runs'][f]['run_dir'])
    bases=[basis(ctx['paths'],f,h) for h in range(4)]
    if 'links' not in ctx:
        ctx['links']=links(ctx)
    rows=[]
    for i,w in enumerate(job['windows']):
        rows.extend(window(job,ctx,w,run,model,bases,out,progress,i))
    return rows
