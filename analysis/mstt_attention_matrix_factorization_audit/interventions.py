"""Shared recipient context cache. No candidate attention is persisted at full size."""
import time
import numpy as np
import torch

from .common import (N,LAST,require,shard,encode)
from .worker import load_window
from .capture import attention, frozen, replay, merge_context
from .protocol import SWAPS, ZERO, scope_indices, scope_record
from .artifacts import artifact, capture_ref, origin_files, read_rows
import hashlib
import math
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
        data=torch.load(artifact(path,w['uid']+'.pt'),weights_only=True,map_location='cpu',mmap=True)
        for pos,views in data['factors'].items():
            factors.setdefault(pos,{}).update(views)
        for key,entry in data['contexts'].items():
            dest=old.setdefault(key,{})
            require(not set(dest).intersection(entry),'duplicate cached context',key)
            dest.update(entry)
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
        valid=bool(spec.get('bound_valid',False) and not cid.endswith('~clip') and not extra.get('fallback_count',0))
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
        if cid in m.coefficients:
            row['coefficient_hash']=hashlib.sha256(m.coefficients[cid].contiguous().numpy().tobytes()).hexdigest()
            if cid.partition('~')[2] in SWAPS:
                donor=m.donors[cid.partition('~')[2]]
                row['exchange']={k:v for k,v in donor.items() if k!='cache'}
        stream.write(encode(row)+b'\n')
        detail.tofile(road)
        small={k:float(row[k]) for k in ('e_A','e_AV','e_head_out','negative_mass','row_sum_max','construct_sec')}
        small.update(prob=geom['attention_probability_valid'],converged=bool(extra.get('converged',True)),
                     fallback_count=extra.get('fallback_count',0))
        if 'exchange' in row:
            small['exchange']=dict(**row['exchange'],t=t,h=h,coefficient_hash=row['coefficient_hash'])
        contexts[cid][t,h]=(c,small)
        if job['stage']=='discovery' and m.w['date']==m.ctx['first_val'] and m.w['period']=='morning':
            diagnostic(m,out,cid,h,t,m.a,x)
    if job['stage'] in ('depth','extension') and t!=11:
        cache['factors'][t,h]={k:v for k,v in m.svd.items() if k not in m.stored}
    cache['coeff'][t,h]=m.coefficients
    return m.logs


def window(job,ctx,w,run,model,bases,out,progress,index):
    z=load_window(ctx['paths'],w)
    old,stored=({}, {}) if job['reuse_kind']=='rescore' else previous(job,ctx,w)
    donors={}
    for mode,source in job.get('donors',{}).get(w['uid'],{}).items():
        require(mode in SWAPS and w['uid']!=source['uid'] and
                all(w[k]==source[k] for k in ('frequency','split','sampling_seed','dataset_id')),
                'MISSING_DONOR', w['uid'],mode)
        donors[mode]=dict(cache=load_window(ctx['paths'],source),direction=mode,
            recipient_uid=w['uid'],donor_uid=source['uid'],recipient_sha256=capture_ref(ctx['paths'],w)[1],
            donor_sha256=capture_ref(ctx['paths'],source)[1],swapped=True,
            checkpoint_hash=job['checkpoint_hash'],basis_id=job['basis_hash']+'/'+w['frequency'])
    scopes=job['scopes']
    positions=job['positions']
    keys=sorted(set(scopes)-{'zero_spatial_update'})
    new={cid:{} for cid in keys}
    cache=dict(contexts=new,coeff={},factors={})
    uid=w['uid']
    count=0
    svd_logs=[]
    imported=job['reuse_kind']=='rescore'
    if imported:
        source=artifact(origin_files(job),uid+'.pt')
        data=torch.load(source,weights_only=True,map_location='cpu',mmap=True)
        require(set(data['contexts'])==set(keys), 'incompatible import', uid)
        old=data['contexts']
    else:
        count=generate(job,ctx,w,model,bases,out,progress,index,z,donors,old,stored,keys,cache,svd_logs)
    rows=[]
    for cid,requested in scopes.items():
        values={**old.get(cid,{}),**new.get(cid,{})}
        for scope in requested:
            rows.append(replay_row(job,ctx,w,run,model,bases,z,cid,scope,values,old.get(cid,{})))
    require(count==job['applications']//3,job['key'],uid,count,job['applications'])
    rows[0].update(applications=count,svd_logs=svd_logs)
    progress(index+1,(index+1)*(count+job.get('imported_applications',0)//3))
    return rows


def generate(job,ctx,w,model,bases,out,progress,index,z,donors,old,stored,keys,cache,svd_logs):
    count=0
    uid=w['uid']
    new=cache['contexts']
    with (out/(uid+'.jsonl')).open('wb') as stream,(out/(uid+'.f32')).open('wb') as road:
        for t in job['positions']:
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
    return count


def replay_row(job,ctx,w,run,model,bases,z,cid,scope,values,old):
    times, heads=scope_indices(scope)
    merged=merge_context(z['context'],values,cid,scope)
    positions=[(t,h) for t in times for h in heads] if cid!=ZERO else []
    metrics=[values[pos][1] for pos in positions]
    start=time.perf_counter()
    if cid=='native':
        output,update=z['native'],z['update']
    else:
        output,update=replay(model,z,merged)
    duration=time.perf_counter()-start
    nmf=cid.startswith('nmf_stochastic_')
    failed=sum(not d['converged'] for d in metrics) if nmf else 0
    fallback=sum(d['fallback_count'] for d in metrics)
    spec=ctx['cat'].get(cid.partition('~')[0],{})
    rank_ok=bool(spec.get('bound_valid') and not fallback and not cid.endswith('~clip'))
    row={k:w[k] for k in ('uid','frequency','date','sampling_seed','split','period','day_type',
                           'target_slot','window_start_slot','file_row_index','node_order_hash')}
    row.update(candidate_id=cid,scope=scope,**scope_record(cid,scope),
        suffix=int(cid!='native'),suffix_sec=duration,matrix_cells=len(metrics),
        matrix_origin=job['reuse_kind'],cached_context_cells=sum(pos in old for pos in positions),
        out_proj_error=float((update-z['update']).norm()/z['update'].norm()),
        context_error=float((merged-z['context']).norm()/z['context'].norm()),
        attention_probability_valid=all(d['prob'] for d in metrics) if metrics else None,
        nonconverged=failed,fallbacks=fallback,rank_bound_valid=rank_ok,
        structured=bool(spec.get('supports_fast_matvec') and not fallback and not cid.endswith('~clip')),
        solver_required=len(metrics) if nmf else 0,solver_eligible=not (nmf and (failed or fallback)),
        solver_status=('SOLVER_UNCONVERGED_DIAGNOSTIC' if failed else 'ZERO_ROW_FALLBACK' if fallback
                       else 'ELIGIBLE') if nmf else 'NOT_APPLICABLE',
        reused_solver_cells=sum(pos in old for pos in positions) if nmf else 0,
        **physical(run,z,output,bases[0],ctx['config']))
    for key in ('e_A','e_AV','e_head_out','negative_mass','row_sum_max','construct_sec'):
        row[key]=float(np.mean([d[key] for d in metrics])) if metrics else None
    if cid.partition('~')[2] in SWAPS:
        row['exchange']=[d['exchange'] for d in metrics]
    return row


def check_replay(job,ctx,rows):
    legacy=read_legacy(job)
    tol=ctx['config']['replay_tolerance']
    for row in rows:
        cid=row['candidate_id']
        ref=legacy.pop((row['uid'],cid,row['scope']))
        if cid==ZERO:
            row['replay_check']='legacy_mislabeled_all12_excluded'
            continue
        for side in ('raw','final'):
            require(np.allclose(row[side]['mae'],ref[side]['mae'],**tol),
                    'BLOCKED r1 MAE mismatch',job['task_id'],row['uid'],cid,side)
        require(math.isclose(row['out_proj_error'],ref['out_proj_error'],
                rel_tol=tol['rtol'],abs_tol=tol['atol']),row['uid'],cid,'out_proj mismatch')
        row['replay_check']='matched'
    require(not legacy,'unconsumed legacy rows')


def read_legacy(job):
    return {(r['uid'],r['candidate_id'],r['scope']):r for r in read_rows(origin_files(job))}


def evaluate(job,ctx,out,progress):
    f=job['frequency']
    run,model=frozen(ctx['identity']['runs'][f]['run_dir'])
    bases=[basis(ctx['paths'],f,h) for h in range(4)]
    if job['reuse_kind']!='rescore' and 'links' not in ctx:
        ctx['links']=links(ctx)
    rows=[]
    for i,w in enumerate(job['windows']):
        rows.extend(window(job,ctx,w,run,model,bases,out,progress,i))
    if job['reuse_kind']=='rescore':
        check_replay(job,ctx,rows)
    return rows
