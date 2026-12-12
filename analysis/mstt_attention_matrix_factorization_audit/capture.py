"""Production inference and an instance-local intervention at the input of out_proj."""
import hashlib
import math
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from analysis.mstt_time_decomposition.cpu_audit import load_cpu_model
from MSTT.model.attention import GlobalSpatialAttention
from MSTT.trainer import move_batch, predict_with_aux
from .common import N, require, sha


def fingerprint(model):
    d=hashlib.sha256()
    for name,x in [*model.named_parameters(),*model.named_buffers()]:
        d.update(name.encode())
        d.update(x.detach().contiguous().numpy().tobytes())
    return d.hexdigest()


@lru_cache(maxsize=1)
def frozen(path):
    run,m,_=load_cpu_model(Path(path))
    m.eval().requires_grad_(False)
    sp=m.blocks[0].spatial
    require(run.device.type=='cpu' and len(m.blocks)==1 and isinstance(sp,GlobalSpatialAttention)
            and sp.q_norm is not None and sp.k_norm is not None and sp.gate is None and
            isinstance(sp.out_proj,torch.nn.Linear) and sp.out_proj.bias is None and
            not m.projection.joint_obs_lower_bound and
            (sp.num_heads,sp.head_dim)==(4,24),path)
    for saved,actual in [(m.projection.target_mean,run.mean_y),(m.projection.target_std,run.std_y)]:
        np.testing.assert_array_equal(saved.numpy().ravel(),np.float32(actual).ravel())
    for x in [0.,1.]:
        value=run.criterion.denormalize(torch.full((1,1,1,4),x))
        np.testing.assert_allclose(value.numpy().ravel(),run.mean_y+x*run.std_y,rtol=2e-7)
    return run,m


def batches(ws,info,hashes):
    p=Path(ws[0]['path'])
    xp,yp=p/'all_sp_c.npz',p/'all.npz'
    hashes.update(x=sha(xp),y=sha(yp))
    require(hashes['y']==ws[0]['source_all_sha'],p,'source_all')
    idx=[w['file_row_index'] for w in ws]
    arrays={}
    for path,k in [(xp,'x'),(yp,'y')]:
        with np.load(path) as z:
            for name in (k,k+'_raw'):
                arrays[name]=np.ascontiguousarray(z[name][idx],dtype='f')
            mean,std=np.array(info[k+'scale'])
            back=arrays[k]*std+mean
            delta=np.abs(back-arrays[k+'_raw'])
            require(np.all(delta<=1e-5*np.maximum(std,1)+1e-5*np.abs(back)),path,k,delta.max())
            hashes[k+'_inverse_max']=float(delta.max())
    for j,w in enumerate(ws):
        b={k:torch.from_numpy(v[j:j+1]) for k,v in arrays.items()}
        b.update({k:torch.tensor([w[k]]) for k in
                  ['day_index','day_type','window_start_slot','target_slot','sample_index']})
        require(b['x'].shape==(1,12,N,6) and b['y'].shape==(1,1,N,4),p)
        yield b


def predict(run,m,b):
    return predict_with_aux(m,move_batch(b,run.device),amp='none',device=run.device)


def qkv(sp,x):
    q,k,v=sp.qkv(x).view(12,N,3,4,24).permute(2,0,3,1,4)
    return torch.stack((sp.q_norm(q),sp.k_norm(k),v))


def attention(q,k):
    return ((q@k.transpose(-1,-2))*(1/math.sqrt(24))).softmax(-1)


def flatten(c):
    return c.transpose(1,2).reshape(1,12,N,96)


def native(run,m,b):
    block=m.blocks[0]
    sp=block.spatial
    cache={}
    hooks=[]
    try:
        for key,module in [('embedded',block),('h1',block.spatial_norm),('input',sp),('concat',sp.out_proj)]:
            hooks.append(module.register_forward_pre_hook(
                lambda mod,args,name=key:cache.update({name:args[0]})))
        hooks.append(sp.register_forward_hook(lambda mod,args,out:cache.update(update=out)))
        cache['native']=predict(run,m,b)
    finally:
        for hook in hooks:
            hook.remove()
    cache['context']=cache.pop('concat').view(12,N,4,24).transpose(1,2).contiguous()
    cache['qkv']=qkv(sp,cache.pop('input'))
    cache['batch']=b
    return cache


def merge_context(native_context, values, cid, scope):
    from .protocol import ZERO, scope_indices
    times, heads = scope_indices(scope)
    merged = native_context.clone()
    if cid != 'native':
        for t in times:
            for h in heads:
                if cid == ZERO:
                    merged[t,h].zero_()
                else:
                    merged[t,h].copy_(values[t,h][0])
    return merged


def scope_qc(m, z):
    """Incremental checks on captured anchors only. No new backbone forward."""
    from .common import ALL, LAST
    from .protocol import ZERO, scope_indices
    sp = m.blocks[0].spatial
    require(sp.out_proj.bias is None and sp.gate is None, 'zero control assumptions')
    c = z['context']
    rows = []
    for scope in (LAST, ALL, 'single_history_all_heads/5',
                  *(f'all_history_single_head/{i}' for i in range(4))):
        x = merge_context(c, {}, ZERO, scope)
        times, heads = scope_indices(scope)
        mask = torch.zeros(12, 4, dtype=torch.bool)
        mask[times] = torch.tensor([i in heads for i in range(4)])
        require(torch.equal(c[~mask], x[~mask]) and not x[mask].count_nonzero(), scope)
        update = sp.out_proj(flatten(x))
        expected = z['update'].clone()
        if len(heads) == 4:
            expected[:, times] = 0
        else:
            h = heads[0]
            weight = sp.out_proj.weight[:, h*24:(h+1)*24]
            expected -= (c[:, h] @ weight.T).unsqueeze(0)
        rows.append(compare('scope/'+scope, expected, update))
    restored, update = replay(m, z, c)
    rows.append(compare('scope/restore_update', z['update'], update))
    for key, value in z['native'].items():
        rows.append(compare('scope/restore_'+key, value, restored[key],
                            float(m.projection.target_std.sum()) if 'residual' in key else 1.))
    return rows


def replay(m,z,c):
    block=m.blocks[0]
    sp=block.spatial
    merged=flatten(c)
    if sp.gate is not None:
        merged=sp.gate(block.spatial_norm(z['h1']),merged)
    update=sp.out_proj(merged)
    h2=z['h1']+block.dropout(update)
    h3=h2+block.dropout(block.ffn(block.ffn_norm(h2)))
    hidden,_=m.apply_io_gate(z['embedded'],h3)
    out=m.projection(hidden,m.head(hidden),observed_raw=z['batch']['x_raw'])
    return {k:v.unsqueeze(1) for k,v in out.items()},update


def compare(name,a,b,scale=1.0):
    delta=(a-b).abs()
    denom=a.double().norm().item()
    rel=delta.double().norm().item()/(denom+1e-12)
    result=dict(name=name,max_abs=delta.max().item(),relative_frobenius=rel,atol=1e-5*scale,
                rtol=1e-4,mean_abs=delta.mean().item())
    require(torch.allclose(a,b,atol=1e-5*scale,rtol=1e-4),result)
    return result


def identity_qc(run,m,z):
    from .operators import top, grouping
    sp=m.blocks[0].spatial
    q,k,v=z['qkv']
    explicit=torch.stack([attention(q[t],k[t])@v[t] for t in range(12)])
    checks=[compare('AV',z['context'],explicit)]
    replaced={}
    def replace(module,args):
        return (flatten(explicit),)
    handles=[sp.out_proj.register_forward_pre_hook(replace),
             sp.register_forward_hook(lambda mod,args,out:replaced.update(update=out))]
    try:
        full=predict(run,m,z['batch'])
    finally:
        for hook in handles:
            hook.remove()
    suffix,update=replay(m,z,z['context'])
    explicit_suffix,ex_update=replay(m,z,explicit)
    checks.extend([compare('out_proj',z['update'],replaced['update']),
                   compare('out_proj_suffix',z['update'],update),compare('explicit_out',replaced['update'],ex_update)])
    for name,out in [('explicit',full),('suffix',suffix),('explicit_suffix',explicit_suffix),
                     ('restored',predict(run,m,z['batch']))]:
        for key,ref in z['native'].items():
            scale=float(run.std_y.sum()) if 'residual' in key else 1.
            row=compare(name+'/'+key,ref,out[key],scale)
            if key.endswith('_pred'):
                mae=lambda y:(run.criterion.denormalize(y)-z['batch']['y_raw']).abs().mean().item()
                row['physical_mae_delta']=mae(out[key])-mae(ref)
            checks.append(row)
    a=attention(q[11,0],k[11,0]).double()
    u,s,vt=torch.linalg.svd(a,full_matrices=False)
    for name,x in [('full_svd',(u*s)@vt),('topN',top(a,N)[0]),
                   ('singletons',grouping(a,torch.arange(N),torch.arange(N))[0])]:
        checks.append(compare(name,a,x))
    return checks


def capture(job,ctx,out,progress):
    ws=job['windows']
    info=ctx['identity']['runs'][job['frequency']]
    run,m=frozen(info['run_dir'])
    meta={}
    rows=[]
    anchor=job['stage']=='identity_qc'
    for i,b in enumerate(batches(ws,info,meta)):
        z=native(run,m,b)
        checks=identity_qc(run,m,z)+scope_qc(m,z) if anchor else []
        require(all(torch.isfinite(x).all() for x in z['native'].values()),ws[i]['uid'])
        torch.save(z,out/(ws[i]['uid']+'.pt'))
        rows.append(dict(uid=ws[i]['uid'],files=meta,qc=checks,
            y_sha=hashlib.sha256(b['y_raw'].numpy().tobytes()).hexdigest(),
            full_forward=3 if anchor else 1,suffix=3 if anchor else 0))
        progress(i+1,(i+1)*48)
    return rows
