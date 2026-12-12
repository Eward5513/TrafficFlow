"""Checkpoint-bound, atomically published audit shards."""

from collections import Counter
import gzip
import json
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
import torch

from .contracts import STATE, deep, expected, file_digest, read, representative, require, sha, write
from .geometry import attention, describe, matrices, spectrum, vjps
from .predictions import calibration, full, interventions
from .replay import Samples, outputs, replay, restore, runtime, compare


STAGES = ('full','description','interventions','representatives','gradients','benchmark')
LIGHT = {'full','description','interventions'}


def applicable(job):
    return [stage for stage in STAGES if stage!='interventions' or job['mode']=='D']


def bench(model,samples,row):
    started=time.monotonic()
    batch=samples.batch(row)
    spatial=model.blocks[0].spatial
    params={name:param.numel() for name,param in model.named_parameters()}
    factors=getattr(spatial,'factors',{})
    router=sum(count for name,count in params.items() if '.router.' in name)
    projection=sum(count for name,count in params.items() if '.spatial.' in name and 'norm.' not in name and '.router.' not in name)
    for size in (1,16):
        try:
            fixed={key:val.repeat((size,)+(1,)*(val.ndim-1)) for key,val in batch.items()}
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                outputs(model,fixed)
                torch.cuda.synchronize()
            kernels=sorted({event.key for event in profile.key_averages() if 'attention' in event.key})
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timings=[]
            for index in range(120):
                tick=time.perf_counter()
                outputs(model,fixed)
                torch.cuda.synchronize()
                if index>=20:
                    timings.append(time.perf_counter()-tick)
            per_token_gate=sum(96*8+8*part.left.shape[0]*part.left.shape[-1] for part in factors.values() if part.router is not None)
            result=dict(status='ok',median=float(np.median(timings)),p90=float(np.quantile(timings,.9)),std=float(np.std(timings)),
                        windows_per_second=size/float(np.median(timings)),allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                        total_parameters=sum(params.values()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),parameters=params,
                        projection=projection,router=router,mac_projection=size*12*1406*projection,mac_router=size*12*1406*per_token_gate,
                        mac_qkt=size*12*4*1406**2*24,mac_av=size*12*4*1406**2*(factors['vo'].left.shape[-1] if 'vo' in factors else 24),
                        chunk=spatial.chunk_size,backend_ops=kernels,wall_including_setup=time.monotonic()-started,uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                        torch_version=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(),tf32=torch.backends.cuda.matmul.allow_tf32)
        except torch.cuda.OutOfMemoryError as exc:
            if size==1:
                raise
            result=dict(status='capacity_oom',error=str(exc),uuid=os.environ['CUDA_VISIBLE_DEVICES'])
        yield f'batch{size}',result


def stream(stage,run,model,samples,job,rows,binding,root):
    layers=np.array(binding['layer'])
    if stage=='benchmark':
        yield from bench(model,samples,next(row for row in rows if row['split']=='train'))
    elif stage=='archive_replay':
        from .predictions import replay_missing
        yield from replay_missing(run,model,samples,job,root)
    elif stage=='full':
        yield from full(run,model,samples,job,root,layers)
    elif stage=='interventions':
        yield from interventions(run,model,samples,job,rows,layers)
    elif stage=='gradients':
        from .gradient_groups import layout_receipt
        write(root/'gradient_layout.json',layout_receipt(model.blocks[0].spatial,job))
        for row in rows:
            if row['sampling_seed']!=42:
                continue
            objectives=('objective','inflow') if row['split']=='train' else ('objective',*STATE)
            for name, detail, vector in vjps(model,run,samples.batch(row),objectives):
                key=row['key']+'/'+name
                np.save(root/(sha(key)+'.npy'),vector)
                yield key,detail
    elif stage in ('description','representatives'):
        roads,periods={},{}
        if stage=='description':
            spatial=model.blocks[0].spatial
            matrix=matrices(spatial)
            for path,part in getattr(spatial,'factors',{}).items():
                matrix.update({path+'_left':part.left,path+'_right':part.right})
            weight_spectra={}
            for path,value in matrix.items():
                left,singular,right=torch.linalg.svd(value.cpu().double(),full_matrices=False)
                weight_spectra[path]=[spectrum(head.numpy(),value.shape[1:],np.finfo('f4').eps) for head in singular]
                np.savez(root/(path+'_weight.npz'),left=left.numpy(),right=right.numpy(),singular=singular.numpy())
            write(root/'weight_spectra.json',weight_spectra)
            if job['mode']=='D':
                roads,periods=calibration(model,samples,rows)
                np.savez(root/'train_gate_means.npz',**{name:value.numpy() for name,value in roads.items()},
                         **{f'{period}_{path}':value.numpy() for (period,path),value in periods.items()})
        selected=rows if stage=='description' else representative(rows)
        for row in selected:
            batch=samples.batch(row)
            result,cap=replay(model,batch)
            path=root/(sha(row['key'])+'.npz')
            if stage=='description':
                detail,bases=describe(model,cap,binding['probe'],layers)
                raw=batch['x_raw'][0,-1,binding['probe']].cpu().numpy()
                masks={'flow_layer':layers[binding['probe']],
                       **{name:np.searchsorted(edges,raw[:,5 if name=='count' else 0],side='right')
                          for name,edges in binding['observation_bins'].items()}}
                for heads in detail['gates'].values():
                    for item in heads.values():
                        probe=np.asarray(item['probe_gates'])
                        item['road_variance']=probe.var(0).mean().item()
                        item['bins']={name:[dict(bin=int(bin_id),roads=int((bins==bin_id).sum()),
                                                 mean=float(probe[bins==bin_id].mean()),std=float(probe[bins==bin_id].std()))
                                           for bin_id in np.unique(bins)] for name,bins in masks.items()}
            else:
                logits,weights=attention(cap,-1)
                arrays={key:cap[key][-1].cpu().numpy() for key in ('q','k','q_pre_norm','k_pre_norm','value_latent','aggregated_latent')}
                arrays.update(logits=logits.cpu().numpy(),attention=weights.cpu().numpy(),per_head_output=cap['per_head_output_96'][0,-1].cpu().numpy(),spatial_output=cap['spatial_output_96'][0,-1].cpu().numpy())
                arrays['top100']=np.stack([np.argsort(-head,axis=-1,kind='stable')[:,:100].astype(np.int16) for head in arrays['attention']])
                np.savez(path,**arrays)
                truncated=[]
                for matrix in arrays['attention']:
                    matrix=matrix.astype(np.float64)
                    rng=np.random.default_rng(20261212)
                    basis,_=np.linalg.qr(matrix @ rng.standard_normal((matrix.shape[1],72)))
                    for _ in range(2):
                        basis,_=np.linalg.qr(matrix @ (matrix.T @ basis))
                    singular=np.linalg.svd(basis.T @ matrix,compute_uv=False)[:64]
                    truncated.append(dict(singular=singular.tolist(),residual_energy_fraction=1-float(singular@singular/np.square(matrix).sum())))
                detail=dict(truncated_spectrum=truncated,algorithm='randomized QR rank64 oversample8 power2 seed20261212')
            for name,mean in roads.items():
                gate=cap['gates_by_path'][name]
                for head in range(4):
                    detail['gates'][name][head]['mean_abs_from_calibration']={key:float((gate[...,head,:]-ref.to(run.device)).abs().mean()) for key,ref in (
                        ('road',mean[:,head]),('global',mean[:,head].mean(0)),('period',periods[row['period'],name][head]))}
            if stage=='description':
                np.savez(path,**bases)
            if row['sampling_seed']==42:
                native=outputs(model,batch)
                detail['replay_qc']=[compare(result[key],native[key],key) for key in ('raw_pred','final_pred')]
            yield row['key'],detail
    else:
        raise ValueError(stage)


def read_rows(root):
    with gzip.open(root/'rows.jsonl.gz','rt',encoding='utf-8') as stream_file:
        for line in stream_file:
            yield json.loads(line)


def verify(root,identity,keys):
    receipt=read(root/'receipt.json')
    require(receipt and receipt['identity']==identity and receipt['expected_key_set_sha256']==sha(sorted(keys)),f'invalid receipt {root}')
    stage=identity['stage']
    required={'rows.jsonl.gz'}
    if stage in ('description','representatives','gradients'):
        suffix='.npy' if stage=='gradients' else '.npz'
        required.update(sha(key)+suffix for key in keys)
    if stage=='description':
        required.update(('weight_spectra.json','q_weight.npz','k_weight.npz','vo_weight.npz'))
    if stage=='archive_replay':
        required.update(key.replace('/','_')+'.npz' for key in keys)
    if stage=='gradients':
        required.add('gradient_layout.json')
    if stage=='full':
        required.update(f'{split}_{seed}_{date}_neg.npz' for split,dates in identity['dates'].items() if split in ('validation','test')
                        for date in dates for seed in range(42,47))
    if stage=='description' and identity.get('mechanism'):
        from MSTT.model.spatial_lowrank import PATHS
        spec=identity['mechanism']
        required.update(path+'_'+side+'_weight.npz' for path in PATHS[spec['scope']] for side in ('left','right'))
        if spec['mode']=='D':
            required.add('train_gate_means.npz')
    require(required <= receipt['files'].keys(),f'missing scientific outputs: {required-receipt["files"].keys()}')
    for item,digest in receipt['files'].items():
        require(Path(item).name==item and (root/item).stat().st_size==receipt['sizes'][item]>0 and file_digest(root/item)==digest,f'corrupt artifact {root/item}')
    actual=Counter()
    if stage=='gradients':
        layout=read(root/'gradient_layout.json')
        require(layout['model']==identity['model_id'] and layout['checkpoint_sha256']==identity['checkpoint_sha256'],'gradient layout identity')
        length=sum(item['length'] for item in layout['parameters'])
    for record in read_rows(root):
        key=record['key']
        actual[key]+=1
        val=record['values']
        if stage=='full':
            split,seed=key.split('/')
            groups=val['groups']
            by_date=[row for row in groups if row['period']=='all' and row['layer']=='all' and row['role']=='final']
            require(sorted(row['date'] for row in by_date)==sorted(identity['dates'][split]) and
                    sum(row['windows'] for row in by_date)==val['count'],'full date/sample coverage')
            require(all(row['states'][state]['count']>0 for row in groups for state in STATE),'empty group')
            require(len({row['metric'] for row in val['reconciliation']})==len(val['reconciliation']) and
                    all(any(row['metric']==state+'_'+metric and row['status']!='not_recorded' for row in val['reconciliation'])
                        for state in STATE for metric in ('mae','rmse','wape','mape_nonzero')),'native metric coverage')
        elif stage=='interventions':
            require(key=='/'.join(val[name] for name in ('window','family','target','donor')) and val['groups'],'unpaired intervention')
        elif stage=='gradients':
            vector=np.load(root/(sha(key)+'.npy'),mmap_mode='r')
            require(vector.shape==(length,) and vector.dtype==np.float32 and np.isfinite(vector).all(),'gradient coordinates')
        elif stage=='representatives':
            with np.load(root/(sha(key)+'.npz')) as arrays:
                require({'attention','logits','q','k','spatial_output','top100'}<=set(arrays.files),'representative matrix schema')
        elif stage=='description':
            require(val['spectra'] and len(val['attention']['entropy'])==4,'description head/spectrum schema')
    require(actual==Counter(keys), f'{root}: missing={list((Counter(keys)-actual))}, extra={list((actual-Counter(keys)))}')
    return receipt


def execute(stage,job,rows,binding,root,identity):
    keys=expected(stage,job,rows)
    if stage=='benchmark':
        require(os.environ['CUDA_VISIBLE_DEVICES']==identity['benchmark_uuid'],'benchmark moved to another physical GPU')
    if root.exists():
        try:
            prior=verify(root,identity,keys)
            if stage=='full':
                require(all(entry['status']!='failed' for item in read_rows(root) for entry in item['values']['reconciliation']), 'reconciliation failed')
            return prior
        except Exception as exc:
            quarantine=root.with_name(root.name+'.quarantine.'+str(time.time_ns()))
            os.rename(root,quarantine)
            write(quarantine.with_suffix(quarantine.suffix+'.json'),dict(reason=str(exc),original=str(root),files={path.name:file_digest(path) for path in quarantine.iterdir() if path.is_file()}))
    root.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    cpu=identity.get('resource_kind')=='cpu'
    run=runtime(job,('train','validation','test'),'cpu' if cpu else 'cuda:0')
    require(sha(list(run.graph_info['node_ids']))==binding['node_order_sha256'],'node order mismatch')
    model,epoch=(None,job['checkpoint_epoch']) if cpu else restore(run,Path(job['directory'])/'best_checkpoint.pt')
    samples=Samples(run)
    loaded=time.monotonic()
    from contextlib import nullcontext
    with tempfile.TemporaryDirectory(dir=root.parent,prefix='.stage-') as temp:
        dest=Path(temp)/'output'
        dest.mkdir()
        with (nullcontext() if stage=='gradients' else torch.inference_mode()), gzip.open(dest/'rows.jsonl.gz','wt',encoding='utf-8') as records:
            seen=[]
            for key,result in stream(stage,run,model,samples,job,rows,binding,dest):
                records.write(json.dumps(dict(key=key,values=result),allow_nan=False,separators=(',',':'))+'\n')
                seen.append(key)
        require(Counter(seen)==Counter(keys),'scientific primary key mismatch')
        hashes={path.name:file_digest(path) for path in dest.iterdir()}
        receipt=dict(identity=identity,epoch=epoch,rows=len(keys),files=hashes,sizes={name:(dest/name).stat().st_size for name in hashes},
                     threads=torch.get_num_threads(),expected_key_set_sha256=sha(sorted(keys)),
                     wall_seconds=time.monotonic()-started,load_seconds=loaded-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     peak_allocated=None if cpu else torch.cuda.max_memory_allocated(),peak_reserved=None if cpu else torch.cuda.max_memory_reserved())
        write(dest/'receipt.json',receipt)
        verify(dest,identity,keys)
        os.rename(dest,root)
    return receipt
