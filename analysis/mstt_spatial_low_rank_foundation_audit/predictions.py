"""Physical-unit scoring; keep observations, targets and predictions distinct."""

from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch


from MSTT.time_calendar import _day_index
from MSTT.trainer import move_batch
from .contracts import PERIOD, RULES, STATE, cases, deep, file_digest, read, require
from .geometry import attention
from .replay import compare, outputs, replay


def physical(run, result):
    return {key:run.criterion.denormalize(result[key+'_pred']).detach().cpu().numpy().reshape(-1,1406,4) for key in ('raw','final')}


def scores(pred, truth, observed):
    require(pred.shape == truth.shape == observed.shape and all(np.isfinite(val).all() for val in (pred,truth,observed)), 'nonfinite or unaligned physical values')
    pred,truth,observed = [val.reshape(-1,4).astype(np.float64) for val in (pred,truth,observed)]
    res = pred[:,3]-pred[:,2]-pred[:,0]+pred[:,1]
    metrics = {}
    for index,state in enumerate(STATE):
        estimate, label = pred[:,index],truth[:,index]
        error = np.abs(estimate-label)
        negative = np.maximum(0,-estimate)
        gap = np.maximum(observed[:,index]-estimate,0)
        positive = label > 0
        denom = np.abs(label).sum()
        metrics[state] = dict(count=len(error),mae=float(error.mean()),rmse=float(np.sqrt((error**2).mean())),
                              mape=float(100*(error[positive]/label[positive]).mean()) if positive.any() else None,
                              positive_count=int(positive.sum()),abs_target_sum=float(denom),wape=float(100*error.sum()/denom) if denom else None,
                              negatives=int((estimate<0).sum()),negative_rate=float((estimate<0).mean()),negative_mean=float(negative.mean()),
                              negative_conditional_mean=float(negative.sum()/(estimate<0).sum()) if (estimate<0).any() else None,
                              negative_max=float(negative.max()), bound_rate=float((gap>1e-6).mean()),bound_gap=float(gap.mean()),
                              **{f'below_minus_{threshold}':float((estimate < -threshold).mean()) for threshold in RULES['negative_thresholds']})
    return dict(states=metrics, conservation_signed=float(res.mean()),conservation_abs=float(np.abs(res).mean()),
                conservation_quantiles=np.quantile(np.abs(res),[.5,.9,.95,.99,1.]).tolist())


def group_metrics(values,truth,observed,slots,layers):
    rows=[]
    all_time = np.ones(len(slots),dtype=bool)
    periods = {key:(slots>=lo)&(slots<hi) for key,(lo,hi,_) in PERIOD.items()}
    periods.update(other=~np.logical_or.reduce(list(periods.values())),all=all_time)
    for period,time_mask in periods.items():
        if not time_mask.any():
            continue
        for layer,mask in [('all',slice(None)), *((name,layers==index) for index,name in enumerate(('low','medium','high')))]:
            for role,pred in values.items():
                rows.append(dict(period=period,layer=layer,role=role,windows=int(time_mask.sum()),
                                 **scores(pred[time_mask][:,mask],truth[time_mask][:,mask],observed[time_mask][:,mask])))
    return rows


def missing_archives(job):
    missing=[]
    for split in ('validation','test'):
        for seed in range(42,47):
            path=Path(job['directory'])/'predictions'/f'seed_{seed}'/(split+'.npz')
            if not path.exists() or read(path.with_suffix('.identity.json'),{}).get('checkpoint_sha256') != job['checkpoint_sha256']:
                missing.append(f'{split}/{seed}')
                continue
            try:
                with ZipFile(path) as stream:
                    if 'raw_pred_physical.npy' not in stream.namelist():
                        missing.append(f'{split}/{seed}')
            except BadZipFile:
                missing.append(f'{split}/{seed}')
    return missing


def reconcile(native,pred,truth,sample_count):
    from MSTT.utils.conservation_evaluation import _accumulate_traffic
    actual=_accumulate_traffic(pred['final'].reshape(-1,1,1406,4),truth.reshape(-1,1,1406,4))
    actual['sample_count']=sample_count
    for role,values in pred.items():
        prefix='raw_' if role=='raw' else ''
        negative=values[values<0]
        residual=np.abs(values[...,3]-values[...,2]-values[...,0]+values[...,1])
        actual.update({prefix+'negative_mean_abs':float(-negative.mean(dtype=float)) if negative.size else 0.,
                       prefix+'conservation_mae':float(residual.mean(dtype=float)),prefix+'negative_fraction':negative.size/values.size})
        if role=='raw':
            error=np.abs(values-truth)
            actual.update(raw_mae=float(error.mean(dtype=float)),raw_inflow_mae=float(error[...,0].mean(dtype=float)))
    result=[]
    for name,value in actual.items():
        ref=native.get(name)
        finite=np.isfinite(value)
        tolerance=1e-4*max(1,abs(ref)) if ref is not None and np.isfinite(ref) else None
        delta=float(value-ref) if tolerance is not None and finite else None
        passed=abs(delta)<=tolerance if delta is not None else ref is not None and not np.isfinite(ref) and not finite
        result.append(dict(metric=name,value=float(value) if finite else None,native=ref if tolerance is not None else None,
                           delta=delta,tolerance=tolerance,status='not_recorded' if ref is None else 'ok' if passed else 'failed'))
    return result


def replay_missing(run,model,samples,job,root):
    for key in job['missing_archives']:
        split,seed=key.split('/')
        dataset=samples.dataset(split,int(seed))
        chunks={'raw':[],'final':[]}
        size=32
        offset=0
        from torch.utils.data import default_collate
        while offset<len(dataset):
            stop=min(offset+size,len(dataset))
            try:
                batch=default_collate([dataset[index] for index in range(offset,stop)])
                values=physical(run,outputs(model,move_batch(batch,run.device)))
            except torch.cuda.OutOfMemoryError:
                if size==1:
                    raise
                size=max(1,size//2)
                continue
            for role,array in values.items():
                chunks[role].append(array)
            offset=stop
        path=root/f'{split}_{seed}.npz'
        np.savez(path,**{role:np.concatenate(parts) for role,parts in chunks.items()})
        yield key,dict(samples=len(dataset),microbatch=size,backend='native_sdpa',sha256=file_digest(path))


def full(run,model,samples,job,root,layers):
    for split in ('validation','test'):
        for seed in range(42,47):
            dataset = samples.dataset(split,seed)
            archived = Path(job['directory']) / 'predictions' / f'seed_{seed}' / f'{split}.npz'
            identity = read(archived.with_suffix('.identity.json'),{})
            use = f'{split}/{seed}' not in job['missing_archives']
            if use:
                require(file_digest(archived)==job['archives'][f'{split}/{seed}'] and
                        identity.get('checkpoint_sha256')==job['checkpoint_sha256'],'archive/checkpoint binding changed')
            pred = {}
            if use:
                require((identity['run_id'],identity['split'],identity['seed'])==(job['run_id'],split,seed),'archive identity conflict')
                require(identity.get('checkpoint_role')=='inflow' and identity.get('sample_count')==len(dataset),'archive role or denominator')
                from MSTT.prediction_archive import verify_npz
                verify_npz(archived,seed=seed,count=len(dataset),day_index=dataset.day_index)
                with np.load(archived) as data:
                    require(np.array_equal(data['window_start_slot'].reshape(-1),dataset.window_start_slot),'archive start slots')
                    require(np.array_equal(data['sample_index'].reshape(-1),np.arange(len(dataset))) and
                            np.array_equal(data['target_slot'].reshape(-1),dataset.target_slot) and np.array_equal(data['y_raw'], dataset.y_raw), 'archive sample identity')
                    if 'raw_pred_physical' in data:
                        pred = {key:data[name] for key,name in [('raw','raw_pred_physical'),('final','pred_raw')]}
                        require(all(array.shape==dataset.y_raw.shape for array in pred.values()),'archive shape mismatch')
                        pred={key:array.reshape(-1,1406,4) for key,array in pred.items()}
            reused = bool(pred)
            if not reused:
                replay_path=Path(job['replay_root'])/f'{split}_{seed}.npz'
                receipt=read(replay_path.parent/'receipt.json')
                require(receipt['identity']['checkpoint_sha256']==job['checkpoint_sha256'] and
                        receipt['files'][replay_path.name]==file_digest(replay_path),'invalid replacement archive')
                with np.load(replay_path) as data:
                    pred={role:data[role] for role in ('raw','final')}
            rows = []
            days = _day_index(dataset.window_start_slot)
            for number,date in enumerate(samples.dates[split]):
                idx = np.flatnonzero(days==number)
                truth = dataset.y_raw[idx].reshape(-1,1406,4)
                observed = np.asarray(dataset.x_raw)[idx,-1,:,:4]
                slots=dataset.target_slot[idx]
                day = {role:val[idx] for role,val in pred.items()}
                records = group_metrics(day,truth,observed,slots,layers)
                rows.extend(dict(date=date,**row) for row in records)
                negatives = {role:np.minimum(val,0) for role,val in day.items()}
                np.savez_compressed(root/f'{split}_{seed}_{date}_neg.npz',indices=idx,slots=slots,**negatives)
            native=read(Path(job['directory'])/(split+'_sampling_metrics.json'))['per_seed'][str(seed)]
            reconciliation=reconcile(native,pred,dataset.y_raw.reshape(-1,1406,4),len(dataset))
            yield f'{split}/{seed}', dict(groups=rows,count=len(dataset),archive_reused=reused,reconciliation=reconciliation,
                                         archive_sha256=file_digest(archived if reused else replay_path))


def gates(model,batch):
    return {key:val.detach().cpu() for key,val in replay(model,batch)[1]['gates_by_path'].items()}


def calibration(model,samples,rows):
    roads,periods,counts = {},{},{}
    train = [row for row in rows if row['split']=='train']
    require(len(train)==60,'calibration set')
    for row in train:
        period=row['period']
        counts[period]=counts.get(period,0)+1
        for path,val in gates(model,samples.batch(row)).items():
            avg=val.double().mean((0,1))
            roads[path]=roads.get(path,0)+avg
            periods[period,path]=periods.get((period,path),0)+avg.mean(0)
    return {path:(val/60).float() for path,val in roads.items()}, {key:(val/counts[key[0]]).float() for key,val in periods.items()}


def interventions(run,model,samples,job,rows,layers):
    roads,periods=calibration(model,samples,rows)
    lookup={row['key']:row for row in deep(rows)}
    donor_cache={}
    for row,family,target,donor in cases(job,rows):
        if family=='native':
            batch=samples.batch(row)
            native,standard=replay(model,batch)
            plain=outputs(model,batch)
            qc=[compare(native[key],plain[key],key) for key in ('raw_pred','final_pred')]
            result,cap=native,standard
            native_attention=attention(cap,-1)
            native_physical=physical(run,native)
        else:
            selected = set(roads) if target=='all' else ({'q','k'} if target=='qk' else {target})
            if donor and donor not in donor_cache:
                donor_cache[donor]=gates(model,samples.batch(lookup[donor]))
            donor_gate=donor_cache.get(donor,{})
            replacement={}
            for path in selected:
                if donor:
                    value=donor_gate[path]
                elif family=='identity':
                    value=torch.ones(())
                elif family=='global_mean':
                    value=roads[path].mean(0)
                elif family=='road_mean':
                    value=roads[path]
                elif family=='time_mean':
                    value=periods[row['period'],path]
                else:
                    raise ValueError(family)
                replacement[path]=value.to(run.device)
            result,cap=replay(model,batch,replacement)
        measures={}
        for key in ('q_pre_norm','k_pre_norm','q','k','value_latent','aggregated_latent','per_head_output_96','spatial_output_96'):
            measures[key]=float((cap[key]-standard[key]).norm())
            base_norm=float(standard[key].norm())
            measures[key+'_relative']=measures[key]/base_norm if base_norm else None
        for path,gate in cap['gates_by_path'].items():
            delta=gate-standard['gates_by_path'][path]
            measures['gate_'+path]=dict(common=float(delta.mean(-1).abs().mean()),direction=float(delta.std(-1,unbiased=False).mean()))
        changed=native_attention if family=='native' else attention(cap,-1)
        for index,label in enumerate(('logits','attention')):
            measures[label]=float((changed[index]-native_attention[index]).norm())
            measures[label+'_reference_norm']=float(native_attention[index].norm())
        predictions=physical(run,result)
        differences={role:np.abs(pred-native_physical[role]).mean((0,1)).tolist() for role,pred in predictions.items()}
        groups=group_metrics(predictions,batch['y_raw'].cpu().numpy().reshape(-1,1406,4), batch['x_raw'][:,-1,:,:4].cpu().numpy(),np.array([row['target_slot']]),layers)
        yield '/'.join((row['key'],family,target,donor)),dict(window=row['key'],family=family,target=target,donor=donor, groups=groups,delta=differences,chain=measures,replay_qc=qc)
