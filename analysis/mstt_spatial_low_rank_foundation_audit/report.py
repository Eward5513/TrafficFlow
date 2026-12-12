"""Streaming CPU report. Never invokes training, CUDA or an audit worker."""

import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .comparisons import compare_attention,compare_basis,gradient_pairs,paired,pairs,transition_rows,gate_variation,temporal_geometry,weight_geometry
from .contracts import FREQ,PACKAGE,RULES,STATE,deep,expected,file_digest,read,representative,sha,windows,write
from .stages import STAGES,applicable,read_rows,verify


class Tables:
    def __init__(self,directory):
        self.directory=directory
        self.handles={};self.counts=defaultdict(int)

    def row(self,name,**row):
        if name not in self.handles:
            stream=(self.directory/(name+'.csv')).open('w',encoding='utf-8',newline='')
            writer=csv.DictWriter(stream,fieldnames=list(row))
            writer.writeheader()
            self.handles[name]=stream,writer
        self.handles[name][1].writerow({key:json.dumps(value,separators=(',',':')) if isinstance(value,(list,dict)) else value for key,value in row.items()})
        self.counts[name]+=1

    def close(self):
        for stream,_ in self.handles.values():
            stream.close()


def validation(jobs,inventory):
    ranking={}; values={}
    for job in jobs:
        key=job['task_id']
        if inventory.get(key,{}).get('status')!='COMPLETE':
            values[key]=None
            continue
        rows=read(Path(job['directory'])/'training_history.json')
        score=min(float(row['val_inflow_mae']) for row in rows)
        values[key]=score
        group=job['frequency']+'/'+job['mode']
        if job['mode']!='E' and (group not in ranking or score<values[ranking[group]]):
            ranking[group]=key
    return dict(metric=RULES['selection'],tie_break='manifest order',values=values,candidates=ranking,decision_sha256=sha([ranking,values,RULES]))


def findings(directory):
    import pandas as pd

    lines=[]
    path=directory/'paired_comparisons.csv'
    if path.exists():
        table=pd.read_csv(path)
        selection=table[(table.role=='final') & (table.state=='inflow')]
        for (split,kind),rows in selection.groupby(['split','comparison']):
            worst=rows.loc[rows.absolute_delta.idxmax()];best=rows.loc[rows.absolute_delta.idxmin()]
            lines.append(f"{split}, {kind}: {int((rows.absolute_delta<0).sum())}/{len(rows)} paired inflow errors decreased. "
                         f"Range {best.absolute_delta:+.5g} ({best.candidate} vs {best.reference}) to {worst.absolute_delta:+.5g} ({worst.candidate} vs {worst.reference}).")
    path=directory/'gate_interventions.csv'
    if path.exists():
        table=pd.read_csv(path);table['window']=table.key.str.split('/').str[0]
        native=table[table.family=='native'].set_index(['model','window']).final_inflow_mae
        changed=table[table.family!='native'].join(native.rename('native'),on=['model','window']).copy()
        changed['delta']=changed.final_inflow_mae-changed.native
        for family,rows in changed.groupby('family'):
            lines.append(f'{family}: mean intervened-minus-native projected inflow MAE {rows.delta.mean():+.5g} over {len(rows)} matched scores (heterogeneous scopes; see strata).')
    path=directory/'tangent_retention.csv'
    if path.exists():
        table=pd.read_csv(path)
        for route,rows in table.groupby('path'):
            lines.append(f'{route}: median ambient tangent retention {rows.retention.median():.4g}, {rows.retention.notna().sum()} nonzero-gradient head/objective observations.')
    return lines


def write_plots(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    definitions=[('paired_comparisons','comparison','date_equal_mean_delta','D-S paired differences'),('gate_interventions','family','final_inflow_mae','Gate replacements'),
                 ('physical_metrics','layer','negative_rate','Negative fraction'),('spectra_summary','tensor','effective','Energy entropy rank'),
                 ('tangent_retention','path','retention','Tangent retention'),('attention_summary','head','entropy','Head differences'),
                 ('full_metrics','rank','mae','Rank curves'),('physical_metrics','layer','conservation_abs','Conservation')]
    for table,group,metric,title in definitions:
        path=directory/(table+'.csv')
        if not path.exists():
            continue
        sums=defaultdict(float);counts=defaultdict(int)
        for frame in pd.read_csv(path,chunksize=50000):
            if metric not in frame:
                continue
            if 'state' in frame and table in ('full_metrics','paired_comparisons'):
                frame=frame[(frame.state=='inflow') & (frame.role=='final')]
            if table=='spectra_summary':
                frame[group]=frame[group].str.split('.').str[0]
            for label,items in frame.groupby(group)[metric]:
                sums[label]+=items.sum();counts[label]+=items.count()
        if sums:
            fig,axis=plt.subplots(figsize=(8,4)); labels=[label for label in sums if counts[label]]
            axis.bar([str(key) for key in labels],[sums[key]/counts[key] for key in labels]);axis.tick_params(axis='x',rotation=30)
            axis.set(title=title,ylabel='Descriptive mean: '+metric);fig.tight_layout();fig.savefig(directory/(metric+'.png'));plt.close(fig)
    if all((directory/file).exists() for file in ('efficiency.csv','full_metrics.csv')):
        speed=pd.read_csv(directory/'efficiency.csv');errors=pd.read_csv(directory/'full_metrics.csv')
        errors=errors[(errors.state=='inflow')&(errors.role=='final')&(errors.split=='test')].groupby('model').mae.mean()
        frame=speed[speed.batch=='batch1'].join(errors,on='model').dropna(subset=['mae','median'])
        fig,axes=plt.subplots(1,2,figsize=(8,4))
        for axis,cost in zip(axes,('median','total_parameters')):
            axis.scatter(frame[cost],frame.mae);axis.set(xlabel=cost,ylabel='test final inflow MAE')
        fig.tight_layout();fig.savefig(directory/'error_cost.png');plt.close(fig)


def report(ops,external,manifest):
    from data_root import code_root
    from MSTT.run_spatial_lowrank72 import source_hash

    audit=read(ops/'audit_manifest.json',{'tasks':{},'models':{}})
    audit_state=read(ops/'auditing.json',{}); train_state=read(ops/'training.json',{})
    samples=windows(); jobs=manifest['jobs']; inventory=audit['models']
    binding={freq:read(ops/'inputs'/(freq+'.json'),{}) for freq in FREQ}
    sources={stage:source_hash(stage) for stage in STAGES}
    external.mkdir(exist_ok=True,parents=True)
    version=str(time.time_ns());destination=external/'reports'/version
    destination.mkdir(parents=True)
    tables=Tables(destination);roots={};missing=[];counts=defaultdict(int);index={};metrics=defaultdict(dict);physics=defaultdict(dict)
    def gap(model,stage,reason,keys,status='BLOCKED'):
        missing.append(dict(model=model,stage=stage,status=status,reason=reason,count=len(keys)))
        for key in keys:
            tables.row('missing_or_failed_items',model=model,stage=stage,key=key,status=status,reason=reason)
    decision=validation(jobs,inventory)
    write(destination/'validation_decision.json',decision)
    for job in jobs:
        model=job['task_id']; freq=job['frequency']; folder=Path(job['directory']); rows=samples[freq]
        info=inventory.get(model,{})
        status=train_state.get(model,{})
        tables.row('training_status',model=model,run_id=job['run_id'],status=status.get('status','HISTORICAL' if job['mode']=='E' else 'PENDING'),attempts=status.get('attempts',[]))
        for attempt in status.get('attempts',[]):
            if 'finished' in attempt:
                seconds=attempt['finished']-attempt['started']
                tables.row('runtime_costs',model=model,stage='training_native_finalize_publish',seconds=seconds,gpu_hours=seconds/3600,peak_rss_kib=None,allocated=None,reserved=None)
        if info.get('status')=='COMPLETE':
            for row in read(folder/'training_history.json',[]):
                tables.row('training_metrics',model=model,epoch=row['epoch'],selection=row['selection_value'],objective=row['val_objective_loss'],wall_seconds=row.get('epoch_total_seconds'),learning_rate=row.get('learning_rate'),grad_norm_max=row.get('grad_norm_max'))
            comparison=read(folder/'checkpoint_comparison.json',{})
            for role in ('best_by_inflow','best_by_loss'):
                tables.row('checkpoint_comparison',model=model,role=role,metrics=comparison.get(role),delta=comparison.get('delta_loss_minus_inflow'))
        current_sha=file_digest(folder/'best_checkpoint.pt') if (folder/'best_checkpoint.pt').is_file() else None
        for stage in STAGES:
            if stage not in applicable(job):
                index[model+'/'+stage]=dict(status='NOT_APPLICABLE',reason='no dynamic router');continue
            keys=expected(stage,job,rows);task=audit['tasks'].get(model+'_'+stage); label=model+'/'+stage
            if not task:
                gap(model,stage,info.get('reason','no eligible training/checkpoint or audit manifest'),keys);continue
            root=Path(task['output']); ident=task['binding']
            if not (root/'receipt.json').is_file():
                rec=audit_state.get(model+'_'+stage,{})
                gap(model,stage,str((rec.get('attempts') or [{}])[-1].get('error',rec.get('status','not executed'))),keys,rec.get('status','BLOCKED'));continue
            try:
                if ident['checkpoint_sha256']!=current_sha or ident['method_source_sha256']!=sources[stage] or ident['data_sha256']!=sha(binding[freq]):
                    raise ValueError('stale checkpoint, data or analysis method')
                receipt=verify(root,ident,keys)
            except Exception as exc:
                gap(model,stage,str(exc),keys,'FAILED');continue
            roots[model,stage]=root;counts[stage]+=len(keys)
            index[label]=dict(status='COMPLETE',uri=str(root),sha256=file_digest(root/'receipt.json'),schema=1,rows=len(keys),identity=ident)
            tables.row('runtime_costs',model=model,stage=stage,seconds=receipt['wall_seconds'],gpu_hours=receipt['wall_seconds']/3600,peak_rss_kib=receipt['peak_rss_kib'],allocated=receipt['peak_allocated'],reserved=receipt['peak_reserved'])
            gated={}
            for record in read_rows(root):
                key=record['key']; val=record['values']
                if stage=='full':
                    split,seed=key.split('/'); totals=defaultdict(list)
                    for group in val['groups']:
                        context={name:group[name] for name in ('date','layer','role','period')}
                        for state,detail in group['states'].items():
                            row=dict(model=model,split=split,seed=seed,state=state,**context,**detail)
                            tables.row('physical_metrics',**row,conservation_signed=group['conservation_signed'],conservation_abs=group['conservation_abs'],conservation_quantiles=group['conservation_quantiles'])
                            if group['period']=='all':
                                physics[model,split][group['date'],seed,group['layer'],group['role'],state]=(detail['negative_rate'],group['conservation_abs'])
                            if group['period']=='all':
                                tables.row('road_layer_metrics',**row)
                                if group['layer']=='all':
                                    tables.row('daily_metrics',**row)
                                    totals[state,group['role']].append(detail)
                                    metrics[model,split,group['role'],state][group['date'],seed]=(detail['mae'],detail['count'])
                    for (state,role),items in totals.items():
                        weights=[item['count'] for item in items];target=sum(item['abs_target_sum'] for item in items);pos=sum(item['positive_count'] for item in items)
                        mae=np.average([item['mae'] for item in items],weights=weights)
                        tables.row('full_metrics',model=model,frequency=freq,rank=job['rank'],split=split,seed=seed,state=state,role=role,count=sum(weights),mae=mae,
                                   rmse=np.sqrt(np.average([item['rmse']**2 for item in items],weights=weights)),wape=100*mae*sum(weights)/target if target else None,
                                   mape=sum((item['mape'] or 0)*item['positive_count'] for item in items)/pos if pos else None)
                elif stage=='description':
                    for tensor,detail in val['spectra'].items():
                        tables.row('spectra_summary',model=model,key=key,tensor=tensor,effective=detail.get('effective'),stable=detail.get('stable'),numeric_rank=detail['numeric_rank'],r95=detail.get('r95'))
                    for head,entropy in enumerate(val['attention']['entropy']):
                        tables.row('attention_summary',model=model,key=key,head=head,entropy=entropy,top10=val['attention']['top10'][head],top50=val['attention']['top50'][head],top100=val['attention']['top100'][head],self_weight=val['attention']['self_weight'][head])
                    for path,heads in val['gates'].items():
                        for head,detail in heads.items():
                            gated.setdefault(key,{})[path,head]=np.array(detail['probe_gates'])
                            tables.row('gate_summary',model=model,key=key,path=path,head=head,mean=detail['mean'],std=detail['std'],direction_std=detail['direction_std'],boundary_fraction=detail['boundary_fraction'],calibration_deviation=detail['mean_abs_from_calibration'])
                elif stage=='interventions':
                    group=next(item for item in val['groups'] if (item['role'],item['layer'],item['period'])==('final','all','all'))
                    tables.row('gate_interventions',model=model,key=key,family=val['family'],target=val['target'],donor=val['donor'],final_inflow_mae=group['states']['inflow']['mae'],delta=val['delta'],chain=val['chain'])
                elif stage=='gradients':
                    tables.row('gradient_summary',model=model,key=key,objective_value=val['value'],gradients=val['gradients'])
                    for path,heads in val['tangent'].items():
                        for head,detail in enumerate(heads):
                            tables.row('tangent_retention',model=model,key=key,path=path,head=head,retention=detail['retention'],numeric_rank=detail['numeric_rank'],detail=detail)
                elif stage=='benchmark':
                    tables.row('efficiency',model=model,batch=key,status=val['status'],median=val.get('median'),p90=val.get('p90'),total_parameters=val.get('total_parameters'),uuid=val['uuid'],measurements=val)
            if stage=='gradients':
                for row in gradient_pairs(root,rows):
                    tables.row('gradient_pairwise',model=model,**row)
            if stage=='description':
                for row in gate_variation(gated):
                    tables.row('gate_variation',model=model,**row)
                for row in temporal_geometry(root,rows):
                    tables.row('subspace_periods',model=model,**row)
            if stage=='representatives':
                for split in ('validation','test'):
                    selected={row['period']:row['key'] for row in representative(rows) if row['split']==split}
                    with np.load(root/(sha(selected['evening'])+'.npz')) as evening,np.load(root/(sha(selected['morning'])+'.npz')) as morning:
                        np.savez_compressed(destination/(model+'_'+split+'_attention_delta.npz'),delta=evening['attention']-morning['attention'])
    for left,right,kind in pairs(jobs):
        first,second=left['task_id'],right['task_id'];freq=left['frequency']
        for split in ('validation','test'):
            for role in ('raw','final'):
                for state in STATE:
                    a,b=(metrics.get((key,split,role,state)) for key in (first,second))
                    if a and b:
                        result=paired(a,b)
                        relative=result['relative_delta']
                        tables.row('paired_comparisons',candidate=first,reference=second,comparison=kind,split=split,role=role,state=state,
                                   strict_compatible=None if relative is None else relative<=(.01 if (role,state)==('final','inflow') else .02),
                                   loose_compatible=None if relative is None else relative<=.02,**result)
        if kind not in ('vs_E','D-S'):
            continue
        for split in ('validation','test'):
            actual,base=physics[first,split],physics[second,split]
            for key in actual.keys() & base.keys():
                date,seed,layer,role,state=key
                negative=actual[key][0]-base[key][0];residual=actual[key][1]-base[key][1]
                tables.row('physical_compatibility',candidate=first,reference=second,split=split,date=date,seed=seed,layer=layer,role=role,state=state,
                           negative_delta=negative,negative_compatible=negative<=1e-4,conservation_delta=residual,conservation_reference=base[key][1],
                           conservation_relative=residual/base[key][1] if base[key][1] else None,conservation_compatible=residual<=max(.001,.02*base[key][1]))
        if all((key,'description') in roots for key in (first,second)):
            for row in weight_geometry(roots[first,'description'],roots[second,'description']):
                tables.row('subspace_weights',candidate=first,reference=second,**row)
        if all((key,'full') in roots for key in (first,second)):
            for row in transition_rows(roots[first,'full'],roots[second,'full'],np.array(binding[freq]['layer'])):
                tables.row('negative_transition_metrics',candidate=first,reference=second,**row)
        for row in representative(samples[freq]):
            filename=sha(row['key'])+'.npz'
            if all((key,'representatives') in roots for key in (first,second)):
                with np.load(roots[first,'representatives']/filename) as a,np.load(roots[second,'representatives']/filename) as b:
                    for detail in compare_attention(a['attention'],b['attention']):
                        tables.row('attention_paired',candidate=first,reference=second,key=row['key'],**detail)
                    for name in ('logits','q_pre_norm','k_pre_norm','q','k','per_head_output','spatial_output'):
                        av,bv=a[name],b[name]; norm=np.linalg.norm(bv)
                        tables.row('activation_paired',candidate=first,reference=second,key=row['key'],tensor=name,
                                   relative_frobenius=float(np.linalg.norm(av-bv)/norm) if norm else None)
            if all((key,'description') in roots for key in (first,second)):
                with np.load(roots[first,'description']/filename) as a,np.load(roots[second,'description']/filename) as b:
                    for name in a.files:
                        if a[name].shape[0]==b[name].shape[0] and name.split('.')[0] not in ('value_latent','aggregated_latent'):
                            tables.row('subspace_summary',candidate=first,reference=second,key=row['key'],tensor=name,**compare_basis(a[name],b[name]))
    tables.close()
    if not missing:
        (destination/'missing_or_failed_items.csv').write_text('model,stage,key,status,reason\n',encoding='utf-8')
    write_plots(destination)
    status='COMPLETE' if not missing else ('PARTIAL' if roots else 'FAILED' if any(row['status']=='FAILED' for row in missing) else 'BLOCKED')
    write(destination/'coverage.json',dict(status=status,completed_keys=dict(counts),missing=missing))
    write(destination/'qc_summary.json',dict(status=status,verified_shards=len(roots),failed=[row for row in missing if row['status']=='FAILED']))
    write(destination/'artifact_index.json',dict(shards=index,tables={name:dict(rows=count,sha256=file_digest(destination/(name+'.csv'))) for name,count in tables.counts.items()}))
    for name in ('experiment_manifest','audit_manifest','baseline_identity','environment_receipt','init_pairing_qc','gate_donors'):
        if (ops/(name+'.json')).is_file():
            shutil.copyfile(ops/(name+'.json'),destination/(name+'.json'))
    text=[f"# GPU1 spatial LR72 — {status}",f"Campaign: {manifest['campaign_id']}. Measured coverage: {dict(counts)}.",
          f"Missing model/stage dependencies: {len(missing)}. See coverage.json for individual gaps.",
          'Validation-only candidates (manifest-order tie break): '+str(decision['candidates']),
          'Positive paired error deltas mean worse. Date-cluster intervals describe four validation or five test dates, not independent training replicates.',
          'r16 is primary; r8 stresses compression. r24 preserves the dense head rank limit. All comparisons use one training seed.',
          'Gate interventions diagnose a frozen function; they are not ConstantGate retraining. Inspect post-normalization and prediction changes, not gate variance alone.',
          'Completion describes identity and coverage, not evidence of improvement.',*findings(destination),f'Full reproducible tables and shard index: {destination}']
    (destination/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    small=code_root()/'analysis'/PACKAGE/'report/gpu1'/manifest['campaign_id']
    revision=small/'revisions'/version
    revision.mkdir(parents=True,exist_ok=False)
    for path in destination.iterdir():
        if path.suffix in ('.md','.json','.png','.csv') and path.stat().st_size<4*1024**2:
            shutil.copyfile(path,revision/path.name)
    write(small/'LATEST.json',dict(status=status,revision=version,report=f'revisions/{version}/REPORT.md',external=str(destination)))
    with tempfile.NamedTemporaryFile(dir=small,delete=False) as temp:
        temp.write((destination/'REPORT.md').read_bytes())
    os.replace(temp.name,small/'REPORT.md')
    print(status,destination,flush=True)
    return 0 if status=='COMPLETE' else 2
