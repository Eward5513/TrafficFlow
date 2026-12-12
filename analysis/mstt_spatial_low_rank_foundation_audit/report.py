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
    for name,columns in [('model_comparison_summary',['frequency','mode','scope','rank','model','mean','delta_E','delta_S']),
                         ('mechanism_verdicts',['frequency','model','validation_delta','test_delta','status'])]:
        path=directory/(name+'.csv')
        if path.exists():
            frame=pd.read_csv(path)
            if name=='model_comparison_summary':
                frame=frame[(frame.split=='validation') & (frame.role=='final') & (frame.state=='inflow')]
            lines.append(name+'：\n\n```\n'+frame[columns].to_string(index=False)+'\n```')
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


def report(ops,external,manifest,audit=None):
    from contextlib import ExitStack
    from threadpoolctl import threadpool_limits
    from MSTT.run_temporal_mix_e_stage2 import lock
    from .leases import budget
    count=min(4,budget())
    before=os.sched_getaffinity(0)
    with ExitStack() as leases:
        cores=[]
        for core in sorted(before)[:budget()]:
            try:
                leases.enter_context(lock(ops.parent/'cpu_leases'/f'cpu_{core}.lock'))
            except BlockingIOError:
                continue
            cores.append(core)
            if len(cores)==count:
                break
        if not cores:
            raise RuntimeError('no CPU lease for report merge; retry --report-only')
        os.sched_setaffinity(0,cores)
        try:
            with threadpool_limits(limits=len(cores)):
                return merge_report(ops,external,manifest,audit)
        finally:
            os.sched_setaffinity(0,before)


def merge_report(ops,external,manifest,audit=None):
    from data_root import code_root
    from MSTT.run_spatial_lowrank72 import source_hash

    if audit is None:
        audit=read(ops/'audit_manifest.json',{'tasks':{},'models':{}})
    audit_state=read(ops/'auditing.json',{}); train_state=read(ops/'training.json',{})
    samples=windows(); jobs=manifest['jobs']; inventory=audit['models']
    locations=read(ops/'resolved_locations.json',{})
    jobs=[dict(job,directory=locations.get(job['task_id'],job['directory'])) for job in jobs]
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
    from .science import dynamics,model_summary
    efficiency={}
    decision=validation(jobs,inventory)
    write(destination/'validation_decision.json',decision)
    for job in jobs:
        model=job['task_id']; freq=job['frequency']; folder=Path(job['directory']); rows=samples[freq]
        info=inventory.get(model,{})
        status=train_state.get(model,{})
        if info.get('auditable'):
            gap(model,'training_monitoring',info['reason'],['training_evidence'])
        tables.row('training_status',model=model,run_id=job['run_id'],status=status.get('status','HISTORICAL' if job['mode']=='E' else 'PENDING'),attempts=status.get('attempts',[]))
        for attempt in status.get('attempts',[]):
            if 'finished' in attempt:
                seconds=attempt['finished']-attempt['started']
                tables.row('runtime_costs',model=model,stage='training_native_finalize_publish',seconds=seconds,gpu_hours=seconds/3600,peak_rss_kib=None,allocated=None,reserved=None)
        if info.get('status')=='COMPLETE':
            for row in read(folder/'training_history.json',[]):
                tables.row('training_metrics',model=model,epoch=row['epoch'],selection=row['selection_value'],objective=row['val_objective_loss'],
                           online_train_inflow_mae=row.get('train_inflow_mae_online'),eval_validation_inflow_mae=row.get('val_inflow_mae'),
                           wall_seconds=row.get('epoch_total_seconds'),learning_rate=row.get('learning_rate'),grad_norm_max=row.get('grad_norm_max'))
            dynamics(folder,model,tables)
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
            tables.row('runtime_costs',model=model,stage=stage,seconds=receipt['wall_seconds'],gpu_hours=None if ident.get('resource_kind')=='cpu' else receipt['wall_seconds']/3600,peak_rss_kib=receipt['peak_rss_kib'],allocated=receipt['peak_allocated'],reserved=receipt['peak_reserved'])
            if stage=='full':
                invalid=[]
                recon=defaultdict(list)
                for item in read_rows(root):
                    split,seed=item['key'].split('/')
                    values=item['values']
                    for entry in values['reconciliation']:
                        context=dict(model=model,frequency=freq,split=split,seed=seed,source='archive' if values['archive_reused'] else 'replay',
                                     sample_count=values['count'],state_elements=values['count']*1406)
                        tables.row('native_metric_reconciliation',**context,**entry)
                        recon[split,entry['metric']].append(entry)
                        if entry['status']=='failed':
                            invalid.append(item['key']+'/'+entry['metric'])
                for (split,metric),items in sorted(recon.items()):
                    tables.row('native_metric_reconciliation_summary',model=model,split=split,metric=metric,seeds=len(items),
                               passed=sum(item['status']=='ok' for item in items),not_recorded=sum(item['status']=='not_recorded' for item in items),
                               mean_delta=np.mean([item['delta'] for item in items]) if all(item['delta'] is not None for item in items) else None)
                if invalid:
                    gap(model,stage,'native metric mismatch',invalid,'FAILED')
                    del roots[model,stage]
                    counts[stage]-=len(keys)
                    continue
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
                            physics[model,split][group['date'],seed,group['layer'],group['role'],state,group['period']]=(detail['negative_rate'],group['conservation_abs'],detail['bound_gap'],detail['mae'],detail['count'])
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
                        tables.row('spectra_summary',model=model,key=key,tensor=tensor,effective=detail.get('effective'),stable=detail.get('stable'),numeric_rank=detail['numeric_rank'],r95=detail.get('r95'),detail=detail)
                    for path,probes in val['conditional'].items():
                        for probe,heads in zip(binding[freq]['probe'],probes):
                            for head,spectrum in enumerate(heads):
                                tables.row('conditional_spectra',model=model,key=key,path=path,road_index=probe,head=head,spectrum=spectrum)
                    for head,entropy in enumerate(val['attention']['entropy']):
                        tables.row('attention_summary',model=model,key=key,head=head,entropy=entropy,top10=val['attention']['top10'][head],top50=val['attention']['top50'][head],top100=val['attention']['top100'][head],self_weight=val['attention']['self_weight'][head])
                    for path,heads in val['gates'].items():
                        for head,detail in heads.items():
                            gated.setdefault(key,{})[path,head]=np.array(detail['probe_gates'])
                            tables.row('gate_observation_bins',model=model,frequency=freq,key=key,path=path,head=head,
                                       edges=binding[freq]['observation_bins'],bins=detail['bins'],probe_road_variance=detail['road_variance'])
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
                    if key=='batch1':
                        efficiency[model]={field:val.get(field) for field in ('median','total_parameters','allocated','windows_per_second')}
                    tables.row('efficiency',model=model,batch=key,status=val['status'],median=val.get('median'),p90=val.get('p90'),total_parameters=val.get('total_parameters'),uuid=val['uuid'],measurements=val)
            if stage=='gradients':
                shutil.copyfile(root/'gradient_layout.json',destination/(model+'_gradient_layout.json'))
            if stage=='description':
                for item in gate_variation(gated):
                    tables.row('gate_variation',model=model,**item)
                for split in ('train','validation','test'):
                    selected=[item for key,item in gated.items() if key.split('|')[1]==split]
                    for path,head in sorted(selected[0] if selected else {}):
                        values=np.stack([item[path,head] for item in selected])
                        tables.row('gate_variance_components',model=model,split=split,path=path,head=head,windows=len(values),
                                   roads=values.shape[1],within_road=values.var(0).mean(),between_road=values.mean(0).var(0).mean(),
                                   common_scale=values.mean(-1).var(),direction=(values-values.mean(-1,keepdims=True)).var())
                tables.row('parameter_spectra',model=model,detail=read(root/'weight_spectra.json'))
    model_summary(jobs,metrics,decision,tables,efficiency,physics)
    for left,right,kind in pairs(jobs):
        first,second=left['task_id'],right['task_id'];freq=left['frequency']
        for split in ('validation','test'):
            for role in ('raw','final'):
                for state in STATE:
                    a,b=(metrics.get((key,split,role,state)) for key in (first,second))
                    if a and b:
                        result=paired(a,b)
                        relative=result['relative_delta']
                        if kind in ('rank','scope'):
                            tables.row('rank_effect_summary',frequency=freq,comparison=kind,mode=left['mode'],candidate=first,reference=second,
                                       candidate_rank=left['rank'],reference_rank=right['rank'],candidate_scope=left['scope'],reference_scope=right['scope'],
                                       split=split,role=role,state=state,**result)
                        tables.row('paired_comparisons',candidate=first,reference=second,comparison=kind,split=split,role=role,state=state,
                                   strict_compatible=None if relative is None else relative<=(.01 if (role,state)==('final','inflow') else .02),
                                   loose_compatible=None if relative is None else relative<=.02,**result)
        if kind not in ('vs_E','D-S'):
            continue
        for split in ('validation','test'):
            actual,base=physics[first,split],physics[second,split]
            worst={}
            for key in sorted(actual.keys() & base.keys()):
                date,seed,layer,role,state,period=key
                for idx,metric in enumerate(('negative_rate','conservation_abs','bound_gap','mae')):
                    group=(seed,layer,role,state,period,metric)
                    delta=actual[key][idx]-base[key][idx]
                    if group not in worst or delta>worst[group]['delta']:
                        limit=(1e-4 if idx==0 else max(.001,.02*base[key][idx]) if idx==1 else
                               base[key][idx]*(.01 if (role,state)==('final','inflow') else .02) if idx==3 else None)
                        worst[group]=dict(date=date,candidate_value=actual[key][idx],reference_value=base[key][idx],delta=delta,
                                          count=actual[key][4],limit=limit,exceeds=None if limit is None else delta>limit)
                if period!='all':
                    continue
                negative=actual[key][0]-base[key][0];residual=actual[key][1]-base[key][1]
                tables.row('physical_compatibility',candidate=first,reference=second,split=split,date=date,seed=seed,layer=layer,role=role,state=state,
                           negative_delta=negative,negative_compatible=negative<=1e-4,conservation_delta=residual,conservation_reference=base[key][1],
                           conservation_relative=residual/base[key][1] if base[key][1] else None,conservation_compatible=residual<=max(.001,.02*base[key][1]))
            for (seed,layer,role,state,period,metric),detail in sorted(worst.items()):
                tables.row('physical_worst_cases',candidate=first,reference=second,split=split,seed=seed,layer=layer,role=role,state=state,period=period,metric=metric,**detail)
    from .derived import merge_derived
    merge_derived(audit,tables,gap,roots)
    for key,task in audit['tasks'].items():
        path=Path(task['output'])
        receipt=read(path/'receipt.json',{})
        if receipt:
            index[key]=dict(status='external_raw',uri=str(path),receipt_sha256=file_digest(path/'receipt.json'),
                            scientific_identity=task['identity'],files=receipt['files'],sizes=receipt.get('sizes'),schema=task['stage'])
    for stream,_ in tables.handles.values():
        stream.flush()
    from .science import conclusion_tables
    conclusion_tables(destination,tables,jobs)
    tables.close()
    if not missing:
        (destination/'missing_or_failed_items.csv').write_text('model,stage,key,status,reason\n',encoding='utf-8')
    write_plots(destination)
    status='COMPLETE' if not missing else ('PARTIAL' if roots else 'FAILED' if any(row['status']=='FAILED' for row in missing) else 'BLOCKED')
    write(destination/'coverage.json',dict(status=status,completed_keys=dict(counts),missing=missing,
          expected={stage:sum(len(expected(stage,job,samples[job['frequency']])) for job in jobs if stage in applicable(job)) for stage in STAGES}))
    write(destination/'qc_summary.json',dict(status=status,verified_shards=len(roots),failed=[row for row in missing if row['status']=='FAILED']))
    write(destination/'artifact_index.json',dict(shards=index,tables={name:dict(rows=count,sha256=file_digest(destination/(name+'.csv'))) for name,count in tables.counts.items()}))
    for name in ('experiment_manifest','audit_manifest','baseline_identity','environment_receipt','init_pairing_qc','gate_donors'):
        if (ops/(name+'.json')).is_file():
            shutil.copyfile(ops/(name+'.json'),destination/(name+'.json'))
    write(destination/'audit_manifest.json',audit)
    text=[f"# GPU1 空间低秩实验 — {status}",f"运行：{manifest['campaign_id']}；验收通过的科学记录：{dict(counts)}。",
          '以 validation 冻结候选，测试集不参与选择。精度及五个观测种子离散度见 model_comparison_summary，秩/路径对照见 rank_effect_summary。',
          'gate_effect_summary 分层报告替换相对 native 的误差；gate_effect_detail 提供对应日期、方向门与输出变化。identity 有差异不能单独证明输入适配。',
          'gradient_conflict_summary 仅在同模型同坐标配对。tangent_retention 是静态环境梯度；动态门不对应全体样本共享的有效矩阵。',
          '参数谱与条件谱不同于激活能量分布。physical_worst_cases 给出最差日期而非全局平均。效率请结合实际 backend、线程数和显存解读。',
          f"Missing model/stage dependencies: {len(missing)}. See coverage.json for individual gaps.",
          'Validation-only candidates (manifest-order tie break): '+str(decision['candidates']),
          'Positive paired error deltas mean worse. Date-cluster intervals describe four validation or five test dates, not independent training replicates.',
          'r16 is primary; r8 stresses compression. r24 preserves the dense head rank limit. All comparisons use one training seed.',
          'Gate interventions diagnose a frozen function; they are not ConstantGate retraining. Inspect post-normalization and prediction changes, not gate variance alone.',
          'Completion describes identity and coverage, not evidence of improvement.',*findings(destination),f'Full reproducible tables and shard index: {destination}']
    (destination/'REPORT.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    small=code_root()/'analysis'/PACKAGE/'report/gpu1'/manifest['campaign_id']
    revision=small/'revisions'/version
    from .export import export
    export(destination,revision)
    if (revision/'REPORT.md').exists():
        with tempfile.NamedTemporaryFile(dir=small,delete=False) as temp:
            temp.write((revision/'REPORT.md').read_bytes())
        os.replace(temp.name,small/'REPORT.md')
    write(small/'LATEST.json',dict(status=status,revision=version,index=f'revisions/{version}/report_export_manifest.json',external=str(destination)))
    print(status,destination,flush=True)
    return 0 if status=='COMPLETE' else 2
