"""Descriptive evidence for one model seed. Paired error deltas are candidate minus reference."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from .contracts import RULES,STATE,read,require
from .stages import read_rows


def gate_effects(job,root,rows,tables):
    lookup={row['key']:row for row in rows}
    native={}
    grouped=defaultdict(list)
    effects=defaultdict(dict)
    for record in read_rows(root):
        val=record['values']
        window=val['window']
        sample=lookup[window]
        for group in val['groups']:
            if group['period']!='all':
                continue
            for state,detail in group['states'].items():
                role=group['role']
                layer=group['layer']
                key=(window,role,layer,state)
                values={name:detail[name] for name in ('mae','negative_rate','negative_mean','negatives','bound_gap')}
                values['conservation_abs']=group['conservation_abs']
                if val['family']=='native':
                    require(key not in native,'duplicate native gate denominator')
                    native[key]=values
                    continue
                ref=native[key]
                context=dict(model=job['task_id'],frequency=job['frequency'],scope=job['scope'],rank=job['rank'],variant_id=job['variant_id'],
                             split=sample['split'],role=role,layer=layer,state=state,family=val['family'],target=val['target'],
                             target_period=sample['period'],donor_period=lookup[val['donor']]['period'] if val['donor'] else '')
                delta=values['mae']-ref['mae']
                tables.row('gate_effect_detail',**context,window=window,date=sample['date'],donor=val['donor'],elements=detail['count'],
                           native_mae=ref['mae'],intervened_mae=values['mae'],absolute_delta=delta,relative_delta=delta/ref['mae'] if ref['mae'] else None,
                           physical_delta={field:values[field]-ref[field] for field in values if field!='mae'},chain=val['chain'])
                grouped[tuple(context.items())].append((sample['date'],delta,ref['mae'],detail['count']))
                if job['scope'] in ('QK','QKVO'):
                    effects[window,val['family'],val['donor'],state,role,layer][val['target']]=delta
    for (window,family,donor,state,role,layer),values in sorted(effects.items()):
        partitions=[('q','k')] if job['scope']=='QK' else [('q','k','vo'),('qk','vo')]
        for components in partitions:
            tables.row('gate_nonadditivity',model=job['task_id'],window=window,family=family,donor=donor,state=state,role=role,layer=layer,
                       parts='+'.join(components),all_delta=values['all'],nonadditive=values['all']-sum(values[path] for path in components))
    for fields,values in sorted(grouped.items()):
        dates=sorted({item[0] for item in values})
        sums=np.array([[sum(delta*count for date,delta,base,count in values if date==day),
                        sum(base*count for date,delta,base,count in values if date==day),
                        sum(count for date,delta,base,count in values if date==day)] for day in dates])
        daily=sums[:,0]/sums[:,2]
        indices=np.random.default_rng(RULES['seed']).integers(len(dates),size=(RULES['bootstrap'],len(dates)))
        tables.row('gate_effect_summary',**dict(fields),windows=len(values),dates=len(dates),elements=int(sums[:,2].sum()),
                   native_mae=sums[:,1].sum()/sums[:,2].sum(),absolute_delta=sums[:,0].sum()/sums[:,2].sum(),
                   relative_delta=sums[:,0].sum()/sums[:,1].sum() if sums[:,1].sum() else None,
                   date_equal_delta=daily.mean(),worst_date=dates[np.argmax(daily)],worse_fraction=np.mean([item[1]>0 for item in values]),
                   daily_relative={day:delta/ref if ref else None for day,(delta,ref,_) in zip(dates,sums)},
                   cluster_ci=np.quantile(daily[indices].mean(1),[.025,.975]).tolist())


def dynamics(folder,model,tables):
    for name in ('steps.jsonl','update_samples.csv','update_modules.csv','moment_lags.csv'):
        source=folder/'monitoring'/name
        if source.exists():
            with source.open(encoding='utf8',newline='') as stream:
                for row in (map(json.loads,stream) if source.suffix=='.jsonl' else csv.DictReader(stream)):
                    tables.row('training_dynamics',model=model,source=name,epoch=row.get('epoch'),evidence=row)
        else:
            tables.row('training_dynamics',model=model,source=name,epoch=None,evidence='not_recorded')
    for path in sorted((folder/'monitoring/spatial_lr').glob('epoch_*.json')):
        for row in read(path):
            measures={key:value for key,value in row['measures'].items() if not isinstance(value,list)}
            tables.row('training_dynamics',model=model,source=path.name,epoch=int(path.stem.split('_')[1]),evidence=dict(window=row['window'],**measures))


def conclusion_tables(directory,tables,jobs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    lookup={job['task_id']:job for job in jobs}
    path=directory/'gate_effect_summary.csv'
    if path.is_file():
        grouped=defaultdict(dict)
        with path.open(encoding='utf8',newline='') as stream:
            for row in csv.DictReader(stream):
                if (row['role'],row['layer'],row['state'])!=('final','all','inflow'):
                    continue
                key=tuple(row[name] for name in ('model','family','target','target_period','donor_period'))
                grouped[key][row['split']]=float(row['absolute_delta'])
        for (model,family,target,period,donor),splits in sorted(grouped.items()):
            vals=list(splits.values())
            status='缺依赖' if len(vals)!=2 else '支持' if min(vals)>0 else '不支持' if max(vals)<=0 else '证据不足'
            job=lookup[model]
            fields={name:job[name] for name in ('frequency','scope','rank','mode')}
            tables.row('mechanism_verdicts',model=model,**fields,hypothesis=f'native 优于 {family}/{target}/{period}/{donor}',
                       validation_delta=splits.get('validation'),test_delta=splits.get('test'),status=status,
                       evidence='gate_effect_summary: 替换减 native，冻结模型功能对照')
    path=directory/'model_comparison_summary.csv'
    if path.is_file():
        frame=pd.read_csv(path)
        frame=frame[(frame.role=='final') & (frame.state=='inflow') & (frame['mode']!='E')]
        for (freq,split),items in frame.groupby(['frequency','split']):
            fig,axis=plt.subplots(figsize=(8,4))
            for (scope,mode),group in items.groupby(['scope','mode']):
                group=group.sort_values('rank')
                axis.plot(group['rank'],group['mean'],marker='o',label=scope+' '+mode)
            axis.set(xlabel='Head rank',ylabel='Final inflow MAE',title=freq+' '+split)
            axis.legend(fontsize=7,ncol=2)
            fig.tight_layout()
            fig.savefig(directory/f'rank_{freq}_{split}.png')
            plt.close(fig)


def model_summary(jobs,metrics,decision,tables,efficiency,physics):
    lookup={(job['frequency'],job['mode'],job['scope'],job['rank']):job['task_id'] for job in jobs}
    def seed_means(model,split,role,state):
        items=metrics.get((model,split,role,state),{})
        if {key[1] for key in items}!=set(map(str,range(42,47))):
            return None
        return np.array([np.average([val[0] for val in group],weights=[val[1] for val in group])
                         for seed in map(str,range(42,47)) for group in [[val for key,val in items.items() if key[1]==seed]]])
    for job in jobs:
        model=job['task_id']
        info={key:job[key] for key in ('frequency','scope','rank','mode')}
        deltas={}
        history=read(Path(job['directory'])/'training_history.json',[])
        best=min(history,key=lambda row:row['selection_value']) if history else {}
        by_loss=min(history,key=lambda row:row['val_objective_loss']) if history else {}
        for split in ('validation','test'):
            for role in ('raw','final'):
                for state in STATE:
                    values=seed_means(model,split,role,state)
                    if values is None:
                        continue
                    result={}
                    for label,ref in [('E',lookup[job['frequency'],'E','dense',24]),('S',lookup.get((job['frequency'],'S',job['scope'],job['rank'])))]:
                        base=seed_means(ref,split,role,state)
                        result['delta_'+label]=None if base is None else float((values-base).mean())
                        result['relative_'+label]=None if base is None or not base.mean() else values.mean()/base.mean()-1
                    tables.row('model_comparison_summary',model=model,**info,split=split,role=role,state=state,mean=values.mean(),
                               observation_seed_std=values.std(ddof=1),best_epoch=best.get('epoch'),validation_selection=best.get('selection_value'),
                               best_by_loss_epoch=by_loss.get('epoch'),best_by_loss_val_inflow=by_loss.get('val_inflow_mae'),
                               online_train_inflow_at_best=best.get('train_inflow_mae_online'),
                               worst_daily_negative_rate=max((val[0] for (_,_,layer,key_role,key_state,period),val in physics[model,split].items()
                                                             if (layer,key_role,key_state,period)==('all',role,state,'all')),default=None),
                               selected_by_validation=decision['candidates'].get(job['frequency']+'/'+job['mode'])==model,efficiency=efficiency.get(model),**result)
                    if role=='final' and state=='inflow':
                        deltas[split]=result
        ref='S' if job['mode']=='D' else 'E'
        values=[deltas.get(split,{}).get('delta_'+ref) for split in ('validation','test')]
        status='缺依赖' if None in values else '支持' if max(values)<0 else '不支持' if min(values)>=0 else '证据不足'
        tables.row('mechanism_verdicts',model=model,**info,hypothesis='两划分 final inflow MAE 均低于 '+ref,validation_delta=values[0],
                   test_delta=values[1],status=status,evidence='model_comparison_summary; 单训练 seed，不作机制因果解释')
