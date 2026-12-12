"""Restartable, dependency-bound CPU statistics. Each writer owns one shard."""
import csv
from collections import defaultdict
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np

from .comparisons import compare_attention,compare_basis,gradient_pairs,pairs,temporal_geometry,transition_rows,weight_geometry
from .contracts import file_digest,read,representative,require,sha,windows,write
from .gradient_groups import group_pairs


def plan(tasks,jobs,external,bindings):
    result={}
    method=sha({name:file_digest(Path(__file__).with_name(name+'.py')) for name in ('derived','comparisons','gradient_groups','science','contracts','report')})
    def add(kind,first,second,stage,tier):
        models=[first] if second is None else [first,second]
        deps=[job['task_id']+'_'+stage for job in models]
        if not all(dep in tasks for dep in deps):
            return
        key='_'.join([kind,*[job['task_id'] for job in models]])
        identity=sha([key,method,[tasks[dep]['identity'] for dep in deps]])
        result[key]=dict(job=first,second=second,stage='derived',operation=kind,parent_stage=stage,tier=tier,dependencies=deps,
                         parents=[tasks[dep]['output'] for dep in deps],layers=bindings[first['frequency']]['layer'] if kind=='negative' else [],
                         resource_kind='cpu',identity=identity,output=str(external/'derived'/key/identity))
    for job in jobs:
        add('gradient',job,None,'gradients','medium')
        add('gate',job,None,'interventions','light')
        add('periods',job,None,'description','light')
        add('attention_delta',job,None,'representatives','medium')
    for left,right,kind in pairs(jobs):
        if kind in ('vs_E','D-S'):
            for operation,stage,tier in [('geometry','description','heavy'),('attention','representatives','heavy'),('negative','full','medium')]:
                add(operation,left,right,stage,tier)
    return result


def compute(task,destination,tables):
    job=task['job']
    first=job['task_id']
    rows=windows()[job['frequency']]
    stage=task['parent_stage']
    operation=task['operation']
    root=Path(task['parents'][0])
    if operation=='gate':
        from .science import gate_effects
        gate_effects(job,root,rows,tables)
        return
    if operation=='gradient':
        groups=defaultdict(list)
        for row in group_pairs(root,rows,read(root/'gradient_layout.json')):
            tables.row('gradient_pairwise_by_group',model=first,frequency=job['frequency'],variant=job['variant_id'],**row)
            key=tuple(row[name] for name in ('split','group','relation','objectives'))
            groups[key].append(row['cosine'])
            if row['group']=='spatial':
                tables.row('gradient_pairwise',model=first,**row)
        for (split,group,relation,objectives),values in sorted(groups.items()):
            valid=np.asarray([value for value in values if value is not None])
            tables.row('gradient_conflict_summary',model=first,frequency=job['frequency'],variant=job['variant_id'],split=split,group=group,
                       relation=relation,objectives=objectives,total=len(values),valid=len(valid),zero=len(values)-len(valid),
                       mean=valid.mean() if len(valid) else None,median=np.median(valid) if len(valid) else None,
                       quantiles=np.quantile(valid,[.1,.9]).tolist() if len(valid) else [],conflict_rate=(valid<0).mean() if len(valid) else None)
        return
    if operation=='periods':
        for row in temporal_geometry(root,rows):
            tables.row('subspace_periods',model=first,**row)
        return
    if operation=='attention_delta':
        for split in ('validation','test'):
            selected={row['period']:row['key'] for row in representative(rows) if row['split']==split}
            with np.load(root/(sha(selected['evening'])+'.npz')) as evening,np.load(root/(sha(selected['morning'])+'.npz')) as morning:
                np.savez_compressed(destination/(first+'_'+split+'_attention_delta.npz'),delta=evening['attention']-morning['attention'])
        return
    second=task['second']['task_id']
    roots={(key,stage):Path(path) for key,path in zip((first,second),task['parents'])}
    if all((key,'description') in roots for key in (first,second)):
        for row in weight_geometry(roots[first,'description'],roots[second,'description']):
            tables.row('subspace_weights',candidate=first,reference=second,**row)
    if all((key,'full') in roots for key in (first,second)):
        for row in transition_rows(roots[first,'full'],roots[second,'full'],np.array(task['layers'])):
            tables.row('negative_transition_metrics',candidate=first,reference=second,**row)
    for row in representative(rows):
        filename=sha(row['key'])+'.npz'
        if all((key,'representatives') in roots for key in (first,second)):
            with np.load(roots[first,'representatives']/filename) as a,np.load(roots[second,'representatives']/filename) as b:
                for detail in compare_attention(a['attention'],b['attention'],a['top100'],b['top100']):
                    tables.row('attention_paired',candidate=first,reference=second,key=row['key'],**detail)
                for name in ('logits','q_pre_norm','k_pre_norm','q','k','per_head_output','spatial_output'):
                    av,bv=a[name],b[name]; norm=np.linalg.norm(bv)
                    tables.row('activation_paired',candidate=first,reference=second,key=row['key'],tensor=name,
                               relative_frobenius=float(np.linalg.norm(av-bv)/norm) if norm else None)
        if all((key,'description') in roots for key in (first,second)):
            with np.load(roots[first,'description']/filename) as a,np.load(roots[second,'description']/filename) as b:
                for name in sorted(set(a.files)&set(b.files)):
                    if a[name].shape[0]==b[name].shape[0] and name.split('.')[0] not in ('value_latent','aggregated_latent'):
                        for width in (8,16,24):
                            tables.row('subspace_summary',candidate=first,reference=second,key=row['key'],tensor=name,width=width,
                                       **compare_basis(a[name][:,:width],b[name][:,:width]))

def verify_derived(task):
    root=Path(task['output'])
    receipt=read(root/'receipt.json')
    require(receipt['identity']==task['identity'] and receipt['parents']==[file_digest(Path(parent)/'receipt.json') for parent in task['parents']], 'stale derived shard')
    names={'gradient':['gradient_pairwise','gradient_pairwise_by_group','gradient_conflict_summary'],'periods':['subspace_periods'],
           'negative':['negative_transition_metrics'],'attention':['attention_paired','activation_paired'],'geometry':['subspace_summary','subspace_weights']}
    names['gate']=['gate_effect_detail','gate_effect_summary']
    if task['job']['scope'] in ('QK','QKVO'):
        names['gate'].append('gate_nonadditivity')
    expected={name+'.csv' for name in names.get(task['operation'],[])}
    if task['operation']=='attention_delta':
        expected={task['job']['task_id']+'_'+split+'_attention_delta.npz' for split in ('validation','test')}
    require(expected==set(receipt['files']), 'derived outputs missing')
    require(all((root/name).stat().st_size==size>0 and file_digest(root/name)==digest for name,(size,digest) in receipt['files'].items()),'derived content changed')
    return receipt


def execute_derived(task):
    from .report import Tables
    root=Path(task['output'])
    if root.exists():
        try:
            return verify_derived(task)
        except Exception as exc:
            old=root.with_name(root.name+'.quarantine.'+str(time.time_ns()))
            os.rename(root,old)
            write(old/'quarantine.json',dict(reason=str(exc),files={file.name:file_digest(file) for file in old.iterdir() if file.is_file()}))
    root.parent.mkdir(exist_ok=True,parents=True)
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        dest=Path(tmp)/'output'
        dest.mkdir()
        tables=Tables(dest)
        try:
            compute(task,dest,tables)
        finally:
            tables.close()
        write(dest/'receipt.json',dict(identity=task['identity'],parents=[file_digest(Path(path)/'receipt.json') for path in task['parents']],
              files={file.name:[file.stat().st_size,file_digest(file)] for file in dest.iterdir()},wall_seconds=time.monotonic()-started,
              threads=int(os.environ['MSTT_NUM_THREADS']),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_reserved=None))
        verify_derived(dict(task,output=str(dest)))
        os.rename(dest,root)


def merge_derived(audit,tables,gap,roots):
    for key,task in sorted(audit.get('tasks',{}).items()):
        if task['stage']!='derived':
            continue
        try:
            models=[task['job']] if task['second'] is None else [task['job'],task['second']]
            require(all((job['task_id'],task['parent_stage']) in roots for job in models),'missing accepted parent')
            receipt=verify_derived(task)
        except Exception as exc:
            gap(task['job']['task_id'],task['operation'],str(exc),[key])
            continue
        for name in sorted(receipt['files']):
            if name.endswith('.csv'):
                with (Path(task['output'])/name).open(encoding='utf8',newline='') as stream:
                    for row in csv.DictReader(stream):
                        tables.row(Path(name).stem,**row)
        tables.row('runtime_costs',model=task['job']['task_id'],stage=task['operation'],seconds=receipt['wall_seconds'],gpu_hours=None,
                   peak_rss_kib=receipt['peak_rss_kib'],allocated=None,reserved=None)
