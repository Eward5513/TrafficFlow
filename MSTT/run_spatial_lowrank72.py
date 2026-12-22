"""GPU1 spatial LR72 controller. No import-time dispatch or publication."""

from experiment_archive import evidence
import argparse
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback
import uuid

if __name__=='__main__' and 'LR72_CPUSET' in os.environ:
    os.sched_setaffinity(0,set(map(int,os.environ['LR72_CPUSET'].split(','))))
if __name__=='__main__' and 'LR72_TOKEN' not in os.environ:
    for variable in ('MSTT_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[variable]='1'

from data_root import code_root, new_run_id, runtime_roots, tmp_root, xuancheng26_training_results_3s_root
from task_runtime import scheduler_dir, validate_task_id
from MSTT.run_temporal_mix_e_stage2 import available_root, input_preflight, lock, read, write
from MSTT.run_time_decomposition import query_gpus, start_ticks
from analysis.mstt_spatial_low_rank_foundation_audit.contracts import (
    BASE,CATALOG,FREQ,PACKAGE,PHYSICAL,RATE,RULES,SAMPLES,TASK,config_for,design,donor_map,expected,
    file_digest,immutable,require,sha,windows,
)
from analysis.mstt_spatial_low_rank_foundation_audit.leases import GIB,budget,dispatch


def git(*args):
    return subprocess.check_output(['git','-C',str(code_root()),*args])


@lru_cache(maxsize=None)
def source_hash(stage):
    root=code_root()
    package=root/'analysis'/PACKAGE
    files={root/'data_root.py',root/'task_runtime.py',root/BASE,root/'MSTT/configs/default.json',
           root/SAMPLES/'train_manifest.json',root/SAMPLES/'eval_manifest.json'}
    for directory in ('MSTT/model','MSTT/data','MSTT/utils','reimplementation/common'):
        files.update((root/directory).rglob('*.py'))
    files.update(path for path in (root/'MSTT').glob('*.py') if not path.name.startswith(('run_','plot_','audit_')))
    files.update(root/'MSTT'/name for name in ('run_contract.py','run_temporal_mix_e_stage2.py','run_time_decomposition.py'))
    files.update(package/(name+'.py') for name in ('contracts','replay'))
    if stage!='train':
        files.update(package/(name+'.py') for name in ('geometry','stages','predictions','gradient_groups'))
    return sha({str(path.relative_to(root)):file_digest(evidence(path) if path.parent==root/SAMPLES else path)
                for path in files})


def locations(job):
    from MSTT.config import load_config,validate_config
    from MSTT.train import mstt_locations,resolve_output_root
    from reimplementation.common.data.sampling_seeds import configure_sampling

    cfg=configure_sampling(load_config(Path(job['config'])),model_name='MSTT')
    validate_config(cfg)
    require(cfg.get('physical_definition_version')==PHYSICAL,'wrong physical data')
    cfg['run_id']=job['run_id']
    if job.get('result_rel'):
        cfg['result_rel']=job['result_rel']
    return cfg,mstt_locations(cfg,TASK,RATE,resolve_output_root(cfg))


def check_training_run_ids(jobs):
    owners={}
    require(len(jobs)==72,'expected 72 LR72 training run IDs')
    for job in jobs:
        run_id=validate_task_id(job['run_id'])
        require(run_id==job['run_id'],f"invalid stored run_id for {job['task_id']}")
        require(run_id not in owners,f"duplicate LR72 run_id {run_id!r}: {owners.get(run_id)} and {job['task_id']}")
        owners[run_id]=job['task_id']


def make_manifest(ops,campaign):
    from data_root import relativize_config_paths

    path=ops/'experiment_manifest.json'
    jobs=design()
    signature=source_hash('train')
    catalog=read(evidence(code_root()/CATALOG))['catalog']['runs']
    baselines=[dict(task_id='E_'+entry['frequency'],batch_id='historical',variant_id='E',mode='E',scope='dense',rank=24,
                    frequency=entry['frequency'],dataset_id=entry['dataset_id'],experiment_id=entry['experiment_id'],
                    run_id=entry['run_id'],result_rel=str(Path('xuancheng26/training_results_3s')/entry['relative_directory']),archive_sha256=entry['checkpoint_sha256'],spatial_lowrank=None)
               for entry in catalog if entry['group']=='Base' and entry['time_layout']=='tod_jointhour']
    require(sorted(job['frequency'] for job in baselines)==sorted(FREQ),'four historical E identities required')
    frozen=read(path)
    if frozen:
        require(frozen['training_source_sha256']==signature and frozen['design_sha256']==sha(jobs),'training semantics changed; use an independent campaign ID')
    for idx,job in enumerate(jobs):
        if frozen:
            job['run_id']=frozen['jobs'][idx]['run_id']
        else:
            job['run_id']=f"{new_run_id('MSTT',job['dataset_id'])}_{job['task_id']}"
    check_training_run_ids(jobs)
    alljobs=[]
    from data_root import output_root
    for position,job in enumerate(jobs+baselines):
        if frozen:
            old=frozen["jobs"][position]
            job["result_rel"]=old.get("result_rel") or str(Path(old["directory"]).relative_to(output_root()))
        config=config_for(job)
        job['config_sha256']=sha(config)
        job['config']=str(ops/'configs'/(job['task_id']+'.json'))
        immutable(Path(job['config']),config)
        cfg,places=locations(job)
        job['result_rel']=str(places['result_rel'])
        if frozen and 'result_rel' not in old:
            job.pop('result_rel')
        job.update(directory=str(places['official_run']),resolved_config=relativize_config_paths(cfg),campaign_id=campaign,
                   model_seed=42,train_sampling_seed=42,eval_sampling_seeds=list(range(42,47)),physical_version=PHYSICAL,
                   task=TASK,penetration=RATE,baseline_recipe=BASE,completion_contract_version='MSTT_format2',
                   requested_selection_metric=cfg['selection_metric'],effective_selection_metric=RULES['selection'])
        alljobs.append(job)
    manifest=dict(campaign_id=campaign,training_source_sha256=signature,design_sha256=sha(design()),
                  source_commit=git('rev-parse','HEAD').decode().strip(),source_dirty_diff_sha256=hashlib.sha256(git('diff','HEAD')).hexdigest(),
                  roots=runtime_roots(),rules=RULES,jobs=alljobs)
    if frozen:
        require(sha(frozen['jobs'])==sha(alljobs) and frozen['roots']==manifest['roots'],'frozen model or paths changed')
        for entry in frozen["jobs"]:
            entry.setdefault("result_rel",str(Path(entry["directory"]).relative_to(output_root())))
        return frozen
    immutable(path,manifest)
    return manifest


def check_model(job,binding=None,*,audit_partial=False):
    from MSTT.config import task_spec
    from MSTT.run_contract import assess_run,history_rows,_torch_load
    from MSTT.trainer import assert_run_dir_matches,earliest_minimum

    folder=Path(job['directory'])
    cfg,_=locations(job)
    if not folder.exists():
        raise FileNotFoundError(folder)
    assert_run_dir_matches(folder,cfg,task_spec(TASK))
    actual=read(folder/'resolved_config.json',{})
    for key in ('experiment_id','dataset_id','run_id','physical_definition_version','train_sampling_seed','evaluation_sampling_seeds','model_seed','time_layout'):
        require(actual.get(key)==cfg[key],f'{folder}: {key} identity')
    require(actual['task']==TASK and actual['penetration']==RATE,'invalid task/rate')
    meta=read(folder/'run_metadata.json',{})
    require(meta.get('effective_selection_metric')=='val_inflow_mae' and meta.get('selection_prediction')=='final','incompatible checkpoint selection protocol')
    if binding:
        require(meta.get('data_file_sha256')==binding['training_data_sha256'] and meta.get('state_normalization_sha256')==binding['normalization_sha256'] and
                meta.get('split_manifest_sha256')==binding['split_manifest_sha256'], 'historical/training data identity mismatch')
    best=folder/'best_checkpoint.pt'
    if job['mode']!='E' and not audit_partial:
        verdict=assess_run(folder,run_id=job['run_id'],epochs=100)
        require(verdict['phase']=='complete',f'canonical run incomplete: {verdict}')
        require(read(folder/'spatial_initialization.json')['scope']==job['scope'],'initialization receipt')
        probes=folder/'monitoring/spatial_lr'
        for epoch in (0,1,5,10,20,40,60,80,100):
            snapshot=read(probes/f'epoch_{epoch:03}.json',[])
            require(len({row['window'] for row in snapshot})==3 and all('spatial_output_96' in row['measures'] for row in snapshot),f'missing spatial snapshot at epoch {epoch}')
        for step in (0,1):
            require(read(probes/f'gradient_step_{step}.json'),f'missing gradient evidence for step {step}')
    digest=file_digest(best)
    if job['mode']=='E':
        require(digest==job['archive_sha256'],'historical checkpoint SHA changed')
    report=read(folder/'validation_sampling_metrics.json',{})
    if not audit_partial or report:
        require(report.get('aggregation')=='unweighted_mean_of_per_seed_metrics' and
                set(report['per_seed'])==set(map(str,range(42,47))), 'validation seed aggregation mismatch')
        native_mean=sum(row['inflow_mae'] for row in report['per_seed'].values())/5
        selected=earliest_minimum(history_rows(folder),'selection_value')['selection_value']
        require(abs(native_mean-selected)<=1e-4*max(1,abs(selected)), 'five-seed winner discrepancy')
    payload=_torch_load(best)
    require(payload and payload.get('selection_rule')=='best_by_inflow' and
            payload['epoch']==earliest_minimum(history_rows(folder),'selection_value')['epoch'],'checkpoint role/epoch mismatch')
    from MSTT.trainer import assert_model_checkpoint_matches,model_config
    assert_model_checkpoint_matches(payload,model_config(cfg,task_spec(TASK)).to_dict())
    require(actual['epochs']==cfg['epochs']==100 and actual['batch_size']==16 and actual['eval_batch_size']==32,'training config')
    if binding:
        require(payload['graph_sha256']==binding['graph_sha256'] and payload['data_file_sha256']==binding['training_data_sha256'],'checkpoint graph/data')
        require(actual.get('calendar_sha256')==binding['calendar_sha256'],'calendar identity')
    return dict(checkpoint_sha256=digest,checkpoint_role='best_by_inflow',checkpoint_epoch=payload['epoch'])


def training(job,folder):
    from MSTT.config import task_spec
    from MSTT.finish_run import finish_run
    from MSTT.run_contract import assess_run
    from MSTT.train import main as train, publish_mstt_run
    from MSTT.trainer import assert_run_dir_matches

    cfg,places=locations(job)
    from experiment_delivery import register_training
    if places['official_run'].exists():
        result=check_model(job)
        register_training(places['official_run'],batch=job['campaign_id'])
        return result
    path=places['temp_run']
    assert_run_dir_matches(path,cfg,task_spec(TASK))
    verdict=assess_run(path,run_id=job['run_id'],epochs=100)
    phase=verdict['phase']
    require(phase!='blocked',str(verdict))
    def mark(label):
        write(folder/'phase.json',dict(phase=label,time=time.time(),temp_run=str(path)))
    start=time.monotonic()
    if phase=='finish':
        mark('FINISHING')
        finish_run(path,device='cuda:0')
    else:
        if phase!='complete':
            mark('RESUME_NEEDED' if phase=='resume' else 'RUNNING')
            args=['--config',job['config'],'--task',TASK,'--penetration',RATE,'--run-id',job['run_id'],'--result-rel',str(places['result_rel']),'--defer-publish']
            if phase=='resume':
                args.extend(['--resume',str(path/'last_checkpoint.pt')])
            train(args)
        mark('PUBLISHING')
        publish_start=time.monotonic()
        require(assess_run(path,run_id=job['run_id'],epochs=100)['phase']=='complete','native finalize contract incomplete')
        publish_mstt_run(places)
    result=check_model(job)
    result.update(execution_seconds=time.monotonic()-start,publish_seconds=None if phase=='finish' else time.monotonic()-publish_start)
    return result


def worker(path):
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    import torch
    from analysis.mstt_spatial_low_rank_foundation_audit.replay import runtime,data_qc,paired_qc
    from analysis.mstt_spatial_low_rank_foundation_audit.stages import execute

    request=read(path)
    task,attempt,ops=request['task'],request['attempt'],Path(request['ops'])
    job,stage=task['job'],task['stage']
    require(attempt['token']==os.environ['LR72_TOKEN'] and os.environ['CUDA_VISIBLE_DEVICES']==attempt['uuid'],'worker binding')
    folder=path.parent
    write(folder/'pid.json',dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),token=attempt['token'],run_id=job['run_id'],uuid=attempt['uuid'],argv=sys.argv))
    receipt=dict(ok=False,token=attempt['token'])
    try:
        require(sha(read(Path(job['config'])))==job['config_sha256'],'config digest changed')
        if stage=='train':
            os.environ['LR72_EXPECTED_INIT']=str(ops/'expected_init'/(job['task_id']+'.json'))
            receipt.update(training(job,folder))
        elif stage=='derived':
            from analysis.mstt_spatial_low_rank_foundation_audit.derived import execute_derived
            execute_derived(task)
        elif stage=='preflight':
            freq=job['frequency']
            binding=input_preflight(freq)['identity']
            run=runtime(job,('train','validation','test'))
            rows=windows()[freq]
            data=data_qc(run,rows)
            qc=paired_qc(run,rows)
            write(ops/'inputs'/(freq+'.json'),{**binding,**data})
            write(ops/'qc'/(freq+'.json'),qc)
            write(ops/'preflight_receipts'/(freq+'.json'),dict(identity=task['identity'],**{
                name:file_digest(ops/name/(freq+'.json')) for name in ('inputs','qc')}))
        else:
            require(file_digest(Path(job['directory'])/'best_checkpoint.pt')==job['checkpoint_sha256'],'stale checkpoint')
            execute(stage,job,windows()[job['frequency']],read(ops/'inputs'/(job['frequency']+'.json')),Path(task['output']),task['binding'])
        receipt['ok']=True
    except BaseException as exc:
        from experiment_delivery import audit_failure
        audit_failure(PACKAGE,exc,batch=ops.name,key=stage+'/'+job.get('task_id',attempt['token']))
        traceback.print_exc()
        kind='oom' if isinstance(exc,torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower() else (
            'missing' if isinstance(exc,FileNotFoundError) else 'identity_or_numeric' if isinstance(exc,(ValueError,KeyError,FloatingPointError)) or 'non-finite' in str(exc) else 'execution')
        if 'disconnected' in str(exc) or 'nonfinite' in str(exc):
            kind='identity_or_numeric'
        receipt.update(error_class=kind,error=str(exc))
    finally:
        write(folder/'exit.json',dict(receipt,finished=time.time()))
    return 0 if receipt['ok'] else 1


def disk_budget(ops,external,jobs):
    from MSTT.data.dataset import validate_state_package
    from MSTT.data.mapped_windows import cache_root
    import shutil

    counts=validate_state_package(Path(locations(jobs[0])[0]['data_root']),num_nodes=1406,n_his=12)['sample_counts']
    evaluation=(counts['validation']+counts['test'])*5
    remaining=sum(not Path(job['directory']).is_dir() for job in jobs[:72])
    per_model=2*evaluation*1406*4*4*7+256*1024**2
    mapped=(counts['train']+evaluation)*1406*(12*6+4)*2*4*4
    existing=sum(path.stat().st_size for path in cache_root().glob('*/*.npy') if path.is_file())
    estimates=dict(training_and_native_archives=remaining*per_model,representatives=76*6*4*1406**2*8,
                   gradients=19380*45000*4,statistics_and_reports=32*GIB,negative_transitions=76*evaluation*1406*4*2*4,
                   mapped_cache=max(0,mapped-existing),concurrent_training_tmp=min(8,remaining)*per_model)
    result=sum(estimates[key] for key in ('training_and_native_archives','representatives','gradients','statistics_and_reports','negative_transitions'))
    temp=estimates['mapped_cache']+estimates['concurrent_training_tmp']+8*GIB
    base=xuancheng26_training_results_3s_root()
    parent=next(path for path in (base,*base.parents) if path.is_dir())
    shared=parent.stat().st_dev==tmp_root().stat().st_dev
    write(ops/'disk_budget.json',dict(bytes_estimated=estimates,counts=counts,shared_filesystem=shared,
          output_free=shutil.disk_usage(parent).free,tmp_free=shutil.disk_usage(tmp_root()).free))
    candidates=[(external,result+64*GIB,'external results, derived shards and report staging'),
                (tmp_root(),temp+sum(not (tmp_root()/'trafficflow/baseline_cache'/job['archive_sha256']).exists() for job in jobs[72:])*per_model,'training TMP, mapped cache and historical cache'),
                (code_root()/'analysis'/PACKAGE,12_000_000,'Markdown report and index')]
    volumes={}
    for directory,size,label in candidates:
        existing_dir=next(path for path in (directory,*directory.parents) if path.is_dir())
        device=existing_dir.stat().st_dev
        volumes.setdefault(device,[]).append(dict(directory=str(directory),bytes=size,purpose=label))
    write(ops/'disk_reservations.json',volumes)
    for items in volumes.values():
        for item in items:
            available_root(Path(item['directory']),reserve=sum(entry['bytes'] for entry in items))


def run(args,ops,manifest,resources):
    from analysis.mstt_spatial_low_rank_foundation_audit.stages import STAGES,applicable
    from analysis.mstt_spatial_low_rank_foundation_audit.report import report

    jobs=manifest['jobs']; campaign=manifest['campaign_id']
    stop=lambda:(ops/'STOP').exists()
    external=xuancheng26_training_results_3s_root()/'audits'/PACKAGE/campaign
    if args.report_only:
        from analysis.mstt_spatial_low_rank_foundation_audit.derived import plan
        from analysis.mstt_spatial_low_rank_foundation_audit.leases import accept
        audit=read(ops/'audit_manifest.json',{'tasks':{},'models':{}})
        valid={}
        for key,task in audit['tasks'].items():
            if task['stage']=='derived':
                continue
            try:
                require(task['binding']['method_source_sha256']==source_hash(task['stage']),'obsolete method')
                accept(task,ops)
                valid[key]=task
            except (OSError,ValueError,KeyError,TypeError):
                continue
        bindings={freq:read(ops/'inputs'/(freq+'.json'),{}) for freq in FREQ}
        derived=plan(valid,jobs,external,bindings)
        audit['tasks']={key:task for key,task in audit['tasks'].items() if task['stage']!='derived'}
        audit['tasks'].update(derived)
        dispatch(ops,'cpu_rebuild',{key:dict(task,dependencies=[]) for key,task in derived.items()},resources,stop)
        return report(ops,external,manifest,audit)
    if stop():
        (ops/'STOP').unlink()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:(ops/'STOP').touch())
    rows=windows()
    samples={freq:dict(windows=rows[freq],donors=donor_map(rows[freq])) for freq in FREQ}
    immutable(ops/'sample_manifest.json',dict(sources={name:file_digest(evidence(code_root()/SAMPLES/name)) for name in ('train_manifest.json','eval_manifest.json')},frequencies=samples))
    immutable(ops/'gate_donors.json',{freq:samples[freq]['donors'] for freq in FREQ})
    pre_signature=source_hash('preflight')
    pre={freq:dict(job=next(job for job in jobs if job['frequency']==freq),stage='preflight',identity=sha([pre_signature,samples[freq]])) for freq in FREQ}
    if args.audit_only:
        from analysis.mstt_spatial_low_rank_foundation_audit.leases import accept
        for task in pre.values():
            accept(task,ops)
    else:
        disk_budget(ops,external,jobs)
        qc=dispatch(ops,'preflight',pre,resources,stop)
        if stop() or any(val['status']!='COMPLETE' for val in qc.values()):
            return 2
    bindings={freq:read(ops/'inputs'/(freq+'.json')) for freq in FREQ}
    require(all(bindings.values()),'missing required input preflight; audit-only never trains')
    for freq,data in bindings.items():
        check=input_preflight(freq)['identity']
        for key,value in check.items():
            if key!='node_order_sha256':
                require(data[key]==value,f'{freq}: changed input identity: {key}')
        for path,item in data['sources'].items():
            info=Path(path).stat()
            if info.st_size!=item['size'] or info.st_mtime_ns!=item['mtime_ns']:
                require(file_digest(Path(path))==item['sha256'],f'{freq}: changed window file: {path}')
    require(all(all(data[key]==bindings['30min'][key] for key in ('labels_by_split','label_sha256','slot_sha256','dates','target_scaler_sha256','nodes','layer','probe')) for data in bindings.values()),'unpaired cross-frequency physical targets, dates or node order')
    write(ops/'init_pairing_qc.json',{freq:read(ops/'qc'/(freq+'.json')) for freq in FREQ})
    baseline_info={}
    for job in jobs[72:]:
        try:
            from analysis.mstt_spatial_low_rank_foundation_audit.baseline import resolve
            found=resolve(job,bindings[job['frequency']],resources.get('baseline_root'),ops,check_model)
            baseline_info[job['task_id']]=found
            job['directory']=found['directory']
        except Exception as exc:
            baseline_info[job['task_id']]=dict(status='BLOCKED',reason=str(exc))
            write(ops/'baseline_history'/job['task_id']/f'{time.time_ns()}.json',baseline_info[job['task_id']])
    write(ops/'baseline_identity.json',baseline_info)
    for job in jobs[:72]:
        freq=job['frequency']
        detail=read(ops/'qc'/(freq+'.json'))[job['variant_id']]
        init={key:value for key,value in detail.items() if key not in ('window','local_matrix_errors','checks','backward')}
        receipt=dict(init=init,run_id=job['run_id'],campaign=campaign,config_sha256=job['config_sha256'],
                     data_sha256=sha(bindings[freq]),training_source=manifest['training_source_sha256'],
                     probe_keys=[row['key'] for row in rows[freq] if row['split']=='train' and row['date']=='2023_04_01'])
        immutable(ops/'expected_init'/(job['task_id']+'.json'),dict(receipt,digest=sha(receipt)))
    if args.preflight:
        return 0
    if not args.audit_only:
        tasks={job['task_id']:dict(job=job,stage='train',identity=sha([job['run_id'],job['config_sha256'],manifest['training_source_sha256']])) for job in jobs[:72]}
        dispatch(ops,'training',tasks,resources,stop)
    else:
        for job in jobs[:72]:
            try:
                with lock(ops/'locks'/(job['task_id']+'.lock')):
                    pass
            except BlockingIOError as exc:
                raise RuntimeError('an inherited training worker is still active; resume to drain the training barrier') from exc
    if stop():
        return 2
    from MSTT.run_temporal_mix_e_stage2 import selectors
    import torch
    cards=query_gpus()
    eligible=selectors(cards,resources['gpus'])
    require(0<len(eligible)<=8,'expected 1–8 permitted cards')
    bench_uuid=cards[eligible[0]]['uuid']
    inventory={}; tasks={}; source={stage:source_hash(stage) for stage in STAGES}
    for job in jobs:
        try:
            if job['mode']=='E':
                require(baseline_info[job['task_id']]['status']=='COMPLETE',str(baseline_info[job['task_id']]))
            info=check_model(job,bindings[job['frequency']])
            if job['mode']!='E':
                from experiment_delivery import register_training
                register_training(Path(job['directory']),batch=campaign)
                init=read(Path(job['directory'])/'spatial_initialization.json')
                expected_init=read(ops/'qc'/(job['frequency']+'.json'))[job['variant_id']]
                require(all(init[key]==expected_init[key] for key in ('canonical_dense_hash','factor_hashes','untouched_parameters_hash','router_init_hashes')), 'training initialization differs from preflight')
        except Exception as exc:
            from MSTT.run_contract import assess_run
            inventory[job['task_id']]=dict(status='BLOCKED',reason=str(exc))
            if job['mode']=='E':
                continue
            temp=locations(job)[1]['temp_run']
            candidate=Path(job['directory']) if Path(job['directory']).exists() else temp
            verdict=assess_run(candidate,run_id=job['run_id'],epochs=100)
            if 'spatial_lr_evidence' not in verdict['missing']:
                continue
            try:
                info=check_model(dict(job,directory=str(candidate)),bindings[job['frequency']],audit_partial=True)
            except Exception:
                continue
            job['directory']=str(candidate)
            inventory[job['task_id']].update(auditable=True,**info)
        else:
            inventory[job['task_id']]=dict(status='COMPLETE',**info)
        job=dict(job,**info)
        freq=job['frequency']; data=bindings[freq]
        from analysis.mstt_spatial_low_rank_foundation_audit.predictions import missing_archives
        job['missing_archives']=missing_archives(job)
        job['archives']={f'{split}/{seed}':file_digest(Path(job['directory'])/'predictions'/f'seed_{seed}'/(split+'.npz'))
                         for split in ('validation','test') for seed in range(42,47) if f'{split}/{seed}' not in job['missing_archives']}
        replay_key=job['task_id']+'_archive_replay'
        for stage in (['archive_replay'] if job['missing_archives'] else [])+applicable(job):
            identity=dict(model_id=job['task_id'],stage=stage,**info,config_sha256=job['config_sha256'],frequency=freq,
                          sample_manifest_sha256=sha(rows[freq]),donor_manifest_sha256=sha(samples[freq]['donors']),
                          calibration_sha256=sha([row for row in rows[freq] if row['split']=='train']),data_sha256=sha(data),
                          **{key:data[key] for key in ('input_scaler_sha256','target_scaler_sha256','node_order_sha256')},
                          rules_sha256=sha(RULES),method_source_sha256=source.get(stage) or source_hash(stage),training_source_sha256=manifest['training_source_sha256'],
                          numeric_precision='float32; float64 statistics',mechanism=job['spatial_lowrank'],schema=1,
                          backend='explicit_all_key_query_chunk64' if stage=='gradients' else 'sdpa_pad_v_to_24_if_narrow',
                          torch_version=str(torch.__version__),cuda_version=torch.version.cuda,benchmark_uuid=bench_uuid if stage=='benchmark' else None,
                          expected_key_set_sha256=sha(sorted(expected(stage,job,rows[freq]))))
            kind='cpu' if stage=='full' else 'gpu_light' if stage in ('description','interventions') else 'benchmark' if stage=='benchmark' else 'gpu_heavy'
            deps=[replay_key] if stage=='full' and replay_key in tasks else []
            if stage=='full':
                identity['native_archive_sha256']=job['archives']
            if deps:
                identity['replay_identity']=tasks[replay_key]['identity']
                job=dict(job,replay_root=tasks[replay_key]['output'])
            identity.update(resource_kind=kind,dates=data['dates'])
            key=job['task_id']+'_'+stage
            tasks[key]=dict(job=job,stage=stage,dependencies=deps,resource_kind=kind,binding=identity,identity=sha(identity),output=str(external/job['task_id']/stage/sha(identity)))
    from analysis.mstt_spatial_low_rank_foundation_audit.derived import plan
    tasks.update(plan(tasks,jobs,external,bindings))
    write(ops/'resolved_locations.json',{job['task_id']:job['directory'] for job in jobs})
    write(ops/'audit_manifest.json',dict(models=inventory,tasks=tasks,source_commit=git('rev-parse','HEAD').decode().strip()))
    dispatch(ops,'auditing',tasks,resources,stop)
    return 2 if stop() else report(ops,external,manifest)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for option in ('plan','preflight','run','status','resume','audit-only','report-only','stop-dispatch'):
        group.add_argument('--'+option,action='store_true')
    group.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--baseline-root',type=Path,help='Read-only training_results_3s root')
    parser.add_argument('--retry-failed',action='store_true',help='Reopen exhausted audit tasks (audit-only)')
    parser.add_argument('--campaign-id'); parser.add_argument('--gpus')
    parser.add_argument('--audit-slots-per-gpu',type=int,choices=(2,4))
    args=parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.plan:
        print(json.dumps(dict(jobs=design(),cpu_budget=budget(),audit_slots=args.audit_slots_per_gpu or 2),indent=2)); return 0
    campaign=validate_task_id(args.campaign_id or ('lr72-'+uuid.uuid4().hex[:12]))
    os.environ['TRAFFICFLOW_BATCH_ID']=campaign
    ops=scheduler_dir('spatial_lowrank72')/campaign
    print('campaign:',campaign,'control:',ops,flush=True)
    if args.status or args.stop_dispatch or args.resume or args.report_only or args.audit_only:
        require(args.campaign_id and (ops/'experiment_manifest.json').is_file(),'existing --campaign-id required')
    if args.stop_dispatch:
        (ops/'STOP').touch(); return 0
    if args.status:
        print(json.dumps({name:read(ops/(name+'.json'),{}) for name in ('preflight','training','auditing','cpu_rebuild','lease_status','disk_budget','resources')},indent=2)); return 0
    try:
        controller=lock(ops/'controller.lock')
    except BlockingIOError:
        parser.exit(2,f'Campaign controller already active: {read(ops/"controller.json")}\n')
    with controller:
        write(ops/'controller.json',dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),campaign_id=campaign))
        resources=read(ops/'resources.json',dict(gpus='0,1,2,3,4,5,6,7',slots=2,light_mib=4096,heavy_mib=10240,
                                                train_threads=8,heavy_threads=8,preflight_threads=8))
        if args.retry_failed and not args.audit_only:
            parser.error('--retry-failed requires --audit-only')
        resources['retry_failed']=args.retry_failed
        if args.baseline_root:
            resources['baseline_root']=str(args.baseline_root.resolve())
        if args.gpus is not None:
            resources['gpus']=args.gpus
        if args.audit_slots_per_gpu:
            resources['slots']=args.audit_slots_per_gpu
        if args.report_only:
            manifest=read(ops/'experiment_manifest.json')
            check_training_run_ids(manifest['jobs'][:72])
            return run(args,ops,manifest,resources)
        write(ops/'resources.json',resources)
        manifest=make_manifest(ops,campaign)
        write(ops/'environment_receipt.json',dict(host=platform.node(),python=sys.executable,roots=runtime_roots(),affinity=sorted(os.sched_getaffinity(0)),
              cpu_budget=budget(),resources=resources,cards={key:{**card,'pids':sorted(card['pids'])} for key,card in query_gpus().items()}))
        return run(args,ops,manifest,resources)


if __name__=='__main__':
    sys.exit(main())
