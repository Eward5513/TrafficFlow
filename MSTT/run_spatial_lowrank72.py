"""GPU1 spatial LR72 controller. No import-time dispatch or publication."""

import argparse
import hashlib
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


def source_hash(stage):
    import ast

    root=code_root()
    package=root/'analysis'/PACKAGE
    files=[root/'data_root.py',root/'task_runtime.py',root/BASE,root/'MSTT/configs/default.json']
    for directory in ('MSTT/model','MSTT/data','MSTT/utils','reimplementation/common'):
        files.extend((root/directory).rglob('*.py'))
    files.extend(root/'MSTT'/name for name in ('trainer.py','config.py','train.py','monitoring.py','update_monitor.py','time_calendar.py','time_tables.py','run_contract.py','prediction_archive.py','finish_run.py'))
    hashes={str(path.relative_to(root)):file_digest(path) for path in files}
    def symbols(filename,names):
        tree=ast.parse((package/filename).read_text(encoding='utf-8'))
        hashes[filename]=sha([ast.dump(node) for node in tree.body if getattr(node,'name',None) in names or isinstance(node,(ast.Assign,ast.Import,ast.ImportFrom))])
    symbols('contracts.py',{'windows','expected','cases','donor_map','representative','deep','sha','require'} if stage!='train' else {'windows','require'})
    common={'Samples','outputs','replay','compare','gate_stats'}
    symbols('replay.py',common|({'snapshot'} if stage=='train' else {'runtime','restore','paired_qc','data_qc'} if stage=='preflight' else {'runtime','restore'}))
    if stage in ('preflight','gradients','representatives','description','interventions'):
        groups={'preflight':{'matrices'},'gradients':{'matrices','vjps','tangent'},'representatives':{'attention'},
                'description':{'matrices','describe','attention','spectrum','spectra'},'interventions':{'attention'}}
        symbols('geometry.py',groups[stage])
    if stage not in ('train','preflight'):
        symbols('stages.py',{'execute','stream','read_rows','verify'}|({'bench'} if stage=='benchmark' else set()))
        groups={'full':{'scores','group_metrics','full','physical'},'interventions':{'interventions','calibration','gates','physical','group_metrics','scores'},'description':{'calibration','gates'}}
        if stage in groups:
            symbols('predictions.py',groups[stage])
    return sha(hashes)


def locations(job):
    from MSTT.config import load_config,validate_config
    from MSTT.train import mstt_locations,resolve_output_root
    from reimplementation.common.data.sampling_seeds import configure_sampling

    cfg=configure_sampling(load_config(Path(job['config'])),model_name='MSTT')
    validate_config(cfg)
    require(cfg.get('physical_definition_version')==PHYSICAL,'wrong physical data')
    cfg['run_id']=job['run_id']
    return cfg,mstt_locations(cfg,TASK,RATE,resolve_output_root(cfg))


def make_manifest(ops,campaign):
    from data_root import relativize_config_paths

    path=ops/'experiment_manifest.json'
    jobs=design()
    signature=source_hash('train')
    catalog=read(code_root()/CATALOG)['catalog']['runs']
    baselines=[dict(task_id='E_'+entry['frequency'],batch_id='historical',variant_id='E',mode='E',scope='dense',rank=24,
                    frequency=entry['frequency'],dataset_id=entry['dataset_id'],experiment_id=entry['experiment_id'],
                    run_id=entry['run_id'],archive_sha256=entry['checkpoint_sha256'],spatial_lowrank=None)
               for entry in catalog if entry['group']=='Base' and entry['time_layout']=='tod_jointhour']
    require(sorted(job['frequency'] for job in baselines)==sorted(FREQ),'four historical E identities required')
    frozen=read(path)
    if frozen:
        require(frozen['training_source_sha256']==signature and frozen['design_sha256']==sha(jobs),'training semantics changed; use an independent campaign ID')
    alljobs=[]
    for idx,job in enumerate(jobs+baselines):
        if frozen:
            job['run_id']=frozen['jobs'][idx]['run_id']
        if not job.get('run_id'):
            job['run_id']=new_run_id('MSTT',job['dataset_id'])
        config=config_for(job)
        job['config_sha256']=sha(config)
        job['config']=str(ops/'configs'/(job['task_id']+'.json'))
        immutable(Path(job['config']),config)
        cfg,places=locations(job)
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
        return frozen
    immutable(path,manifest)
    return manifest


def check_model(job,binding=None):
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
    if job['mode']!='E':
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
    payload=_torch_load(best)
    require(payload and payload.get('selection_rule')=='best_by_inflow' and
            payload['epoch']==earliest_minimum(history_rows(folder),'selection_value')['epoch'],'checkpoint role/epoch mismatch')
    return dict(checkpoint_sha256=digest,checkpoint_role='best_by_inflow',checkpoint_epoch=payload['epoch'])


def training(job,folder):
    from MSTT.config import task_spec
    from MSTT.finish_run import finish_run
    from MSTT.run_contract import assess_run
    from MSTT.train import main as train, publish_mstt_run
    from MSTT.trainer import assert_run_dir_matches

    cfg,places=locations(job)
    if places['official_run'].exists():
        return check_model(job)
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
            args=['--config',job['config'],'--task',TASK,'--penetration',RATE,'--run-id',job['run_id'],'--defer-publish']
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
            receipt.update(training(job,folder))
        elif stage=='preflight':
            freq=job['frequency']
            binding=input_preflight(freq)['identity']
            run=runtime(job,('train','validation','test'))
            rows=windows()[freq]
            data=data_qc(run,rows)
            qc=paired_qc(run,rows)
            immutable(ops/'inputs'/(freq+'.json'),{**binding,**data})
            immutable(ops/'qc'/(freq+'.json'),qc)
        else:
            require(file_digest(Path(job['directory'])/'best_checkpoint.pt')==job['checkpoint_sha256'],'stale checkpoint')
            execute(stage,job,windows()[job['frequency']],read(ops/'inputs'/(job['frequency']+'.json')),Path(task['output']),task['binding'])
        receipt['ok']=True
    except BaseException as exc:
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
    available_root(external,reserve=result+temp if shared else result)
    available_root(tmp_root(),reserve=temp)


def run(args,ops,manifest,resources):
    from analysis.mstt_spatial_low_rank_foundation_audit.stages import STAGES,applicable
    from analysis.mstt_spatial_low_rank_foundation_audit.report import report

    jobs=manifest['jobs']; campaign=manifest['campaign_id']
    stop=lambda:(ops/'STOP').exists()
    external=xuancheng26_training_results_3s_root()/'audits'/PACKAGE/campaign
    if args.report_only:
        return report(ops,external,manifest)
    if stop():
        (ops/'STOP').unlink()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:(ops/'STOP').touch())
    rows=windows()
    samples={freq:dict(windows=rows[freq],donors=donor_map(rows[freq])) for freq in FREQ}
    immutable(ops/'sample_manifest.json',dict(sources={name:file_digest(code_root()/SAMPLES/name) for name in ('train_manifest.json','eval_manifest.json')},frequencies=samples))
    immutable(ops/'gate_donors.json',{freq:samples[freq]['donors'] for freq in FREQ})
    if not args.audit_only:
        disk_budget(ops,external,jobs)
        pre_signature=source_hash('preflight')
        pre={freq:dict(job=next(job for job in jobs if job['frequency']==freq),stage='preflight',identity=sha([pre_signature,samples[freq]])) for freq in FREQ}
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
    immutable(ops/'init_pairing_qc.json',{freq:read(ops/'qc'/(freq+'.json')) for freq in FREQ})
    baseline_info={}
    for job in jobs[72:]:
        try:
            baseline_info[job['task_id']]=dict(status='COMPLETE',**check_model(job,bindings[job['frequency']]))
        except Exception as exc:
            baseline_info[job['task_id']]=dict(status='BLOCKED',reason=str(exc))
    write(ops/'baseline_identity.json',baseline_info)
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
            info=check_model(job,bindings[job['frequency']])
            if job['mode']!='E':
                init=read(Path(job['directory'])/'spatial_initialization.json')
                expected_init=read(ops/'qc'/(job['frequency']+'.json'))[job['variant_id']]
                require(all(init[key]==expected_init[key] for key in ('canonical_dense_hash','factor_hashes','untouched_parameters_hash','router_init_hashes')), 'training initialization differs from preflight')
        except Exception as exc:
            inventory[job['task_id']]=dict(status='BLOCKED',reason=str(exc))
            continue
        inventory[job['task_id']]=dict(status='COMPLETE',**info)
        job=dict(job,**info)
        freq=job['frequency']; data=bindings[freq]
        for stage in applicable(job):
            identity=dict(model_id=job['task_id'],stage=stage,**info,config_sha256=job['config_sha256'],frequency=freq,
                          sample_manifest_sha256=sha(rows[freq]),donor_manifest_sha256=sha(samples[freq]['donors']),
                          calibration_sha256=sha([row for row in rows[freq] if row['split']=='train']),data_sha256=sha(data),
                          **{key:data[key] for key in ('input_scaler_sha256','target_scaler_sha256','node_order_sha256')},
                          rules_sha256=sha(RULES),method_source_sha256=source[stage],training_source_sha256=manifest['training_source_sha256'],
                          numeric_precision='float32; float64 statistics',mechanism=job['spatial_lowrank'],schema=1,
                          backend='explicit_all_key_query_chunk64' if stage=='gradients' else 'native_sdpa',
                          torch_version=str(torch.__version__),cuda_version=torch.version.cuda,benchmark_uuid=bench_uuid if stage=='benchmark' else None,
                          expected_key_set_sha256=sha(sorted(expected(stage,job,rows[freq]))))
            key=job['task_id']+'_'+stage
            tasks[key]=dict(job=job,stage=stage,binding=identity,identity=sha(identity),output=str(external/job['task_id']/stage/sha(identity)))
    write(ops/'baseline_identity.json',{key:val for key,val in inventory.items() if key.startswith('E_')})
    write(ops/'audit_manifest.json',dict(models=inventory,tasks=tasks,source_commit=git('rev-parse','HEAD').decode().strip()))
    dispatch(ops,'auditing',tasks,resources,stop)
    return 2 if stop() else report(ops,external,manifest)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for option in ('plan','preflight','run','status','resume','audit-only','report-only','stop-dispatch'):
        group.add_argument('--'+option,action='store_true')
    group.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--campaign-id'); parser.add_argument('--gpus')
    parser.add_argument('--audit-slots-per-gpu',type=int,choices=(2,4))
    args=parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.plan:
        print(json.dumps(dict(jobs=design(),cpu_budget=budget(),audit_slots=args.audit_slots_per_gpu or 2),indent=2)); return 0
    campaign=validate_task_id(args.campaign_id or ('lr72-'+uuid.uuid4().hex[:12]))
    ops=scheduler_dir('spatial_lowrank72')/campaign
    print('campaign:',campaign,'control:',ops,flush=True)
    if args.status or args.stop_dispatch or args.resume or args.report_only or args.audit_only:
        require(args.campaign_id and (ops/'experiment_manifest.json').is_file(),'existing --campaign-id required')
    if args.stop_dispatch:
        (ops/'STOP').touch(); return 0
    if args.status:
        print(json.dumps({name:read(ops/(name+'.json'),{}) for name in ('preflight','training','auditing')},indent=2)); return 0
    try:
        controller=lock(ops/'controller.lock')
    except BlockingIOError:
        parser.exit(2,f'Campaign controller already active: {read(ops/"controller.json")}\n')
    with controller:
        write(ops/'controller.json',dict(pid=os.getpid(),ticks=start_ticks(os.getpid()),campaign_id=campaign))
        resources=read(ops/'resources.json',dict(gpus='0,1,2,3,4,5,6,7',slots=2,light_mib=4096,heavy_mib=10240))
        if args.gpus is not None:
            resources['gpus']=args.gpus
        if args.audit_slots_per_gpu:
            resources['slots']=args.audit_slots_per_gpu
        if args.report_only:
            return run(args,ops,read(ops/'experiment_manifest.json'),resources)
        write(ops/'resources.json',resources)
        manifest=make_manifest(ops,campaign)
        write(ops/'environment_receipt.json',dict(host=platform.node(),python=sys.executable,roots=runtime_roots(),affinity=sorted(os.sched_getaffinity(0)),
              cpu_budget=budget(),resources=resources,cards={key:{**card,'pids':sorted(card['pids'])} for key,card in query_gpus().items()}))
        return run(args,ops,manifest,resources)


if __name__=='__main__':
    sys.exit(main())
