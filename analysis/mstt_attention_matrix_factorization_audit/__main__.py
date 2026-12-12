import argparse
import fcntl
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .common import HERE, env, read, write, require, catalog, digest, BASE, controls, production_hash
from .protocol import R1, R2, MIGRATION, SCHEMA, VERSIONS, IMPLEMENTATION, references
from .artifacts import contained, legacy_root

os.environ.update(env(1))
import data_root as dr
from task_runtime import runtime_env


def resources(a):
    aff = sorted(os.sched_getaffinity(0))
    cores = len(aff)
    mem = int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])*1024
    cg = Path('/sys/fs/cgroup')
    group = cg/Path('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
    quotas = {}
    for folder in (group,*group.parents):
        if not folder.is_relative_to(cg):
            break
        if (folder/'cpu.max').exists():
            q,p = (folder/'cpu.max').read_text().split()
            quotas[str(folder)]=[q,p]
            if q!='max':
                cores=min(cores,max(1,int(q)//int(p)))
        if (folder/'memory.max').exists():
            v=(folder/'memory.max').read_text().strip()
            if v!='max':
                mem=min(mem,int(v)-int((folder/'memory.current').read_text()))
    pools={'serial':[1,1]}
    for name,w,t in [('light',24,5),('extract',12,8),('heavy',8,15),('cost',1,15)]:
        threads=min(t,getattr(a,name+'_threads',t),cores,a.cpu_budget)
        workers=min(w,getattr(a,name+'_workers',w),min(cores,a.cpu_budget)//threads,mem//(12<<30))
        require(workers>=1 and threads>=1,'resource budget',name)
        pools[name]=[workers,threads]
    return dict(affinity=aff,quota=quotas,available_bytes=mem,pools=pools,
                free_bytes=shutil.disk_usage(dr.tmp_root()).free)


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def prepare(a,root,report):
    from .identity import inputs, manifests
    cfg=read(a.config)
    base=read(HERE/'configs/default_cpu2.json')
    diagnostic=cfg.get('nmf_diagnostic_max_iter')
    if diagnostic is not None:
        require(type(diagnostic) is int and diagnostic>300 and a.audit_id==R2+'-cd'+str(diagnostic),
                'additional train-only diagnostic requires its own -cd<max_iter> audit ID')
        base['nmf_diagnostic_max_iter']=diagnostic
    require(cfg==base and a.random_seed==42,'only the named optional diagnostic can extend default_cpu2')
    cfg.update(random_seed=a.random_seed,batch_size=a.batch_size,
        fit_positions=[0,5,11],nmf_restarts=2,pcp_lambda='1/sqrt(N)',draws=[1,2],
        discovery='best inflow, smallest delta<=.01 and eAV<=.05 else best eAV, largest',
        expand='all remaining if none pass all12',confirm='smallest pass and best inflow',
        mechanism='best five seed validation inflow, lower budget then id',
        probability='nonnegative and row max error <= row_tol',pca_constant_alias='train_mean_only',
        strata='train mean inflow tertiles, last observed inflow 0,1-2,>=3',
        dtype='FP32 native, AV, replay. FP64 accumulated statistics and anchor spectra')
    cfg.update(MIGRATION)
    cat=catalog(cfg)
    print('Checking saved checkpoint and data identities',flush=True)
    identity,days=inputs(cfg)
    windows=manifests(cfg,identity,days)
    identity.update(audit_id=a.audit_id,reference_sha='ee309d787e4869d7f9617cf7c6e74fa36d7469ce',
        schema=SCHEMA,versions=VERSIONS,
        implementation_sha=read(report/'lineage.json')['revision_commit'],
        host=socket.gethostname(),branch=git('branch','--show-current'),roots=dr.runtime_roots(),
        python=sys.executable,rules_hash=digest(cfg),catalog_hash=digest(cat),
        manifest_hash=digest(windows),production_hash=production_hash(dr.code_root()))
    require(identity['host']=='cpu2' and identity['branch']=='dev/cpu2','worktree')
    plan=dict(schema=SCHEMA,resources=resources(a),prespecified_mechanism_reference=references(cat),
        reuse_from=a.reuse_from,count_semantics='planned evidence, not work executed',
        windows={k:len(v) for k,v in windows.items()},
        shards=dict(train=80,validation=80,test=100,bases=16),native_forward=780,
        qc_extra_forward=48,anchor_svd=384,pcp=96,pcp_svt_cap=28800,
        discovery=dict(applications=(len(controls(cat,cat))-1)*48*4,suffix_primary=3168,nmf=960),
        optional_train_diagnostic_solves=240 if diagnostic else 0,
        conditional_budgets='See TMP plan.json for actual validation selections and remaining work',
        spectrum_views_evaluation=8640,all_history_svd_pairs=25920,
        dates={k:days[k] for k in ('train','validation','test')})
    for name,obj in [('IDENTITY',identity),('CATALOG',dict(primary=cat,baseline=BASE)),('RULES',cfg),
            *(('manifests/'+('train_fit' if k=='train' else k),v) for k,v in windows.items())]:
        path=report/(name+'.json')
        if path.exists():
            require(digest(read(path))==digest(obj),'changed identity, use new audit ID',name)
        else:
            write(path,obj)
    from .lineage import metadata
    # Validate r1 metadata without loading the r1 tensor caches or starting workers.
    metadata(report,{('train_fit' if k=='train' else k):read(report/'manifests'/
             (('train_fit' if k=='train' else k)+'.json')) for k in windows})
    if (report/'PLAN.json').exists():
        original=read(report/'PLAN.json')
        require({**original,'resources':plan['resources']}==plan,'plan conflict')
    else:
        write(report/'PLAN.json',plan)
    print('Manifest',plan['windows'],plan['resources']['pools'],flush=True)
    return plan


def main():
    p=argparse.ArgumentParser()
    actions=p.add_mutually_exclusive_group(required=True)
    for k in ['plan','run','resume','status','report-only']:
        actions.add_argument('--'+k,action='store_true')
    p.add_argument('--audit-id',default=R2)
    p.add_argument('--reuse-from',choices=[R1])
    p.add_argument('--artifact-root',type=Path,default=dr.tmp_root()/'trafficflow/audits')
    p.add_argument('--report-root',type=Path,default=HERE/'report/cpu2')
    p.add_argument('--config',type=Path,default=HERE/'configs/default_cpu2.json')
    for k,v in [('cpu-budget',120),('light-workers',24),('light-threads',5),('extract-workers',12),
                ('extract-threads',8),('heavy-workers',8),('heavy-threads',15),('batch-size',1),('random-seed',42)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--allow-incomplete',action='store_true')
    p.add_argument('--through',help='stop at a named stage, leaving an incomplete audit')
    a=p.parse_args()
    require(re.fullmatch('[a-zA-Z0-9_-]+-r2(?:-[a-zA-Z0-9_-]+)?',a.audit_id)
            and a.batch_size==1 and a.cpu_budget>0,a.audit_id,a.batch_size)
    require(not a.reuse_from or a.plan or a.run,'--reuse-from only on first run or plan')
    require(all(v>0 for k,v in vars(a).items() if k.endswith(('_workers','_threads'))),'nonpositive limits')
    require(not a.through or ((a.run or a.resume) and a.through in (
            'identity_qc','train_validation_capture','bases','spectral_anchors','validation_geometry',
            'train_shared','robust','nmf_diagnostic','discovery','depth','extension','validation_all_seeds',
            'test_capture','test_geometry','test_all_history','mechanism','cost')), 'unknown stage')
    root=contained(a.artifact_root.absolute()/a.audit_id,dr.tmp_root())
    report=contained(a.report_root.absolute()/a.audit_id,dr.code_root())
    for path,old in ((root,legacy_root()),(report,HERE/'report/cpu2'/R1)):
        require(not path.is_relative_to(old) and not old.is_relative_to(path),path)
    require(report.is_relative_to(HERE/'report'), 'reports must stay in audit package')
    if a.status:
        print((root/'status.json').read_text() if (root/'status.json').exists() else 'No run status')
        return
    lineage=report/'lineage.json'
    if lineage.exists():
        saved=read(lineage)
        require(saved['audit_id']==a.audit_id and saved['schema']==SCHEMA and
                saved['root']==str(root) and saved['report']==str(report)
                and saved['versions']==VERSIONS and saved['migration']==MIGRATION and
                saved['reuse_from']==R1 and saved['origin_implementation_sha']==IMPLEMENTATION,'lineage conflict')
        require(not a.reuse_from or a.reuse_from==saved['reuse_from'],'source conflict')
        a.reuse_from=saved['reuse_from']
    else:
        require(not a.resume and not a.report_only and not root.exists() and not report.exists(),
                'missing lineage or occupied output',root,report)
        require(a.reuse_from==R1,'r2 requires --reuse-from',R1)
    require(not lineage.exists() or root.is_dir(),'missing r2 root')
    root.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    for directory in (root,report):
        for base,dirs,files in os.walk(directory):
            for item in dirs+files:
                child=Path(base)/item
                require(not child.is_symlink() and (child.is_dir() or child.stat().st_nlink==1),
                        'linked write target',child)
    lock=(root/'coordinator.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(runtime_env(),MPLCONFIGDIR=str(root/'mpl'))
    start=dict(pid=os.getpid(),host=socket.gethostname(),audit_id=a.audit_id,
               process_start=Path('/proc/self/stat').read_text().split()[21],
               command=[sys.executable,'-m',__package__,*sys.argv[1:]],start_time=time.time())
    if not lineage.exists():
        write(lineage,dict(schema=SCHEMA,audit_id=a.audit_id,root=root,report=report,versions=VERSIONS,
              reuse_from=a.reuse_from,origin_implementation_sha=IMPLEMENTATION,
              revision_commit=git('rev-parse','HEAD'),migration=MIGRATION))
    binding=root/'lineage.json'
    if binding.exists():
        require(read(binding)==read(lineage),'lineage binding conflict')
    else:
        require(not a.resume and not a.report_only,'missing lineage binding')
        write(binding,read(lineage))
    write(root/'owner.json',start)
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if a.report_only:
            from .report import publish
            publish(root,report,a.allow_incomplete)
            return
        if a.run:
            require(not (root/'tasks').exists(),'existing work requires --resume')
        plan=prepare(a,root,report)
        if not a.plan:
            from .scheduler import execute
            write(root/f"resources-{start['pid']}.json",plan['resources'])
            if a.resume and (root/'status.json').exists() and read(root/'status.json')['status']=='COMPLETE':
                from .evidence import intact
                if intact(root,report):
                    print('COMPLETE. Verified existing evidence.',flush=True)
                    return
            execute(a,root,report,start,plan['resources'])
    except BaseException as exc:
        trace=traceback.format_exc()
        write(root/f"error-{start['pid']}.json",dict(**start,error=trace))
        previous=read(root/'status.json') if (root/'status.json').exists() else {}
        plan_file=report/'REUSE_PLAN.json'
        if not plan_file.exists():
            write(plan_file,dict(status='BLOCKED',source=R1,error=trace[-2000:]))
        blocked=getattr(exc,'blocked_tasks',{})
        write(root/'status.json',dict(**start,status='BLOCKED',
              stage='admission' if blocked else previous.get('stage','identity'),
              failed=len(blocked) or 1,last_heartbeat=time.time(),error=trace[-2000:]))
        lines=['# BLOCKED','']
        if blocked:
            lines+=['r1 上游 512 个分片必须全部通过准入。禁止自动重算上游或继续使用下游缓存。','']
            for key,item in blocked.items():
                lines.append(f"- `{key}`　`{item['file']}`　{item['reason']}")
        lines+=['','```',trace,'```','']
        (report/'BLOCKERS.md').write_text('\n'.join(lines),encoding='utf8')
        raise


if __name__=='__main__':
    main()
