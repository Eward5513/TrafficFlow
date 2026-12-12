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

from .common import HERE, env, read, write, require, catalog, digest, sha, FREQS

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
    cfg.update(random_seed=a.random_seed,batch_size=a.batch_size,
        fit_positions=[0,5,11],nmf_restarts=2,pcp_lambda='1/sqrt(N)',draws=[1,2],
        discovery='best inflow, smallest delta<=.01 and eAV<=.05 else best eAV, largest',
        expand='all remaining if none pass all12',confirm='smallest pass and best inflow',
        mechanism='best five seed validation inflow, lower budget then id',
        probability='nonnegative and row max error <= row_tol',pca_constant_alias='train_mean_only',
        strata='train mean inflow tertiles, last observed inflow 0,1-2,>=3',
        dtype='FP32 native, AV, replay. FP64 accumulated statistics and anchor spectra')
    cat=catalog(cfg)
    print('Checking saved checkpoint and data identities',flush=True)
    identity,days=inputs(cfg)
    windows=manifests(cfg,identity,days)
    sources={str(p.relative_to(dr.code_root())):sha(p) for folder in
             ['MSTT','reimplementation/common','analysis/mstt_time_decomposition']
             for p in (dr.code_root()/folder).rglob('*.py')}
    sources.update({p:sha(p) for p in ['data_root.py','task_runtime.py']})
    base=git('rev-parse','HEAD')
    identity.update(audit_id=a.audit_id,reference_sha='ee309d787e4869d7f9617cf7c6e74fa36d7469ce',
        parent_sha=git('log','-1','--format=%P','--diff-filter=A','--',str(HERE/'__init__.py')).split(' ')[0] or base,
        host=socket.gethostname(),branch=git('branch','--show-current'),roots=dr.runtime_roots(),
        python=sys.executable,rules_hash=digest(cfg),catalog_hash=digest(cat),
        manifest_hash=digest(windows),production_hash=digest(sources))
    require(identity['host']=='cpu2' and identity['branch']=='dev/cpu2','worktree')
    plan=dict(resources=resources(a),windows={k:len(v) for k,v in windows.items()},
        shards=dict(train=80,validation=80,test=100,bases=16),native_forward=780,
        qc_extra_forward=48,anchor_svd=384,pcp=96,pcp_svt_cap=28800,
        discovery=dict(applications=12672,suffix_primary=3168,nmf=960),
        full_seed42_initial_max=76032,full_seed42_expanded_max=152064,
        selected_five_seed_caps=dict(configs=88,applications=570240,nmf=51840,suffix=23760),
        spectrum_views_evaluation=8640,all_history_svd_pairs=25920,
        dates={k:days[k] for k in ('train','validation','test')})
    for name,obj in [('IDENTITY',identity),('CATALOG',dict(primary=cat,baseline=__import__(
            __package__+'.common',fromlist=['BASE']).BASE)),('RULES',cfg),
            *(('manifests/'+('train_fit' if k=='train' else k),v) for k,v in windows.items())]:
        path=report/(name+'.json')
        if path.exists():
            require(digest(read(path))==digest(obj),'changed identity, use new audit ID',name)
        else:
            write(path,obj)
    if not (report/'PLAN.json').exists():
        write(report/'PLAN.json',plan)
    print('Manifest',plan['windows'],plan['resources']['pools'],flush=True)
    return plan


def main():
    p=argparse.ArgumentParser()
    actions=p.add_mutually_exclusive_group(required=True)
    for k in ['plan','run','resume','status','report-only']:
        actions.add_argument('--'+k,action='store_true')
    p.add_argument('--audit-id',default='cpu2-e-attention-matrix-factorization-20261212')
    p.add_argument('--artifact-root',type=Path,default=dr.tmp_root()/'trafficflow/audits')
    p.add_argument('--report-root',type=Path,default=HERE/'report/cpu2')
    p.add_argument('--config',type=Path,default=HERE/'configs/default_cpu2.json')
    for k,v in [('cpu-budget',120),('light-workers',24),('light-threads',5),('extract-workers',12),
                ('extract-threads',8),('heavy-workers',8),('heavy-threads',15),('batch-size',1),('random-seed',42)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--allow-incomplete',action='store_true')
    p.add_argument('--through',help='stop at a named stage, leaving an incomplete audit')
    a=p.parse_args()
    require(re.fullmatch('[a-zA-Z0-9_-]+',a.audit_id) and a.batch_size==1,a.audit_id,a.batch_size)
    root=(a.artifact_root/a.audit_id).resolve()
    report=(a.report_root/a.audit_id).resolve()
    require(root.is_relative_to(dr.tmp_root()) and report.is_relative_to(dr.code_root()),root,report)
    if a.status:
        print((root/'status.json').read_text() if (root/'status.json').exists() else 'No run status')
        return
    root.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    lock=(root/'coordinator.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(runtime_env(),MPLCONFIGDIR=str(root/'mpl'))
    start=dict(pid=os.getpid(),host=socket.gethostname(),audit_id=a.audit_id,
               process_start=Path('/proc/self/stat').read_text().split()[21],
               command=[sys.executable,'-m',__package__,*sys.argv[1:]],start_time=time.time())
    write(root/'owner.json',start)
    try:
        if a.report_only:
            from .report import publish
            publish(root,report,a.allow_incomplete)
            return
        if a.run:
            require(not (root/'tasks').exists(),'existing work requires --resume')
        plan=prepare(a,root,report)
        if not a.plan:
            from .scheduler import execute
            execute(a,root,report,start,plan['resources'])
    except BaseException:
        trace=traceback.format_exc()
        write(root/f"error-{start['pid']}.json",dict(**start,error=trace))
        write(root/'status.json',dict(**start,status='BLOCKED',error=trace[-2000:]))
        (report/'BLOCKERS.md').write_text('# BLOCKED\n\n```\n'+trace+'\n```\n')
        raise


if __name__=='__main__':
    main()
