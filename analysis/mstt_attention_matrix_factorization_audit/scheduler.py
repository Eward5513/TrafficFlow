"""Sequential stages, spawned CPU pools and content-addressed task receipts."""
import hashlib
import multiprocessing as mp
import os
import shutil
import resource
import socket
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path

from .common import HERE, FREQS, digest, env, read, write, require, sha, shard

from .protocol import SCHEMA, VERSIONS, REPLAY_STAGES, LEGACY_COUNTS, R1
from .artifacts import view, read_rows, contained, inputs_for, origin_files, artifact
from .lineage import metadata, inspect_origin, source_inputs

CTX = {}

STAGE_SOURCES = {
    'capture': ('capture.py','operators.py','identity.py'),
    'basis': ('bases.py','worker.py'),
    'spectrum': ('spectra.py','stages.py'),
    'matrix_operator': ('decompositions.py','rows.cpp'),
    'suffix_replay': ('interventions.py',),
    'score': ('metrics.py','decisions.py'),
    'selection': ('selection.py',),
    'cost': ('cost.py',),
    'report': ('report.py','evidence.py','figures.py','tables.py'),
}


def affinity_sets(affinity, workers, threads):
    sets = [affinity[i*threads:(i+1)*threads] for i in range(workers)]
    require(all(len(x)==threads for x in sets) and
            len(set().union(*sets))==workers*threads,'invalid CPU assignment',sets)
    return sets


def inspect_job(spec):
    if 'input_hashes' in spec:
        source_inputs(spec)
    return inspect_origin(spec)


def admit(p):
    if not p.args.reuse_from:
        return {}
    specs=metadata(p.report,p.ws)
    workers,t=p.res['pools']['light']
    affinity=affinity_sets(p.res['affinity'],workers,t)
    ctx=mp.get_context('spawn')
    slots=ctx.Queue()
    for i in range(workers):
        slots.put(i)
    results={}
    os.environ.update(env(t))
    try:
        with ProcessPoolExecutor(workers,mp_context=ctx,initializer=initialize,
                initargs=({},t,affinity,slots)) as pool:
            remaining={pool.submit(inspect_job,s):k for k,s in specs.items()}
            tick=0
            while remaining:
                done,_=wait(remaining,timeout=20,return_when=FIRST_COMPLETED)
                for future in done:
                    key=remaining.pop(future)
                    results[key]=future.result()
                if time.time()-tick>=20:
                    tick=time.time()
                    write(p.root/'status.json',dict(**p.start,status='running',stage='admission',
                          completed=len(results),total=len(specs),pending=len(remaining),last_heartbeat=tick))
    finally:
        os.environ.update(env(1))
    # A regenerated basis may differ by a rotation. Never mix its coordinates
    # with projections computed using the old basis for this frequency.
    blocked=[stage for stage in LEGACY_COUNTS if all(v['reuse_kind']=='regenerate'
             for k,v in results.items() if k.startswith(stage+'/'))]
    invalid_basis={specs[k]['receipt']['frequency'] for k,v in results.items()
                   if k.startswith('bases/') and v['reuse_kind']=='regenerate'}
    for key,v in results.items():
        r=specs[key]['receipt']
        if r['stage'] in ('train_shared','discovery') and r['frequency'] in invalid_basis and v['reuse_kind']=='rescore':
            results[key]=dict(reuse_kind='regenerate',origin_task_id=key,reason='basis unavailable')
    write(p.report/'REUSE_PLAN.json',dict(status='BLOCKED' if blocked else 'ADMITTED',source=R1,tasks=results,excluded={'depth':'no completed r1 receipts'},
          workers=workers,threads=t,affinity=affinity,blocked_stages=blocked))
    require(not blocked,'BLOCKED entire legacy stage failed admission',blocked)
    return results


def reused_rows(job,model,progress):
    from .capture import scope_qc
    import torch
    files=origin_files(job)
    rows=read_rows(files)
    if job['reuse_kind']=='scope_qc':
        for i,r in enumerate(rows):
            z=torch.load(artifact(files,r['uid']+'.pt'),map_location='cpu',weights_only=True,mmap=True)
            r['qc'].extend(scope_qc(model,z))
            r.update(reused_full_forward=r['full_forward'],reused_suffix=r['suffix'],full_forward=0,suffix=1)
            progress(i+1,0)
    return rows


def initialize(context,threads,groups,slots):
    cpus=groups[slots.get()]
    os.sched_setaffinity(0,cpus)
    require(sorted(os.sched_getaffinity(0))==sorted(cpus) and len(cpus)==threads, 'worker affinity')
    os.environ.update(env(threads))
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from .capture import frozen
    from sklearn.decomposition import NMF
    from threadpoolctl import threadpool_info
    require(torch.get_num_threads()==threads and torch.get_num_interop_threads()==1
            and os.environ['CUDA_VISIBLE_DEVICES']=='','worker threads/device')
    pools=threadpool_info()
    require(all(p['num_threads']<=threads for p in pools),pools)
    CTX.update(context,pools=pools,threads=threads,affinity=cpus)


def task(job):
    import torch
    from .capture import frozen, fingerprint, capture
    path=Path(job['path'])
    start=time.time()
    status={k:v for k,v in job.items() if k!='windows'}
    status.update(status='running',pid=os.getpid(),process_start=Path('/proc/self/stat').read_text().split()[21],
                  host=socket.gethostname(),start_time=start,
                  pools=CTX['pools'],affinity=CTX['affinity'],torch_threads=torch.get_num_threads(),
                  torch_interop=torch.get_num_interop_threads(),thread_env={k:os.environ[k] for k in env(1)})
    def progress(w,m):
        now=time.time()
        status.update(elapsed_sec=now-start,windows_done=w,matrices_done=m,
                      rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if now-status.get('last_heartbeat',0)>15:
            status.update(last_heartbeat=now)
            write(path/'status.json',status)
    progress(0,0)
    temp=path/f"attempt-{job['attempt']}.partial"
    dest=temp.with_suffix('')
    try:
        temp.mkdir()
        with torch.inference_mode():
            model=frozen(CTX['identity']['runs'][job['frequency']]['run_dir'])[1]
            before=fingerprint(model)
            if job.get('origin'):
                require(before==job['origin']['origin_model_hash'],'model mismatch',job['task_id'])
            if job['reuse_kind'] in ('reference','scope_qc'):
                rows=reused_rows(job,model,progress)
            elif job['stage'] in ('identity_qc','train_validation_capture','test_capture'):
                rows=capture(job,CTX,temp,progress)
            else:
                from .worker import process
                rows=process(job,CTX,temp,progress)
            after=fingerprint(model)
            require(before==after,'parameter/buffer mutation')
        require(len(rows)==job['expected_rows'],job['task_id'],len(rows),job['expected_rows'])
        if job['reuse_kind']=='reference':
            write(temp/'reference.json',dict(origin_hash=digest(job['origin']),rows=len(rows)))
        else:
            write(temp/'rows.json',rows)
        temp.rename(dest)
        outputs={str(p):sha(p) for p in sorted(dest.iterdir())}
        status.update(status='completed',output_paths=list(outputs),output_hashes=outputs,
                      actual_rows=len(rows),qc_status='passed',model_before=before,model_after=after,
                      directory=str(dest),schema=SCHEMA)
    except BaseException as exc:
        status.update(status='failed',error=traceback.format_exc(),transient=isinstance(exc,OSError))
    status.update(last_heartbeat=time.time(),elapsed_sec=time.time()-start,
                  rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(path/f"receipt-{job['attempt']}.json",status)
    write(path/'status.json',status)
    return status


def valid(job,root):
    path=Path(job['path'])/'status.json'
    if not path.exists():
        return None
    rec=read(path)
    if rec.get('status')!='completed':
        return None
    require(all(rec.get(k)==job[k] for k in ('task_id','code_hash','upstream','expected_rows',
            'candidate_ids','manifest_hash','rules_hash','checkpoint_hash','basis_hash')),'changed task',path)
    require(rec['schema']==SCHEMA and rec.get('origin')==job.get('origin') and rec['actual_rows']==job['expected_rows'] and rec['qc_status']=='passed',path)
    require(rec['path']==job['path'] and rec['directory']==str(path.parent/f"attempt-{rec['attempt']}"),
            'attempt mismatch',path)
    require(read(path.parent/f"receipt-{rec['attempt']}.json")==rec, 'receipt mismatch',path)
    view(rec,root)
    require(rec['model_before']==rec['model_after'] and rec['versions']==job['versions']
            and rec['inputs']==job['inputs'] and rec['reuse_kind']==job['reuse_kind']
            and set(rec['output_paths'])==set(rec['output_hashes']),'receipt mismatch',path)
    for name,value in rec['output_hashes'].items():
        if not Path(name).is_file() or sha(name)!=value:
            write(path.parent/f"invalid-{rec['attempt']}.json",dict(reason='missing or corrupt',file=name))
            return None
    require(len(read_rows(view(rec,root)))==job['expected_rows'],path)
    return rec


def job_for(ws,**extra):
    w=ws[0]
    return dict(frequency=w['frequency'],split=w['split'],date=w['date'],sampling_seed=w['sampling_seed'],
                windows=ws,key=shard(w),**extra)


def groups(windows):
    result=defaultdict(list)
    for w in windows:
        result[shard(w)].append(w)
    return result


class Pipeline:
    def __init__(self,a,root,report,start,res):
        self.root,self.report,self.start,self.res=root,report,start,res
        self.args=a
        self.identity=read(report/'IDENTITY.json')
        self.ctx=dict(root=root,report=report,identity=self.identity,config=read(report/'RULES.json'),
                      cat=read(report/'CATALOG.json')['primary'],paths={})
        self.ws={s:read(report/'manifests'/(s+'.json')) for s in ['train_fit','validation','test','anchors','donor_pairs']}
        self.windows={w['uid']:w for split in ('train_fit','validation','test') for w in self.ws[split]}
        self.records={}
        self.plan={}
        self.upstream=digest(self.identity)
        self.sources=['__init__.py','common.py','__main__.py','protocol.py','artifacts.py',
                      'scheduler.py','lineage.py',*STAGE_SOURCES['capture']]
        self.origins=admit(self)
        self.reuse_records={}
        if not self.origins:
            write(report/'REUSE_PLAN.json',dict(source=None,tasks={}))
        self.ctx['versions']=VERSIONS

    def stage(self,name,pool,jobs,files=()):
        components=['capture']
        if name not in ('identity_qc','train_validation_capture','test_capture'):
            components+=['basis']
        if name not in ('identity_qc','train_validation_capture','test_capture','bases'):
            components+=['spectrum']
        if name in REPLAY_STAGES or name in ('nmf_diagnostic','depth','extension','validation_all_seeds',
                                              'test_all_history','mechanism','cost'):
            components+=['matrix_operator','suffix_replay','score','selection']
        if name=='cost':
            components+=['cost']
        sources=sorted(set(self.sources).union(files,*(STAGE_SOURCES[k] for k in components)))
        src={f:sha(HERE/f) for f in sources}
        code=digest(src)
        workers,threads=self.res['pools'][pool]
        workers=min(workers,len(jobs))
        paths=self.ctx['paths']
        paths[name]={}
        completed={}
        pending=[]
        roster={j['key']:dict(windows=[w['uid'] for w in j['windows']],
                candidates=j.get('candidate_ids',[]),scopes=j.get('scopes',{})) for j in jobs}
        saved=self.root/'rosters'/(name+'.json')
        if saved.exists():
            require(read(saved)==roster,'conflicting candidate roster',name)
        else:
            write(saved,roster)
        for j in jobs:
            key=j['key']
            j.update(stage=name,task_id=name+'/'+key,code_hash=code,
                     checkpoint_hash=self.identity['runs'][j['frequency']]['checkpoint_sha256'],
                     manifest_hash=self.identity['manifest_hash'],rules_hash=self.identity['rules_hash'],
                     basis_hash=self.ctx.get('basis_hash') if name!='test_capture' else None,
                     window_ids=[w['uid'] for w in j['windows']])
            j.setdefault('candidate_ids',[])
            j.setdefault('scope',None)
            j.setdefault('expected_rows',len(j['windows']))
            origin=self.origins.get(j['task_id'])
            j.update(reuse_kind='measured',versions={k:VERSIONS[k] for k in components},
                     freeze_hash=self.ctx.get('freeze_hash'),consumer_audit_id=self.args.audit_id)
            if origin and origin['reuse_kind']!='regenerate':
                j.update(origin=origin,reuse_kind=origin['reuse_kind'])
                if j['reuse_kind']=='rescore':
                    j.update(imported_applications=j['applications'],applications=0,
                             imported_nmf=j['nmf'],nmf=0)
            if name=='identity_qc':
                j['suffix']=3 if j['reuse_kind']=='scope_qc' else 9
            j['inputs']=inputs_for(j,paths,self.windows,self.ctx.get('levels'))
            j['upstream']=digest([self.identity,j['inputs'],j.get('origin'),j['freeze_hash']])
            path=contained(self.root/'tasks'/name/key/digest(j)[:20],self.root)
            j['path']=str(path)
            rec=valid(j,self.root)
            if rec:
                completed[key]=rec
            else:
                j['attempt']=1+max([int(p.name.split('-')[1].split('.')[0]) for p in path.glob('attempt-*')]+[0])
                write(path/'status.json',dict(**j,status='pending'))
                pending.append(j)
        require(len({j['key'] for j in jobs})==len(jobs),name,'duplicate task')
        needed=sum(j.get('applications',0)*(1406*(24+4)*4+4096) for j in pending)
        if name in ('depth','extension'):
            needed+=len(pending)*3*44*2*128*(2*1406+1)*4
        if name in ('identity_qc','train_validation_capture','test_capture','bases'):
            needed+=sum(256<<20 for j in pending if j['reuse_kind']=='measured')
        if name.endswith('_geometry'):
            needed+=len(pending)*(12<<20)
        free=shutil.disk_usage(self.root).free
        require(not pending or free>needed+(2<<30),'insufficient TMP space',name,needed,free)
        self.plan[name]=dict(tasks=len(jobs),workers=workers,threads=threads,source=src,
            versions={k:VERSIONS[k] for k in components},estimated_new_bytes=needed,free_bytes=free,
            tasks_reused=sum(j['reuse_kind']!='measured' for j in jobs),
            imported_applications=sum(j.get('imported_applications',0) for j in jobs),
            imported_nmf=sum(j.get('imported_nmf',0) for j in jobs),
            task_inputs={j['task_id']:j['upstream'] for j in jobs},
            dependencies=list(self.plan),expected_rows=sum(j['expected_rows'] for j in jobs),
            applications=sum(j.get('applications',0) for j in jobs),
            suffix=sum(j.get('suffix',0) for j in jobs),nmf=sum(j.get('nmf',0) for j in jobs))
        write(self.root/'plan.json',self.plan)
        print(name,len(completed),'/',len(jobs),workers,'x',threads,flush=True)
        if pending:
            for kind,resource_name in [('reference','light'),('scope_qc','serial'),
                                       ('rescore','extract'),('measured',pool)]:
                batch=[j for j in pending if j['reuse_kind']==kind]
                if batch:
                    limit,t=self.res['pools'][resource_name]
                    self.pool(name,batch,completed,min(limit,len(batch)),t,len(jobs))
        require(len(completed)==len(jobs),name)
        for key,r in sorted(completed.items()):
            paths[name][key]=view(r,self.root)
            self.reuse_records[r['task_id']]={k:r.get(k) for k in ('reuse_kind','origin','code_hash',
                'rules_hash','versions','output_hashes','imported_applications','applications','nmf',
                'imported_nmf','suffix','upstream','model_before','model_after','affinity','pools')}
            self.records[r['task_id']]=r
        # Freeze the protocol and inputs, keeping wall times and attempts out of selection.
        self.upstream=digest([self.upstream,code,self.plan[name]['task_inputs']])
        write(self.report/'REUSE_RECEIPTS.json',self.reuse_records)
        write(self.root/'receipts.json',self.records)
        write(self.root/'status.json',dict(**self.start,stage=name,completed=len(jobs),total=len(jobs),
                                          status='INCOMPLETE',last_heartbeat=time.time()))
        if name==self.args.through:
            raise StageStop()

    def pool(self,name,pending,completed,workers,t,total):
        context=mp.get_context('spawn')
        slots=context.Queue()
        for n in range(workers):
            slots.put(n)
        aff=self.res['affinity']
        cpu_sets=affinity_sets(aff,workers,t)
        tick=time.time()
        os.environ.update(env(t))
        try:
            with ProcessPoolExecutor(workers,mp_context=context,initializer=initialize,
                    initargs=(self.ctx,t,cpu_sets,slots)) as executor:
                active={}
                while pending or active:
                    while pending and len(active)<workers:
                        job=pending.pop(0)
                        active[executor.submit(task,job)]=job
                    done,_=wait(active,timeout=max(0,20-(time.time()-tick)),return_when=FIRST_COMPLETED)
                    for fut in done:
                        j=active.pop(fut)
                        rec=fut.result()
                        if rec['status']=='completed':
                            completed[j['key']]=rec
                        elif rec['transient'] and j.get('retries',0)<2:
                            j.setdefault('retry_reasons',[]).append(rec['error'])
                            j.update(retries=j.get('retries',0)+1,attempt=j['attempt']+1)
                            pending.append(j)
                        else:
                            write(self.root/'failure.json',dict(stage=name,failed=1,completed=len(completed),
                                  pending=total-len(completed)-1,task_id=j['task_id'],error=rec['error']))
                            raise RuntimeError(rec['error'])
                    if time.time()-tick>=20:
                        tick=time.time()
                        states=[read(Path(j['path'])/'status.json') for j in active.values()]
                        snapshot=dict(**self.start,status='running',stage=name,completed=len(completed),total=total,
                          pending=total-len(completed)-len(states),failed=0,
                          remaining_applications=self.plan[name]['applications']-
                              sum(r.get('applications',0) for r in completed.values()),
                          remaining_suffix=self.plan[name]['suffix']-sum(r.get('suffix',0) for r in completed.values()),
                          completed_imports=sum(bool(r.get('origin')) for r in completed.values()),
                          active=[{k:r.get(k) for k in ['task_id','pid','process_start','reuse_kind','windows_done','matrices_done','rss_peak_kib']}
                                  for r in states],last_heartbeat=tick,elapsed_sec=tick-self.start['start_time'])
                        write(self.root/'status.json',snapshot)
                        with (self.root/'progress.jsonl').open('a') as f:
                            import json
                            print(json.dumps(snapshot),file=f)
                        print(name,len(completed),'/',total,flush=True)
        finally:
            os.environ.update(env(1))

    def capture(self,test=False):
        ws=self.ws['test'] if test else self.ws['train_fit']+self.ws['validation']
        anchors=groups(self.ws['anchors'])
        if not test:
            self.stage('identity_qc','serial',[job_for(g,suffix=6) for g in anchors.values()])
        stage='test_capture' if test else 'train_validation_capture'
        self.stage(stage,'extract',[job_for(g) for k,g in groups(ws).items() if k not in anchors])
        labels=defaultdict(set)
        hashes={}
        for k,g in groups(ws).items():
            path=self.ctx['paths']['identity_qc' if k in anchors else stage][k]
            rows=read_rows(path)
            for w,r in zip(g,rows,strict=True):
                require(w['uid']==r['uid'] and {name:r['files'][name] for name in ('x','y')}==
                        self.records[('identity_qc' if k in anchors else stage)+'/'+k]['inputs'],k,'capture inputs')
                labels[w['date'],w['target_slot']].add(r['y_sha'])
                hashes[w['frequency'],w['date']]=r['files']
        require(all(len(v)==1 for v in labels.values()),'labels differ across seed/frequency')
        if not test:
            for f in FREQS:
                d=hashlib.sha256()
                for kind,key in [('all_sp_c','x'),('all','y')]:
                    for day in read(self.report/'PLAN.json')['dates']['train']:
                        d.update(f"{kind}/{day}:{hashes[f,day][key]}".encode())
                require(d.hexdigest()==self.identity['runs'][f]['train_sha'],f,'training SHA',d.hexdigest())


class StageStop(Exception):
    pass


def execute(a,root,report,start,res):
    p=Pipeline(a,root,report,start,res)
    try:
        p.capture()
        from .stages import remaining
        remaining(p)
    except StageStop:
        print('Stage boundary. INCOMPLETE.',flush=True)
