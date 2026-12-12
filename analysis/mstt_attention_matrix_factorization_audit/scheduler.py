"""Sequential stages, spawned CPU pools and content-addressed task receipts."""
import hashlib
import multiprocessing as mp
import os
import resource
import socket
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path

from .common import HERE, FREQS, digest, env, read, write, require, sha, shard

CTX = {}


def initialize(context,threads,groups,slots):
    cpus=groups[slots.get()]
    os.sched_setaffinity(0,cpus)
    os.environ.update(env(threads))
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from .capture import frozen
    from sklearn.decomposition import NMF
    from threadpoolctl import threadpool_info
    pools=threadpool_info()
    require(all(p['num_threads']<=threads for p in pools),pools)
    CTX.update(context,pools=pools,threads=threads,affinity=cpus)


def task(job):
    import torch
    from .capture import frozen, fingerprint, capture
    path=Path(job['path'])
    start=time.time()
    status={k:v for k,v in job.items() if k!='windows'}
    status.update(status='running',pid=os.getpid(),host=socket.gethostname(),start_time=start,
                  pools=CTX['pools'],affinity=CTX['affinity'])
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
            if job['stage'] in ('identity_qc','train_validation_capture','test_capture'):
                rows=capture(job,CTX,temp,progress)
            else:
                from .worker import process
                rows=process(job,CTX,temp,progress)
            after=fingerprint(model)
            require(before==after,'parameter/buffer mutation')
        require(len(rows)==job['expected_rows'],job['task_id'],len(rows),job['expected_rows'])
        write(temp/'rows.json',rows)
        temp.rename(dest)
        outputs={str(p):sha(p) for p in sorted(dest.iterdir())}
        status.update(status='completed',output_paths=list(outputs),output_hashes=outputs,
                      actual_rows=len(rows),qc_status='passed',model_before=before,model_after=after,
                      directory=str(dest),schema=1)
    except BaseException as exc:
        status.update(status='failed',error=traceback.format_exc(),transient=isinstance(exc,OSError))
    status.update(last_heartbeat=time.time(),elapsed_sec=time.time()-start,
                  rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(path/f"receipt-{job['attempt']}.json",status)
    write(path/'status.json',status)
    return status


def valid(job):
    path=Path(job['path'])/'status.json'
    if not path.exists():
        return None
    rec=read(path)
    if rec.get('status')!='completed':
        return None
    require(all(rec.get(k)==job[k] for k in ('task_id','code_hash','upstream','expected_rows',
            'candidate_ids','manifest_hash','rules_hash','checkpoint_hash','basis_hash')),'changed task',path)
    require(rec['schema']==1 and rec['actual_rows']==job['expected_rows'] and rec['qc_status']=='passed',path)
    for name,value in rec['output_hashes'].items():
        require(sha(name)==value,'corrupt output',name)
    require(len(read(Path(rec['directory'])/'rows.json'))==job['expected_rows'],path)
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
        self.records={}
        self.plan={}
        self.upstream=digest(self.identity)
        self.sources=['__init__.py','common.py','__main__.py','identity.py','capture.py','operators.py','scheduler.py']

    def stage(self,name,pool,jobs,files=()):
        self.sources=sorted(set(self.sources).union(files))
        src={f:sha(HERE/f) for f in self.sources}
        code=digest(src)
        workers,threads=self.res['pools'][pool]
        workers=min(workers,len(jobs))
        paths=self.ctx['paths']
        paths[name]={}
        completed={}
        pending=[]
        for j in jobs:
            key=j['key']
            j.update(stage=name,task_id=name+'/'+key,code_hash=code,
                     checkpoint_hash=self.identity['runs'][j['frequency']]['checkpoint_sha256'],
                     manifest_hash=self.identity['manifest_hash'],rules_hash=self.identity['rules_hash'],
                     basis_hash=self.ctx.get('basis_hash'),upstream=self.upstream)
            j.setdefault('candidate_ids',[])
            j.setdefault('scope',None)
            j.setdefault('expected_rows',len(j['windows']))
            path=self.root/'tasks'/name/key/digest(j)[:20]
            j['path']=str(path)
            rec=valid(j)
            if rec:
                completed[key]=rec
            else:
                if self.args.report_only:
                    raise ValueError(('missing',j['task_id']))
                j['attempt']=1+max([int(p.name.split('-')[1].split('.')[0]) for p in path.glob('attempt-*')]+[0])
                write(path/'status.json',dict(**j,status='pending'))
                pending.append(j)
        require(len({j['key'] for j in jobs})==len(jobs),name,'duplicate task')
        self.plan[name]=dict(tasks=len(jobs),workers=workers,threads=threads,source=src,
            dependencies=list(self.plan),expected_rows=sum(j['expected_rows'] for j in jobs),
            applications=sum(j.get('applications',0) for j in jobs),
            suffix=sum(j.get('suffix',0) for j in jobs),nmf=sum(j.get('nmf',0) for j in jobs))
        write(self.root/'plan.json',self.plan)
        print(name,len(completed),'/',len(jobs),workers,'x',threads,flush=True)
        if pending:
            self.pool(name,pending,completed,min(workers,len(pending)),threads,len(jobs))
        require(len(completed)==len(jobs),name)
        for key,r in sorted(completed.items()):
            paths[name][key]=r['directory']
            self.records[r['task_id']]=r
        self.upstream=digest([self.upstream,code,{k:r['output_hashes'] for k,r in completed.items()}])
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
        cpu_sets=[aff[i*t:i*t+t] for i in range(workers)]
        if aff==list(range(128)) and t>1:
            width=64//workers
            cpu_sets=[(list(range(i*width,(i+1)*width))+list(range(64+i*width,64+(i+1)*width)))[:t]
                      for i in range(workers)]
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
                            j.update(retries=j.get('retries',0)+1,attempt=j['attempt']+1)
                            pending.append(j)
                        else:
                            raise RuntimeError(rec['error'])
                    if time.time()-tick>=20:
                        tick=time.time()
                        states=[read(Path(j['path'])/'status.json') for j in active.values()]
                        snapshot=dict(**self.start,status='running',stage=name,completed=len(completed),total=total,
                          active=[{k:r.get(k) for k in ['task_id','pid','windows_done','matrices_done','rss_peak_kib']}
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
            rows=read(Path(path)/'rows.json')
            for w,r in zip(g,rows,strict=True):
                require(w['uid']==r['uid'],k)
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

