"""Detached, lock-protected CPU2 controller and its private stage worker."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import fcntl
import platform
import shutil
import socket
import sys
import time
import traceback
from uuid import uuid4
from .common import *

MODULE = 'analysis.mstt_observation_correction.signal_bounds'
COMMAND = [sys.executable,'-B','-u','-m',MODULE]
LIMITS = {'extract':24,'features':29,'fit':4,'act':5,'validation':20,'test':20}
MEM = {'extract':10,'features':3,'fit':5,'act':4,'validation':6,'test':6,'report':16,'delivery':4,'commit':8}
GIB = 1<<30
STOP = OPS/'STOP'

def read_limit(path):
    return path.read_text().strip() if path.is_file() else 'max'

def resources():
    cg = Path('/sys/fs/cgroup')
    rel = next((r[3:] for r in Path('/proc/self/cgroup').read_text().splitlines() if r.startswith('0::')),'/')
    group = cg/rel.lstrip('/')
    cpu = len(os.sched_getaffinity(0))
    avail = int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
    caps = {}
    while group.is_relative_to(cg):
        q = read_limit(group/'cpu.max')
        m = read_limit(group/'memory.max')
        caps[str(group)] = [q,m]
        if not q.startswith('max'):
            a,b = map(int,q.split())
            cpu = min(cpu,max(1,a//b))
        if m!='max':
            avail = min(avail,int(m)-int(read_limit(group/'memory.current')))
        group = group.parent
    def pressure(k):
        file = Path('/proc/pressure')/k
        return float(file.read_text().split()[1].split('=')[1]) if file.is_file() else 0
    return dict(affinity=len(os.sched_getaffinity(0)),cpus=cpu,cgroup=caps,available_gib=int(avail/GIB),
                load=os.getloadavg()[0],io=pressure('io'),cpu_pressure=pressure('cpu'),threads=1,
                free_gib={str(p):int(shutil.disk_usage(p).free/GIB) for p in (ROOT,dr.tmp_root(),dr.output_root())})

def capacity(stage,res,active):
    reserve = min(32,max(2,res['available_gib']//8))
    ceiling = LIMITS.get(stage,1)
    caps = dict(stage=ceiling,affinity=max(1,res['cpus']-4),
                memory=max(0,(res['available_gib']-reserve)//MEM.get(stage,4)))
    if res['cpu_pressure']>65 or res['load']>1.25*res['cpus']:
        caps['cpu_busy']=active
    if res['io']>70:
        caps['io_busy']=active
    if stage=='extract' and res['io']>35:
        caps['io_throttle']=8
    return min(caps.values()),caps

def fingerprints():
    extra = ROOT/'analysis/mstt_auto_functional_routing/oracle_learnability'
    files = [*HERE.glob('*.py'),HERE/'scan.cpp',HERE/'FIELDS.md',ROOT/'data_root.py',
             extra/'protocol.py',extra/'delivery.py',SRC/'simulation/build_tls_3s.py']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}

def signature(stage,key,plan,deps):
    relevant = {'common.py'}
    relevant.update(dict(inventory=['inventory.py','scan.cpp','build_tls_3s.py','data_root.py'],
        extract=['extract.py','scan.cpp'],spacing=['extract.py'],features=['bounds.py'],fit=['bounds.py'],
        act=['bounds.py'],validation=['score.py','coverage.py'],test=['score.py','coverage.py'],seal=['score.py'],
        report=['summary.py','report.py','FIELDS.md'],delivery=['report.py','delivery.py'],
        commit=['report.py','delivery.py'])[stage])
    code = {k:v for k,v in plan['code'].items() if Path(k).name in relevant|{'protocol.py'}}
    return digest([stage,key,code,plan['roots'],deps])

def inventory_unchanged(folder):
    for p,row in read(folder/'inputs.json')['files'].items():
        file = Path(p)
        if not file.is_file() or [file.stat().st_size,file.stat().st_mtime_ns]!=[row['bytes'],row['mtime_ns']]:
            return False
    return True

def verified(stage,key,sig):
    p = OPS/'receipts'/stage/(key+'.json')
    if not p.exists():
        return False
    rec = read(p)
    if rec['signature']!=sig:
        return False
    folder = Path(rec['folder'])
    for row in rec['files']:
        item = folder/row['path']
        if not item.is_file() or item.stat().st_size!=row['bytes'] or sha(item)!=row['sha256']:
            return False
    if stage=='inventory':
        return inventory_unchanged(folder)
    if stage in ("delivery", "commit"):
        from experiment_delivery import accepted
        info = read(folder/(stage+".json"))
        if not accepted(info.get("delivery"), committed=stage == "commit"):
            return False
        if stage == "commit" and (not (OPS/"commit.json").exists() or read(OPS/"commit.json") != info):
            return False
    if stage=='delivery':
        from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import verify_archive
        dest = Path(read(folder/'delivery.json')['path'])
        if not dest.is_dir():
            return False
        verify_archive(dest,read(dest/'artifact_manifest.json')['files'])
    return True

def execute(stage,key,split,folder):
    if stage=='inventory':
        from .inventory import inventory
        inventory(folder)
    elif stage in ('extract','spacing'):
        from .extract import extract,calibrate
        if stage=='extract':
            extract(folder,key,split)
        else:
            calibrate(folder)
    elif stage in ('features','fit','act'):
        from .bounds import features,fitted,apply
        if stage=='fit':
            fitted(folder,key)
        else:
            (features if stage=='features' else apply)(folder,key,split)
    elif stage in ('validation','test','seal'):
        from .score import score,seal
        if stage=='seal':
            seal(folder)
        else:
            f,seed = key.split('_')
            score(folder,f,int(seed),stage)
    else:
        from .report import report,delivery,commit
        {'report':report,'delivery':delivery,'commit':commit}[stage](folder)

def worker(attempt):
    req = read(attempt/'request.json')
    stage,key,split = req['task']
    folder = OUT/'products'/stage/key/attempt.name
    try:
        folder.mkdir(parents=True)
        require(fingerprints()==read(OPS/'plan.json')['code'],'running code changed')
        note(phase='start',task=req['task'],folder=str(folder))
        execute(stage,key,split,folder)
        files = [dict(path=str(p.relative_to(folder)),bytes=p.stat().st_size,sha256=sha(p))
                 for p in sorted(folder.rglob('*')) if p.is_file()]
        require(files and read(OPS/'plan.json')['code']==fingerprints(),'empty or changed work')
        write(OPS/'receipts'/stage/(key+'.json'),dict(**req,folder=str(folder),files=files,finished=now()))
        note(phase='complete',task=req['task'])
    except BaseException as exc:
        from experiment_delivery import audit_failure
        audit_failure(AREA.name, exc, batch=BATCH, key=stage+'/'+key)
        write(attempt/'failure.json',dict(task=req['task'],folder=str(folder),time=now(),error=traceback.format_exc()))
        raise

def pipeline(days):
    all_days = [(d,s) for s in SPLITS for d in days[s]]
    def batch(stage,keys,parents):
        return [(stage,k,s,parents(k,s)) for k,s in keys]
    def one(stage,parents=()):
        return [(stage,'all','',list(parents))]
    train = days['train']
    fits = [('fit',f) for f in FREQ]
    yield one('inventory')
    yield batch('extract',all_days,lambda k,s:[('inventory','all')])
    yield one('spacing',[('extract',d) for d in train])
    yield batch('features',all_days,lambda k,s:[('spacing','all'),('extract',k)])
    yield batch('fit',[(f,'train') for f in FREQ],lambda k,s:[('features',d) for d in train])
    for split in SPLITS[1:]:
        lock = [('seal','all')] if split=='test' else []
        yield batch('act',[(d,split) for d in days[split]],lambda k,s:[('features',k)]+fits+lock)
        yield batch(split,[(f'{f}_{seed}',split) for f,seed in groups(split)],lambda k,s:[('act',d) for d in days[s]])
        if split=='validation':
            yield one('seal',[(split,f'{f}_{s}') for f,s in groups(split)])
    yield one('report',[('test',f'{f}_{s}') for f,s in groups('test')])
    yield one('delivery',[('report','all')])
    yield one('commit',[('delivery','all')])

def process_info(pid):
    result = []
    for p in [pid,*map(int,Path(f'/proc/{pid}/task/{pid}/children').read_text().split())]:
        try:
            io = {r.split(':')[0]:int(r.split(':')[1]) for r in Path(f'/proc/{p}/io').read_text().splitlines()}
            stat = Path(f'/proc/{p}/stat').read_text().split()
            result.append(dict(pid=p,state=stat[2],ticks=int(stat[13])+int(stat[14]),read_bytes=io['read_bytes'],
                               rchar=io['rchar'],wchan=Path(f'/proc/{p}/wchan').read_text().strip()))
        except (FileNotFoundError,ProcessLookupError):
            continue
    return result

def controller(fd,resume):
    require(socket.gethostname().split('.')[0]=='cpu2' and git('branch','--show-current')==BRANCH,'host or branch')
    dr.assert_code_and_data_separated()
    require(not git('status','--porcelain','--',str(HERE)), 'uncommitted audit code')
    days = dates()
    graph = list(pipeline(days))
    roots = {k:os.environ[k] for k in ('TRAFFICFLOW_TMP_ROOT','TRAFFICFLOW_CODE_ROOT','TRAFFICFLOW_DATA_ROOT','TRAFFICFLOW_OUTPUT_ROOT')}
    mounts = {k:subprocess.check_output(['findmnt','-T',v,'-n','-o','TARGET,SOURCE,FSTYPE'],text=True).strip() for k,v in roots.items()}
    res = resources()
    plan = dict(batch=BATCH,host=socket.gethostname(),started=now(),branch=BRANCH,head=git('rev-parse','HEAD'),
                pid=os.getpid(),python=sys.executable,version=platform.python_version(),numpy=np.__version__,
                roots=roots,mounts=mounts,resources=res,code=fingerprints(),days=days,frequencies=FREQ,
                counts={s:len(days[s])*len(groups(s)) for s in SPLITS},prediction_blocks=180,
                tasks=graph,limits=LIMITS,memory_per_task_gib=MEM,policy=POLICY)
    require(list(plan['counts'].values())==[80,80,100],plan['counts'])
    require(res['free_gib'][str(dr.tmp_root())]>160 and res['free_gib'][str(dr.output_root())]>100
            and shutil.disk_usage(ROOT).free>12_000_000,'insufficient disk space')
    write(OPS/'plan.json',plan)
    write(OPS/'plans'/(uuid4().hex+'.json'),plan)
    print(now(),'plan',plan['head'],plan['counts'],res,flush=True)
    completed,failed = {},{}
    total = sum(map(len,graph))
    def status(phase,stage,live=None,queue=0,**extra):
        write(OPS/'status.json',dict(pid=os.getpid(),heartbeat=now(),phase=phase,stage=stage,head=plan['head'],
              running=live or {},queued=queue,total=total,completed=len(completed),failures=failed,
              remaining=total-len(completed)-len(failed)-len(live or {}),**extra))
    for tasks in graph:
        stage = tasks[0][0]
        live,pending,retries = {},[],{}
        for st,key,side,parents in tasks:
            if not all(p in completed for p in parents):
                continue
            deps = [completed[p] for p in parents]
            sig = signature(stage,key,plan,deps)
            if resume:
                status('verifying',stage,key=key)
                if verified(stage,key,sig):
                    completed[stage,key] = sha(OPS/'receipts'/stage/(key+'.json'))
                    continue
            pending.append(dict(task=[stage,key,side],signature=sig,parents=deps,head=plan['head']))
        while pending or live:
            for key,(p,att,req) in list(live.items()):
                if p.poll() is None:
                    continue
                del live[key]
                code = p.returncode
                print(now(),stage,key,'exit',code,flush=True)
                receipt = OPS/'receipts'/stage/(key+'.json')
                if code==0 and receipt.is_file() and read(receipt)['signature']==req['signature']:
                    completed[stage,key] = sha(receipt)
                elif retries.get(key,0)<1 and code in (-9,-7,-11,-15):
                    retries[key]=1
                    pending.append(req)
                else:
                    failed[stage+'/'+key] = dict(code=code,attempt=str(att))
            res = resources()
            capacity_now,caps = capacity(stage,res,len(live))
            while pending and len(live)<capacity_now and not STOP.exists():
                req = pending.pop(0)
                key = req['task'][1]
                attempt = OPS/'attempts'/stage/key/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid4().hex[:8])
                write(attempt/'request.json',req)
                env = dict(os.environ,SIGNAL_PROGRESS=str(attempt/'progress.json'),SIGNAL_LOCK_FD=str(fd),
                           MPLCONFIGDIR=str(TMP/'matplotlib'))
                with (attempt/'worker.log').open('ab') as log:
                    p = subprocess.Popen(COMMAND+['--worker',str(attempt)],stdout=log,stderr=log,cwd=ROOT,env=env,pass_fds=(fd,))
                live[key] = p,attempt,req
                print(now(),'dispatch',stage,key,p.pid,attempt,flush=True)
            workers = {}
            for key,(p,att,req) in live.items():
                progress = att/'progress.json'
                try:
                    workers[key] = dict(pid=p.pid,log=str(att/'worker.log'),processes=process_info(p.pid),
                                         progress=read(progress) if progress.is_file() else {},
                                         age_s=int(time.time()-progress.stat().st_mtime) if progress.is_file() else None)
                except (FileNotFoundError,ProcessLookupError):
                    workers[key] = dict(pid=p.pid,log=str(att/'worker.log'))
            phase = 'draining' if STOP.exists() else 'waiting' if pending and not live else 'running'
            status(phase,stage,workers,len(pending),resources=res,caps=caps)
            if STOP.exists() and not live:
                status('stopped',stage,queue=len(pending))
                return 3
            if pending or live:
                time.sleep(5 if live else 20)
        if failed:
            status('failed',stage)
            return 2
    require(len(completed)==total and (OPS/'commit.json').is_file(),'missing final receipt')
    from experiment_delivery import accepted
    final = read(OPS/"commit.json")
    require(final == read(product("commit")/"commit.json") and accepted(final["delivery"], committed=True)
            and final["commit"] == final["delivery"]["commit"], "invalid final receipt")
    status("complete", "commit", commit=final)
    return 0

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--worker',type=Path)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--detach',action='store_true')
    cli.add_argument('--inherited',type=int)
    cli.add_argument('--stop',action='store_true')
    cli.add_argument('--status',action='store_true')
    args = cli.parse_args()
    if args.worker:
        worker(args.worker)
        return 0
    if args.status:
        print((OPS/'status.json').read_text())
        return 0
    if args.stop:
        write(STOP,now())
        return 0
    fd = args.inherited
    if fd is None:
        require(socket.gethostname().split('.')[0]=='cpu2' and git('branch','--show-current')==BRANCH,'CPU2 only')
        OPS.mkdir(parents=True,exist_ok=True)
        fd = os.open(OPS/'controller.lock',os.O_CREAT|os.O_RDWR,0o600)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(args.resume or not (OPS/'plan.json').exists(),'batch already exists, use --resume')
        if args.resume and STOP.exists():
            STOP.rename(OPS/('STOP.'+uuid4().hex))
    if args.detach:
        with (OPS/'controller.log').open('ab') as log:
            p = subprocess.Popen(COMMAND+['--inherited',str(fd)]+(['--resume'] if args.resume else []),cwd=ROOT,
                       stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=(fd,))
        print(p.pid,OPS/'controller.log')
        return 0
    try:
        return controller(fd,args.resume)
    except BaseException:
        write(OPS/'status.json',dict(pid=os.getpid(),heartbeat=now(),phase='controller_failure',error=traceback.format_exc()))
        raise

if __name__=='__main__':
    sys.exit(main())
