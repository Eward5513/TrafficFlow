"""A controller lends the *same open file description* to all slots on a GPU.

After controller loss a successor drains inherited leases before reacquiring
them. It never unlocks a live worker's flock or signals a foreign PID.
"""

from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from MSTT.run_temporal_mix_e_stage2 import lock, read, selectors, write
from MSTT.run_time_decomposition import cgroup_ancestors, mem_available, query_gpus, start_ticks
from MSTT.utils.threads import THREAD_ENV_KEYS
from data_root import code_root
from task_runtime import gpu_lock_dir, runtime_env
from .contracts import require


GIB=1024**3
MODULE='MSTT.run_spatial_lowrank72'
TERMINAL={'COMPLETE','FAILED','BLOCKED','NOT_APPLICABLE'}
LIGHT={'description','interventions'}


def budget():
    cpus=len(os.sched_getaffinity(0))
    for directory,_ in cgroup_ancestors():
        path=Path(directory)/'cpu.max'
        if path.is_file():
            quota,period=path.read_text().split()
            if quota!='max':
                cpus=min(cpus,max(1,int(quota)//int(period)))
    return max(1,min(120,cpus-8))


def rss(pid):
    try:
        return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (OSError,IndexError,ValueError):
        return 0


def live(attempt):
    receipt=read(Path(attempt['folder'])/'pid.json',{})
    pid=receipt.get('pid')
    if not pid or start_ticks(pid)!=receipt['ticks']:
        return None
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        env=Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
    except FileNotFoundError:
        return None
    return pid if (args==list(map(os.fsencode,attempt['argv'])) and receipt['token']==attempt['token'] and
                   receipt['run_id']==attempt['run_id'] and receipt['uuid']==attempt['uuid'] and
                   os.fsencode('CUDA_VISIBLE_DEVICES='+attempt['uuid']) in env and
                   os.fsencode('LR72_TOKEN='+attempt['token']) in env and start_ticks(pid)==receipt['ticks']) else None


def accept(task,ops):
    from .contracts import expected,windows,file_digest,sha
    job,stage=task['job'],task['stage']
    if stage=='train':
        from MSTT.run_spatial_lowrank72 import check_model
        return check_model(job,read(ops/'inputs'/(job['frequency']+'.json')))
    if stage=='preflight':
        freq=job['frequency']
        digest=read(ops/'preflight_receipts'/(freq+'.json'))
        require(digest['identity']==task['identity'] and all(file_digest(ops/name/(freq+'.json'))==digest[name] for name in ('inputs','qc')), 'invalid preflight receipt')
        from MSTT.model.spatial_lowrank import COUNTS
        qc=read(ops/'qc'/(freq+'.json'))
        require(set(qc)=={'dense_backward'}|{f'{mode}_{scope}_R{rank}' for scope,rank in COUNTS for mode in 'SD'},'incomplete paired QC')
        for variant,body in qc.items():
            measures=body if variant=='dense_backward' else body['backward']
            require(measures['batch']==16 and measures['eval_batch']==32 and measures['allocated']>0 and measures['backend'],'missing training/eval backend evidence')
        return digest
    if stage=='derived':
        from .derived import verify_derived
        return verify_derived(task)
    from .stages import verify
    root=Path(task['output'])
    receipt=verify(root,task['binding'],expected(stage,job,windows()[job['frequency']]))
    if stage=='full':
        from .stages import read_rows
        require(not any(entry['status']=='failed' for item in read_rows(root) for entry in item['values']['reconciliation']),
                'native metric reconciliation failed')
    return receipt


def dispatch(ops, name, tasks, resources, stop):
    statefile=ops/(name+'.json')
    state=read(statefile,{})
    for key,task in tasks.items():
        if key not in state or state[key]['identity']!=task['identity']:
            old=state.get(key)
            if old:
                require(not old['attempts'] or not live(old['attempts'][-1]),'old revision still running: '+key)
                write(ops/'history'/name/key/(old['identity']+'.json'),old)
            state[key]=dict(identity=task['identity'],status='PENDING',attempts=[])
        if state[key]['status']=='COMPLETE':
            try:
                accept(task,ops)
            except Exception as exc:
                state[key].update(status='PENDING',reason=str(exc),retry_start=len(state[key]['attempts']))
        elif resources.get('retry_failed') and state[key]['status'] in ('FAILED','BLOCKED'):
            state[key].update(status='PENDING',retry_start=len(state[key]['attempts']))
    handles,children={},{}
    try:
        while True:
            for pid,child in list(children.items()):
                if child.poll() is not None:
                    del children[pid]
            active=[]
            for key in tasks:
                record=state[key]
                if record['status']!='RUNNING':
                    continue
                attempt=record['attempts'][-1]
                try:
                    handle=lock(ops/'locks'/(key+'.lock'))
                except BlockingIOError:
                    active.append((key,attempt,live(attempt)))
                    phase=read(Path(attempt['folder'])/'phase.json',{})
                    record['phase']=phase.get('phase','RUNNING')
                    if phase.get('temp_run'):
                        history=read(Path(phase['temp_run'])/'training_history.json',[])
                        if history:
                            record['committed_history_epoch']=history[-1]['epoch']
                            record['remaining_epoch_seconds_estimate']=(99-int(history[-1]['epoch']))*sum(row['epoch_total_seconds'] for row in history[-5:])/len(history[-5:])
                    continue
                handle.close()
                receipt=read(Path(attempt['folder'])/'exit.json',{})
                if receipt and receipt['token']!=attempt['token']:
                    raise ValueError('worker receipt token mismatch')
                attempt.update(receipt or dict(error_class='interrupted',finished=time.time()))
                if receipt.get('ok') or not receipt:
                    try:
                        verified=accept(tasks[key],ops)
                        receipt=dict(receipt,ok=True)
                        if verified.get('peak_reserved'):
                            key_peak=attempt['uuid']+'/'+tasks[key]['stage']
                            peaks=resources.setdefault('peak_mib',{})
                            peaks[key_peak]=max(peaks.get(key_peak,0),verified['peak_reserved']//1024**2+1)
                            write(ops/'resources.json',resources)
                    except Exception as exc:
                        receipt=dict(receipt,ok=False,error=str(exc))
                        attempt.update(receipt)
                if receipt.get('ok'):
                    record['status']='COMPLETE'
                elif receipt.get('error_class')=='missing':
                    record['status']='BLOCKED'
                elif receipt.get('error_class')=='identity_or_numeric' or len(record['attempts'])-record.get('retry_start',0)>=3:
                    record['status']='FAILED'
                else:
                    record['status']='PENDING'
                    if receipt.get('error_class')=='oom' and tasks[key]['stage'] in LIGHT:
                        caps=resources.setdefault('slot_limits',{})
                        key_limit=attempt['uuid']+'/'+tasks[key]['stage']
                        caps[key_limit]=max(1,caps.get(key_limit,resources['slots'])//2)
                        write(ops/'resources.json',resources)
            busy={item[1]['uuid'] for item in active}
            for gpu in set(handles)-busy:
                handles.pop(gpu).close()
            write(statefile,state)
            pending=[key for key in tasks if state[key]['status'] not in TERMINAL|{'RUNNING'}]
            if not active and (not pending or stop()):
                write(ops/'lease_status.json',dict(queue=name,budget=budget(),allocated=0,active=[],status='STOPPED' if stop() else 'DRAINED',
                      stages={stage:dict(Counter(state[key]['status'] for key,task in tasks.items() if task['stage']==stage))
                              for stage in sorted({task['stage'] for task in tasks.values()})}))
                break
            gpu_work=any(tasks[key].get('resource_kind')!='cpu' for key in pending)
            cards=query_gpus() if gpu_work else {}
            allowed=selectors(cards,resources['gpus']) if cards else []
            require(not gpu_work or 0<len(allowed)<=8,'expected 1–8 permitted GPUs in the inherited visibility')
            for key in pending:
                if stop():
                    break
                task=tasks[key]
                stage=task['stage']
                deps=task.get('dependencies',[])
                if any(state[dep]['status'] in ('FAILED','BLOCKED') for dep in deps):
                    state[key].update(status='BLOCKED',reason='failed parent shard')
                    continue
                if any(state[dep]['status']!='COMPLETE' for dep in deps):
                    continue
                if stage=='benchmark' and any(tasks[other]['stage']!='benchmark' and state[other]['status'] not in TERMINAL for other in tasks):
                    continue
                cpu=task.get('resource_kind')=='cpu'
                tier=task.get('tier','medium')
                capacity={'light':24,'medium':12,'heavy':8}[tier]
                if cpu and sum(tasks[other].get('resource_kind')=='cpu' and tasks[other].get('tier','medium')==tier for other,_,_ in active)>=capacity:
                    continue
                threads=min(budget(),{'light':5,'medium':8,'heavy':15}[tier] if cpu else 4 if stage=='benchmark' else
                            (3 if resources['slots']==4 else 5) if stage in LIGHT else int(resources.get(
                                'train_threads' if stage=='train' else 'preflight_threads' if stage=='preflight' else 'heavy_threads',8)))
                require(1<=threads<=15,'thread override outside 1..15')
                occupied={core for _,attempt,_ in active for core in attempt['cpuset']}
                cpuset=sorted(set(os.sched_getaffinity(0))-occupied)[:threads]
                ram=(16 if stage in ('full','train','preflight') else 4)*GIB
                mib=resources['light_mib'] if stage in LIGHT else resources['heavy_mib']
                memory=min([mem_available()]+[cap for _,cap in cgroup_ancestors() if cap is not None])
                outstanding=sum(max(0,item['ram']-rss(pid)) for _,item,pid in active)
                if len(cpuset)<threads or sum(item[1]['threads'] for item in active)+threads>budget() or memory-outstanding<ram+2*GIB:
                    state[key].update(status='WAITING_RESOURCE',reason='CPU or RAM headroom')
                    continue
                state[key].update(status='WAITING_RESOURCE',reason='exclusive UUID/slot or GPU memory')
                for index in ([None] if cpu else allowed[:1] if stage=='benchmark' else allowed):
                    gpu='' if cpu else cards[index]['uuid']
                    peers=[] if cpu else [item for item in active if item[1]['uuid']==gpu]
                    peak=resources.get('peak_mib',{}).get(gpu+'/'+stage)
                    limit=min(resources['slots'] if peak else 2,resources.get('slot_limits',{}).get(gpu+'/'+stage,resources['slots']))
                    mib=max(mib,peak or 0)
                    if peers and (gpu not in handles or stage not in LIGHT or len(peers)>=limit or
                                  any(tasks[other]['stage'] not in LIGHT or not pid for other,_,pid in peers)):
                        continue
                    owned={pid for _,_,pid in peers if pid}
                    if not cpu and (cards[index]['pids']-owned or cards[index]['memory_free'] < mib+2048):
                        continue
                    if not cpu and gpu not in handles:
                        try:
                            handles[gpu]=lock(gpu_lock_dir()/(gpu+'.lock'))
                        except BlockingIOError:
                            continue
                    current=None if cpu else query_gpus()[index]
                    if current and (current['uuid']!=gpu or current['pids']-owned or current['memory_free'] < mib+2048 or current['memory_used']+current['memory_free'] < sum(peer[1]['reserve_mib'] for peer in peers)+mib+2048):
                        if not peers:
                            handles.pop(gpu).close()
                        continue
                    with ExitStack() as locks:
                        try:
                            joblock=locks.enter_context(lock(ops/'locks'/(key+'.lock')))
                        except BlockingIOError:
                            continue
                        core_fds=[]
                        cpuset=[]
                        for core in sorted(set(os.sched_getaffinity(0)))[:budget()]:
                            try:
                                core_fd=locks.enter_context(lock(ops.parent/'cpu_leases'/f'cpu_{core}.lock'))
                            except BlockingIOError:
                                continue
                            cpuset.append(core)
                            core_fds.append(core_fd.fileno())
                            if len(cpuset)==threads:
                                break
                        if len(cpuset)!=threads:
                            state[key].update(reason='CPU core leases in use')
                            continue
                        token=uuid.uuid4().hex
                        folder=ops/'logs'/key/token
                        folder.mkdir(parents=True)
                        argv=[sys.executable,'-m',MODULE,'--worker',str(folder/'request.json')]
                        attempt=dict(token=token,uuid=gpu,run_id=task['job']['run_id'],folder=str(folder),argv=argv,
                                     started=time.time(),threads=threads,ram=ram,slot_policy=resources['slots'],active_peers=len(peers),
                                     number=len(state[key]['attempts'])+1,cpuset=cpuset,resource_kind=task.get('resource_kind',stage),
                                     reserve_mib=0 if cpu else mib,free_mib=current['memory_free'] if current else None)
                        write(folder/'request.json',dict(task=task,attempt=attempt,ops=str(ops)))
                        state[key]['attempts'].append(attempt)
                        state[key].update(status='RUNNING',reason='')
                        write(statefile,state)
                        env=runtime_env(task_id=task['job']['run_id'] if stage=='train' else 'audit-'+token)
                        env.update(dict.fromkeys(('MSTT_NUM_THREADS',*THREAD_ENV_KEYS),str(threads)))
                        env.update(LR72_TOKEN=token,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',BLIS_NUM_THREADS=str(threads),
                                   LR72_CPUSET=','.join(map(str,cpuset)))
                        with (folder/'worker.log').open('a') as log:
                            child=subprocess.Popen(argv,cwd=code_root(),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                                   pass_fds=tuple(core_fds)+(joblock.fileno(),)+(() if cpu else (handles[gpu].fileno(),)))
                        children[child.pid]=child
                        active.append((key,attempt,child.pid))
                    break
            write(statefile,state)
            write(ops/'lease_status.json',dict(queue=name,budget=budget(),allocated=sum(item['threads'] for _,item,_ in active),
                  active=[dict(key=key,pid=pid,**item) for key,item,pid in active],ram_available=mem_available(),
                  stages={stage:dict(Counter(state[key]['status'] for key,task in tasks.items() if task['stage']==stage))
                          for stage in sorted({task['stage'] for task in tasks.values()})}))
            time.sleep(20)
    finally:
        for handle in handles.values():
            handle.close()
    return {key:state[key] for key in tasks}
