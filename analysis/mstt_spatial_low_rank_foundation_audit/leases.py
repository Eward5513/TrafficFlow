"""A controller lends the *same open file description* to all slots on a GPU.

After controller loss a successor drains inherited leases before reacquiring
them. It never unlocks a live worker's flock or signals a foreign PID.
"""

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
LIGHT={'full','description','interventions'}


def budget():
    cpus=len(os.sched_getaffinity(0))
    for directory,_ in cgroup_ancestors():
        path=Path(directory)/'cpu.max'
        if path.is_file():
            quota,period=path.read_text().split()
            if quota!='max':
                cpus=min(cpus,max(1,int(quota)//int(period)))
    return max(1,min(90,cpus-1))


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
            stage=task['stage']
            location=(Path(task['output'])/'receipt.json' if task.get('output') else
                      ops/'qc'/(task['job']['frequency']+'.json') if stage=='preflight' else Path(task['job']['directory'])/'run_metadata.json')
            if not location.is_file():
                state[key].update(status='BLOCKED',reason=f'previously complete artifact disappeared: {location}')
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
                if receipt.get('ok'):
                    record['status']='COMPLETE'
                elif receipt.get('error_class')=='missing':
                    record['status']='BLOCKED'
                elif receipt.get('error_class')=='identity_or_numeric' or len(record['attempts'])>=3:
                    record['status']='FAILED'
                else:
                    record['status']='PENDING'
                    if receipt.get('error_class')=='oom' and tasks[key]['stage'] in LIGHT:
                        resources['slots']=max(1,resources['slots']//2)
                        write(ops/'resources.json',resources)
            busy={item[1]['uuid'] for item in active}
            for gpu in set(handles)-busy:
                handles.pop(gpu).close()
            write(statefile,state)
            pending=[key for key in tasks if state[key]['status'] not in TERMINAL|{'RUNNING'}]
            if not active and (not pending or stop()):
                break
            cards=query_gpus()
            allowed=selectors(cards,resources['gpus'])
            require(0<len(allowed)<=8,'expected 1–8 permitted GPUs in the inherited visibility')
            for key in pending:
                if stop():
                    break
                task=tasks[key]
                stage=task['stage']
                threads=min(budget(),4 if stage=='train' else 2)
                ram=(16 if stage in ('full','train','preflight') else 4)*GIB
                mib=resources['light_mib'] if stage in LIGHT else resources['heavy_mib']
                memory=min([mem_available()]+[cap for _,cap in cgroup_ancestors() if cap is not None])
                if sum(item[1]['threads'] for item in active)+threads>budget() or memory-sum(item[1]['ram'] for item in active)<ram:
                    state[key].update(status='WAITING_RESOURCE',reason='CPU or RAM headroom')
                    continue
                state[key].update(status='WAITING_RESOURCE',reason='exclusive UUID/slot or GPU memory')
                for index in (allowed[:1] if stage=='benchmark' else allowed):
                    gpu=cards[index]['uuid']
                    peers=[item for item in active if item[1]['uuid']==gpu]
                    if peers and (gpu not in handles or stage not in LIGHT or len(peers)>=resources['slots'] or
                                  any(tasks[other]['stage'] not in LIGHT or not pid for other,_,pid in peers)):
                        continue
                    owned={pid for _,_,pid in peers if pid}
                    if cards[index]['pids']-owned or cards[index]['memory_free'] < mib+2048:
                        continue
                    if gpu not in handles:
                        try:
                            handles[gpu]=lock(gpu_lock_dir()/(gpu+'.lock'))
                        except BlockingIOError:
                            continue
                    current=query_gpus()[index]
                    if current['uuid']!=gpu or current['pids']-owned or current['memory_free'] < mib+2048 or current['memory_used']+current['memory_free'] < (len(peers)+1)*mib+2048:
                        if not peers:
                            handles.pop(gpu).close()
                        continue
                    with lock(ops/'locks'/(key+'.lock')) as joblock:
                        token=uuid.uuid4().hex
                        folder=ops/'logs'/key/token
                        folder.mkdir(parents=True)
                        argv=[sys.executable,'-m',MODULE,'--worker',str(folder/'request.json')]
                        attempt=dict(token=token,uuid=gpu,run_id=task['job']['run_id'],folder=str(folder),argv=argv,
                                     started=time.time(),threads=threads,ram=ram,slot_policy=resources['slots'],active_peers=len(peers),
                                     number=len(state[key]['attempts'])+1)
                        write(folder/'request.json',dict(task=task,attempt=attempt,ops=str(ops)))
                        state[key]['attempts'].append(attempt)
                        state[key].update(status='RUNNING',reason='')
                        write(statefile,state)
                        env=runtime_env(task_id=task['job']['run_id'] if stage=='train' else 'audit-'+token)
                        env.update(dict.fromkeys(('MSTT_NUM_THREADS',*THREAD_ENV_KEYS),str(threads)))
                        env.update(LR72_TOKEN=token,CUDA_VISIBLE_DEVICES=gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID')
                        with (folder/'worker.log').open('a') as log:
                            child=subprocess.Popen(argv,cwd=code_root(),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                                   pass_fds=(joblock.fileno(),handles[gpu].fileno()))
                        children[child.pid]=child
                        active.append((key,attempt,child.pid))
                    break
            write(statefile,state)
            time.sleep(20)
    finally:
        for handle in handles.values():
            handle.close()
    return {key:state[key] for key in tasks}
