"""Independent final enumeration of required intervention cells and receipts."""
import hashlib
import json
import time
from pathlib import Path
from collections import Counter,defaultdict
from .common import (BASE,PCP,CE,UV,PC,NM,ALL,LAST,FREQS,controls,require,sha,read,digest,write,HERE,N)

FORWARD=('train_shared','robust','discovery','depth','extension','validation_all_seeds',
         'test_all_history','mechanism')
CAPTURE=('identity_qc','train_validation_capture','test_capture')


def inventory(root,report):
    freeze=read(report/'FROZEN_SELECTION.json')
    windows={w['uid']:w for s in ('train_fit','validation','test')
             for w in read(report/'manifests'/(s+'.json'))}
    anchors={w['uid'] for w in read(report/'manifests/anchors.json')}
    identity=read(report/'IDENTITY.json')
    cat=read(report/'CATALOG.json')['primary']
    require(len(windows)==780 and len(anchors)==24 and len(cat)==66,'manifest counts')
    require(freeze['identity']==identity and digest(cat)==identity['catalog_hash'] and
            digest(read(report/'RULES.json'))==identity['rules_hash'],'frozen identity')
    manifests={k:read(report/'manifests'/('train_fit.json' if k=='train' else k+'.json'))
               for k in ['train','validation','test','anchors','donor_pairs']}
    require(digest(manifests)==identity['manifest_hash'] and
            digest(manifests['donor_pairs'])==freeze['donor_hash'],'manifest changed')
    for r in identity['runs'].values():
        require(sha(Path(r['run_dir'])/'best_checkpoint.pt')==r['checkpoint_sha256'],'checkpoint changed')
    for file,h in identity['common']['files'].items():
        require(sha(file)==h,file)
    return freeze,windows,anchors


def expected(freeze,windows,anchors):
    cat=freeze['parameters']
    grid=controls(cat,cat)
    train=controls(cat,[k for k,v in cat.items() if v['family'] in (UV,PC,CE)])
    result=set()
    for uid,w in windows.items():
        f=w['frequency']
        def add(keys,scopes):
            result.update((uid,k,s) for k in keys for s in scopes)
        if uid in anchors:
            add(PCP,[LAST])
        if w['split']=='train':
            add(train,[LAST])
            if uid in anchors:
                add([k+v for k in cat if cat[k]['family']==NM for v in ('','~restart1','~restart2')],[LAST])
            continue
        keys=freeze['matched'][f]
        require(keys==controls(cat,freeze['primary'][f]),f,'matched set')
        add(keys,[ALL,LAST])
        if w['sampling_seed']==42:
            if w['split']=='validation':
                add(grid,[LAST])
                add(freeze['seed42_initial'][f]+freeze['extension'][f],[ALL])
            add(freeze['representatives'][f],[f'all_history_single_head/{i}' for i in range(4)]
                 +[f'single_history_all_heads/{t}' for t in [0,5]])
            add([k+'~'+v for k in freeze['primary'][f] if cat[k]['family'] in [UV,PC]
                 for v in ['same_day_cross_period','same_period_cross_day']],[ALL,LAST])
    return result


def verify(root,report,windows,freeze):
    receipts=read(root/'receipts.json')
    plan=read(root/'plan.json')
    runtime=read(root/'runtime.json')
    require(runtime['plan']==plan and set((*CAPTURE,*FORWARD,'bases','spectral_anchors',
            'test_geometry','validation_geometry','cost'))<=set(plan),'missing stages')
    count=Counter(r['stage'] for r in receipts.values())
    require(all(count[s]==v['tasks'] for s,v in plan.items()),count)
    index=[]
    rows=defaultdict(list)
    details=[]
    codes={}
    qc=[]
    model=defaultdict(set)
    counters=Counter()
    first=min(r['start_time'] for r in receipts.values())
    last=0
    captured=set()
    for n,(key,r) in enumerate(receipts.items()):
        stage=r['stage']
        uid=r['task_id']
        require(key==uid and r['status']=='completed' and r['schema']==1 and
                r['qc_status']=='passed' and r['actual_rows']==r['expected_rows'],key)
        require(r['code_hash']==digest(plan[stage]['source']) and
                r['manifest_hash']==freeze['identity']['manifest_hash'] and
                r['rules_hash']==freeze['identity']['rules_hash'] and
                r['checkpoint_hash']==freeze['identity']['runs'][r['frequency']]['checkpoint_sha256'],uid)
        codes.update(plan[stage]['source'])
        model[r['frequency']].update([r['model_before'],r['model_after']])
        last=max(last,r['last_heartbeat'])
        if n%25==0:
            write(root/'status.json',dict(status='running',stage='verify',completed=n,total=len(receipts),
                                         last_heartbeat=time.time()))
        require(set(r['output_paths'])==set(r['output_hashes']),uid)
        for name,h in r['output_hashes'].items():
            path=Path(name)
            require(path.is_relative_to(root) and sha(path)==h,'file digest',name)
            size=path.stat().st_size
            suffix=path.suffix
            shape=dtype=None
            entries=None
            if suffix=='.f32':
                require(size%(N*16)==0,name)
                entries=size//(N*16)
                shape=[entries,N,4]
                dtype='float32'
            if suffix=='.jsonl':
                entries=path.with_suffix('.f32').stat().st_size//(N*16)
                details.append((stage,path,entries))
            if suffix=='.pt':
                import torch
                obj=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
                if stage in CAPTURE or stage=='bases':
                    shape={k:list(v.shape) for k,v in obj.items() if torch.is_tensor(v)}
                    dtype={k:str(v.dtype) for k,v in obj.items() if torch.is_tensor(v)}
                elif stage in FORWARD:
                    shape={k:[len(v),N,24] for k,v in obj['contexts'].items() if v}
                    shape['coefficients']={k:list(v.shape) for co in obj['coeff'].values() for k,v in co.items()}
                    shape['svd']={k:[list(x.shape) for x in tup] for sv in obj['factors'].values() for k,tup in sv.items()}
                    dtype='float32'
                else:
                    shape=[list(v.shape) for v in obj]
                    dtype=str(obj[0].dtype)
                del obj
            if suffix=='.npz':
                import numpy as np
                with np.load(path) as z:
                    shape={k:list(z[k].shape) for k in z.files}
                    dtype={k:str(z[k].dtype) for k in z.files}
            if suffix=='.json':
                entries=r['actual_rows']
            index.append(dict(path=name,sha256=h,size=size,rows=entries,source=key,shape=shape,dtype=dtype))
        data=read(Path(r['directory'])/'rows.json')
        require(len(data)==r['actual_rows'],key)
        if stage in CAPTURE:
            for rec in data:
                require(rec['uid'] not in captured,rec['uid'])
                captured.add(rec['uid'])
                require(bool(rec['qc'])==(stage=='identity_qc'),key)
                qc.extend(dict(uid=rec['uid'],**v) for v in rec['qc'])
                counters['full_forward']+=rec['full_forward']
                counters['suffix']+=rec['suffix']
        elif stage in FORWARD:
            counters['applications']+=sum(x.get('applications',0) for x in data)
            counters['suffix']+=sum(x['suffix'] for x in data)
            counters['svd_solves']+=sum(len(log) for x in data for log in x.get('svd_logs',[]))
            counters['nmf_solves']+=r['nmf']
        rows[stage].extend(data)
    require(all(len(v)==1 for v in model.values()) and captured==set(windows),'model/capture')
    for name,h in codes.items():
        require(sha(HERE/name)==h,'changed source',name)
    require(len(rows['cost'])>0 and len(rows['spectral_anchors'])==384,'anchor count')
    counters.update(tasks=len(receipts),windows=len(captured),evaluation_windows=540,
                    native_head_matrices=48*len(captured),evaluation_t11=2160,pcp_solves=96)
    counters['cost_extra_forward']=6*sum(x['candidate_id']=='native' for x in rows['cost'])
    counters['cost_extra_suffix']=6*len(rows['cost'])
    runtime.update(counts=dict(counters),source_files=codes,code_hash=digest(codes),
                   peak_worker_kib=max(r['rss_peak_kib'] for r in receipts.values()),
                   first_start=first,last_finish=last,wall_sec=last-first,
                   stage_wall={s:max(r['last_heartbeat'] for r in receipts.values() if r['stage']==s)-
                       min(r['start_time'] for r in receipts.values() if r['stage']==s) for s in count},
                   peak_active_worker_peak_sum_kib=max(sum(a.get('rss_peak_kib') or 0 for a in json.loads(line)['active'])
                       for line in (root/'progress.jsonl').read_text().splitlines()))
    write(root/'inventory.json',index)
    return rows,details,qc,runtime


def coverage(rows,windows,freeze,anchors):
    cells=expected(freeze,windows,anchors)
    records=[]
    for s in FORWARD:
        for r in rows[s]:
            uid=r['uid']
            w=windows[uid]
            require(all(w[k]==r[k] for k in ('frequency','date','sampling_seed','split','period','day_type')),uid)
            key=(uid,r['candidate_id'],r['scope'])
            require(key in cells,'unexpected or duplicate',key)
            cells.remove(key)
            records.append(r)
    require(not cells,'missing intervention cells',sorted(cells)[:10])
    for split in ('validation','test'):
        actual=Counter((r['uid'],r['head'],r['view']) for r in rows[split+'_geometry'])
        expected_geo={(uid,h,name) for uid,w in windows.items() if w['split']==split
                      for h in range(4) for name in ['A','minus_J','minus_column','minus_train']}
        require(set(actual)==expected_geo and max(actual.values())==1,split,'spectra')
    return records
