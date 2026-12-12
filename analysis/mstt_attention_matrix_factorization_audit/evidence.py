"""Independent final enumeration of required intervention cells and receipts."""
import hashlib
import json
import time
from pathlib import Path
from collections import Counter,defaultdict
from .common import (production_hash,PCP,CE,UV,PC,NM,ALL,LAST,FREQS,controls,require,sha,read,digest,write,HERE,N)

from .protocol import (R1,IMPLEMENTATION,LEGACY_COUNTS,SCHEMA,VERSIONS,SWAPS,LOCALIZATION,check_cell,matched,shared_ids,
                       references,donor_plan,diagnostic_ids)
from .artifacts import view, read_rows, contained, inputs_for, capture_ref, legacy_root
from .lineage import metadata, admissible

FORWARD=('train_shared','robust','nmf_diagnostic','discovery','depth','extension','validation_all_seeds',
         'test_all_history','mechanism')
CAPTURE=('identity_qc','train_validation_capture','test_capture')


def inventory(root,report):
    freeze=read(report/'FROZEN_SELECTION.json')
    windows={w['uid']:w for s in ('train_fit','validation','test')
             for w in read(report/'manifests'/(s+'.json'))}
    anchors={w['uid'] for w in read(report/'manifests/anchors.json')}
    identity=read(report/'IDENTITY.json')
    require(identity['production_hash']==production_hash(HERE.parents[1]),'changed production sources')
    cat=read(report/'CATALOG.json')['primary']
    require(identity['audit_id']==root.name==report.name and identity['schema']==SCHEMA
            and identity['versions']==VERSIONS,'audit ID mismatch')
    require(len(windows)==780 and len(anchors)==24 and len(cat)==66,'manifest counts')
    require(freeze['identity']==identity and digest(cat)==identity['catalog_hash'] and
            digest(read(report/'RULES.json'))==identity['rules_hash'],'frozen identity')
    manifests={k:read(report/'manifests'/('train_fit.json' if k=='train' else k+'.json'))
               for k in ['train','validation','test','anchors','donor_pairs']}
    require(digest(manifests)==identity['manifest_hash'] and
            digest(manifests['donor_pairs'])==freeze['donor_hash'],'manifest changed')
    require(freeze['config']==read(report/'RULES.json') and freeze['parameters']==cat
            and freeze['semantic_versions']==VERSIONS and freeze['prespecified_mechanism_reference']==references(cat),
            'changed freeze')
    for f in FREQS:
        require(set(freeze['representatives'][f])<=set(freeze['primary'][f]) and
                all(freeze['five_seed'][f][k]['eligible'] and freeze['last_five_seed'][f][k]['eligible']
                    for k in freeze['primary'][f]), 'ineligible freeze',f)
    donor_plan(manifests['validation']+manifests['test'],manifests['donor_pairs'])
    for r in identity['runs'].values():
        require(sha(Path(r['run_dir'])/'resolved_config.json')==r['config_sha256'],'config changed')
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
                add(diagnostic_ids(cat,freeze['config']),[LAST])
                add([k+v for k in cat if cat[k]['family']==NM for v in ('','~restart1','~restart2')],[LAST])
            continue
        keys=freeze['matched'][f]
        require(keys==matched(cat,freeze['primary'][f]) and
                freeze['validation_registered'][f]==matched(cat,freeze['primary_shortlist'][f]),f,'matched set')
        add(freeze['validation_registered'][f] if w['split']=='validation' else keys,[ALL,LAST])
        if w['sampling_seed']==42:
            if w['split']=='validation':
                add(grid,[LAST])
                add(freeze['seed42_initial'][f]+references(cat)+freeze['extension'][f],[ALL])
            add(freeze['representatives'][f],LOCALIZATION)
            add([k+'~'+v for k in shared_ids(cat,keys) for v in SWAPS],[ALL,LAST])
    return result


def intact(root,report):
    """A complete resume verifies bindings and digests without rebuilding selections."""
    if not (report/'ARTIFACT_MANIFEST.json').is_file():
        return False
    for item in read(report/'ARTIFACT_MANIFEST.json')['files']:
        path=Path(item['path'])
        contained(path,report if path.is_relative_to(report) else root)
        if not path.is_file() or sha(path)!=item['sha256']:
            return False
    for item in read(root/'inventory.json'):
        base=legacy_root() if item['origin']=='reused_from_r1' else root
        path=contained(item['path'],base/'tasks')
        if not path.is_file() or sha(path)!=item['sha256']:
            return False
    freeze,windows,_=inventory(root,report)
    verify(root,report,windows,freeze,readonly=True)
    return True


def verify(root,report,windows,freeze,readonly=False):
    receipts=read(root/'receipts.json')
    plan=read(root/'plan.json')
    runtime=read(root/'runtime.json')
    require(runtime['plan']==plan and set((*CAPTURE,*FORWARD,'bases','spectral_anchors',
            'test_geometry','validation_geometry','cost'))<=set(plan),'missing stages')
    lineage=read(report/'lineage.json')
    require(lineage==read(root/'lineage.json') and lineage['audit_id']==freeze['identity']['audit_id']
            and lineage['reuse_from']==R1 and lineage['origin_implementation_sha']==IMPLEMENTATION,
            'lineage mismatch')
    ws={s:read(report/'manifests'/(s+'.json')) for s in ('train_fit','validation','test','anchors','donor_pairs')}
    donor_map=donor_plan(ws['validation']+ws['test'],ws['donor_pairs'])
    origins=metadata(report,ws)
    admission=read(report/'REUSE_PLAN.json')
    require(admission.get('source')==R1 and admission.get('status')=='ADMITTED'
            and not admission.get('blocked_tasks') and not admission.get('blocked_stages'),
            'r1 admission blocked or incomplete',report/'REUSE_PLAN.json')
    approved=admission['tasks']
    reuse=read(report/'REUSE_RECEIPTS.json')
    legacy={k for k,r in receipts.items() if r['stage'] in LEGACY_COUNTS}
    require(set(approved)==set(origins)==legacy and set(reuse)==set(receipts),
            'incomplete lineage',sorted((set(origins)^legacy) | (set(approved)^set(origins)) |
                                         (set(reuse)^set(receipts))))
    for key,entry in approved.items():
        r=receipts[key]
        require(admissible(key,entry),'invalid r1 admission',key,entry.get('file'),entry.get('reason'))
        kind=entry['reuse_kind']
        actual='measured' if kind=='regenerate' else kind
        origin=None if kind=='regenerate' else entry
        require(r['reuse_kind']==reuse[key]['reuse_kind']==actual and
                r.get('origin')==reuse[key]['origin']==origin,'unapproved legacy receipt',key,r['path'])
    paths=defaultdict(dict)
    for key,r in receipts.items():
        require('/' not in r['key'] and r['key'] not in ('.','..') and
                key==r['stage']+'/'+r['key'] and r['stage'] in plan and key in plan[r['stage']]['task_inputs']
                and key==r['task_id'], 'unknown receipt',key)
        paths[r['stage']][r['key']]=view(r,root)
    require(digest({k:v['basis.pt'][1] for k,v in paths['bases'].items()})==freeze['basis_hash'],
            'basis inventory')
    count=Counter(r['stage'] for r in receipts.values())
    require(all(count[s]==v['tasks'] for s,v in plan.items()),count)
    frozen_hash=digest(freeze)
    require(runtime['freeze_hash']==frozen_hash,'freeze was changed')
    index=[]
    rows=defaultdict(list)
    details=[]
    codes={}
    qc=[]
    model=defaultdict(set)
    counters=Counter()
    imported=Counter()
    measured=Counter()
    first=min(r['start_time'] for r in receipts.values())
    last=0
    captured=set()
    for n,(key,r) in enumerate(receipts.items()):
        stage=r['stage']
        uid=r['task_id']
        require(key==uid and r['status']=='completed' and r['schema']==SCHEMA and
                r['qc_status']=='passed' and r['actual_rows']==r['expected_rows'],key)
        require(r['code_hash']==digest(plan[stage]['source']) and
                r['manifest_hash']==freeze['identity']['manifest_hash'] and
                r['rules_hash']==freeze['identity']['rules_hash'] and
                r['checkpoint_hash']==freeze['identity']['runs'][r['frequency']]['checkpoint_sha256'],uid)
        require(r['versions']==plan[stage]['versions'] and r['consumer_audit_id']==lineage['audit_id']
                and all(r.get(k)==v for k,v in reuse[key].items()),key,'consumer identity')
        deps=inputs_for(r,paths,windows,freeze['levels'])
        require(r['inputs']==deps and r['upstream']==plan[stage]['task_inputs'][key]==digest(
            [freeze['identity'],deps,r.get('origin'),r['freeze_hash']]),key,'input binding')
        if stage in ('test_capture','test_geometry','test_all_history','mechanism','cost'):
            require(r['freeze_hash']==frozen_hash,key,'not frozen')
        if stage in FORWARD or stage in ('cost','test_geometry'):
            require(r['basis_hash']==freeze['basis_hash'],key,'basis changed')
        path=contained(r['path'],root/'tasks'/key)
        require(read(contained(path/f"receipt-{r['attempt']}.json",path))==r,key,'receipt changed')
        for file,h in plan[stage]['source'].items():
            require(sha(HERE/file)==h,'source changed',file)
        codes.update(plan[stage]['source'])
        model[r['frequency']].update([r['model_before'],r['model_after']])
        last=max(last,r['last_heartbeat'])
        if not readonly and n%25==0:
            write(root/'status.json',dict(status='running',stage='verify',completed=n,total=len(receipts),
                                         last_heartbeat=time.time()))
        require(set(r['output_paths'])==set(r['output_hashes']),uid)
        files=view(r,root)
        origin=r.get('origin')
        outputs=dict(r['output_hashes'])
        original={}
        if origin:
            spec=origins[key]
            old=spec['receipt']
            if 'input_hashes' in spec:
                require(deps==spec['input_hashes'],key,'r1 capture inputs changed',spec['windows'][0]['path'])
            require(spec['ledger_match'],key,'r1 ledger mismatch',legacy_root()/'receipts.json')
            require(approved[key]==origin and digest(old)==origin['origin_receipt_hash']
                    and old['code_hash']==origin['origin_code_hash'] and old['model_before']==r['model_before']
                    and r['reuse_kind']==origin['reuse_kind'],key,'legacy mismatch')
            original={v['path']:v['sha256'] for v in origin['files'].values()}
            changed=set(origin['files'])^{p.name for p in Path(old['directory']).iterdir()}
            require(not changed,key,'r1 file inventory changed',old['directory'],sorted(changed))
            record=contained(Path(old['path'])/f"receipt-{old['attempt']}.json",old['path'])
            require(read(record)==old,key,'r1 receipt changed',record)
            for info in origin['files'].values():
                require(Path(info['path']).stat().st_size==info['size'] and info['schema']==1,
                        key,'r1 size or schema mismatch',info['path'])
            require(original==old['output_hashes'] and origin['origin_stage']==stage and
                    origin['origin_rules_hash']==old['rules_hash'] and
                    origin['origin_implementation_sha']==lineage['origin_implementation_sha'],
                    key,'unregistered legacy files',old['directory'])
            outputs.update(original)
            imported['tasks']+=1
        else:
            require(r['reuse_kind']=='measured',key)
            measured['tasks']+=1
        exchange={}
        for name,h in outputs.items():
            path=Path(name)
            require(path.is_file() and sha(path)==h,'file digest',key,name)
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
                details.append((stage,path,entries,'reused_from_r1' if name in original else 'measured_in_r2'))
            if suffix=='.pt':
                import torch
                obj=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
                if stage in CAPTURE or stage=='bases':
                    shape={k:list(v.shape) for k,v in obj.items() if torch.is_tensor(v)}
                    dtype={k:str(v.dtype) for k,v in obj.items() if torch.is_tensor(v)}
                elif stage in FORWARD:
                    if stage=='mechanism':
                        recipient=windows[path.stem]
                        for cid,values in obj['contexts'].items():
                            direction=cid.partition('~')[2]
                            if direction not in SWAPS:
                                continue
                            donor=donor_map[path.stem][direction]
                            require(r['donors'][path.stem][direction]==donor and
                                    set(values)=={(t,h) for t in range(12) for h in range(4)},key,cid)
                            for (t,h),(_,small) in values.items():
                                coeff=obj['coeff'][t,h][cid]
                                entry=dict(recipient_uid=path.stem,donor_uid=donor['uid'],swapped=True,
                                    direction=direction,t=t,h=h,checkpoint_hash=r['checkpoint_hash'],
                                    basis_id=r['basis_hash']+'/'+recipient['frequency'],
                                    recipient_sha256=capture_ref(paths,recipient)[1],donor_sha256=capture_ref(paths,donor)[1],
                                    coefficient_hash=hashlib.sha256(coeff.contiguous().numpy().tobytes()).hexdigest())
                                require(entry==small['exchange'],key,cid,t,h,'coefficient mismatch')
                                exchange[path.stem,cid,t,h]=entry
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
                entries=r['actual_rows'] if path.name=='rows.json' else 1
            index.append(dict(path=name,sha256=h,size=size,rows=entries,source=key,shape=shape,dtype=dtype,
                              origin='reused_from_r1' if name in original else 'measured_in_r2'))
        data=read_rows(files)
        require(len(data)==r['actual_rows'],key)
        if stage=='mechanism':
            for row in data:
                if row['candidate_id'].partition('~')[2] in SWAPS:
                    require(row['exchange']==[exchange[row['uid'],row['candidate_id'],t,h]
                        for t in row['time_indices'] for h in row['head_indices']],key,'donor row mismatch')
        if stage=='cost':
            require([x['candidate_id'] for x in data]==['native',*r['candidate_ids']] and
                    set(freeze['representatives'][r['frequency']])<=set(r['candidate_ids']),key,'cost coverage')
        if stage in CAPTURE:
            for rec in data:
                require(rec['uid'] not in captured and rec['uid'] in r['window_ids'] and
                        all(rec['files'][name]==deps[name] for name in ('x','y')),rec['uid'])
                captured.add(rec['uid'])
                require(bool(rec['qc'])==(stage=='identity_qc'),key)
                qc.extend(dict(uid=rec['uid'],**v) for v in rec['qc'])
                if stage=='identity_qc':
                    require({'scope/restore_update','scope/'+LAST,'scope/'+ALL,
                             *(f'scope/all_history_single_head/{i}' for i in range(4))}
                            <= {q['name'] for q in rec['qc']}, 'missing scope QC',key)
                target=imported if origin else measured
                target['capture_windows']+=1
                target['native_head_matrices']+=48
                target['full_forward']+=rec.get('reused_full_forward',rec['full_forward'])
                if origin:
                    imported['suffix']+=rec.get('reused_suffix',rec['suffix'])
                if r['reuse_kind']!='reference':
                    measured['suffix']+=rec['suffix']
        elif stage in FORWARD:
            measured['applications']+=sum(x.get('applications',0) for x in data)
            measured['suffix']+=sum(x['suffix'] for x in data)
            measured['svd_solves']+=sum(len(log) for x in data for log in x.get('svd_logs',[]))
            measured['nmf_solves']+=r['nmf']
            imported['applications']+=r.get('imported_applications',0)
            imported['nmf_solves']+=r.get('imported_nmf',0)
            if stage=='robust':
                (imported if origin else measured)['pcp_solves']+=12
            if origin:
                require(all(x['replay_check']==('legacy_mislabeled_all12_excluded'
                        if x['candidate_id']=='zero_spatial_update' else 'matched') for x in data),key)
                measured['rescored_rows']+=len(data)
        rows[stage].extend(data)
    require(all(len(v)==1 for v in model.values()) and captured==set(windows),'model/capture')
    for name,h in codes.items():
        require(sha(HERE/name)==h,'changed source',name)
    require({x['frequency'] for x in rows['cost'] if x['candidate_id']=='native'}==set(FREQS)
            and len(rows['spectral_anchors'])==384 and len(rows['bases'])==16,'anchor count')
    counters.update(measured+imported)
    require(counters['pcp_solves']==96 and counters['tasks']==len(receipts),'counter mismatch')
    counters.update(windows=len(captured),evaluation_windows=540,evaluation_t11=2160)
    require(counters['capture_windows']==780 and counters['native_head_matrices']==780*48,'capture counts')
    runtime.update(measured_in_r2=dict(measured),reused_from_r1=dict(imported),total_evidence=dict(counters))
    counters['cost_extra_forward']=6*sum(x['candidate_id']=='native' for x in rows['cost'])
    counters['cost_extra_suffix']=6*len(rows['cost'])
    runtime.update(counts=dict(counters),source_files=codes,code_hash=digest(codes),
                   peak_worker_kib=max(r['rss_peak_kib'] for r in receipts.values()),
                   first_start=first,last_finish=last,wall_sec=last-first,
                   stage_wall={s:max(r['last_heartbeat'] for r in receipts.values() if r['stage']==s)-
                       min(r['start_time'] for r in receipts.values() if r['stage']==s) for s in count},
                   peak_active_worker_peak_sum_kib=max((sum(a.get('rss_peak_kib') or 0 for a in json.loads(line)['active'])
                       for line in (root/'progress.jsonl').read_text().splitlines()),default=None)
                       if (root/'progress.jsonl').exists() else None)
    if not readonly:
        write(root/'inventory.json',index)
    return rows,details,qc,runtime


def coverage(rows,windows,freeze,anchors):
    cells=expected(freeze,windows,anchors)
    records=[]
    for s in FORWARD:
        for r in rows[s]:
            uid=r['uid']
            w=windows[uid]
            check_cell(r,w)
            key=(uid,r['candidate_id'],r['scope'])
            require(key in cells,'unexpected or duplicate',key)
            cells.remove(key)
            records.append(r)
    require(not cells,'missing intervention cells',sorted(cells)[:10])
    spectra={(x['uid'],x['head'],x['view']) for x in rows['spectral_anchors']}
    require(spectra=={(uid,h,v) for uid in anchors for h in range(4)
                      for v in ('A','minus_J','minus_column','minus_train')},'exact anchor coverage')
    for split in ('validation','test'):
        actual=Counter((r['uid'],r['head'],r['view']) for r in rows[split+'_geometry'])
        expected_geo={(uid,h,name) for uid,w in windows.items() if w['split']==split
                      for h in range(4) for name in ['A','minus_J','minus_column','minus_train']}
        require(set(actual)==expected_geo and max(actual.values())==1,split,'spectra')
    return records
