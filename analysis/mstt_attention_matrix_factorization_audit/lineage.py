"""Pinned r1 protocol and receipt admission. No r1 writes, even on rejection."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from .common import (HERE, FREQS, BASE, LAST, N, PCP, NM, UV, PC, read,
                     require, digest, sha, shard)
from .protocol import (R1, IMPLEMENTATION, SNAPSHOT, LEGACY_COUNTS, MIGRATION,
                       REPLAY_STAGES, ZERO, legacy_candidates)
from .artifacts import contained, legacy_root

OLD_REPORT = HERE/'report'/'cpu2'/R1
OLD_STRATA = 'train mean inflow tertiles, last observed inflow 0,1-2,>=3'


def git_digest(commit, file):
    rel = file.relative_to(HERE.parents[1]).as_posix()
    blob = subprocess.check_output(['git','show',f'{commit}:{rel}'], cwd=HERE.parents[1])
    return hashlib.sha256(blob).hexdigest()


def expected_jobs(ws):
    """Enumerate independently from the manifest, never from the r1 receipt inventory."""
    jobs = {}
    anchors = {w['uid'] for w in ws['anchors']}
    for f in FREQS:
        for h in range(4):
            for stage,split in [('bases','train_fit'),('spectral_anchors','anchors')]:
                jobs[f'{stage}/{f}_{h}'] = [w for w in ws[split] if w['frequency']==f]
    for w in ws['train_fit'] + ws['validation']:
        key=shard(w)
        anchor=w['uid'] in anchors
        capture='identity_qc' if anchor else 'train_validation_capture'
        jobs.setdefault(capture+'/'+key,[]).append(w)
        if anchor:
            jobs.setdefault('robust/'+key,[]).append(w)
        if w['split']=='train':
            jobs.setdefault('train_shared/'+key,[]).append(w)
        else:
            for h in range(4):
                jobs.setdefault(f'validation_geometry/{key}_{h}',[]).append(w)
            if w['sampling_seed']==42:
                jobs.setdefault('discovery/'+key,[]).append(w)
    return jobs


def metadata(report, ws):
    """Anchor the stop archive in Git, then reconcile it to the original local ledger."""
    manifest=OLD_REPORT/'SNAPSHOT_MANIFEST.json'
    require(sha(manifest)==git_digest(SNAPSHOT,manifest),'untrusted stop manifest')
    snap=read(manifest)
    require(snap['source_commit']==IMPLEMENTATION and snap['status']=='INCOMPLETE',manifest)
    for item in snap['files']:
        path=contained(OLD_REPORT/item['path'],OLD_REPORT)
        require(path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],path)
    stop=OLD_REPORT/'stopped'
    summary=read(stop/'SUMMARY.json')
    state=read(stop/'stop_status.json')
    require(summary['implementation']==IMPLEMENTATION and summary['status']==state['status']=='INCOMPLETE'
            and state['stage']=='depth' and state['completed']==0 and summary['counts']['completed_tasks']==616,
            'invalid stop')
    old,new=(read(p/'IDENTITY.json') for p in (OLD_REPORT,report))
    require(old['audit_id']==R1 and old['parent_sha']==old['reference_sha']=='ee309d787e4869d7f9617cf7c6e74fa36d7469ce',
            'old identity')
    for k in ('runs','common','manifest_hash','production_hash','roots','python','host','branch','scaler_adaptation'):
        require(old[k]==new[k],'incompatible r1 identity',k)
    raw={('train' if k=='train_fit' else k):v for k,v in ws.items()}
    require(digest(raw)==old['manifest_hash'],'manifest identity')
    for k,v in ws.items():
        require(read(OLD_REPORT/'manifests'/(k+'.json'))==v,'changed manifest',k)
    legacy=read(OLD_REPORT/'RULES.json')
    require(digest(legacy)==old['rules_hash'] and legacy['strata']==OLD_STRATA,'r1 rules')
    migrated={**legacy,**MIGRATION}
    rules=read(report/'RULES.json')
    if 'nmf_diagnostic_max_iter' in rules:
        limit=rules['nmf_diagnostic_max_iter']
        require(type(limit) is int and limit>300 and new['audit_id']==R1+'-r2-cd'+str(limit),'diagnostic identity')
        migrated['nmf_diagnostic_max_iter']=limit
    require(rules==migrated,'undeclared rules migration')
    cat=read(report/'CATALOG.json')['primary']
    old_cat=read(OLD_REPORT/'CATALOG.json')
    require(digest(old_cat['primary'])==old['catalog_hash'] and old_cat['baseline']==BASE
            and set(cat)==set(old_cat['primary']), 'catalog identity')
    for key,r in old_cat['primary'].items():
        for field,val in r.items():
            require(cat[key]['legacy_pairing_bytes' if field=='storage_bytes' else field]==val,key,field)
    root=legacy_root()
    plan=read(stop/'stage_plan.json')
    require(read(contained(root/'plan.json',root))==plan,'r1 plan changed')
    with gzip.open(stop/'receipts.jsonl.gz','rt') as stream:
        records=[json.loads(line) for line in stream]
    archive={r['task_id']:r for r in records}
    jobs=expected_jobs(ws)
    require(len(records)==len(archive)==616 and set(archive)==set(jobs),'incomplete r1 catalog')
    local=read(contained(root/'receipts.json',root))
    require(set(local)<=set(archive),'foreign receipt in r1 ledger')
    upstream=digest(old)
    basis_hash=None
    hashes={}
    specs={}
    for stage,n in LEGACY_COUNTS.items():
        info=plan[stage]
        for file,h in info['source'].items():
            if file not in hashes:
                hashes[file]=git_digest(IMPLEMENTATION,HERE/file)
            require(hashes[file]==h,'r1 source',stage,file)
        code=digest(info['source'])
        group={k:r for k,r in archive.items() if k.startswith(stage+'/')}
        require(n==info['tasks']==len(group),'r1 count',stage)
        for key,r in group.items():
            f=r['frequency']
            require(r['stage']==stage and r['schema']==1 and r['key']==key.split('/')[1]
                    and r['status']=='completed' and r['qc_status']=='passed'
                    and r['actual_rows']==r['expected_rows'] and r['model_before']==r['model_after']==summary['model_hashes'][f]
                    and r['checkpoint_hash']==old['runs'][f]['checkpoint_sha256']
                    and r['code_hash']==code and r['basis_hash']==basis_hash and r['upstream']==upstream
                    and r['manifest_hash']==old['manifest_hash'] and r['rules_hash']==old['rules_hash'],
                    'r1 provenance',key)
            windows=jobs[key]
            require(all(w['frequency']==f for w in windows),key)
            if stage in REPLAY_STAGES:
                keys=legacy_candidates(cat,stage,windows[0]['split'])
                require(r['candidate_ids']==keys and r['positions']==[11] and
                        r['scopes']=={k:[LAST] for k in keys},'r1 candidate coverage',key)
            if stage in ('bases','spectral_anchors','validation_geometry'):
                require(r['head']==int(key[-1]),key)
            directory=contained(r['directory'],root/'tasks'/key)
            require(directory.parent==Path(r['path']) and directory.name==f"attempt-{r['attempt']}"
                    and set(r['output_paths'])==set(r['output_hashes']),key,directory)
            specs[key]=dict(receipt=r,windows=windows,ledger_match=local.get(key)==r,
                            first_val=min(w['date'] for w in ws['validation']))
        upstream=digest([upstream,code,{r['key']:r['output_hashes'] for r in group.values()}])
        if stage=='bases':
            basis_hash=digest({k:r['output_hashes'] for k,r in group.items()})
    for stage in ('identity_qc','train_validation_capture'):
        with gzip.open(stop/(stage+'.jsonl.gz'),'rt') as stream:
            for line in stream:
                item=json.loads(line)
                spec=specs[item['task_id']]
                pair={k:item['row']['files'][k] for k in ('x','y')}
                require(spec.setdefault('input_hashes',pair)==pair,'source hashes',item['task_id'])
    require(sum('input_hashes' in s for s in specs.values())==160,'capture input records')
    return specs


def tensor(x,shape,dtype='float32'):
    import torch
    require(isinstance(x,torch.Tensor) and tuple(x.shape)==tuple(shape)
            and str(x.dtype)=='torch.'+dtype and torch.isfinite(x).all(),
            'tensor schema',shape,dtype)


def load(path):
    import torch
    return torch.load(path,weights_only=True,map_location='cpu',mmap=True)


def check_capture(path,w,row,anchor):
    z=load(path)
    for k in ('h1','embedded','update'):
        tensor(z[k],(1,12,N,96))
    tensor(z['context'],(12,4,N,24))
    tensor(z['qkv'],(3,12,4,N,24))
    for k in ('raw_pred','final_pred','correction_weights'):
        tensor(z['native'][k],(1,1,N,4))
    tensor(z['native']['raw_conservation_residual'],(1,1,N))
    for k in ('x','x_raw','y','y_raw'):
        tensor(z['batch'][k],(1,12,N,6) if k.startswith('x') else (1,1,N,4))
    for k in ('day_index','day_type','window_start_slot','target_slot','sample_index'):
        tensor(z['batch'][k],(1,),'int64')
        require(z['batch'][k].item()==w[k],path,k)
    require(hashlib.sha256(z['batch']['y_raw'].numpy().tobytes()).hexdigest()==row['y_sha']
            and row['uid']==w['uid'] and bool(row['qc'])==anchor,path)
    if anchor:
        names={q['name'] for q in row['qc']}
        require({'AV','out_proj','explicit/final_pred','suffix/final_pred','restored/final_pred',
                 'full_svd','topN','singletons'}<=names,path,'missing QC')


def check_basis(path,row):
    data=load(path)
    require(set(data)==set(row['arrays']) and row['positions']==[0,5,11] and row['fit_windows']==60,path)
    for k,(shape,dtype) in row['arrays'].items():
        tensor(data[k],shape,dtype.removeprefix('torch.'))
    for k,shape in {'mean':(12,N,N),'patterns':(16,N*N),'U':(N,63),'V':(N,63),
                    'constant':(12,63,63)}.items():
        tensor(data[k],shape)
    for g in row['groups']:
        if g['actual_nonempty_groups']==g['requested_groups']:
            label=g['axis']+str(g['requested_groups'])
            require(digest(data[label])==g['label_hash'],path,label)
            for i in (1,2):
                rand=data[label+'_'+str(i)]
                require(rand.sort().values.equal(data[label].sort().values),path,label,i)


def check_context(path,uid,keys,rows):
    import math
    data=load(path)
    ids=set(keys)-{ZERO}
    require(set(data['contexts'])==ids and not data['factors'],path)
    cells={(cid,11,h) for cid in ids for h in range(4)}
    for cid,values in data['contexts'].items():
        require(set(values)=={(11,h) for h in range(4)},path,cid)
        metrics=[]
        for pos,(c,g) in values.items():
            tensor(c,(N,24))
            metrics.append(g)
            if cid.startswith((UV+'_',PC+'_')):
                n=int(cid.split('~')[0].split('_')[-1])
                tensor(data['coeff'][pos][cid],(n-1,n-1) if cid.startswith(UV) else (n,))
        row=rows[uid,cid]
        require(row['nonconverged']==sum(not g['converged'] for g in metrics)
                and row['fallbacks']==sum(g['fallback_count'] for g in metrics)
                and row['attention_probability_valid']==all(g['prob'] for g in metrics),path,cid)
        for k in ('e_A','e_AV','e_head_out'):
            require(math.isclose(row[k],sum(g[k] for g in metrics)/4,abs_tol=1e-10),path,cid,k)
    count=len(cells)
    with path.with_suffix('.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            key=(r['candidate_id'],r['t'],r['h'])
            require(r['uid']==uid and key in cells and r['nonfinite']==0,path,key)
            cells.remove(key)
            g=data['contexts'][key[0]][key[1:]][1]
            require(all(r[k]==g[k] for k in ('e_A','e_AV','e_head_out','row_sum_max','negative_mass',
                     'construct_sec','fallback_count')) and r['attention_probability_valid']==g['prob']
                     and r.get('converged',True)==g['converged'],path,key,'inconsistent context')
            if key[0].startswith(NM+'_'):
                require(0<r['n_iter']<=300 and isinstance(r['warnings'],list)
                        and isinstance(r['converged'],bool),path,key)
            if key[0] in PCP:
                require('primal' in r and 'dual' in r and 'history' in r,path,key)
    require(not cells and path.with_suffix('.f32').stat().st_size==count*N*4*4,path,'matrix rows')
    import numpy as np
    raw=np.memmap(path.with_suffix('.f32'),dtype='float32',mode='r',shape=(count,N,4))
    require(np.isfinite(raw[:,:,:3]).all() and not np.isinf(raw[:,:,3]).any(),path,'road statistics')
    return count


def reuse_kind(stage):
    require(stage in LEGACY_COUNTS,'unknown r1 stage',stage)
    if stage in REPLAY_STAGES:
        return 'rescore'
    return 'scope_qc' if stage=='identity_qc' else 'reference'


def admissible(key,entry):
    stage=key.split('/',1)[0]
    if entry.get('origin_task_id')!=key:
        return False
    if entry.get('reuse_kind')=='regenerate':
        return stage in REPLAY_STAGES and bool(entry.get('reason'))
    return (entry.get('reuse_kind')==reuse_kind(stage) and entry.get('origin_stage')==stage
            and entry.get('origin_audit_id')==R1 and bool(entry.get('files')))


def inspect_origin(spec):
    """Run only after the archived receipt and code have been authenticated."""
    import numpy as np
    r=spec['receipt']
    directory=Path(r['directory'])
    ws=spec['windows']
    stage=r['stage']
    key=r['task_id']
    path=legacy_root()/'receipts.json'
    try:
        require(spec['ledger_match'],'missing or inconsistent local receipt',key)
        if stage in ('identity_qc','train_validation_capture'):
            w=ws[0]
            for field,filename in [('x','all_sp_c.npz'),('y','all.npz')]:
                path=Path(w['path'])/filename
                actual=sha(path)
                require(actual==spec['input_hashes'][field] and
                        (field!='y' or actual==w['source_all_sha']),'changed source data',field,actual)
        path=contained(directory.parent/f"receipt-{r['attempt']}.json",legacy_root())
        require(read(path)==r,'receipt does not match archive',path)
        files={}
        for name,h in r['output_hashes'].items():
            path=contained(name,directory)
            require(path.parent==directory and sha(path)==h,'invalid output',path)
            files[path.name]=dict(path=str(path),sha256=h,size=path.stat().st_size,schema=1)
        path=directory
        actual={p.name for p in directory.iterdir()}
        require(set(files)==actual,directory,'unregistered or missing outputs',sorted(set(files)^actual))
        path=directory/'rows.json'
        rows=read(path)
        require(len(rows)==r['actual_rows'],directory)
        files['rows.json']['rows']=len(rows)
        expected={'rows.json'}
        if stage in ('identity_qc','train_validation_capture'):
            for w,row in zip(ws,rows,strict=True):
                name=w['uid']+'.pt'
                expected.add(name)
                require(all(row['files'][k]==v for k,v in spec['input_hashes'].items()),name,'input metadata')
                path=directory/name
                check_capture(path,w,row,stage=='identity_qc')
        elif stage=='bases':
            expected.add('basis.pt')
            require(len(rows)==1 and rows[0]['frequency']==r['frequency'] and rows[0]['head']==r['head'],key)
            path=directory/'basis.pt'
            check_basis(path,rows[0])
        elif stage in ('spectral_anchors','validation_geometry'):
            views=('A','minus_J','minus_column','minus_train')
            cells={(w['uid'],v) for w in ws for v in views}
            for row in rows:
                cell=row['uid'],row['view']
                dim=N if row['exact'] else 128
                require(cell in cells and row['head']==r['head'] and len(row['sigma'])==len(row['cumulative'])==dim
                        and (stage!='spectral_anchors' or row['exact']),key,cell)
                cells.remove(cell)
            require(not cells,key,cells)
            if stage=='validation_geometry':
                for w in ws:
                    for v in views[:2]:
                        name=w['uid']+v+'.pt'
                        expected.add(name)
                        level=next(x['level'] for x in rows if x['uid']==w['uid'] and x['view']==v)
                        path=directory/name
                        for x,shape in zip(load(path),[(N,128),(128,),(128,N)],strict=True):
                            tensor(x,shape,'float64' if level==2 else 'float32')
        else:
            candidates=r['candidate_ids']
            lookup={(x['uid'],x['candidate_id']):x for x in rows}
            require(len(lookup)==len(rows) and set(lookup)=={(w['uid'],k) for w in ws for k in candidates},key)
            for w in ws:
                uid=w['uid']
                for cid in candidates:
                    row=lookup[uid,cid]
                    require(row['scope']==LAST and all(row[k]==w[k] for k in
                        ('frequency','split','date','sampling_seed','period','day_type')),key,uid,cid)
                expected.update(uid+ext for ext in ('.pt','.jsonl','.f32'))
                path=directory/(uid+'.pt')
                n=check_context(path,uid,candidates,lookup)
                files[uid+'.jsonl']['rows']=n
                files[uid+'.f32'].update(rows=n,shape=[n,N,4],dtype='float32')
                if stage=='discovery' and w['period']=='morning' and w['date']==spec['first_val']:
                    for cid in ('svd_raw_16','nmf_stochastic_16','topk_uniform_tail_32',
                                'svd_sparse_residual_16_8','shared_uv_16','sample_pattern_pca_4'):
                        name=uid+'_'+cid+'.npz'
                        expected.add(name)
                        path=directory/name
                        with np.load(path) as z:
                            require(z['permutation'].dtype==np.int64 and
                                    np.array_equal(np.sort(z['permutation']),np.arange(N)),name)
                            for k in ('native','approx','native_sorted','approx_sorted'):
                                require(z[k].shape==(128,128) and z[k].dtype==np.float32,name,k)
        require(set(files)==expected,key,set(files)^expected)
        return dict(origin_audit_id=R1,origin_task_id=key,origin_implementation_sha=IMPLEMENTATION,
                    origin_stage=stage,origin_code_hash=r['code_hash'],origin_rules_hash=r['rules_hash'],
                    origin_receipt_hash=digest(r),origin_model_hash=r['model_before'],directory=str(directory),
                    reason='Authenticated r1 outputs under unchanged operator and input contract',
                    files=files,reuse_kind=reuse_kind(stage))
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,EOFError) as exc:
        return dict(reuse_kind='regenerate' if stage in REPLAY_STAGES else 'blocked',
                    origin_task_id=key,file=str(path),reason=f'{type(exc).__name__}: {exc}')
