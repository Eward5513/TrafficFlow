from pathlib import Path
from .common import FREQS, digest, read
from .scheduler import job_for, groups


def by_head(windows):
    for f in FREQS:
        ws=[w for w in windows if w['frequency']==f]
        for h in range(4):
            job=job_for(ws,head=h)
            job.update(key=f'{f}_{h}',date='pooled',split='+'.join(sorted({w['split'] for w in ws})))
            yield job


def geo_jobs(windows):
    for k,ws in groups(windows).items():
        for h in range(4):
            job=job_for(ws,head=h,expected_rows=len(ws)*4)
            job['key']=k+'_'+str(h)
            yield job


def remaining(p):
    jobs=list(by_head(p.ws['train_fit']))
    for j in jobs:
        j['expected_rows']=1
    p.stage('bases','heavy',jobs,['worker.py','bases.py'])
    p.ctx['basis_hash']=digest({k:r['output_hashes'] for k,r in p.records.items() if k.startswith('bases/')})
    jobs=list(by_head(p.ws['anchors']))
    for j in jobs:
        j['expected_rows']=4*len(j['windows'])
    p.stage('spectral_anchors','heavy',jobs,['spectra.py'])
    levels={}
    for d in p.ctx['paths']['spectral_anchors'].values():
        for r in read(Path(d)/'rows.json'):
            name=r['view']
            levels[name]=max(levels.get(name,0),r['level'])
    p.ctx['levels']=levels
    print('Calibrated SVD levels',levels,flush=True)
    p.stage('validation_geometry','heavy',list(geo_jobs(p.ws['validation'])))
    from .selection import confirm
    confirm(p)
