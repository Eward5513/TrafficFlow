"""Blind validation sequence. No test scores are opened here."""
from collections import defaultdict
import subprocess

from .common import (HERE,ALL,LAST,FREQS,NM,
                     controls,digest,sha,require,read,write)
from .scheduler import groups,job_for
from .stages import geo_jobs
from .artifacts import read_rows
from .decisions import choose,score
from .protocol import (SWAPS, LOCALIZATION, donor_plan, references, matched, shared_ids,
                       diagnostic_ids, legacy_candidates, scope_indices, VERSIONS)

FILES=['selection.py','metrics.py','rows.cpp','decompositions.py','interventions.py','stages.py']


def setup(p):
    lib=p.root/('rows-'+sha(HERE/'rows.cpp')+'.so')
    if not lib.exists():
        tmp=lib.with_suffix('.tmp')
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC','-fopenmp',
                        '-fno-math-errno',str(HERE/'rows.cpp'),'-o',str(tmp)],check=True)
        tmp.replace(lib)
    p.ctx.update(lib=str(lib),first_val=min(w['date'] for w in p.ws['validation']))
    p.done=defaultdict(lambda:defaultdict(set))
    p.forward=defaultdict(set)
    p.reuse=[]


def evaluate(p,name,windows,make,positions=range(12),pool='heavy',donors=None):
    jobs=[]
    for key,ws in groups(windows).items():
        f=ws[0]['frequency']
        wanted=make(f,ws)
        scopes={cid:[s for s in ss if (cid,s) not in p.forward[key]] for cid,ss in wanted.items()}
        scopes={k:v for k,v in scopes.items() if v}
        if not scopes:
            continue
        for cid,requested in scopes.items():
            for scope in requested:
                times,_ = scope_indices(scope)
                require(set(times)<=set(positions),'scope outside plan',cid,scope)
        missing={cid:set(positions)-p.done[key][cid] for cid in scopes if cid!='zero_spatial_update'}
        apps=sum(map(len,missing.values()))*12
        nmf=sum(len(ts) for cid,ts in missing.items() if cid.startswith(NM))*12
        rows=sum(map(len,scopes.values()))*3
        jobs.append(job_for(ws,candidate_ids=sorted(scopes),scope=sorted(set(sum(scopes.values(),[]))),
             scopes=scopes,positions=list(positions),reuse=list(p.reuse),applications=apps,nmf=nmf,
             expected_rows=rows,suffix=rows-3*len(scopes.get('native',[])),
             donors={w['uid']:donors[w['uid']] for w in ws} if donors else {}))
        for cid in scopes:
            p.done[key][cid].update(positions)
            p.forward[key].update((cid,s) for s in scopes[cid])
    p.stage(name,pool,jobs,FILES)
    p.reuse.append(name)


def rows_for(p,names):
    for name in names:
        for path in p.ctx['paths'][name].values():
            yield from read_rows(path)


def validation(p,scope,ids,all_seeds=False):
    expected={f:{w['uid']:w for w in p.ws['validation'] if w['frequency']==f and
                 (all_seeds or w['sampling_seed']==42)} for f in FREQS}
    native={}
    lookup=defaultdict(list)
    for r in rows_for(p,[s for s in p.reuse if s not in ['train_shared','robust','nmf_diagnostic']]):
        f,cid=r['frequency'],r['candidate_id']
        if not all_seeds and r['sampling_seed']!=42:
            continue
        require(r['uid'] in expected[f], 'unexpected validation row', r['uid'])
        if r['scope']!=scope:
            continue
        if cid=='native':
            require(r['uid'] not in native,'duplicate native',r['uid'])
            native[r['uid']]=r
        if cid in ids[f]:
            lookup[f,cid].append(r)
    return {f:{cid:score(lookup[f,cid],native,p.ctx['config'],expected[f]) for cid in sorted(ids[f])}
            for f in FREQS}


def confirm(p):
    setup(p)
    cat=p.ctx['cat']
    ws=p.ws['validation']
    val42=[w for w in ws if w['sampling_seed']==42]
    train_ids=legacy_candidates(cat,'train_shared','train')
    evaluate(p,'train_shared',p.ws['train_fit'],lambda f,w:{k:[LAST] for k in train_ids},[11])
    def robust(f,ws):
        return {k:[LAST] for k in legacy_candidates(cat,'robust',ws[0]['split'])}
    evaluate(p,'robust',p.ws['anchors'],robust,[11])
    extra=diagnostic_ids(cat,p.ctx['config'])
    train_anchors=[w for w in p.ws['anchors'] if w['split']=='train']
    evaluate(p,'nmf_diagnostic',train_anchors if extra else [],lambda f,w:{k:[LAST] for k in extra},[11])
    grid=legacy_candidates(cat,'discovery','validation')
    evaluate(p,'discovery',val42,lambda f,w:{k:[LAST] for k in grid},[11])
    a=validation(p,LAST,{f:list(cat) for f in FREQS})
    depth,log=choose(cat,a,'discovery')
    refs=references(cat)
    # Native is paired within the same scope at each stage.
    depth_ids={f:sorted(set(depth[f]+refs)) for f in FREQS}
    evaluate(p,'depth',val42,lambda f,w:{k:[ALL] for k in depth_ids[f]})
    initial=validation(p,ALL,depth_ids)
    automatic={f:{k:initial[f][k] for k in depth[f]} for f in FREQS}
    extension,records=choose(cat,automatic,'expand')
    log+=records
    for f in FREQS:
        extension[f]=[k for k in extension[f] if a[f][k]['eligible']]
    for record in records:
        record['chosen']=[k for k in record['chosen'] if k in extension[record['frequency']]]
    evaluate(p,'extension',val42,lambda f,w:{k:[ALL] for k in extension[f]})
    b=validation(p,ALL,{f:depth[f]+extension[f] for f in FREQS})
    picks,records=choose(cat,b,'depth')
    log+=records
    ids={f:matched(cat,picks[f]) for f in FREQS}
    evaluate(p,'validation_all_seeds',ws,lambda f,w:{k:[ALL,LAST] for k in ids[f]})
    confirmed=validation(p,ALL,ids,True)
    last=validation(p,LAST,ids,True)
    primary={f:[k for k in picks[f] if confirmed[f][k]['eligible'] and last[f][k]['eligible']]
             for f in FREQS}
    mechanism,records=choose(cat,{f:{k:confirmed[f][k] for k in primary[f]} for f in FREQS},'mechanism')
    for f in FREQS:
        for k in picks[f]:
            log.append(dict(phase='five_seed_freeze',frequency=f,family=cat[k]['family'],candidate_id=k,
                chosen=[k] if k in primary[f] else [],status='ELIGIBLE' if k in primary[f] else 'INELIGIBLE',
                rejected={scope:table[f][k]['eligibility_reasons'] for scope,table in [(LAST,last),(ALL,confirmed)]}))
    log+=records
    selected={f:matched(cat,primary[f]) for f in FREQS}
    require(all(set(selected[f])<=set(ids[f]) for f in FREQS),'unregistered test comparison')
    donors=donor_plan(ws+p.ws['test'],p.ws['donor_pairs'])
    freeze=dict(legacy_pairings={f:{k:controls(cat,[k]) for k in primary[f]} for f in FREQS},
                primary=primary,matched=selected,representatives=mechanism,discovery=a,depth=b,
                prespecified_mechanism_reference=refs,depth_registered=depth_ids,
                primary_shortlist=picks,validation_registered=ids,decision_log=log,
                seed42_initial=depth,seed42_scores=initial,extension=extension,five_seed=confirmed,
                last_five_seed=last,scopes=[ALL,LAST],semantic_versions=VERSIONS,
                basis_hash=p.ctx['basis_hash'],levels=p.ctx['levels'],config=p.ctx['config'],
                identity=p.identity,upstream=p.upstream,code=p.plan['discovery']['source'],
                donor_hash=digest(p.ws['donor_pairs']),parameters=cat,
                reasons='Eligible seed42 all-history best and cheapest pass. Representative by eligible five-seed MAE.')
    file=p.report/'FROZEN_SELECTION.json'
    if file.exists():
        require(digest(read(file))==digest(freeze),'conflicting freeze')
    else:
        write(file,freeze)
    require(read(file)==freeze,'freeze readback')
    p.ctx['freeze_hash']=p.upstream=digest(freeze)
    p.capture(test=True)
    p.stage('test_geometry','heavy',list(geo_jobs(p.ws['test'])))
    evaluate(p,'test_all_history',p.ws['test'],lambda f,w:{k:[ALL,LAST] for k in selected[f]})
    def interventions(f,ws):
        scopes={k:LOCALIZATION for k in mechanism[f]}
        for k in shared_ids(cat,selected[f]):
            for variant in SWAPS:
                scopes[k+'~'+variant]=[ALL,LAST]
        return scopes
    evaluate(p,'mechanism',val42+[w for w in p.ws['test'] if w['sampling_seed']==42],
             interventions,donors=donors)
    from .cost import costs
    costs(p)
    from .report import publish
    publish(p.root,p.report,p.args.allow_incomplete)
