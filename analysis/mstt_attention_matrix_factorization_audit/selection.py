"""Blind validation sequence. No test scores are opened here."""
from collections import defaultdict
from pathlib import Path
import subprocess

from .common import (HERE,BASE,PCP,ALL,LAST,FREQS,FAMILIES,SV,CE,PC,UV,NM,HY,KG,BG,TK,TT,
                     controls,digest,sha,require,read,write)
from .scheduler import groups,job_for
from .stages import geo_jobs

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
            yield from read(Path(path)/'rows.json')


def mean(xs):
    return sum(xs)/len(xs)


def score(rows,native,cfg):
    bydate=defaultdict(list)
    for r in rows:
        bydate[r['date']].append((r,native[r['uid']]))
    result={}
    for label in ['all','high','unobserved']:
        dates={}
        for date,pairs in sorted(bydate.items()):
            def value(r):
                return r['final']['mae'][0] if label=='all' else (
                    r['strata'][label]['mae'][0] if r['strata'][label]['n'] else None)
            pairs=[(value(r),value(n)) for r,n in pairs if value(n) is not None]
            if not pairs:
                continue
            a,b=map(mean,zip(*pairs))
            dates[date]=dict(mae=a,native=b,absolute_delta=a-b,
                             fraction=(a-b)/b if b>cfg['zero'] else None)
        if not dates:
            result[label]=dict(n_dates=0,delta=None)
            continue
        avg=mean([v['mae'] for v in dates.values()])
        base=mean([v['native'] for v in dates.values()])
        rel=[v['fraction'] for v in dates.values()]
        defined=None not in rel
        result[label]=dict(n_dates=len(dates),mae=avg,native=base,
            ratio=(avg-base)/base if base>cfg['zero'] else None,delta=mean(rel) if defined else None,
            worst=max(rel) if defined else None,dates=dates)
    main=result['all']
    a,b,c=cfg['accuracy']
    defined=all(v['delta'] is not None for v in result.values() if v['n_dates'])
    passed=defined and main['delta']<=a and main['worst']<=b and all(
        result[k]['delta']<=c for k in ['high','unobserved'] if result[k]['n_dates'])
    result.update(accuracy_pass=passed,defined=defined,windows=len(rows),
        e_AV=mean([r['e_AV'] for r in rows]) if rows[0]['e_AV'] is not None else None,
        physical_nonworsening=all(r['physical_nonworsening'] for r in rows),
        attention_probability_valid=all(r['attention_probability_valid'] for r in rows)
            if rows[0]['attention_probability_valid'] is not None else None,
        numerical_valid=all(r['numerical_valid'] for r in rows),
        nonconverged=sum(r['nonconverged'] for r in rows))
    return result


def validation(p,scope,ids,all_seeds=False):
    wanted={f:set(v) for f,v in ids.items()}
    expected={f:{w['uid'] for w in p.ws['validation'] if w['frequency']==f and
                 (all_seeds or w['sampling_seed']==42)} for f in FREQS}
    native={}
    lookup=defaultdict(list)
    for r in rows_for(p,[s for s in p.reuse if s not in ['train_shared','robust']]):
        f,cid=r['frequency'],r['candidate_id']
        if r['uid'] not in expected[f]:
            continue
        if cid=='native':
            native[r['uid']]=r
        if r['scope']==scope and cid in wanted[f]:
            lookup[f,cid].append(r)
    result={f:{} for f in FREQS}
    for f,keys in wanted.items():
        for cid in sorted(keys):
            data=lookup[f,cid]
            require(len(data)==len(expected[f]) and {r['uid'] for r in data}==expected[f],scope,f,cid,len(data))
            result[f][cid]=score(data,native,p.ctx['config'])
    return result


def choose(cat,scores,phase):
    out={f:[] for f in FREQS}
    for f,table in scores.items():
        for family in FAMILIES:
            ids=sorted((cid for cid in table if cat[cid]['family']==family),key=lambda i:(cat[i]['order'],i))
            best=min(ids,key=lambda i:table[i]['all']['mae'])
            good=[i for i in ids if table[i]['accuracy_pass']]
            if phase=='discovery':
                cheap=[i for i in ids if table[i]['all']['delta'] is not None and
                       table[i]['all']['delta']<=.01 and table[i]['e_AV']<=.05]
                take=[best,cheap[0] if cheap else min(ids,key=lambda i:table[i]['e_AV']),ids[-1]]
            elif phase=='expand':
                take=[] if good else [i for i in cat if cat[i]['family']==family and i not in ids]
            elif phase=='depth':
                take=[best]+good[:1]
            else:
                take=[best]
            out[f].extend(dict.fromkeys(take))
    return out


def confirm(p):
    setup(p)
    cat=p.ctx['cat']
    ws=p.ws['validation']
    val42=[w for w in ws if w['sampling_seed']==42]
    extra=[i for i in cat if cat[i]['family'] in [UV,PC,CE]]
    train_ids=controls(cat,extra)
    evaluate(p,'train_shared',p.ws['train_fit'],lambda f,w:{k:[LAST] for k in train_ids},[11])
    def robust(f,ws):
        keys=list(PCP)
        if ws[0]['split']=='train':
            for cid in cat:
                if cat[cid]['family']==NM:
                    keys.extend([cid,cid+'~restart1',cid+'~restart2'])
        return {k:[LAST] for k in keys}
    evaluate(p,'robust',p.ws['anchors'],robust,[11])
    grid=controls(cat,cat)
    evaluate(p,'discovery',val42,lambda f,w:{k:[LAST] for k in grid},[11])
    a=validation(p,LAST,{f:list(cat) for f in FREQS})
    depth=choose(cat,a,'discovery')
    evaluate(p,'depth',val42,lambda f,w:{k:[ALL] for k in depth[f]})
    initial=validation(p,ALL,depth)
    extension=choose(cat,initial,'expand')
    evaluate(p,'extension',val42,lambda f,w:{k:[ALL] for k in extension[f]})
    b=validation(p,ALL,{f:depth[f]+extension[f] for f in FREQS})
    picks=choose(cat,b,'depth')
    ids={f:controls(cat,picks[f]) for f in FREQS}
    both=lambda f,w:{k:[ALL,LAST] for k in ids[f]}
    evaluate(p,'validation_all_seeds',ws,both)
    confirmed=validation(p,ALL,ids,True)
    mechanism=choose(cat,{f:{k:confirmed[f][k] for k in picks[f]} for f in FREQS},'mechanism')
    freeze=dict(primary=picks,matched=ids,representatives=mechanism,discovery=a,depth=b,
                seed42_initial=depth,extension=extension,five_seed=confirmed,
                last_five_seed=validation(p,LAST,ids,True),scopes=[ALL,LAST],
                basis_hash=p.ctx['basis_hash'],levels=p.ctx['levels'],config=p.ctx['config'],
                identity=p.identity,upstream=p.upstream,code=p.plan['discovery']['source'],
                donor_hash=digest(p.ws['donor_pairs']),parameters=cat,
                reasons='lowest validation seed42 all-history inflow and cheapest passing. Mechanism by five-seed validation.')
    file=p.report/'FROZEN_SELECTION.json'
    if file.exists():
        require(digest(read(file))==digest(freeze),'conflicting freeze')
    else:
        write(file,freeze)
    p.upstream=digest(freeze)
    p.capture(test=True)
    p.stage('test_geometry','heavy',list(geo_jobs(p.ws['test'])))
    evaluate(p,'test_all_history',p.ws['test'],both)
    donors=defaultdict(dict)
    for d in p.ws['donor_pairs']:
        donors[d['recipient']['uid']][d['direction']]=d['donor']
    def interventions(f,ws):
        scopes={k:[f'all_history_single_head/{h}' for h in range(4)]+
                  [f'single_history_all_heads/{t}' for t in [0,5]] for k in mechanism[f]}
        for k in picks[f]:
            if cat[k]['family'] in [UV,PC]:
                for variant in ['same_day_cross_period','same_period_cross_day']:
                    scopes[k+'~'+variant]=[ALL,LAST]
        return scopes
    evaluate(p,'mechanism',val42+[w for w in p.ws['test'] if w['sampling_seed']==42],
             interventions,donors=donors)
    from .cost import costs
    costs(p)
    from .report import publish
    publish(p.root,p.report,p.args.allow_incomplete)
