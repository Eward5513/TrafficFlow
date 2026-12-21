"""FP64 aggregation over matched keys, with independent day and sampling summaries."""
from collections import defaultdict
from .common import *
from .bounds import LEVELS
from .coverage import combine_periods
from .score import scored,report_values,acceptance

def divide(a,b):
    return a/b if b else None

def combine(rows,keys,columns,denom):
    sums = defaultdict(lambda:np.zeros(len(columns),float))
    for r in rows:
        sums[tuple(r[k] for k in keys)] += [r[c] for c in columns]
    return [dict(zip(keys,k),**report_values(v,columns,denom)) for k,v in sums.items()]

def rollup(rows,keys,metrics):
    a = defaultdict(lambda:defaultdict(float))
    for row in rows:
        for k in metrics:
            if k in row:
                a[tuple(row[j] for j in keys)][k]+=row[k]
    return [dict(zip(keys,k),**d) for k,d in a.items()]

def residuals(blocks,frequency,split):
    a = {k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    rows = []
    for mode in ('all','idle'):
        for kind in ('distance','G'):
            mask = a['parked'] & (a['idle'] if mode=='idle' else True)
            far = a[kind]>=(4000 if kind=='distance' else 1)
            keys = 2*a['group'][mask]+far[mask]
            order = np.argsort(keys)
            r = a['residual'][mask][order]
            nums = np.bincount(keys,minlength=2800)
            require(len(nums)==2800, 'strata')
            offset = np.cumsum(nums)-nums
            for i in np.flatnonzero(nums):
                v = r[offset[i]:offset[i]+nums[i]]
                rows.append(dict(freq=frequency,split=split,mode=mode,kind=kind,group=int(i//2),
                                 upper=int(i%2),n=len(v),median=float(np.median(v)),under=float((v>0).mean())))
    return rows

def matches(rows):
    pairs = defaultdict(dict)
    for r in rows:
        pairs[r['freq'],r['mode'],r['kind'],r['group']][r['split'],r['upper']] = r
    summary = defaultdict(lambda:np.zeros(8))
    for (f,mode,k,group),a in pairs.items():
        v = summary[f,mode,k]
        v[0]+=1
        if len(a)!=4 or min(r['n'] for r in a.values())<POLICY['residual_min']:
            continue
        v[1]+=1
        diffs = []
        for split in SPLITS[1:]:
            diffs.extend(a[split,1][q]-a[split,0][q] for q in ('median','under'))
        v[2:6]+=diffs
        v[6]+=diffs[0]*diffs[2]>0
        v[7]+=diffs[1]*diffs[3]>0
    return [dict(freq=f,mode=m,kind=k,groups=int(v[0]),supported=int(v[1]),**{
            col:divide(value,v[1]) for col,value in zip(('val_median_diff','val_under_diff','test_median_diff',
            'test_under_diff','median_same_direction','under_same_direction'),v[2:])}) for (f,m,k),v in summary.items()]

def summarize(folder,split,info):
    folder.mkdir(parents=True)
    qc = acceptance(split)
    write(folder/'qc.json',qc)
    ids = np.array(info['ids'])
    edges = info['edges']
    net,opps,examples,cov,risks,usage = [],[],[],[],[],[]
    windows = []
    slices = defaultdict(lambda:0)
    roads = defaultdict(lambda:0)
    panels = defaultdict(dict)
    rem = defaultdict(list)
    methods = None
    for data,src in scored(split):
        f,seed,date,key = [data[k] for k in ('f','seed','date','key')]
        ident = dict(freq=f,seed=seed,date=date)
        for bag,k in [(net,'rows'),(opps,'levels'),(cov,'coverage'),(risks,'risk'),(examples,'examples'),(windows,'window_rows')]:
            bag.extend(dict(**ident,**r) for r in data[k])
        for arm,counts in data['used'].items():
            usage.extend(dict(**ident,arm=arm,level=name,n=v,share=v/sum(counts)) for name,v in zip(LEVELS,counts))
        a = read_arrays(src/(key+'.groups.npz'))
        if methods is None:
            methods = a['methods'].tolist()
            scols,rcols = a['columns'].tolist(),a['road_cols'].tolist()
        require(methods==a['methods'].tolist(),key)
        for i,label in enumerate(a['labels'].tolist()):
            slices[f,label] += a['sums'][:,:,i]
        roads[f] += a['roads']
        panels[f][key] = read_arrays(src/(key+'.periods.npz'))
        rem[f].append(read_arrays(src/(key+'.residual.npz')))
    cols = [k for k in net[0] if k not in ('freq','seed','date','method','scope')]
    macros = combine(net,['method','scope'],cols,qc['n'])
    # Within each sampling series days have equal size. Only the full-network denominator
    # is guaranteed identical across all draws. Report pooled conditional ratios separately.
    draws = combine(net,['freq','seed','method','scope'],cols,qc['n']//20)
    days = combine(net,['date','method','scope'],cols,qc['n']//len(dates()[split]))
    daily = combine(net,['freq','seed','date','method','scope'],cols,W*N)
    for path,rows in [('methods',macros),('seed',draws),('daily',daily),('dates',days),('examples',examples),
                      ('fallback',usage),('opportunity_detail',opps),('coverage_detail',cov),('bounds_detail',risks)]:
        if rows:
            table(folder/(path+'.csv'),rows)
    opp = rollup(opps,['method'],['n','lift','positive','beyond','amount','deficit'])
    table(folder/'opportunity.csv',opp)
    perf = {r['method']:r for r in macros if r['scope']=='network'}
    sd = []
    for method,r in perf.items():
        scores = []
        for f in FREQ:
            a = [row for row in draws if row['freq']==f and row['method']==method and row['scope']=='network']
            require(len(a)==5,method)
            errors = [row['after_mean'] for row in a]
            scores.append(np.mean(errors))
            gains = [row['net_mean'] for row in a]
            sd.append(dict(freq=f,method=method,mae=np.mean(errors),mae_sd=np.std(errors,ddof=1),
                           gain=np.mean(gains),gain_sd=np.std(gains,ddof=1)))
        require(abs(np.mean(scores)-r['after_mean'])<1e-10, method)
        leave = [(r['net']-row['net'])/(r['n']-row['n']) for row in days
                 if row['scope']=='network' and row['method']==method]
        r.update(loo_min=min(leave),loo_max=max(leave))
    table(folder/'frequency.csv',sd)
    table(folder/'network.csv',list(perf.values()))
    cov = rollup(cov,['scope','evidence','actual'],['n','none','one','multi','vehicles','missed'])
    for r in cov:
        for k in ('none','one','multi'):
            r[k+'_rate'] = divide(r[k],r['n'])
        r['missed_share'] = divide(r['missed'],r['vehicles'])
    table(folder/'coverage.csv',cov)
    table(folder/'windows_detail.csv',windows)
    window_counts = rollup(windows,['scope','evidence','K'],['n','Y0','active','every','all_loaded','partial',
                           'none','zero_hits','some_hits','enough'])
    for r in window_counts:
        require(r['active']==r['all_loaded']+r['partial']+r['none'] and r['active']+r['Y0']==r['n'],r)
        for k in ('all_loaded','partial','none','every','zero_hits','some_hits','enough'):
            r[k+'_rate'] = divide(r[k],r['active'] if k in ('all_loaded','partial','none') else r['n']) if r['K'] else None
    table(folder/'windows.csv',window_counts)
    risk = rollup(risks,['method'],['n','L_gt','L_excess','L_lift','L_touched','L_violation','L_safe_idle',
                                     'infinite','conflict','U_lt','U_excess','width','cover','U_touched','U_violation','U_safe_idle'])
    for r in risk:
        for k in 'LU':
            count = k+('_gt' if k=='L' else '_lt')
            if count in r:
                r[k+'_breach'] = divide(r[count],r['n'])
                r[k+'_severity'] = divide(r[k+'_excess'],r[count])
                r[k+'_conditional'] = divide(r[k+'_violation'],r[k+'_touched'])
        if 'cover' in r:
            r.update(coverage=r['cover']/r['n'],mean_width=r['width']/r['n'])
    table(folder/'bounds.csv',risk)
    grouped = []
    for (f,label),a in sorted(slices.items()):
        for method,row in zip(methods,a):
            if row[0]:
                r = dict(freq=f,group=label,method=method,**dict(zip(scols,row)))
                r.update(contribution=r['net']/qc['n'],mae=r['after']/r['n'],gain=r['net']/r['n'],
                         error_share=divide(r['before'],perf[method]['before']))
                grouped.append(r)
    table(folder/'strata.csv',grouped)
    periods,stable,resid,concentration = [],[],[],[]
    for f in FREQ:
        a,b = combine_periods(panels[f],dates()[split],ids,edges,f)
        periods.extend(a)
        stable.extend(b)
        resid.extend(residuals(rem[f],f,split))
        road_rows = []
        for method,blocks in zip(methods,roads[f]):
            for road,row in zip(ids,blocks.T):
                road_rows.append(dict(method=method,edge_id=edges[road],**dict(zip(rcols,row)),contribution=row[2]/qc['n']))
        table(folder/(f+'_roads.csv'),road_rows)
    for m,block in zip(methods,sum(roads.values())):
        positive = np.sort(np.maximum(block[2],0))[::-1]
        zero = sum(r['contribution'] for r in grouped if r['method']==m and r['group']=='Yzero=1')
        top = int(block[2].argmax())
        concentration.append(dict(method=m,top10_positive=divide(positive[:10].sum(),positive.sum()),
                                  positive_roads=int((positive>0).sum()),best_edge=edges[ids[top]],zero_contribution=zero,
                                  nonzero_controlled=block[2].sum()/qc['n']-zero))
    table(folder/'concentration.csv',concentration)
    table(folder/'periods.csv',periods)
    table(folder/'stability.csv',stable)
    table(folder/'residuals.csv',resid)
    def frac(label):
        return sum(r['n'] for r in grouped if r['method']=='T' and r['group']==label)/(W*len(ids)*qc['blocks'])
    all_rate = frac('all=1')
    require(all_rate<=frac('necessary=1')+1e-12,'coverage inequality')
    hit = next(r for r in cov if r['scope']=='scored_fragments' and r['evidence']=='enter' and r['actual'])
    park = next(r for r in cov if r['scope']=='scored_fragments' and r['evidence']=='evidence' and r['actual'])
    period_summary = rollup(periods,['period','seed'],['n','successes','empty'])
    table(folder/'period_totals.csv',period_summary)
    return dict(qc=qc,methods=perf,rate=all_rate,necessary=frac('necessary=1'),hit=hit,park=park,
                period=period_summary,risk={r['method']:r for r in risk},resid=resid,
                focus=[r for r in days if r['method']=='B_position_LU' and r['scope']=='network'],
                concentration=next(r for r in concentration if r['method']=='B_position_LU'),
                top=next(r for r in macros if r['scope']=='T20' and r['method']=='B_position_LU'))
