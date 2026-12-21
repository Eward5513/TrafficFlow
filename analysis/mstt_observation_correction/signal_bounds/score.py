"""Join frozen actions to the evaluation ledger, never the opposite direction."""
from .common import *
from .bounds import ARMS,GEO,LEVELS,dayside
from .coverage import audit_coverage

REF = dict(T=(2.11618,2.41189),nonnegative=(2.11373,2.40940),B=(2.11361,2.40925),
           minT=(1.06726,1.46221),minB=(1.06469,1.45957),H=(2.09509,2.38009))

def archived(f,seed,split,dates_):
    from datetime import datetime
    sources = read(product('inventory')/'inputs.json')['sources'][f]
    result = {}
    for role,ref in sources.items():
        p = dr.output_root()/ref['path']/'predictions'/f'seed_{seed}'/(split+'.npz')
        if not p.is_file():
            continue
        ident = read(p.with_suffix('.identity.json'))
        require(ident['checkpoint_sha256']==ref['sha256'] and ident['run_id']==ref['run_id']
                and ident['split']==split and ident['seed']==seed and ident['checkpoint_role']=='inflow',p)
        days = len(dates_)
        with np.load(p) as z:
            for k,v in [('sample_index',np.arange(days*W)),('window_start_slot',np.tile(np.arange(W),days)),
                        ('target_slot',np.tile(np.arange(11,288),days)),('day_index',np.repeat(
                            [datetime.strptime(d,'%Y_%m_%d').weekday() for d in dates_],W))]:
                check_equal(z[k].ravel(),v,str(p)+k)
            pred = z['pred_raw'].reshape(days,W,N,4)
            require(np.isfinite(pred).all() and np.max(abs(pred[...,3]-pred[...,2]-pred[...,0]+pred[...,1]))<1e-4,p)
            result[role] = (pred[...,0],z['y_raw'].reshape(days,W,N,4)[...,0])
    return result

def compare(P,Q,Y):
    err = Y-P
    delta = Q-P
    g = abs(err)-abs(Y-Q)
    active,good,bad = delta!=0,g>0,g<0
    right = err*delta>0
    crossed = (Q-Y)*delta>0
    harm = np.maximum(-g,0)
    benefit = np.maximum(g,0)
    wrong = (~right)&active
    return dict(n=np.ones(len(Y),'i1'),before=abs(err),after=abs(Y-Q),
                low=np.maximum(err,0),high=np.maximum(-err,0),low2=np.maximum(Y-Q,0),high2=np.maximum(Q-Y,0),
                bias=P-Y,bias2=Q-Y,moved=active,up=delta>0,down=delta<0,right=right,
                improved=good,damaged=bad,tie=g==0,no_action=~active,saved=benefit,harm=harm,net=g,
                wrong=wrong,overshoot_bad=right&bad,wrong_cost=harm*wrong,overshoot_cost=harm*right,
                valid_win=good&~crossed,cross_win=good&crossed,cross_bad=crossed&bad,
                cross_tie=crossed&active&(g==0),up_gain=g*(delta>0),down_gain=g*(delta<0))

def reduce_values(values,mask=None):
    return np.array([np.sum(v if mask is None else v[mask],dtype='f8') for v in values.values()])

def report_values(row,names,denom):
    stats = dict(zip(names,row.tolist()))
    n = stats['n']
    for x in ('before','after','bias','bias2','low','low2','high','high2','net','moved','improved','damaged','tie'):
        stats[x+'_mean'] = stats[x]/n if n else None
    stats['direction'] = stats['right']/stats['moved'] if stats['moved'] else None
    stats['contribution'] = stats['net']/denom
    return stats

def diagnostics(Y,X,P,L,U):
    badL = L>Y
    goL = L>P
    valid = U is not None
    a = dict(n=len(Y),L_gt=int(badL.sum()),L_excess=int(np.maximum(0,L-Y).sum()),L_lift=int((L-X).sum()),
             L_touched=int(goL.sum()),L_violation=int((badL&goL).sum()),L_safe_idle=int((~badL&~goL).sum()),
             infinite=0 if valid else len(Y),conflict=0)
    if valid:
        badU = U<Y
        goU = U<P
        require(not np.any(goL&goU) and np.all((X<=L)&(L<=U)),'interval overlap')
        a.update(U_lt=int(badU.sum()),U_excess=int(np.maximum(0,Y-U).sum()),width=int((U-L).sum()),
                 cover=int((~badL&~badU).sum()),U_touched=int(goU.sum()),U_violation=int((badU&goU).sum()),
                 U_safe_idle=int((~badU&~goU).sum()))
    return a

def score_block(folder,c,info,tiers,key,date,f,seed,split,refs,di):
    base = product('extract',date)
    ids = c['ids']
    n = len(ids)
    frozen = read_arrays(product('act',date)/(key+'.npz'))
    z = read_arrays(base/(key+'.visible.npz'))
    features = read_arrays(product('features',date)/(key+'.npz'))
    truth = read_arrays(base/(key+'.score.npz'))
    with np.load(base/'physical.npz') as a:
        full,y = a['Y'][11:],a['y']
    x = z['X'][11:]
    e = info['edges']
    with np.load(block(f,seed,date,split)) as a:
        check_equal(a['A'].astype(float)+a['r'],full,key+' A+r',e)
    T,A = frozen['T'].astype(float),frozen['A'].astype(float)
    for role,(p,v) in refs.items():
        check_equal(T if role=='E' else A,p[di],key+role,e)
        check_equal(full,v[di],key+role+' Y',e)
    B = np.maximum(x,T)
    H = np.maximum(x,T+(x+.9*A-T)/3)
    require(np.all((0<=x)&(x<=full)),key)
    oracle,windows,coverage,period,window_rows = audit_coverage(c,z,y,truth,features)
    # All five-minute fragment periods, including midnight warm-up for calendar questions.
    frag = np.stack([features['K'],features['hit'],np.zeros_like(features['hit']),np.zeros_like(features['hit']),
                     np.zeros_like(features['hit']),np.zeros_like(features['hit']),np.zeros_like(features['hit']),
                     np.zeros_like(features['hit'])],axis=-1).reshape(288,n,8)
    fr = c['fr']
    ix = fr[:,0]*n+fr[:,1]
    runs = np.zeros(288*n,'i4')
    loc = np.flatnonzero(np.r_[True,ix[1:]!=ix[:-1]])
    for j in range(int(features['K'].max())):
        i = np.flatnonzero(features['K']>j)
        fi = loc[i]+j
        runs[i] = np.where(z['x'][fi]>0,runs[i]+1,0)
        best = runs[i]>frag.reshape(-1,8)[i,4]
        b = i[best]
        frag.reshape(-1,8)[b,4] = runs[b]
        frag.reshape(-1,8)[b,6] = fr[fi[best]-runs[b]+1,2]
        frag.reshape(-1,8)[b,7] = fr[fi[best],3]
    period['fragments'] = frag.transpose(1,0,2)
    save(folder/(key+'.periods.npz'),**period)
    save(folder/(key+'.coverage.npz'),**windows,**{'oracle_'+k:v for k,v in oracle.items()})
    feat = {k:v[11*n:] for k,v in features.items()}
    w = {k:v[11*n:] for k,v in windows.items()}
    select = np.zeros(N,bool)
    select[ids] = True
    other = ~select
    def ctl(a):
        return a[:,ids].ravel()
    Y,X,t = map(ctl,(full,x,T))
    C,D = ctl(B),ctl(H)
    tier = np.tile(tiers[ids],W)
    hour = np.repeat(np.arange(11,288)//12,n)
    positions = feat['vehicles']
    groups = dict(tier=tier,hour=hour,X=np.minimum(X,2),T20=t>=20,Yzero=Y==0,
                  errors=np.searchsorted([2,5,10],abs(Y-t),side='right'),hit=feat['hit'],K=feat['K'],
                  miss=feat['miss'],old=feat['old'],carry=feat['carry'],trim=feat['left']+2*feat['right'],
                  parking=np.minimum(positions,2),pair=feat['pairOK'],stops=np.minimum(feat['s'],2),
                  reliable=frozen['position_level'][11*n:]>=8,G=feat['G']>0,
                  **{k:v for k,v in w.items() if k.endswith('_class') or k.startswith('necessary')})
    for suffix in ('','_complete'):
        groups['all'+suffix] = w['enter'+suffix+'_all']
    groups.update({k+'_T20':np.where(t>=20,a,9) for k,a in list(groups.items()) if k.endswith('_class')})
    categorical = {k:np.asarray(v,dtype='i4') for k,v in groups.items()}
    subsets = dict(controlled=None,position=feat['available'],absent=~feat['available'],single=positions==1,
                   multiple=positions>=2,pair=feat['pairOK'],supported=groups['reliable'],T20=t>=20,
                   geometric=feat['G']>0,common_queue=feat['available']&(feat['G']>0))
    idx = np.tile(np.arange(n),W)
    group_labels = []
    group_keys = []
    for k,v in categorical.items():
        group_keys.append(v+len(group_labels))
        group_labels.extend(f'{k}={i}' for i in range(int(v.max())+1))
    # A single vectorized reduction per statistic, with no floating point downcast.
    key_matrix = np.concatenate(group_keys)
    rows,totals,roads,levels,risk,methods = [],[],[],[],[],[]
    sums = {}
    group_cols = ('n','before','after','net','moved','saved','harm','low','high','wrong_cost','overshoot_cost')
    road_cols = ('n','before','net','moved','harm','saved','low','high')
    zero = {}
    def evaluate(method,p,q,rest,added=None):
        v = compare(p,q,Y)
        names = list(v)
        controlled = reduce_values(v)
        whole = rest+controlled
        active = v['moved']
        require(abs(whole[1]-whole[2]-whole[names.index('net')])<1.e-6 and
                np.allclose(v['harm'],v['wrong_cost']+v['overshoot_cost'],rtol=0,atol=1.e-10),method)
        for scope,mask in dict(subsets,moved=active).items():
            a = controlled if mask is None else reduce_values(v,mask)
            rows.append(dict(method=method,scope=scope,**dict(zip(names,a.tolist()))))
        rows.append(dict(method=method,scope='network',**dict(zip(names,whole.tolist()))))
        sums[method] = whole[names.index('net')]
        methods.append(method)
        roads.append(np.stack([v[k].reshape(W,n).sum(0,dtype='f8') for k in road_cols]))
        # Avoid a large repeated matrix for methods with no changes.
        totals.append(np.stack([np.bincount(key_matrix,weights=np.tile(v[k],len(group_keys)),
                                 minlength=len(group_labels)) for k in group_cols]))
        if added is not None:
            levels.append(dict(method=method,n=len(Y),lift=int(added.sum()),positive=int((added>0).sum()),
                               beyond=int((q>p).sum()),amount=float(np.maximum(q-p,0).sum()),
                               deficit=float(np.maximum(Y-q,0).sum())))
    def outside(p,q):
        return reduce_values(compare(p[:,other].ravel(),q[:,other].ravel(),full[:,other].ravel()))
    for method,p,q in [('T',T,T),('nonnegative',T,np.maximum(0,T)),('B',T,B),('H',T,H),
                       ('minT',T,np.minimum(T,full)),('minB',B,np.minimum(B,full)),('maxB',B,np.maximum(B,full))]:
        evaluate(method,ctl(p),ctl(q),outside(p,q))
    zero['B'],zero['H'] = outside(B,B),outside(H,H)
    for k,L in oracle.items():
        evaluate('oracle_'+k,C,np.maximum(C,L),zero['B'],L-X)
    for b,P in [('B',C),('H',D)]:
        for m in (*GEO,*ARMS):
            label = b+'_'+m
            L = frozen[m+'_L'][11*n:]
            U = frozen[m+'_U'][11*n:] if m in ARMS else None
            sign = frozen[label]
            lower = np.maximum(P,L)
            upper = np.minimum(P,U) if U is not None else P
            require(np.all(L>=X) and np.array_equal(sign,(P<L).astype('i1')-(P>upper).astype('i1')),label)
            risk.append(dict(method=label,**diagnostics(Y,X,P,L,U)))
            evaluate(label+'_L',P,lower,zero[b],L-X)
            if U is not None:
                both = np.minimum(lower,U)
                evaluate(label+'_U',P,upper,zero[b])
                evaluate(label+'_LU',P,both,zero[b])
                require(abs(sums[label+'_LU']-sums[label+'_L']-sums[label+'_U'])<1.e-6,label)
                if m=='position':
                    prev = np.clip(P,frozen['motion_L'][11*n:],frozen['motion_U'][11*n:])
                    require(np.all(prev[~feat['available']]==both[~feat['available']]),label)
                    evaluate(b+'_position_increment',prev,both,zero[b])
    used = {m:np.bincount(frozen[m+'_level'][11*n:],minlength=len(LEVELS)).tolist() for m in ARMS}
    save(folder/(key+'.groups.npz'),methods=np.array(methods),labels=np.array(group_labels),
         columns=np.array(group_cols),sums=np.stack(totals),road_cols=np.array(road_cols),roads=np.stack(roads))
    rkey = ((np.searchsorted(POLICY['t_cuts'],t,side='right')*7+
             np.searchsorted(POLICY['x_cuts'],X,side='right'))*4+tier)*5+np.searchsorted(POLICY['hours'],hour,side='right')
    save(folder/(key+'.residual.npz'),group=rkey,residual=Y-t,distance=feat['distance'],G=feat['G'],
         parked=feat['available'],idle=(frozen['B_position']==0)&(frozen['B_motion']==0))
    # Representative positions link day ledger keys to the actual actions.
    geo = read_arrays(product('features',date)/(key+'.geometry.npz'))
    examples = []
    for label,condition in [('carry',z['parkedOld']>0),('repeat',z['repeat']>0),('far',geo['pick']==1),
                            ('pair',geo['pick']==2),('merged',geo['merged']),('rejected',(z['why']!=0)&(geo['pick']==0)),
                            ('geometry_violation',np.isin(ix,11*n+np.flatnonzero(X+feat['G']>Y)))]:
        ii = np.flatnonzero(condition&(fr[:,0]>=11)&(z['parked']>0))
        if len(ii):
            i = ii[0]
            j = ix[i]-11*n
            examples.append(dict(case=label,edge=e[ids[fr[i,1]]],slot=int(fr[i,0]),fragment=int(i),
                     start=int(fr[i,2]),end=int(fr[i,3]),X=int(X[j]),Y=int(Y[j]),T=float(t[j]),G=int(feat['G'][j]),
                     distance=int(z['far'][i]),gap=int(z['gap'][i]),deduct=int(z['subtract'][i]),
                     pick=int(geo['pick'][i]),why=int(z['why'][i]),old=int(z['parkedOld'][i]),repeat=int(z['repeat'][i]),
                     tail_car=int(truth['tailCar'][i]),tail_second=int(z['tailTime'][i]),tail_lane=int(z['tailLane'][i]),
                     queue=int(oracle['queue'][j]-X[j]),action=int(frozen['B_geo'][j])))
    return dict(key=key,date=date,f=f,seed=seed,split=split,rows=rows,risk=risk,levels=levels,used=used,
                coverage=coverage,window_rows=window_rows,examples=examples,refs=list(refs),truth=digest_bytes(full))

def digest_bytes(matrix):
    import hashlib
    return hashlib.sha256(matrix.tobytes()).hexdigest()

def score(folder,f,seed,split):
    ds = dates()[split]
    refs = archived(f,seed,split,ds)
    c = clock()
    info = meta()
    tiers = read_arrays(product('spacing')/'training.npz')['tier']
    for di,date in enumerate(ds):
        key = tag(f,seed,date)
        note(phase='scoring',key=key)
        write(folder/(key+'.json'),score_block(folder,c,info,tiers,key,date,f,seed,split,refs,di))

def scored(split):
    for f,seed in groups(split):
        source = product(split,f'{f}_{seed}')
        for date in dates()[split]:
            key = tag(f,seed,date)
            yield read(source/(key+'.json')),source

def acceptance(split):
    rows = []
    by_day = {}
    n = 0
    for data,_ in scored(split):
        check = data['truth']
        require(by_day.setdefault(data['date'],check)==check,data['key'])
        block = {r['method']:r for r in data['rows'] if r['scope']=='network'}
        require(all(r['n']==W*N for r in block.values()),data['key'])
        n += W*N
        rows.append([block[k]['after'] for k in REF])
    require(n=={'validation':31156960,'test':38946200}[split],n)
    actual = dict(zip(REF,(np.sum(rows,axis=0,dtype=float)/n).tolist()))
    for k,x in actual.items():
        expected = REF[k][int(split=='test')]
        require(abs(x-expected)<=.00000501,(split,k,x,expected))
    return dict(n=n,mae=actual,truth=by_day,blocks=len(rows))

def seal(folder):
    val = acceptance('validation')
    write(folder/'seal.json',dict(approved=True,rule='all methods unchanged after validation QC; no selection',
          validation=val,tables={f:sha(product('fit',f)/'tables.npz') for f in FREQ},
          params=sha(product('spacing')/'parameters.json'),policy=POLICY,implementation=git('rev-parse','HEAD'),
          validation_receipts=[sha(OPS/'receipts/validation'/f'{f}_{s}.json') for f,s in groups('validation')]))
