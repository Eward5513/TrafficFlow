"""Visible computation has no truth, oracle ranks, full queues, tripinfo or schedule input."""
from .common import *

LEVELS = ('global','X','context','local','cycle_coarse','cycle','motion_coarse','motion','position_coarse','position')
ARMS = dict(local=3,cycle=5,motion=7,position=9)
GEO = ('far','pair','geo')

def layout(fr,n):
    index = fr[:,0]*n+fr[:,1]
    start = np.flatnonzero(np.r_[True,index[1:]!=index[:-1]])
    counts = np.diff(np.r_[start,len(fr)])
    require(len(start)==288*n,'window index')
    return index,start,counts

def longest(miss,start,counts):
    running = np.zeros(len(start),dtype='i4')
    high = running.copy()
    for k in range(int(counts.max())):
        active = counts>k
        running[active] = np.where(miss[start[active]+k],running[active]+1,0)
        high = np.maximum(high,running)
    return high

def visible(z,fr,ids,params):
    index,start,K = layout(fr,len(ids))
    def total(a):
        return np.add.reduceat(a.astype('i4'),start).astype('i4')
    def peak(a):
        return np.maximum.reduceat(a,start)
    def winner(a):
        return np.minimum.reduceat(np.where(a==peak(a)[index],np.arange(len(fr)),len(fr)),start)
    h,m = params['h'],params['margin']
    farRaw = np.maximum(0,(z['farOK']-m+h-1)//h)
    far = np.maximum(0,farRaw-z['subtract'])
    pair = np.maximum(0,(z['pairOK']+h-1)//h-1)
    best = np.maximum(far,pair)
    chosen = winner(best)
    pick = np.full(len(fr),0,dtype='i1')
    pick[chosen] = np.where(best[chosen]==0,0,np.where(pair[chosen]>=far[chosen],2,1))
    # Single winner over lanes, repeated reds and fragments. A tie favors the pair.
    geo = dict(farRaw=farRaw,farNet=far,pairNet=pair,pick=pick,
               merged=(best>0)&(pick==0),reject=z['why'])
    count = z['x']
    X = z['X'][:,ids].ravel()
    hit = total(count>0)
    check_equal(total(count),X,'visible X')
    out = dict(X=X,K=K.astype('i4'),hit=hit,miss=longest(count==0,start,K),maxX=peak(count),
               minSec=np.minimum.reduceat(fr[:,5],start),hitSec=total(fr[:,5]*(count>0)),
               fullK=total((fr[:,6]+fr[:,7])==0),left=fr[start,6],right=fr[start+K-1,7],
               G=peak(best),farG=peak(far),pairG=peak(pair),distance=peak(z['far']),
               gap=peak(z['gap']),vehicles=peak(z['parked']),available=peak(z['parked'])>0,
               farOK=peak(z['farOK'])>0,pairOK=peak(z['pairOK'])>0)
    for k in ('s','same','through','clear','release','repeat','starts','changed','slow','postGreen','exited'):
        out[k] = total(z[k])
    out.update(old=peak(z['old'])>0,carry=peak(z['carry'])>0,censored=z['censored'][start+K-1],
               stopHit=total(z['parked']>0),seenHit=total(z['seen']>0),newHit=total(z['s']>0))
    return out,geo

def features(folder,date,split):
    c = clock()
    params = read(product('spacing')/'parameters.json')
    for f,seed in groups(split):
        key = tag(f,seed,date)
        z = read_arrays(product('extract',date)/(key+'.visible.npz'))
        out,geo = visible(z,c['fr'],c['ids'],params)
        save(folder/(key+'.npz'),**out)
        save(folder/(key+'.geometry.npz'),**geo)
        note(phase='features',key=key,positions=int(out['available'].sum()),G=int(out['G'].sum()))

def bins(z,tiers,daytype):
    x = np.searchsorted(POLICY['x_cuts'],z['X'],side='right')
    tier = np.tile(tiers,288)
    time = np.repeat(np.searchsorted(POLICY['hours'],np.arange(288)//12,side='right'),len(tiers))
    context = (x*4+tier)*5+time
    base = context*2+daytype
    cover = np.minimum(3,z['hit'])
    pattern = (np.minimum(3,z['miss'])*2+(z['maxX']>=2))*2+(z['hitSec']>=150)
    size = (np.minimum(3,z['K']-1)*2+(z['minSec']>=30))
    coarse = (x*4+tier)*4+cover
    cycle = ((base*4+cover)*16+pattern)*8+size
    stop = np.minimum(2,z['starts']+(z['stopHit']>0).astype('i4')*(z['starts']==0))
    motion = (stop*2+(z['through']>0))*2+(z['clear']>0)
    simple = (base*4+cover)*3+stop
    location = np.searchsorted([1500,4000,8000],z['distance'],side='right')
    position = (location*3+np.searchsorted([1,2000],z['gap'],side='right'))*4
    position += np.where(z['G']>0,3,np.where(z['pairOK'],2,z['farOK'].astype('i4')))
    # Coarse alternatives retain the new evidence if the detailed parent is sparse.
    columns = [np.zeros_like(x),x,context,base,coarse,cycle,
               simple,cycle*12+motion,(coarse*3+stop)*4+location,
               ((base*4+cover)*12+motion)*48+position]
    return [np.where(z['available'],a,-1) if k>=8 else a for k,a in enumerate(columns)]

def dayside():
    return {r['date']:int(r['arranged_rest']) for r in records(CAL)}

def fitted(folder,f):
    ids = clock()['ids']
    tier = read_arrays(product('spacing')/'training.npz')['tier'][ids]
    history,missing = [],[]
    for date in dates()['train']:
        key = tag(f,42,date)
        z = read_arrays(product('features',date)/(key+'.npz'))
        history.append([a[11*len(ids):] for a in bins(z,tier,dayside()[date])])
        with np.load(product('extract',date)/'physical.npz') as y:
            missing.append((y['Y'][:,ids].ravel()-z['X'])[11*len(ids):])
    M = np.concatenate(missing)
    require(len(history)==20 and M.min()>=0,f)
    arrays = {}
    for label,columns in zip(LEVELS,zip(*history)):
        values = np.concatenate(columns)
        active = values>=0
        keys,nums = np.unique(values[active],return_counts=True)
        dd = np.zeros_like(nums)
        for col in columns:
            dd[np.searchsorted(keys,np.unique(col[col>=0]))] += 1
        ok = (nums>=POLICY['minimum'])&(dd>=POLICY['minimum_dates'])
        # Nearest-rank empirical quantiles, ordered by bin and whole-window M.
        offsets = np.cumsum(nums)-nums
        m = M[active]
        ordered = m[np.lexsort((m,values[active]))]
        q = [ordered[offsets+np.ceil(nums*p).astype('i8')-1] for p in POLICY['quantiles']]
        arrays[label] = np.stack([keys,nums,dd,*q,ok],axis=1).astype('i4')
        note(phase='training statistics',freq=f,level=label,accepted=int(ok.sum()))
    save(folder/'tables.npz',**arrays)
    write(folder/'spec.json',dict(f=f,days=dates()['train'],seed=42,levels=LEVELS,arms=ARMS,policy=POLICY))

def estimate(z,tier,daytype,tables):
    X = z['X']
    L,U,used = np.copy(X),np.copy(X),np.full(X.shape,-1,'i1')
    out = dict(far_L=X+z['farG'],pair_L=X+z['pairG'],geo_L=X+z['G'])
    for i,(label,keys) in enumerate(zip(LEVELS,bins(z,tier,daytype))):
        rows = tables[label]
        if len(rows):
            idx = np.minimum(len(rows)-1,np.searchsorted(rows[:,0],keys))
            good = (rows[idx,0]==keys)&(rows[idx,5]>0)
            L[good] = X[good]+rows[idx[good],3]
            U[good] = X[good]+rows[idx[good],4]
            used[good] = i
        if i in ARMS.values():
            require(np.all(used>=0) and np.all((X<=L)&(L<=U)),label)
            out.update({label+'_L':L.copy(),label+'_U':U.copy(),label+'_level':used.copy()})
    require(np.all((used<8)|z['available']),'position routing')
    return out

def apply(folder,date,split):
    ids = clock()['ids']
    tier = read_arrays(product('spacing')/'training.npz')['tier'][ids]
    old = read(OLD/'manifest.json')
    if split=='test':
        lock = read(product('seal')/'seal.json')
        require(lock['policy']==POLICY and lock['approved'], 'unsealed')
    for f in FREQ:
        path = product('fit',f)/'tables.npz'
        if split=='test':
            require(sha(path)==lock['tables'][f],path)
        tables = read_arrays(path)
        for seed in SEEDS:
            key = tag(f,seed,date)
            z = read_arrays(product('features',date)/(key+'.npz'))
            limits = estimate(z,tier,dayside()[date],tables)
            p = block(f,seed,date,split)
            require(old[f'{f}/{split}_{date}_{seed}.npz']==[p.stat().st_size,sha(p)],p)
            with np.load(p) as frozen:
                T,A = frozen['E'],frozen['A']
            require(T.shape==A.shape==(W,N) and np.isfinite(T).all() and np.isfinite(A).all(),p)
            # Freeze the two input forecasts and every signed action before joining any label.
            n = len(ids)*11
            X = z['X'][n:]
            t,a = T[:,ids].ravel().astype(float),A[:,ids].ravel().astype(float)
            for base,pred in [('B',np.maximum(X,t)),('H',np.maximum(X,t+(X+.9*a-t)/3))]:
                for method in (*GEO,*ARMS):
                    lower = limits[method+'_L'][n:]
                    upper = limits[method+'_U'][n:] if method in ARMS else np.inf
                    limits[base+'_'+method] = (pred<lower).astype('i1')-(pred>upper).astype('i1')
            save(folder/(key+'.npz'),T=T,A=A,**limits)
            note(phase='frozen actions',key=key,split=split)
