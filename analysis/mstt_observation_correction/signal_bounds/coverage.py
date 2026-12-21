"""Post-action coverage and counterfactuals. No imports from this module in bounds."""
from .common import *
from .bounds import layout, longest

def run_stats(hit,starts,lengths):
    # prefix, suffix and longest run per period (for concatenation across midnight).
    require(np.all(lengths>0),'empty period')
    a = np.arange(len(hit))
    begin = np.repeat(starts,lengths)
    end = np.repeat(starts+lengths,lengths)
    prev = np.maximum.accumulate(np.where(hit,-1,a))
    nxt = np.minimum.accumulate(np.where(hit,len(hit),a)[::-1])[::-1]
    count = np.add.reduceat(hit,starts)
    run = a-np.maximum(prev,begin-1)
    best = np.maximum.reduceat(run,starts)
    return np.stack([lengths,count,np.minimum(nxt,end)[starts]-starts,run[starts+lengths-1],
                     best,np.minimum.reduceat(np.where(run==np.repeat(best,lengths),a,len(hit)),starts)],axis=-1)

def periods(c,z):
    fr,cy,ids = c['fr'],c['cy'],c['ids']
    cx = np.bincount(fr[:,4],weights=z['x'],minlength=len(cy))
    results = {}
    for name,duration in (('day',86400),('hour',3600),('window',300)):
        period = cy[:,1]//duration
        active = np.flatnonzero((cy[:,6]==1)&(period==(cy[:,2]-1)//duration))
        key = cy[active,0]*(86400//duration)+period[active]
        counts = np.bincount(key,minlength=len(ids)*(86400//duration))
        good = counts>0
        stats = np.zeros((len(counts),8),dtype='i4')
        stats[good,:6] = run_stats(cx[active]>0,np.cumsum(counts)[good]-counts[good],counts[good])
        ok = stats[:,4]>0
        stats[ok,6] = cy[active[stats[ok,5]-stats[ok,4]+1],1]
        stats[ok,7] = cy[active[stats[ok,5]],2]
        results[name] = stats.reshape(len(ids),-1,8)
    return results

def audit_coverage(c,z,y,truth,feat):
    fr,cy,ids = c['fr'],c['cy'],c['ids']
    n = len(ids)
    index,start,K = layout(fr,n)
    scored = fr[:,0]>=11
    cut = 11*n
    def total(a):
        return np.add.reduceat(a,start)
    x,Y,X = z['x'],total(y),feat['X']
    remainder = y-x
    positive = total(y>0)
    full = (fr[:,6]+fr[:,7])==0
    opp = total((x>0)&(y>0))
    all_hit = feat['hit']==K
    loaded = (positive>0)&(positive==opp)
    oracle = dict(all_hit=np.where(all_hit,Y,X),loaded=np.where(loaded,Y,X),
                  hit=X+total((x>0)*remainder),stop=X+total((z['s']>0)*remainder),
                  same=X+total((z['same']>0)*remainder),rank_lo=total(truth['first']),
                  rank_hi=total(truth['last']),queue=X+total(truth['hidden']),
                  queue_same=X+total(truth['strictHidden']))
    require(np.all((oracle['same']<=oracle['stop'])&(oracle['stop']<=oracle['hit'])) and
            np.all(oracle['rank_lo']<=oracle['rank_hi']) and np.all(oracle['queue_same']<=oracle['queue']), 'oracle nesting')
    for name,bound in oracle.items():
        require(np.all((X<=bound)&(bound<=Y)),name)
    kinds = dict(visible=z['seen'],enter=x,park=z['parked'],evidence=z['s'],immediate=z['same'])
    rows,windows,detail = [],{},[]
    def summarize(mode,labels,a,b,eligible):
        for actual in (0,1):
            mask = eligible & ((a>0)==actual)
            cnt = np.bincount(np.minimum(b[mask],2).astype(int),minlength=3)
            rows.append(dict(scope=mode,evidence=labels,actual=actual,n=int(mask.sum()),none=int(cnt[0]),
                             one=int(cnt[1]),multi=int(cnt[2]),vehicles=int(a[mask].sum()),
                             missed=int(a[mask&(b==0)].sum())))
    for name,v in kinds.items():
        summarize('scored_fragments',name,y,v,scored)
        summarize('whole_in_window',name,y,v,scored&full)
        def pool(a):
            return np.bincount(fr[:,4],weights=a,minlength=len(cy))
        whole = pool(z['seenCycle'] if name=='visible' else z['parkedCycle'] if name=='park' else v)
        summarize('24h_complete',name,pool(y),whole,cy[:,6]==1)
        for suffix,keep in [('',np.ones(len(fr),bool)),('_complete',full)]:
            h = total((v>0)&keep)
            size = total(keep)
            arrived = total((y>0)&keep)
            missed = total((v==0)&(y>0)&keep)
            # codes: empty set, no arrivals, all fragments, all nonempty, some actual, none actual
            code = np.select([size==0,arrived==0,h==size,missed==0,missed<arrived],
                             [0,1,2,3,4],default=5).astype('i1')
            prefix = name+suffix
            windows[prefix+'_class'] = code
            windows[prefix+'_hits'] = h
            windows[prefix+'_miss'] = missed
            windows[prefix+'_all'] = (size>0)&(size==h)
            for m in np.unique(size[cut:]):
                sel = (size==m)&(np.arange(len(size))>=cut)
                nonempty = sel&(arrived>0)
                detail.append(dict(evidence=name,scope='complete' if suffix else 'fragments',K=int(m),
                    n=int(sel.sum()),Y0=int((sel&(arrived==0)).sum()),active=int(nonempty.sum()),
                    every=int((sel&(size>0)&(h==size)).sum()),all_loaded=int((nonempty&(missed==0)).sum()),
                    partial=int((nonempty&(missed>0)&(missed<arrived)).sum()),
                    none=int((nonempty&(missed==arrived)).sum()),zero_hits=int((sel&(h==0)).sum()),
                    some_hits=int((sel&(h>0)&(h<size)).sum()),
                    enough=int((sel&(size>0)&(total(x*keep)>=size)).sum())))
            # For complete-only, incomplete fragments are strictly at either end except WAUT.
            if suffix:
                counter = np.zeros(len(K),'i4')
                best = counter.copy()
                for k in range(int(K.max())):
                    i = np.flatnonzero(k<K)
                    i = i[keep[start[i]+k]]
                    counter[i] = np.where(v[start[i]+k]==0,counter[i]+1,0)
                    best = np.maximum(best,counter)
                windows[prefix+'_run'] = best
            else:
                windows[prefix+'_run'] = longest(v==0,start,K)
    windows.update(positive=positive,necessary=X>=K,necessary_complete=(feat['fullK']>0)&(total(x*full)>=feat['fullK']),
                   missedCars=total((x==0)*y),missedStopCars=total((z['s']==0)*y))
    require(not np.any(all_hit & (X<K)), 'X<K')
    return {k:v[cut:] for k,v in oracle.items()},windows,rows,periods(c,z),detail

def combine_periods(blocks, dates_, ids, edges, freq):
    rows,stable = [],[]
    # Each period is counted separately per seed. Intersections use matching road/time keys.
    periods = ('fragments','window','hour','day','test') if len(dates_)==5 else ('fragments','window','hour','day')
    for period in periods:
        all_seeds = []
        for seed in SEEDS:
            data = [blocks[tag(freq,seed,d)]['day' if period=='test' else period] for d in dates_]
            a = np.stack(data)
            if period=='test':
                combined = a[0].copy()
                for day in a[1:]:
                    combined[:,:,4] = np.maximum.reduce([combined[:,:,4],day[:,:,4],combined[:,:,3]+day[:,:,2]])
                    combined[:,:,3] = np.where(day[:,:,0]==day[:,:,1],combined[:,:,3]+day[:,:,0],day[:,:,3])
                    combined[:,:,:2] += day[:,:,:2]
                a = combined[None]
            valid = a[...,0]>0
            hit = valid & (a[...,0]==a[...,1])
            all_seeds.append(hit)
            for di,mask in enumerate(hit):
                locs = np.argwhere(mask)
                sample = locs[0] if len(locs) else None
                best = np.unravel_index(int(a[di,:,:,4].argmax()),mask.shape)
                rows.append(dict(freq=freq,period=period,seed=seed,date=dates_[di] if period!='test' else 'test',
                            successes=int(mask.sum()),n=int(valid[di].sum()),empty=int((~valid[di]).sum()),
                            longest=int(a[di,:,:,4].max()),longest_edge=edges[ids[best[0]]],
                            start=int(a[di,*best,6]) if period!='test' else None,end=int(a[di,*best,7]) if period!='test' else None,
                            example=edges[ids[sample[0]]] if sample is not None else '',
                            example_second=int(sample[1])*dict(hour=3600,window=300,fragments=300).get(period,0) if sample is not None else None))
        cnt = np.sum(all_seeds,axis=0)
        for k in range(6):
            where = np.argwhere((cnt==k)&valid)
            example = where[0] if len(where) else None
            stable.append(dict(freq=freq,period=period,seeds=k,n=len(where),denom=int(valid.sum()),
                               edge=edges[ids[example[1]]] if example is not None else '',
                               date=dates_[example[0]] if example is not None and period!='test' else '',
                               period_index=int(example[2]) if example is not None else None))
    return rows,stable
