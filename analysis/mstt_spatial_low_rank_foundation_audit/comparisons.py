"""Paired scientific comparisons. Positive error deltas mean worse."""

from itertools import combinations
import numpy as np

from .contracts import PERIOD,RULES,STATE,deep,representative,require,sha


def pairs(jobs):
    for left,right in combinations(jobs,2):
        if left['frequency']!=right['frequency']:
            continue
        if right['mode']=='E':
            yield left,right,'vs_E'
        elif left['scope']==right['scope'] and left['rank']==right['rank'] and left['mode']!=right['mode']:
            yield (right,left,'D-S') if right['mode']=='D' else (left,right,'D-S')
        elif left['mode']==right['mode'] and left['scope']==right['scope'] and left['rank']!=right['rank']:
            yield (left,right,'rank') if left['rank']<right['rank'] else (right,left,'rank')
        elif left['mode']==right['mode'] and left['rank']==right['rank']==16:
            yield left,right,'scope'


def paired(values,reference):
    require(set(values)==set(reference),'unpaired day/seed sample keys')
    dates=sorted({key[0] for key in values})
    delta=[];relative=[];sums=np.zeros(3)
    for day in dates:
        day_values=np.zeros(3)
        for key in sorted(key for key in values if key[0]==day):
            metric,count=values[key]; base,other=reference[key]
            require(count==other,'differing paired denominators')
            day_values += [metric*count,base*count,count]
        sums+=day_values
        mean,base=day_values[:2]/day_values[2]
        delta.append(mean-base)
        if base:
            relative.append(mean/base-1)
    mean,base=sums[:2]/sums[2]
    indices=np.random.default_rng(RULES['seed']).integers(len(dates),size=(RULES['bootstrap'],len(dates)))
    ci=np.quantile(np.array(delta)[indices].mean(1),[.025,.975])
    return dict(absolute_delta=mean-base,relative_delta=mean/base-1 if base else None,pooled_mae_ratio=mean/base if base else None,
                baseline_denominator=base,date_equal_mean_delta=np.mean(delta),date_equal_relative_delta=np.mean(relative) if len(relative)==len(dates) else None,
                paired_elements=int(sums[2]),paired_samples=int(sums[2])//1406,paired_dates=len(dates),worst_date=dates[np.argmax(delta)],ci_low=ci[0],ci_high=ci[1])


def similarity(left,right):
    denominator=np.linalg.norm(left)*np.linalg.norm(right)
    return float(np.vdot(left,right)/denominator) if denominator else None


def gradient_pairs(root,rows):
    selected=[row for row in rows if row['sampling_seed']==42]
    def load(row,obj):
        return np.load(root/(sha(row['key']+'/'+obj)+'.npy'),mmap_mode='r')
    for first,second in combinations(selected,2):
        if first['split']!=second['split'] or (first['date']!=second['date'] and first['period']!=second['period']):
            continue
        for obj in ('objective','inflow'):
            cosine=similarity(load(first,obj),load(second,obj))
            yield dict(first=first['key'],second=second['key'],objectives=obj,cosine=cosine,conflict=None if cosine is None else cosine<0)
    for row in deep(rows):
        for first,second in combinations(STATE,2):
            cosine=similarity(load(row,first),load(row,second))
            yield dict(first=row['key'],second=row['key'],objectives=first+'/'+second,cosine=cosine,conflict=None if cosine is None else cosine<0)


def compare_attention(left,right,left_order,right_order):
    for head,(lhs,rhs) in enumerate(zip(left,right)):
        chunks={}
        numerator=denominator=0.
        for start in range(0,len(lhs),64):
            part=slice(start,start+64)
            first,second=lhs[part].astype(float),rhs[part].astype(float)
            mixture=.5*(first+second)
            js=.5*(first*np.log(np.maximum(first,1e-300)/np.maximum(mixture,1e-300))+second*np.log(np.maximum(second,1e-300)/np.maximum(mixture,1e-300))).sum(-1)
            metrics={'js':js,'row_cosine':(first*second).sum(1)/(np.linalg.norm(first,axis=1)*np.linalg.norm(second,axis=1))}
            numerator+=np.square(first-second).sum()
            denominator+=np.square(second).sum()
            for count in RULES['topk']:
                indices=left_order[head,part,:count]
                mask=np.zeros(first.shape,dtype=bool)
                np.put_along_axis(mask,indices,True,axis=1)
                metrics[f'top{count}_overlap']=np.take_along_axis(mask,right_order[head,part,:count],axis=1).mean(1)
            for name,values in metrics.items():
                chunks.setdefault(name,[]).append(values)
        metrics={name:np.concatenate(values) for name,values in chunks.items()}
        yield dict(head=head,relative_frobenius=np.sqrt(numerator/denominator),
                   **{label:float(values.mean()) for label,values in metrics.items()},
                   quantiles={label:np.quantile(values,[.1,.5,.9]).tolist() for label,values in metrics.items()})


def compare_basis(left,right):
    singular=np.linalg.svd(left.T@right,compute_uv=False)
    return dict(angles=np.degrees(np.arccos(np.clip(singular,0,1))).tolist(),coverage=float((singular**2).sum()/left.shape[1]) if left.shape[1] else None)


def temporal_geometry(root,rows):
    for first,second in combinations(deep(rows),2):
        if first['split']!=second['split'] or first['date']!=second['date']:
            continue
        with np.load(root/(sha(first['key'])+'.npz')) as left,np.load(root/(sha(second['key'])+'.npz')) as right:
            for key in left.files:
                yield dict(first=first['key'],second=second['key'],tensor=key,**compare_basis(left[key],right[key]))


def weight_geometry(first,second):
    for path in ('q','k','vo'):
        with np.load(first/(path+'_weight.npz')) as left,np.load(second/(path+'_weight.npz')) as right:
            for head in range(4):
                for side in ('left','right'):
                    bases=[]
                    for data in (left,right):
                        values=data['singular'][head]
                        basis=data[side][head] if side=='left' else data[side][head].T
                        rank=int((values>max(data['left'].shape[1],data['right'].shape[-1])*np.finfo('f4').eps*values[0]).sum())
                        bases.append(basis[:,:rank])
                    yield dict(path=path,side=side,head=head,**compare_basis(*bases))


def gate_variation(items):
    for first,second in combinations(items,2):
        freq,split,date,period,seed,*_=first.split('|')
        other_freq,other_split,other_date,other_period,other_seed,*_=second.split('|')
        if freq!=other_freq or split!=other_split:
            continue
        diff=[date!=other_date,period!=other_period,seed!=other_seed]
        if sum(diff)!=1:
            continue
        for (path,head),one in items[first].items():
            two=items[second][path,head]
            yield dict(first=first,second=second,path=path,head=head,axis=('date','period','observation_seed')[diff.index(True)],
                       mean_abs=float(np.abs(one-two).mean()),rms=float(np.sqrt(np.square(one-two).mean())))


def transition_rows(candidate,reference,layers):
    for path in sorted(candidate.glob('*_neg.npz')):
        split,seed,date=path.stem[:-4].split('_',2)
        with np.load(path) as first,np.load(reference/path.name) as second:
            require(all(np.array_equal(first[key],second[key]) for key in ('indices','slots')),'negative transition sample identity')
            for role in ('raw','final'):
                new,old=first[role],second[role]
                masks={key:(first['slots']>=lo)&(first['slots']<hi) for key,(lo,hi,_) in PERIOD.items()}
                masks['other']=~np.logical_or.reduce(list(masks.values()))
                for period,mask in [('all',slice(None)),*masks.items()]:
                    for layer,nodes in [('all',slice(None)),*((key,layers==idx) for idx,key in enumerate(('low','medium','high')))]:
                        before,after=old[mask][:,nodes],new[mask][:,nodes]
                        for idx,state in enumerate(STATE):
                            left,right=before[...,idx],after[...,idx]
                            added=(left==0)&(right<0); recovered=(left<0)&(right==0);persistent=(left<0)&(right<0)
                            yield dict(split=split,seed=seed,date=date,period=period,role=role,layer=layer,state=state,count=left.size,
                                       added=int(added.sum()),recovered=int(recovered.sum()),persistent=int(persistent.sum()),added_magnitude=float(-right[added].sum()),
                                       recovered_magnitude=float(-left[recovered].sum()),persistent_magnitude_delta=float((left-right)[persistent].sum()))
