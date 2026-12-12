"""Actual parameter coordinates in the VJP vector; groups are overlapping views."""
from itertools import combinations

import numpy as np
from .contracts import STATE, require, sha


def layout(spatial):
    offset=0
    result=[]
    for name,param in spatial.named_parameters():
        if not param.requires_grad:
            continue
        result.append(dict(name=name,offset=offset,length=param.numel(),shape=list(param.shape),dtype=str(param.dtype)))
        offset+=param.numel()
    return result


def coordinates(layout):
    groups={}
    def append(indices,*names):
        for name in names:
            groups.setdefault(name,[]).append(indices.ravel())
    for item in layout:
        idx=np.arange(item['offset'],item['offset']+item['length']).reshape(item['shape'])
        name=item['name']
        append(idx,'spatial')
        if 'norm.' in name:
            append(idx,name.split('.')[0])
            continue
        if 'router.' in name:
            path=name.split('.')[1]
            layer,kind=name.split('.')[-2:]
            append(idx,'routers',path,path+'.router',path+'.router.'+layer+'.'+kind)
            if layer=='0':
                append(idx,path+'.router.shared')
            else:
                for head,part in enumerate(np.split(idx,4)):
                    append(part,f'{path}.h{head}',f'{path}.router.h{head}',f'{path}.router.{layer}.{kind}.h{head}')
            continue
        append(idx,'projections')
        if name.startswith('factors.'):
            _,path,side=name.split('.')
            append(idx,path,path+'.'+side,path+'.factors')
            for head,part in enumerate(idx):
                append(part,f'{path}.h{head}',f'{path}.{side}.h{head}')
        else:
            pieces=(zip(('q','k','v'),np.split(idx,3)) if name=='qkv.weight' else
                    [('o',idx.T)] if name=='out_proj.weight' else [(name.split('.')[-1],idx)])
            for path,part in pieces:
                append(part,path)
                if path in ('v','o'):
                    append(part,'vo')
                for head,view in enumerate(np.split(part,4)):
                    append(view,f'{path}.h{head}')
                    if path in ('v','o'):
                        append(view,f'vo.h{head}')
    return {key:np.concatenate(pieces) for key,pieces in groups.items()}


def layout_receipt(spatial,job):
    parameters=layout(spatial)
    groups={}
    for name,indices in coordinates(parameters).items():
        ordered=np.sort(indices)
        require(np.all(np.diff(ordered)>0),'duplicate coordinate: '+name)
        blocks=np.split(ordered,np.flatnonzero(np.diff(ordered)!=1)+1)
        groups[name]=[[int(block[0]),int(block[-1])+1] for block in blocks]
    return dict(schema=2,model=job['task_id'],checkpoint_sha256=job['checkpoint_sha256'],parameters=parameters,
                groups=groups,units='half-open offsets into flat float32 VJP; groups overlap')


def group_pairs(root,rows,layout):
    selected=[row for row in rows if row['sampling_seed']==42]
    keys=[(row['key'],obj) for row in selected for obj in (('objective','inflow') if row['split']=='train' else ('objective',*STATE))]
    positions={key:index for index,key in enumerate(keys)}
    vectors=np.stack([np.load(root/(sha(window+'/'+obj)+'.npy')) for window,obj in keys])
    require(vectors.shape[1]==sum(item['length'] for item in layout['parameters']),'gradient vector layout length')
    plan=[]
    for row in selected:
        objs=['objective','inflow'] if row['split']=='train' else ['objective',*STATE]
        for first,second in combinations(objs,2):
            plan.append((row,row,first,second,'within_window'))
    for left,right in combinations(selected,2):
        if left['split']!=right['split']:
            continue
        relation='same_date' if left['date']==right['date'] else 'same_period' if left['period']==right['period'] else None
        if relation:
            for obj in (('objective','inflow') if left['split']=='train' else ('objective',*STATE)):
                plan.append((left,right,obj,obj,relation))
    for group,ranges in layout['groups'].items():
        coords=np.concatenate([np.arange(start,end) for start,end in ranges])
        block=vectors[:,coords].astype(float)
        gram=block@block.T
        norms=np.sqrt(gram.diagonal())
        for left,right,first,second,relation in plan:
            start=positions[left['key'],first]
            end=positions[right['key'],second]
            denom=norms[start]*norms[end]
            cosine=float(np.clip(gram[start,end]/denom,-1,1)) if denom else None
            yield dict(group=group,relation=relation,split=left['split'],first=left['key'],second=right['key'],
                       objectives=first+'/'+second,first_norm=norms[start],second_norm=norms[end],cosine=cosine,conflict=None if cosine is None else cosine<0)
