"""One streamed physical day, with isolated visible and scoring ledgers."""
from .common import *

CELL = ('x seen parked starts s same seenCycle parkedCycle through clear old censored changed repeat slow other '
        'far front gap farOK subtract pairOK why farTime farLane farCar pairTime pairLane pairA pairB '
        'red green postGreen unique records release exited carry tailTime tailLane tailCar noPair parkedOld '
        'first last hidden strictHidden').split()
ORACLE = [*CELL[-4:],'tailCar','farCar','pairA','pairB']

def raw(path, width):
    require(path.stat().st_size%(width*4)==0, path)
    return np.fromfile(path,dtype='<i4').reshape(-1,width)

def official(folder, edges):
    values = []
    for channel in STATES:
        with (folder/(channel+'.csv')).open() as stream:
            require(stream.readline().strip().split(',')==['time_bin','start_time',*edges],folder)
            a = np.loadtxt(stream,dtype='i4',delimiter=',')
        require(a.shape==(288,N+2) and np.all(a>=0) and
                np.all(a[:,:2]==np.arange(288)[:,None]*[1,300]), folder)
        values.append(a[:,2:])
    return np.stack(values,axis=-1)

def verify_states(work,g,path,edges):
    x = raw(work/f'state{g}',5).reshape(288,N,5)
    start = np.zeros_like(x[:,:,2])
    start[1:] = x[:-1,:,2]
    a = np.stack([x[:,:,0],x[:,:,1],start,x[:,:,2]],axis=-1)
    check_equal(a,official(path,edges),str(path),edges)
    residual = a[:,:,3]-a[:,:,2]-a[:,:,0]+a[:,:,1]
    stat = dict(entries=int(a[:,:,0].sum()),out=int(a[:,:,1].sum()),residual_nonzero=int(np.count_nonzero(residual)),
                residual_abs=int(np.abs(residual).sum()),residual_max=int(np.abs(residual).max()))
    return a,x[:,:,3],x[:,:,4],stat

def verify_observation(work,g,f,seed,date,split,edges,truth,files):
    ids,part,speed,win = paths(f,seed,date,split)
    a,count,sums,stats = verify_states(work,g,part,edges)
    key = tag(f,seed,date)
    check_equal(a<=truth,np.ones_like(a,bool),key+' partial>full',edges)
    need = dict(dataset_id=dataset(f),date=date,sampling_seed=seed,vehicle_list_sha256=sha(ids),
                node_order_sha256=sha(TRAIN/'shared/node_mapping.csv'),observation_key=RATE)
    with np.load(speed) as z:
        require(all(z[k].item()==v for k,v in need.items()) and z['edge_ids'].tolist()==edges
                and z['physical_definition_version'].item()==VERSION and np.array_equal(z['time_bins'],np.arange(288)),key)
        check_equal(count,z['speed_observation_count'],key+' seconds',edges)
        v = z['average_speed_raw']
        derived = sums.astype(float)*.036/np.maximum(1,count)
        check_equal(np.isclose(derived,v,atol=1.e-5,rtol=1.e-7),np.ones_like(count,bool),key+' km/h',edges)
        require(np.all(v[count==0]==0),key)
    for p in [ids,*(part/(ch+'.csv') for ch in STATES),win/'all_sp_c.npz']:
        require(sha(p)==files[str(p)]['sha256'],p)
    with np.load(win/'all_sp_c.npz') as z:
        require(all(z[k].item()==val for k,val in need.items()) and z['daily_feature_sha256'].item()==sha(speed),key)
        check_equal(z['target_slot'].ravel(),np.arange(11,288),key+' slot')
        check_equal(z['window_start_slot'].ravel(),np.arange(W),key+' window')
        check_equal(z['day_index'].ravel(),np.full(W,datetime.strptime(date,'%Y_%m_%d').weekday()),key+' weekday')
        check_equal(z['y_raw'].reshape(W,N,4),truth[11:],key+' Y',edges)
        x = z['x_raw']
        require(x.shape==(W,12,N,6),key)
        aligned = np.concatenate([a,v[:,:,None],count[:,:,None]],axis=2)
        for h in range(12):
            check_equal(x[:,h],aligned[h:h+W],key+f' step {h}',edges)
    stats.update(snapshots=int(count.sum()),zero_speed=int(((count>0)&(v==0)).sum()),missing_speed=int((count==0).sum()))
    return a[:,:,0],stats

def extract(folder,date,split):
    base = product('inventory')
    info = meta()
    edges,ids = info['edges'],info['ids']
    fr = clock()['fr']
    draws = groups(split)
    work = TMP/'stream'/date/folder.name
    work.mkdir(parents=True)
    source = fcd(date)
    args = [base/'scan',base/'lanes.txt',base/'fragments.bin',str(len(fr)),split,source,source.parent/f'tripinfo_{date}.xml.gz',
            *[paths(f,s,date,split)[0] for f,s in draws]]
    note(phase='reading',date=date,source=str(source),groups=draws)
    subprocess.run(args,cwd=work,check=True,pass_fds=(int(os.environ['SIGNAL_LOCK_FD']),))
    files = read(base/'inputs.json')['files']
    qc = read(work/'scan.json')
    full = TRAIN/'full_flow/r-level'/date
    raw_meta = read(full/'event_breakdown.json')
    require(raw_meta['date']==date and raw_meta['physical_definition_version']==VERSION and
            qc['records']==raw_meta['counts']['records'] and qc['duplicates']==0, qc)
    truth,_,_,qc['full'] = verify_states(work,len(draws),full,edges)
    require(qc['entries']==qc['full']['entries'],qc)
    y = raw(work/'truth',2)[:,0]
    cell = fr[:,0]*len(ids)+fr[:,1]
    starts = np.flatnonzero(np.r_[True,cell[1:]!=cell[:-1]])
    def check_sum(a,ref,label):
        check_equal(np.add.reduceat(a,starts).reshape(288,len(ids)),ref[:,ids],label,[edges[i] for i in ids])
    check_sum(y,truth[:,:,0],date+' Y')
    events = raw(work/'entries',4)
    stops = raw(work/'stops',9)
    queue = raw(work/'queue',6)
    jmap = np.full(N,-1)
    jmap[ids] = np.arange(len(ids))
    laneroad = jmap[[l['edge'] for l in info['lanes']]]
    # Find the independent ledger's fragment by road, time, then left-closed search.
    j = laneroad[events[:,1]]
    order = np.lexsort((fr[:,2],fr[:,1]))
    lookup = fr[order,1].astype('i8')*86400+fr[order,2]
    fi = order[np.searchsorted(lookup,j*86400+events[:,0],side='right')-1]
    check_equal(np.bincount(fi,minlength=len(fr)),y,date+' ledger Y')
    require(np.all((fr[fi,2]<=events[:,0])&(events[:,0]<fr[fi,3])&(j==fr[fi,1])),date)
    _,first = np.unique(stops[:,0],return_index=True)
    first = first[stops[first,2]//300==events[stops[first,0],0]//300]
    if len(queue):
        t,l,anchor,hid,g,flags = queue.T
        require(np.all((events[anchor,2]>>g)&1) and not np.any((events[hid,2]>>g)&1) and
                np.all(events[hid,0]//300==t//300) and np.all((events[anchor,0]<=t)&(events[hid,0]<=t))
                and np.all((laneroad[l]==j[anchor])&(j[hid]==j[anchor])),date+' queue')
        entry_draw = hid.astype('i8')*len(draws)+g
        broad,strict = [entry_draw[(flags&flag)!=0] for flag in (1,2)]
        for keys in (broad,strict):
            require(len(np.unique(keys))==len(keys),date+' duplicate queue')
        orphan = np.setdiff1d(strict,broad,assume_unique=True)
        if orphan.size:
            save(folder/'orphan_queue.npz',entry=orphan//len(draws),draw=orphan%len(draws))
            raise ValueError((date,'strict queue without broad witness',len(orphan)))
        qc['queue'] = dict(broad=len(broad),strict=len(strict),orphans=0)
    save(folder/'physical.npz',Y=truth[:,:,0],y=y,entries=events.T,stops=stops.T,witnesses=queue.T)
    if split=='train':
        h = raw(work/'hist',4)
        require(len(h)>0,date)
        hist = np.bincount(h[:,1]*1401+h[:,2],minlength=6*1401).reshape(6,-1)
        lane = np.bincount(h[:,0]*6+h[:,1],minlength=len(laneroad)*6).reshape(-1,6)
        save(folder/'spacing.npz',hist=hist,lane=lane)
    qc['groups'] = {}
    for g,(f,seed) in enumerate(draws):
        key = tag(f,seed,date)
        note(phase='checking',key=key,entries=qc['entries'],observations=qc['observations'])
        X,stats = verify_observation(work,g,f,seed,date,split,edges,truth,files)
        cells = raw(work/f'obs{g}',len(CELL))
        require(len(cells)==len(fr) and np.min(cells)>=0,key)
        z = dict(zip(CELL,cells.T))
        check_sum(z['x'],X,key+' X')
        selected = (events[:,2]&(1<<g))!=0
        check_equal(np.bincount(fi[selected],minlength=len(fr)),z['x'],key+' ledger X')
        si = first[selected[stops[first,0]]]
        check_equal(np.bincount(fi[stops[si,0]],minlength=len(fr)),z['s'],key+' ledger s')
        require(np.all((z['same']<=z['s'])&(z['s']<=z['x'])&(z['x']<=z['first'])&
                       (z['first']<=z['last'])&(z['last']<=y)) and stats['entries']==int(X.sum()),key)
        for flag,col in ((1,'hidden'),(2,'strictHidden')):
            rows = queue[(queue[:,4]==g)&(queue[:,5]&flag!=0)]
            ix = order[np.searchsorted(lookup,laneroad[rows[:,1]]*86400+rows[:,0],side='right')-1]
            check_equal(np.bincount(ix,minlength=len(fr)),z[col],key+col)
        save(folder/(key+'.score.npz'),**{k:z.pop(k) for k in ORACLE})
        save(folder/(key+'.visible.npz'),X=X,**z)
        stats.update(controlled_entries=int(z['x'].sum()),direction_unique=int(z['unique'].sum()),
                     controlled_seconds=int(z['records'].sum()),parked_segments=int(z['starts'].sum()))
        qc['groups'][key] = stats
    require(sum(v['snapshots'] for v in qc['groups'].values())==qc['observations'],date)
    write(folder/'qc.json',qc)

def calibrate(folder):
    summary = []
    hist = lane = flow = None
    for date in dates()['train']:
        day = product('extract',date)
        h = read_arrays(day/'spacing.npz')
        with np.load(day/'physical.npz') as z:
            sums = z['Y'].sum(axis=0)
        hist = h['hist'] if hist is None else hist+h['hist']
        lane = h['lane'] if lane is None else lane+h['lane']
        flow = sums if flow is None else flow+sums
        summary.append(dict(date=date,headway=int(h['hist'][:4].sum()),front=int(h['hist'][4:].sum())))
    def quantile(a,q):
        require(a.sum()>0,'no spacing samples')
        return int(np.searchsorted(a.cumsum(),np.ceil(q*a.sum())))
    head,front = hist[:4].sum(axis=0),hist[4:].sum(axis=0)
    # Include the truck's nominal spacing, even if its empirical support is small.
    h = max(960,quantile(head,POLICY['headway_quantile']))
    margin = quantile(front,POLICY['front_quantile'])
    means = flow/(20*288)
    cuts = np.quantile(means,[.25,.5,.75]).tolist()
    save(folder/'training.npz',lane=lane,hist=hist,means=means,tier=np.searchsorted(cuts,means))
    write(folder/'parameters.json',dict(h=h,margin=margin,median=quantile(head,.5),cuts=cuts,
          support=summary,types=hist.sum(axis=1).tolist(),policy=POLICY))
