"""Day reductions retain sums, denominators and exact road/window support."""
from itertools import combinations
from pathlib import Path

import numpy as np

from MSTT.loo_protocol import DAYS
from analysis.mstt_timee_loo_ffn_softmix.aggregate import support
from analysis.mstt_timee_loo_ffn_softmix.common import periods, SEEDS
from .files import ROUTERS, ACTIONS, STATIC, arrays, day, read, require, save, table, write


def total(x):
    return float(np.sum(x,dtype=np.float64))


def errors(pair,y):
    diff = pair-y[...,None,:]
    ae = abs(diff)
    return np.stack((ae[...,0,0],ae[...,0,:].mean(-1)+.5*ae[...,1,:].mean(-1)),-1)


def groups(d,net):
    shape = d["y"].shape[:2]
    obs = d["obs"][...,0]
    cls = np.broadcast_to(net["cls"],shape)
    bins = np.searchsorted([1,3,5,10],obs,side="right")
    yield "all",0,np.ones(shape,bool)
    for key,codes in dict(cls=cls,decile=net["decile"],obs=bins,cls_obs=10*cls+bins,
                          count=np.searchsorted([1,3,5,10],d["obs"][...,1],side="right"),
                          period=periods(d["slot"])[:,None],rest=d["rest"][:,None],
                          zero_bin=net["zero_bin"],true_zero=(d["y"][...,0]==0).astype(int)).items():
        for k in np.unique(codes):
            yield key,int(k),np.broadcast_to(codes==k,shape)
    yield "C3_obs_ge5",1,(cls==3)&(obs>=5)


def select(x,indices):
    i = np.broadcast_to(indices,x.shape[:2])
    return x[np.arange(len(x))[:,None],np.arange(x.shape[1]),i]


def schemes(d,net,fixed):
    result = {k:d[k] for k in ("S1","S2","R","Joint","E") if k in d}
    for role in ROUTERS:
        family = "S1" if role=="S2" else "Joint"
        p = d[family+"_candidates"]
        result[role+"_fixed"] = select(p,np.asarray(fixed[family]["slots"])[net["cls"]])
        result[role+"_rule"] = p[:,:,2]  # highest eligible ID
        for name in STATIC:
            result[role+"_"+name] = d[role+"_"+name]
        if role!="S2":
            key = role+"_post_projection_counterfactual"
            result[key] = d[key]
    result.update({k:v for k,v in d.items() if k in ("loss_S1","loss_S2","loss_R","loss_Joint")})
    return result


def subset_support(row,mask,i):
    window,road = np.where(mask)
    roads = np.zeros(mask.shape[1],bool)
    windows = np.zeros(mask.shape[0],bool)
    roads[road[i]] = True
    windows[window[i]] = True
    row.update(road_bits=np.packbits(roads).tobytes().hex(),window_bits=np.packbits(windows).tobytes().hex())


def pair_sums(row,ref,trial):
    gain = ref-trial
    for j,k in enumerate(("I","J")):
        x = gain[:,j]
        row.update({k+"_sum":total(trial[:,j]),k+"_ref_sum":total(ref[:,j]),
                    k+"_benefit":total(np.maximum(x,0)),k+"_harm":total(np.maximum(-x,0)),
                    k+"_gain":total(x)})


def bias(row,pair,y):
    diff = pair-y[:,None,:]
    for channel,stage in enumerate(("", "raw_")):
        x = diff[:,channel,0]
        row.update({stage+"signed":total(x),stage+"under":int((x<0).sum()),
                    stage+"gap":total(np.maximum(-x,0)),stage+"abs":total(abs(x)),
                    stage+"squared":total(x.astype("d")**2)})
        for i,k in enumerate(("inflow","outflow","start","end")):
            row[stage+k] = total(abs(diff[:,channel,i]))


def ranking(x):
    smallest = x.min(-1,keepdims=True)
    wins = x==smallest
    return wins/wins.sum(-1,keepdims=True),np.sort(x,-1)[...,1]-smallest[...,0]


def pair_details(a,b,p,y,key):
    left,right = p[:,a],p[:,b]
    la,lb = errors(left,y),errors(right,y)
    x,z = left[:,0,0]-y[:,0],right[:,0,0]-y[:,0]
    diff = abs(x-z)
    corr = np.corrcoef(x,z)[0,1] if len(x)>1 and x.min()!=x.max() and z.min()!=z.max() else None
    record = dict(**key,difference=total(diff),residual_corr=corr,correlation_n=len(x) if corr is not None else 0,
                  opposite=int((x*z<0).sum()),tiny=int((diff<1e-5).sum()),
                  x=total(x),z=total(z),xx=total(x.astype("d")**2),zz=total(z.astype("d")**2),
                  xz=total(x.astype("d")*z))
    record.update(zip(("p05","p50","p95"),np.quantile(diff,[.05,.50,.95])))
    for j,k in enumerate(("I","J")):
        gain = lb[:,j]-la[:,j]
        record.update({k+"_left":int((gain>0).sum()),k+"_right":int((gain<0).sum()),
                       k+"_tie":int((gain==0).sum()),k+"_left_gt1":int((gain>1).sum()),
                       k+"_right_gt1":int((gain< -1).sum()),k+"_gap":total(abs(gain))})
    return record


def experts(d,net,mask,base,metrics,tables):
    y = d["y"][mask]
    eligible = np.broadcast_to(net["eligible"],(*mask.shape,3))[mask]
    for family,role in (("S1","S2"),("Joint","R")):
        p = d[family+"_candidates"][mask]
        w = d[role+"_w"][mask]
        loss = errors(p,y[:,None,:])
        rank = [ranking(loss[:,:,j]) for j in range(2)]
        for e in range(4):
            i,s = np.where(eligible==e)
            row = dict(**base,family=family,expert=e,allowed=bool(len(i)),opportunities=len(i))
            subset_support(row,mask,i)
            if len(i):
                subset = loss[i,s]
                bias(row,p[i,s],y[i])
                row.update(I_sum=total(subset[:,0]),J_sum=total(subset[:,1]),weight=total(w[i,s]))
                if "E" in metrics:
                    pair_sums(row,metrics["E"][mask][i],subset)
                for k,(wins,gap) in zip(("I","J"),rank):
                    strong = (wins[i,s]>0)&(gap[i]>1)
                    row.update({k+"_wins":total(wins[i,s]),k+"_tie":int((gap[i]==0).sum()),
                                k+"_missed_gt1":int((strong & (w[i,s]<w[i].max(1))).sum()),
                                k+"_gt1":int(strong.sum()),k+"_advantage":total(gap[i]*wins[i,s]),
                                k+"_gt1_gain":total(gap[i][strong]),k+"_regret":total(subset[:,int(k=="J")]-
                                    loss[i,:,int(k=="J")].min(1))})
            tables["experts"].append(row)
        for e,f in combinations(range(4),2):
            rows = np.where((eligible==e).any(-1)&(eligible==f).any(-1))[0]
            if not len(rows):
                continue
            a,b = [np.argmax(eligible[rows]==k,1) for k in (e,f)]
            paired = np.stack((p[rows,a],p[rows,b]),1)
            record = dict(**base,family=family,left=e,right=f,opportunities=len(rows))
            subset_support(record,mask,rows)
            tables["pairs"].append(pair_details(0,1,paired,y[rows],record))


def interventions(d,net,mask,base,metrics,tables):
    y = d["y"][mask]
    eligible = np.broadcast_to(net["eligible"],(*mask.shape,3))[mask]
    for role in ROUTERS:
        family = "S1" if role=="S2" else "Joint"
        w = d[role+"_w"][mask]
        best = w.max(-1,keepdims=True)
        votes = (w==best)/(w==best).sum(-1,keepdims=True)
        ref = metrics[role][mask]
        options = {"single":d[family+"_candidates"][mask]}
        options.update({a:d[role+"_"+a][mask] for a in ACTIONS})
        candidates = [metrics[role+"_"+s][mask] for s in (*STATIC,"fixed","rule")]+[ref]
        for action,pair in options.items():
            z = errors(pair,y[:,None,:])
            candidates.append(z.min(1))
            for e in range(4):
                i,s = np.where(eligible==e)
                if not len(i):
                    continue
                row = dict(**base,role=role,action=action,expert=e,opportunities=len(i),
                           weight=total(w[i,s]),top1=total(votes[i,s]))
                subset_support(row,mask,i)
                v = w[i,s]
                row.update(lt01=int((v<.01).sum()),gt95=int((v>.95).sum()),gt99=int((v>.99).sum()),
                           ties=int(((w[i]==best[i]).sum(-1)>1).sum()),max_weight=total(best[i]),
                           entropy_part=total(-v*np.log(v.clip(min=1e-38))))
                row.update(zip(("p05","p50","p95"),np.quantile(v,[.05,.50,.95])))
                pair_sums(row,ref[i],z[i,s])
                tables["interventions"].append(row)
        best = np.minimum.reduce(candidates)
        for label,z in (("best_evaluated",best),("rule",metrics[role+"_rule"][mask])):
            row = dict(**base,role=role,action=label,expert=-1,opportunities=len(ref),
                       top1=total(votes[:,2]) if label=="rule" else None)
            pair_sums(row,ref,z)
            tables["interventions"].append(row)


def decomposition(d,mask,base,metrics,predictions,tables):
    y = d["y"][mask][:,0]
    for family,prefix,roles in (("S1","oracle_",("S2",)),("Joint","post_projection_counterfactual_",("Joint","R"))):
        p = d[family+"_candidates"][mask][:,:,:,0]
        lo,hi = p.min(1),p.max(1)
        oracle = {k[len(prefix):]:v[mask] for k,v in d.items() if k.startswith(prefix)}
        for role in roles:
            post = d[role][mask][:,0,0]
            w = d[role+"_w"][mask]
            values = metrics[role][mask]
            dominant = w.argmax(1)
            high = w.max(1)>=.95
            take = np.arange(len(w)),dominant
            necessary = oracle["w_min"][take]>=.95
            impossible = oracle["w_max"][take]<.95
            row = dict(**base,role=role,scope=prefix.rstrip("_"),concentrated=int(high.sum()),
                       necessary=int((necessary&high).sum()),impossible=int((impossible&high).sum()),
                       optional=int((high&~necessary&~impossible).sum()),degenerate=int(total(oracle["degenerate"])))
            row.update({f"kind_{i}":int((oracle["I_kind"]==i).sum()) for i in range(4)})
            for j,k in enumerate(("I","J")):
                mix,single = oracle[k+"_mix"],oracle[k+"_single"]
                row.update({k+"_mix":total(mix),k+"_single":total(single),k+"_extra":total(single-mix),
                            k+"_sum":total(values[:,j])})
                if role=="S2":
                    row[k+"_missed"] = total(values[:,j]-mix)
                else:
                    counter = metrics[role+"_post_projection_counterfactual"][mask][:,j]
                    row[k+"_order_gain"] = total(values[:,j]-counter)
                    row[k+"_counter_missed"] = total(counter-mix)
            entropy = -(w*np.log(w.clip(min=1e-38))).sum(-1)
            row.update(entropy=total(entropy),effective=total(np.exp(entropy)),max_weight=total(w.max(1)),
                       tiny=int(((hi[:,0]-lo[:,0])<1e-5).sum()),range_sum=total(hi[:,0]-lo[:,0]))
            for ref in STATIC:
                gain = metrics[role+"_"+ref][mask]-values
                for j,k in enumerate(("I","J")):
                    row[k+"_"+ref+"_gain_high"] = total(gain[high,j])
                    row[k+"_"+ref+"_gain_other"] = total(gain[~high,j])
            if role!="S2":
                delta = abs(d[role+"_post_projection_counterfactual"][mask]-d[role][mask])
                row.update(order_final_abs=total(delta[:,0].mean(-1)),order_raw_abs=total(delta[:,1].mean(-1)))
            tables["oracle"].append(row)
            for j,stage in enumerate(("final","raw")):
                u,o = hi[:,j]<y,lo[:,j]>y
                cover = ~(u|o)
                require(int(u.sum()+o.sum()+cover.sum())==len(y),base)
                pred = d[role][mask][:,j,0]
                if role=="S2" and j==0:
                    require(np.allclose((y[u]-hi[u,0])+(hi[u,0]-post[u]),y[u]-post[u],rtol=0,atol=2e-4),base)
                for event,subset in (("under",u),("over",o),("covered",cover)):
                    x,t = pred[subset],y[subset]
                    record = dict(**base,role=role,stage=stage,event=event,
                        opportunities=len(t),abs_sum=total(abs(x-t)),signed=total(x-t),
                        under=int((x<t).sum()),gap=total(np.maximum(t-x,0)),
                        upper=total(hi[subset,j]),outside=int(((x<lo[subset,j])|(x>hi[subset,j])).sum()),
                        y_minus_hi=total(t-hi[subset,j]),hi_minus_prediction=total(hi[subset,j]-x),
                        common_under=int((u[subset] & (d["Joint_candidates" if role=="S2" else "S1_candidates"]
                            [mask][:,:,j,0].max(1)[subset]<t)).sum()))
                    subset_support(record,mask,subset)
                    # Compare the same points even when the other candidate family covers different truths.
                    for scheme in ("S1","S2","R","Joint","E",role+"_equal",role+"_rule",role+"_fixed"):
                        if scheme in predictions:
                            other = predictions[scheme][...,j,0][mask][subset]
                            diff = other-t
                            record.update({scheme+"_I":total(abs(diff)),scheme+"_signed":total(diff),
                                           scheme+"_under":int((diff<0).sum()),
                                           scheme+"_gap":total(np.maximum(-diff,0))})
                    tables["events"].append(record)


def dynamics(d):
    views = {}
    for role in ROUTERS:
        p = d["S1_candidates" if role=="S2" else "Joint_candidates"]
        losses = errors(p,d["y"][:,:,None,:])
        w = d[role+"_w"]
        views[role] = dict(w=w,top=w.argmax(-1),tie=(w==w.max(-1,keepdims=True)).sum(-1)>1,
                           best=losses.argmin(2),gap=np.diff(np.sort(losses,axis=2)[:,:,:2],axis=2).squeeze(2),
                           obs=d["obs"][...,0],loss=errors(d[role],d["y"]))
    views["S2"].update(pair=d["S1_candidates"],truth=d["y"])
    return views


def changes(a,b,net,axis,left,right):
    rows = []
    for role in ROUTERS:
        x,y = a[role],b[role]
        transfer = None
        if "pair" in y:
            previous = (y["pair"]*x["w"][...,None,None]).sum(2)
            transfer = errors(previous,y["truth"])-y["loss"]
        for c in range(4):
            mask = net["cls"]==c
            l1 = abs(x["w"]-y["w"]).sum(-1)[:,mask]
            tie = (x["tie"]|y["tie"])[:,mask]
            switch = (x["top"]!=y["top"])[:,mask]
            obs = (y["obs"]-x["obs"])[:,mask]
            for j,k in enumerate(("I","J")):
                gap = np.minimum(x["gap"][...,j],y["gap"][...,j])[:,mask]
                best = (x["best"][...,j]!=y["best"][...,j])[:,mask]
                delta = (y["loss"][...,j]-x["loss"][...,j])[:,mask]
                for label,sel in (("all",gap>=0),("gt1",gap>1),("obs_changed",obs!=0)):
                    unique = sel&~tie
                    rows.append(dict(axis=axis,left=left,right=right,cls=c,role=role,metric=k,subset=label,
                        n=int(sel.sum()),L1=total(l1[sel]),ties=int((tie&sel).sum()),unique=int(unique.sum()),
                        switches=int((switch&unique).sum()),best_ties=int(((gap==0)&sel).sum()),
                        best_switches=int((best&sel&(gap>0)).sum()),gap=total(gap[sel]),
                        observation_change=total(abs(obs[sel])),error_change=total(abs(delta[sel])),
                        error_delta=total(delta[sel]),matched_switch=int((best&switch&unique&(gap>0)).sum())))
                    if transfer is not None:
                        change = transfer[...,j][:,mask]
                        rows[-1].update(previous_weight_gain=total(change[sel]),
                                        switch_gain=total(change[switch&unique]))
    return rows


def reduce_day(d,net,fixed,dest):
    tables = {k:[] for k in ("support","metrics","paired","experts","pairs","interventions","oracle","events","cases")}
    predictions = schemes(d,net,fixed)
    metrics = {name:errors(v,d["y"]) for name,v in predictions.items()}
    metrics["S1_selection"] = errors(d["S1_candidates"],d["y"][:,:,None,:]).mean(2)
    if "loss_candidate_error" in d:
        metrics["loss_S1_selection"] = d["loss_candidate_error"]
    comparisons = [("R","Joint"),("S2","R"),("S2","Joint"),("S2","S1")]
    if "E" in metrics:
        comparisons.extend((name,"E") for name in ("S2","R","Joint","S1"))
    comparisons.extend((role,role+"_"+ref) for role in ROUTERS for ref in (*STATIC,"fixed","rule"))
    comparisons.extend((k,k[5:]) for k in metrics if k.startswith("loss_"))
    for new,ref in comparisons:
        diff = metrics[ref]-metrics[new]
        for j,metric in enumerate(("I","J")):
            for label,func in (("harm",np.argmin),("benefit",np.argmax)):
                i,n = np.unravel_index(func(diff[...,j]),diff.shape[:2])
                tables["cases"].append(dict(candidate=new,reference=ref,metric=metric,extreme=label,
                     date=dest.parent.name,seed=dest.name,
                     road_id=net["road_id"][n],sample=d["sample"][i],slot=d["slot"][i],cls=net["cls"][n],
                     truth=d["y"][i,n,0],obs=d["obs"][i,n,0],gain=diff[i,n,j]))
    for group,level,mask in groups(d,net):
        if not mask.any():
            continue
        base = dict(group=group,level=level,n=int(mask.sum()))
        tables["support"].append(support(mask,group,level))
        for name,z in metrics.items():
            value = z[mask]
            row = dict(**base,scheme=name,I_sum=total(value[:,0]),J_sum=total(value[:,1]))
            if name in predictions:
                bias(row,predictions[name][mask],d["y"][mask])
            tables["metrics"].append(row)
        for new,ref in comparisons:
            row = dict(**base,candidate=new,reference=ref)
            pair_sums(row,metrics[ref][mask],metrics[new][mask])
            tables["paired"].append(row)
        experts(d,net,mask,base,metrics,tables)
        interventions(d,net,mask,base,metrics,tables)
        decomposition(d,mask,base,metrics,predictions,tables)
    for name,z in metrics.items():
        for group in ("cls","obs","cls_obs","decile","zero_bin","true_zero","period"):
            rows = [r for r in tables["metrics"] if r["group"]==group and r["scheme"]==name]
            require(sum(r["n"] for r in rows)==1406*277 and
                    all(abs(sum(r[k+"_sum"] for r in rows)-total(z[...,i]))<1e-4
                        for i,k in enumerate(("I","J"))),(group,name))
    for name,rows in tables.items():
        table(dest/f"{name}.csv",rows)
    road = {}
    for role in ROUTERS:
        p = d["S1_candidates" if role=="S2" else "Joint_candidates"]
        loss = errors(p,d["y"][:,:,None,:])
        road[role+"_candidate_IJ"] = loss.mean(0,dtype="d")
        road[role+"_w"] = d[role+"_w"].mean(0,dtype="d")
        road[role+"_IJ"] = metrics[role].mean(0,dtype="d")
        for j,k in enumerate(("I","J")):
            vote,gap = ranking(loss[...,j])
            road[role+"_"+k+"_win"] = vote.mean(0)
            road[role+"_"+k+"_gt1"] = (vote*(gap>1)[...,None]).mean(0)
    save(dest/"road.npz",road)


def statistics(state,freq,split,date,dest):
    root = Path(state["audit"])/freq
    net = arrays(root/"network.npz")
    fixed = read(root/"main/train/42/fixed.json")
    offset = DAYS[split].index(date)*277
    previous,rows = {},[]
    for seed in ([42] if split=="train" else SEEDS):
        base = Path(state["scratch"])/freq if split=="train" else root/"main"
        d = day(base/split/str(seed)/date,offset)
        if seed==42:
            target = {k:d[k] for k in ("sample","slot","y","dow","rest")}
        require(all(np.array_equal(d[k],v) for k,v in target.items()),(freq,split,date,seed))
        reduce_day(d,net,fixed,dest/str(seed))
        view = dynamics(d)
        for other,left in previous.items():
            rows += changes(left,view,net,"seed",other,seed)
        previous[seed] = view
        def sliced(ix):
            return {r:{k:v[ix] for k,v in fields.items()} for r,fields in view.items()}
        rows += changes(sliced(slice(None,-1)),sliced(slice(1,None)),net,"adjacent_slot",seed,seed)
        hours = d["slot"]//12
        # Preserve each road and day type. Adjacent dates of the same type are paired in reduction.
        hourly = {r+"_"+k:np.stack([v[hours==h].mean(0) for h in range(24)])
                  for r,item in view.items() for k,v in item.items() if k in ("w","loss","obs")}
        for role in ROUTERS:
            p = d["S1_candidates" if role=="S2" else "Joint_candidates"]
            loss = errors(p,d["y"][:,:,None,:])
            hourly[role+"_candidate"] = np.stack([loss[hours==h].mean(0) for h in range(24)])
        save(dest/str(seed)/"hours.npz",hourly)
    table(dest/"changes.csv",rows)
    write(dest/"day.json",dict(date=date,rest=int(target["rest"][0]),points=277*1406*len(previous)))
