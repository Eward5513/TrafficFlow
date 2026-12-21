"""Day reductions retain sums, denominators and exact road/window support."""
from itertools import combinations
from pathlib import Path

import numpy as np

from MSTT.loo_protocol import DAYS
from analysis.mstt_timee_loo_ffn_softmix.aggregate import support
from analysis.mstt_timee_loo_ffn_softmix.common import periods, SEEDS
from .files import ROUTERS, ACTIONS, STATIC, arrays, day, read, require, save, table, write


FAMILY_ROUTES = {"Joint": ("Joint", "R"), "S1": ("S2",)}
HIT_GROUPS = ("both", "only_R", "only_Joint", "neither", "tie")
INTERVENTIONS = ("single", *ACTIONS)
PARTITIONS = ("cls","obs","cls_obs","decile","zero_bin","true_zero","period","count","rest")

# These sums use the whole network as denominator, even for an empty stratum.
NETWORK_TERMS = {
    "paired": {"I_contribution":"I_gain", "J_contribution":"J_gain"},
    "experts": {"I_contribution":"I_sum", "I_gt1_contribution":"I_gt1_gain", "J_gt1_contribution":"J_gt1_gain"},
    "interventions": {"I_network_gain":"I_gain", "J_network_gain":"J_gain"},
    "joint_hits": {"network_gain":"gain"},
    "event_experts": {"I_contribution":"I", "signed_contribution":"signed", "gap_contribution":"gap"},
    "events": {"upper_gap_contribution":"upper_gap", "weight_gap_contribution":"weight_gap"},
}


def total(x):
    return float(np.sum(x,dtype=np.float64))


def rates(name,row,network_points):
    """Derived fields never enter sums. Recompute them on each denominator."""
    def fraction(a,b):
        return row[a]/row[b] if row[b]>1e-10 else None

    # Paired MAE differences are candidate minus reference. Gains have the opposite sign.
    sign = -1 if name=="paired" else 1
    out = {field:sign*row[source]/network_points for field,source in NETWORK_TERMS.get(name,{}).items()
           if source in row}
    if name=="utilization":
        for k in ("I","J"):
            out[k+"_miss_share"] = fraction(k+"_missed_gt1","opportunities")
            out[k+"_miss_rate"] = fraction(k+"_missed_gt1",k+"_gt1")
    if name=="events":
        out["incidence"] = fraction("opportunities","n")
        if "event_deficit" in row:
            for field in ("upper_gap","weight_gap"):
                out[field+"_share"] = fraction(field,"event_deficit")
    return out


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


def subset_support(row,mask,i,coords):
    window,road = coords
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


def route_use(base, family, eligible, rank, d, mask, metrics, tables, coords):
    # The three slots have road-dependent identities. Compute the top sets once per role.
    routes = {}
    for role in FAMILY_ROUTES[family]:
        w = d[role+"_w"][mask]
        top = w==w.max(1,keepdims=True)
        votes = top/top.sum(1,keepdims=True)
        tied = top.sum(1)>1
        routes[role] = top,tied
        for e in range(4):
            i,s = np.where(eligible==e)
            chosen = top[i,s]
            record = dict(**base,family=family,role=role,expert=e,opportunities=len(i),
                          weight=total(w[i,s]),top1=total(votes[i,s]),ties=int((tied[i]&chosen).sum()),
                          group_ties=int(tied[i].sum()))
            subset_support(record,mask,i,coords)
            for k,(wins,gap) in zip(("I","J"),rank):
                strong = (wins[i,s]>0)&(gap[i]>1)
                hit = int((strong&chosen&~tied[i]).sum())
                missed = int((strong&~chosen).sum())
                tie = int((strong&chosen&tied[i]).sum())
                require(hit+missed+tie==strong.sum(),(base,role,e,k))
                record.update({k+"_gt1":int(strong.sum()),k+"_hit_gt1":hit,k+"_missed_gt1":missed,
                               k+"_tied_gt1":tie,k+"_group_tied_gt1":int((strong&tied[i]).sum())})
            tables["utilization"].append(record)
        rows = tables["utilization"][-4:]
        require(sum(r["opportunities"] for r in rows)==3*len(w)
                and abs(sum(r["top1"] for r in rows)-len(w))<1e-6
                and all(r[k+"_gt1"]==a[k+"_gt1"] for r,a in zip(rows,tables["experts"][-4:])
                        for k in ("I","J")),(base,role,"eligible / top1 / strong"))
    if family != "Joint":
        return
    joint,joint_tie = routes["Joint"]
    refit,refit_tie = routes["R"]
    delta = metrics["Joint"][mask]-metrics["R"][mask]
    for j,(k,(wins,gap)) in enumerate(zip(("I","J"),rank)):
        first = len(tables["joint_hits"])
        points,slots = np.where((wins>0)&(gap[:,None]>1))
        expert = eligible[points,slots]
        old,new = joint[points,slots],refit[points,slots]
        tie = joint_tie[points]|refit_tie[points]
        groups = (old&new&~tie,~old&new&~tie,old&~new&~tie,~old&~new&~tie,tie)
        require(np.all(np.stack(groups).sum(0)==1),(base,k,"hit partition"))
        for e in (1,0,2,3):
            for outcome,subset in zip(HIT_GROUPS,groups):
                i = points[subset&(expert==e)]
                change = delta[i,j]
                row = dict(**base,expert=e,metric=k,outcome=outcome,opportunities=len(i),
                           advantage=total(gap[i]),benefit=total(np.maximum(change,0)),
                           harm=total(np.maximum(-change,0)),gain=total(change))
                subset_support(row,mask,i,coords)
                tables["joint_hits"].append(row)
        rows = tables["joint_hits"][first:]
        require(sum(r["opportunities"] for r in rows)==int((gap>1).sum())
                and np.isclose(sum(r["gain"] for r in rows),total(delta[gap>1,j]),rtol=0,atol=1e-7),
                (base,k,"Joint/R strong support or actual gain"))


def experts(d,net,mask,base,metrics,tables):
    y = d["y"][mask]
    coords = np.where(mask)
    eligible = net["eligible"][coords[1]]
    for family in FAMILY_ROUTES:
        p = d[family+"_candidates"][mask]
        loss = errors(p,y[:,None,:])
        rank = [ranking(loss[:,:,j]) for j in range(2)]
        for e in range(4):
            i,s = np.where(eligible==e)
            row = dict(**base,family=family,expert=e,allowed=bool(len(i)),opportunities=len(i))
            subset_support(row,mask,i,coords)
            subset = loss[i,s]
            bias(row,p[i,s],y[i])
            row.update(I_sum=total(subset[:,0]),J_sum=total(subset[:,1]))
            if "E" in metrics:
                pair_sums(row,metrics["E"][coords[0][i],coords[1][i]],subset)
            for j,(k,(wins,gap)) in enumerate(zip(("I","J"),rank)):
                best = wins[i,s]>0
                strong = best&(gap[i]>1)
                row.update({k+"_wins":total(wins[i,s]),k+"_tie":int((best&(gap[i]==0)).sum()),
                            k+"_group_tie":int((gap[i]==0).sum()),k+"_gt1":int(strong.sum()),
                            k+"_advantage":total(gap[i]*wins[i,s]),k+"_gt1_gain":total(gap[i][strong]),
                            k+"_regret":total(subset[:,j]-loss[i,:,j].min(1))})
            tables["experts"].append(row)
        for k,(_,gap) in zip(("I","J"),rank):
            records = tables["experts"][-4:]
            require(abs(sum(r[k+"_wins"] for r in records)-len(y))<1e-6 and
                    sum(r[k+"_gt1"] for r in records)==int((gap>1).sum()),(base,family,k,"candidate wins"))
        route_use(base,family,eligible,rank,d,mask,metrics,tables,coords)
        for e,f in combinations(range(4),2):
            rows = np.where((eligible==e).any(-1)&(eligible==f).any(-1))[0]
            if not len(rows):
                continue
            a,b = [np.argmax(eligible[rows]==k,1) for k in (e,f)]
            paired = np.stack((p[rows,a],p[rows,b]),1)
            record = dict(**base,family=family,left=e,right=f,opportunities=len(rows))
            subset_support(record,mask,rows,coords)
            tables["pairs"].append(pair_details(0,1,paired,y[rows],record))


def extreme_cases(d,net,candidate,reference,trial,ref,*,action=None,expert=None,points=None,slots=None):
    """Retain signed extrema in window/road order. A missing sign has no example."""
    trial,ref = trial.reshape(-1,2),ref.reshape(-1,2)
    gain = ref-trial
    for j,metric in enumerate(("I","J")):
        for label,func,sign in (("harm",np.argmin,-1),("benefit",np.argmax,1)):
            pos = func(gain[:,j])
            value = gain[pos,j]
            row = dict(candidate=candidate,reference=reference,action=action,expert=expert,
                       metric=metric,extreme=label,present=int(sign*value>0))
            if row["present"]:
                i,n = divmod(int(pos if points is None else points[pos]),d["y"].shape[1])
                if points is not None:
                    slot = slots[pos]
                    require(net["eligible"][n,slot]==expert,(reference,action,expert,n,slot))
                    row.update(expert_slot=slot,weight=d[reference+"_w"][i,n,slot])
                row.update(road_id=net["road_id"][n],sample=d["sample"][i],slot=d["slot"][i],
                           cls=net["cls"][n],truth=d["y"][i,n,0],obs=d["obs"][i,n,0],
                           candidate_error=trial[pos,j],reference_error=ref[pos,j],gain=value)
            yield row


def interventions(d,net,mask,base,metrics,tables):
    y = d["y"][mask]
    coords = np.where(mask)
    eligible = net["eligible"][coords[1]]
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
                subset_support(row,mask,i,coords)
                v = w[i,s]
                row.update(lt01=int((v<.01).sum()),gt95=int((v>.95).sum()),gt99=int((v>.99).sum()),
                           ties=int(((votes[i,s]>0)&(votes[i,s]<1)).sum()),
                           group_ties=int(((w[i]==best[i]).sum(-1)>1).sum()),max_weight=total(best[i]),
                           entropy_part=total(-v*np.log(v.clip(min=1e-38))))
                row.update(zip(("p05","p50","p95"),np.quantile(v,[.05,.50,.95])))
                baseline,trial = ref[i],z[i,s]
                pair_sums(row,baseline,trial)
                tables["interventions"].append(row)
                if base["group"]=="all":
                    # Only the full mask has the same flat order as the original day.
                    tables["cases"].extend(extreme_cases(d,net,f"{role}_{action}_F{e}",role,trial,baseline,
                                                         action=action,expert=e,points=i,slots=s))
        best = np.minimum.reduce(candidates)
        for label,z in (("best_evaluated",best),("rule",metrics[role+"_rule"][mask])):
            row = dict(**base,role=role,action=label,expert=-1,opportunities=len(ref),
                       top1=total(votes[:,2]) if label=="rule" else None)
            pair_sums(row,ref,z)
            tables["interventions"].append(row)


def event_errors(diff):
    return dict(I=total(abs(diff)),signed=total(diff),under=int((diff<0).sum()),
                gap=total(np.maximum(-diff,0)))


def event_statistics(d,net,mask,base,predictions,tables):
    coords = np.where(mask)
    eligible = net["eligible"][coords[1]]
    by_expert = [np.where(eligible==e) for e in range(4)]
    y = d["y"][...,0][mask].astype("d")
    candidates = {f:d[f+"_candidates"][...,0][mask] for f in FAMILY_ROUTES}
    bounds = {f:(p.min(1),p.max(1)) for f,p in candidates.items()}
    # Compare all schemes on the event-defining mask, including the other stage of each fit.
    schemes = {k:v[...,0][mask] for k,v in predictions.items()
               if k in ("Joint","R","S1","S2","E","Joint_equal","Joint_fixed","Joint_rule",
                        "R_equal","R_fixed","R_rule","S2_equal","S2_fixed","S2_rule")}
    for family,roles in FAMILY_ROUTES.items():
        lo,hi = bounds[family]
        other = "Joint" if family=="S1" else "S1"
        for j,stage in enumerate(("final","raw")):
            top = hi[:,j].astype("d")
            under,over = top<y,lo[:,j]>y
            covered = (lo[:,j]<=y)&(y<=top)
            require(np.all(np.stack((under,over,covered)).sum(0)==1),(base,family,stage))
            for event,subset in (("under",under),("over",over),("covered",covered)):
                key = dict(**base,family=family,stage=stage,event=event)
                count = int(subset.sum())
                for e,(i,s) in enumerate(by_expert):
                    take = subset[i]
                    points = i[take]
                    diff = candidates[family][points,s[take],j]-y[points]
                    row = dict(**key,expert=e,opportunities=len(points),**event_errors(diff))
                    subset_support(row,mask,points,coords)
                    tables["event_experts"].append(row)
                singles = tables["event_experts"][-4:]
                require(sum(r["opportunities"] for r in singles)==3*count
                        and (event!="under" or all(r["under"]==r["opportunities"] for r in singles))
                        and (event!="over" or all(r["under"]==0 for r in singles)),(key,"event eligibility"))
                t = y[subset]
                shared = dict(**key,opportunities=count,upper=total(top[subset]),
                              y_minus_hi=total(t-top[subset]),
                              common_under=int((subset&under&(bounds[other][1][:,j]<y)).sum()))
                subset_support(shared,mask,subset,coords)
                for scheme,values in schemes.items():
                    for col,index in ((scheme,j),(scheme+"_other_stage",1-j)):
                        if index!=j and scheme not in ("Joint","R","S2","S1"):
                            continue
                        stats = event_errors(values[subset,index]-t)
                        shared.update({col+"_"+k:v for k,v in stats.items()})
                if event=="under":
                    # Event migration uses the full group. Upper deficits use the fixed event mask.
                    for ref,limit in (("other_stage",hi[:,1-j]),("other_family",bounds[other][1][:,j])):
                        prior = limit<y
                        shared[ref+"_upper_deficit"] = total(np.maximum(t-limit[subset],0))
                        shared[ref+"_added"] = int((subset&~prior).sum())
                        shared[ref+"_lost"] = int((prior&~subset).sum())
                        shared[ref+"_common"] = int((prior&subset).sum())
                        require(count-shared[ref+"_added"]+shared[ref+"_lost"]==prior.sum(),(key,ref))
                for role in roles:
                    x = schemes[role][subset,j].astype("d")
                    row = dict(**shared,role=role,abs_sum=shared[role+"_I"],signed=shared[role+"_signed"],
                               under=shared[role+"_under"],gap=shared[role+"_gap"],
                               outside=int(((x<lo[subset,j])|(x>top[subset])).sum()),
                               hi_minus_prediction=total(top[subset]-x))
                    if role=="S2" and stage=="final" and event=="under":
                        upper,weight = t-top[subset],top[subset]-x
                        row.update(event_deficit=total(t-x),upper_gap=total(upper),weight_gap=total(weight))
                        require(np.all(weight>=-2e-4) and np.allclose(upper+weight,t-x,rtol=0,atol=1e-9)
                                and np.isclose(row["upper_gap"]+row["weight_gap"],row["event_deficit"],
                                               rtol=1e-12,atol=1e-8),(key,"S2 under decomposition"))
                    tables["events"].append(row)


def decomposition(d,net,mask,base,metrics,predictions,tables):
    for family,prefix,roles in (("S1","oracle_",("S2",)),("Joint","post_projection_counterfactual_",("Joint","R"))):
        p = d[family+"_candidates"][mask][:,:,:,0]
        lo,hi = p.min(1),p.max(1)
        oracle = {k[len(prefix):]:v[mask] for k,v in d.items() if k.startswith(prefix)}
        for role in roles:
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
    event_statistics(d,net,mask,base,predictions,tables)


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


def hourly_transfer(folder, previous_weights):
    """Apply the earlier date's hourly weights to each later point before averaging errors."""
    gains = np.zeros((24,1406,2),dtype="d")
    counts = np.zeros(24,dtype=int)
    for path in sorted(folder.glob("points_*.npz")):
        with np.load(path) as block:
            hour = block["slot"]//12
            pred = (block["S1_candidates"]*previous_weights[hour,...,None,None]).sum(2)
            truth = block["y"]
            np.add.at(gains,hour,errors(pred,truth)-errors(block["S2"],truth))
            np.add.at(counts,hour,1)
    require(np.array_equal(counts,[1]+[12]*23),folder)
    return gains/counts[:,None,None]


def changes(a,b,net,axis,left,right,hourly_gain=None):
    rows = []
    for role in ROUTERS:
        x,y = a[role],b[role]
        transfer = hourly_gain if role=="S2" else None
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
                correct_before = (x["top"]==x["best"][...,j])[:,mask]
                correct_after = (y["top"]==y["best"][...,j])[:,mask]
                delta = (y["loss"][...,j]-x["loss"][...,j])[:,mask]
                for label,sel in (("all",gap>=0),("gt1",gap>1),("obs_changed",obs!=0)):
                    unique = sel&~tie
                    comparable = unique&(gap>0)
                    simultaneous = comparable&switch&best
                    to_new = simultaneous&correct_after
                    both = to_new&correct_before
                    rows.append(dict(axis=axis,left=left,right=right,cls=c,role=role,metric=k,subset=label,
                        n=int(sel.sum()),L1=total(l1[sel]),ties=int((tie&sel).sum()),unique=int(unique.sum()),
                        switches=int((switch&unique).sum()),best_ties=int(((gap==0)&sel).sum()),
                        best_switches=int((best&sel&(gap>0)).sum()),gap=total(gap[sel]),
                        observation_change=total(abs(obs[sel])),error_change=total(abs(delta[sel])),
                        error_delta=total(delta[sel]),comparable=int(comparable.sum()),
                        any_ties=int((sel&(tie|(gap==0))).sum()),
                        simultaneous_switch=int(simultaneous.sum()),to_new_best=int(to_new.sum()),
                        both_correct=int(both.sum()),
                        both_correct_comparable=int((comparable&correct_before&correct_after).sum())))
                    if transfer is not None:
                        change = transfer[...,j][:,mask]
                        rows[-1].update(previous_weight_gain=total(change[sel]),
                                        switch_gain=total(change[switch&unique]),
                                        simultaneous_gain=total(change[simultaneous]),
                                        to_new_best_gain=total(change[to_new]),
                                        both_correct_gain=total(change[both]))
    return rows


def reduce_day(d,net,fixed,dest):
    tables = {k:[] for k in ("support","metrics","paired","experts","utilization","joint_hits","pairs",
                             "interventions","oracle","events","event_experts","cases")}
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
        tables["cases"].extend(extreme_cases(d,net,new,ref,metrics[new],metrics[ref]))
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
        decomposition(d,net,mask,base,metrics,predictions,tables)
    for name,z in metrics.items():
        for group in PARTITIONS:
            rows = [r for r in tables["metrics"] if r["group"]==group and r["scheme"]==name]
            require(sum(r["n"] for r in rows)==1406*277 and
                    all(abs(sum(r[k+"_sum"] for r in rows)-total(z[...,i]))<1e-4
                        for i,k in enumerate(("I","J"))),(group,name))
    require(len(tables["cases"])==4*(len(comparisons)+len(ROUTERS)*len(INTERVENTIONS)*4),dest)
    for row in tables["cases"]:
        row.update(date=dest.parent.name,seed=dest.name)
    for name,rows in tables.items():
        for row in rows:
            row.update(rates(name,row,277*1406))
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
    return {name:len(rows) for name,rows in tables.items()}


def timee_support(root,split,seeds):
    """One common comparison set for metrics, candidate gains, events and cases."""
    paired,issues = [],{}
    for seed in seeds:
        path = root/"main"/split/str(seed)/"replay.json"
        item = read(path)
        require(item["split"]==split and item["seed"]==seed,path)
        if item["E_issue"] is None:
            paired.append(seed)
        else:
            issues[str(seed)] = item["E_issue"]
    return dict(complete=not issues,paired_seeds=paired,issues=issues)


def statistics(state,freq,split,date,dest):
    root = Path(state["audit"])/freq
    net = arrays(root/"network.npz")
    fixed = read(root/"main/train/42/fixed.json")
    offset = DAYS[split].index(date)*277
    previous,rows,checked = {},[],{}
    require(np.array_equal(net["eligible"],np.stack([np.flatnonzero(np.arange(4)!=c) for c in net["cls"]])),
            (freq,"eligible order"))
    seeds = [42] if split=="train" else SEEDS
    timee = timee_support(root,split,seeds)
    for seed in seeds:
        base = Path(state["scratch"])/freq if split=="train" else root/"main"
        d = day(base/split/str(seed)/date,offset)
        require(("E" in d)==(seed in timee["paired_seeds"]),(freq,split,seed,date,"TimeE coverage"))
        if not timee["complete"]:
            # Keep any paired predictions in the original shards, outside the split estimates.
            d.pop("E",None)
        if seed==42:
            target = {k:d[k] for k in ("sample","slot","y","dow","rest")}
        require(all(np.array_equal(d[k],v) for k,v in target.items()),(freq,split,date,seed))
        checked[str(seed)] = reduce_day(d,net,fixed,dest/str(seed))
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
    write(dest/"day.json",dict(date=date,rest=int(target["rest"][0]),points=277*1406*len(previous),TimeE=timee,
                               checked_rows=checked,change_rows=len(rows)))
