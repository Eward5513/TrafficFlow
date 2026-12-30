"""Aggregate independent QC evidence. Undefined ratios are null or blank."""
import math
import statistics
from collections import Counter

import numpy as np

from .contract import (SOURCES, DATES, SPLITS, SEEDS, GROUPS, SETTINGS, step, unit, dates, split_of,
                       weekday, paths, load, save, table, sha, require)
from .quality import validate_prior


def ratio(a,b):
    return float(a)/float(b) if b else None


def dist(rows,key):
    n = sum(r[key]["n"] for r in rows)
    mean = ratio(sum(r[key]["total"] for r in rows),n)
    return {key+"_mean":mean,key+"_std":math.sqrt(max(0,sum(r[key]["square"] for r in rows)/n-mean**2)) if n else None,
            key+"_max":max((r[key]["max"] for r in rows if r[key]["n"]), default=None),
            key+"_zero":ratio(sum(r[key]["zeros"] for r in rows),n)}


def conditions(city,out):
    sampled = {d:load(step(city,"scan",d)/f"A/sampling/{d}.json")["groups"] for d in dates(city)}
    daily = {d:load(step(city,"audit",d)/f"A/days/{d}/metrics.json") for d in dates(city)}
    comparisons = [pair for d in dates(city) for pair in load(step(city,"audit",d)/f"A/days/{d}/replay.json")["seed_pairs"]]
    result,disp,totals = [],[],[]
    for i,(ds,k,mode,lo,hi) in enumerate(SETTINGS):
        for split in (*SPLITS,"all"):
            days = dates(city) if split=="all" else DATES[city][split]
            reps = []
            for seed in SEEDS:
                g = GROUPS.index((i,seed))
                rows = [daily[d][g] for d in days]
                segments = [seg for d in days for seg in sampled[d][g]["segments"]]
                ps = [s["p"] for s in segments]
                population = sum(s["population"] for s in segments)
                chosen = sum(r["selected"] for r in rows)
                require(population==sum(sampled[d][g]["population"] for d in days) and
                        chosen==sum(s["selected"] for s in segments),g)
                flow = sum(r["flow"] for r in rows)
                reps.append(dict(dataset_id=ds,key=k,split=split,seed=seed,group=g,p_min=min(ps),p_max=max(ps),
                     segment_mean=statistics.mean(ps),weighted=sum(s["p"]*s["population"] for s in segments)/population,
                     population=population,selected=chosen,vehicle_rate=chosen/population,flow=flow,
                     flow_ratio=ratio(flow,sum(r["full"] for r in rows)),
                     zero_given_positive=ratio(sum(r["missed"] for r in rows),sum(r["positive"] for r in rows)),
                     snapshots=sum(r["modeled"] for r in rows),physical_snapshots=sum(r["external"] for r in rows),
                     stopped_only=sum(r["stopped_only"] for r in rows),**dist(rows,"speed"),
                     **dist(rows,"observed_speed"),**dist(rows,"count")))
            require(len({(r["selected"],r["weighted"],r["segment_mean"]) for r in reps})==1,(ds,split))
            result.extend(reps)
            summary = dict(dataset_id=ds,key=k,split=split,days=len(days),units=len(days)*5,
                           seeds="42 43 44 45 46",windows=len(days)*5*277,
                           **{name:reps[0][name] for name in ("selected","p_min","p_max","segment_mean","weighted")})
            for name in ("vehicle_rate","flow_ratio","zero_given_positive","speed_mean","observed_speed_mean","count_mean"):
                vals = [r[name] for r in reps]
                summary[name] = statistics.mean(vals)
                summary[name+"_sd"] = statistics.stdev(vals)
            disp.append(summary)
            if split=="all":
                pairs = [p for p in comparisons if p["setting"]==i]
                summary = dict(summary,jaccard=statistics.mean(p["jaccard"] for p in pairs),
                               equal_empty_segments=sum(p["same_empty"] for p in pairs),
                               equal_zero_prefix=sum(p["same_zero_prefix"] for p in pairs),
                               equal_nonempty_segments=sum(len(p["same_nonempty_segments"]) for p in pairs))
                totals.append(summary)
    expected = SOURCES[city]["selected"]
    require([r["selected"] for r,setting in zip(totals,SETTINGS) if setting[2] in ("fixed","day")]==expected,city)
    table(out/"by_seed_split.csv",result)
    table(out/"five_seed.csv",disp)
    table(out/"settings.csv",totals)
    return totals


def summarize(city,out):
    out.mkdir(parents=True,exist_ok=True)
    ids,cls = validate_prior(city,out)
    groups = conditions(city,out)
    days = dates(city)
    daily,parts = [],[]
    totals,diag,residual = Counter(), Counter(), Counter()
    seen,multi_roads,all_diff = set(),set(),set()
    examples = {}
    max_speed,max_multi=0.,0
    net = load(step(city,"network")/"A/network/network.json")
    all_ids = [r["edge_id"] for r in net["nodes"]]
    model = set(ids)
    keep = np.array([i for i,k in enumerate(all_ids) if k in model])
    for split in SPLITS:
        heldout = set()
        rows = []
        for d in DATES[city][split]:
            a = step(city,"audit",d)/f"A/days/{d}"
            obs = step(city,"observations",d)/f"A/physical/{d}"
            with np.load(obs/"full.npz") as f:
                vals = f["states"][:,:,0]
                candidates = {all_ids[i] for i in np.flatnonzero(vals.sum(0))}
                require(candidates=={all_ids[i] for i in np.flatnonzero(f["count"].sum(0))},d)
            seen.update(candidates)
            heldout.update(candidates-model)
            x = vals[:,keep]
            counts = load(step(city,"scan",d)/"seal.json")["result"]
            totals.update(counts)
            row = dict(date=d, split=split, day_index=weekday(d), inserted=counts["inserted"],
                       total=int(vals.sum()), modeled=int(x.sum()), coverage=ratio(x.sum(),vals.sum()),
                       excluded_roads=len(candidates-model),zero=int((x==0).sum()),cells=x.size)
            for name,mask in [("low",cls<=1),("high",cls>=2)]+[(f"C{i}",cls==i) for i in range(4)]:
                row[name+"_flow"]=int(x[:,mask].sum())
                row[name+"_zero"]=int((x[:,mask]==0).sum())
                row[name+"_cells"]=int(x[:,mask].size)
            rows.append(row)
            daily.append(row)
            for item in load(obs/"cells.json"):
                for axis in ("full","model"):
                    for k in ("cells","nonzero","absolute","maximum"):
                        prefix = ("truth_" if item["group"]==70 else "observed_")+axis
                        residual[prefix+"_"+k]+=item[axis][k]
            r = load(a/"route.json")
            examples.update({k:v|{"date":d} for k,v in r["examples"].items() if k not in examples})
            multi_roads.update(r["multiple_roads"])
            max_multi = max(max_multi,r["multiple_max"])
            for k,v in r.items():
                if isinstance(v,int) and k not in ("affected_roads","multiple_max"):
                    diag[k]+=v
            with np.load(a/"route_by_cell.npz") as f:
                all_diff.update(all_ids[i] for i in np.flatnonzero(f["difference"].sum(0)))
            spots = load(a/"spot.json")
            diag.update({"spot_"+k:v for k,v in spots["cases"].items()})
            diag["spot_slots"]+=len(spots["slots"])
            diag["spot_cells"]+=len(spots["slots"])*len(all_ids)*71
            max_speed = max(max_speed,max(r["speed_max_abs"] for r in spots["slots"]))
        def total(k):
            return sum(r[k] for r in rows)
        rec = dict(split=split, days=len(rows), weekdays=sum(r["day_index"]<5 for r in rows),
                   weekend=sum(r["day_index"]>=5 for r in rows),weekday_indices=sorted({r["day_index"] for r in rows}),
                   inserted=total("inserted"),total=total("total"),modeled=total("modeled"),
                   excluded_ids=sorted(heldout),excluded_ratio=1-total("modeled")/total("total"),
                   zero=total("zero")/total("cells"),daily_flow=total("modeled")/len(rows))
        for name in ("low","high","C0","C1","C2","C3"):
            rec[name]=dict(flow=total(name+"_flow"),mean=total(name+"_flow")/total(name+"_cells"),
                           share=total(name+"_flow")/total("modeled"),zero=total(name+"_zero")/total(name+"_cells"))
        parts.append(rec)
    require(len(seen)==SOURCES[city]["seen"] and not parts[0]["excluded_ids"] and
            diag["multiple"]==totals["multiple_exits_extra"] and
            diag["spot_empty"]==totals["empty_frames"],(city,len(seen),diag))
    daily.sort(key=lambda r:r["date"])
    table(out/"coverage.csv",daily)
    save(out/"splits.json",parts)
    save(out/"unseen.json",dict(train_unseen=sorted(seen-model),never=sorted(set(all_ids)-seen-model)))
    graph=load(step(city,"shared")/"T/graph/summary.json")
    summary = dict(city=city, graph=graph,split=parts, groups=groups, scans=dict(totals), residual=dict(residual),
                   all_roads=len(all_ids),seen=len(seen),train_unseen=len(seen-model),classes=np.bincount(cls).tolist(),
                   max_speed_difference=max_speed, diagnostics=dict(diag), multiple_roads=sorted(multi_roads),
                   max_multiple=max_multi, affected_roads=sorted(all_diff),examples=examples)
    save(out/"summary.json",summary)
    return summary
