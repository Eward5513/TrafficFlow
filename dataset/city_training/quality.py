"""Independent daily data and split checks, plus city-level scientific acceptance."""
import csv
import math
from collections import Counter

import numpy as np
from data_root import code_root

from .contract import (SOURCES, DATES, SPLITS, CHANNELS, EXTRA, SEEDS, GROUPS, SETTINGS, TOL, SPEED,
                       step, paths, load, save, table, sha, dates, split_of, weekday, require, physical)
from .matrices import axis, read_states, full_day, classes, stats, npz
from .windows import daily_input
from .replay import road_map, replay, spot


def reconcile_report(city, day, dst):
    source_batch = SOURCES[city]["version"].split("_")[0]
    path = code_root()/"analysis"/city/source_batch/"report.md"
    rows = [line.strip("|").replace(",", "").split("|") for line in path.read_text().splitlines()
            if line.startswith(f"| {day[-2:]} |") and line.endswith("| 通过 |")]
    (row,) = [r for r in rows if len(r)==15 and r[12].strip()=="86400"]
    start = 2 if city=="dongguan" else 3
    expected = dict(zip(("inserted","arrived","running","frames","records"),
                        map(int,row[start:start+3]+row[12:14]),strict=True))
    require(int(row[start-1])==expected["inserted"] and
            all(int(row[i])==0 for i in ((6,7,9,10) if start==2 else (6,8,10,11))),row)
    observed = load(step(city,"scan",day)/"seal.json")["result"]
    require(all(observed[k]==v for k,v in expected.items()),(day,expected))
    save(dst/"source_report.json",dict(date=day,source_batch=source_batch,sha256=sha(path),**expected))


def route_effect(city, day, audit, life, lookup, actual, route):
    src = step(city,"scan",day)
    net = load(step(city,"network")/"A/network/network.json")
    roads = net["nodes"]
    index = {x["edge_id"]:i for i,x in enumerate(roads)}
    counts = Counter()
    samples = {}
    per_edge = Counter()
    delta = np.zeros_like(actual)
    crossed = np.zeros_like(actual)
    with (src/"multiple.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            crossed[int(r["second"])//300,index[r["intermediate"]]]+=1
    for_diff = np.zeros_like(actual)
    with (src/"route_difference.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            at = int(r["second"])
            j = lookup[r["vehicle_id"]]
            i = index[r["edge_id"]]
            require(int(r["visible_second"])==-1 and life[j,0]<=at<=life[j,1],r)
            if int(r["end_internal"]):
                kind="pending"
                require(life[j,1]==86400,r)
            elif int(r["same_second_exit"]):
                if life[j,1]==at:
                    kind="arrival_second"
                else:
                    kind="multiple"
                    for_diff[at//300,i]+=1
            else:
                # The route index survives one or more internal-only FCD samples.
                kind="internal_only"
            counts[kind]+=1
            per_edge[i,kind]+=1
            samples.setdefault(kind,r)
            delta[at//300,i]+=1
    require(np.array_equal(route-actual,delta) and np.array_equal(crossed,for_diff), (day,counts,crossed.sum()))
    rows = []
    for i in np.flatnonzero(delta.sum(0)):
        rows.append(dict(edge_id=roads[i]["edge_id"],length_m=roads[i]["length"],
                  short_lt20m=int(roads[i]["length"]<20),changed_cells=int((delta[:,i]>0).sum()),
                  **{k:per_edge[i,k] for k in ("pending","arrival_second","multiple","internal_only")}))
    table(audit/"route_by_road.csv",rows)
    summary = dict(**counts, route=int(route.sum()), visible=int(actual.sum()), missing=int(delta.sum()),
                   changed_cells=int((delta>0).sum()), affected_roads=len(rows), examples=samples,
                   multiple_cells=int((crossed>0).sum()), multiple_max=int(crossed.max()),
                   multiple_short=sum(x["multiple"] for x in rows if x["short_lt20m"]),
                   multiple_roads=[x["edge_id"] for x in rows if x["multiple"]])
    save(audit/"route.json",summary)
    npz(audit/"route_by_cell.npz",difference=delta,multiple=crossed)
    return summary


def describe(arr):
    v = arr.astype(np.float64,copy=False)
    return dict(n=v.size,total=float(v.sum()),square=float(np.square(v).sum()),
                max=float(v.max()) if v.size else None,zeros=int(np.count_nonzero(v==0)))


def audit(city,day,out):
    dst = out/"A/days"/day
    dst.mkdir(parents=True)
    reconcile_report(city,day,dst)
    ids,lookup,life,picked = replay(city,day,dst)
    points = spot(city,day,dst,ids,lookup,life,picked)
    obs = step(city,"observations",day)
    scan = step(city,"scan",day)
    fit = step(city,"fit")/"T"
    cols,roads = axis(city)
    data = obs/"A/physical"/day
    with np.load(data/"full.npz") as f:
        full,count,route = f["states"], f["count"], f["route_inflow"]
        require(f["channels"].tolist()==list(CHANNELS) and f["network_sha256"]==SOURCES[city]["network"]
                and f["date"]==day,day)
    route_stats = route_effect(city,day,dst,life,lookup,full[:,:,0],route)
    y = full[:,cols]
    labels = full_day(city,day)
    require(np.array_equal(labels,y) and labels.dtype==np.float32 and
            np.array_equal(y,read_states(obs/"T/full_flow/r-level"/day,roads)),day)
    residuals = load(data/"cells.json")
    records = load(scan/f"A/sampling/{day}.json")["groups"]
    splits = split_of(city,day)
    positive = y[:,:,0]>0
    metrics = []
    train = {}
    if splits=="train":
        train["target"] = [describe(y[11:,:,i]) for i in range(4)]
    for g,(i,seed) in enumerate(GROUPS):
        ds,k = SETTINGS[i][:2]
        vehicle = paths(scan/"T",city,day,g)[0]
        _,folder,features,_ = paths(obs/"T",city,day,g)
        csv_states = read_states(folder,roads)
        with np.load(data/f"group_{g:02}.npz") as f:
            a,b,s = f["states"], f["count"], f["speed_sum_ms"]
            require(f["vehicle_list_sha256"]==sha(vehicle) and f["group"]==g and f["sampling_seed"]==seed
                    and f["dataset_id"]==ds and f["observation_key"]==k and f["date"]==day, g)
        require(np.array_equal(a[:,cols],csv_states) and (a<=full).all() and (b<=count).all()
                and np.isfinite(s).all() and (s>=0).all() and not s[b==0].any(),g)
        with np.load(features) as f:
            v,h = f["average_speed_raw"],f["speed_observation_count"]
            require(v.dtype==np.float32 and h.dtype==np.int32 and f["edge_ids"].tolist()==roads
                    and f["definition_version"]==SPEED and f["vehicle_list_sha256"]==sha(vehicle)
                    and np.array_equal(h,b[:,cols]) and np.array_equal(v,(s[:,cols]*3.6/np.maximum(h,1)).astype(np.float32))
                    and f["used_record_count"]==h.sum() and f["speed_unit"]=="km/h",g)
        x = daily_input(city,day,g)
        require(np.array_equal(x[:,:,:4],csv_states) and np.array_equal(x[:,:,4],v) and np.array_equal(x[:,:,5],h),g)
        report = residuals[g+1]
        require(report["selected"]==int(picked[g].sum())==records[g]["selected"] and
                report["modeled"]==int(h.sum()) and report["external"]==int(b.sum()), g)
        r = a[:,:,3].astype(np.int64)-a[:,:,2]+a[:,:,1]-a[:,:,0]
        require(not r.any() and not report["full"]["nonzero"] and not report["model"]["nonzero"],day)
        if seed==42 and splits=="train":
            # Recount the 12 overlapping positions separately, independent of convolution weights.
            moments = []
            for ch in range(4):
                v0 = csv_states[:,:,ch].astype(np.float64)
                moments.append(dict(n=277*12*len(cols),
                         total=sum(float(v0[j:j+277].sum()) for j in range(12)),
                         square=sum(float(np.square(v0[j:j+277]).sum()) for j in range(12))))
            train[str(i)] = moments + [describe(v),describe(h)]
        metrics.append(dict(group=g,flow=int(csv_states[:,:,0].sum()),full=int(y[:,:,0].sum()),
             positive=int(positive.sum()),missed=int((positive & (csv_states[:,:,0]==0)).sum()),
             speed=describe(v),observed_speed=describe(v[h>0]),count=describe(h),**{
                 name:report[name] for name in ("selected","external","modeled","empty","stopped_only")}))
    if train:
        save(dst/"training_moments.json",train)
    save(dst/"metrics.json",metrics)
    return dict(groups=len(metrics),slots=len(points),cases=len(points)*71,
                max_speed_diff=max(x["speed_max_abs"] for x in points),multiple=route_stats["multiple"])


def validate_prior(city,out):
    # Rebuild from the archived all-road training matrices, without using the selected indices.
    data = step(city,"shared")/"T"
    shared = data/"shared"
    train = DATES[city]["train"]
    days = dates(city)
    edges,lanes,links = road_map(city)
    values = []
    for day in train:
        with np.load(step(city,"observations",day)/f"A/physical/{day}/full.npz") as f:
            values.append(f["states"][:,:,0])
    cube = np.stack(values).astype(np.float64)
    selected = np.flatnonzero(cube.sum((0,1))>0)
    ids = [edges[i] for i in selected]
    n = len(ids)
    with (shared/"node_mapping.csv").open() as f:
        require([r["edge_id"] for r in csv.DictReader(f)]==ids,city)
    with np.load(data/"graph/r_graph.npz") as f:
        matrix = f["adjacency"]
        keep = set(ids)
        require(ids==f["edge_ids"].tolist() and f["num_nodes"]==n and matrix.dtype==np.uint8 and
                matrix.shape==(n,n) and matrix.max()==1 and
                {(ids[i],ids[j]) for i,j in zip(*matrix.nonzero())}=={(i,j) for i,j in links if i in keep and j in keep},city)
    require(load(shared/"physical_definition.json")==physical.definition_document()
            and sha(shared/"node_mapping.csv")==load(shared/"identity.json")["node_order_sha256"],city)
    manifest = load(shared/"split_manifest.json")
    cal = load(shared/"calendar.json")
    require(all(manifest[s]==DATES[city][s] for s in SPLITS) and sorted(cal)==days and
            all(cal[d]==dict(day_index=weekday(d),day_type=int(weekday(d)>=5),date=d,
                             weekend=weekday(d)>=5,split=split_of(city,d)) for d in days),city)
    cube = cube[:,:,selected]
    numbers = cube.sum(axis=(0,1))
    order = sorted(range(n),key=lambda j:(numbers[j],j))
    labels = np.zeros(n,int)
    for k in range(10):
        labels[order[k*n//10:(k+1)*n//10]]=k+1
    cls = np.searchsorted([3,5,7,10],labels)
    with np.load(shared/"road_classes"/classes.NPZ_NAME) as f:
        require(np.array_equal(cls,f["road_class_id"]) and np.array_equal(labels,f["flow_decile"]) and
                np.array_equal(f["low_half"],labels<=5) and np.array_equal(f["high_half"],labels>5)
                and f["road_ids"].tolist()==ids,city)
    with np.load(shared/"inflow_statistics"/stats.NPZ_NAME) as f:
        for key,x in [("daily",cube.reshape(-1,n)),("hourly",cube.reshape(-1,24,12,n).transpose(0,2,3,1).reshape(-1,n,24))]:
            mean=x.sum(0)/len(x)
            deviation=np.sqrt(np.maximum(0,(x*x).sum(0)/len(x)-mean**2))
            raw=np.stack((mean,deviation),axis=-1)
            require(np.allclose(raw,f[key+"_raw"],rtol=1e-7,atol=1e-7),key)
            flat=raw.reshape(-1,2)
            norm=(raw-flat.mean(0))/np.where(flat.std(0)<1e-8,1,flat.std(0))
            require(np.allclose(norm,f[key+"_normalized"],atol=1e-6,rtol=1e-7),key)
    moments = [load(step(city,"audit",d)/f"A/days/{d}/training_moments.json") for d in train]
    require(all(not (step(city,"audit",d)/f"A/days/{d}/training_moments.json").exists()
                for d in days if d not in train),city)
    fit = step(city,"fit")/"T"
    target = load(fit/"shared/target_normalization.json")
    rows = []
    for i in range(-1,len(SETTINGS)):
        if i<0:
            params,ds,k,label = target["target"],"shared","Y","target"
            docs = [target]
        else:
            ds,k = SETTINGS[i][:2]
            base = fit/"datasets"/ds
            four,extras = load(base/"shared/state_normalization.json"),load(base/"all_sp_c_normalization.json")
            docs = [four,extras]
            require(four["target"]==target["target"] and four["target_source_sha256"]==sha(fit/"shared/target_normalization.json")
                    and four["fit_sampling_seed"]==extras["fit_sampling_seed"]==42,ds)
            params = {**four["input"][k],**(extras["by_key"][k] if "by_key" in extras else extras)["input"]}
            label = str(i)
        require(all(doc["training_days"]==train and doc["fit_split"]=="train" and doc["ddof"]==0 for doc in docs),ds)
        for j,name in enumerate(CHANNELS if i<0 else CHANNELS+EXTRA):
            row=params[name]
            count,total,sq = (math.fsum(item[label][j][h] for item in moments) for h in ("n","total","square"))
            mean = total/count
            std = math.sqrt(sq/count-mean**2)
            want = len(train)*n*(277 if i<0 else 277*12 if j<4 else 288)
            require(row["count"]==count==want and abs(mean-row["mean"])<=TOL["fit_atol"]
                    and abs(std-row["std"])<=TOL["fit_atol"],(ds,k,name,row,count,mean,std))
            rows.append(dict(dataset_id=ds,key=k,channel=name,**row,mean_error=abs(mean-row["mean"]),
                             std_error=abs(std-row["std"])))
    table(out/"scalers.csv",rows)
    save(out/"leakage.json",dict(train=train,excluded=[d for d in days if d not in train],num_nodes=n,
         parameters=len(rows),class_counts=np.bincount(cls).tolist(),axis_recomputed=True,fit_seed=42))
    return ids,cls
