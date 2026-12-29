"""Reconstruct local trips on a lane-connected graph. No cross-day identity assumptions."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise
from xml.etree import ElementTree as ET
import csv
import gzip

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .batch import A, A0, FIRST, LPR, S, csvrows, digest, log, read, require, sha, sources, stage, write
from .streets import SITES
from .topology import Graph

B = "15 16 31 28 20 5 14 29 23".split()
BOTH = list(pairwise(B)) + list(pairwise(B[::-1]))
TABLE = {(r["intersection_id"],r["intersection_id_y"]):float(r["distance/m"])
         for r in csvrows(LPR/"distance.csv")}
TYPES = {"car": ("passenger",4.8,2.6,4.5,33.33), "heavy": ("truck",9.5,1.4,4,22.22),
         "ebus": ("bus",10.5,1.5,4,22.22), "moto": ("motorcycle",2.2,3.0,4.5,22.22),
         "farm": ("truck",6.5,1.2,4,11.11)}
KIND = {"1":"heavy","51":"ebus","25":"farm","7":"moto"}


def names(day):
    return {"route":f"trip_data/refined/refined_routes_{day}.rou.xml", "ids":f"trip_data/id_map/{day}.csv.gz",
            "cfg":f"fcd_configs/{day}.sumocfg"}


def dist_stats(a):
    if not len(a):
        return None
    x = np.asarray(a,dtype=float)
    return dict(n=len(x), mean=float(x.mean()), **dict(zip(("min","p50","p95","p99","max"),
                np.percentile(x,[0,50,95,99,100]).tolist())))


def diagnostic(frame, root):
    d = frame.t.diff()
    same = frame.group.eq(frame.group.shift())
    prev = frame.s.shift()
    xx = frame[same & (prev!=frame.s) & d.between(1,600)].copy()
    xx["prev"] = prev[xx.index]
    xx["delta"] = d[xx.index]
    xx["hour"] = (xx.t-xx.delta).astype(int)//3600
    xx.groupby(["prev","s","hour"]).delta.agg(["size","median","mean"]).to_csv(root/"adjacent.csv")
    pairs = {}
    groups = xx[xx.hour.between(9,18)].groupby(["prev","s"]).delta
    for a,b in BOTH:
        pairs[a+"-"+b] = dist_stats(groups.get_group((a,b)).values)
    segments = ((~same)|(d>600)).cumsum()
    first = frame[(~same)|(prev!=frame.s)|(d>600)]
    seq = first.s.eq("15") & first.s.shift(-1).eq("16") & first.s.shift(-2).eq("31") & \
          first.s.shift(-3).eq("28") & segments.loc[first.index].eq(segments.loc[first.index].shift(-3))
    write(root/"diagnostic.json", dict(adjacent_09_19=pairs, total=sum(v["n"] for v in pairs.values()),
          ordered_segments=int(segments.loc[seq[seq].index].nunique()), ordered_occurrences=int(seq.sum()),
          same_site=dist_stats(d[same & (prev==frame.s)].values), intervals_over_600=int((same & (d>600)).sum())))


def observations(day, root):
    iso = day.replace("_","-")
    ref = read(A0/"days"/(iso+".json"))
    fname = LPR/(iso+".parquet")
    require(digest(fname)==ref["input"], "Parquet source")
    df = pq.read_table(fname,use_threads=False).to_pandas()
    require(df.timestamp.dt.tz is None and not df.isna().any().any(), iso)
    df["row"] = np.arange(len(df))
    df.sort_values(["vehicle_id","timestamp","row"],inplace=True,ignore_index=True)
    t = (df.timestamp-pd.Timestamp(iso)).dt.total_seconds()
    require(t.between(0,86399).all() and (t==t.astype(int)).all(), iso)
    ids, vehicles = pd.factorize(df.vehicle_id,sort=False)
    require(len(vehicles)==ref["summary"]["vehicles"] and len(df)==ref["summary"]["rows"],iso)
    codes = {r["vehicle_type"]:r["type_name_en"] for r in csvrows(S/"vehicle_type_mapping_utf8.csv")}
    require(set(df.vehicle_type.astype(str).unique()) <= codes.keys()|{"27"} and
            df.intersection_id.astype(str).value_counts().to_dict()==ref["sites"],"Sites or classes")
    x = pd.DataFrame(dict(row=df.row, group=ids, t=t.astype(int),
             s=df.intersection_id.astype("category").astype(str),code=df.vehicle_type.astype(str)))
    # Group is an internal row number. Preserve source strings in a separate protected lookup.
    pq.write_table(__import__("pyarrow").table({"vehicle_id":vehicles,"group":np.arange(len(vehicles))}),
                   root/"groups.parquet")
    del df
    diagnostic(x,root)
    delta = x.t.diff()
    same = x.group.eq(x.group.shift())
    conflict = same & delta.eq(0) & x.s.ne(x.s.shift())
    require(not conflict.any() or conflict.sum()<len(x), "Source clock")
    keep = ~conflict
    valid = x[keep]
    gap = valid.t.diff()
    starts = valid.group.ne(valid.group.shift()) | valid.s.ne(valid.s.shift()) | (gap>210)
    blocks = starts.cumsum()-1
    x["block"] = blocks.reindex(x.index,fill_value=-1)
    x["reason"] = np.select([conflict,starts.reindex(x.index,fill_value=False),delta.eq(0),delta.le(12)],
                            ["simultaneous_conflict","primary","same_second","repeat_capture"],"same_site_dwell")
    idx = np.flatnonzero(starts)
    stop = np.r_[idx[1:]-1,len(valid)-1]
    obs = valid.iloc[idx].copy().reset_index(drop=True)
    obs["last"] = valid.t.values[stop]
    obs["n"] = stop-idx+1
    obs["block"] = np.arange(len(obs))
    # Prefer identified class within a vehicle-day. Keep every observed code in x.
    tally = valid[~valid.code.isin(["99","27"])].groupby(["group","code"]).size().reset_index(name="n")
    best = tally.sort_values(["n","code"],ascending=[False,True]).drop_duplicates("group").set_index("group").code
    obs["kind"] = obs.group.map(best).map(KIND).fillna("car")
    return x,obs,ref


class Router:
    def __init__(self,g):
        self.g = g
        self.options = defaultdict(list)
        self.local = defaultdict(list)
        for a,s in sorted(g.owner.items()):
            # Entries at one-way boundaries are usable as sources even outside the central SCC.
            if g.length[a]<15:
                continue
            for b in sorted(g.graph[a]):
                if g.length[b]>=12:
                    self.local[s].append((a,b))
            paths = nx.single_source_dijkstra_path(g.graph,a,weight="cost")
            for b,y in g.owner.items():
                if s==y or b not in paths:
                    continue
                route = tuple(paths[b])
                if not g.lanes_for(route):
                    continue
                m,sec = g.metrics(route)
                m -= g.length[a]
                sec -= g.length[a]/g.speed[a]
                tab = TABLE[s,y]
                if m>1.85*tab+350:
                    continue
                crossed = sum(x in g.owner for x in route[1:-1])
                penalty = (abs(m-tab)*.028 + 13*crossed + sum(4*(g.graph[u][v]["angle"]>50)
                         + 7*(g.roads[v]["priority"]<=3) for u,v in pairwise(route)))
                self.options[s,y].append((a,b,route,m,sec,penalty))
        require(self.local.keys()==SITES.keys(), "Missing local passage")

    @lru_cache(120000)
    def finish(self, route):
        g = self.g
        a = route[-1]
        cand = sorted((g.graph[a][b]["angle"]-g.roads[b]["priority"]*4,b) for b in g.graph[a]
                      if g.length[b]>=12)
        for _,b in cand:
            if g.lanes_for(route+(b,)):
                return route+(b,)
        return ()

    def solve(self, visits):
        """Viterbi on incoming edges. Price turns, clock, table distance and skipped gates."""
        g = self.g
        active = {}
        for j,(p,q) in enumerate(pairwise(visits)):
            s,t,last = p[:3]
            y,start,end = q[:3]
            new = {}
            elapsed = end-t
            travel = start-last
            for a,b,sub,m,sec,pen in self.options[s,y]:
                if (j and a not in active) or m > (elapsed+12)*23:
                    continue
                old,path,marks = active[a] if j else (0,(a,),())
                score = (old + pen + .19*abs(travel-sec*1.14) + 1.2*max(0,sec*.78-elapsed)
                         + .08*sec + (0 if j else 9*max(0,4-g.roads[a]["priority"])))
                if b in new and new[b][0]<=score:
                    continue
                road = path+sub[1:]
                if g.lanes_for(road):
                    new[b] = (score,road,marks+(len(path)-1,))
            if not new:
                break
            active = new
        for score,path,marks in sorted(active.values()):
            finished = self.finish(path)
            if finished:
                return finished,marks+(len(path)-1,)
        return (),()


def segments(obs):
    prev = None
    section = []
    cause = None
    for s,t,last,k,group,kind in obs[["s","t","last","block","group","kind"]].itertuples(index=False,name=None):
        split = None
        if prev is None or group!=prev[4]:
            split = "vehicle_day"
        else:
            gap = t-prev[2]
            tab = TABLE[prev[0],s]
            if prev[0]==s:
                split = "return_or_local_stop"
            elif gap>min(1500,max(480,180+tab/3.5)):
                split = "long_stop"
            elif last-prev[1]+12<tab/28:
                split = "inconsistent_clock"
        if split:
            if section:
                yield section,cause
            cause = split
            section = []
        prev = (s,t,last,k,group,kind)
        section.append(prev)
    if section:
        yield section,cause


def recover(obs,router,root):
    trips = []
    peers = defaultdict(Counter)
    totals = Counter()
    for visits,cause in segments(obs):
        while visits:
            path,marks = router.solve(visits) if len(visits)>1 else ((),())
            n = len(marks) or 1
            if len(visits)>n:
                totals[visits[n-1][0]+"-"+visits[n][0]] += 1
            for (s,t,_,_,_,kind),i in zip(visits,marks):
                movement = path[i:i+2]
                for key in ((s,t//3600,kind),(s,t//3600),(s,)):
                    peers[key][movement] += 1
            trips.append((visits[:n],path,marks,cause))
            visits = visits[n:]
            cause = "no_consistent_continuation"
    write(root/"splits.json",totals)
    for visits,path,marks,cause in trips:
        basis = "joint"
        if not path:
            s,t,_,k,_,kind = visits[0]
            options = router.local[s]
            basis = "approach"
            for key,tag in (((s,t//3600,kind),"hour_class"),((s,t//3600),"hour"),((s,),"site")):
                weights = [peers[key][x] for x in options]
                if sum(weights)>=12:
                    basis = tag
                    break
            else:
                weights = [1 for _ in options]
            # Deterministic empirical quantile by source block, no stochastic OD expansion.
            rank = ((k*2654435761+42) % (2**32))*sum(weights)//2**32
            for choice,w in zip(options,weights):
                if rank<w:
                    path = choice
                    break
                rank -= w
            marks = (0,)
        yield visits,path,marks,cause,basis


def emit(day,root,g,x,obs,router,ref):
    files = names(day)
    for path in files.values():
        (root/path).parent.mkdir(exist_ok=True,parents=True)
    plans, metrics, turning = [],defaultdict(list),Counter()
    pathbook, coverage, counts = set(),set(),Counter()
    size = len(obs)
    owner = np.full(size,-1)
    positions = np.full(size,-1)
    entries = np.full(size,None,dtype=object)
    cuts = Counter()
    trip_ids = []
    vtotal = Counter()
    with gzip.open(root/files["ids"],"xt",compresslevel=2) as mapping, \
            gzip.open(root/"plan.csv.gz","xt",compresslevel=2) as history:
        out, hist = csv.writer(mapping),csv.writer(history)
        out.writerow(["sumo_id","date","vehicle_day","trip","type"])
        hist.writerow(["sumo_id","group","block_start","block_end","reason","basis","first","last",
                       "start_m","end_m","lead","planned","metres","free_s","lane"])
        for j,(visits,path,marks,cause,basis) in enumerate(recover(obs,router,root)):
            s,t,_,block,v,kind = visits[0]
            key = "d"+day[-2:]+"t"+str(j)
            trip_ids.append(key)
            vtotal[v] += 1
            out.writerow([key,day,day+"g"+str(v),vtotal[v],kind])
            counts["single" if len(visits)==1 else "multiple"] += 1
            counts["basis_"+basis] += 1
            counts["split_"+cause] += 1
            a,b = path[0],path[-1]
            # Endpoints lie on contiguous approach and departure arms. Use available storage,
            # moving back from the section, with a shorter lead for traffic already in transit.
            first_len, last_len = g.length[a], g.length[b]
            room = first_len - TYPES[kind][1] - .5
            target = 90 + (block*41 % 111)
            speed = min(g.speed[a],TYPES[kind][-1])
            distance = min(room, target, max(8,(t+1)*speed))
            start = round(first_len-distance,2)
            end = round(min(last_len-.5, 65+(block*53 % 91)),2)
            lead = round(distance/(speed*(.76 if 7<=t//3600<=19 else .88))+2)
            depart = max(0,t-lead)
            choices = g.lanes_for(path)
            lane = "free" if len(choices)==g.roads[a]["lanes"] else str(choices[block%len(choices)])
            g.route_check(path,lane,start,end)
            pathbook.add(path)
            coverage.update(path)
            m,sec = g.metrics(path)
            m -= start+last_len-end
            sec -= start/g.speed[a]+(last_len-end)/g.speed[b]
            for field,value in (("approach_m",distance),("departure_m",end),("planned_length",m),
                                ("lead_s",t-depart),("free_s",sec)):
                metrics[field].append(value)
            if len(visits)>1:
                table = sum(TABLE[p[0],q[0]] for p,q in pairwise(visits))
                metrics["detour_ratio"].append((m-distance-end)/table)
            for visit,i in zip(visits,marks,strict=True):
                code,k = visit[0],visit[3]
                require(g.owner[path[i]]==code and owner[k]==-1 and i+1<len(path),key)
                owner[k],positions[k],entries[k] = j,i,path[i]
            for u,w in pairwise(path):
                if g.roads[u]["b"] in g.ctrl:
                    turning[u,w,t//3600] += 1
            plans.append((depart,j,key,kind,lane,start,end,path))
            hist.writerow([key,v,block,visits[-1][3],cause,basis,t,visits[-1][2],round(distance,2),end,
                           t-depart,depart,round(m,2),round(sec,2),lane])
    require((owner>=0).all() and len(set(trip_ids))==len(plans), "Visit conservation")
    obs["trip"] = np.take(trip_ids,owner)
    obs["entry"] = entries
    obs["ordinal"] = positions
    obs.to_parquet(root/"visits.parquet",index=False)
    linked = x.block>=0
    x["sumo_id"] = x.block.map(obs.trip)
    require(linked.equals(x.sumo_id.notna()) and np.array_equal(np.sort(x.row),np.arange(len(x)))
            and int(obs.n.sum())==int(linked.sum()), "Row bijection")
    x.to_parquet(root/"ledger.parquet",index=False)
    for col in ("s","code","hour"):
        if col=="hour":
            x["hour"] = x.t//3600
        x.groupby([col,"reason"]).size().unstack(fill_value=0).to_csv(root/f"coverage_{col}.csv")
    with (root/files["route"]).open("x", encoding="utf-8") as f:
        f.write("<routes>\n")
        for kind,(cls,length,acc,dec,limit) in TYPES.items():
            f.write(f'  <vType id="{kind}" vClass="{cls}" length="{length}" accel="{acc}" decel="{dec}" '
                    f'maxSpeed="{limit}" minGap="2.5" tau="1.0"/>\n')
        for d,j,key,kind,lane,p,q,path in sorted(plans):
            f.write(f'  <vehicle id="{key}" type="{kind}" depart="{d}" departLane="{lane}" departPos="{p}" '
                    f'departSpeed="max" arrivalPos="{q}"><route edges="{" ".join(path)}"/></vehicle>\n')
        f.write("</routes>\n")
    write(root/"turns.json",[[*k,n] for k,n in sorted(turning.items())])
    write(root/"demand.json",dict(source=ref["input"], date=day, rows=len(x), vehicles=len(vtotal),
          explained=int(linked.sum()), groups=int(x.loc[linked,"group"].nunique()), counts=counts,
          planned=len(plans), unique_routes=len(pathbook), visits=size, edges=sorted(coverage),
          raw=x.reason.value_counts().to_dict(), types=Counter(p[3] for p in plans),
          fallback_rows=int(x.code.isin(["27","99"]).sum()), trips_per_vehicle=dist_stats(list(vtotal.values())),
          measures={k:dist_stats(v) for k,v in metrics.items()}))
    require(len(vtotal)==ref["summary"]["vehicles"], "Unresolved vehicle day")


def prepare(rev,day,network):
    def work(root):
        geo = read(network/"geometry.json")
        g = Graph(network/geo["final"]/"base.net.xml",geo)
        router = Router(g)
        write(root/"options.json", {a+"-"+b:v for (a,b),v in router.options.items()})
        x,obs,ref = observations(day,root)
        log("visits", stage=day, detail=len(obs))
        emit(day,root,g,x,obs,router,ref)
    return stage(A/rev/day/"demand",dict(date=day, streets=sha(network/"manifest.json"),
                 parquet=digest(LPR/(day.replace("_","-")+".parquet")),
                 implementation=sources("demand.py","topology.py")),work)


if __name__=="__main__":
    import re
    import sys
    from .batch import initialize,lock,preflight
    from .streets import geometry
    rev, = sys.argv[1:]
    require(re.fullmatch("R[0-9]+",rev),rev)
    with lock("controller") as fd, lock(FIRST):
        preflight()
        initialize()
        prepare(rev,FIRST,geometry(rev,fd))
