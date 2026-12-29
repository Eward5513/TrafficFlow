"""Reconcile SUMO 1.4 logs, the source ledger and complete vehicle histories."""
import csv
import gzip
import hashlib
import itertools
import math
import re
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from .batch import A, A0, FIRST, NET, log, read, require, sha, sources, stage, write
from .demand import TYPES, dist_stats, names
from .refine import rows
from .topology import Graph

# Console and transfer accounting adapted from dataset/tartu/quality.py.
END = 86400
REASONS = {"Jam":"jam","Yield":"yield","Wrong Lane":"wrongLane","Collisions":"collision"}


def seconds(x):
    v = float(x)
    require(v.is_integer() and -1 <= v <= END,"Time "+x)
    return int(v)


def parse_log(text):
    require("Error:" not in text and "started with time: 0.00" in text and
            text.count("Simulation ended at time: 86400.00\n")==1 and
            "The final simulation step has been reached." in text,"Bad SUMO exit")
    events, active = [], {}
    for line in text.splitlines():
        if line.startswith("Warning: Teleporting vehicle"):
            key = line.split("'")[1]
            require(key not in active,"Overlapping teleport")
            why = "collision" if "collision with" in line else line.split("(")[1].split(")")[0]
            r = re.search(r"lane='([^']+)'.*time=([\d]+\.\d+)",line)
            at = seconds(r[2])
            event = dict(id=key,lane=r[1],start=at,hour=at//3600,reason=why.replace("wrong lane","wrongLane"),
                         end=END,outcome="pending")
            events.append(event)
            active[key] = event
        if "ends teleporting" in line or "teleports beyond arrival edge" in line:
            key,edge = line.split("'")[1:4:2]
            event = active.pop(key)
            event.update(end=seconds(line.split("time ")[-1].rstrip(".")),resume=edge,
                         outcome="beyond" if "beyond" in line else "resumed")
            require(event["end"]>=event["start"],"Negative teleport gap")
    return events


def stats(out,dest,day):
    text = (out/"console.log").read_text()
    events = parse_log(text)
    starts = Counter(e["start"] for e in events)
    summary = dest/f"summary_{day}.xml.gz"
    dep,arr,run = [],[],[]
    curves = [Counter() for _ in range(24)]
    peak = Counter()
    total = 0
    with gzip.GzipFile(summary,"xb",mtime=0) as f:
        f.write(b'<summary source="SUMO-1.4.0-native-step-subsample" period="60">\n')
        for el in rows(out/f"summary_full_{day}.xml","step"):
            i = len(run)
            require(seconds(el.get("time"))==i,"Missing step")
            total += starts[i]
            last = {key:int(el.get(key)) for key in
                    "loaded inserted running waiting ended arrived collisions teleports halting".split()}
            require(last["teleports"]==total and last["ended"]==last["arrived"] and
                    last["inserted"]==last["arrived"]+last["running"],"Step balance "+str(i))
            dep.append(last["inserted"])
            arr.append(last["arrived"])
            run.append(last["running"])
            for k in ("running","waiting","halting"):
                curves[i//3600][k+"_seconds"] += last[k]
                peak[k] = max(peak[k],last[k])
            if i%60==0:
                f.write(ET.tostring(el))
        f.write(b"</summary>\n")
    require(len(run)==END and [seconds(x.get("time")) for x in summary_rows(summary)]==list(range(0,END,60)),
            "Summary steps")
    for key in ("inserted","running","waiting"):
        require(int(re.search(r"^ "+key.title()+r": (\d+)",text,re.M)[1])==last[key],"Console "+key)
    native = re.search(r"^Teleports: (\d+)(.*)$",text,re.M)
    reasons = Counter({REASONS[k]:int(v) for k,v in re.findall(r"([A-Z][A-Za-z ]*): (\d+)",native[2])}
                      if native else {})
    require((native and int(native[1])==total or not native and total==last["teleports"]==0) and
            reasons==Counter(e["reason"] for e in events) and
            last["collisions"]==reasons["collision"],"Aggregate mismatch")
    stops = re.search(r"^Emergency Stops: (\d+)",text,re.M)
    emergency = int(stops[1]) if stops else 0
    require(emergency==text.count("performs emergency stop "),"Emergency log")
    # SUMO 1.4 has no --statistic-output. Only emit measured fields and identify the source.
    doc = ET.Element("statistics",source="SUMO 1.4.0 console + native summary",end="86400.00")
    ET.SubElement(doc,"performance",begin="0.00",end="86400.00")
    ET.SubElement(doc,"vehicles",**{k:str(last[k]) for k in "loaded inserted running waiting arrived".split()})
    ET.SubElement(doc,"teleports",total=str(total),**{k:str(reasons[k]) for k in REASONS.values()})
    ET.SubElement(doc,"safety",collisions=str(last["collisions"]),emergencyStops=str(emergency))
    path = dest/f"statistics_{day}.xml.gz"
    with gzip.GzipFile(path,"xb",mtime=0) as g:
        g.write(ET.tostring(doc,encoding="utf-8",xml_declaration=True))
    with gzip.open(path) as g:
        obj = ET.parse(g).getroot()
    require(obj.get("end")=="86400.00" and int(obj.find("teleports").get("total"))==total,"Statistics")
    last["teleports"] = int(obj.find("teleports").get("total"))
    unique = len({e["id"] for e in events})
    return dict(**last,emergency=emergency,braking=text.count("performs emergency braking "),
                rate=10000*total/last["inserted"],reasons=reasons,unique=unique,repeats=total-unique,
                outcomes=Counter(e["outcome"] for e in events),peak=peak,hours=curves),events,dep,arr,run


def summary_rows(path):
    with gzip.open(path) as f:
        yield from ET.parse(f).getroot().findall("step")


def catalog(g, root):
    with (root/"lanes.tsv").open("x") as f, (root/"geometry.tsv").open("x") as geo:
        for e in g.tree.findall("edge"):
            for lane in e.findall("lane"):
                key = lane.get("id")
                edge,length,_ = g.lanes[key]
                f.write("\t".join([key,edge]+[a+" "+b for a,b in g.via.get(key,[])])+"\n")
                shape, prev, metres = [], None, 0
                for p in lane.get("shape").split():
                    point = tuple(map(float,p.split(",")))
                    if point==prev:
                        continue
                    if prev:
                        metres += math.dist(prev,point)
                    shape.extend([*point,metres])
                    prev = point
                geo.write("\t".join(map(str,[key,length,*shape]))+"\n")


def plans(day, demand, run, g, root):
    files = names(day)
    m = read(demand/"demand.json")
    ref = read(A0/"days"/(day.replace("_","-")+".json"))
    require(m["source"]==ref["input"] and m["date"]==day and m["rows"]==ref["summary"]["rows"],day)
    x = pd.read_parquet(demand/"ledger.parquet")
    v = pd.read_parquet(demand/"visits.parquet")
    groups = pd.read_parquet(demand/"groups.parquet")
    n = m["planned"]
    require(len(x)==m["rows"] and np.array_equal(np.sort(x.row),np.arange(len(x)))
            and x.s.value_counts().to_dict()==ref["sites"] and x.reason.value_counts().to_dict()==m["raw"]
            and x.group.nunique()==m["vehicles"]==ref["summary"]["vehicles"]==len(groups)
            and groups.vehicle_id.nunique()==len(groups) and groups.group.is_unique,"Ledger coverage")
    chosen = x[x.block>=0]
    require(len(chosen)==m["explained"] and chosen.group.nunique()==m["groups"] and
            chosen.sumo_id.nunique()==n and len(v)==m["visits"] and
            np.array_equal(v.block,np.arange(len(v))) and np.array_equal(np.bincount(chosen.block),v.n)
            and x[x.block<0].sumo_id.isna().all(),"Visit counts")
    for a,b in (("trip","sumo_id"),("group","group"),("s","s")):
        require(np.array_equal(v[a].to_numpy()[chosen.block],chosen[b]),"Block mapping "+a)
    gap = x.assign(unlinked=x.block<0,hour=x.t//3600)
    gap.groupby(["s","code","hour"]).unlinked.agg(["size","sum"]).to_csv(root/"gaps.csv")
    ids = pd.read_csv(demand/files["ids"],dtype=str)
    p = pd.read_csv(demand/"plan.csv.gz",dtype={"sumo_id":str})
    require(len(p)==n==len(ids) and ids.sumo_id.is_unique and ids.sumo_id.equals(p.sumo_id)
            and ids.date.eq(day).all() and (ids.vehicle_day==day+"g"+p.group.astype(str)).all()
            and (ids.trip.astype(int)==p.groupby("group").cumcount()+1).all()
            and (p.planned==p["first"]-p.lead).all() and p.planned.between(0,86399).all()
            and np.array_equal(p.block_start,np.r_[0,p.block_end[:-1].values+1])
            and p.block_end.iloc[-1]==len(v)-1,"Frozen plan")
    owner = np.repeat(p.sumo_id.values,(p.block_end-p.block_start+1).to_numpy())
    require(np.array_equal(owner,v.trip) and np.array_equal(v["group"],p["group"].values[
            np.repeat(np.arange(len(p)),(p.block_end-p.block_start+1).to_numpy())]),"Trip partition")
    if day==FIRST:
        check = read(demand/"diagnostic.json")
        require(check["total"]==106055 and check["ordered_occurrences"]==6524,"March 6 observations")
    plan = dict(zip(ids.sumo_id,zip(p.planned,ids.type)))
    del x, chosen, v, p, ids, gap
    path = run/files["route"]
    require(sha(path)==sha(demand/files["route"]),"Simulated input")
    types = {e.get("id"):e.attrib for e in rows(path,"vType")}
    require(set(types)==set(TYPES),"Vehicle classes")
    previous, routes, used = -1, {}, set()
    for e in rows(path,"vehicle"):
        k,d,lane = e.get("id"),seconds(e.get("depart")),e.get("departLane")
        require(k not in routes and plan[k]==(d,e.get("type")) and previous<=d and len(e)==1
                and e[0].tag=="route" and e.get("departSpeed")=="max","Route identity "+k)
        previous = d
        edges = e[0].attrib["edges"]
        seq = tuple(edges.split())
        start,end = float(e.get("departPos")),float(e.get("arrivalPos"))
        g.route_check(seq,lane,start,end)
        used.update(seq)
        routes[k] = (edges,lane,start,end)
    require(routes.keys()==plan.keys() and sorted(used)==m["edges"],"Plan inventory")
    return m,plan,routes,types


def trips(out, day, g, plan, routes, result, events, dep, arr, run, root, dest):
    trace = defaultdict(list)
    for event in events:
        trace[event["id"]].append(event)
        event["edge"] = g.lanes[event["lane"]][0]
    beyond = {e["id"] for e in events if e["outcome"]=="beyond" and
              (e["end"]!=e["start"] or e["resume"]!=e["edge"])}
    dates, starts, ends, tail = {}, Counter(), Counter(), Counter()
    cols = ("departDelay","duration","waitingTime","timeLoss","routeLength")
    with gzip.open(root/"times.csv.gz","xt",compresslevel=2) as f:
        table = csv.writer(f)
        table.writerow(["trip","planned","depart","arrival","lane",*cols])
        for el in rows(out/f"tripinfo_{day}.xml","tripinfo"):
            k = el.get("id")
            d,a = seconds(el.get("depart")),seconds(el.get("arrival"))
            requested,kind = plan[k]
            edges,policy,start,end = routes[k]
            lane = el.get("departLane")
            require(k not in dates and requested<=d<END and (a==-1 or d<=a<END)
                    and seconds(el.get("departDelay"))==d-requested and el.get("rerouteNo")=="0"
                    and (el.get("vaporized")=="" or (el.get("vaporized")=="0" and a==-1))
                    and el.get("vType")==kind and g.lanes[lane][0]==edges.partition(" ")[0]
                    and (policy=="free" or lane.endswith("_"+policy))
                    and abs(float(el.get("departPos"))-start)<.011,"Trip "+k+" "+str(el.attrib))
            dates[k] = d,a
            starts[d] += 1
            result["hours"][d//3600]["departed"] += 1
            if a>=0:
                ends[a+int(k in beyond)] += 1
                result["hours"][a//3600]["arrived"] += 1
            else:
                tail["unfinished"] += 1
                tail["unfinished_over_hour"] += END-d>3600
            values = [float(el.get(c)) for c in cols]
            require(all(math.isfinite(x) and x>=0 for x in values),"Trip measures "+k)
            table.writerow([k,requested,d,a,lane,*values])
    missing = sorted(plan.keys()-dates.keys())
    write(dest/"undeparted.json",dict(source="input minus native tripinfo",
        waiting=[dict(id=k,planned=plan[k][0],delay=END-plan[k][0]) for k in missing]))
    require(len(plan)==result["loaded"]==len(dates)+len(missing) and len(missing)==result["waiting"]
            and len(dates)==result["inserted"] and trace.keys()<=dates.keys()
            and sum(a>=0 for d,a in dates.values())==result["arrived"],"Daily balance")
    require(dep==list(itertools.accumulate(starts[t] for t in range(END))) and
            arr==list(itertools.accumulate(ends[t] for t in range(END))),"Per-second trip balance")
    expected = run.copy()
    for event in events:
        buffered = event["outcome"]=="beyond" and event["id"] in beyond
        for t in range(event["start"],min(END,event["end"]+int(buffered))):
            expected[t] -= 1
    (root/"counts.txt").write_text("".join(str(x)+"\n" for x in expected))
    result.update(in_buffer=result["running"]-expected[-1],on_road=expected[-1],expected=sum(expected),
                  buffered_terminal=len(beyond),tail=tail)
    times = pd.read_csv(root/"times.csv.gz")
    result["metrics"] = {c:dist_stats(times[c]) for c in cols}
    result["complete"] = {c:dist_stats(times.loc[times.arrival>=0,c]) for c in cols}
    for c in cols[:-1]:
        tail[c+"_over_600"] = int((times[c]>600).sum())
    return dates,trace,beyond


def histories(out, day, g, plan, routes, dates, trace, beyond, root, result):
    seen = set()
    special = Counter()
    with (root/"life.tsv").open("x") as f, gzip.open(root/"exits.csv.gz","xt",compresslevel=2) as raw:
        table = csv.writer(raw)
        table.writerow(["trip","ordinal","entry","s","sim","virtual"])
        for el in rows(out/f"vehroute_{day}.xml","vehicle"):
            k = el.get("id")
            d,a = dates[k]
            require(k not in seen and len(el)==1 and el[0].tag=="route" and
                    seconds(el.get("depart"))==d and seconds(el.get("arrival","-1"))==a+int(k in beyond)
                    and el.get("type")==plan[k][1],"Vehroute identity "+k)
            seen.add(k)
            actual = el[0].get("edges","").strip()
            route = routes[k][0]
            require(route==actual if a>=0 else (" "+route+" ").startswith(" "+actual+" ") or not actual,
                    "Unexpected diversion "+k)
            exits = el[0].get("exitTimes","").split()
            stamps = [seconds(x) for x in exits]
            itinerary = route.split()
            printed = len(actual.split())
            n = len(stamps)
            if printed!=n:
                # SUMO 1.4 stops the unfinished edge list at the *first*
                # occurrence of the current edge, even on a later circuit.
                # Require the exact repeated edge and both prefix indices.
                require(a<0 and printed<n<len(itinerary) and
                        itinerary.index(itinerary[n])==printed and
                        itinerary[:printed]==actual.split(),"Repeated prefix "+k)
                special["unfinished_repeated_edge"] += 1
            require(all(t==-1 or d<=t<END for t in stamps),"Exit times "+k)
            verified = [x for x in stamps if x>=0]
            require(verified==sorted(verified),"Exit order "+k)
            special["unobserved_exits"] += stamps.count(-1)
            special["prefix_only"] += a==-1
            for event in trace.get(k,()):
                lane,edge = event["lane"],event["edge"]
                possible = [(j,src,dst) for j,(src,dst) in enumerate(zip(itinerary,itinerary[1:]+[""]))
                            if src==edge or (src,dst) in g.via.get(lane,())]
                require(possible,"Event off route "+str(event))
                j,src,dst = min(possible,key=lambda x:abs((stamps[x[0]] if x[0]<len(stamps) else END)-event["start"]))
                event.update(approach=src,downstream=dst,ordinal=j,candidates=len(possible),depart=d)
            for i,(edge,t) in enumerate(zip(itinerary,stamps)):
                if edge in g.owner and i+1<len(itinerary) and t>=0:
                    virtual = any(ev["ordinal"]==i or ev["start"]<=t<ev["end"] for ev in trace.get(k,()))
                    table.writerow([k,i,edge,g.owner[edge],t,int(virtual)])
            fields = [k,plan[k][1],str(d),str(a),
                      ",".join(f"{e['start']}-{e['end']}" for e in trace.get(k,())) or "-",
                      route," ".join(map(str,stamps))]
            f.write("\t".join(fields)+"\n")
    require(seen==dates.keys(),"Missing vehroute")
    result["exit_times"] = special


def reconcile(rev,day,streets,demand,run):
    impl = sources("reconcile.py","topology.py","demand.py","refine.py")
    identity = dict(run=sha(run/"manifest.json"),streets=sha(streets/"manifest.json"),
                    demand=sha(demand/"manifest.json"),implementation=impl)
    def work(root):
        out = run/"fcd_data"/day
        dest = root/"files"
        dest.mkdir()
        result,events,dep,arr,counts = stats(out,dest,day)
        g = Graph(run/NET,read(streets/"geometry.json"),True)
        catalog(g,root)
        m,plan,routes,types = plans(day,demand,run,g,root)
        log("routes",stage=rev+"/"+day,detail=len(routes))
        dates,trace,beyond = trips(out,day,g,plan,routes,result,events,dep,arr,counts,root,dest)
        histories(out,day,g,plan,routes,dates,trace,beyond,root,result)
        write(dest/"events.json",events)
        result.update(date=day,revision=rev,network=sha(run/NET),used=len(m["edges"]),classes=types,
                      run=read(run/"request.json"),details=identity,planned=m["planned"],unexplained=0,reroutes=0)
        write(dest/"day_result.json",result)
    key = hashlib.sha256("".join(impl.values()).encode()).hexdigest()[:16]
    return stage(A/rev/day/(run.parent.name+"_balance")/key/
                 identity["run"][:12],identity,work)
