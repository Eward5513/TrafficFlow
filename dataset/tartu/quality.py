"""Whole-day SUMO 1.4 reconciliation. No extrapolation from clipped diagnostic runs."""
import argparse
import csv
import gzip
import hashlib
import itertools
import os
import re
import shutil
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read, sha
from .common import context, log, now, part, write_json
from .departures import read_input
from .entry import lane_pairs, select
from .network import distribution, passenger, paths, read_net
from .run_sumo import attempt_for, inputs, options
from .reversal import EXPECTED_CHANGES, REPAIRED, convert
from .scan import require
from .simulation import DAYS, HOT, filenames, locations, mutex, process, publish_dir, seal, verify

END = 86400
REASONS = {"Jam":"jam","Yield":"yield","Wrong Lane":"wrongLane","Collisions":"collision"}


def seconds(x):
    v = float(x)
    require(v.is_integer() and -1 <= v <= END,"Time "+x)
    return int(v)


def rows(path,tag):
    with (gzip.open(path,"rb") if path.suffix==".gz" else path.open("rb")) as f:
        parser = ET.iterparse(f,events=("start","end"))
        _, root = next(parser)
        for event,el in parser:
            if event=="end" and el.tag==tag:
                yield el
                root.clear()


def compress(src,dest):
    with src.open("rb") as f, gzip.GzipFile(dest,"xb",compresslevel=2,mtime=0) as g:
        shutil.copyfileobj(f,g,1024*1024)
    h = hashlib.sha256()
    size = 0
    with gzip.open(dest,"rb") as g:
        while chunk := g.read(1024*1024):
            h.update(chunk)
            size += len(chunk)
    require(h.hexdigest()==sha(src) and size==src.stat().st_size,"Gzip readback")
    return dict(bytes=dest.stat().st_size,sha256=sha(dest),xml_bytes=size,xml_sha256=h.hexdigest())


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
    require(len(run)==END and [seconds(x.get("time")) for x in rows(summary,"step")]==list(range(0,END,60)),
            "Summary steps")
    for key in ("inserted","running","waiting"):
        require(int(re.search(r"^ "+key.title()+r": (\d+)",text,re.M)[1])==last[key],"Console "+key)
    native = re.search(r"^Teleports: (\d+)(.*)$",text,re.M)
    reasons = Counter({REASONS[k]:int(v) for k,v in re.findall(r"([A-Z][A-Za-z ]*): (\d+)",native[2])}
                      if native else {})
    require((native and int(native[1])==total or not native and total==last["teleports"]==0) and
            reasons==Counter(e["reason"] for e in events),"Aggregate mismatch")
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
    return dict(**last,emergency=emergency,reasons=reasons,unique=unique,repeats=total-unique,
                outcomes=Counter(e["outcome"] for e in events),peak=peak,hours=curves),events,dep,arr,run


def topology(net, sites=None):
    edges,inner,lanes,lane_ids,_,_,turns,internal,info = read_net(net)
    allowed = {e for (e,i),(_,ok) in lanes.items() if ok and e in edges}
    pairs = set()
    links = defaultdict(set)
    for pair,choices in turns.items():
        a,b = pair
        for c in choices:
            for chain,ok in paths(c,(b,c["toLane"]),inner,lanes,lane_ids,internal):
                if ok:
                    require(edges[a]["to"]==edges[b]["from"],"Connection endpoints")
                    pairs.add(pair)
                    for via in chain[1:-1]:
                        links[via].add(pair)
    core = {k for k,e in edges.items() if {e["from"],e["to"]}&(HOT if sites is None else sites)}
    upstream = {a for a,b in pairs if b in core}-core
    require(len(core)==11 if sites is None else bool(core) and all(any(e["to"]==n for e in edges.values()) for n in sites),"Core identity")
    return allowed,pairs,lane_ids,links,core,upstream


def traffic(day,folder,stage,out,report,events,dep,arr,run,fcd):
    _,_,base = locations()
    batch = read(base/"batch.json")
    physical = batch.get("task")=="physical_rebuild"
    demand = base/"source" if physical else base/"demand"/day
    ids = read_input(demand,day)
    sites, excluded = None, set()
    if physical:
        variant = base/"variants"/report["revision"]
        summary = read(variant/"checks"/day/"result.json")
        sites = set(read(variant/"graph.json")["junctions"])
        for item in summary["excluded"]:
            require(ids.pop(item["id"])[0]==item["original"] and item["day"]==day,"Exclusion identity")
            excluded.add(item["id"])
        require(len(ids)==summary["counts"]["planned"] and len(ids)+len(excluded)==summary["original"],
                "Retained fleet")
    n = len(ids)
    require(n==report["loaded"]==report["inserted"]+report["waiting"],"Demand partition")
    allowed,pairs,lanes,links,core,upstream = topology(folder/"network/osm.net.xml", sites)
    trace = defaultdict(list)
    for e in events:
        trace[e["id"]].append(e)
        e["edge"] = lanes[e["lane"]][0]
    # MSVehicleTransfer::add removes a vehicle already on the destination
    # edge in the current step. Buffered arrivals are processed one step later.
    beyond = {e["id"] for e in events if e["outcome"]=="beyond" and
              (e["end"]!=e["start"] or e["resume"]!=e["edge"])}
    report["buffered_terminal"] = len(beyond)
    names = filenames(day)
    routes,plans = {},{}
    movement = Counter()
    seen_pairs = set()
    count_edges = 0
    hot = set()
    source = demand/names["route"]
    actual = folder/names["route"]
    same = sha(source)==sha(actual)
    repaired = report["revision"] in REPAIRED
    entry = lane_pairs(base/"variants/C3") if report["revision"] in {"C11","C12","C13"} else None
    if report["revision"]=="C13":
        from .strategy import roundabout
        types = []
        for _,element in ET.iterparse(actual):
            if element.tag=="vType":
                types.append(dict(element.attrib))
            element.clear()
        require(types==[dict(id="careful",vClass="passenger",lcAssertive="0.8")],"Roundabout type")
    policy = {}
    edits = 0
    orig = itertools.repeat(None) if same else (v for v in rows(source,"vehicle") if v.get("id") not in excluded)
    changed_od = 0
    last = -1
    with gzip.open(demand/names["plan"],"rt",encoding="utf-8") as f:
        estimates = (r for r in csv.DictReader(f) if r["sumo_id"] not in excluded)
        for el,row in zip(rows(actual,"vehicle"),estimates,strict=True):
            i = el.get("id")
            p = seconds(el.get("depart"))
            require(i in ids and i==row["sumo_id"] and p==int(row["planned"])>=last
                    and i not in routes and len(el)==1 and el[0].tag=="route","Plan mismatch")
            last = p
            if physical:
                ref = next(orig)
                require(ref.get("id")==i and ref.get("depart")==el.get("depart")
                        and el.get("departSpeed")==ref.get("departSpeed") and el.get("type")==ref.get("type"),
                        "Vehicle identity")
                before,after = ref[0].get("edges"),el[0].get("edges")
                edits += before!=after
                changed_od += (before.split()[0]!=after.split()[0] or before.split()[-1]!=after.split()[-1]
                               or ref.get("departPos")!=el.get("departPos") or ref.get("arrivalPos")!=el.get("arrivalPos"))
                if el.get("departLane")!="free":
                    policy[i] = el.get("departLane")
            elif not same:
                ref = next(orig)
                old = ref[0].attrib["edges"]
                new = convert(old) if repaired else old
                edits += old!=new
                if report["revision"]=="C13":
                    require(el.get("type")==("careful" if roundabout(new) else None),"Roundabout class")
                if entry:
                    ref.set("departLane",select(new.split(),entry))
                    if ref.get("departLane")!="free":
                        policy[i] = ref.get("departLane")
                require(ref.get("id")==i and el[0].attrib==dict(edges=new) and
                        all(el.get(k)==v for k,v in ref.attrib.items()),"Original route changed")
            plans[i] = p
            routes[i] = el[0].get("edges")
            seq = routes[i].split()
            require((physical or (seq[0]==row["first_edge"] and seq[-1]==row["last_edge"])) and
                    all(x in allowed for x in seq),"Edge/OD")
            count_edges += len(seq)
            seen_pairs.update(zip(seq,seq[1:]))
            if core.intersection(seq):
                hot.add(i)
                for j,a in enumerate(seq):
                    if a in core:
                        movement[" ".join(seq[max(j-1,0):j+2])] += 1
            report["hours"][p//3600]["planned"] += 1
    if physical:
        require(next(orig,None) is None and edits==summary["counts"]["route_changed"] and
                count_edges==summary["counts"]["events"] and set(plans)==set(ids),"New route totals")
        report.update(exclusions=summary["excluded"],changes=summary["counts"])
    else:
        require(edits==(EXPECTED_CHANGES.get(day[-2:],0) if repaired else 0),"Change audit")
        require(count_edges+2*edits==read(demand/"manifest.json")["stats"]["events"],"Route size")
    require(len(plans)==n and seen_pairs<=pairs,
            "Plan count or via permissions")
    write_json(stage/"movements.json",movement)
    dates = {}
    dist = defaultdict(list)
    tail = Counter()
    starts,ends = Counter(),Counter()
    for el in rows(stage/f"tripinfo_{day}.xml.gz","tripinfo"):
        i = el.get("id")
        d,a = seconds(el.get("depart")),seconds(el.get("arrival"))
        require(i in plans and i not in dates and d>=plans[i] and (a==-1 or a>=d)
                and seconds(el.get("departDelay"))==d-plans[i] and el.get("rerouteNo")=="0"
                and (el.get("vaporized")=="" or (el.get("vaporized")=="0" and a==-1)),
                "Trip "+str(i))
        # MSDevice_Tripinfo 1.4 writes "0" when the current edge is not the final one.
        if el.get("vaporized")=="0":
            tail["before_last_edge"] += 1
        dates[i] = d,a
        if i in policy and policy[i]!="allowed":
            require(lanes[el.get("departLane")][1]==policy[i],"Wrong insertion lane")
        starts[d] += 1
        report["hours"][d//3600]["departed"] += 1
        if a>=0:
            ends[a+int(i in beyond)] += 1
            report["hours"][a//3600]["arrived"] += 1
        else:
            tail["depart_last_900" if d>=END-900 else "earlier"] += 1
            tail["on_network_over_3600"] += END-d>3600
            tail["plan_over_3600"] += END-plans[i]>3600
        if physical:
            require(lanes[el.get("departLane")][0]==routes[i].split()[0],"Departure edge")
            dist["routeLength"].append(float(el.get("routeLength")))
        for key in ("departDelay","duration","waitingTime","timeLoss"):
            x = float(el.get(key))
            require(0<=x<=END,"Trip measure")
            dist[key].append(x)
            if i in hot:
                dist["core_"+key].append(x)
            if a>=0:
                dist["arrived_"+key].append(x)
            if x>600:
                tail[key+"_over_600"] += 1
    missing = sorted(ids.keys()-dates.keys())
    require(len(missing)==report["waiting"] and len(dates)==report["inserted"] and
            trace.keys()<=dates.keys() and sum(a>=0 for d,a in dates.values())==report["arrived"],
            "Trip balance")
    write_json(stage/"undeparted.json",dict(reason="SUMO 1.4 tripinfo only reports inserted vehicles",
               waiting=[dict(id=i,planned=plans[i],wait=END-plans[i]) for i in missing]))
    require(dep==list(itertools.accumulate(starts[t] for t in range(END))) and
            arr==list(itertools.accumulate(ends[t] for t in range(END))),"Per-second trip balance")
    expected = run.copy()
    for e in events:
        extra_step = e["outcome"]=="beyond" and e["id"] in beyond
        for t in range(e["start"],min(END,e["end"]+int(extra_step))):
            expected[t] -= 1
    target = Counter()
    if physical:
        # Compare observed exits only on unchanged external roads. Do not count
        # a removed seam as lost traffic or a change to the vehicle population.
        def unchanged(net):
            result = {}
            for _,e in ET.iterparse(net):
                if e.tag=="lane":
                    continue
                if e.tag=="edge" and not e.get("function"):
                    result[e.get("id")] = (e.get("from"),e.get("to"),tuple(
                        (l.get("shape"),l.get("speed"),l.get("length")) for l in e.findall("lane")))
                e.clear()
            return result
        old = unchanged(demand/"network/osm.net.xml")
        common = {x for x,k in unchanged(folder/"network/osm.net.xml").items() if k==old.get(x)}
        reference = Path(batch["origin"])/"fcd_data"/day/f"vehroute_{day}.xml"
        require(sha(reference)==read(demand/"release_files.json")[str(reference.relative_to(batch["origin"]))]["sha256"],
                "F2 exits")
        for el in rows(reference,"vehicle"):
            if el.get("id") not in excluded:
                target.update((x,int(t.split(".")[0])//3600) for x,t in
                              zip(el[0].get("edges").split(),el[0].get("exitTimes").split(),strict=True)
                              if x in common and not t.startswith("-"))
        report.update(reference="F2 common retained trips, identical lane geometry, speed, length and nodes",
                      comparable_edges=len(common))
    else:
        with gzip.open(demand/"reference.csv.gz","rt") as f:
            reader = csv.reader(f)
            next(reader)
            for edge,h,c in reader:
                target[edge,int(h)] = int(c)
    simulated = Counter()
    seen = set()
    special = Counter()
    # Persist a compact, date-local replay interface only for complete FCD runs.
    if fcd:
        if physical:
            with (stage/"lane_lengths.tsv").open("x") as lengths:
                for _,el in ET.iterparse(folder/"network/osm.net.xml"):
                    if el.tag=="lane":
                        lengths.write(el.get("id")+"\t"+el.get("length")+"\n")
                    el.clear()
        with (stage/"counts.txt").open("x") as f:
            f.writelines(f"{x}\n" for x in expected)
        with (stage/"lanes.tsv").open("x") as f:
            for lane,(edge,_) in sorted(lanes.items()):
                f.write("\t".join([lane,edge]+[a+" "+b for a,b in sorted(links.get(lane,()))])+"\n")
    with (stage/"life.tsv").open("x") as f:
        for el in rows(stage/f"vehroute_{day}.xml.gz","vehicle"):
            i = el.get("id")
            d,a = dates[i]
            require(i not in seen and len(el)==1 and el[0].tag=="route" and
                    seconds(el.get("depart"))==d and seconds(el.get("arrival","-1"))==a+int(i in beyond),
                    "Vehroute identity "+i)
            seen.add(i)
            actual_edges = el[0].get("edges","").strip()
            require(routes[i]==actual_edges if a>=0 else (" "+routes[i]+" ").startswith(" "+actual_edges+" ")
                    or not actual_edges,"Unexpected diversion "+i)
            seq = actual_edges.split()
            exits = el[0].get("exitTimes","").split()
            require(len(seq)==len(exits),"Exit count "+i)
            stamps = [int(x.partition(".")[0]) for x in exits]
            require(all(x.endswith(".00") for x in exits) and
                    (not stamps or min(stamps)>=-1 and max(stamps)<END),"Exit time")
            if -1 in stamps:
                special["unobserved_exits"] += stamps.count(-1)
            simulated.update((e,t//3600) for e,t in zip(seq,stamps) if t>=0 and (not physical or e in common))
            if a==-1:
                special["prefix_only"] += 1
            for event in trace.get(i,[]):
                lane = event["lane"]
                edge = event["edge"]
                itinerary = routes[i].split()
                possible = [(j,src,dst) for j,(src,dst) in enumerate(zip(itinerary,itinerary[1:]+[""]))
                            if src==edge or (src,dst) in links.get(lane,())]
                require(possible,"Event off route "+str(event))
                j,src,dst = min(possible,key=lambda x:abs((stamps[x[0]] if x[0]<len(stamps) else END)-event["start"]))
                event.update(approach=src,downstream=dst,ordinal=j,candidates=len(possible),depart=d)
            fields = [i,str(d),str(a),",".join(f"{e['start']}-{e['end']}" for e in trace.get(i,())) or "-"]
            if fcd:
                fields.extend((routes[i]," ".join(map(str,stamps))))
            f.write("\t".join(fields)+"\n")
    require(seen==dates.keys(),"Missing vehroute")
    write_json(stage/"events.json",events)
    zones = defaultdict(Counter)
    for key in sorted(target.keys()|simulated.keys()):
        edge,h = key
        for z in ("all","core" if edge in core else "upstream" if edge in upstream else "other"):
            zones[z]["absolute"] += abs(simulated[key]-target[key])
            zones[z]["reference"] += target[key]
            zones[z]["observed"] += simulated[key]
        for k,x in (("original",target[key]),("simulation",simulated[key])):
            report["hours"][h][k] += x
    for metrics in zones.values():
        if metrics["reference"]:
            metrics["relative"] = metrics["absolute"]/metrics["reference"]
    if physical:
        require(zones["all"]["reference"]==sum(target.values())>0 and
                zones["all"]["observed"]==sum(simulated.values())>0,"F2 comparison")
        with gzip.open(stage/"sections.csv.gz","xt") as f:
            w = csv.writer(f)
            w.writerow(["edge","hour","F2","new"])
            for x,h in sorted(target.keys()|simulated.keys()):
                w.writerow([x,h,target[x,h],simulated[x,h]])
    else:
        require(zones["all"]["reference"]==count_edges+2*edits,"Reference sum")
    report.update(planned=n,unchanged_routes=n-edits,changed_OD=changed_od,diversions=0 if physical else edits,other_terminations=0,
                  entry_policies=Counter(policy.values()),
                  identical_route_xml=same,events_input=count_edges,turn_pairs=len(seen_pairs),
                  hot_routes=len(hot),per_10k=10000*report["teleports"]/report["inserted"],
                  per_10k_planned=10000*report["teleports"]/n,distributions={k:distribution(v) for k,v in dist.items()},
                  day_end=tail,exit_flags=special,zones=zones,
                  peak_hours={k:max(range(24),key=lambda h:report["hours"][h][k]) for k in
                              ("planned","departed","arrived","running_seconds","original","simulation")},
                  unmatched_id=0,per_second_verified=END,expected_fcd=sum(expected),
                  top_lanes=Counter(e["lane"] for e in events).most_common(20))


def check(name,day):
    _,_,base = locations()
    with mutex("qc_"+name+"_"+day):
        folder = attempt_for(base,name,day)
        require(folder is not None,"No run receipt")
        req = read(folder/"request.json")
        key = req["identity"]
        exit_info = read(folder/"exit.json")
        stage_id = sha(folder/"manifest.json")
        target = base/"quality"/name/day
        if target.exists():
            require(verify(target)["run_sha256"]==stage_id,"Run changed")
            return read(target/"quality.json")["teleports"]
        stage = part(target)
        stage.mkdir(parents=True)
        info = dict(**context(),attempt=str(folder),worker=process(os.getpid()),run_sha256=stage_id)
        write_json(stage/"check.json",info)
        try:
            require(verify(folder)["identity"]==key and exit_info["exit_code"]==0 and
                    exit_info["last_step"]==END-1,"Run identity")
            net,route = inputs(base,key["revision"],day)
            cfg = folder/"fcd_configs"/(day+".sumocfg")
            opts = options(day,key["fcd"])
            demand = base/"demand"/day
            if read(base/"batch.json").get("task")=="physical_rebuild":
                demand = base/"variants"/key["revision"]
                opts["routing"] = {"device.rerouting.probability":"0"}
                require(key["execution"]==req["code"] and key["sumo"]==read(base/"batch.json")["tools"]["sumo"],
                        "Rebuild execution drift")
            require(key["day"]==day and key["name"]==name and key["options"]==opts and
                    sha(net)==key["network"]==sha(folder/"network/osm.net.xml") and
                    sha(route)==key["route"]==sha(folder/filenames(day)["route"]) and
                    sha(demand/"manifest.json")==key["demand"] and
                    sha(cfg)==req["config_sha256"] and req["cwd"]==str(folder) and
                    req["command"]==[read(base/"batch.json")["tools"]["sumo"]["path"],"-c",str(cfg)],
                    "Run input drift")
            require({e.tag:e.get("value") for e in ET.parse(cfg).iter() if "value" in e.attrib}==
                    {k:v for group in opts.values() for k,v in group.items()},"Effective settings")
            out = folder/"fcd_data"/day
            report,events,dep,arr,run = stats(out,stage,day)
            report.update(name=name,day=day,revision=key["revision"],config_sha256=sha(cfg),
                          code=req["code"],inputs=key,exit=exit_info,statistics_end=END,
                          compressed={})
            for label in ("tripinfo","vehroute"):
                xml = f"{label}_{day}.xml"
                report["compressed"][label] = compress(out/xml,stage/(xml+".gz"))
            traffic(day,folder,stage,out,report,events,dep,arr,run,key["fcd"])
            write_json(stage/"quality.json",report)
            seal(stage,run_sha256=stage_id,execution_code=info["code"])
            publish_dir(stage,target)
            return report["teleports"]
        except Exception:
            if stage.exists():
                write_json(stage/"failure.json",dict(error=traceback.format_exc(),time=now()))
            raise


def run(args):
    _,_,root = locations()
    name = result_component(args.name)
    with mutex("checks_"+name), ProcessPoolExecutor(max_workers=args.workers) as pool:
        journal = root/"progress.jsonl"
        log(journal,stage="checking",name=name,dates=args.days,controller=process(os.getpid()),code=context()["code"])
        jobs = {day:pool.submit(check,name,day) for day in args.days}
        failed = []
        for day,job in jobs.items():
            try:
                log(journal,stage="verified_statistics",name=name,day=day,teleports=job.result())
            except Exception as exc:
                log(journal,stage="qc_error",name=name,day=day,error=str(exc)[:240])
                failed.append(day)
        require(not failed,"Review checks "+str(failed))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--days",nargs="+",choices=DAYS,default=DAYS)
    parser.add_argument("--workers",type=int,default=10)
    run(parser.parse_args())
