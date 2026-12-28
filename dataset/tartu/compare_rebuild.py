"""Match actual trip IDs and unchanged cross-sections; use exact FCD lane observations."""
import csv
import gzip
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiment_archive import read, sha
from .common import part, write_json
from .diagnose import diagnose
from .quality import rows
from .run_sumo import attempt_for
from .scan import require
from .simplify_source import roots
from .simulation import DAYS, filenames, publish_dir, seal, verify

MEASURES = ["departDelay","duration","waitingTime","timeLoss","routeLength"]
SHIFT = ["start_m","end_m","delta_m","delta_s"]
COUNTS = ["planned","loaded","inserted","arrived","running","waiting","teleports","collisions",
          "emergency","unique","repeats","changed_OD","buffered_terminal","other_terminations"]


def summarize(values, keys):
    require(np.isfinite(values).all(),"Nonfinite measures")
    return {k:dict(n=len(values),**dict(zip(["min","median","p95","p99","max"],
                 np.percentile(values[:,i],[0,50,95,99,100]).tolist())),mean=float(values[:,i].mean()))
            for i,k in enumerate(keys)}


def lane_totals(file, n, approaches=()):
    seen,stops = set(),[]
    watched = {}
    total = 0
    with file.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            total += int(r["records"])
            if r["lane"] in approaches:
                watched[r["lane"]] = {key:int(r[key]) for key in ("records","halted","longest")}
            if int(r["records"]) and not r["edge"].startswith(":"):
                seen.add(r["edge"])
            if int(r["longest"]):
                stops.append((int(r["longest"]),r["edge"],r["lane"],r["vehicle"],int(r["end"]),r["next"]))
    require(total==n and set(watched)==set(approaches),"Observation balance")
    return sorted(seen),sorted(stops,reverse=True)[:30],watched


def daily(task):
    root, stage, name, day = task
    old = roots()[2]
    run = attempt_for(root,name,day)
    quality = root/"quality"/name/day
    frames = root/"frames"/name/day
    q = read(quality/"quality.json")
    frame = read(frames/"result.json")
    counts = frame["counts"]
    candidate = root/"variants"/q["revision"]
    check = candidate/"checks"/day
    source = read(check/"result.json")
    expected = source["counts"]["planned"]
    old_day = old/"fcd_data"/day
    old_stats = read(old_day/"quality.json")
    old_frames = read(old_day/"day_result.json")["counts"]
    require(q["inputs"]==frame["inputs"]==read(run/"request.json")["identity"] and frame["verified"]
            and counts["errors"]==counts["unexpected_time"]==counts["off_path"]==0 and counts["frames"]==86400
            and counts["unique"]==q["planned"]==q["inserted"]==expected==q["arrived"]+q["running"]
            and q["waiting"]==q["other_terminations"]==q["outcomes"].get("pending",0)==0,
            "Fleet/QC "+day)
    removed = {item["id"] for item in source["excluded"]}
    def records(path):
        result = {}
        for el in rows(path/f"tripinfo_{day}.xml","tripinfo"):
            i = el.get("id")
            require(i not in result, "Duplicate tripinfo")
            result[i] = tuple(float(el.get(k)) for k in MEASURES)
        return result
    before = records(old_day)
    after = records(run/"fcd_data"/day)
    require(after.keys()==before.keys()-removed and len(before)==source["original"], "Matched population")
    ids = sorted(after)
    x = np.array([before[i] for i in ids])
    y = np.array([after[i] for i in ids])
    with gzip.open(check/"differences.csv.gz","rt") as f:
        mapping = {r[0]:r[1:] for r in list(csv.reader(f))[1:]}
    require(after.keys()==mapping.keys(),"Difference coverage")
    offsets = np.array([mapping[i] for i in ids],dtype=np.float64)
    tail = np.max(np.abs(offsets)/[40,40,200,20],axis=1)>1
    large = {ids[i]:offsets[i].tolist() for i in np.flatnonzero(tail)}
    # Every large change must have the exact retained corridor in both directions.
    physical = root/"physical"/q["revision"]
    work = read(physical/"work.json")
    last = physical/read(physical/"history.json")[-1]["folder"]
    warnings = re.findall(r"Lane '([^']+)' is not connected from any incoming edge",
                          (last/"netconvert.log").read_text())
    watched = {lane.rsplit("_",1)[0] for lane in warnings}
    lengths = {}
    with (quality/"lane_lengths.tsv").open() as f:
        for line in f:
            k,v = line.split()
            if k.rsplit("_",1)[0] in watched:
                lengths[k] = float(v)
    require(set(warnings)<=lengths.keys(),"Warning lane identifiers")
    changes,starts,ends,previous = Counter(), Counter(), Counter(), set()
    short = set(read(root/"source/input_lengths.json")["short"])
    gone = set(work["deleted"])
    translate = {x:k for k,g in work["chains"].items() for x in g} | work["parallel"]
    with gzip.open(stage/(day+"_outliers.csv.gz"),"xt") as out:
        writer = csv.writer(out)
        writer.writerow(["id",*SHIFT,"old_first","old_last","first","last","removed","merged"])
        checked = 0
        rel = filenames(day)["route"]
        src = (v for v in rows(root/"source"/rel,"vehicle") if v.get("id") not in removed)
        for v,u in zip(src,rows(run/rel,"vehicle"),strict=True):
            i = v.get("id")
            require(i==u.get("id") and v.get("depart")==u.get("depart"),"Changed plan")
            old_seq,new_seq = v[0].get("edges").split(),u[0].get("edges").split()
            previous.update(old_seq)
            first,last_id = old_seq[0]!=new_seq[0],old_seq[-1]!=new_seq[-1]
            p = first or u.get("departPos")!=v.get("departPos")
            r = last_id or u.get("arrivalPos")!=v.get("arrivalPos")
            changes.update(dict(start_id=first,end_id=last_id,either_id=first or last_id,origin=p,destination=r,
                                changed_OD=p or r,short_trip=not short.isdisjoint(old_seq),
                                one_edge=len(new_seq)==1,old_lane_revised=v.get("departLane")!="free"
                                and v.get("departLane")!=u.get("departLane")))
            if p:
                starts[old_seq[0]+" "+new_seq[0]] += 1
            if r:
                ends[old_seq[-1]+" "+new_seq[-1]] += 1
            retained = []
            for e in old_seq:
                if e in gone:
                    continue
                road = translate.get(e,e)
                if not retained or retained[-1]!=road:
                    retained.append(road)
            require(retained==new_seq,"Abnormal detour "+i)
            if i not in large:
                continue
            writer.writerow([i,*large[i],old_seq[0],old_seq[-1],new_seq[0],new_seq[-1],
                             " ".join(k for k in old_seq if k in gone)," ".join(k for k in old_seq if k in translate)])
            checked += 1
        require(checked==len(large),"Outlier coverage")
    require(changes["changed_OD"]==q["changed_OD"] and
            all(changes[k]==source["counts"][k] for k in ("origin","destination")), "Endpoint audit")
    used,stops,channels = lane_totals(frames/"lanes.tsv",counts["records"],lengths)
    prior,old_stops,_ = lane_totals(root/"reference"/day/"lanes.tsv",old_frames["records"])
    previous.update(e["edge"] for e in source["excluded"])
    write_json(stage/(day+"_endpoints.json"),dict(counts=changes,starts=starts,ends=ends,
               approach_warnings=warnings,lengths=lengths,lanes=channels))
    curves = []
    for i,(a,b) in enumerate(zip(old_stats["hours"],q["hours"],strict=True)):
        curves.append(dict(day=day,hour=i,**{prefix+k:r.get(k,0) for prefix,r in [("F2_",a),("new_",b)]
                            for k in ("planned","departed","arrived","running_seconds","waiting_seconds","halting_seconds")},
                           F2_common_exits=b["original"],new_common_exits=b["simulation"]))
    require(not old_stats["outcomes"].get("beyond",0),"Inspect F2 buffered arrivals")
    old_stats.setdefault("buffered_terminal",0)
    metrics = dict(day=day,F2={k:old_stats[k] for k in COUNTS},current={k:q[k] for k in COUNTS},
                   per_10k=q["per_10k"],frames=counts,changes=source["counts"],excluded=source["excluded"],
                   endpoints=changes,source_roads=sorted(previous),
                   matched_F2=summarize(x,MEASURES),measures=summarize(y,MEASURES),delta=summarize(y-x,MEASURES),
                   shifts=summarize(abs(offsets),SHIFT),checked_outliers=checked,peak=q["peak"],tail=q["day_end"],
                   comparable=q["zones"],hours=curves,observed=used,previous=prior,route_edges=source["used"],
                   longest_stops=stops,F2_longest_stops=old_stops,wait_over_600=int((y[:,2]>600).sum()),
                   extreme={k:ids[int(np.argmax(y[:,i]))] for i,k in enumerate(MEASURES)})
    write_json(stage/(day+".json"),metrics)
    return metrics,x,y,offsets


def compare(root,name):
    target = root/"comparison"/name
    if target.exists():
        verify(target)
        return
    diagnose(root)
    stage = part(target)
    stage.mkdir(parents=True)
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(daily,[(root,stage,name,d) for d in DAYS]))
    days = [q[0] for q in results]
    x,y,offsets = [np.concatenate([q[i] for q in results]) for i in (1,2,3)]
    sums = {}
    for key in ["F2","current","changes","frames","endpoints"]:
        sums[key] = {k:sum(q[key].get(k,0) for q in days)
                     for k in sorted(set.union(*(set(q[key]) for q in days)))
                     if k not in ("start","end","crc","xml_closed","first_count","last_count")}
    for key in ["observed","previous","route_edges","source_roads"]:
        sums[key] = len(set.union(*(set(q[key]) for q in days)))
    ref = sum(q["comparable"]["all"]["reference"] for q in days)
    diff = sum(q["comparable"]["all"]["absolute"] for q in days)
    worst = max(days,key=lambda q:q["per_10k"])
    with (stage/"hours.csv").open("x") as out:
        writer = csv.DictWriter(out,fieldnames=list(days[0]["hours"][0]))
        writer.writeheader()
        for day in days:
            writer.writerows(day["hours"])
    total = sums["current"]
    sums.update(matched_F2=summarize(x,MEASURES),measures=summarize(y,MEASURES),
                delta=summarize(y-x,MEASURES),absolute=summarize(abs(offsets),SHIFT),
                signed=summarize(offsets,SHIFT),checked_outliers=sum(q["checked_outliers"] for q in days),
                common_exits=ref,common_absolute=diff,common_ratio=diff/ref,
                common_new=sum(q["comparable"]["all"]["observed"] for q in days),
                per_10k=1e4*total["teleports"]/total["inserted"],worst=[worst["day"],worst["per_10k"]],
                wait_over_600=int((y[:,2]>600).sum()),late_over_hour=sum(q["tail"].get("on_network_over_3600",0) for q in days))
    write_json(stage/"summary.json",sums)
    seal(stage,run=name,frames={d:sha(root/"frames"/name/d/"manifest.json") for d in DAYS})
    publish_dir(stage,target)
