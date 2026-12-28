"""Estimate scheduled departure seconds from first observed exits. No cross-release ID joins."""
import csv
import gzip
import math
import os
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import pairwise
from xml.etree import ElementTree as ET
from xml.sax.saxutils import quoteattr

import numpy as np

from experiment_archive import read, sha
from .calibration import ZIP, children
from .common import log, part, write_json
from .network import passenger
from .scan import EXPECTED, blocks, require
from .simulation import DAYS, filenames, initialize, locations, mutex, publish_dir, seal, verify, vid, vindex

LEVELS = ("turn_4h", "turn", "edge", "similar", "free")
MAP = ["date", "source_index", "source_first_row", "original_vehicle_id", "sumo_id"]


def features(net):
    control, edges, lanes = {}, {}, {}
    for _, el in ET.iterparse(net):
        a = el.attrib
        if el.tag == "lane":
            continue
        if el.tag == "junction":
            control[a["id"]] = a["type"]
        elif el.tag == "edge" and a.get("function", "normal") == "normal":
            choices = []
            for lane in el.findall("lane"):
                length, speed = float(lane.get("length")), float(lane.get("speed"))
                lanes[lane.get("id")] = a["id"]
                if passenger(lane.attrib):
                    choices.append((length / speed, length, speed))
            if choices:
                edges[a["id"]] = (min(choices), a["to"])
        el.clear()
    return {e: (max(1, math.ceil(t)), (int(math.log2(max(1, length))*2), round(speed/2),
            control[node])) for e, ((t, length, speed), node) in edges.items()}, lanes


def keys(feats, edge, second, hour):
    return ((edge, second, hour//4), (edge, second), (edge,), feats[edge][1])


def train(samples, feats):
    groups = defaultdict(list)
    for h, rank, first, second, t, plan, ok in samples:
        if ok:
            for level, key in enumerate(keys(feats, first, second, h)):
                groups[level, key].append(t-plan)
    return {k: (statistics.median(v), len(v)) for k, v in groups.items() if len(v) >= 8}


def estimate(feats, model, h, first, second, free=False):
    if not free:
        for i, key in enumerate(keys(feats, first, second, h)):
            if (i, key) in model:
                delta, n = model[i, key]
                return max(1, delta), i, n
    return feats[first][0], 4, 0


def project(records, h, ordered):
    """Bounded weighted PAVA on numeric within-hour ranks, ties allowed."""
    lo, hi = h*3600, h*3600+3599
    pool = []
    result = {}
    for rank, anchor, delta, level, _ in records:
        # Broad fallback bins carry less weight. Every upper bound is vehicle-specific.
        weight = (4, 3, 2, 1, 1)[level]
        cap = min(anchor, hi)
        require(cap >= lo, "First event before the validated hour")
        value = anchor - delta
        if not ordered:
            result[rank] = max(lo, min(cap, round(value)))
            continue
        total, length = weight*value, 1
        fit = min(cap, max(lo, value))
        while pool and pool[-1][0] > fit:
            _, n, w, s, upper = pool.pop()
            length, weight, total, cap = length+n, weight+w, total+s, min(upper, cap)
            fit = min(cap, max(lo, total/weight))
        pool.append((fit, length, weight, total, cap))
    pos = 0
    for value, n, *_ in pool:
        for row in records[pos:pos+n]:
            result[row[0]] = round(value)
        pos += n
    return result


def error_stats(pred, truth):
    p, t = np.asarray(pred), np.asarray(truth)
    err = p-t
    return dict(n=len(t), median_p90_p95_p99_abs=np.percentile(abs(err), [50,90,95,99]).tolist(),
                mean_abs=float(abs(err).mean()), bias=float(err.mean()), same_5min=float((p//300==t//300).mean()),
                boundary=int(np.isin(p%3600, [0,3599]).sum()),
                true_boundary=int(np.isin(t%3600, [0,3599]).sum()),
                over60=int((abs(err)>60).sum()), max_abs=int(max(abs(err))))


def calibration(raw, feats, lanes, out):
    truth, hours, samples, qc = {}, defaultdict(list), [], Counter()
    with zipfile.ZipFile(raw/ZIP) as z:
        for e in children(z, "trip_info"):
            a = e.attrib
            name = a["id"]
            d, delay = float(a["depart"]), float(a["departDelay"])
            rank, h = map(int, name.split("_"))
            s = d-delay
            require(s.is_integer() and delay >= 0 and s//3600 == h and name not in truth,
                    "Unreliable scheduled departure reference")
            hours[h].append((rank,s))
            truth[name] = (int(s), d, lanes[a["departLane"]], h, rank)
            qc["delayed"] += delay > 0
            qc["actual_cross_hour"] += d//3600 != h
            qc["position_zero"] += float(a["departPos"]) == 0
        for e in children(z, "vehroute_output"):
            s, d, edge, h, rank = truth.pop(e.get("id"))
            route = e[0].get("edges").split()
            x = float(e[0].get("exitTimes").split(" ",1)[0])
            require(edge == route[0] and d == float(e.get("depart")), "Label alignment")
            if x < 0 or x < d or not x.is_integer():
                qc["unobserved" if x < 0 else "invalid"] += 1
                continue
            # The archive has no event log. Quarantine extreme first-edge times (possible
            # teleports) from fitting, retain them in all held-out error statistics.
            ok = x-d <= feats[edge][0]+120 and d-s <= 60
            qc["extreme"] += not ok
            qc["over600_proxy"] += x-d >= 600
            samples.append((h, rank, edge, route[1] if len(route)>1 else "", int(x), s, ok))
    require(not truth and set(hours)==set(range(24)), "Calibration identity")
    for group in hours.values():
        group.sort()
        require([i for i,_ in group]==list(range(len(group))) and
                all(x[1]<=y[1] for x,y in pairwise(group)), "Rank vs planned time")
    samples.sort()
    metrics = {}
    tests = defaultdict(list)
    for fold in range(5):
        model = train((r for r in samples if r[0]%5 != fold), feats)
        for h in range(fold,24,5):
            hold = [r for r in samples if r[0]==h]
            for label in ("free","robust","ordered"):
                records = [(i,t,*estimate(feats,model,h,a,b,label=="free")) for _,i,a,b,t,_,_ in hold]
                plans = project(records, h, label=="ordered")
                tests[label].extend((plans[r[1]],r[5],r[-1]) for r in hold)
    for label, rows in tests.items():
        metrics[label] = error_stats([r[0] for r in rows],[r[1] for r in rows])
        hard = [(a,b) for a,b,ok in rows if not ok]
        if hard:
            metrics[label]["extreme"] = error_stats(*zip(*hard))
    # Prefer low mean error plus a small tail penalty. Reject substantial hour pileups.
    def score(name):
        m = metrics[name]
        return m["mean_abs"]+.2*m["median_p90_p95_p99_abs"][2]+100*abs(m["boundary"]-m["true_boundary"])/m["n"]
    chosen = min(metrics, key=score)
    model = train(samples, feats)
    write_json(out/"calibration.json", dict(quality=qc, held_out=metrics, selected=chosen,
        ordered_reference_hours={str(h):len(hours[h]) for h in sorted(hours)}, folds="hour modulo 5",
        total_gap="first valid exit minus (depart - departDelay)", minimum_group=8,
        reliability="No per-vehicle reference teleport log. Extreme durations held out of fit."))
    write_json(out/"groups.json", [[LEVELS[i],list(key),*v] for (i,key),v in sorted(model.items())])
    return model, chosen


def read_input(folder, day):
    files = filenames(day)
    ids, original = {}, set()
    with gzip.open(folder/files["mapping"], "rt", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        require(next(reader)==MAP, "Mapping header")
        for idx,(date,i,row,old,name) in enumerate(reader):
            require(date==day and vindex(day,name)==idx==int(i) and old not in original, "Mapping")
            ids[name] = (old,int(row))
            original.add(old)
    require(len(ids)==EXPECTED[day.replace("_","-")][0], "Mapping count")
    return ids


def prepare(day, raw, target, feats, model, rule):
    with mutex("demand_"+day):
        if target.exists():
            return verify(target)["stats"]
        folder = part(target)
        folder.mkdir(parents=True)
        for path in filenames(day).values():
            (folder/path).parent.mkdir(exist_ok=True,parents=True)
        iso = day.replace("_","-")
        files = filenames(day)
        trips, groups, counts, hours = [], defaultdict(list), Counter(), Counter()
        with zipfile.ZipFile(raw/"data.zip") as z, gzip.open(folder/files["mapping"],"xt",encoding="utf-8",newline="") as m:
            w = csv.writer(m)
            w.writerow(MAP)
            for i, block in enumerate(blocks(z,iso)):
                rows = list(block)
                old = rows[0][0]
                first = counts["events"]+1
                name = vid(day,i)
                w.writerow([day,i,first,old,name])
                rank,h = map(int,old.split("_"))
                seq = tuple(sys.intern(r[1]) for r in rows)
                times = [int(float(r[2])) for r in rows]
                t = times[0]
                require(all(s//3600 == int(r[3]) for s,r in zip(times,rows)), "Event hour")
                hours.update((a,tick//3600) for a,tick in zip(seq,times))
                counts["events"] += len(seq)
                counts["ties"] += sum(u==v for u,v in pairwise(times))
                counts["single"] += len(seq)==1
                counts["cross_hour"] += t//3600 != h
                counts["late_last_15min"] += times[-1]>=85500
                counts["short_od"] += bool({seq[0],seq[-1]} & {"29980955","-29980955"})
                delta,level,n = estimate(feats,model,h,seq[0],seq[1] if len(seq)>1 else "",rule=="free")
                groups[h].append((rank,t,delta,level,n))
                trips.append((name,old,first,rank,h,t,delta,level,n,times[-1],seq))
        ids = read_input(folder,day)
        require(set(groups)==set(range(24)) and (len(trips),counts["events"])==EXPECTED[iso],"Day totals")
        plans, order = {}, {}
        for h, rows in sorted(groups.items()):
            rows.sort()
            require(len({x[0] for x in rows})==len(rows) and rows[0][0]>=0,"Ambiguous rank")
            usable = [r for r in rows if r[1]>=3600*h]
            inversions = sum(a[1]>b[1] for a,b in pairwise(usable))
            corr = float(np.corrcoef([r[0] for r in usable],[r[1] for r in usable])[0,1])
            ordered = rule=="ordered" and corr>.95
            ranked = project(usable,h,ordered)
            order[str(h)] = dict(n=len(rows), missing=rows[-1][0]+1-len(rows), conflicts=len(rows)-len(usable),
                                 min_rank=rows[0][0], max_rank=rows[-1][0], corr=corr,
                                 first_exit_inversions=inversions, projected=ordered)
            for r,t,delta,level,n in rows:
                plans[h,r] = ranked[r] if r in ranked else max(0,round(t-delta))
        sorted_trips = sorted(trips, key=lambda a:(plans[a[4],a[3]], a[4],a[3],a[2]))
        origins = Counter()
        with gzip.open(folder/files["plan"],"xt",encoding="utf-8",newline="") as f, \
                (folder/files["route"]).open("x", encoding="utf-8") as xml:
            w = csv.writer(f)
            w.writerow("sumo_id original_rank interval first_event gap_estimate level support planned adjustment last_event possible_truncation first_edge last_edge".split())
            xml.write('<routes>\n')
            for name,old,first,r,h,t,delta,level,n,last,seq in sorted_trips:
                plan = plans[h,r]
                require(0<=plan<=t<86400 and ids[name]==(old,first), "Source round trip")
                origins[LEVELS[level]] += 1
                counts["boundary"] += plan%3600 in (0,3599)
                w.writerow([name,r,h,t,delta,LEVELS[level],n,plan,plan-(t-delta),last,int(last>=85500),seq[0],seq[-1]])
                xml.write(f'    <vehicle id="{name}" depart="{plan}" departLane="free" departSpeed="max" departPos="0" arrivalPos="max"><route edges={quoteattr(" ".join(seq))}/></vehicle>\n')
            xml.write('</routes>\n')
        vehicles = (e for _,e in ET.iterparse(folder/files["route"]) if e.tag=="vehicle")
        for el,row in zip(vehicles,sorted_trips,strict=True):
            require(el.get("id")==row[0] and int(el.get("depart"))==plans[row[4],row[3]]
                    and tuple(el[0].get("edges").split())==row[-1], "Route readback")
            el.clear()
        with gzip.open(folder/"reference.csv.gz","xt",encoding="utf-8",newline="") as f:
            w = csv.writer(f)
            w.writerow(["edge","hour","observed_exit_proxy"])
            w.writerows((e,h,v) for (e,h),v in sorted(hours.items()))
        stats = dict(day=day, trips=len(ids), levels=origins, order=order, **counts)
        seal(folder, stats=stats, rule=rule, source=sha(target.parents[1]/"batch.json"),
             method=sha(target.parent/"method"/"manifest.json"))
        publish_dir(folder,target)
        return stats


def main():
    with mutex("controller"):
        raw, project, root = locations()
        net = initialize()
        base = root/"demand"
        base.mkdir(exist_ok=True)
        method = base/"method"
        feats, lanes = features(net)
        if not method.exists():
            temp = part(method)
            temp.mkdir()
            model, rule = calibration(raw, feats, lanes, temp)
            seal(temp, source=sha(root/"batch.json"))
            publish_dir(temp,method)
        else:
            verify(method)
            model = {(LEVELS.index(k),tuple(key)):(median,n) for k,key,median,n in read(method/"groups.json")}
            rule = read(method/"calibration.json")["selected"]
        log(root/"progress.jsonl", stage="calibration", rule=rule)
        with ProcessPoolExecutor(max_workers=min(len(os.sched_getaffinity(0)),10)) as pool:
            jobs = [pool.submit(prepare,d,raw,base/d,feats,model,rule) for d in DAYS]
            stats = []
            for job in as_completed(jobs):
                row = job.result()
                stats.append(row)
                log(root/"progress.jsonl", stage="demand", **{k:v for k,v in row.items() if k!="order"})
        require([sum(r[k] for r in stats) for k in ("trips","events","ties","single")] ==
                [908150,45486178,402890,33], "Input totals")
        log(root/"progress.jsonl",stage="frozen",days=len(stats))


if __name__ == "__main__":
    main()
