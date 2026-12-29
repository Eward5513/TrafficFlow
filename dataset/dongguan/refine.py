"""Freeze a reconstruction before fitting the approach tapers, for every date."""
import csv
import gzip
import os
from collections import Counter
from itertools import pairwise
from xml.etree import ElementTree as ET

import pandas as pd

from .batch import A, PIN, read, require, sha, sources, stage, verify, write
from .demand import TYPES, dist_stats, names, prepare
from .topology import Graph


def reference():
    # R3 is the sealed demand-estimation graph for this batch, prior to flaring.
    paths = [p.parent for p in (A/"R3"/"streets").glob("try_*/receipt.json")]
    require(len(paths)==1, "Need one frozen inference graph")
    meta = verify(paths[0])
    require(meta["identity"]["source"]==PIN and meta["identity"]["implementation"]["topology.py"]==
            sources("topology.py")["topology.py"],"Inference graph changed")
    return paths[0]


def rows(path,tag):
    with path.open("rb") as f:
        parser = ET.iterparse(f,events=("start","end"))
        _, root = next(parser)
        for event,elem in parser:
            if tag=="vType" and elem.tag=="vehicle":
                break
            if event=="end" and elem.tag==tag:
                yield elem
                root.clear()


def fit(rev,day,streets):
    base = reference()
    frozen = prepare("R3",day,base)
    files = names(day)
    def produce(root):
        geo = read(streets/"geometry.json")
        g = Graph(streets/geo["final"]/"base.net.xml",geo)
        prior = read(base/"geometry.json")
        before = Graph(base/prior["final"]/"base.net.xml",prior)
        m = read(frozen/"demand.json")
        for name in (files["ids"],"groups.parquet","ledger.parquet","plan.csv.gz","splits.json","diagnostic.json",
                     "adjacent.csv","coverage_s.csv","coverage_hour.csv","coverage_code.csv"):
            (root/name).parent.mkdir(exist_ok=True,parents=True)
            os.link(frozen/name,root/name)
        trips = frozen/files["route"]
        new_file = root/files["route"]
        new_file.parent.mkdir(parents=True)
        changed = Counter()
        turning, cleared, paths, used = Counter(), {}, set(), set()
        visits = pd.read_parquet(frozen/"visits.parquet")
        visit_indices = visits.groupby("trip",sort=False).indices
        new_ord = visits.ordinal.to_numpy(copy=True)
        entries = visits.entry.to_numpy()
        shifts, tails = [], []
        with new_file.open("x") as f, gzip.open(root/"changes.csv.gz","xt",compresslevel=2) as audit:
            record = csv.writer(audit)
            record.writerow(["sumo_id","planned","before_lane","lane","start_delta","end_delta","before_m","after_m"])
            f.write("<routes>\n")
            for kind in rows(trips,"vType"):
                f.write("  "+ET.tostring(kind,encoding="unicode").strip()+"\n")
            for e in rows(trips,"vehicle"):
                k,d = e.get("id"),int(e.get("depart"))
                require(k not in cleared,k)
                old = tuple(e[0].get("edges").split())
                seq, offsets = [], []
                for i,x in enumerate(old):
                    if x=="h150353484_18f" and x not in g.roads:
                        require(0<i<len(old)-1 and x not in before.owner,"Oval observation")
                        offsets.append(-1)
                        continue
                    feeder = "hlead_"+x[1:]
                    if i and feeder in g.roads:
                        seq.append(feeder)
                        if i==len(old)-1 and float(e.get("arrivalPos")) < g.length[feeder]:
                            break
                    offsets.append(len(seq))
                    seq.append(x)
                for v in visit_indices[k]:
                    ordinal = offsets[new_ord[v]]
                    require(seq[ordinal]==entries[v] and ordinal+1<len(seq), k)
                    new_ord[v] = ordinal
                a,b = seq[0],seq[-1]
                reach = before.length[a]-float(e.get("departPos"))
                new_start = round(max(TYPES[e.get("type")][1]+.5, g.length[a]-reach),2)
                tail = float(e.get("arrivalPos"))
                if b==old[-1] and seq[-2].startswith("hlead_"):
                    tail -= g.length[seq[-2]]
                new_end = min(tail,g.length[b]-.5)
                new = tuple(seq)
                lanes = g.lanes_for(new)
                require(lanes, (old,new))
                lane = "free" if len(lanes)==g.roads[a]["lanes"] else str(lanes[int(visit_indices[k][0])%len(lanes)])
                g.route_check(new,lane,new_start,new_end)
                first_delta = round(g.length[a]-new_start-reach,2)
                last_delta = round(new_end-tail,2)
                shifts.append(abs(first_delta))
                tails.append(abs(last_delta))
                changed["lane"] += lane!=e.get("departLane")
                changed["approach"] += new!=old
                changed["start"] += first_delta!=0
                changed["end"] += last_delta!=0
                first_m = before.metrics(old)[0]-float(e.get("departPos"))-before.length[old[-1]]+float(e.get("arrivalPos"))
                last_m = g.metrics(new)[0]-new_start-g.length[b]+new_end
                record.writerow([k,d,e.get("departLane"),lane,first_delta,last_delta,round(first_m,2),round(last_m,2)])
                e.set("departLane",lane)
                e.set("departPos",str(new_start))
                e.set("arrivalPos",str(round(new_end,2)))
                e[0].set("edges"," ".join(new))
                f.write("  "+ET.tostring(e,encoding="unicode").strip()+"\n")
                for u,v in pairwise(new):
                    if g.roads[u]["b"] in g.ctrl:
                        turning[u,v,d//3600]+=1
                cleared[k] = d
                used.update(new)
                paths.add(new)
            f.write("</routes>\n")
        require(len(cleared)==m["planned"] and cleared.keys()==visit_indices.keys(),"Plan loss")
        visits["ordinal"] = new_ord
        visits.to_parquet(root/"visits.parquet",index=False)
        write(root/"turns.json",[[*k,n] for k,n in sorted(turning.items())])
        m.update(frozen=str(frozen.relative_to(A)),changes=changed,start_displacement_m=dist_stats(shifts),
                 end_displacement_m=dist_stats(tails),edges=sorted(used),unique_routes=len(paths))
        write(root/"demand.json",m)
    return stage(A/rev/day/"demand",dict(date=day,streets=sha(streets/"manifest.json"),
                 frozen=sha(frozen/"manifest.json"),implementation=sources("refine.py","topology.py")),produce)
