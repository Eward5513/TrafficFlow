"""Check the compiled graph and freeze an explicit, date-stable passenger demand."""
import csv
import gzip
import math
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from xml.etree import ElementTree as ET

from experiment_archive import read, sha
from .common import log, part, write_json
from .departures import read_input
from .network import distribution, paths, points, read_net
from .quality import rows
from .rebuild import NET, lengths
from .scan import require
from .simulation import DAYS, filenames, process, publish_dir, seal, verify


def reach(start, adjacency):
    seen, todo = {start}, [start]
    while todo:
        nxt = adjacency[todo.pop()]-seen
        todo.extend(nxt)
        seen.update(nxt)
    return seen


class Graph:
    def __init__(self, net, rebuilt):
        self.summary = lengths(net)
        edges, inner, lanes, ids, _, nodes, turns, internal, info = read_net(net)
        self.edges = edges
        self.location = info["location"]
        self.cost, self.pairs, self.shape = {}, {}, {}
        self.allowed = {x for (x,i),(_,ok) in lanes.items() if x in edges and ok}
        tree = ET.parse(net)
        geometry = {}
        for l in tree.iter("lane"):
            length, speed = float(l.get("length")),float(l.get("speed"))
            pts = points(l.get("shape"))
            require(length > 0 and speed > 0 and all(math.isfinite(z) for p in pts for z in p)
                    and math.isfinite(length+speed) and len(pts)>=2, "Geometry "+l.get("id"))
            geometry[l.get("id")] = (length,length/speed)
            x,j = ids[l.get("id")]
            if x in edges and j == "0":
                require(len(set(pts))>1 and edges[x]["from"] in nodes and edges[x]["to"] in nodes
                        and edges[x]["from"]!=edges[x]["to"], "Road "+x)
                self.shape[x] = pts
                self.cost[x] = geometry[l.get("id")]
        via, forward, back = set(),defaultdict(set),defaultdict(set)
        signals = {s.get("id"):s for s in tree.findall("tlLogic")}
        junctions = {n.get("id"):n for n in tree.findall("junction")}
        assigned = defaultdict(dict)
        for (x,y),choices in turns.items():
            costs, permitted = [], []
            n = edges[x]["to"]
            require(n == edges[y]["from"], "Road direction")
            for c in choices:
                (chain,ok), = paths(c,(y,c["toLane"]),inner,lanes,ids,internal)
                require(len(chain)>2, "Missing internal link")
                via.update(chain[1:-1])
                if ok:
                    permitted.append((c["fromLane"],c["toLane"]))
                    costs.append(tuple(sum(geometry[k][i] for k in chain[1:-1]) for i in (0,1)))
                if "tl" in c:
                    idx = junctions[n].get("intLanes").split().index(chain[-2])
                    j = int(c["linkIndex"])
                    if rebuilt:
                        require(j==idx and j not in assigned[c["tl"]], "Conflicting index "+n)
                    assigned[c["tl"]][j] = n
            if permitted:
                self.cost[x,y] = min(costs,key=lambda p:p[1])
                self.pairs[x,y] = permitted
                forward[x].add(y)
                back[y].add(x)
        require(via=={k for k,(x,i) in ids.items() if x in inner}, "Internal lane coverage")
        central = "223138927#0"
        main = reach(central,forward) & reach(central,back)
        self.outside = self.allowed-main
        self.sinks = {x for x in self.allowed if not forward[x]}
        self.sources = {x for x in self.allowed if not back[x]}
        self.summary.update(info=info, main_component=len(main), outside=sorted(self.outside),
                            sinks=sorted(self.sinks), sources=sorted(self.sources), pairs=len(self.pairs),
                            signals=len(signals), controlled=sum(map(len,assigned.values())),
                            phases=sum(len(s.findall("phase")) for s in signals.values()))
        if rebuilt:
            require(not self.summary["short"] and signals.keys()==assigned.keys(), "Controls or length")
            for k,sig in signals.items():
                ns = set(assigned[k].values())
                require(len(ns)==1, "Multi-junction program "+k)
                js = junctions[next(iter(ns))].findall("request")
                index = set(range(len(js)))
                require(index==assigned[k].keys(), "Missing control "+k)
                green = set()
                for ph in sig.findall("phase"):
                    state = ph.get("state")
                    require(len(state)==len(index) and float(ph.get("duration"))>0, "Phase "+k)
                    green.update(i for i,v in enumerate(state) if v in "gG")
                    active = [i for i,v in enumerate(state) if v=="G"]
                    require(all(js[i].get("foes")[::-1][j]=="0" for i in active for j in active),
                            "Protected conflict "+k)
                require(green==index,"Unserved movement "+k)

    def distance(self, seq, start=0, end=None):
        m = sec = 0
        for key in (*seq,*pairwise(seq)):
            d,t = self.cost[key]
            m += d
            sec += t
        for x,trim in [(seq[0],start),(seq[-1],0 if end is None else self.cost[seq[-1]][0]-end)]:
            d,t = self.cost[x]
            m -= trim
            sec -= trim*t/d
        return m,sec

    def point(self, edge, pos):
        shape = self.shape[edge]
        if pos is None:
            return shape[-1]
        if not pos:
            return shape[0]
        s = pos/self.cost[edge][0]*sum(math.dist(a,b) for a,b in pairwise(shape))
        for a,b in pairwise(shape):
            d = math.dist(a,b)
            if d>0 and s<=d:
                return tuple(x+(y-x)*s/d for x,y in zip(a,b))
            s -= d
        return shape[-1]


class Rewrite:
    def __init__(self, src, physical):
        self.old = Graph(src/NET,False)
        self.new = Graph(physical/NET,True)
        edits = read(physical/"work.json")
        self.gone = set(edits["deleted"])
        self.translate = dict(edits["parallel"])
        self.offset = {}
        for k,seq in edits["chains"].items():
            old = self.old
            length = old.distance(seq)[0]
            for i,x in enumerate(seq):
                self.translate[x] = k
                a = old.distance(seq[:i+1])[0]-old.cost[x][0]
                b = a+old.cost[x][0]
                self.offset[x] = (round(a/length*self.new.cost[k][0],2) if i else 0,
                                  round(b/length*self.new.cost[k][0],2) if i+1<len(seq) else None)
        require(self.old.location==self.new.location and self.new.outside<=self.old.outside and
                self.new.sinks<=self.old.sinks and self.new.sources<=self.old.sources,
                "Projection, isolated roads or dead ends "+str(self.new.summary["outside"][:20]))
        require(self.new.edges.keys()=={self.translate.get(x,x) for x in self.old.edges if x not in self.gone}
                and not self.old.summary["short"].keys() & self.new.edges.keys(), "Residual or unknown road")
        self.changed = self.gone|self.translate.keys()
        self.junctions = set(edits["junctions"])
        self.used = set()
        self.tight = Counter()

    def route(self, value):
        seq = value.split()
        new, kept = [], []
        for x in seq:
            if x in self.gone:
                continue
            y = self.translate.get(x,x)
            kept.append(x)
            if not new or new[-1]!=y:
                new.append(y)
            else:
                require(x in self.offset, "Unexplained repeat "+x)
        if not new:
            return None
        self.used.update(new)
        start = self.offset.get(kept[0],(0,None))[0]
        end = self.offset.get(kept[-1],(0,None))[1]
        first = self.new.cost[new[0]][0]
        require(0<=start<first and (end is None or 0<end<=self.new.cost[new[-1]][0])
                and (len(new)>1 or start<(end or first)), "Endpoint order")
        eligible = None
        for x,y in reversed(list(pairwise(new))):
            choices = self.new.pairs[x,y]
            direct = {i for i,j in choices if eligible is None or j in eligible}
            if not direct and self.new.cost[y][0]<35:
                self.tight[x,y,tuple(sorted(eligible))] += 1
            eligible = direct if direct and self.new.cost[y][0]<50 else {i for i,j in choices}
        lane = "free"
        if eligible is not None and (first-start<100 or self.new.edges[new[0]]["to"] in self.junctions):
            lane = next(iter(eligible)) if len(eligible)==1 else "allowed"
        before = self.old.distance(seq)
        after = self.new.distance(new,start,end)
        distances = [math.dist(self.old.point(seq[0],0),self.new.point(new[0],start)),
                     math.dist(self.old.point(seq[-1],None),self.new.point(new[-1],end)),
                     after[0]-before[0],after[1]-before[1]]
        flags = dict(route_changed=seq!=new,affected=not self.changed.isdisjoint(seq),
                     origin=seq[0]!=new[0] or start!=0,destination=seq[-1]!=new[-1] or end is not None,
                     shifted_origin=seq[0] in self.gone,shifted_destination=seq[-1] in self.gone,
                     contracted=not self.gone.isdisjoint(seq),merged=any(x in self.translate for x in seq),
                     reconnected=any(x in self.gone for x in seq[1:-1]),detour=False)
        return " ".join(new),str(start),"max" if end is None else str(end),lane,distances,flags


def freeze_day(args):
    root,stage,day = args
    src = root/"source"
    log(root/"progress.jsonl",stage="freeze",day=day,worker=process(os.getpid()))
    names = filenames(day)
    ids = read_input(src,day)
    count = Counter()
    cache,excluded = {},[]
    metrics = ("start_m","end_m","delta_m","delta_s")
    dist = defaultdict(list)
    last = -1
    ledger = stage/"checks"/day
    ledger.mkdir()
    with gzip.open(src/names["plan"],"rt",encoding="utf-8") as f, \
            (stage/names["route"]).open("x",encoding="utf-8") as out, \
            gzip.open(ledger/"differences.csv.gz","xt",compresslevel=2) as stream:
        w = csv.writer(stream)
        w.writerow(["vehicle",*metrics])
        out.write("<routes>\n")
        for v,row in zip(rows(src/names["route"],"vehicle"),csv.DictReader(f),strict=True):
            i = v.get("id")
            orig = ids.pop(i)[0]
            require(i==row["sumo_id"] and int(v.get("depart"))==int(row["planned"])>=last and
                    len(v)==1 and v.get("type") is None and v.get("departPos")=="0"
                    and v.get("arrivalPos")=="max" and v.get("departSpeed")=="max","Frozen plan "+i)
            last = int(row["planned"])
            value = v[0].get("edges")
            if value not in cache:
                cache[value] = rewrite.route(value)
            result = cache[value]
            if result is None:
                require((day,orig,last,value)==("2023_06_03","1634_23",86394,"-654504611")
                        and row["first_event"]==row["last_event"]=="86395","Unresolved trip "+i)
                excluded.append(dict(day=day,id=i,original=orig,planned=last,event=86395,edge=value,
                                reason="Only 0.13 m dead-end fragment at day boundary. No continuing direction."))
                continue
            route,start,end,lane,values,flags = result
            count.update(flags)
            count["lane_changed"] += v.get("departLane")!=lane
            count["policy_"+lane] += 1
            count["planned"] += 1
            count["events"] += route.count(" ")+1
            w.writerow([i,*[round(z,5) for z in values]])
            for k,z in zip(metrics,values):
                dist[k].append(abs(z))
            out.write(f'    <vehicle id="{i}" depart="{last}" departLane="{lane}" departSpeed="max" '
                      f'departPos="{start}" arrivalPos="{end}"><route edges="{route}"/></vehicle>\n')
        out.write("</routes>\n")
    require(not ids, "Missing identities")
    obj = dict(day=day, original=count["planned"]+len(excluded),excluded=excluded,counts=count,
               absolute={k:distribution(z) for k,z in dist.items()},distinct=len(cache),
               used=sorted(rewrite.used),tight=[(list(k),n) for k,n in rewrite.tight.most_common()])
    write_json(ledger/"result.json",obj)
    return day,count["planned"],len(excluded)


def freeze(root, revision):
    global rewrite
    target = root/"variants"/revision
    physical = root/"physical"/revision
    verify(physical)
    if target.exists():
        require(verify(target)["physical"]==sha(physical/"manifest.json"), "Physical drift")
        return
    rewrite = Rewrite(root/"source", physical)
    stage = part(target)
    for path in ("network","trip_data/refined","checks"):
        (stage/path).mkdir(parents=True)
    shutil.copyfile(physical/NET,stage/NET)
    write_json(stage/"graph.json",dict(old=rewrite.old.summary,new=rewrite.new.summary,
                                      junctions=sorted(rewrite.junctions)))
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(freeze_day, [(root,stage,d) for d in DAYS]))
    del rewrite
    require(sum(n for d,n,r in results)==908149 and sum(r for d,n,r in results)==1,"Freeze balance")
    seal(stage,physical=sha(physical/"manifest.json"),network=sha(stage/NET),results=results,
         source=sha(root/"source/manifest.json"),revision=revision)
    publish_dir(stage,target)
