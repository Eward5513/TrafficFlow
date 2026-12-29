"""CPU2-only comparison of first-day screening runs, also for the frozen reference."""
import sys
from collections import Counter, defaultdict
from itertools import pairwise

from .agreement import compare
from .batch import (A, FIRST, NET, lock, preflight, read, require, sha, sources, stage, verify, write)
from .demand import dist_stats
from .reconcile import reconcile
from .topology import Graph


def stored(base):
    hits = [p.parent for p in base.glob("try_*/receipt.json")]
    require(len(hits)==1,str(base))
    verify(hits[0])
    return hits[0]


def details(g,edge,next_edge,t):
    node = g.roads[edge]["b"]
    desc = dict(length=g.length[edge],node=node,site=g.owner.get(edge),
                to=next_edge,lanes=[list(m) for m in g.turn[edge,next_edge]])
    if node in g.ctrl:
        tl = g.signals[node]
        phases = [(int(e.get("duration")),e.get("state")) for e in tl]
        offset = int(tl.get("offset"))
        cycle = sum(d for d,_ in phases)
        links = [i for i,(a,b,_,_) in g.ctrl[node].items() if a==edge and b==next_edge]
        def state_at(t):
            moment = (t-offset)%cycle
            for d,state in phases:
                if moment<d:
                    return "".join(state[k] for k in links)
                moment -= d
        desc.update(links=links,cycle=cycle,offset=offset,state=state_at(t),
                    preceding=Counter(state_at(t-i) for i in range(601)))
    return desc


def queues(rev,day,streets,run,balance):
    impl = sources("diagnose.py")
    identity = dict(balance=sha(balance/"manifest.json"),implementation=impl)
    def work(root):
        g = Graph(run/NET,read(streets/"geometry.json"),True)
        events = read(balance/"files/events.json")
        by_lane = Counter(e["lane"] for e in events)
        sample = {}
        for e in events:
            for tag in [e["reason"],e["lane"]] if e["lane"] in dict(by_lane.most_common(15)) else [e["reason"]]:
                sample.setdefault(tag,e)
        watch = {}
        edges = defaultdict(list)
        for tag,e in sample.items():
            a,b = e["approach"],e["downstream"]
            record = dict(event=e,edge=a,turn=details(g,a,b,e["start"]),sample=[])
            watch[tag] = record
            for x in dict.fromkeys([a,b,*list(g.graph[b] if b else [])]):
                if x:
                    edges[x].append((tag,e["start"]))
        durations = defaultdict(list)
        with (balance/"life.tsv").open() as f:
            for line in f:
                k,kind,d,a,gaps,seq,stamps = line.strip("\n").split("\t")
                t = int(d)
                route = seq.split()
                times = list(map(int,stamps.split()))
                for j,(u,v) in enumerate(pairwise(route)):
                    stop = times[j] if j<len(times) else 86400
                    if stop<0:
                        continue
                    if t>=21600 and j<len(times):
                        durations[u,v].append(stop-t)
                    for tag,at in edges.get(u,()):
                        if t<=at<=stop or t<=at-600<=stop:
                            watch[tag]["sample"].append([k,u,v,t,stop])
                    t = stop
                    if t==86400:
                        break
        for record in watch.values():
            at = record["event"]["start"]
            for t in (at-600,at):
                record[str(t)] = Counter(a for _,a,b,i,j in record["sample"] if i<=t<=j)
        write(root/"incidents.json",dict(method="vehroute intervals including via, approximate occupancy at exits",
             by_lane=by_lane,examples=watch))
        write(root/"movements.json",[dict(edge=a,downstream=b,**details(g,a,b,28800),elapsed=dist_stats(x))
              for (a,b),x in sorted(durations.items(),key=lambda z:-sum(z[1]))])
    return stage(A/rev/day/(run.parent.name+"_queues")/impl["diagnose.py"][:12]/identity["balance"][:12],identity,work)


def assess_screen(rev):
    day = FIRST
    streets = stored(A/rev/"streets")
    demand = stored(A/rev/day/"demand")
    run = stored(A/rev/day/"screen")
    result = reconcile(rev,day,streets,demand,run)
    queues(rev,day,streets,run,result)
    return compare(rev,day,streets,demand,result)


if __name__=="__main__":
    with lock("screen_checks"):
        preflight()
        assess_screen(sys.argv[1])
