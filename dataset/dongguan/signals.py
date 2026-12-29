"""Static, protected movement groups estimated from March 6 only."""
from collections import Counter, defaultdict
from itertools import combinations
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .batch import A, NET, read, require, sha, sources, stage, write
from .streets import write_xml
from .topology import Graph


def plan(g, key, flow):
    """Cover maximal compatible groups, budgeting yellow and all-red at every change."""
    links = g.ctrl[key]
    turns = defaultdict(list)
    for i,(a,b,_,_) in links.items():
        turns[a,b].append(i)
    compatible = nx.Graph()
    compatible.add_nodes_from(turns)
    for u,v in combinations(turns,2):
        if not any(g.foe(key,i,j) for i in turns[u] for j in turns[v]):
            compatible.add_edge(u,v)
    for pair,group in turns.items():
        require(not any(g.foe(key,i,j) for i in group for j in group),pair)
    groups = sorted(tuple(sorted(cl)) for cl in nx.find_cliques(compatible))
    arm = defaultdict(Counter)
    for pair in turns:
        arm[pair[0]].update(flow[pair])
    weight = {}
    for pair in turns:
        u,v = pair
        q = max(flow[pair].values(),default=0)
        used = {links[i][2] for i in turns[pair]}
        # Protect shared through lanes from a blocked turn. Load on segregated
        # approaches belongs only to its own lane group.
        joint = Counter()
        for p,indices in turns.items():
            if p[0]==u and any(links[i][2] in used for i in indices):
                joint.update(flow[p])
        per_lane = q/len(turns[pair])
        total = max(joint.values(),default=0)/len(used)
        turn_loss = 1.13 if g.graph[u][v]["angle"]>40 else 1.
        weight[pair] = max(per_lane*turn_loss, min(total, 32+1.15*per_lane), 30)
    peak = sum(max(v.values(),default=0) for v in arm.values())
    cycle = 132 if peak>=2800 else 100 if peak>=1050 else 80
    cycle = {"4035127849":84, "2426402534":150, "3957316318":150, "4830357258":144,
             "1405245432":132, "4830376099":144}.get(key,cycle)
    n = len(groups)
    # Continuous green durations, binary phase inclusion and common service margin.
    constraints = []
    for p,w in weight.items():
        constraints.append(LinearConstraint([int(p in cl) for cl in groups]+[0]*n+[-w*cycle/1600], 0,np.inf))
    constraints.append(LinearConstraint([1]*n+[6]*n+[0],cycle,cycle))
    for j in range(n):
        for limit,low,high in ((8,0,np.inf),(cycle,-np.inf,0)):
            row = np.zeros(2*n+1)
            row[j],row[j+n] = 1,-limit
            constraints.append(LinearConstraint(row,low,high))
    result = milp([0]*n+[.014]*n+[-1],integrality=[0]*n+[1]*n+[0],
                  bounds=Bounds(0,[cycle]*n+[1]*n+[20]),constraints=constraints,
                  options={"mip_rel_gap":.01})
    require(result.success,(key,len(groups),result.message))
    chosen = [(round(y),cl) for cl,y in zip(groups,result.x) if y>1]
    chosen.sort(reverse=True)
    chosen[0] = (cycle-6*len(chosen)-sum(d for d,_ in chosen[1:]),chosen[0][1])
    signal = g.signals[key]
    before = [p.attrib for p in signal]
    signal[:] = []
    origin = g.roads[next(iter(turns))[0]]["pts"][-1]
    signal.set("offset",str(round((origin[0]*.78-origin[1]*.62)/12)%cycle))
    for j,(duration,cl) in enumerate(chosen):
        active = {i for p in cl for i in turns[p]}
        # A continuing movement is protected against both old and new foes.
        # Yellow and red intervals apply to all movements losing priority.
        following = chosen[(j+1)%len(chosen)][1]
        keep = {i for p in cl if p in following for i in turns[p]}
        for symbol,d in (("G",duration),("y",4),("r",2)):
            ET.SubElement(signal,"phase",duration=str(d),
                          state="".join("G" if i in keep else symbol if i in active else "r"
                                        for i in range(len(links))))
    return dict(cycle=cycle, offset=signal.get("offset"), before=before, after=[p.attrib for p in signal],
                critical_ratio=float(result.x[-1]), movements=[dict(entry=a,exit=b,lanes=turns[a,b],
                hourly=flow[a,b],critical=weight[a,b]) for a,b in turns])


def network(rev,streets,demand):
    def generate(root):
        geo = read(streets/"geometry.json")
        g = Graph(streets/geo["final"]/"base.net.xml",geo)
        turns = defaultdict(Counter)
        for a,b,h,count in read(demand/"turns.json"):
            turns[a,b][h] += count
        phases = {k:plan(g,k,turns) for k in sorted(g.signals)}
        write(root/"programs.json",phases)
        path = root/NET
        path.parent.mkdir()
        write_xml(g.tree.getroot(),path)
        checked = Graph(path,geo,True)
        require(checked.turn==g.turn and checked.lanes==g.lanes, "Signal-only edit")
        write(root/"graph.json",checked.stats)
    return stage(A/rev/"network", dict(streets=sha(streets/"manifest.json"), first_turns=sha(demand/"turns.json"),
                 implementation=sources("signals.py","topology.py")),generate)
