"""Protected groups from March 6 plus common revisions after multi-day queue review."""
from collections import Counter, defaultdict
from itertools import combinations
from xml.etree import ElementTree as ET

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .batch import A, NET, read, require, sha, sources, stage, write
from .streets import write_xml
from .topology import Graph


# Signal indices refer to the same arms used in R7. Check the identifying
# movements in the protected groups chosen from March 6 before retiming.
RETIMED = {
    # site, green durations, identifying links in order, right turns to hold by phase
    "4830376099": ("10", (47,44,23,15), (1,15,4,17), {}),
    "3957316318": ("15", (42,39,23,8,8), (12,6,24,1,9), {4:{17}}),
    "3957360680": ("20", (48,43,37), (10,5,1), {}),
    "1405245432": ("21", (45,27,19,21), (14,6,9,1), {}),
    "1405245466": ("23", (42,34,24,18), (3,11,5,7), {0:{8},1:{0},3:{4,12}}),
    "1405245460": ("30", (35,19,16,8), (1,5,3,13), {2:{8}}),
    "1628482190": ("34", (36,27,30,22), (1,5,17,12), {2:{4},3:{0}}),
}


def peak_plan(site,base,normal,peak,period,prefix,repeats,offset):
    """Switch on cycle boundaries. A local day always starts with the base program."""
    def seconds(plan):
        return sum(d+4+r for d,_,r in plan)
    require(seconds(normal)==base and seconds(peak)==period,site)
    spare,rest = divmod(86400-period*repeats,base)
    require(not rest and 0<prefix<spare,site)
    start = prefix*base+offset
    plan = normal*prefix+peak*repeats+normal*(spare-prefix)
    require(seconds(plan)==86400,site)
    return plan,dict(site=site,period=base,peak_start=start,peak_end=start+period*repeats,
                     peak_period=period,peak_groups=[(d,sorted(group),r) for d,group,r in peak])


def retime(g,key,groups,offset):
    """Use one identical fixed-time plan on every date. No run-time demand adaptation."""
    links = g.ctrl[key]
    if key=="4830358348":
        # Between sites 23 and 1, each lane serving straight and left movements
        # had to wait for separate signals. Release all turns of one approach
        # together. Give the opposite right extra time with the side street,
        # then hold it during the protected left into the same outbound road.
        require([d for d,_,_ in groups]==[28,25,15,8] and links[3][:2]==(
                "h59604031_7f","h490857863_1f") and links[9][1]==links[3][1],key)
        arms = [set(range(i,j)) for i,j in [(4,9),(9,13),(0,4),(13,18)]]
        require(all(len({links[k][0] for k in arm})==1 for arm in arms),key)
        arms[0].add(9)
        evening = [(d,group,2) for d,group in zip((32,25,35,16),arms)]
        return peak_plan("23 to 1",100,groups,evening,132,558,150,offset)
    if key in RETIMED:
        site,durations,markers,hold = RETIMED[key]
        require(len(groups)==len(durations) and all(j in group for j,(_,group,_) in zip(markers,groups)),key)
        revised = []
        for i,(_,group,red) in enumerate(groups):
            # Internal left-turn waiting points can remain occupied even when
            # different receiving lanes make two movements formally compatible.
            held = hold.get(i,set())
            require(held<=group and all(any(links[h][1]==links[m][1] for m in group-held)
                                       for h in held),key)
            clearance = 4 if site in {"15","23"} and i==len(groups)-1 else red
            revised.append((durations[i],group-held,clearance))
        if site=="10":
            # The short approach has its largest platoon in the morning.
            # Keep the R8 evening allocation. In the morning give this approach
            # more through green and separate the converging turns (0 and 13).
            require(links[13][1]==links[0][1] and {0,13}<=groups[2][1],key)
            morning = [(d,group-({0} if i==2 else set()),red)
                       for i,(d,(_,group,red)) in enumerate(zip((50,33,23,14),groups))]
            return peak_plan(site,153,revised,morning,144,156,73,offset)
        return revised,dict(site=site,greens=durations,held={k:sorted(v) for k,v in hold.items()})
    if key!="4830357258":
        return groups,None
    # Site 17. Overflow of the single left pocket blocked all three through
    # lanes before the taper. In the PM peak, end the opposite through green
    # earlier, keep the southbound through group and start its protected left.
    require([d for d,_,_ in groups]==[70,22,20,8] and links[17][:2]==(
            "h490857805_8f","h795679897_7f") and 4 in groups[1][1],key)
    evening = [(51,groups[0][1],2),(18,{13,14,15,16,17},2),
               (16,groups[1][1]-{4},2),(21,groups[2][1],2),groups[3]]
    # Encode the one-day schedule in the net itself. Change only on complete
    # 144-second cycle boundaries. Yellow and clearance also apply at switches.
    day = []
    peak = []
    for t in range(0,86400,144):
        if 59400<=t+offset<73800:
            peak.append(t+offset)
            day.extend(evening)
        else:
            day.extend(groups)
    require(sum(d+4+r for d,_,r in day)==86400,key)
    return day,dict(site="17",period=144,peak_start=peak[0],peak_end=peak[-1]+144,
                    evening=[(d,sorted(group),r) for d,group,r in evening])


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
    base = [(d,{i for p in cl for i in turns[p]},2) for d,cl in chosen]
    timed,revision = retime(g,key,base,int(signal.get("offset")))
    for j,(duration,active,clear) in enumerate(timed):
        # A continuing movement is protected against both old and new foes.
        # Yellow and red intervals apply to all movements losing priority.
        keep = active & timed[(j+1)%len(timed)][1]
        for symbol,d in (("G",duration),("y",4),("r",clear)):
            ET.SubElement(signal,"phase",duration=str(d),
                          state="".join("G" if i in keep else symbol if i in active else "r"
                                        for i in range(len(links))))
    return dict(cycle=sum(int(p.get("duration")) for p in signal),offset=signal.get("offset"),
                before=before,after=[p.attrib for p in signal],revision=revision,
                base_cycle=cycle,base_critical_ratio=float(result.x[-1]), movements=[dict(entry=a,exit=b,lanes=turns[a,b],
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
