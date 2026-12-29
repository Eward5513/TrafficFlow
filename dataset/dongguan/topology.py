"""Read the actual SUMO graph, verify movements and expose measured distances."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise
from math import isfinite
from xml.etree import ElementTree as ET

import networkx as nx

from .batch import read, require
from .streets import ALLOW, scan, rotation


class Graph:
    def __init__(self, path, geometry, final=False):
        self.stats = scan(path)
        require(not self.stats["short"], "Short lane")
        # A town network fits in RAM. Via chains, conflicts and route search need random access.
        self.tree = ET.parse(path)
        self.roads = geometry["roads"]
        self.sites = geometry["sites"]
        self.owner = {x:s for s,v in self.sites.items() for x in v["entries"]}
        require(len(self.owner)==sum(len(v["entries"]) for v in self.sites.values()), "Duplicated gate")
        self.nodes = {j.get("id"):j for j in self.tree.findall("junction")}
        self.signals = {e.get("id"):e for e in self.tree.findall("tlLogic")}
        self.ctrl, self.via = defaultdict(dict), defaultdict(list)
        self.lanes, self.length, self.speed, self.turn = {}, {}, {}, defaultdict(list)
        self.graph = nx.DiGraph()
        for e in self.tree.findall("edge"):
            x = e.get("id")
            if not x.startswith(":"):
                self.graph.add_node(x)
                r = self.roads[x]
                require(self.nodes[r["a"]].get("id")==e.get("from") and r["a"]!=r["b"]
                        and self.nodes[r["b"]].get("id")==e.get("to") and len(e.findall("lane"))==r["lanes"], x)
            for l in e.findall("lane"):
                k = l.get("id")
                pts = [tuple(map(float,p.split(","))) for p in l.get("shape").split()]
                length, speed = float(l.get("length")), float(l.get("speed"))
                require(k not in self.lanes and len(pts)>=2 and (x.startswith(":") or len(set(pts))>1)
                        and all(isfinite(a+b) for a,b in pts) and isfinite(length+speed) and min(length,speed)>0
                        and set(l.get("allow","").split())==set(ALLOW.split()), (k,length,speed,pts))
                self.lanes[k] = (x,length,speed)
                if l.get("index") == "0":
                    self.length[x], self.speed[x] = length, speed
        require(set(self.graph)==self.roads.keys(), "Network inventory")
        for j in self.nodes.values():
            require(all(l in self.lanes for k in ("incLanes","intLanes") for l in j.get(k,"").split()),j.attrib)
            requests = j.findall("request")
            for i,r in enumerate(requests):
                require(int(r.get("index")) == i and all(len(r.get(k))==len(requests)
                        and set(r.get(k))<=set("01") for k in ("response","foes")), j.get("id"))
        cont = {}
        for e in self.tree.findall("connection"):
            a,b = e.get("from"), e.get("to")
            src = a+"_"+e.get("fromLane")
            dst = b+"_"+e.get("toLane")
            require(src in self.lanes and dst in self.lanes and e.get("state"),e.attrib)
            if a.startswith(":"):
                require((src,dst) not in cont,src)
                cont[src,dst] = e.get("via")
        for e in self.tree.findall("connection"):
            a,b = e.get("from"), e.get("to")
            if a.startswith(":"):
                continue
            node = self.roads[a]["b"]
            require(node==self.roads[b]["a"],(a,b))
            lane, dst = e.attrib["via"], b+"_"+e.get("toLane")
            chain = []
            metres = sec = 0.
            while lane:
                require(lane not in chain and lane.startswith(":"),lane)
                chain.append(lane)
                self.via[lane].append((a,b))
                _,d,v = self.lanes[lane]
                metres += d
                sec += d/v
                lane = cont[lane,dst]
            i, j = int(e.get("fromLane")), int(e.get("toLane"))
            self.turn[a,b].append((i,j,chain))
            if "tl" in e.attrib:
                tl = e.get("tl")
                idx = int(e.get("linkIndex"))
                require(tl==node and self.nodes[node].get("intLanes").split()[idx]==chain[-1]
                        and idx not in self.ctrl[tl], (tl,idx,chain))
                self.ctrl[tl][idx] = (a,b,i,j)
            elif node in self.signals:
                raise ValueError(f"Uncontrolled movement {node}")
            if not self.graph.has_edge(a,b) or sec<self.graph[a][b]["sec"]:
                ang = abs(rotation(self.roads[a]["in"],self.roads[b]["out"]))
                self.graph.add_edge(a,b, metres=metres, sec=sec, angle=ang,
                    cost=sec + self.length[b]/self.speed[b] * (1.45 if self.roads[b]["priority"]<=3 else 1)
                         + 7*(ang>48) + 10*(ang>105) + 10*(a in self.owner))
        require(set(self.via)=={l for l in self.lanes if l.startswith(":")}, "Via coverage")
        require(self.signals.keys()==self.ctrl.keys(), "Signal coverage")
        for node,links in self.ctrl.items():
            n = len(self.nodes[node].findall("request"))
            require(set(links)==set(range(n)), node)
            if final:
                green = set()
                for ph in self.signals[node]:
                    s = ph.get("state")
                    require(len(s)==n and set(s)<=set("Gry") and float(ph.get("duration"))>0,node)
                    active = {i for i in links if s[i]=="G"}
                    require(not any(self.foe(node,i,j) for i in active for j in active),node)
                    green |= active
                require(green==set(links), node)
        main = max(nx.strongly_connected_components(self.graph), key=len)
        self.stats.update(nodes=sum(not n.startswith(":") for n in self.nodes), main=len(main),
            pairs=len(self.turn), connections=sum(map(len,self.turn.values())), signals=len(self.signals),
            phases=sum(map(len,self.signals.values())), controlled=sum(map(len,self.ctrl.values())),
            sources=sorted(x for x in self.graph if not self.graph.in_degree(x)),
            sinks=sorted(x for x in self.graph if not self.graph.out_degree(x)),
            outside=sorted(self.roads.keys()-main))
        self.stats["sites"] = {s:{x:dict(length=self.length[x], bearing=round((90-self.roads[x]["in"])%360),
            main=x in main, successors=sorted(self.graph[x])) for x in site["entries"]} for s,site in self.sites.items()}

    @lru_cache(None)
    def foe(self,n,i,j):
        req = self.nodes[n].findall("request")
        return req[i].get("foes")[::-1][j]=="1" or req[j].get("foes")[::-1][i]=="1"

    @lru_cache(120000)
    def lanes_for(self, route):
        """Backwards lane reachability. Retain a witness on short downstream segments."""
        choices = set(range(self.roads[route[-1]]["lanes"]))
        for a,b in reversed(list(pairwise(route))):
            used = {u for u,v,_ in self.turn[a,b] if any(abs(v-w)*20 <= self.length[b] for w in choices)}
            if not used:
                return ()
            choices = used
        return tuple(sorted(choices))

    @lru_cache(120000)
    def metrics(self, route):
        metres = sum(self.length[x] for x in route)
        seconds = sum(self.length[x]/self.speed[x] for x in route)
        for a,b in pairwise(route):
            link = self.graph[a][b]
            metres += link["metres"]
            seconds += link["sec"]
        return metres,seconds

    def route_check(self, route, lane, start, end):
        require(0<=start<self.length[route[0]] and 0<end<=self.length[route[-1]]
                and (len(route)>1 or end>start), "Endpoint")
        valid = self.lanes_for(route)
        require(valid and (int(lane) in valid if lane!="free" else
                len(valid)==self.roads[route[0]]["lanes"]), (route,lane,valid))
