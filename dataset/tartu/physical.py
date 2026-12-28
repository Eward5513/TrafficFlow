"""Rebuild connected groups of short roads, junctions, rings and through roads in PlainXML."""
import math
import shutil
from collections import defaultdict
from copy import deepcopy
from xml.etree import ElementTree as ET

from experiment_archive import sha
from .common import part, write_json
from .network import points
from .rebuild import NET, convert, lengths
from .scan import require
from .simulation import publish_dir, seal, verify
from .variant import census, comparison

MEDIAN = "330036700"
CROSS = "329983478"
MERGE = "3037609364"
VORU = "330045874"
WIDEN = "-583357509#3"


def put(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def xml(tag, children):
    result = ET.Element(tag)
    result.extend(children)
    return result


def angle(a, b, c):
    x, y = b[0]-a[0], b[1]-a[1]
    u, v = c[0]-b[0], c[1]-b[1]
    return math.degrees(math.atan2(x*v-y*u, x*u+y*v))


def location(e):
    return float(e.get("x")), float(e.get("y"))


class StreetMap:
    def __init__(self, source):
        self.source = source
        self.plain = source/"plain"
        self.nodes = {e.get("id"):e for e in ET.parse(self.plain/"base.nod.xml").findall("node")}
        orig = ET.parse(source/NET)
        self.geo = orig.find("location")
        self.length = {e.get("id"):float(e.find("lane").get("length")) for e in orig.findall("edge")
                       if not e.get("function")}
        self.e = {e.get("id"):e for e in ET.parse(self.plain/"base.edg.xml").findall("edge")}
        require(self.e.keys() == self.length.keys(), "Plain export changed roads")
        self.a = {x:e.get("from") for x,e in self.e.items()}
        self.b = {x:e.get("to") for x,e in self.e.items()}
        self.xy = {i:location(n) for i,n in self.nodes.items()}
        self.shapes = {x:points(e.get("shape")) if "shape" in e.attrib else
                       [self.xy[self.a[x]],self.xy[self.b[x]]] for x,e in self.e.items()}
        self.rings = [set(r.get("edges").split()) for r in orig.findall("roundabout")]
        self.signals = ET.parse(self.plain/"base.tll.xml").getroot()
        self.inc, self.out = defaultdict(set), defaultdict(set)
        self.next, self.prev = defaultdict(set), defaultdict(set)
        self.turns = defaultdict(list)
        for x in self.e:
            self.inc[self.b[x]].add(x)
            self.out[self.a[x]].add(x)
        for c in ET.parse(self.plain/"base.con.xml").findall("connection"):
            x, y = c.get("from"), c.get("to")
            self.next[x].add(y)
            self.prev[y].add(x)
            self.turns[x,y].append(c)
        require(len(self.turns) == len({(c.get("from"),c.get("to")) for c in orig.findall("connection")
                                      if c.get("from") in self.e}), "Turn export")

    def chains(self, deleted):
        """Suppress only geometry nodes, in both directions together. No side access or U turn."""
        exclude = deleted | set.union(*self.rings) | {WIDEN}
        continuation = {}
        for n in self.nodes:
            incoming, outgoing = self.inc[n], self.out[n]
            if (self.nodes[n].get("tl") or not incoming or not outgoing or (incoming|outgoing)&exclude or
                    len({self.a[x] for x in incoming}|{self.b[x] for x in outgoing}) != 2):
                continue
            pairs = [(x,y) for x in incoming for y in self.next[x]]
            if len(pairs) != len(incoming) or {y for x,y in pairs} != outgoing:
                continue
            if all(self.next[x] == {y} and self.prev[y] == {x} and self.a[x] != self.b[y]
                   and self.e[x].get("numLanes") == self.e[y].get("numLanes")
                   and self.e[x].get("disallow") == self.e[y].get("disallow")
                   and self.e[x].get("allow") == self.e[y].get("allow")
                   and abs(angle(self.shapes[x][-2], self.xy[n], self.shapes[y][1])) <= 60
                   for x,y in pairs):
                continuation.update(pairs)
        groups = {}
        for start in sorted(continuation.keys()-set(continuation.values())):
            seq = [start]
            while seq[-1] in continuation:
                seq.append(continuation[seq[-1]])
            if self.a[start] != self.b[seq[-1]]:
                groups[max(seq,key=self.length.get)] = seq
        return groups

    def cluster(self, deleted):
        adjacency = defaultdict(set)
        for x in deleted:
            adjacency[self.a[x]].add(self.b[x])
            adjacency[self.b[x]].add(self.a[x])
        parent, groups = {i:i for i in self.nodes}, {}
        for i in sorted(adjacency):
            if parent[i] in groups:
                continue
            component, stack = set(), [i]
            while stack:
                j = stack.pop()
                if j not in component:
                    component.add(j)
                    stack.extend(adjacency[j]-component)
            rank = [MEDIAN, CROSS, MERGE, VORU]
            key = min(component, key=lambda n:(rank.index(n) if n in rank else len(rank),
                      not self.nodes[n].get("tl"), -len(self.inc[n]|self.out[n]), n))
            groups[key] = sorted(component)
            parent.update(dict.fromkeys(component,key))
        return parent, groups

    def contract(self, folder, deleted, simplify):
        # Closing a ring or median also absorbs any chord with both ends in that junction.
        for ring in self.rings:
            if deleted & ring or (simplify and sum(self.length[x] for x in ring) < 105):
                deleted.update(ring)
        parent, groups = self.cluster(deleted)
        deleted.update(x for x in self.e if parent[self.a[x]] == parent[self.b[x]])
        chains = self.chains(deleted) if simplify else {}
        for k,seq in list(chains.items()):
            if parent[self.a[seq[0]]] == parent[self.b[seq[-1]]]:
                del chains[k]
        rename = {x:k for k,seq in chains.items() for x in seq}
        rename.update({x:x for x in self.e if x not in deleted and x not in rename})
        xy = dict(self.xy)
        rebuild_tls = set()
        for k,ns in groups.items():
            arms = [i for i in ns if (self.inc[i]|self.out[i])-deleted]
            require(arms, "Isolated region "+k)
            xy[k] = tuple(round(sum(self.xy[i][j] for i in arms)/len(arms),2) for j in (0,1))
            rebuild_tls.update(self.nodes[i].get("tl") for i in ns if self.nodes[i].get("tl"))
        shape, edges, live = {}, {}, set()
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for k in sorted(set(rename.values())):
            seq = chains.get(k,[k])
            first,last = seq[0],seq[-1]
            u,w = parent[self.a[first]],parent[self.b[last]]
            live.update([u,w])
            incoming[w].append(last)
            outgoing[u].append(first)
            e = edges[k] = deepcopy(self.e[k])
            e.set("from",u)
            e.set("to",w)
            s = list(self.shapes[first])
            for nxt in seq[1:]:
                s[-1] = self.xy[self.a[nxt]]
                s.extend(self.shapes[nxt][1:])
            if len(seq)>1:
                speed = sum(self.length[x] for x in seq)/sum(self.length[x]/float(self.e[x].get("speed")) for x in seq)
                e.set("speed",f"{speed:.2f}")
            for node in (u,w):
                if node in groups:
                    # Extend along the road into the new junction. Drop vertices inside the old stop area.
                    radius = math.dist(s[0],xy[node])
                    while len(s)>2 and math.dist(s[1],xy[node]) < max(radius+2, 7):
                        s.pop(1)
                    s[0] = xy[node]
                s.reverse()
            if len(seq)>1 or u in groups or w in groups:
                e.set("shape"," ".join(f"{x:.2f},{y:.2f}" for x,y in s))
                for lane in list(e.findall("lane")):
                    e.remove(lane)
                for param in list(e.findall("param")):
                    e.remove(param)
            shape[k] = s
            if k == WIDEN:
                e.set("numLanes","2")
                e.set("speed","13.89")
            if w == CROSS:
                e.set("speed",str(min(float(e.get("speed")),13.89)))
        nodes = xml("nodes",[deepcopy(self.geo)])
        for n in sorted(live):
            el = deepcopy(self.nodes[n])
            if n in groups or el.get("tl") in rebuild_tls:
                was_light = any(self.nodes[i].get("tl") for i in groups.get(n,[n]))
                mode = "traffic_light" if was_light or n == CROSS else "priority"
                el = ET.Element("node", id=n, x=str(xy[n][0]), y=str(xy[n][1]), type=mode)
            nodes.append(el)
        tls = ET.Element("tlLogics")
        for el in self.signals:
            if el.get("id" if el.tag=="tlLogic" else "tl") not in rebuild_tls:
                item = deepcopy(el)
                for k in ["from","to"]:
                    if k in item.attrib:
                        item.set(k,rename[item.get(k)])
                tls.append(item)
        edge_doc = xml("edges", list(edges.values()))
        for ring in self.rings:
            if not ring & deleted:
                ET.SubElement(edge_doc,"roundabout",edges=" ".join(sorted(ring)))
        con = ET.Element("connections")
        connections = set()
        def add(x,y,i,j):
            key = (rename[x],rename[y],str(i),str(j))
            if key not in connections:
                connections.add(key)
                el = ET.SubElement(con,"connection",{"from":key[0],"to":key[1],"fromLane":key[2],"toLane":key[3]})
                if y == WIDEN:
                    el.set("toLane", "1" if x == "583357509#0" else "0")
        for n in sorted(live):
            for x in incoming[n]:
                if n not in groups:
                    for y in sorted(self.next[x]):
                        for t in self.turns[x,y]:
                            add(x,y,t.get("fromLane"),t.get("toLane"))
                    continue
                # Boundary exits reachable along the former directed turns, including same-arm returns.
                seen, stack = set(), list(self.next[x])
                while stack:
                    y = stack.pop()
                    if y not in seen:
                        seen.add(y)
                        if y in deleted:
                            stack.extend(self.next[y]-seen)
                targets = seen & set(outgoing[n])
                require(targets or not self.next[x], "Lost exit "+x)
                m = int(edges[rename[x]].get("numLanes"))
                approach = shape[rename[x]][-2]
                for y in sorted(targets):
                    capacity = int(edges[rename[y]].get("numLanes"))
                    a = angle(approach,xy[n],shape[rename[y]][1])
                    if self.a[x] == self.b[y] and abs(a)>115:
                        a = 180
                    if x == WIDEN:
                        add(x,y,int(y != "-223572257#11"),0)
                    elif abs(a)<42 or len(targets)==1:
                        for j in range(min(m,capacity)):
                            add(x,y,j,j)
                    elif a>0:
                        add(x,y,m-1,capacity-1)
                    else:
                        add(x,y,0,0)
        for name,doc in [("nod",nodes),("edg",edge_doc),("con",con),("tll",tls)]:
            put(folder/f"city.{name}.xml",doc)
        shutil.copyfile(self.plain/"base.typ.xml",folder/"city.typ.xml")
        change = dict(junctions=groups, deleted=sorted(deleted), chains=chains,
                      removed_signals=sorted(rebuild_tls), remaining_rings=len(edge_doc.findall("roundabout")),
                      edges=len(edges), connections=len(con), simplified=simplify)
        write_json(folder/"work.json",change)
        return change

    def compile(self, folder, deleted, simplify):
        change = self.contract(folder, deleted, simplify)
        result = convert(folder, ["-n","city.nod.xml","-e","city.edg.xml","-x","city.con.xml",
                                  "-t","city.typ.xml","-i","city.tll.xml"], "city.net.xml")
        print(folder.name,change["edges"],len(change["junctions"]),len(change["chains"]),
              result["minimum"], result["short_edges"],flush=True)
        require(change["edges"] == result["edges"], "Compiler changed road count")
        return result, change


def build(root, revision):
    target = root/"physical"/revision
    if target.exists():
        return verify(target)
    stage = part(target)
    stage.mkdir(parents=True)
    source = root/"source"
    city = StreetMap(source)
    deleted = set(lengths(source/NET)["short"])
    history = []
    for label in ("short", "extended"):
        while True:
            folder = stage/f"{label}_{len(history):02d}"
            folder.mkdir()
            result, change = city.compile(folder, deleted, label=="extended")
            history.append(dict(folder=folder.name, total=result["edges"], short=result["short_edges"],
                                minimum=result["minimum"], rings=change["remaining_rings"]))
            if not result["short"]:
                break
            require(set(result["short"])-deleted, "Contraction stalled")
            for k in result["short"]:
                deleted.update(change["chains"].get(k,[k]))
    (stage/"network").mkdir()
    shutil.copyfile(folder/"city.net.xml",stage/NET)
    write_json(stage/"work.json",change)
    write_json(stage/"history.json",history)
    write_json(stage/"delta.json",comparison(census(source/"plain/roundtrip.net.xml"),census(stage/NET)))
    seal(stage,revision=revision, source=sha(source/"manifest.json"), network=sha(stage/NET))
    publish_dir(stage,target)
