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
        # The two former one-way accesses at Aardla now share a centre line,
        # as do both directions of the residential pair. Use one carriageway.
        duplicate = {"731963611":"369601539", "29448473#0":"186692635#0",
                     "-29448473#0":"-186692635#0"}
        for x,y in list(duplicate.items()):
            if (not simplify or x not in rename or y not in rename or
                    (parent[self.a[x]],parent[self.b[x]]) != (parent[self.a[y]],parent[self.b[y]])):
                del duplicate[x]
            else:
                rename[x] = y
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
            if k == "110043961#0":
                # Two low-speed urban lanes between the existing Lai curb and
                # median. Shift the approach 0.65 m left, perpendicular to its
                # tangent. Leave the upstream junction at its real centre.
                e.set("numLanes","2")
                e.set("width","2.80")
                ax,ay = s[-2]
                bx,by = s[-1]
                scale = 0.65/math.dist(s[-2],s[-1])
                s[1:] = [(x+(ay-by)*scale,y+(bx-ax)*scale) for x,y in s[1:]]
            if k == "990100130#0":
                e.set("width","2.90")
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
            # Taper into the two successive bends on Sõpruse pst. The old
            # 100 km/h approach led into a 12 m/s connection at Raua.
            limits = {"223138925":22.22,"975401536":19.44,"223105071#0":16.67,
                      "300698760#0":16.67,"182403237#1":19.44,
                      "110043961#0":13.89,"84306102#0":13.89,"990100130#0":13.89}
            if k in limits:
                e.set("speed",str(limits[k]))
            if w in {CROSS,MERGE}:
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
                if (item.get("from"),item.get("to")) == RIVER_TURN:
                    item.set("fromLane","1")
                tls.append(item)
        edge_doc = xml("edges", list(edges.values()))
        for ring in self.rings:
            if not ring & deleted:
                ET.SubElement(edge_doc,"roundabout",edges=" ".join(sorted(ring)))
        con = ET.Element("connections")
        connections = set()
        def add(x,y,i,j):
            if (x,y)==RIVER_TURN:
                i = 1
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
                        if x=="601748718#0" and y=="223586488#0":
                            add(x,y,1,1)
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
                    elif (x,y) in CHANNELS:
                        for i,j in CHANNELS[x,y]:
                            require(i<m and j<capacity,"Receiving lanes "+x)
                            add(x,y,i,j)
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
        change = dict(junctions=groups, deleted=sorted(deleted), chains=chains, parallel=duplicate,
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
    document = ET.parse(folder/"city.net.xml")
    document.find("location").attrib.update(city.geo.attrib)
    programs(document, stage)
    put(stage/NET, document.getroot())
    require(lengths(stage/NET)["short_edges"] == 0, "Final network")
    write_json(stage/"work.json",change)
    write_json(stage/"history.json",history)
    write_json(stage/"delta.json",comparison(census(source/"plain/roundtrip.net.xml"),census(stage/NET)))
    seal(stage,revision=revision, source=sha(source/"manifest.json"), network=sha(stage/NET))
    publish_dir(stage,target)


# Explicit right-to-left channels at rebuilt multi-lane approaches. Each pair
# specifies a real receiving lane. Keep turns in angular order on each arm.
RIVER_TURN = ("110043961#0","990100130#0")
CHANNELS = {
    # Emajõe is the feeder for the protected return. Offer both the through
    # and turn lanes at its first connection, with no last-second crossing.
    ("-990093511#1","110043961#0"):[(0,0),(0,1)],
    # On the rebuilt approaches the shallow left turns still have to
    # depart from the leftmost lane, outside the path of through traffic.
    ("300698760#0","29981177#0"):[(1,0)],
    ("945674250#0","-29980916#3"):[(2,0)],
    ("29974098#0","688104669#0"):[(0,0)],
    ("203857383","688104669#0"):[(0,0),(1,1)],
    ("-997949105#2","601748718#0"):[(0,2)],
    ("-975415113","750716318"):[(1,0)],
    ("117178126","117178128#1"):[(1,0),(2,1)],
    ("117178126","750803290#0"):[(3,1),(4,2)],
    ("203857383","29974100"):[(1,0)],
    ("223105071#0","300698760#0"):[(0,0),(1,1)],
    ("223586488#0","29394275#0"):[(1,0),(2,1)],
    ("223798871","601748717#0"):[(1,0)],
    ("258375156","1033722536#1"):[(1,0),(2,1)],
    ("688104675#0","29981306#0"):[(1,0)],
    ("975401539","975401540#1"):[(1,0),(2,1)],
    ("975401557#0","919352326#0"):[(0,0),(1,1)],
    ("975415099","-126777051#3"):[(1,0)],
    ("975415103","918401797#0"):[(1,0),(2,1)],
    ("975415106#0","32119063#1"):[(1,0)],
    ("990093507","82678899"):[(0,0),(1,1)],
    ("996545975","223643149"):[(1,0),(2,1)],
    ("997391288#0","-29980916#3"):[(1,0)],
}


def programs(doc, stage):
    # For the former merge, run the two through streams together, and keep
    # the two approaches that previously wove into 975415114 strictly apart.
    schedules = {
        "330040907": [(34, ["223600264#0"]),(10, ["223600259#0"]),
                      (9, ["30000952"]),(6, ["-35742163#0"])],
        MERGE: [(36, ["-975415113","299715509"]), (13, ["299715510#0"]),
                (8, ["-32119058#2","32119061#0"])],
        VORU: [(31, [WIDEN,"223572257#9"]), (10, [WIDEN]), (10, ["29981083#5"])],
        MEDIAN: [(33, ["583358448#0","919352326#0"]), (13, ["-207110404#3","-29980174#6"]),
                 (20, ["223138927#0"])],
        CROSS: [(19, ["29394280","29977212#0"]), (24, ["203857391#0"]), (26, ["223586488#0"])],
    }
    record = {}
    for node, phases in schedules.items():
        signal = doc.find(f"tlLogic[@id='{node}']")
        requests = doc.find(f"junction[@id='{node}']").findall("request")
        links = {int(e.get("linkIndex")):e for e in doc.findall("connection") if e.get("tl")==node}
        require(set(links)==set(range(len(requests))), "Control indexing "+node)
        record[node] = dict(before=[p.attrib for p in signal], after=[])
        signal[:] = []
        for seconds, arms in phases:
            active = {i for i,e in links.items() if e.get("from") in arms}
            if node == VORU and len(arms)>1:
                active = {i for i in active if links[i].get("dir")=="s" or links[i].get("from")!=WIDEN}
            protected = set()
            for i in sorted(active, key=lambda i:(links[i].get("dir") not in ("s","r"),i)):
                if all(requests[i].get("foes")[::-1][j]=="0" for j in protected):
                    protected.add(i)
            state = "".join("G" if i in protected else "g" if i in active else "r" for i in range(len(links)))
            yellow = 5 if node=="330040907" else 3
            for duration,s in ((seconds,state),(yellow,state.replace("G","y").replace("g","y")),(2,"r"*len(links))):
                ET.SubElement(signal,"phase",duration=str(duration),state=s)
        record[node]["after"] = [p.attrib for p in signal]
    kalda = "cluster_330041052_330041621_6111528438"
    signal = doc.find(f"tlLogic[@id='{kalda}']")
    left = {int(e.get("linkIndex")) for e in doc.findall("connection")
            if e.get("from")=="601748718#0" and e.get("to")=="223586488#0"}
    require(len(left)==2, "Kalda shared left turn")
    record[kalda] = dict(before=[dict(p.attrib) for p in signal])
    for ph in signal:
        if all(ph.get("state")[j]=="G" for j in left) and float(ph.get("duration"))<13:
            ph.set("duration","13")
    record[kalda]["after"] = [p.attrib for p in signal]
    # A permissive U-turn shared the 8 m receiving lane with fast opposing
    # through traffic. Clear the junction and protect that approach separately.
    river = "GS_cluster_9149543939_980433790"
    signal = doc.find(f"tlLogic[@id='{river}']")
    links = {int(e.get("linkIndex")):e for e in doc.findall("connection") if e.get("tl")==river}
    require([links[i].get("from") for i in range(10)] ==
            ["110043961#0"]*3+["990093508#0"]*4+["84306102#0"]*3 and
            all(links[i].get("to")=="990100130#0" for i in (2,3,4,8)) and
            links[2].get("dir")=="t" and links[2].get("fromLane")=="1" and
            any(e.get("from")=="-990093511#1" and e.get("to")==RIVER_TURN[0] and e.get("toLane")=="1"
                for e in doc.findall("connection")), "Vabaduse movements")
    record[river] = dict(before=[dict(p.attrib) for p in signal], previous_type=signal.get("type"))
    signal.set("type","static")
    signal[:] = []
    # Restore the full side-road service and clearance from R6. The return now
    # waits in its own pocket without blocking vehicles headed along the river.
    for seconds,state,yellow in [(32,"GGrGGggrrr",5),(8,"GGGrrrrrrr",3),(32,"GrrrrrrGGg",5)]:
        amber = state.replace("G","y").replace("g","y")
        clear = "r"*10
        for duration,s in ((seconds,state),(yellow,amber),(2,clear)):
            ET.SubElement(signal,"phase",duration=str(duration),state=s)
    record[river]["after"] = [p.attrib for p in signal]
    write_json(stage/"signals.json",record)
