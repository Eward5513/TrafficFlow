"""Build the Hengli road graph directly from the January 2023 extract."""
from collections import Counter, defaultdict
from decimal import Decimal
from math import atan2, cos, degrees, dist, isfinite, radians
from itertools import pairwise
from xml.etree import ElementTree as ET

import networkx as nx

from .batch import A0, S, csvrows, execute, read, require, write

BOX = (113.916, 22.991, 114.024, 23.060)
# Local WGS84 tangent plane over a ~11 km field. Output and FCD in metres.
PROJECT = dict(lon0=113.91, lat0=22.98, xscale=111375*cos(radians(23.025)), yscale=110744)
CLASSES = {"primary": (6, 60), "secondary": (5, 50), "tertiary": (4, 45),
           "unclassified": (3, 35), "residential": (2, 30), "living_street": (1, 20)}
RING = "150353484"
# Separate carriageway gates. Mid-block cuts introduce no cross-median movements.
SECTIONS = {"1": ["142305910", "490857863"], "3": ["59604041", "490859783"],
            "5": ["59604043", "490859775"], "8": ["490857805", "721085186"],
            "16": ["490859790", "490859791"], "18": ["490857805", "721085186"],
            "20": ["59604043", "490859775"], "22": ["126868348"],
            "26": ["490857970", "402980894"], "27": ["490857805", "721085186"],
            "32": ["272966678", "59604029"]}
SITES = {r["intersection_id"]: r for r in csvrows(S/"intersection_locations.csv")}
ALLOW = "passenger truck bus motorcycle"
# Connecting streets identified by observations on both sides.
ARTERIAL = set("392518870 392518824 149913630 126868349 126868348 721086968 721086969 392518842 392518815 149913627 721086972 830790063 59604038 976870001".split())


def project(lon, lat):
    return ((float(lon)-PROJECT["lon0"])*PROJECT["xscale"],
            (float(lat)-PROJECT["lat0"])*PROJECT["yscale"])


def fitted(s):
    return project(SITES[s]["estimated_lon"], SITES[s]["estimated_lat"])


def scan(path):
    sizes, short, special = [], {}, Counter()
    count = 0
    for _, e in ET.iterparse(path):
        if e.tag == "lane":
            continue
        if e.tag == "edge":
            kind = e.get("function", "normal")
            if kind == "normal":
                count += 1
                require(e.findall("lane"), e.attrib)
                for lane in e.findall("lane"):
                    x = Decimal(lane.attrib["length"])
                    require(x.is_finite() and x > 0, lane.attrib)
                    sizes.append(x)
                    if x < Decimal("5.00"):
                        short.setdefault(e.get("id"), {})[lane.get("id")] = str(x)
            else:
                special[kind] += 1
                special[kind+"_lanes"] += len(e.findall("lane"))
        e.clear()
    return dict(edges=count, lanes=len(sizes), minimum=str(min(sizes)), special=special,
                short=short, short_edges=len(short), short_lanes=sum(map(len, short.values())))


def tags(e):
    return {t.get("k"): t.get("v") for t in e.findall("tag")}


def extract(folder, fds):
    execute(["osmium", "extract", "-b", ",".join(map(str, BOX)), "-s", "complete_ways",
             S/"dongguan_buffer.osm.pbf", "-o", "study.osm"], folder, "extract", fds)
    nodes, ways, lights = {}, {}, set()
    excluded = Counter()
    for _, e in ET.iterparse(folder/"study.osm"):
        if e.tag not in ("way", "relation", "node"):
            continue
        key = e.get("id")
        t = tags(e)
        if e.tag == "node":
            a,b = float(e.get("lon")), float(e.get("lat"))
            if BOX[0] <= a <= BOX[2] and BOX[1] <= b <= BOX[3]:
                nodes[key] = project(a,b)
                if t.get("highway") == "traffic_signals":
                    lights.add(key)
        elif e.tag == "way" and "highway" in t:
            h = t["highway"]
            if key in {"434713024", "795680249", "795680310", "795679937"}:
                # Redundant crescent at 10 and parallel local frontages at 17.
                excluded["local_frontage"] += 1
            elif (h.removesuffix("_link") in CLASSES and t.get("area") != "yes"
                and t.get("motor_vehicle", t.get("access")) not in ("private", "no")):
                ways[key] = (t, [n.get("ref") for n in e.findall("nd")])
            else:
                excluded[h] += 1
        e.clear()
    # The untagged oval is stored clockwise. Use a circulating CCW roadway.
    t, ring = ways[RING]
    ways[RING] = (dict(t, oneway="yes", lanes="2", junction="roundabout"), ring[::-1])
    ways["south_entry"] = (dict(highway="secondary_link", oneway="yes", lanes="2"),
                           ["7442404978", "1632774549"])
    marks = defaultdict(set)
    for s, row in SITES.items():
        here = fitted(s)
        if s not in SECTIONS:
            for n in row["node_hypotheses"].split("|")[0].split():
                marks[n].add(s)
            continue
        for w in SECTIONS[s]:
            _, seq = ways[w]
            candidates = []
            for j,(a,b) in enumerate(pairwise(seq)):
                if a not in nodes or b not in nodes:
                    continue
                x,y = nodes[a]
                u,v = nodes[b][0]-x, nodes[b][1]-y
                t = max(0, min(1, ((here[0]-x)*u+(here[1]-y)*v)/max(u*u+v*v, 1e-8)))
                p = (x+t*u,y+t*v)
                candidates.append((dist(p,here),j,p))
            gap,j,p = min(candidates)
            require(gap < 45, (s,w,gap))
            n = min(seq[j:j+2], key=lambda k: dist(nodes[k],p))
            if dist(p,nodes[n]) > 25:
                n = "cut_"+s+"_"+w
                nodes[n] = p
                seq.insert(j+1,n)
            marks[n].add(s)
    # Prune unrelated fragments cut off by the study boundary. No spatial snapping.
    graph = nx.Graph()
    refs = Counter()
    for w,(t,seq) in ways.items():
        refs.update(seq)
        for a,b in pairwise(seq):
            if a in nodes and b in nodes and a != b:
                graph.add_edge(a,b)
    keep = max(nx.connected_components(graph), key=len)
    # Remove tiny dangling property entrances. Retain the connecting street grid.
    roads = []
    for w,(t,seq) in ways.items():
        h = t["highway"]
        link = h.endswith("_link")
        pr, kmh = CLASSES[h.removesuffix("_link")]
        oneway = t.get("oneway", "yes" if t.get("junction") == "roundabout" else "no")
        if oneway == "-1":
            seq = seq[::-1]
        one = oneway in ("-1","1","true","yes")
        lanes = (3 if one and pr>=5 and not link else 2 if w in ARTERIAL or
                 pr>=5 and not link or pr==4 and one and not link else 1)
        if t.get("lanes","").isdigit():
            lanes = max(1, int(t["lanes"])//(1 if one else 2))
        if w in ARTERIAL:
            lanes = max(lanes,2)
            kmh = max(kmh,40)
            pr = max(4,pr)
        if w in ("392513691", "59604031", "795679897"):
            # At 24, 23 and 17 the missing departure/receiving lanes otherwise
            # concentrate 1249, 726 and 650 peak hour vehicles on a single lane.
            lanes = 2
        if t.get("maxspeed","").isdigit():
            kmh = int(t["maxspeed"])
        if w == RING:
            kmh, pr = 30, 8
        if link:
            kmh = min(kmh,35)
        chain = []
        for j,n in enumerate(seq):
            if n not in keep:
                chain = []
                continue
            if chain and n == chain[-1]:
                continue
            chain.append(n)
            if refs[n]>1 or marks.get(n) or j==len(seq)-1 or seq[j+1] not in keep:
                if len(chain)>=2 and chain[0] != n:
                    length = sum(dist(nodes[a],nodes[b]) for a,b in pairwise(chain))
                    if not (pr<=3 and length<55 and min(graph.degree(n),graph.degree(chain[0]))==1
                            and not marks.get(n) and not marks.get(chain[0])):
                        for d in (["f"] if one else ["f","b"]):
                            roads.append(dict(id=w+"_"+str(j)+d, way=w, geom=chain if d=="f" else chain[::-1],
                                              lanes=lanes, priority=pr, speed=round(kmh/3.6,2), metres=length,
                                              layer=t.get("layer","0"), one=one))
                chain = [n]
    write(folder/"selection.json", dict(project=PROJECT, box=BOX, excluded=excluded, classes=CLASSES,
          marks={k:sorted(v) for k,v in marks.items()}, signals=sorted(lights), ways=len(ways),
          components=nx.number_connected_components(graph), retained_nodes=len(keep),
          restrictions=[v for v in read(A0/"restrictions.json") if v["in_window"]]))
    return nodes, roads, marks, lights


def angle(pts):
    (x,y),(u,v) = pts
    return degrees(atan2(v-y,u-x))


def rotation(a,b):
    return (b-a+180)%360-180


def write_xml(el, path):
    ET.indent(el)
    ET.ElementTree(el).write(path, encoding="utf-8", xml_declaration=True)


def movements(x, turns, by, con):
    """Fan out right to left. Use receiving lanes, prevent U-turns across the median."""
    e = by[x]
    m = e["lanes"]
    angles = [(rotation(e["in"],by[y]["out"]),y) for y in turns
              if by[y]["b"] != e["a"] and (e["way"],by[y]["way"]) not in
              {("254641431","795679904"), ("254641431","228364808"),
               ("830749622","830749621"),("150352146","830749622")}]
    valid = sorted((a,y) for a,y in angles if abs(a)<145)
    if not valid:
        return
    through = min(valid, key=lambda p: abs(p[0])-3*by[p[1]]["priority"])
    for a,y in valid:
        n = by[y]["lanes"]
        if (a,y) == through:
            count = min(m,n)
            right = max(0,min(m-count, int(a>35)))
            incoming = range(right,right+count)
            outgoing = range(count)
        else:
            count = 1
            if (e["way"],by[y]["way"]) in {
                    ("392513646","272966673"), ("392513633","490859793"),
                    ("59604043","392518870"), ("149907396","795679727"),
                    ("976870003","228364808"), ("234385636","973299351")}:
                count = min(m,n,2)
            if abs(a)<110 and min(m,n)>=2 and (e["way"] == "59604029" and by[y]["way"] == "south_entry"
                                                  or e["way"] == RING or by[y]["way"] == RING):
                count = 2
            left = a>through[0]
            incoming = range(m-count,m) if left else range(count)
            outgoing = range(n-count,n) if left else range(count)
        for i,j in zip(incoming,outgoing):
            ET.SubElement(con, "connection", {"from":x,"to":y,"fromLane":str(i),"toLane":str(j)})


def build(folder, fds):
    nodes, roads, marks, lights = extract(folder, fds)
    # Contract only via an existing at-grade connecting segment. Never union by proximity.
    groups = nx.utils.UnionFind()
    merges, scans = [], []
    def join(e, why):
        u,v = e["geom"][0], e["geom"][-1]
        if groups[u] != groups[v]:
            groups.union(u,v)
            merges.append(dict(a=u,b=v,reason=why,edge=e["id"]))
    for step in range(24):
        if step == 1:
            # 28-20-2 and 2-20-5 repeatedly observed in both directions. The
            # crossing inferred here is at grade on two sides of the same road.
            med = sorted(n for n,v in marks.items() if "20" in v)
            require(len(med)==2 and dist(*[nodes[n] for n in med])<35, med)
            join(dict(geom=med,id="median20"), "T intersection opening at 20")
            for e in roads:
                if e["metres"] < 42 and e["way"] != RING and e["layer"]=="0":
                    join(e,"connected junction or median")
        xyz = {}
        for e in roads:
            for k in (e["geom"][0], e["geom"][-1]):
                xyz.setdefault(groups[k],[]).append(k)
        xyz = {k: sorted(set(v)) for k,v in xyz.items()}
        pos = {k:tuple(sum(nodes[n][i] for n in seq)/len(seq) for i in (0,1)) for k,seq in xyz.items()}
        by, incoming, outgoing, sites = {}, defaultdict(list), defaultdict(list), defaultdict(list)
        for e in roads:
            g = e["geom"]
            a,b = groups[g[0]],groups[g[-1]]
            if a==b:
                continue
            pts = [pos[a]]
            for p in (nodes[n] for n in g[1:-1]):
                if min(dist(p,pos[a]),dist(p,pos[b])) > (22 if step and e["way"]!=RING else 1):
                    pts.append(p)
            pts.append(pos[b])
            x = e["id"] if not step else "h"+e["id"]
            by[x] = dict(e, a=a,b=b,pts=pts, **{"in":angle(pts[-2:]),"out":angle(pts[:2])})
            incoming[b].append(x)
            outgoing[a].append(x)
        for k,seq in xyz.items():
            for n in seq:
                for s in marks.get(n,()):
                    if k not in sites[s]:
                        sites[s].append(k)
        sub = folder/f"compile_{step:02}"
        sub.mkdir()
        nd, ed, con = ET.Element("nodes"), ET.Element("edges"), ET.Element("connections")
        signals = {}
        controlled = {k for s,ks in sites.items() for k in ks if s not in SECTIONS or s in ("20","32")}
        for k in sorted(incoming.keys() | outgoing.keys()):
            x,y = pos[k]
            inc = incoming[k]
            ring = any(by[i]["way"]==RING for i in inc+outgoing[k])
            signal = any(dist(pos[k],nodes[n]) < 36 for n in lights)
            major = sum(by[i]["priority"]>=4 for i in inc)
            use = len(inc)>=2 and len(outgoing[k])>=2 and not ring and (
                signal or step and (k in controlled or major>=3))
            if use:
                signals[k] = dict(osm=signal, nearby=[s for s,j in sites.items() if k in j], arms=inc)
            ET.SubElement(nd,"node",id=k,x=f"{x:.3f}",y=f"{y:.3f}",type="traffic_light" if use else "priority")
        for x,e in sorted(by.items()):
            ET.SubElement(ed,"edge", {"id":x, "from":e["a"], "to":e["b"], "priority":str(e["priority"]),
                "numLanes":str(e["lanes"]), "speed":str(e["speed"]), "allow":ALLOW,
                "spreadType":"center" if e["one"] else "right",
                "shape":" ".join(f"{p:.3f},{q:.3f}" for p,q in e["pts"])})
            if step:
                movements(x, outgoing[e["b"]], by, con)
        args = ["netconvert","-n","plain.nod.xml","-e","plain.edg.xml","--offset.disable-normalization",
                "--no-turnarounds","--junctions.join","false","--geometry.remove","false",
                "--tls.guess","false","--tls.join","false","--tls.yellow.time","4",
                "--junctions.corner-detail","5","--junctions.limit-turn-speed","5.5","-o","base.net.xml"]
        for name,el in (("nod",nd),("edg",ed),("con",con)):
            write_xml(el,sub/f"plain.{name}.xml")
        if step:
            args += ["-x","plain.con.xml"]
        execute(args,sub,"netconvert",fds)
        check = scan(sub/"base.net.xml")
        scans.append(write(sub/"lengths.json",check))
        if not step:
            continue
        if not check["short"]:
            break
        for x in check["short"]:
            join(by[x],"compiled short lane "+str(step))
    require(not check["short"] and set(sites)==set(SITES), (check["short"],sites.keys()))
    selected = {}
    for s,gates in sites.items():
        approaches = [x for g in gates for x in incoming[g] if s not in SECTIONS
                      or by[x]["way"] in SECTIONS[s] or s in ("20","32")]
        require(approaches, (s,gates))
        selected[s] = dict(gates=gates, entries=approaches, source=SITES[s]["status"],
                           offset=[round(dist(pos[g],fitted(s)),2) for g in gates],
                           node_hypotheses=SITES[s]["node_hypotheses"], fitted=fitted(s))
    write(folder/"geometry.json",dict(roads=by, sites=selected, signals=signals, merges=merges,
          compiles=[{k:v for k,v in c.items() if k!="short"} for c in scans], final=sub.name))
    from .topology import Graph
    compiled = Graph(sub/"base.net.xml", read(folder/"geometry.json"))
    write(folder/"topology.json",compiled.stats)
    return sub/"base.net.xml"


def geometry(rev, fd):
    from .batch import A, PIN, stage, sources, tools
    return stage(A/rev/"streets", dict(source=PIN, implementation=sources("streets.py","topology.py"),
                 tools=tools()), lambda f: build(f,(fd,)))


if __name__ == "__main__":
    import re
    import sys
    from .batch import initialize, lock, preflight
    revision, = sys.argv[1:]
    require(re.fullmatch("R[0-9]+", revision), revision)
    with lock("controller") as fd:
        preflight()
        initialize()
        geometry(revision, fd)
