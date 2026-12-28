"""Structure-only census. No demand or named sites enter the geometric search."""
import math
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path
from xml.etree import ElementTree as ET

from .common import write_json
from .network import paths, points, read_net
from .scan import require, tables
from .simplify_source import dump, roots

LIMITS = [.2, 1, 5, 10, 20, 30, 50, None]


def quant(values):
    xs = sorted(values)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), **{str(p): xs[round((len(xs)-1)*p/100)] for p in (0, 5, 25, 50, 75, 95, 99, 100)}}


def signatures(net):
    _, inside, lanes, owners, _, _, turns, links, _ = net
    for (a, b), rows in sorted(turns.items()):
        for c in rows:
            found = list(paths(c, (b, c["toLane"]), inside, lanes, owners, links))
            require(found, str(c))
            for chain, ok in found:
                yield a, b, chain, ok, c


def extract(out, raw_net):
    raw, _, v = roots()
    info, ref = tables(raw)
    file = v/"network/osm.net.xml"
    old = read_net(Path(raw_net))
    net = read_net(file)
    ext, inside, lanes, _, _, xy, _, _, meta = net
    require(len(ext) == 6760 and len(inside) == 22675 and ext == old[0] and lanes == old[2]
            and set(ext) == set(ref) and len(info) == 4718 and all(
                (ext[k]["from"], ext[k]["to"], ref[k]["points"]) == (r["source"], r["target"], r["points"])
                for k, r in info.items()), "Network and CSV identity")
    orig = {(a, b, tuple(chain), ok, c["dir"]): c for a, b, chain, ok, c in signatures(old)}
    detail = list(signatures(net))
    current = {(a, b, tuple(chain), ok, c["dir"]): c for a, b, chain, ok, c in detail}
    require(orig.keys() == current.keys() and len(detail) == len(current), "Calibration/F2 turns differ")
    delta = [[orig[k], current[k]] for k in orig if orig[k] != current[k]]
    del old
    signals, junction, tags, lane_data, internal_connections = {}, {}, [], {}, []
    for _, el in ET.iterparse(file):
        r = el.attrib
        if el.tag == "phase":
            continue
        if el.tag == "lane":
            lane_data[r["id"]] = r
            require("changeLeft" not in r and "changeRight" not in r, "Review lateral permissions")
        if el.tag == "junction":
            junction[r["id"]] = r
        if el.tag == "tlLogic":
            require(r["id"] not in signals, "Multiple programs")
            signals[r["id"]] = [r, [x.attrib for x in el.findall("phase")]]
        if el.tag == "roundabout":
            tags.append(r)
        if el.tag == "connection" and r["from"] in inside:
            internal_connections.append(r)
        el.clear()
    dump(out/"attributes.json.gz", dict(lanes=lane_data, junctions=junction, edges=ext, tags=tags,
                                        internal_connections=internal_connections, signals=signals))
    allowed, succ, pred = defaultdict(list), defaultdict(set), defaultdict(set)
    for (edge, idx), (lane, ok) in lanes.items():
        if edge in ext and ok:
            allowed[edge].append(lane)
    by_pair, turns = defaultdict(list), []
    for a, b, chain, ok, c in detail:
        require(ext[a]["to"] == ext[b]["from"], str(c))
        phase = ""
        if "tl" in c:
            phase = "".join(p["state"][int(c["linkIndex"])] for p in signals[c["tl"]][1])
        turns.append([a, b, chain, ok, c, phase])
        if ok:
            succ[a].add(b)
            pred[b].add(a)
            by_pair[a, b].append((chain, c))
    dump(out/"turns.json.gz", turns)
    roads, incoming, outgoing = {}, defaultdict(list), defaultdict(list)
    for k, r in sorted(ext.items()):
        u, w = r["from"], r["to"]
        shape = points(r["shape"]) if "shape" in r else [xy[u], xy[w]]
        attrs = [lane_data[x] for x in allowed[k]]
        length = [float(x["length"]) for x in attrs]
        incoming[w].append(k)
        outgoing[u].append(k)
        roads[k] = dict(u=u, v=w, name=r.get("name", ""), kind=r.get("type", ""), shape=shape,
                        geom=sum(math.dist(x, y) for x, y in pairwise(shape)),
                        lanes=allowed[k], speeds=[float(x["speed"]) for x in attrs],
                        length=length, m=max(length, default=None), observed=k in info,
                        pred=sorted(pred[k]), succ=sorted(succ[k]))
    nodes = {x: dict(xy=xy[x], kind=junction[x]["type"], enter=incoming[x], leave=outgoing[x])
             for x in sorted(incoming.keys() | outgoing.keys())}
    dump(out/"roads.json.gz", roads)
    dump(out/"nodes.json.gz", nodes)
    length = {}
    for label, subset in [("all", roads), ("observed", info)]:
        lens = [roads[e]["length"] for e in subset if roads[e]["length"]]
        length[label] = dict(longest=quant(map(max, lens)), shortest=quant(map(min, lens)),
                             lanes=quant(x for z in lens for x in z), multi=sum(len(z)>1 for z in lens),
                             spread=quant(max(z)-min(z) for z in lens if len(z)>1),
                             unequal=sum(max(z)>min(z) for z in lens),
                             counts={str(t): sum(t is None or max(z)<=t for z in lens) for t in LIMITS})
    controls = {k: dict(type=nodes[k]["kind"], program=signals.get(k),
                        links=[c for *_, c, phase in turns if c.get("tl") == k])
                for k in ("330036700", "8538627061", "3037609364")}
    write_json(out/"network.json", dict(**meta, junctions=len(junction), external_nodes=len(nodes),
               junction_types=Counter(j["type"] for j in junction.values()), controls=controls,
               legal_pairs=len(by_pair), legal_paths=sum(map(len, by_pair.values())),
               denied=[e for e in roads if not allowed[e]], raw_vs_release_turn_delta=0,
               changes=delta, tls=len(signals), signal_paths=sum(bool(r[-1]) for r in turns),
               no_green=[r for r in turns if r[-1] and not set(r[-1]) & set("gG")], lengths=length))
    return roads, nodes, tags, by_pair


def angle(a, b):
    return math.degrees(math.atan2(b[1]-a[1], b[0]-a[0])) % 360


def gap(a, b):
    return abs((a-b+180) % 360-180)


def bearing(r, toward=False):
    line = r["shape"][::-1] if toward else r["shape"]
    return angle(line[0], next((p for p in line if math.dist(p, line[0]) >= 10), line[-1]))


def arms(roads, entry, leave):
    # Pair opposing directions of the same physical arm, preferring a common
    # outside node, then near-parallel outward headings. Never join two inlets.
    left = {a: bearing(roads[a], True) for a in entry}
    right = {b: bearing(roads[b]) for b in leave}
    options = sorted((roads[a]["u"] != roads[b]["v"], gap(x, y), a, b)
                     for a, x in left.items() for b, y in right.items())
    result = []
    for distinct, diff, a, b in options:
        if a in left and b in right and (diff <= 40 or (not distinct and diff <= 85)):
            result.append([a, b, left.pop(a), right.pop(b)])
    return result + [[a, None, x, None] for a, x in left.items()] + [[None, b, None, y] for b, y in right.items()]


def rings(roads, nodes, tagged):
    # Enumerate canonical simple cycles with a physical length budget. Bound
    # pruning uses only the road geometry, never lane lengths or turn counts.
    found = set()
    for root in nodes:
        def walk(u, route, seen, length):
            for e in nodes[u]["leave"]:
                r = roads[e]
                v = r["v"]
                size = length+r["geom"]
                if size > 650 or v < root:
                    continue
                if v == root:
                    if len(route) >= 2:
                        found.add(tuple(route+[e]))
                elif v not in seen and len(route) < 23:
                    walk(v, route+[e], seen | {v}, size)
        walk(root, [], {root}, 0)
    for edges in tagged:
        ordered = {roads[e]["u"]: e for e in sorted(edges)}
        if len(ordered) != len(edges):
            continue
        u, seq = min(ordered), []
        while u in ordered:
            e = ordered.pop(u)
            seq.append(e)
            u = roads[e]["v"]
        if not ordered and u == roads[seq[0]]["u"]:
            found.add(tuple(seq))
    return sorted(found)


def inventory(out, raw_net):
    roads, nodes, tags, moves = extract(out, raw_net)
    tagged = {frozenset(t["edges"].split()) for t in tags}
    candidates, census = [], []
    incident = {u: set(n["enter"]+n["leave"]) for u, n in nodes.items()}
    links = defaultdict(list)
    for e, r in roads.items():
        links[r["u"], r["v"]].append(e)
    neigh = {u: {roads[e]["u"] for e in n["enter"]} | {roads[e]["v"] for e in n["leave"]}
             for u, n in nodes.items()}
    ring_edges = set()

    def site(kind, edges, reasons, **facts):
        zone = set(edges)
        verts = sorted({roads[e][k] for e in zone for k in ("u", "v")})
        rim = set.union(*(incident[u] for u in verts))-zone
        ins = sorted(e for e in rim if roads[e]["v"] in verts)
        outs = sorted(e for e in rim if roads[e]["u"] in verts)
        tls = sorted(u for u in verts if nodes[u]["kind"].startswith("traffic_light"))
        span = max((math.dist(nodes[a]["xy"], nodes[b]["xy"]) for a, b in combinations(verts, 2)), default=0)
        if len(tls)>1 and set(tls) != {"330036700", "8538627061"}:
            reasons.append("independent_controls")
        if not ins or not outs:
            reasons.append("terminal")
        if any(not roads[e]["lanes"] or not roads[e]["pred"] or not roads[e]["succ"] for e in zone):
            reasons.append("missing_passage")
        if any(any(k in roads[e]["kind"] for k in ("motorway", "rail", "tunnel", "bridge"))
               or any(len(p)>2 for p in roads[e]["shape"]) for e in zone):
            reasons.append("grade_or_class")
        if kind != "ring" and zone & ring_edges:
            reasons.append("ring_boundary")
        rec = dict(id=f"J{len(candidates):04d}", kind=kind, edges=list(edges), nodes=verts, span=span,
                   tls=tls, entry=ins, leave=outs, arms=arms(roads, ins, outs), reasons=reasons,
                   eligible=not reasons, observed=sum(roads[e]["observed"] for e in edges), **facts)
        candidates.append(rec)
        return rec

    for seq in rings(roads, nodes, tagged):
        zone = frozenset(seq)
        verts = {roads[e]["u"] for e in seq}
        rim = set.union(*(incident[u] for u in verts))-zone
        chord = sorted(e for e in rim if roads[e]["u"] in verts and roads[e]["v"] in verts)
        ins = sorted(e for e in rim if roads[e]["v"] in verts and e not in chord)
        outs = sorted(e for e in rim if roads[e]["u"] in verts and e not in chord)
        line = [pt for e in seq for pt in roads[e]["shape"]]
        line.append(line[0])
        length = sum(math.dist(a, b) for a, b in pairwise(line))
        area = sum(x*v-y*u for (x, y), (u, v) in pairwise(line))/2
        circ = 4*math.pi*area/length**2 if length else 0
        tagged_here = zone in tagged
        old_shape = len(seq)<=22 and length<=520 and circ>=.90
        obs = lambda edges: sum(roads[e]["observed"] for e in edges)
        old = old_shape and not chord and min(len(ins), len(outs))>=3
        old_obs = old_shape and obs(seq)==len(seq) and not obs(chord) and min(obs(ins), obs(outs))>=3
        ok_loop = all((a, b) in moves for a, b in pairwise(seq+seq[:1]))
        geom = circ>=.78 and not chord and min(len(ins), len(outs))>=3 and ok_loop
        one_way = not any(links.get((roads[e]["v"], roads[e]["u"])) for e in seq)
        row = dict(edges=seq, m=length, circularity=circ, tag=tagged_here, old=old, old_obs=old_obs,
                   geom=geom, cycle_legal=ok_loop, one_way=one_way, chord=chord,
                   entry=len(ins), leave=len(outs), observed_entry=obs(ins), observed_leave=obs(outs))
        census.append(row)
        if tagged_here or geom or old or old_obs:
            reasons = []
            if not ok_loop or not one_way or chord:
                reasons.append("loop_or_chord")
            if not tagged_here and not geom:
                reasons.append("weak_geometry")
            if not tagged_here and (length>400 or circ<.85):
                reasons.append("unconfirmed_roundabout")
            c = site("ring", seq, reasons, label=tagged_here, circularity=circ, perimeter=length)
            row["site"] = c["id"]
            ring_edges.update(seq)
    dump(out/"cycles.json.gz", census)
    write_json(out/"rings.json", dict(tags=len(tags), untraced=[sorted(z) for z in sorted(tagged, key=sorted)
               if z not in {frozenset(x["edges"]) for x in census if x["tag"]}],
               total=len(census), one_way=sum(r["one_way"] for r in census),
               sets={k: dict(count=len(xs), edges=sum(len(x["edges"]) for x in xs),
                             four=sum(x["entry"]==x["leave"]==4 for x in xs))
                     for k in ("tag", "old", "old_obs", "geom") for xs in [[r for r in census if r[k]]]},
               matrix=Counter(f'{int(x["tag"])}{int(x["geom"])}' for x in census),
               sites=[x for x in census if "site" in x]))
    # A split-to-merge bypass must have a legal second arm through the same
    # junction. Test both the single connector and the compact whole island.
    for e, r in roads.items():
        u, v = r["u"], r["v"]
        if links.get((v, u)) or u == v or not r["m"] or r["m"]>120:
            continue
        for w in sorted(neigh[u] & neigh[v] - {u, v}):
            for a in links.get((u, w), ()):
                for b in links.get((w, v), ()):
                    common_in = sorted(set(roads[e]["pred"]) & set(roads[a]["pred"]))
                    common_out = sorted(set(roads[e]["succ"]) & set(roads[b]["succ"]))
                    why = []
                    if not common_in or not common_out or (a, b) not in moves:
                        why.append("no_legal_parallel_path")
                    turn = (bearing(r, True)-180-bearing(r)) % 360
                    if min(turn, 360-turn)<12 and "_link" not in r["kind"]:
                        why.append("straight_link")
                    if max(r["geom"], roads[a]["geom"], roads[b]["geom"])>95 or r["m"]>80:
                        why.append("island_scale")
                    if len(neigh[u])>4 or len(neigh[v])>4:
                        why.append("separate_branches")
                    site("slip", [e], why.copy(), alternate=[a, b], heading_delta=turn,
                         common_in=common_in, common_out=common_out)
                    tri = sorted(set.union(*(set(links.get((i, j), ())) for i in (u, v, w) for j in (u, v, w))))
                    if max(roads[x]["m"] or 1e6 for x in tri)>45 or max(len(neigh[x]) for x in (u, v))>3:
                        why.append("island_extent")
                    site("island", tri, why, via=w, bypass=e)
    # Split crossings: test opposing side streets and parallel one-way
    # carriageways. A mere short distance cannot qualify a pair.
    for (u, v), edges in sorted(links.items()):
        rev = links.get((v, u), [])
        group = sorted(edges+rev)
        if u == v or (rev and u>v) or min(roads[e]["m"] or 1e6 for e in group)>65:
            continue
        if min(len(neigh[u]), len(neigh[v])) < 3:
            continue
        reasons = []
        axis = angle(nodes[u]["xy"], nodes[v]["xy"])
        def cross(n):
            return [(e, theta, roads[e]["v"] == n) for e in sorted(incident[n]-set(group))
                    for theta in [bearing(roads[e], roads[e]["v"] == n)] if 50<=gap(axis, theta)<=130]
        witnesses = [(a, b, round(gap(x, y), 2)) for a, x, i in cross(u) for b, y, j in cross(v)
                     if gap(x, y)>=145 and (i != j or not rev)]
        parallel = [(a, b) for a, x, i in cross(u) for b, y, j in cross(v) if gap(x, y)<=32 and i != j
                    and all(not links.get((roads[t]["v"], roads[t]["u"])) for t in (a, b))]
        longest = max(roads[e]["m"] or 1e6 for e in group)
        spacing = math.dist(nodes[u]["xy"], nodes[v]["xy"])
        if longest>35 or spacing>58 or max(roads[e]["geom"] for e in group)>65:
            reasons.append("separation")
        if not (parallel or witnesses):
            reasons.append("no_cross_axis")
        if max(len(neigh[u]), len(neigh[v]))>3 and not (parallel or longest<=5 and spacing<=25):
            reasons.append("independent_junctions")
        if not parallel and (longest>12 or spacing>32):
            reasons.append("staggered_streets")
        site("median" if parallel else "compound", group, reasons, transverse=witnesses, divided=parallel)
    # A compact, one-way, four-corner box at two divided roads.
    for r in census:
        if len(r["edges"]) != 4 or r["chord"] or not r["one_way"] or r["m"]>185 or not r["cycle_legal"]:
            continue
        seq = r["edges"]
        theta = [bearing(roads[e]) for e in seq]
        reasons = []
        if not all(55 <= gap(theta[i], theta[i-1]) <= 125 for i in range(4)):
            reasons.append("not_rectangular")
        if min(r["entry"], r["leave"])<3 or max(roads[e]["m"] or 1e6 for e in seq)>40:
            reasons.append("box_extent")
        if not all(any(gap(bearing(roads[b]), bearing(roads[e], True))>140
                       for b in roads[e]["succ"] if b not in seq) for e in seq):
            reasons.append("no_continuation")
        site("box", seq, reasons, headings=theta)
    vertices = defaultdict(list)
    for c in candidates:
        for u in c["nodes"]:
            vertices[u].append(c["id"])
    for c in candidates:
        c["conflicts"] = sorted({x for u in c["nodes"] for x in vertices[u]}-{c["id"]})
    dump(out/"sites.json.gz", candidates)
    seams = []
    for (a, b), paths_ab in sorted(moves.items()):
        x, y = roads[a], roads[b]
        why = []
        if len(x["succ"]) != 1:
            why.append("split")
        if len(y["pred"]) != 1:
            why.append("merge")
        if x["u"] == y["v"] or any(c["dir"].lower()=="t" for _, c in paths_ab):
            why.append("reversal")
        bend = 180-gap(bearing(x, True), bearing(y))
        if bend>65:
            why.append("bend")
        if any("tl" in c for _, c in paths_ab) or nodes[x["v"]]["kind"] in (
                "traffic_light", "allway_stop", "priority_stop", "rail_crossing"):
            why.append("signal")
        if not x["lanes"] or not y["lanes"]:
            why.append("lane")
        seams.append(dict(a=a, b=b, reasons=why, bend=bend,
                          opposing=[links.get((p["v"], p["u"]), []) for p in (x, y)],
                          parallel=[links[p["u"], p["v"]] for p in (x, y)],
                          directions=sorted({c["dir"] for _, c in paths_ab}),
                          homogeneous=x["speeds"] == y["speeds"] and
                          all(c["dir"] == "s" for _, c in paths_ab)))
    dump(out/"seams.json.gz", seams)
