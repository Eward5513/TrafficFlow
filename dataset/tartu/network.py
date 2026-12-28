"""Static SUMO XML, permissions and projected geometry for the single verified Tartu net."""
import csv
import math
import subprocess
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

from .scan import require


def passenger(attrs):
    """Compiled lane/connection permissions. Each lane in this release is explicit."""
    allow, deny = attrs.get("allow"), attrs.get("disallow")
    require(allow is None or deny is None, "Conflicting permissions")
    classes = set((allow if allow is not None else deny or "").split())
    includes = bool(classes.intersection(("all", "passenger")))
    return includes if allow is not None else not includes


def points(s):
    return [tuple(map(float, xy.split(","))) for xy in s.split()]


def read_net(path):
    edges, lanes, lane_ids, junctions, turns, internal = {}, {}, {}, {}, defaultdict(list), {}
    categories, lane_rules = Counter(), Counter()
    lane_shapes = defaultdict(list)
    connections, locations = [], []
    for _, el in ET.iterparse(path):
        a = el.attrib
        if el.tag == "lane":
            continue
        if el.tag == "location":
            locations.append(a)
        elif el.tag == "junction":
            junctions[a["id"]] = float(a["x"]), float(a["y"])
        elif el.tag == "edge":
            edge, kind = a["id"], a.get("function", "normal")
            categories[kind] += 1
            require(edge not in edges, "Duplicate edge")
            edges[edge] = a
            for lane in el.findall("lane"):
                key, name = (edge, lane.attrib["index"]), lane.attrib["id"]
                require(name not in lane_ids and key not in lanes, "Duplicate lane")
                require("allow" in lane.attrib or "disallow" in lane.attrib, "Review inherited permissions")
                lane_ids[name] = key
                lanes[key] = (name, passenger(lane.attrib))
                lane_rules[(kind, lanes[key][1])] += 1
                if kind == "normal":
                    lane_shapes[edge].append((key, points(lane.attrib["shape"])))
        elif el.tag == "connection":
            connections.append(a)
        el.clear()
    external = {k: a for k, a in edges.items() if a.get("function", "normal") == "normal"}
    inner = {k for k, a in edges.items() if a.get("function") == "internal"}
    for c in connections:
        src, dest = (c["from"], c["fromLane"]), (c["to"], c["toLane"])
        if src[0] in external and dest[0] in external:
            turns[src[0], dest[0]].append(c)
        elif src[0] in inner:
            internal.setdefault((src, dest), []).append(c)
        else:
            raise ValueError("Unexpected special connection")
    location, = locations
    summary = dict(location=location, edge_functions=dict(categories), external=len(external),
                   internal=len(inner), special=len(edges)-len(external)-len(inner),
                   connections=len(connections), external_connections=sum(map(len, turns.values())),
                   internal_connections=sum(map(len, internal.values())),
                   connection_permission_attrs=sum("allow" in c or "disallow" in c for c in connections),
                   lanes=len(lanes), lane_permissions=[
                       dict(kind=k, passenger=p, count=n) for (k, p), n in sorted(lane_rules.items())])
    return external, inner, lanes, lane_ids, lane_shapes, junctions, turns, internal, summary


def paths(c, dest, inner, lanes, lane_ids, internal, visited=(), permitted=True):
    """A via lane must itself connect to the exact final edge and lane, recursively."""
    src = c["from"], c["fromLane"]
    if src not in lanes or dest not in lanes or src in visited:
        return
    visited = (*visited, src)
    permitted = permitted and passenger(c) and lanes[src][1] and lanes[dest][1]
    if "via" not in c:
        yield [lanes[k][0] for k in (*visited, dest)], permitted
        return
    via = lane_ids.get(c["via"])
    if via and via[0] in inner:
        for onward in internal.get((via, dest), []):
            yield from paths(onward, dest, inner, lanes, lane_ids, internal, visited, permitted)


def connections(out, net):
    external, inner, lanes, lane_ids, _, _, turns, internal, _ = net
    checks = {}
    with (out / "connections.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["from", "to", "fromLane", "toLane", "via", "dir", "lane_path", "passenger"])
        for pair, entries in sorted(turns.items()):
            checked = Counter()
            for c in entries:
                dest = c["to"], c["toLane"]
                found = list(paths(c, dest, inner, lanes, lane_ids, internal))
                checked["declared"] += 1
                checked["resolved"] += bool(found)
                checked["allowed"] += any(ok for _, ok in found)
                for chain, ok in found or [([], False)]:
                    checked["multiple_via"] += len(chain) > 3
                    checked["via"] += len(chain) > 2
                    writer.writerow([*pair, c["fromLane"], c["toLane"], c.get("via", ""),
                                     c["dir"], " ".join(chain), int(ok)])
            checks[pair] = checked
    return checks


def projected(ref, location):
    params = location["projParameter"].split()
    require(params == "+proj=utm +zone=35 +ellps=WGS84 +datum=WGS84 +units=m +no_defs".split(),
            "Review projection for new network")
    offset = tuple(map(float, location["netOffset"].split(",")))
    coords = list(dict.fromkeys(p for row in ref.values() for p in row["points"]))
    source = "".join(f"{lon} {lat}\n" for lon, lat in coords)
    run = subprocess.run(["proj", "-f", "%.10f", *params], input=source, text=True,
                         check=True, capture_output=True)
    require(not run.stderr.strip(), "PROJ warning")
    mapped = {p: tuple(float(v)+delta for v, delta in zip(line.split(), offset, strict=True))
              for p, line in zip(coords, run.stdout.splitlines(), strict=True)}
    return {k: [mapped[p] for p in row["points"]] for k, row in ref.items()}


def point_segment(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    den = dx*dx + dy*dy
    t = ((p[0]-a[0])*dx + (p[1]-a[1])*dy) / den if den else 0
    t = min(1., max(0., t))
    return math.hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


def distribution(values):
    seq = sorted(values)

    def q(fraction):
        pos = (len(seq)-1)*fraction
        i = int(pos)
        return seq[i] + (pos-i)*(seq[math.ceil(pos)]-seq[i])

    return dict(n=len(seq), median=q(.5), p95=q(.95), p99=q(.99), max=seq[-1])


def geometry(out, net, info, ref):
    edges, _, lanes, _, lane_shapes, junctions, _, _, meta = net
    coords = projected(ref, meta["location"])
    require(all(ref[k]["points"] == r["points"] for k, r in info.items()), "Table shape mismatch")
    checks, details = {}, {}
    with (out / "geometry.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_id", "in_info", "from", "to", "nodes_match", "shape_source", "points",
                         "start_m", "end_m", "max_vertex_m", "reversed_max_vertex_m", "junction_max_m",
                         "lane_endpoint_max_m", "lane_vertex_to_road_max_m", "passenger"])
        for key in sorted(ref.keys() & edges.keys()):
            edge = edges[key]
            start, end = edge["from"], edge["to"]
            js = [junctions[start], junctions[end]]
            source = "shape" if "shape" in edge else "junctions"
            road = points(edge["shape"]) if source == "shape" else js
            xy = coords[key]
            require(len(road) == len(xy), "Unequal vertex counts in pinned release")
            forward = [math.dist(p, q) for p, q in zip(road, xy)]
            reverse = max(math.dist(p, q) for p, q in zip(road, reversed(xy)))
            junction = max(math.dist(js[0], xy[0]), math.dist(js[-1], xy[-1]))
            ends, offsets = [], []
            for _, line in lane_shapes[key]:
                ends.extend((math.dist(line[0], xy[0]), math.dist(line[-1], xy[-1])))
                for v in line:
                    offsets.append(min(point_segment(v, a, b) for a, b in zip(xy, xy[1:])))
            nodes = (start, end) == (info[key]["source"], info[key]["target"]) if key in info else None
            allowed = any(lanes[idx][1] for idx, _ in lane_shapes[key])
            # Compare at the network's published centimetre precision, separately
            # from the signed exact ID and the original ordered junction IDs.
            same = all(round(a, 2) == b for p, q in zip(xy, road) for a, b in zip(p, q))
            details[key] = dict(start_m=forward[0], end_m=forward[-1], max_vertex_m=max(forward),
                                junction_max_m=junction, lane_endpoint_max_m=max(ends),
                                lane_vertex_to_road_max_m=max(offsets))
            checks[key] = dict(nodes=nodes, forward=max(forward) < reverse, same=same,
                               shape=source == "shape", passenger=allowed, vertices=len(xy))
            writer.writerow([key, int(key in info), start, end, nodes, source, len(xy), forward[0],
                             forward[-1], max(forward), reverse, junction, max(ends), max(offsets),
                             int(allowed)])
    reports = {}
    for label, rows in (("edgeinfo", info), ("tartu_edge", ref)):
        keys = sorted(rows.keys() & checks.keys())
        reports[label] = dict(rows=len(rows), exact_id=len(keys), comparable=len(keys),
                              missing=sorted(rows.keys() - edges.keys()),
                              matched_nodes=sum(checks[k]["nodes"] is True for k in keys)
                              if label == "edgeinfo" else None,
                              **{attr: sum(checks[k][attr] for k in keys)
                                 for attr in ("forward", "same", "shape", "passenger", "vertices")},
                              deviations={attr: distribution(details[k][attr] for k in keys)
                                          for attr in details[keys[0]]},
                              prohibited=[k for k in keys if not checks[k]["passenger"]])
    return checks, reports
