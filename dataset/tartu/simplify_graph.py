"""Finite turn transducers and a separate XML/graph verifier.

iL and oL are arrival and departure on external lane L. Lateral movement is
an explicit conditional transition, never an implicit join at a lane break.
"""
from collections import Counter, defaultdict, deque
from xml.etree import ElementTree as ET

import networkx as nx

from experiment_archive import read
from .common import write_json
from .scan import require
from .simplify_source import dump, load, roots


def reference():
    """Independent parser. Follow literal next-lane IDs with an iterative worklist."""
    names, owner, permits, external, links, signals = {}, {}, {}, {}, defaultdict(list), {}
    def allowed(attrs):
        if "allow" in attrs:
            return bool({"passenger", "all"}.intersection(attrs["allow"].split()))
        return not {"passenger", "all"}.intersection(attrs.get("disallow", "").split())
    for _, el in ET.iterparse(roots()[2]/"network/osm.net.xml"):
        if el.tag in ("lane", "phase"):
            continue
        if el.tag == "edge":
            e = el.get("id")
            if el.get("function") != "internal":
                external[e] = []
            for lane in el.findall("lane"):
                k = lane.get("id")
                names[e, lane.get("index")] = k
                owner[k] = e
                permits[k] = allowed(lane.attrib)
                if e in external and permits[k]:
                    external[e].append((k, lane.get("index"), float(lane.get("length")), float(lane.get("speed"))))
        elif el.tag == "tlLogic":
            signals[el.get("id")] = [el.attrib, [x.attrib for x in el.findall("phase")]]
        elif el.tag == "connection":
            links[names[el.get("from"), el.get("fromLane")]].append(el.attrib)
        el.clear()
    moves = set()
    for src, rows in links.items():
        if owner[src] not in external or not permits[src]:
            continue
        for row in rows:
            dest = names[row["to"], row["toLane"]]
            work = [(row, (src,))]
            while work:
                c, seq = work.pop()
                if not allowed(c) or names[c["to"], c["toLane"]] != dest:
                    continue
                via = c.get("via", dest)
                if not permits[via]:
                    continue
                require(via not in seq or via == dest, str(c))
                if via == dest:
                    moves.add((seq+(dest,), tuple(sorted(row.items()))))
                else:
                    require(owner[via] not in external, via)
                    work.extend((nxt, seq+(via,)) for nxt in links[via])
    return external, moves, signals


def network(external, moves, lateral):
    graph = nx.DiGraph()
    for lanes in external.values():
        for lane, idx, *_ in lanes:
            graph.add_edge("i"+lane, "o"+lane)
            if lateral:
                for other, pos, *_ in lanes:
                    if abs(int(idx)-int(pos)) == 1:
                        graph.add_edge("i"+lane, "i"+other)
    for seq, _ in moves:
        graph.add_edge("o"+seq[0], "i"+seq[-1])
    return graph


def compile_table(inside, arcs, origins, ends):
    adj = defaultdict(list)
    inputs, outputs = set(origins), set(ends)
    for a, b in arcs:
        if a in inside or b in inside:
            adj[a].append(b)
            if a not in inside:
                inputs.add(a)
            if b not in inside:
                outputs.add(b)
    rows = []
    for src in sorted(inputs):
        seen = {src}
        q = deque([(src, [src])])
        while q:
            u, path = q.popleft()
            for dest in sorted(adj[u]):
                if dest not in seen:
                    seen.add(dest)
                    if dest in outputs:
                        rows.append([src, dest, path+[dest]])
                    if dest in inside:
                        q.append((dest, path+[dest]))
    return dict(inputs=sorted(inputs), outputs=sorted(outputs), actions=rows)


def construct(out, net, selected, name):
    plan = load(selected/(name+".json.gz"))
    counts = load(selected/"baseline.json.gz")
    attr = load(net/"attributes.json.gz")
    roads = load(net/"roads.json.gz")
    segments, refs, units, anchors = {}, {}, plan["units"], {}
    internal, direct, codes = defaultdict(list), [], []
    for group, members in units.items():
        offset = 0
        for j, e in enumerate(members):
            seg = group+"/"+str(j)
            r = roads[e]
            tags = [int(e in counts[k]) for k in ("origin", "destination")]
            if any(tags):
                anchors[seg] = tags
            rows = []
            for lane in r["lanes"]:
                i = attr["lanes"][lane]["index"]
                token = seg+"/"+i
                refs[lane] = token
                rows.append([token, lane, float(attr["lanes"][lane]["length"]), float(attr["lanes"][lane]["speed"])])
            segments[seg] = [offset if group.startswith("R") else None, rows]
            offset += r["m"] or 0
    for a, b, seq, ok, c, phase in load(net/"turns.json.gz"):
        if not ok:
            continue
        x, y = plan["index"][a][0], plan["index"][b][0]
        row = [refs[seq[0]], refs[seq[-1]], seq[1:-1],
               {k: v for k, v in c.items() if k not in ("from", "to", "fromLane", "toLane", "via")}, phase]
        if x.startswith("J") or y.startswith("J"):
            require(x == y or x.startswith("R") or y.startswith("R"), "Regions touch")
            internal[x if x.startswith("J") else y].append(row)
        elif x == y and plan["index"][a][1]+1 == plan["index"][b][1]:
            codes.append(row)
        else:
            direct.append(row)
    tables = {}
    for k, site in plan["areas"].items():
        inside, orig, dest = set(), set(), set()
        fixed, changes = [], []
        for j, e in enumerate(site["edges"]):
            seg = k+"/"+str(j)
            for token, lane, *_ in segments[seg][1]:
                inside.update(["i"+lane, "o"+lane])
                fixed.append(("i"+lane, "o"+lane))
                for other, target, *_ in segments[seg][1]:
                    if abs(int(token.split("/")[-1])-int(other.split("/")[-1])) == 1:
                        changes.append(("i"+lane, "i"+target))
                if e in counts["origin"]:
                    orig.add("i"+lane)
                if e in counts["destination"]:
                    dest.add("o"+lane)
        back = {lane_token: lane for a in internal[k] for token in a[:2]
                for lane_token, lane, *_ in segments[token.rsplit("/", 1)[0]][1]}
        fixed.extend(("o"+back[x], "i"+back[y]) for x, y, *_ in internal[k])
        tables[k] = [compile_table(inside, arcs, orig, dest) for arcs in (fixed, fixed+changes)]
    dump(out/"graph.json.gz", dict(**plan, segments=segments, direct=direct, continuation=codes,
                                  programs=attr["signals"], region_steps=internal, anchors=anchors,
                                  tables=tables, lateral="adjacent permitted passenger lanes, conditional only"))


def closure(g, labels):
    """Exact reachable bit sets per SCC, including the zero-length path."""
    dag = nx.condensation(g)
    mapping = dag.graph["mapping"]
    bits = [0]*len(dag)
    for j, x in enumerate(labels):
        bits[mapping[x]] |= 1 << j
    for u in reversed(list(nx.topological_sort(dag))):
        for v in dag[u]:
            bits[u] |= bits[v]
    return [bits[mapping[x]] for x in labels]


def difference(reference, actual, label):
    if reference != actual:
        raise ValueError((label, len(reference-actual), len(actual-reference),
                          next(iter(reference-actual), None), next(iter(actual-reference), None)))


def verify_graph(out, net, selected, name):
    # From disk only. Recover lane witnesses from group coordinates; the
    # matching parser, seam decisions and site reachability code are not used.
    graph = load(out/"graph.json.gz")
    base = load(selected/"baseline.json.gz")
    ext, legal, tls = reference()
    index = graph["index"]
    obs = set(base["edges"][0])
    require(graph["programs"] == tls and set(ext) == set(index), "Network")
    owner, back, actual, inside = {}, {}, {}, {}
    sources, sinks, active = set(), set(), set()
    od = base["origin"].keys() | base["destination"].keys()
    pins = {}
    costs = Counter()
    for g, members in graph["units"].items():
        is_area = g.startswith("J")
        if is_area:
            require(members == graph["areas"][g]["edges"], g)
            inside[g] = set()
        elif obs.intersection(members):
            active.add(g)
        offset = 0
        for j, e in enumerate(members):
            key = f"{g}/{j}"
            shift, lanes = graph["segments"][key]
            require(index[e] == [g, j] and e not in actual and shift == (None if is_area else offset), e)
            actual[e] = []
            if e in od:
                pins[key] = [int(e in base["origin"]), int(e in base["destination"])]
                require((not is_area or name.startswith("C")) and (not name.startswith("A") or len(members)==1), e)
                if is_area or len(members)>1:
                    costs["site_od" if is_area else "chain_od"] += 1
            if is_area and not name.startswith("C"):
                require(len(lanes)==1, "Stateful junction in A/B")
            for token, lane, length, speed in lanes:
                require(token.startswith(key+"/") and token not in back and lane not in owner, token)
                owner[lane] = e
                back[token] = lane
                actual[e].append((lane, token.split("/")[-1], length, speed))
                if is_area:
                    inside[g].update(("i"+lane, "o"+lane))
                    costs["inner_lanes"] += 1
                    if e in base["origin"]:
                        sources.add("i"+lane)
                    if e in base["destination"]:
                        sinks.add("o"+lane)
            offset += max((p[2] for p in actual[e]), default=0)
    require(actual == ext and graph["anchors"] == pins and len(active)==graph["stats"]["N"], "Segment/OD")
    compiled = set()
    pairs = defaultdict(set)
    def recover(rows, category):
        for a, b, via, attrs, phases in rows:
            x, y = back[a], back[b]
            u, v = owner[x], owner[y]
            ga, ja = index[u]
            gb, jb = index[v]
            if category == "direct":
                require(ga.startswith("R") and gb.startswith("R") and ja+1 == len(graph["units"][ga])
                        and jb==0, (a, b))
            elif category == "continuation":
                require(ga==gb and ja+1==jb and "tl" not in attrs, a)
            else:
                require(category in (ga, gb) and (ga==gb or ga.startswith("R") or gb.startswith("R")), a)
                if ga.startswith("R"):
                    require(ja+1 == len(graph["units"][ga]), a)
                if gb.startswith("R"):
                    require(jb == 0, b)
                if not name.startswith("C"):
                    require("tl" not in attrs, "Unresolved signal")
            c = {**attrs, "from": u, "to": v, "fromLane": a.split("/")[-1], "toLane": b.split("/")[-1]}
            if via:
                c["via"] = via[0]
            if "tl" in c:
                require(phases == "".join(p["state"][int(c["linkIndex"])] for p in tls[c["tl"]][1]), a)
            compiled.add(((x, *via, y), tuple(sorted(c.items()))))
            pairs[u, v].add((x, y))
            costs["region" if category.startswith("J") else category] += 1
    recover(graph["direct"], "direct")
    recover(graph["continuation"], "continuation")
    for k, rows in graph["region_steps"].items():
        recover(rows, k)
    difference(legal, compiled, "lane witnesses")
    require(len(legal) == sum(costs[k] for k in ("region", "direct", "continuation")), "Action partition")
    succ, pred = defaultdict(set), defaultdict(set)
    for a, b in pairs:
        succ[a].add(b)
        pred[b].add(a)
    for g, members in graph["units"].items():
        if g.startswith("R"):
            for a, b in zip(members, members[1:]):
                require(succ[a]=={b} and pred[b]=={a}, (a, b))
    dump(out/"policy.json.gz", {" ".join(k): sorted(v) for k, v in pairs.items()})
    hidden = set().union(*inside.values())
    tests, bypasses = {}, {}
    # Some boundary lanes also connect directly without using a hidden
    # road. The zero-hidden-step action is distinct from circling the site.
    surface = {("o"+back[a], "i"+back[b]) for a, b, *_ in graph["direct"]+graph["continuation"]}
    for mode in (0, 1):
        ref = network(ext, legal, mode)
        model = network(actual, [r for r in compiled if "o"+r[0][0] not in hidden and "i"+r[0][-1] not in hidden], mode)
        model.remove_nodes_from(hidden)
        # An origin injects, a destination absorbs. They are distinct virtual
        # ports, even when they refer to opposite ends of the same lane.
        for x in sources:
            ref.add_edge("s"+x, x)
            model.add_node("s"+x)
        for x in sinks:
            ref.add_edge(x, "d"+x)
            model.add_node("d"+x)
        check = Counter()
        detail = {}
        for g, inner in inside.items():
            table = graph["tables"][g][mode]
            entries = {p for u in inner for p in ref.pred[u] if p not in inner and p[0]=="o"} | (sources & inner)
            exits = {p for u in inner for p in ref.succ[u] if p not in inner and p[0]=="i"} | (sinks & inner)
            difference(entries, set(table["inputs"]), g)
            difference(exits, set(table["outputs"]), g)
            # Reverse flood from each output with entry and exit cuts. Never
            # allow the search to leave the site through another street.
            expected, bypass = set(), set()
            for dest in exits:
                stack = [dest]
                seen = set()
                while stack:
                    u = stack.pop()
                    for prev in ref.pred[u]:
                        if prev in entries and prev not in inner and u not in inner:
                            bypass.add((prev, dest))
                        elif prev in entries:
                            expected.add((prev, dest))
                        if prev in inner and prev not in seen:
                            stack.append(prev)
                            seen.add(prev)
            got = set()
            for src, dest, proof in table["actions"]:
                require(proof[0]==src and proof[-1]==dest and set(proof[1:-1]) <= inner
                        and all(ref.has_edge(x, y) for x, y in zip(proof, proof[1:])), (g, proof))
                got.add((src, dest))
                model.add_edge("s"+src if src in inner else src, "d"+dest if dest in inner else dest)
            retained = {(a, b) for a in entries for b in exits if (a, b) in surface}
            difference(bypass, retained, g+" direct")
            difference(expected, got, g+" via")
            difference(expected | bypass, got | retained, g+" combined")
            bypasses[g] = sorted(retained)
            check["bypass"] += len(retained)
            check["dual"] += len(retained & got)
            check["combined"] += len(retained | got)
            counts = Counter(("O" if a in sources else "I")+("D" if b in sinks else "E") for a, b in got)
            check.update(counts)
            check["ports"] += len(entries)+len(exits)
            check["universe"] += len(entries)*len(exits)
            check["actions"] += len(got)
            detail[g] = dict(counts=counts, possible=len(entries)*len(exits), reachable=len(got))
        labels = sorted(set(ref)-hidden)
        require(set(model) == set(labels), "Port domain")
        left, right = closure(ref, labels), closure(model, labels)
        for j, (x, y) in enumerate(zip(left, right, strict=True)):
            if x != y:
                raise ValueError(("reachability", labels[j], labels[(x^y).bit_length()-1], x.bit_count(), y.bit_count()))
        check.update(states=len(labels), compared=len(labels)**2, reachable=sum(x.bit_count() for x in left))
        tests["conditional" if mode else "fixed"] = dict(summary=check, sites=detail)
    write_json(out/"bypass.json", bypasses)
    write_json(out/"equivalence.json", dict(plan=name, costs=costs, lanes=len(owner), actions=len(compiled),
               pairs=len(pairs), added=0, lost=0, reach_delta=0, od=len(pins), tests=tests, first_failure=None))


def certify(out, net, selected, name):
    construct(out, net, selected, name)
    verify_graph(out, net, selected, name)
