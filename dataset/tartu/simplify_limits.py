"""Final audit certificates on sealed plans, including opaque chain interfaces."""
from collections import Counter, defaultdict
from itertools import pairwise

import networkx as nx

from experiment_archive import read
from .common import write_json
from .scan import require
from .simplify_graph import closure, network, reference
from .simplify_source import load, dump


def compressed(out, name, graph, ref, mode):
    """Only first/last lane ports and OD taps survive on the runtime graph.

    Multiply the ordered segment relations in each road. H is accessed
    exclusively by its serialized port table, including virtual OD endpoints.
    """
    taps, lanes, connections, boundary = {}, {}, defaultdict(set), []
    model = nx.DiGraph()
    active = set()
    movements = {}
    for seg, (offset, rows) in graph["segments"].items():
        for token, lane, *_ in rows:
            lanes[token] = lane
            orig, dest = graph["anchors"].get(seg, (0, 0))
            if orig:
                ref.add_edge("S"+lane, "i"+lane)
                model.add_node("S"+lane)
            if dest:
                ref.add_edge("o"+lane, "D"+lane)
                model.add_node("D"+lane)
            if offset is None:
                active.add(lane)
    for x, y, *_ in graph["continuation"]:
        connections[lanes[x]].add(lanes[y])
    for g, members in graph["units"].items():
        if g.startswith("J"):
            for a, b, _ in graph["tables"][g][mode]["actions"]:
                model.add_edge("S"+a[1:] if a[1:] in active else a, "D"+b[1:] if b[1:] in active else b)
            continue
        pending = {}
        inputs, outputs = set(), set()
        for j, e in enumerate(members):
            key = g+"/"+str(j)
            orig, dest = graph["anchors"].get(key, (0, 0))
            slots = {int(token.split("/")[-1]): lane for token, lane, *_ in graph["segments"][key][1]}
            # Preserve coincidences at exposed ports as well as the full
            # through relation. A departure on the first segment can reach
            # its own arrival port before crossing even one segment.
            for idx, lane in slots.items():
                if orig and j==0:
                    boundary.append(("S"+lane, "i"+lane))
                if dest and j+1==len(members):
                    boundary.append(("o"+lane, "D"+lane))
                if mode and j==0:
                    boundary.extend(("i"+lane, "i"+slots[t]) for t in (idx-1, idx+1) if t in slots)
            for lane in slots.values():
                if j==0:
                    pending["i"+lane] = {lane}
                    inputs.add("i"+lane)
                if orig:
                    pending["S"+lane] = {lane}
                    inputs.add("S"+lane)
                if j+1==len(members):
                    outputs.add("o"+lane)
                if dest:
                    outputs.add("D"+lane)
            for src, reached in list(pending.items()):
                if mode:
                    for _ in slots:
                        reached |= {lane for t, lane in slots.items()
                                    if slots.get(t-1) in reached or slots.get(t+1) in reached}
                for lane in reached:
                    if dest:
                        model.add_edge(src, "D"+lane)
                    if j+1==len(members):
                        model.add_edge(src, "o"+lane)
                pending[src] = {b for lane in reached for b in connections[lane]}
        model.add_nodes_from(inputs | outputs)
        if len(members)>1:
            movements[g] = {x: sorted(model[x]) for x in sorted(inputs)}
            taps[g] = [len(inputs), len(outputs), sum(len(row) for row in movements[g].values())]
    model.add_edges_from(boundary)
    for a, b, *_ in graph["direct"]:
        model.add_edge("o"+lanes[a], "i"+lanes[b])
    labels = sorted(model)
    x = closure(ref, labels)
    y = closure(model, labels)
    if x != y:
        j = next(i for i, (a, b) in enumerate(zip(x, y)) if a!=b)
        raise ValueError((name, mode, labels[j], labels[(x[j]^y[j]).bit_length()-1]))
    dump(out/f"{name}_{mode}.json.gz", dict(chain_tables=movements, dimensions=taps, boundary=boundary))
    return dict(ports=len(labels), actions=model.number_of_edges(), compared=len(labels)**2,
                reachable=sum(b.bit_count() for b in x), added=0, lost=0,
                OD_ports=sum(x.startswith(("S", "D")) for x in labels),
                chain_actions=sum(v[2] for v in taps.values()))


def components(sites, saved, search, obs):
    """Exhaust disjoint alternatives in each connected conflict component."""
    available = {k: c for k, c in sites.items() if not search["rejections"][k]["reasons"]}
    weights = {k: len((set(c["edges"])-set(search["rejections"][k]["excluded"])) & obs)
               for k, c in available.items()}
    conflict = nx.Graph()
    conflict.add_nodes_from(available)
    for k, c in available.items():
        conflict.add_edges_from((k, v) for v in c["conflicts"] if v in available)
    parts = []
    for group in nx.connected_components(conflict):
        keys = sorted(group)
        require(len(keys)<=16, str(keys))
        candidates = []
        for mask in range(1 << len(keys)):
            subset = [k for j, k in enumerate(keys) if mask & (1 << j)]
            if all(not set(conflict[k]) & set(subset) for k in subset):
                candidates.append([sum(weights[k] for k in subset), subset])
        best = max(w for w, _ in candidates)
        used = sorted(saved.keys() & group)
        parts.append(dict(sites=keys, choices=candidates, chosen=used, bound=best,
                          achieved=sum(len(obs.intersection(saved[k]["edges"])) for k in used)))
    return parts, available


def fixed_point(plan, search, options, roads, obs, tier):
    # Rebuild both orders from the maximal chains. Any direct seam involving
    # a hidden road no longer exists. Through-region paths remain actions,
    # never branch-free, uncontrolled continuations by construction.
    possible = {e for c in options.values() for e in c["edges"]}
    eligible = {e for chain in search["chains"] for e in chain}
    require(not possible & eligible, "Component weights depend on chain cuts")
    expected = set()
    base = 0
    for chain in search["chains"]:
        base += max(0, len(obs.intersection(chain))-1)
        for a, b in pairwise(chain):
            require(roads[a]["succ"]==[b] and roads[b]["pred"]==[a], (a, b))
            expected.add((a, b))
    got = {(a, b) for k, g in plan["units"].items() if k.startswith("R") for a, b in pairwise(g)}
    require(expected==got and base==plan["stats"]["chain"], tier)
    steps = {}
    for label, trial in search["orders"].items():
        steps[label] = dict(savings=trial["savings"], changes=len(trial["steps"]), sweeps=trial["sweeps"],
                            stop=trial["stop"], final_sites=len(trial["selected"]))
    return dict(common_edges=len(possible & eligible), final_seams=len(got), remaining=0, active_gain=base,
                orders=steps)


def replay(search, prior, options, obs, roads, base):
    by_order = {}
    for label, trial in search["orders"].items():
        chosen = {k: set(c["edges"]) for k, c in prior.items()} if label=="inherited" else {}
        def value():
            return base + sum(len(obs & h) for h in chosen.values())
        require(value()==trial["initial"], label)
        changes = []
        for sweep, k, drop, gain, total in trial["steps"]:
            before = value()
            for old in drop:
                del chosen[old]
            members = set(options[k]["edges"])-set(search["rejections"][k]["excluded"])
            require(not any(members & h for h in chosen.values()), k)
            chosen[k] = members
            ins = sorted({a for e in members for a in roads[e]["pred"] if a not in members})
            outs = sorted({b for e in members for b in roads[e]["succ"] if b not in members})
            # Only incident seams can change. Check them against the current
            # partition. Each crossing still includes a junction action.
            h = set().union(*chosen.values())
            require(not h.intersection(ins+outs), "Touching actions")
            require(value()==total and total-before==gain, k)
            changes.append([sweep, k, drop, ins, outs, gain, total])
        require(chosen=={k: set(v["edges"]) for k, v in trial["selected"].items()}, label)
        by_order[label] = changes
    return by_order


def limits(out, net, selected, graphs):
    plans = read(selected/"plans.json")
    counts = load(selected/"baseline.json.gz")
    sites = {c["id"]: c for c in load(net/"sites.json.gz")}
    roads = load(net/"roads.json.gz")
    obs = set(counts["edges"][0])
    cert, run = {}, {}
    prior = {}
    for tier in "ABC":
        name = tier+"_joint"
        plan = load(graphs[name]/"graph.json.gz")
        search = load(selected/(name+"_search.json.gz"))
        groups, available = components(sites, plan["areas"], search, obs)
        bounds = fixed_point(plan, search, available, roads, obs, tier)
        changes = replay(search, prior, available, obs, roads, bounds["active_gain"])
        prior = plan["areas"]
        dump(out/(name+"_components.json.gz"), dict(components=groups, replay=changes))
        bound = sum(g["bound"] for g in groups)
        cert[name] = dict(**bounds, bound=bound, achieved=sum(g["achieved"] for g in groups),
                          candidates=len(available), components=len(groups),
                          sizes=Counter(len(g["sites"]) for g in groups),
                          feasible_subsets=sum(len(g["choices"]) for g in groups),
                          gap=bound-plan["stats"]["H"])
    ext, legal, _ = reference()
    for mode in (0, 1):
        ref = network(ext, legal, mode)
        for name, folder in graphs.items():
            graph = load(folder/"graph.json.gz")
            require(graph["stats"]["N"] == plans[name]["N"], name)
            run.setdefault(name, []).append(compressed(out, name, graph, ref, mode))
    write_json(out/"checks.json", dict(conflict=cert, runtime=run))
