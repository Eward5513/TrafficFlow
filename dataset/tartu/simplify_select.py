"""Construct disjoint groups, account only for active members and keep search evidence."""
import math
from collections import Counter, defaultdict
from itertools import permutations

from .common import write_json
from .scan import require
from .simplify_sites import LIMITS, angle, bearing, gap, quant
from .simplify_source import combine, dump, load

LEADS = [[f"34614072#{i}" for i in range(1, 9)], [f"5121139#{i}" for i in range(8)],
         "223600265 448845134 448845140 448845133 448845139 448845135 448845137".split(),
         "362625399 448845138 448845142 448845136 448845141".split(),
         "29331569 422424373 422424375 422424371".split()]


def build_chains(roads, eligible, obstacles):
    nxt = {a: b for a, b in eligible if a not in obstacles and b not in obstacles}
    prev = set(nxt.values())
    require(len(prev) == len(nxt), "Nonunique seam")
    seqs = []
    seen = set()
    for first in sorted(nxt.keys()-prev):
        chain = [first]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        seqs.append(chain)
        seen.update(chain)
    # Never turn a pure cycle into one self-loop.
    return seqs, sorted(nxt.keys()-seen)


def pieces(chain, h):
    part = []
    for e in chain:
        if e in h:
            if part:
                yield part
            part = []
        else:
            part.append(e)
    if part:
        yield part


def options(sites, counts, roads, tier, family):
    od = set(counts["origin"]) | set(counts["destination"])
    choices, reject = {}, {}
    for c in sites:
        name = c["id"]
        why = list(c["reasons"])
        if family == "rings" and c["kind"] != "ring":
            why.append("outside_family")
        if family == "five" and set(c["edges"]) not in LEAD_SETS:
            why.append("outside_family")
        if c["tls"] and tier != "C":
            why.append("signal")
        skip = defaultdict(list)
        for e in c["edges"]:
            if tier != "C":
                if e in od:
                    skip[e].append("od")
                if len(roads[e]["lanes"])>1:
                    skip[e].append("lane_state")
        h = set(c["edges"])-skip.keys()
        for route, i, _, _ in sorted(counts["contained"].get(name, []), key=lambda z: (len(z[0]), z[0])):
            if set(route) <= h:
                kept = min(route, key=lambda e: (roads[e]["observed"], -roads[e]["m"], e))
                h.remove(kept)
                skip[kept].append("whole_trip "+i)
        if not any(roads[e]["observed"] for e in h):
            why.append("no_net_active")
        if not why:
            choices[name] = dict(site=name, edges=sorted(h), kind=c["kind"], nodes=c["nodes"])
        reject[name] = dict(excluded=skip, reasons=why)
    return choices, reject


LEAD_SETS = [set(seq) for seq in LEADS]


def radial_arms(c, roads):
    """Resolve ambiguous tangents with outward rays and one-to-one assignment.

    These pairs are descriptive only. No legal action depends on this match.
    """
    cloud = [p for e in c["edges"] for p in roads[e]["shape"]]
    center = [(min(axis)+max(axis))/2 for axis in zip(*cloud)]

    def ray(e, reverse):
        line = roads[e]["shape"][::-1] if reverse else roads[e]["shape"]
        p = next((x for x in line if math.dist(x, line[0])>=35), line[-1])
        return angle(center, p)

    ins = {a: ray(a, True) for a in c["entry"]}
    outs = {b: ray(b, False) for b in c["leave"]}
    costs = {}
    for a in ins:
        for b in outs:
            x, y = roads[a], roads[b]
            radial = gap(ins[a], outs[b])
            tangent = gap(bearing(x, True), bearing(y))
            common = x["u"] == y["v"]
            if common or radial <= 50 or tangent <= 45:
                costs[a, b] = radial + .35*tangent - 30*common - 20*bool(x["name"] and x["name"]==y["name"])
    size = max(len(ins), len(outs))
    require(size<=8, "Review exceptional arm count")
    left = list(ins)+[None]*(size-len(ins))
    right = list(outs)+[None]*(size-len(outs))
    best = min(permutations(right), key=lambda p: sum(costs.get(pair, 1000) for pair in zip(left, p)))
    pairs = [(a, b) for a, b in zip(left, best) if (a, b) in costs]
    return ([[a, b, ins[a], outs[b]] for a, b in pairs] +
            [[a, None, ins[a], None] for a in sorted(ins.keys()-{a for a, b in pairs})] +
            [[None, b, None, outs[b]] for b in sorted(outs.keys()-{b for a, b in pairs})])


def solve(options, chains, obs, seed, sites):
    # A site interacts only with sites sharing a vertex or splitting the
    # same maximal chain. Re-price exactly those chain pieces on each move.
    membership = {e: j for j, chain in enumerate(chains) for e in chain}
    base = sum(max(0, len(obs.intersection(chain))-1) for chain in chains)
    def price(selected):
        h = {e for c in selected.values() for e in c["edges"]}
        delta = len(h & obs)
        for j in {membership[e] for e in h if e in membership}:
            chain = chains[j]
            delta -= max(0, len(obs.intersection(chain))-1)
            delta += sum(max(0, len(obs.intersection(g))-1) for g in pieces(chain, h))
        return base + delta
    conflicts = {c["id"]: set(c["conflicts"]) | {c["id"]} for c in sites}
    gains = {k: price({k: c})-base for k, c in options.items()}
    by_size = sorted(options, key=lambda k: (-len(obs.intersection(options[k]["edges"])), k))
    by_gain = sorted(options, key=lambda k: (-gains[k], len(conflicts[k]), k))
    trials = {}
    for order, initial, ids in (("chain_first", {}, by_gain), ("site_first", {}, by_size),
                                ("inherited", seed, by_gain)):
        current, steps = initial.copy(), []
        score = price(current)
        original = score
        sweep = 0
        while True:
            sweep += 1
            before = score
            for k in ids:
                drop = sorted(current.keys() & conflicts[k])
                proposal = {x: v for x, v in current.items() if x not in drop}
                proposal[k] = options[k]
                val = price(proposal)
                if val>score or (order=="site_first" and sweep==1 and not drop and val==score):
                    steps.append([sweep, k, drop, val-score, val])
                    current, score = proposal, val
            if score == before:
                break
        remaining = {}
        for k in ids:
            drop = sorted(current.keys() & conflicts[k])
            proposal = {x: v for x, v in current.items() if x not in drop}
            proposal[k] = options[k]
            remaining[k] = [drop, price(proposal)-score]
        require(all(loss<=0 for _, loss in remaining.values()), "Unsettled local move")
        trials[order] = dict(initial=original, savings=score, sweeps=sweep, steps=steps, final=remaining,
                             stop="no positive insert or one-for-neighbours exchange", selected=current)
    best = min(trials, key=lambda k: (-trials[k]["savings"], len(trials[k]["selected"]), k))
    return trials[best]["selected"], trials[best]["savings"], dict(chosen=best, orders=trials)


def partition(roads, chains, areas, observed):
    h = {e for c in areas.values() for e in c["edges"]}
    groups = [g for chain in chains for g in pieces(chain, h) if len(g)>1]
    singles = sorted(roads.keys() - h - {e for g in groups for e in g})
    groups += [[x] for x in singles]
    units = {f"R{i}": g for i, g in enumerate(groups)}
    units.update({k: a["edges"] for k, a in sorted(areas.items())})
    index = {e: [k, j] for k, group in units.items() for j, e in enumerate(group)}
    require(sum(map(len, units.values())) == len(index) == len(roads), "Overlap or omission")
    saving = sum(max(0, len(observed.intersection(g))-1) for g in groups)
    active = len({index[e][0] for e in observed-h})
    require(active == len(observed)-saving-len(observed & h), "N")
    impact = Counter()
    for k, unit in areas.items():
        impact[unit["kind"]] += len(observed.intersection(unit["edges"]))
    limits = []
    for t in LIMITS:
        short = {e for e in observed if t is None or roads[e]["m"]<=t}
        count = sum(min(len(short.intersection(g)), max(0, len(observed.intersection(g))-1)) for g in groups)
        limits.append([t, len(short), count, len(h & short), len(observed)-count-len(h & short)])
    active_chains = [g for g in groups if len(g)>1 and observed.intersection(g)]
    lengths = [sum(roads[e]["m"] for e in g) for g in active_chains]
    stats = dict(N=active, K=0, chain=saving, H=len(h & observed), all_H=len(h), road_units=len(groups),
                 sites=len(areas), types=impact, all_active_chains=len(active_chains), limits=limits,
                 mixed=sum(not set(g)<=observed for g in active_chains),
                 mixed_H=sum(bool(observed.intersection(a["edges"])) and not set(a["edges"])<=observed
                             for a in areas.values()), group_m=quant(lengths), group_size=quant(map(len, active_chains)),
                 largest_site=max((len(v["edges"]) for v in areas.values()), default=0))
    return dict(units=units, index=index, areas=areas, stats=stats)


def diagnose(road, counts, sites, seams, plan, why, tier, observed):
    options = defaultdict(list)
    for a in sites:
        for e in a["edges"]:
            options[e].append(a)
    joints = defaultdict(list)
    for s in seams:
        for e in (s["a"], s["b"]):
            joints[e].append(s)
    od = counts["origin"].keys() | counts["destination"].keys()
    pairs = set(counts["pairs"][0]) | set(counts["pairs"][1])
    reasons, main, union = {}, Counter(), Counter()
    for e in sorted(observed):
        group = plan["index"][e][0]
        if group.startswith("J") or len(observed.intersection(plan["units"][group]))>1:
            continue
        flags = []
        if e in od and tier == "A":
            flags.append("od")
        for c in options[e]:
            k = c["id"]
            flags.extend(t.split()[0] for t in why[k]["excluded"].get(e, []))
            if not why[k]["reasons"] and k not in plan["areas"]:
                flags.append("overlap" if plan["areas"].keys().intersection(c["conflicts"]) else "zero_gain")
            if "signal" in why[k]["reasons"] or c["tls"]:
                flags.append("control")
            if c["reasons"]:
                flags.append("geometry")
        blockers = []
        for s in joints[e]:
            a, b = s["a"], s["b"]
            ks = list(s["reasons"])
            if tier == "A" and (a in od or b in od):
                ks.append("od_neighbour")
            if any(plan["index"][x][0].startswith("J") for x in (a, b)):
                ks.append("contact")
            if a not in observed or b not in observed:
                ks.append("inactive")
            if not ks:
                ks.append("cycle_or_mixed")
            unseen = sorted([a+" "+x for x in road[a]["succ"] if x!=b and a+" "+x not in pairs] +
                            [x+" "+b for x in road[b]["pred"] if x!=a and x+" "+b not in pairs])
            if unseen:
                ks.append("unseen_branch")
            blockers.append([a, b, ks, unseen])
            flags.extend(ks)
        flags = set(flags or ["terminal"])
        primary = next(k for k in ("od", "whole_trip", "lane_state", "control", "overlap", "zero_gain",
                                   "od_neighbour", "signal", "unseen_branch", "split", "merge", "reversal",
                                   "geometry", "contact", "inactive", "bend", "cycle_or_mixed", "terminal", "lane")
                       if k in flags)
        main[primary] += 1
        union.update(flags)
        reasons[e] = [primary, sorted(flags), blockers, [c["id"] for c in options[e]]]
    return dict(main=main, union=union, details=reasons)


def selection(out, net, scans):
    roads = load(net/"roads.json.gz")
    seams = load(net/"seams.json.gz")
    sites = load(net/"sites.json.gz")
    counts = combine(scans)
    obs = {k for k, v in roads.items() if v["observed"]}
    require(obs == set(counts["edges"][0]), "Full observed union")
    od = counts["origin"].keys() | counts["destination"].keys()
    dump(out/"baseline.json.gz", counts)
    nodes = load(net/"nodes.json.gz")
    legal = {s["a"]+" "+s["b"] for s in seams}
    require(all(set(p)<=legal for p in counts["pairs"]), "Unexpected planned pair")
    physical = {a+" "+b for n in nodes.values() for a in n["enter"] for b in n["leave"]}
    require(legal<=physical, "Nonadjacent turn")
    dump(out/"pair_status.json.gz", {p: [p in legal, *(c.get(p, 0) for c in counts["pairs"])]
                                     for p in sorted(physical)})
    stats = dict(origins=len(counts["origin"]), destinations=len(counts["destination"]), OD=len(od),
                 physical=len(physical), legal=len(legal), forbidden=len(physical-legal),
                 unseen=len(legal-set(counts["pairs"][0])-set(counts["pairs"][1])),
                 sites=Counter(c["kind"] for c in sites), eligible=Counter(c["kind"] for c in sites if c["eligible"]),
                 homogeneous=sum(not s["reasons"] and s["homogeneous"] for s in seams),
                 unique=sum(not s["reasons"] for s in seams), totals=counts["stats"])
    circles = [c for c in sites if c["kind"]=="ring"]
    leads = [c for c in circles if set(c["edges"]) in LEAD_SETS]
    require(all(sum(set(c["edges"])==z for c in leads)==1 for z in LEAD_SETS), "Independent ring identity")
    write_json(out/"arms.json", {c["id"]: radial_arms(c, roads) for c in circles})
    write_json(out/"base.json", stats)
    previous, plans, seen = {}, {}, {}
    for tier in "ABC":
        for family in ("direct", "chain", "rings", "sites", "joint", "five", "identity"):
            if (tier != "A" and family == "identity") or (tier == "B" and family == "five"):
                continue
            name = tier+"_"+family
            selected = [(s["a"], s["b"]) for s in seams if not s["reasons"] and
                        (family != "direct" or s["homogeneous"])]
            chains, cycles = build_chains(roads, selected, od if tier=="A" else set())
            if family not in ("chain", "joint", "direct"):
                chains = []
            opts, why = options(sites, counts, roads, tier, family)
            if family in ("chain", "direct", "identity"):
                opts = {}
            areas, savings, trace = solve(opts, chains, obs, previous.get(family, {}), sites)
            previous[family] = areas
            plan = partition(roads, chains, areas, obs)
            require(plan["stats"]["N"] == 4718-savings, name)
            trace.update(rejections=why, closed=cycles, chains=chains)
            dump(out/(name+"_search.json.gz"), trace)
            if family == "joint":
                dump(out/(name+"_why.json.gz"), diagnose(roads, counts, sites, seams, plan, why, tier, obs))
            key = tuple((k, tuple(g)) for k, g in plan["units"].items())
            canonical = seen.setdefault(key, name)
            if name == canonical:
                dump(out/(name+".json.gz"), plan)
            plans[name] = dict(**plan["stats"], canonical=canonical)
    for f in ("direct", "chain", "rings", "sites", "joint"):
        a, b, c = [plans[t+"_"+f]["N"] for t in "ABC"]
        require(a>=b>=c, "Inheritance "+f)
    write_json(out/"plans.json", plans)
