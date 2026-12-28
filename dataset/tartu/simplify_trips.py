"""Round trips on serialized dictionaries and boundary clocks from the F2 archive."""
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise

from experiment_archive import read
from .common import log, write_json
from .scan import EXPECTED, require
from .simplify_select import LEAD_SETS
from .simplify_source import dump, load, paired, records, roots, vehicles

FIELDS = ("affected chain_visits seams site_visits hidden road_events chain_starts chain_ends "
          "inside_start inside_end site_start site_end same_chain repeat_site repeated_inner "
          "chain_timed chain_cross site_timed site_cross site_seconds chain_seconds").split()


class Codec:
    def __init__(self, folder, policy):
        g = load(folder/"graph.json.gz")
        self.groups = {k: tuple(seq) for k, seq in g["units"].items()}
        self.index = {e: (k, j) for e, (k, j) in g["index"].items()}
        self.anchor = {(k, j): g["anchors"][k+"/"+str(j)] for e, (k, j) in self.index.items()
                       if k+"/"+str(j) in g["anchors"]}
        # An action code is a local start, number of steps and choice ranks
        # only at forks. A deterministic ring therefore only needs start/count.
        options = defaultdict(list)
        for a, b in policy:
            k, j = self.index[a]
            other, t = self.index[b]
            if k == other and k.startswith("J"):
                options[k, j].append(t)
        self.forward = {pair: sorted(nums) for pair, nums in options.items()}
        self.simple = {e: (k, 0, 0) for k, group in self.groups.items()
                       if k.startswith("R") and len(group)==1 for e in group}
        self.hits = Counter()
        self.lengths = Counter()
        self.counts = Counter()
        self.spans = Counter()

    @lru_cache(maxsize=16000)
    def code(self, route):
        idx, simple, groups = self.index, self.simple, self.groups
        tokens, visits = [], []
        p = 0
        while p<len(route):
            e = route[p]
            if e in simple:
                tokens.append(simple[e])
                p += 1
                continue
            k, j = idx[e]
            q = p+1
            if k.startswith("R"):
                while q<len(route) and idx[route[q]] == (k, j+q-p):
                    q += 1
                tokens.append((k, j, j+q-p-1))
            else:
                fork, last = [], j
                while q<len(route) and idx[route[q]][0] == k:
                    nxt = idx[route[q]][1]
                    opts = self.forward[k, last]
                    if len(opts)>1:
                        fork.append(opts.index(nxt))
                    else:
                        require(opts[0] == nxt, (k, last, nxt))
                    last = nxt
                    q += 1
                tokens.append((k, j, q-p, tuple(fork)))
            visits.append((k, p, q))
            p = q
        # Decoder uses no source edges, no prior route and no vehicle key.
        restored = []
        for token in tokens:
            k, j, n = token[:3]
            if len(token)==3:
                if j==n:
                    restored.append(groups[k][j])
                else:
                    restored.extend(groups[k][j:n+1])
            else:
                picks = iter(token[3])
                restored.append(groups[k][j])
                for _ in range(n-1):
                    opts = self.forward[k, j]
                    j = opts[next(picks) if len(opts)>1 else 0]
                    restored.append(groups[k][j])
                require(next(picks, None) is None, k)
        start, end = idx[restored[0]], idx[restored[-1]]
        require(self.anchor[start][0] and self.anchor[end][1] and tuple(restored)==route,
                ("round trip", route, restored))
        junction, chain = [], []
        for k, p, q in visits:
            (junction if k.startswith("J") else chain).append((k, p, q))
        n = len(tokens)-len(junction)
        require(n>0, "Entire trip absorbed")
        hollow = sum(q-p for _, p, q in junction)
        seams = sum(q-p-1 for _, p, q in chain)
        require(n+hollow+seams==len(route), "Event balance")
        a, b = start[0], end[0]
        flags = (int(bool(visits)), len(chain), seams, len(junction), hollow, n,
                 int(a.startswith("R") and len(groups[a])>1), int(b.startswith("R") and len(groups[b])>1),
                 int(a.startswith("R") and start[1]>0), int(b.startswith("R") and end[1]+1<len(groups[b])),
                 int(a.startswith("J")), int(b.startswith("J")),
                 int(a==b and a.startswith("R") and len(groups[a])>1 and n==1),
                 int(len({x[0] for x in junction})<len(junction)),
                 int(any(len(set(route[p:q]))<q-p for _, p, q in junction)))
        return start, end, flags, chain, junction

    def measure(self, route, header, times):
        start, end, flags, chain, junction = self.code(route)
        # OD location is (directed unit, local segment, unchanged position).
        first, last = (start, header[-2]), (end, header[-1])
        message = (header[:-2], first, last)
        meta, (x, pos), (y, dest) = message
        require(meta+(pos, dest)==header and self.groups[x[0]][x[1]]==route[0]
                and self.groups[y[0]][y[1]]==route[-1], header)
        t = [0]*6
        for kind, visits in enumerate((chain, junction)):
            for k, p, q in visits:
                self.hits[k] += 1
                if times and times[p]>=0 and times[q]>=times[p]:
                    t[2*kind] += 1
                    t[2*kind+1] += times[p]//300 != times[q]//300
                    t[5-kind] += times[q]-times[p]
                    self.spans[k] += times[p]//300 != times[q]//300
        self.lengths[flags[5]] += 1
        for f, value in zip(FIELDS, (*flags, *t), strict=True):
            if value:
                self.counts[f] += value
        return [flags[5], flags[2], flags[4], flags[3], t[1], t[3]]


def timing(d):
    _, _, v = roots()
    seen = {}
    for a, r in vehicles(v/"fcd_data"/d/f"vehroute_{d}.xml.gz"):
        i = a["id"]
        seq = r.get("edges", "").split()
        stamps = tuple(int(float(x)) for x in r.get("exitTimes", "").split())
        require(i not in seen and len(stamps)==len(seq) and all(-1<=x<86400 for x in stamps), i)
        seen[i] = (int(float(a["depart"])), float(a.get("arrival", -1))<0, seq, stamps)
    return seen


def recheck(out, d, scan, net, selected, graphs):
    roads = load(net/"roads.json.gz")
    sites = load(net/"sites.json.gz")
    turns = load(net/"turns.json.gz")
    laws, uturn = defaultdict(set), set()
    for a, b, seq, ok, c, _ in turns:
        if ok:
            laws[a, b].add((seq[0], seq[-1]))
            if c["dir"].lower()=="t":
                uturn.add((a, b))
    codecs = {}
    for name, path in graphs.items():
        policy = {tuple(k.split()): set(map(tuple, v)) for k, v in load(path/"policy.json.gz").items()}
        require(policy == laws, name)
        codecs[name] = [Codec(path, policy), Codec(path, policy)]
    # All plans have exactly this expanded transition kernel. Propagate lane
    # frontiers once per ordered word, with and without lateral permission.
    attrs = load(net/"attributes.json.gz")["lanes"]
    lateral = {}
    for r in roads.values():
        for lane in r["lanes"]:
            lateral[lane] = {x for x in r["lanes"] if abs(int(attrs[lane]["index"])-int(attrs[x]["index"]))<=1}
    @lru_cache(maxsize=80000)
    def lane_qc(route, insertion):
        possible = set(roads[route[0]]["lanes"])
        if insertion not in ("free", "allowed"):
            possible = {x for x in possible if attrs[x]["index"] == insertion}
        require(possible, route[0])
        strict = possible
        u = 0
        for a, b in pairwise(route):
            u += (a, b) in uturn
            choices = laws[a, b]
            if strict:
                strict = {y for x, y in choices if x in strict}
            if len(roads[a]["lanes"])>1:
                while (more := set.union(*(lateral[x] for x in possible))) != possible:
                    possible = more
            possible = {y for x, y in choices if x in possible}
            require(possible, (a, b, insertion, route))
        return int(not strict), u

    by_edge = {}
    sides = {}
    arms = read(selected/"arms.json")
    lead, hot = set(), set()
    for site in sites:
        if site["kind"] == "ring":
            k = site["id"]
            for e in site["edges"]:
                require(e not in by_edge, "Overlapping roundabout hypotheses")
                by_edge[e] = k
            sides[k] = {(a, b) for a, b, *_ in arms[k] if a and b}
            if set(site["edges"]) in LEAD_SETS:
                lead.add(k)
            if "27096650#0" in site["edges"]:
                hot.add(k)
    clocks = timing(d)
    log(out/"progress.jsonl", day=d, clocks=len(clocks), plans=list(graphs))
    ring_hits = [Counter(), Counter()]
    metrics, distances, lengths = [Counter(), Counter()], [Counter(), Counter()], [Counter(), Counter()]
    cases = []
    with gzip.open(out/"roundtrip.csv.gz", "xt", encoding="utf-8", newline="", compresslevel=2) as f:
        writer = csv.writer(f)
        writer.writerow(["original_id", "sumo_id", "planned", "late", "unfinished", "cohort", "lane_change_needed",
                         "uturns"] + [k+"_"+x for k in graphs for x in ("n", "seams", "H", "visits", "crossG", "crossH")])
        for j, (trip, row) in enumerate(zip(paired(d), records(scan/"identity.csv.gz"), strict=True)):
            i = row["sumo_id"]
            depart, unfinished, visible, ticks = clocks.pop(i)
            late = int(row["last_event"])>=85500
            for h, (a, r) in enumerate(trip[:2]):
                route = tuple(r["edges"].split())
                require(a["id"] == i and a["depart"] == row["planned"] and int(a["depart"])<=depart
                        and row["origin"] == route[0] and row["destination"] == route[-1]
                        and hashlib.sha256(r["edges"].encode()).hexdigest()==row["hash"+str(2*h)], i)
                header = (d, row["original_id"], i, a["depart"], a["departLane"], a["departPos"], a["arrivalPos"])
                condition, u = lane_qc(route, a["departLane"])
                clock = None
                s = metrics[h]
                if h:
                    require(tuple(visible)==route[:len(visible)] and (unfinished or len(visible)==len(route)), i)
                    clock = (depart,)+ticks+(-1,)*(len(route)-len(ticks))
                    s["timed"] += sum(t>=0 for t in ticks)
                proof = [row["original_id"], i, a["depart"], int(late), int(unfinished), h, condition, u]
                for name, cohort in codecs.items():
                    try:
                        proof.extend(cohort[h].measure(route, header, clock))
                    except Exception as err:
                        raise ValueError((name, d, i, h)) from err
                writer.writerow(proof)
                s.update(dict(trips=1, late=int(late), unfinished=int(unfinished), single=int(len(route)==1),
                              events=len(route), transfers=len(route)-1, conditional=condition, uturns=u,
                              uturn_trips=int(u>0), repeated=int(len(set(route))<len(route))))
                distances[h][round(sum(roads[e]["m"] for e in route))] += 1
                lengths[h][len(route)] += 1
                visited = set()
                p = 0
                while p<len(route):
                    k = by_edge.get(route[p])
                    if not k:
                        p += 1
                        continue
                    q = p+1
                    while q<len(route) and by_edge.get(route[q])==k:
                        q += 1
                    visited.add(k)
                    prev, nxt = route[p-1] if p else "", route[q] if q<len(route) else ""
                    pair = prev+" "+nxt
                    ring_hits[h][k+" "+pair] += 1
                    s["ring_runs"] += 1
                    s["ring_repeated_edge"] += len(set(route[p:q]))<q-p
                    if k in hot:
                        s["hot_end"] += not nxt
                        s["hot_start"] += not prev
                    if k in lead:
                        s["five_runs"] += 1
                        s["five_same"] += (prev, nxt) in sides[k]
                        if pair == "29420425#4 25767824#0":
                            s["example"] += 1
                            if len(cases)<8:
                                cases.append([i, h, route[p-1:q+1]])
                    p = q
                s["five_trips"] += bool(visited & lead)
            if j % 20000 == 0:
                log(out/"progress.jsonl", day=d, trips=j+1, verified_each=len(codecs))
    require(not clocks and all(s["trips"] == EXPECTED[d.replace("_", "-")][0] for s in metrics)
            and metrics[1]["unfinished"] == read(scan/"day.json")["expected_running"], d)
    dump(out/"detail.json.gz", dict(rings=ring_hits, examples=cases, lengths=lengths, distances=distances,
         plans={k: [dict(counts=c.counts, hits=c.hits, cross=c.spans, lengths=c.lengths) for c in pair]
                for k, pair in codecs.items()}))
    write_json(out/"qc.json", dict(day=d, cohorts=metrics, plans=list(codecs), od=0, missing=0, extra=0,
               empty=0, illegal=0, mismatch=0, first_failure=None))
