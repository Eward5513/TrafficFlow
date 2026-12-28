"""Aggregate accepted shards, with no resampling or generated flow series."""
from collections import Counter

from experiment_archive import read
from .common import write_json
from .scan import require
from .simplify_sites import quant
from .simplify_source import DAYS, dump, load


def histogram(hist):
    n = sum(hist.values())
    result, acc = dict(n=n), 0
    for x, count in sorted((int(x), count) for x, count in hist.items()):
        acc += count
        for pct in (0, 5, 25, 50, 75, 95, 99, 100):
            if acc>round((n-1)*pct/100):
                result.setdefault(str(pct), x)
    return result


def aggregate(out, net, selected, graphs, days):
    plans = read(selected/"plans.json")
    daily = {d: read(days[d]/"qc.json") for d in DAYS}
    require(all(set(r["plans"])==set(graphs) and r["day"]==d and
                not any(r[x] for x in ("od", "missing", "extra", "empty", "illegal", "mismatch"))
                for d, r in daily.items()), "Unresolved daily checks")
    details = [load(days[d]/"detail.json.gz") for d in DAYS]
    totals = []
    for h in (0, 1):
        s = sum((Counter(r["cohorts"][h]) for r in daily.values()), Counter())
        require((s["trips"], s["events"], s["late"], s["unfinished"], s["single"]) ==
                (908150, (45486178, 45485674)[h], 5555, 732, 33), str(s))
        totals.append(dict(**s, **{k: histogram(sum((Counter(r[k][h]) for r in details), Counter()))
                                  for k in ("lengths", "distances")}))
    summary, detail = {}, {}
    for name, g in graphs.items():
        qc = read(g/"equivalence.json")
        require(qc["plan"]==name and not any(qc[k] for k in ("added", "lost", "reach_delta")), name)
        result = dict(costs=qc["costs"], checks={k: r["summary"] for k, r in qc["tests"].items()}, cohorts=[])
        detail[name] = []
        for h in (0, 1):
            values = {key: sum((Counter(r["plans"][name][h][key]) for r in details), Counter())
                      for key in ("counts", "hits", "cross", "lengths")}
            s = values["counts"]
            require(s["road_events"]+s["seams"]+s["hidden"]==totals[h]["events"]
                    and sum(values["lengths"].values())==908150, name)
            result["cohorts"].append(dict(**s, lengths=histogram(values["lengths"])))
            detail[name].append(values)
        summary[name] = result
    rings = read(net/"rings.json")
    base = load(selected/"baseline.json.gz")
    sites = load(net/"sites.json.gz")
    by_site = {c["id"]: c for c in sites}
    movements = [sum((Counter(d["rings"][h]) for d in details), Counter()) for h in (0, 1)]
    costs = {}
    for name, folder in graphs.items():
        g = load(folder/"graph.json.gz")
        costs[name] = {}
        for k, reg in g["areas"].items():
            zone = set(reg["edges"])
            ins = {a for a, b, *_ in g["region_steps"][k] if not a.startswith(k+"/")}
            outs = {b for a, b, *_ in g["region_steps"][k] if not b.startswith(k+"/")}
            cert = g["tables"][k][1]
            steps = g["region_steps"][k]
            costs[name][k] = dict(kind=reg["kind"], incoming=len(ins), outgoing=len(outs), actions=len(cert["actions"]),
                                  origin=sum(e in base["origin"] for e in zone),
                                  destination=sum(e in base["destination"] for e in zone),
                                  edges=sorted(zone), span=by_site[k]["span"], steps=len(steps))
    arms = read(selected/"arms.json")
    for r in rings["sites"]:
        k = r["site"]
        site = by_site[k]
        r["arms"] = arms[k]
        r["tangent_arms"] = site["arms"]
        r["origin"] = sum(base["origin"].get(x, 0) for x in r["edges"])
        r["destination"] = sum(base["destination"].get(x, 0) for x in r["edges"])
        r["moves"] = [{m[len(k)+1:]: n for m, n in h.items() if m.startswith(k+" ")} for h in movements]
        r["internalized"] = {name: len(set(r["edges"]) & set(rows.get(k, {}).get("edges", [])))
                             for name, rows in costs.items()}
    dump(out/"sites.json.gz", costs)
    dump(out/"coverage.json.gz", detail)
    write_json(out/"rings.json", dict(**rings, examples=[x for d in details for x in d["examples"]]))
    write_json(out/"summary.json", dict(plans=plans, validation=summary, daily=daily, totals=totals,
               checks=dict(days=len(days), graphs=len(graphs), comparisons=len(graphs)*2*908150,
                           columns=len(plans), qc="pass", first_failure=None),
               span={k: quant(r["span"] for r in rows.values()) for k, rows in costs.items()}))
