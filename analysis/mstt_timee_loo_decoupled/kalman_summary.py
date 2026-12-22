"""Reduce complete, equally sized seed-day blocks. Preserve sums and all denominators."""
import csv
from itertools import product

import numpy as np

from .compact_io import DAYS, FREQ, MEAN, N, encoded, need, seeds
from .kalman_effects import ARMS, CLASSES, CONTRASTS, DIRECTIONS, SIGNS

EXPECTED_B = dict(validation=[2.09726837, 2.08713734, 2.12017500, 2.07752930],
                  test=[2.40550920, 2.41967254, 2.38255331, 2.29526717])
PREVIOUS_DIRECT = [2.4176235, 2.4208005, 2.3889999, 2.3331905]


def table(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=first.keys(), lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)


def stability(gain, days, draws):
    # Shape [date, sampling seed]. Each entry covers all frequencies in this comparison.
    daily, per_seed = gain.mean(1), gain.mean(0)
    worst = np.unravel_index(gain.argmin(), gain.shape)
    drops = [np.delete(gain, i, axis=0).mean(0).mean() for i in range(len(days))]
    return dict(gain=per_seed.mean(), days=daily.tolist(), seeds=per_seed.tolist(),
                sd=per_seed.std(ddof=1), drop=drops, wins=np.count_nonzero(gain > 0),
                losses=np.count_nonzero(gain < 0), worst=gain.min(),
                worst_date=days[worst[0]], worst_seed=draws[worst[1]])


def road_summary(ids, cls, values, points, gain, path):
    net, benefit, harm = values
    count = points//len(ids)
    need(abs(net.sum()/points-gain) < 1e-10 and np.max(abs(net-benefit+harm))/count < 1e-10, path)
    table(path, (dict(road=r, cls=c, n=count, benefit=p, harm=h, net=g, mean=g/count, contribution=g/points)
                 for r, c, p, h, g in zip(ids, cls, benefit, harm, net)))
    out = {}
    for label, v in (("positive", net), ("negative", -net)):
        rank = np.argsort(-v, kind="stable")
        top = rank[v[rank] > 0][:10]
        mass = np.maximum(v, 0.).sum()
        out[label] = dict(n=np.count_nonzero(v > 0), mass=mass,
                          share10=v[top].sum()/mass if mass else None, roads=ids[top].tolist(),
                          drop10=np.delete(net, top).mean()/count)
    out["outside_C3"] = net[cls != 3].mean()/count
    return out


def grouped(records, arm, axis, labels, points, gain):
    rows = [r["stats"][arm][axis] for r in records]
    result = {}
    for i, label in enumerate(labels):
        row = {k: sum(x[i][k] for x in rows) for k in rows[0][i]}
        row["contribution"] = row["gain"]/points
        result[label] = row
    closed = [v for k, v in result.items() if not k.startswith("C3_Xge5")]
    need(sum(r["n"] for r in closed) == points
         and abs(sum(r["contribution"] for r in closed)-gain) < 1e-10
         and abs(sum(r["benefit"]-r["harm"] for r in closed)/points-gain) < 1e-10,
         (arm, axis, "unclosed groups"))
    return result


def compare(s, f, metrics, refs):
    checks = {}
    for name, role in (("E", "E"), ("replay", "E"), ("A", "A"), ("S1", "S1"), ("S2", "S2")):
        errors = np.asarray(metrics[name]["seeds"])-[refs[role][i] for i in seeds(s)]
        checks[name+"_minus_official"] = errors.tolist()
        need(abs(errors).max() <= MEAN, (s, f, name, errors))
    delta = metrics["B"]["mean"] - EXPECTED_B[s][FREQ.index(f)]
    checks["B_minus_published"] = delta
    # Retain the actual differences, including rounding at the last printed digit.
    need(abs(delta) <= MEAN, (f, s, delta))
    if s == "test":
        diff = metrics["direct"]["mean"] - PREVIOUS_DIRECT[FREQ.index(f)]
        checks["direct_minus_published"] = diff
        need(abs(diff) <= MEAN, (f, diff))
    return checks


def summarize(folder, s, results, network):
    days, draws = DAYS[s], seeds(s)
    n = len(days)*len(draws)
    ids, cls = network
    summary = {}
    table(folder/"errors.csv", (dict(freq=f, date=r["date"], seed=r["seed"], points=N, **r["sums"])
                                for f in FREQ for r in results[f]["records"]))
    for f in (*FREQ, "all"):
        subset = FREQ if f == "all" else (f,)
        records = [r for k in subset for r in results[k]["records"]]
        points = len(records)*N
        need(len(records) == len(subset)*n, (f, s))
        cube, metrics = {}, {}
        for name in records[0]["sums"]:
            x = np.array([r["sums"][name] for r in records]).reshape(len(subset), len(days), len(draws))/N
            cube[name] = x.mean(0)
            per_seed = x.mean(1).mean(0)
            value = x.mean(1).mean(1).mean()
            need(abs(value-cube[name].mean()) < 1e-12, name)
            metrics[name] = dict(mean=value, seeds=per_seed.tolist(), sd=per_seed.std(ddof=1),
                                 absolute_error_sum=sum(r["sums"][name] for r in records))
        gains = {k: stability(cube[a]-cube[b], days, draws) for k, (a, b) in CONTRASTS.items()}
        roads = {}
        for name in results[FREQ[0]]["roads"]:
            sums = sum(results[k]["roads"][name] for k in subset)
            roads[name] = road_summary(ids, cls, sums, points, gains[name]["gain"], folder/f"{f}_{name}_roads.csv")
        cross, classes = {}, {}
        for arm in ARMS:
            gain = gains["B"+arm[-1]]["gain"]
            cross[arm] = grouped(records, arm, 0, ("_".join(x) for x in product(SIGNS, SIGNS)), points, gain)
            classes[arm] = grouped(records, arm, 1, (".".join(x) for x in product(CLASSES, DIRECTIONS)), points, gain)
            grid = cross[arm].values()
            need(abs(sum(r["kalman"] for r in grid)/points-gains["correction"]["gain"]) < 1e-10
                 and abs(sum(r["g0"]+r["interaction"] for r in grid)/points-gain) < 1e-10,
                 (s, f, arm, "interaction closure"))
        qc = {k: max(r["qc"][k] for r in records) for k in records[0]["qc"]}
        if f != "all":
            qc.update(compare(s, f, metrics, results[f]["refs"]))
            if s == "validation":
                for arm in ARMS:
                    need(abs(metrics["B"+arm[-1]]["mean"]-results[f]["params"][arm]["mae"]) < 1e-12, arm)
        elif s == "test":
            for name, target in (("E", 2.41189181), ("B", 2.37575056), ("direct", 2.3901536)):
                qc[name+"_minus_published"] = metrics[name]["mean"]-target
                need(abs(qc[name+"_minus_published"]) <= MEAN, (s, name, qc))
        summary[f] = dict(points=points, metrics=metrics, gains=gains, roads=roads,
                          cross=cross, classes=classes, qc=qc)
    need(summary["all"]["points"] == {"validation": 31156960, "test": 38946200}[s], s)
    (folder/"summary.json").write_bytes(encoded(summary))
    return summary
