"""Stable paired panels, independent marginal totals, exact pooled quantiles and source QC."""
import math

import numpy as np

import data_root as dr
from experiment_archive import read, require
from . import ARMS, BASES, BOUNDS, DATES, FREQ, N, SEEDS, STATES
from .science import CELLS, DIRECTION, FIELDS, LEVELS, PAIRS, STRATA, TOL

SAME = [(a+c, b+c) for c in ("", *BOUNDS) for a, b in (("U", "KI"), ("U", "KIO"), ("KI", "KIO"))]
WITHIN = [(a+b, a+c) for a in BASES for b, c in [*(("", c) for c in BOUNDS), ("-Z", "-X1"), ("-X1", "-X4")]]
CONTRASTS = SAME + WITHIN + [("U", "KIO-X4"), ("KI", "KIO-X4")]
ROOTS = {k+"rmse": k+"2" for k in (*STATES, "M")}
COLUMNS = (*FIELDS, "r", *ROOTS)
ANCHORS = ((2.1164903, 2.0972684, 2.4433833, 2.4055098), (2.1047583, 2.0871373, 2.4399553, 2.4196723),
           (2.1371809, 2.1201750, 2.4094137, 2.3825527), (2.1062721, 2.0775293, 2.3548150, 2.2952669))


def ratio(a, b):
    return a/b if b else None


def quantiles(name, sources):
    """One temporary buffer. Reordering for exact within-frequency percentiles preserves the pool."""
    n = sum(size for files in sources.values() for _, (_, size) in files)
    values = np.empty(n, dtype="<f8")
    result = {}

    def summarize(arr):
        if not arr.size:
            return dict(n=0, p95=None, p99=None, maximum=None)
        q = np.quantile(arr, LEVELS, overwrite_input=True)
        return dict(n=arr.size, p95=float(q[0]), p99=float(q[1]), maximum=float(arr.max()))

    pos = 0
    for f in FREQ:
        start = pos
        for path, (offset, size) in sources[f]:
            if size:
                with path.open("rb") as stream:
                    stream.seek(offset*8)
                    require(stream.readinto(values[pos:pos+size]) == size*8, (name, path))
                pos += size
        result[f] = summarize(values[start:pos])
    require(pos == n, name)
    result["all"] = summarize(values)
    return result


def panel(values):
    f, seeds, days = values.shape
    require(seeds == 5 and days in (4, 5) and f in (1, 4), values.shape)
    by_day = values.mean(1)
    return dict(matrix=values, seeds=values.mean(2), days=by_day, mean=by_day.mean(1),
                loo=(by_day.sum(1)[:, None]-by_day)/(days-1))


def panels(rows, freqs, s):
    dates = DATES[s]
    expected = [[f, s, seed, day] for f in freqs for seed in SEEDS for day in dates]
    require([r["key"] for r in rows] == expected and all(r["n"] == N and r["pairs"] == PAIRS for r in rows), s)
    results = {}
    for a in ARMS:
        table = {}
        for k in (*FIELDS, "r"):
            values = np.array([row["sums"][a+"."+k]/N for row in rows]).reshape(len(freqs), 5, len(dates))
            table[k] = panel(values)
        for k, source in ROOTS.items():
            table[k] = {j: np.sqrt(v) for j, v in table[source].items()}
        results[a] = {}
        for k, v in table.items():
            # A cell, seed, day or LOO uses all its points within a frequency first.
            item = {j: arr.mean(0).tolist() for j, arr in v.items()}
            item["sd"] = float(np.std(item["seeds"], ddof=1))
            results[a][k] = item
    return results


def comparison(a, b):
    result = {}
    for k in COLUMNS:
        gain = a[k]["mean"]-b[k]["mean"]
        item = dict(gain=gain, relative=ratio(gain, a[k]["mean"]))
        for field in ("matrix", "seeds", "days", "loo"):
            x = np.asarray(a[k][field])-np.asarray(b[k][field])
            if k not in ROOTS:
                require(abs(x.mean()-gain) <= TOL, k)
            item[field] = dict(values=x.tolist(), wins=int((x > 0).sum()), ties=int((x == 0).sum()),
                               losses=int((x < 0).sum()), flips=int((x*gain < 0).sum()),
                               low=float(x.min()), high=float(x.max()))
        result[k] = item
    return result


def reconcile(f, split, plan, panel_data, m):
    checks = []
    def check(name, value, reference, tol=TOL):
        err = abs(value-reference)
        checks.append(dict(key=name, value=value, reference=reference, tolerance=tol, error=err))
        require(err <= tol, (f, split, checks[-1]))

    root = dr.output_root()
    old = read(root/plan["previous_summaries"][f]["path"]/"summary.json")[split]["models"]["E0"]["mean"]
    for metric in (*STATES, "four", "mse", "r", "I2"):
        check("previous."+metric, m["U."+metric], old["U."+metric])
    for metric, key, scale in (("M", "flow.abs", math.sqrt(2)), ("M2", "flow.energy", 2),
                               ("negative.I", "negative.I.n", 1), ("below.I", "below_x.n", 1),
                               ("Z.lift.I.sum", "negative.I.gap", 1), ("X1.lift.I.sum", "below_x.gap", 1)):
        name = "U"+("-" if "lift" in metric else ".")+metric
        check("previous."+key, m[name], old["U."+key]/scale)
    if f != "all":
        info = plan["frequencies"][f]
        ref = read(root/info["score"]["path"]/"scores.json")[split]["models"]["E0"]
        for a, k in (("U", "U"), ("KI", "F"), ("KI", "V")):
            record = ref["readouts"][k]
            for metric, value in zip((*STATES, "four", "Irmse", "r"),
                                     [*record["mae"], record["four"], record["rmse"], record["residual"]["mean"]]):
                check(k+"."+metric, panel_data[a][metric]["mean"], value)
            for metric, key in (("I", k), ("four", "four" if k == "U" else k+"4")):
                for i, seed in enumerate(SEEDS):
                    check(f"{k}.{metric}.{seed}", panel_data[a][metric]["seeds"][i], ref["series"][key]["seeds"][i])
                    for j, day in enumerate(DATES[split]):
                        check(f"{k}.{metric}.{seed}.{day}", panel_data[a][metric]["matrix"][i][j],
                              ref["series"][key]["matrix"][i][j])
        if split == "validation":
            check("fit", m["KI.I"], info["cell"]["objective"])
            for i, seed in enumerate(SEEDS):
                check(f"fit.{seed}", panel_data["KI"]["I"]["seeds"][i], info["cell"]["per_seed"][i])
        for i, a in enumerate(("U", "KI")):
            check("printed."+a, m[a+".I"], ANCHORS[FREQ.index(f)][i+2*int(split == "test")], 5e-8)
    elif split == "test":
        for key, value in (("U.I", 2.4118918), ("U.O", 2.4164637), ("U.four", 1.5585371), ("KI.I", 2.3757505),
                           ("KI.four", 1.5495017), ("KI.r", 0.3046068), ("U-Z.lift.I.sum", 0.0024887),
                           ("U-X1.lift.I.sum", 0.0026405)):
            check("printed."+key, m[key], value, 5e-8)
    return dict(count=len(checks), over=0, worst=max((r for r in checks if r["tolerance"] == TOL),
                key=lambda r: r["error"]), checks=checks)


def aggregate(f, s, rows, quantile, plan):
    p = panels(rows, FREQ if f == "all" else (f,), s)
    n = N*len(rows)
    require(all(r["sums"].keys() == rows[0]["sums"].keys() and r["qc"].keys() == rows[0]["qc"].keys()
                and r["offsets"].keys() == quantile.keys() for r in rows), f)
    sums = {k: math.fsum(r["sums"][k] for r in rows) for k in rows[0]["sums"]}
    m = {k: v/n for k, v in sums.items()}
    cases = {}
    for r in rows:
        for name, point in r["cases"].items():
            if name not in cases or point["value"] > cases[name]["value"]:
                cases[name] = point
    qc = {k: max((r["qc"][k] for r in rows), key=lambda r: r["max"]) for k in rows[0]["qc"]}
    require(all(v["over"] == 0 for v in qc.values()), f)
    tails = {}
    for k, q in quantile.items():
        size = q["n"]
        require(size == sums[k+".n"], k)
        tails[k] = dict(**q, mean=ratio(sums[k+".sum"], size), over=ratio(sums[k+".over"], size),
                        over_tol=ratio(sums[k+".tiny_over"], size))
    for a in ARMS:
        require(tails[a+".adj.raw"]["n"] == PAIRS*len(rows) and tails[a+".r"]["n"] == n, a)
        for k in (*FIELDS, "r"):
            require(abs(p[a][k]["mean"]-m[a+"."+k]) < TOL, (a, k))
        for group, labels in STRATA.items():
            require(sum(sums[group+"."+label+".n"] for label in labels) == n, group)
            for k in FIELDS:
                total = math.fsum(m[f"{group}.{label}.{a}.{k}"] for label in labels)
                require(abs(total-m[a+"."+k]) < TOL, (group, k))
    for group, labels, metrics in (("joint", CELLS, ("I", "O", "M", "four")),
                                   ("direction.I", DIRECTION, ("I",)), ("direction.O", DIRECTION, ("O",)),
                                   *((g, l, ("I", "O", "M", "four")) for g, l in STRATA.items())):
        require(sum(sums[f"{group}.{v}.n"] for v in labels) == n, group)
        for k in metrics:
            gains = m["U."+k]-m["KIO."+k]
            for v in labels:
                pre = f"{group}.{v}.{k}."
                require(abs(m[pre+"benefit"]-m[pre+"damage"]-m[pre+"net"]) < TOL, pre)
            require(abs(gains-math.fsum(m[f"{group}.{v}.{k}.net"] for v in labels)) < TOL, group)
    for a in BASES:
        for c in BOUNDS:
            name = a+c
            if sums[name+".valid"] == n:
                require(sums[name+".worse"] == 0 and abs(m[name+".abs_spent"]-
                        (m[name+".four"]-m[name+".b.four"])) < TOL, name)
                for k in ("I", "O"):
                    require(abs(m[a+"."+k]-m[name+"."+k]-m[name+".lift."+k+".sum"]) < TOL, (name, k))
            require(abs(m[name+".squared_spent"]-(m[name+".mse"]-m[name+".b.mse"])) < TOL, name)
            require(abs(m[name+".r"]-m[a+".r"]) < TOL, name)
    contrasts = {a+">"+b: comparison(p[a], p[b]) for a, b in CONTRASTS}
    sync = contrasts["U>KIO"]
    require(abs(sync["mse"]["gain"]-sync["M2"]["gain"]/2) < TOL and
            abs(contrasts["KI>KIO"]["four"]["gain"]-sync["O"]["gain"]/4) < TOL, f)
    for k in ("M", "O"):
        require(abs(sync[k+"2"]["gain"]-m[k+".alignment"]+m[k+".penalty"]) < TOL, k)
    interaction = {c: {k: contrasts["U"+c+">KIO"+c][k]["gain"]-sync[k]["gain"] for k in COLUMNS}
                   for c in BOUNDS}
    return dict(n=n, days=len(rows), pairs=len(rows)*PAIRS, sums=sums, mean=m, tails=tails, cases=cases,
                qc=qc, panels=p, contrasts=contrasts, interaction=interaction,
                reconciliation=reconcile(f, s, plan, p, m))
