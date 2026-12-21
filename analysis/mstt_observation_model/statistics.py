"""Physical inflow scores. Aggregate sufficient statistics, then compute nonlinear metrics."""
from collections import defaultdict

import numpy as np
import pandas as pd

from MSTT.observation_model import DAYS, SEEDS, SPEC, require

SOURCES = ("nom", "q", "Q")
ROUTES = (*SOURCES, "U")
BANDS = ("0", "1", "2", "3-4", "5-9", "10-19", "20+")
LAMBDA = 1/3
PAIRS = {
    "X": [("Q", "nom"), ("Q", "q"), ("q", "nom")],
    "U": [(a, b) for a in ("Q", "U") for b in ("nom", "q")] + [("Q", "U")],
    "Y": [(a, "A") for a in [*(p+s for p in ("D1_", "DK_") for s in SOURCES), "X_U", "T"]]
         + [("DK_"+s, "D1_"+s) for s in SOURCES]
         + [(p+"Q", p+s) for p in ("D1_", "DK_") for s in ("nom", "q")]
         + [(p+s, "X_U") for p in ("D1_", "DK_") for s in SOURCES]
         + [(p+a, p+b) for p in ("X_", "P_") for a in ("Q", "U") for b in ("nom", "q")]
         + [(p+"Q", p+"U") for p in ("X_", "P_")]
         + [(p+s, "T") for p in ("X_", "P_") for s in ROUTES]
         + [("P_"+s, "X_"+s) for s in ROUTES],
}


def fit(panel):
    x, y, a, q, Q = (np.concatenate([b[name].ravel() for b in panel]).astype(float)
                      for name in ("X", "Y", "A", "q", "Q"))
    require(x.size == 20*389462 and all(b["split"] == "validation" for b in panel), "calibration panel")
    result = {}
    for name, s in zip(SOURCES, (.1*a, q, Q), strict=True):
        e = x-s
        use = e != 0
        weights = abs(e[use])
        median = None
        if weights.size:
            ratios = (y-a)[use]/e[use]
            order = np.argsort(ratios, kind="stable")
            cumulative = np.cumsum(weights[order])
            i = np.searchsorted(cumulative, cumulative[-1]*.5, side="left")
            median = float(ratios[order[i]])
        result[name] = dict(K=max(0., median or 0.), lower_median=median, n=x.size, used=weights.size,
                            weight_sum=float(weights.sum()), split="validation", rule=SPEC["rules"]["K"])
    return result


def estimates(b, gains):
    x, y, a, t, q, Q, u = [b[n].astype(float, copy=False) for n in ("X", "Y", "A", "T", "q", "Q", "Uhat")]
    source = dict(nom=.1*a, q=q, Q=Q)
    m = dict(nom=.9*a, q=a-q, Q=a-Q, U=u)
    full = dict(A=a, T=t)
    for k, s in source.items():
        full["D1_"+k] = a+(x-s)
        full["DK_"+k] = a+gains[k]["K"]*(x-s)
    for k, v in m.items():
        full["X_"+k] = x+v
        full["P_"+k] = t+LAMBDA*(x+v-t)
    return {"X": (source, x), "U": (m, y-x), "Y": (full, y)}


def append(rows, b, gains):
    keys = {k: b[k] for k in ("freq", "split", "date", "seed")}
    est = estimates(b, gains)
    x, u, y = [v[1] for v in est.values()]
    a = est["Y"][0]["A"]-y
    r = -a
    bands = np.searchsorted(SPEC["rules"]["Y_bins_lower"][1:], y, side="right")
    index = np.concatenate((bands.ravel(), (7+(x > 0)).ravel().astype(int)))
    groups = ["all", *("Y="+v for v in BANDS), "X=0", "X>0"]

    def sums(arr):
        flat = arr.ravel()
        bucket = np.bincount(index, weights=np.tile(flat, 2), minlength=9)
        return np.r_[flat.sum(dtype=float), bucket]

    sizes = sums(np.ones_like(x))
    for target, (methods, truth) in est.items():
        errors = {}
        for name, pred in methods.items():
            check = (target, name, keys)
            require(pred.shape == (277, 1406) and np.isfinite(pred).all(), check)
            err = pred-truth
            errors[name] = abs(err)
            columns = dict(n=sizes, sae=sums(abs(err)), sse=sums(err*err), se=sums(err),
                           negative=sums(pred < 0), total=sums(pred), square=sums(pred*pred))
            for i, group in enumerate(groups):
                rows["metrics"].append(dict(**keys, target=target, method=name, group=group,
                                            **{k: v[i] for k, v in columns.items()}))
            if target == "X":
                e = -err
                both = (e != 0) & (r != 0)
                m_err = est["U"][0][name]-u
                require(np.max(abs(m_err-(a-err))) < 1e-10 and
                        np.max(abs(est["Y"][0]["D1_"+name]-(x+est["U"][0][name]))) < 1e-10, check)
                rows["innovation"].append(dict(**keys, source=name, n=e.size, e=e.sum(), r=r.sum(),
                    e2=np.sum(e*e), r2=np.sum(r*r), er=np.sum(e*r), zero_e=np.sum(e == 0),
                    zero_r=np.sum(r == 0), both=np.sum(both), same=np.sum(e*r > 0),
                    mse_sum=np.sum(m_err*m_err), mae_sum=np.sum(abs(m_err))))
            if target == "U":
                require(np.max(abs(err-(est["Y"][0]["X_"+name]-y))) < 1e-10, check)
        for left, right in PAIRS[target]:
            delta = errors[left]-errors[right]
            columns = dict(n=sizes, net=sums(delta), gains=sums(np.maximum(-delta, 0)),
                           harms=sums(np.maximum(delta, 0)), wins=sums(delta < 0), losses=sums(delta > 0))
            for i, group in enumerate(groups):
                rows["paired"].append(dict(**keys, target=target, candidate=left, control=right, group=group,
                                           **{k: v[i] for k, v in columns.items()}))


def aggregate(frame, by, kind):
    t = frame.groupby(by, sort=False, as_index=False).sum(numeric_only=True)
    n = t.n.replace(0, np.nan)
    if kind == "metrics":
        t["mae"], t["rmse"], t["bias"] = t.sae/n, np.sqrt(t.sse/n), t.se/n
        t["pred_mean"], t["negative_rate"] = t.total/n, t.negative/n
        t["pred_sd"] = np.sqrt(np.maximum(0, t.square/n-t.pred_mean**2))
    elif kind == "paired":
        t["delta_mae"], t["gain"], t["harm"] = t.net/n, t.gains/n, t.harms/n
        t["contribution"] = t.net/t.groupby([k for k in by if k != "group"], sort=False).n.transform("max")
    else:
        t["corr"] = (t.er - t.e*t.r/n)/np.sqrt((t.e2-t.e**2/n)*(t.r2-t.r**2/n)).replace(0, np.nan)
        t["same_sign"], t["e_zero_rate"], t["r_zero_rate"] = t.same/t.both.replace(0, np.nan), t.zero_e/n, t.zero_r/n
        t["a2"], t["b2"], t["minus_2ab"] = t.r2/n, t.e2/n, -2*t.er/n
        t["mse"], t["mae"] = t.mse_sum/n, t.mae_sum/n
        require(np.allclose(t.a2+t.b2+t.minus_2ab, t.mse, atol=1e-10, rtol=1e-12), "MSE decomposition")
    return t


def summarize(panel, gains, directory):
    split = panel[0]["split"]
    require(sorted((b["date"], b["seed"]) for b in panel) ==
            [(date, seed) for date in DAYS[split] for seed in SEEDS], split)
    rows = defaultdict(list)
    for b in panel:
        append(rows, b, gains)
    for kind, names in (("metrics", ["target", "method", "group"]),
                        ("paired", ["target", "candidate", "control", "group"]), ("innovation", ["source"])):
        frame = pd.DataFrame(rows[kind])
        base = ["freq", "split", *names]
        levels = {}
        for level, cols in (("block", ["date", "seed"]), ("day", ["date"]), ("seed", ["seed"]), ("pool", [])):
            t = aggregate(frame.drop(columns=[c for c in ("date", "seed") if c not in cols]), base+cols, kind)
            levels[level] = t
            t.to_csv(directory/f"{split}_{kind}_{level}.csv", index=False)
        fields = {"metrics": ["mae", "rmse", "bias", "negative_rate", "pred_mean", "pred_sd"],
                  "paired": ["delta_mae", "gain", "harm", "contribution"],
                  "innovation": ["corr", "same_sign", "e_zero_rate", "r_zero_rate", "a2", "b2",
                                 "minus_2ab", "mse", "mae"]}[kind]
        stats = levels["seed"].groupby(base, sort=False)[fields].agg(["mean", "std"])
        stats.columns = ["_".join(k) for k in stats.columns]
        stats.reset_index().to_csv(directory/f"{split}_{kind}_summary.csv", index=False)
        if kind == "paired":
            stability = []
            for labels, days in levels["day"].groupby(base, sort=False):
                if labels[-1] != "all":
                    continue
                record = dict(zip(base, labels))
                seeds = levels["seed"]
                for k, val in record.items():
                    seeds = seeds[seeds[k] == val]
                for unit, df in (("date", days), ("seed", seeds)):
                    v = df.delta_mae
                    record.update({unit+"_wins": (v < 0).sum(), unit+"_ties": (v == 0).sum(),
                                   unit+"_losses": (v > 0).sum(), "worst_"+unit: df.loc[v.idxmax(), unit],
                                   "worst_"+unit+"_delta": v.max()})
                stability.append(record)
            pd.DataFrame(stability).to_csv(directory/f"{split}_stability.csv", index=False)
