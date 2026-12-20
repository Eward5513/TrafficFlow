"""Descriptive replays and dependence checks, outside model selection."""
import numpy as np
import pandas as pd

from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read, table
from .design import DATES, FREQ, N, SEEDS, TARGET, W, check, removed


def influence(out):
    """Delete the five most favorable H roads after summing all draws and dates."""
    rows = []
    docs = read(out/"source_manifest.json")
    for f in FREQ:
        hi = np.flatnonzero(np.asarray(docs[f]["decile"]) >= 8)
        nodes = docs[f]["view"]["nodes"]
        for split in ("validation", "test"):
            days = DATES[split]
            fit = "val_lodo" if split == "validation" else "val_refit"
            for arm in "TCE":
                totals = {}
                for day in days:
                    root = out/"detail/score"/f/(fit+"-"+day)
                    for seed in SEEDS:
                        with np.load(root/str(seed)/arm/"roads.npz") as z:
                            for name in z.files:
                                if name not in totals:
                                    totals[name] = np.zeros(N)
                                totals[name] += z[name]
                def get(src, level="B1", family="sqrt"):
                    return totals[f"{src}|{level}|ridge|{family}|0.25|3|visible|"]
                if arm == "T":
                    comparisons = {"HM-H": get("HM")-get("H"), "HM-HL": get("HM")-get("HL"),
                                   "H-keep": get("H"), "HM-keep": get("HM"), "ALL-keep": get("groups")}
                else:
                    comparisons = {"MW-M": get("groups", "MW")-get("groups", "M"),
                                   "current-sqrt": get("groups", family="current")-get("groups"),
                                   "current-history": get("groups", family="current")-get("groups", family="history"),
                                   "endpoints-current": get("groups", family="endpoints")-get("groups", family="current")}
                for name, effect in comparisons.items():
                    src = name.split("-")[0] if name.startswith("H") else "groups"
                    count = len(hi) if TARGET[src] == "H" else N
                    top = hi[np.argsort(-effect[hi], kind="stable")[:5]]
                    support = len(days)*len(SEEDS)*W
                    rows.append(dict(freq=f, arm=arm, split=split, contrast=name, n=count*support,
                                     source=src, target=TARGET[src], n_after=(count-5)*support,
                                     before=effect.sum()/(count*support), top="|".join(nodes[i] for i in top),
                                     after=(effect.sum()-effect[top].sum())/((count-5)*support)))
    table(out/"high_influence.csv", rows)
    return pd.DataFrame(rows)


def diagnostics(out):
    donors = pd.read_csv(out/"donor_controls.csv", low_memory=False)
    dims = ["split", "target", "name", "scale"]
    # Partition blocks are evaluated on disjoint H roads. Sum their network contributions.
    block = donors.name.isin(["all_middle", "isolated"])
    geo = donors[block].copy()
    geo["weighted_empty"] = geo["empty"]*geo.roads
    by = dims+["freq", "date", "seed"]
    daily = geo.groupby(by, as_index=False)[["contribution", "roads", "weighted_empty"]].sum()
    check((daily.roads == 422).all(), "territories")
    daily["gain"] = daily.contribution*N/422
    daily["empty_rate"] = daily.weighted_empty/422
    daily.to_csv(out/"isolation.csv", index=False)
    results = []
    for split in ("validation", "test"):
        data = donors[(donors.split == split) & ~block]
        for omit in [[], *removed(DATES[split])]:
            keep = data[~data.date.isin(omit) & ~data.donor.isin(omit)]
            obs = keep.groupby(by, as_index=False)[["gain", "contribution"]].mean()
            spatial = daily[(daily.split == split) & ~daily.date.isin(omit)]
            obs = pd.concat([obs, spatial], ignore_index=True)
            for cols in (dims+["freq"], dims):
                means = obs.groupby(cols, as_index=False).agg(gain=("gain", "mean"),
                    contribution=("contribution", "mean"), supported=("gain", "count"), dates=("date", "nunique"))
                means["expected"] = (len(DATES[split])-len(omit))*5*(1 if "freq" in cols else 4)
                results.append(means.assign(removed="+".join(omit)))
    results = pd.concat(results, ignore_index=True)
    results.to_csv(out/"donor_macro.csv", index=False)
    test = results[(results.split == "test") & results.freq.isna() & (results.removed == "") &
                   (results.scale == .25)]
    controls = test[test.target == "ALL"].set_index("name").gain.to_dict()
    controls.update(test[test.name.isin(["M_to_H", "L_to_H"])].set_index("name").gain.to_dict())
    base = pd.read_csv(out/"baseline.csv")
    controls["TimeE"] = base[(base.target == "ALL") & (base.split == "test")].mae.mean()
    actions = pd.read_csv(out/"direction.csv", low_memory=False)
    query = actions[(actions.kind == "visible") & (actions.probe == "ridge") & (actions.level == "B1")
                    & (actions.source == "groups") & (actions["count"] == 3) & (actions.scale == 1)
                    & (actions.fit == "val_refit") & (actions.arm != "T")]
    controls.update(query.groupby("family").two_oracle.mean().to_dict())
    refs = dict(TimeE=2.411892, oracle=.07009, half=.06815, previous=.06208, swap_seed=.056918,
                other_date=-.01298, forced=-.00281, M_to_H=.13971, L_to_H=-.07370,
                endpoints=1.5063, sqrt=1.5198, history=1.5513)
    table(out/"approximate.csv", [dict(name=k, reference=v, actual=controls[k], difference=controls[k]-v,
          denominator="H" if k.endswith("_H") else "ALL",
          definition="MAE" if k in ("TimeE", "endpoints", "sqrt", "history") else "gain") for k, v in refs.items()])
    for name in ("seed_pairs", "date_pairs"):
        pairs = pd.read_csv(out/(name+".csv"), dtype={"reason": "string"})
        keys = ["arm", "fit", "split", "score"]
        if name == "date_pairs":
            pairs = pairs[pairs["first"].isna()].fillna({"removed": ""})
            keys += ["removed", "tolerance"]
        pair_macro(out, name, pairs, keys)


def pair_macro(out, name, pairs, keys):
    values = ["rate", "half", "difference"]
    sources = read(out/"source_manifest.json")
    cells = []
    for split, main in (("validation", "val_lodo"), ("test", "val_refit")):
        for fit in (main, "train_fit"):
            for arm in "CE":
                for f in FREQ:
                    base = dict(arm=arm, freq=f, split=split, fit=fit, unavailable=fit == "train_fit" and not sources[f]["train"])
                    if name == "seed_pairs":
                        cells.extend(dict(base, date=d, score=s) for d in DATES[split]
                                     for s in ("D", "Da", "b", "B1.event", "M.event", "MW.event"))
                    else:
                        cells.extend(dict(base, removed="+".join(omit), tolerance=t, score=s)
                                     for omit in [[], *removed(DATES[split])] for t in (.5, 1.)
                                     for s in ("D", "Da", "Ma", "B1.event"))
    index = keys+["freq"]+(["date"] if name == "seed_pairs" else [])
    rows = pd.DataFrame(cells).merge(pairs, on=index, how="outer", indicator=True, validate="one_to_one")
    bad = (rows._merge == "right_only") | ((rows._merge == "left_only") != rows.unavailable)
    check(not bad.any(), name, rows.loc[bad, index].head().to_dict("records"))
    rows.loc[rows.unavailable, "reason"] = "train_timee_unavailable"

    def combine(frame, dims, expected):
        groups = frame.groupby(dims, sort=False)
        result = groups[values].mean()
        result["reason"] = groups.reason.agg(lambda x: "|".join(sorted(set(x.dropna())-{""})))
        result["planned_frequencies"] = expected
        for col in values:
            count = groups[col].count()
            # A frequency needs every planned date (and both arms for CE).
            support = (count == groups.size()).astype(int) if "freq" in dims else count
            result[col+"_frequencies"] = support
            result.loc[support != expected, col] = np.nan
        return result.reset_index()

    levels = combine(rows, keys+["freq"], 1)
    joint = combine(levels.assign(arm="CE"), keys+["freq"], 1)
    macro = combine(pd.concat([levels, joint], ignore_index=True), keys, len(FREQ))
    pd.concat([levels, joint, macro], ignore_index=True).to_csv(out/(name+"_macro.csv"), index=False)
