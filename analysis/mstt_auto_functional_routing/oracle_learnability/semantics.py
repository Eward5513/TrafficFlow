"""Descriptive conditioning is separate from predictive rules."""
from itertools import combinations

import numpy as np

from .geometry import flip
from .protocol import DAYS, N, SEEDS, SIZE, VAL, W, require
from .samples import labels, load, near, pick


def quantities(x, z):
    p = x["final"]
    a, b = p[:, 0, 0].astype(float), p[:, 1, 0].astype(float)
    obs, speed, count = x["x"].T
    values = dict(observed=obs, speed=speed, count=count, p0=a, p1=b, midpoint=(a+b)/2,
                  d=(b-a)/2, spacing=np.abs(b-a)/2, gap=np.abs(z["delta"]),
                  disagreement=np.abs(p[:, 1]-p[:, 0]).mean(1))
    if "logits" in x:
        values["margin"] = x["logits"][:, 1]-x["logits"][:, 0]
    return values


def boundaries(cache, days):
    require(set(days) <= set(VAL), "bin leakage")
    pieces = []
    for day in days:
        for seed in SEEDS:
            x = load(cache, day, seed)
            q = quantities(x, labels(x))
            pieces.append({k: a.copy() for k, a in q.items()})
    return {k: np.unique(np.quantile(np.concatenate([v[k] for v in pieces]), [.25, .5, .75])).tolist()
            for k in pieces[0]}


def groups(x, z, bins, detail=True):
    q = quantities(x, z)
    hour = x["slot"] // 12
    yield "road", x["road"]
    yield "hour", hour
    codes = {}
    for k, v in q.items():
        if not detail and k not in ("gap", "observed", "count", "speed"):
            continue
        a = np.searchsorted(bins[k], v)
        if k in ("observed", "count", "speed"):
            a = np.where(v == 0, 0, a+1)
        if k == "speed":
            a = np.where(q["count"] == 0, 0, a+1)
        codes[k] = a
        yield k, a
    if detail:
        yield "slot", x["slot"]
        yield "daytype", x["rest"]
        yield "order", np.sign(q["d"]).astype(int)+1
        yield "road_hour", x["road"]*24+hour
        yield "count_hour", codes["count"]*24+hour
        yield "observed_spacing", codes["observed"]*8+codes["spacing"]


def conditions(tables, row, x, days, nodes, bins, daily, out):
    z = labels(x)
    w, e, delta = z["inflow"], z["e"], z["delta"]
    a, b = x["final"][:, :, 0].T
    order = np.sign(b-a).astype(np.int8)
    high = np.where(order == 0, -1, w == (order > 0)).astype(np.int8)
    actual = pick(e, x["route"])
    measures = dict(winner1=w, high=high == 1, low=high == 0, equal=order == 0, task1=z["task"],
                    high_minus_low_error=delta*order, task_delta=x["loss"][:, 1]-x["loss"][:, 0],
                    task_gap=np.abs(x["loss"][:, 1]-x["loss"][:, 0]),
                    exact=delta == 0, positive=delta > 0, negative=delta < 0, near=near(e), mae0=e[:, 0],
                    mae1=e[:, 1], delta=delta, gap=np.abs(delta), oracle=e.min(1), actual=actual, route1=x["route"])
    date_ids = np.repeat(np.arange(len(days)), SIZE)
    for name, ids in [("date", date_ids), *groups(x, z, bins)]:
        n = np.bincount(ids)
        require(n.sum() == len(w), name)
        valid = np.flatnonzero(n)
        nd = np.zeros_like(n)
        for d in np.split(ids, len(days)):
            nd += np.bincount(d, minlength=len(n)) > 0
        means = {k: np.bincount(ids, a, minlength=len(n))[valid]/n[valid] for k, a in measures.items()}
        majority = means["winner1"] > .5
        best = means["delta"] < 0
        disagree = majority != best
        cost = disagree*np.abs(means["delta"])
        # Also compare the strict probability with E(delta), without assigning tied votes.
        strict = (means["positive"]-.5)*means["delta"] < 0
        non_tie = (means["positive"]-means["negative"])*means["delta"] < 0
        means.update(winner0=1-means["winner1"], majority1=majority, best1=best, disagree=disagree,
                     strict_disagree=strict, non_tie_disagree=non_tie,
                     majority_cost=cost, gain_vs_route=means["actual"]-np.minimum(means["mae0"], means["mae1"]))
        tables["preference_disagreement"].append(dict(
            **row, dimension=name, groups=len(valid), disagree=disagree.sum(), support=len(w),
            coverage=n[valid][disagree].sum()/len(w), cost=np.average(cost, weights=n[valid]),
            strict_coverage=n[valid][strict].sum()/len(w),
            strict_cost=np.average(strict*np.abs(means["delta"]), weights=n[valid]),
            non_tie_coverage=n[valid][non_tie].sum()/len(w)))
        if name == "road_hour":
            require(np.array_equal(valid, np.arange(N*24)), "road-hour support")
            np.savez_compressed(out / f"road_hour_{row['split']}_{row['seed']}.npz",
                                nodes=np.array(nodes), dates=np.array(days), hours=np.arange(24),
                                axes="road,hour", physical=n.reshape(N, 24), rows=n.reshape(N, 24),
                                days=nd.reshape(N, 24), seed=row["seed"],
                                **{k: v.reshape(N, 24) for k, v in means.items()})
        else:
            for j, i in enumerate(valid):
                value = nodes[i] if name == "road" else days[i] if name == "date" else i
                tables["oracle_class_semantics"].append(dict(
                    **row, dimension=name, value=value, physical=n[i], rows=n[i], days=nd[i],
                    **{k: v[j] for k, v in means.items()}))
    for day, indices, votes, gaps in zip(days, np.split(x["road"]*24+x["slot"]//12, len(days)),
                                          np.split(w, len(days)), np.split(delta, len(days))):
        daily[day, row["seed"]] = np.stack([np.bincount(indices), np.bincount(indices, votes),
                                            np.bincount(indices, gaps)])
    return dict(native=w, high=high, order=order, gap=np.abs(delta), near=near(e), regret=actual-e.min(1))


def transfer(tables, daily):
    for split, days in DAYS.items():
        for day in days:
            fit = [d for d in VAL if d != day]
            n, vote, gap = sum(daily[d, s] for d in fit for s in SEEDS)
            for seed in SEEDS:
                count, ones, total = daily[day, seed]
                for name, left, right in (("majority", vote-n/2, ones-count/2), ("delta", -gap, -total)):
                    use = (n/5 >= 10) & (count >= 2) & (left != 0) & (right != 0)
                    same = (left > 0) == (right > 0)
                    tables["condition_preference_transfer"].append(dict(
                        split=split, date=day, seed=seed, rule=name, dimension="road_hour", fit_days=len(fit),
                        groups=use.sum(), support=count[use].sum(), total=count.sum(),
                        agreement=np.average(same[use], weights=count[use]) if use.any() else None,
                        cost_vs_posthoc=(np.abs(total[use])*((left[use] > 0) != (total[use] < 0))).sum()
                        / count[use].sum() if use.any() else None))


def stability(tables, split, days, stacks, bins, cache):
    v = {k: np.stack([s[k] for s in stacks]) for k in stacks[0]}
    np.savez(cache / f"{split}_winners.npz", native=v["native"], high=v["high"])
    for code in ("native", "high"):
        for day, sl in zip(days, np.split(np.arange(len(days)*SIZE), len(days))):
            block = slice(sl[0], sl[-1]+1)
            ids = v[code][:, block]
            order = v["order"][:, block]
            gap = v["gap"][:, block]
            near_tie = v["near"][:, block]
            perm = np.stack([np.random.default_rng(s).permuted(a.reshape(W, N), axis=1).ravel()
                             for a, s in zip(ids, SEEDS)])
            valid = (ids >= 0).all(0)
            p = ids[:, valid].mean(0)
            row = dict(split=split, date=day, encoding=code)
            summary = dict(**row, physical=valid.sum(), excluded=(~valid).sum(), constant=1.,
                           **{f"share1_{s}": a[a >= 0].mean() if (a >= 0).any() else None
                              for s, a in zip(SEEDS, ids)})
            if len(p):
                entropy = sum(-u*np.log2(np.maximum(u, 1e-30)) for u in (p, 1-p))
                majority = p.mean() > .5
                summary.update(all_equal=((p == 0) | (p == 1)).mean(), entropy=entropy.mean(),
                               majority_accuracy=max(p.mean(), 1-p.mean()),
                               majority_cost=(gap[:, valid]*(ids[:, valid] != majority)).mean())
            for subset in ("all", "non_near", "high_gap"):
                count = agree = weight = weighted = perm_n = perm_ok = cost = 0.
                flips = []
                for i, j in combinations(range(5), 2):
                    use = (ids[i] >= 0) & (ids[j] >= 0)
                    if subset == "non_near":
                        use &= ~(near_tie[i] | near_tie[j])
                    if subset == "high_gap":
                        use &= np.minimum(gap[i], gap[j]) >= bins["gap"][-1]
                    same = ids[i, use] == ids[j, use]
                    w = np.minimum(gap[i, use], gap[j, use])
                    agree += same.sum()
                    count += len(w)
                    weight += w.sum()
                    weighted += w[same].sum()
                    cost += (v["regret"][[i, j], block][:, use]).sum()/2
                    if subset == "all":
                        ok = (perm[i] >= 0) & (perm[j] >= 0)
                        perm_n += ok.sum()
                        perm_ok += ((perm[i] == perm[j]) & ok).sum()
                        flips.append(flip(order[i], order[j]))
                tables["gap_weighted_stability"].append(dict(
                    **row, subset=subset, pairs=int(count), weight=weight, agreement=agree/count if count else None,
                    weighted=weighted/weight if weight else None, actual_regret=cost/count if count else None))
                if subset == "all":
                    summary.update(pairwise=agree/count if count else None, permuted=perm_ok/perm_n if perm_n else None,
                                   order_flip=np.mean(flips) if None not in flips else None)
            tables["oracle_stability"].append(summary)
