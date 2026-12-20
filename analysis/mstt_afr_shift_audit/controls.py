"""Descriptive controls only. Never imported by the predictor."""
from collections import deque

import numpy as np
from data_root import xuancheng26_training_3s_root
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import GRID, records

from .actions import costs, pick
from .blocks import close, draws, load
from .design import DATES, GEOMETRY, GROUPS, LAM, MID_ROADS, N, SEEDS, SIZE, SWAP, W, check, old
from .pairing import replay


def territories(db):
    with np.load(xuancheng26_training_3s_root()/"graph/r_graph.npz") as g:
        a = g["adjacency"].astype(bool)
    a = a | a.T
    left = np.ones(N, bool)
    result = []
    while left.any():
        queue = deque([left.argmax()])
        block = np.zeros(N, bool)
        while queue and block.sum() < 176:
            node = queue.popleft()
            if left[node]:
                block[node] = True
                left[node] = False
                queue.extend(np.flatnonzero(left & a[node]))
        donor = db.mask[MID_ROADS] & ~(block | a[block].any(0))
        result.append((block, donor))
    check(np.all(np.sum([b for b, _ in result], 0) == 1), "graph partition")
    db.detail("territories", block=np.stack([b for b, _ in result]), donor=np.stack([d for _, d in result]))
    return result


def historical(db, split):
    days = DATES[split]
    for arm in "CE":
        key = arm+"_"+db.freq
        constants = db.doc["proofs"][arm]["constants"]
        weight = constants["blend"]
        values, grid = {}, np.zeros(len(GRID))
        sums = np.zeros(4)
        for day in days:
            for seed in draws(day):
                root = db.path(day, seed)
                y = db.labels(day, seed).y
                a, c = load(root/(arm+".npy"))
                router = load(root/(arm+"route.npy"))
                options = dict(force0=a, force1=c, blend=(1-weight)*a+weight*c, router=np.where(router, c, a),
                               midpoint=(a+c)*.5, oracle_inflow=np.where(abs(a-y) < abs(c-y), a, c))
                sums += [abs(a-c).sum(), abs(options["oracle_inflow"]-y).sum(), abs(a-y).sum(), abs(c-y).sum()]
                if split == "validation":
                    grid += [abs((1-t)*a+t*c-y).sum() for t in GRID]
                for name, result in options.items():
                    mae = abs(result-y).mean()
                    if name != "midpoint":
                        values[name, day, str(seed)] = mae
                    db.emit("candidate_comparison", arm=arm, split=split, date=day, seed=seed, kind="historical",
                            family=name, mae=mae, n=SIZE, weight=weight if name == "blend" else None)
        if split == "validation":
            check(weight == GRID[grid.argmin()] and constants["fixed"] == np.argmin(grid[[0, -1]]), key)
        keys = dict(split=split, arm=arm)
        row, = [r for r in records(GEOMETRY) if (r["key"], r["split"], r["group"]) == (key, split, "all")]
        check(int(row["rows"]) == SIZE*len(days)*len(draws(days[0])), key)
        for field, val in zip(("width_sum", "oracle_sum", "error0", "error1"), sums, strict=True):
            replay(db, keys, field, val, float(row[field]), 1e-8*(1+abs(val)))
        methods = {k[0] for k in values}
        for filename, scope in (("metrics_by_day_seed", "daily"), ("classifier_metrics", "pooled")):
            seen = set()
            for row in records(old.review()/(filename+".csv")):
                name = row["method"]
                if (row["key"], row["split"], row["scope"]) != (key, split, scope) or name not in methods:
                    continue
                d, seed = row["date"], row["seed"]
                selected = [x for (m, dt, s), x in values.items() if m == name and (not d or d == dt)
                            and (not seed or s == seed)]
                check(int(row["rows"]) == len(selected)*SIZE and (name, d, seed) not in seen, row)
                seen.add((name, d, seed))
                replay(db, dict(keys, date=d, seed=seed), filename+"."+name, np.mean(selected),
                       float(row["inflow_mae"]), 1e-8*(1+abs(float(row["inflow_mae"]))))
            check(len(seen) == (len(values) if scope == "daily" else len(methods)), key, filename)


def baseline(db, split):
    days = DATES[split]
    for day in days:
        y = db.labels(day, 42).y
        b = np.stack([load(db.path(day, seed)/"b.npy") for seed in SEEDS])
        r = y-b
        for group, mask in db.mask.items():
            first = (b.mean(0)[:, mask]-y[:, mask])
            var = b[:, :, mask].var(0)
            mse = np.square(r[:, :, mask]).mean()
            close(mse, np.square(first).mean()+var.mean(), day)
            same = ((r > 0).all(0) | (r < 0).all(0))[:, mask]
            e = abs(r[:, :, mask])
            db.emit("seed_diagnostic", split=split, date=day, target=group, n=same.size, same_rate=same.mean(),
                    same_share=e[:, same].sum()/e.sum() if e.sum() else None, mean_mae=abs(first).mean(),
                    mse=mse, mean_mse=np.square(first).mean(), variance=var.mean())
            for seed, pred in zip(SEEDS, b, strict=True):
                db.emit("baseline", split=split, date=day, seed=seed, target=group,
                        **costs(pred[:, mask], pred[:, mask], y[:, mask]))
    blocks = territories(db)
    half = [np.random.default_rng(s).permutation(N) for s in range(42, 52)]
    for scale in LAM:
        def gains(day, seed):
            v = db.visible(day, seed)
            q = scale*v.q
            r = db.labels(day, seed).y-v.b
            return np.stack((np.zeros_like(r), abs(r)-abs(r+q), abs(r)-abs(r-q)), -1)

        all_g = {(day, s): gains(day, s) for day in days for s in SEEDS}
        for (day, seed), g in all_g.items():
            v = db.visible(day, seed)
            others = [d for d in days if d != day and db.rest[d] == db.rest[day]]
            detail = {}
            rows = np.arange(W)
            keys = dict(split=split, date=day, seed=seed, scale=scale)
            def emit(name, target, series, count, **kw):
                gain = np.mean(series) if len(series) else None
                db.emit("donor_controls", **keys, name=name, target=target, roads=count, gain=gain,
                        contribution=None if gain is None else gain*count/N,
                        reason="" if len(series) else "no_same_type_date", **kw)

            for target in ("ALL", "H"):
                mask = db.mask[target]
                mean = g[:, mask].mean(1)
                forced = np.where(v.obs[:, mask, 0].sum(1) > .1*v.b[:, mask].sum(1), 2, 1)
                choices = dict(oracle=pick(mean), forced=forced, keep=np.zeros(W, int),
                               plus=np.full(W, 2), minus=np.ones(W, int))
                for name, act in choices.items():
                    detail[target+name] = np.column_stack((act, mean))
                    emit(name, target, mean[rows, act], mask.sum())
                emit("point", target, g[:, mask].max(2), mask.sum())
            for name, src, dest in [("M_to_H", db.mask[MID_ROADS], db.mask["H"]),
                                    ("L_to_H", db.mask["L"], db.mask["H"]),
                                    ("H_to_M", db.mask["H"], db.mask[MID_ROADS]),
                                    ("D17_to_H", db.dec <= 7, db.mask["H"]),
                                    ("D19_to_D10", db.dec <= 9, db.dec == 10)]:
                act = pick(g[:, src].mean(1))
                actual = g[:, dest].mean(1)
                detail[name] = np.column_stack((act, actual))
                emit(name, name.split("_")[-1], actual[rows, act], dest.sum(), donors=src.sum())
            for j, (block, outside) in enumerate(blocks):
                dest = db.mask["H"] & block
                if not dest.any():
                    continue
                for name, src in (("all_middle", db.mask[MID_ROADS]), ("isolated", outside)):
                    act = pick(g[:, src].mean(1)) if src.any() else np.zeros(W, int)
                    actual = g[:, dest].mean(1)
                    detail[name+str(j)] = np.column_stack((act, actual))
                    emit(name, "H", actual[rows, act], dest.sum(), donors=src.sum(), block=j,
                         empty=int(not src.any()), coverage=dest.sum()/422)
            results = {}
            for j, perm in enumerate(half):
                for a, b in ((perm[:703], perm[703:]), (perm[703:], perm[:703])):
                    same = g[:, a].mean(1)
                    target = g[:, b].mean(1)
                    actions = dict(half=pick(same), previous=np.r_[0, pick(same[:-1])],
                                   swap_seed=pick(all_g[day, SWAP[seed]][:, a].mean(1)))
                    actions.update({d: pick(all_g[d, seed][:, a].mean(1)) for d in others})
                    for name, act in actions.items():
                        detail[f"{j}_{a[0]}_{name}"] = np.column_stack((act, target))
                        results.setdefault(name, []).append(target[rows, act].mean())
            for name, values in results.items():
                scores = np.reshape(values, (10, 2)).mean(1)
                emit("other_date" if name in others else name, "ALL", scores, N,
                     donor=name if name in others else "", donor_seed=SWAP[seed] if name == "swap_seed" else "",
                     minimum=scores.min(), maximum=scores.max())
            if not others:
                emit("other_date", "ALL", [], N)
            db.detail(f"donors/{day}_{seed}_{scale}", **detail)
