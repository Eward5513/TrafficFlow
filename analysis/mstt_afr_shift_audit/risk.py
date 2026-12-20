"""Event risk and conditional comparisons. All ties at the budget boundary share mass."""
from itertools import combinations

import numpy as np
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read

from .blocks import HOUR, close, ratio
from .design import DATES, LEVELS, N, Q, SEEDS, SIZE, W, check, removed


def metrics(db, keys, task, level, pred, e):
    row = dict(keys, task=task, level=level, n=e.size, kind="negative" if "donor" in keys else "visible")
    if task == "event":
        check(pred.min() >= 0 and pred.max() <= 1, row)
        event = e >= 5
        loss = np.square(pred-event).mean()
        code = np.minimum((10*pred).astype(int), 9).ravel()
        n, total, positive = [np.bincount(code, weights=a, minlength=10)
                              for a in (None, pred.ravel(), event.ravel())]
        close(loss, (np.square(pred).sum()-2*pred[event].sum()+event.sum())/e.size, row)
        check(n.sum() == e.size, row)
        for j in range(10):
            db.emit("reliability_bins", **dict(row, n=n[j]), bin=j, mean=ratio(total[j], n[j]),
                    rate=ratio(positive[j], n[j]), gap=ratio(total[j]-positive[j], n[j]),
                    reason="" if n[j] else "empty")
        db.emit("risk", **row, loss=loss, BS=loss, ECE=abs(total-positive).sum()/e.size,
                rate=event.mean(), mean=pred.mean())
    else:
        db.emit("risk", **row, loss=(np.square(pred-e) if task == "mean" else abs(pred-e)).mean())


def budget(db, keys, scores, e, q4):
    total = e.sum()
    event = e >= 5
    k4 = int(q4.sum())
    amounts = {"10%": int(.1*e.size), "25%": int(.25*e.size), "Q4": k4}
    base = {}
    for name in ["b", *(k for k in scores if k != "b")]:
        values = scores[name].ravel()
        check(values.size == e.size and np.isfinite(values).all(), keys, name)
        cuts = np.partition(values, [-n for n in amounts.values() if n])
        for token, count in amounts.items():
            boundary = cuts[-count] if count else np.inf
            higher, tied = values > boundary, values == boundary
            fraction = (count-higher.sum())/tied.sum() if count else 0
            check(0 <= fraction <= 1 and abs(higher.sum()+fraction*tied.sum()-count) < 1e-8, name)
            def selected(x):
                x = x.ravel()
                return x[higher].sum()+fraction*x[tied].sum()
            error, events = selected(e), selected(event)
            if token == "Q4" and name == "D":
                close(error, e[q4].sum(), keys)
            cover = ratio(error, total) if count else None
            if name == "b":
                base[token] = cover
            db.emit("equal_budget", **keys, score=name, budget=token, n=e.size, selected=count,
                    threshold=boundary if count else None, fraction=fraction, error=error, total=total,
                    cover=cover, event_rate=ratio(events, count), recall=ratio(events, event.sum()) if count else None,
                    events=events, positives=event.sum(), pp=100*(cover-base[token]) if cover is not None else None,
                    reason="" if count and total and event.any() else "zero denominator")


def boundaries(db, keys, x):
    folds = {}
    for i, day in enumerate(DATES[keys["split"]]):
        expected = dict(val_lodo=day, val_refit="refit", train_fit="train")[keys["fit"]]
        path = db.parents[day]/"detail/bins.npz"
        with np.load(path) as z:
            fold, cuts = z["fold"].item(), z["cuts"].tolist()
        check(fold == expected and 0 < len(cuts) <= 9 and np.isfinite(cuts).all()
              and cuts == sorted(set(cuts)) and folds.setdefault(fold, cuts) == cuts, keys, path, fold, cuts)
        sl = slice(i*len(SEEDS), (i+1)*len(SEEDS))
        check(np.array_equal(x["b_bin"][sl], np.searchsorted(cuts, x["b"][sl])), keys, path)
    if keys["fit"] == "val_lodo":
        common = read(db.history/"history.json")["cuts"].get("b")
        check((common is not None) == db.doc["train"], keys, "training b boundaries")
        return folds, "train" if common is not None else "", common
    fold, = folds
    return folds, fold, folds[fold]


def strata(db, keys, x, e, quartile):
    d, m, r = x["D"], x["M"], x["residual"]
    width = d*.5
    def describe(field, value, mask, sl=slice(None), **context):
        n = mask.sum()
        row = dict(keys, field=field, value=value, n=n, **context)
        if not n:
            db.emit("width_strata", **row, reason="empty")
            return
        z, residual, shift = e[sl][mask], r[sl][mask], m[sl][mask]
        db.emit("width_strata", **row, mean=z.mean(), median=np.median(z),
                p90=np.quantile(z, .9), large=(z >= 5).mean(), share=ratio(z.sum(), e[sl].sum()),
                under=np.maximum(residual, 0).sum()/e[sl].size, shift=shift.mean(),
                covered=(abs(residual-shift) <= width[sl][mask]).mean(), bias=-residual.mean(),
                mid_bias=(shift-residual).mean())
    describe("zero", 0, d == 0)
    for j in range(1, 5):
        describe("quartile", j, quartile == j)
    n = len(e)
    obs = np.searchsorted([0, 2], x["obs"])
    dec = np.broadcast_to(db.dec, e.shape)
    hour = np.broadcast_to(HOUR[None, :, None], e.shape)
    rest = np.broadcast_to(np.asarray([db.rest[day] for day in DATES[keys["split"]] for _ in SEEDS])[:, None, None], e.shape)
    folds, source, common = boundaries(db, keys, x)
    for i, (fold, cuts) in enumerate(folds.items()):
        sl = slice(i*len(SEEDS), (i+1)*len(SEEDS)) if keys["fit"] == "val_lodo" else slice(None)
        for j, (left, right) in enumerate(zip(["-inf", *cuts], [*cuts, "+inf"], strict=True)):
            for q in range(1, 5):
                describe("b_bin", f"{j}/Q{q}", (x["b_bin"][sl] == j) & (quartile[sl] == q), sl,
                         scope="within_fold", fold=fold, left_open=left, right_closed=right)
    for field, codes in dict(decile=dec, hour=hour, rest=rest, observed=obs).items():
        for j in np.unique(codes):
            for q in range(1, 5):
                describe(field, f"{j}/Q{q}", (codes == j) & (quartile == q))
    for label, half in (("current", width), ("history", x["Dh"]*.5), ("sqrt", x["q"])):
        code = np.searchsorted([.5, 1, 2, 3, 5], half)
        for center, error in (("mid", abs(r-m)), ("base", e)):
            for j in range(-1, 6):
                mask = code == j if j >= 0 else np.ones(e.shape, bool)
                count = mask.sum()
                db.emit("width_strata", **keys, field="calibration", value=j, center=center, scale=label,
                        n=count, forecast=ratio(half[mask].sum(), count), actual=ratio(error[mask].sum(), count),
                        absolute=ratio(abs(error[mask]-half[mask]).sum(), count),
                        coverage=ratio((error[mask] <= half[mask]).sum(), count))
    # Compare upper and lower halves of D around each parent mean, excluding constant cells.
    parent = ((np.arange(N)+hour*N)*2+rest)*3+obs
    for level in ("parent", "matched"):
        cells = parent
        context = {}
        if level == "matched":
            if common is None:
                db.emit("width_strata", **keys, field=level, value="above_cell_mean", n=e.size,
                        comparable=0, coverage=0, reason="cross_fold_not_comparable")
                continue
            cells = parent*16+np.searchsorted(common, x["b"])
            context = dict(b_source=source, b_cuts="|".join(map(str, common)))
        ids, inverse = np.unique(cells.ravel(), return_inverse=True)
        counts = np.bincount(inverse)
        mean = np.bincount(inverse, weights=d.ravel())/counts
        day = np.repeat(np.arange(n)//5, SIZE)
        first, last = np.full(len(ids), n), np.zeros(len(ids), int)
        np.minimum.at(first, inverse, day)
        np.maximum.at(last, inverse, day)
        above = d.ravel() > mean[inverse]
        high = np.bincount(inverse[above], minlength=len(ids))
        low = counts-high
        valid = (high > 0) & (low > 0) & (first != last) & (counts >= 20)
        sums = np.bincount(inverse, weights=e.ravel())
        top = np.bincount(inverse[above], weights=e.ravel()[above], minlength=len(ids))
        diff = top[valid]/high[valid]-(sums-top)[valid]/low[valid]
        support = counts[valid].sum()
        db.emit("width_strata", **keys, **context, field=level, value="above_cell_mean", n=e.size,
                constant=counts[(high == 0) | (low == 0)].sum(), single=counts[first == last].sum(),
                low_support=counts[counts < 20].sum(), comparable=support, coverage=support/e.size,
                difference=ratio(diff@counts[valid], support), reason="" if support else "no comparable cells")
        db.detail("cells_"+level, ids=ids, n=counts, high=high, total=sums, high_sum=top,
                  first=first, last=last, valid=valid, mean=mean,
                  b_cuts=common if level == "matched" else [])


def signs(dx, dy):
    a, b = dx != 0, dy != 0
    return dict(score_tie=~a, error_tie=~b, both=~a & ~b, comparable=a & b,
                agree=(dx*dy > 0), signed=np.sign(dx)*dy, oriented=a)


def pair_stats(values):
    n, m = values["comparable"], values["oriented"]
    return dict(rate=ratio(values["agree"], n), half=ratio(values["agree"]+.5*(m-n), m),
                difference=ratio(values["signed"], m), reason="" if n else "no comparable pairs")


def pairs(db, keys, x, e):
    days = DATES[keys["split"]]
    for name in ("D", "Da", "b", "B1.event", "M.event", "MW.event"):
        for i, day in enumerate(days):
            acc = {}
            for j, k in combinations(range(i*5, i*5+5), 2):
                for col, value in signs(x[name][j]-x[name][k], e[j]-e[k]).items():
                    if col not in acc:
                        acc[col] = np.zeros_like(value, float)
                    acc[col] += value
            n, m = acc["comparable"], acc["oriented"]
            valid, orient = n > 0, m > 0
            check(np.all(n+acc["score_tie"]+acc["error_tie"]-acc["both"] == 10), name)
            db.emit("seed_pairs", **keys, date=day, score=name, n=SIZE, no_pairs=(~valid).sum(),
                    rate=ratio((acc["agree"][valid]/n[valid]).sum(), valid.sum()),
                    half=ratio(((acc["agree"]+.5*(m-n))[orient]/m[orient]).sum(), orient.sum()),
                    difference=ratio((acc["signed"][orient]/m[orient]).sum(), orient.sum()),
                    **{k: a.sum() for k, a in acc.items()}, reason="" if valid.any() else "all tied")
    for name in ("D", "Da", "Ma", "B1.event"):
        for tol in (.5, 1.):
            rows = {}
            for i, j in combinations(range(len(days)), 2):
                a, b = days[i], days[j]
                if db.rest[a] != db.rest[b]:
                    continue
                def diff(arr):
                    return arr[5*i:5*i+5]-arr[5*j:5*j+5]
                ok = abs(diff(x["b"])) <= tol
                row = dict(candidates=ok.size, matched=ok.sum(), outside=(~ok).sum())
                check(row["matched"]+row["outside"] == 5*SIZE, row)
                if keys["fit"] != "val_lodo" or name == "D":
                    target = x["residual"] if name == "Ma" else e
                    row.update({k: v.sum() for k, v in signs(diff(x[name])[ok], diff(target)[ok]).items()})
                rows[a, b] = row
            def emit(a, b, omit, row):
                stats = pair_stats(row) if "agree" in row else dict(
                    reason="cross_fold_not_comparable" if row else "no same type pair")
                db.emit("date_pairs", **keys, score=name, tolerance=tol, first=a, second=b, removed=omit,
                        support=ratio(row.get("matched", 0), row.get("candidates", 0)), **row, **stats)
            for (a, b), row in rows.items():
                emit(a, b, "", row)
            for omit in [[], *removed(days)]:
                keep = [r for pair, r in rows.items() if not set(pair).intersection(omit)]
                emit("", "", "+".join(omit), {k: sum(row[k] for row in keep) for k in keep[0]} if keep else {})


def cross(db, split, fit, arm):
    keys = dict(split=split, fit=fit, arm=arm)
    days = DATES[split]
    rows = [(day, seed) for day in days for seed in SEEDS]
    x = {}
    for i, (day, seed) in enumerate(rows):
        for source in ("T", arm):
            path = db.parents[day]/f"detail/{seed}/{source}/points.npz"
            with np.load(path) as z:
                for name in z.files:
                    if name.count(".") > 1 or name.endswith(".direct"):
                        continue
                    if name not in x:
                        x[name] = np.full((len(rows), W, N), np.nan)
                    x[name][i] = z[name]
    check(all(np.isfinite(a).all() for a in x.values()) and all(k+".event" in x for k in LEVELS), keys)
    x.update(q=Q*np.sqrt(np.maximum(x["b"], 0)), absM=abs(x["M"]))
    e = abs(x["residual"])
    cuts = read(db.history/"history.json")["cuts"][arm]
    quartile = np.where(x["D"] == 0, 1, 1+np.searchsorted(cuts, x["D"]))
    check(quartile.min() >= 1 and quartile.max() <= 4, arm)
    strata(db, keys, x, e, quartile)
    pairs(db, keys, x, e)
    fixed = ("b", "obs", "q", "Dh", "D", "absM")
    rank = [*fixed, "Da", "Dma", *(k for k in x if "." in k)]
    scopes = [("side", "", "", slice(None), fixed if fit == "val_lodo" else rank)]
    for i, (day, seed) in enumerate(rows):
        scopes.append(("daily", day, seed, i, rank))
        if i % 5 == 0:
            scopes.append(("date", day, "", slice(i, i+5), rank))
    for scope, day, seed, sl, methods in scopes:
        budget(db, dict(keys, scope=scope, date=day, seed=seed),
               {k: x[k][sl] for k in methods}, e[sl], quartile[sl] == 4)
    if fit == "val_lodo":
        # Fold-local ranking, pooled numerators. Do not rank probabilities across held days.
        totals = {}
        for row in db.tables["equal_budget"]:
            if row["scope"] != "date":
                continue
            k = row["score"], row["budget"]
            values = totals.setdefault(k, dict.fromkeys(("n", "selected", "error", "total", "events", "positives"), 0))
            for col in values:
                values[col] += row[col]
        for (name, token), row in totals.items():
            ref = totals["b", token]
            cover = ratio(row["error"], row["total"]) if row["selected"] else None
            db.emit("equal_budget", **keys, score=name, budget=token, scope="pooled_folds", date="", seed="",
                    **row, cover=cover, event_rate=ratio(row["events"], row["selected"]),
                    recall=ratio(row["events"], row["positives"]) if row["selected"] else None,
                    pp=100*(cover-ref["error"]/ref["total"]) if cover is not None else None,
                    reason="" if cover is not None else "zero denominator")
