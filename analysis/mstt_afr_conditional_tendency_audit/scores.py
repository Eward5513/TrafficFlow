"""Matched probability losses, reliability and score-bin costs."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import SIZE, require
from .decisions import sensitive
from .ranking import controls, within
from .statistics import basic, effects, losses, sampling, scopes


def reliability(p, emit, meta, prob, z, valid, D, folds, hard_group=None):
    def summarize(idx, cuts, kind, fold, date):
        ids = np.searchsorted(cuts, prob[idx])
        size = len(cuts)+1
        def total(weights=None):
            return np.bincount(ids, weights, minlength=size)
        rows = total()
        v = valid[idx]
        n = total(v)
        wins = total(v & z[idx])
        sums = total(prob[idx]*v)
        pos = total(np.maximum(D[idx], 0))
        neg = total(np.maximum(-D[idx], 0))
        # Count a physical slot once per bin even across different observation draws.
        if p.draws == 1:
            keys = n
        else:
            token = p.physical[idx].astype(np.int32)*size+ids.astype(np.int32)
            seen = np.zeros(len(p.dates)*SIZE*size, bool)
            seen[token[v]] = True
            keys = seen.reshape(-1, size).sum(0)
        require(rows.sum() == len(idx) and n.sum() == v.sum() and np.all(keys <= n)
                and np.isclose((pos-neg).sum()/max(1, len(idx)), D[idx].sum()/max(1, len(idx)),
                               atol=1e-8, rtol=1e-8), "reliability coverage")
        used = np.flatnonzero(n)
        spread = None
        if len(used) >= 2:
            lo, hi = used[[0, -1]]
            spread = wins[hi]/n[hi]-wins[lo]/n[lo]
        opposite = (2*wins-n)*(pos-neg) < 0
        for j in range(size):
            emit("reliability_bins", **meta, kind=kind, fold=fold, date=date, group=j,
                 lower=cuts[j-1] if j else 0., upper=cuts[j] if j < len(cuts) else 1.,
                 nonempty=len(used), rows=rows[j], n=n[j], physical=keys[j], support=n[j]/p.draws,
                 wins=wins[j], mean=ratio(sums[j], n[j]), rate=ratio(wins[j], n[j]),
                 bias=ratio(sums[j]-wins[j], n[j]), D=ratio(pos[j]-neg[j], rows[j]),
                 positive=pos[j], negative=neg[j], win_size=ratio(pos[j], wins[j]),
                 loss_size=ratio(neg[j], n[j]-wins[j]), opposite=opposite[j], spread=spread,
                 coverage=ratio(n[j], n.sum()), reason="" if n[j] else "empty")
        emit("bin_summary", **meta, kind=kind, fold=fold, date=date, rows=len(idx), n=n.sum(),
             spread=spread, occupied=len(used), opposite=opposite.sum(),
             opposite_share=ratio(rows[opposite].sum(), len(idx)), ece=ratio(abs(sums-wins).sum(), n.sum()))
        return ratio(abs(sums-wins).sum(), n.sum())

    all_rows = np.arange(p.n, dtype=np.int32)
    fixed = np.arange(1, 10)/10
    ece = summarize(all_rows, fixed, "width", "", "")
    for scope, sl in scopes(p, short=True):
        if scope["date"]:
            summarize(all_rows[sl], fixed, "width", "", scope["date"])
    for fold, idx, cuts in folds:
        summarize(idx, cuts, "fit", fold, fold if len(folds) > 1 else "")
        if len(folds) == 1:
            for scope, sl in scopes(p, short=True):
                if scope["date"]:
                    summarize(all_rows[sl], cuts, "fit", fold, scope["date"])
        if hard_group is not None:
            for j in (0, 1):
                subset = idx[hard_group[idx] == j]
                summarize(subset, cuts, "route"+str(j), fold, "")
    return ece


def probability(p, emit, root, meta, prob, hard, bins, refs, primary=False, align=None,
                label=None, hard_group=None):
    require(prob.shape == hard.shape == (p.n,) and np.isfinite(prob).all()
            and 0 <= prob.min() <= prob.max() <= 1, meta)
    side = meta["direction"]
    if label is None:
        D = p.D[side]
        y, valid = D > 0, p.strict
    else:
        y, valid, D = label
    ece = reliability(p, emit, meta, prob, y, valid, D, bins, hard_group)
    if primary and p.split != "train":
        within(p, emit, meta, prob, y, valid, root)
        if align in refs:
            controls(p, emit, meta, prob, refs[align], align)
    holdout = meta["comparison_scope"] == "within_holdout"
    day = np.repeat(p.day, SIZE) if holdout else None

    def metrics(idx, mask):
        groups = day[idx][mask] if holdout else None
        return basic(y[idx][mask], prob[idx][mask], hard[idx][mask], groups)

    rows = []
    for scope, idx in scopes(p):
        mask = valid[idx]
        stats = metrics(idx, mask)
        phys = p.physical[idx][mask]
        stats.update(physical=int(np.count_nonzero(np.bincount(phys))) if scope["scope"] in
                     ("pooled", "date") else len(phys), rows=len(mask), **scope)
        rows.append(stats)
        if scope["scope"] == "pooled":
            emit("probability_metrics", **meta, **stats, ece=ece)
        else:
            emit("metrics_by_date_seed", **meta, **stats)
    require(sum(r["n"] for r in rows if r["scope"] == "daily") == valid.sum(), "strict totals")
    if holdout:
        for field in ("concordance", "pairs"):
            require(sum(r[field] for r in rows if r["scope"] == "date") == rows[-1][field],
                    "pooled ranks must sum held-day statistics")
    sampling(emit, meta, rows, ["bs", "ll", "ba", "auc", "accuracy", "choice", "rate"])
    if primary and label is None:
        for scope, idx in scopes(p, short=True):
            mask = p.non_near[idx]
            stats = metrics(idx, mask)
            emit("non_near", **meta, **scope, **stats)
    current = losses(y, prob)
    counts = valid.reshape(-1, SIZE).sum(1)
    for name, ref in refs.items():
        if name == meta["method"]:
            continue
        for metric, value, prior in zip(("BS", "LL"), current, losses(y, ref), strict=True):
            delta = prior-value
            change = (delta*valid).reshape(-1, SIZE).sum(1)
            reference = (prior*valid).reshape(-1, SIZE).sum(1)
            daily, by_seed = [], []
            for (scope, date, seed), blocks in p.scopes():
                n, gain, baseline = (x[blocks].sum() for x in (counts, change, reference))
                if scope == "date":
                    daily.append(dict(n=n, sum=gain))
                if scope == "seed" and n:
                    by_seed.append(gain/n)
                emit("probability_gain", **meta, baseline=name, metric=metric, scope=scope, date=date, seed=seed,
                     n=n, base_sum=baseline, numerator=gain, delta=ratio(gain, n),
                     skill=ratio(gain, baseline), reason="" if baseline > 1e-10 else "zero baseline")
            emit("sampling_summary", **meta, scope="seed", metric="delta_"+metric, baseline=name,
                 valid=len(by_seed), total=p.draws, mean=np.mean(by_seed) if by_seed else None,
                 sd=np.std(by_seed, ddof=1) if len(by_seed) > 1 else None)
            effects(emit, meta, metric, name, p.dates, daily)
            if primary and label is None:
                sensitive(p, emit, meta, delta, metric, name, value, valid)


def calibration_gain(p, emit, meta, raw, calibrated, reference):
    y = p.D[meta["direction"]] > 0
    counts = p.strict.reshape(-1, SIZE).sum(1)
    arrays = [losses(y, q) for q in (raw, calibrated, reference)]
    for i, metric in enumerate(("BS", "LL")):
        sums = [(values[i]*p.strict).reshape(-1, SIZE).sum(1) for values in arrays]
        daily = []
        for (scope, date, _), blocks in p.scopes():
            if scope not in ("pooled", "date"):
                continue
            n = counts[blocks].sum()
            a, b, rt = (v[blocks].sum() for v in sums)
            require(np.isclose(a-b, (rt-b)-(rt-a), rtol=1e-10, atol=1e-8), "calibration identity")
            emit("calibration_gain", **meta, scope=scope, date=date, metric=metric, n=n,
                 raw_sum=a, calibrated_sum=b, rt_sum=rt, numerator=a-b, delta=ratio(a-b, n),
                 raw_vs_rt=ratio(rt-a, n), cal_vs_rt=ratio(rt-b, n), raw_numerator=rt-a,
                 cal_numerator=rt-b, reason="" if n else "no_strict")
            if date:
                daily.append(dict(n=n, sum=a-b))
        effects(emit, meta, metric, "raw."+meta["method"][4:], p.dates, daily)
