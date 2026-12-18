"""Paired additive effects, exact tied ranks and synchronized small-day sensitivity."""
from functools import lru_cache
from itertools import product

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import SIZE, require


@lru_cache(None)
def draws(n):
    return np.asarray(list(product(range(n), repeat=n)), dtype=np.int8)


def interval(numerators, counts):
    v, n = np.asarray(numerators, float), np.asarray(counts, float)
    if len(n) > 5 or not (n > 0).all():
        return dict(reason="training" if len(n) > 5 else "unsupported date")
    idx = draws(len(v))
    scores = v[idx].sum(1)/n[idx].sum(1)
    effects = v/n
    omit = (effects.sum()-effects)/(len(n)-1)
    j = np.argmax(abs(v))
    return dict(reason="", pooled=v.sum()/n.sum(), date_mean=effects.mean(), favorable=int((v > 0).sum()),
                adverse=int((v < 0).sum()), same=int((np.sign(v) == np.sign(v.sum())).sum()),
                omit_min=omit.min(), omit_max=omit.max(), largest_index=j, largest_abs=abs(v[j])/n.sum(),
                largest_share=abs(v[j]/v.sum()) if abs(v.sum()/n.sum()) > 1e-10 else None,
                low=np.quantile(scores, .025), high=np.quantile(scores, .975))


def effects(emit, meta, metric, baseline, dates, rows):
    n = [r["n"] for r in rows]
    diffs = [r["sum"] for r in rows]
    for date, a, b in zip(dates, diffs, n, strict=True):
        emit("paired_effects", **meta, metric=metric, baseline=baseline, date=date, n=b,
             numerator=a, effect=ratio(a, b))
    emit("paired_effects", **meta, metric=metric, baseline=baseline, date="", n=sum(n),
         numerator=sum(diffs), effect=ratio(sum(diffs), sum(n)), **interval(diffs, n))


def scopes(p, short=False):
    for (scope, date, seed), blocks in p.scopes():
        if short and scope not in ("date", "pooled"):
            continue
        if blocks[-1]-blocks[0]+1 == len(blocks):
            idx = slice(blocks[0]*SIZE, (blocks[-1]+1)*SIZE)
        else:
            idx = (np.asarray(blocks, np.int32)[:, None]*SIZE+np.arange(SIZE, dtype=np.int32)).ravel()
        yield dict(scope=scope, date=date, seed=seed), idx


def auc(y, p):
    """Mann–Whitney numerator via midranks, no cross-group pairs."""
    wins = int(y.sum())
    pairs = wins*(len(y)-wins)
    if not len(y):
        return None, 0, 0, None, 0
    order = np.argsort(p, kind="stable")
    score = p[order]
    starts = np.flatnonzero(np.r_[True, score[1:] != score[:-1]])
    count = np.diff(np.r_[starts, len(y)])
    pos = np.add.reduceat(y[order], starts, dtype=np.int64)
    tied = (count[count > 1].sum())/len(y)
    value = pos @ (starts+(count+1)*.5)-wins*(wins+1)/2
    require(0 <= value <= pairs and count.sum() == len(y) and pos.sum() == wins, "rank counts")
    return ratio(value, pairs), value, pairs, tied, int(pos @ (count-pos))


def rank_counts(y, pred, groups=None):
    if groups is None:
        return auc(y, pred)[:4]
    total = pairs = tied = count = 0
    for group in np.unique(groups):
        use = groups == group
        _, wins, n, repeat, _ = auc(y[use], pred[use])
        size = int(use.sum())
        positive = int(y[use].sum())
        require(n == positive*(size-positive), "within-fold pair denominator")
        total += wins
        pairs += n
        tied += repeat*size
        count += size
    require(count == len(y), "fold rank coverage")
    return ratio(total, pairs), total, pairs, ratio(tied, count)


def losses(z, prob):
    q = np.clip(prob, 1e-12, 1-1e-12)
    return np.square(prob-z), -np.where(z, np.log(q), np.log1p(-q))


def basic(y, pred, hard, groups=None):
    n = len(y)
    cm = np.bincount(y.astype(np.int8)*2+hard, minlength=4)
    a, b, c, d = cm
    require(cm.sum() == n, "confusion")
    rank, concordance, pairs, tied = rank_counts(y, pred, groups)
    bs, ll = losses(y, pred)
    vals = (1, 10, 25, 50, 75, 90, 99)
    q = np.percentile(pred, vals) if n else [None]*7
    return dict(n=n, n00=a, n01=b, n10=c, n11=d, rate=ratio(c+d, n), prediction=ratio(pred.sum(), n),
                sd=pred.std() if n else None, minimum=pred.min() if n else None, maximum=pred.max() if n else None,
                **dict(zip([f"p{i:02}" for i in vals], q)), tied=tied, below=ratio((pred < .5).sum(), n),
                equal=ratio((pred == .5).sum(), n), above=ratio((pred > .5).sum(), n),
                choice=ratio(b+d, n), accuracy=ratio(a+d, n), ba=(a/(a+b)+d/(c+d))/2 if (a+b) and (c+d) else None,
                auc=rank, concordance=concordance, pairs=pairs,
                bs_sum=bs.sum(), ll_sum=ll.sum(), bs=ratio(bs.sum(), n), ll=ratio(ll.sum(), n),
                reason="" if pairs else ("no_within_fold_pairs" if n and groups is not None else "single_class" if n else "empty"))


def sampling(emit, meta, rows, fields):
    for scope in ("date", "seed"):
        selected = [r for r in rows if r["scope"] == scope]
        for field in fields:
            values = [r[field] for r in selected if r[field] is not None]
            emit("sampling_summary", **meta, scope=scope, metric=field, valid=len(values), total=len(selected),
                 mean=np.mean(values) if values else None, sd=np.std(values, ddof=1) if len(values) > 1 else None)
