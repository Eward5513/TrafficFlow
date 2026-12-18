"""Additive activation diagnostics. Only the fitted table decides which rows activate."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import SIZE, require
from .design import EPS, LAYERS
from .statistics import losses
from .targets import route


def partitions(p, folds):
    yield "pooled", "", "", "", list(range(len(p.blocks)))
    for name, field in (("date", "date"), ("daytype", "daytype"), ("fold", None)):
        values = [b[field] for b in p.blocks] if field else folds
        for value in sorted(set(values)):
            ids = [i for i, v in enumerate(values) if v == value]
            dates = {p.blocks[i]["date"] for i in ids}
            kinds = {p.blocks[i]["daytype"] for i in ids}
            fit = {folds[i] for i in ids}
            yield (name, next(iter(dates)) if len(dates) == 1 else "",
                   next(iter(kinds)) if len(kinds) == 1 else "",
                   next(iter(fit)) if len(fit) == 1 else "", ids)


def activation(p, emit, meta, kind, direct, reference, status, final, folds, unseen_type, pred, prior):
    prob = kind == "p"
    used = status == 2
    direction = meta["direction"]
    fixed = p.source["constants"]["fixed"]
    choice, default = [route(v, direction, p.order, fixed, .5 if prob else 0.) for v in (pred, prior)]
    changed = abs(pred-prior) > EPS
    switched = choice != default
    if direct == reference:
        require(not (changed & ~used).any() and not (switched & ~used).any(), "fallback prediction")
    valid = p.strict if prob else np.ones(p.n, bool)

    def totals(x):
        return x.reshape(-1, SIZE).sum(1)

    counts = dict(unseen=totals(status == 0), support_only=totals(status == 1),
                  days_only=totals(status == 3), both=totals(status == 4),
                  eligible=totals(used), used=totals(used), changed=totals(changed),
                  switched=totals(switched), used_changed=totals(used & changed),
                  used_switched=totals(used & switched), valid=totals(valid),
                  valid_used=totals(valid & used), valid_changed=totals(valid & changed),
                  unseen_daytype=np.asarray(unseen_type, dtype=int)*SIZE)
    # Code -1 marks a direct hit. Every other code is the terminal ancestor.
    histogram = np.stack([np.bincount(row+1, minlength=len(LAYERS)+1)
                          for row in final.reshape(-1, SIZE)])
    require(np.array_equal(histogram[:, 0], counts["used"]), "direct hits")
    sources = {name: histogram[:, i] for i, name in enumerate(LAYERS, 1) if histogram[:, i].any()}
    sources[meta["method"]] = totals(used)
    require(np.array_equal(sum(sources.values()), np.full(len(p.blocks), SIZE)), "final sources")
    deltas = {"MAE": p.D["id"]*(choice.astype(np.int8)-default)}
    if prob:
        y = p.D[direction] > 0
        for metric, parent, child in zip(("BS", "LL"), losses(y, prior), losses(y, pred), strict=True):
            deltas[metric] = (parent-child)*valid
    sums = {k: (totals(v), totals(v*used), totals(v*~used)) for k, v in deltas.items()}
    for scope, date, daytype, fold, ids in partitions(p, folds):
        fields = dict(meta, kind=kind, direct_parent=direct, baseline=reference,
                      scope=scope, date=date, daytype=daytype, fold=fold)
        c = {k: col[ids].sum() for k, col in counts.items()}
        n = len(ids)*SIZE
        require(c["unseen"]+c["support_only"]+c["days_only"]+c["both"]+c["used"] == n, "activation counts")
        emit("activation", **fields, **c, n=n, low_support=c["support_only"]+c["both"],
             few_days=c["days_only"]+c["both"], usage=c["used"]/n, eligible_rate=c["eligible"]/n,
             valid_usage=ratio(c["valid_used"], c["valid"]), changed_rate=c["changed"]/n,
             valid_changed_rate=ratio(c["valid_changed"], c["valid"]), switch_rate=c["switched"]/n,
             reason="" if c["used"] else "no_activation")
        for source, col in sources.items():
            emit("fallback_sources", **fields, source=source, count=col[ids].sum(), n=n)
        for metric, stats in sums.items():
            full, active, back = (v[ids].sum() for v in stats)
            require(np.isclose(full, active+back, atol=1e-8, rtol=1e-8), "activation accounting")
            total, m = (n, c["used"]) if metric == "MAE" else (c["valid"], c["valid_used"])
            emit("activation_gain", **fields, metric=metric, policy=("vote" if prob else "cost")
                 if metric == "MAE" else "probability", n=total, used=m, coverage=ratio(m, total),
                 numerator=full, delta=ratio(full, total), used_sum=active if m else None,
                 used_delta=ratio(active, m), fallback_sum=back, fallback_n=total-m,
                 reason="" if m else ("no_strict_active" if c["used"] else "no_activation"))
