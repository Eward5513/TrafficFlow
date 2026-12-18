"""Within-road ranks and negative controls on common destination support."""
from itertools import combinations

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, SIZE, W, require
from .statistics import auc


def within(p, emit, meta, score, y, mask, root):
    a = score.reshape(-1, N)
    mean = a.mean(0)
    between, within_var = mean.var(), a.var(0).mean()
    require(np.isclose(score.var(), between+within_var, rtol=1e-8, atol=1e-12), "variance")
    labels, valid = y.reshape(-1, N), mask.reshape(-1, N)
    values = np.asarray([auc(z[m], s[m])[1:3] for z, s, m in zip(labels.T, a.T, valid.T, strict=True)])
    good = values[:, 1] > 0
    n = valid.sum(0)
    wins = (valid & labels).sum(0)
    require(np.array_equal(wins*(n-wins), values[:, 1]), "within-road pairs")
    np.savez_compressed(root/("rank_"+"_".join(meta[k] for k in ("fit", "direction", "method"))+".npz"),
                        n=n, wins=wins, mean=mean, concordance=values[:, 0], pairs=values[:, 1])
    total, pairs = values.sum(0)
    emit("within_road", **meta, scope="road", n=n.sum(), score_mean=score.mean(), variance=score.var(),
         between=between, within=within_var, roads=good.sum(), coverage=good.mean(), pairs=pairs,
         concordance=total, weighted=ratio(total, pairs), reason="" if pairs else "no_pairs",
         equal=np.mean(values[good, 0]/values[good, 1]) if good.any() else None)
    dates = len(p.dates)
    def cube(x):
        return x.reshape(p.draws, dates, SIZE)
    q, z, valid = map(cube, (score, y, mask))
    total, pairs, eligible, missing = 0., 0, 0, 0
    for i, j in combinations(range(dates), 2):
        if p.blocks[i]["daytype"] != p.blocks[j]["daytype"]:
            missing += SIZE*p.draws
            continue
        ok = valid[:, i] & valid[:, j] & (z[:, i] != z[:, j])
        diff = (q[:, i]-q[:, j])[ok]
        count = len(diff)
        right = np.where(z[:, i][ok], diff, -diff)
        wins = (right > 0).sum()+.5*(right == 0).sum()
        require(wins <= count, "date-pair support")
        emit("within_road", **meta, scope="pair", first=p.dates[i], second=p.dates[j],
             n=ok.size, pairs=count, missing=ok.size-count, concordance=wins, tied=(right == 0).sum(),
             weighted=ratio(wins, count), reason="" if count else "no_pairs")
        total += wins
        pairs += count
        eligible += ok.size
    require(eligible+missing == dates*(dates-1)//2*p.draws*SIZE, "date pairs")
    emit("within_road", **meta, scope="cross_date", n=eligible, pairs=pairs, missing=eligible-pairs,
         other_type=missing, concordance=total, weighted=ratio(total, pairs), reason="" if pairs else "no_pairs")


def controls(p, emit, meta, prediction, baseline):
    """Move probabilities only. High-side actions use the destination order."""
    side = meta["direction"]
    D = p.D[side]
    fixed = p.source["constants"]["fixed"]
    def gain(q, idx, original=False):
        default = (p.order[idx] > 0) == fixed if side == "hi" else fixed
        tie = ((p.order[idx] < 0) if side == "hi" else False) if original else default
        return D[idx]*(np.where(q == .5, tie, q > .5).astype(float)-default)

    def compare(axis, group, idx, permutations):
        z = D[idx] > 0
        valid = p.strict[idx]
        ref = baseline[idx]
        actual = prediction[idx]
        def measure(q):
            rank = auc(z[valid], q[valid])[0]
            return [((q[valid]-z[valid])**2).sum(), rank if rank is not None else np.nan,
                    (gain(q, idx, meta["method"].startswith("raw."))-gain(ref, idx)).sum()]
        real = measure(actual)
        moves = []
        for step, source in enumerate(permutations, 1):
            require(len(idx) == len(source) and np.all(idx != source), "control mapping")
            moves.append(measure(prediction[source]))
            require(len(moves) == step, axis)
        if not moves:
            emit("alignment_controls", **meta, axis=axis, group=group, n=0, excluded=len(idx),
                 reason="singleton")
            return
        n = valid.sum()
        bs, rank, value = np.mean(moves, axis=0)
        emit("alignment_controls", **meta, axis=axis, group=group, shifts=len(moves), n=len(idx),
             excluded=0, strict=n, bs=ratio(real[0], n), shifted_bs=ratio(bs, n),
             bs_loss=ratio(bs-real[0], n), auc=real[1] if np.isfinite(rank) else None,
             shifted_auc=rank if np.isfinite(rank) else None,
             rank_loss=real[1]-rank if np.isfinite(rank) else None, gain=real[2]/len(idx),
             shifted_gain=value/len(idx), gain_loss=(real[2]-value)/len(idx),
             reason="" if np.isfinite(rank) else "rank_undefined")

    dates = len(p.dates)
    indices = np.arange(p.n, dtype=np.int32)
    for kind in (0, 1):
        ids = sorted([i for i in range(dates) if p.blocks[i]["daytype"] == kind],
                     key=lambda i: p.blocks[i]["date"])
        if ids:
            cube = indices.reshape(p.draws, dates, SIZE)[:, ids]
            compare("date", kind, cube.ravel(), (np.roll(cube, shift, 1).ravel()
                                                for shift in range(1, len(ids))))
    # slot 11 is the only member of the initial hour. Skip it, never pad or cross days.
    hours = indices.reshape(-1, W, N)[:, 1:].reshape(-1, 12, N)
    compare("hour", "01-23", hours.ravel(), [np.roll(hours, 6, axis=1).ravel()])
    compare("hour", "00", indices.reshape(-1, W, N)[:, 0].ravel(), [])
