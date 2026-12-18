"""Within-road ranks and negative controls on common destination support."""
from itertools import combinations

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, SIZE, W, require
from .statistics import auc, rank_counts


def within(p, emit, meta, score, y, mask, root):
    a = score.reshape(-1, N)
    mean = a.mean(0)
    between, within_var = mean.var(), a.var(0).mean()
    require(np.isclose(score.var(), between+within_var, rtol=1e-8, atol=1e-12), "variance")
    labels, valid = y.reshape(-1, N), mask.reshape(-1, N)
    restricted = meta["comparison_scope"] == "within_holdout"
    groups = np.repeat(p.day, W)
    dates = p.dates.tolist() if restricted else [""]
    parts = []
    for i, date in enumerate(dates):
        select = groups == i if restricted else slice(None)
        z, q, m = labels[select], a[select], valid[select]
        road = np.asarray([auc(y1[v], s[v])[1:] if v.any() else (0, 0, 0, 0)
                           for y1, s, v in zip(z.T, q.T, m.T, strict=True)])
        n = m.sum(0)
        wins = (m & z).sum(0)
        require(np.array_equal(wins*(n-wins), road[:, 1]), "within-road fold pairs")
        parts.append(np.column_stack((road[:, :2], np.rint(n*road[:, 2]), n, wins, road[:, 3])))
        if restricted:
            summarize(emit, meta, parts[-1], "road_fold", date=date)
    values = np.sum(parts, axis=0)
    require(np.array_equal(values[:, 3], valid.sum(0)), "road coverage")
    np.savez_compressed(root/("rank_"+"_".join(meta[k] for k in ("fit", "direction", "method"))+".npz"),
                        n=values[:, 3], wins=values[:, 4], mean=mean, concordance=values[:, 0],
                        pairs=values[:, 1], tied_rows=values[:, 2], tied_pairs=values[:, 5],
                        folds=np.asarray(dates),
                        by_fold=np.asarray(parts), comparison_scope=meta["comparison_scope"],
                        score_source=meta["score_source"])
    summarize(emit, meta, values, "road", score_mean=score.mean(), variance=score.var(),
              between=between, within=within_var)
    if restricted:
        for scope in ("pair", "cross_date"):
            emit("within_road", **meta, scope=scope, reason="cross_fold_not_comparable")
        return
    # Frozen scores use the same parameters for every source and destination date.
    dates = len(p.dates)
    def cube(x):
        return x.reshape(p.draws, dates, SIZE)
    q, z, valid = map(cube, (score, y, mask))
    total, pairs, eligible, missing, ties = 0., 0, 0, 0, 0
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
        ties += (right == 0).sum()
        total += wins
        pairs += count
        eligible += ok.size
    require(eligible+missing == dates*(dates-1)//2*p.draws*SIZE, "date pairs")
    emit("within_road", **meta, scope="cross_date", tied=ties, n=eligible, pairs=pairs, missing=eligible-pairs,
         other_type=missing, concordance=total, weighted=ratio(total, pairs),
         reason="" if pairs else ("no_pairs" if eligible else "singleton"))


def summarize(emit, meta, values, scope, **fields):
    good = values[:, 1] > 0
    total, pairs, tied, n, wins, tied_pairs = values.sum(0)
    require(tied_pairs <= pairs and tied <= n, "rank ties")
    emit("within_road", **meta, scope=scope, n=n, wins=wins, tied_pairs=tied_pairs, tied_rows=tied, tied=ratio(tied, n),
         roads=good.sum(), coverage=good.mean(), pairs=pairs, concordance=total,
         weighted=ratio(total, pairs), reason="" if pairs else "no_pairs",
         equal=np.mean(values[good, 0]/values[good, 1]) if good.any() else None, **fields)


def controls(p, emit, meta, prediction, baseline, reference):
    """Use destination labels, order, reference and mask for every move."""
    from .targets import route
    meta = dict(meta, policy="vote", baseline=reference)
    restricted = meta["comparison_scope"] == "within_holdout"
    side = meta["direction"]
    fixed = p.source["constants"]["fixed"]
    dates = len(p.dates)
    indices = np.arange(p.n, dtype=np.int32)
    day = np.asarray(p.day).reshape(-1)

    def compare(axis, group, idx, permutations):
        is_date = axis == "date"
        require(not (is_date and restricted), "cross-fold shift")
        valid = p.strict[idx]
        z = p.D[side][idx][valid] > 0
        order = p.order[idx]
        default = route(baseline[idx], side, order, fixed, .5)
        groups = day[idx[valid]//SIZE] if restricted else None

        def measure(q):
            _, concordance, pairs, _ = rank_counts(z, q[valid], groups)
            choice = route(q, side, order, fixed, .5)
            gain = p.D["id"][idx]*(choice.astype(np.int8)-default)
            return np.array([((q[valid]-z)**2).sum(), concordance, pairs, gain.sum()])

        actual = measure(prediction[idx])
        moves = []
        for source in permutations:
            require(len(idx) == len(source) and np.all(idx != source), "control mapping")
            if is_date:
                require(np.array_equal(idx % SIZE, source % SIZE)
                        and np.array_equal(idx//(dates*SIZE), source//(dates*SIZE))
                        and np.all(day[idx//SIZE] != day[source//SIZE])
                        and np.array_equal(p.index["rest"][idx], p.index["rest"][source]), "date mapping")
            else:
                require(np.array_equal(idx//SIZE, source//SIZE) and np.array_equal(idx % N, source % N)
                        and np.array_equal(p.index["hour"][idx], p.index["hour"][source]), "hour mapping")
            moved = measure(prediction[source])
            require(moved[2] == actual[2], "changed target pairs")
            moves.append(moved)
        require(moves, "missing rotations")
        bs, right, pairs, value = np.mean(moves, axis=0)
        n = valid.sum()
        row = dict(shifts=len(moves), n=len(idx), strict=n, pairs=pairs,
                   bs=ratio(actual[0], n), shifted_bs=ratio(bs, n), bs_loss=ratio(bs-actual[0], n),
                   auc=ratio(actual[1], pairs), shifted_auc=ratio(right, pairs),
                   rank_loss=ratio(actual[1]-right, pairs), gain=actual[3]/len(idx),
                   shifted_gain=value/len(idx), gain_loss=(actual[3]-value)/len(idx))
        emit("alignment_controls", **meta, axis=axis, group=group, excluded=0, **row,
             reason="" if pairs else ("rank_undefined" if n else "no_strict"))
        return row

    if restricted:
        emit("alignment_controls", **meta, axis="date", group="all", reason="cross_fold_not_comparable")
    else:
        rows, excluded, excluded_strict = [], 0, 0
        for kind in sorted({b["daytype"] for b in p.blocks}):
            ids = [i for i in range(dates) if p.blocks[i]["daytype"] == kind]
            cube = indices.reshape(p.draws, dates, SIZE)[:, ids]
            if len(ids) < 2:
                excluded += cube.size
                count = p.strict[cube].sum()
                excluded_strict += count
                emit("alignment_controls", **meta, axis="date", group=kind, excluded=cube.size,
                     excluded_strict=count, reason="singleton")
                continue
            rotations = (np.roll(cube, shift, 1).ravel() for shift in range(1, len(ids)))
            rows.append(compare("date", kind, cube.ravel(), rotations))
        n, strict = (sum(r[k] for r in rows) for k in ("n", "strict"))
        require(n+excluded == p.n and strict+excluded_strict == p.strict.sum(), "date target coverage")
        stats = {}
        for field in ("bs", "shifted_bs", "bs_loss", "auc", "shifted_auc", "rank_loss",
                      "gain", "shifted_gain", "gain_loss"):
            weight = "n" if "gain" in field else "strict"
            valid = [r for r in rows if r[field] is not None]
            denom = sum(r[weight] for r in valid)
            stats[field] = ratio(sum(r[field]*r[weight] for r in valid), denom)
            if field == "auc":
                stats["rank_targets"] = denom
        emit("alignment_controls", **meta, axis="date", group="all", n=n, strict=strict,
             pairs=sum(r["pairs"] for r in rows), excluded=excluded, excluded_strict=excluded_strict,
             **stats, reason="singleton" if not n else "no_strict" if not strict else
             "rank_undefined" if stats["auc"] is None else "")
    hours = indices.reshape(-1, W, N)[:, 1:].reshape(-1, 12, N)
    require(hours.size+len(p.blocks)*N == p.n, "hour coverage")
    compare("hour", "01-23", hours.ravel(), [np.roll(hours, 6, axis=1).ravel()])
    emit("alignment_controls", **meta, axis="hour", group="00", excluded=len(p.blocks)*N, reason="singleton")
