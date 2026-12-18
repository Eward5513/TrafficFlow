"""Transfer of train-defined cell deviations and prespecified same-road contrasts."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, require
from .conditional import fields, index, load, lookup, raw
from .design import DIRECTIONS, LAYERS, WIDTHS


def cells(p, data, fit, root, emit):
    dest = root/"condition_cells"
    dest.mkdir()
    for name in LAYERS:
        train = load(fit, name)
        cols = fields(name)
        if p.split == "train":
            current = train
        else:
            current = raw(p, index(data, cols), np.ones(p.n, bool), detail=True)
        key = current["key"]
        pos, seen = lookup(train, key)
        for field in reversed(cols):
            current["group_"+field] = key % WIDTHS[field]
            key = key//WIDTHS[field]
        require(not key.any(), name)
        for side in DIRECTIONS:
            wins, n = current[side+"_wins"], current["strict"]
            delta = (2*wins-n)*current[side+"_sum"]
            opposite = delta < 0
            emit("cell_disagreement", layer=name, direction=side, cells=len(n), rows=p.n,
                 opposite=opposite.sum(), share=current["rows"][opposite].sum()/p.n,
                 unseen=current["rows"][~seen].sum())
            if name == "G":
                continue
            parent = load(fit, LAYERS[name][0])
            radix = int(np.prod([WIDTHS[k] for k in LAYERS[name][1:]]))
            j, ok = lookup(parent, train["key"]//radix)
            require(ok.all(), "training parent")
            prob = train[side+"p0"]
            prior = parent[side+"p0"][j]
            dev = prob-prior
            current[side+"_residual"] = np.where(seen, current[side+"_rate"]-prior[pos], np.nan)
            support = train["effective"]
            good = support > 0
            if not good.any():
                continue
            def group(kind, number, selected):
                match = seen & selected[pos]
                total = n[match].sum()
                w = n[match]
                mapping = pos[match]
                value = ratio(wins[match].sum(), total)
                emit("conditional_replication", layer=name, direction=side, kind=kind, group=number,
                     cells=selected.sum(), cell_share=selected.mean(), train_support=support[selected].sum(),
                     train_share=support[selected].sum()/support.sum(), rows=current["rows"][match].sum(),
                     n=total, wins=wins[match].sum(), rate=value,
                     expected=ratio(w @ dev[mapping], total),
                     residual=ratio(wins[match].sum()-w @ prior[mapping], total))
                return value
            for t in (.5, .6, .7):
                group("above", t, prob > t)
                group("below", round(1-t, 1), prob < round(1-t, 1))
            bands = np.searchsorted(np.arange(1, 10)/10, prob)
            for i in range(10):
                group("histogram", i, bands == i)
            if p.split == "train":
                # Both denominators are useful: cell prevalence and sample coverage.
                rates_fit = train[side+"_rate"]
                for t in (.5, .6, .7):
                    group("raw_above", t, rates_fit > t)
                    group("raw_below", round(1-t, 1), rates_fit < round(1-t, 1))
            cuts = np.unique(np.quantile(dev[good], [.2, .4, .6, .8]))
            groups = np.searchsorted(cuts, dev)
            rates = [group("deviation", i, good & (groups == i)) for i in np.unique(groups[good])]
            if p.split == "train":
                for mode, weights in (("support", support), ("equal_cell", good.astype(float))):
                    if cols[0] == "road":
                        road = current["group_road"]
                        if mode == "equal_cell":
                            weights /= np.maximum(1, np.bincount(road, weights)[road])
                            mode = "equal_road"
                    order = np.argsort(prob, kind="stable")
                    acc = weights[order].cumsum()
                    q = prob[order[np.searchsorted(acc, acc[-1]*np.array([.1, .5, .9]))]]
                    emit("cell_quantiles", layer=name, direction=side, weighting=mode,
                         q10=q[0], q50=q[1], q90=q[2], cells=good.sum())
            emit("deviation_spread", layer=name, direction=side, groups=len(rates), cuts=cuts.tolist(),
                 spread=rates[-1]-rates[0] if len(rates) > 1 and None not in (rates[0], rates[-1]) else None)
        np.savez_compressed(dest/(name+".npz"), **current)


def across(root, nodes, emit):
    for name in LAYERS:
        sides = {s: load(root/s/"condition_cells", name) for s in ("train", "validation", "test")}
        train = sides["train"]
        if name == "RTO":
            matched(sides, nodes, emit)
        if name == "G":
            continue
        for direction in DIRECTIONS:
            values = []
            for split in ("validation", "test"):
                other = sides[split]
                j, ok = lookup(other, train["key"])
                values.append(np.where(ok, other[direction+"_residual"][j], np.nan))
            a, b = values
            weights = train["effective"]
            good = np.isfinite(a) & np.isfinite(b) & (weights > 0)
            w, x, y = weights[good], a[good], b[good]
            corr = None
            if len(w):
                dx, dy = x-np.average(x, weights=w), y-np.average(y, weights=w)
                corr = ratio(w @ (dx*dy), np.sqrt((w @ (dx*dx))*(w @ (dy*dy))))
            emit("cross_split", layer=name, direction=direction, cells=len(w), total=len(weights),
                 support=w.sum(), coverage=ratio(w.sum(), weights.sum()),
                 agreement=ratio(w @ (np.sign(x) == np.sign(y)), w.sum()), correlation=corr,
                 reason="" if corr is not None else "no variation or support")


def matched(sides, nodes, emit):
    train = sides["train"]
    good = (train["effective"] >= 20) & (train["valid_days"] >= 2)
    slots = np.full((N*48, 3), -1, int)
    slots.ravel()[train["key"][good]] = np.flatnonzero(good)
    ok = (slots >= 0).sum(1) >= 2
    base = np.flatnonzero(ok)
    low = np.argmax(slots[ok] >= 0, axis=1)
    high = 2-np.argmax(slots[ok, ::-1] >= 0, axis=1)
    ids = np.column_stack((slots[base, low], slots[base, high]))
    keys = train["key"][ids]
    weight = train["effective"][ids].min(1)
    for side in DIRECTIONS:
        expected = np.diff(train[side+"p0"][ids], axis=1).ravel()
        values = {}
        for split, cells_side in sides.items():
            j, seen = lookup(cells_side, keys)
            n = np.where(seen, cells_side["strict"][j], 0)
            wins = np.where(seen, cells_side[side+"_wins"][j], 0)
            rates = np.where(seen, cells_side[side+"_rate"][j], np.nan)
            diff = rates[:, 1]-rates[:, 0]
            for i, label in enumerate(("low", "high")):
                for field, data in (("n", n), ("wins", wins), ("rate", rates),
                                    ("D", np.where(seen, cells_side[side+"_D"][j], np.nan)),
                                    ("gap", np.where(seen, (cells_side[side+"_positive"][j]+
                                         cells_side[side+"_negative"][j])/cells_side["rows"][j], np.nan))):
                    values[f"{split}_{label}_{field}"] = data[:, i]
            values[split+"_difference"] = diff
            supported = np.isfinite(diff)
            covered = supported & (expected != 0)
            for mode, w in (("equal", np.ones(len(diff))), ("min_train", weight)):
                signed = diff[covered]*np.sign(expected[covered])
                total = w[covered].sum()
                emit("matched_summary", direction=side, side=split, weighting=mode, eligible=len(base),
                     possible=len(ok), paired=supported.sum(), no_direction=(expected == 0).sum(),
                     uncovered=1-ratio(w[supported].sum(), w.sum()) if len(w) else None,
                     denominator=total, agreement=ratio(w[covered] @ (signed > 0), total),
                     signed=ratio(w[covered] @ signed, total))
        for i in np.argsort(-weight, kind="stable"):
            emit("matched_road_hour_contrasts", direction=side, road_id=nodes[base[i]//48],
                 hour=base[i]//2 % 24, rest=base[i] % 2, low=low[i], high=high[i],
                 train_min=weight[i], expected=expected[i], **{k: v[i] for k, v in values.items()})
