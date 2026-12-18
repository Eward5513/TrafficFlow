"""Transfer of train-defined cell deviations and prespecified same-road contrasts."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, require
from .conditional import fields, index, load, lookup, raw
from .design import EPS, DIRECTIONS, LAYERS, WIDTHS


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
                emit("conditional_replication", comparison="relative_to_train_parent", layer=name, direction=side, kind=kind, group=number,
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
            emit("deviation_spread", comparison="relative_to_train_parent", layer=name, direction=side, groups=len(rates), cuts=cuts.tolist(),
                 spread=rates[-1]-rates[0] if len(rates) > 1 and None not in (rates[0], rates[-1]) else None)
        np.savez_compressed(dest/(name+".npz"), **current)


def across(roots, nodes, emit, tick):
    dest = emit.root/"within_parent"
    dest.mkdir()
    for name in LAYERS:
        tick("cross "+name)
        sides = {s: load(roots[s]/"condition_cells", name) for s in ("train", "validation", "test")}
        train = sides["train"]
        if name == "RTO":
            matched(sides, nodes, emit)
        if name == "G":
            continue
        within_parent(name, sides, dest, emit)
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
            emit("cross_split", comparison="relative_to_train_parent", layer=name, direction=direction, cells=len(w), total=len(weights),
                 support=w.sum(), coverage=ratio(w.sum(), weights.sum()),
                 legacy_equal_sign=ratio(w @ (np.sign(x) == np.sign(y)), w.sum()), correlation=corr,
                 **directions(x, y, w),
                 reason="" if corr is not None else "no variation or support")


def directions(x, y, w):
    zx, zy = abs(x) <= EPS, abs(y) <= EPS
    good = ~(zx | zy)
    out = {}
    for label, mask in (("both_zero", zx & zy), ("validation_zero", zx & ~zy),
                        ("test_zero", zy & ~zx), ("oriented", good),
                        ("hits", good & (np.sign(x) == np.sign(y)))):
        out[label] = mask.sum()
        out[label+"_weight"] = w[mask].sum()
    require(out["both_zero"]+out["validation_zero"]+out["test_zero"]+out["oriented"] == len(x),
            "direction support")
    return dict(out, agreement=ratio(out["hits_weight"], out["oriented_weight"]),
                agreement_reason="" if good.any() else "no_direction")


def within_parent(name, sides, dest, emit):
    train = sides["train"]
    parent, *extra = LAYERS[name]
    radix = int(np.prod([WIDTHS[k] for k in extra]))
    key = train["key"]
    parent_key = key//radix
    eligible = (train["effective"] >= 20) & (train["valid_days"] >= 2)
    ok = eligible.copy()
    matched_ids = {}
    excluded = dict(low_train=(train["effective"] < 20).sum(),
                    few_days=((train["effective"] >= 20) & (train["valid_days"] < 2)).sum())
    for split in ("validation", "test"):
        cells_side = sides[split]
        idx, seen = lookup(cells_side, key)
        valid = seen & (cells_side["strict"][idx] > 0)
        excluded["missing_"+split] = (ok & ~valid).sum()
        ok &= valid
        matched_ids[split] = idx
    sizes = np.bincount(parent_key[ok], minlength=int(parent_key.max())+1)
    keep = ok & (sizes[parent_key] >= 2)
    excluded["singleton_child"] = (ok & ~keep).sum()
    require(sum(excluded.values())+keep.sum() == len(key), "common support partition")
    parents, group = np.unique(parent_key[keep], return_inverse=True)
    group = group.ravel()
    w = train["effective"][keep]
    totals = np.bincount(group, w)
    detail = dict(key=key[keep], parent=parent_key[keep], weight=w)
    summary = dict(layer=name, parent=parent, total=len(key), eligible=eligible.sum(), common=ok.sum(),
                   cells=len(w), parents=len(parents), support=w.sum(), **excluded,
                   coverage=ratio(w.sum(), train["effective"].sum()))
    for split, idx in matched_ids.items():
        data = sides[split]
        for field in ("strict", "physical_strict", "rows", "valid_days"):
            values = data[field][idx[keep]]
            detail[split+"_"+field] = values
            summary[split+"_"+field+"_cell_sum"] = values.sum()
        summary[split+"_coverage"] = ratio(detail[split+"_strict"].sum(), data["strict"].sum())
        summary[split+"_outside_train"] = len(data["key"])-lookup(train, data["key"])[1].sum()
    for side in DIRECTIONS:
        deltas = []
        for split, idx in matched_ids.items():
            prefix = side+"_"+split+"_"
            rate = sides[split][side+"_rate"][idx[keep]]
            mean = (np.bincount(group, w*rate)/totals)[group]
            delta = rate-mean
            error = np.bincount(group, w*delta)
            require(np.isfinite(delta).all() and np.all(abs(error) <= EPS*totals), "parent centering")
            detail.update({prefix+"rate": rate, prefix+"mean": mean, prefix+"delta": delta})
            deltas.append(delta)
        x, y = deltas
        corr = None
        reason = "no_common_parent"
        if len(w):
            dx, dy = x-np.average(x, weights=w), y-np.average(y, weights=w)
            sx, sy = w @ (dx*dx), w @ (dy*dy)
            if min(sx, sy) <= EPS**2*w.sum():
                reason = "zero_variance"
            else:
                corr = (w @ (dx*dy))/np.sqrt(sx*sy)
                reason = ""
        emit("cross_split", comparison="within_parent", **summary, direction=side,
             **directions(x, y, w), correlation=corr, reason=reason)
    np.savez_compressed(dest/(name+".npz"), **detail)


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
            for field in ("D", "gap"):
                values[split+"_"+field+"_difference"] = (values[split+"_high_"+field]-
                                                          values[split+"_low_"+field])
        common = np.isfinite(values["validation_difference"]) & np.isfinite(values["test_difference"])
        train_direction = abs(expected) > EPS
        for split in sides:
            diff = values[split+"_difference"]
            supported = np.isfinite(diff)
            for scope, mask in (("side", supported), ("common", common)):
                if split == "train" and scope == "common":
                    continue
                covered = mask & train_direction
                zero = covered & (abs(diff) <= EPS)
                for mode, w in (("equal", np.ones(len(diff))), ("min_train", weight)):
                    signed = diff[covered]*np.sign(expected[covered])
                    total = w[covered].sum()
                    emit("matched_summary", direction=side, side=split, scope=scope, weighting=mode,
                         eligible=len(base), possible=len(ok), paired=mask.sum(), missing=(~mask).sum(),
                         no_direction=(~train_direction).sum(), paired_no_direction=(mask & ~train_direction).sum(),
                         new_zero=zero.sum(), new_zero_weight=w[zero].sum(), directional=covered.sum(),
                         coverage=ratio(w[mask].sum(), w.sum()), total_weight=w.sum(),
                         uncovered=ratio(w[~mask].sum(), w.sum()), paired_weight=w[mask].sum(),
                         denominator=total, agreement=ratio(w[covered] @ (signed > EPS), total),
                         signed=ratio(w[covered] @ signed, total),
                         reason="" if total else "no_direction" if mask.any() else "missing_bins" if len(base)
                         else "no_train_contrast")
        if not len(base):
            import csv
            with (emit.root/"matched_road_hour_contrasts.csv").open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["key", "split", "direction", "road_id", "hour", "rest",
                                        "low", "high", "train_min", "expected", *values])
        for i in np.argsort(-weight, kind="stable"):
            emit("matched_road_hour_contrasts", direction=side, road_id=nodes[base[i]//48],
                 hour=base[i]//2 % 24, rest=base[i] % 2, low=low[i], high=high[i],
                 train_min=weight[i], expected=expected[i], **{k: v[i] for k, v in values.items()})
