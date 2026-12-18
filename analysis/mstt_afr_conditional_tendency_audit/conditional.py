"""Sparse parent tables. Row order is seed, manifest date, slot, node."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import SIZE, require
from .design import CONTINUOUS, DIRECTIONS, FOLD_LAYERS, LAYERS, OPTIONS, WIDTHS
from .targets import high


def edges(x, n=10):
    return np.unique(np.quantile(x, np.arange(1, n)/n)).tolist() if len(x) else []


def boundaries(visible, rows):
    result = {}
    for name in CONTINUOUS:
        x = visible[name]
        mask = rows & (x != 0)
        if name == "speed":
            mask &= visible["available"] > 0
        result[name] = edges(x[mask], 4)
    return result


def encode(visible, cuts):
    data = {k: visible[k] for k in ("road", "hour", "rest", "period", "observed")}
    data["order"] = visible["order"]+1
    for k in CONTINUOUS:
        v = visible[k]
        code = np.where(v == 0, 0, 1+np.searchsorted(cuts[k], v))
        if k == "speed":
            code = np.where(visible["available"] > 0, code+1, 0)
        data[k] = code.astype(np.int8)
    require(all(v.min() >= 0 and v.max() < WIDTHS[k] for k, v in data.items()), "visible codes")
    return data


def fields(name):
    if name == "G":
        return ()
    parent, *extra = LAYERS[name]
    return (*fields(parent), *extra)


def index(data, cols):
    idx = np.zeros(len(data["road"]), np.int32)
    for k in cols:
        idx *= WIDTHS[k]
        idx += data[k]
    return idx


def dense(code):
    # Remap only occupied keys, including for a 15M-position candidate layer.
    count = np.bincount(code)
    keys = np.flatnonzero(count).astype(np.int32)
    inverse = np.empty(len(count), np.int32)
    inverse[keys] = np.arange(len(keys))
    return keys, inverse[code], count[keys]


def raw(p, code, rows, detail=False):
    key, idx, n = dense(code[rows])
    def total(val):
        return np.bincount(idx, val[rows], minlength=len(key))
    strict = total(p.strict).astype(np.int64)
    days, effective = np.zeros(len(n), np.int16), np.zeros(len(n), np.int16)
    # Duplicate physical keys in a cell across draws count once, even if some draws tie.
    dates = len(p.dates)
    cube = np.full(p.n, -1, np.int32)
    cube[rows] = idx
    cube = cube.reshape(p.draws, dates, SIZE)
    valid = (rows & p.strict).reshape(cube.shape)
    phys = np.zeros_like(n)
    phys_strict = np.zeros_like(n)
    for day in range(dates):
        ids = cube[:, day]
        ok = valid[:, day]
        if not np.any(ids >= 0):
            continue
        days += np.bincount(ids[ids >= 0], minlength=len(n)) > 0
        effective += np.bincount(ids[ok], minlength=len(n)) > 0
        for i, v in enumerate(ids):
            prev = ids[:i] == v
            first = (v >= 0) & ~prev.any(0)
            first_win = ok[i] & ~(prev & ok[:i]).any(0)
            phys += np.bincount(v[first], minlength=len(n))
            phys_strict += np.bincount(v[first_win], minlength=len(n))
    require(n.sum() == rows.sum() and strict.sum() == p.strict[rows].sum()
            and np.all(phys <= n) and np.all(phys_strict <= np.minimum(strict, phys)), "cell counts")
    out = dict(key=key, rows=n, strict=strict, days=days, valid_days=effective, physical=phys,
               physical_strict=phys_strict, support=n/p.draws, effective=strict/p.draws)
    for side, D in p.D.items():
        wins, signed = total(D > 0), total(D)
        out.update({side+"_wins": wins, side+"_sum": signed})
        if detail:
            pos, neg = total(np.maximum(D, 0)), total(np.maximum(-D, 0))
            require(np.allclose(signed, pos-neg, rtol=1e-8, atol=1e-8), "conditional cost")
            out.update({side+"_positive": pos, side+"_negative": neg, side+"_D": signed/n,
                        side+"_rate": divide(wins, strict), side+"_win_size": divide(pos, wins),
                        side+"_loss_size": divide(neg, strict-wins)})
    if detail:
        out.update(tie=1-strict/n, width=total(p.width)/n, bias0=total(p.a-p.y)/n,
                   bias1=total(p.b-p.y)/n)
        for sign in (-1, 1):
            for j in (0, 1):
                out[f"order{sign}_winner{j}"] = total((p.order == sign) & p.strict & ((p.D["id"] > 0) == j))
        require(np.array_equal(sum(v for k, v in out.items() if k.startswith("order")), strict), "order ID")
    return out


def divide(a, b):
    return np.divide(a, b, out=np.full(len(b), np.nan), where=b > 0)


def lookup(cells, code):
    j = np.searchsorted(cells["key"], code).clip(max=len(cells["key"])-1)
    return j, cells["key"][j] == code


def load(folder, name):
    with np.load(folder/(name+".npz"), allow_pickle=False) as z:
        return dict(z)


def estimate(cells, parent, radix, draws, directions, options):
    for side in directions:
        for o, (minimum, k) in enumerate(options):
            for kind, count, days, value in (("p", "effective", "valid_days", "wins"),
                                             ("d", "support", "days", "sum")):
                col = side+kind+str(o)
                n, total = cells[count], cells[side+"_"+value]/draws
                if parent is None:
                    cells[col] = (total+.5)/(n+1) if kind == "p" else total/n
                else:
                    idx, seen = lookup(parent, cells["key"]//radix)
                    require(seen.all(), "missing parent in fit")
                    prior = parent[col][idx]
                    fit = (total+k*prior)/(n+k)
                    cells[col] = np.where((n >= minimum) & (cells[days] >= 2), fit, prior)
                require(np.isfinite(cells[col]).all(), col)


def predict(folder, name, data, side, o=0, score=False):
    """Lookup with recursive fallback for genuinely unseen descendants."""
    parent = name.rsplit(".", 1)[1] if score else (LAYERS[name][0] if name != "G" else None)
    cols = (*fields(parent), "score") if score else fields(name)
    cells = load(folder, name)
    code = index(data, cols)
    j, seen = lookup(cells, code)
    minimum = OPTIONS[o][0]
    flags = {}
    values = []
    for kind, count, days in (("p", "effective", "valid_days"), ("d", "support", "days")):
        v = cells[side+kind+str(o)][j]
        low = cells[count][j] < minimum
        short = cells[days][j] < 2
        # Mutually exclusive: unseen, support only, used, days only, both.
        status = np.where(low, np.where(short, 4, 1), np.where(short, 3, 2))
        flags[kind] = np.where(~seen, 0, 2 if parent is None else status).astype(np.int8)
        values.append(v)
    if not seen.all():
        require(parent is not None, "missing root")
        sub = {k: v[~seen] for k, v in data.items() if k in (*fields(parent), "road")}
        baseline = predict(folder, parent, sub, side, o)
        for v, prior in zip(values, baseline[:2], strict=True):
            v[~seen] = prior
    return values[0], values[1], flags


def score_bin(param, token, score):
    calibration = param["calibration"][token]
    x = np.clip(score, calibration["minimum"], calibration["maximum"])
    return np.searchsorted(param["bins"][token], x, side="left")


def calibrate(cells, side, draws, count, prior):
    """Weighted adjacent-violators pooling with one pseudo-observation per occupied bin."""
    blocks = []
    for j, n, w in zip(cells["key"], cells["effective"], cells[side+"_wins"]/draws, strict=True):
        if not n:
            continue
        blocks.append((int(j), float(w+.5), float(n+1)))
        while len(blocks) > 1 and blocks[-2][1]/blocks[-2][2] > blocks[-1][1]/blocks[-1][2]:
            _, a, b = blocks.pop()
            lo, c, d = blocks.pop()
            blocks.append((lo, c+a, d+b))
    result = np.full(count, prior, float)
    for i, (lo, wins, n) in enumerate(blocks):
        result[lo if i else 0:] = wins/n
    require(np.all(np.diff(result) >= 0) and 0 < result.min() <= result.max() < 1, "PAVA")
    return result.tolist()


def fit(p, folder, dates, tick):
    train = p.split == "train"
    require(train or p.split == "validation", "fit side")
    folder.mkdir()
    mask = np.repeat([b["date"] in dates for b in p.blocks], SIZE)
    require(mask.sum() == len(dates)*SIZE*p.draws, "fit dates")
    cuts = boundaries(p.visible, mask)
    data = encode(p.visible, cuts)
    layers = list(LAYERS) if train else FOLD_LAYERS
    bins, calibration = {}, {}
    for name in layers:
        tick(folder.name+" "+name)
        cells = raw(p, index(data, fields(name)), mask, detail=train)
        parent = load(folder, LAYERS[name][0]) if name != "G" else None
        radix = int(np.prod([WIDTHS[k] for k in LAYERS[name][1:]]))
        estimate(cells, parent, radix, p.draws, DIRECTIONS, OPTIONS if train else OPTIONS[:1])
        np.savez_compressed(folder/(name+".npz"), **cells)
        for side in DIRECTIONS:
            for o in range(2 if train else 1):
                bins[f"{side}.{name}.{o}"] = edges(np.repeat(cells[side+"p"+str(o)], cells["rows"]))
        if train and name in ("G", "R", "RT"):
            q = cells["idp0"][np.searchsorted(cells["key"], index(data, fields(name)))]
            bins["map."+name] = edges(high(q, p.order))
    root = load(folder, "G")
    for method, p1 in p.scores.items():
        tick(folder.name+" bins "+method)
        for side in DIRECTIONS:
            raw_score = high(p1, p.order) if side == "hi" else p1
            token = side+"."+method
            bins[token] = edges(raw_score[mask])
            if train:
                continue
            ids = np.searchsorted(bins[token], raw_score).astype(np.int8)
            require(len(bins[token]) < 10 and ids.max() <= len(bins[token]), token)
            data["score"] = ids
            for name in (["G", "R", "RT", "RT_ORDER"] if side == "hi" else ["G", "R", "RT"]):
                stem = token+"."+name
                cells = raw(p, index(data, (*fields(name), "score")), mask, detail=name == "G")
                estimate(cells, load(folder, name), 10, p.draws, [side], OPTIONS[:1])
                np.savez_compressed(folder/(stem+".npz"), **cells)
                bins[stem] = edges(np.repeat(cells[side+"p0"], cells["rows"]))
                if name == "G":
                    values = calibrate(cells, side, p.draws, len(bins[token])+1, root[side+"p0"][0])
                    wins = cells[side+"_wins"].sum()
                    n = cells["strict"].sum()
                    selected = raw_score[mask]
                    calibration[token] = dict(values=values, rows=int(n), wins=int(wins),
                        minimum=float(selected.min()), maximum=float(selected.max()),
                        single_class=bool(wins in (0, n)), occupied=len(cells["key"]),
                        constant=bool(np.ptp(selected) == 0), unique_edges=len(bins[token]))
                    require(np.array_equal(score_bin(dict(bins=bins, calibration=calibration), token,
                                                     selected), ids[mask]), "calibration endpoints")
                    bins["cal."+token] = edges(np.asarray(values)[ids[mask]])
    return dict(cuts=cuts, bins=bins, calibration=calibration, layers=layers, draws=p.draws,
                daytypes=sorted({int(b["daytype"]) for b in p.blocks if b["date"] in dates}))
