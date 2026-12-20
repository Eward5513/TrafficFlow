"""Descriptive full-train results. No full-train estimates are consumed by held-date fits."""

from itertools import combinations
import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, csv_table, read, write

from . import D, EPS, N, SIGNALS, SPEC, T
from .gradients import strata


def save(path, name, value):
    np.save(path / name, np.ascontiguousarray(value), allow_pickle=False)


def signal(base, days, name):
    if name == "I_unit":
        return unit(signal(base, days, "I_self"))
    if name.endswith("_cross"):
        return signal(base, days, name[0]+"_net") - signal(base, days, name[0]+"_self")
    stage = "describe" if name == "delta" else "extract"
    data = np.stack([np.load(base / stage / day / (name+".npy")) for day in days])
    return data[..., :1].copy() if name == "residual" else data


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
                     where=np.asarray(b) > 0)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    length = norm(x)[..., None]
    return np.divide(x, length, out=np.zeros_like(x), where=length > EPS)


def cosine(a, b):
    den = norm(a)*norm(b)
    return np.clip(ratio(np.einsum("...f,...f->...", a, b), np.where(
        (norm(a) > EPS) & (norm(b) > EPS), den, 0)), -1, 1)


def matrix(x, y=None):
    a = x.reshape(len(x), -1)
    b = a if y is None else y.reshape(len(y), -1)
    na, nb = norm(a), norm(b)
    den = np.outer(na, nb)
    den[(na[:, None] <= EPS) | (nb[None, :] <= EPS)] = 0
    return np.clip(ratio(a @ b.T, den), -1, 1).astype(np.float32)


def mean(x):
    finite = np.isfinite(x)
    return float(x[finite].mean(dtype=np.float64)) if finite.any() else None


def regularizer(squared):
    check(np.isfinite(squared).all(), "nonfinite inflow derivative")
    values = squared[squared > 0]
    check(values.size, "all inflow derivatives zero, lambda undefined")
    return float(np.median(values))*SPEC["lambda_fraction"]


def correction(j, r, lam):
    sq = np.einsum("...f,...f->...", j, j)
    return j * (r[..., 0] / (sq + lam))[..., None]


def summarize_gradients(date, a, b, label):
    cross = b-a
    la, lb, lc = map(norm, (a, b, cross))
    cos = cosine(a, b)
    keep = np.isfinite(cos)
    return dict(date=date, loss=label, count=cos.size, valid=int(keep.sum()), excluded=int((~keep).sum()),
                zero_self=int((la == 0).sum()), zero_net=int((lb == 0).sum()), zero_cross=int((lc == 0).sum()),
                norm_self=mean(la), norm_net=mean(lb), norm_cross=mean(lc), cosine=mean(cos),
                degrees=mean(np.degrees(np.arccos(cos))), conflict=mean((cos[keep] < 0).astype(float)),
                self_cross_cosine=mean(cosine(a, cross)), cancellation=mean(1-ratio(lb, la+lc)))


def daily_delta(stage, days):
    base = stage.base
    j = signal(base, days, "j")
    residual = signal(base, days, "residual")
    squared = np.einsum("...f,...f->...", j, j)
    check(squared.size == D*T*N == 7789240, squared.shape)
    counts = dict(zero=int((squared == 0).sum()), nonfinite=int((~np.isfinite(squared)).sum()))
    stage.block("derivatives", lambda p: write(p / "counts.json", counts))
    lam = regularizer(squared)
    e = norm(np.load(base / "extract/identity/E.npy"))
    flow = np.stack([read(base / "extract" / d / "windows.json")["road_mean_inflow"] for d in days])
    stage.block("scale", lambda p: write(p / "scale.json", dict(
        regularizer=lam, epsilon=EPS, **counts, mean_flow=flow, flow_group=strata(flow.mean(0)),
        zero_E=int((e == 0).sum()))))

    def produce(path):
        sensitivity = []
        r = residual[i, ..., 0]
        for multiple in SPEC["sensitivity"]:
            delta = correction(j[i], residual[i], lam*multiple)
            lengths = norm(delta)
            relative = ratio(lengths, np.where(e > EPS, e, 0))
            dy = np.einsum("tnf,tnf->tn", j[i], delta)
            check(np.isfinite(delta).all() and np.isfinite(dy).all(), date)
            if multiple == 1:
                save(path, "delta", delta)
                save(path, "magnitude", np.stack((lengths, relative, dy, np.abs(r-dy)-np.abs(r)), -1).astype("f4"))
            sensitivity.append(dict(date=date, multiple=multiple, regularizer=lam*multiple,
                                    mean_norm=mean(lengths), p95_norm=float(np.quantile(lengths, .95)),
                                    relative=mean(relative), expected_change=mean(dy),
                                    expected_delta_mae=mean(np.abs(r-dy)-np.abs(r)),
                                    zero_j=int((squared[i] == 0).sum()), zero_delta=int((lengths == 0).sum())))
        csv_table(path / "sensitivity.csv", sensitivity)
        root = base / "extract" / date
        records = [summarize_gradients(date, np.load(root / (label+"_self.npy")),
                                       np.load(root / (label+"_net.npy")), label) for label in ("I", "J")]
        csv_table(path / "conflict.csv", records)

    for i, date in enumerate(days):
        stage.block(date, produce, day=date)


def aggregate(path, key, x, indices, pooled=False):
    """Save road first. Pairwise means are exact sufficient-statistic reductions over distinct dates."""
    part = x[indices]
    if pooled:
        part = part.reshape(-1, 1, *x.shape[2:])
    count = len(part)
    shape = x.shape[2], part.shape[1]
    if not count:
        data = np.full((*shape, x.shape[-1]), np.nan, np.float32)
        save(path, key+"_mean", data)
        save(path, key+"_std", data)
        stats = np.full((*shape, 10), np.nan, np.float32)
        stats[..., [0, 1, 5, 7]] = 0
        save(path, key+"_support", stats)
        return
    save(path, key+"_mean", part.mean(0).swapaxes(0, 1))
    save(path, key+"_std", part.std(0).swapaxes(0, 1))
    length = norm(part)
    valid = length > EPS
    m = valid.sum(0)
    total = unit(part).sum(0, dtype=np.float64)
    resultant = norm(total)
    pairs = m*(m-1)//2
    pair_cos = np.clip(ratio(resultant**2-m, 2*pairs), -1, 1)
    pos = ((part > EPS) & valid[..., None]).sum(0)
    neg = ((part < -EPS) & valid[..., None]).sum(0)
    possible = ((pos+neg)*(pos+neg-1)//2).sum(-1)
    same = ((pos*(pos-1)+neg*(neg-1))//2).sum(-1)
    stats = np.stack((np.full_like(m, count), m, (length == 0).mean(0), (~valid).mean(0),
                      ratio(resultant, m), pairs, pair_cos, possible, ratio(same, possible),
                      length.mean(0)), axis=-1)
    save(path, key+"_support", stats.swapaxes(0, 1).astype("f4"))


def components(x):
    overall = x.mean((0, 1), keepdims=True)
    road = x.mean(0, keepdims=True) - overall
    time = x.mean(1, keepdims=True) - overall
    return overall, road, time, x-overall-road-time


def decomposition(x, halves):
    terms = components(x.astype(np.float64))
    energy = np.mean(np.sum(np.square(x, dtype=np.float64), -1))
    effects = [np.mean(np.sum(a*a, -1)) for a in terms]
    error = float(np.max(np.abs(sum(terms)-x)))
    check(error < 1e-7 and np.isclose(sum(effects), energy, atol=1e-9), "ANOVA closure")
    interaction = [components(v.astype(np.float64))[-1].ravel() for v in halves]
    return dict(energy=energy, reconstruction_max=error, interaction_split_cos=mean(
        cosine(*interaction).reshape(1)), **{key: value/energy if energy else None
        for key, value in zip(("grand", "road", "time", "interaction"), effects)})


def paired(path, x, days):
    # Cross-day, synchronized across all roads. Use sums over valid normalized rows for off-diagonal pairs.
    rows = []
    flat = x.reshape(D, T, -1)
    u = unit(flat)
    valid = norm(flat) > EPS
    sums = u.sum(1, dtype=np.float64)
    for d, e in combinations(range(D), 2):
        same = int((valid[d] & valid[e]).sum())
        other = int(valid[d].sum()*valid[e].sum())-same
        value = float(np.einsum("ij,ij->", u[d], u[e], dtype=np.float64))
        rows.append(dict(date_a=days[d]["date"], date_b=days[e]["date"],
                         same_dow=days[d]["dow"] == days[e]["dow"],
                         same_type=days[d]["arranged_rest"] == days[e]["arranged_rest"],
                         same_tod_pairs=same, other_tod_pairs=other,
                         same_tod=value/same if same else None,
                         other_tod=(sums[d]@sums[e]-value)/other if other else None))
    csv_table(path / "calendar_pairs.csv", rows)


def describe_signal(path, x, src, groups):
    days = src["days"]
    support = []
    for field, width in (("dow", 7), ("arranged_rest", 2)):
        for value in range(width):
            dates = [i for i, row in enumerate(days) if int(row[field]) == value]
            support.append(dict(axis=field, value=value, days=len(dates), dates=[days[i]["date"] for i in dates]))
            aggregate(path, f"{field}{value}_tod", x, dates)
            if field == "dow":
                aggregate(path, f"dow{value}", x, dates, pooled=True)
    csv_table(path / "calendar_support.csv", support)
    aggregate(path, "tod", x, slice(None))
    paired(path, x, days)
    lags, effects = [], []
    for variant in ("raw", "road", "daily"):
        if variant == "road":
            data = x - x.mean((0, 1), keepdims=True)
        elif variant == "daily":
            data = x - x.mean(1, keepdims=True)
        else:
            data = x
        m = data.mean(0)
        halves = [arr.mean(0) for arr in np.split(data, 2)]
        if variant == "road":
            # A shared grand estimate can create anticorrelation between the two halves.
            halves = [part-part.mean(0, keepdims=True) for part in halves]
        total_energy = np.sum(np.square(m, dtype=np.float64))
        save(path, variant+"_date_similarity", matrix(data))
        save(path, variant+"_per_date_tod", np.stack([matrix(day) for day in data]))
        if variant == "road":
            save(path, "road_pattern", matrix(m.swapaxes(0, 1)))
            changes = norm(np.diff(m, axis=0))
            save(path, "road_boundary_strength", changes.T)
            save(path, "road_boundary_similarity", matrix(changes.T))
            left, right = (norm(np.diff(v, axis=0)).T for v in halves)
            centered = [v-v.mean(1, keepdims=True) for v in (left, right)]
            stability = cosine(*centered)
            peaks = [v.argmax(1) for v in (left, right)]
            csv_table(path / "road_boundaries.csv", [
                dict(road=i, edge_id=src["roads"][i], correlation=stability[i] if np.isfinite(stability[i]) else None,
                     first_max_slot=peaks[0][i]+12 if left[i].max() > EPS else None,
                     second_max_slot=peaks[1][i]+12 if right[i].max() > EPS else None)
                for i in range(N)])
            save(path, "interaction", components(x.mean(0))[-1])
        for group, mask in groups.items():
            if not np.any(mask):
                effects.append(dict(variant=variant, group=group, roads=0))
                continue
            block = m[:, mask]
            a, b = (v[:, mask] for v in halves)
            group_energy = np.sum(np.square(block, dtype=np.float64))
            effects.append(dict(variant=variant, group=group, roads=int(mask.sum()),
                                network_energy_share=group_energy/total_energy if total_energy else None,
                                repeat=mean(cosine(a, b)), **decomposition(block, (a, b))))
            for equal in (False, True):
                label = f"{variant}_{group}_" + ("equal" if equal else "raw")
                v, left, right = map(unit, (block, a, b)) if equal else (block, a, b)
                s, cross = matrix(v), matrix(left, right)
                save(path, label+"_similarity", s)
                save(path, label+"_cross", cross)
                if group == "all":
                    for dt in range(T):
                        direct = s.diagonal(dt)
                        other = np.concatenate((cross.diagonal(dt), cross.diagonal(-dt))) if dt else cross.diagonal()
                        lags.append(dict(view=label, minutes=dt*5, cosine=mean(direct), cross=mean(other),
                                         valid=np.isfinite(direct).sum(), cross_valid=np.isfinite(other).sum()))
    csv_table(path / "lag.csv", lags)
    csv_table(path / "effects.csv", effects)


def describe(stage, src):
    days = [d["date"] for d in src["days"]]
    daily_delta(stage, days)
    scale = read(stage.path / "scale/scale.json")
    groups = {"all": np.ones(N, dtype=bool)}
    for name, labels, count in (("flow", scale["flow_group"], 5), ("nid", src["nid4"]["labels"], 4)):
        groups.update({f"{name}{i}": np.asarray(labels) == i for i in range(count)})
    for name in SIGNALS:
        stage.block(name, lambda p: describe_signal(p, signal(stage.base, days, name), src, groups))
