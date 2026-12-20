"""One CPU worker handles a single natural day and one sampling seed."""
from itertools import combinations
import resource
import time

import numpy as np

from MSTT.softmix_evidence import EDGES
from .common import ACTIONS, PROTOCOL, SCHEMES, arrays, periods, read, require, table, write


def mean(x):
    return x.mean(dtype=np.float64)


def gain(row, name, delta):
    row[name] = mean(delta)
    row[name+"_benefit"] = np.maximum(delta, 0).sum(dtype="d")
    row[name+"_harm"] = np.maximum(-delta, 0).sum(dtype="d")
    row[name+"_net"] = delta.sum(dtype="d")


def bins(x):
    return np.searchsorted([1, 2, 5, 10], x, side="right")


def masks(d, net):
    shape = d["y"].shape[:2]
    cls = np.broadcast_to(net["cls"], shape)
    yield "all", 0, np.ones(shape, bool)
    for group, codes in dict(cls=cls, decile=net["decile"], zero_bin=net["zero_bin"],
                             period=periods(d["slot"])[:, None], hour=d["slot"][:, None]//12,
                             obs=bins(d["obs"][..., 0]), count=bins(d["obs"][..., 1]),
                             true_zero=(d["y"][..., 0] == 0).astype(int)).items():
        for level in np.unique(codes):
            mask = np.broadcast_to(codes == level, shape)
            yield group, int(level), mask
            if group in ("period", "obs", "count"):
                for c in range(4):
                    if (subset := mask & (cls == c)).any():
                        yield "cls_"+group, 10*c+int(level), subset


def support(mask, group, level):
    roads, windows = mask.any(0), mask.any(1)
    return dict(group=group, level=level, dates=1, windows=windows.sum(), roads=roads.sum(),
                road_bits=np.packbits(roads).tobytes().hex(), window_bits=np.packbits(windows).tobytes().hex(),
                n=mask.sum(), missing=0)


def errors(pair, y):
    diff = pair-y[..., None, :]
    ae = abs(diff)
    return ae[..., 0, 0], ae[..., 0, :].mean(-1)+.5*ae[..., 1, :].mean(-1)


def base_metrics(pair, y, key, name, i, j):
    diff = pair-y[:, None, :]
    ae = abs(diff)
    err, objective = errors(pair, y)
    row = dict(**key, scheme=name, I=mean(err), J=mean(objective), raw_I=mean(ae[:, 1, 0]),
               abs_sum=err.sum(dtype="d"), signed_sum=diff[:, 0, 0].sum(dtype="d"),
               bias=mean(diff[:, 0, 0]), correction=mean(pair[:, 0, 0]-pair[:, 1, 0]),
               abs_correction=mean(abs(pair[:, 0, 0]-pair[:, 1, 0])))
    for k, channel in enumerate(("in", "out", "start", "end")):
        for h, prefix in enumerate(("", "raw_")):
            row[prefix+channel+"_mae"] = mean(ae[:, h, k])
            row[prefix+channel+"_bias"] = mean(diff[:, h, k])
            if not h:
                row[channel+"_correction"] = mean(pair[:, 0, k]-pair[:, 1, k])
    gain(row, "learned_I_gain", err-i)
    gain(row, "learned_J_gain", objective-j)
    return row


def distribution(row, key, x):
    eps = PROTOCOL["derivative_zero"]
    row.update({key: mean(x), key+"_abs": mean(abs(x)), key+"_negative": mean(x < -eps),
                key+"_near": mean(abs(x) <= eps), key+"_zero": mean(x == 0)})
    for q, v in zip(("10", "50", "90"), np.quantile(x, [.1, .5, .9])):
        row[key+"_q"+q] = v


def candidate_metrics(d, mask, key, expert, slot, i, j, y):
    w = d["w"][..., slot][mask]
    mass = w.sum(dtype="d")
    square = np.square(w.astype("d")).sum()
    maximum = d["w"][mask].max(-1)
    votes = (w == maximum)/(d["w"][mask] == maximum[:, None]).sum(-1)
    row = dict(**key, expert=expert, M=mass, sum2=square, R=3*mean(w), votes=votes.sum(), top1=mean(votes),
               ESS=mass**2/square if square else None, ESS_fraction=mass**2/(len(w)*square) if square else None,
               zeros=mean(w == 0), lt001=mean(w < .001), lt01=mean(w < .01), lt05=mean(w < .05),
               gt95=mean(w > .95), gt99=mean(w > .99), bias=mean(d["learned"][..., 0, 0][mask]-y[:, 0]),
               abs_sum=i.sum(dtype="d"), signed_sum=(d["learned"][..., 0, 0][mask]-y[:, 0]).sum(dtype="d"),
               I=mean(i), J=mean(j))
    for name in ACTIONS:
        pair = d[action(name, slot)][mask]
        alt_i, alt_j = errors(pair, y)
        sign = 1 if name in ("remove", "single") else -1
        gain(row, name+"_I", sign*(alt_i-i))
        gain(row, name+"_J", sign*(alt_j-j))
        row[name+"_mae"] = mean(alt_i)
        row[name+"_bias"] = mean(pair[:, 0, 0]-y[:, 0])
        row[name+"_raw_I"] = mean(abs(pair[:, 1, 0]-y[:, 0]))
        if key["group"] == "cls":
            detail = base_metrics(pair, y, key, name, i, j)
            for k in sorted(detail.keys()-key.keys()-{"scheme"}):
                if k.endswith(("_mae", "_bias", "correction")):
                    row[name+"_"+k] = detail[k]
    if "DJ" in d:
        for k in ("gJ", "gI", "DJ", "DI", "SJ", "SI"):
            distribution(row, k, d[k][..., slot][mask])
        a, b = (d[k][..., slot][mask] for k in ("DJ", "DI"))
        eps = PROTOCOL["derivative_zero"]
        both = np.ones(len(w), dtype=bool)
        for target in ("I", "J"):
            direction, signal = (d[k+target][..., slot][mask] for k in ("D", "S"))
            favorable = direction < -eps
            weak = abs(signal) <= eps
            both &= favorable & weak
            row[target+"_favorable_n"] = favorable.sum()
            row[target+"_weak_favorable_n"] = (favorable & weak).sum()
            row[target+"_S_abs_favorable_sum"] = abs(signal[favorable]).sum(dtype="d")
            for name, x in (("D", direction), ("S", signal)):
                row[name+target+"_defined"] = (abs(x) > eps).sum()
        row["both_weak_favorable_n"] = both.sum()
        for action_name in ("boost10", "boost25"):
            alt_i, alt_j = errors(d[action(action_name, slot)][mask], y)
            row[action_name+"_weak_joint_n"] = (both & (alt_i < i) & (alt_j < j)).sum()
        defined = np.minimum(abs(a), abs(b)) > eps
        row["conflict_n"] = ((a[defined]*b[defined]) < 0).sum()
        row.update(sign_n=defined.sum(), conflict=mean((a[defined]*b[defined]) < 0) if defined.any() else None,
                   undecidable=mean(~defined))
    return row


def action(name, slot):
    return f"{name}_{slot}" if name.startswith("boost") else f"{name}{slot}"


def complement(d, mask, key, labels, fixed, pairs, common, ranking):
    truth = d["y"][..., 0][mask]
    weights = d["w"][mask]
    for h, stage in enumerate(("final", "raw")):
        p = np.stack([d[f"single{k}"][..., h, 0][mask] for k in range(3)], -1)
        mix = d["learned"][..., h, 0][mask]
        err = mix-truth
        low, high = p.min(-1), p.max(-1)
        signed = p-truth[:, None]
        ae = abs(signed)
        for a, b in combinations(range(3), 2):
            delta = ae[:, b]-ae[:, a]
            x, z = signed[:, a], signed[:, b]
            corr = np.corrcoef(x, z)[0, 1] if x.std() and z.std() else None
            row = dict(**key, stage=stage, left=labels[a], right=labels[b], gap=mean(abs(x-z)),
                       difference=mean(x-z), left_bias=mean(x), right_bias=mean(z), correlation=corr,
                       left_win=mean(delta > 0), right_win=mean(delta < 0), tie=mean(delta == 0))
            gain(row, "left_gain", delta)
            pairs.append(row)
        for name, selected in dict(under=high < truth, over=low > truth, inside=(low <= truth)&(truth <= high),
                                   equal=low == high, tiny=high-low < PROTOCOL["tiny"], exact=(ae == 0).any(-1),
                                   outside=(mix < low)|(mix > high)).items():
            values = err[selected]
            subset = mask.copy()
            subset[mask] = selected
            common.append(dict(**support(subset, key["group"], key["level"]), stage=stage, kind=name,
                               total=len(err), fraction=mean(selected), abs_sum=abs(values).sum(dtype="d"),
                               signed_sum=values.sum(dtype="d"), contribution=abs(values).sum(dtype="d")/len(err),
                               bias=mean(values) if len(values) else None, mae=mean(abs(values)) if len(values) else None))
        if h:
            continue
        best = ae == ae.min(-1, keepdims=True)
        top = weights == weights.max(-1, keepdims=True)
        credit = best/best.sum(-1, keepdims=True)
        hit = (credit*top).sum(-1)/top.sum(-1)
        gap = np.sort(ae, axis=-1)
        importance = gap[:, 1]-gap[:, 0]
        win = ae.min(-1)-abs(err)
        lose = abs(err)-ae.max(-1)
        fixed_hit = mean(credit[:, fixed]) if fixed is not None else None
        ranking.append(dict(**key, hit=mean(hit), random_pp=100*(mean(hit)-1/3), fixed=fixed_hit,
                            fixed_pp=100*(mean(hit)-fixed_hit) if fixed is not None else None,
                            weighted=np.average(hit, weights=importance) if importance.sum() else None,
                            gap_mass=importance.sum(dtype="d"), oracle=mean(ae.min(-1)),
                            equal_gain=mean(abs(d["equal"][..., 0, 0][mask]-truth)-abs(err)),
                            better=mean(win > 0), worse=mean(lose > 0), better_size=mean(win[win > 0]) if (win > 0).any() else None,
                            worse_size=mean(lose[lose > 0]) if (lose > 0).any() else None))


def points(d, dest, net, *, resume=False):
    data = dict(sample=d["sample"], slot=d["slot"], y=d["y"][..., 0], obs=d["obs"], w=d["w"],
                raw=d["learned"][..., 1, 0])
    for k in SCHEMES+["outside"]:
        data[k] = d[k][..., 0, 0]
    for k in ACTIONS:
        data[k] = np.stack([d[action(k, j)][..., 0, 0] for j in range(3)], -1)
    data["single_raw"] = np.stack([d[f"single{j}"][..., 1, 0] for j in range(3)], -1)
    for k in ("DJ", "DI", "SJ", "SI", "gJ", "gI", "E"):
        if k in d:
            data[k] = d[k]
    for start in range(0, len(data["sample"]), 128):
        path = dest / f"points_{start:03d}.npz"
        part = {k: v[start:start+128] for k, v in data.items()}
        if not (resume and path.exists()):
            np.savez_compressed(path, **part)
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == set(part) and all(np.array_equal(v, z[k]) for k, v in part.items()), path)
    change = abs(data["equal"]-data["y"])-abs(data["learned"]-data["y"])
    examples = []
    for kind, q in zip(("harm", "normal", "gain"), (.1, .5, .9)):
        target = np.quantile(change, q)
        i, r = np.unravel_index(abs(change-target).argmin(), change.shape)
        examples.append(dict(kind=kind, road_id=net["road_id"][r], sample=data["sample"][i], slot=data["slot"][i],
                             experts=net["eligible"][r].tolist(), gain=change[i, r],
                             **{k: a[i, r].tolist() for k, a in data.items() if a.ndim >= 2}))
    table(dest / "cases.csv", examples, verify_existing=resume)


def day_worker(job, *, resume=False):
    start = time.monotonic()
    path, out, role, split, seed = job
    dest = out / role / split / str(seed) / path.stem
    dest.mkdir(parents=True, exist_ok=resume)
    d = arrays(path)
    net = arrays(out / "network.npz")
    fixed = read(out / "fixed.json") if split != "train" else {}
    y = d["y"]
    require(y.shape == (len(d["slot"]), 1406, 4) and len(np.unique(d["rest"])) == 1, path)
    i, j = errors(d["learned"], y)
    metrics, candidates, common, pairs, ranking, effective = [], [], [], [], [], []
    for group, level, mask in masks(d, net):
        key = support(mask, group, level)
        for name in SCHEMES + (["outside"] if "outside" in d else []):
            metrics.append(base_metrics(d[name][mask], y[mask], key, name, i[mask], j[mask]))
        if "E" in d:
            err = d["E"][mask]-y[..., 0][mask]
            row = dict(**key, scheme="E", I=mean(abs(err)), abs_sum=abs(err).sum(dtype="d"),
                       signed_sum=err.sum(dtype="d"), bias=mean(err))
            gain(row, "learned_I_gain", abs(err)-i[mask])
            gain(row, "equal_I_gain", abs(err)-abs(d["equal"][..., 0, 0][mask]-y[..., 0][mask]))
            metrics.append(row)
        eff = 1/np.square(d["w"][mask]).sum(-1)
        effective.append(dict(**key, effective=mean(eff), **dict(zip(("p10", "median", "p90"),
                              np.quantile(eff, [.1,.5,.9])))))
        if group in ("zero_bin", "decile"):
            for c in range(4):
                subset = mask & (net["cls"] == c)
                if not subset.any():
                    continue
                labels = net["eligible"][net["cls"] == c][0]
                if role == "main":
                    complement(d, subset, support(subset, "cls_"+group, c*100+level), labels,
                               fixed.get(str(c)), pairs, common, ranking)
                if group == "zero_bin":
                    for slot, expert in enumerate(labels):
                        candidates.append(candidate_metrics(d, subset, support(subset, "cls_zero_bin", c*100+level),
                                                            expert, slot, i[subset], j[subset], y[subset]))
        if group != "cls" and not group.startswith("cls_"):
            continue
        cls = level if group == "cls" else level//10
        labels = net["eligible"][net["cls"] == cls][0]
        if role == "main":
            complement(d, mask, key, labels, fixed.get(str(cls)), pairs, common, ranking)
        for slot, expert in enumerate(labels):
            candidates.append(candidate_metrics(d, mask, key, expert, slot, i[mask], j[mask], y[mask]))
            if group == "cls":
                levels = np.searchsorted(np.asarray(EDGES[1:-1], np.float32), d["w"][..., slot], side="right")
                for b in np.unique(levels[mask]):
                    subset = mask & (levels == b)
                    candidates.append(candidate_metrics(d, subset, support(subset, "weight", 100*cls+int(b)),
                                                        expert, slot, i[subset], j[subset], y[subset]))
    for name, records in dict(metrics=metrics, experts=candidates, common=common, pairs=pairs, ranking=ranking,
                              effective=effective).items():
        table(dest / f"{name}.csv", records, verify_existing=resume)
    if role == "main" and split != "train":
        points(d, dest, net, resume=resume)
    write(dest / "day.json", dict(rest=int(d["rest"][0]), first=int(d["sample"][0]), last=int(d["sample"][-1]),
          windows=len(y), day=path.stem, seconds=time.monotonic()-start, input_bytes=path.stat().st_size,
          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return str(dest)
