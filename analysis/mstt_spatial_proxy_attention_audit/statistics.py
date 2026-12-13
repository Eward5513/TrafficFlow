"""Descriptive evidence at native axes. Numeric reductions use float64."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from MSTT.config import ALL_SP_C_CHANNELS
from .protocol import DAYS, PERIODS, RANDOM, SEEDS, arrays, digest, read, require, write


def divide(num, den):
    num, den = np.broadcast_arrays(num, den)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return divide(x, norm(x)[..., None])


def cosine(x, y):
    return (unit(x) * unit(y)).sum(-1)


def entropy(x):
    return -(x * np.log(x.clip(min=1e-300))).sum(-1)


def js(x, y):
    return entropy((x + y) / 2) - (entropy(x) + entropy(y)) / 2


def mass(x, ks):
    cumulative = np.cumsum(np.sort(x, axis=-1)[..., ::-1], axis=-1)
    h = entropy(x)
    return dict(entropy=h, normalized=h / np.log(x.shape[-1]), effective=np.exp(h),
                participation=divide(1, (x*x).sum(-1)), top=np.argmax(x, -1),
                **{f"mass{k}": cumulative[..., k-1] for k in ks},
                **{f"support{k}": (cumulative < k / 100).sum(-1) + 1 for k in (50, 80, 90, 95, 99)})


def features(x):
    centered = x - x.mean(-2, keepdims=True)
    gram = centered @ centered.swapaxes(-2, -1)
    spectrum = np.sqrt(np.linalg.eigvalsh(gram).clip(min=0))[..., ::-1]
    absolute = norm(x)
    normalized = unit(x)
    similarity = normalized @ normalized.swapaxes(-2, -1)
    return dict(norm=absolute, cosine=similarity, singular=spectrum, centered_gram=gram,
                effective_rank=np.exp(entropy(divide(spectrum, spectrum.sum(-1, keepdims=True)))),
                distance=np.sqrt((gram.diagonal(axis1=-2, axis2=-1)[..., :, None] +
                                  gram.diagonal(axis1=-2, axis2=-1)[..., None, :] - 2*gram).clip(min=0)))


def prefix(out, name, values):
    out.update({f"{name}_{key}": val for key, val in values.items()})


def labels(base, identity, params):
    rows = identity["rows"]
    train = [r for r in rows if r["split"] == "train"]
    y = []
    for r in train:
        with np.load(base / f"arrays/native/{r['uid']}.npz") as a:
            y.append(a["y"][:, 0])
    flow = np.mean(y, axis=0, dtype=float)
    thresholds = np.quantile(flow, [1/3, 2/3])
    groups = {"flow": np.searchsorted(thresholds, flow), "degree": np.minimum(params["degree"], 4)}
    nid = identity["nid"]
    status = nid["status"]
    if status == "verified":
        from .identity import bind_nid
        require(bind_nid(identity) == nid, f"{base} NID binding changed")
        groups["nid"] = np.asarray(read(identity["job"]["nid"]["path"])["labels"])
    for name in list(groups):
        for seed in RANDOM:
            groups[f"{name}_random{seed}"] = np.random.default_rng(seed).permutation(groups[name])
    arrays(base / "arrays/labels.npz", flow_mean=flow, thresholds=thresholds, **groups)
    write(base / "manifests/classes.json", dict(nid=status, thresholds=thresholds.tolist(), random=RANDOM,
                                               order_hash=digest(identity["nodes"])))
    return groups


def strata(groups, observed):
    count = observed[:, ALL_SP_C_CHANNELS.index("speed_observation_count")]
    inflow = observed[:, ALL_SP_C_CHANNELS.index("inflow")]
    result = dict(all=np.ones(len(count), bool), snapshot_zero=count == 0, snapshot_positive=count > 0,
                  snapshot_small=(count > 0) & (count <= 2), snapshot_large=count > 2,
                  inflow_zero=inflow == 0, inflow_positive=inflow > 0)
    for name, group in groups.items():
        for i in range({"flow": 3, "degree": 5, "nid": 4}[name.split("_")[0]]):
            result[f"{name}_{i}"] = group == i
    return list(result), np.stack(list(result.values())).astype(float)


def readout(base, w, bias):
    a = abs(w)
    p = divide(a, a.sum(-1, keepdims=True))
    singular = np.linalg.svd(w, compute_uv=False)
    arrays(base / "arrays/readout.npz", W=w, bias=bias, l1=a.sum(-1), l2=norm(w),
           positive=w.clip(min=0).sum(-1), negative=w.clip(max=0).sum(-1),
           positive_fraction=(w > 0).mean(-1), negative_fraction=(w < 0).mean(-1),
           maximum=a.max(-1), column_norm=norm(w.T), above_uniform=(p > 1/1406).sum(0),
           gram=w @ w.T, cosine=unit(w) @ unit(w).T, singular=singular,
           effective_rank=np.exp(entropy(divide(singular, singular.sum()))),
           **mass(p, [1, 8, 16, 32, 64, 128]))


def describe(base, r, a, w, bias, refs, masks, names, output_bias):
    p, h, c, u, v, b, j, v2, directions = (a[k].astype(float) for k in
                                          ("P", "H", "C", "U", "V1", "B", "J", "V2", "directions"))
    h = h[-1]
    generation = abs(w) * norm(h)
    out = dict(generation=generation, generation_cos=np.sign(w) * (unit(p) @ unit(h).T),
               generation_ranking=np.argsort(-generation, kind="stable").astype("i2"),
               cancellation=divide(norm(p - bias[:, None]), generation.sum(-1)),
               P_covariance=np.cov(p, rowvar=False), bias_norm=abs(bias) * np.sqrt(96))
    for k in ("P", "U", "Z", "K2", "V2"):
        prefix(out, k, features(a[k].astype(float)))
    prefix(out, "Q1", features(a["Q1"][0].astype(float)))
    prefix(out, "C", mass(c, [1, 8, 16, 32, 64, 128]))
    prefix(out, "B", mass(b, [1, 2]))
    bt = b.swapaxes(-1, -2)
    for key, values in (("C", c), ("B", bt)):
        out[key + "_cosine"] = unit(values) @ unit(values).swapaxes(-2, -1)
        out[key + "_head_cosine"] = np.einsum("thjn,tgjn->tjhg", unit(values), unit(values))
        out[key + "_time_cosine"] = np.einsum("thjn,shjn->hjts", unit(values), unit(values))
    out["C_departure"] = js(c, refs["train_C"])
    out["C_period_departure"] = js(c, refs[r["period"] + "_C"])
    out["B_departure"] = js(b, refs["train_B"])
    out["C_js"] = np.stack([js(c, c[..., i:i+1, :]) for i in range(8)], -1)
    out["C_l1"] = np.stack([abs(c - c[..., i:i+1, :]).sum(-1) for i in range(8)], -1)
    top = c >= np.sort(c, axis=-1)[..., -32:-31]
    out["C_shared32"] = top.astype("i2") @ top.swapaxes(-1, -2).astype("i2")
    out["C_unique32"] = (top & (top.sum(-2, keepdims=True) == 1)).sum(-1)
    out["C_value_sum"] = (c * norm(v)[..., None, :]).sum(-1)
    out["C_retained"] = divide(norm(u), out["C_value_sum"])
    out["C_direction"] = (c * (unit(u) @ unit(v).swapaxes(-1, -2))).sum(-1)
    out["B_top_share"] = (out["B_top"][..., None] == np.arange(8)).mean(-2)
    out["B_receivers"] = (bt > 1/8).sum(-1)
    out["B_mean"] = bt.mean(-1)
    out["B_rank"] = (-b).argsort(-1, kind="stable").argsort(-1, kind="stable").mean(-2) + 1
    j_norm = bt * norm(v2)[..., None]
    j_cos = unit(v2) @ unit(j).swapaxes(-1, -2)
    output = bt * norm(directions)[..., None]
    out["J_retained"] = divide(norm(j), j_norm.sum(-2))
    out["output_mean"] = output.mean(-1)
    out["output_cosine"] = unit(directions) @ unit(directions).swapaxes(-2, -1)
    out["output_pair"] = out["output_cosine"] * out["B_cosine"]
    out["output_retained"] = divide(norm(a["update"].astype(float) - output_bias), output.sum((1, 2)))
    out["output_bias_norm"] = norm(output_bias)
    out["strata"] = np.array(names)
    support = masks.sum(-1)
    out["support"] = support
    for key, val in dict(W=w, W_abs=abs(w), generation=generation, C=c, B=bt, J=j_norm, J_cosine=j_cos,
                         J_relative=divide(j_norm, norm(j)[..., None, :]), output=output,
                         C_change=abs(c - refs["train_C"]), B_change=abs(b - refs["train_B"]).swapaxes(-1, -2)).items():
        sums = val @ masks.T
        out[key + "_by_group"] = divide(sums, support)
        if key in ("C", "B", "W_abs", "generation", "output"):
            out[key + "_lift"] = divide(out[key + "_by_group"], val.mean(-1, keepdims=True))
    # Mean JS over deterministic directed road pairs. Empty comparisons stay NA.
    permutations = [np.random.default_rng(seed).permutation(1406) for seed in RANDOM]
    pair_js = np.concatenate([js(b, b[:, :, perm]) for perm in permutations], axis=-1)
    left = np.tile(masks, (1, len(permutations)))
    right = np.concatenate([masks[:, perm] for perm in permutations], axis=1)
    for key, paired in (("same", left * right), ("different", left * (1-right))):
        out["pairs_" + key] = paired.sum(-1)
        out["B_js_" + key] = divide(pair_js @ paired.T, paired.sum(-1))
    arrays(base / f"arrays/descriptive/{r['uid']}.npz", **out)
    return dict(C=c, B=bt, output=output, J=j_norm, J_cos=j_cos, generation=generation,
                C_value=c * norm(v)[..., None, :], C_departure=abs(c-refs["train_C"]),
                B_departure=abs(bt-refs["train_B"].swapaxes(-2, -1)))


# Native layout and feature axes to sum for squared distances. B stays in
# road-by-slot order for JS. J has no slot axis, even before flattening.
VARIANCE_LAYOUT = {
    "P": ((8, 96), -1), "C": ((12, 4, 8, 1406), -1),
    "B": ((12, 4, 1406, 8), -2), "U": ((12, 4, 8, 24), -1),
    "Z": ((12, 8, 96), -1), "output": ((12, 4, 8, 1406), -1),
    "J": ((12, 4, 1406, 24), (-2, -1)),
}
SAMPLING_SHAPE = {"P": (8,), "Z": (12, 8), "J": (12, 4),
                  **{k: (12, 4, 8) for k in ("C", "B", "U", "output")}}


def check_sampling(values, split):
    states = DAYS[split] * len(PERIODS)
    for key, shape in SAMPLING_SHAPE.items():
        inner, between, fraction = (values[f"{key}_{name}"] for name in ("within", "between", "fraction"))
        for field, a in (("within", inner), ("between", between)):
            require(a.shape == shape and np.isfinite(a).all() and (a >= 0).all(),
                    f"{split} {key}_{field} expected nonnegative finite {shape}, got {a.shape}")
        require(fraction.shape == shape and np.array_equal(fraction, divide(inner, inner+between), equal_nan=True),
                f"{split} {key}_fraction expected {shape}, NA only at zero total variance")
        for field in ("ring", "period", "date"):
            a = values[f"{key}_{field}"]
            prefix_shape = (states, len(SEEDS)) if field == "ring" else (states,)
            probability = key in ("B", "C")
            expected = prefix_shape + shape + (() if probability else (2,))
            require(a.shape == expected and not np.isinf(a).any()
                    and np.isfinite(a if probability else a[..., 0]).all(),
                    f"{split} {key}_{field} invalid distances, expected {expected}, got {a.shape}")
        corr = values[key + "_ring_abs_error_correlation"]
        require(corr.shape == shape and not np.isinf(corr).any()
                and (np.abs(corr[np.isfinite(corr)]) <= 1 + 1e-10).all(), f"{split} {key} correlation")


def variance(base, rows):
    """Balanced variance of feature vectors. Sum over feature axis only, keep t/head/slot."""
    data = defaultdict(list)
    for row in rows:
        data[row["date"], row["period"]].append(row)
    summaries = {}
    observations, errors = [], []
    for group in data.values():
        require(len({r["label"] for r in group}) == 1 and len({r["x_raw"] for r in group}) == 5,
                "labels mismatch or identical sampling draws")
        observed, loss = [], []
        for r in group:
            with np.load(base / f"arrays/native/{r['uid']}.npz") as a:
                count = a["observed"][:, ALL_SP_C_CHANNELS.index("speed_observation_count")].astype(float)
                observed.append([count.sum(), (count > 0).sum(), count.std()])
                loss.append(abs(a["SPA"].astype(float)-a["y"]).mean(-2))
        observations.append(observed)
        errors.append(loss)
    observations, errors = np.array(observations), np.array(errors)
    error_change = errors - np.roll(errors, -1, axis=1)
    summaries.update(observations=observations, errors=errors, sampling_sd=observations.std(1, ddof=1),
                     ring_error=error_change, ring_count=observations-np.roll(observations,-1,axis=1))
    for key, (layout, feature_axis) in VARIANCE_LAYOUT.items():
        within, means, seed_dist, period_dist, date_dist, ids = [], [], [], [], [], []
        for state, group in data.items():
            require([r["seed"] for r in group] == list(SEEDS), "unbalanced seed block")
            values = []
            for r in group:
                with np.load(base / f"cache/{r['uid']}.npz") as a:
                    if key == "output":
                        # The road profile of output norms preserves each head and slot.
                        v = a["B"].swapaxes(-2, -1) * norm(a["directions"].astype(float))[..., None]
                    else:
                        v = a[key]
                    require(v.shape == layout, f"{r['uid']} {key}: expected {layout}, got {v.shape}")
                    values.append(v)
            x = np.stack(values).astype(float)
            mean = x.mean(0)
            within.append(((x - mean)**2).sum(feature_axis).mean(0))
            means.append(mean)
            ids.append("_".join(state))
            seed_dist.append(distance(key, x, np.roll(x, -1, axis=0)))
        centroid = np.mean(means, axis=0)
        between = np.mean([((m-centroid)**2).sum(feature_axis) for m in means], axis=0)
        inner = np.mean(within, axis=0)
        for i, state in enumerate(data):
            d, period = state
            days = sorted({item[0] for item in data})
            following = days[(days.index(d)+1) % len(days)]
            other = "morning" if period == "evening" else "evening"
            period_dist.append(distance(key, means[i], means[list(data).index((d, other))]))
            date_dist.append(distance(key, means[i], means[list(data).index((following, period))]))
        dist = np.stack(seed_dist)
        predictor = dist if key in ("B","C") else dist[...,0]
        centered = predictor - predictor.mean((0,1))
        target = abs(error_change[:,:,1,0])
        target = (target - target.mean()).reshape(*target.shape, *([1]*(centered.ndim-2)))
        association = divide((centered * target).sum((0,1)),
                             np.sqrt((centered**2).sum((0,1)) * (target**2).sum((0,1))))
        prefix(summaries, key, dict(within=inner, between=between, fraction=divide(inner, inner+between),
                                    ring_abs_error_correlation=association,
                                    ring=np.stack(seed_dist), date=np.stack(date_dist), period=np.stack(period_dist)))
    split = rows[0]["split"]
    check_sampling(summaries, split)
    arrays(base / f"arrays/sampling_{split}.npz", states=np.array(ids), **summaries)


def distance(key, x, y):
    if key == "J":
        x, y = (v.reshape(*v.shape[:-2], -1) for v in (x, y))
    if key == "C":
        return js(x, y)
    if key == "B":
        # Per-slot contribution to JS averaged over roads.
        part = lambda a: -a * np.log(a.clip(min=1e-300))
        return (part((x+y)/2) - (part(x)+part(y))/2).mean(-2)
    return np.stack((norm(x-y), cosine(x, y)), -1)


def descriptors(base, identity, groups, params):
    w, bias = params["W"].astype(float), params["bias"].astype(float)
    readout(base, w, bias)
    with np.load(base / "arrays/references.npz") as a:
        refs = {k: a[k].astype(float) for k in a.files}
    for split in DAYS:
        rows = [r for r in identity["rows"] if r["split"] == split]
        if split != "train":
            variance(base, rows)
        for period in PERIODS:
            totals = {}
            subset = [r for r in rows if r["period"] == period]
            for r in subset:
                with np.load(base / f"arrays/native/{r['uid']}.npz") as native:
                    names, masks = strata(groups, native["observed"])
                with np.load(base / f"cache/{r['uid']}.npz") as a:
                    values = describe(base, r, a, w, bias, refs, masks, names, params["out_bias"])
                for k, v in values.items():
                    totals[k] = totals.get(k, 0) + v
            arrays(base / f"arrays/roads/{split}_{period}.npz", count=len(subset),
                   **{k: v / len(subset) for k, v in totals.items()})
