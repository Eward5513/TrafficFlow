"""Date-balanced HGB cross-check. No current-day labels in the road columns."""
import hashlib

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import N, SIZE, require
from analysis.mstt_auto_functional_routing.oracle_learnability.samples import array_sha
from .conditional import edges
from .design import CATEGORICAL, DIRECTIONS, FEATURES, PLAN, TREE


def sample(p):
    result = []
    roads = tuple(map(str.encode, p.nodes.tolist()))
    for i, block in enumerate(p.blocks):
        prefix = ("42|"+block["date"]+"|").encode()
        keys = (int.from_bytes(hashlib.blake2b(prefix+str(slot).encode()+b"|"+road, digest_size=8).digest(),
                               "big") for slot in range(11, 288) for road in roads)
        ranks = np.argsort(np.fromiter(keys, dtype=np.uint64, count=SIZE), kind="stable")
        result.append(i*SIZE+np.sort(ranks[:PLAN["train_sample_per_day"]]))
    return np.concatenate(result).astype("<i8")


def road_stats(D):
    # Accumulate by day and subtract the entire day, including from the root.
    def totals(v):
        return v.reshape(-1, 277, N).sum(1, dtype=float)
    n, wins, cost = totals(D != 0), totals(D > 0), totals(D)
    def smooth(n, wins, cost, all_rows):
        prior = (wins.sum(-1, keepdims=True)+.5)/(n.sum(-1, keepdims=True)+1)
        return (wins+50*prior)/(n+50), (cost+50*cost.mean(-1, keepdims=True)/all_rows)/(all_rows+50)
    full = smooth(n.sum(0), wins.sum(0), cost.sum(0), len(n)*277)
    omit = smooth(n.sum(0)-n, wins.sum(0)-wins, cost.sum(0)-cost, (len(n)-1)*277)
    return full, omit


def matrix(visible, names, stats, idx):
    road = visible["road"][idx]
    if stats[0].ndim == 2:
        road = (idx//SIZE, road)
    require(names in FEATURES.values(), "probe allowlist")
    x = np.column_stack([stats[0][road], stats[1][road], *(visible[k][idx] for k in names[2:])])
    require(np.isfinite(x).all(), "probe features")
    return x


def transformed_columns(model, columns):
    """Map tree feature indices to the original names after HGB preprocessing."""
    pre = getattr(model, "_preprocessor", None)
    if pre is None:
        return columns
    # HGB's ordinal encoder and numeric validator each preserve column count.
    # The numeric FunctionTransformer need not implement get_feature_names_out.
    indices = np.arange(len(columns))
    order = np.full_like(indices, -1)
    for name, _, selector in pre.transformers_:
        selected = indices[selector]
        if not selected.size:
            continue
        out = pre.output_indices_[name]
        require(order[out].shape == selected.shape, f"HGB output width: {name}")
        order[out] = selected
    require(np.array_equal(np.sort(order), indices), "HGB feature permutation")
    return columns[order]


def fit(p, folder, tick):
    idx = sample(p)
    require(p.split == "train" and len(idx) == 500000 and np.all(np.diff(idx) > 0), "training sample")
    np.save(folder/"sample.npy", idx, allow_pickle=False)
    result = dict(index_sha=array_sha(idx), rows=len(idx), models={}, bins={}, problems=[])
    try:
        import joblib
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    except ImportError as exc:
        result["problems"].append(repr(exc))
        return result
    for side in DIRECTIONS:
        D = p.D[side]
        full, omit = road_stats(D)
        np.savez(folder/(side+".npz"), p=full[0], D=full[1], omit_p=omit[0], omit_D=omit[1])
        y = D[idx]
        ok = y != 0
        for name, names in FEATURES.items():
            token = side+"."+name
            tick("HGB "+token)
            x = matrix(p.visible, names, omit, idx)
            params = dict(TREE, categorical_features=[k in CATEGORICAL for k in names])
            info = result["models"][token] = dict(strict=int(ok.sum()), wins=int((y > 0).sum()),
                per_day=[dict(date=b["date"], wins=int((v > 0).sum()), losses=int((v < 0).sum()))
                         for b, v in zip(p.blocks, np.split(y, len(p.blocks)), strict=True)])
            for kind, cls, loss in (("p", HistGradientBoostingClassifier, "log_loss"),
                                    ("d", HistGradientBoostingRegressor, "squared_error")):
                if kind == "p" and info["wins"] in (0, info["strict"]):
                    result["problems"].append(token+" single class")
                    continue
                model = cls(loss=loss, **params)
                if kind == "p":
                    model.fit(x[ok], y[ok] > 0)
                    result["bins"][token] = edges(model.predict_proba(x)[:, 1])
                else:
                    model.fit(x, y)
                require(model.n_iter_ == 40, token)
                path = token+"."+kind
                # Trusted worker cache only. Archive numeric tree data separately.
                joblib.dump(model, folder/(path+".joblib"), compress=3)
                arrays = dict(baseline=model._baseline_prediction, columns=np.asarray(names))
                arrays["transformed_columns"] = transformed_columns(model, arrays["columns"])
                for j, (tree,) in enumerate(model._predictors):
                    arrays[f"tree{j}"] = tree.nodes
                    arrays[f"categories{j}"] = (tree.raw_left_cat_bitsets if tree.raw_left_cat_bitsets is not None
                                                  else np.empty((0, 8), dtype=np.uint32))
                require(all(not v.dtype.hasobject for v in arrays.values()), "tree serialization")
                np.savez_compressed(folder/(path+".npz"), **arrays)
                info[kind] = path
    return result


def predict(visible, train, folder, info, side, name):
    if not info:
        return None, None
    import joblib
    with np.load(folder/(side+".npz"), allow_pickle=False) as z:
        stats = (z["omit_p"], z["omit_D"]) if train else (z["p"], z["D"])
    models = {k: joblib.load(folder/(info[k]+".joblib")) for k in ("p", "d") if k in info}
    n = len(visible["road"])
    out = {k: np.empty(n) for k in models}
    for i in range(0, n, SIZE):
        sl = slice(i, i+SIZE)
        x = matrix(visible, FEATURES[name], stats, np.arange(i, min(i+SIZE, n)))
        for k, model in models.items():
            out[k][sl] = model.predict_proba(x)[:, 1] if k == "p" else model.predict(x)
    return out.get("p"), out.get("d")
