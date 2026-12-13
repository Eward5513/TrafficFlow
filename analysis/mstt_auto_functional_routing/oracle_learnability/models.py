"""Light CPU probes. No labels or sample identity fields enter the feature builder."""
import hashlib
from pathlib import Path

import numpy as np

from .protocol import CAP, N, SEEDS, SIZE, VAL, require
from .samples import array_sha, join, labels, load

LEGAL = ("road", "slot", "rest", "x", "final", "raw", "logits", "history")


def features(level, road, slot, rest, x, final, raw, logits, history=None):
    angle = slot*(2*np.pi/288)
    columns = [slot, np.sin(angle), np.cos(angle), rest]
    if level != "F0":
        columns.extend([x, x[:, 0] == 0, x[:, 2] == 0])
    if level in ("F2", "F2logits", "F3"):
        for p in (final, raw):
            a, b = p[:, 0], p[:, 1]
            columns.extend([a, b, (a+b)/2, b-a, np.abs(b-a)])
        columns.append(final[:, 1, 0] > final[:, 0, 0])
    if level == "F2logits":
        columns.extend([logits, logits[:, 1]-logits[:, 0]])
    if level == "F3":
        columns.append(history)
    matrix = np.column_stack(columns).astype(np.float32)
    require(np.isfinite(matrix).all(), "non-finite features")
    return matrix


def inputs(block):
    return {k: block[k] for k in LEGAL if k in block}


def high_delta(x, delta):
    order = np.sign(x["final"][:, 1, 0]-x["final"][:, 0, 0])
    return delta*order


def ranks(nodes):
    # Stable even if two hashes collide: ties keep slot and node order.
    result = {}
    for day in VAL:
        values = (int.from_bytes(hashlib.blake2b(f"42|{day}|{slot}|{road}".encode(), digest_size=8).digest(),
                                 "big") for slot in range(11, 288) for road in nodes)
        result[day] = np.argsort(np.fromiter(values, dtype="uint64", count=SIZE), kind="stable")
    return result


def group_ids(x):
    road = x["road"]
    period = x["rest"]*24+x["slot"]//12
    return road, period, road*48+period


def stats(count, sums):
    # Five observations per physical sample. Empty cells shrink exactly to their parent.
    def shrink(n, total, parent, strength):
        return (total/5+strength*parent)/(n/5+strength)
    n = count.reshape(N, 48)
    total = sums.reshape(N, 48)
    global_mean = total.sum()/n.sum()
    road = shrink(n.sum(1), total.sum(1), global_mean, 100)
    time = shrink(n.sum(0), total.sum(0), global_mean, 100)
    return shrink(n, total, (road[:, None]+time)/2, 50).ravel()


def fitting(cache, history, fit, order):
    require(set(fit) <= set(VAL) and len(set(fit)) == len(fit), "fit leakage")
    totals = np.zeros((3, N*48))
    samples, summary = [], []
    for day in fit:
        idx = np.sort(order[day][:CAP//len(fit)]).astype("<i8")
        support = dict(date=day, physical=len(idx), index_sha=array_sha(idx), seeds=list(SEEDS),
                       inflow1=0, task1=0, rows=len(idx)*5)
        for seed in SEEDS:
            x = load(cache, day, seed)
            z = labels(x)
            code = group_ids(x)[2]
            for acc, weights in zip(totals, (None, z["delta"], 1.-2.*z["inflow"])):
                acc += np.bincount(code, weights, minlength=N*48)
            block = {k: v[idx] for k, v in inputs(x).items()}
            if history:
                block["history"] = np.load(Path(history)/f"{day}_{seed}.npy", mmap_mode="r")[idx]
            for k in ("delta", "inflow", "task"):
                block[k] = z[k][idx]
            support["inflow1"] += int(block["inflow"].sum())
            support["task1"] += int(block["task"].sum())
            samples.append(block)
        summary.append(support)
    require(totals[0].sum() == SIZE*5*len(fit) and (totals[0] % 5 == 0).all(), "group support")
    return join(samples), dict(stat_delta=stats(totals[0], totals[1]), stat_vote=stats(totals[0], totals[2]),
                               physical=totals[0]/5), summary


def ridge(x, road, y):
    # Eliminate the implicit one-hot block by a Schur complement.
    design = np.column_stack([np.ones(len(x)), x])
    count = np.bincount(road, minlength=N) + 10.
    sums = np.stack([np.bincount(road, a, minlength=N) for a in design.T])
    target = np.bincount(road, y, minlength=N)
    gram = design.T @ design - (sums/count) @ sums.T
    gram[1:, 1:] += 10*np.eye(x.shape[1])
    coef = np.linalg.solve(gram, design.T @ y - sums @ (target/count))
    return np.r_[coef, (target-sums.T @ coef)/count]


def linear_score(x, road, coef):
    return coef[0]+x @ coef[1:-N]+coef[-N:][road]


def logistic(x, road, y, weights):
    weights = weights/max(weights.mean(), 1e-30)
    def objective(coef):
        score = linear_score(x, road, coef)
        residual = weights*(1/(1+np.exp(-np.clip(score, -60, 60)))-y)
        grad = np.r_[residual.sum(), x.T @ residual, np.bincount(road, residual, minlength=N)]
        grad[1:] += 10*coef[1:]
        loss = weights @ (np.logaddexp(0., score)-y*score)+5*(coef[1:] @ coef[1:])
        return loss/len(y), grad/len(y)

    init = np.zeros(1+x.shape[1]+N)
    try:
        from scipy.optimize import minimize
    except ImportError:
        for i in range(60):
            init -= objective(init)[1]/(2+x.shape[1])
        return init, dict(solver="numpy_gradient", iterations=60)
    result = minimize(objective, init, method="L-BFGS-B", jac=True, options=dict(maxiter=60, ftol=1e-10))
    require(result.success or result.status == 1, result.message)
    return result.x, dict(solver="L-BFGS-B", iterations=int(result.nit), message=str(result.message))


def tree_features(x, road):
    return np.column_stack([road % 64, road // 64, x])


def fit_models(spec, sample, f3, directory):
    data = inputs(sample)
    road, delta = data["road"], sample["delta"]
    params, trees, diagnostics = {}, {}, {}
    for level, models in spec["levels"].items():
        if level == "F3" and not f3:
            continue
        x = features(level, **data)
        mu, scale = x.mean(0, dtype=float), x.std(0, dtype=float)
        scale[scale < 1e-8] = 1
        params[level+"_mu"], params[level+"_scale"] = mu, scale
        x = (x-mu)/scale
        for model in models:
            key = level+"_"+model
            if model == "P5":
                from sklearn.ensemble import HistGradientBoostingRegressor
                import joblib
                tree = HistGradientBoostingRegressor(**spec["tree"]).fit(tree_features(x, road), delta)
                trees[key] = tree
                joblib.dump(tree, directory/(key+".joblib"), compress=3)
                continue
            if model.startswith("P4"):
                coef = ridge(x, road, delta if model == "P4" else high_delta(data, delta))
            else:
                coef, diagnostics[key] = logistic(x, road, sample["task" if model == "P1" else "inflow"],
                                                  np.abs(delta) if model == "P3" else np.ones(len(x)))
            require(np.isfinite(coef).all(), key)
            params[key] = coef
    return params, trees, diagnostics


def predict(spec, data, rules, params, trees, fixed):
    require(set(data) <= set(LEGAL), "feature allowlist")
    road, code = data["road"], group_ids(data)[2]
    def decision(score, positive, negative):
        require(np.isfinite(score).all(), "non-finite prediction")
        r = np.where(score == 0, fixed, np.where(score > 0, positive, negative)).astype(np.uint8)
        require(np.all((score == 0) | ((score > 0) == (r == positive))), "decision direction")
        return r
    result = {k: decision(rules[k][code], 0, 1) for k in ("stat_delta", "stat_vote")}
    for level, models in spec["levels"].items():
        if level+"_mu" not in params:
            continue
        x = (features(level, **data)-params[level+"_mu"])/params[level+"_scale"]
        for model in models:
            key = level+"_"+model
            if model == "P5":
                score = trees[key].predict(tree_features(x, road))
            else:
                score = linear_score(x, road, params[key])
            if model == "P4HL":
                a, b = data["final"][:, :, 0].T
                # Positive e_high-e_low means choose low.
                route = decision(score, b < a, b >= a)
                route[a == b] = fixed
            elif model in ("P4", "P5"):
                route = decision(score, 0, 1)
            else:
                route = decision(score, 1, 0)
            result[key] = route
    return result
