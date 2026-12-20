"""Fit date-disjoint bundles. Persist numeric tree states separately from local estimator objects."""
from collections import defaultdict

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from analysis.mstt_afr_conditional_tendency_audit.conditional import edges
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import digest, write
from .actions import candidates, gain_matrix
from .blocks import draws, load
from .design import (BASE_COLUMNS, CURRENT, EXTRA, FOLDS, N, PLAN, SMALL, TARGET, TRAIN, TREE, VAL,
                     check, probes, strategies)
from .features import apply, expert, fit_visible, point, ridge, summaries, transform, window


def fit_tree(x, y, weight, task):
    if task == "event":
        if np.ptp(y) == 0:
            return float((weight@y+.5)/(weight.sum()+1))
        model = HistGradientBoostingClassifier(loss="log_loss", **TREE)
    elif task == "gain":
        model = HistGradientBoostingRegressor(loss="squared_error", **SMALL)
    else:
        model = HistGradientBoostingRegressor(loss=PLAN["losses"][task], **TREE)
    return model.fit(x, y, sample_weight=weight)


def numeric(value, data, prefix=""):
    if hasattr(value, "_predictors"):
        data[prefix+"bias"] = value._baseline_prediction
        for i, stage in enumerate(value._predictors):
            tree, = stage
            data[prefix+str(i)] = tree.nodes
    elif isinstance(value, dict):
        for k, item in value.items():
            numeric(item, data, prefix+str(k)+"/")
    elif isinstance(value, tuple):
        for j, item in enumerate(value):
            numeric(item, data, prefix+str(j)+"/")
    else:
        array = np.asarray(value)
        check(array.dtype.kind != "O", prefix)
        data[prefix] = array


def forecast(bundle, name, columns, matrix):
    check(columns == bundle["columns"][name] and np.isfinite(matrix).all(), name, "feature order")
    model = bundle["models"][name]
    if isinstance(model, dict):
        result = apply(model, matrix)
    elif isinstance(model, tuple):
        result = np.column_stack([tree.predict(matrix) for tree in model])
    elif isinstance(model, float):
        result = np.full(len(matrix), model)
    elif name.endswith(".event"):
        result = model.predict_proba(matrix)[:, 1]
    else:
        result = model.predict(matrix)
    check(np.isfinite(result).all(), name)
    return result


def strategy_name(spec):
    return ".".join(map(str, spec))


def fit(db, fold):
    days = FOLDS[fold]["fit"]
    check(not set(days).intersection(FOLDS[fold]["score"]), fold)
    if fold == "train":
        check(db.doc["train"], fold)
    index = dict(zip(TRAIN+VAL, load(db.history/"sample.npy"), strict=True))
    weight = np.concatenate([np.full(len(index[d])*len(draws(d)), 1/len(draws(d))) for d in days])
    check(np.isclose(weight.sum(), PLAN["cap"]*len(days)), fold)
    keys = [(d, s) for d in days for s in draws(d)]
    cuts = edges(np.concatenate([load(db.path(d, s)/"b.npy").ravel() for d, s in keys]))
    for arm in "TCE":
        path = db.out/"parameters"/arm
        path.mkdir(parents=True)
        params = {} if arm == "T" else transform(db, arm, days, index)
        views, outcomes, gains = [], [], defaultdict(list)
        specs = list(strategies(arm))
        for d, s in keys:
            v = fit_visible(db, d, s, arm)
            if params:
                check(d not in params[d]["fit"], d)
            extra = expert(v, params[d]) if params else {}
            summary = summaries(v, extra)
            # Retain only sampled local columns and small group summaries for training.
            idx = index[d]
            local = {k: a.ravel()[idx] for k, a in {**point(v), **extra}.items()}
            views.append((summary, local, idx))
            y = db.labels(d, s).y
            outcomes.append((y-v.b).ravel()[idx])
            for target, family, scale, count in sorted({(TARGET[spec[0]], *spec[3:]) for spec in specs}):
                delta = candidates(v, family, scale, count)
                gains[target, family, scale, count].append(gain_matrix(y-v.b, delta, db.mask[target])[:, 1:])
        gains = {k: np.vstack(val) for k, val in gains.items()}
        r = np.concatenate(outcomes)
        check(len(r) == len(weight), fold)
        models, columns = {}, {}

        def save(name, cols, model):
            check(name not in models and len(set(cols)) == len(cols), name)
            models[name], columns[name] = model, cols

        for level in dict.fromkeys(k for k, task in probes(arm)):
            write(db.out/"progress.json", dict(arm=arm, fold=fold, level=level))
            local_names = [*BASE_COLUMNS, *(() if level == "B0" else CURRENT), *EXTRA.get(level, ())]
            matrices = []
            for summary, local, idx in views:
                names, win = window(summary, "groups", level)
                matrices.append(np.column_stack([*(local[k] for k in local_names), win[idx//N]]))
            x = np.vstack(matrices)
            del matrices
            check(np.isfinite(x).all(), level)
            for k, task in probes(arm):
                if k == level:
                    label = (abs(r) >= 5).astype(float) if task == "event" else r if task == "direct" else abs(r)
                    save(k+"."+task, local_names+names, fit_tree(x, label, weight, task))
            del x
        cache, identical = {}, {}
        for spec in specs:
            src, level, probe, family, scale, count = spec
            if (src, level) not in cache:
                matrices = [window(view[0], src, level) for view in views]
                cache[src, level] = matrices[0][0], np.vstack([v for _, v in matrices])
            names, x = cache[src, level]
            key = TARGET[src], tuple(names), probe, family, scale, count
            if key in identical:
                save(strategy_name(spec), names, identical[key])
                continue
            y = gains[TARGET[src], family, scale, count]
            check(np.isfinite(x).all() and len(x) == len(y) == len(keys)*277, spec)
            if probe == "ridge":
                model = ridge(x, y)
            else:
                model = tuple(fit_tree(x, col, np.full(len(x), 1/len(draws(days[0]))), "gain") for col in y.T)
            identical[key] = model
            save(strategy_name(spec), names, model)
        conditional = list(PLAN["columns"]["conditional"]) if params else []
        bundle = dict(models=models, columns=columns, transform=params.get("score"), cuts=cuts,
                      conditional=conditional)
        joblib.dump(bundle, db.out/(arm+".joblib"))
        payload = {}
        numeric(dict(models=models, transforms=params, sample=np.stack([index[d] for d in days]),
                     draw_weight=1/len(draws(days[0]))), payload)
        np.savez_compressed(path/"fit.npz", **payload)
        write(path/"selection_lock.json", dict(arm=arm, fold=fold, **FOLDS[fold], keys=keys, cuts=cuts,
              history="train" if db.doc["train"] else "validation_fold", points=len(weight), effective=float(weight.sum()),
              columns=columns, conditional=conditional, model_count=len(models),
              single_class=[k for k, v in models.items() if isinstance(v, float)],
              prior_hits={k: v["hits"] for k, v in params.items()}, source=digest(db.doc["proofs"]),
              baseline=db.doc["best"], train_timee=db.doc["train"]))
