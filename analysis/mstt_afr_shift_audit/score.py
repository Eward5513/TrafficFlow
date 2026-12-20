"""Evaluate the frozen bundles once per date, with one shared TimeE prediction stream."""
from dataclasses import replace

import joblib
import numpy as np
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read, write

from .actions import Accounting
from .blocks import draws, side
from .design import DATES, FOLDS, PLAN, SIZE, check, probes, strategies
from .features import expert, point, road_matrix, summaries, window
from .probes import forecast, strategy_name
from .risk import metrics


def predict_points(bundle, v, ext, summary, arm, wrong=False):
    output = {}
    values = {**point(v), **ext}
    tasks = list(probes(arm))
    for level in dict.fromkeys(k for k, task in tasks):
        if wrong and level not in ("M", "W", "MW"):
            continue
        targets = [k+"."+task for k, task in tasks if level == k and (not wrong or task == "event")]
        for start in range(0, SIZE, 32768):
            idx = np.arange(start, min(start+32768, SIZE))
            cols, x = road_matrix(values, summary, level, idx)
            for name in targets:
                if name not in output:
                    output[name] = np.empty(SIZE)
                output[name][idx] = forecast(bundle, name, cols, x)
    return {k: a.reshape(v.b.shape) for k, a in output.items()}


def score(db, day, fold):
    split = side(day)
    check(day in FOLDS[fold]["score"] and day not in FOLDS[fold]["fit"], day)
    bundle = {a: joblib.load(db.parents[fold]/(a+".joblib")) for a in "TCE"}
    cuts = bundle["T"]["cuts"]
    for arm, model in bundle.items():
        lock = read(db.parents[fold]/"parameters"/arm/"selection_lock.json")
        expected = [] if arm == "T" else list(PLAN["columns"]["conditional"])
        check(lock["fold"] == fold and lock["cuts"] == model["cuts"] == cuts
              and lock["columns"] == model["columns"] and lock["conditional"] == model["conditional"] == expected,
              day, fold, arm, "sealed parameters")
    db.detail("bins", fold=fold, cuts=cuts)
    donors = [d for d in DATES[split] if d != day and db.rest[d] == db.rest[day]]
    for seed in draws(day):
        shared = {}
        for arm in "TCE":
            keys = dict(split=split, date=day, seed=seed, fold=fold, fit=FOLDS[fold]["method"], arm=arm)
            write(db.out/"progress.json", keys)
            v = db.visible(day, seed, arm)
            model = bundle[arm]
            ext = {} if arm == "T" else expert(v, model["transform"])
            summary = summaries(v, ext)
            scores = predict_points(model, v, ext, summary, arm)
            estimates = {}
            for spec in strategies(arm):
                estimates[spec] = forecast(model, strategy_name(spec), *window(summary, *spec[:2]))
            if arm == "T":
                shared = {spec: value for spec, value in estimates.items() if spec[0] in ("HML", "groups")
                          and spec[1:4] == ("B1", "ridge", "sqrt")}
            else:
                estimates.update(shared)
            prefix = f"{seed}/{arm}"
            # All estimator outputs are now fixed. Inject the labels only into the scorer.
            evaluator = Accounting(db, day, seed, v, keys)
            frozen = {}
            for spec in sorted(estimates, key=lambda x: (x[3] != "sqrt", x)):
                src, level, probe, family, scale, count = spec
                value = estimates[spec]
                action = evaluator.choose(spec, value)
                slot = src, level, scale, count
                if probe == "ridge":
                    if family == "sqrt":
                        frozen[slot] = action, value
                    else:
                        old, g = frozen[slot]
                        evaluator.choose(spec, g, "transfer", old)
            r = evaluator.y-v.b
            for name, value in scores.items():
                level, task = name.split(".")
                if task == "direct":
                    evaluator.execute(dict(keys, level=level, kind="direct", family="continuous",
                                           source="groups", target="ALL", probe="tree", scale=1., count=0,
                                           donor=""), v.b+value)
                else:
                    metrics(db, keys, task, level, value, abs(r))
            output = dict(scores)
            if arm == "T":
                output.update(b=v.b, obs=v.obs[..., 0], residual=r, b_bin=np.searchsorted(model["cuts"], v.b))
            else:
                output.update({k: ext[k] for k in ("D", "Dh", "Da", "Dma", "M", "Ma")})
                if not donors:
                    db.emit("negative_support", **keys, reason="no_same_type_date", n=0)
                for other in donors:
                    alt = db.visible(other, seed, arm)
                    wrong = replace(v, M=alt.M, D=alt.D)
                    features = expert(wrong, model["transform"])
                    sums = summaries(wrong, features)
                    negative = predict_points(model, wrong, features, sums, arm, True)
                    for name, value in negative.items():
                        metrics(db, dict(keys, donor=other), "event", name.split(".")[0], value, abs(r))
                        output[other+"."+name] = value
                    for spec in estimates:
                        if spec[1] in ("M", "W", "MW") and spec[2:4] == ("ridge", "sqrt"):
                            g = forecast(model, strategy_name(spec), *window(sums, *spec[:2]))
                            evaluator.choose(spec, g, "negative", donor=other)
            db.detail(prefix+"/points", **output)
            evaluator.finish(prefix)
