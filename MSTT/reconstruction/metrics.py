"""Scores and paired diagnostics. No prediction, model fitting or implicit clipping."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from experiment_archive import require
from MSTT.model.reconstruction import residual
from MSTT.utils.conservation_evaluation import _RunningMoments

CHANNELS = ("I","O","N0","N1","all")
PAIRS = ("AB", "AC", "BD", "CD", "AD")


class Traffic:
    def __init__(self):
        self.moments = [_RunningMoments() for _ in CHANNELS]
        self.total = self.maximum = 0.

    def add(self, pred, truth):
        p = np.asarray(pred, dtype="f8")
        y = np.asarray(truth, dtype="f8")
        require(p.shape == y.shape and p.ndim == 3 and p.shape[-1] == 4 and p.size
                and np.isfinite(p).all() and np.isfinite(y).all() and y.min() >= 0, "score axes")
        for i in range(4):
            self.moments[i].add(p[...,i], y[...,i])
        self.moments[-1].add(p,y)
        error = np.abs(residual(p))
        self.total += float(error.sum())
        self.maximum = max(self.maximum, float(error.max()))

    def result(self):
        values = dict(points=self.moments[0].count, residual_max=self.maximum,
                      residual_mae=self.total/self.moments[0].count)
        for name, m in zip(CHANNELS,self.moments):
            for key,v in m.as_metrics().items():
                values[name+"_"+key] = v if np.isfinite(v) else None
        return values


def summarize(per_seed):
    result = {}
    for stage in next(iter(per_seed.values())):
        rows = [seed[stage] for seed in per_seed.values()]
        result[stage] = {}
        for key in rows[0]:
            v = [r[key] for r in rows]
            result[stage][key] = dict(mean=float(np.mean(v)) if None not in v else None,
                                      std=float(np.std(v,ddof=1)) if len(v)>1 and None not in v else None)
    return result


def replay_selection(report, role, selection):
    matched = {}
    by_seed = selection["validation"]
    require(selection["validation_source"] == "training_history.json" and
            set(by_seed) == set(report["per_seed"]), f"{role} validation evidence")
    for seed, stages in report["per_seed"].items():
        final, raw = stages[role+"_supervised"], stages[role+"_raw_supervised"]
        samples = selection["validation_samples"]
        points = samples * selection["roads"]
        require(final["points"] == raw["points"] == points, f"{role} validation count {seed}")
        values = dict(inflow_mae=final["I_mae"], objective_loss=final["all_mae"]+.5*raw["all_mae"],
                      mae=final["all_mae"], outflow_mae=final["O_mae"],
                      accumulation_start_mae=final["N0_mae"], accumulation_end_mae=final["N1_mae"])
        expected = by_seed[seed]
        require({"inflow_mae","objective_loss"} <= expected.keys()
                and ("sample_count" in expected or "effective_count" in expected)
                and expected.get("sample_count", samples) == samples
                and expected.get("effective_count", points) == points, (role, seed))
        matched[seed] = {k:abs(v-expected[k]) for k,v in values.items() if k in expected}
        require(all(np.isfinite(v) and v <= 2e-5 for v in matched[seed].values()), (role, seed, matched[seed]))
    summary = report["summary"]
    final = summary[role+"_supervised"]
    gap = abs(final["I_mae"]["mean"]-selection["winners"]["I"]["value"])
    objective = final["all_mae"]["mean"] + .5*summary[role+"_raw_supervised"]["all_mae"]["mean"]
    loss_gap = abs(objective-selection["primary_objective"])
    require(max(gap,loss_gap) <= 2e-5 and np.isfinite([gap,loss_gap]).all(), (role, gap, loss_gap))
    return dict(per_seed=matched, selection=gap, objective=loss_gap, source=selection["validation_source"],
                coverage="per_seed")


def strata(block, truth, groups):
    y = truth[...,0].astype("f8")
    n = y.size
    zero = y == 0
    missed = (y > 0) & (block["X"][...,0] == 0)
    seen = block["X"][...,0] > 0
    masks = {"all":np.ones_like(zero), "zero":zero, "missed":missed, "seen":seen,
             "H":groups>=2, "L":groups<2, **{f"C{i}":groups==i for i in range(4)}}
    require(np.all(zero.astype(int)+missed+seen == 1), "flow strata")
    errors = {k:np.abs(block[k][...,0].astype("f8")-y) for k in ("T","R","U","P","A","B","C","D")}
    result = {}
    for key, mask in masks.items():
        mask = np.broadcast_to(mask,y.shape)
        count = int(mask.sum())
        sums = {k:float(v[mask].sum()) for k,v in errors.items()}
        result[key] = dict(count=count, absolute=sums,
                           contributions={p:(sums[p[0]]-sums[p[1]])/n for p in PAIRS})
    for pair in PAIRS:
        for partition in (("H","L"),("C0","C1","C2","C3"),("zero","missed","seen")):
            require(sum(result[k]["count"] for k in partition)==n and abs(sum(
                result[k]["contributions"][pair] for k in partition)-result["all"]["contributions"][pair])<1e-10,
                (pair,partition))
    return result


def score(case, info, split, blocks, selected):
    from .roles import mask
    from .protocol import ARMS, PANEL
    groups = np.asarray(info["groups"]["values"])
    daily, truth_hashes = [], {}
    totals = defaultdict(lambda: defaultdict(Traffic))
    joint = set(selected) == set(case["jobs"])
    for key, block, truth, digest in blocks:
        require(key["split"] == split and key["case"] == case["key"] and
                truth_hashes.setdefault(key["date"], digest) == digest, key)
        row = dict(key=key)
        table = totals[str(key["seed"])]
        for role in selected:
            supervised = mask(info,role)
            for name in (role,role+"_raw"):
                table[name].add(block[name],truth)
                table[name+"_supervised"].add(block[name][:,supervised],truth[:,supervised])
        if joint:
            for name in ("U","P",*ARMS):
                table[name].add(block[name],truth)
            for half in ("H","L"):
                group = mask(info,half)
                for name in ("R","U","P",*ARMS):
                    table[name+"_"+half].add(block[name][:,group],truth[:,group])
            row["strata"] = strata(block,truth,groups)
        daily.append(row)
    require(len(daily)==5*len(info["days"][split]) and set(totals)==set(map(str,PANEL)), case["key"])
    per = {s:{name:m.result() for name,m in stages.items()} for s,stages in totals.items()}
    for seed, row in per.items():
        n = info["counts"][split]*1406
        if joint:
            for name in ("R","U","P",*ARMS):
                value = sum(d["strata"]["all"]["absolute"][name] for d in daily if str(d["key"]["seed"])==seed)/n
                require(row[name]["points"]==n and abs(value-row[name]["I_mae"])<1e-10 and
                        abs((row[name+"_H"]["I_mae"]+row[name+"_L"]["I_mae"])/2-value)<1e-10,
                        (seed,name,"independent inflow mismatch"))
    return dict(case=case["key"], split=split, daily=daily, truth=truth_hashes, per_seed=per, summary=summarize(per))
