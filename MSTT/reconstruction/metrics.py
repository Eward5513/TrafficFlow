"""Scores and paired diagnostics. No prediction, model fitting or implicit clipping."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from experiment_archive import require
from MSTT.model.reconstruction import residual
from MSTT.utils.conservation_evaluation import _RunningMoments

CHANNELS = ("I","O","N0","N1","all")
CHAIN = (("T","four_P"),("four_P","four"),("T","four"))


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


def paired(block, y, groups, variants, *, chain=False):
    truth, x = y[...,0], block["X"][...,0]
    require(np.all(x <= truth), "observed inflow exceeds truth")
    layers = dict(zero=truth == 0, missed=(truth > 0) & (x == 0), observed=x > 0)
    require(np.all(sum(layers.values()) == 1), "overlapping inflow strata")
    regions = dict(network=np.ones(len(groups),bool), high=groups >= 2, low=groups < 2,
                   **{f"C{i}":groups == i for i in range(4)})
    pairs = {}
    comparisons = (("three","four"), ("three","three_r2"), ("four","four_r2"), ("three_r2","four_r2"))
    if chain:
        comparisons, variants = CHAIN, ("T","four_P","four")
    for base, new in comparisons:
        if not {base,new} <= set(variants):
            continue
        gain = np.abs(block[base][...,0].astype("f8")-truth)-np.abs(block[new][...,0].astype("f8")-truth)
        rows = pairs[new+" vs "+base] = {}
        for region, mask in regions.items():
            scores = rows[region] = {}
            for layer, include in dict(all=True, **layers).items():
                v = gain[:,mask] if layer == "all" else gain[include & mask]
                scores[layer] = dict(n=v.size, sum=float(v.sum()), gain=float(v.mean()) if v.size else None,
                                     contribution=float(v.sum()/gain.size))
            require(abs(sum(scores[k]["contribution"] for k in layers)-scores["all"]["contribution"]) <= 1e-10
                    and sum(scores[k]["n"] for k in layers) == scores["all"]["n"], region)
        for parts in (("high","low"),("C0","C1","C2","C3")):
            for layer in scores:
                require(abs(sum(rows[r][layer]["contribution"] for r in parts)
                            -rows["network"][layer]["contribution"]) <= 1e-10, layer)
    return pairs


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


def score(case, info, split, blocks):
    groups = np.asarray(info["groups"]["values"])
    daily, truth_hashes = [], {}
    totals = defaultdict(lambda: defaultdict(Traffic))
    stages = None
    chain = ("setting" in case or case["key"].startswith("p5_")) and case["variants"]==["four"]
    for key, block, truth, digest in blocks:
        require(key["split"] == split and key["case"] == case["key"] and
                truth_hashes.setdefault(key["date"], digest) == digest, key)
        row = dict(key=key, metrics={})
        values = {k:v for k,v in block.items() if k != "X" and not k.endswith("_delta")}
        for role in case["jobs"]:
            mask = groups>=2 if role == "H" else groups<2 if role == "L" else slice(None)
            for name in (role, role+"_raw"):
                values[name+"_supervised"] = values[name][:,mask]
        if stages is None:
            stages = set(values)
        require(stages == set(values), "inconsistent stage coverage")
        for stage, prediction in values.items():
            y = truth
            if stage.endswith("_supervised") and stage[0] in "HL":
                y = y[:,groups>=2 if stage[0] == "H" else groups<2]
            meter = Traffic()
            meter.add(prediction, y)
            row["metrics"][stage] = meter.result()
            totals[str(key["seed"])][stage].add(prediction, y)
        if len(case["variants"]) > 1 or chain:
            row["pairs"] = paired(block,truth,groups,case["variants"],chain=chain)
            if chain:
                for base,new in CHAIN:
                    value = row["pairs"][new+" vs "+base]["network"]["all"]["gain"]
                    require(abs(value-(row["metrics"][base]["I_mae"]-row["metrics"][new]["I_mae"]))<1e-10,
                            "daily paired sum")
        daily.append(row)
    seeds = {s:{name:t.result() for name,t in stages.items()} for s,stages in totals.items()}
    expected = [(s,d) for s in case[split+"_sampling_seeds"] for d in info["days"][split]]
    require([(r["key"]["seed"],r["key"]["date"]) for r in daily] == expected, "incomplete score panel")
    for stages in seeds.values():
        for name, row in stages.items():
            n = len(groups)//2 if name[0] in "HL" and name.endswith("_supervised") else len(groups)
            require(row["points"] == n*info["counts"][split], (name, row["points"]))
    pairs = {}
    for pair in daily[0].get("pairs", {}):
        days = {}
        for day in info["days"][split]:
            cells = [r["pairs"][pair]["network"]["all"] for r in daily if r["key"]["date"] == day]
            days[day] = sum(c["sum"] for c in cells)/sum(c["n"] for c in cells)
        gains = np.asarray(list(days.values()))
        totals_by_layer = {}
        for region, layers in daily[0]["pairs"][pair].items():
            totals_by_layer[region] = {}
            for layer in layers:
                cells = [r["pairs"][pair][region][layer] for r in daily]
                n = sum(c["n"] for c in cells)
                net = sum(c["sum"] for c in cells)
                totals_by_layer[region][layer] = dict(n=n, sum=net, gain=net/n if n else None,
                    contribution=net/(len(groups)*len(expected)*info["windows"]))
        pairs[pair] = dict(gain=float(gains.mean()), days=days, wins=int((gains>0).sum()),
                           losses=int((gains<0).sum()), ties=int((gains==0).sum()), layers=totals_by_layer,
                           leave_one_out={d:float((gains.sum()-v)/(len(days)-1)) for d,v in days.items()}
                           if len(days)>1 else {})
    summary = summarize(seeds)
    if chain:
        for base,new in CHAIN:
            value = pairs[new+" vs "+base]["gain"]
            require(abs(value-(summary[base]["I_mae"]["mean"]-summary[new]["I_mae"]["mean"]))<1e-10,
                    "paired score check")
    return dict(case=case["key"], split=split, daily=daily, per_seed=seeds, summary=summary, pairs=pairs)


def replay_selection(report, role, selection):
    matched = {}
    by_seed = selection["validation"]
    mean_only = selection["validation_source"] == "mean_only"
    require((mean_only and not by_seed and role in "TR") or
            (not mean_only and set(by_seed) == set(report["per_seed"])), f"{role} validation evidence")
    for seed, stages in report["per_seed"].items():
        final, raw = stages[role+"_supervised"], stages[role+"_raw_supervised"]
        samples = selection["validation_samples"]
        points = samples * selection["roads"]
        require(final["points"] == raw["points"] == points, f"{role} validation count {seed}")
        if mean_only:
            continue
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
                coverage="mean_only" if mean_only else "per_seed")
