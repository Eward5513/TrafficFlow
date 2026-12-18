"""Every policy acts on all rows before any diagnostic selection."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import ratio
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import SIZE, require
from .statistics import effects, sampling, scopes


def masks(p):
    return dict(non_near=p.non_near, remaining=~p.bound, determined=p.bound, negative_mid=p.mid < 0,
                zero=p.y == 0, positive=p.y > 0, slot266=p.index["tod"] >= 22)


def sensitive(p, emit, meta, values, metric, baseline, current, valid=None):
    for group, mask in masks(p).items():
        if valid is not None:
            mask = mask & valid
        n = mask.reshape(-1, SIZE).sum(1)
        total = np.where(mask, values, 0.).reshape(-1, SIZE).sum(1)
        measured = np.where(mask, current, 0.).reshape(-1, SIZE).sum(1)
        for (scope, date, _), blocks in p.scopes():
            if scope in ("pooled", "date"):
                a, b = total[blocks].sum(), n[blocks].sum()
                score = measured[blocks].sum()
                emit("sensitivity", **meta, metric=metric, baseline=baseline, group=group, date=date,
                     n=b, numerator=a, effect=ratio(a, b), loss_sum=score,
                     current=ratio(score, b), reference=ratio(score+a, b), reason="" if b else "empty")


def defaults(p, road):
    return {"fixed": np.full(p.n, p.source["constants"]["fixed"], bool),
            "ROAD-COST": road[p.index["road"]] > 0}


def decision(p, emit, meta, choice, base, gap_bins, main=False, estimate=None):
    c = p.cost["inflow"]
    post = (meta["direction"] == "hi" or meta["method"] in
            ("POST", "ORDER", "CAND", "RT_ORDER", "RTO_ORDER", "M", "W", "FULL", "blend"))
    meta = dict(meta, information="oracle" if meta["method"] == "oracle_inflow" else ("POST" if post else "PRE"))
    hard = choice is not None
    if hard:
        require(choice.shape == (p.n,) and choice.dtype == bool, "hard action")
        loss, regret = c.evaluate(choice)
    else:
        loss = p.soft["inflow"]
    require(np.isfinite(loss).all(), "policy loss")
    direction = meta["direction"]
    if estimate is not None:
        require(np.isfinite(estimate).all(), "regression")
        err = estimate-p.D[direction]
        for label, idx in scopes(p):
            z = p.D[direction][idx]
            correct = choice[idx] == c.winner[idx]
            hits = (correct & (z != 0)).sum()
            emit("regression", **meta, **label, rows=len(z), strict=(z != 0).sum(),
                 correct=hits, accuracy=ratio(hits, (z != 0).sum()),
                 estimate_zero=(estimate[idx] == 0).sum(),
                 strict_estimate_zero=((estimate[idx] == 0) & (z != 0)).sum(), mae=abs(err[idx]).mean(),
                 mse=np.square(err[idx]).mean(), mean=estimate[idx].mean())
    for baseline, default in base.items():
        reference = c.select(default)
        gain = reference-loss
        space = reference-c.oracle
        values = dict(error=loss, default_error=reference, oracle=c.oracle, space=space, net=gain)
        if hard:
            switch = choice != default
            good, bad = gain > 0, gain < 0
            tie = switch & (gain == 0)
            require(np.array_equal(switch, good | bad | tie) and np.all(p.g[tie] == 0), "switch categories")
            values.update(sent=choice, switches=switch, keep=~switch, correct=good, wrong=bad,
                          tie=tie, benefit=np.maximum(gain, 0), harm=np.maximum(-gain, 0), regret=regret,
                          switch_space=space*switch)
        parts = {k: v.reshape(-1, SIZE).sum(1, dtype=float) for k, v in values.items()}
        daily, rows = [], []
        for (scope, date, seed), blocks in p.scopes():
            n = len(blocks)*SIZE
            s = {k: v[blocks].sum() for k, v in parts.items()}
            require(np.isclose(s["net"]/n, (s["default_error"]-s["error"])/n,
                               atol=1e-8, rtol=1e-8), "MAE delta")
            if hard:
                count = s["switches"]
                require(count+s["keep"] == n and s["correct"]+s["wrong"]+s["tie"] == count
                        and np.isclose(s["net"]/n, (s["benefit"]-s["harm"])/n, atol=1e-8, rtol=1e-8),
                        "benefit harm")
                s.update(rate=count/n, choice=s["sent"]/n, recovery=ratio(s["net"]/n, s["space"]/n),
                         regret_mae=s["regret"]/n, benefit_mae=s["benefit"]/n, harm_mae=s["harm"]/n,
                         conditional=ratio(s["net"], count), win_size=ratio(s["benefit"], s["correct"]),
                         loss_size=ratio(s["harm"], s["wrong"]),
                         reason="no_space" if s["space"]/n <= 1e-10 else ("no_switch" if not count else ""))
            row = dict(scope=scope, date=date, seed=seed, n=n, mae=s["error"]/n, delta=s["net"]/n, **s)
            rows.append(row)
            emit("decision_cost", **meta, baseline=baseline, **row)
            if scope == "date":
                daily.append(dict(n=n, sum=s["net"]))
        effects(emit, meta, "MAE", baseline, p.dates, daily)
        sampling(emit, dict(meta, baseline=baseline), rows, ["mae", "delta"])
        if main:
            sensitive(p, emit, meta, gain, "MAE", baseline, loss)
        if hard:
            for field, ids in (("gap", gap_bins), ("zero", (p.y == 0).astype(np.int8))):
                groups = {k: np.bincount(ids, values[k]) for k in
                          ("benefit", "harm", "net", "switches", "regret", "error", "correct", "wrong")}
                counts = np.bincount(ids)
                require(counts.sum() == p.n and np.isclose(groups["net"].sum()/p.n, gain.mean(),
                                                          atol=1e-8, rtol=1e-8), field)
                for j, n in enumerate(counts):
                    emit("cost_groups", **meta, baseline=baseline, field=field, group=j, n=n,
                         rows=p.n, contribution=groups["net"][j]/p.n, **{k: v[j] for k, v in groups.items()})
