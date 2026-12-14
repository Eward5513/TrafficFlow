"""Additive block totals, locked coverage curves and exact mistake accounting."""
from collections import defaultdict

import numpy as np

from ..frozen.classifiers import classification
from ..protocol import SIZE, STATES, records, require
from .design import COVER, DEFAULTS, TARGETS, review
from .panel import close, day_sums, defaults, grouped, ratio
from .rules import benefit, switched


def confusion(y, route):
    return classification(np.bincount(y*2+route, minlength=4).reshape(2, 2), None)


def comparisons(row, cost, ref):
    fixed, road, soft, oracle, base = ref
    row.update(cost=cost, fixed=fixed, road_cost=road, oracle=oracle, blend=soft,
               vs_fixed=cost-fixed, vs_road=cost-road, vs_blend=cost-soft, timee=base,
               vs_timee=cost-base if base is not None else None, static_gain=fixed-road,
               dynamic_gain=road-cost, recovery=ratio(fixed-cost, fixed-oracle),
               road_recovery=ratio(road-cost, road-oracle),
               required=ratio(fixed-base, fixed-oracle) if base is not None else None)


class Metrics:
    def __init__(self, p, spec):
        self.p, self.spec = p, spec
        self.tables = defaultdict(list)
        self.scopes = list(p.scopes())
        self.base = {}
        self.meta = dict(key=p.key, split=p.split)
        self.old = {}
        def same(r):
            return r["key"] == p.key and r["split"] == p.split
        for file in ("classifier_metrics", "metrics_by_day_seed"):
            for r in records(review()/(file+".csv")):
                if same(r):
                    self.old[r["method"], r["scope"], r["date"], r["seed"]] = r
        for r in records(review()/"paired_comparisons.csv"):
            if same(r) and r["method"] == "M16" and r["baseline"] == "Base":
                self.base[r["scope"], r["date"], r["seed"]] = float(r["baseline_mae"])
        self.strata = defaultdict(list)
        for r in records(review()/"conditional.csv"):
            if same(r) and r["field"] in ("road", "TOD"):
                self.strata[r["method"], r["field"]].append(r)
        self.defaults = {t: defaults(p, t, spec) for t in TARGETS}
        self.refs = {}
        for t, c in p.cost.items():
            terms = [c.select(self.defaults[t][name]) for name in DEFAULTS]+[p.soft[t], c.oracle]
            sums = np.stack([day_sums(v) for v in terms])
            for scope, ids in self.scopes:
                base = self.base[scope] if t == "inflow" and p.split != "train" else None
                self.refs[t, scope] = (*list(sums[:, ids].sum(1)/(len(ids)*SIZE)), base)
        self.denom = day_sums(np.abs(p.x["y"][:, 0]))

    def record(self, method, fit_target, route, family="rule"):
        p = self.p
        hard = route is not None
        sums, matrices = {}, {}
        if hard:
            require(route.dtype == bool and route.shape == (p.n,), method)
            for t, c in p.cost.items():
                loss, regret = c.evaluate(route)
                sums[t] = day_sums(loss)
                sums[t+"_regret"] = day_sums(regret)
                if t == "inflow":
                    sums["squared"] = day_sums(loss**2)
            for t, label in (("inflow", "inflow"), ("task", "exact"), ("production", "production")):
                matrices[t] = np.stack([np.bincount(a, minlength=4) for a in
                                        (2*p.x[label]+route).reshape(-1, SIZE)])
        else:
            sums.update({t: day_sums(p.soft[t]) for t in TARGETS})
            sums["squared"] = day_sums(p.soft["inflow"]**2)
        for part in ("raw", "final"):
            for j, state in enumerate(STATES):
                if hard:
                    a, b = p.x[part][:, :, j].T
                    err = np.abs(np.where(route, b, a).astype(float)-p.x["y"][:, j])
                else:
                    err = p.blend[part][:, j]
                sums[part+"_"+state] = day_sums(err)
        daily = []
        for scope, ids in self.scopes:
            n = SIZE*len(ids)
            row = dict(**self.meta, family=family, method=method, fit_target=fit_target, scope=scope[0],
                       date=scope[1], seed=scope[2], support=n)
            row.update({k: float(v[ids].sum()/n) for k, v in sums.items()})
            row.update(rmse=np.sqrt(row.pop("squared")), wape=ratio(100*row["inflow"]*n, self.denom[ids].sum()))
            close(row["final_inflow"], row["inflow"], method)
            objective = sum(w*row[k+"_"+s]/4 for k, w in (("final", 1.), ("raw", .5)) for s in STATES)
            require(np.isclose(row["task"], objective, rtol=1e-5, atol=1e-5), "four states")
            row["objective"] = objective
            for t, matrix in matrices.items():
                stats = classification(matrix[ids].sum(0).reshape(2, 2), None)
                row.update({t+"_"+k: v for k, v in stats.items() if k != "ce"})
            for t in TARGETS:
                sub = {}
                comparisons(sub, row[t], self.refs[t, scope])
                if hard:
                    close(sub["oracle"]+row[t+"_regret"], row[t], method)
                else:
                    sub.pop("recovery")
                    sub.pop("road_recovery")
                row.update({("" if t == "inflow" else "task_")+k: v for k, v in sub.items()})
            old_name = ({"GLOBAL": "fixed", "oracle-task": "oracle_task", "oracle-inflow": "oracle_inflow"}
                        .get(method, method))
            if family in ("v5", "control") or method in ("GLOBAL", "force0", "force1"):
                old = self.old[old_name, *scope]
                require(n == int(old["rows"]), "reference support")
                for name, old_field in (("inflow", "inflow_mae"), ("objective", "objective"),
                                        ("rmse", "inflow_rmse"), ("wape", "inflow_wape"),
                                        ("inflow_regret", "regret"), ("task_regret", "task_regret"),
                                        ("inflow_balanced_accuracy", "inflow_balanced_accuracy"),
                                        ("production_balanced_accuracy", "production_balanced_accuracy")):
                    if old[old_field]:
                        close(row[name], float(old[old_field]), (method, scope, name))
            daily.append(row)
        pooled = daily.pop()
        for scope in ("date", "daily", "seed"):
            rows = [r for r in daily if r["scope"] == scope]
            require(sum(r["support"] for r in rows) == p.n, scope)
            for k in ("inflow", "task", "squared_error", "dynamic_gain", "task_dynamic_gain"):
                def value(r):
                    return r["rmse"]**2 if k == "squared_error" else r[k]
                close(sum(value(r)*r["support"] for r in rows)/p.n, value(pooled), scope)
        self.tables["metrics_by_day_seed"].extend(daily)
        seeds = [r["inflow"] for r in daily if r["scope"] == "seed"]
        close(np.mean(seeds), pooled["inflow"], "five-seed mean")
        pooled.update(seed_mean=np.mean(seeds), seed_std=np.std(seeds, ddof=1) if len(seeds) > 1 else None)
        self.tables["rule_metrics"].append(pooled)
        return pooled

    def decompose(self, method, route):
        p = self.p
        disagree = p.cost["inflow"].winner != p.cost["task"].winner
        for t, c in p.cost.items():
            loss, regret = c.evaluate(route)
            for name, base in self.defaults[t].items():
                gain = c.select(base)-loss
                kind = 2*(base != c.winner)+(route != c.winner)
                # code 2 is a correction, 3 a missed opportunity.
                rows = []
                for i, label in enumerate(("kept_correct", "harmful", "corrected", "missed")):
                    mask = kind == i
                    n = int(mask.sum())
                    gap_sum = c.gap[mask].sum()
                    row = dict(**self.meta, method=method, target=t, default=name, category=label,
                               fraction=n/p.n, gap=ratio(gap_sum, n), gap_contribution=gap_sum/p.n,
                               gain=gain[mask].sum()/p.n, regret=regret[mask].sum()/p.n,
                               oracle=c.oracle[mask].sum()/p.n, cost=loss[mask].sum()/p.n,
                               ties=int((c.gap[mask] == 0).sum()),
                               **confusion(c.winner[mask], route[mask]))
                    rows.append(row)
                require(sum(r["support"] for r in rows) == p.n, "four categories")
                close([sum(r[k] for r in rows) for k in ("gain", "regret", "cost")],
                      [gain.mean(), regret.mean(), loss.mean()], method)
                close(rows[2]["gap_contribution"]-rows[1]["gap_contribution"], gain.mean(), name)
                close(rows[1]["gap_contribution"]+rows[3]["gap_contribution"], regret.mean(), name)
                self.tables["router_error_decomposition"].extend(rows)
                for flag in (True, False):
                    mask = disagree == flag
                    self.tables["winner_disagreement"].append(dict(**self.meta, method=method, target=t,
                        default=name, disagree=flag, support=mask.sum(), fraction=mask.mean(),
                        follow_other=((route != c.winner) & mask).sum(),
                        cross_oracle_cost=c.gap[mask & disagree].sum()/p.n,
                        regret=regret[mask].sum()/p.n, gain=gain[mask].sum()/p.n))

    def curve(self, t, title, rule, pred, save):
        p = self.p
        c = p.cost[t]
        base = self.defaults[t][rule["default"]]
        value = benefit(pred, base)
        actual = benefit(c.d, base)
        limits = rule["thresholds"]
        # Ascending bin j exceeds exactly j finite thresholds, including repeated cuts.
        ids = np.searchsorted(limits[-2:0:-1], value)
        width = len(limits)-1
        ids += np.repeat(np.arange(len(p.blocks))*width, SIZE)
        def totals(weights):
            by_block = grouped(ids, weights, len(p.blocks)*width).reshape(-1, width)
            return np.column_stack([np.zeros(len(p.blocks)), np.cumsum(by_block[:, ::-1], axis=1)])
        switched_loss = c.select(~base)
        sums = [totals(v) for v in (None, actual > 0, actual < 0, np.maximum(actual, 0),
                                    np.maximum(-actual, 0), switched_loss, c.oracle, ~base == c.winner)]
        by_date = []
        for scope, blocks in self.scopes:
            if scope[0] not in ("date", "pooled"):
                continue
            n = len(blocks)*SIZE
            ref = self.refs[t, scope]
            default = ref[DEFAULTS.index(rule["default"])]
            stats = np.stack([a[blocks].sum(0) for a in sums]).T
            if scope[0] == "date":
                by_date.append(stats)
            else:
                close(np.sum(by_date, axis=0)/n, stats/n, "switch dates")
            for i, (count, good, bad, pos, neg, err, oracle, correct) in enumerate(stats):
                gain = (pos-neg)/n
                close((err-oracle)/n, neg/n, "switch regret")
                row = dict(**self.meta, target=t, curve=title, scope=scope[0], date=scope[1], stage=rule["stage"],
                           index=i, requested=COVER[i], threshold=limits[i], support=n, switches=int(count),
                           coverage=count/n, correct=ratio(correct, count), positive_rate=ratio(good, count),
                           beneficial=int(good), harmful=int(bad), benefit=pos/n, harm=neg/n, net=gain,
                           switch_cost=ratio(err, count), switch_oracle=ratio(oracle, count),
                           switch_space=ratio(pos, count), default_cost=default,
                           default_recovery=ratio(gain, default-ref[3]))
                comparisons(row, default-gain, ref)
                if p.split == "validation" and scope[0] == "pooled":
                    close(gain, rule["validation_gain"][i], title)
                self.tables["selective_switching"].append(row)
        for label, choice in self.spec["selection"][t].items():
            if isinstance(choice, dict) and choice["curve"] == title:
                i = choice["index"]
                route = base ^ switched(value, limits[i])
                row = self.record("select-"+label, t, route, "selective")
                close(row[t], self.tables["selective_switching"][-len(COVER)+i]["cost"], label)
                if label.endswith("_ROAD-COST"):
                    self.switched_groups(t, label, base, route, save)
                if p.split == "validation":
                    close(row[t], choice["validation_cost"], label)

    def switched_groups(self, target, label, base, route, save):
        from .experts import aggregate, dimensions
        import pandas as pd
        p = self.p
        c = p.cost[target]
        gain = c.select(base)-c.select(route)
        values = dict(coverage=base != route, benefit=np.maximum(gain, 0), harm=np.maximum(-gain, 0),
                      net=gain, remaining=c.select(route)-c.oracle, D=c.d, gap=c.gap)
        frames = []
        for field in ("road", "period", "observed", "density", "hour", "rest", "zero"):
            frame = dimensions(aggregate(p.index[field], values, p.n), field, p)
            for name in ("benefit", "harm", "net", "remaining"):
                frame[name+"_contribution"] = frame[name]*frame.fraction
            frames.append(frame)
        save("selected_regions_"+target+"_"+label,
             pd.concat(frames, ignore_index=True).assign(target=target, policy=label), csv=True)
