"""Compact sufficient statistics. Aggregate dates inside seed before averaging supported seeds."""
from collections import defaultdict
from itertools import combinations
import json
import math

import numpy as np
import pandas as pd

from .compact_io import (Checks, DAYS, FAMILIES, G, MEAN, METRICS, MODELS, N, PARTITIONS, ROUTES,
                         STRATA, need, ratio, seeds)
from .compact_points import CASE_NAMES, PAIRS

ALL = ("all", 0)
HIGH = ("C3_obs_ge5", 1)
CORE = (("R", "Joint"), ("S2", "R"), ("S2", "Joint"), ("S2", "S1"),
        ("S2", "E"), ("R", "E"), ("Joint", "E"), ("S1", "E"), ("S2", "S2_schedule"))
EXTENDED = (CORE[0], CORE[1], CORE[2], CORE[4], CORE[-1])
STATIC = ("equal", "class", "road", "schedule", "fixed", "rule")
LABELS = dict(zip(MODELS, ("LOO-Joint", "LOO-Refit", "S1 候选选模", "S1 等权参考", "LOO-Decoupled", "TimeE")))
SUMS = tuple(k+"_"+field for k in METRICS for field in ("sum", "ref_sum", "gain", "benefit", "harm"))


def group(r):
    return r["group"], int(r["level"])


def label(g):
    return dict(group=g[0], level=g[1])


def num(r, k):
    return float(r[k]) if r.get(k) not in (None, "") else None


def pick(r, fields):
    return {k: num(r, k) for k in fields.split()}


def stats(values):
    a = [v for v in values if v is not None]
    return dict(mean=np.mean(a) if a else None, sd=np.std(a, ddof=1) if len(a)>1 else None,
                seeds=len(a), improved=sum(v>0 for v in a))


def stability(records, dates, k, denom="n"):
    """records keyed by (seed, date). Always compare identical sets after dropping a date."""
    def estimate(exclude):
        sums = defaultdict(float)
        sizes = defaultdict(int)
        for (s, d), r in records.items():
            if d != exclude and r[denom]:
                sums[s] += r[k]
                sizes[s] += r[denom]
        return {s: sums[s]/sizes[s] for s in sorted(sizes)}
    base = estimate(None)
    st = stats(base.values())
    daily, drops = [], []
    for date in dates:
        by_day = [r[k]/r[denom] for (_, d), r in records.items() if d == date and r[denom]]
        daily.append(np.mean(by_day) if by_day else None)
        left = estimate(date)
        if base and left.keys() == base.keys():
            drops.append(np.mean(list(left.values())))
    return dict(**st, days=sum(x is not None for x in daily), better_days=sum(x is not None and x>0 for x in daily),
                daily="|".join("" if x is None else f"{x:.10g}" for x in daily),
                drops=len(drops), drop_min=min(drops, default=None), drop_max=max(drops, default=None),
                reversal=(1 if any(x*st["mean"]<0 for x in drops) else 0 if len(drops)==len(dates) else None))


def effects(records, dates, n_network, qc, at, denom="n"):
    n = sum(x[denom] for x in records.values())
    result = dict(n=n, N=n_network)
    for k in METRICS:
        for suffix in ("benefit", "harm", "gain"):
            field = k+"_"+suffix
            result[field] = sum(x[field] for x in records.values())
        v = result[k+"_gain"]
        qc.check("benefit_harm_mean", (result[k+"_benefit"]-result[k+"_harm"]-v)/max(n, 1), 1e-10, [*at, k])
        result[k+"_net"] = v/n_network
        result[k+"_pooled"] = ratio(v, n)
        result.update({k+"_"+a: b for a, b in stability(records, dates, k+"_gain", denom).items()})
    return result


def aggregate(rows, keys, fields):
    values = defaultdict(lambda: defaultdict(float))
    for r in rows:
        key = tuple(r[k] for k in keys.split())
        for k in fields.split():
            if r.get(k) is not None:
                values[key][k] += r[k]
    return [dict(zip(keys.split(), key), **v) for key, v in sorted(values.items())]


class Split:
    def __init__(self, src, work, f, split):
        self.src, self.f, self.split = src, f, split
        self.ev = split != "train"
        self.dates = DAYS[split]
        self.seeds = seeds(split)
        self.size = len(self.seeds)*len(self.dates)*N
        self.paired = src.paired[f, split]
        self.models = MODELS if self.paired else MODELS[:-1]
        self.qc = Checks()
        self.out = defaultdict(list)
        self.values = {}
        self.support = {}
        self.work = work/f/split
        self.points = {}
        self.truth = {}
        self.g = G if self.ev else G[:5]
        if self.ev:
            for day in self.dates:
                r = json.loads((self.work/day/"sums.json").read_bytes())
                self.truth[day] = r["truth"]
                self.qc.merge(r["checks"])
                for s in self.seeds:
                    self.points[s, day] = r["seeds"][str(s)]
        self.pairs = defaultdict(dict)
        self.oracle = {}
        self.low = defaultdict(dict)
        self.interventions = defaultdict(dict)
        self.group_sizes = defaultdict(int)
        self.by_seed = defaultdict(int)

    def rows(self, key):
        return self.src.rows(f"{self.f}/summary/{self.split}/{key}.csv")

    def check(self, k, diff, tol, *at):
        self.qc.check(k, diff, tol, [self.f, self.split, *at])

    def add(self, table, row):
        self.out[table].append(dict(frequency=self.f, split=self.split, **row))

    def daily(self):
        for date in self.dates:
            folder = f"{self.f}/daily/{self.split}/{date}"
            info = self.src.json(folder+"/day.json")
            need(info["date"] == date and info["points"] == N*len(self.seeds)
                 and info["rest"] == int(self.src.calendar[date]["arranged_rest"])
                 and info["TimeE"]["complete"] == self.paired, folder)
            for seed in self.seeds:
                key = seed, date
                def daily_rows(name):
                    n = 0
                    for r in self.src.rows(f"{folder}/{seed}/{name}.csv"):
                        n += 1
                        yield r
                    need(n == info["checked_rows"][str(seed)][name], (folder, seed, name))
                sizes = {}
                for r in daily_rows("support"):
                    g = group(r)
                    need(g in STRATA and g not in sizes, (key, g))
                    sizes[g] = int(r["n"])
                    self.group_sizes[g] += sizes[g]
                    self.by_seed[seed, g] += sizes[g]
                    self.support[key, g] = int(r["road_bits"], 16), int(r["window_bits"], 16)
                need(sizes[ALL] == N and sizes.get(HIGH, 0) == sum(sizes.get(("cls_obs", j), 0) for j in (33, 34))
                     and all(sum(v for (part, _), v in sizes.items() if part == x) == N for x in PARTITIONS), key)
                scores = {}
                for r in daily_rows("metrics"):
                    if group(r) != ALL:
                        continue
                    scheme = r["scheme"]
                    need(scheme not in scores and int(r["n"]) == N, key)
                    scores[scheme] = np.array([float(r[k+"_sum"]) for k in METRICS])
                need(set(self.models) <= scores.keys() and ("E" in scores) == self.paired, key)
                self.values[key] = scores
                if self.ev:
                    for scheme, sums in self.points[key]["loss"].items():
                        self.check("point_daily_IJ", (sums-scores[scheme])/N, MEAN, date, seed, scheme)
                for r in daily_rows("paired"):
                    g, pair = group(r), (r["candidate"], r["reference"])
                    if not (g == ALL or g in self.g and pair in CORE or
                            self.ev and pair in EXTENDED and g in STRATA):
                        continue
                    rec = dict(n=int(r["n"]), **{x: float(r[x]) for x in SUMS})
                    need(rec["n"] == sizes[g] and key not in self.pairs[g, pair], (key, g, pair))
                    self.pairs[g, pair][key] = rec
                    for k in METRICS:
                        v = rec[k+"_gain"]
                        self.check("paired_sign", v/N + float(r[k+"_contribution"]), 1e-10, date, seed, g, pair, k)
                        self.check("daily_benefit_harm", (rec[k+"_benefit"]-rec[k+"_harm"]-v)/rec["n"],
                                   1e-10, date, seed, g, pair, k)
                for r in daily_rows("oracle"):
                    g = group(r)
                    if g in self.g:
                        self.oracle[key, g, r["role"]] = {k:float(v) for k, v in r.items()
                                                          if v and k not in ("group", "role", "scope")}
                if self.ev:
                    for r in daily_rows("interventions"):
                        g = group(r)
                        if g in G[:6] and r["action"] != "rule":
                            i = g, r["role"], r["action"], int(r["expert"])
                            self.interventions[i][key] = dict(opportunities=int(r["opportunities"]),
                                                             **{k: float(r[k]) for k in SUMS})
                    for r in self.points[key]["low"]:
                        self.low[group(r), r["role"], r["action"], r["expert"]][key] = r
        self.support_total = {}
        for g in STRATA:
            roads, windows = 0, defaultdict(int)
            for s, day in self.values:
                a, b = self.support.get(((s, day), g), (0, 0))
                roads |= a
                windows[day] |= b
            self.support_total[g] = dict(roads=roads.bit_count(), windows=sum(z.bit_count() for z in windows.values()))

    def main(self):
        metrics = {r["scheme"]:r for r in self.rows("metrics") if group(r) == ALL}
        for r in self.rows("metrics_seeds"):
            if group(r) != ALL:
                continue
            s, scheme = int(r["seed"]), r["scheme"]
            v = sum(self.values[s, day][scheme] for day in self.dates)/(len(self.dates)*N)
            self.check("daily_seed_IJ", v-[float(r["mean_"+k+"_sum"]) for k in METRICS], MEAN, s, scheme)
            if self.ev and scheme in self.points[s, self.dates[0]]["loss"]:
                raw = sum(np.array(self.points[s, day]["loss"][scheme]) for day in self.dates)/(len(self.dates)*N)
                self.check("point_seed_IJ", raw-v, MEAN, s, scheme)
                v = raw
            rep = self.src.replays[self.f, self.split, s]
            lookup = {"S1_selection":"S1", "loss_S1_selection":"loss_S1"}.get(scheme, scheme)
            if lookup in rep["metrics"] and scheme not in ("S1", "loss_S1"):
                self.check("replay_IJ", v-[rep["metrics"][lookup][k] for k in METRICS], MEAN, s, scheme)
            if scheme in self.models or scheme.startswith("loss_"):
                self.add("model_seed", dict(scheme=scheme, seed=s, n=len(self.dates)*N, I=v[0], J=v[1]))
        for scheme in self.models:
            r = metrics[scheme]
            orig, = [x for x in self.src.main if (x["frequency"], x["split"], x["model"]) ==
                     (self.f, self.split, LABELS[scheme])]
            need(int(orig["points"]) == float(r["n"]) == self.size, scheme)
            row = dict(model=scheme, n=self.size, seeds=len(self.seeds), **self.support_total[ALL])
            for k in METRICS:
                vals = [v[k] for v in self.out["model_seed"] if v["scheme"] == scheme]
                need(len(vals) == len(self.seeds), scheme)
                row[k], row["sd_"+k] = stats(vals)["mean"], stats(vals)["sd"]
                self.check("main_IJ", row[k]-float(orig[k]), MEAN, scheme, k)
                self.check("summary_IJ", row[k]-float(r["mean_"+k+"_sum"]), MEAN, scheme, k)
            if scheme != "S1_selection":
                for field in ("signed", "rmse", "inflow", "outflow", "start", "end", "under", "gap"):
                    row[{"signed":"bias", "under":"under_rate", "gap":"gap_per_point"}.get(field, field)] = num(r, "mean_"+field)
                row.update(under_n=num(r, "under"), gap_sum=num(r, "gap"),
                           gap_if_under=ratio(float(r["gap"]), float(r["under"])))
            self.add("main", row)
        for role, w in self.src.frozen["winners"][self.f].items():
            item = dict(role=role, main=w["main"]["epoch"], loss=w["loss"]["epoch"],
                        main_sha=w["main"]["sha256"], loss_sha=w["loss"]["sha256"])
            item["different"] = int(item["main"] != item["loss"])
            if self.ev and item["different"]:
                for field in (("S1_selection", "S1") if role == "S1" else (role,)):
                    for k in METRICS:
                        name = "equal_" if field == "S1" else ""
                        item[name+k+"_loss_minus_main"] = (float(metrics["loss_"+field]["mean_"+k+"_sum"]) -
                                                           float(metrics[field]["mean_"+k+"_sum"]))
            if role in ROUTES:
                item["fallback_windows"] = sum(self.src.replays[self.f, self.split, s]["schedule_fallbacks"][role]
                                               for s in self.seeds)
            self.add("winners", item)

    def paired_tables(self):
        available = [p for p in CORE if p[1] != "E" or self.paired]
        # S2 vs schedule belongs to both lists, but has one set of paired observations.
        static = [(r, r+"_"+x) for r in ROUTES for x in STATIC]
        full = list(dict.fromkeys(available + static))
        need(len(full) == (26 if self.paired else 22), (self.f, self.split, full))
        aggregates = {(group(r), (r["candidate"], r["reference"])): r for r in self.rows("paired")}
        for r in self.rows("paired_seeds"):
            g, pair, s = group(r), (r["candidate"], r["reference"]), int(r["seed"])
            if (g, pair) not in self.pairs:
                continue
            unit = [z for (i, _), z in self.pairs[g, pair].items() if i == s]
            need(float(r["n"]) == sum(z["n"] for z in unit), (g, pair, s))
            if unit:
                for k in SUMS:
                    self.check("paired_seed", (float(r[k])-sum(z[k] for z in unit))/float(r["n"]),
                               1e-10, g, pair, s, k)
        for pair in full:
            days = self.pairs[ALL, pair]
            need(days.keys() == self.values.keys(), pair)
            item = dict(candidate=pair[0], reference=pair[1])
            row = effects(days, self.dates, self.size, self.qc, [self.f, self.split, pair])
            for k in METRICS:
                for col in ("sum", "ref_sum"):
                    row[k+"_"+col] = sum(r[k+"_"+col] for r in days.values())
                self.check("paired_summary", row[k+"_mean"]-float(aggregates[ALL, pair]["mean_"+k+"_gain"]),
                           MEAN, pair, k)
            self.add("paired", {**item, **row})
            if pair not in available:
                continue
            for g in STRATA if self.ev and pair in EXTENDED else self.g:
                records = self.pairs[g, pair]
                need(sum(x["n"] for x in records.values()) == self.group_sizes[g], (pair, g))
                if g in self.g and self.ev:
                    for (seed, date) in self.values:
                        r = records.get((seed, date), dict(n=0, **dict.fromkeys(SUMS, 0)))
                        self.add("day_seed", dict(**label(g), **item, seed=seed, date=date, N=N, **r))
                if not self.ev or pair not in EXTENDED:
                    continue
                summary = aggregates.get((g, pair))
                z = dict(**label(g), **item, **self.support_total[g], n=self.group_sizes[g], N=self.size,
                         seeds=int(summary["seeds"]) if summary else 0)
                for k in METRICS:
                    for suffix in ("sum", "ref_sum", "gain", "benefit", "harm"):
                        field = k+"_"+suffix
                        z[field] = sum(r[field] for r in records.values())
                    z[k+"_net"] = z[k+"_gain"]/self.size
                    st = stability(records, self.dates, k+"_gain")
                    z[k+"_mean"] = st["mean"]
                    z[k+"_pooled"] = ratio(z[k+"_gain"], z["n"])
                    for suffix in ("sd","improved","better_days","days","drop_min","drop_max","drops","reversal"):
                        z[k+"_"+suffix] = st[suffix]
                    if summary and st["seeds"]:
                        self.check("strata_seed_mean", st["mean"]-float(summary["mean_"+k+"_gain"]),
                                   1e-10, g, pair, k)
                    for suffix in ("sum", "ref_sum"):
                        field = k+"_"+suffix
                        def seed_sum(table, s):
                            return sum(x[field] for (i, _), x in table.items() if i == s)
                        z[field+"_share"] = ratio(z[field], sum(x[field] for x in days.values()))
                        z[field+"_mean_share"] = stats([ratio(seed_sum(records, s), seed_sum(days, s))
                                                       for s in self.seeds])["mean"]
                    if summary:
                        self.check("strata_sign", z[k+"_net"]+float(summary[k+"_contribution"]), 1e-10, g, pair, k)
                self.add("strata", z)
            if self.ev and pair in EXTENDED:
                for axis in PARTITIONS:
                    for k in METRICS:
                        for s in self.seeds:
                            field = k+"_gain"
                            parts = sum(v[field] for g in STRATA if g[0] == axis
                                        for (i, _), v in self.pairs[g, pair].items() if i == s)
                            net = sum(v[field] for (i, _), v in days.items() if i == s)
                            self.check("partition_net", (parts-net)/(len(self.dates)*N), 1e-10, axis, s, pair, k)

    def decompose(self):
        ji = defaultdict(float)
        for (s, date), item in self.points.items():
            for row in item["ji"]:
                ji[s, group(row)] += row["J_I"]
        self.bounds = {}
        for r in self.rows("oracle_seeds"):
            g, role, seed = group(r), r["role"], int(r["seed"])
            if g not in self.g:
                continue
            n = int(float(r["n"]))
            network = self.size//len(self.seeds)
            need(n == self.by_seed[seed, g], (g, seed, role))
            self.bounds[g, role, seed] = r
            if not n:
                continue
            common = pick(r, "concentrated necessary optional impossible kind_0 kind_1 kind_2 kind_3 tiny range_sum")
            need(sum(common["kind_"+str(i)] for i in range(4)) == n and sum(common[k] for k in
                 ("necessary", "optional", "impossible")) == common["concentrated"], (g, role))
            item = dict(**label(g), role=role, seed=seed, n=n, N=network, **common,
                        **pick(r, "mean_entropy mean_effective mean_max_weight"))
            if role == "S2" and self.ev:
                item.update(oracle_J_I_sum=ji[seed, g], oracle_J_I=ji[seed, g]/n)
            for k in METRICS:
                for suffix in (("single", "mix", "extra", "sum", "missed") if role == "S2" else
                               ("single", "mix", "extra", "sum", "counter_missed", "order_gain")):
                    key = k+"_"+suffix
                    x = item[key] = float(r[key])
                    item[key+"_mean"] = x/n
                    item[key+"_net"] = x/network
                    item[key+"_share"] = ratio(x, float(r[k+"_sum"]))
                self.check("oracle_extra", (item[k+"_single"]-item[k+"_mix"]-item[k+"_extra"])/n, 1e-10,
                           g, role, seed, k)
                for ref in ("schedule", "equal"):
                    for high, count in (("high", common["concentrated"]), ("other", n-common["concentrated"])):
                        v = float(r[f"{k}_{ref}_gain_{high}"])
                        self.add("concentration", dict(**label(g), role=role, seed=seed, metric=k, ref=ref,
                            subset=high, n=count, group_n=n, N=network, coverage=count/n,
                            gain=v, mean=ratio(v,count), gain_net=v/network))
                    if role == "S2":
                        v = sum(float(r[f"{k}_{ref}_gain_{a}"]) for a in ("high", "other"))
                        denom = v+item[k+"_missed"]
                        item[k+"_"+ref+"_available"] = denom
                        item[k+"_"+ref+"_realized"] = ratio(v, denom)
            self.add("oracle", item)
        for seed in self.seeds:
            for g in self.g:
                dates = [None] + (list(self.dates) if g in (ALL, HIGH) and self.ev else [])
                for date in dates:
                    def fetch(role):
                        if date:
                            return self.oracle.get(((seed, date), g, role), {})
                        return self.bounds.get((g, role, seed), {})
                    new = fetch("S2")
                    n = int(float(new.get("n", 0)))
                    network = N*(1 if date else len(self.dates))
                    if not n:
                        continue
                    for role in ("Joint", "R"):
                        old = fetch(role)
                        pair = self.pairs[g, ("S2", role)]
                        records = [r for (s, d), r in pair.items() if s == seed and (not date or date == d)]
                        need(float(old["n"]) == n == sum(r["n"] for r in records), (g, role, seed, date))
                        row = dict(**label(g), seed=seed, date=date or "all", ref=role, n=n, N=network)
                        for k in METRICS:
                            a, c, d, e = (float(x[k+"_"+field]) for x, field in
                                          ((old, "sum"), (old, "mix"), (new, "mix"), (new, "sum")))
                            order = float(old[k+"_order_gain"])
                            candidate = c-d
                            weight = float(old[k+"_counter_missed"])-float(new[k+"_missed"])
                            gain = sum(r[k+"_gain"] for r in records)
                            residual = gain-order-candidate-weight
                            self.check("three_terms", residual/n, MEAN, g, role, seed, date, k)
                            self.check("decomposition_actual", (a-e-gain)/n, MEAN, g, role, seed, date, k)
                            for name, x in dict(A=a, B=a-order, C=c, D=d, S2=e, order=order, candidate=candidate,
                                                weight=weight, gain=gain, residual=residual).items():
                                row[k+"_"+name] = x
                        self.add("decomposition" if g in (ALL, HIGH) else "decomposition_groups", row)

    def directions(self):
        if not self.ev:
            return
        rule = self.src.frozen["policy"]["direction"]
        need((rule["group"], rule["level"]) == HIGH and rule["required_seeds"] == list(self.seeds) and
             (rule["majority"], rule["incidence_min"], rule["network_min"]) == (.5, .01, .001), rule)
        original = self.src.decisions[self.split][self.f]["direction_checks"]
        prior = self.src.frozen["validation"][self.f]["direction"]
        found = {}
        for r in self.rows("events_seeds"):
            g, s = group(r), int(r["seed"])
            if g not in G[4:] or (r["role"], r["stage"], r["event"]) != ("S2", "final", "under"):
                continue
            row = dict(**label(g), seed=s, N=self.size//len(self.seeds), **pick(r,
                "n opportunities upper_gap weight_gap event_deficit S2_other_stage_under Joint_under "
                "S2_equal_I S2_fixed_I S2_I"))
            vals = [v for d in self.dates for v in self.points[s, d]["under"] if group(v) == g]
            for key in ("n", "opportunities", "upper_gap", "weight_gap"):
                self.check("under_seed_"+key, sum(x[key] for x in vals)-(row[key] or 0),
                           0 if key in ("n", "opportunities") else 1e-8, s, g)
            n, z = row["n"], row["opportunities"] or 0
            if not z:
                self.add("direction", dict(**row, verdict="无法区分", frozen=prior))
                continue
            deficit = row["event_deficit"]
            self.check("deficit_sum", row["upper_gap"]+row["weight_gap"]-deficit, 1e-8, s, g)
            scale = z/n >= .01 and deficit > 1e-10
            for part in ("upper", "weight"):
                row[part+"_share"] = ratio(row[part+"_gap"], deficit)
                row[part+"_net"] = row[part+"_gap"]/row["N"]
            upper = (scale and row["upper_share"] > .5 and row["upper_net"] >= .001 and
                     min(row["S2_other_stage_under"], row["Joint_under"]) > .5*z)
            weight = (scale and row["weight_share"] > .5 and row["weight_net"] >= .001 and
                      max(row["S2_equal_I"], row["S2_fixed_I"]) < row["S2_I"])
            if g == HIGH:
                found[str(s)] = dict(upper=upper, weight=weight, points=int(z), scale=scale)
            self.add("direction", dict(**row, incidence=z/n, scale=int(scale), upper=int(upper),
                     weight=int(weight), verdict="upper" if upper else "weight" if weight else "无法区分",
                     frozen=prior or "无法区分"))
        need(found == original, (self.f, self.split, found, original))
        direction = next((k for k in ("upper","weight") if all(found.get(str(s), {}).get(k)
                          for s in self.seeds)), None)
        if self.split == "validation":
            need(direction == prior, (self.f, prior, direction))
        elif prior:
            need((direction == prior) == self.src.decisions["test"][self.f]["test_confirmed"], self.f)
        self.add("verdict", dict(frozen=prior or "无法区分", observed=direction or "无法区分",
                                 upper=sum(v["upper"] for v in found.values()),
                                 weight=sum(v["weight"] for v in found.values()), supported=len(found)))

    def events(self):
        totals = defaultdict(int)
        for name in ("events", "event_experts"):
            for r in self.rows(name):
                g, fam = group(r), r["family"]
                if g not in self.g or r.get("role") == "R":
                    continue
                n = int(float(r["opportunities"]))
                totals[g, fam, r["stage"], name] += n
                item = dict(**label(g), family=fam, stage=r["stage"], event=r["event"], n=n, N=self.size,
                            group_n=float(r["n"]), **pick(r, "seeds roads windows"))
                if name == "events":
                    item.update(incidence=ratio(n, item["group_n"]), mean_incidence=num(r,"mean_incidence"))
                    for model in ("Joint", "R", "S2", "S1", "E", "Joint_equal", "Joint_fixed", "S2_equal", "S2_fixed"):
                        if model == "E" and not self.paired:
                            continue
                        for field in ("I", "signed", "under", "gap"):
                            key = model+"_"+field
                            item[key] = num(r, key)
                            item["mean_"+key] = num(r, "mean_"+key)
                        item[model+"_net"] = item[model+"_I"]/self.size
                        for suffix in ("gap","signed"):
                            item[model+"_"+suffix+"_net"] = item[model+"_"+suffix]/self.size
                else:
                    item.update(expert=int(r["expert"]), **pick(r, "I signed under gap mean_I mean_signed mean_under "
                                "mean_gap I_contribution signed_contribution gap_contribution"))
                self.add(name, item)
        for g in self.g:
            for family in FAMILIES:
                final = [r for r in self.out["events"] if group(r)==g and r["family"]==family
                         and r["stage"]=="final"]
                for ref in ("Joint","R","E"):
                    if ref=="E" and not self.paired:
                        continue
                    direct = sum(v["I_gain"] for v in self.pairs[g, ("S2",ref)].values())
                    event_sum = sum(v[ref+"_I"]-v["S2_I"] for v in final)
                    self.check("event_gain", (event_sum-direct)/max(1,self.group_sizes[g]), MEAN, g, family, ref)
                for stage in ("final", "raw"):
                    for name, factor in (("events", 1), ("event_experts", 3)):
                        need(totals[g, family, stage, name] == self.group_sizes[g]*factor, (g, family, stage, name))

    def experts(self):
        strong = {}
        counts, votes = defaultdict(int), defaultdict(float)
        for name in ("experts", "utilization"):
            for r in self.rows(name):
                g, e, fam = group(r), int(r["expert"]), r["family"]
                if g not in self.g:
                    continue
                n = int(float(r["opportunities"]))
                c = g[1] if g[0] == "cls" else 3 if g == HIGH or g[0] == "cls_obs" else -1
                status = "masked" if c == e else "ok" if n else "empty"
                need(c != e or not n, (g, e))
                base = dict(**label(g), family=fam, expert=e, status=status, n=n, N=self.size,
                            **pick(r, "seeds roads windows"))
                counts[g, name] += n
                if name == "experts":
                    row = dict(**base, **pick(r, "I_sum J_sum mean_I_sum mean_J_sum signed mean_signed under gap "
                                "mean_under mean_gap mean_inflow mean_outflow mean_start mean_end "
                                "I_gain J_gain mean_I_gain mean_J_gain I_benefit J_benefit I_harm J_harm"))
                    for k in METRICS:
                        for field in ("wins", "tie", "group_tie", "gt1", "advantage", "gt1_gain", "regret"):
                            key = k+"_"+field
                            row[key], row["mean_"+key] = num(r, key), num(r, "mean_"+key)
                        row[k+"_lead_net"] = row[k+"_gt1_gain"]/self.size
                        row[k+"_gt1_rate"] = ratio(row[k+"_gt1"], n)
                        votes[g, fam, k] += row[k+"_wins"]
                        strong[g, fam, e, k] = row[k+"_gt1"]
                else:
                    role = r["role"]
                    need(fam == ("S1" if role == "S2" else "Joint"), role)
                    row = dict(**base, role=role, **pick(r, "weight top1 ties group_ties mean_weight mean_top1"))
                    votes[g, role, "top"] += row["top1"]
                    for k in METRICS:
                        for field in ("gt1", "hit_gt1", "tied_gt1", "missed_gt1", "group_tied_gt1",
                                      "miss_rate", "miss_share", "miss_rate_seeds"):
                            key = k+"_"+field
                            row[key] = num(r, key)
                        need(row[k+"_gt1"] == strong[g, fam, e, k] ==
                             sum(row[k+"_"+x+"_gt1"] for x in ("hit","tied","missed")), (g, role, e, k))
                        row["mean_"+k+"_miss_rate"] = num(r, "mean_"+k+"_miss_rate")
                        row["mean_"+k+"_miss_share"] = num(r, "mean_"+k+"_miss_share")
                self.add(name, row)
        for name, multiple in (("experts", 6), ("utilization", 9)):
            by_seed = defaultdict(int)
            for r in self.rows(name+"_seeds"):
                g = group(r)
                if g not in self.g:
                    continue
                seed = int(r["seed"])
                n = int(float(r["opportunities"]))
                by_seed[g, seed] += n
                if name == "utilization":
                    for k in METRICS:
                        need(float(r[k+"_gt1"]) == sum(float(r[k+"_"+a+"_gt1"]) for a in
                             ("hit", "missed", "tied")), (g, seed, k))
            for s in self.seeds:
                for g in self.g:
                    need(by_seed[g, s] == self.by_seed[s, g]*multiple, (name, g, s))
        for g in self.g:
            n = self.group_sizes[g]
            need(counts[g, "experts"] == 6*n and counts[g, "utilization"] == 9*n, (g, n))
            for role, metric in [*((a, k) for a in FAMILIES for k in METRICS), *((a, "top") for a in ROUTES)]:
                self.check("vote_sum", votes[g, role, metric]-n, 1e-6, g, role, metric)
        self.strong = strong

    def hits(self):
        counts = defaultdict(float)
        for r in self.rows("joint_hits"):
            g, e, k = group(r), int(r["expert"]), r["metric"]
            if g not in self.g:
                continue
            n = int(float(r["opportunities"]))
            v = pick(r, "gain benefit harm advantage mean_gain sd_gain seeds roads windows")
            counts[g, e, k] += n
            self.check("joint_hits", (v["benefit"]-v["harm"]-v["gain"])/max(n, 1), 1e-10, g, e, k)
            self.add("joint_hits", dict(**label(g), metric=k, expert=e, outcome=r["outcome"], n=n,
                                       N=self.size, gain_net=v["gain"]/self.size, **v))
        for g in self.g:
            for k in METRICS:
                for e in range(4):
                    need(counts[g, e, k] == self.strong[g, "Joint", e, k], (g, e, k))
                pair = self.pairs[g, ("R", "Joint")]
                residual = {}
                for field in ("benefit", "harm", "gain"):
                    residual[field] = (sum(x[k+"_"+field] for x in pair.values()) -
                        sum(r[field] for r in self.out["joint_hits"] if group(r)==g and r["metric"]==k))
                n = self.group_sizes[g]-sum(counts[g, e, k] for e in range(4))
                if self.ev:
                    data = [r for t in self.points.values() for r in t["remainder"] if group(r)==g and r["metric"]==k]
                    need(sum(r["n"] for r in data) == n, g)
                    for field in residual:
                        x = sum(r[field] for r in data)
                        self.check("hits_remainder", (residual[field]-x)/self.size, 1e-10, g, k, field)
                        residual[field] = x
                self.add("joint_hits", dict(**label(g), metric=k, expert=-1, outcome="not_gt1", n=n, N=self.size,
                                           gain_net=residual["gain"]/self.size, **residual))
        if not self.ev:
            return
        def sums(name, keys, fields):
            return aggregate((r for t in self.points.values() for r in t[name]), keys, fields)
        completed = defaultdict(int)
        units = defaultdict(dict)
        def hitkey(x):
            return group(x), x["metric"], x["expert"], x["outcome"], x["ref"]
        for key, t in self.points.items():
            for x in t["s2_hits"]:
                units[hitkey(x)][key] = x
        for r in sums("s2_hits", "group level metric expert outcome ref", "n benefit harm gain"):
            completed[group(r), r["expert"], r["metric"], r["ref"]] += r["n"]
            self.check("s2_hits", (r["benefit"]-r["harm"]-r["gain"])/max(1, r["n"]), 1e-10, group(r), r["metric"])
            estimate = stability(units[hitkey(r)], self.dates, "gain")
            self.add("s2_hits", dict(**r, N=self.size, gain_net=r["gain"]/self.size, pooled=ratio(r["gain"], r["n"]),
                                     **estimate))
        for (g, e, k, ref), count in completed.items():
            need(count == self.strong[g, "S1", e, k], (g, e, k, ref))
        fields = "n "+" ".join(f"{m}_{k}_{z}" for m in ("expert","S2") for k in METRICS for z in ("gain","harm","benefit"))
        by_class = sums("transition", "cls expert metric state", fields)
        for r in by_class + [dict(cls="all", **r) for r in aggregate(by_class, "expert metric state", fields)]:
            for model in ("expert", "S2"):
                for metric in METRICS:
                    field = model+"_"+metric
                    self.check("transition_effect", (r[field+"_benefit"]-r[field+"_harm"]-r[field+"_gain"]) /
                               max(1, r["n"]), 1e-10, r["cls"], r["expert"], r["state"], field)
                    r[field+"_net"] = r[field+"_gain"]/self.size
            self.add("transition", dict(**r, N=self.size))
        for g in G[:5]:
            for e in range(4):
                for k in METRICS:
                    chosen = [r for r in self.out["transition"] if r["expert"]==e and r["metric"]==k and
                              r["cls"]==("all" if g==ALL else g[1])]
                    for family, state in (("Joint","lost"),("S1","added")):
                        need(sum(r["n"] for r in chosen if r["state"] in ("retained", state)) ==
                             self.strong[g, family, e, k], (g, family, e, k))
        for r in sums("migration", "group level axis", " ".join(f"n{i}{j}" for i in range(3) for j in range(3))):
            self.add("migration", r)

    def intervention(self):
        reference = {(group(r),r["role"],r["action"],int(r["expert"])):r for r in self.rows("interventions")
                     if group(r) in G[:6]}
        for scope, entries in (("allowed", self.interventions), ("lt01", self.low)):
            for key, records in sorted(entries.items()):
                g, role, action, e = key
                result = effects(records, self.dates, self.size, self.qc, [self.f, self.split, scope, *key],
                                 "opportunities" if scope == "allowed" else "n")
                if scope == "allowed":
                    r = reference[key]
                    need(result["n"] == float(r["opportunities"]), key)
                    result.update(**pick(r, "roads windows"))
                    for k in METRICS:
                        self.check("intervention", result[k+"_net"]-float(r[k+"_network_gain"]), 1e-10, *key, k)
                elif key in reference:
                    need(result["n"] == float(reference[key]["lt01"]), key)
                self.add("interventions", dict(**label(g), role=role, action=action, expert=e, scope=scope, **result))

    def quantiles_roads(self):
        cls = self.src.network[self.f]["cls"]
        roads = defaultdict(list)
        quant = {}
        if self.ev:
            for s in self.seeds:
                data = {}
                for d in self.dates:
                    with np.load(self.work/d/"arrays.npz", allow_pickle=False) as a:
                        roads[d].append(a[f"{s}_road"])
                        for suffix, roles in (("w", ROUTES), ("diff", FAMILIES)):
                            for model in roles:
                                data[model, suffix, d] = a[f"{s}_{model}_{suffix}"]
                for model, suffix in dict.fromkeys((m, k) for m, k, _ in data):
                    pooled = defaultdict(list)
                    for c in range(4):
                        z = np.concatenate([data[model, suffix, d][:, cls == c] for d in self.dates], 0)
                        ids = tuple(e for e in range(4) if c != e)
                        keys = ids if suffix == "w" else tuple(combinations(ids, 2))
                        for j, e in enumerate(keys):
                            x = z[..., j].ravel()
                            quant[s, model, ("cls", c), e] = distribution(x)
                            pooled[e].append(x)
                    for e, items in pooled.items():
                        quant[s, model, ALL, e] = distribution(np.concatenate(items))
            self.roads(roads)
        for r in self.rows("pairs_seeds"):
            g, s, fam = group(r), int(r["seed"]), r["family"]
            if g not in G[:5]:
                continue
            a, b = int(r["left"]), int(r["right"])
            n = int(float(r["opportunities"]))
            v = pick(r, "x z xx zz xz opposite I_left I_right I_tie J_left J_right J_tie")
            need(v["I_left"]+v["I_right"]+v["I_tie"] == v["J_left"]+v["J_right"]+v["J_tie"] == n, r)
            cov = v["xz"]-v["x"]*v["z"]/n
            scale = math.sqrt(max(0., v["xx"]-v["x"]**2/n)*max(0., v["zz"]-v["z"]**2/n))
            corr = ratio(cov, scale)
            dist = quant.get((s, fam, g, (a,b)), dict(mean=num(r,"mean_difference"), tiny=num(r,"tiny"), n=n))
            need(dist["n"] == n, r)
            self.add("pairs", dict(**label(g), seed=s, family=fam, left=a, right=b, **v, **dist,
                     correlation=corr, corr_n=n if corr is not None else 0, tiny_rate=dist["tiny"]/n,
                     opposite_rate=v["opposite"]/n, **{k+"_rate":v[k]/n for k in ("I_left","I_right","J_left","J_right")}))
        interventions = {(group(r), int(r["seed"]), r["role"], int(r["expert"])): r
                         for r in self.rows("interventions_seeds") if group(r) in G[:5] and r["action"] == "single"}
        uses = defaultdict(list)
        for r in self.rows("utilization_seeds"):
            if group(r) in G[:5] and not int(r["missing"]):
                uses[group(r), int(r["seed"]), r["role"]].append(r)
        for (g, seed, role), cells in uses.items():
            mean = np.array([float(r["mean_weight"]) for r in cells])
            bound = self.bounds[g, role, seed]
            entropy = -np.dot(mean, np.log(mean.clip(min=1e-38))) if g != ALL else None
            if g != ALL:
                self.check("class_mass", mean.sum()-1, 1e-6, g, seed, role)
            for r in cells:
                e = int(r["expert"])
                n = int(float(r["opportunities"]))
                it = interventions[g, seed, role, e]
                dist = quant.get((seed, role, g, e), {})
                if self.ev:
                    need(n == dist["n"], (g, seed, role, e))
                    self.check("route_mean", float(r["mean_weight"])-dist["mean"], 1e-10, g, seed, role, e)
                self.add("routing", dict(**label(g), seed=seed, role=role, expert=e, n=n,
                         weight=num(r, "mean_weight"), top1=num(r, "mean_top1"),
                         **pick(r,"ties group_ties"), **pick(it,"lt01 gt95 gt99 mean_max_weight"),
                         **pick(bound,"mean_entropy mean_effective"), group_entropy=entropy,
                         **{k:dist.get(k) for k in ("p05","p50","p95")}))
        for r in self.rows("interventions"):
            if group(r) in self.g and r["action"] == "rule":
                key = group(r), r["role"]
                matches = [q for t in self.points.values() for q in t["rule"] if (group(q),q["role"]) == key]
                if self.ev:
                    self.check("rule_agreement", sum(x["votes"] for x in matches)-float(r["top1"]), 1e-6, *key)
                self.add("rule", dict(**label(group(r)), role=r["role"], n=num(r, "n"),
                                      unique=sum(q["unique"] for q in matches) if self.ev else None,
                                      votes=num(r, "top1"), agreement=num(r, "mean_top1")))

    def roads(self, roads):
        net = self.src.network[self.f]
        columns = self.points[42, self.dates[0]]["columns"]
        need(all(v["columns"] == columns for v in self.points.values()), self.f)
        n = self.size//1406
        daily = dict(zip(columns, np.stack([np.sum(roads[d], axis=0) for d in self.dates], 1)))
        mean = {k:x.sum(0)/n for k, x in daily.items()}
        mean["missed"] = mean["S2"]-mean["I_mix"]
        for k in ("upper", "weight", "under"):
            mean[k] = daily[k].sum(0)
        for ref in ("Joint", "S2_schedule", "E"):
            if ref not in mean:
                continue
            gain = mean[ref]-mean["S2"]
            mean[ref+"_gain"] = gain
            mean[ref+"_better_days"] = (daily[ref]>daily["S2"]).sum(0)
            expected = sum(x["I_gain"] for x in self.pairs[ALL, ("S2", ref)].values())/self.size
            self.check("road_gain", gain.mean()-expected, MEAN, ref)
            r = dict(ref=ref, n=len(gain), better=int((gain>0).sum()), share=np.mean(gain>0), gain=gain.mean())
            for sign, name in ((1,"benefit"),(-1,"harm")):
                a = np.sort(np.maximum(sign*gain, 0))[::-1]
                r[name+"_net"] = a.mean()
                for top in (1, 10, 100):
                    r[name+f"_top{top}"] = ratio(a[:top].sum(), a.sum())
            self.add("road_summary", r)
        for i, road in enumerate(net["road_id"]):
            self.add("road", dict(road_id=str(road), n=n, cls=net["cls"][i], decile=net["decile"][i],
                                  zero_ratio=net["zero_ratio"][i], eligible="|".join(map(str, net["eligible"][i])),
                                  **{k:z[i] for k, z in mean.items()}))

    def changes(self):
        keys = "axis left_seed right_seed cls role metric subset"
        fields = ("n L1 ties unique switches best_ties best_switches observation_change comparable any_ties "
                  "simultaneous_switch to_new_best both_correct both_correct_comparable previous_weight_gain "
                  "switch_gain simultaneous_gain to_new_best_gain both_correct_gain")
        items = []
        for r in self.rows("changes"):
            item = dict(axis=r["axis"], cls=int(r["cls"]), role=r["role"], metric=r["metric"], subset=r["subset"],
                        left_seed=int(r["seed"] or r["left"]), right_seed=int(r["seed"] or r["right"]), **pick(r,fields))
            need(item["both_correct"] <= item["to_new_best"] <= item["simultaneous_switch"] <= item["comparable"]
                 and item["any_ties"]+item["comparable"] == item["n"]
                 and item["unique"]+item["ties"] == item["n"], item)
            items.append(item)
        rows = aggregate(items, keys, fields)
        def unit(r):
            return tuple(r[x] for x in keys.split())
        denom = {unit(r):r["follow_n"] for r in aggregate((r for t in self.points.values() for r in t["follow"]),
                                                         keys, "follow_n")}
        if self.ev:
            need(denom.keys() == {unit(r) for r in rows}, "switch axes")
        for r in rows:
            if self.ev:
                r["follow_n"] = denom[unit(r)]
            elif r["ties"] == 0 or r["best_switches"] == 0:
                r["follow_n"] = r["best_switches"]
            if "follow_n" in r:
                need(r["simultaneous_switch"] <= r["follow_n"] <= min(r["best_switches"], r["comparable"])
                     and r["best_switches"]-r["follow_n"] <= r["ties"], r)
        overall = aggregate(rows, keys.replace(" cls",""), fields+" follow_n")
        for r in overall:
            r["cls"] = "all"
            if not self.ev and r["ties"] and r["best_switches"]:
                r.pop("follow_n", None)
        ratios = dict(L1="n", observation_change="n", switches="unique", best_switches="best_unique",
                      simultaneous_switch="comparable", to_new_best="follow_n", simultaneous="follow_n",
                      both_correct="simultaneous_switch", both_correct_comparable="comparable",
                      previous_weight_gain="n", switch_gain="switches", simultaneous_gain="simultaneous_switch",
                      to_new_best_gain="to_new_best", both_correct_gain="both_correct")
        units = defaultdict(list)
        for r in rows+overall:
            r["best_unique"] = r["n"]-r["best_ties"]
            for k, den in ratios.items():
                field = "simultaneous_switch" if k == "simultaneous" else k
                if field in r and den in r:
                    r["rate_"+k] = ratio(r[field], r[den])
            self.add("changes", r)
            units[r["axis"],r["cls"],r["role"],r["metric"],r["subset"]].append(r)
        for key, records in units.items():
            row = dict(zip("axis cls role metric subset".split(), key))
            pairs = set(combinations(self.seeds, 2)) if key[0]=="seed" else {(s,s) for s in self.seeds}
            need({(r["left_seed"], r["right_seed"]) for r in records} == pairs, key)
            for k in ratios:
                v = stats([r.get("rate_"+k) for r in records])
                row.update({k+"_"+z:v[z] for z in ("mean","sd")})
                row[k+"_units"] = v["seeds"]
            self.add("changes_mean", row)

    def cases(self):
        for name in CASE_NAMES:
            rows = [r for item in self.points.values() for r in item["cases"] if r["case"] == name]
            if not rows:
                self.add("cases", dict(case=name, example="missing"))
                continue
            seen = set()
            for kind in ("extreme", "typical"):
                options = [r for r in rows if r["example"] == kind]
                values = sorted(r["score"] for r in options)
                score = values[-1] if kind == "extreme" else values[(len(values)-1)//2]
                def index(r):
                    return r["date"], r["seed"], r["sample_index"], r["road"]
                row = min((r for r in options if r["score"] == score), key=index)
                if index(row) not in seen:
                    self.add("cases", row)
                    seen.add(index(row))

    def run(self):
        self.daily()
        self.main()
        self.paired_tables()
        self.decompose()
        self.directions()
        self.events()
        self.experts()
        self.hits()
        if self.ev:
            self.intervention()
            self.cases()
        self.quantiles_roads()
        self.changes()
        return self.out, self.qc.items, self.truth


def distribution(x):
    a, b, c = np.quantile(x, [.05, .5, .95])
    return dict(n=x.size, mean=x.mean(dtype=float), p05=a, p50=b, p95=c, tiny=int((x < 1e-5).sum()))


def panel(src, f):
    out = defaultdict(list)
    def frame(key):
        return pd.DataFrame(src.rows(f"{f}/panel/{key}.csv"))
    def emit(name, df):
        for r in df.to_dict("records"):
            out[name].append(dict(frequency=f, **{k:v for k,v in r.items() if pd.notna(v)}))
    fixed = frame("windows")
    need(len(fixed) == 120 and not fixed.duplicated(["split","sample_index"]).any(), f)
    snapshots = ["init"]+[f"step_{2**i:03}" for i in range(9)]+[f"epoch_{i:03}" for i in range(1, 101)]
    for role in ("Joint", "S1", "R", "S2"):
        w = src.frozen["winners"][f][role]
        history = frame(role+"/history")
        need(history.epoch.astype(int).tolist() == list(range(100)), (f,role))
        for no, r in enumerate(history.to_dict("records"),1):
            out["trajectory"].append(dict(frequency=f, role=role, epoch=no, main=int(no == w["main"]["epoch"]),
                loss=int(no == w["loss"]["epoch"]), second=int(no == 2), last=int(no == 100),
                train_I=num(r,"train_inflow_mae_online"),
                train_J=num(r,"train_total_loss") if r.get("train_total_loss") else num(r,"train_loss"),
                validation_I=num(r,"selection_value"), validation_J=num(r,"val_objective_loss"),
                **pick(r,"learning_rate grad_norm_max")))
        if role != "Joint":
            epochs = frame(role+"/epochs").astype(float)
            need(epochs.epoch.tolist() == list(range(1,101)), (f, role))
            for r, z in zip(out["trajectory"][-100:], epochs.to_dict("records")):
                r.update(train_I=z["I"], train_J=z["J"])
                for k in METRICS:
                    need(abs(r["validation_"+k]-z["validation_"+k]) <= MEAN, r)
                out["updates"].append(dict(frequency=f, role=role, epoch=r["epoch"],
                    **{k:v for k,v in z.items() if k.startswith(("gradient_", "postclip_", "change_"))}))
        online = frame(role+"/online").astype(float)
        need(len(online) == 1200, (f,role,"online"))
        emit("online", online.assign(role=role))
        curve = frame(role+"/curve")
        keys = ["split", "snapshot", "cls"]
        curve[["cls","expert"]] = curve[["cls","expert"]].astype(int)
        for k in ("I","J","spread","reference_J"):
            curve[k] = pd.to_numeric(curve[k])
        per_window = keys+["sample_index"]
        need(len(curve) == len(fixed)*110*12 and set(curve.snapshot) == set(snapshots)
             and not curve.duplicated(per_window+["expert"]).any() and (curve.cls != curve.expert).all(), (f, role))
        ref = curve.drop_duplicates(per_window)
        need(len(ref)*3 == len(curve), (f, role, "panel"))
        context = ref.groupby(keys, sort=False).agg(windows=("spread","size"), spread=("spread","mean"),
                                                   reference_J=("reference_J","mean")).reset_index()
        cand = curve.groupby(keys+["expert"], sort=False)[["I","J"]].mean().reset_index()
        need((context.windows == context.split.map({"train":100,"validation":20})).all(), f)
        if role != "S1":
            router = frame(role+"/routing")
            for k in router.columns.difference(["split","snapshot"]):
                router[k] = pd.to_numeric(router[k])
            # Each context has three distinct votes but only one entropy and maximum.
            common = ["max_weight","entropy","effective","group_entropy","group_tie"]
            need(len(router) == len(cand), (f, role))
            context = context.merge(router.drop_duplicates(keys)[keys+common], on=keys, validate="1:1")
            cand = cand.merge(router[keys+["expert","weight","top1","tie"]], on=keys+["expert"], validate="1:1")
            dom = frame(role+"/dominance")
            need(len(dom) == 800, (f, role, "dominance"))
            fields = ("split cls epoch_no weight_leaders leading_weight top1_leaders top1 weight_dominant "
                      "weight_90 weight_95 weight_99 dominant top1_90 top1_95 top1_99").split()
            dom = dom[fields].astype({"cls":float})
            emit("dominance", dom.assign(role=role))
        need(len(context) == 880 and len(cand) == 2640, (f,role))
        emit("curve", cand.assign(role=role))
        emit("panel", context.assign(role=role))
    grad = frame("gradient")
    grad["l2"] = pd.to_numeric(grad.l2)
    for (epoch, c, branch), group_df in grad.groupby(["epoch","cls","group"]):
        if branch in ("T","S","projection"):
            continue
        masked = branch in ("F"+c, "head"+c)
        need(len(group_df)==100 and (group_df.status=="masked").eq(masked).all()
             and group_df.status.isin(["ok","zero","masked"]).all(), (f, epoch, c, branch))
        out["gradients"].append(dict(frequency=f, epoch=int(epoch), cls=int(c), branch=branch, masked=int(masked),
            windows=len(group_df), zero=int((group_df.status=="zero").sum()), valid=0 if masked else len(group_df),
            mean=None if masked else group_df.l2.mean(), sd=None if masked else group_df.l2.std()))
    for (epoch, block), z in frame("conflict").groupby(["epoch","group"]):
        need(len(z)==100 and int(epoch) in (1,5,20,50,100), (f, epoch, block))
        valid = z[z.valid=="1"].cosine.astype(float)
        negative = int((valid<0).sum())
        out["conflict"].append(dict(frequency=f, epoch=int(epoch), block=block, windows=len(z), valid=len(valid),
            mean=valid.mean() if len(valid) else None, negative=negative, fraction=ratio(negative, len(valid))))
    need(len(out["gradients"])==160 and len(out["conflict"])==15, f)
    return out
