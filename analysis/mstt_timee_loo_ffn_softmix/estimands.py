"""One estimator for intervention gains and their day/seed diagnostics."""
from collections import defaultdict
from math import fsum
from statistics import stdev

from .common import require, table

ACTIONS = ("remove", "boost10", "boost25")
GAINS = tuple(action+"_"+target for action in ACTIONS for target in ("I", "J"))


def average(values):
    return fsum(values)/len(values) if values else None


def weighted(records, key):
    valid = [r for r in records if r.get(key) not in ("", None)]
    if valid:
        return fsum(float(r[key])*int(r["n"]) for r in valid)/sum(int(r["n"]) for r in valid)


def split_by(records, axis):
    groups = defaultdict(list)
    for r in records:
        groups[r[axis]].append(r)
    return groups


def point_estimate(data, field):
    """Combine disjoint cells within one seed from the unrounded gain sums."""
    if data:
        return fsum(float(r[field+"_net"]) for r in data)/sum(int(r["n"]) for r in data)


def estimates(records, fields, seeds):
    groups = split_by(records, "seed")
    values = {}
    for seed in seeds:
        data = groups[seed]
        values[seed] = dict(n=sum(int(r["n"]) for r in data),
                            **{k:point_estimate(data, k) for k in fields})
    valid = [s for s in seeds if values[s]["n"]]
    result = dict(expected_seeds=len(seeds), seeds=len(valid), partial=len(valid) != len(seeds),
                  missing_seeds=",".join(str(s) for s in seeds if s not in valid),
                  n=sum(row["n"] for row in values.values()))
    for field in fields:
        x = [values[s][field] for s in valid]
        result[field] = average(x)
        result[field+"_sd"] = stdev(x) if len(x)>1 else None
        result[field+"_improved_seeds"] = sum(v > 0 for v in x)
    return result, values


def paired(records, fields, seeds, days):
    result, seed_rows = estimates(records, fields, seeds)
    groups = split_by(records, "date")
    daily, details = {}, []
    for day in days:
        subset = groups[day]
        summary, by_seed = estimates(subset, fields, seeds)
        details.extend(dict(date=day, seed=s, **r) for s,r in by_seed.items())
        if not summary["n"]:
            continue
        kept, _ = estimates([r for r in records if r["date"] != day], fields, seeds)
        comparable = kept["seeds"] == result["seeds"]
        summary.update(drop_comparable=comparable, drop_missing_seeds=kept["missing_seeds"])
        for k in fields:
            summary[k+"_drop"] = kept[k] if comparable else None
        daily[day] = summary
    result.update(dates=len(daily), comparable=sum(r["drop_comparable"] for r in daily.values()),
                  partial_dates=",".join(d for d,r in daily.items() if r["partial"]),
                  incomparable_dates=",".join(d for d,r in daily.items() if not r["drop_comparable"]))
    for k in fields:
        loo = [r[k+"_drop"] for r in daily.values() if r["drop_comparable"]]
        reversed_sign = any(x*result[k] < 0 for x in loo)
        complete = loo and len(loo) == len(daily)
        result[k+"_improved_days"] = sum(r[k] > 0 for r in daily.values())
        result[k+"_drop_min"] = min(loo, default=None)
        result[k+"_drop_max"] = max(loo, default=None)
        result[k+"_reversal"] = True if reversed_sign else False if complete else None
    return result, seed_rows, daily, details


def sensitivity(data):
    if not data or not data[0].get("sign_n"):
        return {}
    def total(k):
        return sum(int(r[k]) for r in data)
    seed_groups = split_by(data, "seed")
    result = dict(sign_n=total("sign_n"), conflict_n=total("conflict_n"),
                  both_weak_favorable_n=total("both_weak_favorable_n"))
    result["conflict"] = result["conflict_n"]/result["sign_n"] if result["sign_n"] else None
    for action in ("boost10", "boost25"):
        field = action+"_weak_joint_n"
        result[field] = total(field)
        result[action+"_weak_dates"] = ",".join(sorted({r["date"] for r in data if int(r[field])}))
    for target in ("I","J"):
        for name in ("D","S"):
            key = name+target
            result[key+"_defined"] = total(key+"_defined")
            for suffix in ("", "_abs", "_near", "_negative"):
                field = key+suffix
                result[field] = average([weighted(v,field) for v in seed_groups.values()])
        favorable = total(target+"_favorable_n")
        weak = total(target+"_weak_favorable_n")
        result[target+"_favorable_n"] = favorable
        result[target+"_weak_favorable_n"] = weak
        result[target+"_weak_given_favorable"] = weak/favorable if favorable else None
        signal = fsum(float(r[target+"_S_abs_favorable_sum"]) for r in data)
        result[target+"_S_abs_given_favorable"] = signal/favorable if favorable else None
    return result


def intervention_tables(base, experts, seeds, days):
    # A missing low-weight cell must remain visible for every allowed class/expert.
    for c in range(4):
        for e in range(4):
            if c != e:
                experts.setdefault(("low", c, e), [])
    totals, per_seed, per_day, details = [], [], [], []
    for (group, level, expert), data in sorted(experts.items()):
        key = dict(group=group, level=level, expert=expert)
        stats, seed_rows, daily, values = paired(data, GAINS, seeds, days)
        n = stats["n"]
        mass = fsum(float(r["M"]) for r in data)
        square = fsum(float(r["sum2"]) for r in data)
        row = dict(**key, **stats, M=mass, R=3*mass/n if n else None,
                   ESS=mass**2/square if square else None, ESS_fraction=mass**2/(n*square) if square else None,
                   **sensitivity(data))
        row.update(support(data))
        by_seed = split_by(data, "seed")
        for field in ("I","J","single_mae","single_bias","single_I","single_J","lt05","top1"):
            row[field] = average([weighted(v,field) for v in by_seed.values()])
        for field in GAINS:
            for suffix in ("_benefit","_harm","_net"):
                row["pooled_"+field+suffix] = fsum(float(r[field+suffix]) for r in data)
        for action in ACTIONS:
            joint = []
            for date, day in daily.items():
                good = day[action+"_I"] > 0 and day[action+"_J"] > 0
                day[action+"_joint"] = good
                if good:
                    joint.append(date)
            row[action+"_joint_days"] = len(joint)
            row[action+"_joint_dates"] = ",".join(joint)
            row[action+"_counter_dates"] = ",".join(d for d in daily if d not in joint)
        totals.append(row)
        per_seed.extend(dict(**key, seed=s, **r) for s,r in seed_rows.items())
        per_day.extend(dict(**key, date=day, **r) for day,r in daily.items())
        details.extend(dict(**key, **r) for r in values)
    table(base/"intervention.csv", totals)
    table(base/"intervention_seeds.csv", per_seed)
    table(base/"intervention_daily.csv", per_day)
    table(base/"intervention_day_seed.csv", details)
    return totals


def support(records):
    roads, windows = 0, defaultdict(int)
    for r in records:
        roads |= int(r["road_bits"], 16)
        windows[r["date"]] |= int(r["window_bits"], 16)
    return dict(roads=roads.bit_count(), windows=sum(v.bit_count() for v in windows.values()),
                missing=sum(int(r["missing"]) for r in records),
                abs_sum=fsum(float(r["abs_sum"]) for r in records),
                signed_sum=fsum(float(r["signed_sum"]) for r in records))


def bias_table(base, common):
    result = []
    for (group, level, stage), tags in sorted(common.items()):
        partition = ("under", "over", "inside")
        total = sum(int(r["total"]) for r in tags["under"])
        count = {k:sum(int(r["n"]) for r in v) for k,v in tags.items()}
        require(sum(count[k] for k in partition) == total, (group,level,stage))
        sums = {k:fsum(float(r["abs_sum"]) for r in v) for k,v in tags.items()}
        denominator = fsum(sums[k] for k in partition)
        for kind, records in tags.items():
            n = count[kind]
            signed = fsum(float(r["signed_sum"]) for r in records)
            result.append(dict(group=group, level=level, cls=level if group=="cls" else None,
                               stage=stage, kind=kind, partition=kind in partition,
                               total=total, n=n, fraction=n/total, abs_sum=sums[kind], signed_sum=signed,
                               mae=sums[kind]/n if n else None, bias=signed/n if n else None,
                               total_abs=denominator, error_share=sums[kind]/denominator if denominator else None))
    table(base/"bias.csv", result)
