"""Paired estimates, leaving sampling-seed and date as distinct axes."""
from collections import defaultdict

import numpy as np

from .common import PROTOCOL, SEEDS, arrays, read, require, rows, table, write


def weighted(records, key):
    valid = [r for r in records if r.get(key) not in ("", None)]
    if valid:
        return sum(float(r[key])*int(r["n"]) for r in valid)/sum(int(r["n"]) for r in valid)


def paired(records, key):
    seeds, dates = defaultdict(list), defaultdict(list)
    for r in records:
        seeds[r["seed"]].append(r)
        dates[r["date"]].append(r)
    means = [weighted(v, key) for v in seeds.values()]
    result = dict(mean=np.mean(means), sd=np.std(means, ddof=1) if len(means)>1 else None,
                  seeds=len(means), improved_seeds=sum(x > 0 for x in means),
                  dates=len(dates), improved_days=sum(weighted(v, key) > 0 for v in dates.values()))
    if len(dates) > 1:
        loo = []
        for day in dates:
            remaining = [weighted([r for r in v if r["date"] != day], key) for v in seeds.values()]
            if all(x is not None for x in remaining):
                loo.append(np.mean(remaining))
        if loo:
            result.update(drop_min=min(loo), drop_max=max(loo), reversal=any(x*result["mean"] < 0 for x in loo))
    return result


def verify_seeds(directory, out, role, split):
    base = out / role / split
    seeds = [42] if split == "train" else SEEDS
    qc = [read(base / str(seed) / "replay.json") for seed in seeds]
    require(all(q["dates"] == qc[0]["dates"] and q["windows"] == qc[0]["windows"] for q in qc), base)
    expected_dates = read(directory/"resolved_config.json")["road_class_identity"]
    require(sorted(qc[0]["dates"]) == sorted(expected_dates["train_dates" if split == "train"
            else split+"_dates_excluded"]), f"split manifest mismatch at {base}")
    for seed, q in zip(seeds, qc):
        dims = [read(base / str(seed) / day / "day.json") for day in q["dates"]]
        offset = 0
        for day, dim in zip(q["dates"], dims):
            require(dim["first"] == offset and dim["last"]+1 == offset+dim["windows"], (base, day))
            if role == "main" and split != "train":
                parts = sorted((base / str(seed) / day).glob("points_*.npz"))
                indices = []
                for part in parts:
                    with np.load(part, allow_pickle=False) as block:
                        samples = block["sample"]
                        require(block["w"].shape == (len(samples), 1406, 3), part)
                        indices.extend(samples.tolist())
                require(indices == list(range(offset, dim["last"]+1)), (base, day, seed))
            offset += dim["windows"]
        require(offset == q["windows"], base)
    if split != "train":
        root = directory if role == "main" else directory / "by_loss"
        formal = read(root / f"{split}_sampling_metrics.json")
        delta = {key: abs(np.mean([q["metrics"][key] for q in qc])-formal["mean"][key])
                 for key in qc[0]["metrics"]}
        require(max(delta.values()) <= PROTOCOL["metric_atol"], (base, delta))
        write(base / "mean_qc.json", delta)
    return seeds, qc[0]["dates"], all(q["E"] for q in qc)


def support(records):
    roads, windows = 0, defaultdict(int)
    for r in records:
        roads |= int(r["road_bits"], 16)
        windows[r["date"]] |= int(r["window_bits"], 16)
    return dict(roads=roads.bit_count(), windows=sum(v.bit_count() for v in windows.values()),
                missing=sum(int(r["missing"]) for r in records),
                abs_sum=sum(float(r["abs_sum"]) for r in records),
                signed_sum=sum(float(r["signed_sum"]) for r in records))


def compare(directory, out, role, split):
    base = out / role / split
    seeds, days, has_e = verify_seeds(directory, out, role, split)
    metrics, experts, common = defaultdict(list), defaultdict(list), defaultdict(list)
    for seed in seeds:
        for day in days:
            folder = base / str(seed) / day
            rest = read(folder / "day.json")["rest"]
            def records(name):
                for r in rows(folder / f"{name}.csv"):
                    r.update(seed=seed, date=day)
                    yield r
            for r in records("metrics"):
                if r["scheme"] == "E" and not has_e:
                    continue
                metrics[r["group"], r["level"], r["scheme"]].append(r)
                if r["group"] in ("all", "cls"):
                    metrics[r["group"]+"_rest", int(r["level"])*10+rest, r["scheme"]].append(r)
            for r in records("experts"):
                experts[r["group"], int(r["level"]), int(r["expert"])].append(r)
                if r["group"] == "cls":
                    experts["all", 0, int(r["expert"])].append(r)
                    experts["cls_rest", int(r["level"])*10+rest, int(r["expert"])].append(r)
            if role == "main":
                for r in records("common"):
                    if r["group"] == "cls":
                        common[r["level"], r["stage"], r["kind"]].append(r)
    totals, individual, daily = [], [], []
    for (group, level, scheme), data in metrics.items():
        key = dict(group=group, level=level, scheme=scheme)
        fields = ["I", "learned_I_gain", "J", "learned_J_gain", "raw_I", "bias", "equal_I_gain"]
        for seed in seeds:
            subset = [r for r in data if r["seed"] == seed]
            if subset:
                individual.append(dict(**key, seed=seed, n=sum(int(r["n"]) for r in subset), **support(subset),
                                       dates=len({r["date"] for r in subset}),
                                       **{k: weighted(subset, k) for k in fields}))
        summary = dict(**key, n=sum(int(r["n"]) for r in data), **support(data), **paired(data, "learned_I_gain"))
        for name in ("learned_I_gain", "learned_J_gain"):
            for suffix in ("_benefit", "_harm", "_net"):
                field = name+suffix
                if data[0].get(field):
                    summary[field] = sum(float(r[field]) for r in data)
        for field in fields:
            values = [weighted([r for r in data if r["seed"] == s], field) for s in seeds]
            if all(v is not None for v in values):
                summary[field] = np.mean(values)
        totals.append(summary)
        if group == "all":
            for day in days:
                subset = [r for r in data if r["date"] == day]
                daily.append(dict(date=day, scheme=scheme, n=sum(int(r["n"]) for r in subset),
                                  **{k: weighted(subset, k) for k in fields}))
    table(base / "paired.csv", totals)
    table(base / "seeds.csv", individual)
    table(base / "daily.csv", daily)
    summary = []
    for (group, level, e), data in experts.items():
        n = sum(int(r["n"]) for r in data)
        mass = sum(float(r["M"]) for r in data)
        square = sum(float(r["sum2"]) for r in data)
        row = dict(group=group, level=level, expert=e, n=n, M=mass, R=3*mass/n, **support(data),
                   dates=len({r["date"] for r in data}), I=weighted(data,"I"), J=weighted(data,"J"),
                   ESS=mass**2/square if square else None, ESS_fraction=mass**2/(n*square) if square else None)
        for key in ("single_mae", "single_bias", "single_I", "single_J", "remove_I", "remove_J",
                    "boost10_I", "boost10_J", "boost25_I", "boost25_J", "lt05", "top1", "DI", "DJ", "SI", "SJ",
                    "DI_negative", "DJ_negative", "SI_abs", "SJ_abs"):
            row[key] = weighted(data, key)
            if key.startswith(("boost", "remove")) and key.endswith(("_I", "_J")):
                row.update({key+"_"+k: v for k, v in paired(data, key).items()})
        if "sign_n" in data[0]:
            count = sum(int(r["sign_n"]) for r in data)
            row["sign_n"] = count
            row["conflict"] = (sum(float(r["conflict"] or 0)*int(r["sign_n"]) for r in data)/count
                               if count else None)
        summary.append(row)
    table(base / "intervention.csv", summary)
    if split == "train":
        fixed = {}
        for c in range(4):
            options = sorted((r for r in summary if r["group"] == "cls" and r["level"] == c), key=lambda r:r["expert"])
            fixed[str(c)] = int(np.argmin([r["single_mae"] for r in options]))
        write(out / "fixed.json", fixed)
    if common:
        table(base / "bias.csv", (dict(cls=c, stage=h, kind=k, n=sum(int(r["n"]) for r in v),
              total=sum(int(r["total"]) for r in v), fraction=sum(int(r["n"]) for r in v)/sum(int(r["total"]) for r in v),
              abs_sum=sum(float(r["abs_sum"]) for r in v)) for (c,h,k), v in common.items()))
    if role == "main" and split != "train":
        stability(base, days)
    return dict(seeds=seeds, days=days, E=has_e, points=sum(r["n"] for r in totals
                if r["group"] == "all" and r["scheme"] == "learned"))


def stability(base, days):
    net = arrays(base.parents[1] / "network.npz")
    moments, daily = defaultdict(list), []
    for day in days:
        rest = read(base / "42" / day / "day.json")["rest"]
        records = []
        for path in sorted((base / "42" / day).glob("points_*.npz")):
            seed_data = []
            for seed in SEEDS:
                with np.load(base / str(seed) / day / path.name, allow_pickle=False) as z:
                    seed_data.append({k:z[k] for k in ("sample", "slot", "w", "obs", "learned", "schedule", "y")})
            item = seed_data[0]
            require(all(np.array_equal(r[k], item[k]) for r in seed_data for k in ("sample", "slot", "y")), path)
            w = np.stack([r["w"] for r in seed_data]).astype("d")
            obs = np.stack([r["obs"] for r in seed_data])
            delta = np.stack([abs(r["schedule"]-r["y"])-abs(r["learned"]-r["y"]) for r in seed_data])
            avg, sd = w.mean(0), w.std(0, ddof=1)
            np.savez_compressed(base / f"stability_{day}_{path.name}", sample=item["sample"],
                                slot=item["slot"], mean=avg, sd=sd)
            records.append((item["slot"], avg, sd, obs.mean(0), delta.mean(0)))
        slots, avg, sd, obs, delta = [np.concatenate(a) for a in zip(*records)]
        for hour in np.unique(slots//12):
            sel = slots//12 == hour
            for cls in range(4):
                mask = net["cls"] == cls
                for j, e in enumerate(net["eligible"][mask][0]):
                    values = avg[sel][:, mask, j].mean(0)
                    key = (rest, hour, cls, e)
                    moments[key].append(values)
                    daily.append(dict(date=day, rest=rest, hour=hour, cls=cls, expert=e, roads=len(values),
                                      windows=sel.sum(), weight=values.mean(), road_sd=values.std(ddof=1),
                                      seed_sd=sd[sel][:, mask, j].mean(), obs=obs[sel][:, mask, 0].mean(),
                                      count=obs[sel][:, mask, 1].mean(), dynamic_gain=delta[sel][:, mask].mean()))
    table(base / "stability.csv", daily)
    table(base / "between_days.csv", (dict(rest=r, hour=h, cls=c, expert=e, dates=len(v), roads=len(v[0]),
          day_sd=np.std(v, axis=0, ddof=1).mean() if len(v)>1 else None) for (r,h,c,e), v in moments.items()))
