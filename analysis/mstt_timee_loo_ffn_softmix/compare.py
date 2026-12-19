"""Paired estimates, leaving sampling-seed and date as distinct axes."""
from collections import defaultdict

import numpy as np

from .common import PROTOCOL, SEEDS, arrays, read, require, rows, table, write
from .estimands import bias_table, intervention_tables, paired, support, weighted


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


def compare(directory, out, role, split):
    base = out / role / split
    seeds, days, has_e = verify_seeds(directory, out, role, split)
    metrics, experts = defaultdict(list), defaultdict(list)
    common = defaultdict(lambda: defaultdict(list))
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
                if r["group"] == "weight":
                    cls, index = divmod(int(r["level"]), 100)
                    if index < 3:
                        experts["low", cls, int(r["expert"])].append(r)
                if r["group"] == "cls":
                    experts["all", 0, int(r["expert"])].append(r)
                    experts["cls_rest", int(r["level"])*10+rest, int(r["expert"])].append(r)
            if role == "main":
                for r in records("common"):
                    if r["group"] == "cls":
                        common["cls", int(r["level"]), r["stage"]][r["kind"]].append(r)
                        common["all", 0, r["stage"]][r["kind"]].append(r)
                    elif r["group"] == "cls_zero_bin":
                        common["zero_bin", int(r["level"])%100, r["stage"]][r["kind"]].append(r)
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
        estimate, _, daily_gain, _ = paired(data, ("learned_I_gain",), seeds, days)
        summary = dict(**key, **support(data), **{k.removeprefix("learned_I_gain_"):v for k,v in estimate.items()})
        summary["mean"] = estimate["learned_I_gain"]
        for name in ("learned_I_gain", "learned_J_gain"):
            for suffix in ("_benefit", "_harm", "_net"):
                field = name+suffix
                if data[0].get(field):
                    summary[field] = sum(float(r[field]) for r in data)
        for field in fields:
            values = [weighted([r for r in data if r["seed"] == s], field) for s in seeds]
            valid = [v for v in values if v is not None]
            if valid and field != "learned_I_gain":
                summary[field] = np.mean(valid)
        totals.append(summary)
        if group == "all":
            for day in days:
                subset = [r for r in data if r["date"] == day]
                values = {k: weighted(subset, k) for k in fields}
                values["learned_I_gain"] = daily_gain[day]["learned_I_gain"]
                daily.append(dict(date=day, scheme=scheme, n=sum(int(r["n"]) for r in subset), **values))
    table(base / "paired.csv", totals)
    table(base / "seeds.csv", individual)
    table(base / "daily.csv", daily)
    summary = intervention_tables(base, experts, seeds, days)
    if split == "train":
        fixed = {}
        for c in range(4):
            options = sorted((r for r in summary if r["group"] == "cls" and r["level"] == c), key=lambda r:r["expert"])
            fixed[str(c)] = int(np.argmin([r["single_mae"] for r in options]))
        write(out / "fixed.json", fixed)
    if common:
        bias_table(base, common)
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
