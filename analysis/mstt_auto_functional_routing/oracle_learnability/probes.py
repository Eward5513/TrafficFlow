"""Date-grouped out-of-fold evaluation and one locked four-day refit."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .geometry import controls
from .models import fit_models, fitting, high_delta, inputs, predict, ranks
from .protocol import (CONTROLS, SEEDS, SIZE, TEST, VAL, digest, methods, read, require,
                       sha, table, write)
from .samples import evaluate, labels, load, near, pick
from .semantics import boundaries, groups


def confusion(row, name, y, route, gap, keep):
    matrix = np.bincount((2*y+route)[keep], minlength=4).reshape(2, 2)
    require(matrix.sum() == keep.sum(), "confusion support")
    result = dict(**row, target=name, support=keep.sum())
    recalls = []
    for i in range(2):
        n = matrix[i].sum()
        predicted = matrix[:, i].sum()
        result[f"support{i}"] = n
        result[f"precision{i}"] = matrix[i, i]/predicted if predicted else None
        result[f"recall{i}"] = matrix[i, i]/n if n else None
        if n:
            recalls.append(matrix[i, i]/n)
        for j in range(2):
            result[f"n{i}{j}"] = matrix[i, j]
    weight = gap[keep].sum(dtype=float)
    return dict(**result, accuracy=matrix.trace()/matrix.sum() if matrix.sum() else None,
                balanced_accuracy=np.mean(recalls) if len(recalls) == 2 else None,
                weighted_accuracy=gap[keep & (y == route)].sum(dtype=float)/weight if weight else None,
                weight=weight)


def score(tables, directory, row, x, routes, bins, nodes):
    z = labels(x)
    e, oracle = z["e"], z["e"].min(1)
    groups_here = list(groups(x, z, bins, detail=False))
    counts = {k: np.bincount(a) for k, a in groups_here}
    road_sums, names = [], []
    for method, route in routes.items():
        rec = dict(**row, method=method)
        metrics = evaluate(x, route)
        require(metrics["support"] == SIZE and np.isfinite(metrics["inflow_mae"]), "full scoring")
        if isinstance(route, np.ndarray):
            require(route.dtype == np.uint8 and route.shape == (SIZE,) and (route <= 1).all(), method)
            regret = pick(e, route)-oracle
            require(np.isclose(metrics["inflow_mae"], oracle.mean()+regret.mean(), rtol=1e-10) and
                    np.allclose(regret, np.abs(z["delta"])*(route != z["inflow"])), "regret identity")
            metrics.update(regret=regret.mean(), route1=route.mean())
            for target, loss in (("task", x["loss"]), ("inflow", e)):
                gap = np.abs(loss[:, 1]-loss[:, 0])
                for subset, keep in (("all", np.ones(SIZE, bool)), ("non_exact", gap != 0),
                                     ("non_near", ~near(loss))):
                    item = confusion(dict(**rec, subset=subset), target, z[target], route, gap, keep)
                    tables["probe_confusion"].append(item)
                    if subset == "all":
                        for k in ("accuracy", "balanced_accuracy", "weighted_accuracy"):
                            metrics[target+"_"+k] = item[k]
            for name, ids in groups_here:
                n = counts[name]
                totals = np.bincount(ids, regret)
                correct = np.bincount(ids, (route == z["inflow"]).astype(float))
                require(n.sum() == SIZE and np.isclose(totals.sum(), regret.sum()), "regret bins")
                if name == "road":
                    road_sums.append(np.stack([totals, correct]))
                    names.append(method)
                    continue
                for i in np.flatnonzero(n):
                    tables["probe_regret_bins"].append(dict(
                        **rec, dimension=name, value=i, support=n[i], regret=totals[i]/n[i],
                        accuracy=correct[i]/n[i]))
        tables["probe_by_date_seed"].append(dict(**rec, **metrics))
    np.savez_compressed(directory / f"regret_{row['date']}_{row['seed']}.npz", nodes=np.array(nodes),
                        date=row["date"], seed=row["seed"],
                        methods=np.array(names), support=counts["road"], axes="method,stat,road",
                        stats=["regret_sum", "inflow_correct"], values=np.stack(road_sums))


def averages(rows, method):
    return float(np.mean([r["inflow_mae"] for r in rows if r["method"] == method]))


def paired(tables, random_rows):
    grouped = defaultdict(dict)
    for row in tables["probe_by_date_seed"]:
        grouped[row["date"], row["seed"]][row["method"]] = row
    for (date, seed), rows in grouped.items():
        fixed = rows["fixed"]["inflow_mae"]
        space = fixed-rows["oracle_inflow"]["inflow_mae"]
        refs = {name: rows[name]["inflow_mae"] for name in ("actual", "fixed", "Base") if name in rows}
        if random_rows:
            refs["random"] = random_rows[date, seed]
        for name, r in rows.items():
            key = dict(date=date, seed=seed, split=r["split"], method=name)
            mae = r["inflow_mae"]
            for ref, baseline in refs.items():
                tables["probe_paired"].append(dict(
                    **key, reference=ref, mae=mae, baseline=baseline, delta=mae-baseline,
                    relative=(mae-baseline)/baseline if baseline else None))
            if "regret" in r:
                tables["probe_recovery"].append(dict(
                    **key, fixed=fixed, space=space, recovery=(fixed-mae)/space if space > 0 else None,
                    required_to_beat_base=(fixed-refs["Base"])/space if space > 0 and "Base" in refs else None))
    # Equal-sized daily blocks. Pool errors before forming ratios.
    for source in ("probe_paired", "probe_recovery"):
        buckets = defaultdict(list)
        for r in tables[source]:
            for axis in ("date", "seed", "split"):
                buckets[r["split"], r["method"], r.get("reference"), axis, r[axis]].append(r)
        for (split, method, ref, axis, value), cells in buckets.items():
            row = dict(split=split, method=method, axis=axis, value=value, blocks=len(cells))
            if source == "probe_paired":
                delta = np.mean([r["delta"] for r in cells])
                baseline = np.mean([r["baseline"] for r in cells])
                row.update(reference=ref, delta=delta, baseline=baseline, relative=delta/baseline if baseline else None)
            else:
                space = np.mean([r["space"] for r in cells])
                diff = np.mean([r["fixed"]-grouped[r["date"], r["seed"]][method]["inflow_mae"] for r in cells])
                row.update(space=space, recovery=diff/space if space > 0 else None)
                if "Base" in grouped[cells[0]["date"], cells[0]["seed"]] and space > 0:
                    row["required_to_beat_base"] = np.mean([
                        r["fixed"]-grouped[r["date"], r["seed"]]["Base"]["inflow_mae"] for r in cells])/space
            tables[source+"_summary"].append(row)


def run_probe(out, cache, source, base, f3, random_rows, nodes, spec):
    tables = defaultdict(list)
    cal = read(Path(source)/"calibration.json")["controls"]
    order = ranks(nodes)
    eligible = methods(spec, f3)
    expected = set(eligible + CONTROLS + (["Base"] if base else []))
    logs = []
    for fold in spec["folds"]:
        fit, hold, key = fold["fit"], fold["holdout"], fold["id"]
        refit = key == "refit"
        require(not set(fit).intersection(hold) and cal[key]["fit"] == fit and
                (fit == VAL and hold == TEST if refit else sorted(fit+hold) == VAL and len(hold) == 1), key)
        if refit:
            rows = tables["probe_by_date_seed"]
            require(len(rows) == 20*len(expected) and all(r["date"] in VAL for r in rows), "LODO coverage")
            values = {m: averages(rows, m) for m in eligible}
            lock = dict(selected=min(eligible, key=values.get), lodo=values, order=eligible,
                        plan_sha=digest(spec), folds_sha=digest(logs), test_dates=TEST)
            write(out/"selection.json", lock)
            locked = sha(out/"selection.json")
        directory = out/"models"/key
        directory.mkdir(parents=True)
        bins = boundaries(cache, fit)
        sample, rules, support = fitting(cache, base if f3 else None, fit, order)
        require(len(sample["delta"]) == sum(s["rows"] for s in support) and
                np.allclose(high_delta(sample, sample["delta"]),
                            np.where(sample["final"][:, 1, 0] > sample["final"][:, 0, 0],
                                     sample["delta"], -sample["delta"])), "HL label sign")
        params, trees, diagnostics = fit_models(spec, sample, f3, directory)
        del sample
        np.savez_compressed(directory/"linear_stat.npz", **rules, **params)
        logs.append(dict(**fold, sample=support, bins=bins, controls=cal[key], diagnostics=diagnostics,
                         full_stat_rows=SIZE*5*len(fit), features=list(params), f3=f3))
        write(out/"folds.json", logs)
        for day in hold:
            for seed in SEEDS:
                x = load(cache, day, seed)
                if f3:
                    x["history"] = np.load(Path(base)/f"{day}_{seed}.npy", mmap_mode="r")
                routes = predict(spec, inputs(x), rules, params, trees, cal[key]["fixed"])
                routes.update(controls(x, day, cal[key], load(base, day, seed) if base else None))
                require(set(routes) == expected, "method coverage")
                row = dict(split="test" if refit else "validation", date=day, seed=seed, fold=key)
                score(tables, directory, row, x, routes, bins, nodes)
        print(f"completed fold {key}", flush=True)
    require(sha(out/"selection.json") == locked, "selection changed during test")
    rows = tables["probe_by_date_seed"]
    hard = len(expected-{"Base", "mean", "blend"})
    require(len(rows) == 45*len(expected) and len(tables["probe_confusion"]) == 45*hard*6, "score coverage")
    paired(tables, random_rows)
    require(len(tables["probe_paired"]) == len(rows)*(2+int(bool(base))+int(bool(random_rows))) and
            len(tables["probe_recovery"]) == 45*hard, "paired score denominators")
    for split, days in (("validation", VAL), ("test", TEST)):
        for method in sorted(expected):
            subset = [r for r in rows if r["split"] == split and r["method"] == method]
            require({(r["date"], r["seed"]) for r in subset} == {(d, s) for d in days for s in SEEDS},
                    "paired coverage")
            numeric = [k for k in subset[0] if k not in ("date", "seed", "method", "split", "fold", "support")]
            mean = {k: np.mean([r[k] for r in subset]) if all(r[k] is not None for r in subset) else None
                    for k in numeric}
            seeds = [np.mean([r["inflow_mae"] for r in subset if r["seed"] == s]) for s in SEEDS]
            tables["probe_metrics"].append(dict(split=split, method=method, selected=method == lock["selected"],
                                                rows=SIZE*len(subset), seed_std=np.std(seeds, ddof=1), **mean))
    for name, items in tables.items():
        table(out/(name+".csv"), items)
