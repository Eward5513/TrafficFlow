"""Matched physical predictions, signed paired effects, and explicit aggregation units."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from MSTT.model.conservation import JOINT_FEASIBILITY_ATOL, STATE_ORDER, conservation_residual
from .capture import edit_paths, verify_native
from .protocol import (DAYS, PERIODS, SEEDS, arrays, atomic, digest, read, require, roster, sha,
                       verified, write)
from .statistics import descriptors, divide, labels, strata


def table(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda f: f.write(stream.getvalue().encode()))


def official(base, identity):
    metrics, costs, parameters, updates = [], [], [], []
    for role, record in identity["models"].items():
        path = Path(record["path"])
        for row in record["inventory"]:
            parameters.append(dict(model=role, total=record["parameters"], **row))
        meta = read(path / "run_metadata.json")
        for epoch in read(path / "training_history.json"):
            costs.append(dict(model=role, epoch=epoch["epoch"], device=meta["device_info"], batch=meta["batch_size"],
                              seconds=epoch["epoch_total_seconds"], training_seconds=epoch["epoch_train_seconds"],
                              windows_s=meta["sample_counts"]["train"]/epoch["epoch_train_seconds"],
                              peak_mb=epoch.get("peak_gpu_memory_allocated_mb"),
                              total_seconds=meta["total_experiment_wall_time_sec"]))
        update = path / "monitoring/update_modules.csv"
        if update.exists():
            with update.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["module"].startswith("blocks.0.spatial"):
                        updates.append(dict(model=role, **row))
        for split in ("validation", "test"):
            per_seed = []
            for seed in SEEDS:
                archive = path / f"predictions/seed_{seed}/{split}.npz"
                with np.load(archive) as a:
                    y = a["y_raw"].astype(float)
                    require(len(y) == meta["sample_counts"][split], "official rows")
                    per_seed.append(np.stack([metric(a[k].astype(float) - y, y)
                                              for k in ("raw_pred_physical", "pred_raw")]))
            for seed, value in zip((*SEEDS, "mean", "std"), [*per_seed, np.mean(per_seed, 0), np.std(per_seed, 0, ddof=1)]):
                for i, stage in enumerate(("raw", "final")):
                    for j, channel in enumerate(STATE_ORDER):
                        metrics.append(dict(model=role, split=split, sampling_seed=seed, stage=stage, state=channel,
                                            mae=value[i,j,0], rmse=value[i,j,1], wape_pct=value[i,j,2],
                                            windows=len(y), epoch=record["epoch"], path=path, archive=record["archive"]))
    require({r["module"].split(".")[-1] for r in updates if r["model"] == "SPA"} >=
            {"readout", "node2proxy", "proxy2node"}, "missing SPA update monitoring")
    for name, rows in (("parameter_inventory", parameters), ("cost_and_storage", costs),
                       ("training_monitor_summary", updates), ("official_training_metrics", metrics)):
        table(base / f"tables/{name}.csv", rows)


def metric(error, y):
    axes = tuple(range(y.ndim-1))
    return np.stack((abs(error).mean(axes), np.sqrt((error**2).mean(axes)),
                     100 * divide(abs(error).sum(axes), abs(y).sum(axes))), -1)


def physical_checks(pred, observed, error):
    residual = abs(conservation_residual(pred))
    result = dict(conservation_mean=residual.mean(-1), conservation_max=residual.max(-1),
                  correction=abs(pred[:, 0]-pred[:, 1]).mean(-2),
                  projection_effect=error[:, 1].mean(-2)-error[:, 0].mean(-2))
    for name, floor in (("negative", 0), ("below", observed[None, None, :, :4])):
        magnitude = np.maximum(0, floor - pred)
        count = (magnitude > JOINT_FEASIBILITY_ATOL).sum(-2)
        for key, v in dict(strict_count=(magnitude > 0).sum(-2), count=count, rate=count / 1406,
                           sum=magnitude.sum(-2), maximum=magnitude.max(-2),
                           mean_if_positive=divide(magnitude.sum(-2), (magnitude > 0).sum(-2))).items():
            result[name + "_" + key] = v
            if key in ("strict_count", "count", "sum", "maximum"):
                result[name + "_" + key + "_nonworse"] = v <= v[:1]
    return result


def group_sum(x, masks):
    return (x.transpose(0, 1, 3, 2) @ masks.T).transpose(0, 3, 1, 2)


def calc(ae, se, count, actual):
    return np.stack((divide(ae, count), np.sqrt(divide(se, count)), 100 * divide(ae, actual)), -1)


def interaction(effects, specs):
    singles = {s.slots[0]: i for i, s in enumerate(specs) if s.operation == "remove" and len(s.slots) == 1
               and len(s.heads) == 4 and len(s.history) == 12}
    pairs = [(i, s.slots) for i, s in enumerate(specs) if s.operation == "remove" and len(s.slots) == 2]
    return np.stack([effects[i] - effects[singles[j]] - effects[singles[k]] for i, (j, k) in pairs])


def average(x, axis=0):
    return divide(np.nansum(x, axis), np.isfinite(x).sum(axis))


def evaluate_split(base, identity, groups, split, source):
    rows = [r for r in identity["rows"] if r["split"] == split]
    specs = list(roster(42)) if split != "train" else []
    keys = ["SPA", *(s.key for s in specs)]
    if "E" in identity["models"]:
        keys.append("E")
    abss, squares, supports, denominators, physical, daily_pairs = [], [], [], [], [], []
    per_node = np.zeros((len(keys), 2, 1406, 4, 2))
    count = np.zeros(len(keys))
    for row in rows:
        uid = row["uid"]
        with np.load(base / f"arrays/native/{uid}.npz") as a:
            y, obs = a["y"].astype(float), a["observed"]
            names, masks = strata(groups, obs)
            preds = [a["SPA"][None]]
            subset = []
            if split != "train":
                paths = edit_paths(base, uid)
                require(verified(base, "edit_" + uid, source, paths), "missing edits " + uid)
                subset = list(roster(row["seed"]))
                expected = [s.key for s in subset]
                require([log["key"] for log in read(paths[1])["operations"]] == expected, uid)
                with np.load(paths[0]) as edits:
                    require(edits["keys"].tolist() == expected and len(set(expected)) == len(expected), uid)
                    preds.append(edits["predictions"])
            if "E" in a.files:
                preds.append(a["E"][None])
        pred = np.concatenate(preds).astype(float)
        ae = abs(pred - y)
        require(np.isfinite(ae).all(), "nonfinite error")
        se = ae**2
        indexes = [*range(len(subset)+1)] + ([len(keys)-1] if keys[-1] == "E" else [])
        count[indexes] += 1
        per_node[indexes, ..., 0] += ae
        per_node[indexes, ..., 1] += se
        physical.append(physical_checks(pred, obs, ae))
        checks = physical[-1]
        support = masks.sum(-1)[:, None, None]
        denom = (masks @ abs(y))[:, None, :]
        sums, square = group_sum(ae, masks), group_sum(se, masks)
        scores = calc(sums, square, support, denom)
        delta = scores - scores[:1]
        arrays(base / f"arrays/windows/{uid}.npz", keys=np.array(keys)[indexes], strata=np.array(names),
               scores=scores, delta=delta, mae_pct=100*divide(delta[..., 0], scores[:1, ..., 0]),
               support=support, **checks)
        if len(subset) == 403:
            daily_pairs.append(interaction(delta[1:404, ..., 0], specs))
        for out, value in ((abss, sums), (squares, square)):
            padded = np.full((len(keys), *sums.shape[1:]), np.nan)
            padded[indexes] = value
            out.append(padded)
        supports.append(support)
        denominators.append(denom)
    # Broadcast native totals only over windows actually seen by each condition.
    a, q = np.stack(abss), np.stack(squares)
    valid = np.isfinite(a[..., :1, :1])
    supports = np.stack(supports)[:, None] * valid
    denominators = np.stack(denominators)[:, None] * valid
    scores = calc(a, q, supports, denominators)
    native = np.where(valid[..., None], scores[:, :1], np.nan)
    pooled = calc(np.nansum(a, 0), np.nansum(q, 0), supports.sum(0), denominators.sum(0))
    aligned = calc((a[:, :1] * valid).sum(0), (q[:, :1] * valid).sum(0), supports.sum(0), denominators.sum(0))
    # Node denominators use the same seed subset. All five labels were checked equal.
    y_total = np.zeros((1406, 4))
    for r in rows:
        with np.load(base / f"arrays/native/{r['uid']}.npz") as sample:
            y_total += abs(sample["y"])
    node_count = count[:, None, None, None]
    node = calc(per_node[..., 0], per_node[..., 1], node_count, y_total * node_count / len(rows))
    arrays(base / f"arrays/node_metrics_{split}.npz", keys=np.array(keys), scores=node, windows=count)
    out = dict(keys=np.array(keys), strata=np.array(names), support=supports.sum(0), windows=count,
               pooled=pooled, native_pooled=aligned)
    for field in ("date", "period", "day_type", "seed"):
        levels = sorted({r[field] for r in rows})
        out[field] = np.array(levels)
        for name, values in (("native", native), ("candidate", scores), ("delta", scores-native)):
            out[f"{name}_{field}"] = np.stack([average(values[[r[field] == x for r in rows]]) for x in levels])
    day = out["delta_date"]
    out.update(day_equal=average(day), native=average(out["native_date"]), candidate=average(out["candidate_date"]),
               best_delta=np.min(np.where(np.isnan(day), np.inf, day), 0),
               worst_delta=np.max(np.where(np.isnan(day), -np.inf, day), 0),
               positive_days=(day > 0).sum(0), valid_days=np.isfinite(day).sum(0))
    out["worst_index"] = np.where(out["valid_days"], np.argmax(np.where(np.isnan(day), -np.inf, day), 0), -1)
    for key in ("best_delta", "worst_delta"):
        out[key][~np.isfinite(out[key])] = np.nan
    out["relative_mae_pct"] = 100 * divide(out["day_equal"][..., 0], out["native"][..., 0])
    for key in ("candidate", "delta", "native"):
        x = out[key + "_seed"]
        out[key + "_mean"] = average(x)
        n = np.isfinite(x).sum(0)
        out[key + "_std"] = np.sqrt(divide(np.nansum((x-average(x))**2, 0), np.maximum(0, n-1)))
    for key in physical[0]:
        shape = physical[0][key].shape[1:]
        values = np.full((len(rows), len(keys), *shape), np.nan)
        for i, checks in enumerate(physical):
            indices = list(range(len(checks[key])))
            if keys[-1] == "E":
                indices[-1] = -1
            values[i, indices] = checks[key]
        out["physical_" + key] = average(values)
    if daily_pairs:
        pairs = np.stack(daily_pairs)
        out["pair_slots"] = np.array([s.slots for s in specs if len(s.slots) == 2])
        out["pair_by_date"] = np.stack([average(pairs[[r["date"] == d for r in rows if r["seed"] == 42]])
                                        for d in out["date"]])
        out["pair_effect"] = average(out["pair_by_date"])
    arrays(base / f"arrays/scores_{split}.npz", **out)


def aggregate(base):
    identity = read(base / "manifests/identity.json")
    source = verify_native(base, identity)
    controls = read(base / "manifests/controls.json")
    refs = base / "arrays/references.npz"
    require(sha(refs) == controls["references"], "reference hash")
    require(verified(base, "references", digest([identity, {k: v for k, v in controls.items() if k != "references"}]),
                     [refs]), "reference receipt")
    for files in read(base / "manifests/official.json").values():
        require(all(sha(path) == checksum for path, checksum in files.items()), "official archive changed")
    official(base, identity)
    with np.load(base / "arrays/parameters.npz") as a:
        params = dict(a)
    groups = labels(base, identity, params)
    descriptors(base, identity, groups, params)
    for split in DAYS:
        evaluate_split(base, identity, groups, split, digest([source, controls]))
    write(base / "coverage.json", dict(windows=len(identity["rows"]), edits=17361, anchors=9,
                                       source=source, controls=digest(controls), checks="verified"))
