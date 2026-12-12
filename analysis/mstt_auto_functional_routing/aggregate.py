"""Bounded CPU analysis of one checkpoint. Process one split and sampling seed at a time."""
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from reimplementation.common.utils.atomic_io import atomic_write_npz
from .common import (BASE, SEEDS, SPLITS, STATES, artifact, csv_text, fingerprint, identity, implementation,
                     read, require, valid_marker, write, write_marker)


def gather(x, route):
    return np.where(route.astype(bool).reshape(*route.shape, *([1]*(x.ndim-3))), x[:, :, 1], x[:, :, 0])


def metrics(y, raw, final):
    result = dict(windows=len(y), support=y.size//4)
    for label, pred in (("raw", raw), ("final", final)):
        err = np.abs(pred.astype(np.float64)-y)
        result[label+"_mae"] = float(err.mean())
        result[label+"_rmse"] = float(np.sqrt(np.mean(err**2)))
        denominator = np.abs(y).sum(dtype=np.float64)
        result[label+"_wape"] = float(100*err.sum()/denominator) if denominator else None
        residual = np.abs(pred[..., 3]-pred[..., 2]-pred[..., 0]+pred[..., 1])
        result[label+"_conservation_mae"] = float(residual.mean(dtype=np.float64))
        result[label+"_conservation_max"] = float(residual.max())
        result[label+"_negative_rate"] = float((pred < 0).mean())
        for i, state in enumerate(STATES):
            key = label+"_"+state
            e = err[..., i]
            denom = np.abs(y[..., i]).sum(dtype=np.float64)
            result[key+"_mae"] = float(e.mean())
            result[key+"_rmse"] = float(np.sqrt((e**2).mean()))
            result[key+"_wape"] = float(100*e.sum()/denom) if denom else None
    result["objective"] = result["final_mae"] + .5 * result["raw_mae"]
    return result


def policies(x, dates):
    route = x["route"]
    loss = x["loss"]
    inflow = np.abs(x["final"][..., 0]-x["y"][:, :, None, 0])

    def exact(v):
        return np.where(v[..., 0] == v[..., 1], x["fixed"], v.argmin(-1))

    permuted = np.empty_like(route)
    for i, (d, slot) in enumerate(zip(dates, x["slot"])):
        key = f"afr_v1|permute|{d}|{slot}".encode()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest()[:8], "big")))
        permuted[i] = rng.permutation(route[i])
    require(np.array_equal(permuted.sum(1), route.sum(1)), "permuted route counts")
    return dict(actual=route, force_0=np.zeros_like(route), force_1=np.ones_like(route), flip=1-route,
                permuted=permuted, oracle_task=exact(loss), oracle_inflow=exact(inflow))


def diagnostics(tables, base, x, dates, audit):
    routes = policies(x, dates)
    r, loss = x["route"], x["loss"]
    if "logits" not in x:
        require(np.array_equal(r, x["fixed"]), "fixed route mismatch")
    else:
        require(np.array_equal(r, x["logits"].argmax(-1)), "top1 mismatch")
    actual = gather(loss, r)
    regret = actual-loss.min(-1)
    inflow = np.abs(x["final"][..., 0]-x["y"][:, :, None, 0])
    winner = routes["oracle_task"]
    gap = np.abs(loss[..., 0]-loss[..., 1])
    tie = gap <= 1e-6 * (1 + np.abs(loss).max(-1))
    require(np.array_equal(gather(loss, winner), loss.min(-1)), "oracle task")
    require(np.array_equal(gather(inflow, routes["oracle_inflow"]), inflow.min(-1)), "oracle inflow")
    for policy, ids in routes.items():
        selected = gather(loss, ids)
        row = dict(**base, policy=policy, support=r.size, objective=float(selected.mean(dtype=np.float64)),
                   inflow_mae=float(gather(inflow, ids).mean(dtype=np.float64)), change=float((ids != r).mean()))
        if policy == "actual":
            baseline = row
        for key in ("inflow_mae", "objective"):
            row[key+"_delta"] = row[key]-baseline[key]
        tables["route_interventions"].append(row)
    for label, keep in (("all", np.ones_like(tie)), ("non_tie", ~tie)):
        row = dict(**base, subset=label, support=int(keep.sum()))
        if keep.any():
            row.update(winner_1=float(winner[keep].mean()), winner_0=float(1-winner[keep].mean()),
                       agreement=float((r[keep] == winner[keep]).mean()), tie_rate=float(tie[keep].mean()),
                       gap=float(gap[keep].mean()), regret=float(regret[keep].mean(dtype=np.float64)),
                       both_good=int((loss.max(-1)[keep] <= audit["bins"]["good_cutoff"]).sum()),
                       both_bad=int((loss.min(-1)[keep] > audit["bins"]["good_cutoff"]).sum()))
            for name in ("raw", "final"):
                row[name+"_difference"] = float(np.abs(x[name][:, :, 0]-x[name][:, :, 1])[keep].mean())
            for i in range(2):
                for j in range(2):
                    row[f"winner{i}_route{j}"] = int(((winner == i) & (r == j) & keep).sum())
            if "logits" in x:
                logits = x["logits"][keep].astype(np.float64)
                logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
                row.update(ce=float(-logp[np.arange(len(logp)), winner[keep]].mean()),
                           confidence=float(np.exp(logp.max(1)).mean()))
        else:
            row["status"] = "insufficient_support"
        tables["candidate_complementarity"].append(row)

    def summarize(dimension, indices, names):
        indices = np.broadcast_to(indices, r.shape).ravel()
        counts = np.bincount(indices, minlength=len(names))
        require(int(counts.sum()) == r.size, "group denominator")
        sums = [np.bincount(indices, v.ravel(), minlength=len(names)) for v in
                (r, actual, regret, gather(inflow, r))]
        for i, name in enumerate(names):
            n = int(counts[i])
            row = dict(**base, dimension=dimension, value=name, support=n)
            if n:
                share, err, reg, mae = [float(s[i]/n) for s in sums]
                row.update(route_0=1-share, route_1=share, objective=err, regret=reg, inflow_mae=mae)
            else:
                row["status"] = "insufficient_support"
            tables["class_semantics"].append(row)
            if dimension in ("date", "road", "loss_gap"):
                tables["routing_regret"].append(row)

    summarize("road", np.arange(r.shape[1]), audit["nodes"])
    days, day_id = np.unique(dates, return_inverse=True)
    summarize("date", day_id[:, None], days)
    summarize("TOD", x["slot"][:, None]-11, range(11, 288))
    summarize("daytype", x["daytype"][:, None], ["work", "rest"])
    for name, values in zip(("observed_inflow", "speed", "count", "loss_gap"), (*np.moveaxis(x["x"], -1, 0), gap)):
        edges = audit["bins"][name]["edges"]
        summarize(name, np.searchsorted(edges, values), range(len(edges)+1))
    return r


def stability(tables, folder, base, routes, types, artifacts):
    """Dense counts by [daytype, target_slot-11, road] stay in a compact archive."""
    stack = np.stack(routes)
    n = stack.shape[1]*stack.shape[2]
    same = (stack == stack[0]).all(0)
    tables["routing_stability"].append(dict(**base, kind="all_seeds", support=n, agreement=float(same.mean())))
    counts = []
    for seed, route in zip(SEEDS, routes):
        rows = route.reshape(-1, 277, route.shape[-1])
        days = types.reshape(-1, 277)[:, 0]
        for t in (0, 1):
            group = rows[days == t]
            ones = group.sum(axis=0, dtype=np.uint8)
            counts.append(np.stack([len(group)-ones, ones]))
            row = dict(**base, seed=seed, kind="same_road_slot_daytype", daytype=t, dates=len(group),
                       support=group.size)
            if len(group) >= 2:
                row["agreement"] = float((group == group[0]).all(0).mean())
            else:
                row["status"] = "insufficient_support"
            tables["routing_stability"].append(row)
    p = folder / f"stability_{base['split']}.npz"
    atomic_write_npz(p, routes=stack, counts=np.stack(counts).reshape(5, 2, 2, 277, -1))
    artifacts.append(artifact(p, folder, axes="counts[seed,daytype,class,slot-11,road]; routes[seed,window,road]",
                              rows=stack.shape[1]))


def aggregate(job, folder):
    source = implementation("cpu")
    audit = read(folder / "audit.json")
    require(valid_marker(folder, "audit", job), "invalid candidate shards")
    tables, artifacts = defaultdict(list), []
    for split in SPLITS:
        routes = []
        days = job["samples"][split]["dates"]
        dates = np.repeat(days, 277)
        expected = read(Path(job["run"])/f"{split}_sampling_metrics.json")["per_seed"]
        for seed in SEEDS:
            chunks = defaultdict(list)
            for item in audit["artifacts"]:
                if item["split"] == split and item["seed"] == seed:
                    with np.load(folder/item["path"]) as z:
                        for k in z.files:
                            chunks[k].append(z[k])
            x = {k: np.concatenate(v) for k, v in chunks.items()}
            del chunks
            require(np.array_equal(x["index"], np.arange(len(dates))) and
                    np.array_equal(x["slot"], np.tile(np.arange(11, 288), len(days))), "window identity")
            base = dict(group=job["group"], name=job["name"], frequency=job["frequency"], split=split)
            row = dict(**base, seed=seed)
            if "route" in x:
                r = diagnostics(tables, row, x, dates, audit)
                routes.append(r)
                raw, final = gather(x["raw"], r), gather(x["final"], r)
            else:
                raw, final = x["raw"][:, :, 0], x["final"][:, :, 0]
            y = x["y"]
            score = metrics(y, raw, final)
            for key, field in (("final_inflow_mae", "inflow_mae"), ("objective", "objective_loss")):
                require(np.isclose(score[key], expected[str(seed)][field], rtol=1e-5, atol=1e-5), f"replay {field}")
            if job["group"] != BASE:
                archive = Path(job["run"]) / "predictions" / f"seed_{seed}" / f"{split}.npz"
                with np.load(archive) as data:
                    for k, ref in (("sample_index", x["index"]), ("target_slot", x["slot"]),
                                   ("window_start_slot", x["slot"]-11)):
                        require(np.array_equal(data[k].reshape(-1), ref), f"standard archive {k}")
                    require(np.array_equal(data["y_raw"][:, 0], y), "standard archive targets")
                    for k, ref in (("pred_raw", final), ("raw_pred_physical", raw)):
                        require(np.allclose(data[k][:, 0], ref, atol=1e-5, rtol=1e-5), f"standard archive {k}")
            if "route" in x:
                require(np.isclose(score["objective"], gather(x["loss"], r).mean(dtype=np.float64),
                                   atol=1e-5, rtol=1e-5), "selected objective differs")
            sample = hashlib.sha256(y.tobytes()).hexdigest()
            tables["metrics_by_seed"].append(dict(**row, target_sha=sample, **score))
            for i, date in enumerate(days):
                sl = slice(i*277, (i+1)*277)
                tables["metrics_by_date"].append(dict(**row, date=date, target_sha=sample,
                                                       **metrics(y[sl], raw[sl], final[sl])))
        if routes:
            stability(tables, folder, base, routes, x["daytype"], artifacts)
    if job["group"] in ("B", "C", "D", "E"):
        for table, count in (("route_interventions", 70), ("candidate_complementarity", 20)):
            require(len(tables[table]) == count, table)
    tables["functional_panel"] = audit["panels"]
    for name, rows in tables.items():
        path = folder / f"{name}.csv"
        write(path, csv_text(rows))
        artifacts.append(artifact(path, folder, rows=len(rows)))
    require(audit == read(folder / "audit.json") and audit["implementation"] == implementation("audit")
            and audit["identity"] == identity(job), "audit changed during aggregation")
    write_marker(folder / "cpu.json", "cpu", source, identity=audit["identity"], artifacts=artifacts,
                 audit_sha=fingerprint(audit))
