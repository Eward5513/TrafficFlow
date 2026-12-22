"""Decode a single frequency, side and draw. Verify both AFR arms against the same input."""
from datetime import datetime
from pathlib import Path
import time

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.source import (
    candidates, context, local, observables, original_inputs, unchanged)
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read, records, write
from analysis.mstt_auto_functional_routing.oracle_learnability.samples import array_sha
from analysis.mstt_auto_functional_routing.oracle_learnability.temporal.design import MAE
from .blocks import SLOT, exact
from .design import DATES, LOO, N, SEEDS, SIZE, W, check
from .source import inflows, metric, stable


def reference(store, split, seed):
    names = ("sample_index", "target_slot", "window_start_slot", "day_index")
    days = DATES[split]
    axes = np.array([(i*W+j, j+11, j, datetime.strptime(day, "%Y_%m_%d").weekday())
                     for i, day in enumerate(days) for j in range(W)])
    if split != "train":
        root = LOO/store.freq
        rep = f"main/{split}/{seed}/replay.json"
        replay = read(root/rep)
        check(replay == read(LOO/"qc.json")[store.freq]["replay"][rep] and replay["E"]
              and replay["E_issue"] is None and replay["truth_exact"] and replay["dates"] == days
              and replay["windows"] == len(axes) and replay["points"] == len(days)*SIZE, rep)
        for i, (row, want) in enumerate(zip(records(root/(split+"_windows.csv")), axes, strict=True)):
            check(row["date"] == days[i//W] and int(row["arranged_rest"]) == store.rest[row["date"]], row)
            exact([int(row[k]) for k in (*names[:3], "weekday")], want, row)
    path = Path(store.doc["run"])/f"predictions/seed_{seed}/{split}.npz"
    if not path.exists() or (split == "train" and not store.doc["train"]):
        return {}
    with np.load(path, allow_pickle=False) as z:
        for name, want in zip(names, axes.T, strict=True):
            exact(z[name].reshape(-1), want, (path, name))
        result = {}
        for name in ("pred_raw", "y_raw", "raw_pred_physical", "correction_weights"):
            if name in z:
                x = z[name]
                check(x.shape == (len(axes), 1, N, 4) and np.isfinite(x).all(), path, name, x.shape)
                result[name] = x[:, 0]
        check({"pred_raw", "y_raw"} <= result.keys(), path)
        return result


def points(store, split, seed, day, start, y, obs):
    folder = LOO/store.freq/f"main/{split}/{seed}/{day}"
    record = read(folder/"day.json")
    check(record["day"] == day and record["rest"] == store.rest[day] and record["windows"] == W
          and record["first"] == start and record["last"] == start+W-1, record)
    pieces = []
    for j in (0, 128, 256):
        from experiment_archive import evidence
        name = folder/f"points_{j:03}.npz"
        if str(name.relative_to(LOO)) not in read(LOO/"shards.json"):
            continue
        path = evidence(name)
        sl = slice(j, j+128)
        with np.load(path, allow_pickle=False) as z:
            exact(z["sample"].reshape(-1), np.arange(start, start+W)[sl], path)
            exact(z["slot"].reshape(-1), SLOT[sl], path)
            exact(z["y"], y[sl, :, 0], path)
            exact(z["obs"], obs[sl][:, :, [0, 5]], path)
            value = z["E"]
            check(value.shape == y[sl, :, 0].shape and np.isfinite(value).all(), path)
            pieces.append((sl, value))
    return pieces


def project(x, weight):
    residual = x[..., 3]-x[..., 2]-x[..., 0]+x[..., 1]
    return x-residual[..., None]*(weight*np.array([-1., 1., -1., 1.]))


def replay(store, keys, field, actual, expected, tol=2e-5):
    diff = abs(actual-expected)
    store.emit("replay_qc", **keys, field=field, actual=actual, expected=expected, maximum=diff, atol=tol)
    check(diff <= tol, store.freq, keys, field, actual, expected, diff)


def decode(store, split, seed):
    doc = store.doc
    view = doc["view"]
    ctx = context(view)
    stable(doc["files"].values())
    start = time.time()
    formal = reference(store, split, seed)
    scores = []
    for i, day in enumerate(DATES[split]):
        keys = dict(split=split, seed=seed, date=day)
        label = f"{split}_{seed}_{day}"
        write(store.out/"progress.json", keys)
        root = store.out/day
        root.mkdir()
        pair = doc["blocks"][label]
        b0 = pair["C"]["block"]
        inputs = {k: local(v, "input") for k, v in b0["inputs"].items()}
        batch, truth, last, h = original_inputs(ctx, view, dict(b0, inputs=inputs))
        with np.load(inputs["all_sp_c.npz"]["path"], allow_pickle=False) as z:
            raw = z["x_raw"].astype(float)
        unchanged(inputs.values())
        flow, speed, count = raw[..., 0], raw[..., 4], raw[..., 5]
        # Preserve the old column order without its final downcast.
        obs = np.concatenate((raw[:, -1], np.stack((
            count[:, -1] > 0, (count > 0).mean(1), (flow == 0).mean(1), count.sum(1), count.mean(1),
            count.std(1), count[:, -1]-count[:, :-1].mean(1), flow[:, -1]-flow[:, :-1].mean(1),
            flow[:, -3:].mean(1)-flow[:, :3].mean(1), flow.std(1), flow[:, -1]-raw[:, -1, :, 1]), -1)), -1)
        exact(obs.astype(np.float32).reshape(SIZE, -1), observables(raw), label)
        steps = []
        for name, mask in store.mask.items():
            n = count[:, :, mask].sum(2)
            v = (speed[:, :, mask]*count[:, :, mask]).sum(2)
            data = np.stack((flow[:, :, mask].sum(2), v/np.where(n > 0, n, 1),
                             n == 0, (flow[:, :, mask] == 0).mean(2)), axis=-1).reshape(W, -1)
            steps.append(data)
        del raw, flow, speed, count
        y = truth[:, 0].astype(float)
        for name, data in dict(y=y, obs=obs, steps=steps).items():
            np.save(root/name, data)
        sl = slice(i*W, (i+1)*W)
        b = None
        reason = "missing formal pred_raw"
        if formal:
            exact(formal["y_raw"][sl], y, label)
            final = formal["pred_raw"][sl].astype(float)
            b = final[..., 0]
            missing = sorted({"raw_pred_physical", "correction_weights"}-formal.keys())
            reason = ",".join(missing)
            if not missing:
                weight = formal["correction_weights"][sl].astype(float)
                check(weight.min() >= 0 and abs(weight.sum(-1)-1).max() < 1e-6, label)
                delta = abs(project(formal["raw_pred_physical"][sl].astype(float), weight)-final)
                replay(store, keys, "projection_max", delta.max(), 0, 2e-4)
                np.save(root/"states", final)
                np.save(root/"weights", weight)
        chunks = [] if split == "train" else points(store, split, seed, day, sl.start, y, obs)
        if split != "train":
            if b is None:
                check(len(chunks) == 3, "missing TimeE", label)
                b = np.concatenate([v for _, v in chunks]).astype(float)
            for span, part in chunks:
                exact(b[span], part, (label, span))
            scores.append(abs(b-y[..., 0]).mean())
            folder = LOO/store.freq/f"main/{split}/{seed}/{day}"
            row, = [r for r in records(folder/"metrics.csv") if (r["group"], r["level"], r["scheme"]) == ("all", "0", "E")]
            check(int(row["n"]) == SIZE, label)
            replay(store, keys, "LOO.E.I", scores[-1], float(row["I"]))
        if b is not None:
            np.save(root/"b", b)
        store.emit("availability", **keys, formal=bool(formal), loo_parts=len(chunks), projection_missing=reason,
                   status="train_timee_unavailable" if b is None else "paired", best=doc["best"],
                   prediction=doc["run"]+f"/predictions/seed_{seed}/{split}.npz", identity=split+".identity.json")
        for arm in "CE":
            part = pair[arm]
            block, row, entry = (part[k] for k in ("block", "row", "decision"))
            exact(ctx.target, doc["proofs"][arm]["scaler"], label)
            x = candidates(dict(row, file=local(row["file"])), block)
            check(h == row["sequence_sha"] and x.keys() == row["physical_sha"].keys()
                  and all(array_sha(x[k]) == v for k, v in row["physical_sha"].items()), label)
            del x["mean96"]
            exact(x["fixed"], batch["fixed_route_ids"].numpy().reshape(-1), label)
            exact(x["x"], last.reshape(SIZE, 3), label)
            exact(x["y"], y.reshape(SIZE, 4), label)
            from data_root import resolve_role_path
            path = resolve_role_path(entry["path"], role="output", parameter=label)
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    for k in ("error", "inflow", "delta"):
                        exact(z[k], x[k], path)
                    for method in doc["proofs"][arm]["legacy_methods"]:
                        prefix = method+"_"+MAE+"_"
                        route = z[prefix+"route"]
                        exact(route, z[prefix+"logits"].argmax(1), path)
                        store.emit("old_decisions", **keys, arm=arm, method=method,
                                   mae=x["error"][np.arange(SIZE), route].mean(), route1=route.mean())
            p0, p1 = x["final"][:, :, 0].astype(float).T.reshape(2, W, N)
            np.save(root/arm, np.stack((p0, p1)))
            np.save(root/(arm+"route"), x["route"].reshape(W, N))
            width, mid = abs(p0-p1), (p0+p1)*.5
            e0, e1 = abs(p0-y[..., 0]), abs(p1-y[..., 0])
            gap = abs(e0-e1)
            oracle = np.minimum(e0, e1)
            error = abs(oracle-abs(abs(y[..., 0]-mid)-width*.5)).max()
            check(error < 1e-8 and (gap-width).max() <= 1e-8, label)
            store.emit("pairing_qc", **keys, arm=arm, origin=block["origin"], rows=SIZE, missing=0, extra=0,
                       duplicate=0, ordered=True, first="", maximum=0, projection_identity=error,
                       y=block["target_sha"], x=block["observed_sha"], sequence=h, physical=row["file"]["sha256"],
                       b=array_sha(b) if b is not None else "", decision=path.exists(), width_sum=width.sum(),
                       oracle_sum=oracle.sum(), error0=e0.sum(), error1=e1.sum(),
                       observed_exceeds=(obs[..., 0] > y[..., 0]).sum(), opened=start)
            del x
    path = Path(doc["run"])/(split+"_sampling_metrics.json")
    best = doc["selection"] if split == "validation" else None
    if best:
        check(path.exists() and doc["files"][str(path)]["expected"], store.freq, path, best["epoch"])
    if scores and path.exists():
        metrics = read(path)
        keys = dict(split=split, seed=seed, file=str(path), epoch=doc["epoch"])
        where = store.freq, keys
        check(metrics.get("sampling_seeds") == list(SEEDS), where, metrics.get("sampling_seeds"))
        values = inflows(metrics.get("per_seed"), W*len(scores), where)
        mean = metric(metrics.get("mean", {}).get("inflow_mae"), where, "mean.inflow_mae")
        replay(store, keys, "formal.E", np.mean(scores), values[str(seed)])
        replay(store, keys, "formal.mean", np.mean(list(values.values())), mean)
        if best:
            replay(store, keys, "validation.selection", mean, best["value"])
            if best["best_draws"]:
                replay(store, keys, "validation.best_seed", values[str(seed)], best["best_draws"][str(seed)])
    stable(doc["files"].values())
