"""Read only test arrays. Verify the original panels before comparing equal targets."""
from datetime import date

import numpy as np

from experiment_archive import identifier, require
from MSTT.reconstruction.preprocessing import digest

from . import BASE, CHANNELS, DAYS, KEY, PRIMARY, S, S_MODE, SEEDS, dataset
from .sources import check

METRICS = ("inflow_mae", "inflow_rmse", "inflow_wape")
STATES = tuple(c+"_mae" for c in CHANNELS)
NATIVE = (*STATES, "mae", *METRICS[1:])


def metrics(pred, truth):
    diff = pred.astype(np.float64, copy=False) - truth.astype(np.float64, copy=False)
    error = np.abs(diff)
    target = np.abs(truth[..., 0]).sum(dtype=np.float64)
    require(target > 0, "undefined WAPE")
    return dict(points=diff[..., 0].size, zero=int(np.count_nonzero(truth[..., 0] == 0)),
                negative=int(np.count_nonzero(pred[..., 0] < 0)), mae=float(error.mean()),
                inflow_rmse=float(np.sqrt(np.square(diff[..., 0]).mean())),
                inflow_wape=float(100*error[..., 0].sum()/target),
                **{name: float(error[..., i].mean()) for i, name in enumerate(STATES)})


def compare(actual, expected, keys, label, tolerance=2e-5):
    gaps = {f"{label}/{k}": abs(actual[k] - expected[k]) for k in keys}
    for k, gap in gaps.items():
        require(gap < tolerance, (k, gap))
    return gaps


def axes(z, info, side, label, days=DAYS):
    first = 12 if side == "S" else 23
    size = 288-first
    dates, slots = z["date"], z["target_slot"]
    require(dates.shape == slots.shape == (len(days)*size,) and slots.dtype.kind in "iu", label)
    # Check real dates independently of the repeating calendar attributes.
    unique = set(zip(dates.tolist(), slots.tolist()))
    expected = {(d, u) for d in days for u in range(first, 288)}
    missing, duplicate = len(expected-unique), len(slots)-len(unique)
    require(not missing and not duplicate, (label, missing, duplicate, sorted(expected-unique)[:2]))
    for d, day in enumerate(days):
        ix = np.flatnonzero(dates == day)
        require(np.array_equal(ix, d*size + np.arange(size)) and
                np.array_equal(slots[ix], np.arange(first, 288)), (label, day, "slot order"))
    dow = [date.fromisoformat(d.replace("_", "-")).weekday() for d in days]
    require(dow == [info["calendar"][d]["dow"] for d in days], label)
    u = slots.astype(np.int64)
    ordinal = np.repeat(np.arange(len(days)), size)
    wanted = dict(sample_index=ordinal*size+u-first, window_start_slot=u-12, history_end_slot=u-1,
                  day_index=np.repeat(dow, size),
                  day_type=np.repeat([info["calendar"][d]["arranged_rest"] for d in days], size))
    if side == "S":
        wanted.update(input_row=u-12, forecast_target_slot=u)
    else:
        wanted.update(base_sample_index=ordinal*276+u-12)
    for name, arr in wanted.items():
        actual = z[name]
        require(actual.dtype.kind in "iu" and np.array_equal(actual, arr), (label, name))
    return dict(date=dates, slot=u, base=z["base_sample_index"] if side == "B" else z["sample_index"],
                qc=dict(windows=len(u), missing=missing, duplicate=duplicate, nonfinite=0, misaligned=0))


def arrays(z, fields, shape, dtype, label):
    data = []
    for field in fields:
        a = z[field]
        require(a.shape == shape and a.dtype == dtype, (label, field, a.shape, a.dtype))
        invalid = ~np.isfinite(a)
        if invalid.any():
            raise ValueError((label, field, int(invalid.sum()), np.unravel_index(invalid.argmax(), shape)))
        data.append(a)
    return data


def original_s(f, seed, run, info, split="test"):
    label = f"{f}/S/{split}/{seed}"
    path = f"predictions/seed_{seed}/{split}"
    days = {"test": DAYS, "validation": [f"2023_04_{d}" for d in range(22, 26)]}[split]
    count = len(days)*276
    rows = [r for r in info["rows"] if r["seed"] == seed and r["split"] == split]
    require([r["date"] for r in rows] == days, label)
    for r in rows:
        check(r, label, count=276, first=12, last=287, missing=0, duplicate=0, invalid=0, label_max=0)
        require(r["source"]["path"] == f"datasets/{dataset(f)}/sampling_seeds/seed_{seed}/flow/window_data/"
                f"{KEY}/{split}/{r['date']}/all_sp_c.npz", label)
    expected = dict(**S_MODE, model_name="staeformer", dataset_id=dataset(f), observation_key=KEY, batch_id=S,
                    run_id=run.cfg["run_id"], version=BASE, forecast_sha256=identifier(run.cfg["forecast_data"]),
                    split=split, sampling_seed=seed, sample_count=count, checkpoint_selection=PRIMARY,
                    checkpoint_sha256=run.weight["sha256"], epoch=run.weight["epoch"], sources=identifier(rows))
    native = run.native["per_seed"][str(seed)]
    checksum = run.sha(path+".npz")
    check(native, label, sample_count=count)
    check(run.json(path+".identity.json"), label, **expected, prediction_sha256=checksum, metrics=native)
    with run.npz(path+".npz") as z:
        check({k: z[k].item() for k in expected}, label, **expected)
        axis = axes(z, info, "S", label, days)
        for k in ("source", "index"):
            require(np.array_equal(z[k+"_sha256"], np.repeat([r[k]["sha256"] for r in rows], 276)), (label, k))
        pred, truth, norm, _ = arrays(z, ("pred_raw", "y_raw", "y_pred_normalized", "y_true_normalized"),
                                      (count, 1, 1406, 4), np.float32, label)
        mean, std = np.asarray(info["target_scaler"], dtype=np.float32)
        norm_gap = float(np.max(np.abs(norm*std + mean - pred)))
        require(norm_gap < 2e-5, (label, norm_gap))
    score = metrics(pred, truth)
    old = run.scores[SEEDS.index(seed)]
    check(old, label, checkpoint_sha256=run.weight["sha256"], prediction_sha256=checksum,
          pred_digest=digest(pred), points=count*1406, zeros=score["zero"], negative_predictions=score["negative"])
    require(score["points"] == count*1406, label)
    gaps = compare(score, native, NATIVE, label)
    archive = compare(score, old, NATIVE, label, 1e-12)
    axis["qc"].update(normalized_max_gap=norm_gap, prediction=old["pred_digest"], truth=digest(truth))
    return (pred[:, 0], truth[:, 0], axis), score, gaps, archive


def original_b(f, seed, run, joint, info):
    label = f"{f}/B/{seed}"
    old = run.scores[SEEDS.index(seed)]
    qc, archived = old["qc"], old["metrics"]["B"]
    name = f"{dataset(f)}/test/seed_{seed}.npz"
    path = f"predictions/seed_{seed}/test"
    identity = run.json(path+".identity.json")
    check(identity, label, checkpoint_role="inflow", checkpoint_sha256=run.weight["sha256"], role="B",
          seed=seed, run_id=run.cfg["run_id"], dataset_id=dataset(f), observation_key=KEY, split="test",
          sample_count=1325, forecast_sha256=identifier(run.cfg["forecast_data"]),
          supervision_sha256=identifier(run.cfg["forecast_supervision"]))
    check(qc, label, identity=identity, sha256=run.sha(path+".npz"), full=archived,
          missing=0, duplicate=0, nonfinite=0, misaligned=0, target_max_gap=0)
    require(joint.sha(name) == old["points"], label)
    with joint.npz(name) as z:
        expected = dict(sampling_seed=seed, split="test", dataset_id=dataset(f))
        check({k: z[k].item() for k in expected}, label, **expected)
        require(z["edge_ids"].tolist() == info["edges"] and z["channels"].tolist() == CHANNELS, label)
        axis = axes(z, info, "B", label)
        pred, truth = arrays(z, ("B", "truth"), (1325, 1406, 4), np.float64, label)
    score = metrics(pred, truth)
    require(digest(truth) == old["truth"] and score["points"] == 1862950, label)
    archive = compare(score, archived, archived.keys(), label, 1e-12)
    native = run.native["per_seed"][str(seed)]
    check(native, label, sample_count=1325, supervised_inflow_count=1862950)
    gaps = compare(score, native, (*STATES, *METRICS[1:]), label)
    axis["qc"].update(prediction=digest(pred), truth=digest(truth))
    return (pred, truth, axis), score, gaps, archive


def block(original, keep, removed, b):
    residual = 276*original["inflow_mae"] - 265*keep["inflow_mae"] - 11*removed["inflow_mae"]
    require(abs(residual) < 1e-10 and keep["points"] == b["points"], residual)
    delta = keep["inflow_mae"] - b["inflow_mae"]
    return dict(S276=original, S=keep, S11=removed, B=b, delta=delta, percentage=100*delta/keep["inflow_mae"],
                crop=keep["inflow_mae"]-original["inflow_mae"], residual=residual)


def match(f, seed, s, b, result, archived):
    pred, truth, sa = s
    forecast, target, ba = b
    keep, removed = [], []
    for d, day in enumerate(DAYS):
        rows = np.flatnonzero(sa["date"] == day)
        slots = sa["slot"][rows]
        selected = rows[(slots >= 23) & (slots <= 287)]
        drop = rows[(slots >= 12) & (slots <= 22)]
        u = np.arange(23, 288)
        require(np.array_equal(selected, d*276 + (u-12)) and np.array_equal(drop, d*276 + np.arange(11))
                and np.array_equal(np.flatnonzero(ba["date"] == day), d*265 + (u-23)), (f, seed, day))
        keep.extend(selected)
        removed.extend(drop)
    require(len(keep) == 1325 and len(removed) == 55 and np.array_equal(keep, ba["base"])
            and np.array_equal(sa["base"][keep], ba["base"]) and np.array_equal(sa["date"][keep], ba["date"])
            and np.array_equal(sa["slot"][keep], ba["slot"]), (f, seed, "base mapping"))
    difference = np.abs(truth[keep].astype(np.float64)-target)
    errors, maximum = int(np.count_nonzero(difference)), float(difference.max())
    if errors:
        i, road, channel = np.unravel_index(difference.argmax(), difference.shape)
        raise ValueError((f, seed, ba["date"][i], ba["slot"][i], road, CHANNELS[channel], errors, maximum))
    for name in ("S", "B"):
        result["qc"][name].update(truth_mismatch=errors, truth_max_gap=maximum)
    result["mapping"] = digest(np.asarray(keep, dtype="<i8"))
    result["full"] = block(result["S276"], metrics(pred[keep], truth[keep]), metrics(pred[removed], truth[removed]),
                           result["B"])
    result["days"] = {}
    for d, day in enumerate(DAYS):
        a, j = slice(276*d, 276*(d+1)), slice(265*d, 265*(d+1))
        k, r = keep[j], removed[11*d:11*(d+1)]
        day_b = metrics(forecast[j], target[j])
        old = archived["daily"][day]["B"]
        result["archive"].update(compare(day_b, old, old.keys(), f"{f}/B/{seed}/{day}", 1e-12))
        result["days"][day] = block(metrics(pred[a], truth[a]), metrics(pred[k], truth[k]),
                                    metrics(pred[r], truth[r]), day_b)
    return result
