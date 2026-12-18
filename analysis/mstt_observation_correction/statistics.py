"""Train-only references, validation weight lock and held-out diagnostics."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from MSTT.run_observation_correction import read, require, write

BANDS = ["0", "1", "2", "3–4", "5–9", "10–19", "≥20"]
PAIRS = ("AE", "BE", "CA", "CE", "BA")
CHANNELS = ("inflow", "outflow", "start", "end", "speed", "count")


def bins(x):
    return np.searchsorted([1, 2, 3, 5, 10, 20], x, side="right")


def avg(x):
    return np.mean(x, dtype=float)


def error(r):
    return dict(mae=avg(abs(r)), bias=avg(r), rmse=np.sqrt(avg(np.square(r, dtype=float))))


def score(pred, truth):
    y = truth[..., 0]
    r = pred-y
    denominator = avg(abs(y))
    return dict(n=r.size, **error(r), wape=100*avg(abs(r))/denominator if denominator else None)


def corr(a, b):
    if a.std() and b.std():
        return np.corrcoef(a.ravel(), b.ravel())[0, 1]


def reference(p, fitted):
    obs = p["x"][..., 0].astype(int)
    exact, band = fitted["tables"]
    means, medians = zip(*(fitted["typical"][int(k)] for k in p["daytype"][::277]))
    lut = np.array([exact.get(v, band.get(int(bins(v)), fitted["fallback"])) for v in range(obs.max()+1)])
    low = ~np.isin(obs, list(exact))
    return (dict(lookup=lut[obs], historical_mean=np.concatenate(means), historical_median=np.concatenate(medians)),
            dict(fallback=avg(low), global_fallback=avg(low & ~np.isin(bins(obs), list(band)))))


def schedule_groups(cfg, days):
    segments = read(Path(cfg["sampling_root"]).parent / "penetration_schedule.json")["segments"]
    level, switch = [], []
    for day in days:
        seq = [s for s in segments if s["date"] == day]
        for t in range(11, 288):
            row = next(s for s in seq if s["start_s"] <= t*300 < s["end_s"])
            level.append(int(np.searchsorted([.075, .10, .125], row["p"])))
            switch.append("after" if row["start_s"] and row["start_s"] == t*300 else
                          "before" if row["end_s"] < 86400 and row["end_s"] == (t+1)*300 else "inside")
    return np.array(level)[:, None], np.array(switch)[:, None]


def directions(p, sx, sy, fitted, schedule, add):
    x, y = p["x"], p["y"][..., 0]
    r = y.astype(float)-p["A"][..., 0]
    d = p["C"][..., 0].astype(float)-p["A"][..., 0]
    g = abs(r)-abs(r-d)
    require(abs(avg(g) - (avg(abs(r))-avg(abs(r-d)))) < 1e-10, "gain")
    e = p["innovation"][..., 0]*sx[0]
    near = 1e-6
    same = r*d > 0
    kinds = np.select([d == 0, r == 0, r*d < 0, same & (g > 0), same & (g < 0)],
                      [0, 1, 2, 3, 4], default=5)
    for i, name in enumerate(("unchanged", "exact_spoiled", "opposite", "improved", "overshot", "tie")):
        z = g[kinds == i]
        add("direction", kind=name, n=z.size, share=z.size/g.size, benefit=z[z > 0].sum(),
            damage=-z[z < 0].sum(), net=z.sum())
    add("gain", n=g.size, mean=avg(g), near_d=avg(abs(d) <= near), near_r=avg(abs(r) <= near),
        ties=avg(g == 0), benefit=g[g > 0].sum(), damage=-g[g < 0].sum(),
        tail_damage=-g[g <= -10].sum(), tail_n=(g <= -10).sum(), corr=corr(e, r),
        same_sign=avg(e*r > 0), nonzero=((abs(e) > near) & (abs(r) > near)).sum(),
        correction_q01=np.quantile(d, .01), correction_q99=np.quantile(d, .99))
    for j in range(y.shape[1]):
        add("roads", road_index=j, n=len(y), net=g[:, j].sum(), mae_A=avg(abs(r[:, j])),
            mae_C=avg(abs(r[:, j]-d[:, j])))
    obs = x[..., 0]
    groups = dict(observed=bins(obs), truth=bins(y), all_zero=(x == 0).all(-1),
                  speed_records=x[..., 5] > 0, observed_truth=(obs > 0)*2+(y > 0),
                  hour=(np.arange(len(y))[:, None] % 277+11)//12,
                  road_band=bins(fitted["road"])[None], schedule=schedule[0], switch=schedule[1],
                  innovation=np.searchsorted([-5, -2, -1, -.5, 0, .5, 1, 2, 5], e))
    for name, group in groups.items():
        for value in np.unique(group):
            mask = np.broadcast_to(group == value, y.shape)
            before, after = abs(r[mask]), abs(r[mask]-d[mask])
            n = before.size
            add("groups", group=name, value=str(value), n=n, share=n/y.size, low=n < 100,
                mae_A=avg(before), mae_C=avg(after), contribution_A=before.sum()/y.size,
                contribution_C=after.sum()/y.size, net=before.sum()-after.sum(), gain=avg(g[mask]),
                innovation=avg(e[mask]), residual=avg(r[mask]), correction=avg(d[mask]))
    for i, state in enumerate(CHANNELS[:4]):
        delta = p["delta_raw"][..., i]
        actual = p["delta_final"][..., i]
        nonzero = np.any(abs(p["innovation"]) > near, axis=-1)
        add("projection", state=state, raw=avg(delta), final=avg(actual), projection=avg(actual-delta),
            abs_raw=avg(abs(delta)), abs_final=avg(abs(actual)), abs_projection=avg(abs(actual-delta)),
            nonzero_n=nonzero.sum(), p05=np.quantile(actual[nonzero], .05), median=np.median(actual[nonzero]),
            p95=np.quantile(actual[nonzero], .95))
        for j, feature in enumerate(CHANNELS):
            k = p["gain"][..., i, j]
            physical = k * sy[i]/sx[j]
            term = k * p["innovation"][..., j] * sy[i]
            add("contribution", state=state, feature=feature, k=avg(k), abs_k=avg(abs(k)), k_sd=k.std(),
                physical=avg(physical), abs_physical=avg(abs(physical)), term=avg(term), abs_term=avg(abs(term)))


def summarize(target, f, split, panel, fitted, data, cfg, weight):
    days = data["days"][split]
    mx, sx, my, sy = map(np.asarray, data["scales"])
    tables = defaultdict(list)
    schedule = schedule_groups(cfg, days)
    if split == "validation":
        grid = []
        for i in range(101):
            losses = [avg(abs((i*p["A"][..., 0].astype(float)+(100-i)*p["B"][..., 0])/100-p["y"][..., 0]))
                      for p in panel.values()]
            grid.append((avg(losses), abs(i-50), i))
        weight = min(grid)[2] / 100
        write(target/"fusion.json", dict(weight_A=weight, validation_grid=grid))
    require(weight is not None, "validation lock")
    for seed, p in panel.items():
        def add(table, **row):
            tables[table].append(dict(freq=f, split=split, seed=seed, **row))

        truth = p["y"]
        methods = [a for a in "ABCE" if a in p]
        errors = {}
        for a in methods:
            pred, raw = p[a], p[a+"_raw"]
            residual = pred[..., 3]-pred[..., 2]-pred[..., 0]+pred[..., 1]
            require(np.max(abs(residual)) < 1e-4, (a, abs(residual).max()))
            metrics = score(pred[..., 0], truth)
            errors[a] = abs(pred[..., 0].astype(float)-truth[..., 0])
            add("metrics", model=a, **metrics, four_mae=avg(abs(pred-truth)),
                neg=avg(pred < 0), below=avg(pred < p["x"][..., :4]), residual=avg(abs(residual)),
                max_residual=np.max(abs(residual)), projection=avg(abs(raw-pred)), raw_mae=avg(abs(raw-truth)),
                **{ch: avg(abs(pred[..., j]-truth[..., j])) for j, ch in enumerate(CHANNELS[:4])})
        for pair in PAIRS:
            if not set(pair).issubset(methods):
                continue
            for j, date in enumerate(days+["all"]):
                sl = slice(j*277, (j+1)*277) if date != "all" else slice(None)
                a, b = [avg(errors[k][sl]) for k in pair]
                add("paired", pair=pair, date=date, left=a, right=b, difference=a-b,
                    relative=(a-b)/b if b else None, win=int(a < b), tie=int(a == b))
        a, b, y = [p[k][..., 0].astype(float) for k in ("A", "B", "y")]
        refs, fallback = reference(p, fitted)
        add("complement", corr=corr(a-y, b-y), opposite=avg((a-y)*(b-y) < 0),
            bracket=avg((a-y)*(b-y) <= 0), win_a=avg(errors["A"] < errors["B"]),
            win_b=avg(errors["B"] < errors["A"]), ties=avg(errors["A"] == errors["B"]), **fallback)
        refs.update(equal=(a+b)/2, validation_blend=weight*a+(1-weight)*b,
                    oracle=np.where(errors["A"] <= errors["B"], a, b))
        for name, pred in refs.items():
            add("baselines", method=name, **score(pred, truth))
        for name in ["C", *[k for k in p if k.startswith("cf_")]]:
            add("interventions", method=name, **score(p[name][..., 0], truth), four_mae=avg(abs(p[name]-truth)))
        for name, forecast in (("q", p["expected"]*sx+mx), ("mean", fitted["xmean"]), ("lag", p["prev"])):
            residual = forecast-p["x"]
            for j, channel in enumerate(CHANNELS):
                for group, mask in (("all", slice(None)), ("empty", p["x"][..., 5] == 0),
                                    ("observed", p["x"][..., 5] > 0)):
                    values = residual[..., j][mask]
                    add("expectation", feature=channel, method=name, records=group, n=values.size, **error(values))
        directions(p, sx, sy, fitted, schedule, add)
        for j, date in enumerate(days):
            sl = slice(j*277, (j+1)*277)
            np.savez_compressed(target/f"{split}_{date}_{seed}.npz",
                                **{k: p[k][sl, :, 0] for k in methods},
                                e=p["innovation"][sl, :, 0], r=(y-a)[sl], k=p["gain"][sl, :, 0],
                                delta_raw=p["delta_raw"][sl], delta_final=p["delta_final"][sl])
    for k in [*methods, "x", "delta_final"]:
        for j, date in enumerate(days):
            sl = slice(j*277, (j+1)*277)
            sd = np.stack([p[k][sl] for p in panel.values()]).std(axis=0, dtype=float, ddof=1)
            for c in range(sd.shape[-1]):
                tables["variation"].append(dict(freq=f, split=split, date=date, variable=k, channel=CHANNELS[c],
                                                 n=len(sd)*sd.shape[1], mean_sd=avg(sd[..., c]),
                                                 sd_p95=np.quantile(sd[..., c], .95)))
    for table, rows in tables.items():
        pd.DataFrame(rows).to_csv(target/f"{split}_{table}.csv", index=False)
    return weight
