"""Independent post-publication replay and additive, paired physical-error accounting."""
from collections import defaultdict

import numpy as np
import torch

from MSTT.data.local_calibration import Windows, fit_scaler, load_day, normalized
from MSTT.local_protocol import (
    N, OUT, POINTS, SEEDS, SIDES, SIZE, W, atomic, checked, inventory, package, product_of, read,
    ref, require, selection, split_days, write)
from MSTT.local_training import BEST, HISTORY, initial_check, initialize, selected
from MSTT.model.functional_routing import digest as state_hash
from MSTT.time_calendar import load_calendar
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import table

EPS = 1e-6
CUTS = [1, 2, 3, 5, 10, 20]


def packed(path, **data):
    with atomic(path) as stream:
        np.savez_compressed(stream, **data)
    return ref(path)


@torch.inference_mode()
def replay(job, folder, tick):
    key, f = job["key"], job["frequency"]
    directory = OUT/job["result_rel"]
    receipt = read(product_of("archive", key))
    require(receipt["cpu2_verified"] and receipt["files"] == inventory(directory), key)
    model, winner = selected(job, directory)
    init = initialize(job)
    original = read(directory/"initialization.json")
    require(original["state"] == state_hash(init.state_dict().items()), "initial model")
    result = dict(key=key, winner=winner, files={}, checks={}, parameters=original["parameters"],
                  initial=original, trained=state_hash(model.state_dict().items()),
                  history=ref(directory/HISTORY), checkpoint=ref(directory/BEST))
    for split in SIDES:
        doc = package(f, split == "test")
        data = Windows(doc, split, job["input_dim"])
        initial = initial_check(init, data)
        if split != "test":
            require(initial == original[split], split)
        moved, checks = 0, {}
        for j, seed in enumerate((42,) if split == "train" else SEEDS):
            tick(f"{split}/{seed}")
            start, stop = data.per_seed*j, data.per_seed*(j+1)
            chunks = []
            for i in range(start, stop, 32):
                p, a, _ = data.forward(model, slice(i, min(stop, i+32)))
                chunks.append(torch.cat((p[..., None], a), -1))
            values = torch.cat(chunks).cpu().numpy()
            require(np.isfinite(values).all(), key)
            if split != "train":
                path = directory/f"predictions/seed_{seed}"/(split+".npy")
                require(np.array_equal(np.load(path), values[..., 0]), path)
            total = 0.
            for d, row in enumerate(data.days[start//W:stop//W]):
                raw = load_day(row)
                a, t, c, y = (raw[..., k].astype(float) for k in (0, 1, 2, -1))
                v = values[d*W:(d+1)*W]
                p, action = v[..., 0].astype(float), v[..., 1:]
                g = action[..., 0].astype(float)
                if job["head"] == "R3":
                    correction = g
                else:
                    require(np.all((action >= 0) & (action <= 1)), "bounded coefficients")
                    correction = g*(c-t) if job["head"] == "R1" else g*(c-a)-action[..., 1]*(t-a)
                require(np.all(abs(p-(t+correction)) <= 5e-7*(1+abs(t)+abs(c)+abs(a)+abs(g))), "head formula")
                moved += int((abs(p-(t if job["head"] == "R3" else t+(c-t)/3)) > EPS).sum())
                total += float(abs(p-y).sum())
                result["files"][row["tag"]] = packed(folder/"points"/(row["tag"]+".npz"),
                                                     P=v[..., 0], action=action)
            checks[str(seed)] = dict(absolute_error=total, n=len(values)*N)
            if split != "train":
                saved = read(directory/(split+"_metrics.json"))["seeds"][str(seed)]
                require(saved["n"] == len(values)*N and abs(total-saved["absolute_error"]) < 1e-5, key)
        result["checks"][split] = dict(initial=initial, changed=moved, seeds=checks)
        del data
    require(len(result["files"]) == 65 and result["trained"] != original["state"]
            and result["checks"]["train"]["changed"] > 0, "no training effect")
    write(folder/"replay.json", result)
    return folder/"replay.json"


def distribution(x, prefix):
    quantiles = np.quantile(x, [.05, .25, .5, .75, .95])
    return {prefix+"_"+k: float(v) for k, v in zip(
        ("mean", "sd", "p05", "p25", "p50", "p75", "p95"), [x.mean(), x.std(), *quantiles])}


def ratios(r, d, x, p, g):
    moved = abs(d) > EPS
    valid = abs(r) > EPS
    same = (r*d > 0) & moved & valid
    reverse = moved & valid & ~same
    accurate = moved & ~valid
    crossed = same & (abs(d) > abs(r))
    too_far = same & (abs(d) > 2*abs(r))
    good, harm = np.maximum(g, 0), np.maximum(-g, 0)
    require(abs(good.sum()-harm.sum()-g.sum()) < 1e-5, "benefit decomposition")
    require(abs(harm.sum()-sum(harm[m].sum() for m in (reverse, accurate, too_far, ~moved))) < 1e-5,
            "harm decomposition")
    eligible = (moved & valid).sum()
    return dict(moved=moved.sum(), coverage=moved.mean(), zero=(~moved).sum(), up=(d > EPS).sum(),
                down=(d < -EPS).sum(), nonzero_residual=valid.sum(), eligible=eligible,
                hit_rate=same.sum()/eligible if eligible else None,
                direction_hits=same.sum(), moved_correct=accurate.sum(), reverse=reverse.sum(),
                magnitude_gt_residual=(abs(d) > abs(r)).sum(), overshoot=crossed.sum(),
                worse_overshoot=too_far.sum(), improved=(g > EPS).sum(),
                damaged=(g < -EPS).sum(), ties=(abs(g) <= EPS).sum(),
                conditional_mae=abs(r-d)[moved].mean() if moved.any() else None,
                good=good.sum(), harm=harm.sum(), reverse_harm=harm[reverse].sum(),
                correct_harm=harm[accurate].sum(), overshoot_harm=harm[too_far].sum(),
                tiny_action_harm=harm[~moved].sum(), negative=(p < 0).sum(), negative_amount=np.maximum(0, -p).sum(),
                below_observed=(p < x).sum(), shortfall=np.maximum(0, x-p).sum())


def effects(job, action, a, t, c, p, g):
    d = p-t
    result = {}
    names = {"R1":["lambda"], "R2":["alpha", "beta"], "R3":["delta"]}[job["head"]]
    for name, col in zip(names, action.T, strict=True):
        result.update(distribution(col, name))
        if name != "delta":
            result[name+"_zero"] = (col == 0).mean()
            result[name+"_one"] = (col == 1).mean()
    if job["head"] == "R2":
        left, right = action[:, 0]*(c-a), -action[:, 1]*(t-a)
        flip = (d*(c-t) < 0) & (abs(d) > EPS) & (abs(c-t) > EPS)
        result.update(**distribution(left, "term1"), **distribution(right, "term2"),
                      cancellation=(left*right < 0).mean(),
                      cancelled_amount=(abs(left)+abs(right)-abs(left+right)).mean(),
                      flips=flip.sum(), flip_rate=flip.mean(), flip_net=g[flip].sum())
    if job["head"] == "R3":
        outside = (p < np.minimum(t, c)) | (p > np.maximum(t, c))
        result.update(abs_delta=abs(action[:, 0]).mean(), outside=outside.sum(), outside_net=g[outside].sum(),
                      outside_good=np.maximum(g[outside], 0).sum(), outside_harm=np.maximum(-g[outside], 0).sum())
    return result


def strata(rows, t, x, c, q, y, masks):
    hours = np.repeat(np.tile(np.arange(11, 288)//12, len(rows)), N)
    groups = dict(rest=np.repeat([r["rest"] for r in rows], SIZE), hour=hours,
                  edge=np.tile(np.arange(N), len(rows)*W), X=np.searchsorted(CUTS, x, side="right"),
                  T=np.searchsorted(CUTS, t, side="right"), X_ge5=(x >= 5).astype(int),
                  T_ge20=(t >= 20).astype(int), post_Y_ge20=(y >= 20).astype(int),
                  gap=np.searchsorted([.1, .5, 1, 2, 5], abs(c-t), side="right"),
                  innovation=np.searchsorted([.1, .5, 1, 2, 5], abs(x-q), side="right"))
    groups.update({"AFR-"+k: v for k, v in masks.items()})
    return groups


def risk(out, info, days, groups, a, t, c, y, p, action):
    sets = [("all", "all", slice(None))]
    for j, row in enumerate(days):
        sets.append(("date", row["date"], slice(j*SIZE, (j+1)*SIZE)))
    for key in ("rest", "T"):
        sets.extend((key, int(v), groups[key] == v) for v in np.unique(groups[key]))
    for axis, level, select in sets:
        r, gap, d = (arr[select] for arr in (y-t, c-t, p-t))
        g = abs(r)-abs(r-d)
        eligible = (abs(r) > EPS) & (abs(gap) > EPS)
        item = dict(**info, axis=axis, level=level, n=len(r), eligible=eligible.sum(),
                    same_direction=(r[eligible]*gap[eligible] > 0).mean() if eligible.any() else None,
                    H_gain=(abs(r)-abs(r-gap/3)).mean(), learned_gain=g.mean(),
                    harm=np.maximum(-g, 0).sum(), **distribution(abs(gap), "gap"))
        for name, v in zip("ATC", [a, t, c]):
            residual = y[select]-v[select]
            item.update({name+"_bias": -residual.mean(), name+"_mae": abs(residual).mean()})
            item.update(distribution(residual, name+"_residual"))
        for j, coeff in enumerate(action[select].T):
            item.update(distribution(coeff, "output"+str(j)))
        out.append(item)


def aggregate(totals, spec, groups, absolute, error, action):
    columns = [absolute, error, *action.T]
    for axis, idx in groups.items():
        counts = np.bincount(idx)
        sums = [np.bincount(idx, weights=x) for x in columns]
        require(counts.sum() == len(error) and abs(sums[1].sum()-error.sum()) < 1e-4
                and abs(sums[0].sum()-absolute.sum()) < 1e-4, axis)
        key = (*spec, axis)
        vec = np.stack((counts, *sums), 1)
        if key not in totals:
            totals[key] = np.zeros_like(vec)
        if len(totals[key]) < len(vec):
            totals[key] = np.pad(totals[key], ((0, len(vec)-len(totals[key])), (0, 0)))
        totals[key][:len(vec)] += vec


def score(tables, totals, info, days, values, masks, groups, base, pred, action, job):
    a, t, c, x, q, y = values
    r, d = y-t, pred-t
    original, error = abs(r), abs(y-pred)
    gain = original-error
    require(np.allclose(gain, abs(r)-abs(r-d), atol=1e-10, rtol=0), "point accounting")
    result = dict(**info, n=len(r), error=error.sum(), original=original.sum(), mae=error.mean(),
                  gain=gain.mean(), net=gain.sum(), relative=gain.sum()/original.sum(),
                  **ratios(r, d, x, pred, gain))
    require(abs(result["error"]+result["net"]-result["original"]) < 1e-5, "aggregate error")
    if job and info["policy"] == "all":
        result.update(effects(job, action, a, t, c, pred, gain))
        flip = ((c-t)*d < 0) & (abs(c-t) > EPS) & (abs(d) > EPS)
        examples = [("good", gain.argmax()), ("harm", gain.argmin())]
        if flip.any():
            examples.append(("flip", np.argmax(np.where(flip, abs(gain), -1))))
        for label, i in examples:
            if (label == "good" and gain[i] <= EPS) or (label == "harm" and gain[i] >= -EPS):
                continue
            day = days[i//SIZE]
            tables["examples"].append(dict(**info, kind=label, date=day["date"], slot=11+i%SIZE//N,
                         edge_index=i%N, A=a[i], T=t[i], C=c[i], X=x[i], q=q[i], Y=y[i], P=pred[i],
                         gain=gain[i], action=action[i].tolist(), tag=day["tag"]))
    tables["scores"].append(result)
    for row, v, e in zip(days, gain.reshape(-1, SIZE), error.reshape(-1, SIZE), strict=True):
        tables["days"].append(dict(**info, date=row["date"], rest=row["rest"], n=SIZE, mae=e.mean(),
                                   gain=v.mean(), good=np.maximum(v, 0).sum(), harm=np.maximum(-v, 0).sum()))
    for g, labels in masks.items():
        if info["expert"] not in ("-", g):
            continue
        mask = labels == 4
        for k, subset in (("Q4", mask), ("other", ~mask)):
            n = subset.sum()
            diff = gain[subset].sum()
            tables["q4"].append(dict(**info, mask=g, subset=k, n=n, share=n/len(r),
                        original_share=original[subset].sum()/original.sum(), mae=error[subset].sum()/n,
                        base_mae=original[subset].sum()/n, gain=diff/n, impact=diff/len(r),
                        net=diff, good=np.maximum(gain[subset], 0).sum(), harm=np.maximum(-gain[subset], 0).sum()))
        if info["expert"] == g:
            ref_error = abs(y-base)
            require(np.array_equal(pred[~mask], base[~mask])
                    and abs((ref_error-error).mean()-mask.mean()*(ref_error[mask]-error[mask]).mean()) < 1e-9,
                    "Q4 contribution")
    aggregate(totals, (info["split"], info["model"], info["policy"], info["expert"]),
              groups, original, error, action)


def analyze(key, job, folder, parents, tick):
    f = job["frequency"] if job else key
    lock = selection(f)
    docs = [package(f), package(f, True)]
    require(docs[0]["source"] == docs[1]["source"] and docs[0]["edges"] == docs[1]["edges"], "source")
    target = {}
    detail = {}
    tables, totals = defaultdict(list), {}
    if job:
        run = read(product_of("replay", key))
        require(run["winner"] == lock["winners"][key], key)
    else:
        require(fit_scaler(docs[0]["rows"]) == docs[0]["scaler"], "training-only scaler")
        write(folder/"source.json", dict(prepare=docs[0], test=docs[1], selection=lock))
    available = {}
    for split in SIDES:
        doc = docs[int(split == "test")]
        rows = [r for r in doc["rows"] if r["split"] == split]
        require([r["tag"] for r in rows] == [x[-1] for x in split_days(doc["dates"], [split])]
                and len(rows)*SIZE == POINTS[split], split)
        stage = "test_q" if split == "test" else "cache_q"
        mask_sources = {}
        for g in "CE":
            group = g+"_"+f
            if stage+"/"+group in parents:
                source = read(product_of(stage, group))
                mask_sources[g] = source
                if not job:
                    write(folder/(stage+"_"+group+".json"), source)
        available[split] = sorted(mask_sources)
        slab = None if job else np.load(checked(doc["arrays"][split]), mmap_mode="r")
        for seed in ((42,) if split == "train" else SEEDS):
            tick(f"{split}/{seed}")
            days = [r for r in rows if r["seed"] == seed]
            parts = []
            labels = defaultdict(list)
            outputs = []
            for row in days:
                tag = row["tag"]
                raw = load_day(row)
                parts.append(raw[..., [0, 1, 2, 3, 9, 15]].reshape(SIZE, 6))
                qs = {}
                for g, src in mask_sources.items():
                    qs[g] = np.load(checked(src["masks"][tag]))
                    require(qs[g].shape == (W, N) and int((qs[g] == 4).sum()) == src["proof"][tag]["q4"], tag)
                    labels[g].append(qs[g].ravel())
                if job:
                    with np.load(checked(run["files"][tag])) as z:
                        outputs.append(np.column_stack((z["P"].ravel(), z["action"].reshape(SIZE, -1))))
                else:
                    i = rows.index(row)*W
                    z = slab[i:i+W]
                    require(np.array_equal(normalized(raw, doc["scaler"]), z[..., :24])
                            and np.array_equal(raw[..., :3], z[..., 24:27])
                            and np.array_equal(raw[..., -1], z[..., 27])
                            and row["rest"] == int(load_calendar()[row["date"]]["arranged_rest"])
                            and target.setdefault(row["date"], row["target_sha"]) == row["target_sha"], tag)
                    detail[tag] = packed(folder/"points"/(tag+".npz"), A=raw[..., 0], T=raw[..., 1], C=raw[..., 2],
                                         X=raw[..., 3:9], q=raw[..., 9:15], Y=raw[..., -1],
                                         **{"AFR_"+g: m for g, m in qs.items()})
            values = np.concatenate(parts).astype(float).T.copy()
            a, t, c, x, q, y = values
            masks = {g: np.concatenate(parts) for g, parts in labels.items()}
            groups = strata(days, t, x, c, q, y, masks)
            h = t+(c-t)/3
            common = dict(frequency=f, split=split, seed=seed)
            def record(name, p, action, policy="all", expert="-", base=None):
                info = dict(**common, model=name, policy=policy, expert=expert)
                score(tables, totals, info, days, values, masks, groups, base, p, action, job)
            if job:
                v = np.concatenate(outputs).astype(float)
                p, action = v[:, 0], v[:, 1:]
                record(job["arm"], p, action)
                require(abs(tables["scores"][-1]["error"]-run["checks"][split]["seeds"][str(seed)]["absolute_error"])
                        < 1e-5, "same-key archived error")
                if key == lock["chosen"]:
                    risk(tables["risk"], common, days, groups, a, t, c, y, p, action)
                for g, labels in masks.items():
                    m = labels == 4
                    for policy, base in (("only", t), ("mixed", h)):
                        switched = np.where(m, p, base)
                        require(np.array_equal(switched[m], p[m]), "Q4 identity")
                        record(job["arm"], switched, np.empty((len(p), 0)), policy, g, base)
            else:
                controls = dict(A=a, T=t, C=c, H=h, nominal=t+((x-.1*a)-(t-a))/3,
                                expected=t+((x-q)-(t-a))/3, constant=t+lock["constant"]["coefficient"]*(c-t))
                empty = np.empty((len(t), 0))
                for name, pred in controls.items():
                    record(name, pred, empty)
                for g, labels in masks.items():
                    m = labels == 4
                    w = read(product_of("cache_q", g+"_"+f))["constant"]["coefficient"]
                    for name, fixed in (("H", h), ("constant_Q4", t+w*(c-t))):
                        record(name, np.where(m, fixed, t), empty, "only", g, t)
                    record("constant_Q4", np.where(m, t+w*(c-t), h), empty, "mixed", g, h)
    for (split, name, policy, expert, axis), cells in totals.items():
        require(cells[:, 0].sum() == POINTS[split], (axis, split))
        for j, cell in enumerate(cells):
            n, original, error = cell[:3]
            if n:
                tables["groups"].append(dict(frequency=f, split=split, model=name, policy=policy, expert=expert,
                            axis=axis, level=docs[0]["edges"][j] if axis == "edge" else j, n=int(n),
                            original=original, error=error, mae=error/n, gain=(original-error)/n,
                            output0=cell[3]/n if len(cell) > 3 else None, output1=cell[4]/n if len(cell) > 4 else None))
    for row in tables["examples"]:
        row["edge_id"] = docs[0]["edges"][row["edge_index"]]
    for name, rows in tables.items():
        if rows:
            table(folder/(name+".csv"), rows)
    result = dict(key=key, frequency=f, available=available, support=POINTS, epsilon=EPS, detail=detail,
                  scores=len(tables["scores"]), files=inventory(folder))
    write(folder/"index.json", result)
    return folder/"index.json"
