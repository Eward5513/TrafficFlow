"""Additional diagnostics on validation and test only. Keep the original float32 comparisons."""
from collections import defaultdict
from itertools import combinations
import json
import hashlib
import os
import time

import numpy as np

from .compact_io import (Checks, CONS, DAYS, FAMILIES, G, MASS, METRICS, PRED, ROUTES,
                         encoded, need, seeds, sha)

ACTIONS = ("single", "remove", "boost10", "boost25")
CASE_NAMES = ("F1_miss", "R_correct_help", "R_correct_hurt", "high_help", "high_hurt",
              "C3_upper", "C3_weight")
PAIRS = tuple(combinations(range(3), 2))


def total(x):
    return x.sum(dtype=np.float64)


def effects(gain):
    benefit = total(np.maximum(gain, 0))
    harm = total(np.maximum(-gain, 0))
    return dict(n=gain.size, benefit=benefit, harm=harm, gain=total(gain))


def errors(pred, truth):
    ae = abs(pred - truth[..., None, :])
    return np.stack((ae[..., 0, 0], ae[..., 0, :].mean(-1) + .5*ae[..., 1, :].mean(-1)), -1)


def load_day(src, f, split, date, seed, qc):
    start = 277*DAYS[split].index(date)
    key = f"{f}/main/{split}/{seed}/{date}/points.npz"
    parts = src.blocks[key]
    need(parts, key)
    use = {"sample", "slot", "rest", "dow", "y", "obs", "S1", "S2", "Joint", "R", "E",
           "Joint_candidates", "S1_candidates", "oracle_J_I", "oracle_J_w", "oracle_J_mix",
           "oracle_I_mix", "oracle_I_single", "oracle_J_single", "S2_schedule",
           "Joint_post_projection_counterfactual", "R_post_projection_counterfactual",
           "post_projection_counterfactual_I_mix", "post_projection_counterfactual_J_mix",
           "loss_candidate_error", "loss_R", "loss_S1", "loss_Joint", "loss_S2"}
    use.update(r+"_"+k for r in ROUTES for k in ("w", *ACTIONS[1:]))
    d, offsets = {}, []
    count = 0
    for offset, path in parts:
        v = src.files[path]
        size = v["windows"]
        need(offset == count and v["first"] == start+offset and v["last"] == start+offset+size-1
             and size > 0 and count+size <= 277 and v["axis"] == 0
             and path == key[:-4]+f"_{offset:03}.npz", path)
        schema = src.schemas[str(v["schema"])]
        need(all(shape[0] == size and (shape[1:] == [] if k in ("sample", "slot", "dow", "rest")
                 else shape[1] == 1406) for k, (_, shape) in schema.items()), path)
        block = src.arrays(path, use)
        if not d:
            d = {k: np.empty((277, *x.shape[1:]), dtype=x.dtype) for k, x in block.items()}
        need(block.keys() == d.keys(), path)
        for k, x in block.items():
            need(x.shape[1:] == d[k].shape[1:] and x.dtype == d[k].dtype, (path, k))
            d[k][offset:offset+size] = x
        offsets.append(offset)
        count += size
    cal = src.calendar[date]
    need(count == 277 and np.array_equal(d["sample"], np.arange(start, start+277))
         and np.array_equal(d["slot"], np.arange(11, 288)) and np.all(d["rest"] == int(cal["arranged_rest"]))
         and np.all(d["dow"] == int(cal["dow"])) and d["y"].shape == (277, 1406, 4)
         and d["obs"].shape == (277, 1406, 2), key)
    need(("E" in d) == (src.replays[f, split, seed]["E_issue"] is None), (key, "TimeE"))
    if not src.paired[f, split]:
        d.pop("E", None)
    else:
        need("E" in d, key)
    for role in ROUTES:
        w = d[role+"_w"]
        need(w.shape == (277, 1406, 3) and w.min() >= 0, (key, role))
        qc.check("weight_mass", w.sum(-1)-1, MASS, [key, role])
        p = d["S1_candidates" if role == "S2" else "Joint_candidates"]
        need(p.shape == (277, 1406, 3, 2, 4), key)
        field = "S2" if role == "S2" else role+"_post_projection_counterfactual"
        qc.check("mix", (p*w[..., None, None]).sum(2)-d[field], PRED, [key, role])
        pre = "oracle_" if role == "S2" else "post_projection_counterfactual_"
        bound = np.stack([d[pre+x+"_mix"] for x in METRICS], -1)
        qc.check("oracle_bound", np.maximum(0, bound-errors(d[field].astype(float), d["y"])),
                 PRED, [key, role])
    for k in (*ROUTES, "S1", "S1_candidates", "Joint_candidates"):
        z = d[k][..., 0, :]
        qc.check("conservation", z[..., 3]-z[..., 2]-z[..., 0]+z[..., 1], CONS, [key, k])
    p, y, pred = d["S1_candidates"], d["y"], d["S2"]
    qc.check("equal", p.mean(2)-d["S1"], PRED, [key])
    lo, hi = p.min(2), p.max(2)
    qc.check("interval", np.maximum(0, np.maximum(lo-pred, pred-hi)), PRED, [key])
    imix = np.maximum(0, np.maximum(lo[..., 0, 0].astype(float)-y[..., 0],
                                   y[..., 0].astype(float)-hi[..., 0, 0]))
    qc.check("I_oracle", d["oracle_I_mix"]-imix, 1e-10, [key])
    jw = d["oracle_J_w"]
    need(jw.min() >= -1e-10, key)
    qc.check("J_weights", jw.sum(-1)-1, 1e-10, [key])
    cost = errors((p*jw[..., None, None]).sum(2), y)
    for j, k in enumerate(("I", "J")):
        qc.check("J_joint_solution", cost[..., j]-d[("oracle_J_I", "oracle_J_mix")[j]], 1e-10, [key, k])
        qc.check("single_bound", np.maximum(0, d["oracle_"+k+"_mix"]-d["oracle_"+k+"_single"]),
                 1e-10, [key, k])
    return d, offsets


def groups(cls, obs):
    bins = np.searchsorted([1, 3, 5, 10], obs, side="right")
    yield G[0], np.ones(obs.shape, bool)
    for c in range(4):
        yield G[c+1], np.broadcast_to(cls == c, obs.shape)
    yield G[5], (cls == 3) & (obs >= 5)
    for i in range(5):
        yield G[6+i], (cls == 3) & (bins == i)


def check_support(src, f, split, date, seed, d, net, masks):
    path = f"{f}/daily/{split}/{date}/{seed}/support.csv"
    expected = {(r["group"],int(r["level"])):r for r in src.rows(path)}
    def check(g, mask):
        mask = np.broadcast_to(mask, (277,1406))
        n = int(mask.sum())
        if n:
            r = expected.pop(g)
            need(n == int(r["n"]) and np.packbits(mask.any(0)).tobytes().hex() == r["road_bits"]
                 and np.packbits(mask.any(1)).tobytes().hex() == r["window_bits"], (path,g))
    for g, mask in masks:
        check(g, mask)
    obs = np.searchsorted([1,3,5,10], d["obs"][...,0], side="right")
    fields = dict(obs=obs, cls_obs=net["cls"]*10+obs, zero_bin=net["zero_bin"], decile=net["decile"],
                  count=np.searchsorted([1,3,5,10], d["obs"][...,1], side="right"),
                  period=np.searchsorted([72,120,192,240], d["slot"], side="right")[:,None],
                  rest=d["rest"][:,None], true_zero=(d["y"][...,0] == 0).astype(int))
    for k, codes in fields.items():
        for i in np.unique(codes):
            if (k, int(i)) not in G:
                check((k, int(i)), codes == i)
    need(not expected, (path, list(expected)))


def ranks(x):
    ordered = np.sort(x, axis=2)
    return x.argmin(2), ordered[:, :, 1]-ordered[:, :, 0]


def view(w, loss, obs):
    best, gap = ranks(loss)
    return dict(best=best, gap=gap, tie=(w == w.max(-1, keepdims=True)).sum(-1) > 1, obs=obs)


def denominators(rows, a, b, cls, role, axis, left, right):
    # Intersection of four unique decisions and a change in best candidate.
    unique = ~(a["tie"] | b["tie"])
    obs = a["obs"] != b["obs"]
    for j, metric in enumerate(METRICS):
        gap = np.minimum(a["gap"][..., j], b["gap"][..., j])
        changed = (a["best"][..., j] != b["best"][..., j]) & unique & (gap > 0)
        for subset, mask in (("all", changed), ("obs_changed", changed & obs), ("gt1", changed & (gap > 1))):
            counts = np.bincount(cls[np.nonzero(mask)[1]], minlength=4)
            for c, n in enumerate(counts):
                rows.append(dict(axis=axis, left_seed=left, right_seed=right, cls=c, role=role,
                                 metric=metric, subset=subset, follow_n=n))


def add_changes(src, f, split, date, seed, views, prior, rows):
    cls = src.network[f]["cls"]
    others = [day for day in DAYS[split] if day < date and
              src.calendar[day]["arranged_rest"] == src.calendar[date]["arranged_rest"]]
    if others:
        a, b = (src.arrays(f"{f}/daily/{split}/{day}/{seed}/hours.npz") for day in (others[-1], date))
    for role, z in views.items():
        for other, x in prior.items():
            denominators(rows, x[role], z, cls, role, "seed", other, seed)
        denominators(rows, {k: v[:-1] for k, v in z.items()}, {k: v[1:] for k, v in z.items()},
                     cls, role, "adjacent_slot", seed, seed)
        if others:
            def hour(data):
                return view(*(data[role+"_"+suffix] for suffix in ("w", "candidate", "obs")))
            denominators(rows, hour(a), hour(b), cls, role, "same_road_hour_rest", seed, seed)
    prior[seed] = views


def examples(rows, d, net, offsets, prefix, old, new, high, hi, date, seed):
    y = d["y"][..., 0]
    eligible = net["eligible"]
    top = {k: d[k+"_w"].argmax(2) for k in ROUTES}
    tied = {k: (d[k+"_w"] == d[k+"_w"].max(-1, keepdims=True)).sum(2) > 1 for k in ROUTES}
    i = {k: abs(d[k][..., 0, 0]-y) for k in (*ROUTES, "S1", "S2_schedule", "E") if k in d}
    r_gain, s_gain = i["Joint"]-i["R"], i["S2_schedule"]-i["S2"]
    n, g = new[0][..., 0], new[1][..., 0]
    miss = (g > 1) & (eligible[np.arange(1406), n] == 1) & (
        np.take_along_axis(d["S2_w"], n[..., None], 2)[..., 0] < d["S2_w"].max(2))
    o = old[0][..., 0]
    correct = ((old[1][..., 0] > 1) & ~tied["Joint"] & ~tied["R"] & (top["Joint"] != o) & (top["R"] == o))
    upper, weight = y-hi, hi-d["S2"][..., 0, 0]
    c3 = (net["cls"] == 3) & (d["obs"][..., 0] >= 5) & (upper > 0)
    masks = ((miss, g), (correct & (r_gain > 0), r_gain), (correct & (r_gain < 0), -r_gain),
             (high & (s_gain > 0), s_gain), (high & (s_gain < 0), -s_gain),
             (c3 & (upper > weight), upper), (c3 & (upper < weight), weight))
    for name, (mask, score) in zip(CASE_NAMES, masks):
        if not mask.any():
            continue
        v = score[mask]
        for typ, x in (("typical", np.partition(v, (len(v)-1)//2)[(len(v)-1)//2]), ("extreme", v.max())):
            w, road = divmod(int((mask & (score == x)).argmax()), 1406)
            begin = offsets[np.searchsorted(offsets, w, side="right")-1]
            key = w, road
            row = dict(case=name, example=typ, score=x, date=date, seed=seed, sample_index=d["sample"][w],
                       target_slot=d["slot"][w], road_id=net["road_id"][road], road=road, cls=net["cls"][road],
                       obs=d["obs"][key][0], count=d["obs"][key][1], y=y[key], within=w-begin,
                       path=f"{prefix}/points_{begin:03}.npz")
            for slot, e in enumerate(eligible[road]):
                row[f"slot{slot}"] = e
                for fam in FAMILIES:
                    row[f"{fam}_F{e}"] = d[fam+"_candidates"][key][slot, 0, 0]
                for role in ROUTES:
                    row[f"{role}_w{e}"] = d[role+"_w"][key][slot]
            for k, loss in i.items():
                row[k], row[k+"_I"] = d[k][key][0, 0], loss[key]
            rows.append(row)


def diagnostic(t, d, net, loss, branch, rank, masks):
    eligible = net["eligible"]
    cls = net["cls"]
    w = d["S2_w"]
    y = d["y"][..., 0]
    new, old = rank["S1"], rank["Joint"]
    # A single stage/family defines event membership for all comparisons.
    event = {}
    for family in FAMILIES:
        x = d[family+"_candidates"][..., 0]
        event[family] = ((x.max(2) < y[..., None]).astype("i1") -
                         (x.min(2) > y[..., None]).astype("i1"))
    for (group, level), mask in masks:
        key = dict(group=group, level=level)
        for role in ROUTES:
            weights = d[role+"_w"][mask]
            top = weights == weights.max(1, keepdims=True)
            t["rule"].append(dict(**key, role=role, n=len(weights),
                                  votes=total(top[:, 2]/top.sum(1)), unique=int((top[:, 2] & (top.sum(1)==1)).sum())))
        t["ji"].append(dict(**key, n=int(mask.sum()), J_I=total(d["oracle_J_I"][mask])))
        for axis, a, b in (("final", event["Joint"][..., 0], event["S1"][..., 0]),
                           ("raw", event["Joint"][..., 1], event["S1"][..., 1]),
                           *((fam, event[fam][..., 1], event[fam][..., 0]) for fam in FAMILIES)):
            matrix = np.bincount((3*(a[mask]+1)+b[mask]+1), minlength=9)
            need(matrix.sum() == mask.sum(), (group, level, axis))
            t["migration"].append(dict(**key, axis=axis, **{f"n{i}{j}": matrix[3*i+j]
                                                           for i in range(3) for j in range(3)}))
        for j, k in enumerate(METRICS):
            winner, gap = new[0][..., j], new[1][..., j]
            i, r = np.where(mask & (gap > 1))
            s = winner[i, r]
            expert = eligible[r, s]
            peak = w[i, r].max(1)
            chosen = w[i, r, s] == peak
            unique = (w[i, r] == peak[:, None]).sum(1) == 1
            categories = {"hit": chosen & unique, "tie": chosen & ~unique, "miss": ~chosen}
            need(sum(z.sum() for z in categories.values()) == len(s), (key, k))
            for ref in ("S1", "S2_schedule"):
                gain = loss[ref][i, r, j]-loss["S2"][i, r, j]
                for e in range(4):
                    for label, subset in categories.items():
                        take = subset & (expert == e)
                        t["s2_hits"].append(dict(**key, metric=k, expert=e, outcome=label, ref=ref,
                                                **effects(gain[take])))
            delta = loss["Joint"][..., j]-loss["R"][..., j]
            t["remainder"].append(dict(**key, metric=k, **effects(delta[mask & (old[1][..., j] <= 1)])))
        if group != "cls":
            continue
        for slot, e in enumerate(eligible[cls == level][0]):
            change = branch["Joint"][:, :, slot]-branch["S1"][:, :, slot]
            actual = loss["Joint"]-loss["S2"]
            for j, k in enumerate(METRICS):
                before = (old[0][..., j] == slot) & (old[1][..., j] > 1)
                after = (new[0][..., j] == slot) & (new[1][..., j] > 1)
                states = before*2+after
                for n, label in enumerate(("neither", "added", "lost", "retained")):
                    take = mask & (states == n)
                    detail = {}
                    for h, m in enumerate(METRICS):
                        for name, z in (("expert", change), ("S2", actual)):
                            for field, value in effects(z[..., h][take]).items():
                                if field != "n":
                                    detail[f"{name}_{m}_{field}"] = value
                    t["transition"].append(dict(cls=level, expert=e, metric=k, state=label,
                                                n=int(take.sum()), **detail))


def low_weights(t, d, cls, loss):
    for role in ROUTES:
        family = "S1" if role == "S2" else "Joint"
        for e in (0, 1):
            slots = e-(cls < e).astype(int)
            slots = np.maximum(slots, 0)
            i, r = np.where((cls != e) & (d[role+"_w"][:, np.arange(1406), slots] < .01))
            s = slots[r]
            for action in ACTIONS:
                src = d[family+"_candidates" if action == "single" else role+"_"+action]
                gain = loss[role][i, r]-errors(src[i, r, s], d["y"][i, r])
                for c in (-1, 0, 1, 2, 3, 5):
                    if c == e:
                        continue
                    sel = ((cls[r] == 3) & (d["obs"][i, r, 0] >= 5)) if c == 5 else cls[r] == c
                    group, level = G[0 if c == -1 else 5 if c == 5 else c+1]
                    vals = gain if c == -1 else gain[sel]
                    record = dict(group=group, level=level, role=role, expert=e, action=action, n=len(vals))
                    for j, k in enumerate(METRICS):
                        record.update({k+"_"+q: x for q, x in effects(vals[:, j]).items() if q != "n"})
                    t["low"].append(record)


def point_seed(src, f, split, date, seed, d, offsets, prior, qc, arrays):
    net = src.network[f]
    cls = net["cls"]
    y = d["y"]
    branch = {fam: errors(d[fam+"_candidates"], y[:, :, None]) for fam in FAMILIES}
    rank = {fam: ranks(z) for fam, z in branch.items()}
    loss = {k: errors(d[k], y) for k in (*ROUTES, "S1", "S2_schedule", "E", "loss_S1", "loss_R",
                                         "loss_Joint", "loss_S2") if k in d}
    loss["S1_selection"] = branch["S1"].mean(2)
    if "loss_candidate_error" in d:
        loss["loss_S1_selection"] = d["loss_candidate_error"]
    t = defaultdict(list)
    t["loss"] = {k: z.sum((0, 1), dtype=float).tolist() for k, z in loss.items()}
    masks = list(groups(cls, d["obs"][..., 0]))
    check_support(src, f, split, date, seed, d, net, masks)
    diagnostic(t, d, net, loss, branch, rank, masks)
    low_weights(t, d, cls, loss)
    views = {}
    for role in ROUTES:
        weights = d[role+"_w"]
        fam = "S1" if role == "S2" else "Joint"
        best, gap = rank[fam]
        views[role] = dict(best=best, gap=gap, tie=(weights==weights.max(-1, keepdims=True)).sum(2)>1,
                           obs=d["obs"][..., 0])
        arrays[f"{seed}_{role}_w"] = weights
    add_changes(src, f, split, date, seed, views, prior, t["follow"])
    for fam in FAMILIES:
        values = d[fam+"_candidates"][..., 0, 0]
        arrays[f"{seed}_{fam}_diff"] = np.stack([abs(values[..., a]-values[..., b]) for a, b in PAIRS], -1)
    hi = d["S1_candidates"][..., 0, 0].max(2)
    under = hi < y[..., 0]
    upper = np.where(under, y[..., 0].astype(float)-hi, 0.)
    weight = np.where(under, hi.astype(float)-d["S2"][..., 0, 0], 0.)
    qc.check("under_point", upper+weight-np.where(under, y[..., 0].astype(float)-d["S2"][..., 0, 0], 0.),
             1e-9, [f, split, date, seed])
    for (group, level), mask in masks[4:]:
        t["under"].append(dict(group=group, level=level, n=int(mask.sum()), opportunities=int((mask & under).sum()),
                               upper_gap=total(upper[mask]), weight_gap=total(weight[mask])))
    road = {k: loss[k][..., 0] for k in (*ROUTES, "S1", "S2_schedule", "E") if k in loss}
    road.update(bias=d["S2"][..., 0, 0]-y[..., 0], I_mix=d["oracle_I_mix"],
                under=under, upper=upper, weight=weight)
    for slot in range(3):
        road[f"w{slot}"] = d["S2_w"][..., slot]
        for j, k in enumerate(METRICS):
            road[f"{k}_gt1_{slot}"] = (rank["S1"][0][..., j] == slot) & (rank["S1"][1][..., j] > 1)
    arrays[f"{seed}_road"] = np.stack([x.sum(0, dtype=float) for x in road.values()])
    t["columns"] = list(road)
    examples(t["cases"], d, net, offsets, f"{f}/main/{split}/{seed}/{date}", rank["Joint"], rank["S1"],
             d["S2_w"].max(-1) >= .95, hi, date, seed)
    return t


def extract_day(args):
    src, work, f, split, date = args
    target = work/f/split/date
    target.mkdir(parents=True, exist_ok=True)
    marker = target/"complete.json"
    if marker.exists():
        seal = json.loads(marker.read_bytes())
        need(set(seal) == {"sums.json", "arrays.npz"}, target)
        for name, digest in seal.items():
            with (target/name).open("rb") as fd:
                need(hashlib.file_digest(fd, "sha256").hexdigest() == digest, target/name)
        return f, split, date, "verified resume"
    start = time.monotonic()
    qc, rows, prior, arrays = Checks(), {}, {}, {}
    for seed in seeds(split):
        d, offsets = load_day(src, f, split, date, seed, qc)
        if seed == 42:
            truth = d["y"]
        need(np.array_equal(d["y"], truth), (f, split, date, seed))
        rows[str(seed)] = point_seed(src, f, split, date, seed, d, offsets, prior, qc, arrays)
        del d
    payload = encoded(dict(checks=qc.items, seeds=rows, truth=sha(truth.tobytes())))
    with (target/"arrays.npz").open("wb") as fd:
        np.savez(fd, **arrays)
    (target/"sums.json").write_bytes(payload)
    seal = {"sums.json": sha(payload), "arrays.npz": sha((target/"arrays.npz").read_bytes())}
    tmp = target/"pending"
    tmp.write_bytes(encoded(seal))
    os.replace(tmp, marker)
    return f, split, date, f"{time.monotonic()-start:.1f}s"
