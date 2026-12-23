"""Block sums and exact tails for the prespecified rules. All arithmetic is float64."""
from pathlib import Path

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.frozen.evaluation import check, pack
from MSTT.high703.delivery import check_replay
from MSTT.high703.protocol import (DAYS, KEYS, SEEDS, heartbeat, joint, opening, read, record,
                                   replay, require, scores, sha, stable, update)
from .calibration import K, pool, read_day, sources

N = 277*1406
RULES = "E HIGH EQ FIX B_K HIGH-K EQ-K FIX-transfer FIX-recal".split()
BASE = [0]*4+[4]*5
SIDES = ("full", "oof", "test")
PARTS = "all low high C0 C1 C2 C3 C3_Xlt5 C3_Xge5 C2_Xlt5 X0 X1–2 X3–4 X5–9 X10+".split()
DETAIL = ("high", "C2", "C3", "C3_Xlt5")
GEOMETRY = ("n bias_E bias_F square_E square_F product distance under over covered error_E error_F "
            "error_P expert cancellation wrong wrong_loss overshoot overshoot_loss better worse").split()
CROSS = "n E direct B_K transfer same_q erased_n erased_gain recovered_n recovered_gain".split()


def groups(cls, x):
    high = cls >= 2
    masks = {k: np.broadcast_to(m, x.shape) for k, m in zip(PARTS[:7],
        [True, ~high, high, *(cls == i for i in range(4))])}
    masks.update(C3_Xlt5=(cls == 3) & (x < 5), C3_Xge5=(cls == 3) & (x >= 5),
                 C2_Xlt5=(cls == 2) & (x < 5))
    bins = np.searchsorted([0, 2, 4, 9], x)
    masks.update({name: high & (bins == i) for i, name in enumerate(PARTS[-5:])})
    return masks


def geometry(base, end, pred, y, alpha, masks):
    left, right, resid = base-y, end-y, pred-y
    a, b, p = abs(left), abs(right), abs(resid)
    gain, step = a-p, pred-base
    wrong = (gain < 0) & (step*left >= 0)
    over = (gain < 0) & ~wrong
    product = left*right
    raw, cancellation = alpha*(a-b), (1-alpha)*a+alpha*b-p
    check(gain-raw-cancellation, 1e-10)
    require(cancellation.min() > -1e-10, "convexity")
    fields = (np.ones_like(a), left, right, left**2, right**2, product, abs(base-end),
              (left < 0) & (right < 0), (left > 0) & (right > 0), product <= 0, a, b, p,
              raw, cancellation, wrong, -gain*wrong, over, -gain*over, gain > 0, gain < 0)
    stats, roads, tails = [], [], []
    for k in DETAIL:
        m = masks[k]
        stats.append([v[m].sum(dtype=float) for v in fields])
        roads.append([m.sum(0), (gain*m).sum(0)])
        tails.append(np.stack([a[m], b[m], p[m]]))
    return np.asarray(stats), np.asarray(roads), tails


def block(job, z, prior, cls, params, fold):
    freq, key = job["freq"], job["key"]
    high = cls >= 2
    a, ak = [params[t][key][fold]["t"] for t in ("I", "K")]
    x, truth, e4 = [z[k].astype(float) for k in ("x", "y", "E")]
    y, e = truth[..., 0], e4[..., 0, 0]
    delta = z["F"][:, high].astype(float)-e4[:, high]
    c, k, lam = K[freq]
    hist, h, base = (prior[k] for k in ("A_hist", "H", "B_K"))
    check(h-(hist+k*(x-(1-c)*hist)), 1e-12)
    check(base-((1-lam)*e+lam*h), 1e-12)
    require(np.all(x <= y) and np.array_equal(cls, prior["cls"]) and np.array_equal(z["slot"], prior["slots"]), key)
    masks = groups(cls, x)
    channel, negative, residual, checks = [], [], [], []
    predictions = []
    for t in (0., 1., .5, a):
        p = e4.copy()
        p[:, high] += t*delta
        require(np.array_equal(p[:, ~high], e4[:, ~high]), "low raw/final")
        v = p[..., 0, :]
        res = v[..., 3]-v[..., 2]-v[..., 0]+v[..., 1]
        checks.append(check(res, 1e-3))
        residual.append([abs(res).sum(), abs(res).max()])
        err = abs(p-truth[..., None, :])
        channel.append([err.sum((0, 1)), err[:, high].sum((0, 1))])
        negative.append((p < 0).sum((0, 1)))
        predictions.append(v[..., 0].copy())
    for t in (0., 1., .5, a, ak):
        p, first = base.copy(), e.copy()
        first[:, high] += t*delta[..., 0, 0]
        p[:, high] += (1-lam)*t*delta[..., 0, 0]
        checks.append(check(p-((1-lam)*first+lam*h), 1e-10))
        predictions.append(p)
    counts = np.array([m.sum() for m in masks.values()])
    hours = z["slot"]//12
    hourly_n = np.stack([np.bincount(hours, weights=m.sum(1), minlength=24) for m in masks.values()])
    errors, gaps, hourly = [], [], []
    for i, p in enumerate(predictions):
        ref = predictions[BASE[i]]
        cap, bound = np.maximum(x, p), np.maximum(x, ref)
        gap = np.maximum(x-p, 0)
        checks.append(check(abs(p-y)-abs(cap-y)-gap, 1e-10))
        gaps.append(gap.sum())
        pair = []
        for v, b in ((p, ref), (cap, bound)):
            require(np.array_equal(v[:, ~high], b[:, ~high]), "low bypass")
            err = abs(v-y)
            gain = abs(b-y)-err
            require(abs(gain.mean()-.5*gain[:, high].mean()) < 1e-12, "half identity")
            pair.append([err[m].sum() for m in masks.values()])
        errors.append(pair)
        if i in (0, 3, 4, 7, 8):
            err = abs(p-y)
            hourly.append([np.bincount(hours, weights=(err*m).sum(1), minlength=24) for m in masks.values()])
    err = np.asarray(errors)
    for start, end, parent in ((1, 3, 0), (3, 7, 0), (7, 9, 6), (10, 15, 2)):
        require(counts[start:end].sum() == counts[parent]
                and abs(err[..., start:end].sum(-1)-err[..., parent]).max()/N < 1e-10, "partition sum")
    p, pk = predictions[3], predictions[7]
    q = (1-lam)*(p-e)
    check(pk-base-q, 1e-10)
    ae, ap, ab, apk, aq = [abs(v-y) for v in (e, p, base, pk, e+q)]
    erased = (ae > ab) & (apk > ab)
    recovered = (ae < ab) & (apk < ab)
    cross = [[v[m].sum() for v in (np.ones_like(e), ae, ap, ab, apk, aq, erased, (ab-apk)*erased,
                                   recovered, (ab-apk)*recovered)] for m in masks.values()]
    geo, roads, tails = zip(*(geometry(predictions[l], predictions[r], predictions[j], y, t, masks)
                              for l, r, j, t in ((0, 1, 3, a), (4, 5, 7, a), (4, 5, 8, ak))))
    return dict(n=counts, error=err, gap=gaps, channels=channel, negative=negative, residual=residual,
                hourly_n=hourly_n, hourly=hourly, geometry=geo, roads=roads, cross=cross), checks, tails


def score_job(state, key, fits, aligned):
    job = state["jobs"][key]
    dest = scores(state)/"tables"/key
    with np.load(replay(job)/"network.npz") as net:
        cls = net["cls"]
    for side in SIDES:
        split = "validation" if side != "test" else side
        prior_root = joint(state) if split == "validation" else scores(state)
        rows, proofs, tails = [], [], []
        for day in DAYS[split]:
            heartbeat(key, stage="score", side=side, day=day)
            for seed in SEEDS:
                z = read_day(job, split, day, seed)
                path = prior_root/"prior"/job["freq"]/split/str(seed)/(day+".npz")
                require(sha(path) == aligned[f"{job['freq']}/{split}_{day}_{seed}.npz"], path)
                with np.load(path) as prior:
                    data, checks, tail = block(job, z, prior, cls, fits, day if side == "oof" else "full")
                rows.append(data)
                proofs.append(dict(day=day, seed=seed, checks=checks))
                tails.append(tail)
        table = {}
        for field in rows[0]:
            v = np.asarray([r[field] for r in rows])
            table[field] = v.reshape(-1, 5, *v.shape[1:])
        table["tails"] = np.asarray([[np.quantile(np.concatenate([t[i][g] for t in tails], axis=1),
                                                  [.90, .99], axis=1) for g in range(len(DETAIL))] for i in range(3)])
        require(all(np.isfinite(v).all() for v in table.values()) and np.all(table["n"][..., 0] == N), side)
        h = pack(dest/(side+".npz"), table)
        stable(dest/(side+".json"), dict(days=DAYS[split], checks=proofs, sha256=h))


def score(state):
    root = scores(state)
    token = opening(state)
    freeze = read(joint(state)/"freeze.json")
    require(freeze["kalman"] == K and sha(joint(state)/"validation_aligned.json") == freeze["alignment"]
            and sha(joint(state)/"history.json") == freeze["history"], "prior seal")
    for job in state["jobs"].values():
        opening(state, job)
        for split in ("validation", "test"):
            check_replay(job, split)
    sources(state, "test")
    aligned = {r["name"]: r["file"] for p, s in ((joint(state), "validation"), (root, "test"))
               for r in read(p/(s+"_aligned.json"))}
    require(len(aligned) == 180, "alignment")
    pool(lambda k: score_job(state, k, freeze["fits"], aligned), KEYS)
    paired = {}
    for side in SIDES:
        rows = []
        for key in KEYS:
            with np.load(root/"tables"/key/(side+".npz")) as table:
                rows.append(table["error"][..., 0]/N)
        paired[side] = np.asarray(rows)
    pack(root/"paired.npz", paired)
    e, b = paired["test"][..., [0, 4], 0].mean((0, 1, 2))
    require(abs(e-2.411891807) < 2e-5 and abs(b-2.375750556) < 2e-5, (e, b))
    from .history import compare
    stable(root/"historical.json", compare(paired))
    stable(root/"schema.json", dict(parts=PARTS, geometry=GEOMETRY, cross=CROSS, keys=KEYS,
        rules=RULES, baseline_index=BASE, sides=SIDES, seeds=SEEDS, days=DAYS, detail=DETAIL,
        shards="split/seed/day.npz sample,slot,dow,rest,network.road_id,cls,decile,high; x=last inflow observation",
        channels="inflow,outflow,accumulation_start,accumulation_end. E,F [sample,road,final/raw,channel] vehicles",
        coefficients="Ec,Fc projection weights. a=freeze.fits.I[key][full/day].t; FIX-recal uses K",
        prior="prior/frequency/split/seed/day.npz. H=A_hist+K*(X-(1-c)*A_hist); B_K=(1-lambda)*E+lambda*H",
        predictions="high only E+a(F-E); corrected B_K+(1-lambda)*a(F-E). floor both sides max(X,p)",
        paired="frequency,date,seed,rule,floor MAE. tables by frequency and side start with date,seed",
        axes="error sums rule,floor,part; gap sums by rule; channels direct rule,all/high,final/raw,channel; "
             "negative counts rule,final/raw,channel; residual rule,sum/max; hourly_n part,hour; hourly 0/3/4/7/8,part,hour; "
             "geometry 3/7/8,detail,field; roads 3/7/8,detail,count/net gain,road; cross part,field; "
             "tails pooled over days and draws, 3/7/8,detail,P90/P99,base/end/current"))
    for w in state["workers"].values():
        if not w["gpu_uuid"] and w["status"] != "running":
            p = Path(w["log"])
            ar.atomic(root/"logs"/p.name, p.read_bytes())
    stable(root/"resources.json", dict(workers={k: w for k, w in state["workers"].items()
           if w["action"] != "score"}, fixes=state["fixes"], observed=state["observed_peak"],
           reserved=state["reservations_peak"]))
    record(root/"qc.json", dict(jobs=4, passed=True, freeze=token["sha256"], E=e, B_K=b,
           validation_blocks=80, test_blocks=100, time=index.timestamp(), code=state["code"]))
    update(state, "joint", "全验证、留一日、测试与锚点核验通过")
