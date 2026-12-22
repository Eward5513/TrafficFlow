"""Paired day/draw sufficient statistics. Test cannot change any decision."""
import os

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.frozen.protocol import (DAYS, FREQ, KEYS, SEEDS, control, heartbeat, joint, read, record,
                                  replay, require, sha, stable, update, work)
from MSTT.frozen.evaluation import check, pack
from .calibration import K, pool, read_day, sources

RULES = "E F EQ FIX GROUP GATE MIX POOL FIX_J GROUP_J ROAD TABLE".split()
POST = ("direct", "transfer", "recalibrate")
SIDES = ("oof", "full", "test")
PARTS = "all C0 C1 C2 C3 low high X0 X1-2 X3-4 X5-9 X10+ C3_Xlt5".split()
FIELDS = ("n I bias negative below gap benefit damage win tie loss common_under wrong overshoot "
          "lower_identity_error").split()
N = 277*1406
PCTS = [.01, .1, .25, .5, .75, .9, .99]


def weights(d, owner, road, table, params, key, fold, target):
    r = params[target][key][fold]
    j = params["J"][key][fold]
    group = np.array([g["t"] for g in r["GROUP"]])[owner]
    rho = r["MIX"]["t"]
    a = dict(E=0., F=1., EQ=.5, FIX=r["FIX"]["t"], GROUP=group, GATE=d["w"].astype(float),
             MIX=(1.-rho)*group+rho*d["w"].astype(float), POOL=r["POOL"]["t"], FIX_J=j["FIX"]["t"],
             GROUP_J=np.array([g["t"] for g in j["GROUP"]])[owner], ROAD=road,
             TABLE=table[24*d["rest"]+d["slot"]//12])
    require(list(a) == RULES and all(np.min(v) >= 0 and np.max(v) <= 1 for v in a.values()), key)
    if key.startswith("A"):
        require(np.all(group == a["FIX"]) and np.all(a["GROUP_J"] == a["FIX_J"]), key)
    return a


def reduce_values(x, cls, bins, special):
    total = x.sum()
    c = np.bincount(cls, weights=x.sum(0), minlength=4)
    o = np.bincount(bins, weights=x.ravel(), minlength=5)
    out = np.array([total, *c, c[0]+c[1], c[2]+c[3], *o, x[special].sum()])
    require(max(abs(total-out[i:j].sum()) for i, j in [(1, 5), (5, 7), (7, 12)]) < 1e-7*N, "partition")
    return out


def summarize(pred, ref, y, x, gap, identity, common):
    residual = pred-y
    err = abs(residual)
    gain = abs(ref-y)-err
    step = pred-ref
    wrong = step*(ref-y) > 0
    overshoot = (step*(ref-y) < 0) & (gain < 0)
    stats = [err.size, err.sum(), residual.sum(), (pred < 0).sum(), (pred < x).sum(), gap.sum(),
             gain.clip(min=0).sum(), (-gain).clip(min=0).sum(), (gain > 0).sum(), (gain == 0).sum(),
             (gain < 0).sum(), common.sum(), wrong.sum(), overshoot.sum(), identity]
    require(abs(stats[6]-stats[7]-gain.sum()) < 1e-7 and sum(stats[8:11]) == N, stats)
    return np.array(stats), err, gain


def block(d, prior, cls, params, job, side, day, static):
    e, f = (d[k].astype(float) for k in ("E", "F"))
    truth = d["y"].astype(float)
    y, x = truth[..., 0], d["x"].astype(float)
    key, freq = job["key"], job["freq"]
    hh, base = prior["H"], prior["B_K"]
    c, kal, lam = K[freq]
    ah = prior["A_hist"]
    check(hh-(ah+kal*(x-(1-c)*ah)), 1e-12)
    check(base-((1-lam)*e[..., 0, 0]+lam*hh), 1e-12)
    require((x <= y).all(), key)
    bins = np.searchsorted([0, 2, 4, 9], x).ravel()
    special = (cls[None] == 3) & (x < 5)
    def reduce(a):
        return reduce_values(a, cls, bins, special)
    w = d["w"].astype(float)
    fold = day if side == "oof" else "full"
    direct, corrected = [weights(d, *static, params, key, fold, t) for t in ("I", "K")]
    channels = []
    proofs = []
    for name in RULES:
        a = np.asarray(direct[name])[..., None, None]
        out = e+a*(f-e)
        channels.append(abs(out-truth[..., None, :]).sum((0, 1)))
        v = out[..., 0, :]
        proofs.append(check(v[..., 3]-v[..., 2]-v[..., 0]+v[..., 1], 1e-3))
    e, f = e[..., 0, 0], f[..., 0, 0]
    left, right = e-y, f-y
    oracle = np.minimum(abs(left), abs(right))
    common = (left < 0) & (right < 0)
    geometry = np.stack([reduce(v) for v in (left, right, left**2, right**2, left*right, abs(e-f),
                     (left*right > 0), (left*right <= 0), oracle, oracle*(left*right > 0), common,
                     abs(left), abs(right))])
    migration = np.stack([reduce(abs(d[f"transfer{j}"]-y)) for j in range(job["experts"])])
    totals, errors, roads, parts, cases, gaps = [], [], [], [], [], []
    for mode, a in zip(POST, (direct, direct, corrected)):
        ref = e if mode == "direct" else base
        for name in RULES:
            pred = e+a[name]*(f-e)
            if mode != "direct":
                pred = (1-lam)*pred+lam*hh
                certificate = base+(1-lam)*a[name]*(f-e)
                require(abs(certificate-pred).max() < 1e-10, (mode, name))
            gap = (x-pred).clip(min=0)
            bound = np.maximum(x, pred)
            delta = abs(pred-y)-abs(bound-y)-gap
            identity = check(delta, 1e-10)
            gaps.append(identity)
            for lowered, v, b in ((False, pred, ref), (True, bound, np.maximum(x, ref))):
                row, err, gain = summarize(v, b, y, x, gap, identity["max"], common)
                totals.append(row)
                errors.append(err)
                roads.append(gain.sum(0))
                parts.append(reduce(err))
                extrema = []
                for i in (gain.argmin(), gain.argmax()):
                    r, j = np.unravel_index(i, gain.shape)
                    extrema.append([r+11, j, gain[r,j], y[r,j], x[r,j], b[r,j], v[r,j], e[r,j], f[r,j], w[r,j]])
                cases.append(extrema)
                if name == "E":
                    require((gain == 0).all(), mode)
                if lowered:
                    require(abs(totals[-2][1]-row[1]-gap.sum()) < 1e-6, mode)
    sizes = (len(POST), len(RULES), 2)
    def grid(rows):
        return np.asarray(rows).reshape(*sizes, *np.shape(rows[0]))
    totals, parts = grid(totals), grid(parts)
    require(abs(totals[..., 1]-parts[..., 0]).max() < 1e-6, "parts")
    require(abs(totals[0, :, 0, 1]-np.asarray(channels)[:, 0, 0]).max() < 1e-6, "channel")
    return dict(totals=totals, parts=parts, roads=grid(roads), cases=grid(cases), counts=reduce(np.ones_like(x)),
                channels=channels, geometry=geometry, migration=migration,
                wroad=w.sum(0), whour=np.stack([w[d["slot"]//12 == i].mean(0) for i in range(24)]),
                rest=int(d["rest"][0])), grid(errors), w, dict(conservation=proofs, lower=gaps)


def summaries(state, job, split, side, seed, params, static, cls, aligned):
    root = joint(state)
    key = job["key"]
    records, proof, errors, ws = [], [], [], []
    for day in DAYS[split]:
        d = read_day(job, split, day, seed)
        name = f"{job['freq']}/{split}_{day}_{seed}.npz"
        p = root/"prior"/job["freq"]/split/str(seed)/(day+".npz")
        require(sha(p) == aligned[name], p)
        with np.load(p) as prior:
            data, err, w, qc = block(d, prior, cls, params, job, side, day, static)
        records.append(data)
        errors.append(err)
        proof.append(qc)
        ws.append(w)
    out = {k: np.stack([r[k] for r in records]) for k in records[0]}
    require(np.all(out["counts"][:, 0] == N) and all(np.isfinite(v).all() for v in out.values()), key)
    # Exact within-seed tails, pooling all dates and preserving equal point weights.
    out["tails"] = np.quantile(np.stack(errors), [.90, .99], axis=(0, -2, -1))
    if side != "oof":
        stats = read(work(job)/f"{split}_sampling_metrics.json")
        for name, stage in (("F", "expert"), ("GATE", "gate")):
            channels = out["channels"][:, RULES.index(name)].mean(0)/N
            values = [channels[0, 0], channels[0].mean()+.5*channels[1].mean()]
            check(np.array(values)-stats[stage+"_I"]["per_seed"][seed-42], 2e-5)
    dest = root/"scores"/key/side
    h = pack(dest/f"{seed}.npz", out)
    record(dest/f"{seed}.json", dict(days=DAYS[split], proof=proof, sha256=h, seed=seed))
    return np.concatenate(ws)


def score_job(state, key, params, aligned):
    root = joint(state)
    job = state["jobs"][key]
    with np.load(replay(job)/"network.npz") as net, np.load(work(job)/"static.npz") as ref:
        cls = net["cls"]
        static = net["owner"], ref["road"], ref["table"]
    out = {}
    for side in SIDES:
        heartbeat(key, stage="score", side=side)
        split = "test" if side == "test" else "validation"
        ws = np.concatenate([summaries(state, job, split, side, seed, params, static, cls, aligned)
                             for seed in SEEDS])
        if side == "oof":
            continue
        rows = {}
        for c in range(-1, 4):
            w = ws if c == -1 else ws[:, cls == c]
            rows[str(c)] = dict(mean=w.mean(), std=w.std(), q=np.quantile(w, PCTS).tolist(),
                               low=(w < .05).mean(), high=(w > .95).mean(),
                               road_means_sd=w.mean(0).std(), within_road_sd=w.std(0).mean())
        out[split] = rows
    record(root/"scores"/key/"weights.json", out)
    return key


def aggregate(root):
    arrays = {}
    for side in SIDES:
        rows = {}
        for key in KEYS:
            seeds = []
            for seed in SEEDS:
                p = root/"scores"/key/side/f"{seed}.npz"
                require(sha(p) == read(p.with_suffix(".json"))["sha256"], p)
                with np.load(p) as a:
                    seeds.append(a["totals"][..., 1]/N)
            rows[key] = np.stack(seeds, 1)
        values = np.stack([rows[k] for k in KEYS]).reshape(3, 4, *rows[KEYS[0]].shape)
        require(np.max(np.ptp(values[..., 0, :], axis=0)) == 0, "E baseline across groups")
        require(np.max(abs(values[0, ..., RULES.index("GROUP"), :]-values[0, ..., RULES.index("FIX"), :])) == 0,
                "A GROUP vs FIX")
        arrays[side] = values
    return arrays


def score(state):
    root = joint(state)
    opening = read(root/"opening.json")
    require(sha(root/"freeze.json") == opening["sha256"], opening)
    freeze = read(root/"freeze.json")
    for k, j in state["jobs"].items():
        require(sha(work(j)/"static.npz") == freeze["static"][k]
                and sha(replay(j)/"network.npz") == freeze["networks"][k]
                and read(work(j)/"run_metadata.json")["stages"] == freeze["checkpoints"][k], k)
    require(sha(root/"validation_aligned.json") == freeze["alignment"], "validation alignment")
    sources(state, "test")
    aligned = {r["name"]: r["file"] for s in ("validation", "test") for r in read(root/(s+"_aligned.json"))}
    require(len(aligned) == 180 and freeze["kalman"] == K, "alignment")
    pool(lambda k: score_job(state, k, freeze["fits"], aligned), KEYS)
    summary = aggregate(root)
    pack(root/"paired.npz", summary)
    e, b = summary["test"][0, ..., 0, 0, 0].mean(), summary["test"][0, ..., 1, 0, 0].mean()
    require(abs(e-2.411891807) < 2e-5 and abs(b-2.375750556) < 2e-5, (e, b))
    stable(root/"schema.json", dict(fields=FIELDS, partitions=PARTS, rules=RULES, modes=POST, sides=SIDES,
           quantiles=PCTS, keys=KEYS, seeds=SEEDS, days=DAYS, paired="group,freq,date,draw,mode,rule,floor",
           totals="date,mode,rule,floor,field. Sums except lower identity max",
           parts="same last axis partition; absolute error sums. counts by date,partition",
           channels="date,rule,final/raw,channel absolute error sums", roads="signed gain summed by road",
           cases="min/max gain: slot,index,gain,y,x,reference,current,E,F,w",
           geometry="sum: residual E,F,E²,F²,EF,distance,same,covered,endpoint,interval,under,absE,absF",
           migration="date,branch,partition: absolute error sums", tails="p90/p99 per draw",
           reconstruction="a in freeze.fits; raw/final P=E+a(F-E); MIX=(1-rho)GROUP+rho*w; "
                          "K transfer uses I; recalibrate uses K. H=A_hist+K(X-(1-c)A_hist); "
                          "PK=(1-lambda)P+lambda H. Floor inflow only. ROAD/TABLE from static.npz."))
    resources = dict(events=state["events"], workers=state["workers"], fixes=state["fixes"],
                     observed=state["observed_peak"], reserved=state["reservations_peak"])
    record(root/"resources.json", resources)
    for w in state["workers"].values():
        if not w["gpu_uuid"] and w["status"] != "running":
            from pathlib import Path
            p = Path(w["log"])
            ar.atomic(root/"logs"/p.name, p.read_bytes())
    record(root/"qc.json", dict(jobs=12, passed=True, freeze=opening["sha256"], E=e, B_K=b,
           validation=80, test=100, time=index.timestamp(), code=os.environ["FROZEN_CODE"]))
    update(state, "joint", "全验证、整日留出、测试及两项锚点通过，验收联合归档")
