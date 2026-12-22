"""Validation-only LAD fits and the read-back barrier for both test paths."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.frozen.protocol import (DAYS, FREQ, KEYS, SEEDS, control, digest, heartbeat, history_identity,
                                  joint, read, record, replay, require, sha, stable, update, work)
from MSTT.frozen.evaluation import check, pack, winners
from analysis.mstt_timee_loo_decoupled import kalman_sources as old
from analysis.mstt_timee_loo_decoupled.fusion import fit
from analysis.mstt_timee_loo_decoupled.fusion.inputs import PRIOR, RECEIPT
from analysis.mstt_timee_loo_decoupled.kalman_effects import PARAMETERS, PARAMETERS_SHA256

FOLDS = ("full", *DAYS["validation"])
K = {f: list(PARAMETERS[f][:3]) for f in FREQ}


def pool(fn, items):
    with ThreadPoolExecutor(max_workers=min(4, len(os.sched_getaffinity(0)))) as executor:
        return list(executor.map(fn, items))


def blocks(split):
    return [(d, s) for d in DAYS[split] for s in SEEDS]


def read_day(job, split, day, seed, *keys):
    root = replay(job)
    proof = read(root/(split+".json"))
    rel = f"{split}/{seed}/{day}.npz"
    require(proof["job"] == job and sha(root/rel) == proof["rows"][seed-42]["points"][rel], rel)
    with np.load(root/rel) as a:
        start = 277*DAYS[split].index(day)
        require(len(a.files) == len(set(a.files)) and str(a["dataset"]) == job["dataset_id"]
                and str(a["split"]) == split and str(a["day"]) == day and int(a["seed"]) == seed
                and str(a["run"]) == job["run_id"] and np.array_equal(a["slot"], old.SLOTS)
                and np.array_equal(a["sample"], np.arange(start, start+277)), rel)
        return {k: a[k] for k in keys or a.files}


def sources(state, split):
    """Read only the pinned historical observation members. No legacy LOO point replay."""
    root = joint(state)
    if split == "test":
        require(read(root/"opening.json")["sha256"] == sha(root/"freeze.json"), "test access")
    source = old.Inputs()
    prior = history_identity()
    receipt = json.loads(old.checked(source.root, RECEIPT["receipt"], RECEIPT["sha256"]))
    require(receipt["path"] == str(PRIOR), PRIOR)
    def verified(name):
        item = receipt["files"][name]
        return json.loads(old.checked(source.root/PRIOR, name, item["sha256"], item["bytes"]))
    freeze = verified("freeze.json")
    require(verified("identity.json") == json.loads(json.dumps(source.identity))
            and freeze["supplied_parameters_sha256"] == PARAMETERS_SHA256
            and freeze["coef"] == {f: list(v) for f, v in PARAMETERS.items()}
            and source.runs == prior["runs"], "historical identity or parameters")
    stable(root/"history.json", dict(source=source.identity, kalman=K, receipt=RECEIPT,
                                   freeze=receipt["files"]["freeze.json"]))

    def align(item):
        f, day, seed = item
        name = f"{f}/{split}_{day}_{seed}.npz"
        loc, size, h = source.locations[name]
        ids, cls = source.network[f]
        with np.load(io.BytesIO(source.history(name))) as a:
            roads = a["edge_id"]
            require(roads.shape == (1406,) and roads.dtype.kind == "U" and len(set(roads)) == 1406
                    and set(ids) == set(roads) and np.array_equal(a["target_slot"], old.SLOTS)
                    and len(a.files) == len(set(a.files)), name)
            lookup = {r: i for i, r in enumerate(roads)}
            perm = np.array([lookup[r] for r in ids])
            hist = {}
            for k in ("A", "X", "Y", "T"):
                values = a[k]
                require(values.shape == old.SHAPE and np.isfinite(values).all(), (name, k))
                hist[k] = values[:, perm].astype(float)
        checks = {}
        base = None
        for group in "ABC":
            job = state["jobs"][group+"-"+f]
            d = read_day(job, split, day, seed, "E", "x", "y", "Ec")
            with np.load(replay(job)/"network.npz") as net:
                require(np.array_equal(ids, net["road_id"]) and np.array_equal(cls, net["cls"])
                        and np.array_equal(net["owner"], cls//(4//job["experts"])), job["key"])
            checks[group] = dict(X=check(d["x"]-hist["X"], 0), Y=check(d["y"][..., 0]-hist["Y"], 0),
                                 E=check(d["E"][..., 0, 0]-hist["T"]))
            if base is None:
                base = d
            else:
                require(all(np.array_equal(base[k], d[k]) for k in d), "unpaired A/B/C")
        c, k, lam = K[f]
        H = hist["A"] + k*(hist["X"]-(1-c)*hist["A"])
        B = (1-lam)*base["E"][..., 0, 0].astype(float)+lam*H
        require(np.isfinite(B).all() and not np.array_equal(hist["A"], hist["T"]), name)
        path = root/"prior"/f/split/str(seed)/(day+".npz")
        out = pack(path, dict(A_hist=hist["A"], H=H, B_K=B, slots=old.SLOTS, road_id=ids, cls=cls,
                              dataset=job["dataset_id"], day=day, seed=seed, split=split))
        return dict(name=name, location=loc, size=size, sha256=h, checks=checks, file=out,
                    moved=int((perm != np.arange(1406)).sum()), permutation=perm.tolist(),
                    missing=0, duplicates=0, order=old.id_hash(ids), truth=digest(base["y"]))

    rows = pool(align, [(f, d, s) for f in FREQ for d, s in blocks(split)])
    require(old.group_digest([(r["name"], r["sha256"]) for r in rows]) == old.GROUPS[split]
            and len({r["name"] for r in rows}) == len(rows), split)
    for d in DAYS[split]:
        require(len({r["truth"] for r in rows if d in r["name"]}) == 1, d)
    return stable(root/(split+"_aligned.json"), rows)


def solve(residual, delta, divisor=1.):
    """Lower weighted median with a separate optimality and endpoint certificate."""
    r, d = np.ascontiguousarray(residual, dtype=float).ravel(), np.ascontiguousarray(delta, dtype=float).ravel()
    require(r.shape == d.shape and np.isfinite(r).all() and np.isfinite(d).all(), "LAD inputs")
    row = fit.line(r, d, 0.)
    t = float(row["t"])
    zero = int((d == 0).sum())
    error = r-t*d
    # Recompute a subgradient interval without sorting and without dividing by tiny d.
    hits = abs(error) <= 4*np.finfo(float).eps*(abs(r)+abs(t*d))
    # A zero direction has no vote even when its residual is exactly zero.
    # Most constant residuals are not hits and must not be subtracted from them.
    constant_hits = int(np.count_nonzero((d == 0) & hits))
    ties = int(hits.sum()) - constant_hits
    require(0 <= ties <= row["used"] and 0 <= constant_hits <= zero, row)
    slope = -np.sum(np.sign(error[~hits])*d[~hits])
    radius = abs(d[hits]).sum()
    tol = 1e-9*max(1., row["mass"])
    require((t == 0 or slope-radius <= tol) and (t == 1 or slope+radius >= -tol) and
            row["used"] == len(d)-zero and (zero < len(d) or (row["fallback"] and t == 0)), row)
    for field, value in (("left", r), ("right", r-d), ("mae", error)):
        actual = abs(value).mean()
        require(abs(actual-row[field]) < 2e-8, (field, actual, row))
        row[field] = float(actual*divisor)
    require(row["mae"] <= min(row["left"], row["right"])+1e-9, row)
    return dict(row, t=t, zero=zero, endpoint=t in (0., 1.), lower_slope=float(slope-radius),
                upper_slope=float(slope+radius), ties=ties, zero_exact=constant_hits,
                tie_rule="lower median clipped to [0,1], zero mass -> E or GROUP")


def lines(state, key, target):
    job = state["jobs"][key]
    fields = ["E", "F", "y", "w"]
    if target == "K":
        fields.append("B_K")
    data = {k: [] for k in fields}
    for day, seed in blocks("validation"):
        d = read_day(job, "validation", day, seed, "E", "F", "y", "w")
        if target == "K":
            path = joint(state)/"prior"/job["freq"]/"validation"/str(seed)/(day+".npz")
            with np.load(path) as z:
                d["B_K"] = z["B_K"]
        for k in data:
            data[k].append(d[k])
    data = {k: np.stack(v).reshape(4, 5*277, 1406, *v[0].shape[2:]) for k, v in data.items()}
    y, e, f = (data[k].astype(float) for k in ("y", "E", "F"))
    with np.load(replay(job)/"network.npz") as net:
        owner = net["owner"]
    if target == "J":
        scale = np.array([[1.], [.5]])
        return (y[..., None, :]-e)*scale, (f-e)*scale, None, owner
    base = e[..., 0, 0] if target == "I" else data["B_K"]
    scale = 1. if target == "I" else 1.-K[job["freq"]][2]
    return y[..., 0]-base, scale*(f[..., 0, 0]-e[..., 0, 0]), data["w"].astype(float), owner


def fit_one(state, key, target):
    path = joint(state)/"coefficients"/target/(key+".json")
    r, d, w, owner = lines(state, key, target)
    divisor = 2. if target == "J" else 1.
    result = {}
    for fold in FOLDS:
        dates = [s for s in DAYS["validation"] if s != fold]
        idx = [DAYS["validation"].index(s) for s in dates]
        y, v = (r, d) if fold == "full" else (r[idx], d[idx])
        fix = solve(y, v, divisor)
        groups = [fix] if owner.max() == 0 else [solve(y[:, :, owner == i], v[:, :, owner == i], divisor)
                                               for i in range(int(owner.max())+1)]
        row = dict(FIX=fix, GROUP=groups, dates=dates, n=len(idx)*5*277*1406)
        if w is not None:
            alpha = np.array([g["t"] for g in groups])[owner]
            row["MIX"] = solve(y-alpha*v, (w[idx]-alpha)*v)
        require(sum(g["n"] for g in groups) == fix["n"] == row["n"]*(8 if target == "J" else 1), key)
        result[fold] = row
    stable(path, result)
    heartbeat(key, stage="calibrated", target=target, full=result["full"]["FIX"]["t"])
    return result


def fit_pool(state, group, target):
    parts = [lines(state, group+"-"+f, target)[:2] for f in FREQ]
    result = {}
    for fold in FOLDS:
        idx = [i for i, s in enumerate(DAYS["validation"]) if s != fold]
        result[fold] = solve(*(np.concatenate([part[i][idx] for part in parts]) for i in (0, 1)))
    stable(joint(state)/"coefficients"/target/(group+"_pool.json"), result)
    return result


def seal(state):
    root = joint(state)
    root.mkdir(parents=True, exist_ok=True)
    lib = root.parent/"lad.so"
    kernel = Path(fit.__file__).with_name("kernel.cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off", str(kernel),
                    "-o", str(lib)], check=True)
    fit.library(lib)
    checkpoints = {k: winners(job) for k, job in state["jobs"].items()}
    validation = {k: sha(replay(job)/"validation.json") for k, job in state["jobs"].items()}
    for stage in ("expert", "gate"):
        for f in FREQ:
            curves = [read(work(state["jobs"][g+"-"+f])/stage/"training_history.json") for g in "ABC"]
            require(len({tuple(r["order_sha"] for r in rows) for rows in curves}) == 1, (stage, f))
    binding = dict(checkpoints=checkpoints, validation=validation, kalman=K, plan=state["plan"],
                   static={k: sha(work(job)/"static.npz") for k, job in state["jobs"].items()},
                   networks={k: sha(replay(job)/"network.npz") for k, job in state["jobs"].items()},
                   inputs=state["inputs"], solver=sha(kernel), batch=state["batch"])
    stable(root/"selection.json", binding)
    results = {}
    for t in ("I", "J", "K"):
        if t == "K":
            update(state, "joint", "直接校准完成，核对历史验证来源")
            binding["alignment"] = sources(state, "validation")
        rows = pool(lambda key: fit_one(state, key, t), KEYS)
        results[t] = dict(zip(KEYS, rows))
        if t != "J":
            for g, vals in zip("ABC", pool(lambda g: fit_pool(state, g, t), "ABC")):
                for f in FREQ:
                    for fold in FOLDS:
                        results[t][g+"-"+f][fold]["POOL"] = vals[fold]
    frozen = root/"freeze.json"
    utc = read(frozen)["utc"] if frozen.exists() else index.timestamp()
    code = read(frozen)["code"] if frozen.exists() else state["code"]
    h = stable(frozen, dict(**binding, fits=results, code=code, utc=utc))
    require(sha(frozen) == h and read(frozen)["fits"] == results, "read back freeze")
    opening = root/"opening.json"
    opened = read(opening)["utc"] if opening.exists() else index.timestamp()
    require(opened > utc, "test barrier clock")
    stable(opening, dict(utc=opened, sha256=h))
    update(state, "joint", f"四折和全验证拟合冻结并回读 {h}，开放测试")
