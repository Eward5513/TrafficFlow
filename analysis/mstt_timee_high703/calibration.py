"""Direct validation LAD first. Historical values enter only after that fit."""
import io
import json
from pathlib import Path
import subprocess

import numpy as np

import experiment_archive as ar
import experiment_index as index
from MSTT.frozen.evaluation import check, pack
from MSTT.frozen.protocol import history_identity
from MSTT.high703.delivery import archive, check_replay, receipt, verified
from MSTT.high703.evaluation import winners
from MSTT.high703.protocol import (DAYS, FREQ, KEYS, SEEDS, digest, heartbeat, joint, opening, read,
                                   replay, require, scores, sha, stable, update, work)
from analysis.mstt_timee_frozen.calibration import FOLDS, pool, solve
from analysis.mstt_timee_loo_decoupled import kalman_sources as old
from analysis.mstt_timee_loo_decoupled.fusion import fit
from analysis.mstt_timee_loo_decoupled.fusion.inputs import PRIOR, RECEIPT
from analysis.mstt_timee_loo_decoupled.kalman_effects import PARAMETERS, PARAMETERS_SHA256

K = {f: list(PARAMETERS[f][:3]) for f in FREQ}


def blocks(split):
    return [(d, s) for d in DAYS[split] for s in SEEDS]


def read_day(job, split, day, seed, *keys):
    root = replay(job, split)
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
    require(split in ("validation", "test"), split)
    root = joint(state) if split == "validation" else scores(state)
    if split == "test":
        opening(state)
    return align_history(state, split, root, {f: state["jobs"]["High703-"+f] for f in FREQ})


def align_history(state, split, root, references):
    """Caller checks the batch-specific opening before supplying one E replay per frequency."""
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
    provenance = dict(source=source.identity, kalman=K, receipt=RECEIPT, freeze=receipt["files"]["freeze.json"])
    stable(joint(state)/"history.json", provenance)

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
        job = references[f]
        base = read_day(job, split, day, seed, "E", "x", "y")
        with np.load(replay(job)/"network.npz") as net:
            require(np.array_equal(ids, net["road_id"]) and np.array_equal(cls, net["cls"])
                    and np.array_equal(net["high"], cls >= 2), job["key"])
        checks = dict(X=check(base["x"]-hist["X"], 0), Y=check(base["y"][..., 0]-hist["Y"], 0),
                      E=check(base["E"][..., 0, 0]-hist["T"]))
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



def fit_one(state, key, target):
    job = state["jobs"][key]
    f = job["freq"]
    with np.load(replay(job)/"network.npz") as net:
        high = net["high"]
    rows = []
    for day, seed in blocks("validation"):
        z = read_day(job, "validation", day, seed, "y", "E", "F")
        e, expert = (z[k][:, high, 0, 0].astype(float) for k in ("E", "F"))
        delta = expert-e
        base = e
        if target == "K":
            with np.load(joint(state)/"prior"/f/"validation"/str(seed)/(day+".npz")) as a:
                base = a["B_K"][:, high]
            delta *= 1.-K[f][2]
        rows.append((z["y"][:, high, 0]-base, delta))
    r, d = (np.stack(v).reshape(4, -1) for v in zip(*rows))
    require(r.size == d.size == 3894620, key)
    result = {}
    for fold in FOLDS:
        dates = [s for s in DAYS["validation"] if s != fold]
        ix = [DAYS["validation"].index(s) for s in dates]
        y, v = r[ix].ravel(), d[ix].ravel()
        row = solve(y, v)
        a = row["t"]
        upper = 1.-float(fit.line(y-v, -v)["t"]) if row["used"] else 1.
        require(upper >= a-1e-10 and abs(abs(y-upper*v).mean()-row["mae"]) < 1e-10, row)
        row.update(dates=dates, interval=[a, max(a, upper)], tie_rule="lower median, no votes selects 0",
                   equal=float(abs(y-.5*v).mean()), E=1-a, F=a)
        require(row["mae"] <= row["equal"]+1e-10 and row["n"] == len(dates)*5*277*703, row)
        if fold == "full":
            row["curve"] = [float(abs(y-v*(i/10)).mean()) for i in range(11)]
        else:
            i = DAYS["validation"].index(fold)
            row.update(held_day=fold, held=float(abs(r[i]-a*d[i]).mean()), held_base=float(abs(r[i]).mean()))
        result[fold] = row
    stable(joint(state)/"coefficients"/target/(key+".json"), result)
    heartbeat(key, stage="calibrated", target=target, alpha=result["full"]["t"])
    return result


def curve_plot(root, results):
    """Common x-axis, separate y-axis per panel so small minima stay legible."""
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="830" viewBox="0 0 1000 830">',
                '<rect width="100%" height="100%" fill="white"/>',
                '<g font-family="sans-serif" fill="#172f46" font-size="14">',
                '<text x="24" y="25" font-size="18">High703 | Validation inflow MAE vs expert weight</text>']
    for col, target in enumerate(("I", "K")):
        for row, key in enumerate(KEYS):
            fit = results[target][key]["full"]
            curve = fit["curve"]
            minimum, peak = fit["mae"], max(curve)
            x, y = 104+col*490, 68+row*195
            elements.append(f'<text x="{x}" y="{y-13}">{key} / {target}   a = {fit["t"]:.6f}</text>')
            for step in range(3):
                top = y+step*62
                value = peak-step*(peak-minimum)/2
                elements.append(f'<path d="M{x} {top}h360" stroke="#d6dfe6"/>')
                elements.append(f'<text x="{x-10}" y="{top+5}" text-anchor="end">{value:.6f}</text>')
            points = []
            for i, value in enumerate(curve):
                left = x+36*i
                top = y+124*(peak-value)/max(peak-minimum, 1e-12)
                points.append(f"{left},{top}")
                elements.append(f'<text x="{left}" y="{y+145}" text-anchor="middle">{i/10:.1f}</text>')
            elements.append(f'<polyline points="{" ".join(points)}" stroke="#007e76" stroke-width="2" fill="none"/>')
            elements.append(f'<circle cx="{x+fit["t"]*360}" cy="{y+124}" r="4" fill="#d46118"/>')
    ar.atomic(root/"validation.svg", ("\n".join(elements+["</g></svg>"])).encode())


def seal(state):
    root = joint(state)
    root.mkdir(parents=True, exist_ok=True)
    kernel = Path(fit.__file__).with_name("kernel.cpp")
    lib = root.parent/"lad.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off", str(kernel),
                    "-o", str(lib)], check=True)
    fit.library(lib)
    jobs = state["jobs"]
    for key, job in jobs.items():
        verified(key+"_validation", job["validation_rel"])
        check_replay(job, "validation")
    curves = [read(work(job)/"training_history.json") for job in jobs.values()]
    require(len({tuple(r["order_sha"] for r in rows) for rows in curves}) == 1, "shuffle protocol")
    networks = {k: sha(replay(job)/"network.npz") for k, job in jobs.items()}
    require(len(set(networks.values())) == 1, "cross-frequency network")
    binding = dict(checkpoints={k: winners(work(job), job) for k, job in jobs.items()},
                   validation={k: sha(replay(job)/"validation.json") for k, job in jobs.items()},
                   validation_receipts={k: receipt(k+"_validation") for k in KEYS}, networks=networks,
                   plan=state["plan"], inputs=state["inputs"], kernel=sha(kernel), batch=state["batch"],
                   signature=state["signature"], days=DAYS["validation"], seeds=SEEDS, slots=[11, 287],
                   decision="five equal draws, high half inflow, same scalar on four states; low half E or B_K")
    stable(root/"selection.json", binding)
    results = {}
    for target in ("I", "K"):
        if target == "K":
            update(state, "joint", "直接解及留日完成，开始核对历史来源", stage="seal")
            binding = dict(binding, kalman=K, alignment=sources(state, "validation"), history=sha(root/"history.json"))
        results[target] = dict(zip(KEYS, pool(lambda key: fit_one(state, key, target), KEYS), strict=True))
    curve_plot(root, results)
    frozen = root/"freeze.json"
    previous = read(frozen) if frozen.exists() else {}
    h = stable(frozen, dict(**binding, fits=results, code=previous.get("code", state["code"]),
                           utc=previous.get("utc", index.timestamp())))
    require(read(frozen)["fits"] == results and h == sha(frozen), "seal readback")
    path = root/"opening.json"
    stable(path, dict(utc=read(path)["utc"] if path.exists() else index.timestamp(), sha256=h))
    token = opening(state)
    identity = dict(batch=state["batch"], runs=[job["result_rel"] for job in jobs.values()],
                    generation=Path(state["seal_rel"]).name, opening=token, code=read(frozen)["code"])
    rec = archive("seal", root, state["seal_rel"], identity)
    update(state, "joint", f"四频验证封存 {h}，回读通过并登记测试开放", receipt=rec, stage="seal")
