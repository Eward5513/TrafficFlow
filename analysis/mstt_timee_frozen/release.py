"""Independent, CPU-only acceptance of the published experiment before reporting."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os

import numpy as np

import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from MSTT.frozen.delivery import contract, verify_all
from MSTT.frozen.protocol import (BEST, BRANCH, COUNTS, DAYS, FREQ, KEYS, SEEDS, control, read, require, sha, stable)


def inventory():
    require(index.ref() == BRANCH and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU1 CPU-only review")
    state = read(control()/"state.json")
    targets = {"seal-joint", "score-joint"} | {"check-"+f for f in FREQ} | {
        a+"-"+k for k in KEYS for a in ("fit", "test", "publish")}
    require(state["stage"] == "verified" and state["error"] is None and set(state["jobs"]) == set(KEYS) and
            set(state["completed"]) == targets and len(state["completed"]) == len(targets), targets)
    success = []
    for token, w in state["workers"].items():
        require(w["status"] in ("interrupted", "failed", "done"), token)
        if w["status"] == "done":
            require(w["exit"] in (0, None) and read(control()/"exits"/(token+".json")) ==
                    dict(pid=w["pid"], ticks=w["ticks"], code=w["code"], rc=0), token)
            require(w.get("seen") if w["action"] in ("fit", "test") else not w["gpu_uuid"], token)
            success.append(w["action"]+"-"+w["key"])
    require(set(success) == targets and len(success) == len(targets), success)
    for event in state["events"]:
        uuids = [u for _, u, _ in event["active"] if u]
        require(len(uuids) == len(set(uuids)) == event["count"] <= 4, event)
    require(0 < state["observed_peak"] <= state["reservations_peak"] ==
            max(v["count"] for v in state["events"]) <= 4, "GPU ceiling")
    joint = read(control()/"receipts/joint.json")
    root = ar.verify(joint)
    manifest, freeze, opening = [read(root/(k+".json")) for k in ("manifest", "freeze", "opening")]
    files = read(ar.cpu_root()/joint["receipt"])["files"]
    require(root == ar.cpu_root()/state["joint_rel"] and manifest["jobs"] == state["jobs"]
            and len(files) == joint["files"] and sum(x["bytes"] for x in files.values()) == joint["bytes"]
            and manifest["runs"] == verify_all(state) and manifest["batch"] == state["batch"]
            and manifest["generation"] == state["generation"] and freeze["utc"] < opening["utc"]
            and sha(root/"freeze.json") == opening["sha256"] == manifest["freeze"]
            and read(root/"qc.json")["passed"], "joint archive")
    for split in ("validation", "test"):
        rows = read(root/f"{split}_aligned.json")
        names = {f"{f}/{split}_{d}_{s}.npz" for f in FREQ for d in DAYS[split] for s in SEEDS}
        require({v["name"] for v in rows} == names and len(rows) == len(names)
                and not any(r["missing"] or r["duplicates"] for r in rows), split)
    with np.load(root/"paired.npz") as z:
        for side, n in (("oof", 4), ("full", 4), ("test", 5)):
            grid = z[side]
            require(grid.shape == (3, 4, n, 5, 3, 12, 2) and np.isfinite(grid).all(), side)
    return state, root


def training(job, frozen):
    root = ar.cpu_root()/job["result_rel"]
    status = rt.read_publish_status(job["run_id"])
    require(status["phase"] == "published" and status["experiment_index"] == "written" and
            status["training_archive"] == read(control()/"receipts"/(job["key"]+"_training.json")), job)
    contract(root, job, read(control()/"manifests"/(job["run_id"]+".json")))
    audit = ar.cpu_root()/job["audit_rel"]
    key = job["key"]
    require(sha(root/"static.npz") == frozen["static"][key] and sha(audit/"network.npz") == frozen["networks"][key]
            and sha(audit/"validation.json") == frozen["validation"][key], key)
    init = read(root/"initialization.json")
    require(init["counts"] == {"A": [1406], "B": [703, 703], "C": [421, 282, 281, 422]}[job["group"]]
            and not init["duplicates"] and not init["missing"], key)
    first = frozen["checkpoints"][key]["expert"]
    require(first["identity"]["dependency"] == frozen["inputs"][job["freq"]]["checkpoint"], key)
    order = []
    for stage in ("expert", "gate"):
        folder = root/stage
        accepted = read(folder/"accepted.json")
        require(accepted == frozen["checkpoints"][key][stage] and accepted["utc"] < frozen["utc"], key)
        if stage == "gate":
            require(accepted["identity"]["dependency"] == dict(**first["winners"]["I"], run=job["run_id"],
                    accepted=sha(root/"expert/accepted.json")) and first["utc"] < accepted["utc"], key)
        curve = read(folder/"training_history.json")
        order.append(tuple(v["order_sha"] for v in curve))
        for role in BEST:
            i = int(np.argmin([v[role] for v in curve]))
            require(i+1 == accepted["winners"][role]["epoch"] and np.max(abs(
                np.array(curve[i]["per_seed"])-accepted["winners"][role]["validation"]["per_seed"])) <= 2e-5, key)
        modules = read(folder/"modules.json")
        private = 55396*job["experts"]
        extra = 1153 if stage == "gate" else 0
        require(modules["independent"] and modules["modules"][""] ==
                dict(total=699464+private+extra, trainable=extra or private), key)
        for epoch in (1, 5, 20, 50, 100):
            p, = curve[epoch-1]["probes"]
            require(min(p["movement"]) > 0 and min(p["after_clip"]) > 0 and p["teacher"]["max"] == 0, p)
            if stage == "gate":
                require(p["expert"]["max"] == 0 and (epoch > 1 or p["min"] == p["max"] == .5), p)
            else:
                for item in p["matrix"]:
                    require(min(item["final_via_last_and_raw"]) > 0 and all(
                        v > 0 if j == item["owner"] else v == 0
                        for j, m in enumerate(item["gradients"]) for v in m.values()), item)
    return order


def contribute(rows, tag, fit, y, delta):
    # Independently check weighted mass on either side of the clipped answer.
    # Keep zero movements in both endpoint losses and the objective denominator.
    t = fit["t"]
    require(0 <= t <= 1, tag)
    nz = delta != 0
    mass = np.abs(delta)
    ratio = np.divide(y, delta, where=nz, out=np.zeros_like(y))
    movement = t*delta
    error = np.abs(y-movement)
    exact = error <= (np.abs(y)+np.abs(movement))*(4*np.finfo(float).eps)
    totals = [y.size, nz.sum(), mass.sum(), np.sum(mass, where=ratio < t), np.sum(mass, where=ratio > t),
              np.abs(y).sum(), np.abs(y-delta).sum(), error.sum(), (exact & nz).sum(), (exact & ~nz).sum()]
    if tag not in rows:
        rows[tag] = (fit, np.zeros(len(totals)))
    old, accum = rows[tag]
    require(old == fit, tag)
    accum += totals


def coefficients(rows, frozen, key, day, owner, y, e, f, w, b, lam):
    for target in ("I", "K", "J"):
        policy = frozen["fits"][target][key]
        if target == "J":
            scale = np.array([[1.], [.5]])
            r, d = scale*(y[..., None, :]-e), scale*(f-e)
        else:
            r = y[..., 0]-(e[..., 0, 0] if target == "I" else b)
            d = (f[..., 0, 0]-e[..., 0, 0])*(1 if target == "I" else 1-lam)
        groups = [(r[:, owner == j], d[:, owner == j]) for j in range(int(owner.max())+1)]
        for fold in ("full", *DAYS["validation"]):
            if fold == day:
                continue
            fit = policy[fold]
            require(fit["dates"] == [v for v in DAYS["validation"] if v != fold], key)
            tag = target, fold, key
            contribute(rows, tag+("FIX",), fit["FIX"], r, d)
            for i, (rr, dd) in enumerate(groups):
                contribute(rows, tag+("GROUP", i), fit["GROUP"][i], rr, dd)
            if target != "J":
                left = np.array([v["t"] for v in fit["GROUP"]])[owner]
                contribute(rows, tag+("MIX",), fit["MIX"], r-left*d, (w-left)*d)
                contribute(rows, (target, fold, key[0], "POOL"), fit["POOL"], r, d)


def medians(records):
    joined = {}
    for rows in records:
        for tag, (r, acc) in rows.items():
            if tag not in joined:
                joined[tag] = (r, np.zeros_like(acc))
            other, total = joined[tag]
            require(r == other, tag)
            total += acc
    # Ten fits per frequency of each objective including 1/2/4 groups, plus MIX and pooled fits.
    require(len(joined) == 5*(4*(3*(3+7)+2*3)+2*3), "coefficient coverage")
    for tag, (r, vals) in joined.items():
        n, used, mass, below, above, left, right, value, ties, zero_exact = vals
        scale = 2. if tag[0] == "J" else 1.
        t = r["t"]
        tol = 1e-9*max(1, mass)
        require(r["n"] == n and r["used"] == used and r["zero"] == n-used and abs(mass-r["mass"]) <= tol
                and (t == 0 or below <= mass/2+tol) and (t == 1 or above <= mass/2+tol)
                and 0 <= r["ties"] == ties <= used and 0 <= r["zero_exact"] == zero_exact <= n-used
                and r["endpoint"] == (t in (0, 1)) and r["fallback"] == (mass == 0)
                and (mass != 0 or t == 0), (tag, vals, r))
        for name, actual in (("left", left), ("right", right), ("mae", value)):
            require(abs(r[name]-scale*actual/n) < 2e-8, (tag, name))
    print(len(joined), "validation answers including shared fits, full and leave-day-out, verified")


def recalculate(frozen, rules, key, day, side, x, y, e, f, w, owner, road, table, hist, c, k, lam):
    h = hist+k*(x-(1-c)*hist)
    pair = []
    for mode in range(3):
        fold = day if side == "oof" else "full"
        a = frozen["fits"]["K" if mode == 2 else "I"][key][fold]
        j = frozen["fits"]["J"][key][fold]
        group = np.array([r["t"] for r in a["GROUP"]])[owner]
        rho = a["MIX"]["t"]
        weights = dict(E=0., F=1., EQ=.5, FIX=a["FIX"]["t"], GROUP=group, GATE=w,
                       MIX=group+rho*(w-group), POOL=a["POOL"]["t"], FIX_J=j["FIX"]["t"],
                       GROUP_J=np.array([r["t"] for r in j["GROUP"]])[owner], ROAD=road, TABLE=table)
        require(set(weights) == set(rules), rules)
        values = []
        for rule in rules:
            v = weights[rule]
            p = (1-v)*e+v*f
            if mode:
                p += lam*(h-p)
            mae = np.abs(p-y).mean()
            bounded = np.abs(np.maximum(p, x)-y).mean()
            require(abs(mae-bounded-(x-p).clip(min=0).mean()) < 1e-10, (key, day, side, rule))
            values.append([mae, bounded])
        pair.append(values)
    return np.asarray(pair)


def accepted_outputs(root, job, proof, split, seed):
    data = {}
    for stage in ("expert", "gate"):
        wins = proof["accepted"][stage]["winners"]
        for role in BEST:
            if role == "J" and wins["I"]["epoch"] == wins["J"]["epoch"]:
                data[stage, role] = data[stage, "I"]
                continue
            rel = f"{stage}/predictions/{role}/{split}/seed_{seed}.npz"
            require(sha(root/rel) == proof["rows"][seed-42]["files"][rel], rel)
            with np.load(root/rel) as a:
                require(str(a["checkpoint"]) == wins[role]["sha256"] and str(a["run"]) == job["run_id"]
                        and int(a["seed"]) == seed and str(a["split"]) == split and a["dates"].tolist() == DAYS[split]
                        and np.array_equal(a["sample"], np.arange(COUNTS[split])) and
                        np.array_equal(a["slot"], np.tile(np.arange(11, 288), len(DAYS[split]))), rel)
                data[stage, role] = a["pair"], a["weight"]
    return data


def review_job(root, job, frozen, rules, paired):
    key, freq = job["key"], job["freq"]
    order = training(job, frozen)
    audit = ar.cpu_root()/job["audit_rel"]
    run = ar.cpu_root()/job["result_rel"]
    c, k, lam = frozen["kalman"][freq]
    with np.load(audit/"network.npz") as net, np.load(run/"static.npz") as ref:
        owner, ids, cls = net["owner"], net["road_id"], net["cls"]
        require(len(set(ids)) == 1406 and ids.dtype.kind == "U" and np.array_equal(owner, cls*job["experts"]//4),
                key)
        road, table, train, codes = ref["road"], ref["table"], ref["w"], ref["codes"]
        require(np.array_equal(road, train.mean(0, dtype=float)) and all(
            np.array_equal(table[i], train[codes == i].mean(0, dtype=float) if (codes == i).any() else road)
            for i in range(48)), key)
    rows = {}
    checks = {}
    for split in ("validation", "test"):
        proof = read(audit/(split+".json"))
        stats = read(run/(split+"_sampling_metrics.json"))
        require(proof["job"] == job and proof["stats"] == stats and proof["seeds"] == SEEDS and not proof["missing"]
                and proof["accepted"] == frozen["checkpoints"][key] and
                ((proof["utc"] < frozen["utc"]) == (split == "validation")), split)
        for i, seed in enumerate(SEEDS):
            official = accepted_outputs(run, job, proof, split, seed)
            errors = {k: np.zeros((2, 4)) for k in official}
            for j, day in enumerate(DAYS[split]):
                rel = f"{split}/{seed}/{day}.npz"
                require(sha(audit/rel) == proof["rows"][i]["points"][rel], rel)
                with np.load(audit/rel) as a, np.load(root/"prior"/freq/rel) as p:
                    require(str(a["day"]) == day == str(p["day"]) and str(a["run"]) == job["run_id"]
                            and str(a["split"]) == str(p["split"]) == split and int(a["seed"]) == seed == int(p["seed"])
                            and str(a["dataset"]) == job["dataset_id"] == str(p["dataset"])
                            and np.array_equal(ids, p["road_id"]) and np.array_equal(cls, p["cls"])
                            and np.array_equal(a["slot"], np.arange(11, 288)) and np.array_equal(p["slots"], a["slot"])
                            and np.array_equal(a["sample"], j*277+np.arange(277)), rel)
                    y, x, e, f, w = [a[v].astype(float) for v in ("y", "x", "E", "F", "w")]
                    require(y.shape == (277, 1406, 4) and (0 <= x).all() and (x <= y[..., 0]).all(), rel)
                    observed = table[a["rest"]*24+a["slot"]//12]
                    hist, b = p["A_hist"], p["B_K"]
                    h = hist+k*(x-(1-c)*hist)
                    require(np.array_equal(p["H"], h) and np.array_equal(b, (1-lam)*e[..., 0, 0]+lam*h), rel)
                    sl = slice(j*277, (j+1)*277)
                    require(np.array_equal(official["expert", "I"][0][sl], f)
                            and np.array_equal(official["expert", "I"][1][sl], a["Fc"])
                            and np.array_equal(official["gate", "I"][1][sl], w), rel)
                active = w[..., None, None]
                gap = np.abs(official["gate", "I"][0][sl]-((1-active)*e+active*f))
                require(gap.max() <= 2e-4, (rel, gap.max(), np.unravel_index(gap.argmax(), gap.shape)))
                checks[rel] = dict(gate_max=float(gap.max()), at=list(map(int, np.unravel_index(gap.argmax(), gap.shape))),
                                   exceeded=0, nonfinite=0, paired={})
                for tag, (out, _) in official.items():
                    errors[tag] += np.abs(out[sl]-y[..., None, :]).sum((0, 1))
                if split == "validation":
                    coefficients(rows, frozen, key, day, owner, y, e, f, w, b, lam)
                for side in (("oof", "full") if split == "validation" else ("test",)):
                    ref = paired[side]["ABC".index(key[0]), FREQ.index(freq), j, i]
                    actual = recalculate(frozen, rules, key, day, side, x, y[..., 0], e[..., 0, 0],
                                         f[..., 0, 0], w, owner, road, observed, hist, c, k, lam)
                    require(np.max(np.abs(ref-actual)) < 1e-10, (rel, side, key))
                    checks[rel]["paired"][side] = float(np.max(np.abs(ref-actual)))
            for (stage, role), total in errors.items():
                channel = total/(COUNTS[split]*1406)
                scores = np.array([channel[0, 0], channel[0].mean()+.5*channel[1].mean()])
                require(np.max(abs(scores-stats[stage+"_"+role]["per_seed"][i])) <= 2e-5, split)
    require(len(checks) == 45, key)
    print(key, "published predictions, four winners and paired cells verified, max gate delta",
          max(x["gate_max"] for x in checks.values()), flush=True)
    return rows, order, checks


def review(state, root):
    frozen, schema = read(root/"freeze.json"), read(root/"schema.json")
    with np.load(root/"paired.npz") as z:
        paired = dict(z)
    with ThreadPoolExecutor(max_workers=min(4, len(os.sched_getaffinity(0)))) as pool:
        records = list(pool.map(lambda k: review_job(root, state["jobs"][k], frozen, schema["rules"], paired), KEYS))
    medians([v[0] for v in records])
    for f in FREQ:
        require(len({tuple(o) for k, (_, o, _) in zip(KEYS, records) if state["jobs"][k]["freq"] == f}) == 1, f)
    print("All 540 run/day/draw shards, 25 CPU2 receipts and paired orders verified", flush=True)
    return {k: r[2] for k, r in zip(KEYS, records, strict=True)}


def acceptance_index(state, generation, receipt=None, reports=None, failure=None):
    item = index.event("audit", generation, state["batch"])
    with ar.locked(index.control()/(item["key"]+".lock")):
        item = index.event("audit", generation, state["batch"])
        item.update(identity=f"独立发布复核 · {generation}", time=index.timestamp(),
                    conditions="四频 · p5_p15 · physical_independent_fcd_v1 · MSTT in_all_sp_c__out_all · 42 · 评估42–46",
                    runs="十二项训练及回放来源见 "+state["joint_rel"]+"/manifest.json",
                    scope=f"基线 {state['base']}，完整控制状态与回读证据。")
        if failure:
            item["failure"] = failure
        elif receipt:
            item.pop("failure", None)
            item["archive"] = receipt
            item["scope"] += "逐点、分折与归档核验通过。"
        index.update(item, reports=reports, commit=False)


def accept(state, root, identity):
    """Archive only new independent checks and logs that closed after the score snapshot."""
    folder = control()/"acceptance"/identity["review"][:12]
    record = folder/"manifest.json"
    if not record.exists():
        stamp = index.timestamp()[:19].replace("-", "").replace(":", "")
        generation = stamp+"Z_"+index.head()[:10]+"_review"
        dest = Path(state["joint_rel"]).with_name(generation)
        stable(record, dict(identity=identity, destination=str(dest), source=read(control()/"receipts/joint.json"),
                            code=index.head(), runs=[j["result_rel"] for j in state["jobs"].values()]))
    meta = read(record)
    require(meta["identity"] == identity, meta)
    dest = meta["destination"]
    acceptance_index(state, dest)
    try:
        proof = folder/"checks.json"
        if not proof.exists():
            checks = review(state, root)
            count = sum(len(row["paired"])*3*12*2 for part in checks.values() for row in part.values())
            require(count == 56160, count)
            stable(proof, dict(utc=index.timestamp(), passed=True, jobs=checks, paired_cells=count, coefficients=750))
        require(read(proof)["passed"], proof)
        stable(folder/"final_state.json", state)
        logs = [*control().glob("controller_*.log"), *[Path(w["log"]) for w in state["workers"].values()
                if w["action"] == "score" and not (root/"logs"/Path(w["log"]).name).exists()]]
        for log in logs:
            ar.atomic(folder/"logs"/log.name, log.read_bytes())
        receipt = ar.archive(folder, dest, meta)
        require(ar.verify(receipt) == ar.cpu_root()/dest, dest)
        stable(control()/"receipts/acceptance.json", receipt)
        acceptance_index(state, dest, receipt)
        return receipt
    except Exception as exc:
        acceptance_index(state, dest, failure=f"回读或归档失败，已保留现场 · {type(exc).__name__}")
        raise
