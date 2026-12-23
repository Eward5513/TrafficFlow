"""Independent NumPy readback from verified CPU2 members, using a sorted weighted CDF."""
import os
from pathlib import Path

import numpy as np

import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from MSTT.high703.delivery import archive, contract, receipt, verified, verify_all
from MSTT.high703.protocol import (BRANCH, COUNTS, DAYS, FREQ, KEYS, SEEDS, control, read,
                                   require, sha, stable, update)
from MSTT.time_calendar import load_calendar
from .calibration import K, pool
from .score import BASE, N, RULES, SIDES


def inventory():
    require(index.ref() == BRANCH and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU1 CPU-only review")
    state = read(control()/"state.json")
    targets = {"seal-joint", "score-joint"} | {"check-"+f for f in FREQ} | {
        a+"-"+k for k in KEYS for a in ("fit", "validation", "test", "publish")}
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
    root = verified("joint", state["joint_rel"])
    sealed = verified("seal", state["seal_rel"])
    manifest = read(root/"manifest.json")
    freeze, token = read(sealed/"freeze.json"), read(sealed/"opening.json")
    require(manifest["jobs"] == state["jobs"] and manifest["runs"] == verify_all(state)
            and manifest["batch"] == state["batch"] and manifest["generation"] == state["generation"]
            and freeze["utc"] < token["utc"] and manifest["seal"] == receipt("seal")
            and sha(sealed/"freeze.json") == token["sha256"] == manifest["freeze"]
            and freeze["inputs"] == state["inputs"] and freeze["kalman"] == K and read(root/"qc.json")["passed"],
            "joint archive")
    return state, root, sealed


def medians(records, fits):
    # Prediction archives are read seed-first. Build the folds by calendar key,
    # so holding out a date always excludes all five draws from that date.
    days = DAYS["validation"]
    require(set(records) == {(day, seed) for day in days for seed in SEEDS}, "validation block keys")
    r, d = (np.stack([[records[day, seed][field] for seed in SEEDS] for day in days])
            for field in (0, 1))
    require(r.shape == d.shape == (len(days), len(SEEDS), 277, 703), "validation block axes")
    answers = {}
    for fold in ["full", *days]:
        dates = [day for day in days if day != fold]
        idx = [days.index(day) for day in dates]
        y, v = r[idx].ravel(), d[idx].ravel()
        mask = v != 0
        t = 0.
        if mask.any():
            cuts = y[mask]/v[mask]
            order = np.argsort(cuts, kind="stable")
            cumulative = np.cumsum(abs(v[mask][order]), dtype=float)
            t = float(np.clip(cuts[order[np.searchsorted(cumulative, cumulative[-1]/2)]], 0, 1))
        row = fits[fold]
        mae = float(abs(y-t*v).mean())
        require(abs(t-row["t"]) <= 1e-10 and abs(mae-row["mae"]) <= 1e-10 and row["dates"] == dates
                and row["zero"] == (~mask).sum() and row["n"] == y.size, (fold, t, row))
        answers[fold] = dict(alpha=t, mae=mae, n=y.size, dates=dates, seeds=SEEDS)
        if fold != "full":
            i = days.index(fold)
            held = float(abs(r[i]-t*d[i]).mean())
            held_base = float(abs(r[i]).mean())
            require(row["held_day"] == fold and abs(held-row["held"]) < 1e-10
                    and abs(held_base-row["held_base"]) < 1e-10, fold)
            answers[fold].update(held=held, held_base=held_base, held_n=r[i].size)
    return answers


def recompute(job, root, sealed):
    base = ar.cpu_root()
    key, f = job["key"], job["freq"]
    train = base/job["result_rel"]
    freeze = read(sealed/"freeze.json")
    status = rt.read_publish_status(job["run_id"])
    require(status["phase"] == "published" and status["training_archive"] == receipt(key+"_training")
            and status["experiment_index"] == "written", key)
    contract(train, job, read(control()/"manifests"/(job["run_id"]+".json")), read(sealed/"opening.json"))
    chosen = freeze["checkpoints"][key]
    require(read(train/"selection.json") == chosen, key)
    fits = {k: freeze["fits"][k][key] for k in ("I", "K")}
    records = {k: {} for k in fits}
    val = base/job["validation_rel"]
    require(sha(val/"network.npz") == freeze["networks"][key]
            and sha(val/"validation.json") == freeze["validation"][key], key)
    with np.load(val/"network.npz") as net:
        high, ids = net["decile"] >= 6, net["road_id"]
        require(high.sum() == 703 and np.array_equal(high, net["high"]) and ids.dtype.kind == "U"
                and len(set(ids)) == 1406 and np.array_equal(high, net["cls"] >= 2)
                and np.array_equal(np.flatnonzero(high), read(train/"initialization.json")["supervised"]), key)
    cal = load_calendar()
    c, k, lam = freeze["kalman"][f]
    comparisons, maximum = {}, 0.
    with np.load(root/"paired.npz") as grid:
        paired = {side: grid[side][FREQ.index(f)] for side in SIDES}
    for split in ("validation", "test"):
        folder = val if split == "validation" else base/job["audit_rel"]
        prior = sealed if split == "validation" else root
        sides = ("full", "oof") if split == "validation" else ("test",)
        saved = {}
        for side in sides:
            with np.load(root/"tables"/key/(side+".npz")) as z:
                saved[side] = z["error"]
        proof = read(folder/(split+".json"))
        require(proof["selection"] == chosen and (proof["utc"] < freeze["utc"] if split == "validation"
                else proof["utc"] > read(sealed/"opening.json")["utc"]), split)
        for j, seed in enumerate(SEEDS):
            with np.load(train/f"predictions/seed_{seed}/{split}.npz") as pred:
                predictions = {name: pred[name][:, 0] for name in ("pred_raw", "y_raw", "raw_pred_physical")}
            for i, day in enumerate(DAYS[split]):
                path = f"{split}/{seed}/{day}.npz"
                name = folder/path
                require(sha(name) == proof["rows"][j]["points"][path], name)
                with np.load(name) as z:
                    sample = np.arange(277)+277*i
                    require(str(z["day"]) == day and int(z["seed"]) == seed and str(z["run"]) == job["run_id"]
                            and str(z["dataset"]) == job["dataset_id"] and str(z["split"]) == split
                            and np.array_equal(sample, z["sample"]) and np.array_equal(z["slot"], np.arange(11, 288))
                            and (z["rest"] == int(cal[day]["arranged_rest"])).all()
                            and (z["dow"] % 7 == int(cal[day]["dow"])).all()
                            and np.array_equal(z["y"], predictions["y_raw"][sample])
                            and np.array_equal(z["F"][..., 0, :], predictions["pred_raw"][sample])
                            and np.array_equal(z["F"][..., 1, :], predictions["raw_pred_physical"][sample]), name)
                    e, expert = [z[n][..., 0, 0].astype(float) for n in ("E", "F")]
                    x, y = z["x"].astype(float), z["y"][..., 0].astype(float)
                with np.load(prior/"prior"/f/path) as z:
                    require(np.array_equal(z["road_id"], ids) and np.all(x <= y), name)
                    h = (1.-k*(1.-c))*z["A_hist"]+k*x
                    b = e+lam*(h-e)
                    require(abs(b-z["B_K"]).max() < 1e-10 and abs(h-z["H"]).max() < 1e-10, name)
                    # Retain the exact frozen baseline for ratio ties.
                    b = z["B_K"]
                if split == "validation":
                    require((day, seed) not in records["I"], (key, day, seed))
                    step = expert[:, high]-e[:, high]
                    records["I"][day, seed] = (y[:, high]-e[:, high], step)
                    records["K"][day, seed] = (y[:, high]-b[:, high], (1-lam)*step)
                for side in sides:
                    fold = day if side == "oof" else "full"
                    t, u = [fits[target][fold]["t"] for target in ("I", "K")]
                    values = []
                    for rule, alpha in enumerate([0., 1., .5, t, 0., 1., .5, t, u]):
                        ref = e if rule < 4 else b
                        output = ref.copy()
                        proposal = (1-alpha)*e[:, high]+alpha*expert[:, high]
                        output[:, high] = proposal if rule < 4 else (1-lam)*proposal+lam*h[:, high]
                        pair = []
                        for floor in (0, 1):
                            actual, original = (np.maximum(output, x), np.maximum(ref, x)) if floor else (output, ref)
                            require(np.array_equal(actual[:, ~high], original[:, ~high]), name)
                            err = abs(y-actual)
                            gain = abs(y-original)-err
                            require(abs(gain.mean()-gain[:, high].mean()/2) < 1e-10, name)
                            pair.append([err.sum(), err[:, ~high].sum(), err[:, high].sum()])
                        values.append(pair)
                    v = np.asarray(values)/N
                    error = max(abs(v-saved[side][i, j, ..., :3]/N).max(), abs(v[..., 0]-paired[side][i, j]).max())
                    require(error < 1e-10, (path, error))
                    maximum = max(maximum, float(error))
                    comparisons[f"{side}/{seed}/{day}"] = dict(mae=v[..., 0].tolist(),
                        gains=(v[BASE, :, 0]-v[..., 0]).tolist(), high=(2*v[..., 2]).tolist(), low=(2*v[..., 1]).tolist())
    require(len(comparisons) == 65, key)
    return dict(max_delta=maximum, paired=comparisons, medians={k: medians(records[k], fits[k]) for k in fits})


def review():
    state, root, sealed = inventory()
    folder = control()/"review"
    rel = str(Path(state["joint_rel"]).with_name(state["generation"]+"_review"))
    info = dict(batch=state["batch"], generation=Path(rel).name, code=index.head(),
                source=receipt("joint"), runs=[v["result_rel"] for v in state["jobs"].values()])
    try:
        if not (folder/"checks.json").exists():
            results = pool(lambda key: recompute(state["jobs"][key], root, sealed), KEYS)
            for log in control().glob("review_*.log"):
                if log.stat().st_size:
                    ar.atomic(folder/"logs"/log.name, log.read_bytes())
            stable(folder/"checks.json", dict(passed=True, jobs=dict(zip(KEYS, results)), test_blocks=100, fits=40))
        stable(folder/"state.json", state)
        for log in [*control().glob("controller_*.log"), *control().glob("logs/score-*.log")]:
            ar.atomic(folder/"logs"/log.name, log.read_bytes())
        rec = archive("acceptance", folder, rel, info)
        update(state, "joint", "CPU2 分片独立回读，40 个验证解、100 块测试和低半恒等式通过",
               stage="review", receipt=rec)
    except Exception as exc:
        update(state, "joint", f"复核中断，保留原件 {type(exc).__name__}", failed=True, stage="review")
        raise
