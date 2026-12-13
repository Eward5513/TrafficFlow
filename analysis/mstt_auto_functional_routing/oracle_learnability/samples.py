"""Aligned daily blocks. Cache once, with one seed resident during source verification."""
import hashlib
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .evidence import check, history_dir, verify
from .protocol import (BASE, CHANNELS, DAYS, N, SEEDS, SIZE, STATES, W, read, require, sha,
                       table, write)


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def pick(values, route):
    return np.where(route, values[:, 1], values[:, 0])


def winner(errors, fixed):
    return np.where(errors[:, 0] == errors[:, 1], fixed, errors[:, 1] < errors[:, 0]).astype(np.uint8)


def near(errors):
    return np.abs(errors[:, 1]-errors[:, 0]) <= 1e-6 * (1 + np.abs(errors).max(1))


def errors(x):
    return np.abs(x["final"][:, :, 0].astype(float) - x["y"][:, :1])


def labels(x):
    e = errors(x)
    return dict(inflow=winner(e, x["fixed"]), task=winner(x["loss"], x["fixed"]),
                delta=e[:, 1]-e[:, 0], e=e)


def permute(route, date):
    result = np.empty_like(route)
    for slot, (src, dst) in enumerate(zip(route.reshape(W, N), result.reshape(W, N)), 11):
        key = f"afr_v1|permute|{date}|{slot}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        dst[:] = np.random.Generator(np.random.PCG64(seed)).permutation(src)
    require(np.array_equal(result.reshape(W, N).sum(1), route.reshape(W, N).sum(1)), "route permutation")
    return result


def metrics(final, raw, y):
    err = np.abs(final.astype(float)-y)
    raw_mae = np.abs(raw.astype(float)-y).mean()
    cons = np.abs(final[:, 3].astype(float)-final[:, 2]-final[:, 0]+final[:, 1])
    denom = np.abs(y[:, 0]).sum(dtype=float)
    return dict(support=len(y), **{s+"_mae": v for s, v in zip(STATES, err.mean(0))},
                overall_mae=err.mean(), raw_mae=raw_mae, objective=err.mean()+.5*raw_mae,
                inflow_rmse=np.sqrt(np.mean(err[:, 0]**2)),
                inflow_wape=100*err[:, 0].sum()/denom if denom else None,
                conservation_mae=cons.mean(), conservation_max=cons.max(), negative_rate=(final < 0).mean())


def evaluate(x, route):
    if isinstance(route, dict):  # external single model
        return metrics(route["final"], route["raw"], x["y"])
    if isinstance(route, float):  # shared weight across four states
        def blend(values):
            return (1-route)*values[:, 0].astype(float) + route*values[:, 1].astype(float)
        def residual(p):
            return p[..., 3]-p[..., 2]-p[..., 0]+p[..., 1]
        final = blend(x["final"])
        endpoints = residual(x["final"].astype(float))
        require(np.allclose(residual(final), (1-route)*endpoints[:, 0]+route*endpoints[:, 1],
                            atol=1e-10, rtol=1e-10), "shared blend conservation")
        return metrics(final, blend(x["raw"]), x["y"])
    idx = np.arange(len(route))
    return metrics(x["final"][idx, route], x["raw"][idx, route], x["y"])


def load(cache, day, seed):
    with np.load(Path(cache) / f"{day}_{seed}.npz", allow_pickle=False) as z:
        return dict(z)


def join(blocks):
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def history(job, day, split, seed, observed, cache):
    root = history_dir(job, seed)
    p = root / "p5_p15" / split / day
    ident = read(p / "day_identity.json")
    node_sha = job["hashes"]["node_mapping.csv"]
    require(sha(root / "node_mapping.csv") == node_sha, root)
    for k, v in dict(date=day, sampling_seed=seed, dataset_id=job["dataset"], split=split,
                     observation_key="p5_p15", node_order_sha256=node_sha,
                     physical_definition_version="independent_fcd_v1").items():
        require(ident[k] == v, f"{p} {k}")
    path = p / "all_sp_c.npz"
    with np.load(path, allow_pickle=False) as z:
        require(tuple(z["channels"].tolist()) == CHANNELS and
                np.array_equal(z["target_slot"].reshape(-1), np.arange(11, 288)) and
                np.array_equal(z["window_start_slot"].reshape(-1), np.arange(W)), path)
        x = z["x_raw"]
    require(x.shape == (W, 12, N, 6) and np.isfinite(x).all() and
            np.array_equal(x[:, -1][:, :, [0, 4, 5]].reshape(SIZE, 3), observed), path)
    features = np.concatenate([x[:, -1], x.mean(1), x[:, -1]-x[:, 0], (x != 0).mean(1),
                               np.abs(np.diff(x, axis=1)).mean(1)], axis=2)
    np.save(cache / f"{day}_{seed}.npy", features.reshape(SIZE, -1).astype("float32"), allow_pickle=False)
    return dict(path=str(path), sha256=sha(path), identity_sha=sha(p / "day_identity.json"))


def read_seed(folder, parts, days, info, group):
    chunks = []
    pos = 0
    k = 1 if group == BASE else 2
    shapes = dict(y=(4,), final=(k, 4), raw=(k, 4), x=(3,))
    if k == 2:
        shapes.update(route=(), fixed=(), loss=(2,))
    if group in ("C", "E"):
        shapes["logits"] = (2,)
    for part in parts:
        path = folder / part["path"]
        check(path, part)
        n = part["rows"]
        require(n > 0 and part["first"] == pos and part["end"] == pos+n, path)
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        require({name: [list(v.shape), str(v.dtype)] for name, v in arrays.items()} == part["arrays"]
                and set(arrays) == shapes.keys() | {"index", "slot", "daytype"}, path)
        idx = np.arange(pos, pos+n)
        for name, expected in dict(index=idx, slot=11+idx % W,
                                   daytype=[info["daytypes"][days[i//W]] for i in idx]).items():
            require(np.array_equal(arrays[name], expected), f"{path} {name}")
        chunk = {}
        for name, shape in shapes.items():
            a = arrays[name]
            require(a.shape == (n, N, *shape) and np.isfinite(a).all(), f"{path} {name}")
            chunk[name] = a.reshape(-1, *shape)
        chunks.append(chunk)
        pos += n
    require(pos == W*len(days), f"incomplete {folder} {days}")
    return join(chunks)


def replay(x, item, split, seed, days):
    expected, = [r for r in item["metrics"] if r["split"] == split and int(r["seed"]) == seed]
    require(array_sha(x["y"]) == expected["target_sha"] and int(expected["support"]) == len(x["y"]), "target")
    if "route" in x:
        for name in ("route", "fixed"):
            require((x[name] <= 1).all() and x[name].dtype == np.uint8, name)
        require(np.array_equal(x["route"], x["logits"].argmax(1) if "logits" in x else x["fixed"]), "route")
        prod = sum(w*np.abs(x[name]-x["y"][:, None, :]).mean(2)
                   for name, w in (("final", 1.), ("raw", .5)))
        require(np.allclose(prod, x["loss"], atol=1e-5, rtol=1e-5), "production loss")
        # Match the original float32 arithmetic here, including exact ties.
        e = np.abs(x["final"][:, :, 0]-x["y"][:, :1])
        ids = dict(actual=x["route"], force_0=np.zeros_like(x["route"]), force_1=np.ones_like(x["route"]),
                   oracle_task=winner(x["loss"], x["fixed"]), oracle_inflow=winner(e, x["fixed"]),
                   flip=1-x["route"], permuted=np.concatenate([permute(a, d)
                   for a, d in zip(np.split(x["route"], len(days)), days)]))
        score = evaluate(x, ids["actual"])
    else:
        ids = {}
        score = metrics(x["final"][:, 0], x["raw"][:, 0], x["y"])
    rows = []

    def compare(policy, mae, objective, ref, field):
        a, b = float(ref[field]), float(ref["objective"])
        require(int(ref["support"]) == len(x["y"]) and np.allclose([mae, objective], [a, b],
                atol=1e-5, rtol=1e-5), f"{split} {seed} {policy}")
        rows.append(dict(split=split, seed=seed, policy=policy, support=len(x["y"]), inflow_mae=mae,
                         objective=objective, mae_diff=mae-a, objective_diff=objective-b,
                         target_sha=expected["target_sha"], x_sha=array_sha(x["x"]),
                         fixed_sha=array_sha(x["fixed"]) if ids else ""))

    compare("metrics_by_seed", score["inflow_mae"], score["objective"], expected, "final_inflow_mae")
    for policy, route in ids.items():
        ref, = [r for r in item["routes"] if r["split"] == split and int(r["seed"]) == seed and r["policy"] == policy]
        compare(policy, pick(e, route).mean(dtype=float), pick(x["loss"], route).mean(dtype=float), ref, "inflow_mae")
    return rows


def prepare(item, info, cache, out, use_history):
    evidence = verify(item, info)
    job = item["job"]
    base = job["group"] == BASE
    log, windows = [], []
    f3 = "available" if base and use_history else "disabled"
    parts = iter(evidence["artifacts"])
    for split, days in DAYS.items():
        for seed in SEEDS:
            group = []
            end = 0
            while end < len(days)*W:
                p = next(parts)
                require((p["split"], p["seed"]) == (split, seed), p["path"])
                group.append(p)
                end = p["end"]
            x = read_seed(Path(item["audit"]), group, days, info, job["group"])
            result = replay(x, item, split, seed, days)
            if seed == SEEDS[0]:
                anchor = result[0]
            require(all(result[0][k] == anchor[k] for k in ("target_sha", "fixed_sha")), "sampling identity")
            log.extend(result)
            for i, d in enumerate(days):
                block = {k: a[i*SIZE:(i+1)*SIZE] for k, a in x.items()}
                if base:
                    if f3 == "available":
                        try:
                            windows.append(history(job, d, split, seed, block["x"], cache))
                        except (OSError, KeyError, ValueError, EOFError, BadZipFile, IndexError, TypeError) as exc:
                            f3 = f"unavailable {d}/{seed} {exc}"
                    block = {k: block[k][:, 0] for k in ("final", "raw")}
                else:
                    block.update(road=np.tile(np.arange(N, dtype=np.int32), W),
                                 slot=np.repeat(np.arange(11, 288, dtype=np.int32), N),
                                 rest=np.full(SIZE, info["daytypes"][d], np.int32))
                np.savez(cache / f"{d}_{seed}.npz", **block)
            del x, block
    require(next(parts, None) is None, "unexpected trailing shard")
    evidence.update(history=windows, f3=f3, alignment=[r for r in log if r["policy"] == "metrics_by_seed"])
    write(out / "source.json", evidence)
    table(out / "reproduction.csv", log)
    return evidence
