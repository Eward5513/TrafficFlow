"""GPU stages. One immutable native shard and one candidate bundle per UID."""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .identity import bind, check_frozen
from .protocol import (DAYS, PERIODS, RANDOM, SEEDS, SLOTS, arrays, digest, freeze, read, receipt, require,
                       roster, sha, verified, write)
from .replay import candidates, check_trace, compare, cpu, explicit, fingerprint, native, probability


def batch(sample, count=1):
    return {k: v[None].expand(count, *v.shape).contiguous().cuda() for k, v in sample.items()}


def benchmark(models, samples):
    from MSTT.trainer import _day_type, time_features
    timings = []
    for n in (1, 32):
        x = {k: torch.stack([example[k] for example in samples[:n]]).cuda() for k in samples[0]}
        for role, model in models.items():
            s = model.blocks[0].spatial
            taps = {}
            try:
                native(model, x, taps=taps)
                h = taps["H"]
                tod, dow = time_features(x, 12)
                day = _day_type(model, x)
                tasks = {"forward": lambda: model(x["x"], tod, dow, observed_raw=x["x_raw"], day_type=day),
                         "spatial": lambda: s(h)}
                if role == "SPA":
                    roads = h.flatten(0, 1)
                    p = s.queries(h[:, -1])[:, None].expand(-1, 12, -1, -1).flatten(0, 1)
                    z = s.node2proxy(p, roads)
                    tasks.update(readout=lambda: s.queries(h[:, -1]), collect=lambda: s.node2proxy(p, roads),
                                 distribute=lambda: s.proxy2node(roads, z))
                for name, fn in tasks.items():
                    fn()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    baseline = torch.cuda.memory_allocated()
                    times = []
                    for _ in range(5):
                        start = time.perf_counter()
                        fn()
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)
                    timings.append(dict(role=role, batch=n, module=name, seconds=times,
                                        windows_s=n / np.mean(times), baseline_bytes=baseline,
                                        peak_bytes=torch.cuda.max_memory_allocated()))
            except torch.cuda.OutOfMemoryError:
                if n == 1 and role == "SPA":
                    raise
                timings.append(dict(role=role, batch=n, module="unavailable", reason="OOM"))
                torch.cuda.empty_cache()
    return timings


def prediction_subset(info, rows):
    """Read each large official archive once, keep only the registered rows."""
    mapped = {}
    for split in ("validation", "test"):
        for seed in SEEDS:
            path = Path(info["path"]) / f"predictions/seed_{seed}/{split}.npz"
            scope = f"{info['role']} {split} seed {seed} {path}"
            sidecar = read(path.with_suffix(".identity.json"))
            expected = dict(run_id=path.parents[2].name, checkpoint_role="inflow", checkpoint_sha256=info["checkpoint"],
                            split=split, seed=seed, sample_count=277 * DAYS[split])
            for key, value in expected.items():
                require(sidecar.get(key) == value, f"{scope} {key}: expected {value}, got {sidecar.get(key)}")
            chosen = [r for r in rows if r["split"] == split and r["seed"] == seed]
            with np.load(path) as a:
                index = a["sample_index"].reshape(-1)
                require(index.dtype.kind in "iu" and np.array_equal(np.sort(index), np.arange(expected["sample_count"]))
                        and np.array_equal(a["window_start_slot"].reshape(-1), index % 277)
                        and np.array_equal(a["target_slot"].reshape(-1), index % 277 + 11),
                        f"{scope} sample index or target mismatch")
                lookup = {int(v): i for i, v in enumerate(index)}
                take = [lookup[r["row"]] for r in chosen]
                require(np.array_equal(a["target_slot"].reshape(-1)[take], [r["target"] for r in chosen])
                        and np.array_equal(a["day_index"].reshape(-1)[take] % 7,
                                           [int(r["calendar"]["dow"]) for r in chosen]), f"{scope} archive slot/day")
                selected = {}
                for name in ("raw_pred_physical", "pred_raw", "y_raw"):
                    value = a[name]
                    require(value.shape == (expected["sample_count"], 1, 1406, 4) and np.isfinite(value).all(),
                            f"{scope} invalid {name} shape or nonfinite values")
                    selected[name] = value[take, 0]
                values = np.stack([selected["raw_pred_physical"], selected["pred_raw"]], axis=1)
                for r, y, pred in zip(chosen, selected["y_raw"], values):
                    require(fingerprint(torch.from_numpy(y)) == r["label"] and np.isfinite(pred).all(),
                            f"{scope} {r['uid']} label or prediction")
                    mapped[r["uid"]] = pred
    return mapped


def capture_paths(base, row):
    uid = row["uid"]
    files = [base / f"cache/{uid}.npz", base / f"arrays/native/{uid}.npz"]
    if row["anchor"]:
        files.append(base / f"arrays/anchors/{uid}.npz")
    return files


def edit_paths(base, uid):
    return [base / f"arrays/interventions/{uid}.npz", base / f"manifests/operations/{uid}.json"]


def progress(base, phase, uid, count, reused, **kwargs):
    write(base / "progress.json", dict(phase=phase, uid=uid, completed=count, reused=reused,
                                       time=time.time(), **kwargs))


@torch.inference_mode()
def capture(base, job, official):
    run, models, identity, data = bind(base, job, official)
    rows = identity["rows"]
    official_outputs = {role: prediction_subset(info, rows) for role, info in identity["models"].items()}
    archive_hashes = read(base / "manifests/official.json")
    source = digest([identity, archive_hashes])
    model = models["SPA"]
    s = model.blocks[0].spatial
    weights = base / "arrays/parameters.npz"
    if not verified(base, "parameters", source, [weights]):
        arrays(weights, W=cpu(s.readout.weight), bias=cpu(s.readout.bias),
               out_bias=cpu(s.proxy2node.out_proj.bias), degree=cpu(run.graph.in_degree()) - 1)
        receipt(base, "parameters", source, [weights])
    timing = base / "tables/benchmark.json"
    if not verified(base, "benchmark", source, [timing]):
        write(timing, dict(device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                           measurements=benchmark(models, list(data.values()))))
        receipt(base, "benchmark", source, [timing])
    reused = 0
    for i, row in enumerate(rows):
        uid = row["uid"]
        paths = capture_paths(base, row)
        progress(base, "capture", uid, i, reused, planned=len(rows))
        if verified(base, uid, source, paths):
            reused += 1
            continue
        x = batch(data[uid])
        taps = {}
        predictions = {role: native(m, x, taps=taps if role == "SPA" else None) for role, m in models.items()}
        trace = explicit(s, taps["H"][0])
        qc, directions = check_trace(model, x, taps, trace, predictions["SPA"], row["anchor"])
        if row["split"] != "train":
            for role, pred in predictions.items():
                target = torch.as_tensor(official_outputs[role][uid], device=run.device)
                compare(qc, "official_" + role, pred[0], target, physical=True)
        for key in ("P", "Z", "C", "B", "U", "V2", "J"):
            require(trace[key].dtype == torch.float32, "FP32 only")
        cache = {k: cpu(v) for k, v in trace.items()}
        cache.update(H=cpu(taps["H"][0]), residual=cpu(taps["residual"][0]), directions=cpu(directions))
        arrays(paths[0], **cache)
        arrays(paths[1], P=cache["P"], Z=cache["Z"], y=cpu(x["y_raw"][0, 0]),
               observed=cpu(x["x_raw"][0, -1]), **{k: cpu(v[0]) for k, v in predictions.items()})
        if row["anchor"]:
            arrays(paths[2], **{k: cache[k] for k in ("C", "B", "U", "K2", "V2", "directions", "Q1", "J", "update")})
        receipt(base, uid, source, paths, qc=qc, schema={k: list(v.shape) for k, v in cache.items()},
                full=len(models) + 3 * int(row["anchor"]), suffix=1 + 2 * int(row["anchor"]))
    check_frozen(models, identity)
    progress(base, "captured", None, len(rows), reused)


def reference_source(base, identity, controls):
    train = [r["uid"] for r in identity["rows"] if r["split"] == "train"]
    require(controls["train"] == train, f"{base} reference fit differs from training roster")
    hashes = [sha(base / f"receipts/{uid}.json") for uid in ["parameters", *train]]
    return digest([identity, hashes, {k: v for k, v in controls.items() if k != "references"}])


def load_references(base, identity):
    controls = read(base / "manifests/controls.json")
    path = base / "arrays/references.npz"
    require(verified(base, "references", reference_source(base, identity, controls), [path]),
            f"{base} missing reference receipt")
    require(sha(path) == controls["references"], f"{base} reference hash")
    with np.load(path) as a:
        refs = {name: {k: a[f"{name}_{k}"] for k in "PCBZ"} for name in ("train", *PERIODS)}
    shapes = {"P": (8, 96), "C": (12, 4, 8, 1406), "B": (12, 4, 1406, 8), "Z": (12, 8, 96)}
    for name, group in refs.items():
        for key, value in group.items():
            require(value.shape == shapes[key] and np.isfinite(value).all(), f"{path} {name}_{key} invalid")
            if key in ("C", "B"):
                probability(torch.from_numpy(value), f"{path} {name}_{key}")
    return refs, controls


def fitted(base, identity):
    if (base / "manifests/controls.json").exists():
        return load_references(base, identity)
    rows = [r for r in identity["rows"] if r["split"] == "train"]
    require(len(rows) == 60 and all(r["seed"] == 42 for r in rows), "invalid reference fit")
    with np.load(base / "arrays/parameters.npz") as a:
        w = a["W"].astype(float)
    means = {k: {} for k in ("train", *PERIODS)}
    road = np.zeros_like(w)
    importance = np.zeros(8)
    for r in rows:
        with np.load(base / f"cache/{r['uid']}.npz") as a:
            for k in "PCBZ":
                v = a[k].astype(float)
                for name in ("train", r["period"]):
                    dest = means[name]
                    dest[k] = dest.get(k, 0) + v
            road += abs(w) * np.linalg.norm(a["H"][-1].astype(float), axis=-1)
            importance += (a["B"].mean(2, dtype=float) *
                           np.linalg.norm(a["directions"].astype(float), axis=-1)).mean((0, 1))
    refs = {}
    for name, values in means.items():
        n = len(rows) if name == "train" else sum(r["period"] == name for r in rows)
        require(n > 0, "empty reference")
        refs[name] = {k: (v / n).astype("float32") for k, v in values.items()}
        for k in "CB":
            probability(torch.from_numpy(refs[name][k]))
    controls = dict(train=[r["uid"] for r in rows], importance=(importance / len(rows)).tolist(),
                    road={}, keep={})
    for source in ("top", *RANDOM):
        order = np.argsort(-road, kind="stable") if source == "top" else np.stack(
            [np.random.default_rng([source, j]).permutation(1406) for j in SLOTS])
        for k in (32, 128):
            controls["road"][f"{source}_{k}"] = order[:, :k].tolist()
    for source in ("rank", *RANDOM):
        order = (np.argsort(-importance, kind="stable") if source == "rank"
                 else np.random.default_rng(source).permutation(8))
        for k in (1, 2, 4, 6, 8):
            controls["keep"][f"{source}_{k}"] = order[:k].tolist()
    flat = {f"{name}_{k}": v for name, group in refs.items() for k, v in group.items()}
    path = base / "arrays/references.npz"
    upstream = reference_source(base, identity, controls)
    if not verified(base, "references", upstream, [path]):
        arrays(path, **flat)
        receipt(base, "references", upstream, [path])
    controls["references"] = sha(path)
    freeze(base / "manifests/controls.json", controls)
    return refs, controls


def verify_native(base, identity):
    upstream = digest([identity, read(base / "manifests/official.json")])
    for key, file in (("parameters", "arrays/parameters.npz"), ("benchmark", "tables/benchmark.json")):
        require(verified(base, key, upstream, [base / file]), key)
    hashes = []
    for row in identity["rows"]:
        uid = row["uid"]
        require(verified(base, uid, upstream, capture_paths(base, row)), uid)
        hashes.append(sha(base / f"receipts/{uid}.json"))
    return digest(hashes)


@torch.inference_mode()
def intervene(base, job, official):
    run, models, identity, data = bind(base, job, official)
    model = models["SPA"]
    source = verify_native(base, identity)
    means, controls = fitted(base, identity)
    upstream = digest([source, controls])
    mapping = read(base / "manifests/donors.json")
    require(digest(mapping) == identity["controls"], "donor drift")

    @lru_cache(maxsize=32)
    def donor(uid):
        with np.load(base / f"cache/{uid}.npz") as a:
            return {k: a[k] for k in "PCBZ"}

    reused = total = 0
    for i, row in enumerate(r for r in identity["rows"] if r["split"] != "train"):
        uid = row["uid"]
        specs = list(roster(row["seed"]))
        paths = edit_paths(base, uid)
        progress(base, "intervention", uid, i, reused, candidates=total, planned=135)
        total += len(specs)
        if verified(base, "edit_" + uid, upstream, paths):
            reused += 1
            continue
        with np.load(base / f"cache/{uid}.npz") as a:
            taps = {k: torch.from_numpy(a[k]).cuda()[None] for k in ("H", "residual")}
            tr = {k: torch.from_numpy(a[k]).cuda() for k in a.files if k not in (*taps, "directions")}
        links = mapping[uid]
        refs = {k: donor(links[k]) for k in ("ring", "period_swap", "date_swap")}
        refs.update(train=means["train"], period=means[row["period"]],
                    others={k: np.mean([donor(v)[k] for v in links["others"]], axis=0, dtype=float).astype("f")
                            for k in "PCB"})
        refs = {name: {k: torch.from_numpy(v).cuda() for k, v in values.items()} for name, values in refs.items()}
        result = np.empty((len(specs), 2, 1406, 4), dtype="f")
        logs = [None] * len(specs)
        for index, log, pred in candidates(model, taps, tr, specs, refs, controls):
            require(logs[index] is None, "duplicate intervention")
            logs[index], result[index] = log, pred
        require([entry["key"] for entry in logs] == [s.key for s in specs], "roster mismatch")
        with np.load(base / f"arrays/native/{uid}.npz") as a:
            qc = {}
            compare(qc, "identity", torch.from_numpy(result[0]), torch.from_numpy(a["SPA"]), physical=True)
        arrays(paths[0], predictions=result, keys=np.array([s.key for s in specs]))
        write(paths[1], dict(uid=uid, sources=links, label=row["label"], recipient={k: fingerprint(tr[k])
                            for k in ("V1", "V2", "Q2", "K2")}, operations=logs))
        receipt(base, "edit_" + uid, upstream, paths, suffix=len(specs),
                batches=len({log["suffix_batch"] for log in logs}), qc=qc)
    require(total == 17361, "candidate count")
    check_frozen(models, identity)
    progress(base, "audited", None, 135, reused, candidates=total)
