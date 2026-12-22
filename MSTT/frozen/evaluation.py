"""Independent strict reloads and paired replay. Test requires the joint opening receipt."""
from collections import defaultdict
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
import experiment_index as index
from MSTT.model.frozen_specialists import blend
from .protocol import (BEST, COUNTS, DAYS, SEEDS, heartbeat, joint, read, record, replay, require,
                       sha, stable, update, work)
from .training import reload, module_sha
from .windows import build, inputs, slices, windows


def pack(path, arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    ar.atomic(path, buf.getvalue())
    return sha(path)


def check(delta, tol=2e-4):
    d = np.abs(delta)
    worst = np.unravel_index(d.argmax(), d.shape)
    row = dict(max=float(d[worst]), at=list(map(int, worst)), exceeded=int((d > tol).sum()),
               nonfinite=int((~np.isfinite(d)).sum()), tolerance=tol)
    require(not row["exceeded"] and not row["nonfinite"], row)
    return row


def metrics(pair, y):
    d = np.abs(pair.astype(float)-y[..., None, :]).mean((0, 1))
    return np.array([d[0, 0], d[0].mean()+.5*d[1].mean()])


def benchmark(model, args):
    import time
    e = model.teacher
    x, tod, dow, rest = args
    fixed = torch.full((1406,), .5, device="cuda")
    calls = dict(E=lambda: e.forward_with_aux(x, tod, dow, day_type=rest),
                 FIX=lambda: model(*args, fixed=fixed), GATE=lambda: model(*args))
    timings = {}
    for key, call in calls.items():
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_mem = torch.cuda.memory_allocated()
        ms = []
        for _ in range(20):
            start = time.perf_counter()
            call()
            torch.cuda.synchronize()
            ms.append((time.perf_counter()-start)*1000)
        timings[key] = dict(ms=ms, median_ms=float(np.median(ms)), base=start_mem,
                            peak=torch.cuda.max_memory_allocated(),
                            incremental=torch.cuda.max_memory_allocated()-start_mem)
    return dict(device=torch.cuda.get_device_name(), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                batch=len(x), precision="fp32", cached=False, warmup=5, trials=20, timings=timings,
                tokens_per_window=dict(prefix=12*1406, E=12*1406, assigned=12*1406),
                branches=len(model.private), projections=2)


def transfer(model, branch, s, z, groups):
    """Evaluate one branch on every road, keeping each stratum's deployment GEMM sizes."""
    features = torch.empty_like(s[:, -1], memory_format=torch.contiguous_format)
    raw = s.new_empty((*features.shape[:2], 4))
    for roads in groups:
        last, pred = branch(s[:, :, roads], z[:, :, roads])
        features.index_copy_(1, roads, last)
        raw.index_copy_(1, roads, pred)
    return model.project(features, raw), features, raw


def width_evidence(model, branch, s, z, roads, compact, features, raw, offset, proof):
    """Reproduce a rejected diagnostic on the very same prefix and parameters."""
    last, head = branch(s, z)
    wide, _ = model.project(last, head)
    delta = (wide[:, roads]-compact[:, roads]).abs()
    require(torch.isfinite(delta).all().item(), "nonfinite rejected replay")
    proof["exceeded"] += int((delta > 2e-4).sum())
    value = float(delta.max())
    if value > proof["max"]:
        b, j, role, c = map(int, np.unravel_index(int(delta.argmax()), delta.shape))
        road = int(roads[j])
        proof.update(max=value, at=[offset+b, road, role, c], width=len(roads), full_width=s.size(2),
                     last_max=float((last[b, road]-features[b, road]).abs().max()),
                     normalized_head=(head[b, road]-raw[b, road]).tolist(),
                     rejected=wide[b, road].tolist(), deployed=compact[b, road].tolist())


def capture(model, alternate, d, groups, rejected):
    rows = defaultdict(list)
    for sl in slices(len(d), 32):
        args = inputs(d, sl)
        s, z = model.prefix(*args)
        e, ec = model.original(s, z)
        f, fc = model.assigned(s, z)
        w = model.weight(z)
        out = dict(E=e, Ec=ec, F=f, Fc=fc, w=w, GATE=blend(e, f, w))
        # Independently gather by training classes and scatter with index_copy_.
        # The deployed path instead concatenates and applies an inverse permutation.
        for j, branch in enumerate(model.private):
            (pred, coef), last, raw = transfer(model, branch, s, z, groups)
            out[f"transfer{j}"] = pred[:, :, 0, 0]
            idx = groups[j]
            if rejected is not None:
                width_evidence(model, branch, s, z, idx, f, last, raw, sl.start, rejected)
            if not j:
                out["replay_F"] = torch.empty_like(f)
                out["replay_Fc"] = torch.empty_like(fc)
            out["replay_F"][:, idx] = pred[:, idx]
            out["replay_Fc"][:, idx] = coef[:, idx]
        for role, other in alternate.items():
            if role == "expert":
                out["J_expert"], out["J_Fc"] = other.assigned(s, z)
            else:
                w2 = other.weight(z)
                out.update(J_gate=blend(e, f, w2), J_w=w2)
        for k, v in out.items():
            rows[k].append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def evaluate_seed(model, alt, cfg, identity, job, split, seed, accepted, groups, rejected):
    root = work(job)
    d = windows(cfg, identity, split, seed)
    y = d.y_raw[:, 0].copy()
    x = d.x_raw[:, -1, :, 0].copy()
    a = capture(model, alt, d, groups, rejected)
    if rejected is not None:
        record(replay(job)/"rejected"/rejected["token"]/"width.json", rejected)
    check(x-y[..., 0], np.inf)
    require((x <= y[..., 0]).all() and (x >= 0).all(), "observation bound")
    qc = {}
    parent = Path(identity["file"]).parent
    prefix = parent/"predictions"/f"seed_{seed}"
    tag = read(prefix/(split+".identity.json"))
    require(tag == dict(run_id=identity["run"], checkpoint_sha256=identity["checkpoint"],
                        checkpoint_role="inflow", split=split, seed=seed, sample_count=len(d)), tag)
    with np.load(prefix/(split+".npz")) as ref:
        for name in ("day_index", "target_slot", "window_start_slot", "sample_index"):
            expected = np.arange(len(d)) if name == "sample_index" else getattr(d, name)
            require(np.array_equal(ref[name], expected), name)
        qc["truth"] = check(ref["y_raw"][:, 0]-y, 0)
        for field, target in (("pred_raw", a["E"][:, :, 0]), ("raw_pred_physical", a["E"][:, :, 1]),
                              ("correction_weights", a["Ec"])):
            qc[field] = check(target-ref[field][:, 0])
    ref = read(parent/f"{split}_sampling_metrics.json")["per_seed"][str(seed)]
    qc["E_metrics"] = check(metrics(a["E"], y)-[ref["inflow_mae"], ref["objective_loss"]], 2e-5)
    for k in ("F", "Fc"):
        qc[k] = check(a.pop("replay_"+k)-a[k])
    w = a["w"]
    require(w.min() >= 0 and w.max() <= 1, "gate range")
    qc["gate"] = check(1.-w.astype(float)-(1.-w), 1e-6)
    qc["formula"] = check(a["GATE"]-((1.-w[..., None, None])*a["E"]+w[..., None, None]*a["F"]))
    for name in ("E", "F", "GATE", "J_expert", "J_gate"):
        if name not in a:
            continue
        v = a[name][:, :, 0].astype(float)
        qc["conservation_"+name] = check(v[..., 3]-v[..., 2]-v[..., 0]+v[..., 1], 1e-3)
    for name in ("Ec", "Fc", "J_Fc"):
        if name in a:
            qc[name+"_sum"] = check(a[name].sum(-1, dtype=float)-1, 1e-6)
    values, files = {}, {}
    for stage, prediction, aux in (("expert", "F", "Fc"), ("gate", "GATE", "w")):
        for metric in BEST:
            v, weight = prediction, aux
            if metric == "J" and stage in alt:
                v, weight = "J_"+stage, "J_"+aux
            elif metric == "J":
                values[stage+"_J"] = values[stage+"_I"]
                continue
            label = stage+"_"+metric
            dest = root/stage/"predictions"/metric/split/f"seed_{seed}.npz"
            arrays = dict(pair=a[v], weight=a[weight], sample=np.arange(len(d)), slot=d.target_slot,
                          day_index=d.day_index, rest=d.day_type, seed=seed, split=split, dates=DAYS[split],
                          run=job["run_id"], checkpoint=accepted[stage]["winners"][metric]["sha256"])
            files[str(dest.relative_to(root))] = pack(dest, arrays)
            with np.load(dest) as saved:
                qc[label+"_pair"] = check(saved["pair"]-a[v], 0)
                qc[label+"_weight"] = check(saved["weight"]-a[weight], 0)
            values[label] = metrics(a[v], y).tolist()
        if split == "validation":
            for metric in BEST:
                ref = accepted[stage]["winners"][metric]["validation"]["per_seed"][seed-42]
                qc[stage+metric] = check(np.array(values[stage+"_"+metric])-ref, 2e-5)
    points = {}
    for i, day in enumerate(DAYS[split]):
        sl = slice(i*277, (i+1)*277)
        data = {k: v[sl] for k, v in a.items() if k in ("E", "F", "Ec", "Fc", "w") or k.startswith("transfer")}
        data.update(y=y[sl], x=x[sl], slot=d.target_slot[sl], rest=d.day_type[sl], day=day, seed=seed,
                    sample=np.arange(len(d))[sl], dataset=job["dataset_id"], split=split, run=job["run_id"])
        rel = f"{split}/{seed}/{day}.npz"
        points[rel] = pack(replay(job)/rel, data)
    return dict(qc=qc, values=values, files=files, points=points, windows=len(d))


def winners(job):
    root = work(job)
    result = {}
    for stage in ("expert", "gate"):
        d = root/stage
        info = read(d/"accepted.json")
        require(info["identity"]["job"] == job and info["frozen"] == info["frozen_after"]
                and info["history"] == sha(d/"training_history.json") and info["last"] == sha(d/"last_checkpoint.pt"),
                d)
        history = read(d/"training_history.json")
        require([r["epoch"] for r in history] == list(range(1, 101)), d)
        for k, name in BEST.items():
            require(sha(d/name) == info["winners"][k]["sha256"] and
                    min(history, key=lambda r: r[k])["epoch"] == info["winners"][k]["epoch"], d/name)
        result[stage] = info
    dep = result["gate"]["identity"]["dependency"]
    require(dep == dict(**result["expert"]["winners"]["I"], run=job["run_id"],
                        accepted=sha(root/"expert/accepted.json")), job["key"])
    return result


@torch.no_grad()
def evaluate(state, job, split):
    root, audit = work(job), replay(job)
    accepted = winners(job)
    identity = state["inputs"][job["freq"]]
    if split == "test":
        j = joint(state)
        opening = read(j/"opening.json")
        frozen = read(j/"freeze.json")
        require(sha(j/"freeze.json") == opening["sha256"] and opening["utc"] > frozen["utc"]
                and frozen["checkpoints"][job["key"]] == accepted and
                frozen["validation"][job["key"]] == sha(audit/"validation.json"), "test barrier")
    else:
        require(split == "validation", split)
    model, cfg, table = build(job, identity)
    groups = [torch.as_tensor(np.flatnonzero(np.asarray(table["road_class_id"])*job["experts"]//4 == i),
                              device="cuda") for i in range(job["experts"])]
    require(torch.equal(torch.cat(groups).sort().values, torch.arange(1406, device="cuda")), job["key"])
    rejected = {}
    for worker in state["workers"].values():
        if worker["key"] != job["key"] or worker["status"] != "failed":
            continue
        log = Path(worker["log"]).read_text(encoding="utf-8")
        if 'check(a.pop("replay_"+k)-a[k])' not in log:
            continue
        entries = [json.loads(r) for r in log.splitlines() if r.startswith('{"time":') and
                   f'"stage": "replay_{split}"' in r]
        if entries:
            token = worker["token"]
            seed = entries[-1]["seed"]
            target = audit/"rejected"/token
            if not (target/"width.json").exists():
                for file in (audit/split).glob("*/*.npz"):
                    ar.atomic(target/file.relative_to(audit), file.read_bytes())
                rejected[seed] = dict(token=token, seed=seed, split=split, max=0., exceeded=0, tolerance=2e-4,
                                      rejected_code=worker["code"], source=sha(Path(worker["log"])))
    reload(model, root/"expert")
    expert_sha = module_sha(model.private)
    model.attach_gate()
    reload(model, root/"gate")
    require(module_sha(model.private) == expert_sha, "wrong gate parent")
    alt = {}
    for stage, info in accepted.items():
        if info["winners"]["J"]["epoch"] != info["winners"]["I"]["epoch"]:
            net, _, _ = build(job, identity)
            if stage == "gate":
                net.attach_gate()
            reload(net, root/stage, "J")
            alt[stage] = net
    if split == "validation":
        pack(audit/"network.npz", dict(road_id=table["road_ids"], cls=table["road_class_id"],
                                      decile=table["flow_decile"], owner=model.owner.cpu().numpy()))
        d = windows(cfg, identity, split, 42)
        if not (audit/"cost.json").exists():
            record(audit/"cost.json", benchmark(model, inputs(d, slice(0, 32))))
    rows = []
    for seed in SEEDS:
        heartbeat(job["key"], stage="replay_"+split, seed=seed)
        rows.append(evaluate_seed(model, alt, cfg, identity, job, split, seed, accepted, groups, rejected.get(seed)))
    require(sum(row["windows"] for row in rows) == 5*COUNTS[split], split)
    stats = {}
    for label in rows[0]["values"]:
        values = np.array([row["values"][label] for row in rows])
        stats[label] = dict(mean=values.mean(0).tolist(), std=values.std(0, ddof=1).tolist(), per_seed=values.tolist())
    record(root/f"{split}_sampling_metrics.json", stats)
    record(audit/f"{split}.json", dict(job=job, seeds=SEEDS, rows=rows, stats=stats, missing=0,
                                       accepted=accepted, utc=index.timestamp(), code=os.environ["FROZEN_CODE"],
                                       diagnostic="full road coverage in native responsibility widths"))
    update(state, job["key"], f"{split} 复算、逐点核验通过，{5*COUNTS[split]}窗")
    if split == "test":
        stable(root/"checkpoint_comparison.json", dict(accepted=accepted, status="complete",
               validation=read(root/"validation_sampling_metrics.json"), test=stats, opening=opening))
        record(root/"run_metadata.json", dict(**job, status="completed", task=cfg.get("task") or "AllSpC2All",
               model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, schedule_seed=42,
               sample_counts=COUNTS, penetration="p5_p15", parent=identity["checkpoint"], opening=opening,
               code=os.environ["FROZEN_CODE"], did_not_use_test_for_selection=True, batch=state["batch"],
               start=state["started"], ended=index.timestamp(), stages=accepted))
