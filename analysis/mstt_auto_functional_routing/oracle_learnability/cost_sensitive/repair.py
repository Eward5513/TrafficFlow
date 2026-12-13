"""C_1h only. Never call v2 cached(), which can quarantine historical indexes."""
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from ..evidence import verify
from ..frozen.extract import (METRICS, check_inputs, compare, forward, parameter_digest, restore,
                              source_files, verify_train, windows)
from ..frozen.inventory import SHARD, stamp
from ..frozen.store import (arrays, layout, progress, same_identity, seal, stopped, tag, unseal)
from ..protocol import N, SIZE, STATES, digest, read, require, write
from ..samples import array_sha, errors, read_seed, replay
from .design import FAILED, REPAIR, REPLAY, VERSION, archive
from .source import historic_request, validate_arrays, validated


def costs(x, route):
    result = {}
    for field in ("raw", "final"):
        a = np.abs(x[field][np.arange(SIZE), route].astype(float)-x["y"])
        result["raw_mae" if field == "raw" else "overall_mae"] = a.mean(1)
        for i, state in enumerate(STATES):
            result[("raw_" if field == "raw" else "")+state+"_mae"] = a[:, i]
    result["objective"] = result["overall_mae"]+.5*result["raw_mae"]
    return result


def daily(x, old, row, nodes):
    legacy = compare(x, old, row)
    flip = x["route"] != old["route"]
    indices = np.flatnonzero(flip)
    details = []
    for i in indices:
        logits = old["logits"][i].astype(float)
        cpu = x["logits"][i].astype(float)
        details.append(dict(slot=int(i//N+11), road_id=nodes[i % N], index=int(i),
                            gpu_route=int(old["route"][i]), cpu_route=int(x["route"][i]),
                            gpu_margin=float(abs(logits[1]-logits[0])), cpu_margin=float(abs(cpu[1]-cpu[0])),
                            limit=float(np.abs(cpu-logits).sum()+1e-6), signed_cost={}))
    gpu = costs(old, old["route"])
    same = costs(x, old["route"])
    cpu = costs(x, x["route"])
    metrics = {}
    for k in gpu:
        diff = cpu[k][flip]-same[k][flip]
        for detail, val in zip(details, diff, strict=True):
            detail["signed_cost"][k] = float(val)
        metrics[k] = dict(cpu=float(cpu[k].mean()), gpu=float(gpu[k].mean()), same=float(same[k].mean()),
                          signed_sum=float(diff.sum()), absolute_sum=float(np.abs(diff).sum()))
    candidates = {}
    for label, values in (("cpu", x), ("gpu", old)):
        e = errors(values)
        candidates[label] = dict(force0=float(e[:, 0].mean()), force1=float(e[:, 1].mean()),
                                 fixed=float(e[np.arange(SIZE), values["fixed"]].mean()), oracle=float(e.min(1).mean()))
    return dict(original=legacy, metrics=metrics, candidates=candidates, flips=details)


def adjudicate(days, historical):
    # Daily blocks have identical support. Sum absolute costs *before* averaging.
    n = SIZE*len(days)
    issues, records, old_failures = [], {}, []
    def close(a, b):
        return np.isclose(a, b, atol=REPLAY["metric_atol"], rtol=REPLAY["metric_rtol"])

    for day in days:
        old = day["original"]
        issues.extend(v for v in old["issues"] if v not in {"cpu_"+k for k in METRICS})
        if len(day["flips"])/SIZE > REPLAY["max_daily_flip_fraction"] or any(
                f["gpu_margin"] > f["limit"] for f in day["flips"]):
            issues.append("daily margin or flip rate")
    for k in days[0]["metrics"]:
        parts = [day["metrics"][k] for day in days]
        cpu, gpu, same = (sum(p[a] for p in parts)/len(days) for a in ("cpu", "gpu", "same"))
        signed, absolute = (sum(p[a] for p in parts) for a in ("signed_sum", "absolute_sum"))
        ref = float(historical[METRICS[k]]) if k in METRICS else gpu
        residual = (cpu-gpu)-(same-gpu)-signed/n
        records[k] = dict(gpu=gpu, cpu=cpu, same=same, reference=ref, deployment_diff=cpu-gpu,
                          same_diff=same-gpu, signed_sum=signed, absolute_sum=absolute, cost=signed/n,
                          absolute_per_row=absolute/n, corrected_diff=cpu-signed/n-ref, residual=residual)
        if k in METRICS and not close(cpu, ref):
            old_failures.append("cpu_"+k)
        if not (close(gpu, ref) and close(same, ref) and close(same, gpu) and close(cpu-signed/n, ref)
                and abs(residual) <= 1e-10 and absolute/n <= REPLAY["max_absolute_cost_per_row"]):
            issues.append(k)
    candidates = {}
    for policy in days[0]["candidates"]["gpu"]:
        a, b = (sum(day["candidates"][label][policy] for day in days)/len(days) for label in ("cpu", "gpu"))
        candidates[policy] = dict(cpu=a, gpu=b, difference=a-b)
        if not close(a, b):
            issues.append(policy)
    return dict(rows=n, issues=issues, metrics=records, old_deployment_failures=old_failures,
                candidates=candidates, flips=sum(len(d["flips"]) for d in days))


def reusable(folder, signature, block, inputs, daytype, old):
    name = tag(block)
    marker = folder/(name+".json")
    if not marker.exists():
        return None
    try:
        b = unseal(marker, dict(signature=signature, **block))
        same_identity(b, dict(inputs=inputs, daytype=daytype))
        path = folder/(name+"_"+b["generation"]+".npz")
        require(Path(b["file"]["path"]) == path == path.resolve() and b["file"]["arrays"] == SHARD, path)
        if block["split"] != "train":
            require(not b["qc"]["issues"], "unaccepted day")
        return b, validated(b)
    except (OSError, KeyError, TypeError, ValueError, BadZipFile, EOFError) as exc:
        print("unusable", "v2" if old else "v3", marker, repr(exc), flush=True)
        # Old bytes and indexes are immutable. Keep failed v3 indexes beside the new attempt.
        if not old:
            marker.rename(folder/(name+".invalid."+uuid4().hex))
        return None


def repair(req, folder):
    require(req["key"] == REPAIR, "MSTT access restricted to C_1h")
    item, info = req["item"], req["info"]
    past = historic_request(REPAIR, item, info)
    original = Path(past["folder"])
    old_attempt = Path(past["attempt"])
    out = Path(req["attempt"])
    gate = read(old_attempt/"first_validation_day.json")
    require(gate == read(archive()/"failures/C_1h/first_validation_day.json") and not gate["qc"]["issues"],
            "original first day")
    source = verify(item, info)
    job = source["job"]
    require(job["key"] == REPAIR and job["name"] == "ffn_competition", "repair identity")
    ctx = restore(source, info)
    specs = list(layout(job))
    unseal(original.parent/"source.json", dict(key=REPAIR, stamp=past["stamp"],
                                              train_sha=ctx.train_sha, job=digest(job)))
    train = verify_train(dict(req, stamp=past["stamp"]), job, specs, ctx.train_sha)
    require(read(out/"train_inputs.json") == read(old_attempt/"train_inputs.json"), "historical train hashes")
    ready, daily_qc, grouped = [], {}, []
    current, gpu, forwarded = None, None, 0
    for spec in specs:
        if stopped(req):
            raise InterruptedError("STOP")
        name = tag(spec)
        split, seed, date = spec["split"], spec["seed"], spec["date"]
        inputs = train[name] if split == "train" else source_files(job, spec)
        daytype = info["daytypes"][date]
        def update(done=0):
            progress(req, phase="repair", **spec, completed=len(ready), total=65,
                     forwarded_days=forwarded, current_windows=done)
        update()
        cached = reusable(original, FAILED, spec, inputs, daytype, True)
        origin = "v2" if cached else "v3"
        if not cached:
            cached = reusable(folder, req["signature"], spec, inputs, daytype, False)
        check_inputs(job, spec, inputs)
        if cached:
            saved, x = cached
            if origin == "v2" and name == tag(gate):
                require(saved["qc"] == gate["qc"], "historical first replay")
        else:
            batch, target, observed = windows(ctx, job, spec, info)
            check_inputs(job, spec, inputs)
            x = forward(ctx, batch, target, observed, update, REPLAY["forward_batch"])
            forwarded += 1
            saved = dict(**spec, generation=uuid4().hex, signature=req["signature"], inputs=inputs,
                         target_sha=array_sha(x["y"]), observed_sha=array_sha(x["x"]), daytype=daytype)
            validate_arrays(x, saved)
            del batch, target, observed
        qc = {}
        if split != "train":
            if current != (split, seed):
                days = job["samples"][split]["dates"]
                parts = [p for p in source["artifacts"] if p["split"] == split and p["seed"] == seed]
                gpu = read_seed(Path(item["audit"]), parts, days, info, "C")
                replay(gpu, item, split, seed, days)
                current = split, seed
            sl = slice(spec["first"]*N, spec["end"]*N)
            row, = [r for r in item["daily"] if r["date"] == date and int(r["seed"]) == seed]
            evidence = daily(x, {k: a[sl] for k, a in gpu.items()}, row, info["nodes"])
            daily_qc[name] = evidence
            qc = adjudicate([evidence], row)
            detail = dict(**spec, origin=origin, replay=evidence, acceptance=qc)
            write(out/"replay"/(name+".json"), detail)
            if origin == "v3" and not (out/"first_repair.json").exists():
                write(out/"first_repair.json", detail)
            if name == "test_45_2023_04_27":
                write(out/"known_flip.json", detail)
            require(not qc["issues"] and (origin != "v2" or not evidence["original"]["issues"]), name)
        if not cached:
            dest = folder/(name+"_"+saved["generation"]+".npz")
            saved.update(qc=qc, file=arrays(dest, x))
            require(saved["file"]["arrays"] == SHARD, dest)
            check_inputs(job, spec, inputs)
            seal(folder/(name+".json"), saved)
        check_inputs(job, spec, inputs)
        ready.append(dict(saved, origin=origin))
        del x, cached
    for row in item["metrics"]:
        split, seed = row["split"], int(row["seed"])
        days = [daily_qc[tag(b)] for b in ready if b["split"] == split and b["seed"] == seed]
        qc = adjudicate(days, row)
        grouped.append(dict(split=split, seed=seed, **qc))
        write(out/"seed_replay.json", grouped)
        require(not qc["issues"] and qc["rows"] == int(row["support"]), (split, seed))
    require(all(b["signature"] == (FAILED if b["origin"] == "v2" else req["signature"]) for b in ready),
            "mixed day identity")
    require(len(grouped) == 10 and len(daily_qc) == 45 and stamp(item) == past["stamp"]
            and verify(item, info) == source and parameter_digest(ctx.model.named_parameters()) == source["frozen_sha"]
            and all(not p.requires_grad and p.grad is None for p in ctx.model.parameters()), "repair completion")
    return dict(protocol=VERSION, key=REPAIR, signature=req["signature"], old_signature=FAILED,
                train_sha=ctx.train_sha, source=source, states=info["states"], nodes=info["nodes"],
                blocks=ready, policy=REPLAY, daily_replay=daily_qc, seed_replay=grouped)
