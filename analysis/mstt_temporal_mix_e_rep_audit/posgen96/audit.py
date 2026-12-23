"""Strict paired scoring and post-dropout interventions. Arrays are always in vehicle counts."""
import json
import numpy as np
import torch

import data_root as dr
from MSTT.rep_evidence import ROOT, fingerprint
from MSTT.position_evidence import NID, TOD, WEIGHT
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import archive, metrics, moments, numbers
from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
from analysis.mstt_temporal_mix_e_stage2_audit.replay import predict
from ..nidgen96.audit import OUTPUTS, close, diagnostics, intervention, strata
from ..share96.parts import block
from ..share96.scoring import sensitivity
from . import (ARMS, CHECKPOINTS, HISTORY, MAIN, PROBE, PROBES, QUOTAS, ROLES, SEEDS, SPEC, SPLITS, STATES,
               UNITS, check, csv_table, digest, read, rows, sha, write)


def generated(study, model, dest, bands):
    module = model.adaptive
    z, t = model.embedding.node_embedding.weight, model.embedding.time_tables.tod
    starts = torch.as_tensor([0, 12, 0], device=z.device)
    positions = torch.arange(12, device=z.device)
    sample = module.generate(z, t, starts[:, None]+positions)
    if not module.condition_tod:
        return sample[0].double().cpu().numpy(), None
    check(torch.equal(sample[0], sample[2]), "repeated (position, slot)")
    weights = read(study.prep(study.freq)/"calendar_hits.json")["weights"]
    weights = torch.as_tensor(weights, dtype=torch.double, device=z.device)
    mean = torch.zeros((12, 1406, 32), dtype=torch.double, device=z.device)
    second = torch.zeros_like(mean)
    # Only reachable (r, s) cells. A start slot is shared by all 12 positions of this window.
    for start in range(0, 277, 8):
        slots = torch.arange(start, min(277, start+8), device=z.device)[:, None]+positions
        values = module.generate(z, t, slots).double()
        w = weights[positions, slots][:, :, None, None]
        mean += (values*w).sum(0)
        second += (values.square()*w).sum(0)
    check(torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0])) and
          all(int(weights[r, r:r+277].count_nonzero()) == 277 for r in range(12)), "conditional mass")
    variance = (second-mean.square()).clamp_min(0).mean(-1).cpu().numpy()
    np.save(dest/"tod_rms.npy", np.sqrt(variance))
    return mean.cpu().numpy(), np.stack([np.sqrt(variance[:, bands == b].mean(1)) for b in range(4)])


def tables(study, model, dest):
    a = study.arm
    module = model.adaptive
    z = model.embedding.node_embedding.weight
    bands = np.asarray(read(study.prep(study.freq)/"groups.json")["band"])
    rms = None
    if a in ("NR", "NTR"):
        f, rms = generated(study, model, dest, bands)
    elif a in ("B", "D"):
        f = module.tables(z)[1].transpose(0, 1).double().cpu().numpy()
    else:
        table = module.adaptive_embedding
        if a != "E":
            ids = module.slot_ids
            check(ids.tolist() == read(study.prep(study.freq)/"slot_ids.json")["maps"][a], "slot identity")
            table = table.index_select(1, ids)
            for b in range(4):
                selected = table[:, torch.as_tensor(bands == b, device=z.device)]
                if len(set(ids.cpu().numpy()[bands == b])) == 1:
                    check(torch.equal(selected, selected[:, :1].expand_as(selected)), "shared table")
        f = table.double().cpu().numpy()
    check(f.shape == (12, 1406, 32) and np.isfinite(f).all(), "effective shape")
    x = f.transpose(1, 0, 2)
    mu = x.mean((0, 1), keepdims=True)
    road, position = x.mean(1, keepdims=True)-mu, x.mean(0, keepdims=True)-mu
    parts = dict(mu=mu, road=road, position=position, interaction=x-mu-road-position)
    energy = {k: float((np.broadcast_to(v, x.shape)**2).sum()) for k,v in parts.items()}
    closure = dict(reconstruction=float(abs(x-sum(parts.values())).max()),
                   centered=max(float(abs(parts["interaction"].mean(a)).max()) for a in (0, 1)),
                   energy=float(abs(sum(energy.values())/(x*x).sum()-1)))
    check(max(closure.values()) < 1e-10, closure)
    np.savez(dest/"tables.npz", F=x, **parts)
    write(dest/"geometry.json", dict(energy=energy, closure=closure, tod_rms=rms, conditional_mean=a == "NTR",
          mean=x.mean(), rms=np.sqrt(np.mean(x*x)), std=x.std(), axes=["road", "position", "feature"]))
    variants = {"Fbar": x} if a == "NTR" else {}
    variants.update(no_interaction=x-parts["interaction"], road_mean=np.broadcast_to(x.mean(1, keepdims=True), x.shape).copy())
    return variants


def peak(hour):
    return np.where((hour >= 7) & (hour < 9), 0, np.where((hour >= 17) & (hour < 19), 1, 2))


def slices(bands, hours, observed):
    network = np.broadcast_to(bands, observed.shape)
    period = np.broadcast_to(peak(hours)[:, None], observed.shape)
    hit = (observed != 0).astype(int)
    cross = (network*2+hit)*3+period
    return {"all": (np.zeros_like(hit), ["all"]), "band": (network, list(range(4))),
            "peak": (period, ["morning", "evening", "other"]), "observed": (hit, ["zero", "positive"]),
            "cross": (cross, [f"{b}/{o}/{p}" for b in range(4) for o in ("zero","positive")
                              for p in ("morning","evening","other")])}


def probes(study, run, model, split, seed, data, reference, variants, folder):
    prep = study.prep(study.freq)
    manifest = prep/("windows.csv" if split == "validation" else "test_windows.csv")
    records = [r for r in rows(manifest) if int(r["sampling_seed"]) == seed]
    ids = [int(r["sample_index"]) for r in records]
    check(len(set(ids)) == len(ids) == QUOTAS[SEEDS.index(seed)] and all(
          r["split"] == split and int(r["target_slot"]) == data.target_slot[i]
          and int(r["window_start_slot"]) == data.window_start_slot[i] for i,r in zip(ids, records)), "probe identity")

    def infer():
        # Preserve original batch composition and tail. Gather back in immutable manifest order.
        selected = {}
        for j in sorted({i//32 for i in ids}):
            chunk = predict(run, model, data, range(j*32, min((j+1)*32, len(data))))
            selected.update({i: chunk[:, i%32] for i in ids if i//32 == j})
        return np.stack([selected[i] for i in ids], 1)

    native = infer()
    close(native, reference[:, ids], folder/"probe_native.json")
    np.save(folder/"native.npy", native)
    truth = data.y_raw[ids, 0, :, 0].astype(float)
    bands = np.asarray(read(prep/"groups.json")["band"])
    labels = slices(bands, np.asarray(data.target_slot[ids])//12, data.x_raw[ids, -1, :, 0])
    results, details = {}, []
    baseline = native[0, ..., 0].astype(float)
    for op, change in variants.items():
        with intervention(model, op, change):
            pred = infer()
        check(np.isfinite(pred).all(), op)
        np.save(folder/(op+".npy"), pred)
        before = abs(baseline-truth)
        after = abs(pred[0, ..., 0]-truth)
        movement = abs(pred[0, ..., 0]-baseline)
        results[op] = dict(windows=len(ids), delta=(after-before).mean(), change=movement.mean(),
                           mae=after.mean(), baseline=before.mean())
        for axis,(values,names) in labels.items():
            for i, group in enumerate(names):
                mask = values == i
                details.append(dict(seed=seed, split=split, op=op, axis=axis, group=group, count=int(mask.sum()),
                                    before=before[mask].sum(), after=after[mask].sum(), movement=movement[mask].sum()))
        if op == "Fbar":
            baseline = pred[0, ..., 0].astype(float)
    close(infer(), native, folder/"restored.json")
    write(folder/"probe.json", dict(ids=ids, manifest=sha(manifest), results=results, details=details))


def replay_draw(study, job, run, model, role, split, seed, variants, folder):
    data = study.data(split, seed)
    check(len(data) == {"validation": 1108, "test": 1385}[split], "full split")
    real = MAIN if job["same_epoch"] else role
    path = study.run(job["key"])
    physical = path if real == MAIN else path/"by_loss"
    file = physical/f"predictions/seed_{seed}/{split}.npz"
    official = read((path if role == MAIN else path/"by_loss")/f"{split}_sampling_metrics.json")
    check(official["sampling_seeds"] == list(SEEDS) and official["std_ddof"] == 1, "seed protocol")
    bounds = [*range(0, len(data), 32), len(data)]
    saved = None
    if file.exists():
        with archive(study, job["key"], real, split, seed, data, None) as (arrays, provenance):
            check(np.array_equal(data.y_raw[:, 0], arrays["y_raw"]), "target alignment")
            saved = np.stack([arrays[k] for k in ("pred_raw", "raw_pred_physical")])
        with np.load(file) as src:
            if study.arm != "E" or "eval_batch" in src:
                check(np.array_equal(src["eval_batch"], np.arange(len(data))//32), "actual eval batches")
    else:
        check(study.arm in HISTORY, file)
        provenance = "no original prediction"
    if "previous" in job:
        prior = dr.output_root()/job["previous"]["path"]/"replay"/role/split/str(seed)
        check(np.array_equal(np.load(prior/"truth.npy"), data.y_raw[:, 0]), "prior truth")
        predicted = np.load(prior/"predictions.npy")
        kind = "reuse"
    elif study.arm == "C0" and saved is not None:
        predicted = saved
        kind = "reuse"
    else:
        predicted = np.concatenate([predict(run, model, data, range(l, r)) for l,r in zip(bounds, bounds[1:])], 1)
        kind = "new" if study.arm in ARMS else "replay"
    check(predicted.shape == (2, len(data), 1406, 4) and np.isfinite(predicted).all(), "predictions")
    if saved is not None:
        close(predicted, saved, folder/"replay.json")
    else:
        saved = predicted
    ref = official["per_seed"][str(seed)]
    mae = np.array([ref[s+"_mae"] for s in STATES])
    for array in (saved, predicted):
        actual = abs(array.astype(float)-data.y_raw[:, 0]).mean((1, 2))
        check(np.max(abs(actual[0]-mae)) <= 1e-4 and abs(actual[1, 0]-ref["raw_inflow_mae"]) <= 1e-4,
              (role, split, seed, actual, mae))
    np.save(folder/"predictions.npy", saved)
    np.save(folder/"truth.npy", data.y_raw[:, 0])
    np.save(folder/"observed.npy", data.x_raw[:, -1])
    if role == MAIN and study.arm in PROBE:
        probes(study, run, model, split, seed, data, saved, variants, folder)
    return dict(seed=seed, role=role, split=split, run_id=job["run_id"], checkpoint=job["checkpoints"][role],
                boundaries=bounds, provenance=provenance, same_epoch=job["same_epoch"], physical_role=real,
                order=OUTPUTS, states=STATES, truth=sha(folder/"truth.npy"), count=len(data), kind=kind)


@torch.no_grad()
def replay(study, out):
    job = study.source()
    for name, expected in job.get("prior_lookup", {}).items():
        check(sha(study.prep(study.freq)/name) == expected, (job["key"], name))
    study.sources[job["key"]] = job
    counts, units = {}, []
    for role in ROLES:
        device = "cuda:0" if study.arm in PROBE else "cpu"
        run, model, _, counts[role] = restore(study, job["key"], role, device)
        check(not model.training and run.config["amp"] == "none" and not run.config["allow_tf32"]
              and run.config["eval_batch_size"] == 32, "math mode")
        dest = out/role
        dest.mkdir(exist_ok=True)
        before = {k: fingerprint(v) for k,v in model.state_dict().items()}
        variants = tables(study, model, dest)
        for split in SPLITS:
            for seed in SEEDS:
                folder = dest/split/str(seed)
                units.append(block(study, folder, [role, split, seed, job["checkpoints"][role]],
                             lambda part: replay_draw(study, job, run, model, role, split, seed, variants, part)))
        check(before == {k: fingerprint(v) for k,v in model.state_dict().items()}, "intervention leaked")
        counts[role]["parameter_bytes"] = sum(p.numel()*p.element_size() for p in model.parameters())
        counts[role]["state_bytes"] = sum(p.numel()*p.element_size() for p in model.state_dict().values())
        counts[role]["weights"] = digest(before)
        del model, run
    write(out/"roles.json", counts)
    write(out/"units.json", units)
    check(len(units) == UNITS, "unit count")
    return dict(roles=counts, units=len(units), probes=PROBES if study.arm in PROBE else 0,
                methods={k: sum(u["kind"] == k for u in units) for k in ("new", "reuse", "replay")})


def gradient_records(path, groups, out):
    bands = np.asarray(groups["band"])
    records, road_details = [], []
    for epoch in SPEC["snapshots"]:
        step = _torch_load(path/ROOT/f"step_{epoch}.pt")
        gradients, delta = step["gradients"], step["delta"]
        norms = {k: [float(v.double().norm()), float(delta[k].double().norm())] for k,v in gradients.items()
                 if k in (NID, TOD) or k.startswith("adaptive.")}
        rec = dict(epoch=epoch, activation=step["activation"], norms=norms, preclip=step["norm"], clip=step["clip"])
        check(all(g > 0 and d > 0 for k,(g,d) in norms.items() if k.startswith("adaptive.")), "inactive parameters")
        if "paths" in step:
            rec["paths"] = {}
            for name, pair in step["paths"].items():
                x, y = [v.double().numpy() for v in pair]
                target = gradients[name].double().numpy()
                check(np.allclose(x+y, target, atol=1e-6, rtol=1e-4), "gradient sum")
                nx, ny = np.linalg.norm(x), np.linalg.norm(y)
                hits = np.bincount(step["slots"].numpy().ravel(), minlength=288) if name == TOD else np.ones(1406)
                rec["paths"][name] = dict(direct=nx, generated=ny, cosine=(x*y).sum()/(nx*ny),
                    zero_direct=int(((np.linalg.norm(x, axis=1) == 0) & (hits > 0)).sum()),
                    zero_generated=int(((np.linalg.norm(y, axis=1) == 0) & (hits > 0)).sum()),
                    unsupported=int((hits == 0).sum()), max_closure=abs(x+y-target).max())
        else:
            ids = step["before"]["adaptive.slot_ids"]
            grad = step["usage"].double().sum(0)
            total = torch.zeros_like(gradients[WEIGHT], dtype=torch.double).index_add_(1, ids, grad)
            check(torch.allclose(total, gradients[WEIGHT].double(), atol=1e-6, rtol=1e-4), "slot gradient closure")
            rec.update(shared={}, max_closure=step["closure"])
            for slot in torch.where(torch.bincount(ids) == 328)[0]:
                roads = torch.where(ids == slot)[0].numpy()
                check(len(set(bands[roads])) == 1, "membership")
                own = grad[:, roads].transpose(0, 1).reshape(328, -1).numpy()
                other = own.sum(0)-own
                x, y = np.linalg.norm(own, axis=1), np.linalg.norm(other, axis=1)
                valid = (x > 1e-12) & (y > 1e-12)
                cos = np.divide((own*other).sum(1), x*y, out=np.zeros_like(x), where=valid)
                band = int(bands[roads[0]])
                rec["shared"][str(band)] = dict(slot=int(slot), support=int(valid.sum()), zero=int((~valid).sum()),
                    norm=x.mean(), cosine=cos[valid].mean() if valid.any() else None,
                    negative=(cos[valid]<0).mean() if valid.any() else None)
                for i,road in enumerate(roads):
                    road_details.append(dict(epoch=epoch, band=band, road=groups["roads"][road], node=road,
                        slot=int(slot), norm=x[i], others=y[i], cosine=cos[i] if valid[i] else None))
        records.append(rec)
    write(out/"gradients.json", records)
    csv_table(out/"gradients_by_road.csv", road_details)
    return records


def cross_moments(pred, truth, observed, hours, groups):
    labels, names = slices(np.asarray(groups["band"]), hours, observed[..., 0])["cross"]
    result = np.zeros((len(names), 4, 5))
    for i in range(0, len(pred), 32):
        sl = slice(i, i+32)
        values = moments(pred[sl], truth[sl])
        for c in range(4):
            for j in range(5):
                result[:, c, j] += np.bincount(labels[sl].ravel(), weights=values[..., c, j].ravel(),
                                                minlength=len(names))
    return result, names


def probe_stats(details):
    parts = {}
    for row in details:
        key = (row["op"], row["axis"], row["group"])
        parts.setdefault(key, []).append(row)
    result = []
    for (op,axis,group), rows_for_key in parts.items():
        check([r["seed"] for r in rows_for_key] == list(SEEDS), "probe draws")
        n = np.asarray([v["count"] for v in rows_for_key])
        item = dict(op=op, axis=axis, group=group, points=n.sum(), support=int((n>0).sum()))
        for name in ("before", "after", "movement"):
            sums = np.asarray([r[name] for r in rows_for_key])
            item[name] = float((sums/n).mean()) if n.min() else None
            item[name+"_pooled"] = float(sums.sum()/n.sum()) if n.sum() else None
        result.append(item)
    return result


def training(study, path, groups, out):
    history = read(path/"training_history.json")
    with (path/"monitoring/health.jsonl").open() as stream:
        health = [json.loads(r) for r in stream if r.strip()]
    check([h["epoch_index"] for h in health] == [r["epoch"] for r in history] == list(range(100)), "epochs")
    curve = []
    for r,h in zip(history, health):
        check(h["train_step_count"] == h["grad_norm_finite_count"] == 347 and not h["optimizer_steps_skipped"]
              and r["selection_value"] == r["val_inflow_mae"], "training health")
        curve.append(dict(epoch=r["epoch"]+1, online=r["train_inflow_mae_online"], validation=r["val_inflow_mae"],
            objective=r["val_objective_loss"], train_loss=r["train_loss"], lr=r["learning_rate"],
            grad_mean=h["grad_norm_mean"], grad_max=r["grad_norm_max"], clipped=h["grad_norm_over_clip_fraction"],
            nonfinite=h["train_step_count"]-h["grad_norm_finite_count"], windows_per_second=h["train_windows_per_sec"]))
    csv_table(out/"curve.csv", curve)
    meta = read(path/"run_metadata.json")
    return dict(parameters=meta["parameter_count"], trainable=meta["trainable_parameter_count"],
                bytes={r: (path/file).stat().st_size for r,file in CHECKPOINTS.items()},
                monitor_seconds=health[-1]["monitor_seconds_cumulative"],
                validation_seconds=sum(h["val_seconds"] for h in health),
                train_seconds=sum(h["train_seconds"] for h in health),
                finalization_seconds=meta["total_experiment_wall_time_sec"]-meta["train_wall_time_sec"],
                wall=meta["total_experiment_wall_time_sec"], device=meta["device_info"],
                peak=max(h["peak_gpu_memory_allocated_mb"] for h in health),
                throughput=554000/sum(h["train_seconds"] for h in health),
                last=curve[-1], clip=np.mean([c["clipped"] for c in curve]),
                gap=curve[-1]["validation"]-min(c["validation"] for c in curve),
                gradients=gradient_records(path, groups, out) if study.arm in ARMS else None)


def score(study, out):
    job = study.source()
    prep, replay_root = study.prep(study.freq), study.part("replay")
    path = study.run(job["key"])
    groups = read(prep/"groups.json")
    index = list(rows(prep/"index.csv"))
    summary = dict(source=job, training=training(study, path, groups, out), roles=read(replay_root/"roles.json"))
    grades, raw_metrics, probes_table = [], [], []
    for role in ROLES:
        for split in SPLITS:
            base = replay_root/role/split
            dest = out/role/split
            dest.mkdir(parents=True, exist_ok=True)
            draws, tables, signatures, interventions = [], {}, [], []
            paired, details = [], []
            for seed in SEEDS:
                root = base/str(seed)
                pred = np.load(root/"predictions.npy", mmap_mode="r")
                truth = np.load(root/"truth.npy", mmap_mode="r")
                records = [r for r in index if r["split"] == split and int(r["sampling_seed"]) == seed]
                check([int(r["sample_index"]) for r in records] == list(range(len(truth))), "sample order")
                window_id = digest([[r[k] for k in ("date", "sample_index", "target_slot", "window_start_slot", "q")]
                                    for r in records])
                signatures.append([window_id, sha(root/"truth.npy"), digest(groups["roads"])])
                check(signatures[-1] == signatures[0], "unmatched sampling draws")
                data = study.data(split, seed)
                values_observed = np.load(root/"observed.npy", mmap_mode="r")
                check(np.array_equal(values_observed, data.x_raw[:, -1]), "observed states")
                paired.append([window_id, sha(root/"truth.npy"), sha(root/"observed.npy"), digest(groups["roads"]), seed])
                observed = values_observed[..., :4]
                draws.append(pred)
                for name, values in zip(OUTPUTS, pred):
                    sums, axes = strata(values, truth, records, groups, observed)
                    hours = np.asarray([int(r["hour"]) for r in records])
                    sums["cross"], axes["cross"] = cross_moments(values, truth, observed, hours, groups)
                    check(np.allclose(sums["all"][0], sums["cross"].sum(0), atol=1e-6, rtol=1e-10), "cross")
                    grade = diagnostics(values.astype(float), observed)
                    grades.append(dict(role=role, split=split, seed=seed, output=name, **grade))
                    for k,v in sums.items():
                        tables.setdefault(name+"_"+k, []).append(v)
                if role == MAIN and study.arm in PROBE:
                    rec = read(root/"probe.json")
                    check(len(rec["ids"]) == QUOTAS[SEEDS.index(seed)], seed)
                    details.extend(rec["details"])
                    interventions.append(rec["results"])
                    for op, row in rec["results"].items():
                        probes_table.append(dict(split=split, seed=seed, op=op, **row))
            check(len(draws) == 5, "incomplete score")
            tables = {k: np.stack(v) for k,v in tables.items()}
            np.savez(dest/"moments.npz", **tables)
            write(dest/"axes.json", axes)
            by_road, by_window = sensitivity(draws, truth)
            np.savez(dest/"sensitivity.npz", road=by_road, window=by_window,
                     fields=["absolute_bias", "signed_bias", "pair_mae", "variance", "mse"])
            info = dict(identity=paired, sensitivity=by_road.mean(1))
            for name in OUTPUTS:
                sums = tables[name+"_all"][:, 0]
                result = metrics(sums)
                for label, value in [*zip(SEEDS, result), ("mean", result.mean(0)), ("std", result.std(0, ddof=1))]:
                    for channel, v in zip(STATES, value):
                        raw_metrics.append(dict(role=role, split=split, seed=label, output=name, state=channel,
                                                count=len(truth)*1406, **numbers(v)))
                four = result.mean(1)
                for label,v in [*zip(SEEDS, four), ("mean", four.mean(0)), ("std", four.std(0, ddof=1))]:
                    raw_metrics.append(dict(role=role, split=split, seed=label, output=name, state="state_mean",
                                            count=len(truth)*1406, **numbers(v)))
                daily = metrics(tables[name+"_date"])
                info[name] = dict(seeds=result[:, 0, 0], mean=result.mean(0), std=result.std(0, ddof=1),
                                  daily_equal=daily.mean((0, 1)), daily=daily.mean(0)[:, 0, 0], dates=axes["date"])
            if split == "validation":
                value = summary["roles"][role]["validation_value"]
                if role == MAIN:
                    check(abs(value-info["final"]["mean"][0,0]) <= 1e-4, "selection score")
            if role == MAIN and study.arm in PROBE:
                info["conditions"] = probe_stats(details)
                csv_table(dest/"probe_strata.csv", info["conditions"])
                check(len(interventions) == 5 and all(x.keys() == interventions[0].keys() for x in interventions),
                      "probe coverage")
                info["probe"] = {op: {k: np.mean([x[op][k] for x in interventions], 0)
                                 for k in ("baseline", "delta", "change", "mae")} for op in interventions[0]}
            summary[role+"/"+split] = info
    csv_table(out/"metrics.csv", raw_metrics)
    csv_table(out/"interventions.csv", probes_table)
    write(out/"diagnostics.json", grades)
    write(out/"summary.json", summary)
    check(len(grades) == 2*UNITS, "score coverage")
    return dict(units=len(grades)//2, probes=PROBES if study.arm in PROBE else 0, scientific_qc=True)
