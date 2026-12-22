"""No parameter edits. Each intervention changes one post-dropout slice for one forward."""
from contextlib import contextmanager
import json

import numpy as np
import torch

from MSTT.rep_evidence import ROOT, fingerprint
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import archive, metrics, moments, numbers
from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
from analysis.mstt_temporal_mix_e_stage2_audit.replay import predict
from ..share96.parts import block
from . import (CHECKPOINTS, MAIN, QUOTAS, ROLES, SEEDS, SPEC, SPLITS, STATES,
               check, csv_table, digest, read, rows, sha, write)

OUTPUTS = ("final", "raw")


def close(x, ref, path):
    check(x.shape == ref.shape and np.isfinite(x).all() and np.isfinite(ref).all(), path)
    d = np.abs(x-ref)
    bad = d > 1e-4 + 1e-5*np.abs(ref)
    qc = dict(max_abs=float(d.max()), position=list(map(int, np.unravel_index(d.argmax(), d.shape))),
              failures=int(bad.sum()), shape=x.shape)
    if bad.any():
        np.savez(path.with_suffix(".npz"), index=np.argwhere(bad), actual=x[bad], expected=ref[bad])
    write(path, qc)
    check(not bad.any(), (path, qc))
    return qc


def spectrum(x, bound=None):
    x = x.reshape(1406, -1)
    s = np.linalg.svd(x-x.mean(0), compute_uv=False)
    p = s**2/np.sum(s**2)
    threshold = s[0]*1e-5
    rank = int((s > threshold).sum())
    check(bound is None or rank <= bound, (rank, bound, threshold))
    return dict(singular=s, tol=threshold, numerical_rank=rank, bound=bound,
                effective=float(np.exp(-np.sum(p*np.log(p.clip(1e-300))))),
                r90=int(np.searchsorted(p.cumsum(), .9)+1), r95=int(np.searchsorted(p.cumsum(), .95)+1))


def projection(z, target):
    design = np.column_stack((np.ones(len(z)), z))
    x = target.reshape(len(z), -1)
    fit = (design @ np.linalg.lstsq(design, x, rcond=None)[0]).reshape(target.shape)
    resid = target-fit
    return fit, dict(explained=float(1-np.sum(resid**2)/np.sum((target-target.mean(0))**2)),
                     residual=float(np.linalg.norm(resid)), max_abs=float(abs(resid).max()))


def tables(study, model, folder):
    z = model.embedding.node_embedding.weight
    module = model.adaptive
    params = {"Z": z.cpu().numpy()}
    if study.arm == "E":
        f = module.adaptive_embedding.transpose(0, 1)
    else:
        h, f = module.tables(z)
        params["H"] = h.cpu().numpy()
        if module.road_mean is not None:
            params["S"] = module.road_mean.cpu().numpy()
    params["F"] = f.cpu().numpy()
    np.savez(folder/"tables.npz", **params)
    x = params["F"].astype(float)
    mu = x.mean((0, 1), keepdims=True)
    r, p = x.mean(1, keepdims=True)-mu, x.mean(0, keepdims=True)-mu
    parts = dict(mu=mu, R=r, P=p, I=x-mu-r-p)
    energy = {k: float((np.broadcast_to(v, x.shape)**2).sum()) for k,v in parts.items()}
    closure = dict(reconstruction=float(abs(x-sum(parts.values())).max()),
                   centered=max(float(abs(parts["I"].mean(a)).max()) for a in (0, 1)),
                   energy=float(abs(sum(energy.values())/(x*x).sum()-1)))
    check(max(closure.values()) < 1e-10, closure)
    geo = dict(energy=energy, norm={k: np.sqrt(v) for k,v in energy.items()}, closure=closure,
               road_rms=float(r.std(0).mean()), full=spectrum(x), strata={})
    groups = read(study.prep(study.freq)/"groups.json")
    for axis in ("level", "decile", "band"):
        labels = np.asarray(groups[axis])
        for label in np.unique(labels):
            mask = labels == label
            geo["strata"][f"{axis}/{label}"] = dict(roads=int(mask.sum()), **{
                k: float((np.broadcast_to(v, x.shape)[mask]**2).sum()/mask.sum()) for k,v in parts.items()})
    variants = {"drop_"+k: x-parts[k] for k in ("R", "P", "I")}
    variants["zero"] = np.zeros_like(x)
    perm = read(study.prep(study.freq)/"history_check.json")["permutation"]["index"]
    variants["base_nid"] = params["Z"][perm]
    if "H" in params:
        target = params["H"].astype(float)
        mean = 0.
        if "S" in params:
            target -= target.mean(1, keepdims=True)
            mean = params["S"][:, None].astype(float)
            geo["mean_check"] = float(abs(x.mean(1, keepdims=True)-mean).max())
            geo["zero_check"] = float(abs(target.mean(1)).max())
            check(geo["mean_check"] < 1e-6 and geo["zero_check"] < 1e-12, geo["mean_check"])
            variants["shuffle_s"] = mean[perm]+target
        # Rowwise G commutes with the fixed permutation, with S held in original order.
        hp = module.generator(z[perm]).reshape(1406, 12, 32)
        if "S" in params:
            hp = module.road_mean[:, None]+(hp-hp.mean(1, keepdim=True))
        variants["generator_nid"] = hp.cpu().numpy()
        geo["generated"] = spectrum(target, 64 if study.arm in "BD" else 16)
        fit, geo["linear"] = projection(params["Z"], target)
        variants["linear"] = fit+mean
        if study.arm in "AC":
            close(variants["linear"], x, folder/"linear_control.json")
    else:
        for name, target in (("linear", x), ("interaction_linear", parts["I"])):
            _, geo[name] = projection(params["Z"], target)
    write(folder/"geometry.json", geo)
    return variants


@contextmanager
def intervention(model, op, value):
    direct = op == "base_nid"
    module = model.embedding if direct else model.adaptive
    replacement = torch.as_tensor(value, device=model.embedding.node_embedding.weight.device, dtype=torch.float32)

    def change(_, inputs, hidden):
        b = hidden.shape[0]
        if direct:
            return torch.cat((hidden[..., :32], replacement[None, None].expand(b, 12, -1, -1),
                              hidden[..., 48:]), -1)
        return torch.cat((hidden[..., :64], replacement.transpose(0, 1)[None].expand(b, -1, -1, -1)), -1)

    handle = module.register_forward_hook(change)
    try:
        yield
    finally:
        handle.remove()


def probes(study, run, model, split, seed, data, reference, variants, folder):
    manifest = study.prep(study.freq)/("windows.csv" if split == "validation" else "test_windows.csv")
    records = [r for r in rows(manifest) if int(r["sampling_seed"]) == seed]
    ids = [int(r["sample_index"]) for r in records]
    check(len(set(ids)) == len(ids) == QUOTAS[SEEDS.index(seed)] and
          all(r["split"] == split and int(r["target_slot"]) == data.target_slot[i]
              for i,r in zip(ids, records)), "probe identity")
    # Preserve each selected window's native batch size, including the short tail.
    def infer():
        pieces = []
        for size in (32, len(data)%32):
            selected = [i for i in ids if min(32, len(data)-32*(i//32)) == size]
            if selected:
                padded = selected + [selected[0]]*(size-len(selected))
                pieces.append(predict(run, model, data, padded)[:, :len(selected)])
        return np.concatenate(pieces, 1)
    base = infer()
    close(base, reference[:, ids], folder/"probe_native.json")
    truth = data.y_raw[ids, 0].astype(float)
    baseline = abs(base-truth)
    results = {}
    for op, change in variants.items():
        with intervention(model, op, change):
            pred = infer()
        check(np.isfinite(pred).all(), op)
        errors = abs(pred-truth)
        results[op] = dict(windows=len(ids), delta=(errors-baseline).mean((1, 2)),
                           change=abs(pred.astype(float)-base).mean((1, 2)), mae=errors.mean((1, 2)),
                           baseline=baseline.mean((1, 2)))
        np.save(folder/(op+".npy"), pred)
    close(infer(), base, folder/"restored.json")
    write(folder/"probe.json", dict(ids=ids, manifest=sha(manifest), results=results))
    return results


def replay_draw(study, job, run, model, role, split, seed, variants, folder):
    data = study.data(split, seed)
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
                order = src["eval_batch"]
                check(np.array_equal(order, np.arange(len(data))//32), "actual eval batches")
    else:
        check(study.arm == "E" and split == "validation", file)
        provenance = "same_role_readonly_replay"
    predicted = np.concatenate([predict(run, model, data, list(range(l, r))) for l,r in zip(bounds, bounds[1:])], 1)
    check(np.isfinite(predicted).all(), "nonfinite predictions")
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
    rec = dict(seed=seed, role=role, split=split, run_id=job["run_id"], checkpoint=job["checkpoints"][role],
               boundaries=bounds, provenance=provenance, same_epoch=job["same_epoch"], physical_role=real,
               order=OUTPUTS, states=STATES, truth=sha(folder/"truth.npy"), count=len(data))
    if role == MAIN:
        rec["probes"] = probes(study, run, model, split, seed, data, saved, variants, folder)
    return rec


@torch.no_grad()
def replay(study, out):
    job = study.source()
    study.sources[job["key"]] = job
    counts = {}
    for role in ROLES:
        run, model, _, counts[role] = restore(study, job["key"], role, "cuda:0")
        check(not model.training and not torch.backends.cuda.matmul.allow_tf32 and run.config["amp"] == "none"
              and run.config["eval_batch_size"] == 32, "math mode")
        dest = out/role
        dest.mkdir(exist_ok=True)
        before = {k: fingerprint(v) for k,v in model.state_dict().items()}
        variants = tables(study, model, dest)
        for split in SPLITS:
            for seed in SEEDS:
                folder = dest/split/str(seed)
                block(study, folder, [role, split, seed, job["checkpoints"][role]],
                      lambda part: replay_draw(study, job, run, model, role, split, seed, variants, part))
        check(before == {k: fingerprint(v) for k,v in model.state_dict().items()}, "intervention leaked")
        del model, run
    write(out/"roles.json", counts)
    return dict(roles=counts, units=20, probes=256)


def diagnostics(prediction, observed):
    out = {}
    for name, lower in (("negative", 0.), ("below_observed", observed)):
        gap = np.maximum(lower-prediction, 0.)
        for i, state in enumerate(STATES):
            v = gap[..., i]
            n = int((v > 0).sum())
            out[name+"_"+state] = dict(count=n, fraction=n/v.size, maximum=float(v.max()),
                                       mean_when_violated=float(v.sum()/n) if n else None)
    error = abs(prediction[..., 3]-prediction[..., 2]-prediction[..., 0]+prediction[..., 1])
    return dict(out, conservation_mae=error.mean(), conservation_max=error.max())


def strata(pred, truth, records, groups, observed):
    road = np.zeros((1406, 4, 5))
    window = np.zeros((len(pred), 4, 5))
    zero = np.zeros((2, 4, 5))
    for start in range(0, len(pred), 32):
        sl = slice(start, start+32)
        m = moments(pred[sl], truth[sl])
        road += m.sum(0)
        window[sl] = m.sum(1)
        for i in range(2):
            zero[i] += m[(observed[sl, :, 0] != 0) == i].sum(0)
    result = dict(road=road, window=window, observed=zero, all=road.sum(0, keepdims=True))
    axes = dict(road=groups["roads"], observed=["zero", "positive"], all=["all"])
    def group(name, labels, values):
        names, ids = np.unique(labels, return_inverse=True)
        axes[name] = names.tolist()
        result[name] = np.zeros((len(names), 4, 5))
        np.add.at(result[name], ids, values)
    for name in ("decile", "level", "band"):
        group(name, groups[name], road)
    for name in ("date", "period", "day_type"):
        group(name, [r[name] for r in records], window)
    hour = np.asarray([int(r["hour"]) for r in records])
    group("peak", np.where((7 <= hour) & (hour < 9), "morning",
                           np.where((17 <= hour) & (hour < 19), "evening", "other")), window)
    check(all(np.allclose(v.sum(0), result["all"][0], atol=1e-6, rtol=1e-10)
              for v in result.values()), "stratum closure")
    return result, axes


def gradient_records(path, groups, out):
    records = []
    for epoch in SPEC["snapshots"]:
        step = _torch_load(path/ROOT/f"step_{epoch}.pt")
        a, b = (step[k].double().numpy() for k in ("direct", "generated"))
        total = step["gradients"]["embedding.node_embedding.weight"].double().numpy()
        check(np.allclose(a+b, total, atol=1e-6, rtol=1e-4), epoch)
        delta = step["delta"]
        h = float(step["h_grad"].double().sum(1).abs().max())
        if "adaptive.road_mean" in delta:
            check(h <= 1e-6, h)
        gen_update = np.sqrt(sum(float(t.double().square().sum()) for k,t in delta.items()
                                 if k.startswith("adaptive.generator.")))
        for axis in ("all", "level", "decile", "band"):
            levels = np.array(groups[axis] if axis != "all" else ["all"]*1406)
            for label in np.unique(levels):
                mask = levels == label
                x, y = a[mask], b[mask]
                dot = (x*y).sum(1)
                supports = (np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)) > 0
                nx, ny = np.linalg.norm(x), np.linalg.norm(y)
                records.append(dict(epoch=epoch, axis=axis, label=str(label), direct=nx, generated=ny,
                    cosine=dot.sum()/(nx*ny) if nx*ny else None, roads=len(dot), zero=int((~supports).sum()),
                    negative=float((dot[supports] < 0).mean()) if supports.any() else None,
                    max_closure=float(abs(total-a-b).max()), h_sum=h, generator_update=gen_update,
                    s_update=float(delta["adaptive.road_mean"][mask].norm()) if "adaptive.road_mean" in delta else None))
    csv_table(out/"gradients.csv", records)
    return [r for r in records if r["axis"] == "all"]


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
                wall=meta["total_experiment_wall_time_sec"], device=meta["device_info"],
                peak=max(h["peak_gpu_memory_allocated_mb"] for h in health),
                throughput=554000/sum(h["train_seconds"] for h in health),
                last=curve[-1], clip=np.mean([c["clipped"] for c in curve]),
                gap=curve[-1]["validation"]-min(c["validation"] for c in curve),
                gradients=gradient_records(path, groups, out) if study.arm != "E" else None)


def score(study, out):
    from ..share96.scoring import sensitivity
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
                observed = data.x_raw[:, -1, :, :4]
                draws.append(pred)
                for name, values in zip(OUTPUTS, pred):
                    sums, axes = strata(values, truth, records, groups, observed)
                    grade = diagnostics(values.astype(float), observed)
                    grades.append(dict(role=role, split=split, seed=seed, output=name, **grade))
                    for k,v in sums.items():
                        tables.setdefault(name+"_"+k, []).append(v)
                if role == MAIN:
                    rec = read(root/"probe.json")
                    check(len(rec["ids"]) == QUOTAS[SEEDS.index(seed)], seed)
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
            info = dict(identity=signatures, sensitivity=by_road.mean(1))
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
            if role == MAIN:
                check(len(interventions) == 5 and all(x.keys() == interventions[0].keys() for x in interventions),
                      "probe coverage")
                info["probe"] = {op: {k: np.mean([x[op][k] for x in interventions], 0)
                                 for k in ("delta", "change", "mae")} for op in interventions[0]}
            summary[role+"/"+split] = info
    csv_table(out/"metrics.csv", raw_metrics)
    csv_table(out/"interventions.csv", probes_table)
    write(out/"diagnostics.json", grades)
    write(out/"summary.json", summary)
    return dict(units=len(grades)//2, probes=sum(q for q in QUOTAS)*2, scientific_qc=True)
