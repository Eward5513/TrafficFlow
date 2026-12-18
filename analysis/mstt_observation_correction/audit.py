"""Full keyed replay and counterfactuals. Only training windows enter fit()."""
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from MSTT.model.functional_routing import digest
from MSTT.run_contract import assess_run, history_rows, sha256_file
from MSTT.run_observation_correction import OUT, RATE, SEEDS, TASK, read, receipt, require, write
from MSTT.trainer import (TaskRun, assert_model_checkpoint_matches, move_batch,
                          predict_with_aux, train_data_sha256)
from MSTT.data.dataset import build_loader
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from .statistics import summarize, bins

N = 1406
T = 277
KEYS = ("day_index", "target_slot", "window_start_slot")
FIELDS = ("hidden", "raw_pred", "final_pred", "correction_weights")
PANEL_SLOTS = (11, 84, 117, 171, 212, 287)
INTERVENTIONS = {"history_states": slice(0, 4), "history_aux": slice(4, 6),
                 "history_all": slice(0, 6), "time_only": None}
RESPONSE_UNITS = {"hidden": "activation", "raw_pred": "target z", "final_pred": "target z",
                  "raw_inflow": "vehicles/5min", "final_inflow": "vehicles/5min"}


def array(x):
    return x.detach().cpu().numpy()


def infer(model, batch):
    return {k: v[:, 0] for k, v in predict_with_aux(model, batch, amp="none", device=torch.device("cuda:0")).items()}


def compare(actual, expected, label, changed=None):
    a, b = array(actual), array(expected)
    diff = np.abs(a - b)
    require(np.allclose(a, b, atol=1e-6, rtol=1e-5), (label, diff.max()))
    return dict(field=label, n=diff.size, changed=changed, maximum=float(diff.max()),
                mean=float(diff.mean()), quantiles=np.quantile(diff, [.5, .95, .99]).tolist())


def time_indices(model, batch):
    from MSTT.trainer import _day_type, time_features

    tod, _ = time_features(batch, 12)
    kind = _day_type(model, batch)
    joint = kind * 24 + tod // 12
    tables = model.embedding.time_tables
    require(tables.layout == "tod_jointhour" and
            torch.equal(tables(tod, kind), torch.cat((tables.tod[tod], tables.jointhour[joint]), -1)),
            "unexpected time lookup")
    return {"tod": tod, "joint_hour": joint}


def history_probe(model, original, baseline, name, part, indices):
    """Keep receiver labels and road order. Only the six-window batch axis supplies donors."""
    alt = {k: v.clone() for k, v in original.items()}
    fields = ("window_start_slot", "target_slot") if part is None else ("x", "x_raw")
    changed = {}
    for k in fields:
        source = original[k] if part is None else original[k][:, :-1, :, part]
        selected = alt[k] if part is None else alt[k][:, :-1, :, part]
        selected.copy_(source.roll(1, dims=0))
        changed[k] = (selected != source).reshape(len(PANEL_SLOTS), -1).sum(1)
    after = time_indices(model, alt)
    for k, before in indices.items():
        expected = before.roll(1, dims=0) if part is None else before
        require(torch.equal(after[k], expected), (name, k))
        changed[k] = (before != after[k]).sum(1)
    valid = changed[fields[0]] > 0
    if part is None:
        require(torch.equal(alt["target_slot"], alt["window_start_slot"] + 11), "time window")
        for k in indices:
            require(torch.equal(changed[k] > 0, valid), (name, k, "time index change"))
    output = infer(model, alt)
    for k, source in original.items():
        if k not in fields:
            require(torch.equal(source, alt[k]), (name, k, "fixed field"))
        elif part is None:
            require(torch.equal(alt[k], source.roll(1, dims=0)), (name, k, "time donor"))
        else:
            require(torch.equal(alt[k][:, -1], source[:, -1]) and
                    torch.equal(alt[k][:, :-1, :, :part.start], source[:, :-1, :, :part.start]) and
                    torch.equal(alt[k][:, :-1, :, part.stop:], source[:, :-1, :, part.stop:]) and
                    torch.equal(alt[k][:, :-1, :, part], source[:, :-1, :, part].roll(1, dims=0)),
                    (name, k, "history donor or fixed region"))

    diffs = {k: array((output[k][valid] - baseline[k][valid]).abs()).ravel()
             for k in ("hidden", "raw_pred", "final_pred")}
    truth = original["y_raw"][valid, 0, :, 0].double()
    std, mean = model.projection.target_std[0], model.projection.target_mean[0]
    errors = {}
    for k in ("raw", "final"):
        before, after = [o[k+"_pred"][valid, :, 0] * std + mean for o in (baseline, output)]
        diffs[k+"_inflow"] = array((after-before).abs()).ravel()
        errors[k] = [float((v-truth).abs().sum()) for v in (before, after)]
    n = int(valid.sum())
    status = "valid" if n else "no_intervention"
    if name == "history_all" and n:
        status = "passed" if float(diffs["hidden"].max()) > 1e-6 else "failed"
    return dict(name=name, valid=valid.tolist(), changed={k: v.tolist() for k, v in changed.items()},
                status=status, errors=errors, diffs=diffs)


def response_stats(rows):
    """Pool scalar changes for exact quantiles, and pair both errors on the same road windows."""
    windows = sum(sum(r["valid"]) for r in rows)
    n = windows * N
    result = dict(panels=len(rows), invalid_panels=sum(not any(r["valid"]) for r in rows),
                  failed_panels=sum(r["status"] == "failed" for r in rows),
                  total=len(rows)*len(PANEL_SLOTS)*N, effective_windows=windows, effective=n,
                  changed={k: sum(sum(r["changed"][k]) for r in rows) for k in rows[0]["changed"]})
    for field, unit in RESPONSE_UNITS.items():
        values = np.concatenate([r["diffs"][field] for r in rows])
        width = 96 if field == "hidden" else 4 if field.endswith("_pred") else 1
        require(values.size == n*width and np.isfinite(values).all(), field)
        result[field] = dict(unit=unit, n=values.size, mean=float(values.mean(dtype=float)) if n else None,
                             maximum=float(values.max()) if n else None,
                             quantiles=np.quantile(values, [.5, .95, .99]).tolist() if n else None)
    for k in ("raw", "final"):
        base, alt = np.sum([r["errors"][k] for r in rows], axis=0).tolist()
        result[k+"_mae"] = dict(unit="vehicles/5min", n=n, original_sum=base, perturbed_sum=alt,
                                original=base/n if n else None, perturbed=alt/n if n else None,
                                delta_mae=(alt-base)/n if n else None)
    return result


def save_history(target, freq, dates, history, blockers):
    expected = {(d, s) for d in dates for s in SEEDS}
    require(len(expected) == 20 and set(history) == expected, "history panel coverage")
    summaries = {}
    for name in INTERVENTIONS:
        rows = [panel[name] for panel in history.values()]
        total = response_stats(rows)
        require(total["total"] == 168720, (freq, name, total["total"]))
        summaries[name] = dict(overall=total,
                               by_date={d: response_stats([history[d, s][name] for s in SEEDS]) for d in dates},
                               by_seed={s: response_stats([history[d, s][name] for d in dates]) for s in SEEDS})
    panels = []
    for (date, seed), panel in history.items():
        for name, row in panel.items():
            if row["status"] == "failed":
                blockers.append(f"A.history {date} seed {seed} 未通过，纯历史 hidden 最大变化未超过 1e-6")
            panels.append(dict(date=date, seed=seed, name=name, status=row["status"], valid=row["valid"],
                               sample_index=row["sample_index"], changed_by_window=row["changed"],
                               **response_stats([row])))
    write(target/"history_response.json", dict(freq=freq, split="validation", slots=PANEL_SLOTS,
                                               donor_slots=np.roll(PANEL_SLOTS, 1).tolist(), panels=panels))
    write(target/"history_summary.json", summaries)


def isolation(models, batch, *, history=None):
    original = {k: v.clone() for k, v in batch.items()}
    records = []
    baseline = {a: infer(models[a], batch) for a in "ABC"}

    def check(a, tag, values, fields, count, node=slice(None)):
        for name in fields:
            records.append(compare(values[name][:, node], baseline[a][name][:, node], a+"."+tag+"."+name, count))

    x = batch["x"]
    require((batch["x_raw"][:, -1] != 0).any(), "empty panel")
    for source in ("x", "x_raw"):
        for tag, part in (("states", slice(4)), ("aux", slice(4, 6)), ("all", slice(None))):
            alt = batch[source].clone()
            alt[:, -1, :, part] = alt[:, -1, :, part].roll(1, 0)
            count = int((alt != batch[source]).sum())
            require(count > 0, tag)
            changed = dict(batch, **{source: alt})
            check("A", source+tag, infer(models["A"], changed), FIELDS, count)
            check("C", source+tag, infer(models["C"], changed),
                  ("hidden", "prior_raw", "prior_final", "expected", "gain"), count)
    other = x.clone()
    other[:, -1, 1:] = other[:, -1, 1:].roll(1, 0)
    check("C", "neighbors", infer(models["C"], dict(batch, x=other)), FIELDS, int((other != x).sum()), 0)
    other[:, :-1] = x[:, :-1].roll(1, 0)
    changed = dict(batch, x=other, x_raw=batch["x_raw"].roll(1, 0))
    for key in ("window_start_slot", "day_index", "day_type", "target_slot"):
        changed[key] = batch[key].roll(1, 0)
    check("B", "context", infer(models["B"], changed), FIELDS[1:], int((other != x).sum()), 0)
    perm = infer(models["B"], dict(batch, x=x.flip(2)))
    check("B", "permutation", {k: v.flip(1) for k, v in perm.items()}, FIELDS[1:], int((x != x.flip(2)).sum()))
    from MSTT.trainer import _day_type, time_features
    m = models["A"]
    require(not m.training and original["x"].shape == (6, 12, N, 6), "A validation panel")
    require(original["target_slot"].tolist() == list(PANEL_SLOTS) and
            all(original[k].unique().numel() == 1 for k in ("day_index", "day_type")), "same-day slots")
    indices = time_indices(m, original)
    if history is None:
        history = {}
    for name, part in INTERVENTIONS.items():
        row = history_probe(m, original, baseline["A"], name, part, indices)
        row["sample_index"] = original["sample_index"].tolist()
        history[name] = row
    full = history["history_all"]
    response = float(full["diffs"]["hidden"].max()) if any(full["valid"]) else None
    tod, dow = time_features(batch, 12)
    h = m._embed_shared(x, tod, dow, day_type=_day_type(m, batch))[:, -1]
    require(not h[..., :32].any() and all(h[..., i:j].abs().sum() > 0 for i, j in
                                         [(32, 48), (48, 56), (56, 64), (64, 96)]), "last identity")
    records.append(dict(field="A.history", maximum=response, identity_width=64,
                        intervention="history_all", status=full["status"]))
    c = baseline["C"]
    for field in ("gain", "innovation"):
        zero = torch.zeros_like(c[field])
        k = zero if field == "gain" else c["gain"]
        e = zero if field == "innovation" else c["innovation"]
        post = models["C"].projection.project_aligned(c["hidden"], c["prior_raw"] + (k*e.unsqueeze(-2)).sum(-1))
        for name in FIELDS[1:]:
            records.append(compare(post[name], baseline["A"][name], field+"_zero."+name, int((zero != c[field]).sum())))
    for k, source in original.items():
        require(torch.equal(batch[k], source), ("original panel changed", k))
    return records


def restore(run, item, data_sha, arm):
    path = OUT / item["relative_path"]
    cfg = read(path / "resolved_config.json")
    sha = sha256_file(path / "best_checkpoint.pt")
    expected = item["sha256"] if arm == "E" else read(receipt(item["key"], "archive"))["binding"]["sha256"]
    require(expected == sha, path)
    phase = assess_run(path, run_id=item["run_id"], epochs=100)
    if phase["phase"] != "complete":
        require(arm == "E" and phase["missing"] and all("archive" in k for k in phase["missing"]), phase)
    for k in ("run_id", "experiment_id", "dataset_id", "physical_definition_version", "time_layout",
              "train_sampling_seed", "model_seed", "evaluation_sampling_seeds", "input_normalization_mode",
              "epochs", "amp", "allow_tf32", "input_window", "projection_supervision"):
        require(cfg[k] == item["config"][k], (k, path))
    require(cfg["task"] == TASK and cfg["penetration"] == RATE, path)
    ck = torch.load(path / "best_checkpoint.pt", weights_only=False, map_location="cpu")
    require(ck["data_file_sha256"] == data_sha and ck["graph_sha256"] == run.graph_info["graph_sha256"]
            and ck["normalization_sha256"] == run.package["state_normalization_sha256"], path)
    history = history_rows(path)
    best, loss = [min(history, key=lambda r: r[k])["epoch"] for k in ("selection_value", "val_objective_loss")]
    require(len(history) == 100 and ck["epoch"] == best, path)
    from MSTT.trainer import model_config
    run.model_config = model_config(item["config"], run.task)
    assert_model_checkpoint_matches(ck, run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    require(np.allclose(array(model.projection.target_std), run.std_y) and
            np.allclose(array(model.projection.target_mean), run.mean_y), "target scale")
    cost = dict(total=sum(p.numel() for p in model.parameters()), trainable=model.parameter_count(),
                seconds=sum(r["epoch_total_seconds"] for r in history),
                peak_mib=max(r["peak_gpu_memory_allocated_mb"] for r in history))
    return model, dict(run_id=path.name, sha256=sha, epoch=best, loss_epoch=loss, cost=cost,
                       loss_sha256=sha256_file(path / "best_by_loss_checkpoint.pt"), config=cfg)


def validate_dataset(d, data, split):
    n = T * len(data["days"][split])
    require(d.x.shape == (n, 12, N, 6) and d.y.shape == (n, 1, N, 4), "window dimensions")
    require(np.array_equal(d.target_slot, np.tile(np.arange(11, 288), n//T)), "key order")
    require(d.manifest["days"] == data["days"][split], "dates")
    for src in d.manifest["sources"]:
        require(sha256_file(Path(src["path"])) == src["sha256"], src)
    mx, sx, my, sy = map(np.asarray, data["scales"])
    maxerr = [0., 0.]
    for i in range(0, n, 32):
        sl = slice(i, i+32)
        for j, (z, raw, mean, std) in enumerate(((d.x, d.x_raw, mx, sx), (d.y, d.y_raw, my, sy))):
            err = np.abs(z[sl]*std + mean - raw[sl]).max()
            require(err < 1e-3, (i, err))
            maxerr[j] = max(maxerr[j], float(err))
    return dict(sources=d.manifest["sources"], inverse_max=maxerr, n=n*N,
                boundary_equal=float(np.mean(d.x_raw[:, -2, :, 3] == d.x_raw[:, -1, :, 2])),
                truth=hashlib.sha256(d.y_raw).hexdigest())


def fit(model, d, target):
    xx, xy, gain = np.zeros((6, 6)), np.zeros((6, 4)), np.zeros((4, 6))
    for batch in build_loader(d, batch_size=32, shuffle=False, seed=42, num_workers=0):
        c = infer(model, move_batch(batch, torch.device("cuda:0")))
        e = array(c["innovation"]).reshape(-1, 6).astype(float)
        r = batch["y"].numpy()[:, 0].astype(float) - array(c["prior_raw"])
        xx += e.T @ e
        xy += e.T @ r.reshape(-1, 4)
        gain += array(c["gain"]).sum(axis=(0, 1), dtype=float)
    fixed = (np.linalg.pinv(xx, rcond=1e-10) @ xy).T
    mean = gain / (len(d)*N)
    sv = np.linalg.svd(xx, compute_uv=False)
    write(target / "fixed.json", dict(mean=mean.tolist(), least_squares=fixed.tolist(), xx=xx.tolist(),
                                     xy=xy.tolist(), rcond=1e-10, rank=int((sv > sv[0]*1e-10).sum())))
    x = d.x_raw[:, -1]
    y = d.y_raw[:, 0, :, 0]
    obs = x[..., 0]
    require(np.equal(obs, np.round(obs)).all(), "inflow counts")
    tables = []
    for values in (obs, bins(obs)):
        table = {}
        for v in np.unique(values):
            rows = y[values == v]
            if len(rows) >= 100:
                table[int(v)] = float(np.median(rows))
        tables.append(table)
    typical = {}
    for daytype in (0, 1):
        days = y[d.day_type == daytype].reshape(-1, T, N)
        require(len(days), daytype)
        typical[daytype] = (days.mean(0), np.median(days, axis=0))
    return dict(gains={k: torch.tensor(v, device="cuda", dtype=torch.float32)
                        for k, v in (("fixed", fixed), ("average", mean))},
                xmean=x.mean((0, 1), dtype=float), road=y.mean(0), typical=typical, tables=tables,
                fallback=float(np.median(y)))


def alternatives(model, c, gains):
    e, k = c["innovation"], c["gain"]
    masks = dict(zero=[0]*6, inflow=[1]+[0]*5, states=[1]*4+[0]*2, auxiliary=[0]*4+[1]*2)
    for j in range(6):
        masks[f"drop_{j}"] = [int(i != j) for i in range(6)]
    for name in [*masks, *gains]:
        innovation = e * e.new_tensor(masks[name]) if name in masks else e
        u = c["prior_raw"] + (gains.get(name, k)*innovation.unsqueeze(-2)).sum(-1)
        post = model.projection.project_aligned(c["hidden"], u)["final_pred"]
        yield name, post * model.projection.target_std + model.projection.target_mean


def archive(path, info, split, seed, d):
    path = path / "predictions" / f"seed_{seed}" / (split + ".npz")
    identity = read(path.with_suffix(".identity.json"))
    require(identity["checkpoint_sha256"] == info["sha256"] and identity["seed"] == seed
            and identity["run_id"] == info["run_id"] and identity["split"] == split, path)
    with np.load(path) as z:
        for k in KEYS:
            require(np.array_equal(z[k].reshape(-1), getattr(d, k)), (path, k))
        require(np.array_equal(z["sample_index"].reshape(-1), np.arange(len(d))), path)
        require(np.array_equal(z["y_raw"], d.y_raw), path)
        return {k: z[k][:, 0] for k in ("pred_raw", "raw_pred_physical", "correction_weights", "y_pred_normalized")}


def replay(models, loader, refs, info, fitted, split, seed, data, *, history=None):
    d = loader.dataset
    captured, checks, probes = defaultdict(list), [], []
    cursor = 0
    for batch in loader:
        batch = move_batch(batch, torch.device("cuda:0"))
        size = len(batch["x"])
        outputs = {}
        for a, model in models.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            o = outputs[a] = infer(model, batch)
            torch.cuda.synchronize()
            info[a]["cost"]["replay_seconds"] += time.perf_counter()-start
            if a in refs:
                ref = refs[a]
                for name, col in (("raw_pred", "raw_pred_physical"), ("final_pred", "y_pred_normalized"),
                                  ("correction_weights", "correction_weights"), ("final_pred", "pred_raw")):
                    expected = torch.as_tensor(ref[col][cursor:cursor+size], device="cuda")
                    if col in ("pred_raw", "raw_pred_physical"):
                        expected = (expected-model.projection.target_mean)/model.projection.target_std
                    checks.append(compare(o[name], expected, a+"."+col))
            else:
                for name, col in (("raw_pred", "raw_pred_physical"), ("final_pred", "pred_raw")):
                    captured[col].append(array(o[name]*model.projection.target_std+model.projection.target_mean))
        c = outputs["C"]
        for key, field in (("hidden", "hidden"), ("prior_raw", "raw_pred"), ("prior_final", "final_pred")):
            checks.append(compare(c[key], outputs["A"][field], "C.A."+key))
        for key in ("innovation", "expected", "gain", "delta_raw", "delta_final"):
            captured[key].append(array(c[key]))
        for key, pred in alternatives(models["C"], c, fitted["gains"]):
            captured["cf_"+key].append(array(pred))
        cursor += size
    require(cursor == len(d), cursor)
    if split == "validation":
        from torch.utils.data import default_collate
        for j, date in enumerate(data["days"][split]):
            keys = [j*T+s-11 for s in PANEL_SLOTS]
            batch = default_collate([d[i] for i in keys])
            require(batch["sample_index"].tolist() == keys, (date, seed, "receiver keys"))
            panel = {}
            probes.append(dict(date=date, slots=list(PANEL_SLOTS), seed=seed,
                               checks=isolation(models, move_batch(batch, torch.device("cuda:0")), history=panel)))
            if history is not None:
                history[date, seed] = panel
    values = {k: np.concatenate(v) for k, v in captured.items()}
    if "E" in models and "E" not in refs:
        refs["E"] = values
    for a, ref in refs.items():
        values[a] = ref["pred_raw"]
        values[a+"_raw"] = ref["raw_pred_physical"]
    return values, checks, probes


@torch.inference_mode()
def audit(batch, f, folder):
    target = folder / "tables"
    target.mkdir()
    items = {a: batch["jobs"][a+"_"+f] for a in "ABC"}
    items["E"] = batch["controls"][f]
    data = batch["data"][f]
    run = TaskRun(items["A"]["config"], task=TASK, rate=RATE, output_root=OUT / "xuancheng26/training_results_3s")
    data_sha = train_data_sha256(run.data_root, RATE, run.task, data["days"]["train"])
    models, info, blockers = {}, {}, []
    for a, item in items.items():
        try:
            models[a], info[a] = restore(run, item, data_sha, a)
            info[a]["cost"]["replay_seconds"] = 0.
        except Exception as exc:
            if a != "E":
                raise
            blockers.append(repr(exc))
    require(digest(models["C"].prior_items()) == digest(models["A"].state_dict().items()), "frozen weights")
    require(not any(isinstance(m, torch.nn.Embedding) for m in models["B"].modules()), "B identity")
    evidence = {"train": validate_dataset(run.datasets["train"], data, "train")}
    fitted = fit(models["C"], run.datasets["train"], target)
    qc, probes, history = {}, [], {}
    weight = None
    for split in ("validation", "test"):
        panel = {}
        for seed, loader in iter_sampling_loaders(run.loaders[split]):
            print(f, split, seed, flush=True)
            d = loader.dataset
            key = split+str(seed)
            evidence[key] = validate_dataset(d, data, split)
            require(evidence[key]["truth"] == evidence[split+"42"]["truth"], "truth mismatch")
            refs = {}
            for a in models:
                try:
                    refs[a] = archive(OUT/items[a]["relative_path"], info[a], split, seed, d)
                except FileNotFoundError:
                    if a != "E":
                        raise
                    info[a].setdefault("replayed_missing", []).append(key)
            values, qc[key], records = replay(models, loader, refs, info, fitted, split, seed, data, history=history)
            probes.extend(records)
            values.update(x=d.x_raw[:, -1], prev=d.x_raw[:, -2], y=d.y_raw[:, 0], daytype=d.day_type)
            panel[seed] = values
        require(list(panel) == SEEDS, list(panel))
        if split == "validation":
            save_history(target, f, data["days"][split], history, blockers)
            history.clear()
        weight = summarize(target, f, split, panel, fitted, data, items["A"]["config"], weight)
        del panel
    write(target/"replay.json", qc)
    write(target/"isolation.json", probes)
    write(target/"data.json", evidence)
    write(target/"weights.json", info)
    return dict(tables=str(target), blockers=blockers, manifest={p.name: sha256_file(p) for p in target.iterdir()})
