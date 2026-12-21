"""Paired replay on one frequency, with gain selection sealed before test statistics."""
import csv
import io
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from MSTT.data.dataset import build_loader
from MSTT.data.history_scalar import Windows, W, N, SLOTS, UNITS
from MSTT.model.functional_routing import digest
from MSTT.observation_model import (
    DAYS, OUT, RATE, SEEDS, SPEC, SPLITS, legacy, protocol, read, receipt, require, write,
)
from MSTT.run_contract import assess_run, history_rows, sha256_file
from MSTT.time_calendar import attach
from MSTT.trainer import TaskRun, assert_model_checkpoint_matches, move_batch, predict, _day_type, time_features
from .statistics import fit, summarize


def restore(job, data):
    key, cfg = job["key"], job["config"]
    path = OUT/job["relative_path"]
    train, archive = (read(receipt(key, s)) for s in ("train", "archive"))
    sha = sha256_file(path/"best_checkpoint.pt")
    require(sha == train["best_sha256"] == archive["files"]["best_checkpoint.pt"][1]
            and archive["relative_path"] == job["relative_path"] and archive["cpu2_verified"], key)
    require(assess_run(path, run_id=path.name, epochs=100)["phase"] == "complete", path)
    saved = read(path/"resolved_config.json")
    protocol(saved)
    for k in ("experiment_id", "dataset_id", "run_id", "observation_mode", "scalar_target", "source_sha256",
              "schedule_sha256", "normalization_sha256"):
        require(saved[k] == cfg[k], (key, k))
    require(saved["task"] == job["task"] and saved["target_type"] == cfg["scalar_target"]["target_type"]
            and saved["output_channels"] == 1 and saved["observation_mode"] == "history_scalar"
            and saved["calendar_sha256"] == data["controls"]["A"]["calendar_sha256"], path)
    rows = history_rows(path)
    require([r["epoch"] for r in rows] == list(range(100)), key)
    for r in rows:
        values = [r[f"validation_seed_{seed}_mae"] for seed in SEEDS]
        require(r["train_batches"] == 347 and np.isfinite([*values, r["grad_norm_max"], r["train_loss"]]).all()
                and r["grad_norm_max"] > 0 and np.isclose(np.mean(values), r["selection_value"], rtol=0, atol=1e-12),
                (key, r["epoch"]))
    winner = min(rows, key=lambda r: r["selection_value"])
    last = torch.load(path/"last_checkpoint.pt", map_location="cpu", weights_only=False)
    require(last["epoch"] == 99 and last["best_epoch"] == winner["epoch"]
            and last["optimizer_state_dict"]["state"] and last["scheduler_state_dict"] and last["rng_state"]
            and len(last["history"]) == 100, key)
    ck = torch.load(path/"best_checkpoint.pt", map_location="cpu", weights_only=False)
    require(ck["config"]["run_id"] == path.name and ck["epoch"] == winner["epoch"]
            and ck["config"]["scalar_target"] == cfg["scalar_target"] and ck["graph_sha256"] == data["graph"]
            and ck["data_file_sha256"] == data["source_sha256"] and ck["task"] == job["task"], key)
    run = TaskRun(cfg, task=job["task"], rate=RATE, output_root=Path(cfg["output_root"]), splits=())
    require(list(run.graph_info["node_ids"]) == data["edges"], key)
    assert_model_checkpoint_matches(ck, run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    require(model.projection is None and hasattr(model.embedding, "mask_last_value"), key)
    steps = [read(path/f"scalar_step_{i}.json") for i in range(3)]
    names = dict(model.named_parameters())
    require(all(set(step) == names.keys() for step in steps) and all(p.requires_grad for p in names.values())
            and len(last["optimizer_state_dict"]["state"]) == len(names), key)
    evidence = {}
    for name, p in names.items():
        evidence[name] = {k: max(step[name][k] for step in steps) for k in ("postclip_grad", "update")}
        require(torch.isfinite(p).all().item(), name)
    for prefix in ("embedding.value_mlps.", "embedding.auxiliary_gate.", "embedding.node_embedding.",
                   "embedding.time_tables.tod", "embedding.time_tables.jointhour", "adaptive.",
                   "blocks.0.temporal.", "blocks.0.spatial.", "blocks.0.ffn.", "head."):
        require(any(k.startswith(prefix) and min(v.values()) > 0 for k, v in evidence.items()), (key, prefix))
    return run, model, dict(run_id=path.name, epoch=winner["epoch"], selection=winner["selection_value"],
                            sha256=sha, state_sha256=digest(model.state_dict().items()), parameters=model.parameter_count(),
                            gradients_and_updates=evidence, epochs=len(rows), batches=34700, recovery=train["recovery"],
                            config=saved, files=archive["files"], cpu2=archive["mount"])


def physical(run, model, batch):
    z = predict(model, batch, amp="none", device=run.device)
    return run.criterion.denormalize(z)[:, 0, :, 0]


def isolation(run, model, ds, i, date):
    slots = [11, 84, 117, 171, 212, 287]
    indices = [i*W+t-11 for t in slots]
    batch = move_batch(default_collate([ds[k] for k in indices]), run.device)
    ref = physical(run, model, batch)
    tod, dow = time_features(batch, 12)
    h = model._embed_shared(batch["x"], tod, dow, day_type=_day_type(model, batch))[:, -1]
    require(not h[..., :32].any() and all(h[..., l:r].abs().sum() > 0
            for l, r in ((32, 48), (48, 56), (56, 64), (64, 96))), "masked Value32 and identities")
    changes = {}
    for fields in (("x",), ("x_raw",), ("x", "x_raw")):
        alt = dict(batch)
        for field in fields:
            alt[field] = batch[field].clone()
            alt[field][:, -1] += torch.arange(1, 7, device=run.device)*11
            require(torch.all(alt[field][:, -1] != batch[field][:, -1]), field)
        diff = (physical(run, model, alt)-ref).abs()
        require(float(diff.max()) == 0, (date, ds.seed, fields, "current observation leakage"))
        changes["+".join(fields)] = dict(max_abs=float(diff.max()), changed_per_field=ref.numel()*6)
    alt, changed = dict(batch), {}
    for field in ("x", "x_raw"):
        alt[field] = batch[field].clone()
        hist = batch[field][:, :-1]
        alt[field][:, :-1] = hist.roll(1, 0)
        changed[field] = (alt[field][:, :-1] != hist).flatten(1).sum(1).tolist()
        require(min(changed[field]) > 0, field)
    truth = batch["x_raw"][:, -1, :, 0]
    if run.task.name == "History2U":
        truth = torch.as_tensor(ds.full[indices], device=run.device) - truth
    perturbed = physical(run, model, alt)
    response = (perturbed-ref).abs().double()
    return dict(date=date, seed=ds.seed, slots=slots, current=changes, historical_changes=changed,
                donor_slots=slots[-1:]+slots[:-1], response_mean=float(response.mean()),
                response_max=float(response.max()), original_mae=float((ref-truth).abs().double().mean()),
                permuted_mae=float((perturbed-truth).abs().double().mean()))


def replay(item, ds, split, seed):
    run, model, info = item
    path = OUT/run.run_dir.relative_to(OUT)
    archive = path/"predictions"/f"seed_{seed}"/(split+".npz")
    identity = read(archive.with_suffix(".identity.json"))
    expected = dict(split=split, seed=seed, run_id=path.name, checkpoint_sha256=info["sha256"],
                    dataset_id=run.config["dataset_id"], checkpoint_role="inflow", sample_count=len(ds),
                    target_type=run.task.target_type, units=UNITS)
    require(identity == expected and sha256_file(archive) == info["files"][str(archive.relative_to(path))][1], archive)
    target = ds.observed if run.task.name == "History2X" else ds.full-ds.observed
    with np.load(archive) as z:
        for k in ("day_index", "day_type", "target_slot", "window_start_slot", "dates"):
            require(np.array_equal(z[k], getattr(ds, k)), (archive, k))
        require(np.array_equal(z["nodes"], run.graph_info["node_ids"])
                and np.array_equal(z["sample_index"], np.arange(len(ds)))
                and np.array_equal(z["y_raw"], target[:, None, :, None]), archive)
        prediction = z["pred_raw"][:, 0, :, 0]
    pieces = []
    for batch in build_loader(ds, batch_size=32, shuffle=False, seed=42):
        pieces.append(physical(run, model, move_batch(batch, run.device)).cpu().numpy())
    difference = abs(prediction-np.concatenate(pieces))
    require(prediction.shape == target.shape and np.isfinite(prediction).all()
            and np.max(difference) < 1e-4, (archive, difference.max()))
    mae = float(abs(prediction.astype(float)-target).mean())
    metrics = read(path/f"{split}_sampling_metrics.json")["per_seed"][str(seed)]
    require(abs(mae-metrics["mae"]) < 1e-6 and metrics["sample_count"] == len(ds), archive)
    return prediction, dict(seed=seed, split=split, reload_max=float(difference.max()), n=target.size,
                            mae=mae, mean=float(prediction.mean(dtype=float)), negative=float((prediction < 0).mean()),
                            nonfinite=0, min=float(prediction.min()), max=float(prediction.max()))


def history_block(batch, f, split, date, seed, x, y):
    name = f"{f}/{split}_{date}_{seed}.npz"
    with np.load(io.BytesIO(legacy(name, batch["legacy_files"]))) as z:
        a, t, r, e = (z[k] for k in ("A", "E", "r", "e"))
    require(all(v.shape == (W, N) and np.isfinite(v).all() for v in (a, t, r, e))
            and np.max(abs(a.astype(float)+r-y)) < 1e-5, name)
    sigma = batch["data"][f]["scales"][1][0]
    q = x-e.astype(float)*sigma
    return dict(freq=f, split=split, date=date, seed=seed, X=x, Y=y, A=a, T=t, q=q)


def check_old(batch, f, split, panel):
    checks = []
    for kind in ("metrics", "expectation"):
        raw = legacy(f"{f}/{split}_{kind}.csv", batch["legacy_files"])
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
            key = row.get("model")
            if kind == "expectation":
                if (row["method"], row["feature"], row["records"]) != ("q", "inflow", "all"):
                    continue
                key = "q"
            elif key not in ("A", "E"):
                continue
            seed = int(row["seed"])
            require(row["freq"] == f and row["split"] == split, row)
            err = np.concatenate([b["T" if key == "E" else key].astype(float)-b["X" if key == "q" else "Y"]
                                  for b in panel if b["seed"] == seed])
            values = dict(mae=abs(err).mean(), rmse=np.sqrt(np.mean(err**2)), bias=err.mean())
            require(err.size == int(row["n"]) and all(abs(float(row[k])-v) < 1e-5 for k, v in values.items()), row)
            checks.append(dict(model=key, split=split, seed=seed, n=err.size,
                               max_metric_error=max(abs(float(row[k])-v) for k, v in values.items())))
    require(sorted((r["model"], r["seed"]) for r in checks) == [(k, s) for k in ("A", "E", "q") for s in SEEDS], f)
    return checks


@torch.inference_mode()
def audit(batch, f, folder):
    from MSTT.run_observation_model import files

    root = folder/"tables"
    root.mkdir()
    data = batch["data"][f]
    models = {a: restore(batch["jobs"][a+"_"+f], data) for a in "QU"}
    require(models["Q"][2]["state_sha256"] != models["U"][2]["state_sha256"], f)
    write(root/"weights.json", dict(controls=data["controls"], **{a: v[2] for a, v in models.items()}))
    run = models["Q"][0]
    qc, probes, old, counts = [], [], [], {}
    for split in SPLITS:
        if split == "test":
            require(read(root/"gains.json")["gains"] == gains, f)
        panel = []
        base = None
        for seed in SEEDS:
            print(f, split, seed, flush=True)
            ds = attach(Windows(run, split, seed), split)
            if base is None:
                base = ds.full
            require(np.array_equal(ds.full, base) and np.array_equal(ds.observed+(ds.full-ds.observed), ds.full),
                    (split, seed))
            predictions = {}
            for arm, item in models.items():
                predictions[arm], row = replay(item, ds, split, seed)
                qc.append(dict(arm=arm, **row))
                if split == "validation":
                    for i, date in enumerate(DAYS[split]):
                        probes.append(dict(arm=arm, **isolation(*item[:2], ds, i, date)))
            for i, date in enumerate(DAYS[split]):
                sl = slice(i*W, (i+1)*W)
                require(np.array_equal(ds.target_slot[sl], SLOTS) and np.all(ds.dates[sl] == date), date)
                block = history_block(batch, f, split, date, seed, ds.observed[sl], ds.full[sl])
                block.update(Q=predictions["Q"][sl], Uhat=predictions["U"][sl])
                panel.append(block)
                np.savez_compressed(root/f"{split}_{date}_{seed}.npz", **block, target_slot=SLOTS,
                                    edge_id=np.asarray(data["edges"]))
            del ds
        old.extend(check_old(batch, f, split, panel))
        if split == "validation":
            gains = fit(panel)
            write(root/"gains.json", dict(freq=f, gains=gains, rules=SPEC["rules"], sigma_X=data["scales"][1][0]))
            for a, item in models.items():
                mae = np.mean([r["mae"] for r in qc if r["arm"] == a])
                require(abs(mae-item[2]["selection"]) < 1e-6, (a, mae, item[2]["selection"]))
        summarize(panel, gains, root)
        counts[split] = len(panel)
    require(list(counts.values()) == [20, 25] and len(probes) == 40, counts)
    write(root/"qc.json", dict(blocks=counts, replay=qc, history=old, probes=probes, points_per_block=W*N,
                               X_plus_U_equals_Y=True, zero_retained=True, finite=True, identities_passed=True))
    return dict(tables=str(root), blocks=sum(counts.values()), qc=True, files=files(root))
