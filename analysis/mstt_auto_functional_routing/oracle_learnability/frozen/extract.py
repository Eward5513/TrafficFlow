"""One CPU forward per road window. The classifier input is a router pre-hook, never a branch output."""
from data_root import parse_canonical_run
from datetime import datetime
import hashlib
import time
from zipfile import BadZipFile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import psutil
import torch

from data_root import xuancheng26_training_3s_root
from MSTT.config import restore_saved_model_fields, task_spec
from MSTT.data.dataset import input_scaler, target_scaler, validate_state_package
from MSTT.data.graph import load_r_graph
from MSTT.functional_routing import bits, dual, losses, winners
from MSTT.model.functional_routing import digest as parameter_digest
from MSTT.model.mstt import MSTT
from MSTT.trainer import assert_model_checkpoint_matches, model_config
from MSTT.utils.losses import RawScaleLoss
from reimplementation.common.utils.checkpoint import load_checkpoint

from ..evidence import history_dir, verify
from ..protocol import CHANNELS, N, SEEDS, SIZE, STATES, W, digest, read, require, sha, write
from ..samples import array_sha, evaluate, near, read_seed, replay, winner
from .inventory import SCHEMA, SHARD, day_dir, file_stamp, input_paths, stamp
from .store import (PROTOCOL, arrays, checked, layout, progress, quarantine, ref, same_identity,
                    seal, stopped, tag, unseal)

METRICS = {"raw_mae": "raw_mae", "overall_mae": "final_mae", "objective": "objective",
           **{k+"_mae": "final_"+k+"_mae" for k in STATES}}


def restore(source, info):
    run, job = Path(source["local_run"]), source["job"]
    raw = read(run/"resolved_config.json")
    cfg = raw.copy()
    restore_saved_model_fields(cfg, raw)
    root = history_dir(job, 42)
    graph_root = xuancheng26_training_3s_root()/"graph"
    checkpoint = run/"best_checkpoint.pt"
    ck = load_checkpoint(checkpoint, map_location="cpu")
    require(ck["epoch"]+1 == source["selected_epoch"] and ck["selection_rule"] == "best_by_inflow", checkpoint)
    history = read(run/"training_history.json")
    require([r["epoch"] for r in history] == list(range(100)) and
            all(np.isclose(r["selection_value"], np.mean([r[f"validation_seed_{s}_inflow_mae"] for s in SEEDS]))
                for r in history) and min(history, key=lambda r: r["selection_value"])["epoch"] == ck["epoch"],
            "original validation selection")
    task = task_spec("AllSpC2All")
    require(tuple(task.output_channels) == STATES and tuple(task.input_channels) == CHANNELS, "channel order")
    for k, v in dict(run_id=job["run_id"], dataset_id=job["dataset"], experiment_id=parse_canonical_run(run)["experiment_id"],
                     task=task.name, model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS),
                     input_normalization_mode="zscore", calendar_sha256=info["hashes"]["calendar.csv"],
                     normalization_sha256=job["hashes"]["state_normalization.json"], functional_routing=job["name"],
                     physical_definition_version="independent_fcd_v1", projection_raw_loss_weight=.5,
                     channel_balance="none", loss="mae_raw", checkpoint_selection="mean_validation_mae",
                     penetration="p5_p15", conservation_mode="projected", projection_supervision="all",
                     projection_consistency_weight=0, schedule_sha256=job["config"]["schedule_sha256"],
                     definition_sha256=job["config"]["definition_sha256"],
                     time_layout="tod_jointhour", forecast_horizon=0, input_window=12).items():
        require(cfg[k] == ck["config"][k] == v, f"{checkpoint} {k}")
    cfg.update(device="cpu", num_workers=0, data_root=str(root), sampling_root=str(root.parents[2]),
               graph_path=str(graph_root/"r_graph.npz"), r_nodes=str(graph_root/"r_nodes.csv"))
    package = validate_state_package(root, num_nodes=N, n_his=12)
    require(package["days"] == {s: spec["dates"] for s, spec in job["samples"].items()} and
            package["sample_counts"] == {s: spec["count"] for s, spec in job["samples"].items()}, "calendar split")
    require(read(run/"run_metadata.json")["split_manifest_sha256"] == package["split_manifest_sha256"] and
            all(info["daytypes"][d] in (0, 1) for dates in package["days"].values() for d in dates), "date identity")
    require(ck["normalization_sha256"] == package["state_normalization_sha256"], "target scaler")
    for p in input_paths(job):
        if p.name in job["hashes"]:
            require(sha(p) == job["hashes"][p.name], p)
    scaler = read(root/"state_normalization.json")
    require(scaler["dataset_id"] == job["dataset"] and scaler["fit_sampling_seed"] == 42 and
            scaler["target_source_sha256"] == job["hashes"]["target_normalization.json"] and
            read(root.parents[3]/"all_sp_c_ready.json")["normalization_sha256"] ==
            job["hashes"]["all_sp_c_normalization.json"], "scaler identity")
    graph, graph_info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                                     window_node_mapping=root/"node_mapping.csv", expected_nodes=N,
                                     direction=cfg["spatial_direction"])
    require(graph_info["node_ids"] == info["nodes"] and ck["graph_sha256"] == graph_info["graph_sha256"], "graph")
    mean, std = target_scaler(root, task)
    mc = model_config(cfg, task)
    assert_model_checkpoint_matches(ck, mc.to_dict())
    model = MSTT(mc, graph, target_mean=mean, target_std=std).cpu()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.requires_grad_(False).eval()
    require(parameter_digest(model.named_parameters()) == source["frozen_sha"], "frozen parameters")
    return SimpleNamespace(model=model, criterion=RawScaleLoss(mean, std), cfg=cfg,
                           scaler_sha=digest({k: scaler[k] for k in ("input", "target", "definition_sha256")}),
                           scaler=input_scaler(root, "p5_p15", task), target=(mean, std),
                           train_sha=ck["data_file_sha256"])


def windows(ctx, job, block, info):
    directory = day_dir(job, block)
    meta = read(directory/"day_identity.json")
    day = block["date"]
    for k, value in dict(date=day, dataset_id=job["dataset"], split=block["split"],
                         observation_key="p5_p15", sampling_seed=block["seed"], scaler_sha256=ctx.scaler_sha,
                         schedule_sha256=ctx.cfg["schedule_sha256"], definition_sha256=ctx.cfg["definition_sha256"],
                         physical_definition_version="independent_fcd_v1",
                         node_order_sha256=job["hashes"]["node_mapping.csv"]).items():
        require(meta[k] == value, f"{directory} {k}")
    with np.load(directory/"all_sp_c.npz") as a, np.load(directory/"all.npz") as b:
        require(tuple(a["channels"].tolist()) == CHANNELS, "observed channels")
        raw, x, y = a["x_raw"], a["x"], b["y_raw"]
        require(x.shape == raw.shape == (W, 12, N, 6) and y.shape == (W, 1, N, 4)
                and all(v.dtype == np.float32 and np.isfinite(v).all() for v in (x, raw, y)), directory)
        for z, orig, (mu, std) in ((x, raw, ctx.scaler), (b["y"], y, ctx.target)):
            for pos in range(0, W, 16):
                sl = slice(pos, pos+16)
                require(np.allclose(z[sl]*std+mu, orig[sl], atol=1e-3, rtol=0), f"scaler {directory}")
        batch = {}
        weekday = datetime.strptime(day, "%Y_%m_%d").weekday()
        for k, values in dict(target_slot=np.arange(11, 288), window_start_slot=np.arange(W),
                              day_index=np.full(W, weekday)).items():
            require(np.array_equal(a[k], b[k]) and np.array_equal(a[k].reshape(-1), values), f"{directory} {k}")
            batch[k] = torch.from_numpy(values)
    fixed = np.stack([bits(info["nodes"], day, slot) for slot in range(11, 288)])
    batch.update(x=torch.from_numpy(x), day_type=torch.full((W,), info["daytypes"][day], dtype=torch.long),
                 fixed_route_ids=torch.from_numpy(fixed))
    return batch, y, raw[:, -1][:, :, [0, 4, 5]]


@torch.inference_mode()
def forward(ctx, batch, y, observed, update, step):
    model = ctx.model
    captured, normalized = [], []
    layer = model.blocks[0].ffn_norm if ctx.cfg["functional_routing"] == "ffn_competition" else model.head.norm
    pre = model.router.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    check = layer.register_forward_hook(lambda module, args, output: normalized.append(output.mean(1)))
    chunks = []
    try:
        for i in range(0, W, step):
            inputs = {k: v[i:i+step] for k, v in batch.items()}
            pair = dual(model, inputs)
            n = len(inputs["x"])
            require(len(captured) == 1 and captured[0].shape == (n, N, 96) and
                    captured[0].dtype == torch.float32, "router input")
            mean96 = captured.pop()
            if i == 0:
                require(len(normalized) == 1 and torch.equal(normalized.pop(), mean96), "router mean mismatch")
                check.remove()
            target = torch.from_numpy(y[i:i+step])
            loss = losses(ctx, pair, {"y_raw": target})[0]
            fixed = inputs["fixed_route_ids"]
            production, tied = winners(loss, fixed)
            fields = dict(mean96=mean96, fixed=fixed, route=pair.route.byte(), logits=pair.logits,
                          loss=loss, production=production.byte(), task_near=tied)
            for name in ("raw", "final"):
                fields[name] = torch.stack([ctx.criterion.denormalize(v[name+"_pred"]) for v in pair.outputs], 2)
            chunks.append({k: v.numpy().reshape(n*N, *v.shape[2:]) for k, v in fields.items()})
            if i//16 != (i+n)//16 or i+n == W:
                update(i+n)
    finally:
        pre.remove()
        check.remove()
    x = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    x.update(y=y.reshape(SIZE, 4), x=observed.reshape(SIZE, 3))
    err = np.abs(x["final"][:, :, 0].astype(float)-x["y"][:, :1])
    x.update(error=err, delta=err[:, 1]-err[:, 0], inflow=winner(err, x["fixed"]),
             exact=winner(x["loss"], x["fixed"]), inflow_tie=err[:, 0] == err[:, 1],
             inflow_near=near(err), task_tie=x["loss"][:, 0] == x["loss"][:, 1])
    require(np.array_equal(x["task_near"], near(x["loss"])) and
            np.array_equal(x["production"], np.where(x["task_near"], x["fixed"], x["exact"])) and
            np.array_equal(x["route"], x["logits"].argmax(1)), "label QC")
    return x


def compare(x, old, historical):
    result, issues = {}, []
    for field in ("y", "x", "fixed"):
        count = int(np.count_nonzero(x[field] != old[field]))
        result[field+"_mismatches"] = count
        if count:
            issues.append(field+" identity")
    if issues:
        return dict(result, issues=issues)
    for field in ("final", "raw", "loss", "logits"):
        diff = np.abs(x[field].astype(float)-old[field])
        result[field+"_max"] = float(diff.max())
        outside = diff > SCHEMA["point_atol"]+SCHEMA["point_rtol"]*np.abs(old[field])
        result[field+"_outside"] = int(outside.sum())
        if outside.any():
            issues.append(field)
    flips = x["route"] != old["route"]
    margin = np.abs(np.diff(old["logits"].astype(float), axis=1)).ravel()
    allowed = np.abs(x["logits"].astype(float)-old["logits"]).sum(1)+1e-6
    ties = near(old["loss"])
    exact = winner(old["loss"], old["fixed"])
    changes = x["production"] != np.where(ties, old["fixed"], exact)
    boundary = np.abs(np.diff(old["loss"].astype(float), axis=1)).ravel()
    perturbation = np.abs(x["loss"].astype(float)-old["loss"]).sum(1)
    ambiguous = ties | x["task_near"] | (boundary <= perturbation+1e-6*(1+np.abs(old["loss"]).max(1)))
    result.update(route_flips=int(flips.sum()), margin_flips=int((flips & (margin <= allowed)).sum()),
                  max_flipped_margin=float(margin[flips].max(initial=0)), production_flips=int(changes.sum()),
                  near_flips=int((changes & (ties | x["task_near"])).sum()),
                  exact_flips=int((x["exact"] != exact).sum()), near_mask_changes=int((x["task_near"] != ties).sum()))
    if (flips & (margin > allowed)).any() or (changes & ~ambiguous).any():
        issues.append("discrete boundary")
    # Never replace the deployed decision with the historical route to pass QC.
    for label, block, route in (("gpu", old, old["route"]), ("cpu_same_route", x, old["route"]),
                                ("cpu", x, x["route"])):
        metrics = evaluate(block, route)
        for field, column in METRICS.items():
            value = float(metrics[field])
            result[label+"_"+field] = value
            result[label+"_"+field+"_historical_diff"] = value-float(historical[column])
            if not np.isclose(value, float(historical[column]), atol=SCHEMA["metric_atol"], rtol=SCHEMA["metric_rtol"]):
                issues.append(label+"_"+field)
    for label, block in (("cpu", x), ("gpu", old)):
        err = np.abs(block["final"][:, :, 0].astype(float)-block["y"][:, :1])
        change = (err[:, 1]-err[:, 0])*(x["route"].astype(float)-old["route"])
        for name, values in (("force0", err[:, 0]), ("force1", err[:, 1]), ("oracle", err.min(1)),
                             ("fixed_bit", err[np.arange(SIZE), block["fixed"]])):
            result[f"{label}_{name}_mae"] = float(values.mean())
        result[label+"_flip_cost_mae"] = float(change.mean())
        result[label+"_flip_abs_cost_sum"] = float(np.abs(change).sum())
        result[label+"_flip_abs_cost_max"] = float(np.abs(change).max())
    result.update(deployment_mae_diff=result["cpu_inflow_mae"]-result["gpu_inflow_mae"],
                  same_route_mae_diff=result["cpu_same_route_inflow_mae"]-result["gpu_inflow_mae"],
                  cpu_max_flipped_margin=float(np.abs(np.diff(x["logits"][flips].astype(float), axis=1)).max(initial=0)))
    require(np.isclose(result["deployment_mae_diff"], result["same_route_mae_diff"]+result["cpu_flip_cost_mae"],
                       rtol=1e-10, atol=1e-10), "deployment difference decomposition")
    return dict(result, issues=issues)


def compare_seeds(ready, item, attempt):
    rows = []
    for row in item["metrics"]:
        split, seed = row["split"], int(row["seed"])
        days = [b for b in ready if b["split"] == split and b["seed"] == seed]
        require(len(days)*SIZE == int(row["support"]), "seed support")
        issues, values = [], {}
        for key in days[0]["qc"]:
            if key.endswith(("_mae", "_mae_diff")):
                values[key] = float(np.mean([b["qc"][key] for b in days]))
        values["route_flips"] = sum(b["qc"]["route_flips"] for b in days)
        for label in ("gpu", "cpu_same_route", "cpu"):
            for field, column in METRICS.items():
                key = label+"_"+field
                value = float(np.mean([b["qc"][key] for b in days]))
                values[key] = value
                values[key+"_diff"] = value-float(row[column])
                if not np.isclose(value, float(row[column]), atol=SCHEMA["metric_atol"], rtol=SCHEMA["metric_rtol"]):
                    issues.append(key)
        rows.append(dict(split=split, seed=seed, issues=issues, **values))
    for label in ("gpu", "cpu"):
        # Diagnostic fixed experts are calibrated independently, on validation only.
        fixed = min((0, 1), key=lambda k: sum(r[f"{label}_force{k}_mae"] for r in rows
                                              if r["split"] == "validation"))
        for r in rows:
            r[label+"_fixed_id"] = fixed
            r[label+"_fixed_mae"] = r[f"{label}_force{fixed}_mae"]
    write(attempt/"seed_replay.json", rows)
    require(len(rows) == 10 and not any(r["issues"] for r in rows), "seed replay")
    return rows


def source_files(job, block):
    directory = day_dir(job, block)
    result = {}
    for name in ("all_sp_c.npz", "all.npz", "day_identity.json"):
        path = directory/name
        before = file_stamp(path)
        result[name] = dict(ref(path), stamp=before)
        require(file_stamp(path) == before, f"source changed during hashing {path}")
    return result


def check_inputs(job, block, files):
    directory = day_dir(job, block)
    require(set(files) == {"all_sp_c.npz", "all.npz", "day_identity.json"}, "source inventory")
    for name, item in files.items():
        path = directory/name
        require(path.is_file(), f"missing source {path}")
        same_identity(item, dict(path=str(path), stamp=file_stamp(path)))


def verify_train(req, job, index, expected):
    entries = {}
    for b in index:
        if b["split"] != "train":
            continue
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase="train_sha", **b, hashed_days=len(entries), completed_days=0, windows=0)
        entries[tag(b)] = source_files(job, b)
    h = hashlib.sha256()
    for kind in ("all_sp_c", "all"):
        for b in index:
            if b["split"] == "train":
                h.update(f"{kind}/{b['date']}:".encode())
                h.update(entries[tag(b)][kind+".npz"]["sha256"].encode())
    write(Path(req["attempt"])/"train_inputs.json", dict(checkpoint_sha=expected, computed_sha=h.hexdigest(),
                                                         files=entries))
    require(h.hexdigest() == expected, "train window hash differs from historical checkpoint")
    require(stamp(req["item"]) == req["stamp"], "source changed before first forward")
    return entries


def cached(req, folder, job, block, train):
    marker = folder/(tag(block)+".json")
    if not marker.exists():
        return None
    try:
        saved = unseal(marker, dict(signature=req["signature"], **block))
        if block["split"] == "train":
            same_identity(saved, dict(inputs=train[tag(block)]))
        else:
            require(saved["qc"]["issues"] == [], "unverified replay")
        require(saved["daytype"] == req["info"]["daytypes"][block["date"]], marker)
        path = checked(saved["file"])
        require(path == folder/(tag(block)+"_"+saved["generation"]+".npz") and
                saved["file"]["arrays"] == SHARD, marker)
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == set(SHARD), marker)
            for name, schema in SHARD.items():
                a = z[name]
                require([list(a.shape), str(a.dtype)] == schema, f"{marker} {name}")
                if name in ("x", "y"):
                    require(array_sha(a) == saved["observed_sha" if name == "x" else "target_sha"], marker)
    except (FileNotFoundError, KeyError, ValueError, TypeError, BadZipFile, EOFError) as exc:
        quarantine(marker, Path(req["attempt"]), exc)
        return None
    check_inputs(job, block, saved["inputs"])
    return saved


def extract(req, folder):
    item, info = req["item"], req["info"]
    source = verify(item, info)
    job = source["job"]
    ctx = restore(source, info)
    require(job["name"] == {"C": "ffn_competition", "E": "head_competition"}[job["group"]], job["key"])
    index = list(layout(job))
    train = verify_train(req, job, index, ctx.train_sha)
    source_lock = folder.parent/"source.json"
    identity = dict(key=req["key"], stamp=req["stamp"], train_sha=ctx.train_sha, job=digest(job))
    if source_lock.exists():
        unseal(source_lock, identity)
    else:
        require(all(p.is_file() for p in input_paths(job)), "incomplete source windows")
        seal(source_lock, identity)
    gate = next(b for b in index if b["split"] == "validation" and b["seed"] == 42)
    order = [gate]+[b for b in index if b != gate]
    attempt = Path(req["attempt"])
    process = psutil.Process()
    completed = {}
    old_key = None
    started = time.monotonic()
    forwarded = 0
    for block in order:
        if stopped(req):
            raise InterruptedError("STOP")
        name = tag(block)
        phase = "first_validation_day" if block == gate else "extract"

        def update(done=0):
            elapsed = time.monotonic()-started
            values = dict(**block, phase=phase, completed_days=len(completed), total_days=len(index),
                          windows=len(completed)*W, total_windows=len(index)*W, current_windows=done,
                          forward_batch=req["schema"]["forward_batch"], elapsed_seconds=elapsed,
                          windows_per_second=(forwarded+done)/elapsed, rss=process.memory_info().rss,
                          threads=process.num_threads())
            progress(req, **values)
            return values

        update()
        saved = cached(req, folder, job, block, train)
        if saved is None:
            split, seed = block["split"], block["seed"]
            if split != "train" and old_key != (split, seed):
                parts = [p for p in source["artifacts"] if p["split"] == split and p["seed"] == seed]
                days = job["samples"][split]["dates"]
                old = read_seed(Path(item["audit"]), parts, days, info, job["group"])
                replay(old, item, split, seed, days)
                old_key = split, seed
            inputs = train[name] if split == "train" else source_files(job, block)
            check_inputs(job, block, inputs)
            batch, y, observed = windows(ctx, job, block, info)
            check_inputs(job, block, inputs)
            x = forward(ctx, batch, y, observed, update, req["schema"]["forward_batch"])
            qc = {}
            if split != "train":
                sl = slice(block["first"]*N, block["end"]*N)
                record, = [r for r in item["daily"] if r["date"] == block["date"] and int(r["seed"]) == seed]
                qc = compare(x, {k: v[sl] for k, v in old.items()}, record)
                if qc["issues"]:
                    write(attempt/"replay_failure.json", dict(**update(W), qc=qc))
                    raise ValueError(f"{name} replay {qc['issues']}, see {attempt}/replay_failure.json")
            generation = uuid4().hex
            dest = folder/(name+"_"+generation+".npz")
            check_inputs(job, block, inputs)
            saved = dict(**block, signature=req["signature"], generation=generation, file=arrays(dest, x),
                         inputs=inputs, qc=qc, target_sha=array_sha(x["y"]), observed_sha=array_sha(x["x"]),
                         daytype=info["daytypes"][block["date"]])
            require(saved["file"]["arrays"] == SHARD, "feature shard schema")
            check_inputs(job, block, inputs)
            seal(folder/(name+".json"), saved)
            forwarded += W
            del x, batch, y, observed
        completed[name] = saved
        performance = update()
        if block == gate:
            write(attempt/"first_validation_day.json", dict(**performance, reused=not forwarded, qc=saved["qc"]))
            print("first validation day passed", performance, flush=True)
    ready = [completed[tag(b)] for b in index]
    for day in {b["date"] for b in ready}:
        require(len({b["target_sha"] for b in ready if b["date"] == day}) == 1, day)
    require(parameter_digest(ctx.model.named_parameters()) == source["frozen_sha"] and
            all(p.grad is None and not p.requires_grad for p in ctx.model.parameters()), "model changed")
    require(verify(item, info) == source and stamp(item) == req["stamp"], "source changed")
    dataset = dict(protocol=PROTOCOL, key=req["key"], source=source, nodes=info["nodes"], states=STATES,
                   signature=req["signature"], schema=req["schema"], train_sha=ctx.train_sha, blocks=ready,
                   first_block=tag(gate), seed_replay=compare_seeds(ready, item, attempt),
                   capture="ffn_norm(s)" if job["group"] == "C" else "head.norm(h)")
    train_view = dict(signature=req["signature"], blocks=[b for b in ready if b["split"] != "test"])
    generation = folder/"generations"/req["generation"]
    write(generation/"fit_view.json", dict(dataset_sha=digest(dataset), **train_view))
    write(generation/"dataset_manifest.json", dict(dataset=dataset, sha256=digest(dataset)))
    return generation
