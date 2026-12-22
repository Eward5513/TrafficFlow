"""Frozen GPU replay. Each full window contributes once. No optimizer is constructed."""
from data_root import parse_canonical_run
from collections import defaultdict
import io
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from MSTT.afr_runtime import check_mount
from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
from MSTT.data.dataset import train_data_sha256
from MSTT.functional_routing import bits, dual, losses, panel
from MSTT.model.functional_routing import choose, digest
from MSTT.run_contract import history_rows
from MSTT.trainer import TaskRun, assert_model_checkpoint_matches, move_batch, predict_with_aux
from MSTT.utils.losses import conservation_objective
from data_root import xuancheng26_training_results_3s_root
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from reimplementation.common.utils.checkpoint import load_checkpoint
from .common import BASE, SPLITS, SEEDS, STATES, artifact, identity, implementation, read, require, write_marker
from .plan import inputs


def restore(job, signature):
    root = Path(job["run"])
    raw = read(root / "resolved_config.json")
    saved = with_legacy_defaults(raw)
    meta = read(root / "run_metadata.json")
    cfg = load_config(None)
    cfg.update({k: saved[k] for k in cfg if k in saved})
    restore_saved_model_fields(cfg, raw)
    cfg.update(run_id=job["run_id"], device="cuda:0", window_storage="ram", num_workers=0,
               validation_cache_gib=128, chunked_eval=True)
    historical = job["group"] == BASE
    if historical:
        require(signature["files"]["best_checkpoint.pt"] == job["expected_sha"], "Base SHA")
    run = TaskRun(cfg, task="AllSpC2All", rate="p5_p15", output_root=xuancheng26_training_results_3s_root()/"MSTT",
                  splits=("train", "validation", "test"))
    ck = load_checkpoint(root / "best_checkpoint.pt")
    check = dict(dataset_id=job["dataset"], run_id=job["run_id"], model_seed=42, train_sampling_seed=42,
                 evaluation_sampling_seeds=list(SEEDS), task="AllSpC2All", penetration="p5_p15", epochs=100,
                 physical_definition_version="independent_fcd_v1", input_normalization_mode="zscore",
                 normalization_sha256=run.package["state_normalization_sha256"],
                 experiment_id=parse_canonical_run(root)["experiment_id"], time_layout="tod_jointhour",
                 calendar_sha256=run.config["calendar_sha256"], schedule_sha256=run.config["schedule_sha256"],
                 definition_sha256=run.config["definition_sha256"], forecast_horizon=0, loss="mae_raw",
                 projection_raw_loss_weight=.5, projection_consistency_weight=0, projection_supervision="all",
                 channel_balance="none", conservation_mode="projected", checkpoint_selection="mean_validation_mae")
    for field, expected in check.items():
        require(saved.get(field) == expected == ck["config"].get(field), f"identity: {field}")
    require(tuple(run.channel_names) == STATES and run.run_dir == root, "channel or canonical path")
    if historical:
        baseline = read(Path(__file__).resolve().parents[2]/"MSTT/configs/time_decomposition/tod_jointhour.json")
        for key, value in baseline.items():
            if key not in ("device", "output_root", "window_storage"):
                require(saved.get(key) == value, f"Base_TimeE config mismatch: {key}")
    require(meta["split_manifest_sha256"] == run.package["split_manifest_sha256"], "split")
    require(ck["graph_sha256"] == run.graph_info["graph_sha256"], "graph/node order")
    require(ck["data_file_sha256"] == train_data_sha256(run.data_root, run.rate, run.task,
                                                       run.package["days"]["train"]), "training input identity")
    require(ck["normalization_sha256"] == run.package["state_normalization_sha256"], "target scaler")
    require(read(Path(run.config["sampling_root"]).parent / "all_sp_c_ready.json")["normalization_sha256"]
            == job["hashes"]["all_sp_c_normalization.json"], "input scaler")
    require(ck.get("selection_rule") == "best_by_inflow", "selection rule")
    if historical:
        require(run.model_config.functional_routing == "none" and run.model_config.ffn_hidden_dim == 176,
                "historical structure")
    else:
        require(run.model_config.functional_routing == job["name"], "AFR structure")
    history = history_rows(root)
    require([r["epoch"] for r in history] == list(range(100)), "100 continuous epochs")
    for r in history:
        require(np.isclose(r["selection_value"], r["val_inflow_mae"]) and np.isfinite(r["val_objective_loss"]),
                "validation history")
        if not historical:
            for key, metric in (("selection_value", "inflow_mae"), ("val_objective_loss", "objective_loss")):
                require(np.isclose(r[key], np.mean([r[f"validation_seed_{s}_{metric}"] for s in SEEDS])),
                        f"five seeds: {metric}")
    require(ck["epoch"] == min(history, key=lambda r: r["selection_value"])["epoch"], "inflow winner")
    model = run.build_model()
    assert_model_checkpoint_matches(ck, run.model_config.to_dict())
    if not historical:
        other = load_checkpoint(root / "best_by_loss_checkpoint.pt")
        require(other["epoch"] == min(history, key=lambda r: r["val_objective_loss"])["epoch"]
                and other.get("selection_rule") == "best_by_loss", "objective winner")
        assert_model_checkpoint_matches(other, run.model_config.to_dict())
        model.load_state_dict(other["model_state_dict"], strict=True)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    for split, ds in run.datasets.items():
        spec = job["samples"][split]
        require(ds.dates == [d for d in spec["dates"] for _ in range(277)]
                and np.array_equal(ds.target_slot, np.tile(np.arange(11, 288), len(spec["dates"])))
                and panel(ds) == [p["index"] for p in spec["panel"]], f"{split} window mismatch")
    return run, model, ck["epoch"]


def objective(run, out, y):
    return conservation_objective(run.criterion, {k: v[:, None] for k, v in out.items()}, y, run.config)[0]


def compare(a, b):
    diff = float((a.detach()-b.detach()).abs().max())
    require(torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"frozen comparison max error {diff}")
    return diff


def similarity(a, b):
    an, bn = float(a.norm()), float(b.norm())
    return dict(norm0=an, norm1=bn, distance=float((a-b).norm()),
                cosine=float(a.dot(b)/(an*bn)) if an and bn else None)


def mechanism(run, model, ds, i):
    batch = move_batch(default_collate([ds[i]]), run.device)
    row = dict(index=i, date=ds.dates[i], slot=int(ds.target_slot[i]))
    with torch.no_grad():
        inference = {k: v for k, v in batch.items() if k not in ("y", "y_raw")}
        actual = predict_with_aux(model, inference, amp="none", device=run.device)
    if not model.routed:
        return dict(**row, status="not_applicable", reason="single path"), None
    pair = dual(model, inference)
    require(pair.route.shape == (1, run.num_nodes), "road-window route shape")
    selected_history = pair.history(pair.hidden)
    for step in range(12):
        expected = choose(tuple(h[:, step] for h in pair.hidden), pair.route)
        require(torch.equal(selected_history[:, step], expected), "history route changed")
    for k, v in (("raw_pred", "raw"), ("final_pred", "final")):
        row[v + "_max_error"] = compare(actual[k][:, 0], pair.selected()[k])
    for k, (h, out) in enumerate(zip(pair.hidden, pair.outputs)):
        if hasattr(model.head, "linears"):
            rebuilt = model.head.linears[k](model.head.norm(h).transpose(1, 2).flatten(2))
        else:
            rebuilt = model.head(h)
        row[f"head_{k}_error"] = compare(rebuilt, out["raw_pred"])
        replay = model.projection.project_aligned(h[:, -1], rebuilt)
        row[f"projection_{k}_error"] = compare(replay["final_pred"], out["final_pred"])
    loss = losses(run, pair, batch)[0]
    for k in range(2):
        row[f"objective_{k}_error"] = compare(loss[..., k].mean(), objective(run, pair.outputs[k], batch["y_raw"]))
    selected = choose(loss.unbind(-1), pair.route)
    row["actual_loss"] = float(selected.detach().mean())
    row["candidate_difference"] = float((pair.outputs[0]["final_pred"] - pair.outputs[1]["final_pred"])
                                         .detach().mul(run.criterion.std).abs().mean())
    if pair.shared_hidden is not None:
        h = pair.shared_hidden
        ablated = model.projection(h, model.head(h))
        row["shared_only_loss"] = float(objective(run, ablated, batch["y_raw"]).detach())
        row["ablation_delta"] = row["shared_only_loss"] - row["actual_loss"]
    spatial = model.blocks[0].spatial
    groups = {"spatial": [spatial.qkv.weight, spatial.out_proj.weight], "projection": list(model.projection.parameters())}
    gradients = defaultdict(list)
    for k in range(2):
        mask = pair.route == k
        n = int(mask.sum())
        row[f"support_{k}"] = n
        if not n:
            row[f"class_{k}"] = "insufficient_support"
            continue
        for j in range(2):
            row[f"class{k}_choose{j}"] = float(loss[..., j][mask].detach().mean())
        if pair.logits is not None:
            for name, params in groups.items():
                g = torch.autograd.grad(selected[mask].mean(), params, retain_graph=True)
                gradients[name].append(torch.cat([t.flatten() for t in g]))
    for name, values in gradients.items():
        if len(values) == 2:
            row.update({name+"_"+k: v for k, v in similarity(*values).items()})
        else:
            row[name] = "insufficient_support"
    return row, loss.detach().cpu().numpy()


def fit(values):
    boundaries = np.unique(np.quantile(values, [.25, .5, .75]))
    return dict(edges=boundaries.tolist(), support=np.bincount(np.searchsorted(boundaries, values.ravel()),
                                                             minlength=len(boundaries)+1).tolist())


def panels(run, model):
    rows, gaps, bins = [], [], {}
    train = run.datasets["train"]
    for name, c in (("observed_inflow", 0), ("speed", 4), ("count", 5)):
        bins[name] = fit(train.x_raw[:, -1, :, c])
    for split, ds in run.datasets.items():
        for i in panel(ds):
            row, gap = mechanism(run, model, ds, i)
            rows.append(dict(split=split, seed=42, **row))
            if gap is not None and split == "train":
                gaps.append(gap)
    if gaps:
        values = np.concatenate(gaps)
        bins["loss_gap"] = fit(np.abs(values[..., 0]-values[..., 1]))
        bins["good_cutoff"] = float(np.median(values))
        experts = model.head.linears if hasattr(model.head, "linears") else model.blocks[0].ffn.experts
        vectors = [torch.cat([p.detach().flatten() for p in m.parameters()]) for m in experts]
        rows.append(dict(split="parameters", **similarity(*vectors)))
    return rows, bins


@torch.no_grad()
def replay(run, model, incoming):
    batch = move_batch(incoming, run.device)
    result = {}
    if model.routed:
        pair = dual(model, batch)
        result.update(route=pair.route.byte(), loss=losses(run, pair, batch)[0], fixed=batch["fixed_route_ids"])
        if pair.logits is not None:
            result["logits"] = pair.logits
        outputs = pair.outputs
    else:
        single = predict_with_aux(model, batch, amp="none", device=run.device)
        outputs = [{k: v[:, 0] for k, v in single.items()}]
    for name in ("final", "raw"):
        result[name] = torch.stack([run.criterion.denormalize(o[name+"_pred"]) for o in outputs], 2)
        require(torch.isfinite(result[name]).all(), "non-finite prediction")
    result.update(y=batch["y_raw"][:, 0], x=batch["x_raw"][:, -1, :, [0, 4, 5]],
                  index=batch["sample_index"], slot=batch["target_slot"], daytype=batch["day_type"])
    return {k: v.cpu().numpy() for k, v in result.items()}


def store(folder, split, seed, parts, stats):
    start = time.monotonic()
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    first, end = int(arrays["index"][0]), int(arrays["index"][-1])+1
    require(np.array_equal(arrays["index"], np.arange(first, end)), "shard sequence")
    path = folder / f"{split}_{seed}_{first:05d}.npz"
    check_mount(path)
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    require(buffer.tell() <= 256 << 20, "oversize candidate shard")
    ready = time.monotonic()
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(buffer.getbuffer())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    stats["serialize_seconds"] += ready-start
    stats["write_seconds"] += time.monotonic()-ready
    stats["bytes"] += buffer.tell()
    return artifact(path, folder, split=split, seed=seed, first=first, end=end, rows=end-first,
                    arrays={k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()})


def audit_run(job, folder):
    source = implementation("audit")
    check_mount(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig = identity(job)
    stats = dict(serialize_seconds=0., write_seconds=0., bytes=0)
    artifacts = []
    start = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        run, model, epoch = restore(job, sig)
        stats["load_seconds"] = time.monotonic()-start
        before = digest(model.named_parameters())
        rows, bins = panels(run, model)
        stats["panel_seconds"] = time.monotonic()-start-stats["load_seconds"]
        del run.loaders["train"], run.datasets["train"]
        for split in SPLITS:
            if split == "test":
                run.validation_cache.clear()
            for seed, loader in iter_sampling_loaders(run.loaders[split]):
                parts, count = [], 0
                for incoming in loader:
                    part = replay(run, model, incoming)
                    if count == 0 and model.routed:
                        expected = bits(run.graph_info["node_ids"], loader.dataset.dates[0], part["slot"][0])
                        require(np.array_equal(part["fixed"][0], expected), "route identity")
                    parts.append(part)
                    count += len(part["index"])
                    if len(parts) == 8 or count == len(loader.dataset):
                        artifacts.append(store(folder, split, seed, parts, stats))
                        parts = []
                require(count == job["samples"][split]["count"] and not parts, "coverage")
                del loader
        require(before == digest(model.named_parameters()) and all(p.grad is None for p in model.parameters()),
                "audit changed model or gradients")
        require(inputs(job["dataset"])["data_sha"] == job["data_sha"], "data changed during audit")
        require(identity(job) == sig, "run changed during audit")
        stats.update(seconds=time.monotonic()-start, cache=run.validation_cache.stats)
        inventory = [dict(name=n, count=p.numel(), shape=list(p.shape)) for n, p in model.named_parameters()]
        write_marker(folder / "audit.json", "audit", source, identity=sig, artifacts=artifacts,
                     panels=rows, bins=bins, costs=stats, selected_epoch=epoch+1, warmup=epoch < 5 and model.routed,
                     frozen_sha=before, nodes=run.graph_info["node_ids"], parameters=model.parameter_count(),
                     inventory=inventory)
