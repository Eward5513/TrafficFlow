"""STAEformer direct H1. Native four-state patience, separate inflow checkpoint and final replay."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from experiment_archive import identifier, read, record, require, sha
import experiment_index as idx
from reimplementation.common.data.r_only_npz_dataset import build_dataloader, invert_target
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from reimplementation.common.evaluation import compute_raw_metrics
from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics
from reimplementation.common.utils.atomic_io import atomic_write_npz
from reimplementation.common.utils.checkpoint import load_checkpoint, save_checkpoint
from reimplementation.common.utils.reproducibility import seed_everything
from . import h1_data as h1
from .data import assemble_history_and_indices
from .engine import build_model, build_optimizer, build_scheduler, model_kwargs_from_payload, parameter_sha256
from .h1_data import COUNTS, NATIVE, PRIMARY, SEEDS, digest, fields, pin
from .losses import HuberRawLoss

METRICS = {PRIMARY: "inflow_mae", NATIVE: "mae"}
AXES = ("date", "sample_index", "input_row", "window_start_slot", "history_end_slot", "target_slot",
        "forecast_target_slot", "day_index", "day_type")


def loaders(cfg, info, qc, split):
    dataset = h1.PublishedH1(cfg, info, qc, split, Path(cfg["data_root"]))
    loader = build_dataloader(dataset, batch_size=cfg["batch_size"], shuffle=split == "train",
                              num_workers=cfg["num_workers"], seed=cfg["seed"])
    if split == "train":
        require(dataset.seed == 42, dataset.data_root)
        return loader
    panel = dict(iter_sampling_loaders(loader))
    require(list(panel) == SEEDS and all(ld.dataset.seed == seed and ld.dataset.split == split
            and len(ld.dataset) == COUNTS[split] for seed, ld in panel.items()), split)
    return panel


def assemble(batch, cfg):
    # Check the real H1 target here. The reconstruction adapter only assembles the 12 input slots.
    start, end, target = batch["window_start_slot"], batch["history_end_slot"], batch["target_slot"]
    require(torch.equal(start+11, end) and torch.equal(end+1, target) and int(target.max()) < 288, "H1 axis")
    payload = assemble_history_and_indices(
        batch["x"], window_start_slot=start, day_index=batch["day_index"], n_his=cfg["in_steps"],
        input_dim=cfg["input_dim"], tod_embedding_dim=cfg["tod_embedding_dim"],
        dow_embedding_dim=cfg["dow_embedding_dim"], day_of_week_source=cfg["day_of_week_source"])
    require(torch.equal(payload["time_of_day_index"], start[:, None]+torch.arange(12))
            and torch.equal(payload["day_of_week_index"], batch["day_index"][:, None].expand(-1, 12))
            and payload["history"].shape[1:] == (12, 1406, 8), "history encoding")
    return payload


def first_step(run, ds, batch, payload, pred, loss, init, model):
    records, raw = [], []
    for n, i in enumerate(batch["sample_index"].tolist()):
        d, s = divmod(i, 276)
        row = ds.rows[d]
        require(row["seed"] == 42 and row["split"] == "train" and row["date"] == ds.date[i], row)
        raw.append(ds.partial[d][1][s:s+12].numpy())
        records.append(dict(date=row["date"], source=row["source"], index=row["index"], labels=row["targets"],
                            sample_index=i, input_row=s, history=payload["time_of_day_index"][n].tolist(),
                            day_index=int(ds.day_index[i]), target_slot=int(batch["target_slot"][n])))
    x, y, truth = (batch[k].numpy() for k in ("x", "y", "y_raw"))
    mean, std = np.asarray(ds.info["input_scaler"], dtype=np.float32)
    require(np.array_equal((np.stack(raw)-mean)/std, x) and torch.equal(payload["history"][..., :6], batch["x"])
            and np.array_equal(ds.y_raw[batch["sample_index"].numpy()], truth), "first batch")
    atomic_write_npz(run/"first_batch.npz", x=x, x_raw=np.stack(raw), y=y, y_raw=truth,
                     history=payload["history"].numpy(), prediction=pred.detach().cpu().numpy())
    after = parameter_sha256(model)
    require(after != init["parameter_sha256"], "optimizer made no update")
    record(run/"first_batch.json", dict(records=records, x_shape=x.shape, history_shape=payload["history"].shape,
           output_shape=pred.shape, loss=loss, initial=init, updated=after, optimizer_step_completed=True,
           sha256=sha(run/"first_batch.npz"), gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"]))


def identity(cfg, ds, selection):
    return dict(model_name="staeformer", dataset_id=cfg["dataset_id"], observation_key=cfg["observation_key"],
                batch_id=cfg["batch_id"], run_id=cfg["run_id"], version=cfg["forecast_data"]["version"],
                forecast_sha256=identifier(cfg["forecast_data"]), split=ds.split, sampling_seed=ds.seed,
                sample_count=len(ds), checkpoint_selection=PRIMARY, checkpoint_sha256=selection[PRIMARY]["sha256"],
                epoch=selection[PRIMARY]["epoch"], sources=identifier(ds.rows), **h1.MODE)


@torch.inference_mode()
def evaluate(model, cfg, panel, epoch, run=None, selection=None):
    model.eval()
    metrics = {}
    for seed, loader in panel.items():
        ds = loader.dataset
        require(ds.seed == seed and (ds.split == "validation" or (run and selection)), "test gate")
        if run:
            path = run/"predictions"/f"seed_{seed}"/f"{ds.split}.npz"
            sidecar = path.with_suffix(".identity.json")
            expected = identity(cfg, ds, selection)
            if sidecar.exists() and path.is_file():
                previous = read(sidecar)
                fields(previous, expected, path)
                if sha(path) == previous["prediction_sha256"]:
                    metrics[str(seed)] = previous["metrics"]
                    continue
        predictions, order = [], []
        for batch in loader:
            features = assemble(batch, cfg)
            pred = model(features["history"].cuda(), **model_kwargs_from_payload(features, "cuda"))
            require(pred.shape == batch["y"].shape, "prediction shape")
            predictions.append(pred.cpu())
            order.extend(batch["sample_index"].tolist())
        require(order == list(range(COUNTS[ds.split])), "non-contiguous inference")
        normalized = torch.cat(predictions)
        raw = invert_target(normalized, *ds.info["target_scaler"]).numpy()
        scores = compute_raw_metrics(raw, ds.y_raw)
        scores["sample_count"] = len(ds)
        if not run:
            scores["huber"] = float(torch.nn.functional.huber_loss(
                torch.from_numpy(raw), torch.from_numpy(ds.y_raw), delta=cfg["huber_delta"]))
        else:
            atomic_write_npz(path, **{k: getattr(ds, k) for k in AXES}, **expected,
                             pred_raw=raw, y_raw=ds.y_raw, y_pred_normalized=normalized.numpy(), y_true_normalized=ds.y,
                             source_sha256=np.repeat([r["source"]["sha256"] for r in ds.rows], 276),
                             index_sha256=np.repeat([r["index"]["sha256"] for r in ds.rows], 276))
            record(sidecar, dict(**expected, prediction_sha256=sha(path), metrics=scores))
        metrics[str(seed)] = scores
        print("evaluation", epoch, ds.split, seed, scores["inflow_mae"], scores["mae"], flush=True)
    report = aggregate_sampling_metrics(metrics)
    if run:
        record(run/f"{ds.split}_sampling_metrics.json", report)
        record(run/f"{ds.split}_metrics.json", report["mean"])
    return report


def check_history(history, cfg, *, complete):
    winners = {}
    for epoch, row in enumerate(history):
        require(row["epoch"] == epoch and row["train_samples"] == COUNTS["train"]
                and row["train_batches"] == 920 and np.isfinite(row["train_loss"]), epoch)
        require(list(row["validation"]) == list(map(str, SEEDS)), epoch)
        for field, metric in METRICS.items():
            scores = [r[metric] for r in row["validation"].values()]
            require(np.isfinite(scores).all() and all(r["sample_count"] == 1104 for r in row["validation"].values())
                    and abs(np.mean(scores)-row[field]) < 1e-12, (epoch, field))
            if field not in winners or row[field] < winners[field]["value"]:
                winners[field] = dict(epoch=epoch, value=row[field], **row["weight"])
        wait = epoch-winners[NATIVE]["epoch"]
        require(row["wait"] == wait and (wait < cfg["early_stop"] or epoch == len(history)-1), "patience")
    require(0 < len(history) <= cfg["epochs"], "empty or overlong history")
    if complete:
        require(len(history) == cfg["epochs"] or history[-1]["wait"] == cfg["early_stop"], "unfinished fit")
    return winners


def load_bound(path, cfg):
    payload = load_checkpoint(path)
    fields(payload, dict(config=cfg, seed=42, penetration_rate=cfg["observation_key"],
           data_file_sha256=identifier(cfg["forecast_data"]), normalization_sha256=cfg["normalization_sha256"],
           checkpoint_selection=PRIMARY, early_stop_monitor=NATIVE), path)
    return payload


def restore_rng(state, loader):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    loader.generator.set_state(state["shuffle"])


def train(run, cfg, model, optimizer, scheduler, train_loader, validation, init):
    last = run/"last_checkpoint.pt"
    criterion = HuberRawLoss(*cfg["target_scaler"], delta=cfg["huber_delta"])
    history, best, wait = [], {}, 0
    if last.exists():
        saved = load_bound(last, cfg)
        history, best, wait = saved["history"], saved["best"], saved["wait"]
        require(saved["epoch"] == len(history)-1 and wait == history[-1]["wait"]
                and check_history(history, cfg, complete=False) == best and saved["init"] == init, last)
        for weight in best.values():
            require(sha(run/weight["path"]) == weight["sha256"], weight)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        require(parameter_sha256(model) == saved["parameter_sha256"], last)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        restore_rng(saved["rng"], train_loader)
        print("resumed after", len(history), "epochs, native wait", wait, flush=True)
    for epoch in range(len(history), cfg["epochs"]):
        if wait >= cfg["early_stop"]:
            break
        start = time.monotonic()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        losses, order = [], []
        for step, batch in enumerate(train_loader, 1):
            features = assemble(batch, cfg)
            pred = model(features["history"].cuda(), **model_kwargs_from_payload(features, "cuda"))
            loss = criterion(pred, batch["y_raw"].cuda())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            order.extend(batch["sample_index"].tolist())
            if epoch == 0 and step == 1:
                first_step(run, train_loader.dataset, batch, features, pred, losses[-1], init, model)
            if step == 1 or step % 50 == 0 or step == len(train_loader):
                print(idx.timestamp(), "train", epoch, step, len(train_loader), losses[-1],
                      torch.cuda.max_memory_allocated(), flush=True)
        require(sorted(order) == list(range(5520)) and np.isfinite(losses).all(), "training coverage")
        scheduler.step()
        report = evaluate(model, cfg, validation, epoch)
        row = dict(epoch=epoch, lr=lr, train_loss=float(np.mean(losses)), train_samples=len(order),
                   train_batches=len(losses), order_sha256=digest(np.array(order, dtype=np.int64)),
                   val_huber=report["mean"]["huber"], val_mae=report["mean"]["mae"],
                   validation={s: {m: values[m] for m in (*METRICS.values(), "sample_count")}
                               for s, values in report["per_seed"].items()},
                   seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), code=idx.head())
        row.update({field: report["mean"][metric] for field, metric in METRICS.items()})
        improved = [k for k in METRICS if k not in best or row[k] < best[k]["value"]]
        wait = 0 if NATIVE in improved else wait+1
        row["wait"] = wait
        state = dict(model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict(), epoch=epoch, config=cfg, seed=42,
                     best_metric=min(row[PRIMARY], best.get(PRIMARY, {}).get("value", float("inf"))),
                     checkpoint_selection=PRIMARY, early_stop_monitor=NATIVE, penetration_rate=cfg["observation_key"],
                     model_parameter_count=model.parameter_count(), graph_sha256="", parameter_sha256=parameter_sha256(model),
                     data_file_sha256=identifier(cfg["forecast_data"]), normalization_sha256=cfg["normalization_sha256"],
                     code_version=row["code"], init=init)
        if improved:
            name = f"weights/epoch_{epoch:03d}.pt"
            save_checkpoint(run/name, dict(**state, roles=improved, scores={k: row[k] for k in METRICS}))
            row["weight"] = dict(path=name, sha256=sha(run/name), parameters=state["parameter_sha256"])
            for field in improved:
                best[field] = dict(epoch=epoch, value=row[field], **row["weight"])
        history.append(row)
        rng = dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(), shuffle=train_loader.generator.get_state())
        save_checkpoint(last, dict(**state, history=history, rng=rng, wait=wait, best=best))
        record(run/"training_history.json", history)
        print("completed epoch", epoch, row[PRIMARY], row[NATIVE], wait, row["seconds"], flush=True)
    record(run/"training_history.json", history)
    require(check_history(history, cfg, complete=True) == best, "winner mismatch")
    selection = dict(**best, checkpoint_selection=PRIMARY, early_stop_monitor=NATIVE, epochs=len(history),
                     stop_reason="native_patience" if wait >= cfg["early_stop"] else "epoch_limit",
                     wait=wait, last_checkpoint_sha256=sha(last), history_sha256=sha(run/"training_history.json"))
    pin(run/"selection.json", selection)
    return history, selection


def execute(cfg, run, device):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected one visible GPU")
    props = torch.cuda.get_device_properties(0)
    require(str(props.uuid).lower().removeprefix("gpu-") == device["uuid"][4:].lower(), "CUDA mapping")
    seed_everything(cfg["model_seed"])
    torch.cuda.reset_peak_memory_stats()
    info = h1.manifest(cfg)
    qc = read(run/"preflight.json")
    fields(qc, dict(config=identifier(cfg), status="passed"), run)
    train_loader = loaders(cfg, info, qc, "train")
    val = loaders(cfg, info, qc, "validation")
    model = build_model(cfg).cuda()
    require(model.expected_parameter_count() == model.parameter_count(), "STAEformer parameter count")
    init = dict(parameter_sha256=parameter_sha256(model), parameter_count=model.parameter_count(), from_scratch=True,
                seed=cfg["model_seed"], forecast_sha256=identifier(cfg["forecast_data"]))
    pin(run/"initialization.json", init)
    print("model", init, "device", device, props, flush=True)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    history, selection = train(run, cfg, model, optimizer, scheduler, train_loader, val, init)
    # Load native first and primary last. No evaluation is possible between these two checks.
    for role in (NATIVE, PRIMARY):
        weight = selection[role]
        path = run/weight["path"]
        require(sha(path) == weight["sha256"], path)
        payload = load_bound(path, cfg)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        require(role in payload["roles"] and payload["epoch"] == weight["epoch"]
                and parameter_sha256(model) == weight["parameters"] == payload["parameter_sha256"], path)
    weight = selection[PRIMARY]
    pin(run/"evaluation_weight.json", dict(**weight, checkpoint_selection=PRIMARY,
                                          selection_sha256=sha(run/"selection.json")))
    start = time.monotonic()
    replay = evaluate(model, cfg, val, weight["epoch"], run, selection)
    for s, scores in history[weight["epoch"]]["validation"].items():
        for metric in METRICS.values():
            require(abs(scores[metric]-replay["per_seed"][s][metric]) < 2e-5, ("validation replay", s, metric))
    pin(run/"validation_passed.json", dict(checkpoint=weight, metrics_sha256=sha(run/"validation_sampling_metrics.json")))
    test = loaders(cfg, info, qc, "test")
    evaluate(model, cfg, test, weight["epoch"], run, selection)
    require(parameter_sha256(model) == weight["parameters"], "model changed in evaluation")
    record(run/"evaluation_complete.json", dict(checkpoint_selection=PRIMARY, checkpoint=weight, selection=selection,
           epochs=len(history), fit_seconds=sum(r["seconds"] for r in history), evaluation_seconds=time.monotonic()-start,
           peak_allocated_bytes=max(torch.cuda.max_memory_allocated(), max(r["peak_allocated_bytes"] for r in history)),
           peak_reserved_bytes=max(torch.cuda.max_memory_reserved(), max(r["peak_reserved_bytes"] for r in history)),
           device=device, python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
           numpy=np.__version__, code=idx.head(), time=idx.timestamp(), sample_counts=COUNTS))
