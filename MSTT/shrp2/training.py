"""Epoch commits, five-draw selection and validation-gated test access."""
from copy import deepcopy
import time

import numpy as np
import torch

from experiment_archive import identifier, read, record, require, sha
from experiment_index import head, timestamp
from MSTT import trainer
from reimplementation.common.metrics.traffic_metrics import traffic_metrics
from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics
from reimplementation.common.utils.checkpoint import load_checkpoint, save_checkpoint
from .inputs import H, N, W, KEY, p, write_npz
from .models import baseline, build, open_draw, parts, train_epoch
from .protocol import cache, control, work


@torch.no_grad()
def score_draw(run, loader, split, seed, selected=None):
    cfg = run.config
    run.model.eval()
    channels = run.channel_names
    width = len(channels)
    total = torch.zeros(width+1, dtype=torch.float64, device=run.device)
    output = {}
    seen = 0
    for batch in loader:
        length = len(batch["x"])
        indexes = torch.arange(seen, seen+length)
        require(torch.equal(batch["sample_index"], indexes) and
                torch.equal(batch["target_slot"].long(), indexes % W + H-1), (split, seed, seen))
        seen += length
        for b in parts(batch, cfg["eval_microbatch"]):
            raw = None
            if run.timee:
                aux = trainer.predict_with_aux(run.model, b, amp="none", device=run.device)
                pred = aux["final_pred"]
                raw = run.criterion.denormalize(aux["raw_pred"])
            else:
                pred = baseline(run, b)
            y = b["y_raw"]
            physical = run.criterion.denormalize(pred)
            require(physical.shape == pred.shape == b["y"].shape == y.shape == (len(pred),1,N,width), "output alignment")
            error = (physical.double()-y).abs()
            total[:width] += error.sum((0,1,2))
            if run.timee:
                total[-1] += (raw.double()-y).abs().sum()
            elif run.stae:
                total[-1] += torch.nn.functional.huber_loss(physical.double(), y.double(), reduction="sum",
                                                           delta=cfg["huber_delta"])
            if selected:
                arrays = dict(pred_raw=physical, y_pred_normalized=pred, y_raw=y, y=b["y"],
                              sample_index=b["sample_index"], target_slot=b["target_slot"],
                              window_start_slot=b["window_start_slot"], day_index=b["day_index"])
                if raw is not None:
                    arrays.update(raw_pred_physical=raw, correction_weights=aux["correction_weights"])
                for k,v in arrays.items():
                    output.setdefault(k, []).append(v.cpu().numpy())
    require(seen == W*2 and bool(torch.isfinite(total).all()), (split, seed, seen))
    mean = total.cpu().numpy()/(seen*N)
    metrics = {k+"_mae":float(v) for k,v in zip(channels, mean[:width])}
    metrics.update(mae=float(mean[:width].mean()), sample_count=seen, points=seen*N, tail=length)
    objective = metrics["mae"]
    if run.timee:
        metrics["pre_projection_mae"] = float(mean[-1]/width)
        objective += 0.5*metrics["pre_projection_mae"]
    elif run.stae:
        objective = float(mean[-1]/width)
    metrics.update(objective_loss=objective)
    if selected:
        arrays = {k:np.concatenate(v) for k,v in output.items()}
        official = traffic_metrics(arrays["pred_raw"], arrays["y_raw"], clip_negative=False)
        if width == 1:
            require(channels == ["inflow"], channels)
            official.update({"inflow_"+k:official[k] for k in ("mae","rmse","wape")})
        for k in ("mae", *(s+"_mae" for s in channels)):
            require(abs(metrics[k]-official[k]) < 1e-9, (seed, k, metrics[k], official[k]))
        metrics.update(official)
        path = run.run_dir/"predictions"/f"seed_{seed}"/(split+".npz")
        write_npz(path, **arrays, edge_ids=p.IDS, channels=channels, source=cfg["source"], split=split,
                  sampling_seed=seed, scene=np.repeat(p.SPLITS[split],W), dataset_id=cfg["dataset_id"],
                  run_id=cfg["run_id"], checkpoint_sha256=selected["sha256"], epoch=selected["epoch"])
    print(timestamp(), split, seed, "inflow", metrics["inflow_mae"], "mae", metrics["mae"], flush=True)
    return metrics


def evaluate(run, split, selected=None):
    scores = {}
    for seed in p.SEEDS:
        loader = run.validation[seed] if split == "validation" else open_draw(run, split, seed)
        scores[str(seed)] = score_draw(run, loader, split, seed, selected)
    report = aggregate_sampling_metrics(scores)
    if selected:
        record(run.run_dir/(split+"_sampling_metrics.json"), report)
    return report


def checkpoint(run, epoch, best):
    cfg = run.config
    return dict(model_state_dict=run.model.state_dict(), optimizer_state_dict=run.optimizer.state_dict(),
                scheduler_state_dict=run.scheduler.state_dict(), config=cfg, epoch=epoch, best_metric=best,
                penetration_rate=KEY, seed=42, model_parameter_count=run.init["count"],
                graph_sha256=cfg["hashes"]["graph"] if run.timee else "",
                normalization_sha256=cfg["hashes"]["target"], data_file_sha256=cfg["package_sha256"],
                code_version=run.code)


def winner(history, field):
    return min(history, key=lambda x:x[field])


def fit(run):
    cfg = run.config
    d = run.run_dir
    last = d/"last_checkpoint.pt"
    history, best, wait = [], {}, 0
    metrics = {"best_checkpoint.pt":"selection_value"}
    if run.timee:
        metrics["best_by_loss_checkpoint.pt"] = "val_objective_loss"
    if last.exists():
        saved = load_checkpoint(last)
        require(saved["config"] == cfg and saved["epoch"]+1 == len(saved["history"]), "resume identity")
        history, best, wait = saved["history"], saved["winners"], saved["wait"]
        run.model.load_state_dict(saved["model_state_dict"], strict=True)
        run.optimizer.load_state_dict(saved["optimizer_state_dict"])
        run.scheduler.load_state_dict(saved["scheduler_state_dict"])
        print(timestamp(), "resume", len(history), "wait", wait, flush=True)
    if run.monitor:
        run.monitor.prepare(snapshot_init=not history)
        if history:
            run.monitor.truncate(len(history)-1)
        else:
            trainer._write_adaptive_initial_spectrum(run.model, d/"adaptive_initial_spectrum.json")
    if history:
        trainer._restore_rng(saved["rng"], run.train)
        del saved
    for epoch in range(len(history), cfg["epochs"]):
        if run.stae and wait >= cfg["early_stop"]:
            break
        run.phase("train", epoch+1)
        row = train_epoch(run, epoch)
        t = time.monotonic()
        run.phase("validation", epoch+1)
        result = evaluate(run, "validation")
        means = result["mean"]
        value = means[cfg["selection"]]
        row.update(epoch=epoch, epoch_no=epoch+1, selection_value=value,
                   val_objective_loss=means["objective_loss"], val_mae=means["mae"],
                   validation=result, validation_seconds=time.monotonic()-t, time=timestamp(),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20, code=run.code,
                   **{"val_"+k+"_mae":means[k+"_mae"] for k in run.channel_names})
        history.append(row)
        for name, field in metrics.items():
            if name not in best or row[field] < best[name]["best_metric"]:
                best[name] = deepcopy(checkpoint(run, epoch, row[field]))
        wait = epoch-best["best_checkpoint.pt"]["epoch"]
        run.phase("checkpoint", epoch+1)
        if run.monitor:
            run.monitor.on_epoch_end(epoch, row, train_seconds=row["train_seconds"],
                    val_seconds=row["validation_seconds"], train_samples=756, validation_seeds=result["per_seed"])
        # One atomic file commits all winners, RNGs, patience, history and optimizer together.
        state = checkpoint(run, epoch, best["best_checkpoint.pt"]["best_metric"])
        state.update(history=history, wait=wait, rng=trainer._rng_state(run.train), winners=best)
        save_checkpoint(last, state)
        record(d/"training_history.json", history)
        print(timestamp(), "epoch", epoch+1, cfg["arm"], cfg["frequency"], "selected", value,
              "best", best["best_checkpoint.pt"]["epoch"]+1, "seconds",
              row["train_seconds"]+row["validation_seconds"], "MiB", row["peak_mib"], flush=True)
    require(len(history) == cfg["epochs"] or (run.stae and wait == cfg["early_stop"]), "incomplete training")
    record(d/"training_history.json", history)
    choices = {}
    for name, field in metrics.items():
        row = winner(history, field)
        payload = best[name]
        require(payload["epoch"] == row["epoch"] and payload["best_metric"] == row[field], name)
        if not (d/"selection.json").exists():
            save_checkpoint(d/name, payload)
        choices[name] = dict(epoch=row["epoch"], epoch_no=row["epoch_no"], value=row[field],
                             field=field, sha256=sha(d/name))
    seal = dict(run_id=cfg["run_id"], history=sha(d/"training_history.json"), config=sha(d/"resolved_config.json"),
                last=sha(last), choices=choices, epochs=len(history), selection=cfg["selection"])
    path = d/"selection.json"
    if path.exists():
        require(read(path)["seal"] == seal, "selection was changed")
    else:
        record(path, dict(seal=seal, frozen=timestamp(), code=run.code))
    return history, choices


def train_and_score(cfg, *, scene_cache=None, phase=lambda stage, epoch: None, code=None,
                    checkpoint_residuals=False):
    d = work(cfg)
    config_path = d/"resolved_config.json"
    if config_path.exists():
        require(read(config_path) == cfg, "resolved config changed")
    else:
        record(config_path, cfg)
    print(timestamp(), "binding", cfg["arm"], cfg["frequency"], cfg["run_id"], identifier(cfg),
          "batch", cfg["batch_size"], "epochs", cfg["epochs"], "selection", cfg["selection"], flush=True)
    trainer.seed_everything(42)
    if cfg["model_name"] == "MSTT":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg["allow_tf32"]
    torch.cuda.reset_peak_memory_stats()
    run = build(cfg, d, cache() if scene_cache is None else scene_cache, checkpoint_residuals=checkpoint_residuals)
    run.phase = phase
    run.code = code or head()
    if scene_cache is None:
        paired = control()/(cfg["frequency"]+"_initial.json")
        if cfg["arm"] == "TimeE-6":
            record(paired, run.init["common_sha256"])
        if cfg["arm"] == "TimeE-4":
            require(read(paired) == run.init["common_sha256"], "TimeE common initial values differ")
    try:
        history, choices = fit(run)
        main = choices["best_checkpoint.pt"]
        phase("reload", main["epoch_no"])
        payload = load_checkpoint(d/"best_checkpoint.pt")
        require(payload["epoch"] == main["epoch"] and payload["config"] == cfg, "reload identity")
        run.model.load_state_dict(payload["model_state_dict"], strict=True)
        del payload
        if run.monitor:
            run.monitor.on_best(run.model)
        val = evaluate(run, "validation", main)
        previous = history[main["epoch"]]["validation"]
        gaps = {s:{key:abs(scores[key]-val["per_seed"][s][key])
                   for key in ("inflow_mae","mae","objective_loss")} for s,scores in previous["per_seed"].items()}
        require(max(max(v.values()) for v in gaps.values()) < 1e-6, gaps)
        record(d/"validation_reload.json", dict(passed=True, time=timestamp(), gaps=gaps,
                                               selection_sha256=sha(d/"selection.json"), main=main))
        record(d/"test_open.json", dict(opened=timestamp(), validation=sha(d/"validation_reload.json")))
        phase("test", main["epoch_no"])
        evaluate(run, "test", main)
        phase("finish", main["epoch_no"])
        if run.monitor:
            run.monitor.on_predictions_ready(run.model)
            run.monitor.finish()
        record(d/"checkpoint_comparison.json", dict(status="complete", choices=choices,
                test_checkpoint="best_checkpoint.pt", validation_gap=gaps))
        record(d/"gpu_completed.json", dict(time=timestamp(), peak_mib=max(torch.cuda.max_memory_allocated()/2**20,
                max(row["peak_mib"] for row in history)), reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                code=run.code, epochs=len(history), torch=str(torch.__version__), cuda=torch.version.cuda,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32))
    except BaseException as exc:
        if run.monitor:
            run.monitor.fail(exc)
        raise
    finally:
        if run.monitor:
            run.monitor.close()
