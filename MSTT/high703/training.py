"""Native TimeE training with a fixed output-only road selection."""
import os

import numpy as np
import torch

import data_root as dr
from MSTT.data.road_flow_classes import resolve_softmix_classes
from MSTT.utils.losses import conservation_objective
from .protocol import (BASE, BEST, COUNTS, DAYS, QUEUE, RATE, SEEDS, TASK, control, digest, heartbeat, joint,
                       read, record, require, settings, sha, stable, work)

PROBES = (1, 5, 20, 50, 100)


def guard_fit(cfg, directory, overwrite, resume):
    state = read(control()/"state.json")
    job = cfg["high703"]["job"]
    require(job == state["jobs"][job["key"]] and settings(state, job)["high703"] == cfg["high703"]
            and directory == work(job) and not overwrite and resume is None
            and not (joint(state)/"freeze.json").exists() and not (directory/"selection.json").exists()
            and not (dr.output_root()/job["result_rel"]).exists(), "fit outside selected batch")
    require(all(cfg[k] == v for k, v in read(BASE).items() if k not in ("experiment_id", "output_root"))
            and cfg["experiment_id"] == job["experiment_id"] and cfg["dataset_id"] == job["dataset_id"]
            and os.environ["HIGH703_CODE"] == state["code"], "fit protocol drift")
    if not (directory/"last_checkpoint.pt").exists():
        require(not any((directory/name).exists() for name in (*BEST.values(), "training_finished.json")),
                "missing resume checkpoint")


def supervision(run):
    cfg = run.config
    tag = cfg["high703"]
    grouping = cfg.copy()
    table = resolve_softmix_classes(grouping)
    ids = table["road_class_id"]
    high = ids >= 2
    require(run.task.name == TASK and run.rate == RATE and run.package["sample_counts"] == COUNTS
            and run.package["days"] == DAYS and run.graph_info["graph_sha256"] == tag["graph"]
            and cfg["calendar_sha256"] == tag["calendar"] and grouping["road_class_identity"] == tag["classes"]
            and table["road_ids"] == run.graph_info["node_ids"] and digest(high) == tag["mask"]
            and np.array_equal(high, table["flow_decile"] >= 6) and high.sum() == 703
            and np.bincount(ids).tolist() == [421, 282, 281, 422], "High703 axis")
    require(cfg["experiment_id"] == QUEUE and not cfg.get("loo_role") and run.road_class_ids is None
            and cfg["road_class_ffn_fusion"] == "none" and cfg["time_layout"] == "tod_jointhour"
            and cfg["window_storage"] == "mapped" and cfg["chunked_eval"] and cfg["amp"] == "none"
            and not cfg["allow_tf32"] and cfg["projection_supervision"] == "all"
            and cfg["projection_raw_loss_weight"] == .5 and cfg["projection_consistency_weight"] == 0
            and cfg["loss"] == "mae_raw" and cfg["channel_balance"] == "none", "native TimeE required")
    if "train" in run.datasets:
        manifest = run.datasets["train"].manifest
        identity = read(control()/"inputs"/(tag["job"]["freq"]+".json"))
        paths = {str(run.data_root/run.rate/"train"/d/(k+".npz")) for d in DAYS["train"] for k in ("all", "all_sp_c")}
        require(manifest["days"] == DAYS["train"] and len(manifest["sources"]) == len(paths)
                and {r["path"]: r["sha256"] for r in manifest["sources"]} ==
                {p: identity["windows"][p] for p in paths}, "training windows")
    run.high_table = table
    return torch.as_tensor(np.flatnonzero(high), device=run.device)


def norm(tensor):
    return float(torch.linalg.vector_norm(tensor.detach().double()))


def group(name):
    for prefix, label in (("embedding.auxiliary_gate", "gate"), ("embedding.value", "states"),
                          ("embedding.node", "NID"), ("embedding.time", "time"), ("adaptive.", "adaptive"),
                          ("blocks.0.temporal", "temporal"), ("blocks.0.spatial", "spatial"),
                          ("blocks.0.ffn", "FFN"), ("head.", "head"), ("projection.", "projection")):
        if name.startswith(prefix):
            return label
    return "normalization"


class Evidence:
    def __init__(self, run, model, optimizer):
        self.run = run
        self.directory = run.run_dir/"monitoring/high703"
        self.tag = tag = run.config["high703"]
        params = dict(model.named_parameters())
        groups = {id(p): i for i, g in enumerate(optimizer.param_groups) for p in g["params"]}
        require(len(groups) == sum(len(g["params"]) for g in optimizer.param_groups) == len(params)
                and all(p.requires_grad and id(p) in groups and p.dtype == torch.float32 for p in params.values())
                and {n: list(p.shape) for n, p in params.items()} == tag["parent_shapes"]
                and model.parameter_count() == 699464 and not model.softmix and not model.projection.joint_obs_lower_bound
                and tag["train"] == run.data_file_sha256, "parameter coverage, shape or data")
        self.initial = {n: p.detach().clone() for n, p in params.items()}
        self.mask = torch.as_tensor(run.high_table["flow_decile"] > 5, device=run.device)
        high = run.high_index.tolist()
        require(high == torch.where(self.mask)[0].tolist(), "independent deciles")
        manifest = {n: dict(group=group(n), optimizer=groups[id(p)], shape=list(p.shape), count=p.numel(),
                            trainable=p.requires_grad, initial=digest(p.detach().cpu().numpy()))
                    for n, p in params.items()}
        self.start = stable(run.run_dir/"initialization.json", dict(identity=tag, parameters=manifest,
                            total=699464, optimizer_no_duplicates=True, supervised=high, from_scratch=True))
        self.order = []
        self.probe = None

    def resume(self, payload):
        check_checkpoint(payload, self.run.config)
        require(payload["history"][-1]["initialization"] == self.start and payload["rng_state"]["loader"] is not None
                and payload["rng_state"]["cuda"] and payload["optimizer_state_dict"]["state"]
                and payload["scheduler_state_dict"] and payload["high703_monitor"], "incomplete resume state")
        verify_history(payload["history"], payload["epoch"]+1)

    def objective(self, model, outputs, batch, epoch, step):
        index = self.run.high_index
        y = batch["y_raw"]
        full = {k: outputs[k] for k in ("final_pred", "raw_pred")}
        require(model.training and tuple(y.shape[1:]) == (1, 1406, 4)
                and all(x.shape == y.shape for x in full.values()), "training axes")
        self.order.append(batch["sample_index"].detach())
        pred = {k: x.index_select(-2, index) for k, x in full.items()}
        criterion = self.run.criterion
        loss, parts = conservation_objective(criterion, pred, y.index_select(-2, index), self.run.config)
        if step == 0 and epoch+1 in PROBES:
            for x in full.values():
                x.retain_grad()
            with torch.no_grad():
                errors = [abs(criterion.denormalize(x).double()-y)[..., self.mask, :] for x in full.values()]
                count = len(y)*703*4
                a, b = [float(err.sum()/count) for err in errors]
                diff = [abs(float(z)-ref) for z, ref in zip((parts["supervised_mae"], parts["raw_mae"], loss),
                                                            (a, b, a+.5*b))]
                require(all(err.numel() == count for err in errors) and max(diff) < 2e-5, diff)
                self.probe = dict(epoch=epoch+1, step=step, samples=batch["sample_index"].tolist(),
                                  train=model.training, n=count, independent=[a, b, a+.5*b], delta=diff,
                                  loss=float(loss), outputs={}, parameters={}, code=os.environ["HIGH703_CODE"])
                self.full = full
        return loss, parts

    def before_clip(self, model):
        if self.probe is None:
            return
        for key, x in self.full.items():
            grad = x.grad
            low, high = grad[..., ~self.mask, :], grad[..., self.mask, :]
            row = dict(low_max=float(low.abs().max()), high_max=float(high.abs().max()),
                       high_nonzero=int(high.count_nonzero()), high_norm=norm(high))
            require(row["low_max"] == 0 and row["high_nonzero"] > 0 and torch.isfinite(grad).all().item(), row)
            self.probe["outputs"][key] = row
        self.full = None
        self.before = {}
        for name, p in model.named_parameters():
            require(p.grad is not None and torch.isfinite(p.grad).all().item(), name)
            self.before[name] = p.detach().clone()
            stats = self.probe["parameters"][name] = dict(group=group(name), gradient=norm(p.grad))
            if group(name) in ("NID", "adaptive"):
                for k, mask in (("high", self.mask), ("low", ~self.mask)):
                    stats[k] = norm(p.grad[..., mask, :])

    def after_step(self, model, total_norm, scale):
        if self.probe is None:
            return
        for name, p in model.named_parameters():
            initial = self.initial[name]
            self.probe["parameters"][name].update(update=norm(p.detach()-self.before[name]),
                displacement=norm(p.detach()-initial), initial_norm=norm(initial), clipped=norm(p.grad))
        self.probe.update(pre_clip=total_norm, clip_scale=scale)
        record(self.directory/f"epoch_{self.probe['epoch']:03}.json", self.probe)
        self.before = self.probe = None

    def epoch(self, row, n, count):
        ids = torch.cat(self.order).cpu().numpy().ravel()
        self.order.clear()
        require(n == COUNTS["train"] and count == n*703 and np.array_equal(np.sort(ids), np.arange(n)), n)
        row.update(train_loss=row["train_total_loss"], train_samples=n, train_inflow_count=count,
                   train_inflow_mae_online_scope="high703", val_effective_count=COUNTS["validation"]*703*5,
                   initialization=self.start, order_sha=digest(ids), code=os.environ["HIGH703_CODE"])
        verify_row(row)

    def progress(self, row):
        heartbeat(self.tag["job"]["key"], stage="fit", epoch=row["epoch"]+1, I=row["selection_value"],
                  J=row["val_objective_loss"], train=row["train_loss"], seconds=row["epoch_total_seconds"])


def check_checkpoint(payload, cfg):
    tag = cfg["high703"]
    require(payload["config"]["high703"] == tag and payload["graph_sha256"] == tag["graph"]
            and payload["data_file_sha256"] == tag["train"] and payload["task"] == TASK
            and payload["model_parameter_count"] == 699464 and payload["seed"] == 42
            and payload["evaluation_sampling_seeds"] == SEEDS and payload["train_sampling_seed"] == 42
            and all(payload["config"][k] == cfg[k] for k in
                    ("run_id", "experiment_id", "dataset_id", "normalization_sha256", "schedule_sha256",
                     "physical_definition_version", "batch_size", "epochs", "time_layout")), "checkpoint identity")


def verify_row(r):
    seeds = [f"validation_seed_{s}_" for s in SEEDS]
    require(r["train_samples"] == 5540 and r["train_batches"] == 347 and r["train_inflow_count"] == 3894620
            and all(r[k+"effective_count"] == 778924 for k in seeds)
            and r["selection_value"] == r["val_inflow_mae"]
            and abs(r["selection_value"]-np.mean([r[k+"inflow_mae"] for k in seeds])) < 1e-10
            and abs(r["val_objective_loss"]-np.mean([r[k+"objective_loss"] for k in seeds])) < 1e-10
            and all(abs(r[k+"objective_loss"]-r[k+"objective_final"]-.5*r[k+"objective_raw"]) < 2e-5
                    for k in seeds), r["epoch"])


def verify_history(rows, count=100):
    require([r["epoch"] for r in rows] == list(range(count)), "history")
    for row in rows:
        verify_row(row)
    return {role: min(rows, key=lambda row: row[field])["epoch"]
            for role, field in (("I", "selection_value"), ("J", "val_objective_loss"))}


def selected(run, model, monitor, history, clock, previous):
    from MSTT.trainer import build_run_metadata, conservation_settings, model_reports
    cfg, root = run.config, run.run_dir
    winners = verify_history(history)
    sealed = monitor.seal_stack_training()
    clock.mark_experiment_end()
    meta = build_run_metadata(model="MSTT", penetration=RATE, seed=42, device=run.device,
        parameter_count=model.parameter_count(), training_loss="high703: MAE(final)+0.5 MAE(raw)",
        optimizer="AdamW", initial_lr=cfg["learning_rate"], scheduler="libcity_cosine_warmup",
        max_epochs=100, epochs_executed=100, best_epoch=winners["I"],
        best_metric=history[winners["I"]]["selection_value"], early_stopping=False,
        early_stopping_patience=None, selection_metric="mean_validation_high703_inflow_mae", clock=clock)
    span = sum(r["epoch_total_seconds"] for r in history)
    meta.update(total_epochs_executed=100, model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS,
                status="weights_ready", archive_protocol="chunked_monitor_v1", checkpoint_format=2,
                task=TASK, input_type=run.task.input_type, target_type=run.task.target_type,
                smoke=False, early_stopped=False, epochs_in_history=100, schedule_seed=42,
                train_wall_time_sec=span, average_epoch_time_sec=span/100, selection_prediction="final",
                train_wall_scope="sum of epochs with validation", effective_selection_metric="I_H",
                total_experiment_wall_time_sec=previous+meta["total_experiment_wall_time_sec"],
                graph={k: v for k, v in run.graph_info.items() if k != "node_ids"},
                data_file_sha256=run.data_file_sha256, device_info=run.device_info, code=os.environ["HIGH703_CODE"],
                **{k: cfg[k] for k in ("run_id", "dataset_id", "experiment_id", "physical_definition_version",
                                      "input_normalization_sha256", "amp", "batch_size", "high703")},
                **{k: run.package[k] for k in ("sample_counts", "state_normalization_sha256", "split_manifest_sha256")},
                **conservation_settings(cfg), **model_reports(model))
    for name in ("peak_gpu_memory_allocated_mb", "peak_gpu_memory_reserved_mb"):
        meta[name] = max([meta[name]]+[r[name] for r in history])
    record(root/"run_metadata.json", meta)
    record(root/"fit_monitor.json", sealed)
    selection = dict(job=cfg["high703"]["job"], code=meta["code"], epochs=winners,
                     winners={k: sha(root/file) for k, file in BEST.items()}, last=sha(root/"last_checkpoint.pt"),
                     history=sha(root/"training_history.json"), config=sha(root/"resolved_config.json"),
                     initial=sha(root/"initialization.json"), monitor=sha(root/"fit_monitor.json"))
    stable(root/"selection.json", selection)
    return selection
