"""Training evidence and checkpoint checks for the ST + PE8 run contract."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    array_sha256, atomic_json, atomic_npz, file_sha256, read_json,
)
from MSTT.class_time_data import (
    EVAL_SEEDS, INPUT_REL, N_NODES, PHYSICAL, RATE, SNAPSHOT, TASK, WEIGHT_KEY,
    binding_fields, candidate_key, require, verify_binding,
)
from MSTT.class_time_config import channels, parameter_total, stage_widths
from MSTT import frozen_base

EVIDENCE = "monitoring/class_time"
CLASS_ERRORS = "class_time_errors.json"
WINNERS = (("best_by_inflow", "best_checkpoint.pt"), ("best_by_loss", "best_by_loss_checkpoint.pt"))
TABLES = ("st_table", "pe_table")


def d80_parameters(config, model):
    params = dict(model.named_parameters())
    require(config.get("class_time_parent"), None, "fresh initialization")
    require(model.adaptive, None, "no adaptive module")
    require(set(model.embedding.time_tables.state_dict()), {"tod"}, "independent time tables")
    shapes = {"embedding.node_embedding.weight": (1406, 16), "embedding.time_tables.tod": (288, 8),
              "class_time.st_table": (config["class_time_class_count"], 48, 16), "class_time.pe_table": (12, 8)}
    for name, shape in shapes.items():
        require(tuple(params[name].shape), shape, name)
    architecture = model.architecture_summary()
    for axis in ("temporal", "spatial"):
        require((architecture[axis+"_num_heads"], architecture[axis+"_head_dim"]), (4, 20), axis)
    embedding = architecture["embedding"]
    require((embedding["base_output_dim"], architecture["d_model"]), (56, 80), "D80 widths")
    require(embedding["concat_widths"], channels(config)[0], "D80 channels")
    total = sum(p.numel() for p in params.values())
    trainable = sum(p.numel() for p in params.values() if p.requires_grad)
    require((total, trainable), (parameter_total(config), total), "D80 parameter count")
    return dict(total=total, trainable=trainable, tables={n: params[n].numel() for n in shapes},
                jointhour="absent", adaptive="absent", base=56, d_model=80, heads=4, head_dim=20)


def assert_checkpoint(payload, config, labels, manifest, *, role=None):
    identity = payload["config"]
    require(identity.get("class_time_parent"), config.get("class_time_parent"), "checkpoint freeze policy")
    if config.get("class_time_parent"):
        frozen_base.verify_saved(payload, config)
    for key, value in stage_widths(config["d_model"]).items():
        require(identity[key], value, key)
        require(identity["model_config"][key], value, f"model_config {key}")
    require(payload["model_parameter_count"], parameter_total(config), "Stage 2 parameter count")
    fields = (
        "run_id", "dataset_id", "experiment_id", "model_seed", "train_sampling_seed", "evaluation_sampling_seeds",
        "class_time_frequency", "class_time_preprocess", "class_time_class_count", "class_time_version",
        "class_time_manifest_sha256", "class_time_ids_sha256", "class_time_ids_array_sha256",
        "class_time_source_run_id", "class_time_source_checkpoint_sha256", "class_time_source_nid_sha256",
        "class_time_config_sha256",
    )
    for key in fields:
        require(identity.get(key), config[key], f"ST checkpoint {key}")
    for key, value in {"task": TASK, "penetration_rate": RATE, "physical_definition_version": PHYSICAL,
                       "model_seed": 42, "train_sampling_seed": 42, "evaluation_sampling_seeds": list(EVAL_SEEDS)}.items():
        require(payload.get(key), value, f"ST checkpoint {key}")
    for key in ("schedule_sha256", "calendar_sha256"):
        require(identity.get(key), manifest[key], f"ST checkpoint {key}")
    key = candidate_key(manifest["frequency"], manifest["preprocess"], manifest["k"])
    require(Path(identity["class_time_manifest_path"]), INPUT_REL / key / "manifest.json", "ST checkpoint label path")
    require(payload.get("graph_sha256"), manifest["graph_sha256"], "ST checkpoint training graph")
    if role is not None:
        require(payload.get("selection_rule"), role, "ST checkpoint selection role")
    state = payload["model_state_dict"]
    require(tuple(state["embedding.node_embedding.weight"].shape),
            (N_NODES, config["node_embedding_dim"]), "NID checkpoint")
    if config["d_model"] == 80:
        require(identity["time_layout"], "tod_only", "checkpoint time layout")
        require({k for k in state if k.startswith("embedding.time_tables.")},
                {"embedding.time_tables.tod"}, "checkpoint time tables")
        require(tuple(state["embedding.time_tables.tod"].shape), (288, 8), "checkpoint TOD")
    saved = state[WEIGHT_KEY].detach().cpu().numpy()
    if (saved.dtype != labels.dtype or not np.array_equal(saved, labels)
            or array_sha256(saved) != config["class_time_ids_array_sha256"]):
        raise ValueError("ST checkpoint buffer differs from the external road-class package")
    for name, shape in zip(TABLES, ((config["class_time_class_count"], 48, config["class_time_dim"]), (12, 8))):
        table = state[f"class_time.{name}"]
        require(tuple(table.shape), shape, f"ST checkpoint {name} shape")
        if table.dtype != torch.float32 or not bool(table.isfinite().all()):
            raise ValueError(f"ST checkpoint has invalid {name}")
    if any(key.startswith("adaptive.") for key in state):
        raise ValueError("ST checkpoint contains an adaptive embedding")


def table_arrays(module):
    return {name: getattr(module, name).detach().cpu().numpy().copy() for name in TABLES}


def initial_stats(table):
    flat = table.reshape(-1, table.shape[-1]).astype(np.float64)
    energy = np.linalg.svd(flat, compute_uv=False)**2
    mass = energy[energy > 0] / energy.sum() if energy.sum() else None
    return dict(width=flat.shape[-1], l2=float(np.linalg.norm(flat)),
                effective_rank=float(np.exp(-mass @ np.log(mass))) if mass is not None else None)


class TrainingEvidence:
    def __init__(self, run, model, optimizer, start_epoch):
        self.run, self.model = run, model
        self.root = run.run_dir / EVIDENCE
        self.module = model.class_time
        self.optimizer = optimizer
        self.layout = frozen_base.topology(model, optimizer, run.config)
        self.frozen = bool(run.config.get("class_time_parent"))
        require(model.parameter_count(), parameter_total(run.config), "constructed Stage 2 model")
        self.sizes = np.bincount(run.class_time_ids, minlength=model.config.class_time_class_count)
        self.manifest_sha = run.config["class_time_manifest_sha256"]
        files = ("epoch_*.json", "epoch_*.npz")
        for pattern in files:
            for file in self.root.glob(pattern):
                if int(file.stem.split("_")[-1]) >= start_epoch:
                    file.unlink()
        if start_epoch == 0:
            arrays = {**table_arrays(self.module), "nid": model.embedding.node_embedding.weight.detach().cpu().numpy()}
            arrays.update({k: v.detach().cpu().numpy() for k, v in model.embedding.time_tables.named_parameters()})
            atomic_npz(self.root / "init.npz", **arrays)
            atomic_json(self.root / "init.json", {
                "label_manifest_sha256": self.manifest_sha, "npz_sha256": file_sha256(self.root / "init.npz"),
                "model_seed": run.seed, "initial_array_hashes": {key: array_sha256(val) for key, val in arrays.items()},
                "initial_stats": {key: initial_stats(val) for key, val in arrays.items()},
                "topology": self.layout, "named_parameters": {
                    n: dict(shape=list(p.shape), dtype=str(p.dtype), requires_grad=p.requires_grad,
                            sha256=array_sha256(p.detach().cpu().numpy())) for n, p in model.named_parameters()},
                "threads": dict(intra=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                                dataloader=run.config["num_workers"],
                                environment={k: os.environ.get(k) for k in (
                                    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}),
                **model.embedding_summary()["class_time"],
            })
        with np.load(self.root / "init.npz", allow_pickle=False) as arrays:
            self.initial = {name: arrays[name] for name in TABLES}
            self.initial_base = {name: arrays[name] for name in frozen_base.BASE if name in arrays}
        if self.frozen:
            require({name: array_sha256(table) for name, table in self.initial_base.items()},
                    run.config["class_time_parent"]["hashes"], "initial frozen arrays")
        self.previous = table_arrays(self.module)
        parameters = {id(param) for group in optimizer.param_groups for param in group["params"]}
        if any(id(param) not in parameters or not param.requires_grad for param in (
            self.module.st_table, self.module.pe_table
        )) or self.module.class_ids.requires_grad or id(self.module.class_ids) in parameters:
            raise ValueError("ST requires trainable ST and PE and a fixed label buffer")
        self.first_batch = None
        self.shape_hook = None

    def capture_shapes(self, module, inputs, output):
        shape = list(output.shape)
        self.first_batch["shapes"] = {"base": list(inputs[0].shape), "ST": shape[:-1] + [module.st_table.shape[-1]],
                                      "PE": shape[:-1] + [8], "hidden": shape}
        self.shape_hook.remove()
        self.shape_hook = None

    def begin_epoch(self):
        self.updates = []
        self.hour_hits = np.zeros(48, dtype=np.int64)
        self.position_hits = np.zeros(12, dtype=np.int64)

    def record_batch(self, batch, *, epoch, step_index):
        from MSTT.data.dataset import time_features
        from MSTT.model.embedding import replacement_time_indices
        from MSTT.time_tables import joint_hour_index

        slot, _ = time_features(batch, 12, steps_per_day=288)
        slot, day = replacement_time_indices(slot, batch.get("day_type"), batch["x"].shape[0], 12, 288)
        rows = joint_hour_index(slot, day)
        hits = torch.bincount(rows.reshape(-1), minlength=48).numpy()
        self.hour_hits += hits
        self.position_hits += int(rows.shape[0]) * N_NODES
        if epoch == 0 and step_index == 0:
            self.first_batch = {
                "epoch": 0, "step_index": 0, "label_manifest_sha256": self.manifest_sha,
                "class_sizes": self.sizes.tolist(), "class_count": int(self.sizes.size),
                "arranged_rest_hour_rows": np.flatnonzero(hits).tolist(),
                "day_type_range": [int(day.min()), int(day.max())],
                "history_slot_range": [int(slot.min()), int(slot.max())], "positions": list(range(12)),
                "optimizer": {"ST": True, "PE": True, "NID": not self.frozen, "class_ids": False},
            }
            self.shape_hook = self.module.register_forward_hook(self.capture_shapes)

    def check_first_gradients(self):
        self.verify_labels()
        if "shapes" not in self.first_batch:
            raise ValueError("first real training batch did not call the ST + PE8 module")
        gradients = {}
        parameters = dict(self.module.named_parameters())
        if self.model.config.d_model == 80:
            parameters["tod"] = self.model.embedding.time_tables.tod
        if self.model.config.d_model in (80, 112):
            parameters["nid"] = self.model.embedding.node_embedding.weight
        for name, param in parameters.items():
            touched = self.first_batch["arranged_rest_hour_rows"] if name == "st_table" else None
            grad = param.grad
            if grad is None or not bool(grad.isfinite().all()):
                raise ValueError(f"first real batch has a missing or nonfinite {name} gradient")
            selected = grad if touched is None else grad[:, touched, :]
            if not bool(selected.ne(0).any()):
                raise ValueError(f"first real batch has no nonzero gradient on visited {name} rows")
            gradients[name] = {"finite": True, "l2": float(grad.norm()), "visited_l2": float(selected.norm())}
        self.first_batch["preclip_gradients"] = gradients
        self.first_batch["topology"] = frozen_base.topology(self.model, self.optimizer, self.run.config)
        atomic_json(self.root / "first_batch.json", self.first_batch)

    def verify_labels(self):
        labels = self.module.class_ids.detach().cpu().numpy()
        require(array_sha256(labels), self.run.config["class_time_ids_array_sha256"], "live ST label hash")

    @torch.no_grad()
    def before_step(self, step):
        self.weights = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        self.sample = dict(step=step, parameters={})
        for name, p in self.model.named_parameters():
            grad = p.grad
            if not p.requires_grad:
                require(grad is None, True, name)
            row = dict(preclip_l2=None if grad is None else float(grad.norm()))
            if grad is not None and name.endswith(".qkv.weight"):
                row["qkv_preclip_l2"] = [float(t.norm()) for t in grad.chunk(3)]
            if grad is not None and name.startswith("class_time."):
                row["nonzero_rows"] = int(grad.ne(0).any(-1).sum())
            self.sample["parameters"][name] = row

    @torch.no_grad()
    def after_step(self, norm, scale, skipped):
        for name, p in self.model.named_parameters():
            delta = float((p - self.weights[name]).norm())
            if not p.requires_grad:
                require(delta, 0., f"frozen update {name}")
            self.sample["parameters"][name]["update_l2"] = delta
            if name.endswith(".qkv.weight"):
                self.sample["parameters"][name]["qkv_update_l2"] = [
                    float(t.norm()) for t in (p-self.weights[name]).chunk(3)]
        self.sample.update(preclip_norm=norm, clip_scale=scale, skipped=skipped)
        self.updates.append(self.sample)
        self.weights.clear()

    def end_epoch(self, epoch, train_windows):
        self.verify_labels()
        st = self.sizes[:, None] * self.hour_hits[None, :]
        expected = train_windows * 12 * N_NODES
        require(int(st.sum()), expected, "ST epoch token count")
        require(self.position_hits.tolist(), [train_windows * N_NODES] * 12, "PE8 epoch token count")
        current = table_arrays(self.module)
        summary = {}
        for name, table in current.items():
            summary[name] = {
                "rms": float(np.sqrt(np.mean(table ** 2))), "l2": float(np.linalg.norm(table)),
                "delta_l2_from_init": float(np.linalg.norm(table - self.initial[name])),
                "delta_l2_from_previous_epoch": float(np.linalg.norm(table - self.previous[name])),
                "array_sha256": array_sha256(table),
            }
        self.previous = current
        record = {
            "topology": frozen_base.topology(self.model, self.optimizer, self.run.config),
            "updates": self.updates,
            "base_l2": {name: float(self.model.get_parameter(name).detach().norm())
                        for name in sorted(frozen_base.BASE[k][0] for k in self.initial_base)},
            "base_max_abs_change": {
                name: float(np.max(np.abs(self.model.get_parameter(frozen_base.BASE[name][0]).detach().cpu().numpy()-val)))
                for name, val in self.initial_base.items()},
            "unchanged_ST_cells": np.argwhere(np.all(current["st_table"] == self.initial["st_table"], axis=-1)).tolist(),
            "epoch": epoch, "windows": train_windows, "tokens_per_table": expected,
            "label_manifest_sha256": self.manifest_sha, "class_sizes": self.sizes.tolist(),
            "ST_hits": st.tolist(), "PE_hits": self.position_hits.tolist(),
            "unvisited_ST_cells": np.argwhere(st == 0).tolist(), "tables": summary,
        }
        if (epoch + 1) % 10 == 0:
            path = self.root / f"epoch_{epoch:03d}.npz"
            snapshot = dict(current)
            if self.model.config.d_model == 80 and epoch == 99:
                snapshot.update(nid=self.model.embedding.node_embedding.weight.detach().cpu().numpy(),
                                tod=self.model.embedding.time_tables.tod.detach().cpu().numpy())
            atomic_npz(path, **snapshot)
            record["tables_file_sha256"] = file_sha256(path)
        atomic_json(self.root / f"epoch_{epoch:03d}.json", record)


def archive_errors(root, labels, status):
    from MSTT.config import STATE_CHANNELS

    groups = [np.flatnonzero(labels == k) for k in range(int(labels.max()) + 1)]
    output = {}
    for role, directory, sha in (
        ("best_by_inflow", root, status["checkpoint_sha"]),
        ("best_by_loss", root / "by_loss", status["loss_sha"]),
    ):
        if role == "best_by_loss" and status["same_epoch"]:
            output[role] = {"checkpoint_sha256": sha, "same_predictions_as": "best_by_inflow"}
            continue
        splits = {}
        for split in ("validation", "test"):
            per_seed = {}
            for seed in EVAL_SEEDS:
                path = directory / "predictions" / f"seed_{seed}" / f"{split}.npz"
                identity = read_json(path.with_suffix(".identity.json"))
                require((identity["checkpoint_sha256"], identity["seed"], identity["split"]),
                        (sha, seed, split), f"{path} identity")
                with np.load(path, allow_pickle=False) as arrays:
                    pred = arrays["pred_raw"].reshape(-1, N_NODES, 4)
                    target = arrays["y_raw"].reshape(-1, N_NODES, 4)
                    require(pred.shape, target.shape, f"{path} prediction shape")
                    require(len(pred), identity["sample_count"], f"{path} window count")
                    absolute = np.abs(pred - target)
                if not np.isfinite(absolute).all():
                    raise ValueError(f"{path} contains nonfinite absolute errors")
                per_seed[str(seed)] = [
                    {"class_id": k, "roads": len(roads), "windows": len(pred), "count_per_channel": len(pred) * len(roads),
                     "absolute_error_sum": dict(zip(STATE_CHANNELS, absolute[:, roads, :].sum((0, 1), dtype=np.float64).tolist())),
                     "mae": dict(zip(STATE_CHANNELS, absolute[:, roads, :].mean((0, 1), dtype=np.float64).tolist()))}
                    for k, roads in enumerate(groups)
                ]
            pooled = []
            for k in range(len(groups)):
                rows = [seed_rows[k] for seed_rows in per_seed.values()]
                count = sum(row["count_per_channel"] for row in rows)
                totals = {name: sum(row["absolute_error_sum"][name] for row in rows) for name in STATE_CHANNELS}
                pooled.append({"class_id": k, "count_per_channel": count, "absolute_error_sum": totals,
                               "mae": {name: val / count for name, val in totals.items()}})
            splits[split] = {"per_seed": per_seed, "pooled": pooled}
        output[role] = {"checkpoint_sha256": sha, **splits}
    return output


def finish_evidence(directory, config, status):
    from MSTT.run_contract import _torch_load

    manifest, labels, _ = verify_binding(config, TASK, RATE)
    root = directory / EVIDENCE
    for role, filename in WINNERS:
        path = directory / filename
        payload = _torch_load(path)
        assert_checkpoint(payload, config, labels, manifest, role=role)
        tables = {name: payload["model_state_dict"][f"class_time.{name}"].detach().cpu().numpy() for name in TABLES}
        snapshot = root / f"{role}.npz"
        atomic_npz(snapshot, **tables)
        atomic_json(root / f"{role}.json", {
            "epoch": payload["epoch"], "role": role, "checkpoint_sha256": file_sha256(path),
            "label_manifest_sha256": config["class_time_manifest_sha256"], "npz_sha256": file_sha256(snapshot),
        })
    atomic_json(directory / CLASS_ERRORS, {
        "frequency": manifest["frequency"], "label_manifest_sha256": config["class_time_manifest_sha256"],
        "roles": archive_errors(directory, labels, status),
    })


def verify_evidence(directory, config, meta, status, epochs):
    from MSTT.run_contract import _torch_load

    manifest, labels, _ = verify_binding(config, TASK, RATE, package_dir=directory / SNAPSHOT)
    sha = config["class_time_manifest_sha256"]
    require(meta["class_time_binding"], binding_fields(manifest, sha) | {
        "class_time_config_sha256": config["class_time_config_sha256"],
        "class_time_manifest_path": config["class_time_manifest_path"],
    }, "metadata classification binding")
    require(meta["graph"]["graph_sha256"], manifest["graph_sha256"], "run graph identity")
    require(meta["split_manifest_sha256"], manifest["split_manifest_sha256"], "run split identity")
    require(meta["evaluation_sampling_seeds"], list(EVAL_SEEDS), "run evaluation seeds")
    require(epochs, 100, "ST training length")
    architecture = meta["architecture"]
    width = config["d_model"]
    for key, value in {
        "d_model": width, "block_order": ["T", "S", "FFN"], "temporal_num_heads": 4, "spatial_num_heads": 4,
        "temporal_head_dim": width//4, "spatial_head_dim": width//4,
        "ffn_projections": {"gate": [width, 176], "value": [width, 176], "output": [176, width]},
        "head_projection": [12*width, 4],
        "projection_mlp": {"input_dim": width+4, "hidden_dim": 32, "output_dim": 4, "joint_obs_lower_bound": False},
    }.items():
        require(architecture[key], value, f"ST architecture {key}")
    require(architecture["total_parameters"], meta["parameter_count"], "model parameter count")
    embedding = architecture["embedding"]
    widths, slices = channels(config)
    require(embedding["concat_widths"], widths, "embedding widths")
    require(embedding["class_time"]["slices"], slices, "embedding slices")
    require(meta["parameter_count"], parameter_total(config), "expected parameter count")
    require((embedding["adaptive"]["enabled"], embedding["adaptive"]["parameters"]), (False, 0), "adaptive parameters")
    tail = len(manifest["class_sizes"]) * 48 * config["class_time_dim"] + 12 * config["window_position_dim"]
    require(embedding["class_time"]["parameters"], tail, "tail parameters")
    root = directory / EVIDENCE
    first = read_json(root / "first_batch.json")
    parent = config.get("class_time_parent")
    require(first["optimizer"], dict(NID=not parent, ST=True, PE=True, class_ids=False), "optimizer membership")
    if parent:
        lineage = read_json(root / "freeze_lineage.json")
        require(lineage["parent"], parent, "lineage")
        require(lineage["copied"], parent["hashes"], "copied hashes")
        init = read_json(root / "init.json")
        layout = init["topology"]
        require(first["topology"], layout, "first batch freeze checks")
        require(meta["trainable_parameters"], parameter_total(config)-25184, "trainable parameters")
        require(meta["frozen_parameters"], 25184, "frozen parameters")
        for name, (key, _) in frozen_base.BASE.items():
            require(lineage["comparisons"][name], dict(equal=True, max_abs=0., requires_grad=False, name=key), key)
            require(init["initial_array_hashes"][name], parent["hashes"][name], name)
        last = read_json(root / "last.json")
        require((last["epoch"], last["evidence"]), (99, layout), "last checkpoint")
        if (directory / "last_checkpoint.pt").exists():
            require(file_sha256(directory / "last_checkpoint.pt"), last["checkpoint_sha256"], "last checkpoint SHA")
    dims = dict(base=config["base_embedding_dim"], hidden=width, ST=config["class_time_dim"], PE=8)
    require(first["shapes"], {k: [config["batch_size"], 12, N_NODES, d] for k, d in dims.items()}, "first real batch")
    if width == 80:
        require((meta["trainable_parameters"], meta["frozen_parameters"]), (meta["parameter_count"], 0),
                "all parameters trainable")
        require(meta["d80_parameters"]["total"], meta["parameter_count"], "D80 metadata")
        with np.load(root / "epoch_099.npz", allow_pickle=False) as last:
            require(set(last.files), {*TABLES, "nid", "tod"}, "last table set")
            for name, shape in (("nid", (N_NODES, 16)), ("tod", (288, 8))):
                require(last[name].shape, shape, f"last {name}")
    if width in (80, 112) or parent:
        gradients = TABLES if parent else (*TABLES, "nid")
        if width == 80:
            gradients += ("tod",)
        for name in gradients:
            gradient = first["preclip_gradients"][name]
            require(gradient["finite"] and gradient["visited_l2"] > 0, True, f"gradient {name}")
        initial = read_json(root / "init.json")["initial_array_hashes"]
        with np.load(root / "init.npz") as arrays:
            names = (*TABLES, "nid", "tod") if width == 80 else (*TABLES, "nid", "tod", "jointhour")
            if width == 80:
                require(set(arrays.files), set(names), "initial table set")
            for name in names:
                require(array_sha256(arrays[name]), initial[name], f"initial {name}")
    for name in ("init", "first_batch"):
        require(read_json(root / f"{name}.json")["label_manifest_sha256"], sha, name)
    require(read_json(root / "init.json")["npz_sha256"], file_sha256(root / "init.npz"), "ST initialization")
    require(sorted(path.name for path in root.glob("epoch_*.json")),
            [f"epoch_{epoch:03d}.json" for epoch in range(epochs)], "ST evidence epoch coverage")
    train_windows = meta["sample_counts"]["train"]
    sizes = manifest["class_sizes"]
    for epoch in range(epochs):
        record = read_json(root / f"epoch_{epoch:03d}.json")
        if parent:
            require(record["topology"], layout, f"epoch {epoch} frozen base")
            require(record["base_max_abs_change"], dict.fromkeys(frozen_base.BASE, 0.), "frozen drift")
            require(bool(record["updates"]), True, "missing update evidence")
            for sample in record["updates"]:
                for name in frozen_base.NAMES:
                    require(sample["parameters"][name], dict(preclip_l2=None, update_l2=0.), name)
        st = np.asarray(record["ST_hits"])
        require(record["epoch"], epoch, "ST epoch index")
        require(record["label_manifest_sha256"], sha, "ST epoch label identity")
        require(record["windows"], train_windows, "ST epoch windows")
        require(st.shape, (len(sizes), 48), "ST epoch lookup shape")
        require(int(st.sum()), train_windows * 12 * N_NODES, "ST epoch lookup total")
        require(record["PE_hits"], [train_windows * N_NODES] * 12, "PE8 epoch lookup total")
        if (epoch + 1) % 10 == 0:
            require(record["tables_file_sha256"], file_sha256(root / f"epoch_{epoch:03d}.npz"), "epoch table snapshot")
    errors = read_json(directory / CLASS_ERRORS)
    require((errors["label_manifest_sha256"], errors["frequency"]), (sha, manifest["frequency"]), "class error identity")
    for (role, filename), sha_field in zip(WINNERS, ("checkpoint_sha", "loss_sha")):
        payload = _torch_load(directory / filename)
        assert_checkpoint(payload, config, labels, manifest, role=role)
        require(payload["model_parameter_count"], meta["parameter_count"], f"{role} model parameter count")
        if parent:
            require(payload["base_evidence"], layout, role)
        state = payload["model_state_dict"]
        snapshot = read_json(root / f"{role}.json")
        require((snapshot["label_manifest_sha256"], snapshot["checkpoint_sha256"], snapshot["epoch"], snapshot["role"]),
                (sha, status[sha_field], payload["epoch"], role), f"{role} table identity")
        require(snapshot["npz_sha256"], file_sha256(root / f"{role}.npz"), f"{role} table file")
        with np.load(root / f"{role}.npz", allow_pickle=False) as arrays:
            for name in TABLES:
                require(array_sha256(arrays[name]), array_sha256(state[f"class_time.{name}"].cpu().numpy()),
                        f"{role} {name} array")
        role_errors = errors["roles"][role]
        require(role_errors["checkpoint_sha256"], status[sha_field], f"{role} class errors")
        if role == "best_by_loss" and status["same_epoch"]:
            require(role_errors["same_predictions_as"], "best_by_inflow", "shared winner")
            continue
        for split in ("validation", "test"):
            require(set(role_errors[split]["per_seed"]), set(map(str, EVAL_SEEDS)), f"{role} {split} class metric seeds")
            for data in role_errors[split]["per_seed"].values():
                require([row["count_per_channel"] for row in data],
                        [n * status["counts"][split] for n in sizes], f"{role} {split} class metric denominators")
