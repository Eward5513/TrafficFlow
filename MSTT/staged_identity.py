"""Training evidence for the staged NID -> TID run (fixed 80-d layout).

Stage A trains the road table (NID, slice 32:48) with the shared layers; the week table (TID, 48:64)
is an all-zero, frozen, not-looked-up slot. Stage B starts from stage A's selected checkpoint, freezes
the road table, and trains the week table together with the shared layers. STID (64:80) is always zero.

``identity_runtime`` dispatches here when ``pretrain_id_axis=staged_nid_tid``. Every record is addressed
by table name (``road`` or ``week``): lookup counts, updates, snapshots and frozen-state checks keep the
two axes separate. Files live under ``<run>/monitoring/identity``.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from MSTT.identity_runtime import (
    IDENTITY_TABLE_INTERVAL,
    ZERO_UPDATE,
    _array_sha256,
    _atomic_npy,
    _atomic_npz,
    _check_calendar,
    _check_nodes,
    _read_day_index,
    _row_group,
    _support_arrays,
    _week_slots,
    centered_spectrum,
    identity_root,
)
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.atomic_io import atomic_write_json

ROAD_KEY = "embedding.node_embedding.weight"
WEEK_KEY = "embedding.week_embedding.weight"
TABLE_KEYS = {"road": ROAD_KEY, "week": WEEK_KEY}
ROAD_ROWS_NOTE = "road counts have length N: each window gives every road 12 history lookups"
WEEK_ROWS_NOTE = "week counts have length 2016: 12 history hits and 1 target hit per window; roads are not multiplied in"
HANDOFF_ATOL = 1e-6
SHARED_MODULE_PREFIXES = (
    "embedding.value_mlps.0", "embedding.value_mlps.1", "embedding.value_mlps.2", "embedding.value_mlps.3",
    "embedding.auxiliary_gate", "blocks.0.temporal", "blocks.0.spatial", "blocks.0.ffn", "head", "projection",
)


# ------------------------------------------------------------------ small helpers
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_sha256(array: np.ndarray) -> str:
    return _array_sha256(np.asarray(array, dtype=np.float32))


def _stage(model) -> str:
    return str(model.embedding.staged_stage)


def _table(model, which: str) -> torch.nn.Parameter:
    return model.embedding.identity_parameter(which)


def _numpy(parameter: torch.Tensor) -> np.ndarray:
    return parameter.detach().cpu().numpy().astype(np.float32, copy=True)


def _logical_module(name: str) -> str:
    for prefix in SHARED_MODULE_PREFIXES:
        if name == prefix or name.startswith(prefix + "."):
            return prefix
    return name.split(".", 1)[0]


def shared_state_hashes(state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    """SHA256 per logical shared module. Both identity tables are excluded."""
    digests: dict[str, Any] = {}
    for name in sorted(state):
        if name in (ROAD_KEY, WEEK_KEY):
            continue
        module = _logical_module(name)
        digest = digests.setdefault(module, hashlib.sha256())
        array = np.ascontiguousarray(state[name].detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(str(tuple(array.shape)).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return {module: digest.hexdigest() for module, digest in digests.items()}


def parameter_groups(model) -> dict[str, dict[str, Any]]:
    report = model.staged_parameter_report()
    return {key: report[key] for key in ("shared", "road", "week", "all")}


def _shared_trainable(model) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, param) for name, param in model.named_parameters()
        if name not in (ROAD_KEY, WEEK_KEY) and param.requires_grad
    ]


def group_states(model) -> dict[str, str]:
    stage = _stage(model)
    return {
        "shared": "trainable",
        "road": "trainable" if stage == "nid" else "frozen",
        "week": "not_enabled" if stage == "nid" else "trainable",
    }


# ------------------------------------------------------------------ parent / child handoff
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReimplementationError(f"staged handoff: {message}")


def node_mapping_sha256(run) -> str:
    return file_sha256(Path(run.package["node_mapping"]))


def lineage_record(run, model) -> dict[str, Any]:
    cfg = run.config
    return {
        "stage": _stage(model),
        "experiment_id": cfg.get("experiment_id"),
        "run_id": cfg.get("run_id"),
        "dataset_id": cfg.get("dataset_id"),
        "penetration": run.rate,
        "task": run.task.name,
        "model_seed": int(cfg["model_seed"]),
        "train_sampling_seed": int(cfg["train_sampling_seed"]),
        "evaluation_sampling_seeds": [int(item) for item in cfg["evaluation_sampling_seeds"]],
        "physical_definition_version": cfg.get("physical_definition_version"),
        "state_normalization_sha256": run.package["state_normalization_sha256"],
        "split_manifest_sha256": run.package["split_manifest_sha256"],
        "graph_sha256": run.graph_info["graph_sha256"],
        "node_mapping_sha256": node_mapping_sha256(run),
        "data_file_sha256": getattr(run, "data_file_sha256", None),
        "input_normalization_mode": cfg.get("input_normalization_mode"),
        "input_normalization_sha256": cfg.get("input_normalization_sha256") or "",
        "parent_checkpoint": cfg.get("staged_parent_checkpoint") or "",
        "parent_sha256": cfg.get("staged_parent_sha256") or "",
        "parent_run_id": cfg.get("staged_parent_run_id") or "",
    }


_LINEAGE_MATCH = (
    "dataset_id", "penetration", "task", "model_seed", "train_sampling_seed", "evaluation_sampling_seeds",
    "physical_definition_version", "state_normalization_sha256", "split_manifest_sha256", "graph_sha256",
    "node_mapping_sha256", "data_file_sha256", "input_normalization_mode", "input_normalization_sha256",
)


def load_parent(run, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate stage A's selected checkpoint against this stage-B run and read it on the CPU."""
    from MSTT.config import model_config_from_saved, model_values_equal
    from MSTT.trainer import _effective_model_config, earliest_minimum, run_is_complete
    from reimplementation.common.utils.checkpoint import load_checkpoint

    path = Path(str(cfg.get("staged_parent_checkpoint") or ""))
    _require(bool(str(path)) and path.is_file(), f"parent checkpoint {str(path)!r} is missing")
    _require(path.name == "best_checkpoint.pt", f"parent must be the validation-inflow winner, got {path.name}")
    expected = str(cfg.get("staged_parent_sha256") or "")
    digest = file_sha256(path)
    _require(bool(expected) and digest == expected, f"parent checkpoint sha256 {digest} != recorded {expected!r}")
    parent_dir = path.parent
    _require(
        str(cfg.get("staged_parent_run_dir") or "") in ("", parent_dir.as_posix()),
        f"parent run dir {parent_dir.as_posix()} != recorded {cfg.get('staged_parent_run_dir')!r}",
    )
    _require(run_is_complete(parent_dir), f"parent run {parent_dir} is not a completed format-2 run")
    payload = load_checkpoint(path, map_location="cpu")
    _require(payload.get("selection_rule") == "best_by_inflow", f"parent selection rule {payload.get('selection_rule')!r}")
    history = json.loads((parent_dir / "training_history.json").read_text(encoding="utf-8"))
    selected = earliest_minimum(history, "selection_value")
    _require(
        int(payload["epoch"]) == int(selected["epoch"]),
        f"parent checkpoint epoch {payload['epoch']} is not the history's best-inflow epoch {selected['epoch']}",
    )
    _require(len(history) == int(cfg["epochs"]), f"parent trained {len(history)} epochs, expected {cfg['epochs']}")
    saved_config = payload["config"]
    parent_model = model_config_from_saved(saved_config)
    child_model = run.model_config.to_dict()
    _require(str(parent_model.get("staged_id_stage")) == "nid", "parent is not a stage-A (nid) run")
    parent_view = _effective_model_config(parent_model)
    child_view = _effective_model_config(child_model)
    diff = {}
    for key in sorted(set(parent_view) | set(child_view)):
        if key == "staged_id_stage":
            continue
        if key not in parent_view or key not in child_view or not model_values_equal(parent_view[key], child_view[key]):
            diff[key] = (parent_view.get(key, "<missing>"), child_view.get(key, "<missing>"))
    _require(not diff, f"model fields differ besides staged_id_stage: {diff}")
    lineage_path = parent_dir / "monitoring/identity/staged_lineage.json"
    _require(lineage_path.is_file(), "parent staged_lineage.json is missing")
    parent_lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    state = payload["model_state_dict"]
    week = state[WEEK_KEY].detach().cpu()
    _require(bool((week == 0).all()), "parent week table is not all zero")
    road = state[ROAD_KEY].detach().cpu().numpy().astype(np.float32, copy=True)
    result = {
        "path": path.as_posix(),
        "run_dir": parent_dir.as_posix(),
        "run_id": str(saved_config.get("run_id") or parent_dir.name),
        "sha256": digest,
        "epoch": int(payload["epoch"]),
        "epoch_no": int(payload["epoch"]) + 1,
        "history_epochs": len(history),
        "final_epoch": int(history[-1]["epoch"]),
        "selection_value": float(selected["selection_value"]),
        "validation_inflow_mae": float(selected.get("val_inflow_mae", selected["selection_value"])),
        "state": state,
        "config": saved_config,
        "lineage": parent_lineage,
        "road": road,
        "road_sha256": table_sha256(road),
        "model_config": parent_model,
        "data_file_sha256": payload.get("data_file_sha256"),
        "normalization_sha256": payload.get("normalization_sha256"),
        "graph_sha256": payload.get("graph_sha256"),
        "physical_definition_version": payload.get("physical_definition_version"),
        "train_sampling_seed": int(payload.get("train_sampling_seed", -1)),
        "model_seed": int(payload.get("model_seed", -1)),
    }
    return result


def check_parent_lineage(run, model, parent: Mapping[str, Any]) -> dict[str, Any]:
    """Parent and child must share the dataset, seeds, scalers, graph, and data files."""
    child = lineage_record(run, model)
    stored = parent["lineage"]
    mismatches = {}
    for key in _LINEAGE_MATCH:
        if stored.get(key) != child.get(key):
            mismatches[key] = (stored.get(key), child.get(key))
    _require(not mismatches, f"parent and child lineage differ: {mismatches}")
    _require(int(parent["epoch"]) >= 0, "parent epoch is missing")
    return {"parent": {key: stored.get(key) for key in _LINEAGE_MATCH}, "child_matches": True}


def prepare_child(run, model, cfg: Mapping[str, Any], run_dir: Path, *, resuming: bool) -> dict[str, Any] | None:
    """Stage B entry. Load and verify the parent, then (fresh start only) copy it in strictly.

    A resumed B run takes its weights from its own ``last_checkpoint.pt``; the parent is only
    re-read to confirm it is the same file and to keep its road table for the frozen checks.
    """
    if _stage(model) != "tid":
        if any(str(cfg.get(key) or "") for key in ("staged_parent_checkpoint", "staged_parent_sha256")):
            raise ReimplementationError("stage A trains from scratch and takes no parent checkpoint")
        return None
    parent = load_parent(run, cfg)
    if resuming:
        check_parent_lineage(run, model, parent)
        install_parent_reference(model, parent)
        return {"resumed": True, "parent_sha256": parent["sha256"]}
    apply_parent(run, model, parent, run_dir)
    return {"resumed": False, "parent_sha256": parent["sha256"]}


def install_parent_reference(model, parent: Mapping[str, Any]) -> None:
    """Keep the frozen parent road table for the per-epoch and final identity checks."""
    model._staged_parent = {
        "road": np.asarray(parent["road"], dtype=np.float32),
        "road_sha256": parent["road_sha256"],
        "checkpoint_sha256": parent["sha256"],
        "run_dir": parent["run_dir"],
        "run_id": parent["run_id"],
        "epoch": int(parent["epoch"]),
    }


def apply_parent(run, model, parent: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
    """Strict load of the selected stage-A checkpoint, then the stage freeze, then the equality check."""
    lineage = check_parent_lineage(run, model, parent)
    # strict=True: key set and shapes must be identical. Nothing is skipped.
    model.load_state_dict(parent["state"], strict=True)
    model.embedding.apply_stage_freeze()
    install_parent_reference(model, parent)
    _require(not _table(model, "road").requires_grad, "road table is not frozen after the load")
    _require(_table(model, "week").requires_grad, "week table is not trainable after the load")
    _require(bool((_table(model, "week") == 0).all()), "week table did not start from zero")
    report = handoff_check(run, model, parent)
    report["lineage"] = lineage
    root = identity_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "handoff.json", report)
    print(
        f"[MSTT] staged_handoff parent_epoch={parent['epoch']} parent_sha256={parent['sha256'][:12]} "
        f"max_abs_final={report['max_abs_diff']['final_pred']:.3e} max_abs_raw={report['max_abs_diff']['raw_pred']:.3e} "
        f"road_sha256={parent['road_sha256'][:12]}",
        flush=True,
    )
    return report


@torch.no_grad()
def handoff_check(run, child, parent: Mapping[str, Any]) -> dict[str, Any]:
    """Selected stage-A checkpoint versus the freshly loaded stage-B model before any update.

    Both models are in eval mode on the same real validation batch (sampling seed 42, first batch).
    The four embedding segments and the raw and projected outputs must agree to numeric precision.
    """
    from MSTT.data.dataset import time_features
    from MSTT.model import MSTT, MSTTConfig
    from MSTT.trainer import move_batch
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    device = run.device
    parent_config = MSTTConfig.from_mapping(parent["model_config"])
    # Building a second model must not move the random stream the training run will use.
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    reference = MSTT(parent_config, run.graph, target_mean=run.mean_y, target_std=run.std_y).to(device)
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    reference.load_state_dict(parent["state"], strict=True)
    was_training = child.training
    child.eval()
    reference.eval()
    seed, loader = next(iter(iter_sampling_loaders(run.loaders["validation"])))
    batch = move_batch(next(iter(loader)), device)
    tod, dow = time_features(batch, child.config.input_window, steps_per_day=child.config.steps_per_day)
    embedded_child = child.embedding(batch["x"], tod, dow)
    embedded_parent = reference.embedding(batch["x"], tod, dow)
    segments = {}
    for name, start, stop in (("value", 0, 32), ("nid", 32, 48), ("tid", 48, 64), ("stid", 64, 80)):
        segments[name] = float((embedded_child[..., start:stop] - embedded_parent[..., start:stop]).abs().max())
    outputs_child = child.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"))
    outputs_parent = reference.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"))
    max_abs = {
        "raw_pred": float((outputs_child["raw_pred"] - outputs_parent["raw_pred"]).abs().max()),
        "final_pred": float((outputs_child["final_pred"] - outputs_parent["final_pred"]).abs().max()),
        "embedding": max(segments.values()),
    }
    modules_parent = shared_state_hashes(parent["state"])
    modules_child = shared_state_hashes(child.state_dict())
    module_rows = {
        name: {"parent_selected": modules_parent[name], "child_initial": modules_child.get(name),
               "equal": modules_parent[name] == modules_child.get(name)}
        for name in modules_parent
    }
    dtype_eps = float(torch.finfo(embedded_child.dtype).eps)
    scale = max(1.0, float(outputs_parent["final_pred"].abs().max()))
    tolerance = max(HANDOFF_ATOL, dtype_eps * scale)
    ok = (
        all(value <= tolerance for value in max_abs.values())
        and all(row["equal"] for row in module_rows.values())
        and set(modules_child) == set(modules_parent)
    )
    child.train(was_training)
    del reference
    report = {
        "status": "ok" if ok else "failed",
        "parent_checkpoint": parent["path"],
        "parent_sha256": parent["sha256"],
        "parent_epoch_index": int(parent["epoch"]),
        "parent_epoch_no": int(parent["epoch"]) + 1,
        "parent_final_epoch_index": int(parent["final_epoch"]),
        "parent_is_selected_not_last": int(parent["epoch"]) != int(parent["final_epoch"]),
        "parent_validation_inflow_mae": parent["validation_inflow_mae"],
        "parent_road_sha256": parent["road_sha256"],
        "child_road_sha256": table_sha256(_numpy(_table(child, "road"))),
        "road_equal": bool(np.array_equal(_numpy(_table(child, "road")), parent["road"])),
        "week_all_zero_at_start": bool((_table(child, "week") == 0).all()),
        "batch_sampling_seed": int(seed),
        "batch_size": int(batch["x"].shape[0]),
        "mode": "eval",
        "dtype": str(embedded_child.dtype),
        "tolerance": tolerance,
        "max_abs_diff": max_abs,
        "embedding_segment_max_abs_diff": segments,
        "shared_modules": module_rows,
    }
    if not ok:
        atomic_write_json(identity_root(run.run_dir) / "handoff.json", report)
        raise ReimplementationError(f"staged handoff check failed: {max_abs} modules_equal="
                                    f"{ {k: v['equal'] for k, v in module_rows.items()} }")
    return report


def describe_structure(model, run_dir: Path) -> dict[str, Any]:
    """Print and store the shapes and parameter counts of the built model object."""
    block = model.blocks[0]
    ffn = block.ffn
    first, last = model.projection.mlp[0], model.projection.mlp[-1]
    embedding = model.embedding
    structure = {
        "stage": _stage(model),
        "d_model": int(model.config.d_model),
        "embedding_slices": {"value": [0, 32], "nid": [32, 48], "tid": [48, 64], "stid": [64, 80]},
        "road_table": list(_table(model, "road").shape),
        "week_table": list(_table(model, "week").shape),
        "stid_parameters": 0,
        "heads": {
            "temporal": [int(block.temporal.num_heads), int(block.temporal.head_dim)],
            "spatial": [int(block.spatial.num_heads), int(block.spatial.head_dim)],
        },
        "ffn_in_gate": [int(ffn.w_gate.in_features), int(ffn.w_gate.out_features)],
        "ffn_in_value": [int(ffn.w_value.in_features), int(ffn.w_value.out_features)],
        "ffn_out": [int(ffn.w_out.in_features), int(ffn.w_out.out_features)],
        "head": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
        "projection": [int(first.in_features), int(first.out_features), int(last.out_features)],
        "parameters": parameter_groups(model),
        "embedding_dropout": {"p": float(embedding.dropout.p), "scope": embedding.dropout_scope, "applied": "once on the 80-d concat"},
        "requires_grad": {
            "road": bool(_table(model, "road").requires_grad), "week": bool(_table(model, "week").requires_grad),
        },
    }
    if structure["ffn_in_gate"] != [80, 160] or structure["ffn_out"] != [160, 80] or structure["head"] != [960, 4] \
            or structure["projection"] != [84, 32, 4]:
        raise ReimplementationError(f"staged model widths are wrong: {structure}")
    root = identity_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "structure.json", structure)
    groups = structure["parameters"]
    print(
        f"[MSTT] staged_structure stage={structure['stage']} d_model=80 ffn={structure['ffn_in_gate']}->{structure['ffn_out']} "
        f"heads={structure['heads']['temporal']} head={structure['head']} projection={structure['projection']} "
        f"params shared={groups['shared']['total']}/{groups['shared']['trainable']} road={groups['road']['total']}/"
        f"{groups['road']['trainable']} week={groups['week']['total']}/{groups['week']['trainable']} "
        f"all={groups['all']['total']}/{groups['all']['trainable']} (total/trainable)",
        flush=True,
    )
    return structure


# ------------------------------------------------------------------ initialization
def save_initialization(model, run_dir: Path) -> dict[str, Any]:
    """Record both tables at the start of this stage (stage B: after the parent load)."""
    root = identity_root(run_dir)
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    parent = getattr(model, "_staged_parent", None)
    stage = _stage(model)
    built = {which: _numpy(_table(model, which)) for which in ("road", "week")}
    expected_road = built["road"] if parent is None else parent["road"]
    payload: dict[str, Any] = {
        "stage": stage,
        "tables": {},
        "parameters": parameter_groups(model),
        "shared_parameter_sha256": shared_state_hashes(model.state_dict()),
        "concat": model.embedding.identity_report(),
        "init": "trunc_normal_std_0.02_isolated_cpu_generator for road; zeros for week",
        "init_seed": int(model.embedding.identity_init_seed),
    }
    mismatches = []
    for which in ("road", "week"):
        path = tables / f"{which}_init.npy"
        values = built[which]
        wrote = False
        if path.is_file():
            saved = np.load(path)
            if which == "road" and stage == "tid":
                matches = bool(np.array_equal(saved, expected_road))
            elif which == "road":
                matches = saved.shape == values.shape and bool(np.array_equal(saved, values))
            else:
                matches = bool(np.array_equal(saved, values))
        else:
            _atomic_npy(path, values)
            wrote, matches = True, True
        if not matches:
            mismatches.append(which)
        payload["tables"][which] = {
            "shape": [int(values.shape[0]), int(values.shape[1])],
            "sha256": table_sha256(values),
            "wrote_init": wrote,
            "construction_matches_saved": bool(matches),
            "all_zero": bool((values == 0).all()),
            "state": group_states(model)[which],
            "spectrum": centered_spectrum(values) if which == "road" or bool(np.any(values)) else None,
        }
    atomic_write_json(root / "identity_init.json", payload)
    if mismatches:
        raise ReimplementationError(
            f"{tables} initial tables {mismatches} do not match this process; refusing to mix two starts in one run dir"
        )
    return payload


def prepare_support(run, model) -> dict[str, Any]:
    """Calendar, node order, and per-axis lookup support from the training split already in memory."""
    dataset = run.datasets["train"]
    manifest = json.loads((Path(dataset.data_root) / "split_manifest.json").read_text(encoding="utf-8"))
    days = [str(day) for day in manifest["train"]]
    per_day = _read_day_index(dataset, days)
    _check_calendar(dataset, days, per_day, steps_per_day=int(model.config.steps_per_day))
    node_ids = [str(item) for item in run.graph_info["node_ids"]]
    _check_nodes(run, model, dataset, node_ids)
    slots = _week_slots(dataset, int(model.config.steps_per_day))
    root = identity_root(run.run_dir)
    reports = {}
    for which in ("road", "week"):
        axis_root = root / which
        axis_root.mkdir(parents=True, exist_ok=True)
        if which == "week":
            _atomic_npy(axis_root / "week_slots_per_window.npy", slots.astype(np.int64))
        reports[which] = _support_arrays(run, dataset, days, per_day, slots, node_ids, which, root=axis_root)
        atomic_write_json(axis_root / "support_summary.json", reports[which])
    calendar = dataset._identity_calendar
    index_rows = {
        "road": {"rows": len(node_ids), "history_hits_per_road_per_epoch": int(reports["road"]["history_hits_min"]),
                 "note": ROAD_ROWS_NOTE},
        "week": {"rows": 7 * 288, "history_hits_total": int(reports["week"]["history_hits_total"]),
                 "note": WEEK_ROWS_NOTE},
    }
    summary = {
        "stage": _stage(model),
        "windows": int(slots.shape[0]),
        "windows_per_day": 277,
        "train_days": len(days),
        "calendar": calendar,
        "week_slot_encoding": "dow * 288 + tod; Monday 00:00 -> 0, Sunday 23:55 -> 2015",
        "cross_midnight_windows": 0,
        "cross_midnight_note": (
            "every training window lies inside one day: 277 windows per day, first start slot 0, "
            "last target slot 287, target = start + 11; history never crosses midnight"
        ),
        "node_index_to_edge_id": "nodes.csv in the road directory; verified equal to node_mapping.csv order",
        "axes": index_rows,
        "active_lookups": {
            "road": "enabled in both stages (stage B: frozen road is still looked up)",
            "week": "stage B only; stage A leaves an explicit zero slice and counts no week lookups",
        },
    }
    atomic_write_json(root / "support_summary.json", summary)
    atomic_write_json(root / "staged_lineage.json", lineage_record(run, model))
    return summary


# ------------------------------------------------------------------ first batch and per-step records
def _optimizer_index(optimizer) -> dict[int, float]:
    index: dict[int, float] = {}
    for group in optimizer.param_groups:
        for item in group["params"]:
            index[id(item)] = float(group["weight_decay"])
    return index


def assert_first_batch(run, model, batch, optimizer, loss_value: float) -> None:
    from MSTT.data.dataset import time_features

    embedding = model.embedding
    stage = _stage(model)
    if not math.isfinite(float(loss_value)):
        raise ReimplementationError(f"staged first batch loss is not finite: {loss_value}")
    road, week = _table(model, "road"), _table(model, "week")
    in_optimizer = _optimizer_index(optimizer)
    configured = float(run.config["weight_decay"])
    report: dict[str, Any] = {"stage": stage, "loss": float(loss_value), "finite_loss": True}
    shared = _shared_trainable(model)
    missing = [name for name, param in shared if param.grad is None]
    nonfinite = [name for name, param in shared if param.grad is not None and not bool(torch.isfinite(param.grad).all())]
    zero = [name for name, param in shared if param.grad is not None and float(param.grad.abs().max()) == 0.0]
    shared_norm = math.sqrt(sum(float((param.grad.float() ** 2).sum()) for _, param in shared if param.grad is not None))
    if missing or nonfinite or shared_norm <= 0.0:
        raise ReimplementationError(
            f"shared layers did not train on the first batch: missing={missing[:6]} nonfinite={nonfinite[:6]} norm={shared_norm}"
        )
    report["shared"] = {
        "trainable_tensors": len(shared), "grad_norm": shared_norm, "all_zero_grad_tensors": zero,
        "in_optimizer": all(id(param) in in_optimizer for _, param in shared),
    }
    if not report["shared"]["in_optimizer"]:
        raise ReimplementationError("a trainable shared parameter is not in the optimizer")

    def active_table(which: str, parameter, masks) -> dict[str, Any]:
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
            raise ReimplementationError(f"{which} table gradient is missing or non-finite on the first batch")
        decay = in_optimizer.get(id(parameter))
        if decay is None or decay != configured:
            raise ReimplementationError(f"{which} table weight decay {decay} != configured {configured}")
        gradient = parameter.grad.detach()
        hit = masks[which].to(device=gradient.device)
        if not bool(hit.any()) or float(gradient[hit].abs().sum()) <= 0.0:
            raise ReimplementationError(f"looked-up {which} rows received an all-zero gradient")
        unhit_max = None
        if which == "week" and bool((~hit).any()):
            unhit_max = float(gradient[~hit].abs().max())
            if unhit_max != 0.0:
                raise ReimplementationError(f"week rows absent from the first batch have gradient {unhit_max}")
        return {
            "state": "trainable", "in_optimizer_decay_group": True, "weight_decay": decay,
            "hit_rows": int(hit.sum()), "unhit_rows": int((~hit).sum()),
            "hit_grad_abs_sum": float(gradient[hit].abs().sum()), "unhit_grad_abs_max": unhit_max,
            "grad_norm": float(gradient.norm()),
        }

    def inactive_table(which: str, parameter, state: str) -> dict[str, Any]:
        if parameter.requires_grad:
            raise ReimplementationError(f"{which} table must not require gradients while {state}")
        if parameter.grad is not None:
            raise ReimplementationError(f"{which} table has a gradient while {state}")
        if id(parameter) in in_optimizer:
            raise ReimplementationError(f"{which} table is in the optimizer while {state}")
        return {"state": state, "grad": None, "in_optimizer": False, "requires_grad": False}

    masks = embedding.last_hit_masks
    if masks is None:
        raise ReimplementationError("first-batch hit masks are missing")
    if stage == "nid":
        report["road"] = active_table("road", road, masks)
        report["week"] = inactive_table("week", week, "not_enabled")
        report["week"]["all_zero"] = bool((week == 0).all())
        if not report["week"]["all_zero"]:
            raise ReimplementationError("stage A week table is not all zero")
        if "week" in masks:
            raise ReimplementationError("stage A looked up the week table")
    else:
        parent = getattr(model, "_staged_parent", None)
        if parent is None:
            raise ReimplementationError("stage B has no parent road table to compare against")
        report["road"] = inactive_table("road", road, "frozen")
        report["road"]["equals_parent"] = bool(np.array_equal(_numpy(road), parent["road"]))
        if not report["road"]["equals_parent"]:
            raise ReimplementationError("stage B road table differs from the parent before the first update")
        report["week"] = active_table("week", week, masks)
        report["week"]["all_zero_before_update"] = bool((week == 0).all())
        if not report["week"]["all_zero_before_update"]:
            raise ReimplementationError("stage B week table is not zero before the first update")
        tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
        expected = dow * int(model.config.steps_per_day) + tod
        if embedding.last_slots is None or not torch.equal(embedding.last_slots, expected):
            raise ReimplementationError("week lookup is not day_of_week * steps_per_day + time_of_day")
        report["week"]["lookup"] = "dow * 288 + tod per history step"
    if int(batch["x"].shape[1]) != 12 or int(batch["x"].shape[2]) != int(model.config.num_nodes):
        raise ReimplementationError("first batch is not [B,12,N,6] on the configured node axis")
    shape = embedding.last_output_shape
    if shape is None or int(shape[-1]) != 80:
        raise ReimplementationError(f"staged backbone input {shape} != 80")
    # Segment contents of the same batch, in eval mode so dropout does not hide a zero slot.
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
        embedded = embedding(batch["x"], tod, dow)
    model.train(was_training)
    nid_expected = road.detach().to(embedded.dtype).view(1, 1, -1, 16).expand_as(embedded[..., 32:48])
    segments = {
        "tid_all_zero": bool((embedded[..., 48:64] == 0).all()),
        "stid_all_zero": bool((embedded[..., 64:80] == 0).all()),
        "nid_equals_road_table": bool(torch.equal(embedded[..., 32:48], nid_expected)),
        "value_nonzero": bool((embedded[..., 0:32] != 0).any()),
    }
    # Week starts at zero in B, so TID is zero before the first update in both stages.
    if not (segments["tid_all_zero"] and segments["stid_all_zero"] and segments["nid_equals_road_table"]):
        raise ReimplementationError(f"staged embedding segments are wrong: {segments}")
    report["segments"] = segments
    report["output_shape"] = list(shape)
    report["batch"] = int(batch["x"].shape[0])
    report["optimizer_parameters"] = {
        "tensors": len(in_optimizer),
        "numel": int(sum(param.numel() for group in optimizer.param_groups for param in group["params"])),
    }
    report["parameter_groups"] = parameter_groups(model)
    root = identity_root(run.run_dir)
    atomic_write_json(root / "first_batch.json", report)
    print(
        f"[MSTT] staged_first_batch stage={stage} loss={float(loss_value):.5f} "
        f"road={report['road']['state']} week={report['week']['state']} shared_grad={shared_norm:.3e} "
        f"optimizer_numel={report['optimizer_parameters']['numel']}",
        flush=True,
    )


def capture_preclip(model) -> dict[str, Any]:
    shared = _shared_trainable(model)
    states = group_states(model)
    masks = model.embedding.last_hit_masks or {}
    snapshot: dict[str, Any] = {
        "states": states,
        "shared_weights": [(name, param.detach().float().cpu().clone()) for name, param in shared],
        "shared_preclip": _norm([param.grad for _, param in shared]),
        "shared_names": [name for name, _ in shared],
        "masks": {key: value.detach().cpu() for key, value in masks.items()},
    }
    for which in ("road", "week"):
        parameter = _table(model, which)
        snapshot[f"{which}_weight"] = parameter.detach().float().cpu().clone()
        if parameter.requires_grad and parameter.grad is not None:
            gradient = parameter.grad.detach().float()
            snapshot[f"{which}_preclip"] = float(gradient.norm())
            snapshot[f"{which}_preclip_row"] = gradient.norm(dim=1).cpu()
        else:
            snapshot[f"{which}_preclip"] = None
            snapshot[f"{which}_preclip_row"] = None
    return snapshot


def _norm(tensors) -> float | None:
    squares = [float(torch.sum(item.detach().float() ** 2)) for item in tensors if item is not None]
    return math.sqrt(sum(squares)) if squares else None


def note_postclip(snapshot: dict[str, Any], model) -> None:
    shared = _shared_trainable(model)
    snapshot["shared_postclip"] = _norm([param.grad for _, param in shared])
    for which in ("road", "week"):
        parameter = _table(model, which)
        if parameter.requires_grad and parameter.grad is not None:
            gradient = parameter.grad.detach().float()
            snapshot[f"{which}_postclip"] = float(gradient.norm())
            snapshot[f"{which}_postclip_row"] = gradient.norm(dim=1).cpu()
        else:
            snapshot[f"{which}_postclip"] = None
            snapshot[f"{which}_postclip_row"] = None


def record_update(run, model, snapshot: Mapping[str, Any], *, epoch: int, step_index: int, skipped: bool) -> None:
    current = dict(model.named_parameters())
    squares = 0.0
    for name, before in snapshot["shared_weights"]:
        delta = current[name].detach().float().cpu() - before
        squares += float(torch.sum(delta ** 2))
    groups: dict[str, Any] = {
        "shared": {
            "state": "trainable",
            "preclip_norm": snapshot["shared_preclip"],
            "postclip_norm": snapshot["shared_postclip"],
            "update_norm": math.sqrt(squares),
        }
    }
    for which in ("road", "week"):
        parameter = _table(model, which)
        updated = parameter.detach().float().cpu()
        delta = updated - snapshot[f"{which}_weight"]
        state = snapshot["states"][which]
        entry: dict[str, Any] = {
            "state": state,
            "preclip_norm": snapshot[f"{which}_preclip"],
            "postclip_norm": snapshot[f"{which}_postclip"],
            "update_norm": float(delta.norm()),
        }
        if state != "trainable":
            entry["note"] = "no gradient is produced; not_enabled and frozen are different states from 'row not hit in this batch'"
            entry["max_abs_delta"] = float(delta.abs().max())
        else:
            mask = snapshot["masks"].get(which)
            hit = mask.bool() if mask is not None else torch.ones(int(updated.shape[0]), dtype=torch.bool)
            norms = snapshot[f"{which}_weight"].norm(dim=1)
            entry["hit"] = _row_group(snapshot[f"{which}_preclip_row"], snapshot[f"{which}_postclip_row"], delta.norm(dim=1), norms, hit)
            entry["not_hit_in_this_batch"] = _row_group(
                snapshot[f"{which}_preclip_row"], snapshot[f"{which}_postclip_row"], delta.norm(dim=1), norms, ~hit,
            )
            entry["hit_rows"] = int(hit.sum())
            entry["unhit_rows"] = int((~hit).sum())
        groups[which] = entry
    payload = {
        "epoch": int(epoch), "epoch_no": int(epoch) + 1, "step_index": int(step_index), "skipped": bool(skipped),
        "stage": _stage(model), "sample_interval": int(run.config.get("monitor_update_sample_interval", 25)),
        "groups": groups,
    }
    path = identity_root(run.run_dir) / "update_samples.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


# ------------------------------------------------------------------ per-epoch reconciliation
def _expected_counts(root: Path, which: str) -> dict[str, np.ndarray] | None:
    path = root / which / "support_counts.npz"
    if not path.is_file():
        return None
    support = np.load(path)
    expected = {"history": support["history_hits"].astype(np.int64)}
    if which == "week" and "target_hits" in support.files:
        expected["target"] = support["target_hits"].astype(np.int64)
    return expected


def flush_epoch(run, model, epoch: int) -> None:
    """Compare this epoch's lookups with the training-split support, axis by axis; check the frozen tables."""
    pulled = model.embedding.pull_lookup_counts()
    if pulled is None:
        raise ReimplementationError(f"staged epoch {epoch} produced no lookup counts")
    root = identity_root(run.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    stage = _stage(model)
    epoch_no = int(epoch) + 1
    partial = run.config.get("max_train_batches") is not None
    report: dict[str, Any] = {"epoch": int(epoch), "epoch_no": epoch_no, "stage": stage, "axes": {}}
    failure = None
    actual = {
        "road": {"history": pulled["road_history"].numpy().astype(np.int64)},
        "week": {
            "history": pulled["week_history"].numpy().astype(np.int64),
            "target": pulled["week_target"].numpy().astype(np.int64),
        },
    }
    for which in ("road", "week"):
        axis_root = root / which
        axis_root.mkdir(parents=True, exist_ok=True)
        counts = actual[which]
        entry: dict[str, Any] = {
            "rows": int(counts["history"].shape[0]),
            "history_total": int(counts["history"].sum()),
            "target_total": int(counts["target"].sum()) if "target" in counts else None,
            "state": group_states(model)[which],
        }
        expected_rows = int(model.config.num_nodes) if which == "road" else 7 * 288
        if entry["rows"] != expected_rows:
            failure = f"{which} lookup counts have {entry['rows']} rows, the table has {expected_rows}"
            entry["status"] = "failed"
        elif which == "week" and stage == "nid":
            ok = entry["history_total"] == 0 and entry["target_total"] == 0
            entry["status"] = "not_enabled_zero_lookups" if ok else "failed"
            if not ok:
                failure = "stage A counted week lookups although the week slice is an explicit zero"
        else:
            expected = _expected_counts(root, which)
            if expected is None:
                entry["status"] = "no_support_file"
            elif partial:
                entry["status"] = "partial_epoch_not_reconciled"
            else:
                gap = int(np.max(np.abs(counts["history"] - expected["history"])))
                if "target" in counts:
                    if "target" not in expected:
                        gap = max(gap, 1)
                    else:
                        gap = max(gap, int(np.max(np.abs(counts["target"] - expected["target"]))))
                entry["max_abs_gap_vs_support"] = gap
                entry["status"] = "ok" if gap == 0 else "mismatch"
                if gap:
                    failure = f"{which} lookup counts differ from the training-split support by {gap}"
        if entry["status"] in {"ok", "partial_epoch_not_reconciled", "not_enabled_zero_lookups"}:
            cumulative_path = axis_root / "lookup_cumulative.npz"
            history = counts["history"]
            target = counts.get("target")
            if cumulative_path.is_file():
                previous = np.load(cumulative_path)
                if int(previous["epochs_counted"]) == epoch_no - 1 and previous["history"].shape == history.shape:
                    history = previous["history"] + history
                    if target is not None and "target" in previous.files:
                        target = previous["target"] + target
            arrays = {"history": history, "epochs_counted": np.asarray(epoch_no, dtype=np.int64)}
            if target is not None:
                arrays["target"] = target
            _atomic_npz(cumulative_path, **arrays)
        report["axes"][which] = entry
    report["notes"] = {"road": ROAD_ROWS_NOTE, "week": WEEK_ROWS_NOTE}
    report["status"] = "failed" if failure else "ok"
    if stage == "tid":
        report["frozen_road"] = frozen_road_report(model, epoch_no)
        if report["frozen_road"]["max_abs_delta"] != 0.0 or not report["frozen_road"]["sha256_equal"]:
            failure = failure or "stage B road table differs from the parent table"
            report["status"] = "failed"
    else:
        week_zero = bool((_table(model, "week") == 0).all())
        report["week_all_zero"] = week_zero
        if not week_zero:
            failure = failure or "stage A week table changed"
            report["status"] = "failed"
    if failure:
        report["failure"] = failure
    atomic_write_json(root / "lookup_epoch.json", report)
    with (root / "lookup_epoch_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False) + "\n")
    if failure:
        raise ReimplementationError(f"staged epoch {epoch}: {failure}")
    epochs = {int(item) for item in run.config.get("monitor_mechanism_epochs", [1, 5, 20, 50, 100])}
    if epoch_no in epochs or epoch_no % IDENTITY_TABLE_INTERVAL == 0:
        save_table(model, run.run_dir, f"epoch_{epoch_no:04d}", epoch=epoch)


def frozen_road_report(model, epoch_no: int | None = None) -> dict[str, Any]:
    parent = getattr(model, "_staged_parent", None)
    if parent is None:
        raise ReimplementationError("stage B has no parent road table for the frozen check")
    current = _numpy(_table(model, "road"))
    delta = np.abs(current.astype(np.float64) - parent["road"].astype(np.float64))
    return {
        "epoch_no": epoch_no,
        "max_abs_delta": float(delta.max()),
        "sha256": table_sha256(current),
        "parent_sha256": parent["road_sha256"],
        "sha256_equal": table_sha256(current) == parent["road_sha256"],
        "elementwise_equal": bool(np.array_equal(current, parent["road"])),
    }


# ------------------------------------------------------------------ table snapshots
def save_table(model, run_dir: Path, stem: str, *, epoch: int | None = None) -> None:
    root = identity_root(run_dir)
    for which in ("road", "week"):
        values = _numpy(_table(model, which))
        directory = root / "tables"
        _atomic_npy(directory / f"{which}_{stem}.npy", values)
        init = np.load(directory / f"{which}_init.npy")
        distance = np.linalg.norm(values.astype(np.float64) - init.astype(np.float64), axis=1)
        magnitude = np.linalg.norm(values.astype(np.float64), axis=1)
        payload: dict[str, Any] = {
            "stem": stem, "table": which, "epoch": None if epoch is None else int(epoch),
            "state": group_states(model)[which], "table_sha256": table_sha256(values), "rows": int(values.shape[0]),
            "displacement_p50": float(np.quantile(distance, 0.5)), "displacement_p95": float(np.quantile(distance, 0.95)),
            "row_norm_p50": float(np.quantile(magnitude, 0.5)), "row_norm_p95": float(np.quantile(magnitude, 0.95)),
            "zero_update_fraction": float(np.mean(distance <= ZERO_UPDATE)),
            "all_zero": bool((values == 0).all()),
            "spectrum": centered_spectrum(values) if bool(np.any(values)) else None,
        }
        if which == "road" and _stage(model) == "tid":
            payload["frozen_check"] = frozen_road_report(model)
        atomic_write_json(directory / f"{which}_{stem}.json", payload)


def save_selected_tables(run, model, epoch: int, *, inflow: bool, loss: bool) -> None:
    if inflow:
        save_table(model, run.run_dir, "best_by_inflow", epoch=epoch)
    if loss:
        save_table(model, run.run_dir, "best_by_loss", epoch=epoch)
    if _stage(model) == "tid":
        check = frozen_road_report(model, int(epoch) + 1)
        if check["max_abs_delta"] != 0.0 or not check["sha256_equal"]:
            raise ReimplementationError(f"stage B road table differs from the parent at selected epoch {epoch}: {check}")


# ------------------------------------------------------------------ closing checks
def verify_final(run, model, run_dir: Path) -> dict[str, Any]:
    """Both published checkpoints: stage B road equals the parent table, stage A week is zero."""
    from reimplementation.common.utils.checkpoint import load_checkpoint

    stage = _stage(model)
    parent = getattr(model, "_staged_parent", None)
    rows = {}
    ok = True
    for name in ("best_checkpoint.pt", "best_by_loss_checkpoint.pt"):
        payload = load_checkpoint(Path(run_dir) / name, map_location="cpu")
        state = payload["model_state_dict"]
        road = state[ROAD_KEY].detach().cpu().numpy().astype(np.float32)
        week = state[WEEK_KEY].detach().cpu().numpy().astype(np.float32)
        entry: dict[str, Any] = {
            "epoch_index": int(payload["epoch"]), "epoch_no": int(payload["epoch"]) + 1,
            "road_sha256": table_sha256(road), "week_sha256": table_sha256(week), "checkpoint_sha256": file_sha256(Path(run_dir) / name),
        }
        if stage == "tid":
            delta = float(np.abs(road.astype(np.float64) - parent["road"].astype(np.float64)).max())
            entry.update(max_abs_delta=delta, road_equals_parent=bool(np.array_equal(road, parent["road"])),
                         road_sha256_equals_parent=entry["road_sha256"] == parent["road_sha256"],
                         week_moved=bool(np.any(week != 0)))
            ok = ok and delta == 0.0 and entry["road_sha256_equals_parent"] and entry["week_moved"]
        else:
            entry.update(week_all_zero=bool((week == 0).all()), road_moved=bool(
                not np.array_equal(road, np.load(identity_root(run_dir) / "tables/road_init.npy"))))
            ok = ok and entry["week_all_zero"] and entry["road_moved"]
        rows[name] = entry
    report = {
        "status": "ok" if ok else "failed", "stage": stage, "checkpoints": rows,
        "parent_road_sha256": None if parent is None else parent["road_sha256"],
        "parent_checkpoint_sha256": None if parent is None else parent["checkpoint_sha256"],
    }
    atomic_write_json(identity_root(run_dir) / "final_stage_check.json", report)
    if not ok:
        raise ReimplementationError(f"staged final check failed: {report}")
    return report
