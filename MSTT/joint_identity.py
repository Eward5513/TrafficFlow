"""Training evidence for the free joint road_week run: NID16 and TOW16 learned together.

``identity_runtime`` dispatches here when ``pretrain_id_axis=road_week``. The two tables are
never merged into one array: every record is addressed by table name (``road`` = NID,
``week`` = TOW) and the files live in separate directories under ``<run>/monitoring/identity``::

    road/   support, lookup log, tables/, epochs/   (NID, 1406 rows)
    week/   support, lookup log, tables/, epochs/   (TOW, 2016 rows = 7 x 288)
    joint/  structure, first batch, lineage, per-epoch gradient and optimizer rows, diagnostics

Counting units are fixed by the embedding: a road row is looked up ``batch * 12`` times per batch
(every window, every history step); a week row once per history step and window, *not* multiplied
by the number of roads. Logical broadcast tokens are reported separately as ``* N``.

Nothing here changes a training step: the step tracker only reads gradients and weights.
"""

from __future__ import annotations

import csv
import json
import math
import os
import traceback
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from MSTT import staged_identity
from MSTT.identity_runtime import (
    IDENTITY_TABLE_INTERVAL,
    NEAR_ZERO_GRAD,
    _array_sha256,
    _atomic_npy,
    _atomic_npz,
    _check_calendar,
    _check_nodes,
    _read_day_index,
    _support_arrays,
    _week_slots,
    centered_spectrum,
    identity_root,
)
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.atomic_io import atomic_write_json

ROAD_KEY = "embedding.node_embedding.weight"
WEEK_KEY = "embedding.week_embedding.weight"
TABLES = ("road", "week")
AXIS_LABEL = {"road": "NID", "week": "TOW"}
TABLE_KEYS = {"road": ROAD_KEY, "week": WEEK_KEY}
SEGMENTS = {"value": (0, 32), "nid": (32, 48), "tow": (48, 64)}
EXPECTED_WEEK_ROWS = 7 * 288
LOW_SUPPORT_CUT = 21  # history lookups per epoch, same cut as the single-axis week audits
ENERGY_LEVELS = (0.50, 0.75, 0.90, 0.95, 0.99)
ROAD_NOTE = "road counts have length N: each window gives every road 12 history lookups (B*T units, not tokens)"
WEEK_NOTE = (
    "week counts have length 2016 in B*T units: 12 history and 1 target hit per window; "
    "logical broadcast tokens are these counts times N and are reported separately"
)


# ------------------------------------------------------------------ paths and small helpers
def joint_root(run_dir: Path) -> Path:
    return identity_root(run_dir) / "joint"


def axis_root(run_dir: Path, which: str) -> Path:
    return identity_root(run_dir) / which


def _table(model, which: str) -> torch.nn.Parameter:
    return model.embedding.identity_parameter(which)


def _numpy(parameter: torch.Tensor) -> np.ndarray:
    return parameter.detach().cpu().numpy().astype(np.float32, copy=True)


def table_sha256(array: np.ndarray) -> str:
    return _array_sha256(np.asarray(array, dtype=np.float32))


def model_param_sha256(model) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        array = np.ascontiguousarray(parameter.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReimplementationError(f"joint identity: {message}")


def _run_id(run) -> str:
    return str(run.config.get("run_id") or Path(run.run_dir).name)


def _steps_per_epoch(model) -> int | None:
    return getattr(model, "_joint_steps_per_epoch", None)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def _append_csv(path: Path, row: Mapping[str, Any], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in fields})


def _truncate_rows(path: Path, start_epoch: int) -> int:
    """Drop rows of epochs >= ``start_epoch`` (0-based) from a jsonl or csv log. Returns rows removed."""
    if not path.is_file():
        return 0
    removed = 0
    if path.suffix == ".jsonl":
        kept = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("epoch", -1)) >= int(start_epoch):
                removed += 1
            else:
                kept.append(line)
        path.write_text("".join(item + "\n" for item in kept), encoding="utf-8")
        return removed
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    kept_rows = []
    for row in rows:
        try:
            epoch = int(float(row.get("epoch", "-1")))
        except ValueError:
            epoch = -1
        if epoch >= int(start_epoch):
            removed += 1
        else:
            kept_rows.append(row)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept_rows)
    return removed


def on_resume(run, model, start_epoch: int) -> None:
    """A resumed run discards log rows of the epochs it is about to run again."""
    root = identity_root(run.run_dir)
    removed = 0
    for path in (
        root / "joint/lookup_epoch_log.jsonl", root / "joint/update_samples.jsonl",
        root / "joint/gradient_epoch.csv", root / "joint/optimizer_epoch.csv",
        root / "joint/activation_epoch.csv", root / "joint/gradient_conflict.csv",
        root / "joint/attention_contribution.csv", root / "joint/hidden_anova.csv",
        root / "joint/attention_pattern.csv", root / "joint/input_gradient.csv",
        root / "joint/diagnostic_errors.jsonl", root / "road/lookup_epoch_log.jsonl", root / "week/lookup_epoch_log.jsonl",
    ):
        removed += _truncate_rows(path, int(start_epoch))
    (root / "joint").mkdir(parents=True, exist_ok=True)
    _append_jsonl(root / "joint/resume_log.jsonl", {
        "start_epoch": int(start_epoch), "rows_removed": int(removed), "run_id": _run_id(run),
    })
    print(f"[MSTT] joint_resume start_epoch={start_epoch} discarded_log_rows={removed}", flush=True)


# ------------------------------------------------------------------ table statistics
def table_statistics(values: np.ndarray) -> dict[str, Any]:
    """Moments, row norms, per-dimension variance, and the centered spectrum summary of one table."""
    values64 = np.asarray(values, dtype=np.float64)
    spectrum = centered_spectrum(values)
    singular = np.asarray(spectrum["singular_values"], dtype=np.float64)
    energy = singular ** 2
    total = float(energy.sum())
    shares = energy / total if total > 0 else np.zeros_like(energy)
    cumulative = np.cumsum(shares)
    dims_for = {f"dims_{int(level * 100)}": int(np.searchsorted(cumulative, level - 1e-12) + 1) if total > 0 else 0
                for level in ENERGY_LEVELS}
    participation = float(total ** 2 / np.sum(energy ** 2)) if total > 0 else 0.0
    row_norm = np.linalg.norm(values64, axis=1)
    return {
        "mean": float(values64.mean()), "std": float(values64.std()), "frobenius_norm": float(np.linalg.norm(values64)),
        "row_norm_mean": float(row_norm.mean()), "row_norm_p50": float(np.quantile(row_norm, 0.5)),
        "row_norm_p95": float(np.quantile(row_norm, 0.95)), "row_norm_max": float(row_norm.max()),
        "per_dim_variance": [float(item) for item in values64.var(axis=0)],
        "effective_rank_centered": float(spectrum["effective_rank"]), "participation_ratio": participation,
        "singular_values": [float(item) for item in singular], "energy_fraction": [float(item) for item in shares],
        **dims_for,
    }


def save_table(model, run, stem: str, *, epoch: int | None = None) -> dict[str, Any]:
    """Full float32 table of both axes under ``<axis>/tables`` with a json record each."""
    run_dir = Path(run.run_dir)
    records = {}
    for which in TABLES:
        values = _numpy(_table(model, which))
        directory = axis_root(run_dir, which) / "tables"
        _atomic_npy(directory / f"{which}_{stem}.npy", values)
        init_path = directory / f"{which}_init.npy"
        init = np.load(init_path)
        displacement = np.linalg.norm(values.astype(np.float64) - init.astype(np.float64), axis=1)
        payload = {
            "axis": which, "label": AXIS_LABEL[which], "stem": stem, "epoch": None if epoch is None else int(epoch),
            "epoch_no": None if epoch is None else int(epoch) + 1, "run_id": _run_id(run),
            "table_sha256": table_sha256(values), "shape": [int(values.shape[0]), int(values.shape[1])],
            "dtype": "float32", "source": "parameter inside the checkpoint (not an offline transform)",
            "displacement_from_init_p50": float(np.quantile(displacement, 0.5)),
            "displacement_from_init_p95": float(np.quantile(displacement, 0.95)),
            "displacement_from_init_mean": float(displacement.mean()),
            "frobenius_distance_from_init": float(np.linalg.norm(values.astype(np.float64) - init.astype(np.float64))),
            "zero_update_fraction": float(np.mean(displacement <= 1e-8)),
            **table_statistics(values),
        }
        atomic_write_json(directory / f"{which}_{stem}.json", payload)
        records[which] = payload
    return records


# ------------------------------------------------------------------ structure and initialization
def describe_structure(model, run_dir: Path) -> dict[str, Any]:
    block = model.blocks[0]
    ffn = block.ffn
    first, last = model.projection.mlp[0], model.projection.mlp[-1]
    embedding = model.embedding
    report = model.joint_parameter_report()
    d_model = int(model.config.d_model)
    structure = {
        "axis": "road_week",
        "d_model": d_model,
        "embedding_slices": {name: list(span) for name, span in SEGMENTS.items()},
        "road_table": list(_table(model, "road").shape),
        "week_table": list(_table(model, "week").shape),
        "heads": {
            "temporal": [int(block.temporal.num_heads), int(block.temporal.head_dim)],
            "spatial": [int(block.spatial.num_heads), int(block.spatial.head_dim)],
        },
        "ffn_in_gate": [int(ffn.w_gate.in_features), int(ffn.w_gate.out_features)],
        "ffn_in_value": [int(ffn.w_value.in_features), int(ffn.w_value.out_features)],
        "ffn_out": [int(ffn.w_out.in_features), int(ffn.w_out.out_features)],
        "head": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
        "projection": [int(first.in_features), int(first.out_features), int(last.out_features)],
        "parameters": report,
        "embedding_dropout": {"p": float(embedding.dropout.p), "scope": embedding.dropout_scope,
                              "applied": f"once on the {d_model}-d concat"},
        "requires_grad": {which: bool(_table(model, which).requires_grad) for which in TABLES},
        "tables_share_storage": bool(_table(model, "road").data_ptr() == _table(model, "week").data_ptr()),
        "adaptive": model.adaptive is not None,
        "stid_or_tod_dow_parameters": [
            name for name, _ in model.named_parameters() if "tod_embedding" in name or "dow_embedding" in name
        ],
    }
    want = {
        "ffn_in_gate": [d_model, 176], "ffn_out": [176, d_model], "head": [12 * d_model, 4],
        "projection": [d_model + 4, 32, 4], "heads": {"temporal": [4, d_model // 4], "spatial": [4, d_model // 4]},
    }
    got = {key: structure[key] for key in want}
    _require(got == want, f"model widths {got} differ from the Adaptive0 backbone {want}")
    _require(structure["road_table"] == [int(model.config.num_nodes), 16] and structure["week_table"] == [EXPECTED_WEEK_ROWS, 16],
             f"identity table shapes {structure['road_table']} / {structure['week_table']}")
    _require(not structure["tables_share_storage"], "road and week tables share storage")
    _require(all(structure["requires_grad"].values()), "both identity tables must be trainable")
    _require(model.adaptive is None, "adaptive embedding must be off in this round")
    _require(not structure["stid_or_tod_dow_parameters"], "TOD/DOW tables exist")
    root = joint_root(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "structure.json", structure)
    print(
        f"[MSTT] joint_structure d_model={d_model} ffn={structure['ffn_in_gate']}->{structure['ffn_out']} "
        f"heads={structure['heads']['temporal']} head={structure['head']} projection={structure['projection']} "
        f"params road={report['road']['total']} week={report['week']['total']} all={report['all']['total']}/"
        f"{report['all']['trainable']} identity_fraction={report['identity_fraction_of_total']:.4f}",
        flush=True,
    )
    return structure


def save_initialization(model, run_dir: Path) -> dict[str, Any]:
    """Both construction-time tables and their SHA256, written once; a resume must rebuild them identically."""
    run_dir = Path(run_dir)
    payload: dict[str, Any] = {
        "tables": {}, "concat": model.embedding.identity_report(),
        "init": "trunc_normal_std_0.02_isolated_cpu_generator (one generator per table)",
        "init_seed": int(model.embedding.identity_init_seed),
        "shared_parameter_sha256": staged_identity.shared_state_hashes(model.state_dict()),
    }
    mismatches = []
    for which in TABLES:
        values = _numpy(_table(model, which))
        directory = axis_root(run_dir, which) / "tables"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{which}_init.npy"
        wrote = False
        if path.is_file():
            matches = bool(np.array_equal(np.load(path), values))
        else:
            _atomic_npy(path, values)
            wrote, matches = True, True
        if not matches:
            mismatches.append(which)
        payload["tables"][which] = {
            "label": AXIS_LABEL[which], "shape": [int(values.shape[0]), int(values.shape[1])],
            "sha256": table_sha256(values), "wrote_init": wrote, "construction_matches_saved": bool(matches),
            "statistics": {key: value for key, value in table_statistics(values).items()
                           if key not in ("singular_values", "energy_fraction")},
            "storage_ptr_unique": True,
        }
    payload["tables_distinct_storage"] = bool(_table(model, "road").data_ptr() != _table(model, "week").data_ptr())
    atomic_write_json(joint_root(run_dir) / "identity_init.json", payload)
    if mismatches:
        raise ReimplementationError(
            f"{run_dir} initial tables {mismatches} do not match this process; refusing to mix two starts in one run dir"
        )
    return payload


# ------------------------------------------------------------------ support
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
    for which in TABLES:
        directory = axis_root(run.run_dir, which)
        directory.mkdir(parents=True, exist_ok=True)
        if which == "week":
            _atomic_npy(directory / "week_slots_per_window.npy", slots.astype(np.int64))
            _write_tow_rows(directory / "tow_rows.csv")
        reports[which] = _support_arrays(run, dataset, days, per_day, slots, node_ids, which, root=directory)
        atomic_write_json(directory / "support_summary.json", reports[which])
    windows = int(slots.shape[0])
    summary = {
        "axis": "road_week",
        "windows": windows, "windows_per_day": 277, "train_days": len(days),
        "history_steps_per_window": 12,
        "calendar": dataset._identity_calendar,
        "week_slot_encoding": "dow * 288 + tod; Monday 00:00 -> 0, Sunday 23:55 -> 2015",
        "cross_midnight_windows": 0,
        "axes": {
            "road": {
                "rows": len(node_ids), "unit": "B*T history lookups per road row",
                "history_hits_per_road_per_epoch": int(reports["road"]["history_hits_min"]), "note": ROAD_NOTE,
                "expected_from_windows": windows * 12,
            },
            "week": {
                "rows": EXPECTED_WEEK_ROWS, "unit": "B*T history lookups per week row (not multiplied by N)",
                "history_hits_total": int(reports["week"]["history_hits_total"]),
                "target_hits_total": windows, "note": WEEK_NOTE,
                "logical_broadcast_tokens_per_epoch": int(reports["week"]["history_hits_total"]) * len(node_ids),
            },
        },
        "identity_never_mixed": "road and week support, masks, and counts are kept in separate files and arrays",
    }
    _require(summary["axes"]["road"]["history_hits_per_road_per_epoch"] == summary["axes"]["road"]["expected_from_windows"],
             "road per-epoch support differs from windows * 12")
    _require(int(reports["week"]["history_hits_total"]) == windows * 12, "week history support does not sum to windows * 12")
    atomic_write_json(joint_root(run.run_dir) / "support_summary.json", summary)
    atomic_write_json(joint_root(run.run_dir) / "lineage.json", staged_identity.lineage_record(run, model))
    model._joint_steps_per_epoch = None if run.config.get("max_train_batches") is not None else len(run.loaders["train"])
    return summary


def _write_tow_rows(path: Path) -> None:
    names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row", "day_of_week", "weekday_name", "time_of_day_slot", "clock"],
                                lineterminator="\n")
        writer.writeheader()
        for row in range(EXPECTED_WEEK_ROWS):
            day, slot = divmod(row, 288)
            writer.writerow({"row": row, "day_of_week": day, "weekday_name": names[day], "time_of_day_slot": slot,
                             "clock": f"{slot * 5 // 60:02d}:{slot * 5 % 60:02d}"})


# ------------------------------------------------------------------ first formal batch
def _optimizer_index(optimizer) -> dict[int, float]:
    index: dict[int, float] = {}
    for group in optimizer.param_groups:
        for item in group["params"]:
            index[id(item)] = float(group["weight_decay"])
    return index


def assert_first_batch(run, model, batch, optimizer, loss_value: float) -> None:
    from MSTT.data.dataset import time_features

    embedding = model.embedding
    _require(math.isfinite(float(loss_value)), f"first batch loss is not finite: {loss_value}")
    road, week = _table(model, "road"), _table(model, "week")
    in_optimizer = _optimizer_index(optimizer)
    configured = float(run.config["weight_decay"])
    report: dict[str, Any] = {"axis": "road_week", "loss": float(loss_value), "finite_loss": True}
    shared = [
        (name, param) for name, param in model.named_parameters()
        if name not in (ROAD_KEY, WEEK_KEY) and param.requires_grad
    ]
    missing = [name for name, param in shared if param.grad is None]
    nonfinite = [name for name, param in shared if param.grad is not None and not bool(torch.isfinite(param.grad).all())]
    shared_norm = math.sqrt(sum(float((param.grad.float() ** 2).sum()) for _, param in shared if param.grad is not None))
    _require(not missing and not nonfinite and shared_norm > 0.0,
             f"shared layers did not train on the first batch: missing={missing[:6]} nonfinite={nonfinite[:6]} norm={shared_norm}")
    _require(all(id(param) in in_optimizer for _, param in shared), "a trainable shared parameter is not in the optimizer")
    report["shared"] = {"trainable_tensors": len(shared), "grad_norm": shared_norm}
    masks = embedding.last_hit_masks
    _require(masks is not None and "road" in masks and "week" in masks, "first-batch hit masks are missing")
    for which, parameter in (("road", road), ("week", week)):
        _require(parameter.requires_grad, f"{which} table does not require gradients")
        _require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),
                 f"{which} table gradient is missing or non-finite on the first batch")
        decay = in_optimizer.get(id(parameter))
        _require(decay is not None and decay == configured, f"{which} table weight decay {decay} != configured {configured}")
        gradient = parameter.grad.detach()
        hit = masks[which].to(device=gradient.device)
        _require(bool(hit.any()) and float(gradient[hit].abs().sum()) > 0.0, f"looked-up {which} rows received an all-zero gradient")
        unhit_max = None
        if bool((~hit).any()):
            unhit_max = float(gradient[~hit].abs().max())
            _require(unhit_max == 0.0, f"{which} rows absent from the first batch have data gradient {unhit_max}")
        report[which] = {
            "state": "trainable", "in_optimizer_decay_group": True, "weight_decay": decay, "hit_rows": int(hit.sum()),
            "unhit_rows": int((~hit).sum()), "hit_grad_abs_sum": float(gradient[hit].abs().sum()),
            "unhit_grad_abs_max": unhit_max, "grad_norm": float(gradient.norm()),
        }
    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    expected = dow * int(model.config.steps_per_day) + tod
    _require(embedding.last_slots is not None and torch.equal(embedding.last_slots, expected),
             "week lookup is not day_of_week * steps_per_day + time_of_day")
    _require(int(batch["x"].shape[1]) == 12 and int(batch["x"].shape[2]) == int(model.config.num_nodes),
             "first batch is not [B,12,N,6] on the configured node axis")
    shape = embedding.last_output_shape
    _require(shape is not None and int(shape[-1]) == int(embedding.d_model), f"embedding output {shape} != {embedding.d_model}")
    was_training = model.training
    model.eval()
    with torch.no_grad():
        embedded = embedding(batch["x"], tod, dow)
    model.train(was_training)
    nid_expected = road.detach().to(embedded.dtype).view(1, 1, -1, 16).expand_as(embedded[..., 32:48])
    tow_expected = week.detach().to(embedded.dtype)[expected][:, :, None, :].expand_as(embedded[..., 48:64])
    segments = {
        "nid_equals_road_table": bool(torch.equal(embedded[..., 32:48], nid_expected)),
        "tow_equals_week_rows_by_real_slot": bool(torch.equal(embedded[..., 48:64], tow_expected)),
        "value_nonzero": bool((embedded[..., 0:32] != 0).any()),
        "tow_slots_within_batch_distinct_per_step": int(expected.unique().numel()),
        "tow_uses_real_slots_not_window_position": bool(int(expected.unique().numel()) > 12 or int(expected.shape[0]) == 1),
    }
    _require(segments["nid_equals_road_table"] and segments["tow_equals_week_rows_by_real_slot"] and segments["value_nonzero"],
             f"joint embedding segments are wrong: {segments}")
    report["segments"] = segments
    report["output_shape"] = list(shape)
    report["batch"] = int(batch["x"].shape[0])
    report["optimizer_parameters"] = {
        "tensors": len(in_optimizer),
        "numel": int(sum(param.numel() for group in optimizer.param_groups for param in group["params"])),
    }
    report["parameter_groups"] = model.joint_parameter_report()
    atomic_write_json(joint_root(run.run_dir) / "first_batch.json", report)
    print(
        f"[MSTT] joint_first_batch loss={float(loss_value):.5f} road_hit={report['road']['hit_rows']} "
        f"week_hit={report['week']['hit_rows']}/{EXPECTED_WEEK_ROWS} shared_grad={shared_norm:.3e} "
        f"optimizer_numel={report['optimizer_parameters']['numel']}",
        flush=True,
    )


# ------------------------------------------------------------------ per-step tracker (every step, read only)
class _Tracker:
    """Epoch accumulators on the training device. It reads gradients and weights and writes nothing back."""

    def __init__(self, model) -> None:
        self.rows = {which: int(_table(model, which).shape[0]) for which in TABLES}
        self.dim = {which: int(_table(model, which).shape[1]) for which in TABLES}
        self.reset(model)

    def reset(self, model) -> None:
        device = _table(model, "road").device
        self.steps = 0
        self.clipped = 0
        self.scale_sum = 0.0
        self.global_norm_sum = 0.0
        self.global_norm_max = 0.0
        self.before: dict[str, torch.Tensor] = {}
        self.hit: dict[str, torch.Tensor] = {}
        self.pre_norm: dict[str, torch.Tensor] = {}
        self.post_grad: dict[str, torch.Tensor] = {}
        self.acc: dict[str, dict[str, torch.Tensor]] = {}
        for which in TABLES:
            rows, dim = self.rows[which], self.dim[which]
            zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)  # noqa: E731
            self.acc[which] = {
                "row_pre_sq": zeros(rows), "row_post_sq": zeros(rows), "dim_pre_sq": zeros(dim),
                "row_path": zeros(rows), "row_update_sq": zeros(rows), "row_hit_steps": zeros(rows),
                "pre_norm_sum": zeros(()), "pre_norm_max": zeros(()), "post_norm_sum": zeros(()),
                "pre_sq_sum": zeros(()), "upd_norm_sum": zeros(()), "upd_sq_sum": zeros(()),
                "cos_sum": zeros(()), "cos_count": zeros(()), "nonfinite": zeros(()),
                "upd_sq_hit": zeros(()), "upd_sq_unhit": zeros(()), "hit_rows_sum": zeros(()), "unhit_rows_sum": zeros(()),
            }

    def pre_clip(self, model) -> None:
        masks = model.embedding.last_hit_masks or {}
        for which in TABLES:
            parameter = _table(model, which)
            _require(parameter.grad is not None, f"{which} table has no gradient at step {self.steps}")
            gradient = parameter.grad.detach().double()
            acc = self.acc[which]
            row_sq = gradient.pow(2).sum(dim=1)
            norm = row_sq.sum().sqrt()
            finite = torch.isfinite(norm)
            acc["nonfinite"] += (~finite).double()
            safe = torch.where(torch.isfinite(row_sq), row_sq, torch.zeros_like(row_sq))
            acc["row_pre_sq"] += safe
            acc["dim_pre_sq"] += torch.where(torch.isfinite(gradient), gradient, torch.zeros_like(gradient)).pow(2).sum(dim=0)
            hit = (safe > 0)
            acc["row_hit_steps"] += hit.double()
            acc["pre_norm_sum"] += torch.where(finite, norm, torch.zeros_like(norm))
            acc["pre_norm_max"] = torch.maximum(acc["pre_norm_max"], torch.where(finite, norm, torch.zeros_like(norm)))
            acc["pre_sq_sum"] += safe.sum()
            self.before[which] = parameter.detach().clone()
            lookup = masks.get(which)
            self.hit[which] = (lookup.to(parameter.device) if lookup is not None else hit).bool()
            self.pre_norm[which] = norm

    def post_clip(self, model, scale: float, global_norm: float) -> None:
        self.steps += 1
        self.scale_sum += float(scale)
        self.clipped += int(scale < 1.0 - 1e-12)
        if math.isfinite(global_norm):
            self.global_norm_sum += float(global_norm)
            self.global_norm_max = max(self.global_norm_max, float(global_norm))
        for which in TABLES:
            gradient = _table(model, which).grad.detach().double()
            acc = self.acc[which]
            row_sq = gradient.pow(2).sum(dim=1)
            acc["row_post_sq"] += torch.where(torch.isfinite(row_sq), row_sq, torch.zeros_like(row_sq))
            norm = row_sq.sum().sqrt()
            acc["post_norm_sum"] += torch.where(torch.isfinite(norm), norm, torch.zeros_like(norm))
            self.post_grad[which] = gradient

    def after_step(self, model) -> None:
        if not self.before:
            return
        for which in TABLES:
            parameter = _table(model, which)
            delta = parameter.detach().double() - self.before[which].double()
            acc = self.acc[which]
            row_update = delta.pow(2).sum(dim=1).sqrt()
            acc["row_path"] += row_update
            acc["row_update_sq"] += row_update.pow(2)
            update_norm = delta.pow(2).sum().sqrt()
            acc["upd_norm_sum"] += update_norm
            acc["upd_sq_sum"] += update_norm.pow(2)
            gradient = self.post_grad[which]
            grad_norm = gradient.pow(2).sum().sqrt()
            valid = (update_norm > 0) & (grad_norm > 0) & torch.isfinite(grad_norm)
            cosine = -(gradient * delta).sum() / (grad_norm * update_norm + 1e-300)
            acc["cos_sum"] += torch.where(valid, cosine, torch.zeros_like(cosine))
            acc["cos_count"] += valid.double()
            hit = self.hit[which]
            acc["upd_sq_hit"] += (row_update.pow(2) * hit).sum()
            acc["upd_sq_unhit"] += (row_update.pow(2) * (~hit)).sum()
            acc["hit_rows_sum"] += hit.double().sum()
            acc["unhit_rows_sum"] += (~hit).double().sum()
        self.before = {}
        self.post_grad = {}

    def pull(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "steps": self.steps, "clipped": self.clipped, "scale_sum": self.scale_sum,
            "global_norm_sum": self.global_norm_sum, "global_norm_max": self.global_norm_max, "axes": {},
        }
        for which in TABLES:
            result["axes"][which] = {
                key: value.detach().cpu().numpy().copy() for key, value in self.acc[which].items()
            }
        return result


def _tracker(model) -> _Tracker:
    tracker = getattr(model, "_joint_tracker", None)
    if tracker is None:
        tracker = _Tracker(model)
        model._joint_tracker = tracker
    return tracker


def track_preclip(model) -> None:
    _tracker(model).pre_clip(model)


def track_postclip(model, scale: float, global_norm: float) -> None:
    _tracker(model).post_clip(model, scale, global_norm)


def track_after_step(model) -> None:
    _tracker(model).after_step(model)


# ------------------------------------------------------------------ sampled update decomposition
def _group_for(optimizer, parameter) -> Mapping[str, Any]:
    for group in optimizer.param_groups:
        if any(item is parameter for item in group["params"]):
            return group
    raise ReimplementationError("an identity table is not in the optimizer")


def capture_preclip(model, optimizer=None) -> dict[str, Any]:
    """Pre-step snapshot of both tables, their AdamW moments, and the shared layers' weights."""
    masks = model.embedding.last_hit_masks or {}
    snapshot: dict[str, Any] = {"masks": {key: value.detach().cpu() for key, value in masks.items()}, "axes": {}}
    for which in TABLES:
        parameter = _table(model, which)
        gradient = parameter.grad.detach().float()
        entry: dict[str, Any] = {
            "weight": parameter.detach().double().cpu().clone(),
            "preclip": float(gradient.norm()),
            "preclip_row": gradient.norm(dim=1).cpu(),
        }
        if optimizer is not None:
            group = _group_for(optimizer, parameter)
            state = optimizer.state.get(parameter, {})
            entry["hyper"] = {
                "lr": float(group["lr"]), "beta1": float(group["betas"][0]), "beta2": float(group["betas"][1]),
                "eps": float(group["eps"]), "weight_decay": float(group["weight_decay"]),
            }
            step = state.get("step")
            entry["step_before"] = None if step is None else float(step)
            entry["exp_avg"] = state["exp_avg"].detach().double().cpu().clone() if "exp_avg" in state else None
            entry["exp_avg_sq"] = state["exp_avg_sq"].detach().double().cpu().clone() if "exp_avg_sq" in state else None
        snapshot["axes"][which] = entry
    return snapshot


def note_postclip(snapshot: dict[str, Any], model) -> None:
    for which in TABLES:
        gradient = _table(model, which).grad.detach().double().cpu()
        entry = snapshot["axes"][which]
        entry["postgrad"] = gradient.clone()
        entry["postclip"] = float(gradient.norm())
        entry["postclip_row"] = gradient.norm(dim=1)


def _vector_stats(delta: torch.Tensor, rows: torch.Tensor) -> dict[str, Any] | None:
    if not bool(rows.any()):
        return None
    chosen = delta[rows]
    return {"rows": int(rows.sum()), "l2": float(chosen.norm()),
            "rms_per_row": float(chosen.norm(dim=1).pow(2).mean().sqrt())}


def record_update(run, model, snapshot: Mapping[str, Any], *, epoch: int, step_index: int, skipped: bool) -> None:
    """Split the real AdamW displacement of each table into data gradient, history momentum, and decoupled decay.

    delta = -lr*wd*w  -  lr/bc1 * (1-b1)*g / denom  -  lr/bc1 * b1*m / denom, with denom = sqrt(v_new)/sqrt(bc2)+eps.
    The reconstruction is compared with the measured delta; a row not looked up in the batch has g = 0
    and still moves through the momentum and decay terms, which is not a lookup error.
    """
    steps_per_epoch = _steps_per_epoch(model)
    global_step = None if steps_per_epoch is None else int(epoch) * int(steps_per_epoch) + int(step_index) + 1
    for which in TABLES:
        entry = snapshot["axes"][which]
        parameter = _table(model, which)
        after = parameter.detach().double().cpu()
        before = entry["weight"]
        delta = after - before
        mask = snapshot["masks"].get(which)
        hit = mask.bool() if mask is not None else torch.ones(int(after.shape[0]), dtype=torch.bool)
        payload: dict[str, Any] = {
            "axis": which, "label": AXIS_LABEL[which], "epoch": int(epoch), "epoch_no": int(epoch) + 1,
            "step_index": int(step_index), "global_step": global_step, "run_id": _run_id(run), "skipped": bool(skipped),
            "preclip_grad_norm": entry["preclip"], "postclip_grad_norm": entry.get("postclip"),
            "clip_coefficient": None if entry["preclip"] <= 0 else entry.get("postclip", 0.0) / entry["preclip"],
            "param_l2": float(before.norm()), "update_norm": float(delta.norm()),
            "update_to_weight": float(delta.norm() / (before.norm() + 1e-12)),
            "hit_rows": int(hit.sum()), "unhit_rows": int((~hit).sum()),
            "hit_update": _vector_stats(delta, hit), "unhit_update": _vector_stats(delta, ~hit),
            "unhit_note": "movement of rows with no lookup in this batch is momentum and decoupled weight decay",
            "near_zero_grad_threshold": NEAR_ZERO_GRAD,
        }
        gradient = entry.get("postgrad")
        if gradient is not None and float(delta.norm()) > 0 and float(gradient.norm()) > 0:
            payload["cosine_update_vs_negative_gradient"] = float(-(gradient * delta).sum() / (gradient.norm() * delta.norm()))
        hyper, m_old, v_old = entry.get("hyper"), entry.get("exp_avg"), entry.get("exp_avg_sq")
        if hyper is not None and gradient is not None and not skipped:
            step_before = entry.get("step_before")
            step_new = 1.0 if step_before is None else step_before + 1.0
            b1, b2, lr, eps, decay = hyper["beta1"], hyper["beta2"], hyper["lr"], hyper["eps"], hyper["weight_decay"]
            m_prev = torch.zeros_like(gradient) if m_old is None else m_old
            v_prev = torch.zeros_like(gradient) if v_old is None else v_old
            m_new = b1 * m_prev + (1.0 - b1) * gradient
            v_new = b2 * v_prev + (1.0 - b2) * gradient.pow(2)
            bias1, bias2 = 1.0 - b1 ** step_new, 1.0 - b2 ** step_new
            denom = (v_new.sqrt() / math.sqrt(bias2)) + eps
            data_part = -(lr / bias1) * (1.0 - b1) * gradient / denom
            momentum_part = -(lr / bias1) * b1 * m_prev / denom
            decay_part = -lr * decay * before
            predicted = data_part + momentum_part + decay_part
            residual = delta - predicted
            payload["decomposition"] = {
                "data_gradient_update_norm": float(data_part.norm()), "momentum_update_norm": float(momentum_part.norm()),
                "weight_decay_update_norm": float(decay_part.norm()), "predicted_total_norm": float(predicted.norm()),
                "measured_total_norm": float(delta.norm()),
                "residual_norm": float(residual.norm()),
                "residual_relative": float(residual.norm() / (delta.norm() + 1e-30)),
                "hit_rows": {"data": float(data_part[hit].norm()), "momentum": float(momentum_part[hit].norm()),
                             "decay": float(decay_part[hit].norm())} if bool(hit.any()) else None,
                "unhit_rows": {"data": float(data_part[~hit].norm()), "momentum": float(momentum_part[~hit].norm()),
                               "decay": float(decay_part[~hit].norm())} if bool((~hit).any()) else None,
                "lr": lr, "step_new": step_new,
            }
            payload["moments_after"] = {
                "exp_avg_rms": float(m_new.pow(2).mean().sqrt()), "exp_avg_sq_mean": float(v_new.mean()),
                "exp_avg_sq_sqrt_mean": float(v_new.sqrt().mean()),
                "exp_avg_rms_hit": float(m_new[hit].pow(2).mean().sqrt()) if bool(hit.any()) else None,
                "exp_avg_rms_unhit": float(m_new[~hit].pow(2).mean().sqrt()) if bool((~hit).any()) else None,
            }
        _append_jsonl(joint_root(run.run_dir) / "update_samples.jsonl", payload)


# ------------------------------------------------------------------ per-epoch reconciliation
def _expected_counts(run_dir: Path, which: str) -> dict[str, np.ndarray]:
    path = axis_root(run_dir, which) / "support_counts.npz"
    if not path.is_file():
        raise ReimplementationError(f"{path} is missing; support must be prepared before the first epoch")
    support = np.load(path)
    expected = {"history": support["history_hits"].astype(np.int64)}
    if which == "week":
        expected["target"] = support["target_hits"].astype(np.int64)
    return expected


def _cumulative(directory: Path, key: str) -> np.ndarray | None:
    arrays = [np.load(path)[key] for path in sorted((directory / "epochs").glob("lookup_epoch_*.npz"))]
    return np.sum(arrays, axis=0) if arrays else None


def flush_epoch(run, model, epoch: int) -> dict[str, Any]:
    """Compare this epoch's lookups with the training-split support, axis by axis, and save every table."""
    pulled = model.embedding.pull_lookup_counts()
    if pulled is None:
        raise ReimplementationError(f"joint epoch {epoch} produced no lookup counts")
    run_dir = Path(run.run_dir)
    epoch_no = int(epoch) + 1
    partial = run.config.get("max_train_batches") is not None
    actual = {
        "road": {"history": pulled["road_history"].numpy().astype(np.int64)},
        "week": {"history": pulled["week_history"].numpy().astype(np.int64), "target": pulled["week_target"].numpy().astype(np.int64)},
    }
    nodes = int(model.config.num_nodes)
    steps_per_epoch = _steps_per_epoch(model)
    global_step = None if steps_per_epoch is None else epoch_no * int(steps_per_epoch)
    combined: dict[str, Any] = {"epoch": int(epoch), "epoch_no": epoch_no, "global_step": global_step, "run_id": _run_id(run), "axes": {}}
    failure = None
    for which in TABLES:
        directory = axis_root(run_dir, which)
        (directory / "epochs").mkdir(parents=True, exist_ok=True)
        counts = actual[which]
        expected = _expected_counts(run_dir, which)
        rows_expected = nodes if which == "road" else EXPECTED_WEEK_ROWS
        entry: dict[str, Any] = {
            "axis": which, "label": AXIS_LABEL[which], "epoch": int(epoch), "epoch_no": epoch_no, "global_step": global_step,
            "run_id": _run_id(run), "rows": int(counts["history"].shape[0]),
            "unit": "B*T history lookups" if which == "week" else "per-road history lookups (windows * 12)",
            "actual_history_total": int(counts["history"].sum()), "expected_history_total": int(expected["history"].sum()),
            "actual_target_total": int(counts["target"].sum()) if "target" in counts else None,
            "expected_target_total": int(expected["target"].sum()) if "target" in expected else None,
            "table_sha256": table_sha256(_numpy(_table(model, which))),
        }
        if which == "week":
            entry["logical_broadcast_tokens_actual"] = entry["actual_history_total"] * nodes
        if entry["rows"] != rows_expected:
            entry["status"] = "failed"
            failure = f"{which} lookup counts have {entry['rows']} rows, the table has {rows_expected}"
        elif partial:
            entry["status"] = "partial_epoch_not_reconciled"
        else:
            gap = int(np.max(np.abs(counts["history"] - expected["history"])))
            if "target" in counts:
                gap = max(gap, int(np.max(np.abs(counts["target"] - expected["target"]))))
            entry["max_abs_error"] = gap
            entry["status"] = "ok" if gap == 0 else "mismatch"
            if gap:
                failure = f"{which} lookup counts differ from the training-split support by {gap}"
        entry["unhit_rows"] = [int(item) for item in np.flatnonzero(counts["history"] == 0)]
        entry["low_support_rows"] = [int(item) for item in np.flatnonzero((expected["history"] > 0) & (expected["history"] < LOW_SUPPORT_CUT))]
        entry["low_support_cut"] = LOW_SUPPORT_CUT
        entry["unhit_count"] = len(entry["unhit_rows"])
        entry["low_support_count"] = len(entry["low_support_rows"])
        arrays = {"history": counts["history"]}
        if "target" in counts:
            arrays["target"] = counts["target"]
        _atomic_npz(directory / "epochs" / f"lookup_epoch_{epoch_no:04d}.npz", **arrays)
        cumulative = {"history": _cumulative(directory, "history")}
        if "target" in counts:
            cumulative["target"] = _cumulative(directory, "target")
        _atomic_npz(directory / "lookup_cumulative.npz", epochs_counted=np.asarray(epoch_no, dtype=np.int64),
                    **{key: value for key, value in cumulative.items() if value is not None})
        entry["cumulative_history_total"] = int(cumulative["history"].sum())
        entry["note"] = ROAD_NOTE if which == "road" else WEEK_NOTE
        _append_jsonl(directory / "lookup_epoch_log.jsonl", entry)
        combined["axes"][which] = {key: value for key, value in entry.items() if key not in ("unhit_rows", "low_support_rows")}
    combined["status"] = "failed" if failure else "ok"
    if failure:
        combined["failure"] = failure
    atomic_write_json(joint_root(run_dir) / "lookup_epoch.json", combined)
    _append_jsonl(joint_root(run_dir) / "lookup_epoch_log.jsonl", combined)
    if failure:
        raise ReimplementationError(f"joint epoch {epoch}: {failure}")
    save_table(model, run, f"epoch_{epoch_no:04d}", epoch=epoch)
    if epoch_no == int(run.config["epochs"]):
        save_table(model, run, "final", epoch=epoch)
    return combined


# ------------------------------------------------------------------ epoch rows and diagnostics
GRADIENT_FIELDS = [
    "axis", "label", "epoch", "epoch_no", "global_step", "run_id", "table_sha256", "model_param_sha256", "steps", "rows",
    "dim", "numel", "param_l2", "param_rms", "preclip_grad_norm_mean", "preclip_grad_norm_max", "postclip_grad_norm_mean",
    "preclip_grad_rms_per_param", "preclip_grad_rms_per_effective_row", "effective_rows", "clip_fraction_global",
    "clip_coefficient_mean_global", "global_grad_norm_mean", "global_grad_norm_max", "nonfinite_grad_steps",
    "update_norm_mean", "update_to_weight_mean", "cosine_update_vs_negative_gradient_mean", "update_rms_hit_rows",
    "update_rms_unhit_rows", "mean_hit_rows_per_step", "mean_unhit_rows_per_step", "row_path_total", "lookups_total",
    "update_path_per_lookup", "row_never_hit_steps",
]
OPTIMIZER_FIELDS = [
    "axis", "label", "epoch", "epoch_no", "global_step", "run_id", "table_sha256", "adam_step", "exp_avg_rms",
    "exp_avg_abs_mean", "exp_avg_sq_mean", "exp_avg_sq_sqrt_mean", "exp_avg_rms_looked_up_rows", "exp_avg_rms_unlooked_rows",
    "exp_avg_sq_sqrt_mean_looked_up_rows", "exp_avg_sq_sqrt_mean_unlooked_rows", "looked_up_rows", "unlooked_rows",
]


def _write_epoch_rows(run, model, optimizer, epoch: int) -> None:
    run_dir = Path(run.run_dir)
    tracker = _tracker(model)
    pulled = tracker.pull()
    tracker.reset(model)
    steps = int(pulled["steps"])
    expected_steps = _steps_per_epoch(model)
    _require(expected_steps is None or steps == int(expected_steps), f"epoch {epoch} tracked {steps} steps, loader has {expected_steps}")
    epoch_no = int(epoch) + 1
    global_step = epoch_no * steps
    param_sha = model_param_sha256(model)
    for which in TABLES:
        acc = pulled["axes"][which]
        parameter = _table(model, which)
        rows, dim = tracker.rows[which], tracker.dim[which]
        numel = rows * dim
        values = _numpy(parameter)
        param_l2 = float(np.linalg.norm(values.astype(np.float64)))
        counts = np.load(axis_root(run_dir, which) / "epochs" / f"lookup_epoch_{epoch_no:04d}.npz")["history"].astype(np.float64)
        effective = int(np.count_nonzero(acc["row_hit_steps"] > 0))
        pre_sq_mean_step = float(acc["pre_sq_sum"]) / max(steps, 1)
        update_norm_mean = float(acc["upd_norm_sum"]) / max(steps, 1)
        hit_total = max(float(acc["hit_rows_sum"]), 1.0)
        unhit_total = float(acc["unhit_rows_sum"])
        row = {
            "axis": which, "label": AXIS_LABEL[which], "epoch": int(epoch), "epoch_no": epoch_no, "global_step": global_step,
            "run_id": _run_id(run), "table_sha256": table_sha256(values), "model_param_sha256": param_sha, "steps": steps,
            "rows": rows, "dim": dim, "numel": numel, "param_l2": param_l2, "param_rms": param_l2 / math.sqrt(numel),
            "preclip_grad_norm_mean": float(acc["pre_norm_sum"]) / max(steps, 1), "preclip_grad_norm_max": float(acc["pre_norm_max"]),
            "postclip_grad_norm_mean": float(acc["post_norm_sum"]) / max(steps, 1),
            "preclip_grad_rms_per_param": math.sqrt(pre_sq_mean_step / numel),
            "preclip_grad_rms_per_effective_row": math.sqrt(pre_sq_mean_step / max(effective, 1)) if effective else None,
            "effective_rows": effective, "clip_fraction_global": tracker_ratio(pulled["clipped"], steps),
            "clip_coefficient_mean_global": float(pulled["scale_sum"]) / max(steps, 1),
            "global_grad_norm_mean": float(pulled["global_norm_sum"]) / max(steps, 1),
            "global_grad_norm_max": float(pulled["global_norm_max"]), "nonfinite_grad_steps": int(acc["nonfinite"]),
            "update_norm_mean": update_norm_mean, "update_to_weight_mean": update_norm_mean / (param_l2 + 1e-12),
            "cosine_update_vs_negative_gradient_mean": float(acc["cos_sum"]) / max(float(acc["cos_count"]), 1.0),
            "update_rms_hit_rows": math.sqrt(float(acc["upd_sq_hit"]) / hit_total / dim),
            "update_rms_unhit_rows": math.sqrt(float(acc["upd_sq_unhit"]) / unhit_total / dim) if unhit_total > 0 else None,
            "mean_hit_rows_per_step": float(acc["hit_rows_sum"]) / max(steps, 1),
            "mean_unhit_rows_per_step": unhit_total / max(steps, 1),
            "row_path_total": float(acc["row_path"].sum()), "lookups_total": float(counts.sum()),
            "update_path_per_lookup": float(acc["row_path"].sum()) / max(float(counts.sum()), 1.0),
            "row_never_hit_steps": int(np.count_nonzero(acc["row_hit_steps"] == 0)),
        }
        _append_csv(joint_root(run_dir) / "gradient_epoch.csv", row, GRADIENT_FIELDS)
        # Optimizer moments of the table after this epoch.
        state = optimizer.state.get(parameter, {}) if optimizer is not None else {}
        moments: dict[str, Any] = {
            "axis": which, "label": AXIS_LABEL[which], "epoch": int(epoch), "epoch_no": epoch_no, "global_step": global_step,
            "run_id": _run_id(run), "table_sha256": row["table_sha256"],
        }
        row_m = row_v = None
        if "exp_avg" in state:
            m = state["exp_avg"].detach().double().cpu().numpy()
            v = state["exp_avg_sq"].detach().double().cpu().numpy()
            looked = counts > 0
            step = state.get("step")
            moments.update({
                "adam_step": None if step is None else float(step), "exp_avg_rms": float(np.sqrt((m ** 2).mean())),
                "exp_avg_abs_mean": float(np.abs(m).mean()), "exp_avg_sq_mean": float(v.mean()),
                "exp_avg_sq_sqrt_mean": float(np.sqrt(v).mean()),
                "exp_avg_rms_looked_up_rows": float(np.sqrt((m[looked] ** 2).mean())) if looked.any() else None,
                "exp_avg_rms_unlooked_rows": float(np.sqrt((m[~looked] ** 2).mean())) if (~looked).any() else None,
                "exp_avg_sq_sqrt_mean_looked_up_rows": float(np.sqrt(v[looked]).mean()) if looked.any() else None,
                "exp_avg_sq_sqrt_mean_unlooked_rows": float(np.sqrt(v[~looked]).mean()) if (~looked).any() else None,
                "looked_up_rows": int(looked.sum()), "unlooked_rows": int((~looked).sum()),
            })
            row_m, row_v = np.linalg.norm(m, axis=1), v.mean(axis=1)
        _append_csv(joint_root(run_dir) / "optimizer_epoch.csv", moments, OPTIMIZER_FIELDS)
        arrays = {
            "row_pre_sq": acc["row_pre_sq"], "row_post_sq": acc["row_post_sq"], "dim_pre_sq": acc["dim_pre_sq"],
            "row_path": acc["row_path"], "row_update_sq": acc["row_update_sq"], "row_hit_steps": acc["row_hit_steps"],
        }
        if row_m is not None:
            arrays.update(row_exp_avg_norm=row_m, row_exp_avg_sq_mean=row_v)
        _atomic_npz(axis_root(run_dir, which) / "epochs" / f"gradient_rows_epoch_{epoch_no:04d}.npz", **arrays)


def tracker_ratio(count: int, total: int) -> float:
    return float(count) / max(int(total), 1)


def after_epoch(run, model, optimizer, epoch: int) -> None:
    """Epoch rows, the model snapshot, and the fixed-sample diagnostics (which never stop training)."""
    _write_epoch_rows(run, model, optimizer, epoch)
    run_dir = Path(run.run_dir)
    snapshot_dir = joint_root(run_dir) / "model_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_dir / f"epoch_{int(epoch) + 1:04d}.pt"
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temporary)
    os.replace(temporary, path)
    try:
        from MSTT import joint_monitor

        joint_monitor.run_epoch(run, model, epoch)
    except Exception as error:  # noqa: BLE001 - diagnostics must not kill a formal run; the failure is recorded
        _append_jsonl(joint_root(run_dir) / "diagnostic_errors.jsonl", {
            "epoch": int(epoch), "epoch_no": int(epoch) + 1, "run_id": _run_id(run),
            "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(),
        })
        print(f"[MSTT] joint_diagnostic_failed epoch={epoch + 1}: {type(error).__name__}: {error}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ selected tables and closing checks
def save_selected_tables(run, model, epoch: int, *, inflow: bool, loss: bool) -> None:
    if inflow:
        save_table(model, run, "best_by_inflow", epoch=epoch)
    if loss:
        save_table(model, run, "best_by_loss", epoch=epoch)


def verify_final(run, model, run_dir: Path) -> dict[str, Any]:
    """Both published checkpoints must carry exactly the tables that were saved when they were selected."""
    from reimplementation.common.utils.checkpoint import load_checkpoint

    run_dir = Path(run_dir)
    rows = {}
    ok = True
    for name, stem in (("best_checkpoint.pt", "best_by_inflow"), ("best_by_loss_checkpoint.pt", "best_by_loss")):
        payload = load_checkpoint(run_dir / name, map_location="cpu")
        state = payload["model_state_dict"]
        entry: dict[str, Any] = {
            "epoch_index": int(payload["epoch"]), "epoch_no": int(payload["epoch"]) + 1,
            "checkpoint_sha256": staged_identity.file_sha256(run_dir / name),
        }
        for which in TABLES:
            checkpoint_table = state[TABLE_KEYS[which]].detach().cpu().numpy().astype(np.float32)
            saved = np.load(axis_root(run_dir, which) / "tables" / f"{which}_{stem}.npy")
            entry[f"{which}_sha256"] = table_sha256(checkpoint_table)
            entry[f"{which}_equals_saved_{stem}"] = bool(np.array_equal(checkpoint_table, saved))
            epoch_file = axis_root(run_dir, which) / "tables" / f"{which}_epoch_{int(payload['epoch']) + 1:04d}.npy"
            entry[f"{which}_equals_epoch_table"] = bool(epoch_file.is_file() and np.array_equal(checkpoint_table, np.load(epoch_file)))
            ok = ok and entry[f"{which}_equals_saved_{stem}"] and entry[f"{which}_equals_epoch_table"]
        rows[name] = entry
    log = [json.loads(line) for line in (joint_root(run_dir) / "lookup_epoch_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    log_epochs = sorted({int(row["epoch"]) for row in log})
    all_ok = all(row.get("status") == "ok" for row in log)
    report = {
        "status": "ok" if ok and all_ok and len(log_epochs) == int(run.config["epochs"]) else "failed",
        "checkpoints": rows, "reconciled_epochs": len(log_epochs), "all_lookup_reconciliations_ok": all_ok,
    }
    atomic_write_json(joint_root(run_dir) / "final_check.json", report)
    if report["status"] != "ok":
        raise ReimplementationError(f"joint final check failed: {report}")
    return report
