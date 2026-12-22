"""Replay the clip-50 Z-score MSTT checkpoints and scale one temporal channel.

The scored tensor is the return value of ``blocks.0.temporal``: the output
projection, already laid out as ``[B, T, N, 128]``. ``MSTTBlock`` adds the
residual after dropout of that tensor. Eval dropout is the identity, so the
hooked tensor is the pre-residual update. Channel 95 is the last-axis index.
The run does not slice time, heads, or Q/K.

Train seed 43 supplies the channel mean and population variance. Validation
seeds 42–46 are the intervention sample. This process does not write into the
training run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MSTT_NUM_THREADS", "4")

from MSTT.utils.threads import apply_thread_cap

apply_thread_cap()

import torch

from channel_rank import (
    CONTROL_CHANNEL,
    D_MODEL,
    IDENTITY_MAX_ABS_INFLOW_MAE,
    IDENTITY_MAX_ABS_PRED,
    INFLOW_BIN_LABELS,
    ROLE_ORDER,
    SLICE_SUM_ATOL,
    STATE_CHANNELS,
    STORED_REPLAY_MAX_ABS_INFLOW_MAE,
    accumulate_codes,
    equal_weight_mean,
    hours_from_target_slot,
    inflow_bin_codes,
    merge_moments,
    population_variance,
    rank_channels,
    rows_reconstruct_total,
    select_channels,
    unique_channels,
    variance_share,
)
from data_root import SAMPLING_SEEDS, parse_canonical_run, xuancheng26_training_results_3s_root
from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
from MSTT.data.dataset import build_loader, time_features, train_data_sha256
from MSTT.trainer import (
    TaskRun,
    assert_conservation_checkpoint,
    assert_model_checkpoint_matches,
    predict_with_aux,
)
from MSTT.utils.conservation_evaluation import collect_conservation_predictions
from MSTT.utils.metrics import raw_metrics
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from reimplementation.common.utils.checkpoint import load_checkpoint
from reimplementation.common.utils.hashing import sha256_file

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
AUDIT_DIR = scratch("mstt_temporal_channel_scaling_audit")
PERIODS = ("30min", "1h", "2h", "day")
RUNS = {
    "30min": {
        "run_id": "20261202T200950_ac7cc312",
        "dataset_id": "variable_30min_p5_p15",
        "relative": (
            "datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/"
            "in_all_sp_c__out_all/p5_p15/"
            "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor/"
            "seed_42/20261202T200950_ac7cc312"
        ),
    },
    "1h": {
        "run_id": "20261202T200950_f48640b8",
        "dataset_id": "variable_1h_p5_p15",
        "relative": (
            "datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/"
            "in_all_sp_c__out_all/p5_p15/"
            "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor/"
            "seed_42/20261202T200950_f48640b8"
        ),
    },
    "2h": {
        "run_id": "20261202T200950_ccb0c0f9",
        "dataset_id": "variable_2h_p5_p15",
        "relative": (
            "datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/"
            "in_all_sp_c__out_all/p5_p15/"
            "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor/"
            "seed_42/20261202T200950_ccb0c0f9"
        ),
    },
    "day": {
        "run_id": "20261202T200950_898c20e8",
        "dataset_id": "variable_day_p5_p15",
        "relative": (
            "datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/"
            "in_all_sp_c__out_all/p5_p15/"
            "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor/"
            "seed_42/20261202T200950_898c20e8"
        ),
    },
}


def data_audit_root() -> Path:
    return xuancheng26_training_results_3s_root() / "audits" / "mstt_temporal_channel_scaling_audit"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit one temporal channel of a finished MSTT run.")
    parser.add_argument("--period", required=True, choices=PERIODS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--stop-after", choices=("dry-run", "stats", "baseline"), default=None)
    parser.add_argument("--resume-stats", action="store_true")
    return parser.parse_args(argv)


class Log:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("refusing a non-finite audit value")
        return number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("refusing a non-finite audit value")
    return value


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def git_state() -> dict[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    model = subprocess.check_output(["git", "status", "--porcelain", "--", "MSTT/model"], cwd=ROOT, text=True)
    if model.strip():
        raise SystemExit(f"MSTT/model differs from HEAD; the audit stops\n{model}")
    return {"git_head": head, "porcelain": porcelain}


def source_locations() -> dict[str, Any]:
    attention = (ROOT / "MSTT/model/attention.py").read_text(encoding="utf-8").splitlines()
    block = (ROOT / "MSTT/model/transformer_block.py").read_text(encoding="utf-8").splitlines()
    monitoring = (ROOT / "MSTT/monitoring.py").read_text(encoding="utf-8").splitlines()

    def find_one(lines: list[str], snippet: str) -> int:
        hits = [index + 1 for index, line in enumerate(lines) if snippet in line]
        if len(hits) != 1:
            raise SystemExit(f"expected one source hit for {snippet!r}, found {hits}")
        return hits[0]

    def find_all(lines: list[str], snippet: str) -> list[int]:
        hits = [index + 1 for index, line in enumerate(lines) if snippet in line]
        if not hits:
            raise SystemExit(f"missing source snippet {snippet!r}")
        return hits

    projection = find_one(attention, "out = self.out_proj(attention)")
    returned = find_one(attention, "return out.view(batch, nodes, steps, self.d_model).permute(0, 2, 1, 3)")
    residual = find_one(block, "hidden = hidden + self.dropout(self.temporal(self.temporal_norm(hidden)))")
    if returned != projection + 1:
        raise SystemExit("temporal return is not the line immediately after the output projection")
    return {
        "tensor": "blocks.0.temporal return value",
        "layout": "[B, T, N, 128]",
        "last_axis": "hidden channel, 0-based",
        "control_channel": CONTROL_CHANNEL,
        "output_projection_line": f"MSTT/model/attention.py:{projection}",
        "module_return_line": f"MSTT/model/attention.py:{returned}",
        "residual_line": f"MSTT/model/transformer_block.py:{residual}",
        "residual_order": "RMSNorm, temporal module (QKV, attention, output projection, reshape), dropout, residual add",
        "eval_dropout": "nn.Dropout returns its input unchanged when the module is in eval",
        "monitoring_hook_lines": [f"MSTT/monitoring.py:{line}" for line in find_all(monitoring, '"blocks.0.temporal"')],
        "monitoring_key_line": f"MSTT/monitoring.py:{find_one(monitoring, 'actvar__')}",
        "monitoring_variance": (
            "Per probe, population variance over every axis except the last, unbiased=False. "
            "The stored vector is the mean of those probe variances, not the training-set population variance."
        ),
    }


def configure_runtime(device: torch.device) -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_device(device)


def set_math_sdp(enabled: bool) -> None:
    torch.backends.cuda.enable_flash_sdp(not enabled)
    torch.backends.cuda.enable_mem_efficient_sdp(not enabled)
    torch.backends.cuda.enable_math_sdp(True)


def build_run(run_dir: Path, device: str) -> tuple[TaskRun, dict[str, Any]]:
    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    config["device"] = device
    config["num_workers"] = 0
    identity = parse_canonical_run(run_dir)
    config.update({key: value for key, value in identity.items() if value})
    config["run_id"] = identity["run_id"]
    output_root = Path(identity["results_root"])
    run = TaskRun(
        config,
        task=saved["task"],
        rate=saved["penetration"],
        output_root=output_root,
        splits=("train", "validation"),
    )
    run.run_dir = run_dir
    return run, raw


def require_control(run: TaskRun, raw: dict[str, Any], checkpoint: dict[str, Any], period: str) -> None:
    spec = RUNS[period]
    if run.run_dir.name != spec["run_id"] or raw.get("dataset_id") != spec["dataset_id"]:
        raise SystemExit(f"{period} run identity does not match the control table")
    checks = {
        "input_normalization_mode": "zscore",
        "clip_grad_norm": 50.0,
        "train_sampling_seed": 43,
        "seed": 42,
        "conservation_mode": "projected",
        "projection_raw_loss_weight": 0.5,
        "projection_consistency_weight": 0.0,
        "value_embedding_mode": "state_aux_gate",
        "num_layers": 1,
        "d_model": 128,
        "physical_definition_version": "independent_fcd_v1",
        "task": "AllSpC2All",
        "penetration": "p5_p15",
        "loss": "mae_raw",
        "amp": "none",
        "allow_tf32": False,
        "embedding_dropout_scope": "base",
        "eval_batch_size": 32,
    }
    runtime = {
        "input_normalization_mode": str(run.input_normalization.mode),
        "clip_grad_norm": float(run.config["clip_grad_norm"]),
        "train_sampling_seed": int(run.config["train_sampling_seed"]),
        "seed": int(run.seed),
        "conservation_mode": str(run.config["conservation_mode"]),
        "projection_raw_loss_weight": float(run.config["projection_raw_loss_weight"]),
        "projection_consistency_weight": float(run.config["projection_consistency_weight"]),
        "value_embedding_mode": str(run.config["value_embedding_mode"]),
        "num_layers": int(run.config["num_layers"]),
        "d_model": int(run.config["d_model"]),
        "physical_definition_version": str(run.config["physical_definition_version"]),
        "task": str(run.task.name),
        "penetration": str(run.rate),
        "loss": str(run.config["loss"]),
        "amp": str(run.config["amp"]),
        "allow_tf32": bool(run.config["allow_tf32"]),
        "embedding_dropout_scope": str(run.config["embedding_dropout_scope"]),
        "eval_batch_size": int(run.config["eval_batch_size"]),
    }
    for key, expected in checks.items():
        if raw.get(key) != expected or runtime[key] != expected:
            raise SystemExit(
                f"{period} {key}: saved {raw.get(key)!r}, runtime {runtime[key]!r}, expected {expected!r}"
            )
    if list(raw.get("evaluation_sampling_seeds") or []) != list(SAMPLING_SEEDS):
        raise SystemExit("evaluation seeds are not 42–46 in order")
    if str(run.input_normalization.mode) != "zscore":
        raise SystemExit(f"runtime normalization is {run.input_normalization.mode}")
    nested = checkpoint.get("config") or {}
    if nested.get("input_normalization_mode") not in (None, "zscore"):
        raise SystemExit("checkpoint normalization is not z-score")
    if int(checkpoint.get("train_sampling_seed")) != 43 or int(checkpoint.get("model_seed", checkpoint.get("seed"))) != 42:
        raise SystemExit("checkpoint seeds are not train sampling 43 and model 42")
    if str(checkpoint.get("task")) != "AllSpC2All" or str(checkpoint.get("penetration_rate")) != "p5_p15":
        raise SystemExit("checkpoint task or penetration differs")
    if str(checkpoint.get("conservation_mode")) != "projected":
        raise SystemExit("checkpoint is not the projected model")
    if str(checkpoint.get("physical_definition_version")) != "independent_fcd_v1":
        raise SystemExit("checkpoint physical version differs")


def history_check(run_dir: Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    rows = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
    ranked = sorted((float(row["val_inflow_mae"]), int(row["epoch"])) for row in rows)
    best_value, best_epoch = ranked[0]
    ties = [epoch for value, epoch in ranked if value == best_value]
    if best_epoch != int(checkpoint["epoch"]) or abs(best_value - float(checkpoint["best_metric"])) > 1e-12:
        raise SystemExit(
            f"checkpoint epoch {checkpoint['epoch']} metric {checkpoint['best_metric']} "
            f"is not the earliest validation inflow minimum {best_epoch} {best_value}"
        )
    return {
        "rule": "earliest minimum of validation inflow MAE; historical file best_checkpoint.pt",
        "selection_rule_field": checkpoint.get("selection_rule"),
        "epoch_index": int(checkpoint["epoch"]),
        "epoch_no": int(checkpoint["epoch"]) + 1,
        "best_metric": float(checkpoint["best_metric"]),
        "tied_epoch_indexes": ties,
        "history_rows": len(rows),
    }


def coverage_rows(data_root: Path, rate: str, split: str) -> list[dict[str, Any]]:
    manifest = json.loads((data_root / "split_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for day in manifest[split]:
        path = data_root / rate / split / str(day) / "all.npz"
        with np.load(path) as handle:
            slots = np.asarray(handle["target_slot"])
        rows.append(
            {
                "date": str(day),
                "windows": int(slots.shape[0]),
                "target_slot_min": int(slots.min()),
                "target_slot_max": int(slots.max()),
            }
        )
    return rows


def hour_histogram(slots: np.ndarray) -> list[dict[str, int]]:
    hours = hours_from_target_slot(slots)
    counts = np.bincount(hours, minlength=24)
    return [{"hour": f"{hour:02d}", "windows": int(counts[hour])} for hour in range(24)]


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def predict_physical(model, batch: dict[str, Any], criterion, device: torch.device) -> torch.Tensor:
    outputs = predict_with_aux(model, batch, amp="none", device=device)
    return criterion.denormalize(outputs["final_pred"])


class MomentRecorder:
    def __init__(self) -> None:
        self.calls = 0
        self.n = 0.0
        self.mean = np.zeros(D_MODEL, dtype=np.float64)
        self.m2 = np.zeros(D_MODEL, dtype=np.float64)
        self.shapes: list[tuple[int, ...]] = []
        self.eval_flags: list[bool] = []
        self.handle = None

    def install(self, module) -> "MomentRecorder":
        self.handle = module.register_forward_hook(self)
        return self

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def __call__(self, module, _inputs, output):
        self.calls += 1
        if not torch.is_tensor(output) or output.ndim != 4 or int(output.shape[-1]) != D_MODEL:
            raise RuntimeError(f"temporal output is {None if not torch.is_tensor(output) else tuple(output.shape)}")
        self.shapes.append(tuple(int(value) for value in output.shape))
        self.eval_flags.append(not bool(module.training))
        values = output.detach().to(dtype=torch.float64)
        count = float(values.shape[0] * values.shape[1] * values.shape[2])
        mean = values.mean(dim=(0, 1, 2))
        second = (values - mean).square().sum(dim=(0, 1, 2))
        self.n, self.mean, self.m2 = merge_moments(
            self.n, self.mean, self.m2, count, mean.cpu().numpy(), second.cpu().numpy()
        )


class ChannelScale:
    def __init__(self, channel: int, mu: float, alpha: float) -> None:
        if channel < 0 or channel >= D_MODEL:
            raise ValueError(f"channel {channel} is outside 0..{D_MODEL - 1}")
        self.channel = int(channel)
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.calls = 0
        self.sum_sq = 0.0
        self.positions = 0
        self.shapes: list[tuple[int, ...]] = []
        self.handle = None

    def install(self, module) -> "ChannelScale":
        self.handle = module.register_forward_hook(self)
        return self

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def __call__(self, _module, _inputs, output):
        self.calls += 1
        if not torch.is_tensor(output) or output.ndim != 4 or int(output.shape[-1]) != D_MODEL:
            raise RuntimeError("channel scale saw a tensor that is not [B, T, N, 128]")
        if int(output.shape[1]) != 12:
            raise RuntimeError(f"temporal time axis is {output.shape[1]}, expected 12")
        self.shapes.append(tuple(int(value) for value in output.shape))
        original = output[..., self.channel]
        mu = original.new_tensor(float(np.float32(self.mu)))
        alpha = original.new_tensor(float(np.float32(self.alpha)))
        updated = mu + alpha * (original - mu)
        delta = (updated - original).detach()
        self.sum_sq += float(delta.to(dtype=torch.float64).square().sum().item())
        self.positions += int(delta.numel())
        cloned = output.clone()
        cloned[..., self.channel] = updated
        return cloned

    def rms(self) -> dict[str, float]:
        if self.positions <= 0:
            raise RuntimeError("channel scale did not see a position")
        return {
            "sum_sq_channel_delta": self.sum_sq,
            "temporal_position_count": self.positions,
            "intervened_channel_rms_delta": float(np.sqrt(self.sum_sq / self.positions)),
            "hidden_vector_rms_delta": float(np.sqrt(self.sum_sq / (self.positions * D_MODEL))),
        }


def first_batch(loader):
    return next(iter(loader))


def dry_run(model, criterion, batch, device: torch.device, log: Log) -> dict[str, Any]:
    model.eval()
    block = model.blocks[0]
    temporal = block.temporal
    if type(temporal).__name__ != "TemporalSelfAttention" or len(model.blocks) != 1:
        raise SystemExit("the loaded model is not one factorized temporal block")
    seen: dict[str, Any] = {}

    def remember(name: str):
        def hook(_module, _inputs, output):
            seen.setdefault(name, []).append(tuple(int(value) for value in output.shape))

        return hook

    parent = temporal.register_forward_hook(remember("temporal"))
    child = temporal.out_proj.register_forward_hook(remember("out_proj"))
    moved = move_batch(batch, device)
    with torch.no_grad():
        first = predict_physical(model, moved, criterion, device)
        parent.remove()
        child.remove()
        parent_calls = len(seen["temporal"])
        second = predict_physical(model, moved, criterion, device)
        untouched_calls = len(seen["temporal"])
    if parent_calls != 1 or untouched_calls != 1:
        raise SystemExit(f"temporal hook calls before/after removal: {parent_calls}/{untouched_calls}")
    temporal_shape = seen["temporal"][0]
    projection_shape = seen["out_proj"][0]
    if len(temporal_shape) != 4 or temporal_shape[1] != 12 or temporal_shape[-1] != D_MODEL:
        raise SystemExit(f"temporal return shape {temporal_shape}")
    if projection_shape[0] != temporal_shape[0] * temporal_shape[2] or projection_shape[-1] != D_MODEL:
        raise SystemExit(f"out_proj shape {projection_shape} is not [B*N, T, 128] beside {temporal_shape}")

    with torch.no_grad():
        tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
        hidden = model._embed_shared(moved["x"], tod, dow)
        captured: dict[str, torch.Tensor] = {}

        def grab(_module, _inputs, output):
            captured["output"] = output.detach()

        handle = temporal.register_forward_hook(grab)
        projected = temporal(block.temporal_norm(hidden))
        handle.remove()
        if not torch.equal(captured["output"], projected):
            raise SystemExit("hook output is not the temporal module return")
        if block.dropout.training or temporal.training or model.training:
            raise SystemExit("dry-run is not in eval mode")
        dropped = block.dropout(projected)
        if not torch.equal(dropped, projected):
            raise SystemExit("eval dropout changed the temporal return")
        residual = hidden + dropped
        if residual.shape != hidden.shape:
            raise SystemExit("residual shape drifted")

    repeat_gap = float((first - second).abs().max().item())
    math_sdp = False
    if repeat_gap > 1e-5:
        set_math_sdp(True)
        math_sdp = True
        with torch.no_grad():
            left = predict_physical(model, moved, criterion, device)
            right = predict_physical(model, moved, criterion, device)
        repeat_gap = float((left - right).abs().max().item())
        first = left
    if repeat_gap > IDENTITY_MAX_ABS_PRED:
        raise SystemExit(f"repeated eval differs by {repeat_gap} after the kernel choice")

    mu = float(np.float32(0.123))
    saved: dict[str, torch.Tensor] = {}

    def keep_original(_module, _inputs, output):
        saved["original"] = output.detach()

    def keep_edited(_module, _inputs, output):
        saved["edited"] = output.detach()

    pre = temporal.register_forward_hook(keep_original)
    scale = ChannelScale(CONTROL_CHANNEL, mu, 0.0)
    scale.install(temporal)
    post = temporal.register_forward_hook(keep_edited)
    try:
        with torch.no_grad():
            muted = predict_physical(model, moved, criterion, device)
    finally:
        pre.remove()
        scale.close()
        post.remove()
    if scale.calls != 1 or "edited" not in saved:
        raise SystemExit("alpha=0 hook did not run once on the temporal return")
    original = saved["original"]
    edited = saved["edited"]
    untouched = float(
        torch.cat((edited[..., :CONTROL_CHANNEL], edited[..., CONTROL_CHANNEL + 1 :]), dim=-1)
        .sub(torch.cat((original[..., :CONTROL_CHANNEL], original[..., CONTROL_CHANNEL + 1 :]), dim=-1))
        .abs()
        .max()
        .item()
    )
    channel_gap = float((edited[..., CONTROL_CHANNEL] - mu).abs().max().item())
    if untouched != 0.0 or channel_gap != 0.0:
        raise SystemExit(f"alpha=0 edited more than channel 95: untouched {untouched} channel {channel_gap}")
    calls_before_identity = scale.calls
    identity = ChannelScale(CONTROL_CHANNEL, mu, 1.0)
    identity.install(temporal)
    try:
        with torch.no_grad():
            matched = predict_physical(model, moved, criterion, device)
    finally:
        identity.close()
    if scale.calls != calls_before_identity:
        raise SystemExit("a removed channel hook fired again")
    identity_gap = float((matched - first).abs().max().item())
    if identity_gap > IDENTITY_MAX_ABS_PRED:
        raise SystemExit(f"alpha=1 dry-run gap {identity_gap} exceeds {IDENTITY_MAX_ABS_PRED}")
    report = {
        "ok": True,
        "temporal_shape": temporal_shape,
        "out_proj_shape": projection_shape,
        "hook_calls_during_forward": parent_calls,
        "hook_calls_after_removal": untouched_calls,
        "indexed_axis": "last",
        "channel_index_base": 0,
        "control_channel": CONTROL_CHANNEL,
        "eval_dropout_is_identity": True,
        "repeated_forward_max_abs": repeat_gap,
        "math_sdp": math_sdp,
        "alpha1_one_batch_max_abs": identity_gap,
        "alpha0_channel_equals_mu": True,
        "alpha0_untouched_channel_max_abs": untouched,
        "identity_tolerance_max_abs_pred": IDENTITY_MAX_ABS_PRED,
        "identity_tolerance_max_abs_inflow_mae": IDENTITY_MAX_ABS_INFLOW_MAE,
        "stored_replay_tolerance_inflow_mae": STORED_REPLAY_MAX_ABS_INFLOW_MAE,
        "muted_prediction_max_abs_vs_repeat": float((muted - first).abs().max().item()),
    }
    log(
        f"dry-run temporal {temporal_shape} out_proj {projection_shape} "
        f"repeat {repeat_gap:.3e} alpha1 {identity_gap:.3e} math_sdp {math_sdp}"
    )
    return report


def limit_loader(loader, limit: int | None):
    if limit is None:
        return loader, len(loader)
    import itertools

    return itertools.islice(loader, int(limit)), int(limit)


def run_loader(model, loader, criterion, device: torch.device, hook: ChannelScale | None, limit: int | None):
    temporal = model.blocks[0].temporal
    iterable, _expected = limit_loader(loader, limit)
    if hook is not None:
        hook.install(temporal)
    model.eval()
    try:
        with torch.no_grad():
            packed, diagnostics = collect_conservation_predictions(
                iterable,
                lambda batch: predict_with_aux(model, batch, amp="none", device=device),
                criterion=criterion,
                device=device,
            )
    finally:
        if hook is not None:
            hook.close()
    return packed, diagnostics


def summarize_prediction(packed: dict[str, np.ndarray], diagnostics: dict[str, Any], std: np.ndarray) -> dict[str, Any]:
    pred = packed["pred_raw"]
    true = packed["y_raw"]
    if pred.shape != true.shape or int(pred.shape[-1]) != 4 or int(pred.shape[1]) != 1:
        raise RuntimeError(f"prediction shape {pred.shape} is not [S, 1, N, 4]")
    index = np.asarray(packed["sample_index"]).reshape(-1)
    if not np.array_equal(index, np.arange(index.shape[0])):
        raise RuntimeError("sample_index is not the full 0..S-1 order")
    metrics = raw_metrics(pred, true, STATE_CHANNELS, std)
    error = pred.astype(np.float64) - true.astype(np.float64)
    inflow = error[..., 0]
    record = {
        "window_count": int(pred.shape[0]),
        "road_slot_count": int(pred.shape[0] * pred.shape[1] * pred.shape[2]),
        "all_state_mae": float(metrics["mae"]),
        "all_state_bias": float(error.mean()),
        "sum_abs_inflow_error": float(np.abs(inflow).sum()),
        "sum_signed_inflow_error": float(inflow.sum()),
        "inflow_bias": float(inflow.mean()),
        "conservation_mae": float(diagnostics["conservation_mae"]),
        "y_raw_sha256": array_sha256(true),
        "target_slot_sha256": array_sha256(np.asarray(packed["target_slot"])),
    }
    for name in STATE_CHANNELS:
        channel_error = error[..., STATE_CHANNELS.index(name)]
        record[f"{name}_mae"] = float(metrics[f"{name}_mae"])
        record[f"{name}_bias"] = float(channel_error.mean())
    if abs(record["sum_abs_inflow_error"] / record["road_slot_count"] - record["inflow_mae"]) > 1e-6:
        raise RuntimeError("inflow MAE does not match the summed absolute error")
    return record


def slice_records(packed: dict[str, np.ndarray]) -> dict[str, list[dict[str, Any]]]:
    pred = packed["pred_raw"][..., 0].astype(np.float64)
    true = packed["y_raw"][..., 0].astype(np.float64)
    signed = pred - true
    absolute = np.abs(signed)
    slots = np.asarray(packed["target_slot"]).reshape(-1)
    hours = hours_from_target_slot(slots)
    hour_grid = np.broadcast_to(hours.reshape(-1, 1, 1), true.shape)
    hour_stats = accumulate_codes(hour_grid, absolute, signed, true, 24)
    bin_stats = accumulate_codes(inflow_bin_codes(true), absolute, signed, true, len(INFLOW_BIN_LABELS))
    if not rows_reconstruct_total(
        hour_stats["n"], hour_stats["sum_abs"], total_n=true.size, total_sum_abs=float(absolute.sum())
    ):
        raise RuntimeError("hour slices do not rebuild the inflow absolute error")
    if not rows_reconstruct_total(
        bin_stats["n"], bin_stats["sum_abs"], total_n=true.size, total_sum_abs=float(absolute.sum()), atol=SLICE_SUM_ATOL
    ):
        raise RuntimeError("inflow bins do not rebuild the inflow absolute error")

    def rows(stats, labels: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
        built = []
        for index, label in enumerate(labels):
            count = int(stats["n"][index])
            built.append(
                {
                    "label": label,
                    "n": count,
                    "sum_abs": float(stats["sum_abs"][index]),
                    "sum_signed": float(stats["sum_signed"][index]),
                    "sum_truth": float(stats["sum_truth"][index]),
                    "mae": None if count == 0 else float(stats["sum_abs"][index] / count),
                    "bias": None if count == 0 else float(stats["sum_signed"][index] / count),
                    "truth_mean": None if count == 0 else float(stats["sum_truth"][index] / count),
                }
            )
        return built

    return {
        "hour": rows(hour_stats, [f"{hour:02d}" for hour in range(24)]),
        "inflow_true": rows(bin_stats, INFLOW_BIN_LABELS),
    }


def probe_rank(path: Path) -> dict[str, Any]:
    with np.load(path) as handle:
        values = np.asarray(handle["actvar__blocks_0_temporal"], dtype=np.float64)
    if values.shape != (D_MODEL,):
        raise SystemExit(f"{path} actvar shape {values.shape}")
    order, rank = rank_channels(values)
    share = variance_share(values)
    return {
        "path": path.as_posix(),
        "estimator": "mean across probes of per-probe population channel variance",
        "top1": int(order[0]),
        "top2": int(order[1]),
        "channel_95_rank": int(rank[CONTROL_CHANNEL]),
        "channel_95_share": float(share[CONTROL_CHANNEL]),
        "top1_share": float(share[int(order[0])]),
        "variance": values,
        "rank": rank,
        "share": share,
    }


def nearest_probe(run_dir: Path, epoch_no: int) -> dict[str, Any]:
    files = sorted((run_dir / "monitoring" / "channels").glob("epoch_*.npz"))
    if not files:
        raise SystemExit("monitoring channel files are missing")

    def epoch_number(path: Path) -> int:
        return int(path.stem.split("_")[1])

    choice = min(files, key=lambda path: (abs(epoch_number(path) - epoch_no), epoch_number(path)))
    report = probe_rank(choice)
    report["saved_epoch_no"] = epoch_number(choice)
    report["checkpoint_epoch_no"] = epoch_no
    report["same_epoch_as_checkpoint"] = epoch_number(choice) == epoch_no
    report.pop("variance")
    report.pop("rank")
    report.pop("share")
    return report


def condition_record(
    seed: int,
    roles: tuple[str, ...] | list[str],
    channel: int | None,
    alpha: float | None,
    hook_name: str,
    summary: dict[str, Any],
    rms: dict[str, float] | None,
    max_abs: float | None,
    slices: dict[str, list[dict[str, Any]]] | None,
    mu: float | None,
) -> dict[str, Any]:
    record = {
        "sampling_seed": int(seed),
        "seed_kind": "evaluation_sampling_seed",
        "channel_roles": list(roles),
        "channel_index": channel,
        "alpha": alpha,
        "hook": hook_name,
        "mu_float64": mu,
        "mu_float32": None if mu is None else float(np.float32(mu)),
        "max_abs_pred_vs_no_hook": max_abs,
        **summary,
    }
    if rms is None:
        record.update(
            {
                "sum_sq_channel_delta": 0.0,
                "temporal_position_count": 0,
                "intervened_channel_rms_delta": 0.0,
                "hidden_vector_rms_delta": 0.0,
            }
        )
    else:
        record.update(rms)
    if slices is not None:
        record["slices"] = slices
    return record


def score_condition(model, loader, criterion, device, std, seed, channel, alpha, mu, baseline, limit, want_slices):
    hook = None if alpha is None else ChannelScale(int(channel), float(mu), float(alpha))
    started = time.perf_counter()
    packed, diagnostics = run_loader(model, loader, criterion, device, hook, limit)
    summary = summarize_prediction(packed, diagnostics, std)
    if baseline is not None:
        if summary["y_raw_sha256"] != baseline["y_raw_sha256"] or summary["target_slot_sha256"] != baseline["target_slot_sha256"]:
            raise RuntimeError(f"seed {seed} labels moved between conditions")
        if summary["window_count"] != baseline["window_count"]:
            raise RuntimeError(f"seed {seed} window count changed")
    max_abs = None
    if baseline is not None and baseline.get("pred") is not None:
        max_abs = float(np.max(np.abs(packed["pred_raw"].astype(np.float64) - baseline["pred"].astype(np.float64))))
    rms = None if hook is None else hook.rms()
    if hook is not None:
        expected_positions = summary["window_count"] * 12 * int(packed["pred_raw"].shape[2])
        if hook.positions != expected_positions or hook.calls < 1:
            raise RuntimeError(
                f"hook positions {hook.positions} calls {hook.calls} != windows*T*N {expected_positions}"
            )
    slices = slice_records(packed) if want_slices else None
    elapsed = time.perf_counter() - started
    pred = np.array(packed["pred_raw"], dtype=np.float32, copy=True)
    del packed
    return summary, rms, max_abs, slices, pred, elapsed


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    official = args.max_train_batches is None and args.max_val_batches is None and args.stop_after is None
    period = args.period
    scratch = data_audit_root() / period
    log = Log(scratch / "run.log")
    log(f"start period={period} device={args.device} official={official}")
    state = git_state()
    sources = source_locations()
    run_dir = xuancheng26_training_results_3s_root() / RUNS[period]["relative"]
    if not (run_dir / "best_checkpoint.pt").is_file():
        raise SystemExit(f"missing checkpoint {run_dir}")
    before = {
        "checkpoint_mtime_ns": (run_dir / "best_checkpoint.pt").stat().st_mtime_ns,
        "checkpoint_size": (run_dir / "best_checkpoint.pt").stat().st_size,
        "reeval_exists": (run_dir / "reeval").exists(),
    }
    device = torch.device(args.device)
    configure_runtime(device)
    log("opening train and validation windows")
    run, raw = build_run(run_dir, args.device)
    configure_runtime(run.device)
    checkpoint_path = run_dir / "best_checkpoint.pt"
    checkpoint_sha = sha256_file(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    require_control(run, raw, checkpoint, period)
    assert_conservation_checkpoint(checkpoint, run.config, normalization_sha256=run.package["state_normalization_sha256"])
    if checkpoint.get("graph_sha256") != run.graph_info["graph_sha256"]:
        raise SystemExit("checkpoint graph SHA256 differs")
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    data_sha = train_data_sha256(run.data_root, run.rate, run.task, run.package["days"]["train"])
    if data_sha != checkpoint.get("data_file_sha256"):
        raise SystemExit("training-file SHA256 differs from the checkpoint")
    if run.package["state_normalization_sha256"] != checkpoint.get("normalization_sha256"):
        raise SystemExit("target scaler SHA256 differs from the checkpoint")
    selected = history_check(run_dir, checkpoint)
    weight_sha = state_dict_sha256(checkpoint["model_state_dict"])
    model = run.build_model()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    loaded_sha = state_dict_sha256(model.state_dict())
    if loaded_sha != weight_sha:
        raise SystemExit("loaded weights do not hash to the checkpoint state_dict")
    log(f"loaded epoch {selected['epoch_index']} sha256 {checkpoint_sha[:12]}")

    train_loader = build_loader(
        run.datasets["train"],
        batch_size=int(run.config["eval_batch_size"]),
        shuffle=False,
        seed=0,
        num_workers=0,
    )
    dry = dry_run(model, run.criterion, first_batch(train_loader), run.device, log)
    if args.stop_after == "dry-run":
        write_json(scratch / "dry_run.json", jsonable({"period": period, "dry_run": dry, "source": sources, **state}))
        log("stopped after dry-run")
        return

    train_windows = len(run.datasets["train"])
    expected_positions = train_windows * 12 * int(run.num_nodes)
    stats_path = scratch / "channel_stats.json"
    if args.resume_stats and stats_path.is_file() and official:
        stats_payload = json.loads(stats_path.read_text(encoding="utf-8"))
        mean = np.asarray(stats_payload["mean"], dtype=np.float64)
        variance = np.asarray(stats_payload["population_variance"], dtype=np.float64)
        log("resumed channel stats")
    else:
        recorder = MomentRecorder()
        recorder.install(model.blocks[0].temporal)
        started = time.perf_counter()
        try:
            iterable, _expected = limit_loader(train_loader, args.max_train_batches)
            seen = 0
            with torch.no_grad():
                for batch in iterable:
                    moved = move_batch(batch, run.device)
                    predict_physical(model, moved, run.criterion, run.device)
                    seen += int(moved["x"].shape[0])
                    if recorder.calls % 20 == 0:
                        log(f"train replay batches {recorder.calls} windows {seen}")
        finally:
            recorder.close()
        elapsed = time.perf_counter() - started
        if official and (seen != train_windows or int(recorder.n) != expected_positions or recorder.calls != len(train_loader)):
            raise SystemExit(
                f"train coverage windows {seen}/{train_windows} positions {recorder.n}/{expected_positions} calls {recorder.calls}"
            )
        if not recorder.eval_flags or not all(recorder.eval_flags):
            raise SystemExit("train replay was not in eval")
        mean = recorder.mean
        variance = population_variance(recorder.m2, recorder.n)
        if not np.isfinite(variance).all():
            raise SystemExit("channel variance is non-finite")
        stats_payload = {
            "mean": mean.tolist(),
            "population_variance": variance.tolist(),
            "element_count": recorder.n,
            "windows": seen,
            "batches": recorder.calls,
            "seconds": elapsed,
            "shape0": recorder.shapes[0],
        }
        write_json(stats_path, jsonable(stats_payload))
        log(f"channel stats in {elapsed:.1f}s positions {int(recorder.n)}")
    if args.stop_after == "stats":
        log("stopped after stats")
        return

    share = variance_share(variance)
    order, rank = rank_channels(variance)
    selection = select_channels(variance)
    groups = unique_channels(selection)
    epoch100 = probe_rank(run_dir / "monitoring" / "channels" / "epoch_100.npz")
    nearest = nearest_probe(run_dir, selected["epoch_no"])
    differs = int(order[0]) != int(epoch100["top1"]) or int(rank[CONTROL_CHANNEL]) != int(epoch100["channel_95_rank"])
    log(
        f"top1 {selection['top1']} share {share[selection['top1']]:.6f} "
        f"top2 {selection['top2']} ordinary {selection['ordinary']} "
        f"channel95 rank {int(rank[CONTROL_CHANNEL])} epoch100 top1 {epoch100['top1']} differs {differs}"
    )

    loaders = []
    label_hashes = []
    for seed, single in iter_sampling_loaders(run.loaders["validation"]):
        dataset = single.dataset
        label_hashes.append(array_sha256(np.asarray(dataset.y_raw)))
        loaders.append(
            (
                int(seed),
                build_loader(
                    dataset,
                    batch_size=int(run.config["eval_batch_size"]),
                    shuffle=False,
                    seed=42,
                    num_workers=0,
                ),
            )
        )
    if [seed for seed, _loader in loaders] != list(SAMPLING_SEEDS):
        raise SystemExit("validation seed order is not 42–46")
    if len(set(label_hashes)) != 1:
        raise SystemExit("validation y_raw differs across sampling seeds")
    if args.max_val_batches is not None:
        loaders = loaders[:1]

    std = np.asarray(run.std_y)
    baselines: dict[int, dict[str, Any]] = {}
    conditions = []
    for seed, loader in loaders:
        summary, _rms, _gap, slices, pred, elapsed = score_condition(
            model, loader, run.criterion, run.device, std, seed,
            channel=None, alpha=None, mu=None, baseline=None,
            limit=args.max_val_batches, want_slices=True,
        )
        baselines[seed] = {**summary, "pred": pred}
        conditions.append(condition_record(seed, ["baseline"], None, None, "none", summary, None, None, slices, None))
        log(f"baseline seed {seed} inflow {summary['inflow_mae']:.6f} in {elapsed:.1f}s")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    stored_gap = None
    if official:
        sampling = json.loads((run_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
        stored_mean = float(json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))["inflow_mae"])
        gaps = []
        for seed, row in baselines.items():
            stored_seed = float(sampling["per_seed"][str(seed)]["inflow_mae"])
            gaps.append(abs(row["inflow_mae"] - stored_seed))
            if gaps[-1] > STORED_REPLAY_MAX_ABS_INFLOW_MAE:
                raise SystemExit(
                    f"seed {seed} inflow MAE {row['inflow_mae']} differs from stored {stored_seed} by {gaps[-1]}"
                )
        replay_mean = equal_weight_mean(row["inflow_mae"] for row in baselines.values())
        stored_gap = abs(replay_mean - stored_mean)
        if stored_gap > STORED_REPLAY_MAX_ABS_INFLOW_MAE:
            raise SystemExit(f"five-seed inflow MAE {replay_mean} differs from stored {stored_mean} by {stored_gap}")
        file_mean_gap = abs(replay_mean - float(sampling["mean"]["inflow_mae"]))
        if file_mean_gap > STORED_REPLAY_MAX_ABS_INFLOW_MAE:
            raise SystemExit(f"replay mean differs from sampling mean file by {file_mean_gap}")
        log(f"baseline matches stored inflow MAE within {max(gaps + [stored_gap]):.3e}")
    if args.stop_after == "baseline":
        log("stopped after baseline")
        return

    identity_gaps = []
    for group in groups:
        channel = int(group["channel_index"])
        roles = tuple(group["roles"])
        mu = float(mean[channel])
        for seed, loader in loaders:
            summary, rms, gap, _slices, _pred, elapsed = score_condition(
                model, loader, run.criterion, run.device, std, seed,
                channel=channel, alpha=1.0, mu=mu, baseline=baselines[seed],
                limit=args.max_val_batches, want_slices=False,
            )
            if gap is None or gap > IDENTITY_MAX_ABS_PRED:
                raise SystemExit(f"alpha=1 seed {seed} channel {channel} max abs {gap}")
            if abs(summary["inflow_mae"] - baselines[seed]["inflow_mae"]) > IDENTITY_MAX_ABS_INFLOW_MAE:
                raise SystemExit(
                    f"alpha=1 seed {seed} channel {channel} inflow MAE moved by "
                    f"{summary['inflow_mae'] - baselines[seed]['inflow_mae']}"
                )
            identity_gaps.append(gap)
            conditions.append(
                condition_record(seed, list(roles), channel, 1.0, "scale_one_channel", summary, rms, gap, None, mu)
            )
            log(f"identity seed {seed} channel {channel} max_abs {gap:.3e} in {elapsed:.1f}s")
        for alpha in (0.5, 0.0):
            want_slices = bool(set(roles) & {"top1", "ordinary"})
            for seed, loader in loaders:
                summary, rms, gap, slices, _pred, elapsed = score_condition(
                    model, loader, run.criterion, run.device, std, seed,
                    channel=channel, alpha=alpha, mu=mu, baseline=baselines[seed],
                    limit=args.max_val_batches, want_slices=want_slices,
                )
                conditions.append(
                    condition_record(
                        seed, list(roles), channel, alpha, "scale_one_channel", summary, rms, gap, slices, mu
                    )
                )
                log(
                    f"scale seed {seed} channel {channel} roles {'+'.join(roles)} "
                    f"alpha {alpha} inflow {summary['inflow_mae']:.6f} in {elapsed:.1f}s"
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    end_sha = state_dict_sha256(model.state_dict())
    if end_sha != weight_sha:
        raise SystemExit("model weights changed during the audit")
    after = {
        "checkpoint_mtime_ns": (run_dir / "best_checkpoint.pt").stat().st_mtime_ns,
        "checkpoint_size": (run_dir / "best_checkpoint.pt").stat().st_size,
        "reeval_exists": (run_dir / "reeval").exists(),
    }
    if after != before:
        raise SystemExit(f"run directory changed: {before} -> {after}")

    train_coverage = coverage_rows(Path(run.data_root), run.rate, "train")
    val_coverage = coverage_rows(Path(run.data_root), run.rate, "validation")
    if official and sum(row["windows"] for row in train_coverage) != train_windows:
        raise SystemExit("train date counts do not add up to the loaded dataset")
    if official and sum(row["windows"] for row in val_coverage) != len(run.datasets["validation"]):
        raise SystemExit("validation date counts do not add up to the loaded dataset")
    other_count = 0
    for row in conditions:
        for item in (row.get("slices") or {}).get("inflow_true", []):
            if item["label"] == "other":
                other_count += int(item["n"])
    payload = {
        "period": period,
        "status": "complete" if official else "partial",
        "official": official,
        "git_head": state["git_head"],
        "dirty_porcelain": state["porcelain"],
        "torch": torch.__version__,
        "source": sources,
        "dry_run": dry,
        "identity": {
            "period": period,
            "run_id": RUNS[period]["run_id"],
            "run_dir": run_dir.as_posix(),
            "dataset_id": raw["dataset_id"],
            "experiment_id": raw["experiment_id"],
            "checkpoint_file": "best_checkpoint.pt",
            "checkpoint_sha256": checkpoint_sha,
            "state_dict_sha256": weight_sha,
            "checkpoint_selection": selected,
            "train_sampling_seed": 43,
            "model_seed": 42,
            "evaluation_sampling_seeds": list(SAMPLING_SEEDS),
            "input_normalization_mode": "zscore",
            "clip_grad_norm": 50.0,
            "physical_definition_version": "independent_fcd_v1",
            "data_file_sha256": data_sha,
            "normalization_sha256": checkpoint.get("normalization_sha256"),
            "graph_sha256": checkpoint.get("graph_sha256"),
            "parameter_count": int(checkpoint.get("model_parameter_count") or model.parameter_count()),
            "config_sha256": sha256_file(run_dir / "resolved_config.json"),
            "eval_batch_size": int(run.config["eval_batch_size"]),
            "amp": "none",
            "allow_tf32": False,
            "prediction": "denormalized final_pred after the conservation projection",
            "bias_definition": "prediction minus true value, raw vehicle counts",
            "metric_unit": "vehicles per 5-minute road slot",
            "hidden_unit": "model activation units",
            "variance_definition": (
                "population variance of blocks.0.temporal over the train seed-43 windows, "
                "the 12 history steps, and the roads; float64 Chan merge"
            ),
        },
        "coverage": {
            "train_sampling_seed": 43,
            "train_windows": train_windows,
            "train_dates": train_coverage,
            "train_hour_windows": hour_histogram(np.asarray(run.datasets["train"].target_slot)),
            "validation_windows_per_seed": len(run.datasets["validation"]),
            "validation_dates": val_coverage,
            "validation_hour_windows": hour_histogram(np.asarray(run.datasets["validation"].target_slot)),
            "validation_label_sha256": label_hashes[0],
            "label_alignment": "iter_sampling_loaders required equal y, y_raw, day_index, window_start_slot, and target_slot",
            "subset": None if official else "limited batches; not an official result",
        },
        "selection": {
            "top1": int(selection["top1"]),
            "top2": int(selection["top2"]),
            "ordinary": int(selection["ordinary"]),
            "channel_95": CONTROL_CHANNEL,
            "top1_share": float(share[int(selection["top1"])]),
            "top2_share": float(share[int(selection["top2"])]),
            "ordinary_share": float(share[int(selection["ordinary"])]),
            "ordinary_rank": int(rank[int(selection["ordinary"])]),
            "channel_95_share": float(share[CONTROL_CHANNEL]),
            "channel_95_rank": int(rank[CONTROL_CHANNEL]),
            "groups": [{"channel_index": int(group["channel_index"]), "roles": list(group["roles"])} for group in groups],
            "epoch100_probe_top1": int(epoch100["top1"]),
            "epoch100_probe_top2": int(epoch100["top2"]),
            "epoch100_probe_channel_95_rank": int(epoch100["channel_95_rank"]),
            "epoch100_probe_channel_95_share": float(epoch100["channel_95_share"]),
            "epoch100_probe_top1_share": float(epoch100["top1_share"]),
            "best_population_rank_differs_from_epoch100_probe": bool(differs),
            "nearest_saved_probe": nearest,
            "element_count": float(stats_payload["element_count"]),
            "variance_share_sum": float(share.sum()),
        },
        "channels": [
            {
                "channel_index": index,
                "mean": float(mean[index]),
                "population_variance": float(variance[index]),
                "variance_share": float(share[index]),
                "rank": int(rank[index]),
                "roles": [role for role in ROLE_ORDER if int(selection[role]) == index],
                "epoch100_probe_mean_variance": float(epoch100["variance"][index]),
                "epoch100_probe_mean_rank": int(epoch100["rank"][index]),
                "epoch100_probe_mean_share": float(epoch100["share"][index]),
            }
            for index in range(D_MODEL)
        ],
        "conditions": conditions,
        "qc": {
            "hook_dry_run_ok": True,
            "identity_ok": official and bool(identity_gaps) and max(identity_gaps) <= IDENTITY_MAX_ABS_PRED,
            "identity_max_abs_pred": None if not identity_gaps else float(max(identity_gaps)),
            "baseline_matches_stored": official and stored_gap is not None and stored_gap <= STORED_REPLAY_MAX_ABS_INFLOW_MAE,
            "stored_inflow_mae_gap": stored_gap,
            "variance_share_sums_to_one": abs(float(share.sum()) - 1.0) <= 1e-12,
            "element_count_ok": official and float(stats_payload["element_count"]) == float(expected_positions),
            "slice_reconstruction_ok": True,
            "label_alignment_ok": len(set(label_hashes)) == 1,
            "selection_uses_train_only": True,
            "interventions_use_validation_only": True,
            "eval_mode": True,
            "parameters_unchanged": True,
            "run_directory_unchanged": True,
            "inflow_other_bin_count": other_count,
            "math_sdp": bool(dry["math_sdp"]),
        },
    }
    destination = AUDIT_DIR / "periods" / f"{period}.json" if official else scratch / "partial.json"
    write_json(destination, jsonable(payload))
    log(f"wrote {destination}")


if __name__ == "__main__":
    main()
