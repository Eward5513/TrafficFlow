"""Batch-level gradient and AdamW observations for an enabled MSTT monitor.

The sampler is independent of ``RunMonitor.wants_capture``. It does not choose a
clip threshold and it does not apply a second gradient transform. Counters and
moment tensors belong to the monitor; the training optimizer is only read.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

UPDATE_SAMPLES_JSONL = "update_samples.jsonl"
UPDATE_SAMPLES_CSV = "update_samples.csv"
UPDATE_MODULES_CSV = "update_modules.csv"
UPDATE_SEGMENTS_CSV = "update_segments.csv"
MOMENT_LAGS_JSONL = "moment_lags.jsonl"
MOMENT_LAGS_CSV = "moment_lags.csv"
MOMENT_LAG_GROUPS_CSV = "moment_lag_groups.csv"

DEFAULT_SAMPLE_INTERVAL = 25
DEFAULT_TAIL_BATCHES = 3
DEFAULT_EPOCH1_HEAD = 32
DEFAULT_MAX_WINDOWS = 8
LATE_ANCHOR_FRACTION = 0.75
RECORD_LAGS = tuple(list(range(0, 17)) + [32, 64])
MAX_LAG = 64
REASON_ORDER = ("interval", "tail", "epoch1_head", "anchor_early", "anchor_late")
CAP_NOTE = "observation_cap_is_not_disappearance"
LAG_NOTE = (
    "Adaptive AdamW displacements with subsequent gradients held fixed. "
    "Only the anchor step feeds g_raw to the counterfactual moments. "
    "Reaching the lag cap does not mean the moment difference has vanished."
)
SAMPLE_NOTE = (
    "Detail rows are every monitor_update_sample_interval batch starting at 1, "
    "plus the last 3 batches, epoch 1's first 32 batches, and both anchors. "
    "Segment median and p90 use those detail rows. clip_trigger_rate uses every "
    "lightweight step in the segment. The epoch-1 head and the tail stay inside "
    "this denominator."
)
DISPLACEMENT_DEFINITION = (
    "theta_after - theta_before from torch.optim.AdamW. "
    "Decoupled weight decay is param * (1 - lr * weight_decay) - param and is applied "
    "before the adaptive term. The adaptive term is -lr * m_hat / (sqrt(v_hat) + eps) "
    "with m_hat and v_hat bias-corrected. Total displacement is decay plus adaptive. "
    "Same-step norms use the total displacement. Lag norms use the adaptive term only, "
    "on one shared theta. Reductions sum squares in float64. "
    "A zero denominator leaves the ratio null."
)

UPDATE_SAMPLE_FIELDS = (
    "run_id", "epoch_index", "epoch_no", "step_index", "batch_no", "batches_in_epoch",
    "batch_size", "learning_rate", "optimizer_step_skipped", "optimizer_step_no",
    "sample_reason", "segment", "grad_norm_raw", "grad_norm_used", "grad_diff_norm",
    "grad_cosine", "update_norm", "weight_norm_before", "relative_update",
    "param_tensor_count", "param_numel", "delta_used_norm", "delta_raw_norm",
    "delta_diff_norm", "delta_relative", "delta_length_ratio", "delta_cosine",
    "delta_relative_null_reason", "delta_cosine_null_reason", "adaptive_used_norm",
    "adaptive_raw_norm", "decay_used_norm", "delta_used_match_abs", "delta_used_match_rel",
    "valid_update", "gradients_identical", "nonfinite", "dtype", "sampling_denominator",
)
UPDATE_MODULE_FIELDS = (
    "run_id", "epoch_index", "epoch_no", "step_index", "batch_no", "module",
    "grad_norm_raw", "grad_norm_used", "grad_diff_norm", "grad_cosine",
    "update_norm", "weight_norm_before", "relative_update", "param_tensor_count",
    "param_numel", "delta_used_norm", "delta_raw_norm", "delta_diff_norm",
    "delta_relative", "delta_cosine",
)
SEGMENT_FIELDS = (
    "epoch_index", "epoch_no", "segment", "metric", "sample_count", "median", "p90",
    "lightweight_count", "clip_trigger_rate", "batches_in_epoch", "observed_batches",
    "detail_denominator", "learning_rate_min", "learning_rate_max", "sampling_note",
)
LAG_FIELDS = (
    "run_id", "anchor_id", "anchor_epoch_index", "anchor_epoch_no", "anchor_batch_no",
    "anchor_step_index", "anchor_position", "lag", "epoch_index", "epoch_no",
    "step_index", "batch_no", "batches_in_epoch", "learning_rate", "optimizer_step_no",
    "adaptive_diff_norm", "adaptive_used_norm", "adaptive_raw_norm", "relative_diff",
    "length_ratio", "cosine", "relative_null_reason", "cosine_null_reason",
    "identical_anchor_input", "param_tensor_count", "param_numel", "displacement_scope",
    "shared_subsequent_gradient", "note",
)
LAG_GROUP_FIELDS = (
    "anchor_epoch_no", "anchor_position", "lag", "valid_count", "null_count",
    "relative_median", "relative_p90",
)
WINDOW_STATUS_FIELDS = (
    "kind", "run_id", "anchor_id", "anchor_epoch_index", "anchor_epoch_no",
    "anchor_batch_no", "anchor_position", "status", "reason", "last_lag",
    "epoch_index", "epoch_no", "effect_note",
)
SEGMENT_METRICS = (
    "grad_norm_raw", "grad_norm_used", "update_norm", "relative_update", "delta_relative",
)


def late_anchor_batch(n_batches: int) -> int:
    """1-based batch at about 75% of the epoch, including a 1-batch epoch."""
    count = int(n_batches)
    if count < 1:
        raise ValueError(f"late anchor requires at least one batch, got {n_batches}")
    return 1 + math.floor(LATE_ANCHOR_FRACTION * (count - 1))


def epoch_segment(batch_no: int, n_batches: int) -> str:
    """Split one epoch into front, middle, and back by that epoch's batch position."""
    count = int(n_batches)
    number = int(batch_no)
    if count <= 1 or number <= count / 3.0:
        return "front"
    if number <= 2.0 * count / 3.0:
        return "middle"
    return "back"


def detail_sample_plan(
    n_batches: int,
    epoch_no: int,
    *,
    interval: int = DEFAULT_SAMPLE_INTERVAL,
    tail: int = DEFAULT_TAIL_BATCHES,
    epoch1_head: int = DEFAULT_EPOCH1_HEAD,
) -> dict[int, tuple[str, ...]]:
    """1-based batches to record, with every reason that selected the batch.

    ``epoch_no`` is 1-based. The plan does not look at gradient values.
    """
    count = int(n_batches)
    if count < 0:
        raise ValueError(f"batch count must be non-negative, got {n_batches}")
    if int(interval) < 1:
        raise ValueError(f"sample interval must be positive, got {interval}")
    selected: dict[int, list[str]] = {}

    def add(batch_no: int, reason: str) -> None:
        number = int(batch_no)
        if 1 <= number <= count:
            selected.setdefault(number, [])
            if reason not in selected[number]:
                selected[number].append(reason)

    batch_no = 1
    while batch_no <= count:
        add(batch_no, "interval")
        batch_no += int(interval)
    for offset in range(min(int(tail), count)):
        add(count - offset, "tail")
    if int(epoch_no) == 1:
        for number in range(1, min(int(epoch1_head), count) + 1):
            add(number, "epoch1_head")
    if count:
        add(1, "anchor_early")
        add(late_anchor_batch(count), "anchor_late")
    return {
        number: tuple(reason for reason in REASON_ORDER if reason in reasons)
        for number, reasons in sorted(selected.items())
    }


def logical_module_name(parameter_name: str) -> str:
    """Use the training monitor's module names, including every embedding parameter."""
    from MSTT.monitoring import _logical_module

    return _logical_module(parameter_name)


def existing_optimizer_state(optimizer: torch.optim.Optimizer, param: torch.nn.Parameter):
    """Return a parameter's AdamW state, or None. Does not create a missing entry."""
    state = optimizer.state
    if param not in state:
        return None
    bucket = state[param]
    if len(bucket) == 0:
        return None
    return bucket


def _group_kwargs(group: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "lr": group["lr"],
        "betas": group["betas"],
        "eps": group["eps"],
        "amsgrad": bool(group.get("amsgrad", False)),
        "foreach": group.get("foreach", None),
        "capturable": bool(group.get("capturable", False)),
        "fused": group.get("fused", None),
        "maximize": bool(group.get("maximize", False)),
        "differentiable": False,
    }


def predict_displacements(
    optimizer: torch.optim.Optimizer,
    grad_by_name: Mapping[str, torch.Tensor | None],
    name_by_id: Mapping[int, str],
) -> dict[str, torch.Tensor]:
    """Read-only AdamW displacement, ``theta_after - theta_before``, per named parameter.

    A parameter with ``grad is None`` is omitted. The real parameter and the real
    optimizer state are not written.
    """
    predictions: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for group in optimizer.param_groups:
            chosen: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
            for param in group["params"]:
                name = name_by_id.get(id(param))
                if name is None:
                    continue
                grad = grad_by_name.get(name)
                if grad is None:
                    continue
                chosen.append((name, param, grad.detach()))
            if not chosen:
                continue
            shadows: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
            for name, param, grad in chosen:
                shadow = param.detach().clone().requires_grad_(True)
                shadow.grad = grad.clone()
                shadows.append((name, param, shadow))
            shadow_opt = torch.optim.AdamW(
                [{"params": [shadow for _, _, shadow in shadows], "weight_decay": group["weight_decay"]}],
                **_group_kwargs(group),
            )
            for _name, param, shadow in shadows:
                source = existing_optimizer_state(optimizer, param)
                if source is None:
                    continue
                copied = {
                    "step": source["step"].detach().clone(),
                    "exp_avg": source["exp_avg"].detach().clone(),
                    "exp_avg_sq": source["exp_avg_sq"].detach().clone(),
                }
                if "max_exp_avg_sq" in source:
                    copied["max_exp_avg_sq"] = source["max_exp_avg_sq"].detach().clone()
                shadow_opt.state[shadow] = copied
            shadow_opt.step()
            for name, param, shadow in shadows:
                predictions[name] = (shadow.detach() - param.detach()).clone()
    return predictions


def moments_after(
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad: torch.Tensor,
    beta1: float,
    beta2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Out-of-place copy of AdamW's moment update. Does not write ``exp_avg``."""
    one_minus_beta1 = 1 - float(beta1)
    new_m = torch.lerp(exp_avg, grad, one_minus_beta1)
    new_v = exp_avg_sq.mul(float(beta2)).addcmul(grad, grad, value=1 - float(beta2))
    return new_m, new_v


def adaptive_displacement(
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> torch.Tensor:
    """Bias-corrected AdamW adaptive displacement. ``step`` is the post-update count."""
    step_value = float(step)
    bias_correction1 = 1 - float(beta1) ** step_value
    bias_correction2 = 1 - float(beta2) ** step_value
    step_size = float(lr) / bias_correction1
    denom = exp_avg_sq.sqrt() / (bias_correction2 ** 0.5) + float(eps)
    return exp_avg / denom * (-step_size)


def decay_displacement(param: torch.Tensor, lr: float, weight_decay: float) -> torch.Tensor:
    """Decoupled weight-decay displacement from the parameter value before the step."""
    factor = 1 - float(lr) * float(weight_decay)
    theta = param.detach()
    return theta * factor - theta


def _pre_moments(optimizer: torch.optim.Optimizer, param: torch.nn.Parameter) -> tuple[torch.Tensor, torch.Tensor, float]:
    source = existing_optimizer_state(optimizer, param)
    if source is None:
        return torch.zeros_like(param), torch.zeros_like(param), 0.0
    return source["exp_avg"].detach(), source["exp_avg_sq"].detach(), float(source["step"].item())


class _PairStats:
    def __init__(self) -> None:
        self.left_sq: torch.Tensor | None = None
        self.right_sq: torch.Tensor | None = None
        self.diff_sq: torch.Tensor | None = None
        self.dot: torch.Tensor | None = None
        self.numel = 0
        self.tensors = 0

    def add(self, left: torch.Tensor, right: torch.Tensor) -> None:
        left_f = left.detach().double().reshape(-1)
        right_f = right.detach().double().reshape(-1)
        diff = right_f - left_f
        left_sq = torch.dot(left_f, left_f)
        right_sq = torch.dot(right_f, right_f)
        diff_sq = torch.dot(diff, diff)
        dot = torch.dot(right_f, left_f)
        self.left_sq = left_sq if self.left_sq is None else self.left_sq + left_sq
        self.right_sq = right_sq if self.right_sq is None else self.right_sq + right_sq
        self.diff_sq = diff_sq if self.diff_sq is None else self.diff_sq + diff_sq
        self.dot = dot if self.dot is None else self.dot + dot
        self.numel += int(left_f.numel())
        self.tensors += 1

    def values(self) -> tuple[float, float, float, float]:
        def _read(tensor: torch.Tensor | None) -> float:
            return 0.0 if tensor is None else float(tensor.item())

        return _read(self.left_sq), _read(self.right_sq), _read(self.diff_sq), _read(self.dot)


class _NormStats:
    def __init__(self) -> None:
        self.sq: torch.Tensor | None = None
        self.numel = 0
        self.tensors = 0

    def add(self, value: torch.Tensor) -> None:
        flat = value.detach().double().reshape(-1)
        term = torch.dot(flat, flat)
        self.sq = term if self.sq is None else self.sq + term
        self.numel += int(flat.numel())
        self.tensors += 1

    def norm(self) -> float:
        if self.sq is None:
            return 0.0
        return float(torch.sqrt(self.sq).item())


def _norm_from_sq(square: float) -> float:
    return math.sqrt(square) if square > 0.0 else 0.0


def _cosine(dot: float, left_sq: float, right_sq: float) -> tuple[float | None, str | None]:
    if left_sq <= 0.0 or right_sq <= 0.0:
        return None, "zero_vector"
    return dot / math.sqrt(left_sq * right_sq), None


def _relative(diff_sq: float, base_sq: float) -> tuple[float | None, str | None]:
    if base_sq <= 0.0:
        return None, "zero_denominator"
    return math.sqrt(diff_sq) / math.sqrt(base_sq), None


def _length_ratio(used_sq: float, raw_sq: float) -> float | None:
    if raw_sq <= 0.0:
        return None
    return math.sqrt(used_sq) / math.sqrt(raw_sq)


def _pair_metrics(stats: _PairStats) -> dict[str, Any]:
    left_sq, right_sq, diff_sq, dot = stats.values()
    cosine, cosine_reason = _cosine(dot, left_sq, right_sq)
    relative, relative_reason = _relative(diff_sq, left_sq)
    return {
        "left_norm": _norm_from_sq(left_sq),
        "right_norm": _norm_from_sq(right_sq),
        "diff_norm": _norm_from_sq(diff_sq),
        "cosine": cosine,
        "cosine_null_reason": cosine_reason,
        "relative": relative,
        "relative_null_reason": relative_reason,
        "length_ratio": _length_ratio(right_sq, left_sq),
        "tensors": stats.tensors,
        "numel": stats.numel,
    }


def named_parameters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, param) for name, param in model.named_parameters() if param.requires_grad]


def name_map(model: torch.nn.Module) -> dict[int, str]:
    return {id(param): name for name, param in named_parameters(model)}


def current_grads(model: torch.nn.Module) -> dict[str, torch.Tensor | None]:
    return {
        name: None if param.grad is None else param.grad.detach()
        for name, param in named_parameters(model)
    }


def clone_named_grads(model: torch.nn.Module) -> dict[str, torch.Tensor | None]:
    cloned: dict[str, torch.Tensor | None] = {}
    for name, param in named_parameters(model):
        cloned[name] = None if param.grad is None else param.grad.detach().clone()
    return cloned


def _nonfinite(grad_by_name: Mapping[str, torch.Tensor | None]) -> bool:
    for grad in grad_by_name.values():
        if grad is not None and not bool(torch.isfinite(grad).all()):
            return True
    return False


def _dtypes(model: torch.nn.Module) -> str:
    found = {str(param.dtype).replace("torch.", "") for _, param in named_parameters(model)}
    if not found:
        return "none"
    if len(found) == 1:
        return next(iter(found))
    return "mixed"


class _Window:
    def __init__(self, identity: dict[str, Any]) -> None:
        self.identity = identity
        self.completed_lag = -1
        self.identical = False
        self.raw_moments: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.closed = False
        self.last_epoch_index = int(identity["anchor_epoch_index"])
        self.last_epoch_no = int(identity["anchor_epoch_no"])

    def close(self) -> None:
        self.closed = True
        self.raw_moments.clear()


class UpdateTracker:
    """In-memory sample plan, same-step AdamW comparison, and moment windows."""

    def __init__(
        self,
        *,
        run_id: str,
        interval: int = DEFAULT_SAMPLE_INTERVAL,
        max_windows: int = DEFAULT_MAX_WINDOWS,
    ) -> None:
        self.run_id = str(run_id)
        self.interval = int(interval)
        self.max_windows = int(max_windows)
        self.plan: dict[int, tuple[str, ...]] = {}
        self.epoch_index = 0
        self.epoch_no = 1
        self.batches_in_epoch = 0
        self.step_index = 0
        self.capturing_grads = False
        self.successful_steps = 0
        self.lightweight: list[dict[str, Any]] = []
        self.epoch_samples: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self.theta_before: dict[str, torch.Tensor] | None = None
        self.predicted_used: dict[str, torch.Tensor] | None = None
        self.windows: list[_Window] = []
        self.anchors_opened = 0
        self.anchors_untracked = 0
        self.samples_written = 0
        self.lags_written = 0
        self.skipped_steps = 0
        self.windows_capped = 0
        self.windows_interrupted = 0
        self.anomalies: list[str] = []

    def begin_epoch(self, epoch_index: int, n_batches: int) -> None:
        self.epoch_index = int(epoch_index)
        self.epoch_no = int(epoch_index) + 1
        self.batches_in_epoch = max(0, int(n_batches))
        self.plan = detail_sample_plan(self.batches_in_epoch, self.epoch_no, interval=self.interval)
        self.lightweight = []
        self.epoch_samples = []
        self.pending = None
        self.theta_before = None
        self.predicted_used = None
        self.capturing_grads = False

    def begin_step(self, epoch_index: int, step_index: int) -> bool:
        self.epoch_index = int(epoch_index)
        self.epoch_no = int(epoch_index) + 1
        self.step_index = int(step_index)
        self.capturing_grads = (self.step_index + 1) in self.plan
        return self.capturing_grads or any(not window.closed for window in self.windows)

    def note_lightweight(self, step_index: int, triggered: bool, learning_rate: float | None) -> None:
        self.lightweight.append(
            {
                "step_index": int(step_index),
                "batch_no": int(step_index) + 1,
                "clip_triggered": bool(triggered),
                "learning_rate": None if learning_rate is None else float(learning_rate),
            }
        )

    def _active_windows(self) -> list[_Window]:
        return [window for window in self.windows if not window.closed]

    def _location(self) -> dict[str, Any]:
        batch_no = self.step_index + 1
        return {
            "run_id": self.run_id,
            "epoch_index": self.epoch_index,
            "epoch_no": self.epoch_no,
            "step_index": self.step_index,
            "batch_no": batch_no,
            "batches_in_epoch": self.batches_in_epoch,
            "segment": epoch_segment(batch_no, max(self.batches_in_epoch, 1)),
        }

    def _status_row(self, window: _Window | None, identity: Mapping[str, Any], status: str, reason: str) -> dict[str, Any]:
        last_lag = None if window is None or window.completed_lag < 0 else int(window.completed_lag)
        return {
            "kind": "window_status",
            "run_id": self.run_id,
            "anchor_id": identity["anchor_id"],
            "anchor_epoch_index": identity["anchor_epoch_index"],
            "anchor_epoch_no": identity["anchor_epoch_no"],
            "anchor_batch_no": identity["anchor_batch_no"],
            "anchor_position": identity["anchor_position"],
            "status": status,
            "reason": reason,
            "last_lag": last_lag,
            "epoch_index": self.epoch_index,
            "epoch_no": self.epoch_no,
            "effect_note": CAP_NOTE if status == "observation_cap" else None,
        }

    def observe_before_step(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        raw_grads: Mapping[str, torch.Tensor | None] | None,
        *,
        skipped: bool,
        batch_size: int,
        learning_rate: float | None,
    ) -> list[dict[str, Any]]:
        """Compare gradients and advance moment windows. The optimizer is not stepped here."""
        rows: list[dict[str, Any]] = []
        used = current_grads(model)
        raw = used if raw_grads is None else raw_grads
        nonfinite = _nonfinite(used) or _nonfinite(raw)
        is_sample = self.capturing_grads
        reasons = self.plan.get(self.step_index + 1, ())
        anchor_reasons = [reason for reason in reasons if reason.startswith("anchor_")]
        if skipped:
            self.skipped_steps += 1
        if nonfinite:
            for window in self._active_windows():
                rows.append(self._status_row(window, window.identity, "interrupted", "nonfinite_gradient"))
                window.close()
        if is_sample:
            self.pending = self._start_sample(
                model, optimizer, raw, used,
                skipped=skipped, nonfinite=nonfinite, reasons=reasons,
                batch_size=batch_size, learning_rate=learning_rate,
            )
        else:
            self.pending = None
        if not skipped and not nonfinite:
            self.successful_steps += 1
            if self.pending is not None:
                self.pending["optimizer_step_no"] = self.successful_steps
        elif self.pending is not None:
            self.pending["optimizer_step_no"] = None
            self.pending["valid_update"] = False
        if skipped or nonfinite:
            self.theta_before = None
            self.predicted_used = None
            if anchor_reasons:
                identity = self._anchor_identity(reasons)
                rows.append(self._status_row(
                    None, identity, "untracked",
                    "optimizer_step_skipped" if skipped else "nonfinite_gradient",
                ))
                self.anchors_untracked += 1
            return rows
        if is_sample and self.pending is not None:
            self.theta_before = {name: param.detach().clone() for name, param in named_parameters(model)}
            self.predicted_used = self.pending.pop("_predicted_used")
        rows.extend(self._advance_windows(model, optimizer, used, learning_rate))
        if anchor_reasons:
            rows.extend(self._open_window(model, optimizer, raw, used, reasons, learning_rate))
        return rows

    def observe_after_step(self, model: torch.nn.Module, *, skipped: bool) -> dict[str, Any] | None:
        """Attach the measured parameter move to the pending detail row."""
        pending = self.pending
        self.pending = None
        if pending is None:
            self.theta_before = None
            self.predicted_used = None
            return None
        if self.theta_before is not None and not skipped:
            measured = self._measure_move(model, pending)
            pending.update(measured)
            pending["delta_used_match_abs"] = measured["match_abs"]
            pending["delta_used_match_rel"] = measured["match_rel"]
        else:
            pending["update_norm"] = 0.0 if skipped else pending.get("update_norm")
            pending["relative_update"] = 0.0 if skipped and pending.get("weight_norm_before") else None
            pending["delta_used_match_abs"] = None
            pending["delta_used_match_rel"] = None
        pending.pop("_predicted_used", None)
        self.theta_before = None
        self.predicted_used = None
        self.epoch_samples.append(pending)
        self.samples_written += 1
        return pending

    def release_scratch(self) -> None:
        self.theta_before = None
        self.predicted_used = None

    def _anchor_identity(self, reasons: tuple[str, ...] | list[str]) -> dict[str, Any]:
        roles = [reason.removeprefix("anchor_") for reason in reasons if str(reason).startswith("anchor_")]
        position = "+".join(roles) if roles else "early"
        batch_no = self.step_index + 1
        return {
            "anchor_id": f"e{self.epoch_no}_b{batch_no}_{position}",
            "anchor_epoch_index": self.epoch_index,
            "anchor_epoch_no": self.epoch_no,
            "anchor_batch_no": batch_no,
            "anchor_step_index": self.step_index,
            "anchor_position": position,
        }

    def _start_sample(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        raw: Mapping[str, torch.Tensor | None],
        used: Mapping[str, torch.Tensor | None],
        *,
        skipped: bool,
        nonfinite: bool,
        reasons: tuple[str, ...],
        batch_size: int,
        learning_rate: float | None,
    ) -> dict[str, Any]:
        grad_global, grad_modules = _grad_pair(raw, used)
        identical = _grads_equal(raw, used)
        weight_global, weight_modules = _weight_stats(model, used)
        row = {
            **self._location(),
            "kind": "update_sample",
            "batch_size": int(batch_size),
            "learning_rate": None if learning_rate is None else float(learning_rate),
            "optimizer_step_skipped": bool(skipped),
            "optimizer_step_no": None,
            "sample_reason": "+".join(reasons),
            "grad_norm_raw": grad_global["left_norm"],
            "grad_norm_used": grad_global["right_norm"],
            "grad_diff_norm": grad_global["diff_norm"],
            "grad_cosine": grad_global["cosine"],
            "weight_norm_before": weight_global,
            "update_norm": None,
            "relative_update": None,
            "param_tensor_count": grad_global["tensors"],
            "param_numel": grad_global["numel"],
            "valid_update": False,
            "gradients_identical": identical,
            "nonfinite": bool(nonfinite),
            "dtype": _dtypes(model),
            "sampling_denominator": len(self.plan),
            "modules": [],
            "delta_used_norm": None,
            "delta_raw_norm": None,
            "delta_diff_norm": None,
            "delta_relative": None,
            "delta_length_ratio": None,
            "delta_cosine": None,
            "delta_relative_null_reason": None,
            "delta_cosine_null_reason": None,
            "adaptive_used_norm": None,
            "adaptive_raw_norm": None,
            "decay_used_norm": None,
            "delta_used_match_abs": None,
            "delta_used_match_rel": None,
        }
        module_rows = {
            name: {
                "module": name,
                "grad_norm_raw": metrics["left_norm"],
                "grad_norm_used": metrics["right_norm"],
                "grad_diff_norm": metrics["diff_norm"],
                "grad_cosine": metrics["cosine"],
                "weight_norm_before": weight_modules.get(name, 0.0),
                "update_norm": None,
                "relative_update": None,
                "param_tensor_count": metrics["tensors"],
                "param_numel": metrics["numel"],
                "delta_used_norm": None,
                "delta_raw_norm": None,
                "delta_diff_norm": None,
                "delta_relative": None,
                "delta_cosine": None,
            }
            for name, metrics in grad_modules.items()
        }
        if skipped or nonfinite:
            row["modules"] = list(module_rows.values())
            return row
        names = name_map(model)
        predicted_used = predict_displacements(optimizer, used, names)
        predicted_raw = predict_displacements(optimizer, raw, names)
        delta_global, delta_modules = _vector_pair(predicted_raw, predicted_used)
        adaptive_used, decay_used = _adaptive_and_decay_norms(model, optimizer, used)
        adaptive_raw, _decay_raw = _adaptive_and_decay_norms(model, optimizer, raw)
        row.update(
            {
                "valid_update": True,
                "delta_used_norm": delta_global["right_norm"],
                "delta_raw_norm": delta_global["left_norm"],
                "delta_diff_norm": delta_global["diff_norm"],
                "delta_relative": delta_global["relative"],
                "delta_length_ratio": delta_global["length_ratio"],
                "delta_cosine": delta_global["cosine"],
                "delta_relative_null_reason": delta_global["relative_null_reason"],
                "delta_cosine_null_reason": delta_global["cosine_null_reason"],
                "adaptive_used_norm": adaptive_used,
                "adaptive_raw_norm": adaptive_raw,
                "decay_used_norm": decay_used,
                "_predicted_used": predicted_used,
            }
        )
        for name, metrics in delta_modules.items():
            module_rows.setdefault(name, {"module": name})
            module_rows[name].update(
                {
                    "delta_used_norm": metrics["right_norm"],
                    "delta_raw_norm": metrics["left_norm"],
                    "delta_diff_norm": metrics["diff_norm"],
                    "delta_relative": metrics["relative"],
                    "delta_cosine": metrics["cosine"],
                }
            )
        row["modules"] = [module_rows[name] for name in sorted(module_rows)]
        return row

    def _measure_move(self, model: torch.nn.Module, pending: Mapping[str, Any]) -> dict[str, Any]:
        assert self.theta_before is not None
        global_move = _NormStats()
        global_match = _NormStats()
        per_module: dict[str, _NormStats] = {}
        predicted = self.predicted_used or {}
        changed_without_grad = False
        for name, param in named_parameters(model):
            before = self.theta_before[name]
            actual = param.detach() - before
            module = logical_module_name(name)
            if param.grad is None:
                if float(actual.detach().abs().max()) > 0.0:
                    changed_without_grad = True
                continue
            global_move.add(actual)
            per_module.setdefault(module, _NormStats()).add(actual)
            if name in predicted:
                global_match.add(actual - predicted[name])
        if changed_without_grad:
            self.anomalies.append(
                f"parameter without grad changed at epoch {self.epoch_no} batch {self.step_index + 1}"
            )
        update_norm = global_move.norm()
        weight = float(pending.get("weight_norm_before") or 0.0)
        relative = None if weight <= 0.0 else update_norm / weight
        match_abs = global_match.norm()
        match_rel = None if update_norm <= 0.0 else match_abs / update_norm
        modules = {item["module"]: item for item in pending.get("modules", [])}
        for name, stats in per_module.items():
            modules.setdefault(name, {"module": name})
            moved = stats.norm()
            module_weight = float(modules[name].get("weight_norm_before") or 0.0)
            modules[name]["update_norm"] = moved
            modules[name]["relative_update"] = None if module_weight <= 0.0 else moved / module_weight
        return {
            "update_norm": update_norm,
            "relative_update": relative,
            "relative_update_null_reason": None if weight > 0.0 else "zero_denominator",
            "match_abs": match_abs,
            "match_rel": match_rel,
            "modules": [modules[name] for name in sorted(modules)],
        }

    def _advance_windows(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        used: Mapping[str, torch.Tensor | None],
        learning_rate: float | None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for window in self._active_windows():
            window.completed_lag += 1
            window.last_epoch_index = self.epoch_index
            window.last_epoch_no = self.epoch_no
            if window.completed_lag in RECORD_LAGS:
                rows.append(self._lag_row(window, model, optimizer, used, learning_rate))
                self.lags_written += 1
            self._evolve_raw_moments(window, model, optimizer, used)
            if window.completed_lag >= MAX_LAG:
                rows.append(self._status_row(window, window.identity, "observation_cap", "lag_cap_reached"))
                self.windows_capped += 1
                window.close()
        return rows

    def _open_window(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        raw: Mapping[str, torch.Tensor | None],
        used: Mapping[str, torch.Tensor | None],
        reasons: tuple[str, ...],
        learning_rate: float | None,
    ) -> list[dict[str, Any]]:
        identity = self._anchor_identity(reasons)
        if len(self._active_windows()) >= self.max_windows:
            self.anchors_untracked += 1
            return [self._status_row(None, identity, "untracked", "active_window_cap")]
        window = _Window(identity)
        window.completed_lag = 0
        differ = False
        for name, param in named_parameters(model):
            grad_used = used.get(name)
            grad_raw = raw.get(name)
            if grad_used is None and grad_raw is None:
                continue
            if grad_used is None or grad_raw is None:
                differ = True
                continue
            group = _group_for(optimizer, param)
            beta1, beta2 = (float(value) for value in group["betas"])
            exp_avg, exp_avg_sq, _step = _pre_moments(optimizer, param)
            used_m, used_v = moments_after(exp_avg, exp_avg_sq, grad_used, beta1, beta2)
            raw_m, raw_v = moments_after(exp_avg, exp_avg_sq, grad_raw, beta1, beta2)
            if not (torch.equal(used_m, raw_m) and torch.equal(used_v, raw_v)):
                differ = True
                window.raw_moments[name] = (raw_m, raw_v)
        window.identical = not differ
        if window.identical:
            window.raw_moments.clear()
        self.windows.append(window)
        self.anchors_opened += 1
        row = self._lag_row(window, model, optimizer, used, learning_rate, anchor_grads=(raw, used))
        self.lags_written += 1
        return [row]

    def _evolve_raw_moments(
        self,
        window: _Window,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        used: Mapping[str, torch.Tensor | None],
    ) -> None:
        if window.identical or window.closed or not window.raw_moments:
            return
        updated: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        parameters = dict(named_parameters(model))
        for name, (raw_m, raw_v) in window.raw_moments.items():
            grad = used.get(name)
            param = parameters.get(name)
            if grad is None or param is None:
                updated[name] = (raw_m, raw_v)
                continue
            group = _group_for(optimizer, param)
            beta1, beta2 = (float(value) for value in group["betas"])
            new_m, new_v = moments_after(raw_m, raw_v, grad, beta1, beta2)
            updated[name] = (new_m, new_v)
        window.raw_moments = updated

    def _lag_row(
        self,
        window: _Window,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        used: Mapping[str, torch.Tensor | None],
        learning_rate: float | None,
        anchor_grads: tuple[Mapping[str, torch.Tensor | None], Mapping[str, torch.Tensor | None]] | None = None,
    ) -> dict[str, Any]:
        stats = _PairStats()
        tensors = 0
        numel = 0
        for name, param in named_parameters(model):
            grad = used.get(name)
            if grad is None:
                continue
            group = _group_for(optimizer, param)
            beta1, beta2 = (float(value) for value in group["betas"])
            lr = float(group["lr"])
            eps = float(group["eps"])
            exp_avg, exp_avg_sq, step_before = _pre_moments(optimizer, param)
            if anchor_grads is not None and window.completed_lag == 0:
                raw_grad = anchor_grads[0].get(name)
                used_grad = anchor_grads[1].get(name)
                if raw_grad is None or used_grad is None:
                    continue
                used_m, used_v = moments_after(exp_avg, exp_avg_sq, used_grad, beta1, beta2)
                raw_m, raw_v = moments_after(exp_avg, exp_avg_sq, raw_grad, beta1, beta2)
            else:
                used_m, used_v = moments_after(exp_avg, exp_avg_sq, grad, beta1, beta2)
                stored = window.raw_moments.get(name)
                if stored is None:
                    raw_m, raw_v = used_m, used_v
                else:
                    raw_m, raw_v = moments_after(stored[0], stored[1], grad, beta1, beta2)
            step_after = step_before + 1.0
            left = adaptive_displacement(raw_m, raw_v, step_after, lr, beta1, beta2, eps)
            right = adaptive_displacement(used_m, used_v, step_after, lr, beta1, beta2, eps)
            stats.add(left, right)
            tensors += 1
            numel += int(grad.numel())
        metrics = _pair_metrics(stats)
        return {
            "kind": "moment_lag",
            **window.identity,
            "lag": int(window.completed_lag),
            "epoch_index": self.epoch_index,
            "epoch_no": self.epoch_no,
            "step_index": self.step_index,
            "batch_no": self.step_index + 1,
            "batches_in_epoch": self.batches_in_epoch,
            "learning_rate": None if learning_rate is None else float(learning_rate),
            "optimizer_step_no": self.successful_steps,
            "adaptive_diff_norm": metrics["diff_norm"],
            "adaptive_used_norm": metrics["right_norm"],
            "adaptive_raw_norm": metrics["left_norm"],
            "relative_diff": metrics["relative"],
            "length_ratio": metrics["length_ratio"],
            "cosine": metrics["cosine"],
            "relative_null_reason": metrics["relative_null_reason"],
            "cosine_null_reason": metrics["cosine_null_reason"],
            "identical_anchor_input": bool(window.identical),
            "param_tensor_count": tensors,
            "param_numel": numel,
            "displacement_scope": "adaptive_only",
            "shared_subsequent_gradient": bool(window.completed_lag > 0),
            "note": LAG_NOTE,
            "run_id": self.run_id,
        }

    def end_epoch(self) -> list[dict[str, Any]]:
        observed = len(self.lightweight)
        if observed != self.batches_in_epoch:
            self.anomalies.append(
                f"epoch {self.epoch_no} observed {observed} batches, plan used {self.batches_in_epoch}"
            )
        rows = segment_rows(
            self.epoch_samples,
            self.lightweight,
            planned_batches=self.batches_in_epoch,
            observed_batches=observed,
            epoch_index=self.epoch_index,
        )
        self.epoch_samples = []
        self.lightweight = []
        return rows

    def finish(self) -> list[dict[str, Any]]:
        rows = []
        for window in self._active_windows():
            rows.append(self._status_row(window, window.identity, "training_ended", "last_completed_lag"))
            window.close()
        return rows

    def interrupt(self, committed_epoch_index: int) -> None:
        """Drop shadow moments. Disk records are marked by the caller from the kept file."""
        for window in self._active_windows():
            window.close()
            self.windows_interrupted += 1
        self.windows = [window for window in self.windows if not window.closed]
        self.pending = None
        self.release_scratch()
        self.anomalies.append(
            f"shadow AdamW moments were not restored after epoch_index {int(committed_epoch_index)}; "
            "open lag windows are interrupted"
        )


def _group_for(optimizer: torch.optim.Optimizer, param: torch.nn.Parameter) -> Mapping[str, Any]:
    for group in optimizer.param_groups:
        if any(param is item for item in group["params"]):
            return group
    raise KeyError("parameter is not in the optimizer")


def _grads_equal(
    raw: Mapping[str, torch.Tensor | None],
    used: Mapping[str, torch.Tensor | None],
) -> bool:
    names = set(raw) | set(used)
    for name in names:
        left = raw.get(name)
        right = used.get(name)
        if left is None or right is None:
            if left is not right:
                return False
            continue
        if not torch.equal(left, right):
            return False
    return True


def _grad_pair(
    raw: Mapping[str, torch.Tensor | None],
    used: Mapping[str, torch.Tensor | None],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    global_stats = _PairStats()
    modules: dict[str, _PairStats] = {}
    for name in sorted(set(raw) | set(used)):
        left = raw.get(name)
        right = used.get(name)
        if left is None and right is None:
            continue
        if left is None or right is None:
            continue
        global_stats.add(left, right)
        modules.setdefault(logical_module_name(name), _PairStats()).add(left, right)
    return _pair_metrics(global_stats), {name: _pair_metrics(stats) for name, stats in modules.items()}


def _weight_stats(
    model: torch.nn.Module,
    used: Mapping[str, torch.Tensor | None],
) -> tuple[float, dict[str, float]]:
    global_stats = _NormStats()
    modules: dict[str, _NormStats] = {}
    for name, param in named_parameters(model):
        if used.get(name) is None:
            continue
        global_stats.add(param)
        modules.setdefault(logical_module_name(name), _NormStats()).add(param)
    return global_stats.norm(), {name: stats.norm() for name, stats in modules.items()}


def _vector_pair(
    raw: Mapping[str, torch.Tensor],
    used: Mapping[str, torch.Tensor],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    global_stats = _PairStats()
    modules: dict[str, _PairStats] = {}
    for name in sorted(set(raw) | set(used)):
        if name not in raw or name not in used:
            continue
        global_stats.add(raw[name], used[name])
        modules.setdefault(logical_module_name(name), _PairStats()).add(raw[name], used[name])
    return _pair_metrics(global_stats), {name: _pair_metrics(stats) for name, stats in modules.items()}


def _adaptive_and_decay_norms(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_by_name: Mapping[str, torch.Tensor | None],
) -> tuple[float, float]:
    adaptive = _NormStats()
    decay = _NormStats()
    for name, param in named_parameters(model):
        grad = grad_by_name.get(name)
        if grad is None:
            continue
        group = _group_for(optimizer, param)
        beta1, beta2 = (float(value) for value in group["betas"])
        exp_avg, exp_avg_sq, step_before = _pre_moments(optimizer, param)
        new_m, new_v = moments_after(exp_avg, exp_avg_sq, grad, beta1, beta2)
        adaptive.add(adaptive_displacement(
            new_m, new_v, step_before + 1.0, float(group["lr"]), beta1, beta2, float(group["eps"]),
        ))
        decay.add(decay_displacement(param, float(group["lr"]), float(group["weight_decay"])))
    return adaptive.norm(), decay.norm()


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    import numpy as np

    return float(np.quantile(np.asarray(values, dtype=np.float64), probability))


def segment_rows(
    samples: list[Mapping[str, Any]],
    lightweight: list[Mapping[str, Any]],
    *,
    planned_batches: int,
    observed_batches: int,
    epoch_index: int,
) -> list[dict[str, Any]]:
    """Front, middle, and back summaries. Empty detail segments stay in the table."""
    rates = {learning["learning_rate"] for learning in lightweight if learning.get("learning_rate") is not None}
    rates_f = [float(value) for value in rates]
    rows = []
    for segment in ("front", "middle", "back"):
        detail = [row for row in samples if row.get("segment") == segment and row.get("valid_update")]
        light = [
            row for row in lightweight
            if epoch_segment(int(row["batch_no"]), int(planned_batches) or 1) == segment
        ]
        triggered = sum(1 for row in light if row.get("clip_triggered"))
        trigger_rate = None if not light else triggered / len(light)
        base = {
            "epoch_index": int(epoch_index),
            "epoch_no": int(epoch_index) + 1,
            "segment": segment,
            "lightweight_count": len(light),
            "clip_trigger_rate": trigger_rate,
            "batches_in_epoch": int(planned_batches),
            "observed_batches": int(observed_batches),
            "detail_denominator": len(samples),
            "learning_rate_min": None if not rates_f else min(rates_f),
            "learning_rate_max": None if not rates_f else max(rates_f),
            "sampling_note": SAMPLE_NOTE,
        }
        for metric in SEGMENT_METRICS:
            values = [float(row[metric]) for row in detail if isinstance(row.get(metric), (int, float))]
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "sample_count": len(values),
                    "median": _quantile(values, 0.5),
                    "p90": _quantile(values, 0.9),
                }
            )
    return rows


def lag_group_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np

    grouped: dict[tuple[int, str, int], list[float | None]] = {}
    for row in rows:
        if row.get("kind") not in (None, "moment_lag"):
            continue
        if row.get("lag") is None:
            continue
        positions = str(row.get("anchor_position") or "early").split("+")
        for position in positions:
            key = (int(row["anchor_epoch_no"]), position, int(row["lag"]))
            grouped.setdefault(key, []).append(row.get("relative_diff"))
    output = []
    for (epoch_no, position, lag), values in sorted(grouped.items()):
        usable = [float(value) for value in values if isinstance(value, (int, float))]
        output.append(
            {
                "anchor_epoch_no": epoch_no,
                "anchor_position": position,
                "lag": lag,
                "valid_count": len(usable),
                "null_count": len(values) - len(usable),
                "relative_median": None if not usable else float(np.quantile(np.asarray(usable), 0.5)),
                "relative_p90": None if not usable else float(np.quantile(np.asarray(usable), 0.9)),
            }
        )
    return output


def unfinished_windows(rows: list[Mapping[str, Any]], committed_epoch_index: int) -> list[dict[str, Any]]:
    """Anchors that still owed lags when the process stopped, keyed from kept records."""
    anchors: dict[str, dict[str, Any]] = {}
    for row in rows:
        anchor_id = row.get("anchor_id")
        if not anchor_id:
            continue
        slot = anchors.setdefault(str(anchor_id), {"status": None, "last_lag": None, "identity": row})
        if row.get("kind") == "window_status" or row.get("status"):
            slot["status"] = row.get("status")
            if row.get("last_lag") is not None:
                slot["last_lag"] = row.get("last_lag")
        if row.get("lag") is not None:
            previous = slot["last_lag"]
            slot["last_lag"] = int(row["lag"]) if previous is None else max(int(previous), int(row["lag"]))
    interruptions = []
    for anchor_id, slot in anchors.items():
        if slot["status"] in {"interrupted", "observation_cap", "training_ended", "untracked"}:
            continue
        identity = slot["identity"]
        anchor_epoch = identity.get("anchor_epoch_index")
        if anchor_epoch is None or int(anchor_epoch) > int(committed_epoch_index):
            continue
        interruptions.append(
            {
                "kind": "window_status",
                "run_id": identity.get("run_id"),
                "anchor_id": anchor_id,
                "anchor_epoch_index": int(anchor_epoch),
                "anchor_epoch_no": identity.get("anchor_epoch_no"),
                "anchor_batch_no": identity.get("anchor_batch_no"),
                "anchor_position": identity.get("anchor_position"),
                "status": "interrupted",
                "reason": "shadow_moments_not_restored",
                "last_lag": slot["last_lag"],
                "epoch_index": int(committed_epoch_index),
                "epoch_no": int(committed_epoch_index) + 1,
                "effect_note": None,
            }
        )
    return interruptions


def rules_record(*, interval: int, max_windows: int) -> dict[str, Any]:
    return {
        "status": "enabled",
        "sample_interval": int(interval),
        "tail_batches": DEFAULT_TAIL_BATCHES,
        "epoch1_head_batches": DEFAULT_EPOCH1_HEAD,
        "late_anchor": "1+floor(0.75*(batches_in_epoch-1))",
        "record_lags": list(RECORD_LAGS),
        "max_lag": MAX_LAG,
        "max_active_windows": int(max_windows),
        "lag_cap_meaning": CAP_NOTE,
        "displacement": DISPLACEMENT_DEFINITION,
        "sampling_note": SAMPLE_NOTE,
        "outputs": {
            "steps": "steps.jsonl",
            "update_samples": UPDATE_SAMPLES_JSONL,
            "update_samples_csv": UPDATE_SAMPLES_CSV,
            "update_modules_csv": UPDATE_MODULES_CSV,
            "update_segments_csv": UPDATE_SEGMENTS_CSV,
            "moment_lags": MOMENT_LAGS_JSONL,
            "moment_lags_csv": MOMENT_LAGS_CSV,
            "moment_lag_groups_csv": MOMENT_LAG_GROUPS_CSV,
        },
    }
