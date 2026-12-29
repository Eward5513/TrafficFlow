"""MSTT input normalization. The default keeps the stored Z-score.

``mixed_sqrt_log_zscore`` rebuilds the six ``all_sp_c`` channels from ``x_raw``
with parameters frozen in the input-normalization audit. Those parameters were
fit on sampling seed 42. This module reads them. It does not fit a scaler, and
it does not rewrite NPZ files or ``x_raw``.

Baselines do not import this module. Their loaders keep using stored ``x``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from MSTT.config import ALL_SP_C_CHANNELS, STATE_CHANNELS
from reimplementation.common.data.state_windows import (
    all_sp_c_normalization_file,
    read_all_sp_c_input_scaler,
    read_state_target_scaler,
)
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.hashing import sha256_file

ZSCORE_MODE = "zscore"
MIXED_MODE = "mixed_sqrt_log_zscore"
FIXED_DIVISOR_MODE = "fixed_divisor"
INPUT_NORMALIZATION_MODES = (ZSCORE_MODE, MIXED_MODE, FIXED_DIVISOR_MODE)

# all_sp_c order. Each frequency block in the audit file has its own numbers.
MIXED_CHANNEL_METHODS = (
    ("inflow", "M4_sqrt_zscore", "sqrt_affine", "all_history_steps"),
    ("outflow", "M4_sqrt_zscore", "sqrt_affine", "all_history_steps"),
    ("accumulation_start", "M4_sqrt_zscore", "sqrt_affine", "all_history_steps"),
    ("accumulation_end", "M4_sqrt_zscore", "sqrt_affine", "all_history_steps"),
    ("average_speed_raw", "M1_existing_zscore", "affine", "unique_road_time_bins"),
    ("speed_observation_count", "M3_log1p_zscore", "log1p_affine", "unique_road_time_bins"),
)

PERIOD_BY_DATASET = {
    "variable_30min_p5_p15": "30min",
    "variable_1h_p5_p15": "1h",
    "variable_2h_p5_p15": "2h",
    "variable_day_p5_p15": "day",
}

FORMULAS = {
    "sqrt_affine": "(sqrt(x_raw) - mu) / std",
    "log1p_affine": "(log1p(x_raw) - mu) / std",
    "affine": "(x_raw - mu) / std",
}

FIT_SEED = 42
SPEED_CHANNEL = "average_speed_raw"
# Stored float32 Z-score and a float64 rebuild of the published speed scaler.
SPEED_ZSCORE_ATOL = 1e-4
# Nonlinear channels must actually leave the stored Z-score.
NONLINEAR_ZSCORE_MIN_DIFF = 1e-2


def default_parameter_file() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "analysis"
        / "mstt_input_normalization_audit_20261202"
        / "normalization_parameters.json"
    )


def resolve_parameter_path(text: str | None) -> Path:
    raw = str(text or "").strip()
    path = default_parameter_file() if raw == "" else Path(raw).expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path


def canonical_normalization_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fill the mode and, for the mixed mode, the absolute parameter path and file hash.

    A missing mode is the stored Z-score. The audit file is not opened in that case.
    """
    mode = str(config.get("input_normalization_mode") or ZSCORE_MODE)
    if mode not in INPUT_NORMALIZATION_MODES:
        raise ValueError(
            f"input_normalization_mode must be one of {INPUT_NORMALIZATION_MODES}, got {mode!r}"
        )
    config["input_normalization_mode"] = mode
    if mode == ZSCORE_MODE:
        config["input_scale_divisors"] = []
        return config
    if mode == FIXED_DIVISOR_MODE:
        divisors = parse_scale_divisors(config.get("input_scale_divisors"))
        config["input_scale_divisors"] = divisors
        config["input_normalization_parameters"] = ""
        config["input_normalization_sha256"] = divisor_identity(divisors)
        return config
    path = resolve_parameter_path(str(config.get("input_normalization_parameters") or ""))
    if not path.is_file():
        raise ValueError(f"input normalization parameters are missing: {path}")
    config["input_normalization_parameters"] = path.as_posix()
    config["input_normalization_sha256"] = sha256_file(path)
    return config


@dataclass(frozen=True)
class ChannelNorm:
    name: str
    index: int
    method: str
    kind: str
    offset: float
    scale: float
    fit_seed: int
    fit_scope: str
    fit_min: float
    fit_max: float
    fit_n: int
    variance_clamped: bool

    @property
    def formula(self) -> str:
        return FORMULAS[self.kind]

    def as_dict(self) -> dict[str, Any]:
        return {
            "channel": self.name,
            "index": self.index,
            "method": self.method,
            "kind": self.kind,
            "formula": self.formula,
            "mu": self.offset,
            "std": self.scale,
            "offset": self.offset,
            "scale": self.scale,
            "fit_seed": self.fit_seed,
            "fit_scope": self.fit_scope,
            "fit_range": [self.fit_min, self.fit_max],
            "fit_min": self.fit_min,
            "fit_max": self.fit_max,
            "fit_n": self.fit_n,
            "variance_clamped": self.variance_clamped,
        }


@dataclass(frozen=True)
class InputNormalization:
    mode: str
    channels: tuple[ChannelNorm, ...] = ()
    period: str | None = None
    dataset_id: str | None = None
    observation_key: str | None = None
    parameter_file: str | None = None
    parameter_sha256: str | None = None
    parameter_id: str | None = None
    published_input_scaler_sha256: str | None = None
    published_mean: tuple[float, ...] = ()
    published_std: tuple[float, ...] = ()
    target_mean: tuple[float, ...] = ()
    target_std: tuple[float, ...] = ()
    target_scaler_sha256: str | None = None
    divisors: tuple[float, ...] = ()
    stored_channels: tuple[str, ...] = ALL_SP_C_CHANNELS

    def transform(self, x_raw: np.ndarray, *, out_dtype: np.dtype | type = np.float32) -> np.ndarray:
        """Map physical ``x_raw`` to the model input. Stored Z-score is not an input."""
        if self.mode == FIXED_DIVISOR_MODE:
            return divide_raw(x_raw, self.divisors, out_dtype=out_dtype)
        if self.mode != MIXED_MODE:
            raise ReimplementationError(f"transform() is not defined for {self.mode}")
        raw = np.asarray(x_raw)
        if raw.shape[-1] != len(self.channels):
            raise ReimplementationError(
                f"x_raw has {raw.shape[-1]} channels, mixed normalization expects {len(self.channels)}"
            )
        out = np.empty(raw.shape, dtype=np.dtype(out_dtype))
        for channel in self.channels:
            column = np.asarray(raw[..., channel.index], dtype=np.float64)
            if not np.isfinite(column).all():
                raise ReimplementationError(f"{channel.name} x_raw has NaN or inf")
            if channel.kind in {"sqrt_affine", "log1p_affine"} and bool(np.any(column < 0.0)):
                raise ReimplementationError(
                    f"{channel.name} x_raw has a negative value; {channel.kind} is undefined"
                )
            if channel.kind == "sqrt_affine":
                values = np.sqrt(column)
            elif channel.kind == "log1p_affine":
                values = np.log1p(column)
            elif channel.kind == "affine":
                values = column
            else:
                raise ReimplementationError(f"unknown normalization kind {channel.kind}")
            scaled = (values - channel.offset) / channel.scale
            if not np.isfinite(scaled).all():
                raise ReimplementationError(f"{channel.name} normalization produced NaN or inf")
            out[..., channel.index] = scaled
        return out

    def apply(self, dataset) -> None:
        """Replace ``dataset.x`` from ``dataset.x_raw``. ``x_raw`` and targets stay put.

        Z-score mode returns without reading or copying ``x``.
        """
        if self.mode == ZSCORE_MODE:
            return
        raw_identity = dataset.x_raw
        stored_shape = tuple(dataset.x.shape)
        transformed = self.transform(dataset.x_raw, out_dtype=dataset.x.dtype)
        if tuple(transformed.shape) != stored_shape:
            raise ReimplementationError(
                f"normalized x shape {transformed.shape} != stored x shape {stored_shape}"
            )
        if not np.isfinite(transformed).all():
            raise ReimplementationError("normalized model input has NaN or inf")
        dataset.x = transformed
        if dataset.x_raw is not raw_identity:
            raise ReimplementationError("input normalization replaced x_raw")

    def record(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "mode": self.mode,
            "model_input": (
                "stored NPZ x (published per-channel Z-score)"
                if self.mode == ZSCORE_MODE
                else "x_raw / fixed_divisors"
                if self.mode == FIXED_DIVISOR_MODE
                else "transform(x_raw)"
            ),
            "x_raw_preserved": True,
            "target_scaler_modified": False,
            "fit_seed": None if self.mode == ZSCORE_MODE else FIT_SEED,
            "not_refit_on": ["sampling_seed_43", "validation", "test", "evaluation_sampling_seeds_42_to_46"],
        }
        if self.mode == ZSCORE_MODE:
            payload["channels"] = [
                {
                    "channel": name,
                    "index": index,
                    "method": "M1_existing_zscore",
                    "kind": "affine",
                    "formula": FORMULAS["affine"],
                    "note": "the stored NPZ x is already this Z-score; it is not recomputed",
                }
                for index, name in enumerate(self.stored_channels)
            ]
            return payload
        if self.mode == FIXED_DIVISOR_MODE:
            payload.update(
                {
                    "channel_order": list(ALL_SP_C_CHANNELS),
                    "divisors": list(self.divisors),
                    "parameter_sha256": self.parameter_sha256,
                    "channels": [
                        {
                            "channel": name,
                            "index": index,
                            "method": "fixed_divisor",
                            "kind": "divide",
                            "formula": "x_raw / divisor",
                            "divisor": float(self.divisors[index]),
                            "note": "no z-score, centering, clip, or nonlinear transform",
                        }
                        for index, name in enumerate(ALL_SP_C_CHANNELS)
                    ],
                }
            )
            return payload
        payload.update(
            {
                "dataset_id": self.dataset_id,
                "period": self.period,
                "observation_key": self.observation_key,
                "channel_order": list(ALL_SP_C_CHANNELS),
                "parameter_file": self.parameter_file,
                "parameter_sha256": self.parameter_sha256,
                "parameter_id": self.parameter_id,
                "published_input_scaler_sha256": self.published_input_scaler_sha256,
                "published_speed_scaler_matches_m1": True,
                "channels": [channel.as_dict() for channel in self.channels],
                "target_scaler": {
                    "channels": list(STATE_CHANNELS),
                    "mean": list(self.target_mean),
                    "std": list(self.target_std),
                    "state_normalization_sha256": self.target_scaler_sha256,
                    "note": "read from state_normalization.json; labels and the projection stay in this physical scaler",
                },
            }
        )
        return payload


def zscore_normalization() -> InputNormalization:
    return InputNormalization(mode=ZSCORE_MODE)


def parse_scale_divisors(value: Any) -> list[float]:
    """Six positive divisors in ``ALL_SP_C_CHANNELS`` order."""
    if isinstance(value, str):
        text = value.strip()
        value = [] if text == "" else [part.strip() for part in text.split(",")]
    if not isinstance(value, (list, tuple)) or len(value) != len(ALL_SP_C_CHANNELS):
        raise ValueError(
            f"fixed_divisor requires {len(ALL_SP_C_CHANNELS)} divisors in {list(ALL_SP_C_CHANNELS)} order, got {value!r}"
        )
    divisors: list[float] = []
    for name, item in zip(ALL_SP_C_CHANNELS, value):
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not np.isfinite(item) or float(item) <= 0.0:
            raise ValueError(f"{name} divisor must be a positive finite number, got {item!r}")
        divisors.append(float(item))
    return divisors


def divisor_identity(divisors: list[float] | tuple[float, ...]) -> str:
    payload = json.dumps(
        {"mode": FIXED_DIVISOR_MODE, "channels": list(ALL_SP_C_CHANNELS), "divisors": [float(item) for item in divisors]},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def divide_raw(x_raw: np.ndarray, divisors: tuple[float, ...] | list[float], *, out_dtype: np.dtype | type = np.float32) -> np.ndarray:
    """``x_raw / divisors`` into a new array. ``x_raw`` is not modified."""
    raw = np.asarray(x_raw)
    if raw.shape[-1] != len(divisors):
        raise ReimplementationError(
            f"x_raw has {raw.shape[-1]} channels, fixed divisors cover {len(divisors)}"
        )
    if not np.isfinite(np.asarray(raw, dtype=np.float64)).all():
        raise ReimplementationError("x_raw has NaN or inf")
    scale = np.asarray(divisors, dtype=np.float64)
    scaled = np.asarray(raw, dtype=np.float64) / scale
    if not np.isfinite(scaled).all():
        raise ReimplementationError("fixed divisor input has NaN or inf")
    return scaled.astype(np.dtype(out_dtype), copy=False)


def fixed_divisor_normalization(divisors: list[float] | tuple[float, ...]) -> InputNormalization:
    values = parse_scale_divisors(list(divisors))
    return InputNormalization(
        mode=FIXED_DIVISOR_MODE,
        divisors=tuple(values),
        parameter_sha256=divisor_identity(values),
    )


def select_model_input(
    stored_x: np.ndarray,
    x_raw: np.ndarray,
    normalization: InputNormalization | None,
) -> np.ndarray:
    """Model input for one window. Z-score returns the stored array unchanged."""
    if normalization is None or normalization.mode == ZSCORE_MODE:
        return stored_x
    return normalization.transform(x_raw, out_dtype=np.asarray(stored_x).dtype)


def load_probe_window(
    incoming: Path,
    outgoing: Path,
    local_index: int,
    normalization: InputNormalization | None,
) -> dict[str, Any]:
    """One monitoring window. ``x`` is the tensor the model receives; ``x_raw`` stays physical."""
    with np.load(incoming, mmap_mode="r") as src, np.load(outgoing, mmap_mode="r") as tgt:
        stored_x = np.array(src["x"][local_index], dtype=np.float32, copy=True)
        x_raw = np.array(src["x_raw"][local_index], dtype=np.float32, copy=True)
        y = np.array(tgt["y"][local_index], dtype=np.float32, copy=True)
        y_raw = np.array(tgt["y_raw"][local_index], dtype=np.float32, copy=True)
        day_index = int(tgt["day_index"][local_index])
        window_start_slot = int(tgt["window_start_slot"][local_index])
        target_slot = int(tgt["target_slot"][local_index])
    model_x = select_model_input(stored_x, x_raw, normalization)
    return {
        "x": model_x,
        "stored_x": stored_x,
        "x_raw": x_raw,
        "y": y,
        "y_raw": y_raw,
        "day_index": day_index,
        "window_start_slot": window_start_slot,
        "target_slot": target_slot,
    }


def stored_zscore_diff(model_x: np.ndarray, stored_x: np.ndarray, names: tuple[str, ...] = ALL_SP_C_CHANNELS) -> list[dict[str, Any]]:
    model = np.asarray(model_x, dtype=np.float64)
    stored = np.asarray(stored_x, dtype=np.float64)
    if model.shape != stored.shape or model.shape[-1] != len(names):
        raise ReimplementationError(
            f"model input {model.shape} and stored z-score {stored.shape} do not match {names}"
        )
    rows = []
    for index, name in enumerate(names):
        rows.append(
            {
                "channel": name,
                "max_abs_diff_from_stored_zscore": float(np.max(np.abs(model[..., index] - stored[..., index]))),
            }
        )
    return rows


def assert_mixed_differs_from_stored_zscore(rows: list[Mapping[str, Any]]) -> None:
    by_name = {str(row["channel"]): float(row["max_abs_diff_from_stored_zscore"]) for row in rows}
    speed = by_name.get(SPEED_CHANNEL)
    if speed is None or speed > SPEED_ZSCORE_ATOL:
        raise ReimplementationError(
            f"{SPEED_CHANNEL} left the published Z-score by {speed}; mixed mode must keep that channel"
        )
    for name, _method, kind, _scope in MIXED_CHANNEL_METHODS:
        if kind == "affine":
            continue
        diff = by_name.get(name)
        if diff is None or diff < NONLINEAR_ZSCORE_MIN_DIFF:
            raise ReimplementationError(
                f"{name} mixed input is not distinct from the stored Z-score (max abs diff {diff})"
            )


def summarize_model_input(values: np.ndarray, names: tuple[str, ...] = ALL_SP_C_CHANNELS) -> list[dict[str, Any]]:
    """Distribution of the tensor the model receives, one channel at a time."""
    array = np.asarray(values)
    if array.shape[-1] != len(names):
        raise ReimplementationError(f"model input channels {array.shape[-1]} != {len(names)}")
    quantiles = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    rows = []
    for index, name in enumerate(names):
        column = np.ascontiguousarray(array[..., index], dtype=np.float64).ravel()
        if column.size == 0 or not np.isfinite(column).all():
            raise ReimplementationError(f"{name} model input is empty or non-finite")
        qs = np.quantile(column, quantiles)
        rows.append(
            {
                "channel": name,
                "count": int(column.size),
                "mean": float(column.mean()),
                "std": float(column.std()),
                "min": float(column.min()),
                "max": float(column.max()),
                "quantiles": {str(q): float(value) for q, value in zip(quantiles, qs)},
            }
        )
    return rows


def _require_number(payload: Mapping[str, Any], key: str, channel: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ReimplementationError(f"{channel} parameter {key} is missing or non-finite")
    return float(value)


def _channel_from_audit(block: Mapping[str, Any], index: int, name: str, method: str, kind: str, scope: str) -> ChannelNorm:
    methods = block.get("methods")
    if not isinstance(methods, Mapping) or method not in methods:
        raise ReimplementationError(f"{name} has no audit method {method}")
    spec = methods[method]
    if not isinstance(spec, Mapping):
        raise ReimplementationError(f"{name} {method} is not an object")
    if spec.get("applicable") is not True or spec.get("monotone") is not True:
        raise ReimplementationError(f"{name} {method} is not an applicable monotone transform")
    if str(spec.get("kind")) != kind or str(spec.get("method")) != method:
        raise ReimplementationError(f"{name} {method} kind/method drifted: {spec.get('kind')} {spec.get('method')}")
    if str(spec.get("fit_scope")) != scope:
        raise ReimplementationError(f"{name} {method} fit_scope {spec.get('fit_scope')!r} != {scope}")
    if int(spec.get("fit_seed", -1)) != FIT_SEED:
        raise ReimplementationError(f"{name} {method} fit_seed {spec.get('fit_seed')} != {FIT_SEED}")
    if spec.get("variance_clamped") is True:
        raise ReimplementationError(f"{name} {method} variance was clamped; refusing that scale")
    offset = _require_number(spec, "offset", name)
    scale = _require_number(spec, "scale", name)
    if scale <= 0.0:
        raise ReimplementationError(f"{name} {method} scale must be positive")
    fit_min = _require_number(spec, "fit_min", name)
    fit_max = _require_number(spec, "fit_max", name)
    fit_n = spec.get("fit_n")
    if isinstance(fit_n, bool) or not isinstance(fit_n, int) or fit_n < 1:
        raise ReimplementationError(f"{name} {method} fit_n is invalid")
    return ChannelNorm(
        name=name,
        index=index,
        method=method,
        kind=kind,
        offset=offset,
        scale=scale,
        fit_seed=FIT_SEED,
        fit_scope=scope,
        fit_min=fit_min,
        fit_max=fit_max,
        fit_n=int(fit_n),
        variance_clamped=False,
    )


def load_mixed_normalization(
    *,
    dataset_id: str,
    observation_key: str,
    parameter_file: Path,
    parameter_sha256: str,
    data_root: Path,
) -> InputNormalization:
    """Read one frequency block. Sampling seed 43 and the eval splits are not used to fit."""
    period = PERIOD_BY_DATASET.get(str(dataset_id))
    if period is None:
        raise ReimplementationError(
            f"mixed_sqrt_log_zscore is defined for {sorted(PERIOD_BY_DATASET)}, got dataset_id {dataset_id!r}"
        )
    if tuple(name for name, *_rest in MIXED_CHANNEL_METHODS) != ALL_SP_C_CHANNELS:
        raise ReimplementationError("mixed channel order drifted from all_sp_c")
    payload = json.loads(Path(parameter_file).read_text(encoding="utf-8"))
    parameter_ids = payload.get("parameter_ids")
    by_period = payload.get("by_period")
    if not isinstance(parameter_ids, Mapping) or period not in parameter_ids:
        raise ReimplementationError(f"normalization parameters have no id for {period}")
    if not isinstance(by_period, Mapping) or period not in by_period:
        raise ReimplementationError(f"normalization parameters have no block for {period}")
    block = by_period[period]
    if not isinstance(block, Mapping):
        raise ReimplementationError(f"{period} normalization block is not an object")
    channels = tuple(
        _channel_from_audit(block[name], index, name, method, kind, scope)
        if isinstance(block.get(name), Mapping)
        else _missing_channel(period, name)
        for index, (name, method, kind, scope) in enumerate(MIXED_CHANNEL_METHODS)
    )
    published_mean, published_std = read_all_sp_c_input_scaler(data_root, observation_key)
    speed = channels[ALL_SP_C_CHANNELS.index(SPEED_CHANNEL)]
    if speed.offset != float(published_mean[speed.index]) or speed.scale != float(published_std[speed.index]):
        raise ReimplementationError(
            f"{period} {SPEED_CHANNEL} audit M1 ({speed.offset}, {speed.scale}) "
            f"!= published scaler ({float(published_mean[speed.index])}, {float(published_std[speed.index])})"
        )
    # The other five channels must not silently fall back to the published raw Z-score.
    for channel in channels:
        if channel.kind == "affine":
            continue
        if channel.offset == float(published_mean[channel.index]) and channel.scale == float(published_std[channel.index]):
            raise ReimplementationError(f"{channel.name} {channel.method} repeats the published raw Z-score")
    target_mean, target_std = read_state_target_scaler(data_root, "all")
    scaler_path = Path(data_root) / "state_normalization.json"
    extra_path = all_sp_c_normalization_file(Path(data_root))
    return InputNormalization(
        mode=MIXED_MODE,
        channels=channels,
        period=period,
        dataset_id=str(dataset_id),
        observation_key=str(observation_key),
        parameter_file=Path(parameter_file).as_posix(),
        parameter_sha256=str(parameter_sha256),
        parameter_id=str(parameter_ids[period]),
        published_input_scaler_sha256=sha256_file(extra_path),
        published_mean=tuple(float(value) for value in np.asarray(published_mean, dtype=np.float64)),
        published_std=tuple(float(value) for value in np.asarray(published_std, dtype=np.float64)),
        target_mean=tuple(float(value) for value in np.asarray(target_mean, dtype=np.float64)),
        target_std=tuple(float(value) for value in np.asarray(target_std, dtype=np.float64)),
        target_scaler_sha256=sha256_file(scaler_path),
    )


def _missing_channel(period: str, name: str) -> ChannelNorm:
    raise ReimplementationError(f"{period} normalization block has no channel {name}")


def load_input_normalization(
    config: Mapping[str, Any],
    *,
    task,
    data_root: Path,
    rate: str,
) -> InputNormalization:
    mode = str(config.get("input_normalization_mode") or ZSCORE_MODE)
    if mode == ZSCORE_MODE:
        if config.get("stepwise_arm"):
            return InputNormalization(mode=mode, stored_channels=task.input_channels)
        return zscore_normalization()
    if mode == FIXED_DIVISOR_MODE:
        if tuple(task.input_channels) != ALL_SP_C_CHANNELS:
            raise ReimplementationError(
                f"{FIXED_DIVISOR_MODE} requires input channels {list(ALL_SP_C_CHANNELS)}, got {list(task.input_channels)}"
            )
        spec = fixed_divisor_normalization(config.get("input_scale_divisors"))
        digest = str(config.get("input_normalization_sha256") or "")
        if digest and digest != spec.parameter_sha256:
            raise ReimplementationError(
                f"fixed divisor identity changed: config {digest} computed {spec.parameter_sha256}"
            )
        return spec
    if mode != MIXED_MODE:
        raise ReimplementationError(f"unknown input_normalization_mode {mode!r}")
    if tuple(task.input_channels) != ALL_SP_C_CHANNELS:
        raise ReimplementationError(
            f"{MIXED_MODE} requires input channels {list(ALL_SP_C_CHANNELS)}, got {list(task.input_channels)}"
        )
    path = resolve_parameter_path(str(config.get("input_normalization_parameters") or ""))
    digest = str(config.get("input_normalization_sha256") or "")
    actual = sha256_file(path)
    if digest and digest != actual:
        raise ReimplementationError(
            f"input normalization file sha256 changed: config {digest} file {actual}"
        )
    return load_mixed_normalization(
        dataset_id=str(config.get("dataset_id") or ""),
        observation_key=str(rate),
        parameter_file=path,
        parameter_sha256=actual,
        data_root=Path(data_root),
    )


def iter_normalized_sampling_loaders(loader, normalization: InputNormalization):
    """Five-seed evaluation with the same MSTT input transform on every seed.

    This is a copy of ``iter_sampling_loaders`` plus ``normalization.apply``.
    Baselines keep the shared iterator and never pass a normalization object.
    """
    from data_root import SAMPLING_SEEDS, sampling_root_from_window, sampling_window_root
    from reimplementation.common.data.r_only_npz_dataset import build_dataloader
    from reimplementation.common.data.state_windows import AlignedStateWindowDataset
    from reimplementation.common.utils.hashing import sha256_file as hash_file

    if normalization.mode == ZSCORE_MODE:
        raise ReimplementationError("the normalized sampling iterator is only for a non-default input mode")
    base = loader.dataset
    root = sampling_root_from_window(base.data_root)
    for seed in SAMPLING_SEEDS:
        path = sampling_window_root(root, seed)
        if path.absolute() == Path(base.data_root).absolute():
            yield seed, loader
            continue
        dataset = AlignedStateWindowDataset(
            path,
            base.rate,
            base.split,
            input_type=base.input_type,
            target_type=base.target_type,
            n_his=base.x.shape[1],
            num_nodes=base.x.shape[2],
            output_steps=base.y.shape[1],
            expected_count=len(base),
        )
        for key in ("y", "y_raw", "day_index", "window_start_slot", "target_slot"):
            if not np.array_equal(getattr(dataset, key), getattr(base, key)):
                raise ValueError(f"sampling seed {seed} has different labels or window indices: {key}")
        for name in ("split_manifest.json", "state_normalization.json", "node_mapping.csv"):
            if (Path(base.data_root) / name).exists() and hash_file(path / name) != hash_file(Path(base.data_root) / name):
                raise ValueError(f"sampling metadata mismatch: {seed}/{name}")
        normalization.apply(dataset)
        other = build_dataloader(
            dataset,
            batch_size=loader.batch_size,
            shuffle=False,
            num_workers=loader.num_workers,
            seed=42,
        )
        yield seed, other
        del other, dataset


def evaluate_sampling_normalized(loader, evaluate_one, normalization: InputNormalization, *, output_dir=None, split=None):
    """Same aggregation as ``evaluate_sampling``, after the mixed input transform."""
    from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics, save_sampling_outputs

    per_seed, predictions = {}, {}
    first = None
    for seed, single in iter_normalized_sampling_loaders(loader, normalization):
        packed = evaluate_one(single)
        metrics = packed["metrics"]
        per_seed[str(seed)] = metrics
        if first is None:
            first = packed
        predictions[str(seed)] = packed
    report = aggregate_sampling_metrics(per_seed)
    result = dict(first)
    result["metrics"] = {**first["metrics"], **report["mean"]}
    result["sampling_metrics"] = report
    result["sampling_predictions"] = predictions
    if output_dir is not None:
        save_sampling_outputs(Path(output_dir), split or loader.dataset.split, result)
    return result
