#!/usr/bin/env python3
"""Read-only extraction of the four MSTT level-4 monitoring runs.

The script does not train, does not write to the data disk, and does not
modify checkpoints or monitoring logs. Quantile definitions are stored on
every row that has a quantile.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

RESULTS = Path("/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s")
from experiment_archive import RESULTS, cpu_root, require, scratch
OUT = scratch("mstt_level4_diagnostics_20261202")
EXPERIMENT = "state_aux_gate_d128_projected_all_train_sampling43_monitor"
RUNS = (
    ("30min", "20261123T211407_0dd96236"),
    ("1h", "20261123T211407_01dd58ec"),
    ("2h", "20261123T211407_8157e9fa"),
    ("day", "20261123T211407_67f8ec22"),
)
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
INPUTS = STATES + ("average_speed_raw", "speed_observation_count")
INPUT_UNITS = {
    "inflow": "vehicle count per 5-minute bin",
    "outflow": "vehicle count per 5-minute bin",
    "accumulation_start": "vehicle count",
    "accumulation_end": "vehicle count",
    "average_speed_raw": "km/h",
    "speed_observation_count": "valid per-second FCD snapshots contributed by the road in the 5-minute bin",
}
EVAL_SEEDS = (42, 43, 44, 45, 46)
RESERVOIR_CAP = 1_048_576
NEAR_ZERO = 1e-3
MODULE_EPOCHS = tuple([0] + list(range(4, 100, 5)))
MECHANISM_EPOCHS = (0, 4, 19, 49, 99)


def active_experiment() -> str:
    return os.environ.get("MSTT_AUDIT_EXPERIMENT", EXPERIMENT)


def active_out() -> Path:
    output = Path(os.environ.get("MSTT_AUDIT_OUT", str(OUT))).absolute()
    require(output == output.resolve() and output.is_relative_to(cpu_root()/RESULTS/".audit-work"), output)
    return output


def audit_train_seed() -> int:
    """Training split scanned for input rows. Seed-43 audits leave this unset."""
    return int(os.environ.get("MSTT_AUDIT_TRAIN_SEED", "43"))


def active_runs() -> tuple[tuple[str, str], ...]:
    raw = os.environ.get("MSTT_AUDIT_RUNS", "").strip()
    if raw:
        runs = tuple(tuple(part.split("=", 1)) for part in raw.split(","))
    else:
        runs = RUNS
    only = os.environ.get("MSTT_AUDIT_ONLY", "").strip()
    if only:
        runs = tuple(item for item in runs if item[0] == only)
    return runs


def run_dir(period: str, run_id: str) -> Path:
    return (
        RESULTS
        / "datasets"
        / f"variable_{period}_p5_p15"
        / "physical_independent_fcd_v1"
        / "MSTT"
        / "in_all_sp_c__out_all"
        / "p5_p15"
        / active_experiment()
        / "seed_42"
        / run_id
    )


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(RESULTS.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return str(number)
        return format(number, ".10g")
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return "|".join(str(item) for item in value)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(row.get(key)) for key in fields})


class Sink:
    def __init__(self, path: Path, fields: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fields = fields
        self.handle = path.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=fields, extrasaction="ignore")
        self.writer.writeheader()
        self.n = 0

    def add(self, row: Mapping[str, Any]) -> None:
        self.writer.writerow({key: fmt(row.get(key)) for key in self.fields})
        self.n += 1

    def close(self) -> None:
        self.handle.close()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.is_file():
        return rows, [f"missing {path}"]
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            errors.append(f"{path.name}:{number} blank line")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{number} {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"{path.name}:{number} not an object")
            continue
        rows.append(row)
    return rows, errors


def jsonl_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("run_id"),
        row.get("kind"),
        row.get("epoch_index"),
        row.get("phase"),
        row.get("source"),
        row.get("module"),
        row.get("parameter"),
        row.get("probe_id") if "probe_id" in row else None,
    )


def epoch_span(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    indexes = [int(row["epoch_index"]) for row in rows if row.get("epoch_index") is not None]
    numbers = [int(row["epoch_no"]) for row in rows if row.get("epoch_no") is not None]
    if not indexes and not numbers:
        return {"epoch_index_min": None, "epoch_index_max": None, "epoch_no_min": None, "epoch_no_max": None, "n_epoch_index": 0}
    return {
        "epoch_index_min": min(indexes) if indexes else None,
        "epoch_index_max": max(indexes) if indexes else None,
        "epoch_no_min": min(numbers) if numbers else None,
        "epoch_no_max": max(numbers) if numbers else None,
        "n_epoch_index": len(set(indexes)),
    }


def checkpoint_meta(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    meta = {
        "epoch": payload.get("epoch"),
        "best_epoch": payload.get("best_epoch"),
        "best_metric": payload.get("best_metric"),
        "code_version": payload.get("code_version"),
        "task": payload.get("task"),
        "conservation_mode": payload.get("conservation_mode"),
        "train_sampling_seed": payload.get("train_sampling_seed"),
        "model_seed": payload.get("model_seed"),
        "evaluation_sampling_seeds": payload.get("evaluation_sampling_seeds"),
        "model_parameter_count": payload.get("model_parameter_count"),
        "config_monitor_level": config.get("monitor_level"),
        "config_epochs": config.get("epochs"),
        "config_loss": config.get("loss"),
        "config_embedding_dropout_scope": config.get("embedding_dropout_scope", "ABSENT"),
        "config_train_sampling_seed": config.get("train_sampling_seed"),
        "state_dict_tensors": len(payload.get("model_state_dict") or {}),
    }
    del payload
    return meta


class Running:
    def __init__(self) -> None:
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.min = math.inf
        self.max = -math.inf
        self.n_at_min = 0
        self.n_at_max = 0
        self.n_zero = 0
        self.n_nonfinite = 0
        self.gt = {3: 0, 5: 0, 10: 0}

    def add(self, values: np.ndarray, *, standardized: np.ndarray | None = None) -> None:
        array = np.asarray(values)
        finite = np.isfinite(array)
        self.n_nonfinite += int(array.size - int(finite.sum()))
        if not finite.any():
            return
        data = array[finite].astype(np.float64, copy=False)
        self.n += int(data.size)
        self.sum += float(data.sum())
        self.sumsq += float(np.dot(data, data))
        lowest = float(data.min())
        highest = float(data.max())
        n_low = int(np.count_nonzero(data == lowest))
        n_high = int(np.count_nonzero(data == highest))
        if lowest < self.min:
            self.min = lowest
            self.n_at_min = n_low
        elif lowest == self.min:
            self.n_at_min += n_low
        if highest > self.max:
            self.max = highest
            self.n_at_max = n_high
        elif highest == self.max:
            self.n_at_max += n_high
        self.n_zero += int(np.count_nonzero(data == 0.0))
        if standardized is not None:
            z = np.asarray(standardized)[finite]
            az = np.abs(z)
            for threshold in self.gt:
                self.gt[threshold] += int(np.count_nonzero(az > threshold))

    def row(self) -> dict[str, Any]:
        if self.n == 0:
            return {"n": 0, "nonfinite_count": self.n_nonfinite}
        mean = self.sum / self.n
        variance = max(0.0, self.sumsq / self.n - mean * mean)
        std = math.sqrt(variance)
        return {
            "n": self.n,
            "mean": mean,
            "std_population": std,
            "rms": math.sqrt(self.sumsq / self.n),
            "min": self.min,
            "max": self.max,
            "n_at_min": self.n_at_min,
            "n_at_max": self.n_at_max,
            "zero_fraction": self.n_zero / self.n,
            "nonfinite_count": self.n_nonfinite,
            "abs_gt_3_fraction": self.gt[3] / self.n,
            "abs_gt_5_fraction": self.gt[5] / self.n,
            "abs_gt_10_fraction": self.gt[10] / self.n,
        }


class Reservoir:
    """Algorithm R. Quantiles describe the retained sample, not every element, once n exceeds cap."""

    def __init__(self, cap: int, seed: int) -> None:
        self.cap = int(cap)
        self.rng = np.random.Generator(np.random.PCG64(seed))
        self.buf = np.empty(self.cap, dtype=np.float64)
        self.filled = 0
        self.seen = 0

    def add(self, values: np.ndarray) -> None:
        data = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        finite = np.isfinite(data)
        if not finite.all():
            data = data[finite]
        if data.size == 0:
            return
        if self.filled < self.cap:
            take = min(self.cap - self.filled, int(data.size))
            self.buf[self.filled : self.filled + take] = data[:take]
            self.filled += take
            self.seen += take
            data = data[take:]
        if data.size == 0:
            return
        index = np.arange(self.seen + 1, self.seen + int(data.size) + 1, dtype=np.float64)
        chosen = np.flatnonzero(self.rng.random(int(data.size)) < (self.cap / index))
        if chosen.size:
            slots = self.rng.integers(0, self.cap, size=int(chosen.size))
            self.buf[slots] = data[chosen]
        self.seen += int(data.size)

    def quantiles(self) -> dict[str, Any]:
        if self.filled == 0:
            return {"p05": None, "p50": None, "p95": None, "quantile_method": "empty", "quantile_sample_count": 0}
        sample = self.buf[: self.filled]
        p05, p50, p95 = np.quantile(sample, [0.05, 0.5, 0.95], method="linear")
        full = self.seen == self.filled
        return {
            "p05": float(p05),
            "p50": float(p50),
            "p95": float(p95),
            "quantile_method": "full_numpy_linear" if full else f"reservoir_pcg64_cap_{self.cap}_numpy_linear",
            "quantile_sample_count": int(self.filled),
            "quantile_population_count": int(self.seen),
        }


class IntHist:
    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.exact = True
        self.n = 0

    def add(self, values: np.ndarray) -> None:
        data = np.asarray(values)
        finite = np.isfinite(data)
        data = data[finite].astype(np.float64, copy=False)
        if data.size == 0:
            return
        if np.max(np.abs(data - np.rint(data))) > 1e-6:
            self.exact = False
            return
        integer = np.rint(data).astype(np.int64)
        uniq, counts = np.unique(integer, return_counts=True)
        for key, count in zip(uniq.tolist(), counts.tolist()):
            self.counts[int(key)] = self.counts.get(int(key), 0) + int(count)
        self.n += int(integer.size)

    def quantiles(self) -> dict[str, Any]:
        if not self.exact or self.n == 0:
            return {"p05": None, "p50": None, "p95": None, "quantile_method": "int_hist_unavailable", "quantile_sample_count": 0}
        keys = np.array(sorted(self.counts), dtype=np.int64)
        weights = np.array([self.counts[int(key)] for key in keys.tolist()], dtype=np.int64)
        cdf = np.cumsum(weights)

        def at(rank: int) -> float:
            position = int(np.searchsorted(cdf, rank + 1, side="left"))
            position = min(position, int(keys.size) - 1)
            return float(keys[position])

        def quantile(probability: float) -> float:
            if self.n == 1:
                return float(keys[0])
            pos = probability * (self.n - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            if lo == hi:
                return at(lo)
            weight = pos - lo
            return (1.0 - weight) * at(lo) + weight * at(hi)

        return {
            "p05": quantile(0.05),
            "p50": quantile(0.5),
            "p95": quantile(0.95),
            "quantile_method": "exact_integer_histogram_numpy_linear_type7",
            "quantile_sample_count": int(self.n),
            "quantile_population_count": int(self.n),
            "n_distinct": int(keys.size),
        }


def mix_seed(*parts: Any) -> int:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\0")
    return int.from_bytes(digest.digest()[:8], "little")


def coverage_row(period: str, run_id: str, path: Path, **extra: Any) -> dict[str, Any]:
    row = {
        "period": period,
        "run_id": run_id,
        "path": rel(path) if path.exists() else path.as_posix(),
        "exists": path.is_file() or path.is_dir(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "parse_status": extra.pop("parse_status", "not_parsed"),
        "record_count": extra.pop("record_count", None),
    }
    row.update(extra)
    return row


def expected_channel_names() -> list[str]:
    names = [f"epoch_{epoch_no:03d}.npz" for epoch_no in (1, *range(5, 101, 5))]
    return names


def tensor_schema_rows() -> list[dict[str, Any]]:
    """Information flow at the recorded run revision, not a numerical inference."""
    common = {
        "code_revision_described": "5082b980119bdf7d44a38888d2620a39fcb073f9",
        "dropout_training_only": "eval probes and the final prediction forward disable dropout",
    }
    train_seed = audit_train_seed()
    raw_input_note = "train seed 43 and eval seeds 42-46 were scanned for this audit; not an activation hook"
    if train_seed != 43:
        raw_input_note = f"train seed {train_seed} and eval seeds 42-46 were scanned for this audit; not an activation hook"
    stages = [
        ("01_raw_input", "dataset window x_raw", "reimplementation/common/data/state_windows.py", "[B,12,1406,6]", "[B,12,1406,6]", "none", "none", "none", "physical; states are vehicle counts, speed is km/h, count is FCD snapshots", "no", "no", "external_input_files", raw_input_note),
        ("02_standardized_input", "dataset window x", "MSTT/data/dataset.py", "[B,12,1406,6]", "[B,12,1406,6]", "per-channel z-score; four state input scalers differ from the four target scalers; speed and count use all_sp_c_normalization.json", "none", "none", "standardized input", "no", "no", "external_input_files", "affine of x_raw; spot-checked against the scaler"),
        ("03_value_mlp_linear1", "embedding.value_mlps.{0-3}.0", "MSTT/model/embedding.py", "[B,12,1406,1]", "[B,12,1406,8]", "none", "none", "none", "standardized state -> unnormalized embedding units", "no", "yes", "parameter_only", "SiLU input and derivative are not recorded"),
        ("04_value_mlp_silu", "embedding.value_mlps.{0-3}.1", "MSTT/model/embedding.py", "[B,12,1406,8]", "[B,12,1406,8]", "none", "none", "SiLU", "embedding units", "no", "no", "not_recorded", "no hook on the intermediate SiLU"),
        ("05_value_mlp_linear2", "embedding.value_mlps.{0-3}.2", "MSTT/model/embedding.py", "[B,12,1406,8]", "[B,12,1406,8]", "none", "none", "none", "embedding units", "no", "yes", "hook_on_sequential_output", "probe_eval records each Sequential output, which is this 8-d branch, not the 32-d concatenation"),
        ("06_value_concat", "four branch outputs", "MSTT/model/embedding.py", "4 x [B,12,1406,8]", "[B,12,1406,32]", "none", "none", "none", "embedding units", "no", "no", "not_recorded", "concatenation itself is not a hooked module"),
        ("07_aux_pair", "x[...,4:6]", "MSTT/model/embedding.py", "[B,12,1406,2]", "[B,12,1406,2]", "already standardized", "none", "none", "standardized speed and snapshot count", "no", "no", "not_recorded", "used only by the gate"),
        ("08_gate_linear1", "embedding.auxiliary_gate.first", "MSTT/model/auxiliary_gate.py", "[B,12,1406,2]", "[B,12,1406,32]", "none", "none", "none", "gate hidden units", "no", "yes", "parameter_only", "pre-SiLU activation is not recorded"),
        ("09_gate_silu", "embedding.auxiliary_gate.activation", "MSTT/model/auxiliary_gate.py", "[B,12,1406,32]", "[B,12,1406,32]", "none", "none", "SiLU", "gate hidden units", "no", "no", "not_recorded", "no intermediate activation was stored"),
        ("10_gate_logits", "embedding.auxiliary_gate.last", "MSTT/model/auxiliary_gate.py", "[B,12,1406,32]", "[B,12,1406,32]", "none", "none", "none", "logit", "no", "yes", "not_recorded", "logits are not stored; sigmoid derivative of these logits is stored on mechanism probes"),
        ("11_gate_output", "2*sigmoid(logits)", "MSTT/model/auxiliary_gate.py", "[B,12,1406,32]", "[B,12,1406,32]", "none", "none", "sigmoid, then multiply by 2", "gate coefficient in (0,2)", "no", "no", "mechanism_and_hook", "mechanism summary uses the last history step and may stride-sample quantiles above 8192 values; hook activation is an unweighted mean of per-probe tensor summaries over all 12 steps"),
        ("12_gated_value", "branch_concat * g", "MSTT/model/embedding.py", "[B,12,1406,32]", "[B,12,1406,32]", "none", "none", "none", "embedding units", "no", "no", "not_recorded", "the product is not hooked, so pre/post gate RMS ratio is not available"),
        ("13_context_tables", "node 16, TOD 8, DOW 8", "MSTT/model/embedding.py", "indexes", "[B,12,1406,16/8/8]", "none", "none", "none", "learned embedding units", "no", "yes", "parameter_only", "node rows are a 16-road sample; TOD and DOW weights are fully observed"),
        ("14_base_concat", "value|node|tod|dow", "MSTT/model/embedding.py", "32+16+8+8", "[B,12,1406,64]", "none", "none", "none", "embedding units", "no", "no", "not_recorded", "64-d base tensor was not stored"),
        ("15_base_dropout", "InputEmbedding.dropout", "MSTT/model/embedding.py at 5082b980", "[B,12,1406,64]", "[B,12,1406,64]", "none", "p=0.1 on the finished 64-d base embedding, before adaptive concatenation", "none", "embedding units", "no", "no", "not_recorded", "resolved_config has no embedding_dropout_scope field; that field did not exist at the run revision. Dropout is inactive in eval probes"),
        ("16_adaptive_table", "adaptive.adaptive_embedding", "MSTT/model/adaptive_embedding.py", "[12,1406,64]", "[B,12,1406,64]", "none", "none", "none", "learned embedding units", "no", "yes", "parameter_rows_sampled", "16 query roads only; a zero row gradient can mean that road was absent from the captured step"),
        ("17_hidden_concat", "MSTT._embed_shared", "MSTT/model/mstt.py", "64+64", "[B,12,1406,128]", "none", "no dropout on the 128-d join at this revision", "none", "hidden units", "no", "no", "not_recorded", "base/adaptive RMS ratio was not stored"),
        ("18_temporal_rmsnorm", "blocks.0.temporal_norm", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "RMSNorm eps=1e-6", "none", "none", "normalized hidden units", "no", "yes", "parameter_only", "norm weights are logged under module name blocks because the monitor prefix does not match temporal_norm; pre/post distributions are not stored"),
        ("19_temporal_attention", "blocks.0.temporal", "MSTT/model/attention.py", "[B,12,1406,128]", "[B,12,1406,128]", "QK RMSNorm on head_dim 32, then RoPE", "attention dropout p=0.1 on SDPA weights during training", "softmax", "hidden units; keys are the 12 history steps", "no", "yes", "hook_output_and_mechanism", "mechanism reads 16 roads and all 12 queries; the full attention matrix is not stored. Hook output is the attention branch before residual dropout and before the residual add"),
        ("20_temporal_residual", "hidden + dropout(branch)", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "none", "residual dropout p=0.1 on the branch only", "none", "hidden units", "yes", "no", "not_recorded", "branch-to-residual scale is not stored"),
        ("21_spatial_rmsnorm", "blocks.0.spatial_norm", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "RMSNorm eps=1e-6", "none", "none", "normalized hidden units", "no", "yes", "parameter_only", "same module-name limitation as temporal RMSNorm"),
        ("22_spatial_attention", "blocks.0.spatial global", "MSTT/model/attention.py", "[B,12,1406,128]", "[B,12,1406,128]", "QK RMSNorm, no RoPE", "attention dropout p=0.1 during training", "softmax over all 1406 roads", "hidden units", "no", "yes", "hook_output_and_mechanism", "mechanism queries are 16 roads at history steps 0,3,7,11; keys are the whole network; N×N weights are not stored"),
        ("23_spatial_residual", "hidden + dropout(branch)", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "none", "residual dropout p=0.1 on the branch only", "none", "hidden units", "yes", "no", "not_recorded", "post-residual tensor is not stored"),
        ("24_ffn_rmsnorm", "blocks.0.ffn_norm", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "RMSNorm eps=1e-6", "none", "none", "normalized hidden units", "no", "yes", "parameter_only", "pre/post RMSNorm values are not stored"),
        ("25_swiglu", "blocks.0.ffn", "MSTT/model/ffn.py", "[B,12,1406,128]", "[B,12,1406,128]", "none", "none inside SwiGLU", "SiLU on W_gate x, multiplied by W_value x", "hidden units", "no", "yes", "hook_output_and_silu_derivative", "stored SiLU derivative is sigmoid(z)*(1+z*(1-sigmoid(z))) on one probe window; fraction uses derivative < 0.01, not an absolute value"),
        ("26_ffn_residual", "hidden + dropout(branch)", "MSTT/model/transformer_block.py", "[B,12,1406,128]", "[B,12,1406,128]", "none", "residual dropout p=0.1 on the branch only", "none", "hidden units", "yes", "no", "not_recorded", "post-residual tensor is not stored"),
        ("27_head_rmsnorm", "head.norm", "MSTT/model/head.py", "[B,12,1406,128]", "[B,12,1406,128]", "RMSNorm eps=1e-6", "none", "none", "normalized hidden units", "no", "yes", "parameter_only", "norm output is not stored separately from the linear head"),
        ("28_flatten_head", "head.proj", "MSTT/model/head.py", "[B,1406,1536]", "[B,1406,4]", "none", "none", "none", "standardized target units, before projection", "no", "yes", "hook_includes_norm_and_linear", "PredictionHead hook output is the normalized raw prediction. Per-history-step contribution is not stored"),
        ("29_projection_mlp", "projection.mlp", "MSTT/model/conservation.py", "cat(last-step hidden 128, raw pred 4)=132", "softmax weights [B,1406,4]", "computed in fp32", "none", "SiLU then softmax", "softmax weights, not vehicle counts", "no", "yes", "parameter_and_mechanism", "module forward returns a dict, so the generic tensor hook skips it. Weight summaries exist on mechanism probes and in official per-seed metrics"),
        ("30_projection_output", "project_conservation", "MSTT/model/conservation.py", "physical raw [B,1406,4]", "physical final, then re-standardized", "target scaler, not the input scaler", "none", "none", "vehicle counts, then standardized targets", "no", "no", "mechanism_and_official_metrics", "official pred_raw is the final physical prediction; raw_pred_physical is the pre-projection head output"),
    ]
    if os.environ.get("MSTT_AUDIT_GATE") == "independent":
        stages[7:10] = [
            ("08_speed_mlp", "embedding.auxiliary_gate.speed_mlp", "MSTT/model/auxiliary_gate.py", "[B,12,1406,1]", "[B,12,1406,8]", "none", "none", "SiLU between Linear(1,8) and Linear(8,8)", "embedding units", "no", "yes", "hook_on_sequential_output", "Speed has its own MLP. Its parameters are separate from the count MLP and from the four state MLPs."),
            ("09_count_mlp", "embedding.auxiliary_gate.count_mlp", "MSTT/model/auxiliary_gate.py", "[B,12,1406,1]", "[B,12,1406,8]", "none", "none", "SiLU between Linear(1,8) and Linear(8,8)", "embedding units", "no", "yes", "hook_on_sequential_output", "Count has its own MLP. The two 8-d outputs are concatenated to 16."),
            ("10_gate_logits", "embedding.auxiliary_gate.gate_projection", "MSTT/model/auxiliary_gate.py", "[B,12,1406,16]", "[B,12,1406,32]", "none", "none", "none", "logit", "no", "yes", "not_recorded", "Only Linear(16,32) follows the concatenation. Logits are not stored; sigmoid derivative of these logits is stored on mechanism probes."),
        ]
    rows = []
    for item in stages:
        row = dict(common)
        (
            row["stage"],
            row["module"],
            row["source"],
            row["input_shape"],
            row["output_shape"],
            row["normalization"],
            row["dropout"],
            row["activation"],
            row["units"],
            row["residual"],
            row["trainable_parameters"],
            row["monitor_status"],
            row["monitor_note"],
        ) = item
        rows.append(row)
    return rows


def flatten_summary(prefix: str, summary: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(summary, dict):
        return {f"{prefix}_missing": True}
    out = {
        f"{prefix}_count": summary.get("count"),
        f"{prefix}_nonfinite_count": summary.get("nonfinite_count"),
        f"{prefix}_missing": summary.get("missing"),
        f"{prefix}_mean": summary.get("mean"),
        f"{prefix}_std_population": None if summary.get("variance") is None else math.sqrt(float(summary["variance"])) if summary.get("variance") is not None else None,
        f"{prefix}_variance": summary.get("variance"),
        f"{prefix}_rms": summary.get("rms"),
        f"{prefix}_min": summary.get("min"),
        f"{prefix}_max": summary.get("max"),
        f"{prefix}_p05": summary.get("p05"),
        f"{prefix}_p50": summary.get("p50"),
        f"{prefix}_p95": summary.get("p95"),
        f"{prefix}_near_zero_fraction": summary.get("near_zero_fraction"),
        f"{prefix}_quantile_method": summary.get("quantile_method"),
        f"{prefix}_quantile_sample_count": summary.get("quantile_sample_count"),
    }
    return out


def association_fields() -> list[str]:
    return [
        "period", "run_id", "split", "record_type", "scope", "aggregation", "sampling_seed", "n_seeds",
        "missing_seeds", "group_name", "group_value", "road_slot_count", "window_count",
        "road_slot_count_sum", "window_count_sum", "inflow_mae", "inflow_bias",
        "mae_inflow", "mae_outflow", "mae_accumulation_start", "mae_accumulation_end",
        "gate_available", "gate_mean_of_per_road_32d_mean", "gate_abs_deviation_mean",
        "correction_available", "correction_mae_inflow", "correction_mae_outflow",
        "correction_mae_accumulation_start", "correction_mae_accumulation_end",
        "probe_id", "probe_count_in_table", "time_scope", "source_file", "note",
    ]


def bucket_row(period: str, run_id: str, split: str, scope: str, aggregation: str, seed: Any, table: str, key: str, payload: Mapping[str, Any], source: str, note: str, probe_count: int | None = None) -> dict[str, Any]:
    state = payload.get("state_mae") or {}
    correction = payload.get("projection_correction_mae") or {}
    return {
        "period": period,
        "run_id": run_id,
        "split": split,
        "record_type": "error_bucket",
        "scope": scope,
        "aggregation": aggregation or payload.get("aggregation"),
        "sampling_seed": seed,
        "n_seeds": payload.get("n_seeds"),
        "missing_seeds": payload.get("missing_seeds"),
        "group_name": table,
        "group_value": key,
        "road_slot_count": payload.get("road_slot_count"),
        "window_count": payload.get("window_count"),
        "road_slot_count_sum": payload.get("road_slot_count_sum"),
        "window_count_sum": payload.get("window_count_sum"),
        "inflow_mae": payload.get("inflow_mae"),
        "inflow_bias": payload.get("inflow_bias"),
        "mae_inflow": state.get("inflow", payload.get("inflow_mae")),
        "mae_outflow": state.get("outflow"),
        "mae_accumulation_start": state.get("accumulation_start"),
        "mae_accumulation_end": state.get("accumulation_end"),
        "gate_available": "gate_mean" in payload,
        "gate_mean_of_per_road_32d_mean": payload.get("gate_mean"),
        "gate_abs_deviation_mean": payload.get("gate_abs_deviation_mean"),
        "correction_available": bool(correction),
        "correction_mae_inflow": correction.get("inflow"),
        "correction_mae_outflow": correction.get("outflow"),
        "correction_mae_accumulation_start": correction.get("accumulation_start"),
        "correction_mae_accumulation_end": correction.get("accumulation_end"),
        "probe_count_in_table": probe_count,
        "source_file": source,
        "note": note,
    }


def weighted_inflow(table: Mapping[str, Mapping[str, Any]]) -> tuple[float | None, int]:
    numerator = 0.0
    denominator = 0
    for payload in table.values():
        if payload.get("missing") or not payload.get("road_slot_count"):
            continue
        weight = int(payload["road_slot_count"])
        numerator += float(payload["inflow_mae"]) * weight
        denominator += weight
    if denominator == 0:
        return None, 0
    return numerator / denominator, denominator


def flatten_metrics(period: str, run_id: str, split: str, aggregation: str, seed: Any, metrics: Mapping[str, Any], source: str) -> list[dict[str, Any]]:
    rows = []
    scalar_tokens = ("conservation", "projection", "raw_", "negative", "correction")

    def add(name: str, value: Any, unit: str, note: str) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float, np.floating, np.integer)):
            rows.append({
                "period": period, "run_id": run_id, "split": split, "aggregation": aggregation,
                "sampling_seed": seed, "metric": name, "value": float(value), "unit": unit,
                "source_file": source, "note": note,
            })

    for key, value in metrics.items():
        if key == "raw_metrics" and isinstance(value, dict):
            for sub, item in value.items():
                if sub in {"inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae"} or str(sub).endswith("_mae"):
                    add(f"raw_metrics.{sub}", item, "vehicle count", "pre-projection physical prediction; nested raw_metrics is not copied into the sampling-file mean object")
            continue
        if key == "correction_weights" and isinstance(value, dict):
            for state, stats in value.items():
                if not isinstance(stats, dict):
                    continue
                for stat, item in stats.items():
                    add(f"correction_weights.{state}.{stat}", item, "softmax weight", "full evaluated road-slots for this seed; std inside the metric file is numpy std (ddof 0)")
            continue
        if key == "raw_negative_by_channel" and isinstance(value, dict):
            for state, stats in value.items():
                if isinstance(stats, dict):
                    for stat, item in stats.items():
                        add(f"raw_negative_by_channel.{state}.{stat}", item, "fraction or vehicle count", "pre-projection")
            continue
        if isinstance(value, dict):
            continue
        if any(token in key for token in scalar_tokens) or key.endswith("_mae") or key in {"mae", "loss", "sample_count"}:
            unit = "vehicle count" if key.endswith("mae") or key in {"mae", "loss", "projection_correction_mae"} else "see metric name"
            if "fraction" in key:
                unit = "fraction of prediction elements"
            if key.endswith("conservation_mae") or key.endswith("conservation_max_abs"):
                unit = "vehicle count residual |N_end - N_start - inflow + outflow|"
            add(key, value, unit, "copied from the official metric file; mean/std are unweighted across seeds and use sample std ddof=1 when aggregation=std")
    return rows


def scan_inputs(period: str, run_id: str, config: Mapping[str, Any], qc: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sampling_root = Path(config["sampling_root"])
    manifest_path = Path(config["data_root"]) / "split_manifest.json"
    manifest = load_json(manifest_path)
    state_norm = load_json(Path(config["normalization"]))
    extra_path = sampling_root.parent / "all_sp_c_normalization.json"
    extra = load_json(extra_path)
    input_table = state_norm["input"]["p5_p15"]
    means, stds, scaler_notes = [], [], []
    for name in STATES:
        means.append(float(input_table[name]["mean"]))
        stds.append(float(input_table[name]["std"]))
        if str(config.get("input_normalization_mode") or "zscore") == "fixed_divisor":
            scaler_notes.append("state_normalization.json input.p5_p15; stored NPZ x uses this z-score. This run's model input is x_raw divided by fixed channel divisors")
        else:
            scaler_notes.append("state_normalization.json input.p5_p15; this is the model input scaler, not the target scaler")
    for name in INPUTS[4:]:
        means.append(float(extra["input"][name]["mean"]))
        stds.append(float(extra["input"][name]["std"]))
        train_seed = audit_train_seed()
        if train_seed == 43:
            speed_note = "all_sp_c_normalization.json; fit on sampling seed 42 train, not on the seed-43 training windows"
        else:
            speed_note = f"all_sp_c_normalization.json; fit on sampling seed 42 train; this audit scans training windows from sampling seed {train_seed}"
        if str(config.get("input_normalization_mode") or "zscore") == "fixed_divisor":
            speed_note += "; stored NPZ x uses this z-score. This run's model input is x_raw divided by fixed channel divisors"
        scaler_notes.append(speed_note)
    target = state_norm["target"]
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(INPUTS):
        rows.append({
            "period": period, "run_id": run_id, "split": "scaler_definition", "sampling_seed": state_norm.get("fit_sampling_seed") if index < 4 else extra.get("fit_sampling_seed"),
            "scope": "scaler", "channel": name, "representation": "input_scaler", "unit": INPUT_UNITS[name],
            "scaler_mean": means[index], "scaler_std": stds[index], "scaler_ddof": state_norm.get("ddof") if index < 4 else extra.get("ddof"),
            "scaler_formula": state_norm.get("formula") if index < 4 else extra.get("formula"),
            "scaler_fit_split": state_norm.get("fit_split") if index < 4 else extra.get("fit_split"),
            "source_file": rel(Path(config["normalization"])) if index < 4 else rel(extra_path),
            "note": scaler_notes[index] + f"; empty_bin={extra.get('empty_bin')}",
        })
    for name in STATES:
        rows.append({
            "period": period, "run_id": run_id, "split": "scaler_definition", "sampling_seed": state_norm.get("fit_sampling_seed"),
            "scope": "scaler", "channel": name, "representation": "target_scaler", "unit": "vehicle count",
            "scaler_mean": float(target[name]["mean"]), "scaler_std": float(target[name]["std"]),
            "scaler_ddof": state_norm.get("ddof"), "scaler_formula": state_norm.get("formula"),
            "scaler_fit_split": state_norm.get("fit_split"), "source_file": rel(Path(config["normalization"])),
            "note": "target scaler used to invert predictions and inside the projection; do not apply it to the six model inputs",
        })
    jobs = [("train", audit_train_seed())]
    jobs.append(("scaler_fit_train", 42))
    for seed in EVAL_SEEDS:
        jobs.append(("validation", seed))
        jobs.append(("test", seed))
    mean = np.asarray(means, dtype=np.float64)
    std = np.asarray(stds, dtype=np.float64)
    for split, seed in jobs:
        root = sampling_root / f"seed_{seed}" / "flow" / "window_data"
        days = [str(day) for day in manifest[split if split in manifest else "train"]]
        if split == "scaler_fit_train":
            days = [str(day) for day in manifest["train"]]
        arrays = {
            scope: {
                "raw": [Running() for _ in INPUTS],
                "z": [Running() for _ in INPUTS],
                "reservoir_raw": [Reservoir(RESERVOIR_CAP, mix_seed(period, split, seed, scope, name, "raw")) for name in INPUTS],
                "count_hist": IntHist(),
                "speed_pos": Running(),
                "speed_pos_reservoir": Reservoir(RESERVOIR_CAP, mix_seed(period, split, seed, scope, "speed_pos")),
                "speed_zero": Running(),
                "count_pos": Running(),
                "count_pos_hist": IntHist(),
                "fill_values": set(),
                "n_windows": 0,
            }
            for scope in ("all_history_steps", "last_observed_step")
        }
        files_read = 0
        spot = None
        missing = []
        for day in days:
            path = root / "p5_p15" / ("train" if split == "scaler_fit_train" else split) / day / "all_sp_c.npz"
            if not path.is_file():
                missing.append(day)
                continue
            with np.load(path, mmap_mode="r") as payload:
                raw = np.asarray(payload["x_raw"], dtype=np.float32)
                if spot is None and "x" in payload.files:
                    probe_raw = np.asarray(payload["x_raw"][:2], dtype=np.float64)
                    probe = np.asarray(payload["x"][:2], dtype=np.float64)
                    spot = float(np.max(np.abs(probe - ((probe_raw - mean) / std))))
            if raw.ndim != 4 or int(raw.shape[-1]) != 6 or int(raw.shape[1]) != 12:
                raise RuntimeError(f"{path} shape {raw.shape}")
            pieces = {"all_history_steps": raw, "last_observed_step": raw[:, -1]}
            for scope, values in pieces.items():
                bucket = arrays[scope]
                bucket["n_windows"] += int(raw.shape[0])
                flat = values.reshape(-1, 6)
                for channel in range(6):
                    column = flat[:, channel]
                    z = (column.astype(np.float64) - mean[channel]) / std[channel]
                    finite = np.isfinite(column)
                    bucket["raw"][channel].add(column, standardized=None)
                    bucket["z"][channel].add(z, standardized=z)
                    bucket["reservoir_raw"][channel].add(column[finite])
                count = flat[:, 5]
                speed = flat[:, 4]
                zero = np.isfinite(count) & (count == 0)
                positive = np.isfinite(count) & (count > 0)
                bucket["count_hist"].add(count)
                bucket["speed_zero"].add(speed[zero])
                bucket["speed_pos"].add(speed[positive])
                bucket["speed_pos_reservoir"].add(speed[positive])
                bucket["count_pos"].add(count[positive])
                bucket["count_pos_hist"].add(count[positive])
                if zero.any():
                    fills = np.unique(speed[zero])
                    for item in fills[:8]:
                        if len(bucket["fill_values"]) < 8:
                            bucket["fill_values"].add(float(item))
            files_read += 1
            print(f"[input] {period} {split} seed {seed} {day} windows {raw.shape[0]}", flush=True)
            del raw
        if missing:
            qc.append({"check_id": "input_days_missing", "period": period, "status": "fail", "detail": f"{split} seed {seed} missing {missing}", "source": str(root)})
        if spot is not None:
            status = "pass" if spot <= 1e-3 else "fail"
            qc.append({"check_id": "input_matches_scaler", "period": period, "status": status, "detail": f"{split} seed {seed} max abs error {spot:.6g} on first two windows", "source": rel(extra_path)})
        for scope, bucket in arrays.items():
            for channel, name in enumerate(INPUTS):
                for representation, running in (("raw", bucket["raw"][channel]), ("standardized", bucket["z"][channel])):
                    record = {
                        "period": period, "run_id": run_id, "split": split, "sampling_seed": seed, "scope": scope,
                        "channel": name, "representation": representation, "unit": INPUT_UNITS[name] if representation == "raw" else "input z-score",
                        "scaler_mean": means[channel], "scaler_std": stds[channel], "n_windows": bucket["n_windows"],
                        "n_files": files_read, "n_days_expected": len(days), "spotcheck_max_abs": spot,
                        "source_file": f"{rel(root)}/p5_p15/{'train' if split == 'scaler_fit_train' else split}/<date>/all_sp_c.npz",
                    }
                    record.update(running.row())
                    if representation == "raw":
                        for key in ("abs_gt_3_fraction", "abs_gt_5_fraction", "abs_gt_10_fraction"):
                            record[key] = None
                        record["note"] = "zero_fraction counts physical zeros. abs_gt_* is left empty because a raw speed above 3 km/h is not a standardized extreme."
                        quant = bucket["count_hist"].quantiles() if name == "speed_observation_count" else bucket["reservoir_raw"][channel].quantiles()
                        record.update(quant)
                        if name == "average_speed_raw":
                            zero_stats = bucket["speed_zero"].row()
                            pos = bucket["speed_pos"].row()
                            pos_q = bucket["speed_pos_reservoir"].quantiles()
                            record.update({
                                "count_eq_0_n": zero_stats.get("n", 0),
                                "count_eq_0_fraction": None if not record["n"] else zero_stats.get("n", 0) / record["n"],
                                "speed_mean_given_count_eq_0": zero_stats.get("mean"),
                                "speed_min_given_count_eq_0": zero_stats.get("min"),
                                "speed_max_given_count_eq_0": zero_stats.get("max"),
                                "speed_fraction_exactly_0_given_count_eq_0": zero_stats.get("zero_fraction"),
                                "speed_fill_values_observed": sorted(bucket["fill_values"]),
                                "count_gt_0_n": pos.get("n", 0),
                                "speed_mean_given_count_gt_0": pos.get("mean"),
                                "speed_std_given_count_gt_0": pos.get("std_population"),
                                "speed_min_given_count_gt_0": pos.get("min"),
                                "speed_max_given_count_gt_0": pos.get("max"),
                                "speed_p05_given_count_gt_0": pos_q.get("p05"),
                                "speed_p50_given_count_gt_0": pos_q.get("p50"),
                                "speed_p95_given_count_gt_0": pos_q.get("p95"),
                                "conditional_quantile_method": pos_q.get("quantile_method"),
                            })
                        if name == "speed_observation_count":
                            pos = bucket["count_pos"].row()
                            pos_q = bucket["count_pos_hist"].quantiles()
                            record.update({
                                "count_eq_0_n": int(bucket["count_hist"].counts.get(0, 0)),
                                "count_eq_0_fraction": None if not record["n"] else bucket["count_hist"].counts.get(0, 0) / record["n"],
                                "count_gt_0_n": pos.get("n"),
                                "count_mean_given_count_gt_0": pos.get("mean"),
                                "count_std_given_count_gt_0": pos.get("std_population"),
                                "count_max_given_count_gt_0": pos.get("max"),
                                "count_p95_given_count_gt_0": pos_q.get("p95"),
                            })
                    else:
                        raw_q = bucket["count_hist"].quantiles() if name == "speed_observation_count" else bucket["reservoir_raw"][channel].quantiles()
                        if raw_q.get("p50") is not None:
                            record.update({
                                "p05": (float(raw_q["p05"]) - means[channel]) / stds[channel],
                                "p50": (float(raw_q["p50"]) - means[channel]) / stds[channel],
                                "p95": (float(raw_q["p95"]) - means[channel]) / stds[channel],
                                "quantile_method": str(raw_q["quantile_method"]) + "_affine_from_raw",
                                "quantile_sample_count": raw_q.get("quantile_sample_count"),
                                "quantile_population_count": raw_q.get("quantile_population_count"),
                            })
                        record["note"] = "abs_gt_* fractions are exact counts on this standardized representation; quantiles are the raw quantiles transformed by (q-mean)/std"
                    rows.append(record)
        expected_windows = {"train": 5540, "scaler_fit_train": 5540, "validation": 1108, "test": 1385}[split]
        got = arrays["last_observed_step"]["n_windows"]
        qc.append({
            "check_id": "input_window_count",
            "period": period,
            "status": "pass" if got == expected_windows else "fail",
            "detail": f"{split} seed {seed} windows {got}, expected {expected_windows}",
            "source": rel(root),
        })
    _append_mixed_model_input(period, run_id, config, rows, qc)
    _append_fixed_divisor_audit(period, run_id, config, rows, qc)
    return rows


def npz_nonfinite(path: Path) -> tuple[int, int, list[str]]:
    arrays = 0
    bad = 0
    names = []
    with np.load(path) as payload:
        for name in payload.files:
            arrays += 1
            values = payload[name]
            count = int(np.size(values) - np.isfinite(values).sum())
            if count:
                bad += count
                names.append(name)
    return arrays, bad, names


def channel_rows(period: str, run_id: str, path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    summary, values, notes = [], [], []
    epoch_no = int(path.stem.split("_")[-1])
    with np.load(path) as payload:
        keys = set(payload.files)
        for key in payload.files:
            if key.startswith("gradrms__"):
                continue
            array = np.asarray(payload[key], dtype=np.float64)
            kind = "activation_channel_variance" if key.startswith("actvar__") else "preclip_grad_row_rms"
            finite = array[np.isfinite(array)]
            if finite.size == 0:
                stats = {"n": 0}
            else:
                qs = np.quantile(finite, [0.05, 0.5, 0.95], method="linear")
                stats = {
                    "n": int(finite.size),
                    "mean": float(finite.mean()),
                    "std_population": float(finite.std(ddof=0)),
                    "min": float(finite.min()),
                    "max": float(finite.max()),
                    "p05": float(qs[0]),
                    "p50": float(qs[1]),
                    "p95": float(qs[2]),
                    "near_zero_fraction": float(np.mean(np.abs(finite) < NEAR_ZERO)),
                    "nonfinite_count": int(array.size - finite.size),
                }
            duplicate = None
            if kind == "preclip_grad_row_rms":
                alias = "gradrms__" + key.replace(".", "_")
                if alias in keys:
                    other = np.asarray(payload[alias], dtype=np.float64)
                    duplicate = float(np.max(np.abs(array - other))) if array.shape == other.shape else math.inf
            summary.append({
                "period": period, "run_id": run_id, "epoch_index": epoch_no - 1, "epoch_no": epoch_no,
                "array_key": key, "kind": kind, "vector_length": int(array.shape[0]) if array.ndim else 1,
                "duplicate_gradrms_max_abs": duplicate, "source_file": rel(path),
                "quantile_method": "full_numpy_linear_on_this_vector",
                "note": "grad row RMS is mean over the input axis of one captured pre-clip step; activation variance is the mean across probes of per-channel variance. Neither is a full-epoch population.",
                **stats,
            })
            for index, item in enumerate(array.tolist()):
                values.append({
                    "period": period, "run_id": run_id, "epoch_index": epoch_no - 1, "epoch_no": epoch_no,
                    "array_key": key, "kind": kind, "channel_index": index, "value": item, "source_file": rel(path),
                })
            if duplicate is not None and duplicate > 1e-6:
                notes.append(f"{path.name} {key} disagrees with gradrms alias by {duplicate}")
    return summary, values, notes


def _mixed_day(task: tuple[str, tuple[tuple[str, str, float, float], ...]]) -> dict[str, Any]:
    """One training-day summary of the mixed model input. Exact moments, small quantile sample."""
    path_text, channels = task
    path = Path(path_text)
    with np.load(path, mmap_mode="r") as payload:
        raw = np.asarray(payload["x_raw"], dtype=np.float32)
        stored = np.asarray(payload["x"][:2], dtype=np.float64) if "x" in payload.files else None
        raw_probe = np.asarray(payload["x_raw"][:2], dtype=np.float64) if stored is not None else None
    flat = np.asarray(raw, dtype=np.float64).reshape(-1, 6)
    columns = []
    mixed_probe = None
    if raw_probe is not None:
        mixed_probe = np.empty_like(raw_probe)
    for index, (name, kind, offset, scale) in enumerate(channels):
        column = flat[:, index]
        if kind == "sqrt_affine":
            values = np.sqrt(column)
        elif kind == "log1p_affine":
            values = np.log1p(column)
        elif kind == "affine":
            values = column
        else:
            raise RuntimeError(f"unknown mixed kind {kind} for {name}")
        mixed = (values - offset) / scale
        finite = np.isfinite(mixed)
        data = mixed[finite]
        sample_count = min(65536, int(data.size))
        generator = np.random.Generator(np.random.PCG64(mix_seed("mixed", path.name, name)))
        sample = data if data.size <= sample_count else generator.choice(data, size=sample_count, replace=False)
        columns.append({
            "n": int(data.size),
            "nonfinite": int(mixed.size - data.size),
            "sum": float(data.sum()) if data.size else 0.0,
            "sumsq": float(np.dot(data, data)) if data.size else 0.0,
            "min": float(data.min()) if data.size else None,
            "max": float(data.max()) if data.size else None,
            "n_zero_raw": int(np.count_nonzero(column == 0.0)),
            "gt3": int(np.count_nonzero(np.abs(data) > 3.0)),
            "gt5": int(np.count_nonzero(np.abs(data) > 5.0)),
            "gt10": int(np.count_nonzero(np.abs(data) > 10.0)),
            "sample": sample.astype(np.float32),
        })
        if mixed_probe is not None:
            probe_column = np.asarray(raw_probe[..., index], dtype=np.float64)
            if kind == "sqrt_affine":
                probe_values = np.sqrt(probe_column)
            elif kind == "log1p_affine":
                probe_values = np.log1p(probe_column)
            else:
                probe_values = probe_column
            mixed_probe[..., index] = (probe_values - offset) / scale
    differ = None if stored is None or mixed_probe is None else float(np.max(np.abs(mixed_probe - stored)))
    return {"windows": int(raw.shape[0]), "differ": differ, "columns": columns}


def _append_fixed_divisor_audit(period: str, run_id: str, config: Mapping[str, Any], rows: list[dict[str, Any]], qc: list[dict[str, Any]]) -> None:
    mode = str(config.get("input_normalization_mode") or "zscore")
    if mode != "fixed_divisor":
        return
    path = run_dir(period, run_id) / "monitoring" / "model_input_audit.json"
    payload = load_json(path) if path.is_file() else None
    expected = [1.0, 1.0, 1.0, 1.0, 2.0, 300.0]
    configured = [float(item) for item in (config.get("input_scale_divisors") or [])]
    recorded = [] if payload is None else [float(item) for item in (payload.get("divisors") or [])]
    error = None if payload is None else payload.get("max_abs_divisor_error")
    probes = [] if payload is None else list(payload.get("probes") or [])
    ok = (
        payload is not None
        and payload.get("mode") == "fixed_divisor"
        and configured == expected
        and recorded == expected
        and error is not None
        and float(error) <= 1e-5
        and len(probes) > 0
    )
    qc.append({
        "check_id": "fixed_divisor_model_input",
        "period": period,
        "status": "pass" if ok else "fail",
        "detail": f"mode={None if payload is None else payload.get('mode')} configured={configured} recorded={recorded} max_abs_error={error} probes={len(probes)}",
        "source": rel(path),
    })
    channels = ("inflow", "outflow", "accumulation_start", "accumulation_end", "average_speed_raw", "speed_observation_count")
    for name, divisor in zip(channels, expected):
        rows.append({
            "period": period,
            "run_id": run_id,
            "split": "model_input",
            "sampling_seed": config.get("train_sampling_seed"),
            "scope": "fixed_divisor",
            "channel": name,
            "representation": "fixed_divisor",
            "unit": "model input = physical x_raw / divisor",
            "divisor": divisor,
            "source_file": rel(path),
            "note": "No centering and no z-score. The stored window x remains the dataset z-score and is not the tensor this run trains on.",
        })


def _append_mixed_model_input(period: str, run_id: str, config: Mapping[str, Any], rows: list[dict[str, Any]], qc: list[dict[str, Any]]) -> None:
    mode = str(config.get("input_normalization_mode") or "zscore")
    if mode != "mixed_sqrt_log_zscore":
        return
    project = Path(__file__).resolve().parents[2]
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    from MSTT.config import task_spec
    from MSTT.data.input_normalization import load_input_normalization

    spec = load_input_normalization(config, task=task_spec("AllSpC2All"), data_root=Path(config["data_root"]), rate="p5_p15")
    channels = tuple((channel.name, channel.kind, float(channel.offset), float(channel.scale)) for channel in spec.channels)
    manifest = load_json(Path(config["data_root"]) / "split_manifest.json")
    sampling_root = Path(config["sampling_root"])
    days = [str(day) for day in manifest["train"]]
    root = sampling_root / "seed_43" / "flow" / "window_data" / "p5_p15" / "train"
    tasks = [(str(root / day / "all_sp_c.npz"), channels) for day in days]
    workers = max(1, int(os.environ.get("MSTT_AUDIT_DAY_WORKERS", "8")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_mixed_day, tasks, chunksize=1))
    differs = [part["differ"] for part in parts if part["differ"] is not None]
    max_differ = max(differs) if differs else None
    qc.append({
        "check_id": "mixed_input_differs_from_stored_zscore",
        "period": period,
        "status": "pass" if max_differ is not None and max_differ > 1e-3 else "fail",
        "detail": f"max abs(mixed-stored x) on first two windows of each train day={max_differ}",
        "source": str(root),
    })
    qc.append({
        "check_id": "mixed_parameter_sha",
        "period": period,
        "status": "pass" if spec.parameter_sha256 and spec.parameter_sha256 == config.get("input_normalization_sha256") else "fail",
        "detail": f"config={config.get('input_normalization_sha256')} file={spec.parameter_sha256}",
        "source": str(spec.parameter_file),
    })
    for index, (name, kind, offset, scale) in enumerate(channels):
        total_n = sum(part["columns"][index]["n"] for part in parts)
        total_sum = sum(part["columns"][index]["sum"] for part in parts)
        total_sumsq = sum(part["columns"][index]["sumsq"] for part in parts)
        lows = [part["columns"][index]["min"] for part in parts if part["columns"][index]["min"] is not None]
        highs = [part["columns"][index]["max"] for part in parts if part["columns"][index]["max"] is not None]
        mean = total_sum / total_n if total_n else None
        variance = (total_sumsq / total_n - mean * mean) if total_n and mean is not None else None
        sample = np.concatenate([part["columns"][index]["sample"] for part in parts]) if parts else np.asarray([])
        quantiles = np.quantile(sample, [0.05, 0.50, 0.95]) if sample.size else [None, None, None]
        rows.append({
            "period": period,
            "run_id": run_id,
            "split": "train",
            "sampling_seed": 43,
            "scope": "all_history_steps",
            "channel": name,
            "representation": "mixed_sqrt_log_zscore",
            "unit": "model input after the published mixed transform",
            "n": total_n,
            "n_windows": sum(part["windows"] for part in parts),
            "n_files": len(parts),
            "mean": mean,
            "std_population": None if variance is None else math.sqrt(max(variance, 0.0)),
            "min": min(lows) if lows else None,
            "max": max(highs) if highs else None,
            "p05": None if sample.size == 0 else float(quantiles[0]),
            "p50": None if sample.size == 0 else float(quantiles[1]),
            "p95": None if sample.size == 0 else float(quantiles[2]),
            "zero_fraction": None if total_n == 0 else sum(part["columns"][index]["n_zero_raw"] for part in parts) / total_n,
            "abs_gt_3_fraction": None if total_n == 0 else sum(part["columns"][index]["gt3"] for part in parts) / total_n,
            "abs_gt_5_fraction": None if total_n == 0 else sum(part["columns"][index]["gt5"] for part in parts) / total_n,
            "abs_gt_10_fraction": None if total_n == 0 else sum(part["columns"][index]["gt10"] for part in parts) / total_n,
            "quantile_method": "per-day reservoir of 65536 finite values, concatenated, NumPy linear quantile; not the full-population quantile",
            "scaler_mean": offset,
            "scaler_std": scale,
            "source_file": f"{rel(root)}/<date>/all_sp_c.npz",
            "note": f"kind={kind}. This is the tensor MSTT reads. zero_fraction is the physical raw zero rate, not a zero in the mixed value. Stored NPZ x remains the Z-score and is a different representation.",
        })


def main() -> int:
    global OUT, EXPERIMENT, RUNS
    EXPERIMENT = active_experiment()
    OUT = active_out()
    RUNS = active_runs()
    OUT.mkdir(parents=True, exist_ok=True)
    qc: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    identities: list[dict[str, Any]] = []
    health_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    module_rows: list[dict[str, Any]] = []
    activation_rows: list[dict[str, Any]] = []
    attention_rows: list[dict[str, Any]] = []
    cosine_rows: list[dict[str, Any]] = []
    conservation_rows: list[dict[str, Any]] = []
    channel_summary: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    headlines: dict[str, Any] = {"runs": {}}
    full_sink = Sink(OUT / "full_prediction_associations.csv", association_fields())
    probe_sink = Sink(OUT / "probe_replay_associations.csv", association_fields())
    value_sink = Sink(OUT / "channel_variance_values.csv", [
        "period", "run_id", "epoch_index", "epoch_no", "array_key", "kind", "channel_index", "value", "source_file",
    ])

    for period, run_id in RUNS:
        root = run_dir(period, run_id)
        print(f"[run] {period} {root}", flush=True)
        if not root.is_dir():
            qc.append({"check_id": "run_dir", "period": period, "status": "fail", "detail": "missing run directory", "source": str(root)})
            continue
        config = load_json(root / "resolved_config.json")
        manifest = load_json(root / "monitoring" / "manifest.json")
        summary = load_json(root / "monitoring" / "summary.json")
        metadata = load_json(root / "run_metadata.json")
        best = checkpoint_meta(root / "best_checkpoint.pt")
        last_path = root / "last_checkpoint.pt"
        if last_path.is_file():
            last = checkpoint_meta(last_path)
            finished_through_epoch_99 = last.get("epoch") == 99
        else:
            last = {"epoch": None}
            finished_through_epoch_99 = metadata.get("status") == "completed" and int(metadata.get("epochs_executed") or 0) == 100
        identity = {
            "period": period,
            "run_id": run_id,
            "run_dir": rel(root),
            "monitor_level": config.get("monitor_level"),
            "train_sampling_seed": config.get("train_sampling_seed"),
            "model_seed": config.get("model_seed"),
            "evaluation_sampling_seeds": config.get("evaluation_sampling_seeds"),
            "epochs": config.get("epochs"),
            "task": config.get("task"),
            "loss": config.get("loss"),
            "conservation_mode": config.get("conservation_mode"),
            "projection_raw_loss_weight": config.get("projection_raw_loss_weight"),
            "projection_consistency_weight": config.get("projection_consistency_weight"),
            "embedding_dropout": config.get("embedding_dropout"),
            "embedding_dropout_scope_in_resolved_config": config.get("embedding_dropout_scope", "ABSENT"),
            "dropout": config.get("dropout"),
            "attention_dropout": config.get("attention_dropout"),
            "learning_rate": config.get("learning_rate"),
            "weight_decay": config.get("weight_decay"),
            "clip_grad_norm": config.get("clip_grad_norm"),
            "input_normalization_mode": config.get("input_normalization_mode", "zscore"),
            "input_normalization_sha256": config.get("input_normalization_sha256", ""),
            "lr_scheduler": config.get("lr_scheduler"),
            "lr_warmup_epochs": config.get("lr_warmup_epochs"),
            "lr_min": config.get("lr_min"),
            "batch_size": config.get("batch_size"),
            "amp": config.get("amp"),
            "num_nodes": config.get("num_nodes"),
            "parameter_count": metadata.get("parameter_count"),
            "best_epoch_index": best.get("best_epoch"),
            "best_epoch_no": None if best.get("best_epoch") is None else int(best["best_epoch"]) + 1,
            "best_metric": best.get("best_metric"),
            "last_checkpoint_epoch_index": last.get("epoch"),
            "last_checkpoint_released": not last_path.is_file(),
            "epochs_executed": metadata.get("epochs_executed"),
            "git_revision": manifest.get("git_revision"),
            "code_version": manifest.get("code_version"),
            "monitor_status": summary.get("status"),
            "anomalies": summary.get("anomalies"),
            "training_loss": metadata.get("training_loss"),
            "optimizer": metadata.get("optimizer"),
            "did_not_use_test_for_selection": metadata.get("did_not_use_test_for_selection"),
            "sample_counts": metadata.get("sample_counts"),
        }
        identities.append(identity)
        expected_train_seed = audit_train_seed()
        expected_flags = [
            identity["monitor_level"] == 4,
            identity["train_sampling_seed"] == expected_train_seed,
            identity["model_seed"] == 42,
            list(identity["evaluation_sampling_seeds"]) == [42, 43, 44, 45, 46],
            identity["epochs"] == 100,
            identity["task"] == "AllSpC2All",
            identity["monitor_status"] == "completed",
            manifest.get("train_sampling_seed") == expected_train_seed,
            best.get("config_monitor_level") == 4,
            best.get("train_sampling_seed") == expected_train_seed,
            finished_through_epoch_99,
        ]
        qc.append({"check_id": "identity", "period": period, "status": "pass" if all(expected_flags) else "fail", "detail": json.dumps({"flags": expected_flags, "best_epoch_index": identity["best_epoch_index"], "last_epoch_index": identity["last_checkpoint_epoch_index"]}), "source": rel(root / "resolved_config.json")})

        health, health_errors = read_jsonl(root / "monitoring" / "health.jsonl")
        modules, module_errors = read_jsonl(root / "monitoring" / "module_stats.jsonl")
        mechanisms, mechanism_errors = read_jsonl(root / "monitoring" / "mechanisms.jsonl")
        for label, rows, errors in (
            ("health", health, health_errors),
            ("module_stats", modules, module_errors),
            ("mechanisms", mechanisms, mechanism_errors),
        ):
            keys = [jsonl_key(row) for row in rows]
            duplicate = len(keys) - len(set(keys))
            qc.append({"check_id": f"{label}_integrity", "period": period, "status": "pass" if not errors and duplicate == 0 else "fail", "detail": f"rows={len(rows)} parse_errors={errors[:3]} duplicate_keys={duplicate}", "source": rel(root / "monitoring" / f"{label}.jsonl")})
        health_indexes = [int(row["epoch_index"]) for row in health]
        qc.append({"check_id": "health_epochs", "period": period, "status": "pass" if health_indexes == list(range(100)) else "fail", "detail": f"n={len(health_indexes)} min={min(health_indexes) if health_indexes else None} max={max(health_indexes) if health_indexes else None}", "source": rel(root / "monitoring" / "health.jsonl")})
        module_indexes = sorted({int(row["epoch_index"]) for row in modules if row.get("epoch_index") is not None})
        qc.append({"check_id": "module_epochs", "period": period, "status": "pass" if tuple(module_indexes) == MODULE_EPOCHS else "fail", "detail": str(module_indexes), "source": rel(root / "monitoring" / "module_stats.jsonl")})
        mechanism_indexes = sorted({int(row["epoch_index"]) for row in mechanisms if row.get("phase") == "epoch" and row.get("epoch_index") is not None})
        phases = sorted(str(row.get("phase")) for row in mechanisms)
        qc.append({"check_id": "mechanism_epochs", "period": period, "status": "pass" if tuple(mechanism_indexes) == MECHANISM_EPOCHS and phases.count("init") == 1 and phases.count("best") == 1 else "fail", "detail": f"indexes={mechanism_indexes} phases={phases}", "source": rel(root / "monitoring" / "mechanisms.jsonl")})
        run_ids = {row.get("run_id") for row in health + modules + mechanisms}
        qc.append({"check_id": "run_id_field", "period": period, "status": "pass" if run_ids == {run_id} else "fail", "detail": str(run_ids), "source": rel(root / "monitoring" / "health.jsonl")})

        selection = min(health, key=lambda row: (float(row["selection_value"]), int(row["epoch_index"])))
        qc.append({
            "check_id": "best_epoch_matches_health",
            "period": period,
            "status": "pass" if int(selection["epoch_index"]) == int(best["best_epoch"]) and abs(float(selection["selection_value"]) - float(best["best_metric"])) < 1e-6 else "fail",
            "detail": f"health epoch_index {selection['epoch_index']} selection {selection['selection_value']} checkpoint best_epoch {best['best_epoch']} metric {best['best_metric']}",
            "source": rel(root / "best_checkpoint.pt"),
        })

        for row in health:
            components = row.get("loss_components") or {}
            item = {
                "period": period, "run_id": run_id, "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                "phase": row.get("phase"), "learning_rate": row.get("learning_rate"), "train_loss": row.get("train_loss"),
                "grad_norm_mean": row.get("grad_norm_mean"), "grad_norm_max": row.get("grad_norm_max"),
                "grad_norm_over_clip_fraction": row.get("grad_norm_over_clip_fraction"),
                "optimizer_steps_skipped": row.get("optimizer_steps_skipped"), "clip_grad_norm": row.get("clip_grad_norm"),
                "grad_norm_p50": row.get("grad_norm_p50"), "grad_norm_p90": row.get("grad_norm_p90"),
                "grad_norm_p95": row.get("grad_norm_p95"), "grad_norm_p99": row.get("grad_norm_p99"),
                "reference_over_5_fraction": row.get("reference_over_5_fraction"),
                "clip_scale_mean": row.get("clip_scale_mean"),
                "train_step_count": row.get("train_step_count"), "optimizer_updates": row.get("optimizer_updates"),
                "train_samples": row.get("train_samples"), "selection_value": row.get("selection_value"),
                "val_seed_count": row.get("val_seed_count"), "val_windows": row.get("val_windows"),
                "missing_fields": row.get("missing"), "source_file": rel(root / "monitoring" / "health.jsonl"),
                "note": "grad_norm is the global L2 before any clip. grad_norm_over_clip_fraction is the fraction of steps whose gradient was actually scaled. When clip_grad_norm is 0 that fraction is 0. reference_over_5_fraction counts steps with G>5 and does not mean they were clipped. Sampled parameter gradients are a different statistic.",
            }
            for key, value in components.items():
                item[f"component_{key}"] = value
            per_seed = row.get("val_inflow_mae_per_seed") or {}
            for seed in EVAL_SEEDS:
                payload = per_seed.get(str(seed)) or {}
                item[f"val_inflow_mae_seed_{seed}"] = payload.get("inflow_mae")
                item[f"val_windows_seed_{seed}"] = payload.get("sample_count")
            health_rows.append(item)

        for row in modules:
            if row.get("source") == "train_step":
                parameter_rows.append({
                    "period": period, "run_id": run_id, "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                    "module": row.get("module"), "parameter": row.get("parameter"), "index_kind": row.get("index_kind"),
                    "sampled_element_count": row.get("element_count"), "observed_rows": row.get("observed_rows"),
                    "weight_rms_before_step": row.get("weight_rms"), "grad_rms_preclip_sampled": row.get("grad_rms"),
                    "grad_l2_preclip_sampled": row.get("grad_norm"), "grad_missing": row.get("grad_missing"),
                    "grad_all_zero_on_observed": row.get("grad_all_zero_on_observed"),
                    "update_rms_after_optimizer": row.get("update_rms"), "relative_update_sampled": row.get("relative_update"),
                    "zero_denominator": row.get("zero_denominator"), "optimizer_step_skipped": row.get("optimizer_step_skipped"),
                    "embedding_observation": row.get("embedding_observation"),
                    "source_file": rel(root / "monitoring" / "module_stats.jsonl"),
                    "note": "One parameter sample from the first training step of this epoch. Gradient is copied before clip_grad_norm_; update is the parameter change after AdamW. relative_update uses the sampled elements only. AdamW update is not learning_rate times the raw gradient.",
                })
            elif row.get("source") == "train_step_rollup":
                module_rows.append({
                    "period": period, "run_id": run_id, "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                    "module": row.get("module"), "parameter_count": row.get("parameter_count"),
                    "sampled_element_count": row.get("element_count"), "relative_update_mean": row.get("relative_update_mean"),
                    "grad_missing_count": row.get("grad_missing_count"), "zero_denominator_count": row.get("zero_denominator_count"),
                    "source": "train_step_rollup", "source_file": rel(root / "monitoring" / "module_stats.jsonl"),
                    "note": "Unweighted mean of the sampled relative updates of this module's parameter records. RMSNorm weights are grouped as module 'blocks'.",
                })
            elif row.get("source") == "probe_eval":
                activation = row.get("activation") or {}
                activation_rows.append({
                    "period": period, "run_id": run_id, "record_type": "probe_eval_hook",
                    "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"), "phase": row.get("phase"),
                    "module": row.get("module"), "probe_count": activation.get("probe_count"),
                    "mean_of_probe_means": activation.get("mean"), "mean_of_probe_rms": activation.get("rms"),
                    "mean_of_probe_variance": activation.get("variance"), "mean_of_probe_p05": activation.get("p05"),
                    "mean_of_probe_p50": activation.get("p50"), "mean_of_probe_p95": activation.get("p95"),
                    "mean_of_probe_near_zero_fraction": activation.get("near_zero_fraction"),
                    "aggregation": "unweighted_mean_of_per_probe_tensor_summaries",
                    "time_scope": "hook output over the whole probe forward; not pooled",
                    "source_file": rel(root / "monitoring" / "module_stats.jsonl"),
                    "note": "p05 here is the mean of eight probe-level p05 values, not a pooled quantile. Eval mode, so dropout is off. Value-MLP rows are 8-d branch outputs. Gate row is g=2*sigmoid. Attention and FFN rows are sublayer outputs before the residual add.",
                })

        for row in mechanisms:
            for probe in row.get("probes") or []:
                gate = probe.get("gate") or {}
                response = probe.get("response") or {}
                base = {
                    "period": period, "run_id": run_id, "record_type": "mechanism_probe",
                    "phase": row.get("phase"), "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                    "probe_id": probe.get("probe_id"), "split": probe.get("split"), "sampling_seed": probe.get("sampling_seed"),
                    "date": probe.get("date"), "target_slot": probe.get("target_slot"), "sample_index": probe.get("sample_index"),
                    "source_file": rel(root / "monitoring" / "mechanisms.jsonl"),
                }
                summary = gate.get("summary") or {}
                activation_rows.append({
                    **base,
                    "module": "embedding.auxiliary_gate",
                    "formula": gate.get("formula"),
                    "time_scope": "last_history_step",
                    "gate_mean": summary.get("mean"),
                    "gate_std_population": None if summary.get("variance") is None else math.sqrt(float(summary["variance"])),
                    "gate_rms": summary.get("rms"),
                    "gate_min": summary.get("min"),
                    "gate_max": summary.get("max"),
                    "gate_p05": summary.get("p05"),
                    "gate_p50": summary.get("p50"),
                    "gate_p95": summary.get("p95"),
                    "gate_quantile_method": summary.get("quantile_method"),
                    "gate_quantile_sample_count": summary.get("quantile_sample_count"),
                    "gate_element_count": summary.get("count"),
                    "abs_deviation_from_1_mean": gate.get("abs_deviation_mean"),
                    "fraction_below_0.05": gate.get("fraction_below_0.05"),
                    "fraction_above_1.95": gate.get("fraction_above_1.95"),
                    "count0_road_slots": (gate.get("count_0") or {}).get("road_slots"),
                    "count_positive_road_slots": (gate.get("count_positive") or {}).get("road_slots"),
                    "count0_gate_mean": ((gate.get("count_0") or {}).get("gate") or {}).get("mean"),
                    "count_positive_gate_mean": ((gate.get("count_positive") or {}).get("gate") or {}).get("mean"),
                    "count0_all_state_mae": (gate.get("count_0") or {}).get("error_mae"),
                    "count_positive_all_state_mae": (gate.get("count_positive") or {}).get("error_mae"),
                    "gate_sigmoid_derivative_mean_all_steps": response.get("gate_sigmoid_derivative_mean"),
                    "note": "Gate elements are 1406 roads x 32 coefficients at the last step. fraction_below/above and mean use every element. Quantiles use the monitor stride cap of 8192 when count exceeds it. count=0 speed is not a congestion measurement. error_mae averages all four states. Sigmoid derivative is σ(z)(1-σ(z)) over all 12 steps; the gate value is 2σ(z), whose derivative w.r.t. z is twice that.",
                })
                for state, group in (gate.get("groups_of_8") or {}).items():
                    activation_rows.append({
                        **base,
                        "module": "embedding.auxiliary_gate",
                        "state_group": state,
                        "time_scope": "last_history_step_8_of_32",
                        **{f"group_{key}": group.get(key) for key in ("mean", "rms", "min", "max", "p05", "p50", "p95", "count", "near_zero_fraction", "quantile_method", "quantile_sample_count")},
                        "note": "Eight gate coefficients aligned with one state branch. A mean near 1 does not imply each of the eight is near 1; use p05/p95.",
                    })
                activation_rows.append({
                    **base,
                    "module": "blocks.0.ffn",
                    "record_type": "swiglu_derivative",
                    "silu_derivative_p50": response.get("silu_derivative_p50"),
                    "fraction_silu_derivative_lt_0.01": response.get("fraction_silu_derivative_lt_0.01"),
                    "time_scope": "all_history_steps_all_roads_ffn_hidden",
                    "note": "Derivative is d(SiLU)/dz = σ(z)(1+z(1-σ(z))) for z=W_gate x. The fraction is derivative < 0.01, not |derivative| < 0.01. One probe window in eval mode. This is not a saturation verdict.",
                })
                projection = probe.get("projection") or {}
                per_state = projection.get("per_state") or {}
                for state in STATES:
                    state_row = per_state.get(state) or {}
                    weight = state_row.get("weight") or {}
                    conservation_rows.append({
                        "period": period, "run_id": run_id, "scope": "mechanism_probe", "split": probe.get("split"),
                        "sampling_seed": probe.get("sampling_seed"), "phase": row.get("phase"),
                        "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                        "probe_id": probe.get("probe_id"), "state": state,
                        "raw_residual_mean_abs": projection.get("raw_residual_mean_abs"),
                        "raw_residual_max_abs": projection.get("raw_residual_max_abs"),
                        "final_residual_mean_abs": projection.get("final_residual_mean_abs"),
                        "final_residual_max_abs": projection.get("final_residual_max_abs"),
                        "final_minus_raw_mae": state_row.get("final_minus_raw_mae"),
                        "error_change_mae": state_row.get("error_change_mae"),
                        "negative_fraction_raw": state_row.get("negative_fraction_raw"),
                        "negative_fraction_final": state_row.get("negative_fraction_final"),
                        "weight_mean": weight.get("mean"), "weight_p05": weight.get("p05"),
                        "weight_p50": weight.get("p50"), "weight_p95": weight.get("p95"),
                        "unit": "vehicle count for residuals and MAE; softmax weight is unitless",
                        "source_file": rel(root / "monitoring" / "mechanisms.jsonl"),
                        "note": "error_change_mae = mean(|final-y| - |raw-y|). Negative means this probe's absolute error fell after projection. Residual is |N_end-N_start-inflow+outflow|. One fixed window, all roads. Not the official test metric.",
                    })
                for kind, block in (("temporal", probe.get("temporal") or {}), ("spatial", probe.get("spatial") or {})):
                    for head in block.get("heads") or []:
                        history = head.get("history_mass_mean") or []
                        attention_rows.append({
                            "period": period, "run_id": run_id, "phase": row.get("phase"),
                            "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                            "probe_id": probe.get("probe_id"), "split": probe.get("split"), "sampling_seed": probe.get("sampling_seed"),
                            "kind": kind, "head": head.get("head"), "query_count": head.get("query_count"),
                            "key_count": block.get("key_count"), "entropy_mean": head.get("entropy_mean"),
                            "normalized_entropy_mean": head.get("normalized_entropy_mean"),
                            "top1_mass_mean": head.get("top1_mass_mean"), "topk_mass_mean": head.get("topk_mass_mean"),
                            "topk": block.get("topk"), "self_weight_mean": head.get("self_weight_mean"),
                            "history_mass_mean": history if kind == "temporal" else None,
                            "uniform_entropy_reference": None if not block.get("key_count") else math.log(int(block["key_count"])),
                            "source_file": rel(root / "monitoring" / "mechanisms.jsonl"),
                            "note": "Temporal keys=12 history steps, queries=16 roads x 12 steps. Spatial keys=1406 global roads, queries=16 roads x 4 selected times. normalized entropy divides by log(key_count). Weights were not stored. Eval mode, no attention dropout.",
                        })
            gradient = row.get("task_gradient") or {}
            losses = gradient.get("task_losses") or {}
            norms = gradient.get("grad_norms") or {}
            for pair in gradient.get("cosines") or []:
                states = pair.get("states") or [None, None]
                cosine_rows.append({
                    "period": period, "run_id": run_id, "phase": row.get("phase"),
                    "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                    "applicable": gradient.get("applicable"), "probe_id": gradient.get("probe_id"),
                    "parameter": gradient.get("parameter"), "state_a": states[0], "state_b": states[1],
                    "cosine": pair.get("cosine"), "loss_a": losses.get(states[0]), "loss_b": losses.get(states[1]),
                    "grad_norm_a": norms.get(states[0]), "grad_norm_b": norms.get(states[1]),
                    "coefficient": gradient.get("coefficient"), "null_cosine_count": gradient.get("null_cosine_count"),
                    "source_file": rel(root / "monitoring" / "mechanisms.jsonl"),
                    "note": "One fixed training probe and only blocks.0.ffn.w_out.weight. Task loss is physical MAE of that state on the final output plus 0.5 times the same MAE on the pre-projection output. A negative cosine is not a multi-task failure by itself.",
                })
            if not gradient.get("cosines"):
                cosine_rows.append({
                    "period": period, "run_id": run_id, "phase": row.get("phase"),
                    "epoch_index": row.get("epoch_index"), "epoch_no": row.get("epoch_no"),
                    "applicable": gradient.get("applicable"), "reason": gradient.get("reason"),
                    "source_file": rel(root / "monitoring" / "mechanisms.jsonl"),
                    "note": "No cosine was stored for this phase.",
                })

        for name in ("test_sampling_metrics.json", "validation_sampling_metrics.json", "test_metrics.json", "validation_metrics.json"):
            payload = load_json(root / name)
            split = "test" if name.startswith("test") else "validation"
            if "per_seed" in payload:
                for seed, metrics in payload["per_seed"].items():
                    conservation_rows.extend(flatten_metrics(period, run_id, split, "per_seed", seed, metrics, rel(root / name)))
                for aggregation in ("mean", "std"):
                    conservation_rows.extend(flatten_metrics(period, run_id, split, aggregation, "42-46", payload[aggregation], rel(root / name)))
            else:
                conservation_rows.extend(flatten_metrics(period, run_id, split, "official_file_top_level", "42-46", payload, rel(root / name)))

        test_sampling = load_json(root / "test_sampling_metrics.json")
        per_seed_inflow = {seed: float(test_sampling["per_seed"][str(seed)]["inflow_mae"]) for seed in EVAL_SEEDS}
        official_mean = float(test_sampling["mean"]["inflow_mae"])
        recomputed = float(np.mean(list(per_seed_inflow.values())))
        qc.append({"check_id": "official_test_inflow_mean", "period": period, "status": "pass" if abs(official_mean - recomputed) < 1e-9 else "fail", "detail": f"file {official_mean} recomputed {recomputed} std {test_sampling['std']['inflow_mae']} ddof {test_sampling.get('std_ddof')}", "source": rel(root / "test_sampling_metrics.json")})

        assoc_dir = root / "monitoring" / "associations"
        for split in ("validation", "test"):
            for seed in EVAL_SEEDS:
                path = assoc_dir / f"{split}_seed_{seed}.json"
                payload = load_json(path)
                coverage_payload = payload.get("coverage") or {}
                matched = coverage_payload.get("matched_windows")
                expected = coverage_payload.get("expected_windows")
                qc.append({"check_id": "association_coverage", "period": period, "status": "pass" if matched == expected and not coverage_payload.get("partial") else "fail", "detail": json.dumps(coverage_payload), "source": rel(path)})
                official = test_sampling if split == "test" else load_json(root / "validation_sampling_metrics.json")
                official_value = float(official["per_seed"][str(seed)]["inflow_mae"])
                for table_name, table in payload["tables"].items():
                    if table_name == "by_date":
                        reconstructed, slots = weighted_inflow(table)
                        delta = None if reconstructed is None else reconstructed - official_value
                        qc.append({"check_id": "association_matches_official_inflow", "period": period, "status": "pass" if delta is not None and abs(delta) < 1e-4 else "fail", "detail": f"{split} seed {seed} weighted {reconstructed} official {official_value} delta {delta} road_slots {slots}", "source": rel(path)})
                    for key, bucket in table.items():
                        full_sink.add(bucket_row(
                            period, run_id, split, "per_seed", "per_seed_road_slots", seed, table_name, key, bucket, rel(path),
                            "Full official predictions. Gate statistics are absent from this archive.",
                        ))
            full = load_json(assoc_dir / f"{split}_full.json")
            for table_name, rows in full["tables"].items():
                for bucket in rows:
                    full_sink.add(bucket_row(
                        period, run_id, split, "unweighted_mean_of_seeds", bucket.get("aggregation"), "42-46",
                        table_name, str(bucket.get("key")), bucket, rel(assoc_dir / f"{split}_full.json"),
                        "Unweighted mean of the five seed metrics. road_slot_count_sum adds seeds and is not the MAE weight.",
                    ))
        replay = load_json(assoc_dir / "probe_replay.json")
        for split in ("validation", "test"):
            block = replay[split]
            for table_name, table in block["tables"].items():
                for key, bucket in table.items():
                    probe_sink.add(bucket_row(
                        period, run_id, split, "fixed_probe_replay", "probe_windows_only", 42, table_name, key, bucket,
                        rel(assoc_dir / "probe_replay.json"),
                        "Best-checkpoint replay of 4 fixed windows on sampling seed 42. gate_mean averages, within the bucket, each road's mean over 32 gate coefficients. It is not the full-prediction gate.",
                        probe_count=block.get("probe_count"),
                    ))

        channel_dir = root / "monitoring" / "channels"
        present = sorted(path.name for path in channel_dir.glob("epoch_*.npz"))
        qc.append({"check_id": "channel_files", "period": period, "status": "pass" if present == expected_channel_names() else "fail", "detail": f"n={len(present)}", "source": rel(channel_dir)})
        for path in sorted(channel_dir.glob("epoch_*.npz")):
            arrays, bad, names = npz_nonfinite(path)
            if bad:
                qc.append({"check_id": "npz_nonfinite", "period": period, "status": "fail", "detail": f"{path.name} bad={bad} names={names}", "source": rel(path)})
            summary_part, value_part, notes = channel_rows(period, run_id, path)
            channel_summary.extend(summary_part)
            for item in value_part:
                value_sink.add(item)
            for note in notes:
                qc.append({"check_id": "gradrms_alias", "period": period, "status": "fail", "detail": note, "source": rel(path)})

        monitored_files = [
            root / "resolved_config.json", root / "run_metadata.json", root / "best_checkpoint.pt", root / "last_checkpoint.pt",
            root / "test_sampling_metrics.json", root / "validation_sampling_metrics.json", root / "test_metrics.json",
            root / "validation_metrics.json", root / "training_history.json",
            root / "monitoring" / "summary.json", root / "monitoring" / "health.jsonl", root / "monitoring" / "module_stats.jsonl",
            root / "monitoring" / "mechanisms.jsonl", root / "monitoring" / "associations" / "summary.json",
            root / "monitoring" / "associations" / "probe_replay.json",
        ]
        for seed in EVAL_SEEDS:
            for split in ("validation", "test"):
                monitored_files.append(root / "monitoring" / "associations" / f"{split}_seed_{seed}.json")
                monitored_files.append(root / "monitoring" / "associations" / f"{split}_full.json")
                monitored_files.append(root / "predictions" / f"seed_{seed}" / f"{split}.npz")
        monitored_files.extend(channel_dir / name for name in expected_channel_names())
        probes = manifest.get("probes") or {}
        for path in monitored_files:
            extra = {}
            if path.name == "health.jsonl":
                extra = {**epoch_span(health), "record_count": len(health), "parse_status": "parsed", "modules": "", "anomaly_notes": health_errors}
            elif path.name == "module_stats.jsonl":
                extra = {**epoch_span(modules), "record_count": len(modules), "parse_status": "parsed", "modules": sorted({row.get("module") for row in modules}), "parameters": sorted({row.get("parameter") for row in modules if row.get("parameter")})}
            elif path.name == "mechanisms.jsonl":
                extra = {**epoch_span([row for row in mechanisms if row.get("epoch_index") is not None]), "record_count": len(mechanisms), "parse_status": "parsed", "phases": phases, "probe_count": len(probes.get("train") or []) + len(probes.get("validation") or [])}
            elif path.suffix == ".json" and path.is_file() and "associations" in path.parts and path.name.endswith(".json") and "seed_" in path.name:
                payload = load_json(path)
                extra = {"parse_status": "parsed", "record_count": sum(len(table) for table in payload.get("tables", {}).values()), "sampling_seeds": payload.get("sampling_seed"), "matched_windows": (payload.get("coverage") or {}).get("matched_windows"), "expected_windows": (payload.get("coverage") or {}).get("expected_windows")}
            elif path.suffix == ".npz" and path.is_file() and path.parent.name == "predictions":
                extra = {"parse_status": "existence_and_size_only", "note": "prediction tensors were not reloaded; association coverage is the completeness check"}
            elif path.is_file():
                extra = {"parse_status": "parsed_elsewhere_or_metadata"}
            coverage.append(coverage_row(period, run_id, path, **extra))
        coverage.append(coverage_row(
            period, run_id, root / "monitoring" / "manifest.json", parse_status="parsed",
            probe_count=len(probes.get("train") or []) + len(probes.get("validation") or []),
            sampling_seeds=manifest.get("evaluation_sampling_seeds"), modules=manifest.get("modules_tracked"),
            note=f"query_roads={len(manifest.get('query_roads') or [])}; validation probes use seed {manifest.get('validation_probe_sampling_seed')}",
        ))

        input_rows = scan_inputs(period, run_id, config, qc)
        headlines["runs"][period] = {
            "identity": identity,
            "test_inflow_mean": official_mean,
            "test_inflow_std_ddof1": float(test_sampling["std"]["inflow_mae"]),
            "test_inflow_per_seed": per_seed_inflow,
            "test_state_mae": {name: float(test_sampling["mean"][f"{name}_mae"]) for name in STATES},
            "test_conservation_mae": float(test_sampling["mean"]["conservation_mae"]),
            "test_raw_conservation_mae": float(test_sampling["mean"]["raw_conservation_mae"]),
            "test_projection_correction_mae": float(test_sampling["mean"]["projection_correction_mae"]),
            "test_negative_fraction": float(test_sampling["mean"]["negative_fraction"]),
            "test_raw_negative_fraction": float(test_sampling["mean"]["raw_negative_fraction"]),
            "input_rows": len(input_rows),
        }
        # Keep input rows only through the returned list by attaching temporarily.
        headlines["runs"][period]["_input_rows"] = input_rows

        evidence.append({
            "topic": "official_test", "variable": "inflow_mae_unweighted_mean", "value": official_mean,
            "period": period, "epoch_index": identity["best_epoch_index"], "epoch_no": identity["best_epoch_no"],
            "split": "test", "sampling_seed": "42-46", "source_file": rel(root / "test_sampling_metrics.json"),
            "sample_count": metadata.get("sample_counts", {}).get("test"), "full_population": True,
            "quality_flag": "official_ddof1_std_stored_separately", "unit": "vehicle count",
            "note": f"per-seed values {per_seed_inflow}; std {test_sampling['std']['inflow_mae']}",
        })

    full_sink.close()
    probe_sink.close()
    value_sink.close()

    input_rows: list[dict[str, Any]] = []
    for period, _run_id in RUNS:
        input_rows.extend(headlines["runs"].get(period, {}).pop("_input_rows", []))

    # Derived module comparison without calling a small gradient a vanished gradient.
    derived_modules = []
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for row in parameter_rows:
        grouped.setdefault((row["period"], row["epoch_index"], row["module"]), []).append(row)
    for (period, epoch_index, module), rows in sorted(grouped.items(), key=lambda item: (item[0][0], int(item[0][1]), item[0][2])):
        grads = [float(row["grad_rms_preclip_sampled"]) for row in rows if row.get("grad_rms_preclip_sampled") not in (None, "")]
        updates = [float(row["relative_update_sampled"]) for row in rows if row.get("relative_update_sampled") not in (None, "")]
        derived_modules.append({
            "period": period, "run_id": rows[0]["run_id"], "epoch_index": epoch_index, "epoch_no": rows[0]["epoch_no"],
            "module": module, "parameter_count": len(rows),
            "median_sampled_grad_rms": float(np.median(grads)) if grads else None,
            "max_sampled_grad_rms": float(np.max(grads)) if grads else None,
            "median_relative_update": float(np.median(updates)) if updates else None,
            "max_relative_update": float(np.max(updates)) if updates else None,
            "grad_all_zero_parameter_count": sum(bool(row["grad_all_zero_on_observed"]) for row in rows),
            "grad_missing_count": sum(bool(row["grad_missing"]) for row in rows),
            "sampled_only": True,
            "source": "derived_from_parameter_dynamics",
            "note": "Medians treat each parameter record equally. Node and adaptive rows are road samples. This does not establish gradient vanishing.",
        })
    module_rows.extend(derived_modules)

    write_csv(OUT / "tensor_flow_schema.csv", tensor_schema_rows(), list(tensor_schema_rows()[0].keys()))
    coverage_fields = [
        "period", "run_id", "path", "exists", "bytes", "parse_status", "record_count",
        "epoch_index_min", "epoch_index_max", "epoch_no_min", "epoch_no_max", "n_epoch_index",
        "modules", "parameters", "phases", "probe_count", "sampling_seeds", "matched_windows",
        "expected_windows", "anomaly_notes", "note",
    ]
    write_csv(OUT / "coverage_audit.csv", coverage, coverage_fields)
    input_fields = sorted({key for row in input_rows for key in row})
    preferred = ["period", "run_id", "split", "sampling_seed", "scope", "channel", "representation", "unit", "n", "n_windows", "mean", "std_population", "rms", "min", "max", "p05", "p50", "p95", "zero_fraction", "abs_gt_3_fraction", "abs_gt_5_fraction", "abs_gt_10_fraction", "quantile_method", "scaler_mean", "scaler_std", "note"]
    write_csv(OUT / "input_scale_audit.csv", input_rows, preferred + [key for key in input_fields if key not in preferred])
    write_csv(OUT / "gradient_health.csv", health_rows, list(health_rows[0].keys()) if health_rows else ["period"])
    write_csv(OUT / "parameter_dynamics.csv", parameter_rows, list(parameter_rows[0].keys()) if parameter_rows else ["period"])
    module_fields = sorted({key for row in module_rows for key in row})
    write_csv(OUT / "module_dynamics.csv", module_rows, module_fields)
    write_csv(OUT / "channel_variance_summary.csv", channel_summary, list(channel_summary[0].keys()) if channel_summary else ["period"])
    activation_fields = sorted({key for row in activation_rows for key in row})
    write_csv(OUT / "activation_and_gate_diagnostics.csv", activation_rows, activation_fields)
    attention_fields = sorted({key for row in attention_rows for key in row})
    write_csv(OUT / "attention_diagnostics.csv", attention_rows, attention_fields)
    cosine_fields = sorted({key for row in cosine_rows for key in row})
    write_csv(OUT / "task_gradient_cosines.csv", cosine_rows, cosine_fields)
    conservation_fields = sorted({key for row in conservation_rows for key in row})
    write_csv(OUT / "conservation_projection_diagnostics.csv", conservation_rows, conservation_fields)
    write_csv(OUT / "qc_checks.csv", qc, ["check_id", "period", "status", "detail", "source"])
    (OUT / "run_identity.json").write_text(json.dumps(identities, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Headlines that the report quotes. Computed from the exported rows.
    report_numbers = []
    for period, _run_id in RUNS:
        block = headlines["runs"][period]
        health = [row for row in health_rows if row["period"] == period]
        epoch0 = next(row for row in health if int(row["epoch_index"]) == 0)
        epoch99 = next(row for row in health if int(row["epoch_index"]) == 99)
        over = [float(row["grad_norm_over_clip_fraction"]) for row in health]
        block["grad_epoch0"] = {key: epoch0[key] for key in ("grad_norm_mean", "grad_norm_max", "grad_norm_over_clip_fraction", "learning_rate", "optimizer_steps_skipped", "train_loss")}
        block["grad_epoch99"] = {key: epoch99[key] for key in ("grad_norm_mean", "grad_norm_max", "grad_norm_over_clip_fraction", "learning_rate", "optimizer_steps_skipped", "train_loss")}
        block["epochs_over_clip_fraction_gt_0.99"] = int(sum(value > 0.99 for value in over))
        block["epochs_over_clip_fraction_eq_0"] = int(sum(value == 0 for value in over))
        gates = [row for row in activation_rows if row["period"] == period and row.get("module") == "embedding.auxiliary_gate" and row.get("state_group") in (None, "") and row.get("record_type") == "mechanism_probe"]
        block["gate_by_phase"] = {}
        for phase in ("init", "epoch", "best"):
            chosen = [row for row in gates if row.get("phase") == phase and (phase != "epoch" or int(row["epoch_index"]) in MECHANISM_EPOCHS)]
            # keep each epoch
        for row in gates:
            label = row["phase"] if row["phase"] != "epoch" else f"epoch_no_{row['epoch_no']}"
            block["gate_by_phase"].setdefault(label, [])
            block["gate_by_phase"][label].append({
                "probe_id": row.get("probe_id"), "split": row.get("split"),
                "mean": row.get("gate_mean"), "p05": row.get("gate_p05"), "p50": row.get("gate_p50"), "p95": row.get("gate_p95"),
                "abs_deviation_from_1_mean": row.get("abs_deviation_from_1_mean"),
                "fraction_below_0.05": row.get("fraction_below_0.05"),
                "fraction_above_1.95": row.get("fraction_above_1.95"),
                "sigmoid_derivative_mean": row.get("gate_sigmoid_derivative_mean_all_steps"),
                "count0_gate_mean": row.get("count0_gate_mean"),
                "count_positive_gate_mean": row.get("count_positive_gate_mean"),
            })
        report_numbers.append(period)
    (OUT / "headline_numbers.json").write_text(json.dumps(headlines, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Evidence index: official metrics, identity, and pointers to tables.
    for path in sorted(OUT.iterdir()):
        if path.suffix not in {".csv", ".json", ".md"} and path.name != "checksums.csv":
            continue
        if path.name == "checksums.csv":
            continue
        evidence.append({
            "topic": "artifact", "variable": path.name, "value": path.stat().st_size,
            "period": "all", "epoch_index": "", "epoch_no": "", "split": "", "sampling_seed": "",
            "source_file": path.name, "sample_count": "", "full_population": "",
            "quality_flag": "generated_by_extract_level4.py", "unit": "bytes", "note": "see data_dictionary.md",
        })
    write_csv(OUT / "evidence_index.csv", evidence, [
        "topic", "variable", "value", "period", "epoch_index", "epoch_no", "split", "sampling_seed",
        "source_file", "sample_count", "full_population", "quality_flag", "unit", "note",
    ])
    checksum_rows = []
    for path in sorted(OUT.iterdir()):
        if not path.is_file() or path.name == "checksums.csv":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
    write_csv(OUT / "checksums.csv", checksum_rows, ["file", "bytes", "sha256"])
    failed = [row for row in qc if row["status"] != "pass"]
    from experiment_delivery import deliver_package
    deliver_package(OUT, OUT.parents[1].name, reports=[], scope=f"诊断已生成，QC 不通过项 {len(failed)}，待分析")
    print(json.dumps({"qc_fail": len(failed), "qc_pass": len(qc) - len(failed), "output": str(OUT)}, ensure_ascii=False, indent=2))
    for row in failed[:30]:
        print("FAIL", row["check_id"], row["period"], row["detail"][:300])
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
