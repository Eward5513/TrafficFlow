"""Graded training monitor for one MSTT run.

Level 0 does not create files, hooks, parameter copies, or probes. Higher
levels accumulate. Records stay under ``<run_dir>/monitoring/`` and are not
part of the model ``state_dict`` or the checkpoint-selection rule.

``pred_raw`` in the official prediction NPZ is the final prediction in
physical units. The head output before projection, also in physical units,
is ``raw_pred_physical``. Inside ``forward_with_aux``, ``raw_pred`` and
``final_pred`` are still normalized.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from MSTT import CODE_VERSION
from MSTT.config import STATE_CHANNELS
from MSTT.data.dataset import time_features
from MSTT.data.input_normalization import (
    FIXED_DIVISOR_MODE,
    MIXED_MODE,
    assert_mixed_differs_from_stored_zscore,
    load_probe_window,
    stored_zscore_diff,
)
from MSTT.model.auxiliary_gate import AuxiliaryStateGate, IndependentAuxiliaryStateGate
from MSTT.model.conservation import conservation_residual
from MSTT.update_monitor import (
    DEFAULT_MAX_WINDOWS,
    DEFAULT_SAMPLE_INTERVAL,
    LAG_FIELDS,
    LAG_GROUP_FIELDS,
    MOMENT_LAG_GROUPS_CSV,
    MOMENT_LAGS_CSV,
    MOMENT_LAGS_JSONL,
    SEGMENT_FIELDS,
    UPDATE_MODULE_FIELDS,
    UPDATE_MODULES_CSV,
    UPDATE_SAMPLE_FIELDS,
    UPDATE_SAMPLES_CSV,
    UPDATE_SAMPLES_JSONL,
    UPDATE_SEGMENTS_CSV,
    UpdateTracker,
    clone_named_grads,
    lag_group_rows,
    rules_record,
    segment_rows,
    unfinished_windows,
)
from reimplementation.common.utils.atomic_io import atomic_write_json, atomic_write_npz, atomic_write_text

QUANTILE_CAP = 8192
NEAR_ZERO = 1e-3
UPDATE_EPS = 1e-12
GATE_LOW = 0.05
GATE_HIGH = 1.95
TOPK = 3
QUERY_ROADS = 16
QUERY_TIMES = (0, 3, 7, 11)
VAL_PROBE_SEED = 42
SPEED_EDGES = (20.0, 40.0, 60.0)
SILU_DERIVATIVE_NOTE = (
    "SiLU derivative statistics describe this probe only. "
    "A small derivative is not a verdict that the unit never trained."
)
SIGMOID_NOTE = (
    "Gate values are g=2*sigmoid(logit). A mean near 1 can still hide mass near 0 and 2. "
    "count=0 speed is a fill, not a congestion measurement."
)


def _py(value: Any) -> Any:
    if torch.is_tensor(value):
        if int(value.numel()) > 64:
            return {"tensor_shape": [int(item) for item in value.shape], "omitted": True}
        return _py(value.detach().float().cpu().tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.ndarray):
        return [_py(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _py(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(item) for item in value]
    return value


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    line = json.dumps(_py(record), ensure_ascii=False, sort_keys=True) + "\n"
    from MSTT import afr_runtime
    stack_root = os.getenv("MSTT_STACK_MONITOR_ROOT")
    if afr_runtime.direct() or (stack_root and path.is_relative_to(stack_root)):
        afr_runtime.append(path, line)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _jsonl_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """One logical record. Weight and bias of the same module stay distinct.

    Batch ledgers also keep every step. A lag row keeps its anchor and lag, so
    truncating an epoch does not collapse that epoch to one line.
    """
    key = (
        row.get("run_id"),
        row.get("kind"),
        row.get("epoch_index"),
        row.get("phase"),
        row.get("source"),
        row.get("module"),
        row.get("parameter"),
        row.get("probe_id") if "probe_id" in row else None,
    )
    kind = row.get("kind")
    if kind == "ffn_capacity":
        # Shared rows leave branch empty. Parallel rows keep flow and stock apart.
        key = key + (row.get("branch"), row.get("block"))
    if kind in {"train_step", "update_sample"}:
        key = key + (row.get("step_index"),)
    if kind in {"moment_lag", "window_status"}:
        key = key + (row.get("anchor_id"), row.get("lag"), row.get("status"), row.get("step_index"))
    return key


def _write_monitor_csv(path: Path, rows: list[Mapping[str, Any]], fields: tuple[str, ...]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fields), lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})
    atomic_write_text(path, buffer.getvalue())


def _segments_from_records(
    samples: list[Mapping[str, Any]],
    steps: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, list]] = {}
    for row in steps:
        epoch = int(row["epoch_index"])
        grouped.setdefault(epoch, {"light": [], "samples": []})["light"].append(
            {
                "step_index": int(row["step_index"]),
                "batch_no": int(row["step_index"]) + 1,
                "clip_triggered": bool(row.get("clip_triggered")),
                "learning_rate": row.get("learning_rate"),
            }
        )
    for row in samples:
        epoch = int(row["epoch_index"])
        grouped.setdefault(epoch, {"light": [], "samples": []})["samples"].append(row)
    output: list[dict[str, Any]] = []
    for epoch, bucket in sorted(grouped.items()):
        planned = 0
        if bucket["samples"]:
            planned = int(bucket["samples"][0].get("batches_in_epoch") or 0)
        if planned <= 0 and bucket["light"]:
            planned = max(int(item["batch_no"]) for item in bucket["light"])
        output.extend(
            segment_rows(
                bucket["samples"],
                bucket["light"],
                planned_batches=planned,
                observed_batches=len(bucket["light"]),
                epoch_index=epoch,
            )
        )
    return output


def _truncate_jsonl(path: Path, committed_epoch: int) -> int:
    """Drop an interrupted epoch, a torn final line, and duplicate logical records.

    ``committed_epoch`` is kept. A half-written trailing JSON line is discarded.
    """
    if not path.is_file():
        return 0
    kept: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    removed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            removed += 1
            continue
        if not isinstance(row, dict):
            removed += 1
            continue
        epoch = row.get("epoch_index")
        if epoch is not None and int(epoch) > int(committed_epoch):
            removed += 1
            continue
        key = _jsonl_key(row)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        kept.append(row)
    payload = "".join(json.dumps(_py(row), ensure_ascii=False, sort_keys=True) + "\n" for row in kept)
    atomic_write_text(path, payload)
    return removed


def gate_vector_stats(values: np.ndarray) -> tuple[float, float]:
    """Per-vector mean and mean absolute deviation from 1, before any road-slot average."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return float("nan"), float("nan")
    return float(flat.mean()), float(np.abs(flat - 1.0).mean())


def _tensor_summary(values: torch.Tensor, *, cap: int = QUANTILE_CAP) -> dict[str, Any]:
    flat = values.detach().float().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    count = int(finite.numel())
    if count == 0:
        return {"count": 0, "nonfinite_count": int(flat.numel()), "missing": True}
    if count > cap:
        stride = (count + cap - 1) // cap
        sample = finite[::stride][:cap]
        method = "deterministic_stride"
    else:
        sample = finite
        method = "full"
    quantiles = torch.quantile(
        sample.float().cpu(),
        torch.tensor([0.05, 0.5, 0.95], dtype=torch.float32),
    )
    return {
        "count": count,
        "nonfinite_count": int(flat.numel()) - count,
        "missing": False,
        "mean": float(finite.mean()),
        "variance": float(finite.var(unbiased=False)),
        "rms": float(finite.square().mean().sqrt()),
        "near_zero_fraction": float((finite.abs() < NEAR_ZERO).float().mean()),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "p05": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "quantile_sample_count": int(sample.numel()),
        "quantile_sample_cap": int(cap),
        "quantile_method": method,
        "near_zero_threshold": NEAR_ZERO,
    }


def _channel_variance(values: torch.Tensor) -> np.ndarray | None:
    if values.ndim < 1 or int(values.shape[-1]) > 256 or int(values.shape[-1]) < 1:
        return None
    flat = values.detach().float().reshape(-1, int(values.shape[-1]))
    if int(flat.shape[0]) < 1:
        return None
    return flat.var(dim=0, unbiased=False).cpu().numpy().astype(np.float32)


def _read_node_ids(path: Path) -> list[str]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames and "edge_id" in reader.fieldnames:
            return [str(row["edge_id"]) for row in reader]
        handle.seek(0)
        rows = list(csv.reader(handle))
    if not rows:
        return []
    start = 1 if rows[0] and not rows[0][0].isdigit() else 0
    return [str(row[0]) for row in rows[start:] if row]


def _day_spans(window_root: Path, rate: str, split: str, kind: str) -> list[dict[str, Any]]:
    manifest_path = Path(window_root) / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spans = []
    offset = 0
    for day in manifest[split]:
        path = Path(window_root) / rate / split / str(day) / f"{kind}.npz"
        with np.load(path, mmap_mode="r") as payload:
            count = int(payload["y"].shape[0]) if "y" in payload.files else int(payload["x"].shape[0])
            slots = np.asarray(payload["target_slot"], dtype=np.int64)
            starts = np.asarray(payload["window_start_slot"], dtype=np.int64)
            weekdays = np.asarray(payload["day_index"], dtype=np.int64)
        if count != int(slots.shape[0]):
            raise RuntimeError(f"{path} target_slot length {slots.shape[0]} != windows {count}")
        spans.append(
            {
                "date": str(day),
                "start": offset,
                "count": count,
                "target_slot": slots,
                "window_start_slot": starts,
                "day_index": weekdays,
            }
        )
        offset += count
    return spans


def _choose_probes(spans: list[dict[str, Any]], size: int, *, split: str, sampling_seed: int) -> list[dict[str, Any]]:
    """Pick windows near evenly spaced times of day. Ties keep the earlier sample."""
    if size < 1:
        return []
    candidates = []
    for band in range(size):
        center = int((band + 0.5) * (spans[0].get("slots", 288) if spans else 288) / size)
        for span in spans:
            slots = span["target_slot"]
            if slots.size == 0:
                continue
            distance = np.abs(slots - center)
            local = int(np.argmin(distance))
            sample_index = int(span["start"] + local)
            candidates.append(
                (
                    int(distance[local]),
                    sample_index,
                    {
                        "split": split,
                        "sampling_seed": int(sampling_seed),
                        "date": span["date"],
                        "local_index": local,
                        "sample_index": sample_index,
                        "target_slot": int(slots[local]),
                        "window_start_slot": int(span["window_start_slot"][local]),
                        "day_index": int(span["day_index"][local]),
                        "band": int(band),
                        "band_center_slot": center,
                    },
                )
            )
    chosen: list[dict[str, Any]] = []
    used: set[int] = set()
    for band in range(size):
        pool = [item for item in candidates if item[2]["band"] == band and item[1] not in used]
        if not pool:
            continue
        pool.sort()
        meta = dict(pool[0][2])
        meta["probe_id"] = f"{split}-seed{sampling_seed}-{len(chosen)}"
        used.add(int(meta["sample_index"]))
        chosen.append(meta)
    return chosen


def _embedding_part_report(model: nn.Module, hidden: torch.Tensor) -> dict[str, Any]:
    """Norms of the concatenated pieces that enter temporal attention."""
    summary = model.embedding_summary()
    order = list(summary.get("concat_order") or [])
    widths = dict(summary.get("concat_widths") or {})
    if not order or sum(int(widths[name]) for name in order) != int(hidden.shape[-1]):
        return {"applicable": False, "reason": "embedding concat widths do not match the attention input"}
    start = 0
    parts = {}
    for name in order:
        width = int(widths[name])
        parts[name] = _tensor_summary(hidden[..., start:start + width])
        parts[name]["width"] = width
        start += width
    return {"applicable": True, "order": order, "parts": parts}


def _statistics_gradient_report(names: list[str], per_task: list[list[torch.Tensor | None]]) -> dict[str, Any]:
    """Cosines of the four state losses on each statistics MLP. Absent when the module is off."""
    if not names:
        return {"applicable": False, "reason": "inflow statistics embedding is disabled"}
    groups = {"inflow_statistics.daily_mlp": [], "inflow_statistics.hourly_mlp": []}
    for name in names:
        if name.startswith("inflow_statistics.daily_mlp"):
            groups["inflow_statistics.daily_mlp"].append(name)
        elif name.startswith("inflow_statistics.hourly_mlp"):
            groups["inflow_statistics.hourly_mlp"].append(name)
    name_index = {name: index for index, name in enumerate(names)}
    report = {"applicable": True}
    for group, group_names in groups.items():
        vectors = []
        for task in range(4):
            pieces = []
            missing = False
            for name in group_names:
                grad = per_task[task][name_index[name]]
                if grad is None:
                    missing = True
                    break
                pieces.append(grad)
            if missing or not pieces:
                vectors.append(None)
            else:
                vectors.append(torch.cat(pieces))
        norms = [None if vector is None else float(vector.norm()) for vector in vectors]
        rms = [
            None if vector is None or int(vector.numel()) == 0 else float(vector.square().mean().sqrt())
            for vector in vectors
        ]
        pairs = []
        for left in range(4):
            for right in range(left + 1, 4):
                first, second = vectors[left], vectors[right]
                if first is None or second is None or float(first.norm()) == 0.0 or float(second.norm()) == 0.0:
                    cosine = None
                else:
                    cosine = float(torch.dot(first, second) / (first.norm() * second.norm()))
                pairs.append({"states": [STATE_CHANNELS[left], STATE_CHANNELS[right]], "cosine": cosine})
        report[group] = {"grad_norms": {STATE_CHANNELS[index]: norms[index] for index in range(4)}, "grad_rms": {STATE_CHANNELS[index]: rms[index] for index in range(4)}, "cosines": pairs}
    return report


def _logical_module(name: str) -> str:
    prefixes = (
        "blocks.0.ffn.router",
        "router", "blocks.0.ffn.shared", "head.linears.0", "head.linears.1",
        "embedding.value_experts.experts.0",
        "embedding.value_experts.experts.1",
        "embedding.value_experts.experts.2",
        "embedding.value_experts.experts.3",
        "embedding.value_experts",
        "embedding.value_mlps.0",
        "embedding.value_mlps.1",
        "embedding.value_mlps.2",
        "embedding.value_mlps.3",
        "embedding.auxiliary_gate",
        "embedding.value_projection",
        "embedding.node_embedding",
        "embedding.week_embedding",
        "embedding.tod_embedding",
        "embedding.dow_embedding",
        "inflow_statistics.daily_mlp",
        "inflow_statistics.hourly_mlp",
        "adaptive",
        "blocks.0.temporal",
        "blocks.0.spatial",
        "blocks.0.ffn.experts.0",
        "blocks.0.ffn.experts.1",
        "blocks.0.ffn.experts.2",
        "blocks.0.ffn.experts.3",
        "blocks.0.ffn",
        "blocks.1.temporal",
        "blocks.1.spatial",
        "blocks.1.ffn.experts.0",
        "blocks.1.ffn.experts.1",
        "blocks.1.ffn.experts.2",
        "blocks.1.ffn.experts.3",
        "blocks.1.ffn",
        "head.expert_proj.experts.0",
        "head.expert_proj.experts.1",
        "head.expert_proj.experts.2",
        "head.expert_proj.experts.3",
        "head.expert_proj",
        "stock_head",
        "head",
        "projection",
        "io_gate",
    )
    for prefix in prefixes:
        if name == prefix or name.startswith(prefix + "."):
            return prefix
    return name.split(".", 1)[0]


def _parameter_plan(model: nn.Module, road_index: list[int]) -> list[dict[str, Any]]:
    plan = []
    generator = np.random.Generator(np.random.PCG64(42))
    for name, param in model.named_parameters():
        spec: dict[str, Any] = {
            "name": name,
            "module": _logical_module(name),
            "shape": [int(item) for item in param.shape],
            "numel": int(param.numel()),
        }
        rows = [int(item) for item in road_index]
        if name.endswith("node_embedding.weight") and param.ndim == 2:
            spec["index_kind"] = "rows"
            spec["rows"] = rows
            spec["row_axis"] = 0
        elif name.endswith("adaptive_embedding") and param.ndim == 3:
            spec["index_kind"] = "rows"
            spec["rows"] = rows
            spec["row_axis"] = 1
        elif int(param.numel()) > 65536:
            count = min(4096, int(param.numel()))
            chosen = np.sort(generator.choice(int(param.numel()), size=count, replace=False))
            spec["index_kind"] = "flat"
            spec["flat_index"] = [int(item) for item in chosen.tolist()]
        else:
            spec["index_kind"] = "full"
        plan.append(spec)
    return plan


def _gather(param: torch.Tensor, spec: Mapping[str, Any]) -> torch.Tensor:
    data = param.detach()
    kind = spec["index_kind"]
    if kind == "rows":
        rows = torch.as_tensor(spec["rows"], device=data.device, dtype=torch.long)
        data = data.index_select(int(spec["row_axis"]), rows)
    elif kind == "flat":
        index = torch.as_tensor(spec["flat_index"], device=data.device, dtype=torch.long)
        data = data.reshape(-1).index_select(0, index)
    return data.float().reshape(-1).cpu().clone()


def _rms(values: torch.Tensor) -> float:
    if int(values.numel()) == 0:
        return 0.0
    return float(values.float().square().mean().sqrt())


def _l2(values: torch.Tensor) -> float:
    if int(values.numel()) == 0:
        return 0.0
    return float(values.float().norm())


def _attention_distribution(weights: torch.Tensor) -> dict[str, Any]:
    """``weights`` [query, head, key], already softmaxed on the key axis.

    Each head keeps its own entropy and mass. The cross-head fields are the
    query-weighted means of those head values.
    """
    probs = weights.float()
    entropy = -(probs.clamp_min(1e-12).log() * probs).sum(dim=-1)
    key_count = int(probs.shape[-1])
    normalizer = math.log(key_count) if key_count > 1 else 1.0
    top = torch.topk(probs, k=min(TOPK, key_count), dim=-1).values
    query_count = int(probs.shape[0])
    heads = []
    for head in range(int(probs.shape[1])):
        heads.append(
            {
                "head": head,
                "query_count": query_count,
                "entropy_mean": float(entropy[:, head].mean()) if query_count else None,
                "normalized_entropy_mean": float((entropy[:, head] / normalizer).mean()) if query_count else None,
                "top1_mass_mean": float(top[:, head, 0].mean()) if query_count else None,
                "topk_mass_mean": float(top[:, head].sum(dim=-1).mean()) if query_count else None,
            }
        )

    def weighted(key: str) -> float | None:
        if query_count == 0 or not heads:
            return None
        total = sum(int(item["query_count"]) for item in heads)
        return float(sum(float(item[key]) * int(item["query_count"]) for item in heads) / total)

    return {
        "query_count": query_count,
        "head_count": len(heads),
        "key_count": key_count,
        "heads": heads,
        "entropy_mean": weighted("entropy_mean"),
        "normalized_entropy_mean": weighted("normalized_entropy_mean"),
        "top1_mass_mean": weighted("top1_mass_mean"),
        "topk_mass_mean": weighted("topk_mass_mean"),
        "topk": int(min(TOPK, key_count)),
    }


def _combine_head_stats(parts: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Query-weighted mean of per-head stats across chunks."""
    if not parts:
        return []
    combined = []
    for head in range(len(parts[0]["heads"])):
        weight = sum(int(part["heads"][head]["query_count"]) for part in parts)
        row = {"head": head, "query_count": weight}
        for key in ("entropy_mean", "normalized_entropy_mean", "top1_mass_mean", "topk_mass_mean"):
            if weight == 0:
                row[key] = None
            else:
                row[key] = float(
                    sum(float(part["heads"][head][key]) * int(part["heads"][head]["query_count"]) for part in parts) / weight
                )
        combined.append(row)
    return combined


def _temporal_attention(module, hidden: torch.Tensor, roads: list[int]) -> dict[str, Any] | None:
    if not hasattr(module, "qkv"):
        return None
    batch, steps, nodes, _width = hidden.shape
    roads_t = [int(item) for item in roads if 0 <= int(item) < nodes]
    if batch != 1 or not roads_t:
        return {"applicable": False, "reason": "temporal attention probe needs one window and a road index"}
    seq = hidden.permute(0, 2, 1, 3).reshape(batch * nodes, steps, hidden.shape[-1])
    projected = module.qkv(seq).view(batch * nodes, steps, 3, module.num_heads, module.head_dim)
    q, k, _v = projected.permute(2, 0, 3, 1, 4)[:3]
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    if module.rope is not None:
        q, k = module.rope(q, k)
    index = torch.as_tensor(roads_t, device=hidden.device, dtype=torch.long)
    q = q.index_select(0, index)
    k = k.index_select(0, index)
    scale = 1.0 / math.sqrt(int(module.head_dim))
    scores = torch.einsum("rhqd,rhkd->rhqk", q, k) * scale
    weights = torch.softmax(scores.float(), dim=-1)
    flat = weights.permute(0, 2, 1, 3).reshape(-1, module.num_heads, steps)
    stats = _attention_distribution(flat)
    diagonal = weights[:, :, torch.arange(steps, device=weights.device), torch.arange(steps, device=weights.device)]
    history = weights.mean(dim=(0, 2))
    self_by_head = []
    for head in range(int(module.num_heads)):
        self_by_head.append(
            {
                "head": head,
                "query_count": int(diagonal[:, head].numel()),
                "self_weight_mean": float(diagonal[:, head].mean()),
                "history_mass_mean": [float(item) for item in history[head].detach().cpu().tolist()],
            }
        )
        stats["heads"][head]["self_weight_mean"] = self_by_head[-1]["self_weight_mean"]
        stats["heads"][head]["history_mass_mean"] = self_by_head[-1]["history_mass_mean"]
    query_weight = sum(item["query_count"] for item in self_by_head) or 1
    stats.update(
        applicable=True,
        kind="temporal",
        self_weight_by_head=self_by_head,
        self_weight_mean=float(sum(item["self_weight_mean"] * item["query_count"] for item in self_by_head) / query_weight),
        history_mass_by_head=self_by_head,
        history_mass_mean=[
            float(sum(item["history_mass_mean"][step] * item["query_count"] for item in self_by_head) / query_weight)
            for step in range(steps)
        ],
        scale="1/sqrt(head_dim)",
        head_dim=int(module.head_dim),
        query_roads=roads_t,
        note="softmax over the 12 history keys; each head is kept; weights are not stored",
    )
    return stats


def _spatial_attention(module, hidden: torch.Tensor, roads: list[int], times: tuple[int, ...]) -> dict[str, Any] | None:
    if not hasattr(module, "qkv"):
        return None
    if module.__class__.__name__ == "SparseSpatialAttention":
        return {
            "applicable": True,
            "kind": "spatial_sparse",
            "note": "training softmax is over graph edges, so a dense N-key entropy is not the training path",
            "key_count": int(getattr(module, "num_nodes", hidden.shape[2])),
        }
    _batch, steps, nodes, _width = hidden.shape
    use_times = [int(item) for item in times if 0 <= int(item) < steps]
    use_roads = [int(item) for item in roads if 0 <= int(item) < nodes]
    if not use_times or not use_roads:
        return {"applicable": False, "reason": "spatial probe selection is empty"}
    projected = module.qkv(hidden)
    projected = projected.view(steps, nodes, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    q, k, _v = projected[:3]
    if getattr(module, "q_norm", None) is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    time_index = torch.as_tensor(use_times, device=hidden.device, dtype=torch.long)
    road_index = torch.as_tensor(use_roads, device=hidden.device, dtype=torch.long)
    q = q.index_select(0, time_index).index_select(2, road_index)
    k = k.index_select(0, time_index)
    scale = 1.0 / math.sqrt(int(module.head_dim))
    pieces = []
    self_sum = torch.zeros(int(module.num_heads), dtype=torch.float64)
    self_count = torch.zeros(int(module.num_heads), dtype=torch.float64)
    for start in range(0, len(use_roads), 4):
        q_chunk = q[:, :, start : start + 4, :]
        scores = torch.einsum("thrd,thnd->thrn", q_chunk, k) * scale
        weights = torch.softmax(scores.float(), dim=-1)
        flat = weights.permute(0, 2, 1, 3).reshape(-1, module.num_heads, nodes)
        pieces.append(_attention_distribution(flat))
        local_roads = road_index[start : start + q_chunk.shape[2]]
        gathered = weights[:, :, torch.arange(q_chunk.shape[2], device=weights.device), local_roads]
        for head in range(int(module.num_heads)):
            self_sum[head] += gathered[:, head].double().sum().cpu()
            self_count[head] += float(gathered[:, head].numel())
        del scores, weights, flat
    heads = _combine_head_stats(pieces)
    self_by_head = []
    for head, row in enumerate(heads):
        self_mean = float(self_sum[head] / self_count[head]) if float(self_count[head]) else None
        row["self_weight_mean"] = self_mean
        self_by_head.append({"head": head, "query_count": row["query_count"], "self_weight_mean": self_mean})
    query_weight = sum(int(row["query_count"]) for row in heads) or 1

    def merged(key: str) -> float | None:
        return float(sum(float(row[key]) * int(row["query_count"]) for row in heads) / query_weight)

    self_weight = float(sum(float(row["self_weight_mean"]) * int(row["query_count"]) for row in self_by_head) / query_weight)
    return {
        "applicable": True,
        "kind": "spatial",
        "heads": heads,
        "entropy_mean": merged("entropy_mean"),
        "normalized_entropy_mean": merged("normalized_entropy_mean"),
        "top1_mass_mean": merged("top1_mass_mean"),
        "topk_mass_mean": merged("topk_mass_mean"),
        "topk": TOPK,
        "self_weight_by_head": self_by_head,
        "self_weight_mean": self_weight,
        "key_count": int(nodes),
        "query_count": int(query_weight / max(len(heads), 1)),
        "query_times": use_times,
        "query_roads": use_roads,
        "scale": "1/sqrt(head_dim)",
        "head_dim": int(module.head_dim),
        "note": "queries are chunked and averaged with query weights; each head is kept; the N×N matrix is not saved",
    }


def _count_key(count: np.ndarray) -> np.ndarray:
    labels = np.full(count.shape, "5+", dtype=object)
    labels[count <= 0] = "0"
    labels[np.round(count) == 1] = "1"
    labels[(count >= 2) & (count <= 4)] = "2-4"
    return labels


def _speed_key(speed: np.ndarray, count: np.ndarray) -> np.ndarray:
    labels = np.full(speed.shape, "count_0_excluded", dtype=object)
    valid = count > 0
    labels[valid & (speed < SPEED_EDGES[0])] = "0-20"
    labels[valid & (speed >= SPEED_EDGES[0]) & (speed < SPEED_EDGES[1])] = "20-40"
    labels[valid & (speed >= SPEED_EDGES[1]) & (speed < SPEED_EDGES[2])] = "40-60"
    labels[valid & (speed >= SPEED_EDGES[2])] = "60+"
    return labels


class _Bucket:
    def __init__(self, channels: tuple[str, ...] = STATE_CHANNELS) -> None:
        self.channels = tuple(channels)
        self.road_slots = 0
        self.windows: set[tuple[Any, ...]] = set()
        self.abs = np.zeros(len(self.channels), dtype=np.float64)
        self.signed_first = 0.0
        self.gate = 0.0
        self.gate_dev = 0.0
        self.gate_count = 0
        self.correction = np.zeros(len(self.channels), dtype=np.float64)
        self.correction_count = 0

    def add(
        self,
        pred: np.ndarray,
        true: np.ndarray,
        window_ids: np.ndarray,
        gate_mean=None,
        gate_abs_deviation=None,
        correction=None,
        identities: list[tuple[Any, ...]] | None = None,
    ) -> None:
        pred = np.asarray(pred, dtype=np.float64)
        true = np.asarray(true, dtype=np.float64)
        if pred.shape[-1] != len(self.channels) or true.shape[-1] != len(self.channels):
            raise ValueError(f"bucket channels {self.channels} do not match prediction {pred.shape}")
        error = pred - true
        self.road_slots += int(error.shape[0])
        if identities is None:
            self.windows.update((int(item),) for item in np.asarray(window_ids).reshape(-1).tolist())
        else:
            self.windows.update(tuple(item) for item in identities)
        self.abs += np.abs(error).sum(axis=0)
        self.signed_first += float(error[:, 0].sum())
        if gate_mean is not None:
            values = np.asarray(gate_mean, dtype=np.float64).reshape(-1)
            self.gate += float(values.sum())
            self.gate_count += int(values.size)
        if gate_abs_deviation is not None:
            values = np.asarray(gate_abs_deviation, dtype=np.float64).reshape(-1)
            self.gate_dev += float(values.sum())
            if gate_mean is None:
                self.gate_count += int(values.size)
        if correction is not None and np.asarray(correction).shape[-1] == len(self.channels):
            self.correction += np.abs(np.asarray(correction, dtype=np.float64)).sum(axis=0)
            self.correction_count += int(np.asarray(correction).shape[0])

    def export(self) -> dict[str, Any]:
        if self.road_slots == 0:
            return {"missing": True, "road_slot_count": 0, "window_count": len(self.windows), "channels": list(self.channels)}
        mae = self.abs / self.road_slots
        first = self.channels[0]
        payload = {
            "missing": False,
            "road_slot_count": int(self.road_slots),
            "window_count": len(self.windows),
            "channels": list(self.channels),
            f"{first}_mae": float(mae[0]),
            f"{first}_bias": float(self.signed_first / self.road_slots),
            "state_mae": {name: float(mae[index]) for index, name in enumerate(self.channels)},
            "count_unit": "road-slot (one road in one window)",
        }
        if first == "inflow":
            payload["inflow_mae"] = payload[f"{first}_mae"]
            payload["inflow_bias"] = payload[f"{first}_bias"]
        if self.gate_count:
            payload["gate_mean"] = float(self.gate / self.gate_count)
            payload["gate_abs_deviation_mean"] = float(self.gate_dev / self.gate_count)
        if self.correction_count:
            payload["projection_correction_mae"] = {
                name: float(self.correction[index] / self.correction_count) for index, name in enumerate(self.channels)
            }
        return payload


def _accumulate_into(
    tables: dict[str, dict[str, _Bucket]],
    pred,
    true,
    groups: Mapping[str, np.ndarray],
    window_ids,
    gate_mean=None,
    gate_abs_deviation=None,
    correction=None,
    *,
    channels: tuple[str, ...] = STATE_CHANNELS,
    identities: list[tuple[Any, ...]] | None = None,
) -> None:
    flat_pred = np.asarray(pred).reshape(-1, np.asarray(pred).shape[-1])
    flat_true = np.asarray(true).reshape(-1, np.asarray(true).shape[-1])
    flat_windows = np.asarray(window_ids).reshape(-1)
    flat_gate = None if gate_mean is None else np.asarray(gate_mean).reshape(-1)
    flat_dev = None if gate_abs_deviation is None else np.asarray(gate_abs_deviation).reshape(-1)
    flat_correction = None if correction is None else np.asarray(correction).reshape(-1, np.asarray(correction).shape[-1])
    for name, labels in groups.items():
        flat_labels = np.asarray(labels).reshape(-1)
        dest = tables.setdefault(name, {})
        # Broadcast road labels repeat in every window. Visit each column
        # once instead of comparing every road string against every cell.
        if (name == "by_road" and labels.ndim == 2 and labels.strides[0] == 0
                and len(set(labels[0])) == labels.shape[1]):
            for col, key in enumerate(labels[0]):
                indexes = np.arange(col, flat_labels.size, labels.shape[1])
                bucket = dest.setdefault(str(key), _Bucket(channels))
                bucket.add(flat_pred[indexes], flat_true[indexes], flat_windows[indexes],
                           None if flat_gate is None else flat_gate[indexes],
                           None if flat_dev is None else flat_dev[indexes],
                           None if flat_correction is None else flat_correction[indexes],
                           None if identities is None else [identities[i] for i in indexes])
            continue
        for key in sorted(set(flat_labels.tolist()), key=str):
            mask = flat_labels == key
            indexes = np.flatnonzero(mask)
            if indexes.size == 0:
                continue
            bucket = dest.setdefault(str(key), _Bucket(channels))
            bucket.add(
                flat_pred[indexes],
                flat_true[indexes],
                flat_windows[indexes],
                None if flat_gate is None else flat_gate[indexes],
                None if flat_dev is None else flat_dev[indexes],
                None if flat_correction is None else flat_correction[indexes],
                None if identities is None else [identities[int(index)] for index in indexes.tolist()],
            )


def _export_tables(tables: Mapping[str, Mapping[str, _Bucket]]) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        name: {key: bucket.export() for key, bucket in table.items()}
        for name, table in tables.items()
    }


def _accumulate_groups(
    pred,
    true,
    groups: Mapping[str, np.ndarray],
    window_ids,
    gate_mean=None,
    gate_abs_deviation=None,
    correction=None,
    *,
    channels: tuple[str, ...] = STATE_CHANNELS,
    identities: list[tuple[Any, ...]] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    tables: dict[str, dict[str, _Bucket]] = {}
    _accumulate_into(
        tables, pred, true, groups, window_ids, gate_mean, gate_abs_deviation, correction,
        channels=channels, identities=identities,
    )
    return _export_tables(tables)


def _average_seed_tables(per_seed: Mapping[int, Mapping[str, Mapping[str, Mapping[str, Any]]]]) -> dict[str, Any]:
    seeds = [int(seed) for seed in per_seed]
    table_names = sorted({name for tables in per_seed.values() for name in tables})
    averaged: dict[str, list[dict[str, Any]]] = {}
    for table_name in table_names:
        keys = sorted({key for tables in per_seed.values() for key in tables.get(table_name, {})})
        rows = []
        for key in keys:
            present = []
            missing = []
            for seed in seeds:
                row = per_seed[seed].get(table_name, {}).get(key)
                if row is None or row.get("missing") or int(row.get("road_slot_count", 0)) == 0:
                    missing.append(seed)
                else:
                    present.append((seed, row))
            if not present:
                rows.append({"key": key, "missing": True, "n_seeds": 0, "missing_seeds": missing or seeds})
                continue
            def mean_of(getter):
                return float(np.mean([getter(row) for _seed, row in present]))

            names = sorted({channel for _seed, row in present for channel in row.get("state_mae", {})})
            state = {
                name: mean_of(lambda row, channel=name: row["state_mae"][channel])
                for name in names
            }
            payload = {
                "key": key,
                "missing": False,
                "n_seeds": len(present),
                "missing_seeds": missing,
                "inflow_mae": mean_of(lambda row: row["inflow_mae"]),
                "inflow_bias": mean_of(lambda row: row["inflow_bias"]),
                "state_mae": state,
                "road_slot_count_sum": int(sum(row["road_slot_count"] for _seed, row in present)),
                "window_count_sum": int(sum(int(row.get("window_count", 0)) for _seed, row in present)),
                "aggregation": "unweighted_mean_of_per_seed_metrics",
            }
            if any("gate_mean" in row for _seed, row in present):
                gated = [row for _seed, row in present if "gate_mean" in row]
                payload["gate_mean"] = float(np.mean([row["gate_mean"] for row in gated]))
                payload["gate_abs_deviation_mean"] = float(np.mean([row["gate_abs_deviation_mean"] for row in gated]))
                payload["gate_n_seeds"] = len(gated)
            if any("projection_correction_mae" in row for _seed, row in present):
                corrected = [row for _seed, row in present if "projection_correction_mae" in row]
                correction_names = sorted({name for row in corrected for name in row["projection_correction_mae"]})
                payload["projection_correction_mae"] = {
                    name: float(np.mean([row["projection_correction_mae"][name] for row in corrected if name in row["projection_correction_mae"]]))
                    for name in correction_names
                }
            rows.append(payload)
        averaged[table_name] = rows
    return {
        "seeds": seeds,
        "n_seeds_expected": len(seeds),
        "aggregation": "unweighted_mean_of_per_seed_metrics",
        "tables": averaged,
    }


def _load_prediction(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"prediction archive is missing: {path}")
    with np.load(path) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def _squeeze_prediction(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim == 4 and values.shape[1] == 1:
        return values[:, 0]
    if values.ndim == 3:
        return values
    raise ValueError(f"expected prediction [S, N, C] or [S, 1, N, C], got {values.shape}")


class RunMonitor:
    """Sampling and writers for one training process. Level 0 is inert."""

    def __init__(self, run, model: nn.Module, *, train_data_sha256: str | None = None) -> None:
        self.run = run
        self.model = model
        self.train_data_sha256 = train_data_sha256
        enabled = bool(run.config.get("monitor_enabled", int(run.config.get("monitor_level", 0) or 0) > 0))
        self.enabled = enabled
        self.level = 4 if enabled else 0
        self.interval = int(run.config.get("monitor_module_interval", 5))
        self.mechanism_epochs = [int(item) for item in run.config.get("monitor_mechanism_epochs", [1, 5, 20, 50, 100])]
        self.probe_size = int(run.config.get("monitor_probe_size", 4))
        self.directory = Path(run.run_dir) / "monitoring"
        self.probes: dict[str, list[dict[str, Any]]] = {}
        self.plan: list[dict[str, Any]] = []
        self.road_index: list[int] = []
        self.node_ids: list[str] = []
        self._before: dict[str, torch.Tensor] = {}
        self._grads: dict[str, torch.Tensor | None] = {}
        self._pending: list[dict[str, Any]] | None = None
        self._channel: dict[str, np.ndarray] = {}
        self._norms: list[float] = []
        self._scales: list[float] = []
        self._over_clip = 0
        self._reference_over = 0
        self._finite_norms = 0
        self._updates = 0
        self._skipped = 0
        self._hooks: list[Any] = []
        self._accept_hooks = False
        self._hook_stats: dict[str, list[dict[str, Any]]] = {}
        self._hook_channels: dict[str, list[np.ndarray]] = {}
        self.monitor_seconds = 0.0
        self.health_epochs: list[int] = []
        self.module_epochs: list[int] = []
        self.mechanism_epochs_done: list[int] = []
        self.anomalies: list[str] = []
        self.associations_written = False
        self._tracker: UpdateTracker | None = None
        self.road_experts = None
        self._closed = False

    def active(self) -> bool:
        return self.level > 0

    def prepare(self, *, snapshot_init: bool, rewrite_manifest: bool = True) -> None:
        if not self.active():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self.node_ids:
            self._select_context()
        elif not self.road_index:
            count = min(QUERY_ROADS, len(self.node_ids))
            generator = np.random.Generator(np.random.PCG64(42))
            self.road_index = sorted(int(item) for item in generator.choice(len(self.node_ids), size=count, replace=False))
        if self.level >= 2 and not self.plan:
            self.plan = _parameter_plan(self.model, self.road_index)
        if self.level >= 2 and not self.probes:
            self._select_train_val_probes()
        if rewrite_manifest:
            self._write_manifest()
        if self._mixed_input() or self._fixed_input():
            self._write_model_input_audit()
        if snapshot_init and self.level >= 3 and any(self.probes.values()):
            self._mechanisms(epoch_index=None, phase="init")
        if self.road_experts is None and not self.run.config.get("loo_role"):
            from MSTT.monitor_road_experts import RoadExpertMonitor

            self.road_experts = RoadExpertMonitor(self.run, self.model, self.directory)
            self.road_experts.prepare(snapshot_init=snapshot_init)

    def truncate(self, committed_epoch_index: int) -> None:
        if not self.active():
            return
        removed = 0
        for name in (
            "health.jsonl", "module_stats.jsonl", "mechanisms.jsonl", "steps.jsonl",
            UPDATE_SAMPLES_JSONL, MOMENT_LAGS_JSONL,
        ):
            removed += _truncate_jsonl(self.directory / name, committed_epoch_index)
        if getattr(self.model, "softmix", False):
            if self.road_experts is not None:
                self.road_experts.truncate(committed_epoch_index)
            removed += _truncate_jsonl(self.directory / "expert_routing.jsonl", committed_epoch_index)
        if self.run.task.name == "AFRStack2I" or getattr(self.model, "softmix", False):
            removed += _truncate_jsonl(self.directory / "ffn_capacity.jsonl", committed_epoch_index)
        if self._tracker is not None:
            self._tracker.interrupt(committed_epoch_index)
        kept_lags = self._read_jsonl(MOMENT_LAGS_JSONL)
        for row in unfinished_windows(kept_lags, int(committed_epoch_index)):
            _append_jsonl(self.directory / MOMENT_LAGS_JSONL, row)
        self._rewrite_update_tables()
        removed += self._drop_future_channels(committed_epoch_index)
        self._reload_coverage()
        self._note_coverage_gaps(committed_epoch_index)
        note = f"resume truncated monitoring rows above epoch_index {committed_epoch_index}; removed {removed}"
        if note not in self.anomalies:
            self.anomalies.append(note)
        return removed

    def _drop_future_channels(self, committed_epoch_index: int) -> int:
        directory = self.directory / "channels"
        if not directory.is_dir():
            return 0
        removed = 0
        for path in directory.glob("epoch_*.npz"):
            try:
                epoch_no = int(path.stem.split("_")[-1])
            except ValueError:
                continue
            if epoch_no - 1 > int(committed_epoch_index):
                path.unlink()
                removed += 1
        return removed

    def _read_jsonl(self, name: str) -> list[dict[str, Any]]:
        from MSTT.afr_runtime import flush
        flush()
        path = self.directory / name
        rows = []
        if not path.is_file():
            return rows
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def _reload_coverage(self) -> None:
        """Rebuild the in-memory coverage lists from records already on disk."""
        health = self._read_jsonl("health.jsonl")
        modules = self._read_jsonl("module_stats.jsonl")
        mechanisms = self._read_jsonl("mechanisms.jsonl")
        self.health_epochs = sorted({int(row["epoch_index"]) for row in health if row.get("epoch_index") is not None})
        self.module_epochs = sorted({int(row["epoch_index"]) for row in modules if row.get("epoch_index") is not None})
        self.mechanism_epochs_done = sorted(
            {int(row["epoch_index"]) for row in mechanisms if row.get("epoch_index") is not None and row.get("phase") == "epoch"}
        )
        cumulative = [
            float(row["monitor_seconds_cumulative"])
            for row in health
            if isinstance(row.get("monitor_seconds_cumulative"), (int, float))
        ]
        if cumulative and not (self.run.task.name == "AFRStack2I" and hasattr(self, "_preserved_summary")):
            self.monitor_seconds = max(self.monitor_seconds, max(cumulative))
        summary_path = self.directory / "summary.json"
        if summary_path.is_file():
            try:
                prior = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prior = {}
            for item in prior.get("anomalies") or []:
                if item not in self.anomalies:
                    self.anomalies.append(str(item))

    def _note_coverage_gaps(self, committed_epoch_index: int) -> None:
        if int(committed_epoch_index) < 0:
            return
        missing = [epoch for epoch in range(int(committed_epoch_index) + 1) if epoch not in self.health_epochs]
        if not missing:
            return
        note = f"missing persisted health records for committed epoch_index {missing}"
        if note not in self.anomalies:
            self.anomalies.append(note)

    def wants_capture(self, epoch_index: int, step_index: int) -> bool:
        return self.level >= 2 and int(step_index) == 0 and self._module_epoch(epoch_index)

    def begin_capture(self, model: nn.Module) -> None:
        if self.level < 2:
            return
        started = self._clock()
        self._before = {}
        self._grads = {}
        self._channel = {}
        for spec in self.plan:
            param = dict(model.named_parameters())[spec["name"]]
            self._before[spec["name"]] = _gather(param, spec)
            if param.grad is None:
                self._grads[spec["name"]] = None
            else:
                self._grads[spec["name"]] = _gather(param.grad, spec)
                if param.ndim == 2 and int(param.shape[0]) <= 256 and spec["index_kind"] == "full":
                    grad = param.grad.detach().float()
                    self._channel[spec["name"]] = grad.square().mean(dim=1).sqrt().cpu().numpy().astype(np.float32)
        self.monitor_seconds += self._clock() - started

    def finish_capture(self, model: nn.Module, *, skipped: bool) -> None:
        if self.level < 2 or not self._before:
            return
        started = self._clock()
        records = []
        for spec in self.plan:
            param = dict(model.named_parameters())[spec["name"]]
            before = self._before[spec["name"]]
            after = _gather(param, spec)
            delta = after - before
            grad = self._grads.get(spec["name"])
            before_norm = _l2(before)
            records.append(
                {
                    "module": spec["module"],
                    "parameter": spec["name"],
                    "source": "train_step",
                    "index_kind": spec["index_kind"],
                    "element_count": int(before.numel()),
                    "observed_rows": spec.get("rows"),
                    "weight_rms": _rms(before),
                    "grad_rms": None if grad is None else _rms(grad),
                    "grad_norm": None if grad is None else _l2(grad),
                    "grad_missing": grad is None,
                    "grad_all_zero_on_observed": bool(grad is not None and float(grad.abs().max()) == 0.0),
                    "update_rms": _rms(delta),
                    "relative_update": _l2(delta) / (before_norm + UPDATE_EPS),
                    "zero_denominator": before_norm == 0.0,
                    "optimizer_step_skipped": bool(skipped),
                    "embedding_observation": (
                        "row sample only; a zero gradient can mean this row was absent from the step"
                        if spec["index_kind"] == "rows"
                        else None
                    ),
                }
            )
        self._pending = records
        self.monitor_seconds += self._clock() - started

    def note_train_step(
        self,
        grad_norm: float,
        clip: float,
        skipped: bool,
        *,
        scale: float = 1.0,
        sample_count: int = 0,
        loss: float | None = None,
        parts: Mapping[str, float] | None = None,
        learning_rate: float | None = None,
        epoch: int = 0,
        step_index: int = 0,
    ) -> None:
        if self.level < 1:
            return
        norm = float(grad_norm)
        applied_scale = float(scale)
        finite = math.isfinite(norm)
        triggered = bool(clip > 0.0 and finite and applied_scale < 1.0)
        reference = bool(finite and norm > 5.0)
        reference_scale = (5.0 / (norm + 1e-6)) if reference else 1.0
        post_norm = norm * applied_scale if finite else None
        self._norms.append(norm)
        self._scales.append(applied_scale)
        if finite:
            self._finite_norms += 1
        if triggered:
            self._over_clip += 1
        if reference:
            self._reference_over += 1
        if skipped:
            self._skipped += 1
        else:
            self._updates += 1
        _append_jsonl(
            self.directory / "steps.jsonl",
            {
                "kind": "train_step",
                "run_id": self._run_id(),
                "epoch_index": int(epoch),
                "epoch_no": int(epoch) + 1,
                "step_index": int(step_index),
                "phase": "train",
                "split": "train",
                "sample_count": int(sample_count),
                "loss": loss,
                "loss_parts": parts or {},
                "learning_rate": learning_rate,
                "grad_norm_pre": None if not finite else norm,
                "grad_norm_post": post_norm,
                "post_norm_source": "scaled_from_pre_clip_norm",
                "clip_grad_norm": float(clip),
                "clip_scale": applied_scale,
                "clip_triggered": triggered,
                "reference_threshold": 5.0,
                "reference_triggered": reference,
                "reference_scale": reference_scale,
                "nonfinite": not finite,
                "optimizer_step_skipped": bool(skipped),
                "unit": "global_l2",
            },
        )
        if self._tracker is not None:
            self._tracker.note_lightweight(step_index, triggered, learning_rate)

    def on_epoch_end(
        self,
        epoch_index: int,
        row: Mapping[str, Any],
        *,
        train_seconds: float,
        val_seconds: float,
        train_samples: int,
        validation_seeds: Mapping[str, Mapping[str, Any]],
    ) -> None:
        if not self.active():
            return
        if self._tracker is not None:
            self._tracker.end_epoch()
            self._rewrite_update_tables()
        self._health(epoch_index, row, train_seconds, val_seconds, train_samples, validation_seeds)
        module_due = self.level >= 2 and self._module_epoch(epoch_index)
        mechanism_due = self.level >= 3 and self._mechanism_epoch(epoch_index)
        if module_due or mechanism_due:
            activation = self._probe_pass(epoch_index, phase="epoch", mechanisms=mechanism_due)
            if module_due:
                self._write_module_stats(epoch_index, activation)
            if mechanism_due:
                self._mechanisms(epoch_index, phase="epoch", cached=activation)
        try:
            self._write_switch_epoch(epoch_index)
        except Exception as exc:
            self.anomalies.append(f"switch epoch: {exc!r}")
        if self.road_experts is not None:
            probe = None
            if self._mechanism_epoch(epoch_index) and self.probes.get("train"):
                probe = self._probe_batch(self.probes["train"][0])
                self.road_experts.matrix_probe = self.probes["train"][0]
            self.road_experts.on_epoch(
                epoch_index,
                mechanism=self.level >= 3 and self._mechanism_epoch(epoch_index),
                probe_batch=probe,
            )
        self._norms = []
        self._scales = []
        self._over_clip = 0
        self._reference_over = 0
        self._finite_norms = 0
        self._updates = 0
        self._skipped = 0
        self._pending = None
        self._channel = {}

    def on_best(self, model: nn.Module) -> None:
        if self.level < 3:
            return
        self.model = model
        self._mechanisms(epoch_index=None, phase="best")
        if self.run.config.get("reconstruction"):
            return
        try:
            self._write_best_interventions()
        except Exception as exc:
            self.anomalies.append(f"best_intervention: {exc!r}")

    def on_predictions_ready(self, model: nn.Module) -> None:
        if self.level < 4:
            return
        self.model = model
        self._write_associations(model)
        self.associations_written = True

    def finish(self, *, replay: bool = False, weights_ready: bool = False) -> None:
        if not replay and self._tracker is not None:
            for row in self._tracker.finish():
                _append_jsonl(self.directory / MOMENT_LAGS_JSONL, row)
            self._rewrite_update_tables()
        self._reload_coverage()
        self._summary("weights_ready" if weights_ready else "completed", replay=replay)
        if self.road_experts is not None:
            self.road_experts.finish()

    def stack_progress(self):
        """Checkpoint counters, never the shadow moments of open windows."""
        return dict(coverage=self._update_monitor_manifest()["coverage"],
                    successful_steps=self._tracker.successful_steps,
                    monitor_seconds=self.monitor_seconds, anomalies=list(self.anomalies))

    def resume_stack_progress(self, progress):
        # truncate() has already marked any open windows interrupted on disk.
        tracker = self._ensure_tracker()
        counts = progress["coverage"]
        for key in ("samples_written", "lags_written", "anchors_opened", "anchors_untracked",
                    "skipped_steps", "windows_capped"):
            setattr(tracker, key, counts[key])
        tracker.windows_interrupted = counts["windows_interrupted"] + counts["active_windows"]
        tracker.successful_steps = progress["successful_steps"]
        tracker.anomalies = list(counts["anomalies"])
        self.monitor_seconds = max(self.monitor_seconds, progress["monitor_seconds"])
        self.anomalies.extend(a for a in progress["anomalies"] if a not in self.anomalies)

    def seal_stack_training(self):
        """Close real windows before committing the last epoch. No prediction access."""
        from MSTT.afr_runtime import flush
        from MSTT.run_contract import sha256_file

        if self.level != 4 or self._tracker is None or self.associations_written:
            raise RuntimeError("AFRStack2I needs a live training monitor")
        started = self._clock()
        for row in self._tracker.finish():
            _append_jsonl(self.directory / MOMENT_LAGS_JSONL, row)
        flush()
        self._rewrite_update_tables()
        self.monitor_seconds += self._clock() - started
        self._summary("train_monitor_sealed")
        summary = json.loads((self.directory / "summary.json").read_text(encoding="utf-8"))
        files = {"manifest.json", "health.jsonl", "module_stats.jsonl", "ffn_capacity.jsonl",
                 "mechanisms.jsonl", *summary["update_monitor"]["outputs"].values()}
        if self.run.config.get("high703") or self.run.config.get("flow_specialist"):
            # Plain TimeE has a single FFN. Capacity diagnostics are optional.
            files.discard("ffn_capacity.jsonl")
        files.update(str(p.relative_to(self.directory)) for p in (self.directory / "channels").glob("*.npz"))
        return dict(summary=summary, files={name: sha256_file(self.directory / name) for name in sorted(files)},
                    mechanism_bytes=(self.directory / "mechanisms.jsonl").stat().st_size)

    def finish_stack(self, model, training):
        """Read the sealed probe plan. Only the best mechanism and associations are new."""
        manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self._preserved_summary = training["summary"]
        self.probes = manifest["probes"]
        self.road_index = [row["index"] for row in manifest["query_roads"]]
        self.node_ids = _read_node_ids(Path(self.run.package["node_mapping"]))
        if (self.directory / "mechanisms.jsonl").stat().st_size == training["mechanism_bytes"]:
            self.on_best(model)
        self.on_predictions_ready(model)
        self.finish(replay=True)

    def fail(self, exc: BaseException) -> None:
        if not self.active():
            return
        self.anomalies.append(repr(exc))
        if self.road_experts is not None:
            self.road_experts.anomalies.append(repr(exc))
            self.road_experts.finish()
        self._summary("failed")

    def close(self) -> None:
        self._remove_hooks()
        self._closed = True

    def begin_update_epoch(self, epoch_index: int, n_batches: int) -> None:
        """Plan this epoch's detail batches. Inactive monitors allocate nothing."""
        if not self.active():
            return
        started = time.perf_counter()
        self._ensure_tracker().begin_epoch(int(epoch_index), int(n_batches))
        self.monitor_seconds += time.perf_counter() - started

    def begin_update_step(self, epoch_index: int, step_index: int) -> bool:
        """True when this batch needs a gradient read beyond the existing global norm."""
        if not self.active():
            return False
        return self._ensure_tracker().begin_step(int(epoch_index), int(step_index))

    def hold_road_expert_preclip(self, model: nn.Module) -> None:
        if self.road_experts is not None:
            self.road_experts.hold_preclip(model)

    def observe_road_expert_grads(self, model: nn.Module, optimizer, *, epoch: int, step_index: int, batch_size: int, clip_scale: float, preclip_norm: float, skipped: bool) -> None:
        if self.road_experts is not None:
            self.road_experts.record_gradients(
                model, optimizer, epoch=epoch, step_index=step_index, batch_size=batch_size,
                clip_scale=clip_scale, preclip_norm=preclip_norm, skipped=skipped,
            )

    def observe_road_expert_updates(self, model: nn.Module, optimizer, *, skipped: bool) -> None:
        if self.road_experts is not None:
            self.road_experts.record_updates(model, optimizer, skipped=skipped)

    def hold_preclip_grads(self, model: nn.Module) -> dict[str, torch.Tensor | None] | None:
        """Clone gradients before the run's own gradient processing. Not a new clip."""
        tracker = self._tracker
        if tracker is None or not tracker.capturing_grads:
            return None
        started = time.perf_counter()
        cloned = clone_named_grads(model)
        self.monitor_seconds += time.perf_counter() - started
        return cloned

    def observe_updates_before_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        raw_grads: Mapping[str, torch.Tensor | None] | None,
        *,
        skipped: bool,
        epoch: int,
        step_index: int,
        batch_size: int,
        learning_rate: float,
    ) -> None:
        tracker = self._tracker
        if tracker is None:
            return
        started = time.perf_counter()
        rows = tracker.observe_before_step(
            model, optimizer, raw_grads,
            skipped=skipped, batch_size=batch_size, learning_rate=learning_rate,
        )
        for row in rows:
            destination = MOMENT_LAGS_JSONL if row.get("anchor_id") else UPDATE_SAMPLES_JSONL
            _append_jsonl(self.directory / destination, row)
        if rows and self.run.task.name != "AFRStack2I":
            self._rewrite_update_tables()
        self.monitor_seconds += time.perf_counter() - started
        del epoch, step_index

    def observe_updates_after_step(self, model: nn.Module, *, skipped: bool) -> None:
        tracker = self._tracker
        if tracker is None:
            return
        started = time.perf_counter()
        row = tracker.observe_after_step(model, skipped=skipped)
        if row is not None:
            _append_jsonl(self.directory / UPDATE_SAMPLES_JSONL, row)
            if self.run.task.name != "AFRStack2I":
                self._rewrite_update_tables()
        self.monitor_seconds += time.perf_counter() - started

    def release_update_scratch(self) -> None:
        if self._tracker is not None:
            self._tracker.release_scratch()

    def _ensure_tracker(self) -> UpdateTracker:
        if self._tracker is None:
            interval = int(self.run.config.get("monitor_update_sample_interval", DEFAULT_SAMPLE_INTERVAL))
            self._tracker = UpdateTracker(
                run_id=self._run_id(),
                interval=interval,
                max_windows=DEFAULT_MAX_WINDOWS,
            )
        return self._tracker

    def _update_monitor_manifest(self) -> dict[str, Any]:
        if not self.active():
            return {"status": "未采集"}
        interval = int(self.run.config.get("monitor_update_sample_interval", DEFAULT_SAMPLE_INTERVAL))
        record = rules_record(interval=interval, max_windows=DEFAULT_MAX_WINDOWS)
        tracker = self._tracker
        if tracker is None:
            record["coverage"] = "no epoch started"
            return record
        record["coverage"] = {
            "samples_written": tracker.samples_written,
            "lags_written": tracker.lags_written,
            "anchors_opened": tracker.anchors_opened,
            "anchors_untracked": tracker.anchors_untracked,
            "skipped_steps": tracker.skipped_steps,
            "windows_capped": tracker.windows_capped,
            "windows_interrupted": tracker.windows_interrupted,
            "active_windows": len(tracker._active_windows()),
            "anomalies": list(tracker.anomalies),
        }
        return record

    def _rewrite_update_tables(self) -> None:
        if not self.active():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        samples = [row for row in self._read_jsonl(UPDATE_SAMPLES_JSONL) if row.get("kind") == "update_sample"]
        modules = []
        for row in samples:
            for module in row.get("modules") or []:
                if not isinstance(module, Mapping):
                    continue
                modules.append(
                    {
                        "run_id": row.get("run_id"),
                        "epoch_index": row.get("epoch_index"),
                        "epoch_no": row.get("epoch_no"),
                        "step_index": row.get("step_index"),
                        "batch_no": row.get("batch_no"),
                        **module,
                    }
                )
        lags = [row for row in self._read_jsonl(MOMENT_LAGS_JSONL) if row.get("kind") == "moment_lag"]
        steps = [row for row in self._read_jsonl("steps.jsonl") if row.get("kind") == "train_step"]
        _write_monitor_csv(self.directory / UPDATE_SAMPLES_CSV, samples, UPDATE_SAMPLE_FIELDS)
        _write_monitor_csv(self.directory / UPDATE_MODULES_CSV, modules, UPDATE_MODULE_FIELDS)
        _write_monitor_csv(self.directory / MOMENT_LAGS_CSV, lags, LAG_FIELDS)
        _write_monitor_csv(self.directory / MOMENT_LAG_GROUPS_CSV, lag_group_rows(lags), LAG_GROUP_FIELDS)
        _write_monitor_csv(
            self.directory / UPDATE_SEGMENTS_CSV,
            _segments_from_records(samples, steps),
            SEGMENT_FIELDS,
        )

    def _clock(self) -> float:
        _sync(self._device())
        return time.perf_counter()

    def _device(self) -> torch.device:
        return self.run.device

    def _run_id(self) -> str:
        return str(self.run.config.get("run_id") or "")

    def _module_epoch(self, epoch_index: int) -> bool:
        epoch_no = int(epoch_index) + 1
        return epoch_no == 1 or epoch_no % self.interval == 0

    def _mechanism_epoch(self, epoch_index: int) -> bool:
        return int(epoch_index) + 1 in self.mechanism_epochs

    def _select_context(self) -> None:
        mapping = Path(self.run.package["node_mapping"])
        self.node_ids = _read_node_ids(mapping)
        count = min(QUERY_ROADS, int(self.run.num_nodes))
        generator = np.random.Generator(np.random.PCG64(42))
        self.road_index = sorted(int(item) for item in generator.choice(int(self.run.num_nodes), size=count, replace=False))

    def _select_train_val_probes(self) -> None:
        train_root = Path(self.run.data_root)
        from data_root import sampling_root_from_window, sampling_window_root

        sampling_root = sampling_root_from_window(train_root)
        expected = f"seed_{int(self.run.config['train_sampling_seed'])}"
        if train_root.parent.parent.name != expected:
            raise RuntimeError(f"monitor training probes expected {expected}, found {train_root.parent.parent.name}")
        train_spans = self._observation_spans(train_root, "train")
        if "train" in self.run.datasets and sum(span["count"] for span in train_spans) != len(self.run.datasets["train"]):
            raise RuntimeError("training probe day spans do not match the open training dataset")
        val_root = sampling_window_root(sampling_root, VAL_PROBE_SEED)
        val_spans = self._observation_spans(val_root, "validation")
        self.probes = {
            "train": _choose_probes(
                train_spans,
                self.probe_size,
                split="train",
                sampling_seed=int(self.run.config["train_sampling_seed"]),
            ),
            "validation": _choose_probes(
                val_spans,
                self.probe_size,
                split="validation",
                sampling_seed=VAL_PROBE_SEED,
            ),
        }
        self._val_root = val_root

    def _input_scaler_note(self) -> dict[str, Any]:
        if self.run.task.name == "AFRStack2I":
            return self.run.input_normalization.record()
        try:
            from reimplementation.common.data.state_windows import all_sp_c_normalization_file

            path = all_sp_c_normalization_file(Path(self.run.data_root))
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            return {"applicable": False, "reason": str(exc)}
        except Exception as exc:
            from reimplementation.common.errors import ReimplementationError

            if not isinstance(exc, ReimplementationError):
                raise
            return {"applicable": False, "reason": str(exc)}
        return {
            "applicable": True,
            "path": str(path),
            "fit_sampling_seed": payload.get("fit_sampling_seed"),
            "fit_split": payload.get("fit_split"),
            "kept_fit_on_sampling_seed_42": int(payload.get("fit_sampling_seed", -1)) == 42,
        }

    def _write_manifest(self) -> None:
        config = self.run.config
        modules = sorted({spec["module"] for spec in self.plan}) if self.plan else []
        present = {name for name, _module in self.model.named_modules()}
        catalog = {
            "embedding.value_mlps.0": "embedding.value_mlps.0" in present or any(name.startswith("embedding.value_mlps.0.") for name in present),
            "embedding.value_mlps.1": any(name.startswith("embedding.value_mlps.1") for name in present),
            "embedding.value_mlps.2": any(name.startswith("embedding.value_mlps.2") for name in present),
            "embedding.value_mlps.3": any(name.startswith("embedding.value_mlps.3") for name in present),
            "embedding.auxiliary_gate": any(name.startswith("embedding.auxiliary_gate") for name in present),
            "embedding.node_embedding": "embedding.node_embedding.weight" in dict(self.model.named_parameters()),
            "embedding.tod_embedding": "embedding.tod_embedding.weight" in dict(self.model.named_parameters()),
            "embedding.dow_embedding": "embedding.dow_embedding.weight" in dict(self.model.named_parameters()),
            "inflow_statistics.daily_mlp": any(name.startswith("inflow_statistics.daily_mlp") for name in present),
            "inflow_statistics.hourly_mlp": any(name.startswith("inflow_statistics.hourly_mlp") for name in present),
            "adaptive": any(name.startswith("adaptive.") or name == "adaptive" for name in present),
            "blocks.0.temporal": any(name.startswith("blocks.0.temporal") for name in present),
            "blocks.0.spatial": any(name.startswith("blocks.0.spatial") for name in present),
            "blocks.0.ffn": any(name.startswith("blocks.0.ffn") for name in present),
            **({key: any(name.startswith(key) for name in present)
                for key in ("router", "blocks.0.ffn.shared", "head.linears.0", "head.linears.1")}
               if self.model.routed else {}),
            "blocks.0.ffn.experts.0": any(name.startswith("blocks.0.ffn.experts.0") for name in present),
            "blocks.0.ffn.experts.1": any(name.startswith("blocks.0.ffn.experts.1") for name in present),
            "blocks.0.ffn.experts.2": any(name.startswith("blocks.0.ffn.experts.2") for name in present),
            "blocks.0.ffn.experts.3": any(name.startswith("blocks.0.ffn.experts.3") for name in present),
            "blocks.1.temporal": any(name.startswith("blocks.1.temporal") for name in present),
            "blocks.1.spatial": any(name.startswith("blocks.1.spatial") for name in present),
            "blocks.1.ffn": any(name.startswith("blocks.1.ffn") for name in present),
            "stock_head": any(name == "stock_head" or name.startswith("stock_head.") for name in present),
            "embedding.value_experts": any(name.startswith("embedding.value_experts") for name in present),
            "head.expert_proj": any(name.startswith("head.expert_proj") for name in present),
            "head": any(name.startswith("head") for name in present),
            "projection": any(name.startswith("projection") for name in present),
        }
        if getattr(self.model, "softmix", False):
            catalog["blocks.0.ffn.router"] = "blocks.0.ffn.router" in present
        payload = {
            "run_id": self._run_id(),
            "code_version": CODE_VERSION,
            "git_revision": _git_revision(),
            "monitor_enabled": self.enabled,
            "monitor_schema_version": int(config.get("monitor_schema_version", 2)),
            "monitor_source": config.get("monitor_source"),
            "monitor_legacy_level": config.get("monitor_legacy_level"),
            "monitor_level": self.level,
            "monitor_collection": "full_former_levels_1_to_4" if self.enabled else "off",
            "monitor_module_interval": self.interval,
            "monitor_mechanism_epochs": self.mechanism_epochs,
            "monitor_probe_size": self.probe_size,
            "dataset_id": config.get("dataset_id"),
            "experiment_id": config.get("experiment_id"),
            "train_sampling_seed": int(config.get("train_sampling_seed", 42)),
            "model_seed": int(config.get("model_seed", config.get("seed", 42))),
            "evaluation_sampling_seeds": [int(item) for item in config.get("evaluation_sampling_seeds", [])],
            "train_data_sha256": self.train_data_sha256,
            "input_scaler": self._input_scaler_note(),
            **(
                {
                    "input_normalization": self.run.input_normalization.record(),
                    "model_input_note": (
                        "Probe batches and the training loader pass x_raw divided by the fixed channel divisors. "
                        "The stored NPZ Z-score is not fed to the model."
                        if self._fixed_input()
                        else "Probe batches and the training loader pass the mixed normalization of x_raw. "
                        "The stored NPZ Z-score is checked, then not fed to the model."
                    ),
                }
                if self._mixed_input() or self._fixed_input()
                else {}
            ),
            "normalization_sha256": self.run.package.get("state_normalization_sha256"),
            "split_manifest_sha256": self.run.package.get("split_manifest_sha256"),
            "thresholds": {
                "near_zero_abs": NEAR_ZERO,
                "gate_low": GATE_LOW,
                "gate_high": GATE_HIGH,
                "update_eps": UPDATE_EPS,
                "quantile_cap": QUANTILE_CAP,
                "silu_derivative_lt": 0.01,
                "speed_bins_kmh": ["0-20", "20-40", "40-60", "60+"],
                "count_bins": ["0", "1", "2-4", "5+"],
                "clip_grad_norm": config.get("clip_grad_norm"),
            },
            "units": {
                "speed": "km/h raw average_speed_raw",
                "count": "道路在该 5 分钟内贡献的有效逐秒 FCD 快照条数；同一辆车可以贡献多条。count=0 的速度是填充值，单独成列",
                "states": "vehicle counts",
                "slot": "5-minute index within the day",
                "day_index": "weekday, Monday=0; the calendar date comes from the split manifest",
            },
            "field_notes": {
                "pred_raw_in_prediction_npz": "physical units of the final prediction after projection",
                "raw_pred_physical": "physical units of the head output before projection",
                "forward_with_aux.raw_pred": "normalized head output",
                "forward_with_aux.final_pred": "normalized output of forward",
                "correction_weights": "softmax correction weights, not a traffic state",
                "diagnostic_records": "analysis only; they do not change the optimizer or the selected checkpoint",
                "update_samples": "measured gradients and AdamW displacements at sampled batches; modules are in the jsonl and update_modules.csv",
                "moment_lags": "adaptive-update difference carried by AdamW moments after one anchor step; lag cap is not disappearance",
            },
            "modules_tracked": modules,
            "module_applicable": catalog,
            "query_roads": [
                {"index": index, "edge_id": self.node_ids[index] if index < len(self.node_ids) else None}
                for index in self.road_index
            ],
            "probes": self.probes,
            "validation_probe_sampling_seed": VAL_PROBE_SEED,
            "task_gradient_parameter": (
                {
                    "flow": "blocks.0.ffn.w_out.weight",
                    "stock": "blocks.1.ffn.w_out.weight",
                    "note": "separate branch output projections, not one shared backbone",
                }
                if str(getattr(self.model.config, "tsf_mode", "shared")) == "flow_stock_parallel"
                else "blocks.0.ffn.shared.w_out.weight" if hasattr(self.model.blocks[0].ffn, "shared")
                else "blocks.0.ffn.w_out.weight"
            ),
            "levels": {
                "1": "every epoch health record",
                "2": "epoch 1 and every monitor_module_interval: one real train step plus fixed eval probes",
                "3": "mechanism epochs, initialization, and the restored best checkpoint",
                "4": "after the best checkpoint is selected and official predictions exist",
            },
            "update_monitor": self._update_monitor_manifest(),
        }
        if getattr(self.model, "softmix", False):
            payload["task_gradient_parameter"] = [f"blocks.0.ffn.experts.{e}.w_out.weight" for e in range(4)]
            payload["road_ffn_fusion"] = dict(
                identity=config["road_class_identity"], mode=config["road_class_ffn_fusion"],
                expert_index="excluded class in parameter, gradient, optimizer and spectrum tables",
                head="shared, hooks observe each allowed branch before mixing", value="shared",
                direct_gradients="fixed train probe, class contribution to physical fused objective, L2",
            )
        if config.get("loo_role"):
            payload["road_ffn_fusion"].update(role=config["loo_role"], evidence="loo_v3",
                head="private" if config["road_class_expert_head"] else "shared",
                direct_gradients="S1 candidate J per class, otherwise frozen")
            if self.model.router_only:
                payload["task_gradient_parameter"] = ["blocks.0.ffn.router.weight"]
        atomic_write_json(self.directory / "manifest.json", _py(payload))

    def _health(self, epoch_index, row, train_seconds, val_seconds, train_samples, validation_seeds) -> None:
        missing = []
        per_seed = {}
        total_windows = 0
        counted_seeds = 0
        if not isinstance(validation_seeds, Mapping) or not validation_seeds:
            missing.append("validation_seeds")
        else:
            for seed, metrics in validation_seeds.items():
                if not isinstance(metrics, Mapping):
                    missing.append(f"validation_seed_{seed}")
                    continue
                inflow = metrics.get("inflow_mae")
                count = metrics.get("sample_count")
                per_seed[str(seed)] = {
                    "inflow_mae": None if inflow is None else float(inflow),
                    "sample_count": None if count is None else int(count),
                }
                if inflow is None:
                    missing.append(f"validation_seed_{seed}_inflow_mae")
                if count is None:
                    missing.append(f"validation_seed_{seed}_sample_count")
                else:
                    total_windows += int(count)
                    counted_seeds += 1
        state_mae = {}
        for name in self.run.channel_names:
            key = f"val_{name}_mae"
            if key in row:
                state_mae[name] = float(row[key])
            else:
                state_mae[name] = None
                missing.append(key)
        norms = np.asarray([value for value in self._norms if math.isfinite(value)], dtype=np.float64)
        scales = np.asarray(self._scales, dtype=np.float64)
        def _quantile(values: np.ndarray, probability: float) -> float | None:
            if values.size == 0:
                return None
            return float(np.quantile(values, probability))
        step_count = len(self._norms)
        record = {
            "kind": "health",
            "run_id": self._run_id(),
            "epoch_index": int(epoch_index),
            "epoch_no": int(epoch_index) + 1,
            "phase": "epoch",
            "learning_rate": row.get("learning_rate"),
            "train_loss": row.get("train_loss"),
            "loss_components": {
                key: row.get(key)
                for key in row
                if key.startswith("train_") and key not in {"train_loss", "train_batches"}
            },
            "grad_norm_mean": None if norms.size == 0 else float(norms.mean()),
            "grad_norm_max": None if norms.size == 0 else float(norms.max()),
            "grad_norm_p50": _quantile(norms, 0.50),
            "grad_norm_p90": _quantile(norms, 0.90),
            "grad_norm_p95": _quantile(norms, 0.95),
            "grad_norm_p99": _quantile(norms, 0.99),
            "grad_norm_finite_count": int(self._finite_norms),
            "train_step_count": int(step_count),
            "optimizer_updates": int(self._updates),
            "grad_norm_over_clip_fraction": None if step_count == 0 else self._over_clip / step_count,
            "reference_over_5_fraction": None if step_count == 0 else self._reference_over / step_count,
            "clip_scale_mean": None if scales.size == 0 else float(scales.mean()),
            "optimizer_steps_skipped": self._skipped,
            "clip_grad_norm": self.run.config.get("clip_grad_norm"),
            "train_seconds": float(train_seconds),
            "val_seconds": float(val_seconds),
            "train_samples": int(train_samples),
            "train_windows_per_sec": None if train_seconds <= 0 else float(train_samples) / float(train_seconds),
            "val_windows": total_windows,
            "val_seed_count": counted_seeds,
            "val_windows_per_sec": None if val_seconds <= 0 or counted_seeds == 0 else float(total_windows) / float(val_seconds),
            "selection_value": row.get("selection_value"),
            "val_state_mae": state_mae,
            "val_inflow_mae_per_seed": per_seed,
            "rss_mb": _rss_mb(),
            "monitor_seconds_cumulative": self.monitor_seconds,
            "missing": missing,
        }
        from reimplementation.common.experiment_protocol import peak_memory_mb

        record.update(peak_memory_mb(self._device()))
        record["gpu_peak_scope"] = "since train start; not reset per epoch, so official history peaks stay comparable"
        if self._device().type == "cuda":
            record["gpu_allocated_mb"] = float(torch.cuda.memory_allocated(self._device())) / (1024.0 * 1024.0)
            record["gpu_reserved_mb"] = float(torch.cuda.memory_reserved(self._device())) / (1024.0 * 1024.0)
        else:
            record["gpu_allocated_mb"] = None
            record["gpu_reserved_mb"] = None
            missing.append("gpu_memory")
        if norms.size == 0:
            missing.append("grad_norm")
        record["missing"] = missing
        _append_jsonl(self.directory / "health.jsonl", record)
        self.health_epochs.append(int(epoch_index))

    def _write_module_stats(self, epoch_index: int, activation: Mapping[str, Any]) -> None:
        base = {
            "kind": "module",
            "run_id": self._run_id(),
            "epoch_index": int(epoch_index),
            "epoch_no": int(epoch_index) + 1,
            "phase": "epoch",
        }
        groups: dict[str, list[dict[str, Any]]] = {}
        for record in self._pending or []:
            groups.setdefault(record["module"], []).append(record)
            _append_jsonl(self.directory / "module_stats.jsonl", {**base, **record})
        for module, records in groups.items():
            relatives = [float(item["relative_update"]) for item in records]
            _append_jsonl(
                self.directory / "module_stats.jsonl",
                {
                    **base,
                    "module": module,
                    "parameter": None,
                    "source": "train_step_rollup",
                    "element_count": int(sum(item["element_count"] for item in records)),
                    "parameter_count": len(records),
                    "relative_update_mean": float(np.mean(relatives)),
                    "grad_missing_count": int(sum(bool(item["grad_missing"]) for item in records)),
                    "zero_denominator_count": int(sum(bool(item["zero_denominator"]) for item in records)),
                },
            )
        for module, stats in activation.get("activations", {}).items():
            _append_jsonl(
                self.directory / "module_stats.jsonl",
                {
                    **base,
                    "module": module,
                    "source": "probe_eval",
                    "sample_count": stats.get("probe_count"),
                    "activation": stats,
                },
            )
        arrays = {key: value for key, value in self._channel.items()}
        for name, values in activation.get("channels", {}).items():
            arrays[f"actvar__{name.replace('.', '_')}"] = values
        for name, values in self._channel.items():
            arrays[f"gradrms__{name.replace('.', '_')}"] = values
        if arrays:
            epoch_no = int(epoch_index) + 1
            atomic_write_npz(self.directory / "channels" / f"epoch_{epoch_no:03d}.npz", **arrays)
        self.module_epochs.append(int(epoch_index))

    def _input_mode(self) -> str:
        spec = getattr(self.run, "input_normalization", None)
        return str(getattr(spec, "mode", "") or "")

    def _mixed_input(self) -> bool:
        return self._input_mode() == MIXED_MODE

    def _fixed_input(self) -> bool:
        return self._input_mode() == FIXED_DIVISOR_MODE

    def _write_model_input_audit(self) -> None:
        """Prove probe tensors are the model input, not an untouched stored Z-score."""
        if self._fixed_input():
            self._write_fixed_divisor_audit()
            return
        spec = self.run.input_normalization
        if not any(self.probes.values()):
            raise RuntimeError("mixed normalization monitoring has no probes")
        rows = []
        for split, probes in self.probes.items():
            root = Path(self.run.data_root) if split == "train" else Path(self._val_root)
            for probe in probes:
                incoming = root / self.run.rate / split / str(probe["date"]) / f"{self.run.task.input_type}.npz"
                outgoing = root / self.run.rate / split / str(probe["date"]) / f"{self.run.task.target_type}.npz"
                loaded = load_probe_window(incoming, outgoing, int(probe["local_index"]), spec)
                diff = stored_zscore_diff(loaded["x"], loaded["stored_x"])
                assert_mixed_differs_from_stored_zscore(diff)
                if split == "train":
                    item = self.run.datasets["train"][int(probe["sample_index"])]
                    model_x = item["x"].detach().cpu().numpy()
                    raw = item["x_raw"].detach().cpu().numpy()
                    if float(np.max(np.abs(model_x.astype(np.float64) - np.asarray(loaded["x"], dtype=np.float64)))) > 1e-6:
                        raise RuntimeError(f"{probe['probe_id']} training batch is not the mixed normalization of x_raw")
                    if float(np.max(np.abs(raw.astype(np.float64) - np.asarray(loaded["x_raw"], dtype=np.float64)))) > 0.0:
                        raise RuntimeError(f"{probe['probe_id']} training x_raw was replaced")
                rows.append(
                    {
                        "probe_id": probe["probe_id"],
                        "split": split,
                        "sampling_seed": int(probe["sampling_seed"]),
                        "source": "tensor_passed_to_model",
                        "diff_from_stored_zscore": diff,
                    }
                )
        atomic_write_json(
            self.directory / "model_input_audit.json",
            {"mode": spec.mode, "parameter_id": spec.parameter_id, "probes": rows},
        )

    def _write_fixed_divisor_audit(self) -> None:
        """Check probe ``x`` is ``x_raw / divisors`` and was not rewritten in place."""
        spec = self.run.input_normalization
        divisors = np.asarray(spec.divisors, dtype=np.float64)
        if not any(self.probes.values()):
            raise RuntimeError("fixed divisor monitoring has no probes")
        rows = []
        max_error = 0.0
        for split, probes in self.probes.items():
            root = Path(self.run.data_root) if split == "train" else Path(self._val_root)
            for probe in probes:
                incoming = root / self.run.rate / split / str(probe["date"]) / f"{self.run.task.input_type}.npz"
                outgoing = root / self.run.rate / split / str(probe["date"]) / f"{self.run.task.target_type}.npz"
                loaded = load_probe_window(incoming, outgoing, int(probe["local_index"]), spec)
                raw = np.asarray(loaded["x_raw"], dtype=np.float64)
                model = np.asarray(loaded["x"], dtype=np.float64)
                error = float(np.max(np.abs(model - raw / divisors)))
                max_error = max(max_error, error)
                if error > 1e-5:
                    raise RuntimeError(f"{probe['probe_id']} fixed divisor error {error}")
                if split == "train":
                    item = self.run.datasets["train"][int(probe["sample_index"])]
                    model_x = item["x"].detach().cpu().numpy()
                    item_raw = item["x_raw"].detach().cpu().numpy()
                    if float(np.max(np.abs(model_x.astype(np.float64) - model))) > 1e-5:
                        raise RuntimeError(f"{probe['probe_id']} training batch is not x_raw / divisors")
                    if float(np.max(np.abs(item_raw.astype(np.float64) - raw))) > 0.0:
                        raise RuntimeError(f"{probe['probe_id']} training x_raw was replaced")
                rows.append(
                    {
                        "probe_id": probe["probe_id"],
                        "split": split,
                        "sampling_seed": int(probe["sampling_seed"]),
                        "source": "tensor_passed_to_model",
                        "max_abs_divisor_error": error,
                        "channels": list(self.run.task.input_channels),
                        "divisors": [float(item) for item in spec.divisors],
                    }
                )
        atomic_write_json(
            self.directory / "model_input_audit.json",
            {
                "mode": spec.mode,
                "divisors": [float(item) for item in spec.divisors],
                "max_abs_divisor_error": max_error,
                "probes": rows,
            },
        )

    def _observation_spans(self, window_root: Path, split: str) -> list[dict[str, Any]]:
        if self.run.task.name == "AFRStack2I":
            return self.run.input_normalization.spans(split)
        if int(self.run.config.get("forecast_horizon") or 0) == 1:
            from MSTT.data.forecast import forecast_index_spans

            return forecast_index_spans(
                window_root, self.run.rate, split, str(self.run.config["forecast_sample_protocol"]),
            )
        return _day_spans(window_root, self.run.rate, split, self.run.task.target_type)

    def _probe_batch(self, probe: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if probe["split"] == "train" and hasattr(self, "retained_train"):
            return self.retained_train[probe["sample_index"]]
        batch = self._read_probe(probe)
        if getattr(self.model, "routed", False):
            from MSTT.functional_routing import bits
            fixed = bits(self.run.graph_info["node_ids"], probe["date"], probe["target_slot"])
            batch["fixed_route_ids"] = torch.from_numpy(fixed)[None]
        return batch

    def _read_probe(self, probe):
        inline = probe.get("batch")
        if inline is not None:
            return {key: value.clone() if torch.is_tensor(value) else value for key, value in inline.items()}
        split = str(probe["split"])
        forecast = int(self.run.config.get("forecast_horizon") or 0) == 1
        ram_probe = (getattr(self.run, "validation_cache", None) is not None
                     and split in self.run.datasets and probe.get("sampling_seed") == 42)
        if self.run.task.name == "AFRStack2I":
            if split not in self.run.datasets:
                self.run.datasets.update(self.run._open_splits((split,)))
            ram_probe = probe["sampling_seed"] == self.run.datasets[split].seed
        if split == "train" or ram_probe or (forecast and split in getattr(self.run, "datasets", {})):
            item = self.run.datasets[split][int(probe["sample_index"])]
            batch = {}
            for key, value in item.items():
                tensor = value if torch.is_tensor(value) else torch.tensor(value)
                if key in {"day_index", "window_start_slot", "history_end_slot", "target_slot", "sample_index"}:
                    batch[key] = tensor.reshape(1).long()
                else:
                    batch[key] = tensor.unsqueeze(0)
            batch["sample_index"] = torch.tensor([int(probe["sample_index"])], dtype=torch.long)
            return batch
        root = self._val_root
        date = str(probe["date"])
        local = int(probe["local_index"])
        incoming = root / self.run.rate / split / date / f"{self.run.task.input_type}.npz"
        outgoing = root / self.run.rate / split / date / f"{self.run.task.target_type}.npz"
        loaded = load_probe_window(
            incoming,
            outgoing,
            local,
            getattr(self.run, "input_normalization", None),
        )
        batch = {
            "x": torch.from_numpy(np.array(loaded["x"], dtype=np.float32, copy=True)).unsqueeze(0),
            "x_raw": torch.from_numpy(np.array(loaded["x_raw"], dtype=np.float32, copy=True)).unsqueeze(0),
            "y": torch.from_numpy(np.array(loaded["y"], dtype=np.float32, copy=True)).unsqueeze(0),
            "y_raw": torch.from_numpy(np.array(loaded["y_raw"], dtype=np.float32, copy=True)).unsqueeze(0),
            "day_index": torch.tensor([int(loaded["day_index"])], dtype=torch.long),
            "window_start_slot": torch.tensor([int(loaded["window_start_slot"])], dtype=torch.long),
            "target_slot": torch.tensor([int(loaded["target_slot"])], dtype=torch.long),
            "sample_index": torch.tensor([int(probe["sample_index"])], dtype=torch.long),
        }
        if str(self.run.config.get("time_layout") or "tod_dow") != "tod_dow":
            from MSTT.time_calendar import load_calendar

            batch["day_type"] = torch.tensor([int(load_calendar()[date]["arranged_rest"])], dtype=torch.long)
        return batch

    def _install_hooks(self) -> None:
        self._remove_hooks()
        self._hook_stats = {}
        self._hook_channels = {}

        def make(name):
            def hook(_module, _inputs, output):
                if not self._accept_hooks or not torch.is_tensor(output):
                    return
                self._hook_stats.setdefault(name, []).append(_tensor_summary(output))
                variance = _channel_variance(output)
                if variance is not None:
                    self._hook_channels.setdefault(name, []).append(variance)

            return hook

        tracked_roots = {
            "embedding.auxiliary_gate",
            "blocks.0.temporal",
            "blocks.0.spatial",
            "blocks.0.ffn",
            "blocks.1.temporal",
            "blocks.1.spatial",
            "blocks.1.ffn",
            "stock_head",
            "head",
            "head.expert_proj",
            "embedding.value_experts",
            "projection",
        }
        if getattr(self.model, "softmix", False):
            tracked_roots.update(f"blocks.0.ffn.experts.{e}" for e in range(4))
        for name, module in self.model.named_modules():
            tracked = _logical_module(name)
            if tracked == name or name in tracked_roots:
                if isinstance(module, (nn.Linear, nn.Sequential, AuxiliaryStateGate, IndependentAuxiliaryStateGate)) or name in tracked_roots:
                    self._hooks.append(module.register_forward_hook(make(name)))

    def _remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks = []

    def _probe_pass(self, epoch_index: int | None, phase: str, *, mechanisms: bool = False) -> dict[str, Any]:
        started = self._clock()
        was_training = self.model.training
        self._install_hooks()
        details = []
        try:
            self.model.eval()
            probes = [(probe, "validation") for probe in self.probes.get("validation", [])]
            probes.extend((probe, "train") for probe in self.probes.get("train", []))
            with torch.no_grad():
                for probe, _split in probes:
                    details.append(self._one_probe(probe, mechanisms=mechanisms))
        finally:
            self._remove_hooks()
            self.model.train(was_training)
        activations = {}
        channels = {}
        for name, rows in self._hook_stats.items():
            module = _logical_module(name)
            usable = [row for row in rows if not row.get("missing") and row.get("mean") is not None]
            activations[module] = {
                "probe_count": len(rows),
                "missing": not bool(usable),
                "mean": None if not usable else float(np.mean([row["mean"] for row in usable])),
                "rms": None if not usable else float(np.mean([row["rms"] for row in usable])),
                "variance": None if not usable else float(np.mean([row["variance"] for row in usable])),
                "near_zero_fraction": None if not usable else float(np.mean([row["near_zero_fraction"] for row in usable])),
                "p05": None if not usable else float(np.mean([row["p05"] for row in usable])),
                "p50": None if not usable else float(np.mean([row["p50"] for row in usable])),
                "p95": None if not usable else float(np.mean([row["p95"] for row in usable])),
            }
        for name, arrays in self._hook_channels.items():
            channels[name] = np.mean(np.stack(arrays, axis=0), axis=0).astype(np.float32)
        self._write_ffn_capacity(epoch_index, details)
        self.monitor_seconds += self._clock() - started
        return {"phase": phase, "epoch_index": epoch_index, "probes": details, "activations": activations, "channels": channels}

    def _write_ffn_capacity(self, epoch_index: int | None, details: list[dict]) -> None:
        for detail in details:
            if detail.get("tsf_mode") == "flow_stock_parallel":
                branches = detail.get("branches") or {}
                for label in ("flow", "stock"):
                    record = branches.get(label) or {}
                    stats = record.get("ffn_capacity")
                    if not isinstance(stats, dict):
                        continue
                    self._append_ffn_capacity(
                        epoch_index, detail, stats, branch=label, block=record.get("block"),
                    )
                continue
            stats = detail.get("ffn_capacity")
            if not isinstance(stats, dict):
                continue
            self._append_ffn_capacity(epoch_index, detail, stats)

    def _append_ffn_capacity(
        self,
        epoch_index: int | None,
        detail: Mapping[str, Any],
        stats: Mapping[str, Any],
        *,
        branch: str | None = None,
        block: str | None = None,
    ) -> None:
        row = {
            "kind": "ffn_capacity",
            **({"road_softmix": detail["road_softmix"]} if "road_softmix" in detail else {}),
            "run_id": self._run_id(),
            "epoch_index": None if epoch_index is None else int(epoch_index),
            "epoch_no": None if epoch_index is None else int(epoch_index) + 1,
            "phase": "probe",
            "probe_id": detail.get("probe_id"),
            "split": detail.get("split"),
            "sampling_seed": detail.get("sampling_seed"),
            **stats,
        }
        if branch is not None:
            row["branch"] = branch
            row["block"] = block
        _append_jsonl(self.directory / "ffn_capacity.jsonl", row)

    def _capture_parallel_passes(self) -> tuple[dict[str, dict[str, torch.Tensor]], list[Any]]:
        """Read each branch's tensors from the one real forward. These hooks are not activation logs."""
        captured: dict[str, dict[str, torch.Tensor]] = {"flow": {}, "stock": {}}
        handles = []

        def pre(bucket, key):
            def hook(_module, inputs):
                bucket[key] = inputs[0].detach()

            return hook

        def post(bucket, key):
            def hook(_module, _inputs, output):
                if torch.is_tensor(output):
                    bucket[key] = output.detach()

            return hook

        for label, block in (("flow", self.model.blocks[0]), ("stock", self.model.blocks[1])):
            bucket = captured[label]
            handles.extend((
                block.temporal.register_forward_pre_hook(pre(bucket, "temporal_in")),
                block.spatial.register_forward_pre_hook(pre(bucket, "spatial_in")),
                block.ffn_norm.register_forward_pre_hook(pre(bucket, "ffn_before")),
                block.ffn_norm.register_forward_hook(post(bucket, "ffn_in")),
                block.ffn.register_forward_hook(post(bucket, "ffn_out")),
                block.register_forward_hook(post(bucket, "block_output")),
            ))
        return captured, handles

    def _one_probe_parallel(self, probe: Mapping[str, Any], *, return_arrays: bool = False, mechanisms: bool = False) -> dict[str, Any]:
        """Merged four-state probe. Branch statistics stay labeled flow or stock."""
        batch = self._probe_batch(probe)
        device = self._device()
        moved = {key: value.to(device) for key, value in batch.items()}
        tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
        from MSTT.trainer import _day_type

        day_type = _day_type(self.model, moved)
        passes = None
        self._accept_hooks = True
        handles: list[Any] = []
        try:
            passes, handles = self._capture_parallel_passes()
            branch = self.model.parallel_branch_forward(
                moved["x"], tod, dow, observed_raw=moved.get("x_raw"), day_type=day_type,
            )
            embedded = branch["embedded"]
            outputs = branch["outputs"]
        finally:
            for handle in handles:
                handle.remove()
            self._accept_hooks = False
        if passes is None:
            raise RuntimeError("parallel probe did not capture branch tensors")
        missing = [
            f"{label}.{key}"
            for label, bucket in passes.items()
            for key in ("temporal_in", "spatial_in", "ffn_before", "ffn_in", "ffn_out", "block_output")
            if key not in bucket
        ]
        if missing:
            raise RuntimeError(f"parallel probe missed tensors from the real forward: {missing}")
        detail = {
            "probe_id": probe["probe_id"],
            "split": probe["split"],
            "sampling_seed": probe["sampling_seed"],
            "date": probe["date"],
            "sample_index": probe["sample_index"],
            "target_slot": probe["target_slot"],
            "tsf_mode": "flow_stock_parallel",
            "embedding_parts": _embedding_part_report(self.model, embedded),
            "projection_feature_source": "blocks.0 last hidden step",
            "raw_channel_order": ["inflow", "outflow", "accumulation_start", "accumulation_end"],
        }
        branches = {}
        for label, block_index, outputs_named in (
            ("flow", 0, ["inflow", "outflow"]),
            ("stock", 1, ["accumulation_start", "accumulation_end"]),
        ):
            passed = passes[label]
            block = self.model.blocks[block_index]
            record = {
                "role": label,
                "block": f"blocks.{block_index}",
                "head": "head" if label == "flow" else "stock_head",
                "outputs": outputs_named,
            }
            try:
                from MSTT.monitor_ffn_capacity import summarize_ffn_capacity

                record["ffn_capacity"] = summarize_ffn_capacity(
                    block.ffn, passed["ffn_in"], passed["ffn_out"], passed["ffn_before"], passed["block_output"],
                )
            except Exception as exc:
                record["ffn_capacity"] = {"applicable": False, "reason": repr(exc)}
                self.anomalies.append(f"ffn_capacity {label} probe: {exc!r}")
            if mechanisms or return_arrays:
                record.update(
                    temporal=_temporal_attention(block.temporal, passed["temporal_in"], self.road_index),
                    spatial=_spatial_attention(block.spatial, passed["spatial_in"], self.road_index, QUERY_TIMES),
                    response=self._response_report(passed["ffn_in"], moved, ffn=block.ffn),
                )
            branches[label] = record
        detail["branches"] = branches
        detail["ffn_capacity"] = {
            "applicable": False,
            "reason": "flow and stock FFN statistics are under branches.flow and branches.stock",
        }
        if mechanisms or return_arrays:
            detail.update(
                gate=self._gate_report(moved, outputs),
                projection=self._projection_report(moved, outputs),
                response={"applicable": False, "reason": "per-branch response is under branches.flow.response and branches.stock.response"},
                tsf_io_gate={"applicable": False, "field": "tsf_io_gate", "reason": "flow_stock_parallel does not combine with tsf_io_gate"},
                joint_projection={"applicable": False, "field": "joint_obs_lower_bound", "reason": "flow_stock_parallel does not combine with joint_obs_lower_bound"},
            )
        if return_arrays:
            final = self.run.criterion.denormalize(outputs["final_pred"]).detach()
            raw_physical = self.run.criterion.denormalize(outputs["raw_pred"]).detach()
            observed = moved["x_raw"][:, -1].detach()
            gate_mean = None
            gate_abs_deviation = None
            gate = getattr(self.model.embedding, "auxiliary_gate", None)
            if gate is not None and int(moved["x"].shape[-1]) >= 6 and self.run.config.get("observation_mode") != "prior":
                gate_values = gate(moved["x"][:, -1, :, 4:6]).detach().float().cpu().numpy()[0]
                gate_mean = gate_values.mean(axis=-1)
                gate_abs_deviation = np.abs(gate_values - 1.0).mean(axis=-1)
            detail["_arrays"] = {
                "pred": final[0].float().cpu().numpy(),
                "true": moved["y_raw"][:, -1].detach().float().cpu().numpy(),
                "correction": (final - raw_physical)[0].float().cpu().numpy(),
                "count": None if observed.shape[-1] < 6 else observed[0, :, 5].float().cpu().numpy(),
                "speed": None if observed.shape[-1] < 6 else observed[0, :, 4].float().cpu().numpy(),
                "gate_mean": gate_mean,
                "gate_abs_deviation": gate_abs_deviation,
            }
        if self._mixed_input() or self._fixed_input():
            values = moved["x"].detach().float()
            detail["model_input"] = {
                "source": "tensor_passed_to_model",
                "channels": [
                    {
                        "channel": name,
                        "mean": float(values[..., index].mean()),
                        "std": float(values[..., index].std(unbiased=False)),
                        "min": float(values[..., index].min()),
                        "max": float(values[..., index].max()),
                    }
                    for index, name in enumerate(self.run.task.input_channels)
                ],
            }
        return detail

    def _one_probe(self, probe: Mapping[str, Any], *, return_arrays: bool = False, mechanisms: bool = False) -> dict[str, Any]:
        if str(getattr(self.model.config, "tsf_mode", "shared")) == "flow_stock_parallel":
            return self._one_probe_parallel(probe, return_arrays=return_arrays, mechanisms=mechanisms)
        batch = self._probe_batch(probe)
        device = self._device()
        moved = {key: value.to(device) for key, value in batch.items()}
        tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
        from MSTT.trainer import _day_type

        day_type = _day_type(self.model, moved)
        self._accept_hooks = True
        try:
            embedded = self.model._embed_shared(moved["x"], tod, dow, day_type=day_type)
            embedding_parts = _embedding_part_report(self.model, embedded)
            block = self.model.blocks[0]
            trace = None
            if getattr(self.model, "softmix", False):
                from MSTT.model.road_softmix import softmix_forward

                trace = {}
                if self.model.config.road_class_expert_head:
                    from MSTT.model.road_independent import independent_forward
                    outputs = independent_forward(self.model, embedded, moved.get("x_raw"), probe=trace)
                else:
                    outputs = softmix_forward(self.model, embedded, moved.get("x_raw"), probe=trace)
                temporal_in, spatial_in, ffn_in = trace["temporal_in"], trace["spatial_in"], trace["z"]
            else:
                temporal_in = block.temporal_norm(embedded)
                temporal_out = block.temporal(temporal_in)
                hidden = embedded + block.dropout(temporal_out)
                spatial_in = block.spatial_norm(hidden)
                spatial_out = block.spatial(spatial_in)
                hidden = hidden + block.dropout(spatial_out)
                ffn_in = block.ffn_norm(hidden)
                ffn_before = hidden
            if self.model.routed:
                from MSTT.model.functional_routing import branches
                pair = branches(self.model, hidden, moved["fixed_route_ids"])
                ffn_out = pair.history(pair.residuals)
                hidden = block_output = pair.history(pair.hidden)
                tsf_gate = None
                outputs = pair.selected()
                raw = outputs["raw_pred"]
            elif trace is None:
                ffn_out = block.ffn(ffn_in)
                block_output = hidden + block.dropout(ffn_out)
                hidden, tsf_gate = self.model.apply_io_gate(embedded, block_output)
                raw = self.model.head(hidden)
                outputs = {"raw_pred": raw, "final_pred": raw}
                if self.model.projection is not None:
                    outputs = self.model.projection(hidden, raw, observed_raw=moved.get("x_raw"))
        finally:
            self._accept_hooks = False
        detail = {
            "probe_id": probe["probe_id"],
            "split": probe["split"],
            "sampling_seed": probe["sampling_seed"],
            "date": probe["date"],
            "sample_index": probe["sample_index"],
            "target_slot": probe["target_slot"],
            "embedding_parts": embedding_parts,
        }
        try:
            from MSTT.monitor_ffn_capacity import summarize_ffn_capacity

            if trace is not None:
                from MSTT.monitor_road_experts import softmix_summary

                if "weights" in trace:
                    detail["road_softmix"] = softmix_summary(block.ffn, trace, self.run.criterion, outputs)
                if "candidate_coefficients" in outputs:
                    from MSTT.loo_training import projection_report
                    detail["branches"] = projection_report(self.run, block.ffn, outputs)
                detail["ffn_capacity"] = dict(applicable=True, scope="allowed roads per expert", experts=[
                    dict(excluded_class=e, **summarize_ffn_capacity(
                        block.ffn.experts[e], ffn_in.index_select(2, index), delta,
                        trace["spatial"].index_select(2, index), branch,
                    )) for e, (index, delta, branch, _) in enumerate(trace["branches"])
                ])
            else:
                detail["ffn_capacity"] = summarize_ffn_capacity(
                    block.ffn, ffn_in, ffn_out, ffn_before, block_output,
                )
        except Exception as exc:
            if trace is not None:
                raise
            detail["ffn_capacity"] = {"applicable": False, "reason": repr(exc)}
            self.anomalies.append(f"ffn_capacity probe: {exc!r}")
        if mechanisms or return_arrays:
            detail.update(
                temporal=_temporal_attention(block.temporal, temporal_in, self.road_index),
                spatial=_spatial_attention(block.spatial, spatial_in, self.road_index, QUERY_TIMES),
                gate=self._gate_report(moved, outputs),
                projection=self._projection_report(moved, outputs),
                response=self._response_report(ffn_in, moved),
            )
            if trace is not None:
                detail["tsf_io_gate"] = {"applicable": False, "reason": "disabled for road FFN fusion"}
                detail["joint_projection"] = {"applicable": False, "reason": "equality projection only"}
            else:
                self._probe_switches(detail, embedded, block_output, tsf_gate, moved, probe, hidden, raw)
        if return_arrays:
            final = self.run.criterion.denormalize(outputs["final_pred"]).detach()
            raw_physical = self.run.criterion.denormalize(outputs["raw_pred"]).detach()
            observed = moved["x_raw"][:, -1].detach()
            gate_mean = None
            gate_abs_deviation = None
            gate = getattr(self.model.embedding, "auxiliary_gate", None)
            if gate is not None and int(moved["x"].shape[-1]) >= 6 and self.run.config.get("observation_mode") != "prior":
                gate_values = gate(moved["x"][:, -1, :, 4:6]).detach().float().cpu().numpy()[0]
                gate_mean = gate_values.mean(axis=-1)
                gate_abs_deviation = np.abs(gate_values - 1.0).mean(axis=-1)
            detail["_arrays"] = {
                "pred": final[0].float().cpu().numpy(),
                "true": moved["y_raw"][:, -1].detach().float().cpu().numpy(),
                "correction": (final - raw_physical)[0].float().cpu().numpy(),
                "count": None if observed.shape[-1] < 6 else observed[0, :, 5].float().cpu().numpy(),
                "speed": None if observed.shape[-1] < 6 else observed[0, :, 4].float().cpu().numpy(),
                "gate_mean": gate_mean,
                "gate_abs_deviation": gate_abs_deviation,
            }
        if self._mixed_input() or self._fixed_input():
            values = moved["x"].detach().float()
            detail["model_input"] = {
                "source": "tensor_passed_to_model",
                "channels": [
                    {
                        "channel": name,
                        "mean": float(values[..., index].mean()),
                        "std": float(values[..., index].std(unbiased=False)),
                        "min": float(values[..., index].min()),
                        "max": float(values[..., index].max()),
                    }
                    for index, name in enumerate(self.run.task.input_channels)
                ],
            }
        return detail

    def _ensure_switch_context(self) -> None:
        if getattr(self, "_switch_ready", False):
            return
        from data_root import data_root
        from MSTT.monitor_io_joint import load_penetration_index, training_inflow_decile_edges

        self._switch_ready = True
        dataset_id = str(self.run.config.get("dataset_id") or "")
        self._penetration_index = load_penetration_index(dataset_id) if dataset_id else {"available": False, "reason": "dataset_id is empty"}
        self._decile_edges = None
        train = self.run.datasets.get("train") if hasattr(self.run, "datasets") else None
        if train is not None and hasattr(train, "x_raw"):
            try:
                self._decile_edges = training_inflow_decile_edges(train.x_raw)
            except (OSError, ValueError, MemoryError) as exc:
                self.anomalies.append(f"training inflow deciles unavailable: {exc!r}")
        self._hourly_mean = None
        stats_path = data_root() / "xuancheng26/training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
        if stats_path.is_file():
            try:
                with np.load(stats_path) as payload:
                    if "hourly_raw" in payload:
                        self._hourly_mean = np.asarray(payload["hourly_raw"])
            except (OSError, ValueError) as exc:
                self.anomalies.append(f"hourly inflow statistics unavailable: {exc!r}")
        graph = getattr(self.run, "graph", None)
        self._graph_src = None
        self._graph_dst = None
        if graph is not None and hasattr(graph, "edge_type"):
            keep = graph.edge_type != 0
            self._graph_src = graph.src[keep].detach().cpu()
            self._graph_dst = graph.dst[keep].detach().cpu()

    def _tsf_gate_report(self, embedded, block_output, gate, batch, probe) -> dict[str, Any]:
        if gate is None:
            return {"applicable": False, "field": "tsf_io_gate", "reason": "tsf_io_gate is off"}
        from MSTT.monitor_io_joint import summarize_tsf_gate

        self._ensure_switch_context()
        annotated = dict(batch)
        annotated["date"] = probe.get("date")
        src = None if self._graph_src is None else self._graph_src.to(gate.device)
        dst = None if self._graph_dst is None else self._graph_dst.to(gate.device)
        return summarize_tsf_gate(
            embedded, block_output, gate, annotated,
            graph_src=src, graph_dst=dst, decile_edges=self._decile_edges,
            hourly_mean=self._hourly_mean, penetration=self._penetration_index,
        )

    def _joint_projection_report(self, hidden, raw, batch) -> dict[str, Any]:
        projection = self.model.projection
        if projection is None or not projection.joint_obs_lower_bound:
            return {"applicable": False, "field": "joint_obs_lower_bound", "reason": "joint lower bound is off"}
        if "x_raw" not in batch or "y_raw" not in batch:
            return {"applicable": False, "field": "joint_obs_lower_bound", "reason": "probe batch is missing x_raw or y_raw"}
        from MSTT.monitor_io_joint import summarize_joint_projection

        return summarize_joint_projection(projection, hidden[:, -1], raw, batch["x_raw"], batch["y_raw"][:, -1])

    def _probe_switches(self, detail, embedded, block_output, tsf_gate, moved, probe, hidden, raw):
        try:
            detail["tsf_io_gate"] = self._tsf_gate_report(embedded, block_output, tsf_gate, moved, probe)
        except Exception as exc:
            detail["tsf_io_gate"] = {"applicable": False, "field": "tsf_io_gate", "reason": repr(exc)}
            self.anomalies.append(f"tsf_io_gate probe: {exc!r}")
        try:
            detail["joint_projection"] = self._joint_projection_report(hidden, raw, moved)
        except Exception as exc:
            detail["joint_projection"] = {"applicable": False, "field": "joint_obs_lower_bound", "reason": repr(exc)}
            self.anomalies.append(f"joint_projection probe: {exc!r}")

    def _write_switch_epoch(self, epoch_index: int) -> None:
        gate_on = self.model.io_gate is not None
        joint_on = self.model.projection is not None and self.model.projection.joint_obs_lower_bound
        if not gate_on and not joint_on:
            return
        started = self._clock()
        was_training = self.model.training
        gate_rows = []
        joint_rows = []
        try:
            self.model.eval()
            with torch.no_grad():
                for probe in self.probes.get("validation", []):
                    batch = self._probe_batch(probe)
                    moved = {key: value.to(self._device()) if torch.is_tensor(value) else value for key, value in batch.items()}
                    tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
                    from MSTT.trainer import _day_type

                    embedded = self.model._embed_shared(moved["x"], tod, dow, day_type=_day_type(self.model, moved))
                    block_output = self.model.blocks[0](embedded)
                    hidden, gate = self.model.apply_io_gate(embedded, block_output)
                    raw = self.model.head(hidden)
                    record = {
                        "epoch_index": int(epoch_index),
                        "probe_id": probe.get("probe_id"),
                        "date": probe.get("date"),
                        "target_slot": probe.get("target_slot"),
                    }
                    if gate_on:
                        gate_rows.append({**record, **self._tsf_gate_report(embedded, block_output, gate, moved, probe)})
                    if joint_on:
                        joint_rows.append({**record, **self._joint_projection_report(hidden, raw, moved)})
        finally:
            self.model.train(was_training)
        for name, rows in (("tsf_io_gate_epochs.jsonl", gate_rows), ("joint_projection_epochs.jsonl", joint_rows)):
            for row in rows:
                _append_jsonl(self.directory / name, row)
        self.monitor_seconds += self._clock() - started

    def _write_best_interventions(self) -> None:
        from reimplementation.common.utils.checkpoint import load_checkpoint
        from MSTT.monitor_io_joint import replay_gate_modes, replay_joint_stages

        loader = self.run.loaders.get("validation")
        if loader is None:
            self.anomalies.append("best_intervention: validation loader is missing")
            return
        if self.model.io_gate is not None:
            _append_jsonl(self.directory / "tsf_io_gate_interventions.jsonl", replay_gate_modes(self.model, loader, self.run))
        projection = self.model.projection
        if projection is None or not projection.joint_obs_lower_bound:
            return
        _append_jsonl(
            self.directory / "joint_projection_stages.jsonl",
            replay_joint_stages(self.model, loader, self.run, checkpoint="best_by_inflow"),
        )
        loss_path = Path(self.run.run_dir) / "best_by_loss_checkpoint.pt"
        if not loss_path.is_file():
            self.anomalies.append("best_intervention: best_by_loss_checkpoint.pt is missing")
            return
        current = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
        try:
            payload = load_checkpoint(loss_path, map_location="cpu")
            self.model.load_state_dict(payload["model_state_dict"])
            _append_jsonl(
                self.directory / "joint_projection_stages.jsonl",
                replay_joint_stages(self.model, loader, self.run, checkpoint="best_by_loss"),
            )
        finally:
            self.model.load_state_dict(current)

    def _switch_module_gradients(self, probe: Mapping[str, Any]) -> dict[str, Any]:
        if self.run.config.get("reconstruction"):
            return {"applicable": False}
        from MSTT.monitor_io_joint import module_grad_norms

        try:
            return module_grad_norms(self.model, self._probe_batch(probe), self.run)
        except Exception as exc:
            if getattr(self.model, "softmix", False):
                raise
            return {"applicable": False, "reason": repr(exc)}

    def _gate_report(self, batch, outputs) -> dict[str, Any]:
        if self.run.config.get("observation_mode") == "prior":
            return {"applicable": False, "reason": "no current gate in prior"}
        gate = getattr(self.model.embedding, "auxiliary_gate", None)
        if gate is None or batch["x"].shape[-1] < 6:
            return {"applicable": False, "reason": "no auxiliary gate"}
        aux = batch["x"][..., 4:6]
        values = gate(aux)
        last = values[:, -1]
        summary = _tensor_summary(last)
        groups = {}
        for index, name in enumerate(STATE_CHANNELS):
            groups[name] = _tensor_summary(last[..., index * 8 : (index + 1) * 8])
        raw = batch["x_raw"][:, -1].detach().float()
        count = raw[..., 5]
        speed = raw[..., 4]
        observed = count > 0
        final = self.run.criterion.denormalize(outputs["final_pred"])
        truth = batch["y_raw"][:, -1].float()
        error = (final - truth).abs()
        return {
            "applicable": True,
            "formula": "g=2*sigmoid(logit)",
            "summary": summary,
            "groups_of_8": groups,
            "abs_deviation_mean": float((last - 1).abs().mean()),
            "fraction_below_0.05": float((last < GATE_LOW).float().mean()),
            "fraction_above_1.95": float((last > GATE_HIGH).float().mean()),
            "count_0": {
                "road_slots": int((~observed).sum()),
                "gate": _tensor_summary(last[~observed]) if int((~observed).sum()) else {"missing": True, "count": 0},
                "speed_note": "speed at count 0 is a fill value and is not summarized as congestion",
                "error_mae": None if int((~observed).sum()) == 0 else float(error[~observed].mean()),
            },
            "count_positive": {
                "road_slots": int(observed.sum()),
                "gate": _tensor_summary(last[observed]) if int(observed.sum()) else {"missing": True, "count": 0},
                "speed_kmh": _tensor_summary(speed[observed]) if int(observed.sum()) else {"missing": True, "count": 0},
                "error_mae": None if int(observed.sum()) == 0 else float(error[observed].mean()),
            },
            "note": SIGMOID_NOTE,
        }

    def _projection_report(self, batch, outputs) -> dict[str, Any]:
        if "candidate_coefficients" in outputs:
            from MSTT.loo_training import projection_report
            return dict(applicable=True, scope="per branch before fusion",
                        branches=projection_report(self.run, self.model.blocks[0].ffn, outputs))
        if self.model.projection is None or "correction_weights" not in outputs or tuple(self.run.channel_names) != STATE_CHANNELS:
            return {
                "applicable": False,
                "reason": "four-state conservation projection is not in this model",
                "output_channels": list(self.run.channel_names),
            }
        raw = self.run.criterion.denormalize(outputs["raw_pred"])
        final = self.run.criterion.denormalize(outputs["final_pred"])
        truth = batch["y_raw"][:, -1].float()
        raw_error = (raw - truth).abs()
        final_error = (final - truth).abs()
        raw_residual = conservation_residual(raw).abs()
        final_residual = conservation_residual(final).abs()
        weights = outputs["correction_weights"].detach().float()
        per_state = {}
        for index, name in enumerate(STATE_CHANNELS):
            per_state[name] = {
                "final_minus_raw_mae": float((final[..., index] - raw[..., index]).abs().mean()),
                "error_change_mae": float((final_error[..., index] - raw_error[..., index]).mean()),
                "negative_fraction_raw": float((raw[..., index] < 0).float().mean()),
                "negative_fraction_final": float((final[..., index] < 0).float().mean()),
                "weight": _tensor_summary(weights[..., index]),
            }
        return {
            "applicable": True,
            "units": "physical vehicle counts",
            "raw_residual_mean_abs": float(raw_residual.mean()),
            "raw_residual_max_abs": float(raw_residual.max()),
            "final_residual_mean_abs": float(final_residual.mean()),
            "final_residual_max_abs": float(final_residual.max()),
            "per_state": per_state,
            "field_note": "saved pred_raw is final physical; raw_pred_physical is the pre-projection physical head output",
        }

    def _response_report(self, ffn_in: torch.Tensor, batch, ffn=None) -> dict[str, Any]:
        if ffn is None:
            ffn = self.model.blocks[0].ffn

        def _silu(pre: torch.Tensor) -> dict[str, float]:
            pre_cpu = pre.detach().float()
            sigmoid = torch.sigmoid(pre_cpu)
            derivative = sigmoid * (1.0 + pre_cpu * (1.0 - sigmoid))
            flat = derivative.reshape(-1).cpu()
            return {
                "silu_derivative_p50": float(torch.quantile(flat, 0.5)),
                "fraction_silu_derivative_lt_0.01": float((derivative < 0.01).float().mean()),
            }

        if hasattr(ffn, "shared"):
            report = {"shared": _silu(ffn.shared.w_gate(ffn_in)),
                      "dense_candidates": [_silu(m.w_gate(ffn_in)) for m in ffn.experts]}
        elif hasattr(ffn, "w_gate"):
            report = {**_silu(ffn.w_gate(ffn_in)), "note": SILU_DERIVATIVE_NOTE, "expert_count": 1}
        else:
            per_expert = []
            for class_id, expert in enumerate(ffn.experts):
                index = getattr(ffn, f"index_{class_id}")
                key = "excluded_class" if getattr(self.model, "softmix", False) else "class_id"
                per_expert.append({key: class_id, **_silu(expert.w_gate(ffn_in.index_select(2, index)))})
            report = {
                "expert_count": len(per_expert),
                "experts": per_expert,
                "silu_derivative_p50": float(np.median([row["silu_derivative_p50"] for row in per_expert])),
                "fraction_silu_derivative_lt_0.01": float(np.mean([row["fraction_silu_derivative_lt_0.01"] for row in per_expert])),
                "note": SILU_DERIVATIVE_NOTE + " Per-class roads use their own SwiGLU; the top-level numbers summarize those experts.",
            }
            if getattr(self.model, "softmix", False):
                report["note"] = SILU_DERIVATIVE_NOTE + " Each expert covers the complement of its excluded class."
        gate = getattr(self.model.embedding, "auxiliary_gate", None)
        if gate is not None and batch["x"].shape[-1] >= 6:
            x = batch["x"][:, :-1] if self.run.config.get("observation_mode") == "prior" else batch["x"]
            logits = gate.compute_logits(x[..., 4:6])
            gate_sigmoid = torch.sigmoid(logits)
            derivative = gate_sigmoid * (1.0 - gate_sigmoid)
            report["gate_sigmoid_derivative_mean"] = float(derivative.mean())
            report["gate_note"] = SIGMOID_NOTE
        return report

    def _mechanisms(self, epoch_index: int | None, phase: str, cached: Mapping[str, Any] | None = None) -> None:
        started = self._clock()
        details = list(cached.get("probes", [])) if cached is not None else []
        if not details:
            was_training = self.model.training
            try:
                self.model.eval()
                with torch.no_grad():
                    for probe in self.probes.get("validation", []) + self.probes.get("train", []):
                        details.append(self._one_probe(probe, mechanisms=True))
            finally:
                self.model.train(was_training)
        train_probe = self.probes.get("train", [None])[0]
        gradient = {"applicable": False, "reason": "no training probe"}
        if train_probe is not None and phase != "init":
            gradient = self._task_gradient(train_probe)
        record = {
            "kind": "mechanism",
            "run_id": self._run_id(),
            "epoch_index": None if epoch_index is None else int(epoch_index),
            "epoch_no": None if epoch_index is None else int(epoch_index) + 1,
            "phase": phase,
            "source": "fixed_probe_eval",
            "probes": details,
            "task_gradient": gradient,
        }
        path = self.directory / "mechanisms.jsonl"
        if phase == "best" and getattr(self.model, "softmix", False):
            # Finalization can restart after writing this probe but before acceptance.
            rows = [row for row in self._read_jsonl(path.name) if row.get("phase") != "best"]
            rows.append(record)
            atomic_write_text(path, "".join(json.dumps(_py(row), ensure_ascii=False, sort_keys=True) + "\n"
                                             for row in rows))
        elif phase == "best" and self.run.task.name == "AFRStack2I":
            # Atomically extend the sealed prefix. A retry sees either zero or one best row.
            record["checkpoint_sha256"] = self.run.config["stack_selection"]["inflow"]["sha256"]
            line = json.dumps(_py(record), ensure_ascii=False, sort_keys=True) + "\n"
            atomic_write_text(path, path.read_text(encoding="utf-8") + line)
        else:
            _append_jsonl(path, record)
        if epoch_index is not None:
            self.mechanism_epochs_done.append(int(epoch_index))
        self.monitor_seconds += self._clock() - started

    def _parallel_task_gradient(self, probe: Mapping[str, Any]) -> dict[str, Any]:
        """Per-branch FFN output gradients. The cosine is not a shared-backbone conflict."""
        channels = tuple(self.run.channel_names)
        if channels != STATE_CHANNELS:
            return {
                "applicable": False,
                "reason": "four-task gradient comparison applies only to the four output states",
                "output_channels": list(channels),
            }
        params = dict(self.model.named_parameters())
        branch_names = {
            "flow": "blocks.0.ffn.w_out.weight",
            "stock": "blocks.1.ffn.w_out.weight",
        }
        missing = [name for name in branch_names.values() if name not in params]
        if missing:
            return {"applicable": False, "reason": f"missing branch parameters {missing}"}
        branch_params = {label: params[name] for label, name in branch_names.items()}
        witnesses = {
            label: None if param.grad is None else param.grad.detach().flatten()[:8].cpu().clone()
            for label, param in branch_params.items()
        }
        was_training = self.model.training
        batch = self._probe_batch(probe)
        device = self._device()
        moved = {key: value.to(device) for key, value in batch.items()}
        coefficient = float(self.run.config.get("projection_raw_loss_weight", 0.5))
        try:
            self.model.eval()
            with torch.enable_grad():
                tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
                from MSTT.trainer import _day_type

                outputs = self.model.forward_with_aux(
                    moved["x"], tod, dow, observed_raw=moved.get("x_raw"), day_type=_day_type(self.model, moved),
                    fixed_route_ids=moved.get("fixed_route_ids"),
                )
                final = self.run.criterion.denormalize(outputs["final_pred"])
                raw = self.run.criterion.denormalize(outputs["raw_pred"])
                truth = moved["y_raw"][:, -1].float()
                losses = []
                combined = {label: [] for label in branch_names}
                stage_grads = {
                    stage: {label: [] for label in branch_names} for stage in ("raw", "final")
                }
                targets = [branch_params[label] for label in branch_names]
                widths = {label: int(param.numel()) for label, param in branch_params.items()}
                for index in range(4):
                    raw_loss = (raw[..., index] - truth[..., index]).abs().mean()
                    final_loss = (final[..., index] - truth[..., index]).abs().mean()
                    losses.append(float((final_loss + coefficient * raw_loss).detach()))
                    raw_differentiated = torch.autograd.grad(
                        raw_loss, targets, retain_graph=True, allow_unused=True,
                    )
                    final_differentiated = torch.autograd.grad(
                        final_loss, targets, retain_graph=index < 3, allow_unused=True,
                    )
                    for label, raw_grad, final_grad in zip(branch_names, raw_differentiated, final_differentiated):
                        stage_grads["raw"][label].append(self._flat_grad(raw_grad, widths[label]))
                        stage_grads["final"][label].append(self._flat_grad(final_grad, widths[label]))
                        combined[label].append(self._combine_branch_grad(raw_grad, final_grad, coefficient, widths[label]))
                    del raw_differentiated, final_differentiated, raw_loss, final_loss
                del outputs, final, raw
        finally:
            self.model.train(was_training)
        for label, param in branch_params.items():
            after = None if param.grad is None else param.grad.detach().flatten()[:8].cpu()
            witness = witnesses[label]
            if witness is None:
                unchanged = after is None
            else:
                unchanged = after is not None and torch.equal(witness, after)
            if not unchanged:
                raise RuntimeError("diagnostic task gradient wrote into parameter.grad")
        branches = {}
        for label, name in branch_names.items():
            vectors = combined[label]
            norms = [None if grad is None else float(grad.norm()) for grad in vectors]
            pairs = []
            nulls = 0
            for left in range(4):
                for right in range(left + 1, 4):
                    first, second = vectors[left], vectors[right]
                    if first is None or second is None or float(first.norm()) == 0.0 or float(second.norm()) == 0.0:
                        pairs.append({"states": [STATE_CHANNELS[left], STATE_CHANNELS[right]], "cosine": None})
                        nulls += 1
                    else:
                        pairs.append({
                            "states": [STATE_CHANNELS[left], STATE_CHANNELS[right]],
                            "cosine": float(torch.dot(first, second) / (first.norm() * second.norm())),
                        })
            branches[label] = {
                "parameter": name,
                "grad_norms": {STATE_CHANNELS[index]: norms[index] for index in range(4)},
                "cosines": pairs,
                "null_cosine_count": nulls,
            }
        return {
            "applicable": True,
            "scope": "flow_stock_parallel",
            "units": "probe MAE",
            "probe_id": probe["probe_id"],
            "coefficient": coefficient,
            "task_losses": {STATE_CHANNELS[index]: losses[index] for index in range(4)},
            "task_loss_mean": float(np.mean(losses)),
            "branches": branches,
            "gradient_by_stage": self._gradient_by_stage(stage_grads, branch_names, widths),
            "switch_modules": {
                "applicable": False,
                "reason": "tsf_io_gate and the joint lower bound are not part of flow_stock_parallel",
            },
            "note": (
                "probe MAE on one fixed training probe, even when training uses MSE. "
                "blocks.0 is the flow TSF and blocks.1 is the stock TSF. "
                "Each cosine is inside that branch's FFN output projection, not a shared-backbone conflict. "
                "gradient_by_stage averages the two state gradients in a loss group before the L2 norm. "
                "Those tables use physical MAE and do not multiply the raw term by projection_raw_loss_weight. "
                "The combined branch cosines use g_final + coefficient * g_raw."
            ),
        }

    @staticmethod
    def _flat_grad(grad: torch.Tensor | None, width: int) -> torch.Tensor:
        if grad is None:
            return torch.zeros(width)
        return grad.detach().float().reshape(-1).cpu()

    @staticmethod
    def _combine_branch_grad(
        raw_grad: torch.Tensor | None,
        final_grad: torch.Tensor | None,
        coefficient: float,
        width: int,
    ) -> torch.Tensor | None:
        if raw_grad is None and final_grad is None:
            return None
        total = torch.zeros(width)
        if final_grad is not None:
            total = total + final_grad.detach().float().reshape(-1).cpu()
        if raw_grad is not None:
            total = total + float(coefficient) * raw_grad.detach().float().reshape(-1).cpu()
        return total

    @staticmethod
    def _gradient_by_stage(
        stage_grads: Mapping[str, Mapping[str, list[torch.Tensor]]],
        branch_names: Mapping[str, str],
        widths: Mapping[str, int],
    ) -> dict[str, Any]:
        """2×2 norms: loss group, then the FFN branch that received the gradient."""
        groups = {"flow": (0, 1), "stock": (2, 3)}
        stages = {}
        for stage, by_branch in stage_grads.items():
            table = {}
            for loss_group, indices in groups.items():
                table[loss_group] = {}
                for param_branch in branch_names:
                    vectors = [by_branch[param_branch][index] for index in indices]
                    width = widths[param_branch]
                    total = torch.zeros(width)
                    for vector in vectors:
                        total = total + (torch.zeros(width) if vector is None else vector)
                    table[loss_group][param_branch] = float((total / len(indices)).norm())
            stages[stage] = {"grad_norm_by_loss_group": table}
        return {
            "parameters": dict(branch_names),
            "reduction": "mean of the two state gradients in the loss group, then L2",
            "raw_scale": "physical MAE, not multiplied by projection_raw_loss_weight",
            **stages,
        }

    def _task_gradient(self, probe: Mapping[str, Any]) -> dict[str, Any]:
        if str(getattr(self.model.config, "tsf_mode", "shared")) == "flow_stock_parallel":
            return self._parallel_task_gradient(probe)
        channels = tuple(self.run.channel_names)
        if channels != STATE_CHANNELS:
            return {
                "applicable": False,
                "reason": "four-task gradient comparison applies only to the four output states",
                "output_channels": list(channels),
            }
        params = dict(self.model.named_parameters())
        if getattr(self.model, "router_only", False):
            names = ["blocks.0.ffn.router.weight"]
        elif "blocks.0.ffn.shared.w_out.weight" in params:
            names = ["blocks.0.ffn.shared.w_out.weight"]
        elif "blocks.0.ffn.w_out.weight" in params:
            names = ["blocks.0.ffn.w_out.weight"]
        else:
            names = sorted(
                name for name in params
                if name.startswith("blocks.0.ffn.experts.") and name.endswith(".w_out.weight")
            )
        if not names:
            return {"applicable": False, "reason": "blocks.0.ffn.w_out.weight is not in this model"}
        name = names[0]
        param = params[name]
        task_params = [params[item] for item in names]
        statistic_names = [
            parameter_name
            for parameter_name in params
            if parameter_name.startswith("inflow_statistics.daily_mlp")
            or parameter_name.startswith("inflow_statistics.hourly_mlp")
        ]
        statistic_params = [params[parameter_name] for parameter_name in statistic_names]
        witnesses = [None if item.grad is None else item.grad.detach().flatten()[:8].cpu().clone() for item in task_params]
        was_training = self.model.training
        batch = self._probe_batch(probe)
        device = self._device()
        moved = {key: value.to(device) for key, value in batch.items()}
        coefficient = float(self.run.config.get("projection_raw_loss_weight", 0.5))
        try:
            self.model.eval()
            with torch.enable_grad():
                tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
                from MSTT.trainer import _day_type

                outputs = self.model.forward_with_aux(
                    moved["x"], tod, dow, observed_raw=moved.get("x_raw"), day_type=_day_type(self.model, moved),
                    fixed_route_ids=moved.get("fixed_route_ids"),
                )
                final = self.run.criterion.denormalize(outputs["final_pred"])
                raw = self.run.criterion.denormalize(outputs["raw_pred"])
                truth = moved["y_raw"][:, -1].float()
                if self.run.config.get("reconstruction"):
                    from MSTT.reconstruction.protocol import supervised
                    masked, truth = supervised(dict(final_pred=final, raw_pred=raw), truth, self.run.config)
                    final, raw = masked["final_pred"], masked["raw_pred"]
                if self.run.config.get("loo_role") == "S1":
                    final = self.run.criterion.denormalize(outputs["candidate_final"])
                    raw = self.run.criterion.denormalize(outputs["candidate_raw"])
                    truth = truth.unsqueeze(2)
                grads = []
                statistic_grads = []
                losses = []
                for index in range(4):
                    task_loss = (final[..., index] - truth[..., index]).abs().mean() + coefficient * (
                        raw[..., index] - truth[..., index]
                    ).abs().mean()
                    losses.append(float(task_loss.detach()))
                    differentiated = torch.autograd.grad(
                        task_loss, [*task_params, *statistic_params], retain_graph=index < 3, allow_unused=True,
                    )
                    pieces = [
                        item.detach().float().reshape(-1).cpu()
                        for item in differentiated[:len(task_params)]
                        if item is not None
                    ]
                    grads.append(torch.cat(pieces) if pieces else None)
                    statistic_grads.append(
                        [
                            None if item is None else item.detach().float().reshape(-1).cpu()
                            for item in differentiated[len(task_params):]
                        ]
                    )
                    del pieces, differentiated, task_loss
                del outputs, final, raw
        finally:
            self.model.train(was_training)
        for item, witness in zip(task_params, witnesses):
            after = None if item.grad is None else item.grad.detach().flatten()[:8].cpu()
            if witness is None:
                unchanged = after is None
            else:
                unchanged = after is not None and torch.equal(witness, after)
            if not unchanged:
                raise RuntimeError("diagnostic task gradient wrote into parameter.grad")
        norms = [None if grad is None else float(grad.norm()) for grad in grads]
        pairs = []
        nulls = 0
        for left in range(4):
            for right in range(left + 1, 4):
                a, b = grads[left], grads[right]
                if a is None or b is None or float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
                    pairs.append({"states": [STATE_CHANNELS[left], STATE_CHANNELS[right]], "cosine": None})
                    nulls += 1
                else:
                    pairs.append(
                        {
                            "states": [STATE_CHANNELS[left], STATE_CHANNELS[right]],
                            "cosine": float(torch.dot(a, b) / (a.norm() * b.norm())),
                        }
                    )
        return {
            "applicable": True,
            "parameter": names if len(names) > 1 else name,
            "probe_id": probe["probe_id"],
            "coefficient": coefficient,
            "units": "physical MAE",
            "task_losses": {STATE_CHANNELS[index]: losses[index] for index in range(4)},
            "task_loss_mean": float(np.mean(losses)),
            "grad_norms": {STATE_CHANNELS[index]: norms[index] for index in range(4)},
            "cosines": pairs,
            "null_cosine_count": nulls,
            "statistics_mlp": _statistics_gradient_report(statistic_names, statistic_grads),
            "note": (
                "one fixed training probe; gradients were not written back. "
                + (
                    "Expert w_out rows are concatenated, so the cosine compares matched expert slots rather than one shared parameter."
                    if len(names) > 1
                    else "The cosine is on the router weight." if getattr(self.model, "router_only", False)
                    else "The cosine is on the shared FFN output projection."
                )
            ),
            "switch_modules": self._switch_module_gradients(probe),
        }

    def _write_associations(self, model: nn.Module) -> None:
        started = self._clock()
        directory = self.directory / "associations"
        directory.mkdir(parents=True, exist_ok=True)
        full = {}
        partial = self.run.config.get("max_eval_batches") is not None
        for split in ("validation", "test"):
            per_seed_tables = {}
            coverage = {}
            for seed in self.run.config.get("evaluation_sampling_seeds", [42, 43, 44, 45, 46]):
                path = Path(self.run.run_dir) / "predictions" / f"seed_{int(seed)}" / f"{split}.npz"
                associated = self._associate_seed(int(seed), split, path, partial=partial)
                per_seed_tables[int(seed)] = associated["tables"]
                coverage[str(seed)] = associated["coverage"]
                atomic_write_json(
                    directory / f"{split}_seed_{int(seed)}.json",
                    _py({"scope": "per_seed", "split": split, "sampling_seed": int(seed), **associated}),
                )
            averaged = _average_seed_tables(per_seed_tables)
            averaged.update(
                {
                    "scope": "full_predictions" if not partial else "partial_predictions",
                    "partial": partial,
                    "split": split,
                    "dataset_id": self.run.config.get("dataset_id"),
                    "per_seed_coverage": coverage,
                    "note": (
                        "Per-seed tables are written beside this aggregate. "
                        "Gate values are not in the official prediction archive. "
                        "pred_raw is the final physical prediction; raw_pred_physical, when saved, is the pre-projection physical head output."
                    ),
                }
            )
            atomic_write_json(directory / f"{split}_full.json", _py(averaged))
            full[split] = {
                "n_seeds": averaged["n_seeds_expected"],
                "tables": list(averaged["tables"]),
                "partial": partial,
                "coverage": coverage,
            }
        probe_report = self._replay_probe_associations(model)
        atomic_write_json(directory / "probe_replay.json", _py(probe_report))
        atomic_write_json(
            directory / "summary.json",
            _py(
                {
                    "full_predictions": full,
                    "probe_replay": {
                        "scope": "fixed subsample replay of the best checkpoint",
                        "validation_sampling_seed": VAL_PROBE_SEED,
                        "test_sampling_seed": VAL_PROBE_SEED,
                        "probe_count": probe_report.get("probe_count"),
                        "validation_probe_count": probe_report.get("validation", {}).get("probe_count"),
                        "test_probe_count": probe_report.get("test", {}).get("probe_count"),
                    },
                    "comparison_note": (
                        "Full-prediction tables pool every official window. "
                        "Probe tables use the fixed subsample only and add gate and projection statistics."
                    ),
                }
            ),
        )
        self.monitor_seconds += self._clock() - started

    def _associate_seed(self, seed: int, split: str, path: Path, *, partial: bool = False) -> dict[str, Any]:
        from data_root import sampling_root_from_window, sampling_window_root

        packed = _load_prediction(path)
        pred = _squeeze_prediction(packed["pred_raw"])
        true = _squeeze_prediction(packed["y_raw"])
        sample_index = np.asarray(packed["sample_index"]).reshape(-1).astype(np.int64)
        target_slot = np.asarray(packed["target_slot"]).reshape(-1).astype(np.int64)
        position = {int(sample): pos for pos, sample in enumerate(sample_index.tolist())}
        if len(position) != int(sample_index.shape[0]):
            raise RuntimeError(f"{split} seed {seed} prediction sample_index values are not unique")
        window = sampling_window_root(sampling_root_from_window(self.run.data_root), seed)
        spans = self._observation_spans(window, split)
        tables: dict[str, dict[str, _Bucket]] = {}
        channels = tuple(self.run.channel_names)
        matched: list[int] = []
        known: set[int] = set()
        for span in spans:
            incoming = window / self.run.rate / split / span["date"] / f"{self.run.task.input_type}.npz"
            observed = None
            if self.run.config.get("source") == "shrp2":
                scene = self.run.draws[split, seed].scenes[span["start"] // span["count"]]
                if scene["x_raw"].size(-1) == 6:
                    observed = scene["x_raw"][11:, :, 4:6].numpy()
            elif self.run.task.name != "AFRStack2I":
                with np.load(incoming, mmap_mode="r") as payload:
                    if int(payload["x_raw"].shape[-1]) >= 6:
                        observed = np.asarray(payload["x_raw"][:, -1, :, 4:6], dtype=np.float32)
            global_index = span["start"] + np.arange(span["count"], dtype=np.int64)
            known.update(int(item) for item in global_index.tolist())
            present = [int(item) for item in global_index.tolist() if int(item) in position]
            if not partial and len(present) != int(span["count"]):
                raise RuntimeError(f"{split} seed {seed} {span['date']} is missing prediction rows")
            if not present:
                continue
            rows = np.asarray([position[item] for item in present], dtype=np.int64)
            expected_slots = span["target_slot"][np.asarray(present, dtype=np.int64) - int(span["start"])]
            if not np.array_equal(target_slot[rows], expected_slots):
                raise RuntimeError(f"{split} seed {seed} {span['date']} target_slot does not match predictions")
            local = np.asarray(present, dtype=np.int64) - int(span["start"])
            pred_day = pred[rows]
            true_day = true[rows]
            nodes = int(pred_day.shape[1])
            if int(pred_day.shape[-1]) != len(channels):
                raise RuntimeError(
                    f"{split} seed {seed} prediction channels {pred_day.shape[-1]} != {list(channels)}"
                )
            present_index = np.asarray(present, dtype=np.int64)
            window_ids = np.repeat(present_index[:, None], nodes, axis=1)
            identities = [
                (split, int(seed), int(sample))
                for sample in present
                for _node in range(nodes)
            ]
            matched.extend(present)
            road_names = np.asarray(
                [self.node_ids[index] if index < len(self.node_ids) else str(index) for index in range(nodes)],
                dtype=object,
            )
            kept = len(present)
            groups = {
                "by_date": np.full((kept, nodes), span["date"], dtype=object),
                "by_hour": np.broadcast_to((span["target_slot"][local] // 12).astype(str)[:, None], (kept, nodes)),
                "by_road": np.broadcast_to(road_names, (kept, nodes)),
            }
            if observed is not None:
                if int(self.run.config.get("forecast_horizon") or 0) == 1:
                    kept_observed = observed[span["window_start_slot"][local]]
                else:
                    kept_observed = observed[local]
                groups["by_count"] = _count_key(kept_observed[..., 1])
                groups["by_speed"] = _speed_key(kept_observed[..., 0], kept_observed[..., 1])
            _accumulate_into(
                tables, pred_day, true_day, groups, window_ids,
                channels=channels, identities=identities,
            )
            del observed, pred_day, true_day, groups
        unknown = [int(item) for item in sample_index.tolist() if int(item) not in known]
        if unknown:
            raise RuntimeError(f"{split} seed {seed} prediction sample_index values are outside the split: {unknown[:5]}")
        expected = len(known)
        coverage = {
            "partial": bool(partial),
            "expected_windows": expected,
            "matched_windows": len(matched),
            "prediction_rows": int(sample_index.shape[0]),
            "coverage": f"{len(matched)}/{expected}",
        }
        if not partial and (len(matched) != expected or len(matched) != int(sample_index.shape[0])):
            raise RuntimeError(
                f"{split} seed {seed} day windows {expected} != predictions {int(sample_index.shape[0])}"
            )
        return {"tables": _export_tables(tables), "coverage": coverage}

    def _replay_probe_associations(self, model: nn.Module) -> dict[str, Any]:
        from data_root import sampling_root_from_window, sampling_window_root

        test_root = sampling_window_root(sampling_root_from_window(self.run.data_root), VAL_PROBE_SEED)
        test_spans = self._observation_spans(test_root, "test")
        test_probes = _choose_probes(test_spans, self.probe_size, split="test", sampling_seed=VAL_PROBE_SEED)
        selected = list(self.probes.get("validation", [])) + test_probes
        was_training = model.training
        rows = {"validation": [], "test": []}
        tables = {"validation": {}, "test": {}}
        channels = tuple(self.run.channel_names)
        try:
            model.eval()
            with torch.no_grad():
                for probe in selected:
                    saved_root = getattr(self, "_val_root", None)
                    if probe["split"] == "test":
                        self._val_root = test_root
                    try:
                        detail = self._one_probe(probe, return_arrays=True, mechanisms=True)
                    finally:
                        if probe["split"] == "test":
                            self._val_root = saved_root
                    arrays = detail.pop("_arrays")
                    split = str(probe["split"])
                    rows.setdefault(split, []).append(
                        {
                            "probe": {
                                key: probe[key]
                                for key in ("probe_id", "split", "sampling_seed", "date", "sample_index", "target_slot")
                            },
                            "road_index": [
                                {"index": index, "edge_id": self.node_ids[index] if index < len(self.node_ids) else None}
                                for index in self.road_index
                            ],
                            "gate": detail.get("gate"),
                            "projection": detail.get("projection"),
                        }
                    )
                    pred = arrays["pred"]
                    nodes = int(pred.shape[0])
                    window_ids = np.full(nodes, int(probe["sample_index"]), dtype=np.int64)
                    identities = [(split, int(probe["sampling_seed"]), int(probe["sample_index"]))] * nodes
                    road_names = np.asarray(
                        [self.node_ids[index] if index < len(self.node_ids) else str(index) for index in range(nodes)],
                        dtype=object,
                    )
                    groups = {
                        "by_date": np.full(nodes, probe["date"], dtype=object),
                        "by_hour": np.full(nodes, str(int(probe["target_slot"]) // 12), dtype=object),
                        "by_road": road_names,
                    }
                    if arrays["count"] is not None:
                        groups["by_count"] = _count_key(arrays["count"])
                        groups["by_speed"] = _speed_key(arrays["speed"], arrays["count"])
                    correction = arrays["correction"] if arrays["correction"].shape[-1] == len(channels) else None
                    _accumulate_into(
                        tables.setdefault(split, {}),
                        pred,
                        arrays["true"],
                        groups,
                        window_ids,
                        arrays["gate_mean"],
                        arrays.get("gate_abs_deviation"),
                        correction,
                        channels=channels,
                        identities=identities,
                    )
        finally:
            model.train(was_training)
        return {
            "scope": "probe_subsample",
            "sampling_seed": VAL_PROBE_SEED,
            "validation": {
                "tables": _export_tables(tables.get("validation", {})),
                "records": rows.get("validation", []),
                "probe_count": len(rows.get("validation", [])),
            },
            "test": {
                "tables": _export_tables(tables.get("test", {})),
                "records": rows.get("test", []),
                "probe_count": len(rows.get("test", [])),
            },
            "probe_count": len(rows.get("validation", [])) + len(rows.get("test", [])),
            "note": (
                "Validation and test probes are separate tables. sample_index is only unique inside one split and sampling seed. "
                "Gate values come from replaying the best checkpoint on this fixed subsample, not from the full prediction archive."
            ),
        }

    def _summary(self, status: str, *, replay: bool = False) -> None:
        if not self.active():
            return
        self._reload_coverage()
        payload = {
            "status": status,
            "run_id": self._run_id(),
            "monitor_enabled": self.enabled,
            "monitor_level": self.level,
            "health_epochs": list(self.health_epochs),
            "module_epochs": list(self.module_epochs),
            "mechanism_epoch_indexes": list(self.mechanism_epochs_done),
            "associations_written": self.associations_written,
            "monitor_seconds": self.monitor_seconds,
            "rss_mb": _rss_mb(),
            "anomalies": list(self.anomalies),
            "outputs": {
                "manifest": (self.directory / "manifest.json").is_file(),
                "health": (self.directory / "health.jsonl").is_file(),
                "module_stats": (self.directory / "module_stats.jsonl").is_file(),
                "mechanisms": (self.directory / "mechanisms.jsonl").is_file(),
                "associations": (self.directory / "associations" / "summary.json").is_file(),
                "steps": (self.directory / "steps.jsonl").is_file(),
                "update_samples": (self.directory / UPDATE_SAMPLES_JSONL).is_file(),
                "update_samples_csv": (self.directory / UPDATE_SAMPLES_CSV).is_file(),
                "update_segments_csv": (self.directory / UPDATE_SEGMENTS_CSV).is_file(),
                "moment_lags": (self.directory / MOMENT_LAGS_JSONL).is_file(),
                "moment_lags_csv": (self.directory / MOMENT_LAGS_CSV).is_file(),
            },
        }
        if replay:
            prior = getattr(self, "_preserved_summary", None) or {}
            payload["health_epochs"] = list(prior.get("health_epochs", payload["health_epochs"]))
            payload["module_epochs"] = list(prior.get("module_epochs", payload["module_epochs"]))
            payload["mechanism_epoch_indexes"] = list(prior.get("mechanism_epoch_indexes", payload["mechanism_epoch_indexes"]))
            payload["monitor_seconds"] = prior.get("monitor_seconds", payload["monitor_seconds"])
            payload["anomalies"] = list(prior.get("anomalies") or [])
            for item in self.anomalies:
                if item not in payload["anomalies"]:
                    payload["anomalies"].append(item)
            payload["replay"] = {
                "code_version": CODE_VERSION,
                "git_revision": _git_revision(),
                "monitor_seconds": self.monitor_seconds,
            }
            payload["status"] = "completed" if self.associations_written else "monitor_pending"
            payload["update_monitor"] = prior.get("update_monitor") or {
                "status": "未采集",
                "note": "evaluation replay does not reconstruct training steps",
            }
        else:
            payload["update_monitor"] = self._update_monitor_manifest()
            if self.node_ids or self.probes or self.plan:
                self._write_manifest()
        from reimplementation.common.experiment_protocol import peak_memory_mb

        payload.update(peak_memory_mb(self._device()))
        if replay and self.run.task.name == "AFRStack2I":
            for key in ("rss_mb", "peak_gpu_memory_allocated_mb", "peak_gpu_memory_reserved_mb"):
                payload["replay"][key] = payload[key]
                payload[key] = prior[key]
            payload["training_seal_sha256"] = self.run.config["stack_selection"]["seal"]
            payload["replay"]["stack_test_sha256"] = self.run.config["stack_test_sha256"]
            payload["replay"]["checkpoint_sha256"] = self.run.config["stack_selection"]["inflow"]["sha256"]
        atomic_write_json(self.directory / "summary.json", _py(payload))


def replay_level4(run_dir: Path, *, device: str | None = None) -> dict[str, Any]:
    """Redo level-4 associations from an existing best checkpoint and predictions."""
    run_dir = Path(run_dir)
    predictions = list((run_dir / "predictions").glob("seed_*/validation.npz"))
    if not predictions or not (run_dir / "best_checkpoint.pt").is_file():
        raise FileNotFoundError(f"{run_dir} is missing best_checkpoint.pt or validation predictions")
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun, assert_model_checkpoint_matches, assert_road_class_checkpoint
    from reimplementation.common.utils.checkpoint import load_checkpoint
    from data_root import parse_canonical_run

    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    if raw.get("task") == "AFRStack2I":
        raise RuntimeError("AFRStack2I replay requires the stage2 finish receipts")
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    if raw.get("reconstruction"):
        from data_root import bind_runtime_config
        from MSTT.reconstruction.protocol import check_native_result
        check_native_result(run_dir, raw)
        config = bind_runtime_config(raw)
    if raw.get("loo_role"):
        config.update(loo_role=raw["loo_role"], loo_identity=raw["loo_identity"])
    if device is not None:
        config["device"] = device
    identity = parse_canonical_run(run_dir)
    config.update({key: value for key, value in identity.items() if value})
    output_root = Path(identity.get("results_root") or run_dir.parents[2])
    run = TaskRun(config, task=saved["task"], rate=saved["penetration"], output_root=output_root, splits=("train", "validation"))
    run.run_dir = run_dir
    checkpoint = load_checkpoint(run_dir / "best_checkpoint.pt", map_location=run.device)
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    model = run.build_model()
    if model.softmix:
        from MSTT.trainer import assert_run_dir_matches

        assert_run_dir_matches(run_dir, run.config, run.task)
        assert_road_class_checkpoint(checkpoint, run)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    monitor = RunMonitor(run, model, train_data_sha256=checkpoint.get("data_file_sha256"))
    monitor.level = max(monitor.level, 4)
    manifest_path = run_dir / "monitoring" / "manifest.json"
    summary_path = run_dir / "monitoring" / "summary.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        monitor.probes = manifest.get("probes") or {}
        roads = manifest.get("query_roads") or []
        monitor.road_index = [int(item["index"]) for item in roads]
        mapping = run.package.get("node_mapping")
        monitor.node_ids = _read_node_ids(Path(mapping)) if mapping else [
            str(item.get("edge_id") if item.get("edge_id") is not None else item["index"]) for item in roads
        ]
        from data_root import sampling_root_from_window, sampling_window_root

        monitor._val_root = sampling_window_root(sampling_root_from_window(run.data_root), VAL_PROBE_SEED)
    else:
        monitor.prepare(snapshot_init=False)
    if summary_path.is_file():
        monitor._preserved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if model.softmix and not any(row.get("phase") == "best" for row in monitor._read_jsonl("mechanisms.jsonl")):
        monitor.on_best(model)
    monitor.on_predictions_ready(model)
    monitor.finish(replay=True)
    return json.loads((monitor.directory / "summary.json").read_text(encoding="utf-8"))
