"""Load one finished MSTT run and score a replacement adaptive table.

The checkpoint file is only read. Intervention tables are copied onto a
private model. Eval mode stays on, and no optimizer step runs here.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

CODE = Path("/home/tzhang174/TrafficFlow")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
os.environ.setdefault("MSTT_NUM_THREADS", "4")

from MSTT.utils.threads import apply_thread_cap

apply_thread_cap()

from data_root import SAMPLING_SEEDS, parse_canonical_run, xuancheng26_training_results_3s_root
from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
from MSTT.data.dataset import build_loader
from MSTT.trainer import TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches, predict_with_aux
from MSTT.utils.conservation_evaluation import collect_conservation_predictions
from MSTT.utils.metrics import raw_metrics
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from reimplementation.common.utils.checkpoint import load_checkpoint
from reimplementation.common.utils.hashing import sha256_file

CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
INFLOW_BINS = ((0.0, 0.0, "0"), (1.0, 4.0, "1-4"), (5.0, 9.0, "5-9"), (10.0, 19.0, "10-19"), (20.0, np.inf, ">=20"))


def results_root() -> Path:
    return xuancheng26_training_results_3s_root()


def run_directory(period: str, run_id: str, *, rate: str = "p5_p15", experiment: str = "state_aux_gate_d128_projected_all") -> Path:
    return (
        results_root()
        / f"datasets/variable_{period}_{rate}/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all"
        / rate
        / experiment
        / "seed_42"
        / run_id
    )


def build_run(run_dir: Path, device: str, splits: tuple[str, ...]) -> TaskRun:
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
    run = TaskRun(
        config,
        task=saved["task"],
        rate=saved["penetration"],
        output_root=Path(identity["results_root"]),
        splits=splits,
    )
    run.run_dir = run_dir
    if run.device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return run


def load_model(run: TaskRun, checkpoint_path: Path):
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    assert_conservation_checkpoint(checkpoint, run.config, normalization_sha256=run.package["state_normalization_sha256"])
    if checkpoint.get("graph_sha256") != run.graph_info["graph_sha256"]:
        raise RuntimeError("checkpoint graph hash differs")
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def state_sha(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name == "adaptive.adaptive_embedding":
            continue
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def adaptive_table(model) -> np.ndarray:
    return model.adaptive.adaptive_embedding.detach().float().cpu().numpy().astype(np.float64)


def install_table(model, table: np.ndarray) -> None:
    parameter = model.adaptive.adaptive_embedding
    tensor = torch.as_tensor(np.asarray(table, dtype=np.float32), device=parameter.device)
    if tuple(tensor.shape) != tuple(parameter.shape):
        raise RuntimeError(f"table {tuple(tensor.shape)} != {tuple(parameter.shape)}")
    with torch.no_grad():
        parameter.copy_(tensor)


def cache_loaders(run: TaskRun, split: str):
    base = run.loaders[split]
    stored = []
    label_hash = None
    for seed, loader in iter_sampling_loaders(base):
        dataset = loader.dataset
        digest = hashlib.sha256(np.ascontiguousarray(dataset.y_raw).tobytes()).hexdigest()
        if label_hash is None:
            label_hash = digest
        elif digest != label_hash:
            raise RuntimeError(f"sampling seed {seed} labels differ")
        stored.append(
            (
                int(seed),
                dataset,
                build_loader(dataset, batch_size=int(run.config["eval_batch_size"]), shuffle=False, seed=42, num_workers=0),
            )
        )
    if [seed for seed, _dataset, _loader in stored] != list(SAMPLING_SEEDS):
        raise RuntimeError("evaluation seeds are not 42-46")
    return stored


def _metrics(pred: np.ndarray, true: np.ndarray, std: np.ndarray, diagnostics: dict[str, Any]) -> dict[str, float]:
    raw = raw_metrics(pred, true, CHANNELS, std)
    error = pred.astype(np.float64) - true.astype(np.float64)
    inflow = error[..., 0]
    row = {
        "window_count": int(pred.shape[0]),
        "road_slot_count": int(np.prod(pred.shape[:-1])),
        "all_state_mae": float(raw["mae"]),
        "all_state_rmse": float(raw["rmse"]),
        "all_state_wape": float(raw["wape"]),
        "conservation_mae": float(diagnostics["conservation_mae"]),
        "negative_prediction_fraction": float(raw["negative_prediction_fraction"]),
        "inflow_bias": float(inflow.mean()),
        "inflow_under_fraction": float(np.mean(inflow < 0)),
        "inflow_over_fraction": float(np.mean(inflow > 0)),
        "sum_abs_inflow": float(np.abs(inflow).sum()),
    }
    for index, name in enumerate(CHANNELS):
        channel = error[..., index]
        row[f"{name}_mae"] = float(raw[f"{name}_mae"])
        row[f"{name}_rmse"] = float(raw[f"{name}_rmse"])
        row[f"{name}_wape"] = float(raw[f"{name}_wape"])
        row[f"{name}_bias"] = float(channel.mean())
    return row


def _group_rows(pred: np.ndarray, true: np.ndarray, slots: np.ndarray, counts: np.ndarray, decile: np.ndarray, profile: np.ndarray) -> list[dict[str, Any]]:
    inflow_pred = pred[..., 0].astype(np.float64)
    inflow_true = true[..., 0].astype(np.float64)
    signed = inflow_pred - inflow_true
    absolute = np.abs(signed)
    hours = (np.asarray(slots).reshape(-1).astype(np.int64) // 12).reshape(-1, 1, 1)
    hour_grid = np.broadcast_to(hours, inflow_true.shape)
    decile_grid = np.broadcast_to(np.asarray(decile, dtype=np.int64).reshape(1, 1, -1), inflow_true.shape)
    rows = []

    def add(kind: str, label: str, mask: np.ndarray) -> None:
        count = int(mask.sum())
        rows.append(
            {
                "group_kind": kind,
                "group_label": label,
                "road_slot_count": count,
                "sum_abs_inflow": float(absolute[mask].sum()) if count else 0.0,
                "sum_signed_inflow": float(signed[mask].sum()) if count else 0.0,
                "sum_truth": float(inflow_true[mask].sum()) if count else 0.0,
            }
        )

    for hour in range(24):
        add("hour", f"{hour:02d}", hour_grid == hour)
    for dec in range(10):
        add("flow_decile", str(dec), decile_grid == dec)
    for low, high, label in INFLOW_BINS:
        if label == "0":
            mask = inflow_true == 0
        elif np.isinf(high):
            mask = inflow_true >= low
        else:
            mask = (inflow_true >= low) & (inflow_true <= high)
        add("true_inflow", label, mask)
    observed = np.asarray(counts, dtype=np.float64)
    add("observation_count", "0", observed == 0)
    add("observation_count", "1-4", (observed >= 1) & (observed <= 4))
    add("observation_count", ">=5", observed >= 5)
    slot = np.asarray(slots).reshape(-1).astype(np.int64)
    expected = profile[slot][:, None, :]
    deviation = np.abs(inflow_true - expected)
    # Fixed physical bins, not fit on the scored split.
    add("historical_deviation", "<1", deviation < 1)
    add("historical_deviation", "1-5", (deviation >= 1) & (deviation < 5))
    add("historical_deviation", ">=5", deviation >= 5)
    flat_abs = absolute.reshape(-1, absolute.shape[-1]).sum(axis=0)
    top = np.argsort(-flat_abs)[:10]
    for rank, road in enumerate(top, start=1):
        rows.append(
            {
                "group_kind": "road_abs_rank",
                "group_label": str(rank),
                "road_index": int(road),
                "road_slot_count": int(absolute.shape[0] * absolute.shape[1]),
                "sum_abs_inflow": float(flat_abs[road]),
                "sum_signed_inflow": float(signed.reshape(-1, signed.shape[-1]).sum(axis=0)[road]),
                "sum_truth": float(inflow_true.reshape(-1, inflow_true.shape[-1]).sum(axis=0)[road]),
            }
        )
    return rows


def score_loader(model, run: TaskRun, loader, dataset, profile: np.ndarray, decile: np.ndarray, limit: int | None = None) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    import itertools

    source = loader if limit is None else itertools.islice(loader, int(limit))
    model.eval()
    with torch.no_grad():
        packed, diagnostics = collect_conservation_predictions(
            source,
            lambda batch: predict_with_aux(model, batch, amp="none", device=run.device),
            criterion=run.criterion,
            device=run.device,
        )
    pred = packed["pred_raw"]
    true = packed["y_raw"]
    index = np.asarray(packed["sample_index"]).reshape(-1)
    if not np.array_equal(index, np.arange(index.shape[0])):
        raise RuntimeError("sample_index is not the full ordered split")
    slots = np.asarray(packed["target_slot"]).reshape(-1)
    counts = np.asarray(dataset.x_raw[:, -1, :, 5], dtype=np.float64)[index]
    if counts.shape != (pred.shape[0], pred.shape[2]):
        raise RuntimeError(f"observation counts {counts.shape} do not match predictions {pred.shape}")
    metrics = _metrics(pred, true, np.asarray(run.std_y), diagnostics)
    groups = _group_rows(pred, true, slots, counts[:, None, :], decile, profile)
    return metrics, groups, pred


def score_split(
    model,
    run: TaskRun,
    loaders,
    profile: np.ndarray,
    decile: np.ndarray,
    seeds: list[int] | None = None,
    *,
    keep_pred: bool = False,
    baseline_pred: dict[int, np.ndarray] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    wanted = set(SAMPLING_SEEDS if seeds is None else seeds)
    rows = []
    for seed, dataset, loader in loaders:
        if int(seed) not in wanted:
            continue
        metrics, groups, pred = score_loader(model, run, loader, dataset, profile, decile, limit)
        row = {"sampling_seed": int(seed), "metrics": metrics, "groups": groups}
        if baseline_pred is not None:
            reference = baseline_pred[int(seed)]
            delta = pred.astype(np.float64) - reference.astype(np.float64)
            row["metrics"]["max_abs_pred_vs_baseline"] = float(np.max(np.abs(delta)))
            row["metrics"]["mean_abs_pred_vs_baseline"] = float(np.mean(np.abs(delta)))
        if keep_pred:
            row["pred"] = pred
        rows.append(row)
    return rows


def checkpoint_fingerprint(path: Path) -> str:
    return sha256_file(path)
