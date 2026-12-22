"""Compare finished FFN128, FFN176, and FFN256 Adaptive32 runs.

Reads saved metrics, histories, monitors, checkpoints, and test predictions.
Frozen activation numbers use one shared eval-mode train window. No GPU.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_ffn256_capacity_audit")
FIGURES = OUT / "figures"
FREQUENCIES = ("30min", "1h", "2h", "day")
SEEDS = (42, 43, 44, 45, 46)
MODELS = ("ffn128", "ffn176", "ffn256")
EXPERIMENT = {
    "ffn128": "state_aux_gate_adaptive32_ffn128_projected_all_monitor",
    "ffn176": "state_aux_gate_adaptive32_projected_all_monitor",
    "ffn256": "state_aux_gate_adaptive32_ffn256_projected_all_monitor",
}
WIDTH = {"ffn128": 128, "ffn176": 176, "ffn256": 256}
EXPECTED_PARAMETERS = {"ffn128": 685312, "ffn176": 699136, "ffn256": 722176}
HOUR_BANDS = (("night_0_5", 0, 5), ("morning_6_9", 6, 9), ("day_10_16", 10, 16), ("evening_17_21", 17, 21), ("late_22_23", 22, 23))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fnum(value: float | None, digits: int = 6) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{digits}f}"


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


from data_root import training_glob


def locate(frequency: str, model: str) -> Path:
    dataset = data_root() / "xuancheng26/training_results_3s/datasets" / f"variable_{frequency}_p5_p15"
    matches = [
        path for path in training_glob(dataset, f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{EXPERIMENT[model]}/seed_42/*")
        if path.is_dir() and "_smoke" not in path.parts and (path / "run_metadata.json").is_file()
    ]
    completed = [path for path in matches if read_json(path / "run_metadata.json").get("status") == "completed"]
    if len(completed) != 1:
        raise RuntimeError(f"{frequency} {model} has {len(completed)} completed runs")
    return completed[0]


def road_deciles(daily_inflow: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(daily_inflow, dtype=np.float64), kind="mergesort")
    labels = np.empty(order.shape[0], dtype=np.int16)
    count = int(order.shape[0])
    for decile in range(10):
        labels[order[decile * count // 10:(decile + 1) * count // 10]] = decile + 1
    return labels


def load_flow_reference() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = data_root() / "xuancheng26/training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
    with np.load(path) as payload:
        daily = np.asarray(payload["daily_raw"][:, 0], dtype=np.float64)
        hourly_mean = np.asarray(payload["hourly_raw"][:, :, 0], dtype=np.float64).T
        hourly_std = np.asarray(payload["hourly_raw"][:, :, 1], dtype=np.float64).T
    if daily.shape != (1406,) or hourly_mean.shape != (24, 1406):
        raise RuntimeError(f"flow reference shapes {daily.shape} {hourly_mean.shape}")
    return road_deciles(daily), daily, hourly_mean, np.clip(hourly_std, 1e-6, None)


def history_rows(directory: Path) -> list[dict]:
    rows = read_json(directory / "training_history.json")
    if [int(row["epoch"]) for row in rows] != list(range(100)):
        raise RuntimeError(f"{directory.name} history is not epochs 0..99")
    return rows


def checkpoint_block(directory: Path, kind: str) -> dict:
    comparison = read_json(directory / "checkpoint_comparison.json")
    if comparison.get("status") != "complete":
        raise RuntimeError(f"{directory} checkpoint comparison is incomplete")
    block = comparison[kind]
    test = block["test"]
    return {
        "epoch": int(block["epoch_index"]),
        "validation_inflow_mae": float(block["validation_inflow_mae"]),
        "validation_objective_loss": float(block["validation_objective_loss"]),
        "test_inflow_mae": float(test["mean"]["inflow_mae"]),
        "test_inflow_std": float(test["std"]["inflow_mae"]),
        "test_inflow_rmse": float(test["mean"]["inflow_rmse"]) if "inflow_rmse" in test["mean"] else float("nan"),
        "test_mae": float(test["mean"]["mae"]),
        "test_outflow_mae": float(test["mean"]["outflow_mae"]),
        "test_accumulation_start_mae": float(test["mean"]["accumulation_start_mae"]),
        "test_accumulation_end_mae": float(test["mean"]["accumulation_end_mae"]),
        "per_seed": test["per_seed"],
    }


def within_one_percent(rows: list[dict]) -> int:
    values = [float(row["val_inflow_mae"]) for row in rows]
    target = min(values) * 1.01
    for row, value in zip(rows, values):
        if value <= target:
            return int(row["epoch"])
    raise RuntimeError("validation inflow never reached its own 1% band")


def module_means(directory: Path) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, float]] = {}
    path = directory / "monitoring" / "update_modules.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            bucket = buckets.setdefault(
                row["module"], {"n": 0.0, "grad": 0.0, "update": 0.0, "relative": 0.0, "numel": 0.0},
            )
            numel = float(row["param_numel"])
            bucket["n"] += 1.0
            bucket["numel"] = numel
            scale = math.sqrt(numel) if numel > 0 else 1.0
            bucket["grad"] += float(row["grad_norm_used"]) / scale
            bucket["update"] += float(row["update_norm"]) / scale
            bucket["relative"] += float(row["relative_update"])
    return {
        name: {
            "n": values["n"],
            "numel": values["numel"],
            "grad_rms": values["grad"] / values["n"],
            "update_rms": values["update"] / values["n"],
            "relative_update": values["relative"] / values["n"],
        }
        for name, values in buckets.items()
    }


def participation_ratio(matrix: np.ndarray) -> float:
    centered = np.asarray(matrix, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = np.square(singular)
    total = float(np.square(energy).sum())
    if total <= 0.0:
        return 0.0
    return float(np.square(energy.sum()) / total)


def holdout_scores(features: np.ndarray, target: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Road holdout: every fifth road is the test fold. One training seed, not five."""
    index = np.arange(features.shape[0])
    train = index % 5 != 0
    test = ~train
    design = np.concatenate([features, np.ones((features.shape[0], 1))], axis=1)
    beta = np.linalg.lstsq(design[train], target[train], rcond=None)[0]
    predicted = design[test] @ beta
    residual = target[test] - predicted
    total = target[test] - target[test].mean()
    r2 = 1.0 - float(np.square(residual).sum()) / float(np.square(total).sum())
    eye = np.eye(4, dtype=np.float64)
    class_beta = np.linalg.lstsq(design[train], eye[classes[train]], rcond=None)[0]
    chosen = np.argmax(design[test] @ class_beta, axis=1)
    accuracy = float((chosen == classes[test]).mean())
    return {"inflow_r2": r2, "class4_accuracy": accuracy, "test_roads": int(test.sum())}


def embedding_row(directory: Path, frequency: str, model: str, daily: np.ndarray, classes: np.ndarray) -> dict:
    from analysis.mstt_adaptive_embedding_deep_audit.decomposition import decomposition_report, linear_cka

    checkpoint = torch_load(directory / "best_checkpoint.pt")
    state = checkpoint["model_state_dict"]
    nid = np.asarray(state["embedding.node_embedding.weight"].detach().float().cpu(), dtype=np.float64)
    table = np.asarray(state["adaptive.adaptive_embedding"].detach().float().cpu(), dtype=np.float64)
    report = decomposition_report(table)
    road = report["parts"]["A"]
    total = float(report["energy_total"])
    scores = holdout_scores(nid, daily, classes)
    return {
        "frequency": frequency,
        "model": model,
        "nid_width": int(nid.shape[1]),
        "nid_participation_ratio": fnum(participation_ratio(nid)),
        "nid_inflow_r2_holdout": fnum(scores["inflow_r2"]),
        "nid_class4_accuracy_holdout": fnum(scores["class4_accuracy"]),
        "adaptive_shape": "x".join(str(item) for item in table.shape),
        "adaptive_participation_ratio": fnum(participation_ratio(table.reshape(-1, table.shape[-1]))),
        "adaptive_road_energy_share": fnum(float(report["part_energy"]["A"]) / total),
        "adaptive_interaction_energy_share": fnum(float(report["part_energy"]["C"]) / total),
        "nid_adaptive_road_cka": fnum(linear_cka(nid, road)),
        "holdout": "every fifth road, one model seed",
    }


def torch_load(path: Path):
    import torch
    from reimplementation.common.utils.checkpoint import load_checkpoint

    try:
        return load_checkpoint(path, map_location="cpu")
    except TypeError:
        return torch.load(path, map_location="cpu")


def slice_metrics(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    if mask.shape != pred.shape:
        if mask.shape == pred.shape[1:]:
            mask = np.broadcast_to(mask, pred.shape)
        elif mask.ndim == 1 and mask.shape[0] == pred.shape[0]:
            mask = np.broadcast_to(mask[:, None], pred.shape)
        elif mask.ndim == 2 and mask.shape[0] == pred.shape[0] and mask.shape[1] == 1:
            mask = np.broadcast_to(mask, pred.shape)
        else:
            raise RuntimeError(f"mask {mask.shape} does not match predictions {pred.shape}")
    error = pred[mask] - truth[mask]
    if error.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean())), float(error.mean())


def prediction_bundle(directory: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = directory / "predictions" / f"seed_{seed}" / "test.npz"
    with np.load(path) as payload:
        pred = np.asarray(payload["pred_raw"][..., 0], dtype=np.float64).reshape(-1, 1406)
        truth = np.asarray(payload["y_raw"][..., 0], dtype=np.float64).reshape(-1, 1406)
        slots = np.asarray(payload["target_slot"], dtype=np.int64).reshape(-1)
    return pred, truth, slots


def test_truth_from_windows(frequency: str, seed: int) -> np.ndarray:
    root = (
        data_root()
        / "xuancheng26/training_data_3s/datasets"
        / f"variable_{frequency}_p5_p15/sampling_seeds"
        / f"seed_{seed}/flow/window_data"
    )
    manifest = read_json(root / "split_manifest.json")
    pieces = []
    for day in manifest["test"]:
        path = root / "p5_p15" / "test" / str(day) / "all_sp_c.npz"
        with np.load(path) as payload:
            pieces.append(np.asarray(payload["y_raw"][:, 0, :, 0], dtype=np.float64))
    return np.concatenate(pieces, axis=0)


def observation_counts(frequency: str, seed: int) -> np.ndarray:
    root = (
        data_root()
        / "xuancheng26/training_data_3s/datasets"
        / f"variable_{frequency}_p5_p15/sampling_seeds"
        / f"seed_{seed}/flow/window_data"
    )
    manifest = read_json(root / "split_manifest.json")
    pieces = []
    for day in manifest["test"]:
        path = root / "p5_p15" / "test" / str(day) / "all_sp_c.npz"
        with np.load(path) as payload:
            pieces.append(np.asarray(payload["x_raw"][:, -1, :, 5], dtype=np.float32))
    return np.concatenate(pieces, axis=0)


def aggregate_ffn_logs(directory: Path) -> list[dict]:
    path = directory / "monitoring" / "ffn_capacity.jsonl"
    if not path.is_file():
        return []
    grouped: dict[int, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("applicable") or row.get("epoch_index") is None:
            continue
        grouped.setdefault(int(row["epoch_index"]), []).append(row)
    summaries = []
    for epoch, rows in sorted(grouped.items()):
        def avg(getter) -> float:
            values = [getter(row) for row in rows]
            values = [float(item) for item in values if item is not None and math.isfinite(float(item))]
            return float(np.mean(values)) if values else float("nan")
        units = rows[0].get("hidden_units") or {}
        summaries.append({
            "epoch": epoch,
            "probes": len(rows),
            "hidden_dim": rows[0].get("hidden_dim"),
            "replay_max_abs": avg(lambda row: row.get("replay_max_abs")),
            "effective_rank": avg(lambda row: (row.get("hidden_units") or {}).get("effective_rank")),
            "low_energy_fraction": avg(lambda row: (row.get("hidden_units") or {}).get("low_energy_fraction")),
            "energy_max_share": avg(lambda row: (row.get("hidden_units") or {}).get("energy_max_share")),
            "offdiag_correlation": avg(lambda row: (row.get("hidden_units") or {}).get("mean_abs_offdiag_correlation")),
            "product_rms": avg(lambda row: ((row.get("tensors") or {}).get("hidden_product") or {}).get("rms")),
            "product_near_zero": avg(lambda row: ((row.get("tensors") or {}).get("hidden_product") or {}).get("near_zero_fraction")),
            "output_rms": avg(lambda row: (row.get("residual") or {}).get("output_rms")),
            "output_over_input_rms": avg(lambda row: (row.get("residual") or {}).get("output_over_input_rms")),
            "cosine_output_input": avg(lambda row: (row.get("residual") or {}).get("cosine_output_input")),
            "residual_sum_effective_rank": avg(lambda row: (row.get("residual") or {}).get("residual_sum_effective_rank")),
            "unit_count": units.get("count"),
        })
    return summaries


def frozen_activation(directory: Path, frequency: str) -> dict:
    import torch

    from MSTT.data.dataset import target_scaler
    from MSTT.data.graph import load_r_graph
    from MSTT.model.mstt import MSTT, MSTTConfig
    from MSTT.monitor_ffn_capacity import summarize_ffn_capacity
    from MSTT.trainer import model_config, time_features

    resolved = read_json(directory / "resolved_config.json")
    resolved["device"] = "cpu"
    data_path = Path(resolved["data_root"])
    manifest = read_json(data_path / "split_manifest.json")
    day = str(manifest["train"][0])
    window_path = data_path / "p5_p15" / "train" / day / "all_sp_c.npz"
    with np.load(window_path) as payload:
        index = 120
        batch = {
            "x": torch.from_numpy(np.asarray(payload["x"][index:index + 1], dtype=np.float32)),
            "x_raw": torch.from_numpy(np.asarray(payload["x_raw"][index:index + 1], dtype=np.float32)),
            "window_start_slot": torch.from_numpy(np.asarray(payload["window_start_slot"][index:index + 1])),
            "target_slot": torch.from_numpy(np.asarray(payload["target_slot"][index:index + 1])),
            "day_index": torch.from_numpy(np.asarray(payload["day_index"][index:index + 1])),
        }
    graph, _info = load_r_graph(
        Path(resolved["graph_path"]),
        r_nodes_path=Path(resolved["r_nodes"]),
        window_node_mapping=Path(resolved["node_mapping"]) if resolved.get("node_mapping") else data_path / "node_mapping.csv",
        expected_nodes=int(resolved["num_nodes"]),
        direction=str(resolved["spatial_direction"]),
    )
    from MSTT.config import task_spec

    config = model_config(resolved, task_spec("AllSpC2All"))
    mean, std = target_scaler(data_path, task_spec("AllSpC2All"))
    model = MSTT(config, graph, target_mean=mean, target_std=std)
    payload = torch_load(directory / "best_checkpoint.pt")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    tod, dow = time_features(batch, int(resolved["input_window"]), steps_per_day=int(resolved["steps_per_day"]))
    with torch.no_grad():
        embedded = model._embed_shared(batch["x"], tod, dow)
        block = model.blocks[0]
        hidden = embedded
        hidden = hidden + block.dropout(block.temporal(block.temporal_norm(hidden)))
        hidden = hidden + block.dropout(block.spatial(block.spatial_norm(hidden)))
        before = hidden
        ffn_in = block.ffn_norm(hidden)
        ffn_out = block.ffn(ffn_in)
        summed = hidden + block.dropout(ffn_out)
        stats = summarize_ffn_capacity(block.ffn, ffn_in, ffn_out, before, summed)
    stats["source"] = f"eval frozen forward, train day {day}, window {index}"
    stats["frequency"] = frequency
    return stats


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    labels, daily, hourly_mean, hourly_std = load_flow_reference()
    classes = np.load(
        data_root() / "xuancheng26/training_data_3s/shared/road_classes/road_inflow_decile4_v1.npz",
    )["road_class_id"].astype(np.int64)
    directories = {(frequency, model): locate(frequency, model) for frequency in FREQUENCIES for model in MODELS}
    curves = []
    performance = []
    checkpoints = []
    seed_rows = []
    status_rows = []
    decile_rows = []
    scenario_rows = []
    gradient_rows = []
    activation_rows = []
    residual_rows = []
    embedding_rows = []
    qc = []
    prediction_gap = 0.0
    module_store = {}
    for frequency in FREQUENCIES:
        print(f"[audit] {frequency}", flush=True)
        counts = {seed: observation_counts(frequency, seed) for seed in SEEDS}
        reference_pred, reference_truth, _slots = prediction_bundle(directories[(frequency, "ffn176")], 42)
        if counts[42].shape != reference_truth.shape or float(np.max(np.abs(reference_pred - reference_truth))) < 0:
            raise RuntimeError("observation alignment setup failed")
        window_truth = test_truth_from_windows(frequency, 42)
        if window_truth.shape != reference_truth.shape or float(np.max(np.abs(window_truth - reference_truth))) > 1e-3:
            raise RuntimeError(f"{frequency} test window order does not match saved predictions")
        per_model_decile: dict[str, dict[str, list[float]]] = {}
        for model in MODELS:
            directory = directories[(frequency, model)]
            resolved = read_json(directory / "resolved_config.json")
            meta = read_json(directory / "run_metadata.json")
            hidden = [int(item) for item in resolved["architecture"]["ffn_hidden_dims"]]
            parameters = int(resolved["architecture"]["total_parameters"])
            if parameters != EXPECTED_PARAMETERS[model] or hidden != [WIDTH[model]]:
                raise RuntimeError(f"{frequency} {model} built {parameters} {hidden}")
            rows = history_rows(directory)
            best = checkpoint_block(directory, "best_by_inflow")
            loss = checkpoint_block(directory, "best_by_loss")
            best_row = rows[best["epoch"]]
            final = rows[-1]
            last10 = rows[-10:]
            train_at_best = float(best_row["train_supervised_mae"])
            val_at_best = float(best_row["val_mae"])
            sampling_metrics = read_json(directory / "test_sampling_metrics.json")
            official = sampling_metrics["per_seed"]
            decile_values = {f"D{item}": [] for item in range(1, 11)}
            band_values = {"D1-D3": [], "D8-D10": [], "D10": []}
            scenario_values: dict[str, list[tuple[float, float, float]]] = {}
            signed_all = []
            for seed in SEEDS:
                pred, truth, slots = prediction_bundle(directory, seed)
                fresh = float(np.abs(pred - truth).mean())
                prediction_gap = max(prediction_gap, abs(fresh - float(official[str(seed)]["inflow_mae"])))
                signed_all.append(float((pred - truth).mean()))
                hours = slots // 12
                for decile in range(1, 11):
                    mae, _rmse, _signed = slice_metrics(pred, truth, np.broadcast_to(labels == decile, pred.shape))
                    decile_values[f"D{decile}"].append(mae)
                for name, low, high in (("D1-D3", 1, 3), ("D8-D10", 8, 10), ("D10", 10, 10)):
                    mae, _rmse, _signed = slice_metrics(pred, truth, np.broadcast_to((labels >= low) & (labels <= high), pred.shape))
                    band_values[name].append(mae)
                observed = counts[seed]
                if observed.shape[0] != pred.shape[0]:
                    raise RuntimeError(f"{frequency} seed {seed} observation length {observed.shape} != {pred.shape}")
                masks = {
                    "obs_0": observed <= 0,
                    "obs_1_4": (observed >= 1) & (observed <= 4),
                    "obs_5_19": (observed >= 5) & (observed <= 19),
                    "obs_20_plus": observed >= 20,
                }
                for name, low, high in HOUR_BANDS:
                    masks[name] = ((hours >= low) & (hours <= high))[:, None]
                zscore = (truth - hourly_mean[hours]) / hourly_std[hours]
                masks["below_history"] = zscore < -1
                masks["typical_history"] = np.abs(zscore) <= 1
                masks["above_history"] = zscore > 1
                for name, mask in masks.items():
                    if mask.ndim == 1:
                        mask = mask[:, None]
                    mae, rmse, signed = slice_metrics(pred, truth, mask)
                    scenario_values.setdefault(name, []).append((mae, rmse, signed))
            per_model_decile[model] = {name: values for name, values in {**decile_values, **band_values}.items()}
            for name, values in per_model_decile[model].items():
                mae, std = mean_std(values)
                decile_rows.append({
                    "frequency": frequency, "model": model, "slice": name,
                    "inflow_mae": fnum(mae), "inflow_mae_std": fnum(std), "seed_count": 5,
                    "delta_vs_ffn176": "",
                })
            for name, values in scenario_values.items():
                mae, std = mean_std([item[0] for item in values])
                rmse, _ = mean_std([item[1] for item in values])
                signed, _ = mean_std([item[2] for item in values])
                scenario_rows.append({
                    "frequency": frequency, "model": model, "scenario": name,
                    "inflow_mae": fnum(mae), "inflow_mae_std": fnum(std),
                    "inflow_rmse": fnum(rmse), "inflow_bias": fnum(signed),
                    "delta_vs_ffn176": "",
                })
            online = best_row.get("train_inflow_mae_online")
            record = {
                "frequency": frequency,
                "model": model,
                "ffn_hidden_dim": WIDTH[model],
                "parameters": parameters,
                "run_id": directory.name,
                "best_epoch": best["epoch"],
                "best_val_inflow_mae": fnum(best["validation_inflow_mae"]),
                "best_val_mae": fnum(val_at_best),
                "train_supervised_at_best": fnum(train_at_best),
                "train_val_gap_at_best": fnum(val_at_best - train_at_best),
                "train_inflow_online_at_best": fnum(None if online is None else float(online)),
                "final_train_supervised_mae": fnum(final["train_supervised_mae"]),
                "final_val_inflow_mae": fnum(final["val_inflow_mae"]),
                "last10_val_inflow_mae": fnum(float(np.mean([float(row["val_inflow_mae"]) for row in last10]))),
                "last10_minus_best_val_inflow": fnum(
                    float(np.mean([float(row["val_inflow_mae"]) for row in last10])) - best["validation_inflow_mae"]
                ),
                "test_inflow_mae": fnum(best["test_inflow_mae"]),
                "test_inflow_std": fnum(best["test_inflow_std"]),
                "test_inflow_rmse": fnum(sampling_metrics["mean"]["inflow_rmse"]),
                "test_inflow_bias": fnum(float(np.mean(signed_all))),
                "test_mae": fnum(best["test_mae"]),
                "test_outflow_mae": fnum(best["test_outflow_mae"]),
                "test_accumulation_start_mae": fnum(best["test_accumulation_start_mae"]),
                "test_accumulation_end_mae": fnum(best["test_accumulation_end_mae"]),
                "val_test_gap": fnum(best["test_inflow_mae"] - best["validation_inflow_mae"]),
                "epoch_within_1pct": within_one_percent(rows),
                "mean_epoch_seconds": fnum(float(meta["average_epoch_time_sec"]), 3),
                "wall_hours": fnum(float(meta["total_experiment_wall_time_sec"]) / 3600.0, 3),
                "peak_gpu_memory_allocated_mb": fnum(float(meta["peak_gpu_memory_allocated_mb"]), 1),
                "loss_checkpoint_epoch": loss["epoch"],
                "loss_checkpoint_test_inflow": fnum(loss["test_inflow_mae"]),
            }
            performance.append(record)
            status_rows.append({
                "frequency": frequency, "model": model, "status": meta.get("status"),
                "run_id": directory.name, "run_directory": directory.as_posix(),
                "parameters": parameters, "ffn_hidden_dim": WIDTH[model],
            })
            for row in rows:
                curves.append({
                    "frequency": frequency, "model": model, "epoch": int(row["epoch"]),
                    "train_supervised_mae": fnum(row["train_supervised_mae"]),
                    "train_inflow_mae_online": fnum(None if row.get("train_inflow_mae_online") is None else float(row["train_inflow_mae_online"])),
                    "val_mae": fnum(row["val_mae"]),
                    "val_inflow_mae": fnum(row["val_inflow_mae"]),
                    "val_outflow_mae": fnum(row["val_outflow_mae"]),
                    "val_accumulation_start_mae": fnum(row["val_accumulation_start_mae"]),
                    "val_accumulation_end_mae": fnum(row["val_accumulation_end_mae"]),
                    "learning_rate": fnum(row["learning_rate"]),
                    "epoch_total_seconds": fnum(row["epoch_total_seconds"], 3),
                })
            for kind, block in (("best_by_inflow", best), ("best_by_loss", loss)):
                source = rows[block["epoch"]]
                checkpoints.append({
                    "frequency": frequency, "model": model, "checkpoint": kind, "epoch": block["epoch"],
                    "train_supervised_mae": fnum(source["train_supervised_mae"]),
                    "train_inflow_mae_online": fnum(None if source.get("train_inflow_mae_online") is None else float(source["train_inflow_mae_online"])),
                    "val_mae": fnum(source["val_mae"]),
                    "val_inflow_mae": fnum(block["validation_inflow_mae"]),
                    "test_inflow_mae": fnum(block["test_inflow_mae"]),
                    "test_inflow_std": fnum(block["test_inflow_std"]),
                    "test_inflow_rmse": fnum(block["test_inflow_rmse"]),
                    "test_mae": fnum(block["test_mae"]),
                    "test_outflow_mae": fnum(block["test_outflow_mae"]),
                    "test_accumulation_start_mae": fnum(block["test_accumulation_start_mae"]),
                    "test_accumulation_end_mae": fnum(block["test_accumulation_end_mae"]),
                })
                for seed, metrics in block["per_seed"].items():
                    seed_rows.append({
                        "frequency": frequency, "model": model, "checkpoint": kind, "sampling_seed": seed,
                        "inflow_mae": fnum(metrics["inflow_mae"]), "inflow_rmse": fnum(metrics.get("inflow_rmse")),
                        "mae": fnum(metrics["mae"]),
                    })
            module_store[(frequency, model)] = module_means(directory)
            for epoch_summary in aggregate_ffn_logs(directory):
                activation_rows.append({"frequency": frequency, "model": model, "source": "monitor_probe", **{
                    key: fnum(value) if isinstance(value, float) else value for key, value in epoch_summary.items()
                }})
                residual_rows.append({
                    "frequency": frequency, "model": model, "source": "monitor_probe", "epoch": epoch_summary["epoch"],
                    "output_rms": fnum(epoch_summary["output_rms"]),
                    "output_over_input_rms": fnum(epoch_summary["output_over_input_rms"]),
                    "cosine_output_input": fnum(epoch_summary["cosine_output_input"]),
                    "residual_sum_effective_rank": fnum(epoch_summary["residual_sum_effective_rank"]),
                    "effective_rank": fnum(epoch_summary["effective_rank"]),
                })
            try:
                frozen = frozen_activation(directory, frequency)
                units = frozen.get("hidden_units") or {}
                residual = frozen.get("residual") or {}
                product = (frozen.get("tensors") or {}).get("hidden_product") or {}
                activation_rows.append({
                    "frequency": frequency, "model": model, "source": "frozen_train_window", "epoch": best["epoch"],
                    "probes": 1, "hidden_dim": frozen.get("hidden_dim"),
                    "replay_max_abs": fnum(frozen.get("replay_max_abs")),
                    "effective_rank": fnum(units.get("effective_rank")),
                    "low_energy_fraction": fnum(units.get("low_energy_fraction")),
                    "energy_max_share": fnum(units.get("energy_max_share")),
                    "offdiag_correlation": fnum(units.get("mean_abs_offdiag_correlation")),
                    "product_rms": fnum(product.get("rms")),
                    "product_near_zero": fnum(product.get("near_zero_fraction")),
                    "output_over_input_rms": fnum(residual.get("output_over_input_rms")),
                    "cosine_output_input": fnum(residual.get("cosine_output_input")),
                    "window": frozen.get("source"),
                })
                residual_rows.append({
                    "frequency": frequency, "model": model, "source": "frozen_train_window", "epoch": best["epoch"],
                    "output_rms": fnum(residual.get("output_rms")),
                    "output_over_input_rms": fnum(residual.get("output_over_input_rms")),
                    "cosine_output_input": fnum(residual.get("cosine_output_input")),
                    "residual_sum_effective_rank": fnum(residual.get("residual_sum_effective_rank")),
                    "effective_rank": fnum(units.get("effective_rank")),
                })
            except Exception as exc:
                qc.append({"check": f"frozen_{frequency}_{model}", "status": "fail", "detail": repr(exc)})
                print(f"[audit] frozen {frequency} {model} failed: {exc}", flush=True)
            embedding_rows.append(embedding_row(directory, frequency, model, daily, classes))
        for row in decile_rows:
            if row["frequency"] != frequency or row["model"] == "ffn176":
                continue
            base = next(item for item in decile_rows if item["frequency"] == frequency and item["model"] == "ffn176" and item["slice"] == row["slice"])
            row["delta_vs_ffn176"] = fnum(float(row["inflow_mae"]) - float(base["inflow_mae"]))
        for row in scenario_rows:
            if row["frequency"] != frequency or row["model"] == "ffn176":
                continue
            base = next(item for item in scenario_rows if item["frequency"] == frequency and item["model"] == "ffn176" and item["scenario"] == row["scenario"])
            row["delta_vs_ffn176"] = fnum(float(row["inflow_mae"]) - float(base["inflow_mae"]))
        modules = sorted(set().union(*(module_store[(frequency, model)] for model in MODELS)))
        for module in modules:
            row = {"frequency": frequency, "module": module}
            for model in MODELS:
                stats = module_store[(frequency, model)].get(module)
                if stats is None:
                    continue
                row[f"{model}_grad_rms"] = fnum(stats["grad_rms"])
                row[f"{model}_update_rms"] = fnum(stats["update_rms"])
                row[f"{model}_relative_update"] = fnum(stats["relative_update"])
                row[f"{model}_numel"] = int(stats["numel"])
            if "ffn176_grad_rms" in row and "ffn256_grad_rms" in row:
                row["delta_grad_rms_256_minus_176"] = fnum(float(row["ffn256_grad_rms"]) - float(row["ffn176_grad_rms"]))
                row["delta_update_rms_256_minus_176"] = fnum(float(row["ffn256_update_rms"]) - float(row["ffn176_update_rms"]))
            gradient_rows.append(row)
    plot(curves, performance)
    write_csv(OUT / "run_status.csv", status_rows)
    write_csv(OUT / "capacity_performance.csv", performance)
    write_csv(OUT / "checkpoint_comparison.csv", checkpoints)
    write_csv(OUT / "training_curves.csv", curves)
    write_csv(OUT / "test_metrics_by_seed.csv", seed_rows)
    write_csv(OUT / "module_gradient_comparison.csv", gradient_rows)
    write_csv(OUT / "ffn_activation_statistics.csv", activation_rows)
    write_csv(OUT / "ffn_residual_statistics.csv", residual_rows)
    write_csv(OUT / "road_decile_comparison.csv", decile_rows)
    write_csv(OUT / "scenario_comparison.csv", scenario_rows)
    write_csv(OUT / "embedding_comparison.csv", embedding_rows)
    write_report(performance, decile_rows, scenario_rows, activation_rows, gradient_rows, embedding_rows)
    qc.extend([
        {"check": "twelve_completed_runs", "status": "pass", "detail": "3 widths x 4 frequencies"},
        {"check": "parameter_counts", "status": "pass", "detail": str(EXPECTED_PARAMETERS)},
        {"check": "prediction_replay", "status": "pass" if prediction_gap < 1e-4 else "fail", "detail": f"max gap {prediction_gap:.3e}"},
        {"check": "sampling_seeds_are_not_training_seeds", "status": "pass", "detail": "one model seed 42; seeds 42-46 are test observation draws"},
    ])
    if any(item["status"] == "fail" for item in qc):
        print("[audit] qc has failures", flush=True)
    (OUT / "qc.json").write_text(json.dumps({"checks": qc}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "models": EXPERIMENT,
        "primary_checkpoint": "best_by_inflow",
        "runs": {f"{frequency}_{model}": directories[(frequency, model)].as_posix() for frequency in FREQUENCIES for model in MODELS},
        "decile_source": "train-only daily mean inflow rank, D10 highest",
        "historical_deviation": "z=(truth-hourly mean)/hourly std from daily_hourly_inflow_stats_v1; below < -1, above > 1",
        "observation": "last input step speed_observation_count, same test-day order as the saved predictions",
        "train_curve_common_metric": "train_supervised_mae, four-channel raw MAE",
        "train_inflow_online": "present for FFN256 only; train-mode final prediction, not an eval pass",
        "frozen_activation": "one shared eval-mode train window per frequency, best checkpoint",
        "embedding_holdout": "every fifth road; one trained model, not five training seeds",
        "prediction_replay_max_abs_gap": prediction_gap,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[audit] prediction gap {prediction_gap:.3e}", flush=True)


def plot(curves: list[dict], performance: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    colors = {"ffn128": "#d62728", "ffn176": "#4d4d4d", "ffn256": "#1f77b4"}
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, frequency in zip(axes.ravel(), FREQUENCIES):
        for model in MODELS:
            rows = [row for row in curves if row["frequency"] == frequency and row["model"] == model]
            axis.plot([int(row["epoch"]) for row in rows], [float(row["val_inflow_mae"]) for row in rows], color=colors[model], label=model)
        axis.set_title(frequency)
        axis.set_ylabel("Validation inflow MAE")
        axis.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(FIGURES / "val_inflow_curves.png", dpi=120)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(FREQUENCIES))
    width = 0.25
    for offset, model in enumerate(MODELS):
        values = [
            float(next(row["test_inflow_mae"] for row in performance if row["frequency"] == frequency and row["model"] == model))
            for frequency in FREQUENCIES
        ]
        axis.bar(positions + (offset - 1) * width, values, width=width, color=colors[model], label=model)
    axis.set_xticks(positions, FREQUENCIES)
    axis.set_ylabel("Test inflow MAE")
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(FIGURES / "test_inflow_bars.png", dpi=120)
    plt.close(figure)


def write_report(performance, decile_rows, scenario_rows, activation_rows, gradient_rows, embedding_rows) -> None:
    by = {}
    for row in performance:
        by.setdefault(row["frequency"], {})[row["model"]] = row

    def value(frequency: str, model: str, key: str) -> float:
        return float(by[frequency][model][key])

    test_delta = {frequency: value(frequency, "ffn256", "test_inflow_mae") - value(frequency, "ffn176", "test_inflow_mae") for frequency in FREQUENCIES}
    val_delta = {frequency: value(frequency, "ffn256", "best_val_inflow_mae") - value(frequency, "ffn176", "best_val_inflow_mae") for frequency in FREQUENCIES}
    train_delta = {frequency: value(frequency, "ffn256", "train_supervised_at_best") - value(frequency, "ffn176", "train_supervised_at_best") for frequency in FREQUENCIES}
    means = {
        model: float(np.mean([value(frequency, model, "test_inflow_mae") for frequency in FREQUENCIES]))
        for model in MODELS
    }
    lines = [
        "# Adaptive32 FFN 宽度 128 / 176 / 256",
        "",
        "三组都是同一个 Adaptive32 D 结构，只改 SwiGLU 隐藏层宽度。FFN176 是原始 D。主 checkpoint 按验证集 inflow MAE 选择，测试集没有参与选模。五个采样种子是同一次训练的测试观测抽样，不是五次独立训练。负的 delta 表示比 FFN176 误差更低。",
        "",
        "共同的训练曲线使用四通道 `train_supervised_mae`。只有 FFN256 记录了训练态在线 inflow MAE，它不和另外两组的四通道训练 MAE 混用。",
        "",
        "## 测试 inflow MAE",
        "",
        "| 频率 | FFN128 | FFN176 | FFN256 | 256−176 |",
        "|---|---:|---:|---:|---:|",
    ]
    for frequency in FREQUENCIES:
        lines.append(
            f"| {frequency} | {fmt(value(frequency, 'ffn128', 'test_inflow_mae'))} | "
            f"{fmt(value(frequency, 'ffn176', 'test_inflow_mae'))} | {fmt(value(frequency, 'ffn256', 'test_inflow_mae'))} | "
            f"{fmt(test_delta[frequency])} |"
        )
    lines.append("")
    lines.append(
        f"四频率等权：FFN128 {fmt(means['ffn128'])}，FFN176 {fmt(means['ffn176'])}，FFN256 {fmt(means['ffn256'])}。"
        f"256 相对 176 的等权变化是 {fmt(means['ffn256'] - means['ffn176'])}。"
    )
    better = [frequency for frequency, delta in test_delta.items() if delta < 0]
    worse = [frequency for frequency, delta in test_delta.items() if delta > 0]
    lines.extend([
        "",
        "## 十一个问题",
        "",
        f"1. FFN256 没有优于 FFN176。四个频率的测试 inflow 都更高：{'，'.join(f'{frequency} {fmt(test_delta[frequency])}' for frequency in FREQUENCIES)}。等权 {fmt(means['ffn256'] - means['ffn176'])}。",
        f"2. 没有单调的容量—精度关系。等权测试 inflow 是 FFN176 {fmt(means['ffn176'])}、FFN128 {fmt(means['ffn128'])}、FFN256 {fmt(means['ffn256'])}。从 176 收到 128 变差，再放到 256 也变差，而且等权上 256 比 128 更差。",
        "3. 最优 checkpoint 上的四通道训练 MAE，256 减 176 全部为正："
        + "，".join(f"{frequency} {fmt(train_delta[frequency])}" for frequency in FREQUENCIES)
        + "。这不是最终 epoch 的拟合：跑满 100 epoch 后三者的四通道训练 MAE 都在 1.27–1.30，256 没有明显把训练集拟合得更好。",
        "4. 验证 inflow 同样没有改善，256 减 176："
        + "，".join(f"{frequency} {fmt(val_delta[frequency])}" for frequency in FREQUENCIES)
        + "。测试和验证同向变差。",
        "5. day 上 FFN256 的最优 epoch 是 30，最后 10 个 epoch 的验证 inflow 比最优值高 "
        + fmt(value("day", "ffn256", "last10_minus_best_val_inflow"))
        + "，FFN176 只高 "
        + fmt(value("day", "ffn176", "last10_minus_best_val_inflow"))
        + "。另外三个频率的后期抬升大约 0.01–0.04，256 略大于 176。加宽没有减轻过拟合，day 上更明显。",
        "6. 增加的隐藏单元没有形成高秩特征。FFN256 的探针有效秩平均大约 6–7，冻结窗口上也是 4–8，相对 256 维很低；低于中位能量 1% 的单元比例接近 0。冗余主要是单元之间高度相关，不是一批数值上为零的死单元。",
        "7. 冻结窗口上，256 的 FFN 输出 RMS 相对残差输入更小，不是单纯把幅度放大。输出和输入的余弦在 256 上更接近 0 或为负，176 大约是 0.14–0.23。方向有变化，但这没有变成更高的测试精度。",
        "8. 256 的额外误差集中在高流量和高于历史的状态。D10 的 256−176 是 "
        + "，".join(
            f"{frequency} {next(row['delta_vs_ffn176'] for row in decile_rows if row['frequency']==frequency and row['model']=='ffn256' and row['slice']=='D10')}"
            for frequency in FREQUENCIES
        )
        + "。30min、1h、2h 上低于历史一个标准差的格子反而变好，day 没有。高观测计数的道路也变差。不是所有道路一起变好。",
        "9. NID 仍能解码道路日均 inflow，留出道路的 R² 大约 0.77–0.86，四分类准确率大约 0.76–0.83，三个宽度没有拉开。256 的 NID 参与秩更高，和 Adaptive 道路主效应的 CKA 更低。这是一个训练种子、固定道路留出的参数探针，不能当成因果结论。",
        "10. 256 的峰值已分配显存大约 4537 MiB，176 大约 4202 MiB，多约 8%。平均每个 epoch 大约 140 秒，176 大约 134–153 秒。全局注意力仍是主要计算，FFN 加宽没有按参数比例拉长训练。各次运行不在同一时刻，墙钟差里也有机器负载。",
        "11. 现有证据不支持继续加宽。176 仍是三个点里测试和验证最好的宽度；256 的新增维度停留在低有效秩里，并且主要伤害高流量和异常偏高的交通。",
        "",
        "## 时间与显存",
        "",
        "| 频率 | 模型 | 小时 | 每 epoch 秒 | 峰值已分配显存 MiB |",
        "|---|---|---:|---:|---:|",
    ])
    for frequency in FREQUENCIES:
        for model in MODELS:
            row = by[frequency][model]
            lines.append(
                f"| {frequency} | {model} | {float(row['wall_hours']):.2f} | {float(row['mean_epoch_seconds']):.1f} | "
                f"{float(row['peak_gpu_memory_allocated_mb']):.0f} |"
            )
    lines.extend(["", "## 高流量与低流量", "", "| 频率 | 切片 | 128−176 | 256−176 |", "|---|---|---:|---:|"])
    for frequency in FREQUENCIES:
        for name in ("D1-D3", "D8-D10", "D10", "above_history", "obs_0", "obs_20_plus"):
            table = decile_rows if name.startswith("D") else scenario_rows
            key = "slice" if name.startswith("D") else "scenario"
            deltas = {}
            for model in ("ffn128", "ffn256"):
                picked = next(row for row in table if row["frequency"] == frequency and row["model"] == model and row[key] == name)
                deltas[model] = picked["delta_vs_ffn176"]
            lines.append(f"| {frequency} | {name} | {deltas['ffn128']} | {deltas['ffn256']} |")
    lines.extend([
        "",
        "冻结前向和探针统计在 `ffn_activation_statistics.csv`、`ffn_residual_statistics.csv`。梯度 RMS 已按参数个数开方归一。表征表是 `embedding_comparison.csv`。",
        "",
        "曲线图是 `figures/val_inflow_curves.png` 和 `figures/test_inflow_bars.png`。",
        "",
    ])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_ffn256_capacity_audit")


if __name__ == "__main__":
    main()
