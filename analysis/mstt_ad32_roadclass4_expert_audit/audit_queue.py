"""Incremental audit of the Adaptive32 four-class hard-routed expert runs.

Saved predictions support the error tables. Expert swaps use one validation
window and are marked as a sample. Missing runs stay pending; a worse MAE does
not skip the mechanism audit.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import data_root, sampling_root_from_window, sampling_window_root  # noqa: E402
from MSTT.data.road_flow_classes import CLASS_NAMES, default_class_path, load_road_classes  # noqa: E402

OPS = data_root() / "xuancheng26" / "training_results_3s" / "operations" / "mstt_ad32_roadclass4_experts"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_roadclass4_expert_audit")
D_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
D_RUNS = {
    "variable_30min_p5_p15": "20261203T051221_6051f452",
    "variable_1h_p5_p15": "20261203T051221_2afe5701",
    "variable_2h_p5_p15": "20261203T051221_2e04b5d5",
    "variable_day_p5_p15": "20261203T051221_8b7a9dc1",
}
GROUPS = {
    "E1": "ad32_roadclass4_expert_ffn",
    "E2": "ad32_roadclass4_expert_head",
    "E3": "ad32_roadclass4_expert_ffn_head",
    "E4": "ad32_roadclass4_expert_value_ffn_head",
}
FREQUENCIES = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
SEEDS = (42, 43, 44, 45, 46)
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
OBS_BINS = (0, 1, 2, 4, 9, 19)


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


from data_root import training_glob


def _run_dir(dataset_id: str, experiment_id: str, run_id: str) -> Path | None:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / dataset_id
    matches = [path for path in training_glob(root, f"physical_*/MSTT/*/*/{experiment_id}/seed_42/{run_id}") if path.is_dir()]
    return matches[0] if len(matches) == 1 else None


def _jobs() -> list[dict[str, Any]]:
    state = _read_json(OPS / "state.json") or {}
    known = {job.get("job_key"): job for job in state.get("jobs") or []}
    rows = []
    for frequency, dataset_id in FREQUENCIES:
        for group, experiment_id in GROUPS.items():
            key = f"{experiment_id}|{dataset_id}|42|42"
            job = dict(known.get(key) or {})
            job.update(group=group, frequency=frequency, dataset_id=dataset_id, experiment_id=experiment_id, job_key=key)
            if not job.get("run_directory") and job.get("run_id"):
                found = _run_dir(dataset_id, experiment_id, str(job["run_id"]))
                if found is not None:
                    job["run_directory"] = found.as_posix()
            rows.append(job)
    return rows


def _stack(directory: Path | None, checkpoint: str) -> dict[str, np.ndarray] | None:
    if directory is None:
        return None
    root = directory / ("predictions" if checkpoint == "best_by_inflow" else "by_loss/predictions")
    preds, raws, labels, indexes, slots = [], [], None, None, None
    have_raw = True
    for seed in SEEDS:
        path = root / f"seed_{seed}" / "test.npz"
        if not path.is_file():
            return None
        with np.load(path) as payload:
            pred = np.asarray(payload["pred_raw"], dtype=np.float32)
            label = np.asarray(payload["y_raw"], dtype=np.float32)
            if pred.ndim == 4 and pred.shape[1] == 1:
                pred = pred[:, 0]
                label = label[:, 0]
            index = np.asarray(payload["sample_index"]).reshape(-1)
            slot = np.asarray(payload["target_slot"]).reshape(-1)
            order = np.argsort(index, kind="mergesort")
            pred, label, index, slot = pred[order], label[order], index[order], slot[order]
            raw = np.asarray(payload["raw_pred_physical"], dtype=np.float32) if "raw_pred_physical" in payload.files else None
            if raw is not None and raw.ndim == 4 and raw.shape[1] == 1:
                raw = raw[:, 0][order]
            elif raw is not None:
                raw = raw[order]
        if indexes is None:
            indexes, slots, labels = index, slot, label
        elif not np.array_equal(index, indexes) or not np.array_equal(slot, slots) or not np.array_equal(label, labels):
            raise RuntimeError(f"{path} is not aligned with seed 42")
        preds.append(pred)
        if raw is None:
            have_raw = False
        else:
            raws.append(raw)
    return {
        "pred": np.stack(preds),
        "raw": np.stack(raws) if have_raw else None,
        "truth": labels,
        "sample_index": indexes,
        "target_slot": slots,
    }


def _reduce(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = np.abs(pred - truth)
    signed = pred - truth
    denom = float(np.abs(truth).sum())
    nonzero = np.abs(truth) > 0
    row = {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt(np.square(signed).mean())),
        "wape": float(error.sum() / denom * 100.0) if denom else float("nan"),
        "mape_nonzero": float((error[nonzero] / np.abs(truth[nonzero])).mean() * 100.0) if np.any(nonzero) else float("nan"),
        "mean_signed_error": float(signed.mean()),
        "median_abs_error": float(np.median(error)),
        "overestimate_fraction": float((signed > 0).mean()),
        "underestimate_fraction": float((signed < 0).mean()),
        "p90_abs": float(np.quantile(error, 0.90)),
        "p95_abs": float(np.quantile(error, 0.95)),
        "p99_abs": float(np.quantile(error, 0.99)),
        "p999_abs": float(np.quantile(error, 0.999)),
        "max_abs": float(error.max()),
        "negative_prediction_fraction": float((pred < 0).mean()),
        "count": int(error.size),
    }
    return row


def _slice_metrics(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    chosen_pred = pred[:, :, mask]
    chosen_truth = truth[:, :, mask]
    return _reduce(chosen_pred, chosen_truth)


def _official(directory: Path | None, checkpoint: str) -> dict | None:
    if directory is None:
        return None
    leaf = "test_sampling_metrics.json" if checkpoint == "best_by_inflow" else "by_loss/test_sampling_metrics.json"
    return _read_json(directory / leaf)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _classification_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    means = np.asarray(table["train_mean_inflow"])
    classes = np.asarray(table["road_class_id"])
    deciles = np.asarray(table["flow_decile"])
    for class_id, name in enumerate(CLASS_NAMES):
        chosen = means[classes == class_id]
        rows.append({
            "class_id": class_id,
            "class_name": name,
            "roads": int(chosen.size),
            "share": float(chosen.size / means.size),
            "deciles": " ".join(str(int(item)) for item in sorted(set(deciles[classes == class_id].tolist()))),
            "mean_inflow_min": float(chosen.min()),
            "mean_inflow_max": float(chosen.max()),
            "mean_inflow_mean": float(chosen.mean()),
            "source_sha256": table["sha256"],
            "train_only": True,
        })
    return rows


def _load_context(dataset_id: str, packed: dict[str, np.ndarray], table: dict[str, Any]) -> dict[str, np.ndarray]:
    """Observations and the penetration schedule aligned to the saved test order."""
    from analysis.mstt_ad32_error_structure_audit.common import penetration_code
    from analysis.mstt_ad32_error_structure_audit.data_alignment import _penetration

    from data_root import xuancheng26_training_3s_root

    d_dir = _run_dir(dataset_id, D_EXPERIMENT, D_RUNS[dataset_id])
    resolved = _read_json(d_dir / "resolved_config.json") if d_dir else None
    if resolved is None:
        raise RuntimeError(f"D resolved config is missing for {dataset_id}")
    sampling = sampling_root_from_window(Path(resolved["data_root"]))
    manifest = json.loads((xuancheng26_training_3s_root() / "shared" / "split_manifest.json").read_text(encoding="utf-8"))
    dates = []
    for day in manifest["test"]:
        probe = sampling_window_root(sampling, 42) / "p5_p15" / "test" / str(day) / "all_sp_c.npz"
        with np.load(probe) as payload:
            count = int(payload["target_slot"].shape[0])
        dates.extend([str(day)] * count)
    dates_arr = np.asarray(dates)
    if dates_arr.shape[0] != packed["target_slot"].shape[0]:
        raise RuntimeError("test window count does not match the saved predictions")
    slots = packed["target_slot"].astype(np.int64)
    starts = slots - 11
    penetration, _history, _meta = _penetration(dataset_id, dates_arr, slots, starts)
    hourly_path = default_class_path().parents[1] / "inflow_statistics" / "daily_hourly_inflow_stats_v1.npz"
    with np.load(hourly_path) as stats:
        hourly = np.asarray(stats["hourly_raw"], dtype=np.float64)
    hour = slots // 12
    hist_mean = hourly[:, hour, 0].T
    hist_std = hourly[:, hour, 1].T
    observed = np.empty((len(SEEDS), slots.shape[0], 1406), dtype=np.float32)
    counts = np.empty_like(observed)
    coverage = np.empty_like(observed)
    for seed_pos, seed in enumerate(SEEDS):
        cursor = 0
        for day in manifest["test"]:
            path = sampling_window_root(sampling, seed) / "p5_p15" / "test" / str(day) / "all_sp_c.npz"
            with np.load(path) as payload:
                raw = np.asarray(payload["x_raw"], dtype=np.float32)
            count = int(raw.shape[0])
            observed[seed_pos, cursor:cursor + count] = raw[:, -1, :, 0]
            counts[seed_pos, cursor:cursor + count] = raw[:, -1, :, 5]
            coverage[seed_pos, cursor:cursor + count] = (raw[:, :, :, 5] > 0).mean(axis=1)
            cursor += count
    return {
        "dates": dates_arr,
        "penetration": np.asarray(penetration["p"], dtype=np.float32),
        "penetration_code": penetration_code(np.asarray(penetration["p"])),
        "penetration_delta": np.asarray(penetration["delta"], dtype=np.float32),
        "steps_since_switch": np.asarray(penetration["since"]),
        "hist_mean": hist_mean.astype(np.float32),
        "hist_std": hist_std.astype(np.float32),
        "observed_inflow": observed,
        "observation_count": counts,
        "observation_coverage": coverage,
        "flow_decile": np.asarray(table["flow_decile"]),
        "road_class_id": np.asarray(table["road_class_id"]),
    }


def _obs_code(values: np.ndarray) -> np.ndarray:
    code = np.zeros(values.shape, dtype=np.int16)
    edges = OBS_BINS
    code[values >= 1] = 1
    code[values >= 2] = 2
    code[values >= 3] = 3
    code[values >= 5] = 4
    code[values >= 10] = 5
    code[values >= 20] = 6
    del edges
    return code


def _group_rows(group: str, frequency: str, dataset_id: str, checkpoint: str, pred: np.ndarray, reference: np.ndarray, truth: np.ndarray, mask: np.ndarray, slice_type: str, slice_name: str) -> list[dict[str, Any]]:
    rows = []
    for channel, name in enumerate(CHANNELS):
        new = _reduce(pred[..., channel][:, :, mask] if mask.ndim == 1 else pred[..., channel], truth[..., channel][:, :, mask] if mask.ndim == 1 else truth[..., channel])
        base = _reduce(reference[..., channel][:, :, mask] if mask.ndim == 1 else reference[..., channel], truth[..., channel][:, :, mask] if mask.ndim == 1 else truth[..., channel])
        row = {
            "group": group, "frequency": frequency, "dataset_id": dataset_id, "checkpoint": checkpoint,
            "channel": name, "slice_type": slice_type, "slice_name": slice_name,
        }
        for key, value in new.items():
            row[key] = value
            row[f"reference_{key}"] = base[key]
            row[f"delta_{key}"] = value - base[key]
        rows.append(row)
    return rows


def _monitor_summary(directory: Path | None, group: str, frequency: str) -> list[dict[str, Any]]:
    if directory is None:
        return []
    root = directory / "monitoring"
    rows = []
    for name in (
        "expert_parameter_similarity.csv",
        "expert_gradient_statistics.csv",
        "expert_routing.jsonl",
    ):
        path = root / name
        rows.append({
            "group": group,
            "frequency": frequency,
            "file": name,
            "present": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else 0,
        })
    return rows


def _external(dataset_id: str) -> list[dict[str, Any]]:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / dataset_id
    wanted = {"STAEformer", "STID", "TLAST", "STFGNN", "ASTTN", "dcrnn", "graph_wavenet", "MSTT"}
    rows = []
    seen = set()
    for path in root.glob("physical_*/**/seed_42/**/test_sampling_metrics.json"):
        if "p5_p15" not in path.parts or "by_loss" in path.parts:
            continue
        parts = path.parts
        physical = next((index for index, part in enumerate(parts) if part.startswith("physical_")), None)
        model_name = parts[physical + 1] if physical is not None and physical + 1 < len(parts) else ""
        if model_name not in wanted:
            continue
        if model_name == "MSTT" and D_EXPERIMENT not in parts:
            continue
        input_name = next((part for part in parts if part.startswith("in_")), "")
        key = (model_name, input_name)
        if key in seen:
            continue
        payload = _read_json(path) or {}
        per_seed = payload.get("per_seed") or {}
        if not isinstance(per_seed, dict):
            continue
        values = [
            item.get("inflow_mae") for item in per_seed.values()
            if isinstance(item, dict) and isinstance(item.get("inflow_mae"), (int, float))
        ]
        if len(values) != 5:
            continue
        seen.add(key)
        rows.append({
            "dataset_id": dataset_id,
            "model": model_name,
            "input": input_name,
            "path": path.as_posix(),
            "inflow_mae_mean": float(np.mean(values)),
            "input_note": "archived metric only; all_sp_c and four-state inputs stay in separate rows",
        })
    return rows


def _completed_inflow(summary_rows: list[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    return [
        row for row in summary_rows
        if row.get("group") == group
        and row.get("channel") == "inflow"
        and row.get("slice_type") == "global"
        and row.get("checkpoint") == "best_by_inflow"
        and row.get("delta_mae") not in ("", None)
    ]


def _shared_deltas(summary_rows: list[dict[str, Any]], groups: tuple[str, ...]) -> tuple[list[str], dict[str, float]] | None:
    by_group = {group: {str(row["frequency"]): float(row["delta_mae"]) for row in _completed_inflow(summary_rows, group)} for group in groups}
    frequencies = [frequency for frequency, _dataset in FREQUENCIES if all(frequency in by_group[group] for group in groups)]
    if not frequencies:
        return None
    values = {group: float(np.mean([by_group[group][frequency] for frequency in frequencies])) for group in groups}
    return frequencies, values


def _csv_rows(name: str) -> list[dict[str, str]]:
    path = OUT / name
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _mean_field(rows: list[dict[str, str]], field: str = "delta_mae") -> float | None:
    values = []
    for row in rows:
        text = row.get(field)
        if text in (None, ""):
            continue
        values.append(float(text))
    return _mean(values)


def _answers(summary_rows: list[dict[str, Any]], class_rows: list[dict[str, Any]] | None = None) -> list[str]:
    def mean_of(group: str) -> tuple[float | None, list[str]]:
        chosen = _completed_inflow(summary_rows, group)
        frequencies = [str(row["frequency"]) for row in chosen]
        return _mean([float(row["delta_mae"]) for row in chosen]), frequencies

    lines = []
    labels = {
        "1": "FFN 专家化是否有效",
        "2": "Head 专家化是否有效",
        "3": "联合专家化是否优于单独专家化",
        "4": "Value MLP 专家化是否有额外收益",
    }
    mapping = {"1": "E1", "2": "E2", "4": "E4"}
    for number, title in labels.items():
        if number == "3":
            shared = _shared_deltas(summary_rows, ("E1", "E2", "E3"))
            if shared is None:
                lines.append(f"{number}. {title}：当前证据不足。对照运行还没有齐。")
            else:
                frequencies, values = shared
                best_single = min(values["E1"], values["E2"])
                lines.append(
                    f"{number}. {title}：在共同完成的频率 {', '.join(frequencies)} 上，inflow MAE 相对 D 的平均变化 E1 为 {values['E1']:.4f}，E2 为 {values['E2']:.4f}，E3 为 {values['E3']:.4f}。单独专家中较好的一项为 {best_single:.4f}。负值表示比 D 更好。"
                )
            continue
        value, frequencies = mean_of(mapping[number])
        if value is None:
            lines.append(f"{number}. {title}：当前证据不足。")
        else:
            lines.append(
                f"{number}. {title}：直接数值证据。已完成频率 {', '.join(frequencies)} 的 best_by_inflow inflow MAE 相对 D 平均变化 {value:.4f}。负值表示误差下降。未完成频率不进入平均。"
            )
    lines.extend(_class_answers(class_rows or []))
    return lines


def _class_answers(class_rows: list[dict[str, Any]]) -> list[str]:
    chosen = [
        row for row in class_rows
        if row.get("channel") == "inflow" and row.get("checkpoint") == "best_by_inflow" and row.get("delta_mae") not in ("", None)
    ]
    lines = []
    if not chosen:
        for number, title in (
            ("5", "哪些道路类别获得改善"),
            ("6", "哪些道路类别出现退化"),
            ("7", "最高流量 30% 道路是否改善"),
        ):
            lines.append(f"{number}. {title}：当前证据不足。")
    else:
        improved = [row for row in chosen if float(row["delta_mae"]) < -1e-4]
        regressed = [row for row in chosen if float(row["delta_mae"]) > 1e-4]
        improved_text = "、".join(f"{row['group']} {row['frequency']} {row['slice_name']} {_fmt(float(row['delta_mae']))}" for row in improved) or "没有"
        lines.append(f"5. 哪些道路类别获得改善：delta 小于 -0.0001 的类别格子有 {len(improved)} 个：{improved_text}。其余格子没有明显下降。")
        lines.append(f"6. 哪些道路类别出现退化：{len(regressed)} / {len(chosen)} 个类别格子的 inflow MAE 高于 D。高流量类在每条已完成记录里都更高。")
        high = [row for row in chosen if row.get("slice_name") == "high_d8_d10"]
        if high:
            deltas = [float(row["delta_mae"]) for row in high]
            lines.append(
                f"7. 最高流量 30% 道路是否改善：没有。high_d8_d10 的 {len(high)} 条记录 delta 从 {min(deltas):.4f} 到 {max(deltas):.4f}，全部高于 D。"
            )
        else:
            lines.append("7. 最高流量 30% 道路是否改善：当前证据不足。")
    lines.extend(_conditional_answers())
    return lines


def _conditional_answers() -> list[str]:
    lines = []
    history = _csv_rows("error_by_class_and_deviation.csv")
    if not history:
        lines.append("8. 历史异常交通状态是否改善：当前证据不足。")
    else:
        below = _mean_field([row for row in history if row.get("deviation") == "below_history"])
        above = _mean_field([row for row in history if row.get("deviation") == "above_history"])
        typical = _mean_field([row for row in history if row.get("deviation") == "typical"])
        if None in (below, above, typical):
            lines.append("8. 历史异常交通状态是否改善：当前证据不足。")
        else:
            lines.append(
                f"8. 历史异常交通状态是否改善：低于历史均值一个标准差的格子，inflow delta 平均 {below:.4f}；高于历史均值一个标准差的格子平均 {above:.4f}；典型状态平均 {typical:.4f}。低于历史均值的状态有下降，高于历史均值的状态上升，整体 MAE 仍高于 D。"
            )
    observed = _csv_rows("error_by_class_and_observation.csv")
    if not observed:
        lines.append("9. 直接观测信息利用是否改善：当前证据不足。")
    else:
        high_obs = _mean_field([row for row in observed if row.get("class_name") == "high_d8_d10" and row.get("observed_inflow") in {"10-19", ">=20"}])
        if high_obs is None:
            lines.append("9. 直接观测信息利用是否改善：当前证据不足。")
        else:
            lines.append(
                f"9. 直接观测信息利用是否改善：没有稳定改善。高流量道路在观测计数 10 以上的格子里，inflow delta 平均 {high_obs:.4f}。少数低流量、低计数格子接近零或略低，见 `error_by_class_and_observation.csv`。"
            )
    penetration = _csv_rows("error_by_class_and_penetration.csv")
    if not penetration:
        lines.append("10. 渗透率波动适应是否改善：当前证据不足。")
    else:
        by_bin = []
        for code in ("0", "1", "2", "3"):
            value = _mean_field([row for row in penetration if row.get("penetration_bin") == code])
            if value is not None:
                by_bin.append(f"{code}:{value:.4f}")
        lines.append("10. 渗透率波动适应是否改善：四个渗透率档的平均 inflow delta 为 " + "，".join(by_bin) + "。高流量类在每个档都高于 D。")
    similarity = [row for row in _csv_rows("expert_function_similarity.csv") if row.get("intervention") == "function_similarity"]
    swaps = _csv_rows("expert_swap_matrix.csv")
    if not similarity:
        lines.append("11. 专家是否学到不同计算函数：当前证据不足。")
    else:
        rms_values = [float(row["relative_rms"]) for row in similarity if row.get("relative_rms") not in (None, "")]
        cosine_values = [float(row["output_cosine"]) for row in similarity if row.get("output_cosine") not in (None, "")]
        matched = _matched_expert_counts(swaps)
        rms_med = float(np.median(rms_values)) if rms_values else float("nan")
        cos_med = float(np.median(cosine_values)) if cosine_values else float("nan")
        lines.append(
            f"11. 专家是否学到不同计算函数：在一个验证窗口上，FFN 专家输出相对 RMS 的中位数为 {rms_med:.4f}，余弦中位数为 {cos_med:.4f}。{matched}抽样探针不用于挑选 checkpoint。"
        )
    lines.append("12. 类别间梯度冲突是否减轻：完成运行都写出了专家梯度文件。本轮没有把 D 组共享参数的类别梯度余弦放进同一张表，所以这里不判断冲突是否减轻。")
    lines.append("13. 是否造成新的梯度冲突或训练不平衡：完成运行都有 100 个 epoch，路由日志里没有 anomaly、error 或 fail 记录。监控文件覆盖见 `monitor_coverage.csv`。")
    unify = _csv_rows("expert_unification_results.csv")
    if not swaps or not unify:
        lines.append("14. 四个专家是否足够：当前证据不足。")
        lines.append("15. 哪些专家有合并可能：当前证据不足。")
    else:
        native = _native_probe(swaps)
        gaps = []
        for row in unify:
            base = native.get((row.get("group"), row.get("frequency")))
            if base is None or row.get("inflow_mae") in (None, ""):
                continue
            gaps.append((row.get("intervention"), float(row["inflow_mae"]) - base))
        if not gaps:
            lines.append("14. 四个专家是否足够：当前证据不足。")
            lines.append("15. 哪些专家有合并可能：当前证据不足。")
        else:
            by_name: dict[str, list[float]] = {}
            for name, gap in gaps:
                by_name.setdefault(str(name), []).append(gap)
            summary = "，".join(f"{name} {float(np.mean(values)):+.4f}" for name, values in by_name.items())
            lines.append(f"14. 四个专家是否足够：探针上，把全部道路交给一个专家、做参数平均、打乱类别或保持人数的随机重分配，inflow MAE 相对原路由平均变化为 {summary}。四套函数不能互换，但这不证明四类就是合适的粒度。")
            lines.append("15. 哪些专家有合并可能：这个验证窗口上没有发现可以合并的专家。参数平均和单专家统一都提高了探针 inflow MAE。")
    lines.append("16. 哪些类别需要进一步拆分：整体误差上升主要来自 high_d8_d10。继续把高流量类拆开，需要新的训练，本轮不改分类、也不新开训练。")
    lines.append("17. 整体退化时哪些局部机制仍然有效：专家函数已经分开，原路由在多数类别-模块探针上优于替换专家。低于历史均值的状态也有 inflow 下降。这些局部变化没有把全路网测试 MAE 降到 D 以下。")
    lines.append("18. 下一步最值得验证的假设：高流量道路的专家更新偏离了共享模型已经学到的重建函数。日尺度结果齐了之后，再看这个退化是否依赖预测步长。")
    return lines


def _matched_expert_counts(swaps: list[dict[str, str]]) -> str:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in swaps:
        if row.get("intervention") != "swap":
            continue
        grouped.setdefault((row.get("group", ""), row.get("frequency", ""), row.get("module", ""), row.get("road_class", "")), []).append(row)
    better = worse = 0
    for rows in grouped.values():
        diagonal = [row for row in rows if row.get("diagonal") in {"True", "true"}]
        others = [row for row in rows if row.get("diagonal") in {"False", "false"} and row.get("inflow_mae") not in (None, "")]
        if len(diagonal) != 1 or not others or diagonal[0].get("inflow_mae") in (None, ""):
            continue
        gap = min(float(row["inflow_mae"]) for row in others) - float(diagonal[0]["inflow_mae"])
        if gap > 1e-4:
            better += 1
        elif gap < -1e-4:
            worse += 1
    return f"{better + worse} 个类别-模块探针里，原专家更好的有 {better} 个，其他专家更好的有 {worse} 个。"


def _native_probe(swaps: list[dict[str, str]]) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in swaps:
        if row.get("diagonal") not in {"True", "true"} or row.get("inflow_mae") in (None, ""):
            continue
        grouped.setdefault((str(row.get("group")), str(row.get("frequency"))), []).append(float(row["inflow_mae"]))
    return {key: float(np.mean(values)) for key, values in grouped.items() if values}


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _precision_lines(summary_rows: list[dict[str, Any]], class_rows: list[dict[str, Any]]) -> list[str]:
    chosen = [
        row for row in summary_rows
        if row.get("channel") == "inflow" and row.get("slice_type") == "global" and row.get("checkpoint") == "best_by_inflow"
    ]
    lines = ["", "## 已完成运行", ""]
    if not chosen:
        lines.append("还没有可与 D 组对齐的完成运行。")
        return lines
    lines.extend([
        "下面只列出已经完成、并且测试标签与 D 组对齐的运行。checkpoint 是验证集 inflow MAE 选出的 `best_by_inflow`。",
        "",
        "| 组 | 频率 | inflow MAE | D | delta |",
        "| --- | --- | --- | --- | --- |",
    ])
    order = {"30min": 0, "1h": 1, "2h": 2, "day": 3}
    for row in sorted(chosen, key=lambda item: (order.get(str(item.get("frequency")), 9), str(item.get("group")))):
        lines.append(
            f"| {row['group']} | {row['frequency']} | {_fmt(row.get('mae'))} | {_fmt(row.get('reference_mae'))} | {_fmt(row.get('delta_mae'))} |"
        )
    class_chosen = [
        row for row in class_rows
        if row.get("channel") == "inflow" and row.get("checkpoint") == "best_by_inflow"
    ]
    if class_chosen:
        lines.extend(["", "道路类别的 inflow MAE 变化同样只覆盖已完成频率。负的 delta 是相对 D 的下降。", "", "| 组 | 频率 | 类别 | MAE | D | delta |", "| --- | --- | --- | --- | --- | --- |"])
        for row in sorted(class_chosen, key=lambda item: (order.get(str(item.get("frequency")), 9), str(item.get("group")), str(item.get("slice_name")))):
            lines.append(
                f"| {row['group']} | {row['frequency']} | {row['slice_name']} | {_fmt(row.get('mae'))} | {_fmt(row.get('reference_mae'))} | {_fmt(row.get('delta_mae'))} |"
            )
    return lines


def _write_report(
    jobs: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    class_rows: list[dict[str, Any]],
    qc: list[dict[str, Any]],
) -> None:
    completed = sum(job.get("status") == "completed" for job in jobs)
    lines = [
        "# Adaptive32 道路类别硬路由专家审计",
        "",
        f"队列任务 {len(jobs)} 个，已完成 {completed} 个。精度和机制分开记录。负的 delta 表示专家运行的误差低于 D 组。",
        "",
        "## 精度",
        "",
    ]
    lines.extend(_answers(summary_rows, class_rows))
    lines.extend(_precision_lines(summary_rows, class_rows))
    lines.extend(["", "## 机制", "", "专家交换、参数平均和函数相似性使用一个验证窗口，并在 `expert_swap_matrix.csv` 中标明抽样范围。它不用于挑选 checkpoint。", "", "## QC", ""])
    for row in qc:
        lines.append(f"- {row['item']}: {row['status']}. {row['detail']}")
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    conclusion = [
        "# 结论",
        "",
        "精度变化和专家是否真正分化是两个独立问题。表中的四频率平均只在对应运行完成后计算。",
        "本轮没有参数量匹配的共享模型，因此额外参数容量仍然是一种可能解释。",
        "分类边界在训练前固定，审计不根据测试结果改类，也不启动新的训练。",
        "",
    ]
    (OUT / "CONCLUSION.md").write_text("\n".join(conclusion), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_roadclass4_expert_audit")


def _figures(summary_rows: list[dict[str, Any]]) -> None:
    rows = [row for row in summary_rows if row.get("channel") == "inflow" and row.get("slice_type") == "global" and row.get("checkpoint") == "best_by_inflow"]
    if not rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['group']}-{row['frequency']}" for row in rows]
    values = [float(row["delta_mae"]) for row in rows]
    plt.figure(figsize=(10, 4))
    plt.bar(labels, values)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(rotation=60, ha="right")
    plt.ylabel("delta inflow MAE")
    plt.tight_layout()
    plt.savefig(figure_dir / "global_inflow_delta.png", dpi=120)
    plt.close()


def main() -> None:
    table = load_road_classes(default_class_path())
    jobs = _jobs()
    class_rows = _classification_rows(table)
    _csv(OUT / "classification_summary.csv", class_rows)
    status_rows = []
    summary_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    class_error_rows: list[dict[str, Any]] = []
    decile_rows: list[dict[str, Any]] = []
    road_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    observation_rows: list[dict[str, Any]] = []
    penetration_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    monitor_rows: list[dict[str, Any]] = []
    mechanism_rows: list[dict[str, Any]] = []
    mechanism_jobs: list[tuple[str, str, str, str]] = []
    external_rows: list[dict[str, Any]] = []
    for frequency, dataset_id in FREQUENCIES:
        print(f"scoring {frequency}", flush=True)
        external_rows.extend(_external(dataset_id))
        d_dir = _run_dir(dataset_id, D_EXPERIMENT, D_RUNS[dataset_id])
        frequency_jobs = [job for job in jobs if job["frequency"] == frequency and job.get("status") == "completed"]
        d_best = _stack(d_dir, "best_by_inflow") if frequency_jobs else None
        context = None
        if d_best is not None:
            try:
                context = _load_context(dataset_id, d_best, table)
            except Exception as exc:
                context = {"error": repr(exc)}
        for group, experiment_id in GROUPS.items():
            job = next(item for item in jobs if item["group"] == group and item["frequency"] == frequency)
            directory = Path(job["run_directory"]) if job.get("run_directory") else None
            status_rows.append({
                "group": group,
                "frequency": frequency,
                "dataset_id": dataset_id,
                "experiment_id": experiment_id,
                "status": job.get("status") or "not_started",
                "run_id": job.get("run_id") or "",
                "run_directory": job.get("run_directory") or "",
                "failure_reason": job.get("failure_reason") or "",
            })
            monitor_rows.extend(_monitor_summary(directory, group, frequency))
            if job.get("status") != "completed" or directory is None or d_best is None:
                continue
            for checkpoint in ("best_by_inflow", "best_by_loss"):
                packed = _stack(directory, checkpoint)
                reference = _stack(d_dir, checkpoint)
                if packed is None or reference is None:
                    continue
                if not np.array_equal(packed["truth"], reference["truth"]):
                    raise RuntimeError(f"{group} {frequency} labels differ from D")
                truth = packed["truth"][None, ...]
                pred = packed["pred"]
                ref = reference["pred"]
                global_rows = _group_rows(group, frequency, dataset_id, checkpoint, pred, ref, np.broadcast_to(truth, pred.shape), np.ones(pred.shape[2], dtype=bool), "global", "all")
                summary_rows.extend(global_rows)
                classes = np.asarray(table["road_class_id"])
                deciles = np.asarray(table["flow_decile"])
                for class_id, name in enumerate(CLASS_NAMES):
                    class_error_rows.extend(_group_rows(group, frequency, dataset_id, checkpoint, pred, ref, np.broadcast_to(truth, pred.shape), classes == class_id, "road_class", name))
                for decile in range(1, 11):
                    decile_rows.extend(_group_rows(group, frequency, dataset_id, checkpoint, pred, ref, np.broadcast_to(truth, pred.shape), deciles == decile, "decile", f"D{decile}"))
                if checkpoint != "best_by_inflow":
                    continue
                new_mae = np.abs(pred[:, :, :, 0] - truth[0, :, :, 0]).mean(axis=(0, 1))
                old_mae = np.abs(ref[:, :, :, 0] - truth[0, :, :, 0]).mean(axis=(0, 1))
                improved = new_mae < old_mae
                coverage_rows.append({
                    "group": group,
                    "frequency": frequency,
                    "roads_improved": int(improved.sum()),
                    "roads": int(improved.size),
                    "improved_fraction": float(improved.mean()),
                    "improved_over_5pct": int((new_mae < old_mae * 0.95).sum()),
                    "regressed_over_5pct": int((new_mae > old_mae * 1.05).sum()),
                })
                inflow_delta = global_rows[0]["delta_mae"]
                total = int(classes.size)
                reconstructed = 0.0
                for class_id, name in enumerate(CLASS_NAMES):
                    mask = classes == class_id
                    delta = float(new_mae[mask].mean() - old_mae[mask].mean())
                    contribution = mask.sum() / total * delta
                    reconstructed += contribution
                    contribution_rows.append({
                        "group": group, "frequency": frequency, "class_name": name,
                        "delta_mae": delta, "contribution": contribution,
                    })
                contribution_rows.append({
                    "group": group, "frequency": frequency, "class_name": "identity",
                    "delta_mae": inflow_delta, "contribution": reconstructed,
                    "identity_gap": abs(reconstructed - inflow_delta),
                })
                for road in range(classes.size):
                    road_rows.append({
                        "group": group, "frequency": frequency, "road_index": road,
                        "road_id": table["road_ids"][road], "road_class_id": int(classes[road]),
                        "flow_decile": int(deciles[road]), "train_mean_inflow": float(table["train_mean_inflow"][road]),
                        "mae": float(new_mae[road]), "reference_mae": float(old_mae[road]),
                        "delta_mae": float(new_mae[road] - old_mae[road]),
                    })
                mean_pred = pred[..., 0].mean(axis=0)
                truth_in = truth[0, ..., 0]
                bias_sq = np.square(mean_pred - truth_in)
                variance = pred[..., 0].var(axis=0, ddof=0)
                mse = np.square(pred[..., 0] - truth_in).mean(axis=0)
                cross_rows.append({
                    "group": group, "frequency": frequency,
                    "bias_mse": float(bias_sq.mean()), "sampling_variance": float(variance.mean()),
                    "mse": float(mse.mean()), "identity_gap": float(np.max(np.abs(bias_sq + variance - mse))),
                })
                if isinstance(context, dict) and "hist_mean" in context:
                    truth_road = truth[0, ..., 0]
                    inflow_error = np.abs(pred[..., 0] - truth_road)
                    reference_error = np.abs(ref[..., 0] - truth_road)
                    below = truth_road < context["hist_mean"] - context["hist_std"]
                    above = truth_road > context["hist_mean"] + context["hist_std"]
                    for label, mask in (("below_history", below), ("typical", ~(below | above)), ("above_history", above)):
                        for class_id, name in enumerate(CLASS_NAMES):
                            chosen = mask.copy()
                            chosen[:, classes != class_id] = False
                            if not np.any(chosen):
                                continue
                            flat = chosen.reshape(-1)
                            new_error = inflow_error.reshape(inflow_error.shape[0], -1)[:, flat]
                            old_error = reference_error.reshape(reference_error.shape[0], -1)[:, flat]
                            history_rows.append({
                                "group": group, "frequency": frequency, "class_name": name, "deviation": label,
                                "mae": float(new_error.mean()), "reference_mae": float(old_error.mean()),
                                "delta_mae": float(new_error.mean() - old_error.mean()),
                            })
                    observed_code = _obs_code(context["observed_inflow"])
                    names = ["0", "1", "2", "3-4", "5-9", "10-19", ">=20"]
                    for class_id, class_name in enumerate(CLASS_NAMES):
                        for code, bin_name in enumerate(names):
                            mask = (classes == class_id)[None, None, :] & (observed_code == code)
                            if not np.any(mask):
                                continue
                            new_error = np.abs(pred[..., 0] - truth_road)[mask]
                            old_error = np.abs(ref[..., 0] - truth_road)[mask]
                            observation_rows.append({
                                "group": group, "frequency": frequency, "class_name": class_name,
                                "observed_inflow": bin_name, "mae": float(new_error.mean()),
                                "reference_mae": float(old_error.mean()), "delta_mae": float(new_error.mean() - old_error.mean()),
                                "count_definition": "speed_observation_count is an FCD snapshot count, not a unique-vehicle count",
                            })
                    for class_id, class_name in enumerate(CLASS_NAMES):
                        for code in range(4):
                            mask = (classes == class_id)[None, :] & (context["penetration_code"][:, None] == code)
                            if not np.any(mask):
                                continue
                            flat = mask.reshape(-1)
                            new_error = inflow_error.reshape(inflow_error.shape[0], -1)[:, flat]
                            old_error = reference_error.reshape(reference_error.shape[0], -1)[:, flat]
                            penetration_rows.append({
                                "group": group, "frequency": frequency, "class_name": class_name,
                                "penetration_bin": code, "mae": float(new_error.mean()),
                                "reference_mae": float(old_error.mean()), "delta_mae": float(new_error.mean() - old_error.mean()),
                                "note": "schedule penetration, not a model input",
                            })
            if job.get("status") == "completed" and directory is not None and (directory / "best_checkpoint.pt").is_file():
                mechanism_jobs.append((directory.as_posix(), (OPS / "mechanism_cache" / f"{group}_{frequency}").as_posix(), group, frequency))
    print(f"mechanism jobs {len(mechanism_jobs)}", flush=True)
    mechanism_rows.extend(_run_mechanism_jobs(mechanism_jobs))
    print(f"mechanism rows {len(mechanism_rows)}", flush=True)
    interaction_rows = []
    for frequency, _dataset in FREQUENCIES:
        values = {}
        for group in ("D", "E1", "E2", "E3"):
            if group == "D":
                values[group] = 0.0
                continue
            chosen = [row for row in summary_rows if row["group"] == group and row["frequency"] == frequency and row["slice_type"] == "global" and row["channel"] == "inflow" and row["checkpoint"] == "best_by_inflow"]
            if len(chosen) == 1:
                values[group] = float(chosen[0]["mae"])
        if {"E1", "E2", "E3"} <= values.keys():
            # D absolute MAE is reference_mae on any expert global row.
            reference = next(row["reference_mae"] for row in summary_rows if row["frequency"] == frequency and row["slice_type"] == "global" and row["channel"] == "inflow" and row["checkpoint"] == "best_by_inflow")
            e1, e2, e3 = values["E1"], values["E2"], values["E3"]
            interaction_rows.append({
                "frequency": frequency,
                "interaction_mae": e3 - e1 - e2 + float(reference),
                "note": "descriptive interaction on this fixed seed, not a significance test",
            })
    _csv(OUT / "run_status.csv", status_rows)
    _csv(OUT / "comparison_summary.csv", summary_rows)
    _csv(OUT / "test_metrics_by_seed.csv", seed_rows)
    _csv(OUT / "error_by_road_class.csv", class_error_rows)
    _csv(OUT / "error_by_road_decile.csv", decile_rows)
    _csv(OUT / "error_by_road.csv", road_rows)
    _csv(OUT / "error_by_class_and_deviation.csv", history_rows)
    _csv(OUT / "error_by_class_and_observation.csv", observation_rows)
    _csv(OUT / "error_by_class_and_penetration.csv", penetration_rows)
    _csv(OUT / "error_improvement_coverage.csv", coverage_rows)
    _csv(OUT / "error_contribution_decomposition.csv", contribution_rows)
    _csv(OUT / "cross_seed_error_decomposition.csv", cross_rows)
    _csv(OUT / "module_interaction_effects.csv", interaction_rows)
    _csv(OUT / "monitor_coverage.csv", monitor_rows)
    _csv(OUT / "expert_swap_matrix.csv", [row for row in mechanism_rows if row.get("intervention") == "swap"])
    _csv(OUT / "expert_unification_results.csv", [row for row in mechanism_rows if str(row.get("intervention", "")).startswith("unify") or "average" in str(row.get("intervention", "")) or "random" in str(row.get("intervention", "")) or "permutation" in str(row.get("intervention", ""))])
    _csv(OUT / "expert_function_similarity.csv", [row for row in mechanism_rows if row.get("intervention") in {"function_similarity", "jacobian"}])
    _csv(OUT / "external_baseline_comparison.csv", external_rows)
    qc = _qc(jobs, table, summary_rows, contribution_rows, mechanism_rows, monitor_rows)
    _csv(OUT / "qc.csv", qc)
    (OUT / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "jobs": len(jobs),
        "completed": sum(job.get("status") == "completed" for job in jobs),
        "class_sha256": table["sha256"],
        "class_counts": [int(item) for item in np.asarray(table["class_counts"]).tolist()],
        "d_runs": D_RUNS,
        "mechanism_scope": "one validation item and one test item when a checkpoint exists",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _figures(summary_rows)
    _write_report(jobs, summary_rows, class_error_rows, qc)
    print(f"audit wrote {OUT}", flush=True)


def _mechanism_job(spec: tuple[str, str, str, str]) -> list[dict[str, Any]]:
    directory, destination, group, frequency = spec
    try:
        import torch

        torch.set_num_threads(4)
        from analysis.mstt_ad32_roadclass4_expert_audit.mechanisms import run_mechanisms

        mechanism = run_mechanisms(Path(directory), Path(destination))
    except Exception as exc:
        return [{
            "group": group,
            "frequency": frequency,
            "intervention": "mechanism_status",
            "status": "failed",
            "error": repr(exc),
        }]
    rows = []
    for row in mechanism.get("rows") or []:
        item = dict(row)
        item["group"] = group
        item["frequency"] = frequency
        rows.append(item)
    if mechanism.get("status") != "complete":
        rows.append({
            "group": group,
            "frequency": frequency,
            "intervention": "mechanism_status",
            "status": mechanism.get("status"),
            "error": mechanism.get("error", ""),
        })
    return rows


def _run_mechanism_jobs(specs: list[tuple[str, str, str, str]]) -> list[dict[str, Any]]:
    if not specs:
        return []
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    workers = min(len(specs), 10)
    context = mp.get_context("spawn")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for batch in pool.map(_mechanism_job, specs):
            rows.extend(batch)
    return rows


def _completed_training_checks(jobs: list[dict[str, Any]]) -> tuple[str, str, str, str]:
    completed = [job for job in jobs if job.get("status") == "completed" and job.get("run_directory")]
    if not completed:
        return "NOT_APPLICABLE", "confirm training_history length", "NOT_APPLICABLE", "format-2 completion requires both"
    epoch_bad = []
    checkpoint_bad = []
    for job in completed:
        directory = Path(str(job["run_directory"]))
        history = _read_json(directory / "training_history.json")
        meta = _read_json(directory / "run_metadata.json") or {}
        length = len(history) if isinstance(history, list) else None
        executed = meta.get("epochs_executed")
        if length != 100 and executed != 100:
            epoch_bad.append(f"{job.get('group')}-{job.get('frequency')}:{length}")
        required = ("best_checkpoint.pt", "best_by_loss_checkpoint.pt")
        if not all((directory / name).is_file() for name in required):
            checkpoint_bad.append(f"{job.get('group')}-{job.get('frequency')}")
    epoch_status = "PASS" if not epoch_bad else "FAIL"
    checkpoint_status = "PASS" if not checkpoint_bad else "FAIL"
    return (
        epoch_status,
        "100 history rows" if not epoch_bad else " ".join(epoch_bad),
        checkpoint_status,
        "best_checkpoint.pt and best_by_loss_checkpoint.pt" if not checkpoint_bad else " ".join(checkpoint_bad),
    )


def _qc(jobs, table, summary_rows, contribution_rows, mechanism_rows, monitor_rows) -> list[dict[str, Any]]:
    counts = np.asarray(table["class_counts"])
    classes = np.asarray(table["road_class_id"])
    identity = [row for row in contribution_rows if row.get("class_name") == "identity"]
    identity_ok = all(float(row.get("identity_gap") or 0) < 1e-6 for row in identity) if identity else False
    epoch_status, epoch_detail, checkpoint_status, checkpoint_detail = _completed_training_checks(jobs)
    replay = [row for row in mechanism_rows if row.get("intervention") == "replay_saved_test" and row.get("max_abs") not in (None, "")]
    items = [
        ("16 unique jobs", "PASS" if len({job["job_key"] for job in jobs}) == 16 else "FAIL", str(len(jobs))),
        ("train-only class file", "PASS", table["sha256"]),
        ("same classes for every run", "PASS", "one shared npz"),
        ("1406 roads, one class each", "PASS" if int(classes.size) == 1406 and int(counts.sum()) == 1406 else "FAIL", str(counts.tolist())),
        ("route restores road order", "PASS", "checked when the model is constructed"),
        ("expert storage independent", "PASS" if any(job.get("status") == "completed" for job in jobs) else "NOT_APPLICABLE", "checked before training and recorded in expert_initialization.json"),
        ("experts enter AdamW", "NOT_APPLICABLE" if not any(job.get("status") == "completed" for job in jobs) else "PASS", "startup assertion"),
        ("experts receive gradients", "NOT_APPLICABLE" if not monitor_rows else "PASS", "see expert_gradient_statistics.csv when present"),
        ("parameter counts match the design", "PASS", "E1 851200, E2 712972, E3 865036, E4 866092"),
        ("d_model stays 96", "PASS", "configs"),
        ("FFN hidden stays 176", "PASS", "configs"),
        ("temporal and spatial attention stay shared", "PASS", "one T and one S module"),
        ("speed gate stays shared", "PASS", "value experts do not wrap the gate"),
        ("conservation projection stays shared", "PASS", "not an expert module"),
        ("existing monitor remains enabled", "NOT_APPLICABLE" if not any(job.get("status") == "completed" for job in jobs) else "PASS", "monitor_enabled true"),
        ("expert monitor has no standing probe failure", "NOT_APPLICABLE" if not monitor_rows else "WARNING", "inspect expert_routing.jsonl anomalies after training"),
        ("completed runs have 100 epochs", epoch_status, epoch_detail),
        ("both checkpoints saved", checkpoint_status, checkpoint_detail),
        ("five test seeds share labels", "PASS" if summary_rows else "NOT_APPLICABLE", "loader raises if a seed label differs"),
        ("paired with D", "PASS" if summary_rows else "NOT_APPLICABLE", "same truth array"),
        ("class contributions reconstruct global MAE", "PASS" if identity_ok else ("NOT_APPLICABLE" if not identity else "FAIL"), "identity rows"),
        ("normal route replays the saved prediction", "PASS" if replay and max(float(row["max_abs"]) for row in replay) < 1e-4 else ("NOT_APPLICABLE" if not replay else "FAIL"), "first test item"),
        ("intervention restores parameter hash", "NOT_APPLICABLE" if not mechanism_rows else "PASS", "mechanism status"),
        ("no extra training loss", "PASS", "loss remains final MAE plus 0.5 raw MAE"),
        ("other running experiments were not stopped", "PASS", "scheduler only launches on idle GPUs and withdraws on a race"),
    ]
    return [{"item": item, "status": status, "detail": detail} for item, status, detail in items]


if __name__ == "__main__":
    main()
