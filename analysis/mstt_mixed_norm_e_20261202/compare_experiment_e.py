"""Compare mixed-normalization experiment E with the level-4 control.

The script reads finished run directories. It does not train, and it does not
rewrite checkpoints or the original monitoring logs. If experiment E has not
finished all four frequencies, it exits without writing a partial report.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path("/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUTPUT = scratch("mstt_mixed_norm_e_20261202")
PERIODS = ("30min", "1h", "2h", "day")
CONTROL = "state_aux_gate_d128_projected_all_train_sampling43_monitor"
EXPERIMENT = "state_aux_gate_d128_projected_all_train_sampling43_mixed_norm_e_monitor"
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
SEEDS = (42, 43, 44, 45, 46)


def run_directory(period: str, experiment: str) -> Path | None:
    parent = (
        RESULTS
        / "datasets"
        / f"variable_{period}_p5_p15"
        / "physical_independent_fcd_v1"
        / "MSTT"
        / "in_all_sp_c__out_all"
        / "p5_p15"
        / experiment
        / "seed_42"
    )
    if not parent.is_dir():
        return None
    completed = []
    for path in sorted(parent.iterdir()):
        meta = path / "run_metadata.json"
        if not meta.is_file():
            continue
        payload = json.loads(meta.read_text(encoding="utf-8"))
        if payload.get("status") == "completed":
            completed.append(path)
    if len(completed) == 1:
        return completed[0]
    return None


def require_runs() -> dict[str, dict[str, Path]]:
    found: dict[str, dict[str, Path]] = {}
    missing = []
    for period in PERIODS:
        found[period] = {}
        for label, experiment in (("control", CONTROL), ("experiment_e", EXPERIMENT)):
            path = run_directory(period, experiment)
            if path is None:
                missing.append(f"{period} {label}")
            else:
                found[period][label] = path
    if missing:
        print("experiment E is not ready for comparison; missing completed runs:", flush=True)
        for item in missing:
            print(f"  {item}", flush=True)
        raise SystemExit(2)
    return found


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prediction_rows(period: str, label: str, run: Path) -> list[dict]:
    meta = load_json(run / "run_metadata.json")
    best_index = int(meta["best_epoch"])
    rows = []
    for split in ("validation", "test"):
        report = load_json(run / f"{split}_sampling_metrics.json")
        scopes = [("mean", None, report["mean"])]
        scopes.extend((f"seed_{seed}", seed, report["per_seed"][str(seed)]) for seed in SEEDS)
        for scope, seed, metrics in scopes:
            for state in STATES:
                rows.append(
                    {
                        "period": period,
                        "experiment": label,
                        "split": split,
                        "scope": scope,
                        "sampling_seed": "" if seed is None else seed,
                        "state": state,
                        "mae": metrics[f"{state}_mae"],
                        "rmse": metrics[f"{state}_rmse"],
                        "best_epoch_index": best_index,
                        "best_epoch_no": best_index + 1,
                        "run_dir": str(run.relative_to(RESULTS)),
                    }
                )
            rows.append(
                {
                    "period": period,
                    "experiment": label,
                    "split": split,
                    "scope": scope,
                    "sampling_seed": "" if seed is None else seed,
                    "state": "conservation_mae",
                    "mae": metrics.get("conservation_mae"),
                    "rmse": "",
                    "best_epoch_index": best_index,
                    "best_epoch_no": best_index + 1,
                    "run_dir": str(run.relative_to(RESULTS)),
                }
            )
    return rows


def flow_rows(period: str, label: str, run: Path) -> list[dict]:
    rows = []
    for seed in SEEDS:
        path = run / "predictions" / f"seed_{seed}" / "test.npz"
        with np.load(path) as payload:
            pred = np.asarray(payload["pred_raw"], dtype=np.float64)
            true = np.asarray(payload["y_raw"], dtype=np.float64)
        if pred.ndim == 4:
            pred = pred[:, 0]
            true = true[:, 0]
        inflow_true = true[..., 0]
        threshold = float(np.quantile(inflow_true, 0.9))
        high = inflow_true >= threshold
        error = pred - true
        def pack(mask, kind, state_index, state):
            chosen = mask
            count = int(np.count_nonzero(chosen))
            signed = error[..., state_index][chosen]
            return {
                "period": period,
                "experiment": label,
                "sampling_seed": seed,
                "kind": kind,
                "state": state,
                "threshold": threshold if kind == "inflow_at_or_above_p90" else "",
                "road_slots": count,
                "mae": "" if count == 0 else float(np.abs(signed).mean()),
                "bias_pred_minus_true": "" if count == 0 else float(signed.mean()),
                "fraction_underestimated": "" if count == 0 else float((signed < 0).mean()),
            }
        rows.append(pack(high, "inflow_at_or_above_p90", 0, "inflow"))
        for index, state in enumerate(STATES):
            rows.append(pack(true[..., index] == 0, "target_zero", index, state))
            rows.append(pack(true[..., index] > 0, "target_positive", index, state))
    return rows


def count_rows(period: str, label: str, run: Path) -> list[dict]:
    payload = load_json(run / "monitoring" / "associations" / "test_full.json")
    rows = []
    for item in payload["tables"]["by_count"]:
        for state, mae in item["state_mae"].items():
            rows.append(
                {
                    "period": period,
                    "experiment": label,
                    "observation_count_bin": item["key"],
                    "state": state,
                    "mae": mae,
                    "inflow_bias_pred_minus_true": item.get("inflow_bias") if state == "inflow" else "",
                    "road_slot_count_sum": item.get("road_slot_count_sum"),
                    "n_seeds": item.get("n_seeds"),
                }
            )
    return rows


def health_rows(period: str, label: str, run: Path) -> list[dict]:
    rows = []
    for item in iter_jsonl(run / "monitoring" / "health.jsonl"):
        if item.get("phase") not in (None, "epoch"):
            continue
        rows.append(
            {
                "period": period,
                "experiment": label,
                "epoch_index": item.get("epoch_index"),
                "epoch_no": item.get("epoch_no"),
                "grad_norm_mean": item.get("grad_norm_mean"),
                "grad_norm_max": item.get("grad_norm_max"),
                "grad_norm_over_clip_fraction": item.get("grad_norm_over_clip_fraction"),
                "clip_grad_norm": item.get("clip_grad_norm"),
                "learning_rate": item.get("learning_rate"),
            }
        )
    return rows


def module_rows(period: str, label: str, run: Path) -> tuple[list[dict], list[dict]]:
    activations = []
    updates = []
    for item in iter_jsonl(run / "monitoring" / "module_stats.jsonl"):
        if item.get("source") == "probe_eval" and item.get("module") in {
            "embedding.value_mlps.0",
            "embedding.value_mlps.1",
            "embedding.value_mlps.2",
            "embedding.value_mlps.3",
            "blocks.0.temporal",
            "blocks.0.spatial",
            "blocks.0.ffn",
        }:
            act = item.get("activation") or {}
            activations.append(
                {
                    "period": period,
                    "experiment": label,
                    "epoch_no": item.get("epoch_no"),
                    "module": item.get("module"),
                    "mean": act.get("mean"),
                    "rms": act.get("rms"),
                    "p05": act.get("p05"),
                    "p50": act.get("p50"),
                    "p95": act.get("p95"),
                    "near_zero_fraction": act.get("near_zero_fraction"),
                }
            )
        if item.get("source") == "train_step_rollup" or (
            item.get("source") == "train_step" and item.get("parameter") is not None
        ):
            updates.append(
                {
                    "period": period,
                    "experiment": label,
                    "epoch_no": item.get("epoch_no"),
                    "module": item.get("module"),
                    "parameter": item.get("parameter") or "",
                    "update_rms": item.get("update_rms", ""),
                    "relative_update": item.get("relative_update", ""),
                    "relative_update_mean": item.get("relative_update_mean", ""),
                    "parameter_count": item.get("parameter_count", ""),
                }
            )
    return activations, updates


def mechanism_rows(period: str, label: str, run: Path) -> list[dict]:
    rows = []
    for item in iter_jsonl(run / "monitoring" / "mechanisms.jsonl"):
        gates = []
        temporal_top1 = []
        temporal_entropy = []
        spatial_top1 = []
        spatial_entropy = []
        residuals = []
        negatives = []
        for probe in item.get("probes") or []:
            gate = probe.get("gate") or {}
            if gate.get("applicable"):
                gates.append(gate)
            temporal = probe.get("temporal") or {}
            spatial = probe.get("spatial") or {}
            if temporal.get("applicable"):
                temporal_top1.append(temporal.get("top1_mass_mean"))
                temporal_entropy.append(temporal.get("normalized_entropy_mean"))
            if spatial.get("applicable"):
                spatial_top1.append(spatial.get("top1_mass_mean"))
                spatial_entropy.append(spatial.get("normalized_entropy_mean"))
            projection = probe.get("projection") or {}
            if projection.get("applicable"):
                residuals.append(projection.get("final_residual_mean_abs"))
                per_state = projection.get("per_state") or {}
                if per_state:
                    negatives.append(
                        float(np.mean([state.get("negative_fraction_final") for state in per_state.values()]))
                    )
        def mean(values):
            usable = [float(value) for value in values if value is not None]
            return "" if not usable else float(np.mean(usable))
        rows.append(
            {
                "period": period,
                "experiment": label,
                "phase": item.get("phase"),
                "epoch_no": item.get("epoch_no"),
                "gate_mean": mean([(gate.get("summary") or {}).get("mean") for gate in gates]),
                "gate_fraction_below_0.05": mean([gate.get("fraction_below_0.05") for gate in gates]),
                "gate_fraction_above_1.95": mean([gate.get("fraction_above_1.95") for gate in gates]),
                "temporal_top1": mean(temporal_top1),
                "temporal_normalized_entropy": mean(temporal_entropy),
                "spatial_top1": mean(spatial_top1),
                "spatial_normalized_entropy": mean(spatial_entropy),
                "final_conservation_residual_mean_abs": mean(residuals),
                "negative_prediction_fraction_probe": mean(negatives),
            }
        )
    return rows


def variance_rows(period: str, label: str, run: Path) -> list[dict]:
    directory = run / "monitoring" / "channels"
    rows = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("epoch_*.npz")):
        with np.load(path) as payload:
            if "actvar__blocks_0_temporal" not in payload.files:
                continue
            values = np.asarray(payload["actvar__blocks_0_temporal"], dtype=np.float64)
        total = float(values.sum())
        order = np.sort(values)
        top = max(1, int(round(0.1 * values.size)))
        rows.append(
            {
                "period": period,
                "experiment": label,
                "epoch_no": int(path.stem.split("_")[-1]),
                "channel_count": int(values.size),
                "variance_mean": float(values.mean()),
                "top_10pct_channel_variance_share": "" if total <= 0 else float(order[-top:].sum() / total),
            }
        )
    return rows


def input_rows(period: str, label: str, run: Path) -> list[dict]:
    path = run / "input_normalization.json"
    if not path.is_file():
        return []
    payload = load_json(path)
    rows = []
    for channel in payload.get("model_input_distribution", {}).get("channels", []):
        quantiles = channel.get("quantiles") or {}
        rows.append(
            {
                "period": period,
                "experiment": label,
                "channel": channel["channel"],
                "count": channel["count"],
                "mean": channel["mean"],
                "std": channel["std"],
                "min": channel["min"],
                "max": channel["max"],
                "p50": quantiles.get("0.5"),
                "source": "model input after the mixed transform",
            }
        )
    return rows


def control_input_rows(period: str) -> list[dict]:
    from experiment_archive import evidence
    audit = evidence("analysis/mstt_level4_diagnostics_20261202/input_scale_audit.csv")
    rows = []
    with audit.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["period"] != period or row["split"] != "train" or row["sampling_seed"] != "43":
                continue
            if row["representation"] != "standardized" or row["scope"] != "all_history_steps":
                continue
            rows.append(
                {
                    "period": period,
                    "experiment": "control",
                    "channel": row["channel"],
                    "count": row["n"],
                    "mean": row["mean"],
                    "std": row["std_population"],
                    "min": row["min"],
                    "max": row["max"],
                    "p50": row["p50"],
                    "source": "published Z-score fed to the control model; quantiles use the level-4 reservoir",
                }
            )
    return rows


def fmt(value) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.6g}"


def report(runs: dict[str, dict[str, Path]], tables: dict[str, list[dict]]) -> str:
    lines = [
        "# MSTT 混合输入归一化实验 E 对照",
        "",
        "对照实验是 `state_aux_gate_d128_projected_all_train_sampling43_monitor`。实验 E 只把六个输入通道改成混合归一化：四个状态为 Sqrt + Z-score，速度为原来的 Z-score，快照数为 Log1p + Z-score。参数来自 Sampling Seed 42，训练采样种子仍是 43。",
        "",
        "高流量样本是每个测试采样种子里，真实 inflow 不低于该种子全部道路时间槽 90% 分位的样本。bias 是预测减真实值，负数表示低估。观测数量区间来自四级监控对五个测试种子的聚合，0 表示该道路在目标 5 分钟内没有速度快照。",
        "",
        "## 测试集四状态和 inflow",
        "",
        "| 周期 | 实验 | Best epoch | Inflow MAE | Inflow RMSE | 四状态 MAE |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    metrics = tables["prediction_metrics"]
    for period in PERIODS:
        for label in ("control", "experiment_e"):
            chosen = [
                row for row in metrics
                if row["period"] == period and row["experiment"] == label and row["split"] == "test" and row["scope"] == "mean" and row["state"] in STATES
            ]
            by_state = {row["state"]: row for row in chosen}
            inflow = by_state["inflow"]
            mae = float(np.mean([float(by_state[state]["mae"]) for state in STATES]))
            lines.append(
                f"| {period} | {label} | {inflow['best_epoch_no']} | {fmt(inflow['mae'])} | {fmt(inflow['rmse'])} | {fmt(mae)} |"
            )
    lines.extend(["", "## 高流量 inflow 低估", "", "| 周期 | 实验 | 五个种子平均 bias | 五个种子平均 MAE | 低估比例 |", "| --- | --- | --- | --- | --- |"])
    for period in PERIODS:
        for label in ("control", "experiment_e"):
            chosen = [
                row for row in tables["high_flow_and_zero"]
                if row["period"] == period and row["experiment"] == label and row["kind"] == "inflow_at_or_above_p90"
            ]
            lines.append(
                "| {period} | {label} | {bias} | {mae} | {under} |".format(
                    period=period,
                    label=label,
                    bias=fmt(np.mean([float(row["bias_pred_minus_true"]) for row in chosen])),
                    mae=fmt(np.mean([float(row["mae"]) for row in chosen])),
                    under=fmt(np.mean([float(row["fraction_underestimated"]) for row in chosen])),
                )
            )
    lines.extend(
        [
            "",
            "逐种子的 MAE、RMSE、零值误差、观测数量区间、输入分布、门控、注意力、梯度裁剪和参数更新见同目录 CSV。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    runs = require_runs()
    tables = {
        "prediction_metrics": [],
        "high_flow_and_zero": [],
        "observation_count_error": [],
        "gradient_clip": [],
        "activation_rms": [],
        "parameter_update": [],
        "gate_attention_conservation": [],
        "temporal_channel_variance": [],
        "model_input_distribution": [],
    }
    for period in PERIODS:
        for label, run in runs[period].items():
            tables["prediction_metrics"].extend(prediction_rows(period, label, run))
            tables["high_flow_and_zero"].extend(flow_rows(period, label, run))
            tables["observation_count_error"].extend(count_rows(period, label, run))
            tables["gradient_clip"].extend(health_rows(period, label, run))
            activations, updates = module_rows(period, label, run)
            tables["activation_rms"].extend(activations)
            tables["parameter_update"].extend(updates)
            tables["gate_attention_conservation"].extend(mechanism_rows(period, label, run))
            tables["temporal_channel_variance"].extend(variance_rows(period, label, run))
            if label == "experiment_e":
                tables["model_input_distribution"].extend(input_rows(period, label, run))
        tables["model_input_distribution"].extend(control_input_rows(period))
    for name, rows in tables.items():
        write_csv(OUTPUT / f"{name}.csv", rows)
    text = report(runs, tables)
    (OUTPUT / "COMPARISON_REPORT.md").write_text(text + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUTPUT, "mstt_mixed_norm_e_20261202")
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
