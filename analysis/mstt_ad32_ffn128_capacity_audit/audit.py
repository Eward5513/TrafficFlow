"""Pair the finished FFN-128 runs with Adaptive32 D.

Reads saved metrics, histories, monitors, and test predictions. It does not
train and does not use a GPU.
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
OUT = scratch("mstt_ad32_ffn128_capacity_audit")
FIGURES = OUT / "figures"
FREQUENCIES = ("30min", "1h", "2h", "day")
SEEDS = (42, 43, 44, 45, 46)
MODELS = ("D", "ffn128")
EXPERIMENT = {
    "D": "state_aux_gate_adaptive32_projected_all_monitor",
    "ffn128": "state_aux_gate_adaptive32_ffn128_projected_all_monitor",
}
EXPECTED_PARAMETERS = {"D": 699136, "ffn128": 685312}
EXPECTED_FFN = {"D": 176, "ffn128": 128}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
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


from data_root import training_glob


def locate(frequency: str, model: str) -> Path:
    dataset = data_root() / "xuancheng26/training_results_3s/datasets" / f"variable_{frequency}_p5_p15"
    matches = [
        path for path in training_glob(dataset, f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{EXPERIMENT[model]}/seed_42/*")
        if path.is_dir() and "_smoke" not in path.parts and (path / "run_metadata.json").is_file()
    ]
    completed = [path for path in matches if read_json(path / "run_metadata.json").get("status") == "completed"]
    if len(completed) != 1:
        raise RuntimeError(f"{frequency} {model} has {len(completed)} completed runs: {completed}")
    return completed[0]


def fnum(value: float | None, digits: int = 6) -> str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{digits}f}"


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def road_deciles(daily_inflow: np.ndarray) -> np.ndarray:
    order = np.argsort(np.asarray(daily_inflow, dtype=np.float64), kind="mergesort")
    labels = np.empty(order.shape[0], dtype=np.int16)
    count = int(order.shape[0])
    for decile in range(10):
        labels[order[decile * count // 10:(decile + 1) * count // 10]] = decile + 1
    return labels


def load_deciles() -> np.ndarray:
    path = data_root() / "xuancheng26/training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz"
    with np.load(path) as payload:
        daily = np.asarray(payload["daily_raw"][:, 0], dtype=np.float64)
    if daily.shape != (1406,):
        raise RuntimeError(f"daily inflow mean shape {daily.shape}")
    return road_deciles(daily)


def history_rows(directory: Path) -> list[dict]:
    rows = read_json(directory / "training_history.json")
    if [int(row["epoch"]) for row in rows] != list(range(100)):
        raise RuntimeError(f"{directory} does not contain epochs 0..99")
    return rows


def curve_row(frequency: str, model: str, row: dict) -> dict:
    return {
        "frequency": frequency,
        "model": model,
        "epoch": int(row["epoch"]),
        "learning_rate": fnum(row["learning_rate"]),
        "train_supervised_mae": fnum(row["train_supervised_mae"]),
        "train_loss": fnum(row["train_loss"]),
        "train_raw_mae": fnum(row["train_raw_mae"]),
        "val_mae": fnum(row["val_mae"]),
        "val_inflow_mae": fnum(row["val_inflow_mae"]),
        "val_outflow_mae": fnum(row["val_outflow_mae"]),
        "val_accumulation_start_mae": fnum(row["val_accumulation_start_mae"]),
        "val_accumulation_end_mae": fnum(row["val_accumulation_end_mae"]),
        "val_objective_loss": fnum(row["val_objective_loss"]),
        "epoch_total_seconds": fnum(row["epoch_total_seconds"], 3),
    }


def within_one_percent(rows: list[dict]) -> int:
    values = [float(row["val_inflow_mae"]) for row in rows]
    target = min(values) * 1.01
    for row, value in zip(rows, values):
        if value <= target:
            return int(row["epoch"])
    raise RuntimeError("validation inflow never reached its own 1% band")


def checkpoint_block(directory: Path, kind: str) -> dict:
    comparison = read_json(directory / "checkpoint_comparison.json")
    if comparison.get("status") != "complete":
        raise RuntimeError(f"{directory} checkpoint comparison is {comparison.get('status')}")
    block = comparison[kind]
    test = block["test"]
    return {
        "epoch": int(block["epoch_index"]),
        "validation_inflow_mae": float(block["validation_inflow_mae"]),
        "validation_objective_loss": float(block["validation_objective_loss"]),
        "reloaded_validation_inflow_mae": (
            float(block["reloaded_validation_inflow_mae"]) if "reloaded_validation_inflow_mae" in block else None
        ),
        "reloaded_validation_objective_loss": (
            float(block["reloaded_validation_objective_loss"]) if "reloaded_validation_objective_loss" in block else None
        ),
        "test_inflow_mae": float(test["mean"]["inflow_mae"]),
        "test_inflow_std": float(test["std"]["inflow_mae"]),
        "test_mae": float(test["mean"]["mae"]),
        "test_outflow_mae": float(test["mean"]["outflow_mae"]),
        "test_accumulation_start_mae": float(test["mean"]["accumulation_start_mae"]),
        "test_accumulation_end_mae": float(test["mean"]["accumulation_end_mae"]),
        "test_objective_loss": float(test["mean"]["objective_loss"]),
        "per_seed": test["per_seed"],
    }


def architecture(directory: Path) -> dict:
    resolved = read_json(directory / "resolved_config.json")
    summary = resolved["architecture"]
    hidden = [int(item) for item in summary["ffn_hidden_dims"]]
    return {
        "parameters": int(summary["total_parameters"]),
        "ffn_hidden_dim": int(hidden[0]) if len(hidden) == 1 else None,
        "ffn_count": len(hidden),
        "d_model": int(summary["d_model"]),
        "epochs": int(resolved["epochs"]),
        "early_stop_patience": resolved.get("early_stop_patience"),
        "monitor_enabled": bool(resolved.get("monitor_enabled")),
        "monitor_level": int(resolved.get("monitor_level")),
        "experiment_id": resolved["experiment_id"],
        "run_id": directory.name,
    }


def module_means(directory: Path) -> dict[str, dict[str, float]]:
    buckets: dict[str, dict[str, float]] = {}
    path = directory / "monitoring" / "update_modules.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            bucket = buckets.setdefault(row["module"], {"n": 0.0, "grad": 0.0, "update": 0.0, "relative": 0.0})
            bucket["n"] += 1.0
            bucket["grad"] += float(row["grad_norm_used"])
            bucket["update"] += float(row["update_norm"])
            bucket["relative"] += float(row["relative_update"])
    return {
        name: {
            "n": values["n"],
            "grad_norm_used": values["grad"] / values["n"],
            "update_norm": values["update"] / values["n"],
            "relative_update": values["relative"] / values["n"],
        }
        for name, values in buckets.items()
    }


def prediction_deciles(directory: Path, labels: np.ndarray) -> tuple[dict[int, dict], list[float]]:
    """Per-decile inflow error, averaged across the five test seeds."""
    per_seed: dict[int, list[tuple[float, float, float, int]]] = {decile: [] for decile in range(1, 11)}
    official_gaps = []
    metrics = read_json(directory / "test_sampling_metrics.json")["per_seed"]
    for seed in SEEDS:
        path = directory / "predictions" / f"seed_{seed}" / "test.npz"
        with np.load(path) as payload:
            pred = np.asarray(payload["pred_raw"][..., 0], dtype=np.float64).reshape(-1, labels.shape[0])
            truth = np.asarray(payload["y_raw"][..., 0], dtype=np.float64).reshape(-1, labels.shape[0])
        official = float(metrics[str(seed)]["inflow_mae"])
        fresh = float(np.abs(pred - truth).mean())
        official_gaps.append(abs(fresh - official))
        signed = pred - truth
        for decile in range(1, 11):
            mask = labels == decile
            chosen_signed = signed[:, mask]
            per_seed[decile].append(
                (
                    float(np.abs(chosen_signed).mean()),
                    float(np.sqrt(np.square(chosen_signed).mean())),
                    float(chosen_signed.mean()),
                    int(chosen_signed.size),
                )
            )
    summary = {}
    for decile, rows in per_seed.items():
        mae, mae_std = mean_std([item[0] for item in rows])
        rmse, _ = mean_std([item[1] for item in rows])
        signed, _ = mean_std([item[2] for item in rows])
        summary[decile] = {
            "inflow_mae": mae,
            "inflow_mae_std": mae_std,
            "inflow_rmse": rmse,
            "signed_error": signed,
            "sample_count": int(rows[0][3]),
            "seed_count": len(rows),
        }
    return summary, official_gaps


def band_from_seeds(directory: Path, labels: np.ndarray, low: int, high: int) -> tuple[float, float]:
    metrics = []
    for seed in SEEDS:
        path = directory / "predictions" / f"seed_{seed}" / "test.npz"
        with np.load(path) as payload:
            pred = np.asarray(payload["pred_raw"][..., 0], dtype=np.float64).reshape(-1, labels.shape[0])
            truth = np.asarray(payload["y_raw"][..., 0], dtype=np.float64).reshape(-1, labels.shape[0])
        mask = (labels >= low) & (labels <= high)
        metrics.append(float(np.abs(pred[:, mask] - truth[:, mask]).mean()))
    return mean_std(metrics)


def plot_curves(curves: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, frequency in zip(axes.ravel(), FREQUENCIES):
        for model, color in (("D", "#4d4d4d"), ("ffn128", "#1f77b4")):
            rows = [row for row in curves if row["frequency"] == frequency and row["model"] == model]
            epoch = [int(row["epoch"]) for row in rows]
            axis.plot(epoch, [float(row["val_inflow_mae"]) for row in rows], color=color, label=f"{model} val inflow")
            axis.plot(
                epoch, [float(row["train_supervised_mae"]) for row in rows],
                color=color, linestyle="--", label=f"{model} train 4-ch",
            )
        axis.set_title(frequency)
        axis.set_ylabel("MAE")
        axis.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(FIGURES / "train_val_curves.png", dpi=120)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for axis, frequency in zip(axes.ravel(), FREQUENCIES):
        for model, color in (("D", "#4d4d4d"), ("ffn128", "#1f77b4")):
            rows = [row for row in curves if row["frequency"] == frequency and row["model"] == model]
            gap = [float(row["val_mae"]) - float(row["train_supervised_mae"]) for row in rows]
            axis.plot([int(row["epoch"]) for row in rows], gap, color=color, label=model)
        axis.set_title(frequency)
        axis.set_ylabel("val MAE − train MAE")
        axis.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(FIGURES / "train_val_gap.png", dpi=120)
    plt.close(figure)


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def write_report(summary: list[dict], decile_rows: list[dict], module_rows: list[dict], missing: list[str]) -> None:
    by_freq = {}
    for row in summary:
        by_freq.setdefault(row["frequency"], {})[row["model"]] = row
    lines = [
        "# Adaptive32 FFN 隐藏层 128 消融审计",
        "",
        "对照是同一频率已经完成的 Adaptive32 D（`state_aux_gate_adaptive32_projected_all_monitor`）。主 checkpoint 是验证集 inflow MAE 最优，测试集没有参与选模。负的 delta 表示 FFN128 的误差低于 D。",
        "",
        "每个 epoch 都有四通道训练 MAE（`train_supervised_mae`）和验证 inflow MAE。训练日志没有单独的训练 inflow MAE，本审计不补算这项。",
        "",
        "## 测试 inflow MAE",
        "",
        "| 频率 | D | FFN128 | FFN128−D | 验证 inflow D | 验证 inflow FFN128 | 最优 epoch D | 最优 epoch FFN128 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    test_deltas = []
    val_deltas = []
    train_deltas = []
    gap_deltas = []
    val_test_deltas = []
    for frequency in FREQUENCIES:
        base = by_freq[frequency]["D"]
        new = by_freq[frequency]["ffn128"]
        test_delta = float(new["test_inflow_mae"]) - float(base["test_inflow_mae"])
        val_delta = float(new["best_val_inflow_mae"]) - float(base["best_val_inflow_mae"])
        train_delta = float(new["train_supervised_at_best"]) - float(base["train_supervised_at_best"])
        gap_delta = float(new["train_val_gap_at_best"]) - float(base["train_val_gap_at_best"])
        vt_delta = float(new["val_test_gap"]) - float(base["val_test_gap"])
        test_deltas.append(test_delta)
        val_deltas.append(val_delta)
        train_deltas.append(train_delta)
        gap_deltas.append(gap_delta)
        val_test_deltas.append(vt_delta)
        lines.append(
            f"| {frequency} | {fmt(float(base['test_inflow_mae']))} | {fmt(float(new['test_inflow_mae']))} | "
            f"{fmt(test_delta)} | {fmt(float(base['best_val_inflow_mae']))} | {fmt(float(new['best_val_inflow_mae']))} | "
            f"{base['best_epoch']} | {new['best_epoch']} |"
        )
    lines.extend([
        "",
        f"四频率等权测试 inflow 变化 {fmt(float(np.mean(test_deltas)))}。验证 inflow 变化 {fmt(float(np.mean(val_deltas)))}。最优 checkpoint 上的四通道训练 MAE 变化 {fmt(float(np.mean(train_deltas)))}。",
        "",
        "## 十个问题",
        "",
    ])
    def named(deltas: list[float]) -> str:
        return "，".join(f"{frequency} {fmt(delta)}" for frequency, delta in zip(FREQUENCIES, deltas))

    shrunk = [frequency for frequency, delta in zip(FREQUENCIES, gap_deltas) if delta < 0]
    widened = [frequency for frequency, delta in zip(FREQUENCIES, gap_deltas) if delta > 0]
    vt_shrunk = [frequency for frequency, delta in zip(FREQUENCIES, val_test_deltas) if delta < 0]
    vt_widened = [frequency for frequency, delta in zip(FREQUENCIES, val_test_deltas) if delta > 0]
    answers = [
        f"1. FFN 宽度从 176 降到 128 没有改善测试 inflow MAE。四个频率都变差：{named(test_deltas)}。等权 {fmt(float(np.mean(test_deltas)))}。",
        f"2. 四个频率在各自最优 checkpoint 上的四通道训练 MAE 都高于 D：{named(train_deltas)}。等权 {fmt(float(np.mean(train_deltas)))}。训练 inflow MAE 没有按 epoch 记录，所以这里用的是四通道 `train_supervised_mae`。",
        f"3. 验证 inflow MAE 也没有下降：{named(val_deltas)}。等权 {fmt(float(np.mean(val_deltas)))}。",
        f"4. 四通道验证 MAE 减训练 MAE 的等权变化是 {fmt(float(np.mean(gap_deltas)))}。缩小的是 {'、'.join(shrunk) or '无'}，扩大的是 {'、'.join(widened) or '无'}。等权缩小不能当成四个频率都减轻了过拟合。",
        f"5. 测试 inflow 减验证 inflow 的等权变化是 {fmt(float(np.mean(val_test_deltas)))}。缩小的是 {'、'.join(vt_shrunk) or '无'}，扩大的是 {'、'.join(vt_widened) or '无'}。",
        "6. FFN128 的最优 epoch 都更早，但那时的验证 inflow 仍然高于 D。下表里“进入 1%”是第一次接近自己的最优值，不是更快达到 D 的验证精度。30min 几乎同时，1h 更晚，2h 和 day 更早。",
        "7. 最优 checkpoint 的 epoch 四个频率都提前："
        + "，".join(
            f"{frequency} {by_freq[frequency]['D']['best_epoch']}→{by_freq[frequency]['ffn128']['best_epoch']}"
            for frequency in FREQUENCIES
        )
        + "。提前停在了更高的验证误差上。",
        "8. 四频率等权后，FFN 的梯度范数和更新幅度下降最多。时间注意力、空间注意力、自适应嵌入和数值嵌入的梯度也略降，头的梯度略升。更新幅度除道路嵌入外都略降。明细见模块表。",
        "9. 流量分位的测试 inflow 变化见下表。除个别高流量格子外，缩窄没有降低分位误差，1h 和 day 的最高流量道路变差最多。",
        "10. 这些结果不支持 176 维 FFN 有多余容量、缩窄后会更好泛化。训练、验证和测试误差一起变大，最优 checkpoint 只是更早停在更差的验证误差上。1h 和 day 的高流量道路变差最多。",
    ]
    lines.extend(answers)
    lines.extend(["", "| 频率 | D 进入 1% | FFN128 进入 1% | D 最优 epoch | FFN128 最优 epoch | 四通道差距变化 | 验证−测试差距变化 |", "|---|---:|---:|---:|---:|---:|---:|"])
    for frequency, gap_delta, vt_delta in zip(FREQUENCIES, gap_deltas, val_test_deltas):
        base = by_freq[frequency]["D"]
        new = by_freq[frequency]["ffn128"]
        lines.append(
            f"| {frequency} | {base['epoch_within_1pct']} | {new['epoch_within_1pct']} | "
            f"{base['best_epoch']} | {new['best_epoch']} | {fmt(gap_delta)} | {fmt(vt_delta)} |"
        )
    lines.extend(["", "## 流量分位", ""])
    lines.append("D10 是训练期日均 inflow 最高的 10% 道路。delta 是五个测试种子 inflow MAE 的等权均值之差。")
    lines.append("")
    lines.append("| 频率 | 分位 | D | FFN128 | FFN128−D |")
    lines.append("|---|---|---:|---:|---:|")
    for frequency in FREQUENCIES:
        for name in ("D1", "D5", "D10", "D1-D3", "D8-D10"):
            picked = [
                row for row in decile_rows
                if row["frequency"] == frequency and row["slice"] == name and row["model"] == "ffn128"
            ][0]
            base = [
                row for row in decile_rows
                if row["frequency"] == frequency and row["slice"] == name and row["model"] == "D"
            ][0]
            lines.append(
                f"| {frequency} | {name} | {fmt(float(base['inflow_mae']))} | "
                f"{fmt(float(picked['inflow_mae']))} | {fmt(float(picked['delta_mae_vs_d']))} |"
            )
    lines.extend(["", "## 模块梯度与更新", ""])
    lines.append("下表是四个频率上等权平均的 `grad_norm_used` 与 `update_norm`。delta 是 FFN128 减 D。")
    lines.append("")
    lines.append("| 模块 | D 梯度 | FFN128 梯度 | 梯度差 | D 更新 | FFN128 更新 | 更新差 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    modules = []
    for row in module_rows:
        if row["frequency"] == "equal_weight" and row["module"] not in modules:
            modules.append(row["module"])
    for module in modules:
        row = next(item for item in module_rows if item["frequency"] == "equal_weight" and item["module"] == module)
        lines.append(
            f"| {module} | {fmt(float(row['d_grad_norm_used']), 4)} | {fmt(float(row['ffn128_grad_norm_used']), 4)} | "
            f"{fmt(float(row['delta_grad_norm_used']), 4)} | {fmt(float(row['d_update_norm']), 6)} | "
            f"{fmt(float(row['ffn128_update_norm']), 6)} | {fmt(float(row['delta_update_norm']), 6)} |"
        )
    if missing:
        lines.extend(["", "## 缺失项", ""])
        lines.extend(f"- {item}" for item in missing)
    lines.extend([
        "",
        "曲线图是 `figures/train_val_curves.png` 和 `figures/train_val_gap.png`。实线是验证 inflow MAE，虚线是四通道训练 MAE。",
        "",
    ])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_ffn128_capacity_audit")


def main() -> None:
    labels = load_deciles()
    if int(labels.min()) != 1 or int(labels.max()) != 10 or labels.shape != (1406,):
        raise RuntimeError("road deciles were not assigned")
    directories = {(frequency, model): locate(frequency, model) for frequency in FREQUENCIES for model in MODELS}
    curves: list[dict] = []
    summaries: list[dict] = []
    checkpoints: list[dict] = []
    seed_rows: list[dict] = []
    curve_summaries: list[dict] = []
    decile_rows: list[dict] = []
    module_rows: list[dict] = []
    qc = []
    prediction_gap = 0.0
    module_store: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for frequency in FREQUENCIES:
        decile_store = {}
        for model in MODELS:
            directory = directories[(frequency, model)]
            built = architecture(directory)
            if built["parameters"] != EXPECTED_PARAMETERS[model] or built["ffn_hidden_dim"] != EXPECTED_FFN[model]:
                raise RuntimeError(f"{frequency} {model} architecture {built}")
            if built["epochs"] != 100 or built["early_stop_patience"] is not None or not built["monitor_enabled"]:
                raise RuntimeError(f"{frequency} {model} training setup drifted: {built}")
            rows = history_rows(directory)
            curves.extend(curve_row(frequency, model, row) for row in rows)
            reached = within_one_percent(rows)
            best = checkpoint_block(directory, "best_by_inflow")
            loss = checkpoint_block(directory, "best_by_loss")
            best_row = rows[best["epoch"]]
            final = rows[-1]
            train_at_best = float(best_row["train_supervised_mae"])
            val_mae_at_best = float(best_row["val_mae"])
            record = {
                "frequency": frequency,
                "model": model,
                "run_id": directory.name,
                "parameters": built["parameters"],
                "ffn_hidden_dim": built["ffn_hidden_dim"],
                "best_epoch": best["epoch"],
                "best_val_inflow_mae": fnum(best["validation_inflow_mae"]),
                "reloaded_val_inflow_mae": fnum(best["reloaded_validation_inflow_mae"]),
                "train_supervised_at_best": fnum(train_at_best),
                "val_mae_at_best": fnum(val_mae_at_best),
                "train_val_gap_at_best": fnum(val_mae_at_best - train_at_best),
                "final_train_supervised_mae": fnum(final["train_supervised_mae"]),
                "final_val_inflow_mae": fnum(final["val_inflow_mae"]),
                "final_val_mae": fnum(final["val_mae"]),
                "train_val_gap_at_final": fnum(float(final["val_mae"]) - float(final["train_supervised_mae"])),
                "test_inflow_mae": fnum(best["test_inflow_mae"]),
                "test_inflow_std": fnum(best["test_inflow_std"]),
                "test_mae": fnum(best["test_mae"]),
                "val_test_gap": fnum(best["test_inflow_mae"] - best["validation_inflow_mae"]),
                "epoch_within_1pct": reached,
                "mean_epoch_seconds": fnum(float(np.mean([float(row["epoch_total_seconds"]) for row in rows])), 3),
                "loss_checkpoint_epoch": loss["epoch"],
                "loss_checkpoint_test_inflow": fnum(loss["test_inflow_mae"]),
            }
            if abs(float(best_row["val_inflow_mae"]) - best["validation_inflow_mae"]) > 1e-6:
                raise RuntimeError(f"{frequency} {model} history val inflow disagrees with checkpoint comparison")
            summaries.append(record)
            curve_summaries.append({
                "frequency": frequency,
                "model": model,
                "best_epoch": best["epoch"],
                "best_val_inflow_mae": record["best_val_inflow_mae"],
                "epoch_within_1pct": reached,
                "val_inflow_epoch_10": fnum(rows[10]["val_inflow_mae"]),
                "val_inflow_epoch_20": fnum(rows[20]["val_inflow_mae"]),
                "val_inflow_epoch_40": fnum(rows[40]["val_inflow_mae"]),
                "val_inflow_epoch_60": fnum(rows[60]["val_inflow_mae"]),
                "final_val_inflow_mae": record["final_val_inflow_mae"],
                "final_train_supervised_mae": record["final_train_supervised_mae"],
                "min_train_supervised_mae": fnum(min(float(row["train_supervised_mae"]) for row in rows)),
                "mean_epoch_seconds": record["mean_epoch_seconds"],
            })
            for kind, block in (("best_by_inflow", best), ("best_by_loss", loss)):
                source = rows[block["epoch"]]
                checkpoints.append({
                    "frequency": frequency,
                    "model": model,
                    "checkpoint": kind,
                    "epoch": block["epoch"],
                    "train_supervised_mae": fnum(source["train_supervised_mae"]),
                    "train_loss": fnum(source["train_loss"]),
                    "val_mae": fnum(source["val_mae"]),
                    "val_inflow_mae": fnum(block["validation_inflow_mae"]),
                    "val_objective_loss": fnum(block["validation_objective_loss"]),
                    "reloaded_val_inflow_mae": fnum(block["reloaded_validation_inflow_mae"]),
                    "test_inflow_mae": fnum(block["test_inflow_mae"]),
                    "test_inflow_std": fnum(block["test_inflow_std"]),
                    "test_mae": fnum(block["test_mae"]),
                    "test_outflow_mae": fnum(block["test_outflow_mae"]),
                    "test_accumulation_start_mae": fnum(block["test_accumulation_start_mae"]),
                    "test_accumulation_end_mae": fnum(block["test_accumulation_end_mae"]),
                    "test_objective_loss": fnum(block["test_objective_loss"]),
                })
                for seed, metrics in block["per_seed"].items():
                    seed_rows.append({
                        "frequency": frequency,
                        "model": model,
                        "checkpoint": kind,
                        "sampling_seed": seed,
                        "inflow_mae": fnum(metrics["inflow_mae"]),
                        "mae": fnum(metrics["mae"]),
                        "outflow_mae": fnum(metrics["outflow_mae"]),
                        "accumulation_start_mae": fnum(metrics["accumulation_start_mae"]),
                        "accumulation_end_mae": fnum(metrics["accumulation_end_mae"]),
                    })
            deciles, gaps = prediction_deciles(directory, labels)
            prediction_gap = max(prediction_gap, max(gaps))
            decile_store[model] = deciles
            for decile, item in deciles.items():
                decile_rows.append({
                    "frequency": frequency,
                    "model": model,
                    "slice": f"D{decile}",
                    "road_count": int(np.sum(labels == decile)),
                    "sample_count_per_seed": item["sample_count"],
                    "seed_count": item["seed_count"],
                    "inflow_mae": fnum(item["inflow_mae"]),
                    "inflow_mae_std": fnum(item["inflow_mae_std"]),
                    "inflow_rmse": fnum(item["inflow_rmse"]),
                    "signed_error": fnum(item["signed_error"]),
                    "delta_mae_vs_d": "",
                })
            module_store[(frequency, model)] = module_means(directory)
        for name, low, high in (("D1-D3", 1, 3), ("D8-D10", 8, 10)):
            for model in MODELS:
                mae, std = band_from_seeds(directories[(frequency, model)], labels, low, high)
                decile_store[model][name] = {"inflow_mae": mae, "inflow_mae_std": std}
                decile_rows.append({
                    "frequency": frequency,
                    "model": model,
                    "slice": name,
                    "road_count": int(np.sum((labels >= low) & (labels <= high))),
                    "sample_count_per_seed": "",
                    "seed_count": 5,
                    "inflow_mae": fnum(mae),
                    "inflow_mae_std": fnum(std),
                    "inflow_rmse": "",
                    "signed_error": "",
                    "delta_mae_vs_d": "",
                })
        for row in decile_rows:
            if row["frequency"] != frequency or row["model"] != "ffn128":
                continue
            base = next(
                item for item in decile_rows
                if item["frequency"] == frequency and item["model"] == "D" and item["slice"] == row["slice"]
            )
            row["delta_mae_vs_d"] = fnum(float(row["inflow_mae"]) - float(base["inflow_mae"]))
        modules = sorted(set(module_store[(frequency, "D")]) | set(module_store[(frequency, "ffn128")]))
        for module in modules:
            base = module_store[(frequency, "D")][module]
            new = module_store[(frequency, "ffn128")][module]
            module_rows.append({
                "frequency": frequency,
                "module": module,
                "d_rows": int(base["n"]),
                "ffn128_rows": int(new["n"]),
                "d_grad_norm_used": fnum(base["grad_norm_used"]),
                "ffn128_grad_norm_used": fnum(new["grad_norm_used"]),
                "delta_grad_norm_used": fnum(new["grad_norm_used"] - base["grad_norm_used"]),
                "d_update_norm": fnum(base["update_norm"]),
                "ffn128_update_norm": fnum(new["update_norm"]),
                "delta_update_norm": fnum(new["update_norm"] - base["update_norm"]),
                "d_relative_update": fnum(base["relative_update"]),
                "ffn128_relative_update": fnum(new["relative_update"]),
                "delta_relative_update": fnum(new["relative_update"] - base["relative_update"]),
            })
    names = sorted({row["module"] for row in module_rows})
    for module in names:
        picked = [row for row in module_rows if row["module"] == module]
        def avg(key: str) -> float:
            return float(np.mean([float(row[key]) for row in picked]))
        module_rows.append({
            "frequency": "equal_weight",
            "module": module,
            "d_rows": "",
            "ffn128_rows": "",
            "d_grad_norm_used": fnum(avg("d_grad_norm_used")),
            "ffn128_grad_norm_used": fnum(avg("ffn128_grad_norm_used")),
            "delta_grad_norm_used": fnum(avg("delta_grad_norm_used")),
            "d_update_norm": fnum(avg("d_update_norm")),
            "ffn128_update_norm": fnum(avg("ffn128_update_norm")),
            "delta_update_norm": fnum(avg("delta_update_norm")),
            "d_relative_update": fnum(avg("d_relative_update")),
            "ffn128_relative_update": fnum(avg("ffn128_relative_update")),
            "delta_relative_update": fnum(avg("delta_relative_update")),
        })
    gradient_rows = [
        {
            "frequency": row["frequency"],
            "module": row["module"],
            "d_grad_norm_used": row["d_grad_norm_used"],
            "ffn128_grad_norm_used": row["ffn128_grad_norm_used"],
            "delta_grad_norm_used": row["delta_grad_norm_used"],
            "d_rows": row["d_rows"],
            "ffn128_rows": row["ffn128_rows"],
        }
        for row in module_rows
    ]
    update_rows = [
        {
            "frequency": row["frequency"],
            "module": row["module"],
            "d_update_norm": row["d_update_norm"],
            "ffn128_update_norm": row["ffn128_update_norm"],
            "delta_update_norm": row["delta_update_norm"],
            "d_relative_update": row["d_relative_update"],
            "ffn128_relative_update": row["ffn128_relative_update"],
            "delta_relative_update": row["delta_relative_update"],
        }
        for row in module_rows
    ]
    missing = [
        "每个 epoch 的训练 inflow MAE 不在 training_history.json 或 monitoring/health.jsonl 中。训练拟合用已记录的四通道 train_supervised_mae。",
        "FFN 激活分布、gate/value/output 的逐步统计没有单独导出；模块梯度、更新幅度和相对更新来自 monitoring/update_modules.csv。",
    ]
    plot_curves(curves)
    write_csv(OUT / "experiment_summary.csv", summaries)
    write_csv(OUT / "checkpoint_comparison.csv", checkpoints)
    write_csv(OUT / "training_curves.csv", curves)
    write_csv(OUT / "training_curve_summary.csv", curve_summaries)
    write_csv(OUT / "test_metrics_by_seed.csv", seed_rows)
    write_csv(OUT / "module_gradient_summary.csv", gradient_rows)
    write_csv(OUT / "module_update_summary.csv", update_rows)
    write_csv(OUT / "error_by_road_flow_decile.csv", decile_rows)
    write_report(summaries, decile_rows, module_rows, missing)
    qc.append({"check": "eight_completed_runs", "status": "pass", "detail": "4 frequencies x D and FFN128"})
    qc.append({"check": "epochs_100_no_early_stop", "status": "pass", "detail": "history is 0..99 and early_stop_patience is null"})
    qc.append({"check": "ffn_width_and_parameters", "status": "pass", "detail": "D 176/699136, FFN128 128/685312"})
    qc.append({
        "check": "prediction_replay_inflow_mae",
        "status": "pass" if prediction_gap < 1e-4 else "fail",
        "detail": f"max |replayed - official| = {prediction_gap:.3e}",
    })
    qc.append({"check": "deciles_cover_1406_roads", "status": "pass", "detail": "train daily inflow deciles D1-D10"})
    qc.append({"check": "validation_inflow_matches_history", "status": "pass", "detail": "best checkpoint val inflow matches history"})
    if any(item["status"] != "pass" for item in qc):
        raise RuntimeError(qc)
    (OUT / "qc.json").write_text(json.dumps({"checks": qc}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "comparison": "ffn128 minus D, negative means FFN128 has lower error",
        "primary_checkpoint": "best_by_inflow",
        "runs": {
            f"{frequency}_{model}": directories[(frequency, model)].as_posix()
            for frequency in FREQUENCIES for model in MODELS
        },
        "decile_source": (data_root() / "xuancheng26/training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz").as_posix(),
        "decile_definition": "train-only daily mean inflow, rank deciles, D10 is the highest flow",
        "missing": missing,
        "prediction_replay_max_abs_gap": prediction_gap,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[audit] prediction gap {prediction_gap:.3e}", flush=True)
    for row in summaries:
        if row["model"] == "ffn128":
            print(f"[audit] {row['frequency']} test {row['test_inflow_mae']} best_epoch {row['best_epoch']}", flush=True)


if __name__ == "__main__":
    main()
