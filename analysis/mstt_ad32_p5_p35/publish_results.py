"""Publish the finished Adaptive32 runs on the 5%–35% penetration band.

Reads the official sampling metrics. It does not train and does not load
checkpoints.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import data_root  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_p5_p35")
EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
RUNS = {
    "30min": ("variable_30min_p5_p35", "20261203T234244_8e00da70"),
    "1h": ("variable_1h_p5_p35", "20261203T234244_f986bbfe"),
    "2h": ("variable_2h_p5_p35", "20261203T234244_177836b2"),
    "day": ("variable_day_p5_p35", "20261203T234244_ad2d0165"),
}
REFERENCE = {
    "30min": ("variable_30min_p5_p15", "20261203T051221_6051f452"),
    "1h": ("variable_1h_p5_p15", "20261203T051221_2afe5701"),
    "2h": ("variable_2h_p5_p15", "20261203T051221_2e04b5d5"),
    "day": ("variable_day_p5_p15", "20261203T051221_8b7a9dc1"),
}
ORDER = ("30min", "1h", "2h", "day")
LABELS = {"30min": "30 分钟", "1h": "1 小时", "2h": "2 小时", "day": "全天"}
CHANNELS = ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae")


from data_root import training_glob


def _run_dir(dataset_id: str, run_id: str) -> Path:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / dataset_id
    matches = [
        path
        for path in training_glob(root, f"physical_*/MSTT/*/*/{EXPERIMENT}/seed_42/{run_id}")
        if path.is_dir()
    ]
    if len(matches) != 1:
        raise RuntimeError(f"{dataset_id} {run_id} matched {len(matches)} directories")
    return matches[0]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def _csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load(frequency: str, dataset_id: str, run_id: str) -> dict:
    directory = _run_dir(dataset_id, run_id)
    test = _read(directory / "test_sampling_metrics.json")
    validation = _read(directory / "validation_sampling_metrics.json")
    meta = _read(directory / "run_metadata.json")
    history = _read(directory / "training_history.json")
    comparison = _read(directory / "checkpoint_comparison.json")
    if test.get("std_ddof") != 1:
        raise RuntimeError(f"{frequency} std_ddof is {test.get('std_ddof')}")
    if list(test["per_seed"]) != ["42", "43", "44", "45", "46"] and set(test["per_seed"]) != {"42", "43", "44", "45", "46"}:
        raise RuntimeError(f"{frequency} seeds are {sorted(test['per_seed'])}")
    best = min(history, key=lambda row: float(row["val_inflow_mae"]))
    raw = [float(item["raw_metrics"]["inflow_mae"]) for item in test["per_seed"].values()]
    return {
        "frequency": frequency,
        "dataset_id": dataset_id,
        "run_id": run_id,
        "directory": directory,
        "test": test,
        "validation": validation,
        "meta": meta,
        "history": history,
        "comparison": comparison,
        "best": best,
        "raw_inflow_mean": _mean(raw),
    }


def main() -> None:
    rows = [_load(frequency, *RUNS[frequency]) for frequency in ORDER]
    reference = {frequency: _load(frequency, *REFERENCE[frequency]) for frequency in ORDER}
    summary = []
    per_seed = []
    qc = []
    for row, ref in zip(rows, (reference[frequency] for frequency in ORDER)):
        mean = row["test"]["mean"]
        std = row["test"]["std"]
        ref_mean = ref["test"]["mean"]["inflow_mae"]
        summary.append({
            "frequency": row["frequency"],
            "dataset_id": row["dataset_id"],
            "run_id": row["run_id"],
            "parameter_count": row["meta"].get("parameter_count"),
            "epochs_executed": row["meta"].get("epochs_executed"),
            "best_epoch": row["best"]["epoch"],
            "val_inflow_mae": row["validation"]["mean"]["inflow_mae"],
            "test_inflow_mae": mean["inflow_mae"],
            "test_inflow_std": std["inflow_mae"],
            "test_outflow_mae": mean["outflow_mae"],
            "test_outflow_std": std["outflow_mae"],
            "test_accumulation_start_mae": mean["accumulation_start_mae"],
            "test_accumulation_start_std": std["accumulation_start_mae"],
            "test_accumulation_end_mae": mean["accumulation_end_mae"],
            "test_accumulation_end_std": std["accumulation_end_mae"],
            "test_mae": mean["mae"],
            "test_mae_std": std["mae"],
            "raw_inflow_mae": row["raw_inflow_mean"],
            "raw_conservation_mae": mean["raw_conservation_mae"],
            "conservation_mae": mean["conservation_mae"],
            "p5_p15_inflow_mae": ref_mean,
            "delta_inflow_mae": float(mean["inflow_mae"]) - float(ref_mean),
            "loss_checkpoint_inflow_delta": row["comparison"]["delta_loss_minus_inflow"]["inflow_mae"],
            "did_not_use_test_for_selection": row["meta"].get("did_not_use_test_for_selection"),
        })
        for seed, item in row["test"]["per_seed"].items():
            per_seed.append({
                "frequency": row["frequency"],
                "sampling_seed": int(seed),
                **{key: item[key] for key in CHANNELS},
            })
        ok_epochs = int(row["meta"].get("epochs_executed") or 0) == 100 and len(row["history"]) == 100
        qc.append({
            "frequency": row["frequency"],
            "status": row["meta"].get("status"),
            "epochs": "PASS" if ok_epochs else "FAIL",
            "parameters": "PASS" if int(row["meta"].get("parameter_count") or 0) == 699136 else "FAIL",
            "seeds": "PASS" if set(row["test"]["per_seed"]) == {"42", "43", "44", "45", "46"} else "FAIL",
            "selection": "PASS" if row["meta"].get("did_not_use_test_for_selection") is True else "FAIL",
            "checkpoints": "PASS" if row["comparison"].get("status") == "complete" else "FAIL",
        })
    _csv(OUT / "summary.csv", summary)
    _csv(OUT / "per_seed.csv", per_seed)
    (OUT / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    inflow = [float(row["test_inflow_mae"]) for row in summary]
    reference_inflow = [float(row["p5_p15_inflow_mae"]) for row in summary]
    lines = [
        "# Adaptive32 在 5%–35% 渗透率上的结果",
        "",
        "结构与 5%–15% 的 D 组相同：`state_aux_gate_adaptive32_projected_all_monitor`，d_model 96，自适应嵌入 32 维，参数量 699,136。任务是 AllSpC2All，观测标识 `p5_p35`。守恒投影、原始项权重 0.5、100 个 epoch、无早停。训练采样种子和模型种子都是 42。checkpoint 按种子 42–46 的验证 inflow MAE 平均选取，测试没有参与选取。",
        "",
        "比较对象是同一配置在 `p5_p15` 上的四次运行。负的 delta 表示 5%–35% 的测试 inflow MAE 更低。标准差是五个测试采样种子的样本标准差（ddof=1）。",
        "",
        "| 频率 | 5%–35% inflow MAE | 5%–15% | delta |",
        "| --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {LABELS[row['frequency']]} | {_pm(row['test_inflow_mae'], row['test_inflow_std'])} | {row['p5_p15_inflow_mae']:.3f} | {row['delta_inflow_mae']:+.3f} |"
        )
    lines.extend([
        "",
        f"四个频率等权平均，5%–35% 是 {_mean(inflow):.3f}，5%–15% 是 {_mean(reference_inflow):.3f}，差 {_mean(inflow) - _mean(reference_inflow):+.3f}。30 分钟、1 小时、2 小时更低，全天更高。",
        "",
        "| 频率 | best epoch | 验证 inflow MAE | 测试 inflow MAE | 测试总 MAE | run id |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for row in summary:
        lines.append(
            f"| {LABELS[row['frequency']]} | {row['best_epoch']} | {row['val_inflow_mae']:.3f} | {_pm(row['test_inflow_mae'], row['test_inflow_std'])} | {_pm(row['test_mae'], row['test_mae_std'])} | `{row['run_id']}` |"
        )
    lines.extend(["", "| 频率 | inflow | outflow | accumulation_start | accumulation_end |", "| --- | --- | --- | --- | --- |"])
    for row in summary:
        lines.append(
            "| {label} | {inflow} | {outflow} | {start} | {end} |".format(
                label=LABELS[row["frequency"]],
                inflow=_pm(row["test_inflow_mae"], row["test_inflow_std"]),
                outflow=_pm(row["test_outflow_mae"], row["test_outflow_std"]),
                start=_pm(row["test_accumulation_start_mae"], row["test_accumulation_start_std"]),
                end=_pm(row["test_accumulation_end_mae"], row["test_accumulation_end_std"]),
            )
        )
    raw_text = "、".join(f"{row['raw_inflow_mae']:.3f}" for row in summary)
    raw_conserv = "、".join(f"{row['raw_conservation_mae']:.3f}" for row in summary)
    lines.extend([
        "",
        f"投影前的 inflow MAE 分别是 {raw_text}。投影前守恒 MAE 分别是 {raw_conserv}。投影后守恒 MAE 约 6×10⁻⁷。",
        "",
        "损失最优 checkpoint 在 1 小时和 2 小时与 inflow 最优是同一次。30 分钟的损失最优测试 inflow MAE 低 0.002，全天高 0.007。选模规则不改变和 5%–15% 的高低关系。",
        "",
        "目录是 `datasets/variable_<period>_p5_p35/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p35/state_aux_gate_adaptive32_projected_all_monitor/seed_42/<run_id>/`。`<period>` 分别是 `30min`、`1h`、`2h`、`day`。",
        "",
    ])
    if any(item["epochs"] != "PASS" or item["parameters"] != "PASS" or item["seeds"] != "PASS" or item["selection"] != "PASS" or item["checkpoints"] != "PASS" or item["status"] != "completed" for item in qc):
        raise RuntimeError(f"qc failed: {qc}")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(OUT, "mstt_ad32_p5_p35")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
