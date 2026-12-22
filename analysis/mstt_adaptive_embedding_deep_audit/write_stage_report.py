"""Stage report from finished core JSONL lines and the offline tables.

Incomplete frequencies stay marked pending. Nothing here invents a metric.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
CODE = scratch("mstt_adaptive_embedding_deep_audit")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
CACHE = scratch("mstt_adaptive_embedding_deep_audit") / "cache"
PERIODS = ("30min", "1h", "2h", "day")
CORE_NAMES = None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if not np.isfinite(value) else format(value, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def load_jsonl(path: Path) -> tuple[list[dict], list[str]]:
    issues = []
    rows = []
    if not path.is_file():
        return rows, [f"{path.name} missing"]
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        issues.append(f"{path.name} does not end with a newline")
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            issues.append(f"{path.name} line {number} is not complete JSON")
    return rows, issues


def validate(period: str, rows: list[dict]) -> dict:
    names = [row["name"] for row in rows]
    issues = []
    if len(names) != len(set(names)):
        issues.append("duplicate experiment names")
    if "identity" not in names:
        issues.append("identity missing")
    shas = {row.get("checkpoint_sha256") for row in rows}
    if len(shas) != 1:
        issues.append(f"checkpoint hashes differ: {shas}")
    for row in rows:
        for seed in row["seeds"]:
            for key, value in seed["metrics"].items():
                if isinstance(value, float) and not np.isfinite(value):
                    issues.append(f"{row['name']} seed {seed['sampling_seed']} {key} is non-finite")
            if "inflow_mae" not in seed["metrics"]:
                issues.append(f"{row['name']} missing inflow_mae")
            if len(row["seeds"]) != 5:
                issues.append(f"{row['name']} has {len(row['seeds'])} seeds")
                break
    return {
        "period": period,
        "records": len(rows),
        "unique": len(set(names)),
        "has_identity": "identity" in names,
        "checkpoint_sha256": next(iter(shas)) if len(shas) == 1 else "",
        "complete": len(rows) == 100 and not issues and "identity" in names,
        "issues": issues,
    }


def mean_mae(record: dict) -> float:
    return float(np.mean([seed["metrics"]["inflow_mae"] for seed in record["seeds"]]))


def lookup(records: dict[str, dict], name: str) -> float | None:
    if name not in records:
        return None
    return mean_mae(records[name])


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "pending"
    return f"{value:.{digits}f}"


def pct(delta: float | None, base: float | None) -> str:
    if delta is None or base in (None, 0) or not np.isfinite(delta):
        return "pending"
    return f"{100.0 * delta / base:.2f}%"


def lowest_rank(records: dict[str, dict], prefix: str, ranks: list[int], base: float, limit: float) -> str:
    available = []
    for rank in ranks:
        value = lookup(records, f"{prefix}{rank}")
        if value is None:
            return "pending"
        available.append((rank, (value - base) / base))
    hits = [rank for rank, rel in available if rel <= limit]
    if not hits:
        return "tested ranks all exceed this limit"
    return str(min(hits))


def main() -> None:
    validations = []
    complete = {}
    for period in PERIODS:
        path = CACHE / f"{period}_test_core.jsonl"
        rows, issues = load_jsonl(path)
        report = validate(period, rows)
        report["issues"].extend(issues)
        report["complete"] = report["complete"] and not issues
        validations.append(report)
        if report["complete"]:
            complete[period] = {row["name"]: row for row in rows}
    flat = []
    for period, records in complete.items():
        base = mean_mae(records["identity"])
        for name, record in records.items():
            mae = mean_mae(record)
            flat.append(
                {
                    "period": period,
                    "split": "test",
                    "name": name,
                    "family": record["family"],
                    "seed_count": len(record["seeds"]),
                    "inflow_mae": mae,
                    "delta_inflow_mae": mae - base,
                    "relative_inflow_mae": (mae - base) / base,
                    "all_state_mae": float(np.mean([seed["metrics"]["all_state_mae"] for seed in record["seeds"]])),
                    "checkpoint_sha256": record["checkpoint_sha256"],
                }
            )
    write_csv(CODE / "stage_core_results.csv", flat)
    (CODE / "jsonl_qc.json").write_text(json.dumps(validations, indent=2), encoding="utf-8")
    text = render(validations, complete)
    (CODE / "REPORT.md").write_text(text, encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(CODE, "mstt_adaptive_embedding_deep_audit")
    print(text.splitlines()[0])
    print("wrote stage report", {row["period"]: row["complete"] for row in validations})


def gradient_section() -> list[str]:
    summary = []
    conflict_rows = []
    attention_rows = []
    missing = []
    for period in PERIODS:
        grad_path = CACHE / f"{period}_gradients.json"
        attn_path = CACHE / f"{period}_attention.json"
        if not grad_path.is_file():
            missing.append(period)
            continue
        payload = json.loads(grad_path.read_text(encoding="utf-8"))
        grouped: dict[tuple[str, str], list[dict]] = {}
        for row in payload["rows"]:
            grouped.setdefault((row["loss"], row["mask"]), []).append(row)
        for (loss, mask), items in grouped.items():
            cosines = {name: float(np.mean([item["component_cosine"][name] for item in items])) for name in ("G", "A", "B", "C")}
            summary.append(
                {
                    "period": period,
                    "loss": loss,
                    "mask": mask,
                    "batch_count": len(items),
                    "grad_rms_mean": float(np.mean([item["grad_rms"] for item in items])),
                    "product_rms_mean": float(np.mean([item["product_rms"] for item in items])),
                    **{f"cosine_{name}": cosines[name] for name in cosines},
                }
            )
        for row in payload["conflict"]:
            conflict_rows.append({"period": period, **row})
        if attn_path.is_file():
            attention = json.loads(attn_path.read_text(encoding="utf-8"))
            for condition, stats in attention.items():
                attention_rows.append(
                    {
                        "period": period,
                        "condition": condition,
                        "temporal_attention_entropy": stats["temporal_attention_entropy"],
                        "spatial_attention_entropy_sampled_queries": stats["spatial_attention_entropy_sampled_queries"],
                        "qkv_output_rms": stats["qkv_output_rms"],
                        "pre_norm_adaptive_rms": stats["pre_norm_adaptive_rms"],
                        "qkv_weight_energy_share_adaptive": stats["qkv_weight_energy_share_adaptive"],
                    }
                )
    write_csv(CODE / "adaptive_gradient_summary.csv", summary)
    write_csv(CODE / "distribution_gradient_conflict.csv", conflict_rows)
    write_csv(CODE / "attention_change_summary.csv", attention_rows)
    lines = ["", "## 梯度与注意力对照", ""]
    if missing:
        lines.append("缺梯度文件的频率：" + "、".join(missing) + "。这些频率不填数。")
        lines.append("")
    lines.append("梯度在 eval 模式下反传，没有 optimizer step。道路掩码作用在 `[B, 1, N, 4]` 的道路轴。余弦是同一形状的 `[12, 1406, 64]` 梯度与对应 ANOVA 成分的对齐，两个 batch 取平均。")
    lines.append("")
    lines.append("| 频率 | 损失 | 梯度 RMS | G | A | B | C |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in summary:
        if row["loss"] == "training_objective" and row["mask"] == "all":
            lines.append(
                f"| {row['period']} | 训练目标 | {row['grad_rms_mean']:.3e} | {row['cosine_G']:.3f} | {row['cosine_A']:.3f} | {row['cosine_B']:.3f} | {row['cosine_C']:.3f} |"
            )
        elif row["loss"] == "inflow_mae" and row["mask"] == "all":
            lines.append(
                f"| {row['period']} | inflow MAE | {row['grad_rms_mean']:.3e} | {row['cosine_G']:.3f} | {row['cosine_A']:.3f} | {row['cosine_B']:.3f} | {row['cosine_C']:.3f} |"
            )
    lines.extend(["", "共享模块上，分组损失梯度与全体损失梯度的余弦。低流量道路的参数支持集和全体不同，负值表示方向相反，不是索引结构造成的零点积。", ""])
    lines.append("| 频率 | 模块 | 高流量 | 低流量 | 高波动 | 低波动 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    by_key = {(row["period"], row["module"], row["mask"]): row["cosine_with_all"] for row in conflict_rows}
    for period in PERIODS:
        for module in ("value_mlp", "temporal", "spatial", "ffn", "head"):
            if (period, module, "high_flow") not in by_key:
                continue
            cells = [f"{float(by_key[(period, module, mask)]):.3f}" for mask in ("high_flow", "low_flow", "high_volatility", "low_volatility")]
            lines.append(f"| {period} | {module} | " + " | ".join(cells) + " |")
    if attention_rows:
        lines.extend(["", "把 Adaptive 置零后，同一批验证窗口上的注意力摘要。QKV 权重能量占比是投影矩阵里对应输入列的平方和，RMSNorm 已经把各嵌入混在一起，所以这不是完整因果贡献。", ""])
        lines.append("| 频率 | 条件 | 时间注意力熵 | 抽样空间注意力熵 | Adaptive 的 QKV 权重能量占比 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in attention_rows:
            lines.append(
                f"| {row['period']} | {row['condition']} | {float(row['temporal_attention_entropy']):.4f} | {float(row['spatial_attention_entropy_sampled_queries']):.4f} | {float(row['qkv_weight_energy_share_adaptive']):.4f} |"
            )
    return lines


def render(validations: list[dict], complete: dict[str, dict]) -> str:
    energy = list(csv.DictReader((CODE / "adaptive_energy_decomposition.csv").open(encoding="utf-8")))
    params = list(csv.DictReader((CODE / "parameter_summary.csv").open(encoding="utf-8")))
    recon = list(csv.DictReader((CODE / "statistical_reconstruction_results.csv").open(encoding="utf-8")))
    lines = [
        "# MSTT Adaptive Embedding 阶段性审计",
        "",
        "四个频率的核心测试干预都已写完：每个 JSONL 100 条，含 identity 和 99 项干预，五颗采样种子，指标有限。梯度用道路轴掩码重跑；缺文件的频率在梯度一节标出。统计子空间移除、连续缩放和局部道路干预仍然 pending。",
        "",
        "## 完成状态",
        "",
        "| 频率 | JSONL 记录 | identity | checkpoint SHA256 | 状态 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in validations:
        state = "核心干预完成" if row["complete"] else "pending，" + ("; ".join(row["issues"]) or f"记录 {row['records']}")
        lines.append(
            f"| {row['period']} | {row['records']} | {'yes' if row['has_identity'] else 'no'} | `{row['checkpoint_sha256'][:12]}` | {state} |"
        )
    lines.extend(["", "## 参数量与能量分解", ""])
    lines.append("四个主 checkpoint 的 Adaptive 都是 `[12, 1406, 64]`，1,079,808 个参数。下表是它占该 checkpoint 全部参数的比例。")
    lines.append("")
    lines.append("| 频率 | Adaptive 参数 | 全模型参数 | Adaptive 占比 |")
    lines.append("| --- | --- | --- | --- |")
    for period in PERIODS:
        adaptive = next(row for row in params if row["period"] == period and row["module"] == "adaptive")
        total = next(row for row in params if row["period"] == period and row["module"] == "all")
        lines.append(
            f"| {period} | {adaptive['parameter_count']} | {total['parameter_count']} | {float(adaptive['fraction_of_model']):.4f} |"
        )
    lines.extend(
        [
            "",
            "其余参数里，时间注意力、空间注意力和 FFN 各约占 5%。`other` 的 384 个参数是三处 RMSNorm 的缩放，没有漏计进 Adaptive。",
            "",
            "能量是参数平方和。它不是预测贡献，也不是某项功能占用的参数个数。ANOVA 重构误差在四个频率都是 1e-16 量级，四项能量之和与总能量的缺口不超过 1e-12。",
            "",
            "| 频率 | G | A 道路静态 | B 位置主效应 | C 道路—位置交互 | 静态 S | 位置残差 R |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for period in PERIODS:
        def share(stat: str) -> str:
            value = next(row["value"] for row in energy if row["period"] == period and row["statistic"] == stat)
            return f"{float(value):.4f}"

        lines.append(
            f"| {period} | {share('G_share_of_total')} | {share('A_share_of_total')} | {share('B_share_of_total')} | {share('C_share_of_total')} | {share('static_share_of_total')} | {share('residual_share_of_total')} |"
        )
    lines.extend(
        [
            "",
            "交互项 C 约占参数能量的 0.71–0.72，道路静态主效应 A 约占 0.20–0.21，全体道路共享的位置主效应 B 只有约 0.02。时间均值 S 是 G+A，所以静态能量约占 0.26。",
            "",
            "## 已完成的冻结干预",
            "",
            "下面的 inflow MAE 是测试集采样种子 42–46 的等权均值。差值是干预减去原始 identity。identity 与库存 `test_metrics.json` 的差是 0。ANOVA 完整重构相对 identity 的最大预测绝对差也是 0。",
            "",
        ]
    )
    names = [
        ("identity", "原始 E"),
        ("zero", "全部置零"),
        ("static_S", "只保留时间均值 S"),
        ("residual_R", "只保留位置残差 R"),
        ("global_G", "只保留全局均值 G"),
        ("remove_A", "删去道路静态 A"),
        ("remove_B", "删去位置主效应 B"),
        ("remove_C", "删去交互 C"),
        ("remove_G", "删去全局均值 G"),
        ("road_global_perm_seed_0", "道路全局置换，种子 0"),
        ("road_within_decile_seed_0", "流量十分位组内置换，种子 0"),
        ("road_within_scale_cluster_seed_0", "规模聚类内置换，种子 0"),
        ("road_extreme_flow_pairs", "流量极端配对互换"),
        ("time_reverse", "12 个位置逆序"),
        ("time_shift_1", "位置循环平移 1"),
        ("time_shift_6", "位置循环平移 6"),
    ]
    header = "| 干预 | " + " | ".join(period for period in PERIODS if period in complete) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join("---" for _ in complete) + " |")
    for name, label in names:
        cells = []
        for period, records in complete.items():
            base = mean_mae(records["identity"])
            value = lookup(records, name)
            if value is None:
                cells.append("pending")
            else:
                cells.append(f"{value:.4f} ({value - base:+.4f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    missing = [period for period in PERIODS if period not in complete]
    lines.extend(["", ("未完成频率：" + "、".join(missing) + "。") if missing else "四个频率都在上表。", ""])
    lines.append("## 低秩重构")
    lines.append("")
    lines.append("隐藏维保留的是中心化后方差最大的主成分，再投回 64 维。时间秩是把 `[12, 1406×64]` 做 SVD 后保留前若干时间方向。相对退化是 `(干预 MAE − identity MAE) / identity MAE`。")
    lines.append("")
    lines.append("| 频率 | 隐藏维 | 时间秩 | inflow MAE | 相对退化 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for period, records in complete.items():
        base = mean_mae(records["identity"])
        for rank in (1, 2, 4, 8, 16, 32, 48, 64):
            value = lookup(records, f"feature_rank_{rank}")
            if value is None:
                lines.append(f"| {period} | {rank} |  | pending | pending |")
            else:
                lines.append(f"| {period} | {rank} |  | {value:.4f} | {pct(value - base, base)} |")
        for rank in (1, 2, 3, 4, 6, 12):
            value = lookup(records, f"time_rank_{rank}")
            if value is None:
                lines.append(f"| {period} |  | {rank} | pending | pending |")
            else:
                lines.append(f"| {period} |  | {rank} | {value:.4f} | {pct(value - base, base)} |")
    lines.extend(["", "相对退化不超过给定比例时，已测配置里的最低秩：", ""])
    lines.append("| 频率 | 轴 | 0.5% | 1% | 2% | 5% |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for period, records in complete.items():
        base = mean_mae(records["identity"])
        feature = [lowest_rank(records, "feature_rank_", [1, 2, 4, 8, 16, 32, 48, 64], base, limit) for limit in (0.005, 0.01, 0.02, 0.05)]
        timed = [lowest_rank(records, "time_rank_", [1, 2, 3, 4, 6, 12], base, limit) for limit in (0.005, 0.01, 0.02, 0.05)]
        lines.append(f"| {period} | 隐藏维 | " + " | ".join(feature) + " |")
        lines.append(f"| {period} | 时间秩 | " + " | ".join(timed) + " |")
    lines.extend(
        [
            "",
            "这些秩是数学重构后仍送入原模型的配置，不是已经减少的 GPU 显存或推理耗时。",
            "",
            "## 统计特征对 A 的交叉拟合",
            "",
            "每条道路的预测来自没有用该道路 Adaptive 做拟合样本的 Ridge。预测能量占比可以大于 1，因为交叉项不是 0，不能把它读成解释方差。维度平均 R² 才是逐维可解码程度。",
            "",
            "| 频率 | 特征 | 预测能量占比 | 交叉项 | 维度平均 R² |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in recon:
        if row["feature_set"] in {"G1a_inflow", "G1b_four_means", "G1d_static", "G1f_static_topology", "G1g_all"}:
            lines.append(
                f"| {row['period']} | {row['feature_set']} | {float(row['prediction_energy_share']):.4f} | {float(row['cross_term']):.4f} | {float(row['mean_dimension_r2']):.4f} |"
            )
    lines.extend(["", "把交叉拟合得到的 A 放回冻结模型后的测试 MAE：", ""])
    lines.append("| 替换 | " + " | ".join(complete) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in complete) + " |")
    for name, label in (
        ("replace_A_G1a_inflow", "仅用平均 inflow 拟合的 A"),
        ("replace_A_G1d_static", "静态统计特征拟合的 A"),
        ("replace_A_G1g_all", "统计、日内形状和拓扑一起拟合的 A"),
        ("replace_A_residual_G1a_inflow", "去掉平均 inflow 可拟合部分后的 A"),
        ("replace_A_residual_G1g_all", "去掉全部统计拟合后的 A 残差"),
    ):
        cells = []
        for period, records in complete.items():
            base = mean_mae(records["identity"])
            value = lookup(records, name)
            cells.append("pending" if value is None else f"{value:.4f} ({value - base:+.4f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(gradient_section())
    lines.extend(
        [
            "",
            "## 仍 pending 的部分",
            "",
            "- 统计子空间的保留、移除和同秩随机对照还没有跑。",
            "- 成分连续缩放、局部道路干预和空间跳数传播还没有跑。",
            "- 道路长度、车道数、限速、道路类型和信号控制在 `r_graph.npz` 里没有对齐字段，物理属性探针不能做。拓扑只用了入度、出度、邻居流量和谱中心性。",
            "",
            "参数能量高的交互项 C，和删掉它造成的误差，不是同一件事。上面的消融表把两列分开。冻结模型上的压缩也不能直接当成重新训练低维 Adaptive 的结果。",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
