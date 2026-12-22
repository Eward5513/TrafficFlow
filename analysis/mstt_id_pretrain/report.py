"""Summarize the eight identity-pretraining runs, their clusters, and frozen swaps."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

FREQUENCIES = ("30min", "1h", "2h", "day")
AXES = ("week", "road")
D_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the identity-pretraining report.")
    parser.add_argument("--ops", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    from experiment_archive import scratch
    audit = scratch("mstt_id_pretrain")
    audit.mkdir(parents=True, exist_ok=True)
    state = json.loads((ops / "state.json").read_text(encoding="utf-8")) if (ops / "state.json").is_file() else {"jobs": []}
    jobs = state.get("jobs") or []
    rows = [_job_row(ops, job) for job in jobs]
    _write_csv(audit / "summary.csv", rows)
    pairs = _cross_frequency_ari(ops, jobs)
    _write_csv(audit / "cross_frequency_ari.csv", pairs)
    baselines = _baseline_rows(rows)
    _write_csv(audit / "baseline_reference.csv", baselines)
    (audit / "REPORT.md").write_text(_report(rows, pairs, baselines, ops), encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(audit, "mstt_id_pretrain")
    print(f"[id-report] {audit / 'REPORT.md'}", flush=True)


def _job_row(ops: Path, job: dict) -> dict:
    run_dir = Path(job["run_directory"]) if job.get("run_directory") else None
    cluster_dir = ops / "clusters" / job["axis"] / job["frequency"]
    intervene_dir = ops / "interventions" / job["axis"] / job["frequency"]
    test = _test_metrics(run_dir) if run_dir else {}
    cluster = _json(cluster_dir / "manifest.json")
    validation = _validation_deltas(intervene_dir)
    audit_figures = Path(__file__).resolve().parent / "figures" / f"{job['axis']}_{job['frequency']}"
    figure_dir = cluster_dir / "figures"
    if figure_dir.is_dir():
        audit_figures.mkdir(parents=True, exist_ok=True)
        for path in figure_dir.glob("*.png"):
            shutil.copy2(path, audit_figures / path.name)
    return {
        "axis": job.get("axis"),
        "frequency": job.get("frequency"),
        "dataset_id": job.get("dataset_id"),
        "experiment_id": job.get("experiment_id"),
        "train_status": job.get("train_status") or job.get("status"),
        "failure_reason": job.get("failure_reason"),
        "cluster_status": job.get("cluster_status"),
        "intervene_status": job.get("intervene_status"),
        "run_id": job.get("run_id"),
        "run_directory": None if run_dir is None else run_dir.as_posix(),
        "gpu": job.get("gpu"),
        "pid": job.get("pid"),
        "test_inflow_mae_mean": test.get("mean"),
        "test_inflow_mae_std": test.get("std"),
        "test_inflow_by_seed": json.dumps(test.get("per_seed") or {}, ensure_ascii=False),
        "selected_k": cluster.get("k"),
        "mean_silhouette": cluster.get("mean_silhouette"),
        "mean_ari": cluster.get("mean_ari"),
        "min_size": cluster.get("min_size"),
        "max_size": cluster.get("max_size"),
        "selection_note": cluster.get("selection_note"),
        "cluster_dir": cluster_dir.as_posix(),
        "representative_path": (cluster_dir / "representatives.npy").as_posix(),
        "assignment_path": (cluster_dir / "assignments.csv").as_posix(),
        "validation_shuffle_delta_inflow_mae": validation.get("shuffle"),
        "validation_representative_delta_inflow_mae": validation.get("representative"),
        "validation_zero_delta_inflow_mae": validation.get("zero"),
        "validation_random_group_delta_inflow_mae": validation.get("random_group"),
        "test_representative_delta_inflow_mae": validation.get("test_representative"),
        "intervene_dir": intervene_dir.as_posix(),
    }


def _test_metrics(run_dir: Path) -> dict:
    path = run_dir / "test_sampling_metrics.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_seed = {str(seed): float(row["inflow_mae"]) for seed, row in payload.get("per_seed", {}).items()}
    values = np.asarray(list(per_seed.values()), dtype=np.float64)
    return {
        "mean": None if values.size == 0 else float(values.mean()),
        "std": None if values.size < 2 else float(values.std(ddof=1)),
        "per_seed": per_seed,
    }


def _validation_deltas(intervene_dir: Path) -> dict:
    path = intervene_dir / "validation_metrics.csv"
    if not path.is_file():
        return {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    found = {}
    for row in rows:
        if row["seed"] == "mean" and row["split"] == "validation":
            found[row["condition"]] = float(row["delta_inflow_mae"])
    test_path = intervene_dir / "test_metrics.csv"
    if test_path.is_file():
        for row in csv.DictReader(test_path.open(encoding="utf-8")):
            if row["seed"] == "mean" and row["condition"] == "representative":
                found["test_representative"] = float(row["delta_inflow_mae"])
    return found


def _cross_frequency_ari(ops: Path, jobs: list[dict]) -> list[dict]:
    from sklearn.metrics import adjusted_rand_score

    rows = []
    for axis in AXES:
        loaded = []
        for job in jobs:
            if job.get("axis") != axis:
                continue
            path = ops / "clusters" / axis / job["frequency"] / "assignments.npy"
            if path.is_file():
                loaded.append((job["frequency"], np.load(path)))
        for index, (left_name, left) in enumerate(loaded):
            for right_name, right in loaded[index + 1:]:
                if left.shape != right.shape:
                    value = None
                else:
                    value = float(adjusted_rand_score(left, right))
                rows.append({"axis": axis, "left": left_name, "right": right_name, "ari": value, "aligned_by": "week_slot" if axis == "week" else "edge_id"})
    return rows


from data_root import training_glob


def _baseline_rows(rows: list[dict]) -> list[dict]:
    from data_root import data_root

    root = data_root() / "xuancheng26/training_results_3s/datasets"
    output = []
    by_key = {(row["axis"], row["frequency"]): row for row in rows}
    for frequency in FREQUENCIES:
        dataset = f"variable_{frequency}_p5_p15"
        matches = [
            path for path in (leaf / "test_sampling_metrics.json" for leaf in training_glob(root, f"{dataset}/physical_*/MSTT/*/*/{D_EXPERIMENT}/seed_42/*") if (leaf / "test_sampling_metrics.json").is_file())
            if "_smoke" not in path.parts and (path.parent / "run_metadata.json").is_file()
            and json.loads((path.parent / "run_metadata.json").read_text(encoding="utf-8")).get("status") == "completed"
        ]
        chosen = sorted(matches)[-1] if matches else None
        baseline = _test_metrics(chosen.parent) if chosen is not None else {}
        week = by_key.get(("week", frequency), {})
        road = by_key.get(("road", frequency), {})
        output.append({
            "frequency": frequency,
            "dataset_id": dataset,
            "d_run_directory": None if chosen is None else chosen.parent.as_posix(),
            "d_test_inflow_mae": baseline.get("mean"),
            "week_test_inflow_mae": week.get("test_inflow_mae_mean"),
            "road_test_inflow_mae": road.get("test_inflow_mae_mean"),
            "week_minus_road": _subtract(week.get("test_inflow_mae_mean"), road.get("test_inflow_mae_mean")),
            "week_minus_d": _subtract(week.get("test_inflow_mae_mean"), baseline.get("mean")),
            "road_minus_d": _subtract(road.get("test_inflow_mae_mean"), baseline.get("mean")),
            "note": "D has a wider backbone and several identity channels; the difference is an overall reference, not an ablation of one table",
        })
    return output


def _report(rows: list[dict], pairs: list[dict], baselines: list[dict], ops: Path) -> str:
    lines = [
        "# MSTT 单轴身份预训练",
        "",
        "时间轴和道路轴分开训练。每个模型只有一张 16 维身份表，主干是 Value32 拼接后的 48 维单层 TSF。",
        "聚类只使用这张表的原始向量。验证集上的替换误差不参与选 K，测试集不参与选 K、选代表或选 checkpoint。",
        "",
        "## 重建结果",
        "",
        "| 频率 | 轴 | 测试 inflow MAE | K | silhouette | 类内 ARI | 类大小 | 置乱 ΔMAE | 代表 ΔMAE |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {frequency} | {axis} | {test} | {k} | {sil} | {ari} | {sizes} | {shuffle} | {rep} |".format(
                frequency=row["frequency"],
                axis="时间" if row["axis"] == "week" else "道路",
                test=_num(row["test_inflow_mae_mean"]),
                k=_num(row["selected_k"], 0),
                sil=_num(row["mean_silhouette"]),
                ari=_num(row["mean_ari"]),
                sizes=f"{row['min_size']}–{row['max_size']}" if row.get("min_size") is not None else "",
                shuffle=_num(row["validation_shuffle_delta_inflow_mae"]),
                rep=_num(row["validation_representative_delta_inflow_mae"]),
            )
        )
    lines.extend(["", "## 和历史 Adaptive32 的整体参照", ""])
    lines.append("| 频率 | 时间 | 道路 | D | 时间−道路 | 时间−D | 道路−D |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in baselines:
        lines.append(
            f"| {row['frequency']} | {_num(row['week_test_inflow_mae'])} | {_num(row['road_test_inflow_mae'])} | "
            f"{_num(row['d_test_inflow_mae'])} | {_num(row['week_minus_road'])} | {_num(row['week_minus_d'])} | {_num(row['road_minus_d'])} |"
        )
    lines.extend(["", "D 的主干宽度和身份通道都与这次的单轴模型不同，差值只说明整体重建水平。", ""])
    failed = [row for row in rows if row.get("train_status") == "failed"]
    if failed:
        lines.extend([
            "## 没有完成的运行",
            "",
            "四组道路训练都在第 0 个 epoch 结束时退出，退出码 1。"
            "道路表的查表计数是 1406 行，预先写入的 `history_hits` 仍是 2016 个 week slot，epoch 对账无法广播。"
            "首个 batch 的损失有限，1406 行全部命中。"
            "没有被接受的完整 checkpoint，聚类和冻结替换因此没有启动。"
            "上表里的空单元格是这四次失败，不是还在排队。",
            "",
        ])
    lines.extend(["## 类别在说什么", ""])
    for row in rows:
        manifest = _json(Path(row["cluster_dir"]) / "manifest.json")
        classes = ((manifest.get("semantics") or {}).get("classes") or []) if manifest else []
        title = "时间" if row["axis"] == "week" else "道路"
        lines.append(f"### {row['frequency']} {title}")
        lines.append("")
        if not classes:
            if row.get("train_status") == "failed":
                reason = row.get("failure_reason") or "没有完整运行"
                lines.append(f"训练失败（{reason}），没有冻结的聚类结果。")
            else:
                lines.append("这一组还没有冻结的聚类结果。")
            lines.append("")
            continue
        note = manifest.get("selection_note") or ""
        lines.append(f"规则选出的 K={manifest.get('k')}。{note}")
        lines.append("")
        for item in classes:
            lines.append(f"- 类 {item['class_id']}，{item['size']} 个成员。{_describe(row['axis'], item)}")
        geometry = (manifest.get("semantics") or {}).get("geometry") or {}
        trained = (geometry.get("trained") or {}).get("effective_rank")
        initial = (geometry.get("init") or {}).get("effective_rank")
        if trained is not None:
            lines.append("")
            lines.append(f"中心化后的有效秩：训练表 {trained:.2f}，初始化 {initial:.2f}。")
        adjacent = geometry.get("adjacent_distance") or {}
        if adjacent:
            lines.append(
                f"相邻 5 分钟片的平均距离是 {adjacent.get('real_mean'):.4f}，"
                f"打乱周内槽后是 {adjacent.get('shuffled_mean'):.4f}。"
            )
        lines.append("")
    if pairs:
        lines.extend(["## 不同频率的类别是否对齐", ""])
        lines.append("比较的是同一 week_slot 或同一 edge_id 上的类别分配，用 ARI，不比较类编号，也不比较两套 16 维坐标。")
        lines.append("")
        for row in pairs:
            lines.append(f"- {row['axis']} {row['left']} 对 {row['right']}：ARI {_num(row['ari'])}")
        lines.append("")
    lines.extend(["## 三个问题", ""])
    lines.extend(_answers(rows))
    lines.extend(["", "## 产物", ""])
    lines.append(f"- 调度状态：`{ops / 'state.json'}`")
    lines.append(f"- 汇总表：`{(Path(__file__).resolve().parent / 'summary.csv').as_posix()}`")
    for row in rows:
        if row.get("run_directory"):
            lines.append(f"- {row['axis']} {row['frequency']} 训练目录：`{row['run_directory']}`")
        if row.get("cluster_status") == "completed":
            lines.append(f"- {row['axis']} {row['frequency']} 映射：`{row['assignment_path']}`")
            lines.append(f"- {row['axis']} {row['frequency']} 代表：`{row['representative_path']}`")
    lines.append("")
    return "\n".join(lines)


def _describe(axis: str, item: dict) -> str:
    if axis == "week":
        bits = [
            f"周末槽比例 {_num(item.get('weekend_fraction'))}",
            f"早高峰比例 {_num(item.get('morning_fraction'))}",
            f"晚高峰比例 {_num(item.get('evening_fraction'))}",
            f"全网流入相对水平 {_num(item.get('inflow_ratio_to_global'))}",
        ]
        if item.get("weekend_fraction", 0) >= 0.6:
            bits.append("成员大多落在周末")
        elif item.get("weekend_fraction", 1) <= 0.15:
            bits.append("成员大多落在工作日")
        ratio = item.get("inflow_ratio_to_global")
        if ratio is not None and ratio >= 1.2 and item.get("morning_fraction", 0) >= 0.2:
            bits.append("同时偏向早高峰且流量高于平均")
        elif ratio is not None and ratio <= 0.8:
            bits.append("对应的全网流入低于平均")
        return "，".join(bits) + f"。代表是周内槽 {item.get('representative_week_slot')}。"
    ratio = item.get("inflow_ratio_to_global")
    bits = [
        f"流量水平相对全路 {_num(ratio)}",
        f"成员间流量标准差 {_num(item.get('std_inflow'))}",
        f"早高峰/午间形状比 {_num(item.get('morning_over_midday'))}",
        f"晚高峰/午间形状比 {_num(item.get('evening_over_midday'))}",
        f"零流量成员比例 {_num(item.get('zero_flow_fraction'))}",
    ]
    if item.get("zero_flow_fraction", 0) >= 0.5:
        bits.append("这一类主要是训练日目标流量接近零的道路，形状比因为分母为零没有进入平均")
    elif ratio is not None and ratio >= 1.5:
        bits.append("流量规模明显高于全路，形状比单独描述日内起伏")
    elif ratio is not None and ratio <= 0.6:
        bits.append("流量规模低于全路")
    if item.get("anomalous"):
        bits.append("按类大小或零流量比例看，这是需要单独查看的类")
    return "，".join(bits) + f"。代表道路 `{item.get('representative_edge_id')}`。"


def _answers(rows: list[dict]) -> list[str]:
    done = [row for row in rows if row.get("validation_shuffle_delta_inflow_mae") is not None]
    if not done:
        return ["训练、聚类或冻结推理尚未完成，三个问题还不能用验证替换结果回答。"]
    shuffle = [row["validation_shuffle_delta_inflow_mae"] for row in done]
    representative = [row["validation_representative_delta_inflow_mae"] for row in done]
    lines = []
    lines.append(
        "模型是否使用身份：验证集上把身份行打乱后，inflow MAE 的变化（干预减原表）为 "
        + "，".join(f"{row['axis']} {row['frequency']} {_num(row['validation_shuffle_delta_inflow_mae'])}" for row in done)
        + "。变化接近零说明这次置乱几乎不损害重建；变化明显为正说明模型用到了原来的身份行。"
    )
    lines.append(
        "时间类和道路类分别对应什么：上表按训练日真值描述了周末/高峰占比、流量水平和归一化日内形状。"
        "流量规模与曲线形状分开列出；道路类里均值为零的成员不参与形状平均。"
    )
    lines.append(
        "每类一个真实成员能否保住重建：代表替换的验证 inflow MAE 变化为 "
        + "，".join(f"{row['axis']} {row['frequency']} {_num(row['validation_representative_delta_inflow_mae'])}" for row in done)
        + "。这个数小，说明该类用一个固定向量仍接近原表；这个数大，说明压缩掉了重建所依赖的差异。"
        "随机分组的同尺寸压缩在汇总表的 random_group 列，用来对照类结构本身是否有用。"
    )
    lines.append(
        f"置乱变化的范围是 {_num(min(shuffle))} 到 {_num(max(shuffle))}；"
        f"代表替换的范围是 {_num(min(representative))} 到 {_num(max(representative))}。"
    )
    return lines


def _json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _subtract(left, right):
    if left is None or right is None:
        return None
    return float(left) - float(right)


def _num(value, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return ""
    if digits == 0:
        return str(int(round(number)))
    return f"{number:.{digits}f}"


if __name__ == "__main__":
    main()
