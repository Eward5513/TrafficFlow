"""Merge the audit shards and write the Chinese report plus light CSVs (single writer, runs after every task finished).

Merging rules
* A shard is (frequency, group, split, sampling seed). Coverage is checked first: five seeds, one checkpoint hash, the same
  natural days in manifest order, the same sample denominators in every variant and seed, unique keys. Problems are written
  to the manifest and shown in the report; they do not silently drop data.
* MAE / RMSE / WAPE / bias are recomputed from the sums of absolute error, squared error, signed error, label magnitude and
  sample counts of each seed, then the five sampling seeds are averaged. The five seeds are one trained model evaluated on
  five observation draws, not five independent trainings; they are kept individually in ``paired_seed_metrics.csv``.
* Differences are variant minus reference, absolute and relative to the reference (percent). Positive = worse.
Numbers come only from the run artifacts and the shards; anything missing is listed in the last section with its reason.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from analysis.mstt_road_tod32_nid32 import common as C
from analysis.mstt_road_tod32_nid32.replay import VARIANTS, seed_metrics

STATES = C.STATE_NAMES
METRIC_KEYS = ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae")
METRIC_ZH = {"inflow_mae": "inflow", "outflow_mae": "outflow", "accumulation_start_mae": "acc_start",
             "accumulation_end_mae": "acc_end", "mae": "四状态均值"}
FREQ_ZH = {"30min": "30min", "1h": "1h", "2h": "2h", "day": "day"}
GROUP_NAME = {"A": "A: RoadTOD32", "B": "B: NID32+零32", "D": "D: adaptive32(relative_position)",
              "RDT": "三因素: RoadDowTod32", "NID16": "NID16(独立, 见匹配状态)"}
PROBLEMS: list[str] = []
MISSING: list[str] = []


def num(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return f"{float(value):.{digits}f}"


def signed(value, digits: int = 4) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{float(value):+.{digits}f}"


def pct(delta, reference, digits: int = 2) -> str:
    if delta is None or reference in (None, 0) or not np.isfinite(delta):
        return "—"
    return f"{100.0 * float(delta) / float(reference):+.{digits}f}%"


def md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join("" if cell is None else str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


# ------------------------------------------------------------------ training artifacts
def load_run(freq: str, group: str):
    try:
        if group == "NID16":
            comp = C.read_json(C.AUDIT_DATA / "static_b" / freq / "nid16_comparability.json")
            row = comp.get("exact_nid16_control") or (comp.get("closest") or [None])[0]
            if row is None:
                return None
            return Path(row["run_dir"])
        return C.group_run(freq, group)
    except SystemExit as exc:
        MISSING.append(f"{group} {freq}: {exc}")
        return None


def run_record(freq: str, group: str) -> dict | None:
    run = load_run(freq, group)
    if run is None:
        return None
    comparison = C.read_json(run / "checkpoint_comparison.json")
    meta = C.read_json(run / "run_metadata.json")
    history = C.read_json(run / "training_history.json") if (run / "training_history.json").is_file() else []
    config = C.read_json(run / "resolved_config.json")
    if not comparison or not history:
        MISSING.append(f"{group} {freq}: {run} has no checkpoint_comparison/training_history")
        return None
    return {"group": group, "freq": freq, "run": run, "comparison": comparison, "meta": meta, "history": history,
            "config": config}


def test_metrics(record: dict, which: str) -> dict:
    return record["comparison"][which]["test"]["mean"]


def per_seed_test(record: dict, which: str, key: str = "inflow_mae") -> list[float]:
    per_seed = record["comparison"][which]["test"]["per_seed"]
    return [float(per_seed[str(seed)][key]) for seed in C.SEEDS]


def run_summary(record: dict) -> dict:
    comparison, history, meta = record["comparison"], record["history"], record["meta"]
    best = comparison["best_by_inflow"]
    best_row = history[int(best["epoch_index"])]
    last = history[-1]
    seconds = [float(row["epoch_total_seconds"]) for row in history if row.get("epoch_total_seconds") is not None]
    return {
        "group": record["group"], "frequency": record["freq"], "run_id": record["run"].name, "run_dir": record["run"].as_posix(),
        "experiment_id": record["config"].get("experiment_id"),
        "best_epoch_no_by_inflow": best["epoch_no"], "best_epoch_no_by_loss": comparison["best_by_loss"]["epoch_no"],
        "last_epoch_no": int(last["epoch"]) + 1, "epochs_in_history": len(history),
        "val_inflow_mae_best": best["validation_inflow_mae"], "val_inflow_mae_last": last.get("val_inflow_mae"),
        "train_inflow_mae_online_at_best": best_row.get("train_inflow_mae_online"),
        "train_inflow_mae_online_last": last.get("train_inflow_mae_online"),
        "train_loss_at_best": best_row.get("train_loss"), "train_loss_last": last.get("train_loss"),
        "test_inflow_mae_inflow_best": comparison["best_by_inflow"]["test"]["mean"]["inflow_mae"],
        "test_inflow_mae_loss_best": comparison["best_by_loss"]["test"]["mean"]["inflow_mae"],
        "same_epoch": comparison.get("same_epoch"),
        "parameter_count": meta.get("parameter_count"), "trainable_parameter_count": meta.get("trainable_parameter_count"),
        "mean_epoch_seconds": float(np.mean(seconds)) if seconds else None,
        "train_wall_hours": (meta.get("train_wall_time_sec") or 0) / 3600.0,
        "peak_gpu_memory_allocated_mb": meta.get("peak_gpu_memory_allocated_mb"),
        "early_stopped": meta.get("early_stopped"), "gpu_name": meta.get("gpu_name"),
    }


# ------------------------------------------------------------------ shards
def load_shards(group: str, freq: str, split: str) -> dict[int, dict]:
    base = C.AUDIT_DATA / "replay" / group / freq / split
    found = {}
    for seed in C.SEEDS:
        payload = C.read_json(base / f"seed_{seed}" / "shard.json")
        if payload.get("status") == "complete":
            found[seed] = payload
    return found


def check_shards(group: str, freq: str, split: str, shards: dict[int, dict]) -> bool:
    tag = f"{group} {freq} {split}"
    ok = True
    if sorted(shards) != list(C.SEEDS):
        PROBLEMS.append(f"{tag}: seeds present {sorted(shards)} (need {list(C.SEEDS)})")
        return False
    first = shards[C.SEEDS[0]]
    expected = set(VARIANTS[group][split])
    for seed, shard in shards.items():
        if shard["checkpoint_sha256"] != first["checkpoint_sha256"]:
            PROBLEMS.append(f"{tag}: checkpoint hash differs at seed {seed}")
            ok = False
        if shard["dates"] != first["dates"] or len(set(shard["dates"])) != len(shard["dates"]):
            PROBLEMS.append(f"{tag}: natural days differ or repeat at seed {seed}")
            ok = False
        if set(shard["variants"]) != expected:
            PROBLEMS.append(f"{tag}: variants {sorted(shard['variants'])} != {sorted(expected)} at seed {seed}")
            ok = False
        denominators = {np.asarray(v["result"]["per_date"]["n"]).sum() for v in shard["variants"].values()}
        windows = {v["result"]["windows"] for v in shard["variants"].values()}
        if len(denominators) != 1 or len(windows) != 1:
            PROBLEMS.append(f"{tag}: variants disagree on denominators at seed {seed}")
            ok = False
        if sum(first["variants"]["original"]["result"]["per_date"]["windows"]) != first["variants"]["original"]["result"]["windows"]:
            PROBLEMS.append(f"{tag}: per-day windows do not add up at seed {seed}")
            ok = False
    denominators = {float(np.asarray(s["variants"]["original"]["result"]["per_date"]["n"]).sum()) for s in shards.values()}
    if len(denominators) != 1:
        PROBLEMS.append(f"{tag}: sample denominators differ across seeds {sorted(denominators)}")
        ok = False
    return ok


def per_seed_metrics(shards: dict[int, dict], variant: str) -> list[dict]:
    return [seed_metrics(shards[seed]["variants"][variant]["result"]) for seed in C.SEEDS]


def mean_over_seeds(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows]))


def bucket_rows(shards: dict[int, dict], variant: str, name: str) -> list[dict]:
    """Per label: n, MAE, bias, RMSE, WAPE per seed from the stored sums; seed means."""
    labels = shards[C.SEEDS[0]]["variants"][variant]["result"]["buckets"][name]["labels"]
    sums = np.stack([np.asarray(shards[s]["variants"][variant]["result"]["buckets"][name]["sums"]) for s in C.SEEDS])  # [S,K,5]
    out = []
    for index, label in enumerate(labels):
        n, absolute, square, bias, truth = (sums[:, index, column] for column in range(5))
        safe = np.maximum(n, 1)
        out.append({"label": label, "n_mean": float(n.mean()), "n_min": float(n.min()), "n_max": float(n.max()),
                    "mae_by_seed": (absolute / safe).tolist(), "mae": float((absolute / safe).mean()),
                    "bias": float((bias / safe).mean()), "rmse": float(np.sqrt(square / safe).mean()),
                    "wape": float(np.where(truth > 0, absolute / np.maximum(truth, 1e-30) * 100, np.nan).mean())})
    return out


def date_rows(shards: dict[int, dict], variant: str) -> list[dict]:
    first = shards[C.SEEDS[0]]
    arrays = [shards[s]["variants"][variant]["result"]["per_date"] for s in C.SEEDS]
    rows = []
    for index, date in enumerate(first["dates"]):
        n = np.asarray([a["n"][index] for a in arrays])
        absolute = np.stack([np.asarray(a["abs"][index]) for a in arrays])
        rows.append({"date": date, "weekday": first["weekdays"][index], "weekend": int(first["weekdays"][index] >= 5),
                     "windows": arrays[0]["windows"][index],
                     "inflow_mae": float((absolute[:, 0] / n).mean()), "mae": float((absolute.sum(axis=1) / (4 * n)).mean())})
    return rows


def weekday_split(rows: list[dict]) -> dict:
    out = {}
    for label, flag in (("weekday", 0), ("weekend", 1)):
        chosen = [r for r in rows if r["weekend"] == flag]
        out[label] = {"days": len(chosen), "inflow_mae": float(np.mean([r["inflow_mae"] for r in chosen])) if chosen else None,
                      "mae": float(np.mean([r["mae"] for r in chosen])) if chosen else None}
    return out


def road_mae(shard_set: dict[int, dict], group: str, freq: str, split: str, variant: str) -> np.ndarray:
    values = []
    for seed in C.SEEDS:
        with np.load(C.AUDIT_DATA / "replay" / group / freq / split / f"seed_{seed}" / "per_road.npz") as payload:
            windows = float(payload[f"{variant}.windows"][0])
            values.append(payload[f"{variant}.road_abs"] / windows)
    return np.mean(values, axis=0)


def decile_change(freq: str, split: str, reference: tuple[str, str], other: tuple[str, str], mean_inflow: np.ndarray,
                  windows: float) -> list[dict]:
    ref = road_mae(None, reference[0], freq, split, reference[1])
    new = road_mae(None, other[0], freq, split, other[1])
    decile = C.rank_buckets(mean_inflow, 10)
    rows = []
    for index in range(10):
        mask = decile == index
        rows.append({"decile": index + 1, "roads": int(mask.sum()), "labels_per_seed": int(mask.sum() * windows),
                     "train_mean_inflow_lo": float(mean_inflow[mask].min()), "train_mean_inflow_hi": float(mean_inflow[mask].max()),
                     "reference_mae": float(ref[mask].mean()), "variant_mae": float(new[mask].mean()),
                     "delta": float((new[mask] - ref[mask]).mean()),
                     "roads_improved": int((new[mask] < ref[mask]).sum()), "roads_worse": int((new[mask] > ref[mask]).sum())})
    return rows


# ------------------------------------------------------------------ sections
def main_tables(records, lines, paired_rows, seed_rows) -> None:
    """Same-frequency comparison rows. The main checkpoint is the best mean validation inflow MAE."""
    for which, title in (("best_by_inflow", "主 checkpoint（验证集 inflow MAE 五种子均值最优）"),
                         ("best_by_loss", "副 checkpoint（验证集 objective loss 最优，单独列出）")):
        lines += [f"### {title}", ""]
        for table, reference_groups in (("A", ("D", "RDT")), ("B", ("NID16", "D"))):
            lines += [f"**{'A 组 RoadTOD32' if table == 'A' else 'B 组 独立 NID32'}**（test，五种子均值；括号内为相对参考的百分比）", ""]
            rows = []
            for freq, _ in C.FREQUENCIES:
                focus = records.get((freq, table))
                refs = [records.get((freq, g)) for g in reference_groups]
                if focus is None or any(r is None for r in refs):
                    rows.append([freq, "缺少 run", "", "", "", "", ""])
                    continue
                entries = [(reference_groups[i], refs[i]) for i in range(2)] + [(table, focus)]
                if table == "A":
                    ordered = [("D", records[(freq, "D")]), ("RDT", records[(freq, "RDT")]), ("A", focus)]
                else:
                    ordered = [("NID16", records[(freq, "NID16")]), ("B", focus), ("D", records[(freq, "D")])]
                values = {name: test_metrics(rec, which) for name, rec in ordered}
                seeds = {name: {key: per_seed_test(rec, which, key) for key in METRIC_KEYS} for name, rec in ordered}
                status = "—"
                if table == "B":
                    comp = C.read_json(C.AUDIT_DATA / "static_b" / freq / "nid16_comparability.json")
                    status = comp.get("match_status", "未知")
                for name, rec in ordered:
                    label = GROUP_NAME[name] + (f"（匹配状态：{status}）" if name == "NID16" else "")
                    rows.append([freq, label] + [num(values[name][key]) for key in METRIC_KEYS])
                    paired_rows.append({"table": table, "checkpoint": which, "frequency": freq, "row": name,
                                        "run_id": rec["run"].name, **{key: values[name][key] for key in METRIC_KEYS}})
                    seed_rows.append({"table": table, "checkpoint": which, "frequency": freq, "row": name,
                                      **{f"{key}_seed{seed}": seeds[name][key][i] for key in METRIC_KEYS
                                         for i, seed in enumerate(C.SEEDS)}})
                focus_name = table
                pairs = [("A", "D"), ("A", "RDT")] if table == "A" else [("B", "NID16"), ("B", "D")]
                for new, old in pairs:
                    delta = {key: values[new][key] - values[old][key] for key in METRIC_KEYS}
                    unidentified = table == "B" and old == "NID16" and status != "exact"
                    cells = []
                    for key in METRIC_KEYS:
                        if unidentified:
                            cells.append("未识别")
                        else:
                            cells.append(f"{signed(delta[key])} ({pct(delta[key], values[old][key])})")
                    rows.append([freq, f"**{new} − {old}**" + ("（混杂，未识别 NID 变宽的独立增益）" if unidentified else "")] + cells)
                    paired_rows.append({"table": table, "checkpoint": which, "frequency": freq, "row": f"{new}-{old}",
                                        "status": "not_identified" if unidentified else "ok",
                                        **{f"delta_{key}": delta[key] for key in METRIC_KEYS},
                                        **{f"delta_pct_{key}": 100.0 * delta[key] / values[old][key] for key in METRIC_KEYS}})
                    seed_rows.append({"table": table, "checkpoint": which, "frequency": freq, "row": f"{new}-{old}",
                                      **{f"{key}_seed{seed}": seeds[new][key][i] - seeds[old][key][i] for key in METRIC_KEYS
                                         for i, seed in enumerate(C.SEEDS)}})
            lines += md_table(["频率", "行"] + [METRIC_ZH[key] + " MAE" for key in METRIC_KEYS], rows)
    lines += ["五个 sampling seed 是同一个训练模型在五组观测抽样上的评估，不是五次独立训练；逐种子数值在 `paired_seed_metrics.csv`。", ""]


def q1_section(records, lines, summary_rows, curve_rows, date_out) -> None:
    lines += ["## 1. A 组泛化恢复：A vs D vs 三因素", "",
              "A 同时改变了：槽位表由 `[12,N,32]`（relative_position）换成 `[288,N,32]`（road×TOD，跨日期、跨星期共享）；"
              "去掉了 DOW 通道（三因素有 DOW）；NID16/TOD16 用独立 16 维表。因此 A−D、A−三因素 不能归因到单一因素。", ""]
    rows = []
    for freq, _ in C.FREQUENCIES:
        for group in ("D", "RDT", "A"):
            rec = records.get((freq, group))
            if rec is None:
                continue
            s = run_summary(rec)
            summary_rows.append(s)
            for entry in rec["history"]:
                curve_rows.append({"frequency": freq, "group": group, "epoch_no": int(entry["epoch"]) + 1,
                                   **{key: entry.get(key) for key in ("train_loss", "train_inflow_mae_online", "val_inflow_mae",
                                                                       "val_mae", "learning_rate", "epoch_total_seconds")}})
            rows.append([freq, GROUP_NAME[group], s["best_epoch_no_by_inflow"], s["best_epoch_no_by_loss"], s["last_epoch_no"],
                         num(s["val_inflow_mae_best"]), num(s["val_inflow_mae_last"]), num(s["train_inflow_mae_online_at_best"]),
                         num(s["test_inflow_mae_inflow_best"]), num(s["test_inflow_mae_loss_best"]),
                         num(s["parameter_count"]), num(s["mean_epoch_seconds"], 1), num(s["train_wall_hours"], 2)])
    lines += md_table(["频率", "模型", "best epoch(inflow)", "best epoch(loss)", "last epoch", "val inflow best", "val inflow last",
                       "train inflow(在线,best epoch)", "test inflow(主)", "test inflow(副)", "参数量", "秒/epoch", "训练小时"], rows)
    lines += ["训练/验证曲线逐 epoch 在 `curves.csv`。", ""]
    # support
    lines += ["### 训练支持（去重后的独立日期）", ""]
    rows = []
    for freq, _ in C.FREQUENCIES:
        rec = records.get((freq, "A"))
        if rec is None:
            continue
        summary = C.read_json(rec["run"] / "monitoring/road_tod/support_summary.json")
        units = summary.get("units", {})
        rows.append([freq, summary.get("train_days"), units.get("windows_per_epoch"), units.get("window_history_tokens_per_epoch"),
                     units.get("distinct_date_slot_slices_after_dedup"), num(units.get("window_hits_per_distinct_date_slot"), 2),
                     units.get("independent_dates_per_slot_history_min"), num(units.get("independent_dates_per_slot_history_median"), 1),
                     units.get("independent_dates_per_slot_history_max"), json.dumps(units.get("weekday_dates"))])
        rdt = records.get((freq, "RDT"))
        if rdt is not None:
            other = C.read_json(rdt["run"] / "monitoring/road_dow_tod/support_summary.json")
            lines_extra = {k: v for k, v in other.items() if isinstance(v, (int, float)) and
                           any(t in k for t in ("rows", "hits", "dates"))}
            rows.append([f"{freq} (三因素)", other.get("train_days"), "", "", "", "", lines_extra.get("history_hits_min"), "",
                         lines_extra.get("history_hits_max"), f"低支持行 {lines_extra.get('low_history_rows')} / {lines_extra.get('identity_rows')}"])
    lines += md_table(["频率", "训练日", "窗口/epoch", "历史 token/epoch", "去重 date×slot 切片", "窗口重复命中/切片",
                       "每槽独立日期 min", "median", "max", "按星期的训练日数 / 备注"], rows)
    lines += ["一个槽位行被所有训练星期共享；epoch 数与重叠窗口不会提高独立日期数。", ""]
    # per-date
    lines += ["### 验证/测试按自然日误差（inflow MAE，五种子均值；工作日/周末覆盖）", ""]
    rows = []
    for freq, _ in C.FREQUENCIES:
        for split in ("validation", "test"):
            for group in ("D", "RDT", "A"):
                shards = load_shards(group, freq, split)
                if not check_shards(group, freq, split, shards):
                    MISSING.append(f"per-date {group} {freq} {split}: shards incomplete")
                    continue
                dates = date_rows(shards, "original")
                split_stats = weekday_split(dates)
                for row in dates:
                    date_out.append({"frequency": freq, "group": group, "split": split, **row})
                rows.append([freq, split, GROUP_NAME[group], split_stats["weekday"]["days"], num(split_stats["weekday"]["inflow_mae"]),
                             split_stats["weekend"]["days"], num(split_stats["weekend"]["inflow_mae"])])
    lines += md_table(["频率", "split", "模型", "工作日天数", "工作日 inflow MAE", "周末天数", "周末 inflow MAE"], rows)


def anova_section(lines, ratio_rows, smooth_rows) -> None:
    lines += ["## 2. A 组静态分解（E0 / E / E−E0）", "",
              "两路 ANOVA：`M=mean_{s,n}E`，`R[n]=mean_s E−M`，`T[s]=mean_n E−M`，`I[n,s]=E−M−R[n]−T[s]`。"
              "能量为平方 Frobenius 范数；总能量=SN‖M‖²+S‖R‖²+N‖T‖²+‖I‖²，中心化能量去掉均值项。"
              "有效秩=exp(−Σp log p)，p=σ²/Σσ²（道路×(槽位·32) 的中心化矩阵）。相邻槽距离为每条道路相邻槽 L2 距离的均值，"
              "与固定种子(42)打乱槽顺序 100 次的均值相比；比值<1 表示曲线比随机顺序更平滑。参数能量与预测依赖度分开度量（后者见第 3 节）。", ""]
    for freq, _ in C.FREQUENCIES:
        data = C.read_json(C.AUDIT_DATA / "static_a" / freq / "anova.json")
        if not data:
            MISSING.append(f"static_a {freq}: missing")
            continue
        lines += [f"### {freq}", ""]
        rows = []
        for name in ("E0", "E", "E_minus_E0"):
            block = data["tables"][name]
            en = block["energies"]
            spec = block["spectra"]["road_curve_matrix[N, S*W] (centered)"]
            adjacent = block["adjacent_slot_distance"]
            rows.append([name, num(en["rms"], 5), num(en["share_of_total"]["mean"], 4), num(en["share_of_total"]["road"], 4),
                         num(en["share_of_total"]["slot"], 4), num(en["share_of_total"]["interaction"], 4),
                         num(en["share_of_centered"]["road"], 4), num(en["share_of_centered"]["slot"], 4),
                         num(en["share_of_centered"]["interaction"], 4), f"{en['reconstruction_max_abs_error']:.1e}",
                         num(spec.get("effective_rank"), 2), spec.get("rank90"),
                         num(adjacent["all_roads"]["median_ratio"], 3),
                         " / ".join(num(adjacent["by_flow_tercile"][k]["median_ratio"], 3) for k in ("low", "mid", "high"))])
            ratio_rows.append({"frequency": freq, "table": name, **{f"share_total_{k}": v for k, v in en["share_of_total"].items()},
                               **{f"share_centered_{k}": v for k, v in en["share_of_centered"].items()},
                               "reconstruction_max_abs_error": en["reconstruction_max_abs_error"],
                               "reconstruction_relative_frobenius": en["reconstruction_relative_frobenius"],
                               "rms": en["rms"], "effective_rank_road_curve": spec.get("effective_rank"),
                               "rank90": spec.get("rank90"), "rank99": spec.get("rank99"),
                               "adjacent_ratio_median": adjacent["all_roads"]["median_ratio"],
                               "interaction_adjacent_ratio_median": block["interaction_adjacent_slot_distance"]["all_roads"]["median_ratio"]})
            for label, row in adjacent["selected_roads"].items():
                smooth_rows.append({"frequency": freq, "table": name, "quantile_road": label, **row,
                                    "train_mean_inflow": data["quantile_roads"][label]["train_mean_inflow"]})
        lines += md_table(["表", "RMS", "均值/总", "道路/总", "槽位/总", "交互/总", "道路/中心", "槽位/中心", "交互/中心", "重构最大误差",
                           "有效秩", "rank90", "相邻槽比(全部)", "相邻槽比(低/中/高流量)"], rows)
        lines += [f"相对位移 ‖E−E0‖/‖E0‖ = {num(data['relative_displacement_norm'], 4)}；E0 来源：{data['init_source']}。", ""]


def replay_tables(group: str, freq: str, lines, metric_rows, bucket_out) -> dict | None:
    out = {}
    for split in ("validation", "test"):
        shards = load_shards(group, freq, split)
        if not check_shards(group, freq, split, shards):
            MISSING.append(f"replay {group} {freq} {split}: shards incomplete")
            continue
        out[split] = shards
    if not out:
        return None
    for split, shards in out.items():
        original = per_seed_metrics(shards, "original")
        first = shards[C.SEEDS[0]]
        rec = first["variants"]["original"].get("reconcile")
        lines += [f"**{freq} · {split}**（原始表重放与保存指标最大差 {rec['abs_gap']:.2e}）" if rec else f"**{freq} · {split}**", ""]
        rows = []
        for variant in VARIANTS[group][split]:
            rows_v = per_seed_metrics(shards, variant)
            delta = [r["inflow_mae"] - o["inflow_mae"] for r, o in zip(rows_v, original)]
            record = {"group": group, "frequency": freq, "split": split, "variant": variant}
            for key in ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae", "rmse", "wape"):
                record[key] = mean_over_seeds(rows_v, key)
            for state in STATES:
                record[f"{state}_signed_bias"] = mean_over_seeds(rows_v, f"{state}_signed_bias")
            record["delta_inflow_mae"] = float(np.mean(delta))
            record["delta_inflow_pct"] = 100.0 * float(np.mean(delta)) / mean_over_seeds(original, "inflow_mae")
            record["delta_four_state_mae"] = mean_over_seeds(rows_v, "mae") - mean_over_seeds(original, "mae")
            record["inflow_mae_by_seed"] = json.dumps([r["inflow_mae"] for r in rows_v])
            record["table_sha256"] = first["variants"][variant]["info"].get("table_sha256")
            record["sample_pairs_per_seed"] = rows_v[0]["sample_pairs"]
            metric_rows.append(record)
            rows.append([variant, num(record["inflow_mae"]), f"{signed(record['delta_inflow_mae'])} ({pct(record['delta_inflow_mae'], record['inflow_mae'] - record['delta_inflow_mae'])})",
                         num(record["mae"]), signed(record["delta_four_state_mae"])]
                        + [signed(record[f"{state}_signed_bias"], 3) for state in STATES])
            for name in C.BUCKETS:
                base = {row["label"]: row for row in bucket_rows(shards, "original", name)}
                for row in bucket_rows(shards, variant, name):
                    reference = base[row["label"]]
                    diff = row["mae"] - reference["mae"]
                    bucket_out.append({"group": group, "frequency": freq, "split": split, "variant": variant, "bucket_set": name,
                                       "label": row["label"], "n_mean": row["n_mean"], "n_min": row["n_min"], "n_max": row["n_max"],
                                       "inflow_mae": row["mae"], "inflow_bias": row["bias"], "inflow_rmse": row["rmse"],
                                       "inflow_wape": row["wape"], "delta_mae_vs_original": diff,
                                       "delta_pct_vs_original": 100.0 * diff / reference["mae"] if reference["mae"] else None})
        lines += md_table(["变体", "inflow MAE", "Δ inflow (相对原始)", "四状态 MAE", "Δ 四状态", "bias inflow", "bias outflow",
                           "bias acc_start", "bias acc_end"], rows)
    return out


def bucket_md(bucket_out, group, freq, split, variants, lines) -> None:
    rows = []
    for name in C.BUCKETS:
        for label in C.BUCKETS[name]:
            row = [name, label]
            n_text = ""
            for variant in variants:
                hit = next((b for b in bucket_out if b["group"] == group and b["frequency"] == freq and b["split"] == split
                            and b["variant"] == variant and b["bucket_set"] == name and b["label"] == label), None)
                if hit is None:
                    row.append("—")
                    continue
                n_text = f"{hit['n_mean']:.0f}" if hit["n_min"] == hit["n_max"] else f"{hit['n_mean']:.0f} [{hit['n_min']:.0f},{hit['n_max']:.0f}]"
                row.append(f"{num(hit['inflow_mae'], 3)} ({signed(hit['delta_mae_vs_original'], 3)})")
            rows.append(row[:2] + [n_text] + row[2:])
    lines += [f"**{freq} · {split} 分桶 inflow MAE（括号为相对原始的差；n 为每个种子的标签数，范围为跨种子最小/最大）**", ""]
    lines += md_table(["分桶", "标签", "n"] + list(variants), rows)


def replay_section_a(lines, metric_rows, bucket_out) -> None:
    lines += ["## 3. A 组冻结重放（验证 inflow 最优 checkpoint，五个 sampling seed）", "",
              "变体：original（先与保存指标对账）、no_interaction（M+R+T）、perm_interaction（M+R+T 加上整条道路曲线按固定种子错排的 I，"
              "无不动点）、zero（整表置零）。test 仅重放 original 与 no_interaction。Δ>0 表示比原始表更差。"
              "分桶：道路流量（训练集去重 target inflow 均值的等量三分位）、峰/平（07–09、17–19 时的 target slot）、"
              "当前切片 inflow 有/无观测（最后一个历史步原始 inflow>0）、当前切片速度观测数>0。", ""]
    for freq, _ in C.FREQUENCIES:
        result = replay_tables("A", freq, lines, metric_rows, bucket_out)
        if result:
            for split in result:
                bucket_md(bucket_out, "A", freq, split, VARIANTS["A"][split], lines)


def spectra_section_b(lines, spectra_rows) -> None:
    lines += ["## 4. B 组：独立 NID32", "", "### 4.1 与 NID16 的可比性", ""]
    rows = []
    for freq, _ in C.FREQUENCIES:
        comp = C.read_json(C.AUDIT_DATA / "static_b" / freq / "nid16_comparability.json")
        if not comp:
            MISSING.append(f"nid16 comparability {freq}: missing")
            continue
        closest = (comp.get("closest") or [{}])[0]
        rows.append([freq, comp["match_status"], closest.get("experiment_id"), comp.get("candidates_checked"),
                     ", ".join(comp.get("confounds_of_closest") or []) or "—",
                     comp["interpretation"]])
    lines += md_table(["频率", "匹配状态", "最接近的 NID16 run", "已核对 run 数", "与 B 的混杂字段(NID 干预之外)", "结论"], rows)
    lines += ["匹配标准：与 B 相比只允许 NID 干预本身（`node_embedding_dim`、零尾）不同。不满足时，"
              "「更宽 NID 的独立增益」标记为未识别，未额外训练。", "", "### 4.2 NID32 表的谱与位移", "",
              "行中心化后做 SVD；top-k 为前 k 个奇异值平方占比，有效秩=exp(−Σp log p)，rank90 为累计能量 ≥90% 的最小秩。", ""]
    for freq, _ in C.FREQUENCIES:
        data = C.read_json(C.AUDIT_DATA / "static_b" / freq / "spectra.json")
        if not data:
            MISSING.append(f"static_b spectra {freq}: missing")
            continue
        rows = []
        for name in ("E0", "E", "E_minus_E0"):
            b = data["tables"][name]
            top = b.get("top_share", {})
            rows.append([name, num(top.get("8")), num(top.get("16")), num(top.get("24")), num(b.get("effective_rank"), 2), b.get("rank90"),
                         num(b["column_mean_norm"], 4), num(b["raw_row_norm"]["mean"], 4), num(b["raw_row_norm"]["median"], 4),
                         num(b["raw_row_norm"]["max"], 4), num(b.get("rank16_residual_energy_share"), 4)])
            spectra_rows.append({"frequency": freq, "table": name, "top8": top.get("8"), "top16": top.get("16"),
                                 "top24": top.get("24"), "effective_rank": b.get("effective_rank"), "rank90": b.get("rank90"),
                                 "rank99": b.get("rank99"), "column_mean_norm": b["column_mean_norm"],
                                 "row_norm_mean": b["raw_row_norm"]["mean"], "row_norm_median": b["raw_row_norm"]["median"],
                                 "row_norm_max": b["raw_row_norm"]["max"], "rank16_residual": b.get("rank16_residual_energy_share"),
                                 "spearman_row_norm_vs_train_inflow": b["spearman_row_norm_vs_train_inflow"]})
        d = data["displacement"]
        lines += [f"**{freq}**（E0 来源：{data['init_source']}）", ""]
        lines += md_table(["表", "top8", "top16", "top24", "有效秩", "rank90", "列均值范数", "行范数均值", "行范数中位数", "行范数最大",
                           "rank16 残差占比"], rows)
        lines += [f"位移：‖E−E0‖/‖E0‖={num(d['relative_to_init_norm'], 4)}；行位移 mean/median/p90/max="
                  f"{num(d['row_norm']['mean'], 4)}/{num(d['row_norm']['median'], 4)}/{num(d['row_norm']['p90'], 4)}/{num(d['row_norm']['max'], 4)}；"
                  f"列均值平移占位移能量 {num(d['column_mean_shift_energy_share'], 4)}；"
                  f"位移与训练 inflow 的 Spearman={num(d['spearman_vs_train_inflow'], 3)}；全部行都移动：{d['all_rows_moved']}。", ""]


def replay_section_b(lines, metric_rows, bucket_out) -> None:
    lines += ["### 4.3 B 组冻结重放（只替换 NID32）", "",
              "变体：original（先对账，并确认零尾始终为 0）、col_mean（每行=列均值）、row_perm（固定种子无不动点的行错排）、"
              "rank16（中心化→前 16 主成分→加回均值）。test 仅 original 与 rank16。", ""]
    for freq, _ in C.FREQUENCIES:
        result = replay_tables("B", freq, lines, metric_rows, bucket_out)
        if result:
            for split, shards in result.items():
                tails = [shards[s].get("zero_segment_max_abs_over_all_forwards") for s in C.SEEDS]
                lines += [f"零尾(64:96) 重放期间最大绝对值：{tails}。", ""]
                bucket_md(bucket_out, "B", freq, split, VARIANTS["B"][split], lines)


def road_change_section(lines, rows_out) -> None:
    lines += ["## 5. 分道路误差变化（按训练 inflow 十分位）", "",
              "每条道路的 inflow MAE（五种子均值）之差，按训练集去重 target inflow 均值的十分位汇总；样本量=道路数×窗口数（每种子）。", ""]
    pairs = (("validation", ("D", "original"), ("A", "original"), "A vs D"),
             ("validation", ("A", "original"), ("A", "no_interaction"), "A: no_interaction vs original"),
             ("validation", ("D", "original"), ("B", "original"), "B vs D"),
             ("validation", ("B", "original"), ("B", "col_mean"), "B: col_mean vs original"),
             ("validation", ("B", "original"), ("B", "rank16"), "B: rank16 vs original"),
             ("test", ("D", "original"), ("A", "original"), "A vs D"),
             ("test", ("D", "original"), ("B", "original"), "B vs D"),
             ("test", ("B", "original"), ("B", "rank16"), "B: rank16 vs original"))
    for freq, _ in C.FREQUENCIES:
        mean_inflow, _ = C.road_train_stats(freq)
        for split, reference, other, label in pairs:
            try:
                windows = float(C.read_json(C.AUDIT_DATA / "replay" / other[0] / freq / split / "seed_42" / "shard.json")
                                ["variants"]["original"]["result"]["windows"])
                changes = decile_change(freq, split, reference, other, mean_inflow, windows)
            except (OSError, KeyError, ValueError) as exc:
                MISSING.append(f"road change {label} {freq} {split}: {exc}")
                continue
            for row in changes:
                rows_out.append({"frequency": freq, "split": split, "comparison": label, **row})
    for label in sorted({r["comparison"] for r in rows_out}):
        for split in ("validation", "test"):
            subset = [r for r in rows_out if r["comparison"] == label and r["split"] == split]
            if not subset:
                continue
            lines += [f"**{label} · {split}**（每格：Δ MAE，变好/变差的道路数）", ""]
            table = []
            for decile in range(1, 11):
                row = [decile]
                sizes = ""
                for freq, _ in C.FREQUENCIES:
                    hit = next((r for r in subset if r["frequency"] == freq and r["decile"] == decile), None)
                    if hit is None:
                        row.append("—")
                        continue
                    sizes = f"{hit['roads']}"
                    row.append(f"{signed(hit['delta'], 3)} ({hit['roads_improved']}/{hit['roads_worse']})")
                table.append([row[0], sizes] + row[1:])
            lines += md_table(["十分位(低→高)", "道路数"] + [f for f, _ in C.FREQUENCIES], table)


def config_section(records, lines, config_rows) -> None:
    lines += ["## 6. 配置与参数对比", ""]
    rows = []
    for freq, _ in C.FREQUENCIES:
        for group in ("D", "RDT", "A", "B", "NID16"):
            rec = records.get((freq, group))
            if rec is None:
                continue
            c, meta = rec["config"], rec["meta"]
            table_params = {"A": 288 * 1406 * 32, "RDT": 2016 * 1406 * 32, "D": 12 * 1406 * 32, "B": 1406 * 32,
                            "NID16": 1406 * 16}[group]
            record = {"frequency": freq, "group": group, "experiment_id": c.get("experiment_id"), "d_model": c.get("d_model"),
                      "ffn_hidden_dim": c.get("ffn_hidden_dim"), "node_embedding_dim": c.get("node_embedding_dim"),
                      "tod_embedding_dim": c.get("tod_embedding_dim"), "dow_embedding_dim": c.get("dow_embedding_dim"),
                      "adaptive_embedding_dim": c.get("adaptive_embedding_dim"),
                      "adaptive_embedding_index_mode": c.get("adaptive_embedding_index_mode"),
                      "fixed_zero_tail_dim": c.get("fixed_zero_tail_dim", 0), "dropout": c.get("dropout"),
                      "use_tod": c.get("use_tod"), "use_dow": c.get("use_dow"),
                      "parameter_count": meta.get("parameter_count"), "identity_table_parameters": table_params,
                      "mean_epoch_seconds": run_summary(rec)["mean_epoch_seconds"]}
            config_rows.append(record)
            rows.append([freq, GROUP_NAME[group], record["d_model"], record["ffn_hidden_dim"], record["node_embedding_dim"],
                         record["tod_embedding_dim"], record["dow_embedding_dim"], record["adaptive_embedding_dim"],
                         record["fixed_zero_tail_dim"], num(record["parameter_count"]), num(table_params),
                         num(record["mean_epoch_seconds"], 1)])
    lines += md_table(["频率", "模型", "d_model", "FFN", "NID", "TOD", "DOW", "adaptive", "零尾", "总参数", "身份表参数", "秒/epoch"], rows)


def resource_section(lines, manifest) -> None:
    resources = C.read_json(C.OPS / "resources.json")
    lines += ["## 7. 资源与命令", ""]
    if resources:
        lines += [f"CPU 总上限 {resources.get('budget')}；资源池 {len(resources.get('pool') or [])} 个逻辑核；"
                  f"峰值（调度器记录）：`{json.dumps(resources.get('peak'), ensure_ascii=False)}`；"
                  f"亲和性违规：{resources.get('affinity_violations')}。", ""]
        manifest["resource_peak"] = resources.get("peak")
    else:
        MISSING.append("resources.json missing")
    commands = []
    path = C.OPS / "commands.jsonl"
    if path.is_file():
        commands = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    state = C.read_json(C.OPS / "state.json")
    manifest["train_commands"] = commands
    manifest["audit_commands"] = {task["key"]: task.get("argv") for task in state.get("tasks", [])}
    manifest["launch"] = {name: (C.OPS / "launch" / name).read_text(encoding="utf-8").strip()[:4000]
                          for name in ("code_head.txt", "config_sha256.txt") if (C.OPS / "launch" / name).is_file()}
    lines += [f"训练命令 {len(commands)} 条、审计命令 {len(manifest['audit_commands'])} 条，原样写入 `manifest.json`。", ""]


def write_conclusions(records, metric_rows, lines) -> None:
    """Rule-based one-liners that restate the numbers; they do not claim a mechanism."""
    out = ["## 0. 数值摘要", ""]
    for freq, _ in C.FREQUENCIES:
        a, d, r = (records.get((freq, g)) for g in ("A", "D", "RDT"))
        if a and d and r:
            va, vd, vr = (test_metrics(x, "best_by_inflow")["inflow_mae"] for x in (a, d, r))
            out.append(f"- {freq}: A test inflow MAE {num(va)}；A−D {signed(va - vd)} ({pct(va - vd, vd)})；"
                       f"A−三因素 {signed(va - vr)} ({pct(va - vr, vr)})。")
        b = records.get((freq, "B"))
        if b and d:
            vb, vd = (test_metrics(x, "best_by_inflow")["inflow_mae"] for x in (b, d))
            out.append(f"- {freq}: B test inflow MAE {num(vb)}；B−D {signed(vb - vd)} ({pct(vb - vd, vd)})。")
    for freq, _ in C.FREQUENCIES:
        for group, variant in (("A", "no_interaction"), ("A", "perm_interaction"), ("B", "col_mean"), ("B", "rank16"), ("B", "row_perm")):
            hit = next((m for m in metric_rows if (m["group"], m["frequency"], m["split"], m["variant"]) == (group, freq, "validation", variant)), None)
            if hit:
                out.append(f"- {group} {freq} 验证集重放 {variant}: Δ inflow MAE {signed(hit['delta_inflow_mae'])} ({signed(hit['delta_inflow_pct'], 2)}%)。")
    lines += out + [""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=C.AUDIT_DATA.as_posix())
    args = parser.parse_args()
    started = time.time()
    records: dict[tuple[str, str], dict | None] = {}
    for freq, _ in C.FREQUENCIES:
        for group in ("D", "RDT", "A", "B", "NID16"):
            records[(freq, group)] = run_record(freq, group)
    lines = ["# MSTT RoadTOD32 与独立 NID32 正式训练与审计报告", "",
             f"生成时间 {C.now()}。协议：AllSpC2All，p5_p15，independent_fcd_v1，20/4/5 天划分；model seed 42，训练 sampling seed 42，"
             "评估 sampling seed 42–46；主 checkpoint=验证集 inflow MAE 五种子均值最优，副 checkpoint=验证集 objective loss 最优。"
             "指标均为全精度原始量纲，表中四位小数仅为显示。", ""]
    paired, seed_rows, summary_rows, curves, per_date = [], [], [], [], []
    anova_rows, smooth_rows, metric_rows, bucket_out, spectra_rows, road_rows, config_rows = [], [], [], [], [], [], []
    body: list[str] = []
    head: list[str] = ["## 同频率对比（开头四行：A 表与 B 表）", ""]
    main_tables(records, head, paired, seed_rows)
    q1_section(records, body, summary_rows, curves, per_date)
    anova_section(body, anova_rows, smooth_rows)
    replay_section_a(body, metric_rows, bucket_out)
    spectra_section_b(body, spectra_rows)
    replay_section_b(body, metric_rows, bucket_out)
    road_change_section(body, road_rows)
    config_section(records, body, config_rows)
    manifest: dict = {"generated_at": C.now(), "audit_root": C.AUDIT_DATA.as_posix(), "problems": PROBLEMS, "missing": MISSING}
    resource_section(body, manifest)
    summary_lines: list[str] = []
    write_conclusions(records, metric_rows, summary_lines)
    manifest["runs"] = {f"{g}|{f}": {"run_dir": r["run"].as_posix(), "run_id": r["run"].name,
                                      "checkpoint_sha256": C.sha256_file(C.checkpoint_path(r["run"])),
                                      "config_sha256": C.sha256_file(r["run"] / "resolved_config.json"),
                                      "state_normalization_sha256": r["meta"].get("state_normalization_sha256"),
                                      "split_manifest_sha256": r["meta"].get("split_manifest_sha256"),
                                      "data_file_sha256": r["meta"].get("data_file_sha256")}
                        for (f, g), r in records.items() if r is not None}
    manifest["intervention_table_sha256"] = {f"{m['group']}|{m['frequency']}|{m['split']}|{m['variant']}": m["table_sha256"]
                                             for m in metric_rows}
    body_end = ["## 8. 问题与缺失项", ""]
    body_end += ([f"- {item}" for item in PROBLEMS] or ["- 合并检查无问题。"]) + [""]
    body_end += [f"- 缺失：{item}" for item in MISSING] or ["- 无缺失项。"]
    out_dir = C.REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines + head + summary_lines + body + body_end) + "\n"
    (out_dir / "REPORT.md").write_text(report, encoding="utf-8")
    C.write_csv(out_dir / "paired_metrics.csv", paired)
    C.write_csv(out_dir / "paired_seed_metrics.csv", seed_rows)
    C.write_csv(out_dir / "run_summary.csv", summary_rows)
    C.write_csv(out_dir / "config_param_comparison.csv", config_rows)
    C.write_csv(out_dir / "a_decomposition.csv", anova_rows)
    C.write_csv(out_dir / "a_smoothness_selected_roads.csv", smooth_rows)
    C.write_csv(out_dir / "replay_metrics.csv", metric_rows)
    C.write_csv(out_dir / "bucket_results.csv", bucket_out)
    C.write_csv(out_dir / "b_nid_spectra.csv", spectra_rows)
    C.write_csv(out_dir / "road_decile_change.csv", road_rows)
    C.write_csv(out_dir / "curves.csv", curves)
    C.write_csv(out_dir / "per_date_errors.csv", per_date)
    manifest["files"] = sorted(path.name for path in out_dir.iterdir())
    manifest["seconds"] = time.time() - started
    C.write_json(out_dir / "manifest.json", manifest)
    mirror = Path(args.out_root) / "report"
    if mirror.exists():
        shutil.rmtree(mirror)
    shutil.copytree(out_dir, mirror)
    C.write_marker(args.out_root, "report", problems=len(PROBLEMS), missing=len(MISSING))
    print(f"[report] wrote {out_dir / 'REPORT.md'} problems={len(PROBLEMS)} missing={len(MISSING)}", flush=True)


if __name__ == "__main__":
    main()
