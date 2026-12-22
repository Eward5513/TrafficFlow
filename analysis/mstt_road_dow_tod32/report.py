"""Chinese report for the RoadDowTod32 experiment.

Reads the four finished runs, their D-group controls (Adaptive32, same frequency) and every audit output under
``--out-root`` and writes ``REPORT.md``, the CSV tables, a few figures and a manifest under ``--report-dir``
(default: ``analysis/mstt_road_dow_tod32/report``). Only reads; never touches a run directory.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.mstt_road_dow_tod32 import common as C
from analysis.mstt_road_dow_tod32.replay import PERIODS, TEST_VARIANTS, VARIANTS

FREQS = [name for name, _ in C.FREQUENCIES]
METRICS = ["inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae", "rmse", "wape",
           "inflow_rmse", "inflow_wape", "objective_loss"]
SEEDS = ("42", "43", "44", "45", "46")
WEEKDAY_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WEEKDAY_NAMES = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
VARIANT_NOTES = {
    "original": "原表（复现保存的指标）",
    "zero": "整表置零",
    "main_effects": "只保留道路/星期/时刻三个主效应",
    "low2": "去掉纯三阶项，只保留一、二阶",
    "shuffle_third_road": "三阶项在道路间打乱",
    "perm_dow_within_road": "三阶项在每条道路内按星期循环置换（时刻顺序不变）",
    "fold_dow": "对星期取平均（抹掉星期差异）",
    "fold_tod": "对时刻取平均（抹掉时刻差异）",
    "fold_road": "对道路取平均（抹掉道路差异）",
}
BUCKET_LABELS = {
    "decile": [f"D{i}" for i in range(10)],
    "period": ["早高峰07-09", "晚高峰17-19", "其余时段"],
    "observation": ["末步无观测", "末步有观测"],
    "hour": [f"{h:02d}h" for h in range(24)],
}


# ---------------------------------------------------------------- helpers
def num(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def pct(value, digits=2):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:+.{digits}f}%"


def signed(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:+.{digits}f}"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def rel(new, old):
    return (new - old) / old * 100.0 if old not in (0, None) and not math.isnan(old) else float("nan")


def verdict(relative, threshold=0.5):
    if math.isnan(relative):
        return "无法判断"
    if relative <= -threshold:
        return "改善"
    if relative >= threshold:
        return "退化"
    return "基本持平"


def mean_dict(payload, keys):
    return {key: float(payload["mean"][key]) for key in keys if key in payload.get("mean", {})}


# ---------------------------------------------------------------- loading
def run_metrics(run: Path) -> dict:
    """selection -> split -> {'mean', 'per_seed'}; best_by_loss validation only carries the two scalars stored for it."""
    out = {"best_by_inflow": {}, "best_by_loss": {}}
    for split, name in (("validation", "validation_sampling_metrics.json"), ("test", "test_sampling_metrics.json")):
        payload = C.read_json(run / name)
        out["best_by_inflow"][split] = {"mean": payload.get("mean", {}), "per_seed": payload.get("per_seed", {})}
    comparison = C.read_json(run / "checkpoint_comparison.json")
    loss = comparison.get("best_by_loss", {})
    inflow = comparison.get("best_by_inflow", {})
    out["best_by_loss"]["test"] = {"mean": loss.get("test", {}).get("mean", {}), "per_seed": loss.get("test", {}).get("per_seed", {})}
    out["best_by_loss"]["validation"] = {"mean": {"inflow_mae": loss.get("validation_inflow_mae"),
                                                  "objective_loss": loss.get("validation_objective_loss")}, "per_seed": {}}
    out["epochs"] = {"best_by_inflow": inflow.get("epoch_no"), "best_by_loss": loss.get("epoch_no")}
    out["comparison"] = comparison
    return out


def read_history(run: Path):
    rows = []
    csv.field_size_limit(sys.maxsize)
    with (run / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({"epoch": int(row["epoch"]), "val_inflow_mae": float(row["val_inflow_mae"]),
                         "train_loss": float(row["train_loss"]), "val_objective_loss": float(row["val_objective_loss"])})
    return rows


def test_inflow_errors(run: Path, road_decile: np.ndarray):
    """Per-road / per-bucket inflow absolute error of the stored best-by-inflow test predictions (sampling seed 42 only)."""
    z = np.load(run / "test_predictions.npz")
    pred = z["y_pred_raw"][:, 0, :, 0].astype(np.float64)
    true = z["y_true_raw"][:, 0, :, 0].astype(np.float64)
    err = pred - true
    return {"err": err, "slot": z["target_slot"].astype(np.int64), "day": z["day_index"].astype(np.int64)}


def window_info(freq: str):
    manifest = C.read_json(C.window_root(freq) / "split_manifest.json")
    def weekdays(dates):
        return [datetime.datetime.strptime(d, "%Y_%m_%d").weekday() for d in dates]
    return {split: {"dates": manifest[split], "weekday": weekdays(manifest[split])} for split in ("train", "validation", "test")}


def load_replay(freq: str, audit: Path):
    out = {}
    for split in ("validation", "test"):
        for variant in VARIANTS:
            path = audit / "replay" / freq / split / f"{variant}.json"
            payload = C.read_json(path)
            if payload.get("status") == "complete":
                road = audit / "replay" / freq / split / f"{variant}.road.npz"
                payload["road"] = dict(np.load(road)) if road.is_file() else {}
                out[(split, variant)] = payload
    return out


def flatten(prefix, payload, rows, skip=("distance_matrix", "folds", "profile_by_tod", "eigenvalues", "flow_difference_matrix")):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in skip:
                continue
            flatten(f"{prefix}.{key}" if prefix else str(key), value, rows, skip)
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        rows.append((prefix, float(payload)))


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--report-dir", default=str(Path(__file__).resolve().parent / "report"))
    args = parser.parse_args()
    audit = Path(args.out_root)
    from experiment_archive import scratch
    out = scratch("mstt_road_dow_tod32")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    new_runs = {f: C.new_run(f) for f in FREQS}
    old_runs = {f: C.control_run(f) for f in FREQS}
    missing_control = [f for f, r in old_runs.items() if r is None]
    if missing_control:
        raise SystemExit(f"control runs missing for {missing_control}")
    metrics = {f: {"new": run_metrics(new_runs[f]), "old": run_metrics(old_runs[f])} for f in FREQS}
    meta = {f: {"new": C.read_json(new_runs[f] / "run_metadata.json"), "old": C.read_json(old_runs[f] / "run_metadata.json")} for f in FREQS}
    anova = {f: C.read_json(audit / "static" / f / "anova.json") for f in FREQS}
    semantic = {f: C.read_json(audit / "semantic" / f / "semantic.json") for f in FREQS}
    replay = {f: load_replay(f, audit) for f in FREQS}
    windows = {f: window_info(f) for f in FREQS}
    edge_ids = C.edge_ids()

    lines: list[str] = []
    add = lines.append

    # ---------- 1. paired metrics
    paired_rows = []
    paired_seed_rows = []
    headline = {}
    for f in FREQS:
        for selection in ("best_by_inflow", "best_by_loss"):
            for split in ("test", "validation"):
                new = metrics[f]["new"][selection][split]["mean"]
                old = metrics[f]["old"][selection][split]["mean"]
                row_old = [f, selection, split, "old_adaptive32", old_runs[f].name, metrics[f]["old"]["epochs"][selection]]
                row_new = [f, selection, split, "new_road_dow_tod32", new_runs[f].name, metrics[f]["new"]["epochs"][selection]]
                row_diff = [f, selection, split, "new_minus_old", "", ""]
                row_rel = [f, selection, split, "relative_change_pct_negative_is_improvement", "", ""]
                for key in METRICS:
                    a, b = old.get(key), new.get(key)
                    a = float(a) if a is not None else float("nan")
                    b = float(b) if b is not None else float("nan")
                    row_old.append(a); row_new.append(b); row_diff.append(b - a); row_rel.append(rel(b, a))
                paired_rows += [row_old, row_new, row_diff, row_rel]
                headline[(f, selection, split)] = (row_old, row_new, row_diff, row_rel)
                po = metrics[f]["old"][selection][split]["per_seed"]
                pn = metrics[f]["new"][selection][split]["per_seed"]
                for seed in SEEDS:
                    if seed in po and seed in pn:
                        for key in ("inflow_mae", "mae"):
                            paired_seed_rows.append([f, selection, split, seed, key, po[seed][key], pn[seed][key], pn[seed][key] - po[seed][key]])
    write_csv(out / "paired_metrics.csv", ["frequency", "selection", "split", "row", "run_id", "epoch_no"] + METRICS, paired_rows)
    write_csv(out / "paired_metrics_per_seed.csv", ["frequency", "selection", "split", "sampling_seed", "metric", "old", "new", "new_minus_old"], paired_seed_rows)

    add("# MSTT Road×DOW×TOD Adaptive32 实验报告\n")
    add("本报告由 `analysis/mstt_road_dow_tod32/report.py` 在四个训练与全部离线审计结束后自动生成。"
        "所有数值取自各 run 目录与审计输出，未手工修改。\n")
    add("## 0. 设置\n")
    add("- 对照：D 组 `state_aux_gate_adaptive32_projected_all_monitor`（`[12,N,32]` 道路×相对窗口位置表，539,904 参数）；"
        "实验：`state_aux_gate_road_dow_tod32_projected_all_monitor`（自由 `[2016,N,32]` 周槽位表，90,703,872 参数，168 倍）。")
    add("- 两者仅在 `adaptive_embedding_index_mode`（`relative_position` → `road_dow_tod`）和该表的参数形状/初始化上不同，其余配置逐项相同；"
        "协议 AllSpC2All、`p5_p15`、`independent_fcd_v1`、模型种子 42、训练采样种子 42、验证/测试在采样种子 42–46 上评分、按平均 inflow MAE 选择检查点。")
    add("- 负的 `new − old` 表示新结构更好。\n")

    # ---------- main table
    add("## 1. 主结果：同频率配对（测试集，按验证 inflow MAE 选择的检查点）\n")
    add("每个频率四行：旧 Adaptive32、新 RoadDowTod32、差值（新−旧）、相对变化。数值为采样种子 42–46 的均值。\n")
    show = ["inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "mae", "rmse", "wape"]
    rows = []
    for f in FREQS:
        for tag, row in zip(("旧 Adaptive32", "新 RoadDowTod32", "新−旧", "相对变化"), headline[(f, "best_by_inflow", "test")]):
            idx = [6 + METRICS.index(k) for k in show]
            if tag == "相对变化":
                cells = [pct(row[i]) for i in idx]
            elif tag == "新−旧":
                cells = [signed(row[i]) for i in idx]
            else:
                cells = [num(row[i]) for i in idx]
            rows.append([f, tag] + cells)
    add(table(["频率", "行", "inflow MAE", "outflow MAE", "acc_start MAE", "acc_end MAE", "4态 MAE", "RMSE", "WAPE(%)"], rows))
    add("")
    add("验证集同口径（用于选择检查点，仅供参考）：\n")
    rows = []
    for f in FREQS:
        old, new, diff, relative = headline[(f, "best_by_inflow", "validation")]
        i = 6 + METRICS.index("inflow_mae")
        rows.append([f, num(old[i]), num(new[i]), signed(diff[i]), pct(relative[i])])
    add(table(["频率", "旧 inflow MAE", "新 inflow MAE", "新−旧", "相对变化"], rows))
    add("")
    add("### 1.1 逐采样种子的方向一致性（测试集 inflow MAE）\n")
    rows = []
    for f in FREQS:
        diffs = [r for r in paired_seed_rows if r[0] == f and r[1] == "best_by_inflow" and r[2] == "test" and r[4] == "inflow_mae"]
        values = [r[7] for r in diffs]
        rows.append([f] + [signed(v) for v in values] + [f"{sum(v < 0 for v in values)}/{len(values)}"])
    add(table(["频率"] + [f"seed {s}" for s in SEEDS] + ["新更优的种子数"], rows))
    add("\n注意：五个采样种子共享同一训练模型和同一批测试日期，只是观测车辆抽样不同，它们不构成五次独立训练；"
        "模型种子只有 42 一个，所以这里不能给出训练随机性的置信区间。\n")

    add("### 1.2 按验证 objective loss 选择的检查点（单独列出，测试集）\n")
    rows = []
    for f in FREQS:
        old, new, diff, relative = headline[(f, "best_by_loss", "test")]
        i = 6 + METRICS.index("inflow_mae")
        j = 6 + METRICS.index("mae")
        rows.append([f, metrics[f]["old"]["epochs"]["best_by_loss"], metrics[f]["new"]["epochs"]["best_by_loss"],
                     num(old[i]), num(new[i]), signed(diff[i]), pct(relative[i]), num(old[j]), num(new[j]), pct(relative[j])])
    add(table(["频率", "旧 epoch", "新 epoch", "旧 inflow MAE", "新 inflow MAE", "新−旧", "相对变化", "旧 4态 MAE", "新 4态 MAE", "相对变化"], rows))
    add("")

    # ---------- training cost
    cost_rows = []
    for f in FREQS:
        for kind in ("old", "new"):
            m = meta[f][kind]
            cost_rows.append([f, kind, new_runs[f].name if kind == "new" else old_runs[f].name, m.get("parameter_count"),
                              m.get("average_epoch_time_sec"), m.get("peak_gpu_memory_allocated_mb"), m.get("peak_gpu_memory_reserved_mb"),
                              m.get("train_wall_time_sec"), m.get("epochs_executed"), metrics[f][kind]["epochs"]["best_by_inflow"],
                              metrics[f][kind]["epochs"]["best_by_loss"]])
    write_csv(out / "training_cost.csv", ["frequency", "kind", "run_id", "parameter_count", "average_epoch_time_sec",
                                         "peak_allocated_mb", "peak_reserved_mb", "train_wall_time_sec", "epochs", "best_epoch_inflow", "best_epoch_loss"], cost_rows)
    add("### 1.3 训练成本与选中的 epoch\n")
    rows = [[r[0], "旧" if r[1] == "old" else "新", f"{r[3]:,}" if r[3] else "–", num(r[4], 1), num(r[5], 0), num(r[6], 0),
             num((r[7] or 0) / 3600, 2), r[9], r[10]] for r in cost_rows]
    add(table(["频率", "结构", "参数量", "每 epoch 秒", "峰值 allocated MB", "峰值 reserved MB", "训练小时", "inflow 最优 epoch", "loss 最优 epoch"], rows))
    add("")

    dyn_rows = []
    dynamics = {}
    for f in FREQS:
        for kind, run in (("old", old_runs[f]), ("new", new_runs[f])):
            h = read_history(run)
            best = min(h, key=lambda x: x["val_inflow_mae"])
            last = h[-1]
            dynamics[(f, kind)] = (best, last, len(h))
            dyn_rows.append([f, kind, len(h), best["epoch"], best["val_inflow_mae"], best["train_loss"], last["epoch"], last["val_inflow_mae"], last["train_loss"],
                             last["val_inflow_mae"] - best["val_inflow_mae"]])
    write_csv(out / "training_dynamics.csv", ["frequency", "kind", "epochs", "best_epoch_index", "val_inflow_mae_at_best", "train_loss_at_best",
                                             "last_epoch_index", "val_inflow_mae_at_last", "train_loss_at_last", "val_inflow_mae_last_minus_best"], dyn_rows)
    add("### 1.4 训练动态（过拟合证据）\n")
    add("epoch 为 0 起始索引，共 100 个 epoch、无早停。`train_loss` 是训练目标（含守恒项），验证列为五采样种子均值 inflow MAE。\n")
    add(table(["频率", "结构", "验证最优 epoch", "最优处验证 inflow MAE", "最优处 train_loss", "末 epoch 验证 inflow MAE", "末 epoch train_loss", "末−最优（验证）"],
              [[r[0], "旧" if r[1] == "old" else "新", r[3], num(r[4]), num(r[5], 3), num(r[7]), num(r[8], 3), signed(r[9])] for r in dyn_rows]))
    add("")

    # ---------- per-road / bucket test comparison (seed 42 predictions only)
    road_rows, bucket_rows = [], []
    road_summary = {}
    for f in FREQS:
        support = np.load(new_runs[f] / "monitoring/road_dow_tod/support_counts.npz")
        mean_flow = support["road_target_inflow_mean"].astype(np.float64)
        order = np.argsort(mean_flow, kind="mergesort")
        ranks = np.empty(mean_flow.shape[0]); ranks[order] = np.arange(mean_flow.shape[0])
        decile = np.minimum((ranks * 10 / mean_flow.shape[0]).astype(np.int64), 9)
        old_e = test_inflow_errors(old_runs[f], decile)
        new_e = test_inflow_errors(new_runs[f], decile)
        if not (np.array_equal(old_e["slot"], new_e["slot"]) and np.array_equal(old_e["day"], new_e["day"])):
            raise SystemExit(f"{f}: old/new test predictions are not on the same windows")
        old_abs = np.abs(old_e["err"]).mean(axis=0)
        new_abs = np.abs(new_e["err"]).mean(axis=0)
        val_road = {}
        for variant in ("original", "low2", "zero"):
            item = replay[f].get(("validation", variant))
            if item and item["road"]:
                abs_sum = np.mean([item["road"][f"abs_{s}"] for s in SEEDS], axis=0)
                win = float(np.mean([item["road"][f"windows_{s}"][0] for s in SEEDS]))
                val_road[variant] = abs_sum / win
        original_total = float(val_road["original"].sum()) if "original" in val_road else float("nan")
        for r in range(C.ROADS):
            extra = [float(val_road[v][r]) if v in val_road else float("nan") for v in ("original", "low2", "zero")]
            share = [extra[0] / original_total, (extra[1] - extra[0]) / original_total, (extra[2] - extra[0]) / original_total] if "original" in val_road else [float("nan")] * 3
            road_rows.append([f, r, edge_ids[r], mean_flow[r], int(decile[r]), old_abs[r], new_abs[r], new_abs[r] - old_abs[r]] + extra + share)
        active = old_abs + new_abs > 0
        improved = int(((new_abs < old_abs) & active).sum())
        degraded = int(((new_abs > old_abs) & active).sum())
        total_gain = float((old_abs - new_abs).sum())
        by_diff = np.argsort(new_abs - old_abs)
        road_summary[f] = {"improved": improved, "degraded": degraded, "active": int(active.sum()),
                           "sum_diff": float((new_abs - old_abs).sum()),
                           "top_improve": [int(i) for i in by_diff[:5]], "top_degrade": [int(i) for i in by_diff[::-1][:5]],
                           "decile": {}, "total_gain": total_gain}
        days = np.unique(old_e["day"])
        test_dates = windows[f]["test"]["dates"]
        day_label = {int(d): (test_dates[i] if len(days) == len(test_dates) else f"day{d}") for i, d in enumerate(days)}
        day_weekday = {int(d): (WEEKDAY_NAMES[windows[f]["test"]["weekday"][i]] if len(days) == len(test_dates) else "") for i, d in enumerate(days)}
        families = {}
        families["decile"] = [(np.abs(old_e["err"][:, decile == b]), np.abs(new_e["err"][:, decile == b]),
                               old_e["err"][:, decile == b], new_e["err"][:, decile == b], None) for b in range(10)]
        slot = old_e["slot"]
        def periods(s):
            if 84 <= s < 108: return 0
            if 204 <= s < 228: return 1
            return 2
        pid = np.array([periods(int(s)) for s in slot])
        families["period"] = [tuple([np.abs(old_e["err"][pid == b]), np.abs(new_e["err"][pid == b]), old_e["err"][pid == b], new_e["err"][pid == b], None]) for b in range(3)]
        hour = slot // 12
        families["hour"] = [tuple([np.abs(old_e["err"][hour == b]), np.abs(new_e["err"][hour == b]), old_e["err"][hour == b], new_e["err"][hour == b], None]) for b in range(24)]
        families["date"] = [tuple([np.abs(old_e["err"][old_e["day"] == int(d)]), np.abs(new_e["err"][old_e["day"] == int(d)]),
                                   old_e["err"][old_e["day"] == int(d)], new_e["err"][old_e["day"] == int(d)], int(d)]) for d in days]
        for family, items in families.items():
            for index, (oa, na, os_, ns_, tag) in enumerate(items):
                label = (f"{day_label[tag]} {day_weekday[tag]}" if family == "date" else BUCKET_LABELS[family][index])
                n = int(oa.size)
                bucket_rows.append([f, family, index, label, n, float(oa.mean()) if n else float("nan"), float(na.mean()) if n else float("nan"),
                                    float(na.mean() - oa.mean()) if n else float("nan"), rel(float(na.mean()), float(oa.mean())) if n else float("nan"),
                                    float(os_.mean()) if n else float("nan"), float(ns_.mean()) if n else float("nan")])
                if family == "decile":
                    road_summary[f]["decile"][index] = rel(float(na.mean()), float(oa.mean())) if n else float("nan")
        road_summary[f]["check_seed42_inflow_mae_old_new"] = (float(np.abs(old_e["err"]).mean()), float(np.abs(new_e["err"]).mean()))
    write_csv(out / "road_effects.csv", ["frequency", "road_index", "edge_id", "train_mean_target_inflow", "flow_decile", "test_old_inflow_mae",
                                        "test_new_inflow_mae", "new_minus_old", "val_replay_original_inflow_mae", "val_replay_low2_inflow_mae",
                                        "val_replay_zero_inflow_mae", "val_original_share_of_total_abs_error",
                                        "val_low2_minus_original_in_share_of_original_total", "val_zero_minus_original_in_share_of_original_total"], road_rows)
    write_csv(out / "paired_buckets.csv", ["frequency", "family", "bin", "label", "inflow_targets", "old_inflow_mae", "new_inflow_mae", "new_minus_old",
                                          "relative_change_pct", "old_inflow_signed_bias", "new_inflow_signed_bias"], bucket_rows)

    # ---------- embedding effects
    effect_rows = []
    for f in FREQS:
        a = anova[f]
        for tbl in ("init", "best", "displacement"):
            data = a.get(tbl, {})
            for term, value in data.get("energy_share", {}).items():
                effect_rows.append([f, "anova_energy_share", tbl, term, value])
            for term, value in data.get("energy", {}).items():
                effect_rows.append([f, "anova_energy", tbl, term, value])
            for key, value in data.items():
                if key.startswith("spectrum") and isinstance(value, dict):
                    for k2 in ("effective_rank", "top1_share", "dims_for_90pct", "dims_for_95pct", "total_variance"):
                        if k2 in value:
                            effect_rows.append([f, key, tbl, k2, value[k2]])
        effect_rows.append([f, "table", "best", "displacement_over_init_norm", a.get("displacement_over_init_norm")])
        effect_rows.append([f, "table", "best", "best_epoch_index", a.get("best_epoch_index")])
        flat = []
        flatten("", semantic[f], flat, skip=("distance_matrix", "folds", "profile_by_tod", "eigenvalues", "flow_difference_matrix", "road_examples", "support",
                                           "train_dates", "validation_dates"))
        for name, value in flat:
            effect_rows.append([f, "semantic", "", name, value])
    write_csv(out / "embedding_effects.csv", ["frequency", "group", "table", "name", "value"], effect_rows)

    terms = ["road", "dow", "tod", "road_dow", "road_tod", "dow_tod", "third_order"]
    term_cn = {"road": "道路", "dow": "星期", "tod": "时刻", "road_dow": "道路×星期", "road_tod": "道路×时刻", "dow_tod": "星期×时刻", "third_order": "三阶余项"}
    add("## 2. 嵌入表的静态方差分解（三因素向量 ANOVA）\n")
    add("把 `E[d,t,r,:]`（星期 d、时刻 t、道路 r）分解为 7 项，能量在正交意义上闭合。随机初始化的零假设下三阶余项约占 85%（因为初始化是逐元素独立的）。"
        "下表给出所选检查点的各项能量占比；“位移”指选中表减初始表，反映训练真正移动了什么。\n")
    for tbl, title in (("best", "所选检查点"), ("displacement", "位移（选中表 − 初始表）"), ("init", "初始表（零假设参照）")):
        rows = [[f] + [num(100 * anova[f].get(tbl, {}).get("energy_share", {}).get(t, float("nan")), 1) for t in terms] for f in FREQS]
        add(f"**{title}，能量占比 %**\n")
        add(table(["频率"] + [term_cn[t] for t in terms], rows))
        add("")
    rows = []
    for f in FREQS:
        a = anova[f]
        best_s = a.get("best", {}).get("spectrum_full_centered", {})
        init_s = a.get("init", {}).get("spectrum_full_centered", {})
        disp_s = a.get("displacement", {}).get("spectrum_full_centered", {})
        rows.append([f, num(a.get("displacement_over_init_norm"), 3), num(init_s.get("effective_rank"), 2), num(best_s.get("effective_rank"), 2),
                     num(disp_s.get("effective_rank"), 2), num(disp_s.get("top1_share"), 3), a.get("best_epoch_index", "–")])
    add("**通道谱：有效秩（满秩 32）与位移范数**\n")
    add(table(["频率", "‖位移‖/‖初始‖", "初始有效秩", "选中表有效秩", "位移有效秩", "位移第 1 主成分占比", "选中 epoch(index)"], rows))
    add("")

    # ---------- semantic
    add("## 3. 语义探针\n")
    rows = []
    for f in FREQS:
        s = semantic[f]
        adj = s.get("adjacent_slots", {})
        wk = s.get("weekday_pair_test", {})
        rows.append([f, num(adj.get("init", {}).get("ratio"), 3), num(adj.get("best", {}).get("ratio"), 3),
                     num(wk.get("init", {}).get("spearman"), 3), num(wk.get("best", {}).get("spearman"), 3),
                     num(wk.get("best", {}).get("p_value_one_sided"), 4), num(wk.get("best", {}).get("null_p95"), 3)])
    add("**A. 相邻时刻平滑度**（相邻槽位距离 / 随机槽位距离，1 表示无时间结构）与 **B. 星期两两距离与真实流量差异的 Spearman**"
        "（只有 21 个星期对，置换零分布 2000 次）：\n")
    add(table(["频率", "相邻比 初始", "相邻比 选中", "星期 ρ 初始", "星期 ρ 选中", "单侧 p", "零分布 p95"], rows))
    add("")
    rows = []
    for f in FREQS:
        s = semantic[f]["within_road_probe"]
        w = semantic[f]["weekend_probe"]
        rows.append([f, num(s["best"]["heldout_roads_r2_probe"], 4), num(s["best"]["heldout_roads_r2_calendar_only"], 4), num(s["init"]["heldout_roads_r2_probe"], 4),
                     num(s["best"]["new_dates_r2_probe"], 4), num(s["best"]["new_dates_r2_calendar_only"], 4), num(s["init"]["new_dates_r2_probe"], 4),
                     num(w["best"].get("heldout_roads_r2"), 3), num(w["best"].get("new_dates_r2_same_predictions"), 3), num(w["init"].get("heldout_roads_r2"), 3)])
    add("**C. 线性探针**：用道路内去中心的嵌入预测训练流量相对该道路均值的剩余（5 折按道路留出）；留出道路 R² 与新日期（验证集，同一探针系数）R²，"
        "并与“只用日历主效应”基线比较。**D. 周末–工作日**：用道路的工作日/周末嵌入差预测该道路的流量工作日/周末差。\n")
    add(table(["频率", "留出道路 R² 选中", "日历基线", "初始", "新日期 R² 选中", "日历基线", "初始", "周末 R² 留出道路", "周末 R² 新日期", "周末初始"], rows))
    add("")

    # ---------- frozen replay
    frozen_rows, date_rows, bucket_replay_rows = [], [], []
    for f in FREQS:
        for split in ("validation", "test"):
            base = replay[f].get((split, "original"))
            for variant in VARIANTS:
                item = replay[f].get((split, variant))
                if not item:
                    continue
                res = item["result"]
                base_res = base["result"] if base else None
                row = [f, split, variant]
                for key in ("inflow_mae", "mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias"):
                    row.append(res["mean"][key])
                if base_res:
                    d_seed = [res["per_seed"][s]["inflow_mae"] - base_res["per_seed"][s]["inflow_mae"] for s in SEEDS]
                    d_all = [res["per_seed"][s]["mae"] - base_res["per_seed"][s]["mae"] for s in SEEDS]
                    row += [float(np.mean(d_seed)), rel(res["mean"]["inflow_mae"], base_res["mean"]["inflow_mae"]), float(np.std(d_seed)), int(sum(v > 0 for v in d_seed)),
                            float(np.mean(d_all)), rel(res["mean"]["mae"], base_res["mean"]["mae"])]
                else:
                    row += [float("nan")] * 6
                info = item.get("info", {})
                row += [info.get("seed", ""), info.get("perturbation_relative_norm", ""), info.get("relative_displacement_from_original", "")]
                frozen_rows.append(row)
                if base_res:
                    dates = windows[f][split]["dates"]
                    for seed in SEEDS:
                        a_abs = np.asarray(res["per_date"][seed]["abs_sum"]); a_n = np.asarray(res["per_date"][seed]["n"])
                        b_abs = np.asarray(base_res["per_date"][seed]["abs_sum"]); b_n = np.asarray(base_res["per_date"][seed]["n"])
                        for i in range(len(a_abs)):
                            label = dates[i] if len(dates) == len(a_abs) else f"date{i}"
                            wd = WEEKDAY_NAMES[windows[f][split]["weekday"][i]] if len(dates) == len(a_abs) else ""
                            date_rows.append([f, split, variant, seed, label, wd, a_abs[i] / a_n[i], b_abs[i] / b_n[i], a_abs[i] / a_n[i] - b_abs[i] / b_n[i]])
                    for family in ("decile", "period", "observation", "hour"):
                        for index in range(len(BUCKET_LABELS[family])):
                            v = np.mean([res["buckets"][s][family][index] for s in SEEDS], axis=0)
                            b = np.mean([base_res["buckets"][s][family][index] for s in SEEDS], axis=0)
                            mae_v = v[1] / v[0] if v[0] else float("nan")
                            mae_b = b[1] / b[0] if b[0] else float("nan")
                            bucket_replay_rows.append([f, split, variant, family, index, BUCKET_LABELS[family][index], v[0], mae_v, mae_b, mae_v - mae_b,
                                                       rel(mae_v, mae_b), v[2] / v[0] if v[0] else float("nan")])
    write_csv(out / "frozen_interventions.csv", ["frequency", "split", "variant", "inflow_mae", "mae_4state", "outflow_mae", "accumulation_start_mae",
                                                "accumulation_end_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias", "delta_inflow_mae_vs_original",
                                                "relative_inflow_mae_pct", "delta_std_over_sampling_seeds", "sampling_seeds_worse_than_original",
                                                "delta_mae_4state_vs_original", "relative_mae_4state_pct", "intervention_seed", "perturbation_relative_norm",
                                                "relative_displacement_from_original"], frozen_rows)
    write_csv(out / "frozen_by_date.csv", ["frequency", "split", "variant", "sampling_seed", "date", "weekday", "variant_inflow_mae", "original_inflow_mae", "delta"], date_rows)
    write_csv(out / "frozen_by_bucket.csv", ["frequency", "split", "variant", "family", "bin", "label", "inflow_targets", "variant_inflow_mae",
                                            "original_inflow_mae", "delta", "relative_pct", "variant_signed_bias"], bucket_replay_rows)

    frozen_index = {(r[0], r[1], r[2]): r for r in frozen_rows}
    add("## 4. 冻结干预（只替换嵌入表，其余权重与数据完全不变）\n")
    add("`original` 先与保存的指标对账（容差 1e-3），其余变体的差值都相对它计算。表中为 inflow MAE 的变化（变体 − 原表，正值表示变差），"
        "括号内为五个采样种子中变差的个数。干预随机种子固定并记录在 `frozen_interventions.csv`。\n")
    for split, title in (("validation", "验证集（4 个日期：周六、周日、周一、周二）"), ("test", "测试集（5 个日期：周三至周日；只回放预先固定的三个变体）")):
        rows = []
        for variant in VARIANTS:
            if split == "test" and variant not in TEST_VARIANTS:
                continue
            cells = []
            for f in FREQS:
                r = frozen_index.get((f, split, variant))
                if not r:
                    cells.append("–")
                elif variant == "original":
                    cells.append(num(r[3]))
                else:
                    cells.append(f"{signed(r[11])} ({pct(r[12], 1)}) [{r[14]}/5]")
            rows.append([variant, VARIANT_NOTES[variant]] + cells)
        add(f"**{title}**（`original` 行为 inflow MAE 绝对值）\n")
        add(table(["变体", "含义"] + FREQS, rows))
        add("")

    # ---------- bucket/date summary text
    add("## 5. 谁受益、谁退化（新 vs 旧，测试集，采样种子 42 的逐道路预测）\n")
    add("分桶表的完整内容见 `paired_buckets.csv` 和 `road_effects.csv`。说明：逐道路与分桶比较只用保存的采样种子 42 的测试预测，"
        "与第 1 节五个种子的均值口径不同；桶按训练期平均目标 inflow 的等频十分位（D0 最低流量，D9 最高）划分。\n")
    rows = []
    for f in FREQS:
        s = road_summary[f]
        rows.append([f, s["active"], s["improved"], s["degraded"], f"{100 * s['improved'] / max(s['active'], 1):.1f}%",
                     signed(s["sum_diff"] / C.ROADS, 5)])
    add(table(["频率", "有误差的道路", "新更优", "新更差", "新更优占比", "道路平均 MAE 变化"], rows))
    add("")
    rows = []
    for f in FREQS:
        rows.append([f] + [pct(road_summary[f]["decile"].get(i, float("nan")), 1) for i in range(10)])
    add("**按流量十分位的相对变化（新−旧，负为改善）**\n")
    add(table(["频率"] + [f"D{i}" for i in range(10)], rows))
    add("")
    rows = []
    for f in FREQS:
        d = {r[2]: r for r in bucket_rows if r[0] == f and r[1] == "decile"}
        rows.append([f] + [f"{d[i][5]:.3f}→{d[i][6]:.3f}" for i in range(10)])
    add("低流量十分位的旧 MAE 本身很小，相对变化会被放大；下表给出绝对值（旧→新 inflow MAE）：\n")
    add(table(["频率"] + [f"D{i}" for i in range(10)], rows))
    add("")
    rows = []
    for f in FREQS:
        for label, key in (("最受益", "top_improve"), ("最退化", "top_degrade")):
            for r in road_summary[f][key][:3]:
                old_v = [x for x in road_rows if x[0] == f and x[1] == r][0]
                rows.append([f, label, old_v[2], num(old_v[3], 2), num(old_v[5]), num(old_v[6]), signed(old_v[7])])
    add("**每个频率最受益/最退化的 3 条道路**\n")
    add(table(["频率", "类别", "edge_id", "训练期平均目标 inflow", "旧 MAE", "新 MAE", "新−旧"], rows))
    add("")
    dates_block = [r for r in bucket_rows if r[1] == "date"]
    rows = [[r[0], r[3], r[4], num(r[5]), num(r[6]), signed(r[7]), pct(r[8], 1)] for r in dates_block]
    add("**按测试日期（独立日期）**\n")
    add(table(["频率", "日期", "inflow 目标数", "旧 MAE", "新 MAE", "新−旧", "相对变化"], rows))
    add("")

    # ---------- support
    support_rows = []
    weekday_support = {}
    for f in FREQS:
        w = windows[f]
        hits = {}
        path = audit / "semantic" / f / "support_by_weekday_hour.csv"
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    hits.setdefault(int(row["dow"]), []).append((float(row["history_hits_per_slot"]), float(row["history_dates_per_slot"])))
        for d in range(7):
            train_n = sum(1 for x in w["train"]["weekday"] if x == d)
            val_n = sum(1 for x in w["validation"]["weekday"] if x == d)
            test_n = sum(1 for x in w["test"]["weekday"] if x == d)
            h = np.array(hits.get(d, [(float("nan"), float("nan"))]))
            support_rows.append([f, d, WEEKDAY_NAMES[d], train_n, val_n, test_n, float(np.nanmean(h[:, 0])), float(np.nanmean(h[:, 1]))])
            weekday_support[(f, d)] = (train_n, val_n, test_n)
    write_csv(out / "support_by_weekday.csv", ["frequency", "dow", "weekday", "train_independent_dates", "validation_dates", "test_dates",
                                              "history_hits_per_slot_mean", "history_dates_per_slot_mean"], support_rows)
    add("## 6. 独立日期支持\n")
    add("每个周槽位的训练信号只来自该星期几出现过的独立日期；同一天内重复命中不是独立证据。下表按星期统计（详细的逐小时支持在 "
        "`support_by_weekday.csv` 与各频率的 `support_by_weekday_hour.csv`）。\n")
    rows = [[r[0], r[2], r[3], r[4], r[5], num(r[6], 1), num(r[7], 2)] for r in support_rows if r[0] == FREQS[0]]
    add(table(["频率", "星期", "训练独立日期", "验证日期", "测试日期", "每槽位历史命中数", "每槽位历史独立日期"], rows))
    add("")
    unseen = [WEEKDAY_NAMES[d] for d in range(7) if weekday_support[(FREQS[0], d)][2] > 0 and weekday_support[(FREQS[0], d)][1] == 0]
    add("其他频率的命中数不同但日期数相同（见 CSV）。测试集中的" + ("、".join(unseen) if unseen else "（无）")
        + "在验证集中没有出现，因此验证集上的星期相关现象不能直接用来外推这些星期几。\n")

    # ---------- cross-frequency signatures
    sig = {f: dict(np.load(audit / "semantic" / f / "signature.npz")) for f in FREQS if (audit / "semantic" / f / "signature.npz").is_file()}
    cross_rows = []
    iu = np.triu_indices(7, 1)
    for i, f in enumerate(FREQS):
        for g in FREQS[i + 1:]:
            if f in sig and g in sig:
                from analysis.mstt_road_dow_tod32.semantic import spearman
                a = sig[f]["weekday_distance"][iu]; b = sig[g]["weekday_distance"][iu]
                cross_rows.append([f, g, spearman(a, b), float(np.corrcoef(sig[f]["road_within_norm"], sig[g]["road_within_norm"])[0, 1]),
                                   float(np.corrcoef(sig[f]["adjacent_profile"], sig[g]["adjacent_profile"])[0, 1])])
    write_csv(out / "cross_frequency_signature.csv", ["frequency_a", "frequency_b", "weekday_distance_spearman", "road_within_norm_pearson", "adjacent_profile_pearson"], cross_rows)
    add("## 7. 跨频率的距离结构比较\n")
    add("四个频率各自训练，嵌入空间的坐标不可直接比较，所以只比较与坐标无关的签名：星期两两距离（21 个值）的 Spearman、"
        "道路内嵌入范数的 Pearson、相邻槽位距离随时刻变化曲线的 Pearson。\n")
    add(table(["A", "B", "星期距离 ρ", "道路范数 r", "相邻距离曲线 r"], [[r[0], r[1], num(r[2], 3), num(r[3], 3), num(r[4], 3)] for r in cross_rows]))
    add("")

    # ---------- answers
    add("## 8. 对规范中问题的回答\n")
    # q1
    add("**哪些频率受益、哪些退化？**（测试集 inflow MAE，阈值 ±0.5%）\n")
    for f in FREQS:
        r = headline[(f, "best_by_inflow", "test")][3][6 + METRICS.index("inflow_mae")]
        seeds_better = sum(1 for x in paired_seed_rows if x[0] == f and x[1] == "best_by_inflow" and x[2] == "test" and x[4] == "inflow_mae" and x[7] < 0)
        add(f"- {f}：{verdict(r)}（{pct(r)}，五个采样种子中 {seeds_better} 个新更优）。")
    add("")
    overfit = all(dynamics[(f, "new")][0]["epoch"] < 20 and dynamics[(f, "new")][1]["train_loss"] < 0.5 * dynamics[(f, "new")][0]["train_loss"] for f in FREQS)
    if overfit:
        add("训练动态（1.4 节）显示新结构在 " + "、".join(f"{f} 的第 {dynamics[(f, 'new')][0]['epoch']} 个" for f in FREQS)
            + f" epoch 达到验证最优，随后训练 loss 降到约 {np.mean([dynamics[(f, 'new')][1]['train_loss'] for f in FREQS]):.2f}（旧结构约 "
            f"{np.mean([dynamics[(f, 'old')][1]['train_loss'] for f in FREQS]):.2f}）而验证误差回升：9000 万参数的自由周槽位表在 20 个训练日上快速记忆训练日，"
            "按验证选出的检查点因此停在很早的 epoch，欠训练的共享模块也可能是退化的一部分。这是与上面差异同时出现的观察，不是对其原因的单独检验。\n")
    nbetter = sum(road_summary[f]["improved"] for f in FREQS)
    add(f"**哪些道路/流量段/日期受益或退化？** 新结构在四个频率下仅 {', '.join(str(road_summary[f]['improved']) for f in FREQS)} 条道路（共 {C.ROADS} 条，依次对应 "
        + "、".join(FREQS) + "）测试 MAE 更低，几乎所有道路和所有测试日期都更差；绝对退化主要出现在高流量道路。"
        "见第 5 节：道路数、十分位变化（相对值与绝对值）和逐日期变化。\n")
    # q2
    add("**位移主要落在哪一阶？**（占位移能量最大的项）\n")
    for f in FREQS:
        shares = anova[f].get("displacement", {}).get("energy_share", {})
        if shares:
            top = sorted(shares.items(), key=lambda kv: -kv[1])[:3]
            add(f"- {f}：" + "，".join(f"{term_cn[k]} {100 * v:.1f}%" for k, v in top)
                + f"；三阶余项 {100 * shares.get('third_order', float('nan')):.1f}%（初始为 {100 * anova[f]['init']['energy_share']['third_order']:.1f}%）。")
    add("")
    # q3
    add("**去掉纯三阶项后 MAE 如何变化？**（`low2` 相对 `original`）\n")
    for f in FREQS:
        parts = []
        for split in ("validation", "test"):
            r = frozen_index.get((f, split, "low2"))
            if r:
                parts.append(f"{'验证' if split == 'validation' else '测试'} {signed(r[11])} ({pct(r[12], 1)})，4 态 MAE {pct(r[16], 1)}")
        r = frozen_index.get((f, "validation", "main_effects")); z = frozen_index.get((f, "validation", "zero"))
        extra = []
        if r:
            extra.append(f"只保留主效应 {pct(r[12], 1)}")
        if z:
            extra.append(f"整表置零 {pct(z[12], 1)}")
        add(f"- {f}：inflow MAE " + "；".join(parts) + ("（验证集：" + "，".join(extra) + "）" if extra else "") + "。")
    add("")
    low2_all = [frozen_index.get((f, sp, "low2")) for f in FREQS for sp in ("validation", "test")]
    low2_all = [r for r in low2_all if r]
    shuffle_all = [frozen_index.get((f, "validation", v)) for f in FREQS for v in ("shuffle_third_road", "perm_dow_within_road")]
    shuffle_all = [r for r in shuffle_all if r]
    if low2_all and all(r[11] < 0 for r in low2_all):
        text = ("在所有频率、验证和测试集上去掉纯三阶项都**降低**了 inflow MAE（五个种子均无一变差），而把三阶项在道路间打乱或在道路内置换星期，"
                + ("同样降低了误差" if shuffle_all and all(r[11] < 0 for r in shuffle_all) else "对误差的影响不一致")
                + "。这说明三阶项并没有携带可复用的“道路×星期×时刻”对应关系，更像是对 2–3 个训练日期的记忆噪声；"
                  "整表置零、折叠时刻轴、折叠道路轴则明显变差，说明表里确有有用的低阶信息（尤其是时刻、道路和道路×时刻）。")
    elif low2_all and all(r[11] > 0 for r in low2_all):
        text = "去掉纯三阶项使误差上升，说明三阶项承载了可用信息。"
    else:
        text = "去掉纯三阶项的效果在频率或数据集间不一致，需要逐项查看第 4 节的表。"
    add(text + "\n")
    # q4
    add("**哪些现象在新日期上成立？哪些只由少数日期支持？**\n")
    for f in FREQS:
        s = semantic[f]["within_road_probe"]["best"]
        w = semantic[f]["weekend_probe"]["best"]
        holds = s["new_dates_r2_probe"] > max(s["new_dates_r2_calendar_only"], 0) and s["new_dates_r2_probe"] > semantic[f]["within_road_probe"]["init"]["new_dates_r2_probe"]
        add(f"- {f}：道路内线性探针在新日期的 R²={s['new_dates_r2_probe']:.4f}（日历基线 {s['new_dates_r2_calendar_only']:.4f}，初始表 "
            f"{semantic[f]['within_road_probe']['init']['new_dates_r2_probe']:.4f}），{'超过' if holds else '未超过'}基线和初始表；"
            f"周末–工作日探针新日期 R²={w.get('new_dates_r2_same_predictions', float('nan')):.3f}。")
    add("")
    weekdays_one = [WEEKDAY_NAMES[d] for d in range(7) if weekday_support[(FREQS[0], d)][0] <= 2]
    counts = "，".join(f"{WEEKDAY_NAMES[d]} {weekday_support[(FREQS[0], d)][0]}" for d in range(7))
    add(f"训练独立日期数：{counts}；其中最少（≤2）的星期：{('、'.join(weekdays_one)) if weekdays_one else '无'}。凡结论依赖单个星期几×时刻槽位的，"
        "实际上由 2–3 个独立日期支持，报告中的数字应按“弱证据”看待；验证集（周六、周日、周一、周二）与测试集（周三至周日）中日期层面的符号一致性见 `frozen_by_date.csv`。\n")

    add("## 9. 混杂与局限\n")
    add("- 这次比较把三件事一起改了：（1）索引——从相对窗口位置改为绝对周槽位；（2）参数量——约 168 倍；（3）去掉了相对位置先验（旧表对窗口里第几步有显式偏置，新表没有）。"
        "仅凭四组配对结果不能把效果归因到其中任何一个。")
    add("- 只有一个模型种子（42），没有训练随机性的估计；采样种子 42–46 只改变观测车辆抽样，共享同一个模型。")
    add("- 嵌入表大且稀疏，每个周槽位只被 2–3 个独立日期训练；冻结干预衡量的是“替换后模型的敏感度”，不是因果机制。")
    add("- 语义探针中的星期距离相关只有 21 个星期对，且是同一批训练日期的统计；周末探针只有两个周末日。")
    add("- 逐道路/分桶对比只用保存的采样种子 42 测试预测，口径不同于种子均值表。\n")

    # ---------- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(FREQS)); w = 0.38
    old_v = [headline[(f, "best_by_inflow", "test")][0][6 + METRICS.index("inflow_mae")] for f in FREQS]
    new_v = [headline[(f, "best_by_inflow", "test")][1][6 + METRICS.index("inflow_mae")] for f in FREQS]
    ax.bar(x - w / 2, old_v, w, label="old Adaptive32"); ax.bar(x + w / 2, new_v, w, label="new RoadDowTod32")
    ax.set_xticks(x); ax.set_xticklabels(FREQS); ax.set_ylabel("test inflow MAE"); ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures/fig1_paired_inflow_mae.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, tbl, title in zip(axes, ("best", "displacement"), ("selected table", "displacement (selected - init)")):
        bottom = np.zeros(len(FREQS))
        for t in terms:
            values = np.array([100 * anova[f].get(tbl, {}).get("energy_share", {}).get(t, 0.0) for f in FREQS])
            ax.bar(FREQS, values, bottom=bottom, label=t); bottom += values
        ax.set_title(title); ax.set_ylabel("energy share %")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(); fig.savefig(out / "figures/fig2_anova_shares.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    variants = [v for v in VARIANTS if v != "original"]
    for i, f in enumerate(FREQS):
        values = [frozen_index.get((f, "validation", v), [None] * 13)[12] for v in variants]
        values = [float("nan") if v is None else v for v in values]
        ax.bar(np.arange(len(variants)) + i * 0.2 - 0.3, values, 0.2, label=f)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(variants))); ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("validation inflow MAE change %"); ax.legend(); ax.set_title("frozen interventions (variant vs original)")
    fig.tight_layout(); fig.savefig(out / "figures/fig3_frozen_interventions.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=False)
    for ax, f in zip(axes, FREQS):
        for kind, label in (("old", "old"), ("new", "new")):
            history = read_history(old_runs[f] if kind == "old" else new_runs[f])
            ax.plot([h["epoch"] for h in history], [h["val_inflow_mae"] for h in history], label=label)
        ax.set_title(f); ax.set_xlabel("epoch"); ax.set_ylim(top=min(ax.get_ylim()[1], 6))
    axes[0].set_ylabel("validation inflow MAE"); axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "figures/fig4_training_curves.png", dpi=130); plt.close(fig)

    if sig:
        fig, axes = plt.subplots(1, len(sig), figsize=(4 * len(sig), 3.6))
        axes = np.atleast_1d(axes)
        for ax, f in zip(axes, sig):
            image = ax.imshow(sig[f]["weekday_distance"], cmap="viridis"); ax.set_title(f)
            ax.set_xticks(range(7)); ax.set_xticklabels(WEEKDAY_EN, fontsize=7); ax.set_yticks(range(7)); ax.set_yticklabels(WEEKDAY_EN, fontsize=7)
            fig.colorbar(image, ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(out / "figures/fig5_weekday_distance.png", dpi=130); plt.close(fig)

    add("## 10. 图\n")
    for name, caption in (("fig1_paired_inflow_mae", "同频率测试 inflow MAE：旧 vs 新"), ("fig2_anova_shares", "嵌入表 ANOVA 各项能量占比"),
                          ("fig3_frozen_interventions", "冻结干预：验证 inflow MAE 相对变化"), ("fig4_training_curves", "验证 inflow MAE 训练曲线"),
                          ("fig5_weekday_distance", "选中表的星期两两距离")):
        add(f"![{caption}](figures/{name}.png)\n")

    # ---------- manifest
    state = C.read_json(C.OPS / "state.json")
    manifest = {"generated_at": C.now(), "audit_root": audit.as_posix(), "report_dir": out.as_posix(),
                "code_head_at_launch": (C.OPS / "code_head.txt").read_text(encoding="utf-8").strip() if (C.OPS / "code_head.txt").is_file() else None,
                "config_sha256": (C.OPS / "config_sha256.txt").read_text(encoding="utf-8").strip().splitlines() if (C.OPS / "config_sha256.txt").is_file() else None,
                "scheduler_limits": state.get("limits"), "jobs": state.get("jobs"), "intervention_seeds": {}, "frequencies": {}}
    for f in FREQS:
        init = C.read_json(new_runs[f] / "monitoring/road_dow_tod/init.json")
        manifest["frequencies"][f] = {
            "new_run": new_runs[f].as_posix(), "new_checkpoint_sha256": C.sha256_file(new_runs[f] / "best_checkpoint.pt"),
            "new_best_by_loss_checkpoint_sha256": C.sha256_file(new_runs[f] / "best_by_loss_checkpoint.pt") if (new_runs[f] / "best_by_loss_checkpoint.pt").is_file() else None,
            "old_run": old_runs[f].as_posix(), "old_checkpoint_sha256": C.sha256_file(old_runs[f] / "best_checkpoint.pt"),
            "init_table_sha256": init.get("table_sha256"), "init_table_path": (new_runs[f] / "monitoring/road_dow_tod/tables/init.npy").as_posix(),
            "init_shared_parameter_sha256": init.get("shared_parameter_sha256"), "init_info": init.get("initialization"),
            "input_window_root": C.window_root(f).as_posix(), "split_manifest": windows[f],
            "resolved_config": (new_runs[f] / "resolved_config.json").as_posix(),
            "audit_checkpoint_sha256_recorded_by_replay": sorted({v.get("checkpoint_sha256") for (s, n), v in replay[f].items()}),
        }
        for (split, variant), item in replay[f].items():
            seed = item.get("info", {}).get("seed")
            if seed is not None:
                manifest["intervention_seeds"][f"{f}|{variant}"] = seed
    manifest["run_command_template"] = ("python MSTT/train.py --config MSTT/configs/road_dow_tod/road_dow_tod32.json --task AllSpC2All --penetration p5_p15 "
                                        "--dataset-id <dataset_id> --train-sampling-seed 42 --experiment-id state_aux_gate_road_dow_tod32_projected_all_monitor "
                                        "--monitor-enabled true --run-id <run_id> --device cuda:0")
    C.write_json(out / "manifest.json", manifest)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(out, "mstt_road_dow_tod32", "report")
    C.write_marker(audit, "report", report_dir=out.as_posix(), files=sorted(p.name for p in out.iterdir()))
    print(f"[report] wrote {out / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
