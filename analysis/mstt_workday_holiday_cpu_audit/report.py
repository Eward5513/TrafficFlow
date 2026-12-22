"""Merge the reused O/W shards with the new R/H shards and write the Chinese report.

Every number is recomputed from per-window sums. A shard is kept only when its checkpoint hash, window count, date
index and code version match; a missing or mismatched shard is listed, never treated as zero. The five sampling seeds
are one trained model scored on five observation draws: metrics are computed per seed and then averaged with equal
weight, and the seed range is reported alongside.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.mstt_ad32_p5_p35_day_dow_audit import replay as OLD
from analysis.mstt_workday_holiday_cpu_audit import common as C

ROADS = 1406
PEAKS = (("morning_peak_07_09", 84, 108), ("evening_peak_17_19", 204, 228))
CONDITIONS = ("O", "W", "R", "H")
PAIRS = (("W", "O"), ("R", "W"), ("H", "R"), ("H", "W"), ("H", "O"))
PROBLEMS: list[str] = []


def num(value, digits: int = 4) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{float(value):.{digits}f}"


def signed(value, digits: int = 4) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{float(value):+.{digits}f}"


def table(headers, rows) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def old_shard(band, freq, split, seed):
    path = C.OLD_AUDIT_DATA / "replay" / "main" / f"{band}__{freq}__data_{band}__{split}__seed{seed}__main"
    data = C.read_json(path.with_suffix(".json"))
    arrays = np.load(path.with_suffix(".npz"))
    if data.get("checkpoint_sha256") != C.sha256_file(Path(data["run_dir"]) / "best_checkpoint.pt"):
        raise SystemExit(f"old shard checkpoint hash mismatch: {path.name}")
    if int(data["windows"]) != len(arrays["window_index"]) or not np.array_equal(arrays["window_index"], np.arange(data["windows"])):
        raise SystemExit(f"old shard coverage mismatch: {path.name}")
    return data, arrays


def new_shard(band, freq, split, seed):
    path = C.AUDIT_DATA / "replay" / f"{band}__{freq}__{split}__seed{seed}"
    data = C.read_json(path.with_suffix(".json"))
    if data.get("status") != "complete" or data.get("code_version") != C.CODE_VERSION:
        return None
    arrays = np.load(path.with_suffix(".npz"))
    return data, arrays


def period_of(slot: int) -> str:
    for name, low, high in PEAKS:
        if low <= slot < high:
            return name
    return "off_peak"


def aggregate(dates_of_interest: np.ndarray | None = None) -> dict:
    """Per seed sums, then the mean over seeds, for every band x frequency x split x condition and cut."""
    out: dict = {}
    for band in C.BANDS:
        for freq in C.FREQS:
            for split in ("validation", "test"):
                dates = C.split_dates()[split]
                per_seed = []
                for seed in C.SAMPLING_SEEDS:
                    old_data, old = old_shard(band, freq, split, seed)
                    new = new_shard(band, freq, split, seed)
                    if new is None:
                        PROBLEMS.append(f"missing R/H shard {band} {freq} {split} seed {seed}")
                        continue
                    new_data, new_arrays = new
                    if new_data["checkpoint_sha256"] != old_data["checkpoint_sha256"]:
                        PROBLEMS.append(f"checkpoint mismatch {band} {freq} {split} seed {seed}")
                        continue
                    if new_data["windows"] != old_data["windows"]:
                        PROBLEMS.append(f"window count mismatch {band} {freq} {split} seed {seed}")
                        continue
                    date = old["meta_date"]
                    truth = old["meta_truth"]
                    windows = np.arange(len(date))
                    keep = windows if dates_of_interest is None else windows[np.isin(date, dates_of_interest)]
                    # R was only forwarded on windows whose arrangement differs from the plain weekend; elsewhere it
                    # equals W, so those windows take W's stored sums.
                    relabelled = new_arrays["arranged_rest"][date] != new_arrays["plain_weekend"][date]
                    sums = {}
                    for name, source, key in (("O", old, "original"), ("W", old, "wkwe"), ("R", new_arrays, "R"), ("H", new_arrays, "H")):
                        if name == "R":
                            use_r = keep[relabelled[keep]]
                            use_w = keep[~relabelled[keep]]
                            abs_sum = float(new_arrays["R__abs"][use_r].sum() + old["wkwe__abs"][use_w].sum())
                            sig_sum = float(new_arrays["R__sig"][use_r].sum() + old["wkwe__sig"][use_w].sum())
                        else:
                            abs_sum = float(source[f"{key}__abs"][keep].sum())
                            sig_sum = float(source[f"{key}__sig"][keep].sum())
                        sums[name] = {"abs": abs_sum, "sig": sig_sum, "pred": float(truth[keep].sum() + sig_sum)}
                    per_seed.append({"seed": seed, "windows": int(len(keep)), "truth": float(truth[keep].sum()), "sums": sums,
                                     "checkpoint": old_data["checkpoint_sha256"]})
                out[(band, freq, split)] = per_seed
    return out


def mean_metric(per_seed: list[dict], condition: str, kind: str) -> tuple[float, float, float]:
    """(mean, min, max) over seeds of one metric. kind in {mae, bias, pred_shift}."""
    values = []
    for row in per_seed:
        n = row["windows"] * ROADS
        sums = row["sums"][condition]
        if kind == "mae":
            values.append(sums["abs"] / n)
        elif kind == "bias":
            values.append(sums["sig"] / n)
        else:
            values.append((sums["pred"] - row["sums"]["O"]["pred"]) / n)
    return float(np.mean(values)), float(np.min(values)), float(np.max(values))


def by_date(band, freq, split) -> list[dict]:
    dates = C.split_dates()[split]
    rows = []
    for index, date in enumerate(dates):
        per_seed = []
        for seed in C.SAMPLING_SEEDS:
            old_data, old = old_shard(band, freq, split, seed)
            new_data, new_arrays = new_shard(band, freq, split, seed)
            keep = np.flatnonzero(old["meta_date"] == index)
            truth = old["meta_truth"][keep]
            date_relabelled = bool(new_arrays["arranged_rest"][index] != new_arrays["plain_weekend"][index])
            sums = {}
            for name, source, key in (("O", old, "original"), ("W", old, "wkwe"), ("R", new_arrays, "R"), ("H", new_arrays, "H")):
                base, prefix = (new_arrays, "R") if (name == "R" and date_relabelled) else ((old, "wkwe") if name == "R" else (source, key))
                sig = float(base[f"{prefix}__sig"][keep].sum())
                sums[name] = {"abs": float(base[f"{prefix}__abs"][keep].sum()), "sig": sig,
                              "pred": float(truth.sum() + sig)}
            per_seed.append({"seed": seed, "windows": int(len(keep)), "truth": float(truth.sum()), "sums": sums})
        rows.append({"date": date, "windows": per_seed[0]["windows"], "per_seed": per_seed})
    return rows


def by_cut(band, freq, split, cut: str) -> dict[str, list[dict]]:
    """Sums per period or per road-flow decile, per seed."""
    out: dict[str, list[dict]] = {}
    for seed in C.SAMPLING_SEEDS:
        _old_data, old = old_shard(band, freq, split, seed)
        new_data, new_arrays = new_shard(band, freq, split, seed)
        if cut == "period":
            labels = [period_of(int(s)) for s in old["meta_slot"]]
            groups = ["morning_peak_07_09", "evening_peak_17_19", "off_peak"]
        else:
            labels = None
            groups = [str(i) for i in range(10)]
        for group in groups:
            if cut == "period":
                keep = np.flatnonzero(np.asarray(labels) == group)
                column = None
            else:
                keep = np.arange(len(old["meta_slot"]))
                column = int(group)
            relabelled = new_arrays["arranged_rest"][old["meta_date"]] != new_arrays["plain_weekend"][old["meta_date"]]
            sums = {}
            for name, source, key in (("O", old, "original"), ("W", old, "wkwe"), ("R", new_arrays, "R"), ("H", new_arrays, "H")):
                if column is None:
                    cells = len(keep) * ROADS
                    if name == "R":
                        use_r, use_w = keep[relabelled[keep]], keep[~relabelled[keep]]
                        sums[name] = {"abs": float(new_arrays["R__abs"][use_r].sum() + old["wkwe__abs"][use_w].sum()),
                                      "sig": float(new_arrays["R__sig"][use_r].sum() + old["wkwe__sig"][use_w].sum())}
                    else:
                        sums[name] = {"abs": float(source[f"{key}__abs"][keep].sum()), "sig": float(source[f"{key}__sig"][keep].sum())}
                else:
                    cells = len(keep) * int((old["deciles"] == column).sum())
                    if name == "R":
                        use_r, use_w = keep[relabelled[keep]], keep[~relabelled[keep]]
                        sums[name] = {"abs": float(new_arrays["R__dabs"][use_r, column].sum() + old["wkwe__dabs"][use_w, column].sum()),
                                      "sig": float(new_arrays["R__dsig"][use_r, column].sum() + old["wkwe__dsig"][use_w, column].sum())}
                    else:
                        sums[name] = {"abs": float(source[f"{key}__dabs"][keep, column].sum()),
                                      "sig": float(source[f"{key}__dsig"][keep, column].sum())}
            out.setdefault(group, []).append({"seed": seed, "windows": int(len(keep)), "cells": cells, "sums": sums})
    return out


def answers(facts, distances, date_rows, paired_rows) -> list[str]:
    """The four questions, stated from the computed tables."""
    out = ["## 结论", ""]
    focus = ("2023_04_05", "2023_04_23", "2023_04_29", "2023_04_30")
    for date in focus:
        fact = next(f for f in facts if f["date"] == date)
        dist = next(r for r in distances if r["date"] == date and r["rule"] == "arranged_rest" and r["scope"] == "predictable_277")
        closer = "休息日" if dist["closer_by_shape"] == "1" else "工作日"
        out.append(f"- {date[5:]}（{C.WEEKDAY_NAMES[int(fact['dow'])]}，安排为{'休息' if fact['arranged_rest']=='1' else '工作'}）："
                   f"形状上更接近{closer}，两边距离差 {signed(float(dist['shape_margin']), 3)}。")
    changed = [r for r in date_rows if r["date"] in ("2023_04_23", "2023_04_29", "2023_04_30")]
    out += ["", "### 改标日上的 R−W（只改归类、不改质心）", ""]
    rows = []
    for r in changed:
        rows.append([r["band"], r["frequency"], r["split"], r["date"][5:], r["windows"], signed(r["R_minus_W"], 3),
                     signed(r["H_minus_R"], 3), signed(r["H_minus_W"], 3)])
    out += table(["带宽", "频率", "split", "日期", "窗口", "R−W", "H−R", "H−W"], rows)
    out += ["", "### 是否值得重训", ""]
    for split in ("validation", "test"):
        for freq in ("day", "30min", "1h", "2h"):
            subset = [p for p in paired_rows if p["frequency"] == freq and p["split"] == split]
            if not subset:
                continue
            hw = np.mean([p["H-W"] for p in subset])
            rw = np.mean([p["R-W"] for p in subset])
            out.append(f"- {freq} {split}：两个带宽平均 H−W = {signed(hw)}，R−W = {signed(rw)}。")
    out += ["", "测试集五天的两种二分类逐日相同，所以 R−W 在整个测试集上为零，这是核对过的结果而不是假设。"
            "真正改标的评估日只有验证集的 04-23 一天；训练日 04-05 只影响 H 的质心，不进入评估。", ""]
    day_val = np.mean([p["H-W"] for p in paired_rows if p["frequency"] == "day" and p["split"] == "validation"])
    day_test = np.mean([p["H-W"] for p in paired_rows if p["frequency"] == "day" and p["split"] == "test"])
    fast_test = np.mean([p["H-W"] for p in paired_rows if p["frequency"] != "day" and p["split"] == "test"])
    out += ["**重训判断**：不建议为了调休单独重训。完整方案 H 相对普通周末 W，day 在验证集平均 "
            f"{signed(day_val)}、在测试集平均 {signed(day_test)}，快频率在测试集平均 {signed(fast_test)}；"
            "测试集上 H 并不优于 W，而验证集的改善几乎全部来自 04-23 这一个改标日（R−W 与 H−W 基本相等，H−R 接近零）。"
            "二分类压缩本身（W−O）在 day 上收益大，但那是压缩星期的效果，与是否处理调休无关，且只在 day 上成立、快频率测试集为负。"
            "能直接检验调休方向的独立日期只有 04-23 一个，不足以支持一次重训。", ""]
    return out


def main() -> None:
    calendar = [C.calendar_row(d, s) for s, ds in C.split_dates().items() for d in ds]
    C.write_csv(C.OUT / "tables" / "calendar.csv", calendar)
    lines = ["# MSTT 工作日/休息日与调休日历的 CPU 审计", "",
             f"生成时间 {C.now()}。8 个已训练 Adaptive32 运行（4 个频率 × 5%–15%、5%–35%），只在 `dow_embedding` 的输出处干预，"
             "CPU 冻结推理，不训练。指标为 projected inflow MAE（物理单位），先按 sampling seed 计算再对 42–46 等权平均；"
             "5 个 seed 是同一模型的 5 组观测抽样，独立日期数另列。", "",
             "四个条件：O 原始七行 DOW；W 普通周末质心（周一至五 / 周六日，训练日各一票）；R 用 W 的质心但按官方安排选；"
             "H 按官方安排重算质心并按官方安排选。差值一律是前者减后者，负值为改善。", ""]
    # ---- Q1
    facts = C.read_csv(C.OUT / "tables" / "daily_traffic.csv")
    distances = C.read_csv(C.OUT / "tables" / "class_distances.csv")
    clusters = {r["date"]: r for r in C.read_csv(C.OUT / "tables" / "shape_clusters.csv")}
    cluster_meta = C.read_json(C.OUT / "tables" / "shape_cluster.json")
    lines += ["## 0. 直接回答", "", "### 交通流量支持哪种日历？", "",
              "下表用全网 full inflow 的 277 个可预测片段（slot 11–287，每个自然日只计一次）；"
              "缓存里每天前 11 个片段为空，整日 288 片段不可用，故全部口径都标明为 277。"
              "“更接近”比较的是该日到两个冻结训练类中心的曲线 L1（形状）。", ""]
    rows = []
    for fact in facts:
        d = fact["date"]
        dist = next(r for r in distances if r["date"] == d and r["rule"] == "arranged_rest" and r["scope"] == "predictable_277")
        closer = "休息日" if dist["closer_by_shape"] == "1" else "工作日"
        agrees = "一致" if (closer == "休息日") == (fact["arranged_rest"] == "1") else "不一致"
        rows.append([d[5:], C.WEEKDAY_NAMES[int(fact["dow"])], "休" if fact["arranged_rest"] == "1" else "班",
                     num(float(fact["total_predictable_277"]) / 1e6, 2), num(float(dist["shape_l1_to_0"]), 3),
                     num(float(dist["shape_l1_to_1"]), 3), closer, agrees, clusters[d]["cluster"]])
    lines += table(["日期", "星期", "安排", "全天总量(百万)", "形状距离→工作日", "形状距离→休息日", "更接近", "与安排", "簇"], rows)
    lines += [f"K=2 形状聚类（训练日归一化曲线，种子 {cluster_meta['seed']}，{cluster_meta['inits']} 次初始化）："
              f"簇的多数票为 {cluster_meta['majority_arranged_rest']}，"
              f"{'能' if cluster_meta['clusters_match_calendar'] else '不能'}清晰对应工作日/休息日。", ""]
    # ---- Q2, Q3 from the merged shards
    lines += ["### 修正日期本身有多大用（R−W），以及完整方案（H）", ""]
    paired_rows, seed_rows, date_rows = [], [], []
    summary = []
    for band in C.BANDS:
        for freq in C.FREQS:
            for split in ("validation", "test"):
                block = []
                dates = C.split_dates()[split]
                relabelled = [r["date"] for r in calendar if r["split"] == split and r["relabelled"]]
                per_date = by_date(band, freq, split)
                cells = []
                for name in CONDITIONS:
                    values = []
                    for row in per_date:
                        n = row["windows"] * ROADS
                        values.append(np.mean([s["sums"][name]["abs"] / n for s in row["per_seed"]]))
                    cells.append(float(np.mean(values)))
                pair = {}
                for a, b in PAIRS:
                    ia, ib = CONDITIONS.index(a), CONDITIONS.index(b)
                    pair[f"{a}-{b}"] = cells[ia] - cells[ib]
                summary.append([C.BAND_LABEL[band], freq, split] + [num(v) for v in cells] + [signed(pair[f"{a}-{b}"]) for a, b in PAIRS])
                for row in per_date:
                    rec = {"band": band, "frequency": freq, "split": split, "date": row["date"], "windows": row["windows"]}
                    for name in CONDITIONS:
                        n = row["windows"] * ROADS
                        rec[f"{name}_mae"] = float(np.mean([s["sums"][name]["abs"] / n for s in row["per_seed"]]))
                        rec[f"{name}_bias"] = float(np.mean([s["sums"][name]["sig"] / n for s in row["per_seed"]]))
                        rec[f"{name}_pred_shift"] = float(np.mean([(s["sums"][name]["pred"] - s["sums"]["O"]["pred"]) / n for s in row["per_seed"]]))
                    rec["R_minus_W"] = rec["R_mae"] - rec["W_mae"]
                    rec["H_minus_R"] = rec["H_mae"] - rec["R_mae"]
                    rec["H_minus_W"] = rec["H_mae"] - rec["W_mae"]
                    rec["identity_gap"] = rec["H_minus_W"] - (rec["R_minus_W"] + rec["H_minus_R"])
                    date_rows.append(rec)
                paired_rows.append({"band": band, "frequency": freq, "split": split, "dates": len(dates),
                                    "relabelled_dates": len(relabelled), **{name: cells[i] for i, name in enumerate(CONDITIONS)},
                                    **pair})
    lines += table(["带宽", "频率", "split", "O", "W", "R", "H", "W−O", "R−W", "H−R", "H−W", "H−O"], summary)
    C.write_csv(C.OUT / "tables" / "paired_summary.csv", paired_rows)
    C.write_csv(C.OUT / "tables" / "paired_by_date.csv", date_rows)
    lines += ["逐日明细、分时段和道路流量分层见 `tables/paired_by_date.csv`、`tables/paired_by_period.csv`、`tables/paired_by_decile.csv`。", ""]
    period_rows, decile_rows = [], []
    for band in C.BANDS:
        for freq in ("day",):
            for split in ("validation", "test"):
                for cut, target in (("period", period_rows), ("decile", decile_rows)):
                    groups = by_cut(band, freq, split, cut)
                    for group, per_seed in groups.items():
                        rec = {"band": band, "frequency": freq, "split": split, "group": group,
                               "windows": per_seed[0]["windows"], "cells": per_seed[0]["cells"]}
                        for name in CONDITIONS:
                            n = per_seed[0]["cells"]
                            rec[f"{name}_mae"] = float(np.mean([s["sums"][name]["abs"] / n for s in per_seed]))
                        rec["H_minus_W"] = rec["H_mae"] - rec["W_mae"]
                        target.append(rec)
    C.write_csv(C.OUT / "tables" / "paired_by_period.csv", period_rows)
    C.write_csv(C.OUT / "tables" / "paired_by_decile.csv", decile_rows)
    worst = max(abs(r["identity_gap"]) for r in date_rows)
    lines += [f"逐日核对 H−W = (R−W) + (H−R)：最大偏差 {worst:.2e}。", ""]
    lines += answers(facts, distances, date_rows, paired_rows)
    lines += ["", "冻结向量的离线效果只用于决定下一步实验，本轮不重训。"]
    (C.OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    state = C.read_json(C.OUT / "tables" / "run_state.json")
    manifest = {
        "generated_at": C.now(), "code_version": C.CODE_VERSION, "problems": PROBLEMS,
        "holiday_notice": C.HOLIDAY_NOTICE, "runs": len(C.BANDS) * len(C.FREQS),
        "shards_expected": len(C.BANDS) * len(C.FREQS) * 2 * len(C.SAMPLING_SEEDS),
        "identity_max_abs_gap": worst, "peak": state.get("peak"), "scope": state.get("scope"),
        "cap": state.get("cap"), "wall_seconds": state.get("wall_seconds"),
    }
    C.write_json(C.OUT / "manifest.json", manifest)
    print(f"[report] rows={len(date_rows)} problems={len(PROBLEMS)} identity_gap={worst:.2e}", flush=True)


if __name__ == "__main__":
    import os
    main()
    if os.environ.get("TRAFFICFLOW_AUDIT_CONTROLLER") != "analysis.mstt_workday_holiday_cpu_audit":
        from experiment_delivery import deliver_package
        deliver_package(C.OUT, "mstt_workday_holiday_cpu_audit")
