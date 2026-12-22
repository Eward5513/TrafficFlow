"""Stage 2: recompute the eight headline scores, the two gaps, the selection records and the old frozen DOW evidence.

Inputs are the saved ``*_sampling_metrics.json``, the saved per-seed prediction files and the training history.
Nothing is trained and no checkpoint is loaded here. Outputs (``tables/``):
``headline_reproduction.csv``  per run x split x sampling seed: stored vs recomputed inflow MAE, counts
``main_scores.csv``            eight runs x split: mean/std over the five sampling seeds at raw precision
``gaps.csv``                   wide-minus-narrow per frequency and day-minus-fast-mean per band (+ per seed)
``training_curves.csv``        per run x epoch: train supervised MAE, validation inflow MAE, selection flags
``selection_checkpoints.csv``  best_by_inflow vs best_by_loss test inflow MAE and the day gap on each checkpoint
``historical_dow_5_15.csv``    old frozen DOW interventions (5%-15%, validation) from the spatiotemporal audit
"""

from __future__ import annotations

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

import numpy as np  # noqa: E402

TABLES = C.OUT / "tables"
FAST = ("30min", "1h", "2h")


def stored_per_seed(freq: str, band: str, split: str) -> dict:
    name = "validation_sampling_metrics.json" if split == "validation" else "test_sampling_metrics.json"
    data = C.read_json(C.run_dir(freq, band) / name)
    assert data.get("std_ddof") == 1
    return {int(s): float(v["inflow_mae"]) for s, v in data["per_seed"].items()}


def recompute_from_predictions(freq: str, band: str, split: str, seed: int) -> dict:
    path = C.run_dir(freq, band) / "predictions" / f"seed_{seed}" / f"{split}.npz"
    with np.load(path) as z:
        pred = np.asarray(z["y_pred_raw"], dtype=np.float64)[:, 0, :, 0]
        true = np.asarray(z["y_raw"], dtype=np.float64)[:, 0, :, 0]
        true2 = np.asarray(z["y_true_raw"], dtype=np.float64)[:, 0, :, 0]
        slot = np.asarray(z["target_slot"], dtype=np.int64)
        dow = np.asarray(z["day_index"], dtype=np.int64)
    return {"windows": int(pred.shape[0]), "roads": int(pred.shape[1]), "mae": float(np.abs(pred - true).mean()),
            "labels_equal": bool(np.array_equal(true, true2)), "slots_min": int(slot.min()), "slots_max": int(slot.max()),
            "weekdays": sorted(set(int(x) for x in dow))}


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    rows, scores = [], {}
    for freq in C.FREQS:
        for band in C.BANDS:
            for split in ("validation", "test"):
                stored = stored_per_seed(freq, band, split)
                mine = {}
                for seed in C.SAMPLING_SEEDS:
                    rec = recompute_from_predictions(freq, band, split, seed)
                    mine[seed] = rec["mae"]
                    rows.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "sampling_seed": seed,
                                 "stored_inflow_mae": stored[seed], "recomputed_inflow_mae": rec["mae"],
                                 "abs_diff": abs(stored[seed] - rec["mae"]), "windows": rec["windows"], "roads": rec["roads"],
                                 "cells": rec["windows"] * rec["roads"], "labels_equal": rec["labels_equal"],
                                 "target_slot_range": f"{rec['slots_min']}-{rec['slots_max']}",
                                 "weekdays": " ".join(C.WEEKDAY_NAMES[w] for w in rec["weekdays"])})
                vals = np.array([stored[s] for s in C.SAMPLING_SEEDS])
                scores[(freq, band, split)] = vals
    C.write_csv(TABLES / "headline_reproduction.csv", rows)
    main_rows = []
    for (freq, band, split), v in scores.items():
        main_rows.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "run_id": C.run_id(freq, band),
                          "mean_over_seeds_inflow_mae": v.mean(), "std_ddof1": v.std(ddof=1),
                          **{f"seed_{s}": v[i] for i, s in enumerate(C.SAMPLING_SEEDS)},
                          "rounded_3": round(v.mean(), 3),
                          "historical_3": C.HISTORICAL[freq][band] if split == "test" else None,
                          "matches_historical_to_rounding": (abs(round(v.mean(), 3) - C.HISTORICAL[freq][band]) < 1e-9) if split == "test" else None})
    C.write_csv(TABLES / "main_scores.csv", main_rows)

    gap_rows = []
    for split in ("validation", "test"):
        wide_minus_narrow = {f: scores[(f, "p5_p35", split)] - scores[(f, "p5_p15", split)] for f in C.FREQS}
        for f in C.FREQS:
            g = wide_minus_narrow[f]
            gap_rows.append({"split": split, "quantity": f"wide-narrow {f}", "mean": g.mean(), "std_ddof1": g.std(ddof=1),
                             **{f"seed_{s}": g[i] for i, s in enumerate(C.SAMPLING_SEEDS)},
                             "historical": C.HISTORICAL[f]["gap"] if split == "test" else None})
        day_minus_fast = {}
        for band in C.BANDS:
            fast = np.mean([scores[(f, band, split)] for f in FAST], axis=0)
            day_minus_fast[band] = scores[("day", band, split)] - fast
            g = day_minus_fast[band]
            gap_rows.append({"split": split, "quantity": f"day-mean(30min,1h,2h) {C.BAND_LABEL[band]}", "mean": g.mean(),
                             "std_ddof1": g.std(ddof=1), **{f"seed_{s}": g[i] for i, s in enumerate(C.SAMPLING_SEEDS)}})
        g = day_minus_fast["p5_p35"] - day_minus_fast["p5_p15"]
        gap_rows.append({"split": split, "quantity": "diff of day-minus-fast (5%-35% minus 5%-15%)", "mean": g.mean(),
                         "std_ddof1": g.std(ddof=1), **{f"seed_{s}": g[i] for i, s in enumerate(C.SAMPLING_SEEDS)}})
        fastgap = np.mean([wide_minus_narrow[f] for f in FAST], axis=0)
        gap_rows.append({"split": split, "quantity": "wide-narrow mean(30min,1h,2h)", "mean": fastgap.mean(),
                         "std_ddof1": fastgap.std(ddof=1), **{f"seed_{s}": fastgap[i] for i, s in enumerate(C.SAMPLING_SEEDS)}})
        four = np.mean([wide_minus_narrow[f] for f in C.FREQS], axis=0)
        gap_rows.append({"split": split, "quantity": "wide-narrow mean of four frequencies", "mean": four.mean(),
                         "std_ddof1": four.std(ddof=1), **{f"seed_{s}": four[i] for i, s in enumerate(C.SAMPLING_SEEDS)}})
    C.write_csv(TABLES / "gaps.csv", gap_rows)

    curves, sel = [], []
    for freq in C.FREQS:
        hist = {}
        for band in C.BANDS:
            d = C.run_dir(freq, band)
            hist[band] = C.read_json(d / "training_history.json")
            best = min(hist[band], key=lambda r: float(r["val_inflow_mae"]))
            for r in hist[band]:
                curves.append({"frequency": freq, "band": C.BAND_LABEL[band], "epoch_zero_based": int(r["epoch"]),
                               "train_supervised_mae": r["train_supervised_mae"], "train_loss": r["train_loss"],
                               "val_inflow_mae": r["val_inflow_mae"], "val_mae": r["val_mae"],
                               "is_best_by_inflow": int(r["epoch"]) == int(best["epoch"]), "learning_rate": r["learning_rate"],
                               **{f"val_seed_{s}": r.get(f"validation_seed_{s}_mae") for s in C.SAMPLING_SEEDS}})
        cmp_ = {b: C.read_json(C.run_dir(freq, b) / "checkpoint_comparison.json") for b in C.BANDS}
        for kind in ("best_by_inflow", "best_by_loss"):
            row = {"frequency": freq, "checkpoint": kind}
            for b in C.BANDS:
                row[f"epoch_one_based_{b}"] = cmp_[b][kind]["epoch_no"]
                row[f"val_inflow_mae_{b}"] = cmp_[b][kind]["validation_inflow_mae"]
                row[f"test_inflow_mae_{b}"] = cmp_[b][kind]["test"]["mean"]["inflow_mae"]
            row["test_gap_wide_minus_narrow"] = row["test_inflow_mae_p5_p35"] - row["test_inflow_mae_p5_p15"]
            row["val_gap_wide_minus_narrow"] = row["val_inflow_mae_p5_p35"] - row["val_inflow_mae_p5_p15"]
            sel.append(row)
    C.write_csv(TABLES / "training_curves.csv", curves)
    for kind in ("best_by_inflow", "best_by_loss"):
        fast = {b: np.mean([r[f"test_inflow_mae_{b}"] for r in sel if r["checkpoint"] == kind and r["frequency"] in FAST]) for b in C.BANDS}
        day = next(r for r in sel if r["checkpoint"] == kind and r["frequency"] == "day")
        sel.append({"frequency": "day-minus-fast-mean", "checkpoint": kind,
                    "test_inflow_mae_p5_p15": day["test_inflow_mae_p5_p15"] - fast["p5_p15"],
                    "test_inflow_mae_p5_p35": day["test_inflow_mae_p5_p35"] - fast["p5_p35"],
                    "test_gap_wide_minus_narrow": (day["test_inflow_mae_p5_p35"] - fast["p5_p35"]) - (day["test_inflow_mae_p5_p15"] - fast["p5_p15"])})
    C.write_csv(TABLES / "selection_checkpoints.csv", sel)

    # old frozen DOW interventions on the 5%-15% models (validation split, five sampling seeds)
    from experiment_archive import evidence
    src = evidence("analysis/mstt_spatiotemporal_representation_audit/frozen_intervention_results.csv")
    table = C.read_csv(src)
    out = []
    for iv in sorted({r["intervention_id"] for r in table if r["intervention_id"].startswith("dow_") or r["intervention_id"] == "identity"}):
        row = {"intervention": iv}
        for freq in C.FREQS:
            ref = {int(r["sampling_seed"]): float(r["inflow_mae"]) for r in table if r["frequency"] == freq and r["intervention_id"] == "identity" and r["tier"] == "full"}
            cur = {int(r["sampling_seed"]): float(r["inflow_mae"]) for r in table if r["frequency"] == freq and r["intervention_id"] == iv and r["tier"] in ("full", "screen")}
            seeds = sorted(set(ref) & set(cur))
            if seeds:
                row[f"{freq}_mean_mae"] = float(np.mean([cur[s] for s in seeds]))
                row[f"{freq}_delta"] = float(np.mean([cur[s] - ref[s] for s in seeds]))
                row[f"{freq}_seeds"] = len(seeds)
        deltas = [row[f"{f}_delta"] for f in C.FREQS if f"{f}_delta" in row]
        row["four_frequency_mean_delta"] = float(np.mean(deltas)) if len(deltas) == 4 else None
        out.append(row)
    ident = {f: np.mean([stored_per_seed(f, "p5_p15", "validation")[s] for s in C.SAMPLING_SEEDS]) for f in C.FREQS}
    for row in out:
        if row["intervention"] == "identity":
            row["note"] = "identity vs stored validation inflow MAE per frequency: " + ", ".join(
                f"{f} {row[f'{f}_mean_mae']:.4f}/{ident[f]:.4f}" for f in C.FREQS)
    C.write_csv(TABLES / "historical_dow_5_15.csv", out)
    print("[reproduce] done", flush=True)


if __name__ == "__main__":
    main()
