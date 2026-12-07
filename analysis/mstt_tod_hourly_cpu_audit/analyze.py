"""Turn the replay shards into the paired tables. Seeds are aggregated per seed first, then averaged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.mstt_tod_hourly_cpu_audit import common as C

TABLES = C.OUT / "tables"
REPLAY = C.AUDIT_DATA / "replay"


def _shards():
    rows = []
    for band in C.BANDS:
        for freq in C.FREQS:
            for split in ("validation", "test"):
                for seed in C.SAMPLING_SEEDS:
                    path = REPLAY / f"{band}__{freq}__{split}__seed{seed}"
                    if path.with_suffix(".json").is_file():
                        rows.append((band, freq, split, seed, path))
    return rows


def _pair(mae, native):
    delta = mae - native
    return delta, (delta / native if native else np.nan)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    shards = _shards()
    runs, reconcile, paired, states = [], [], [], []
    for band in C.BANDS:
        for freq in C.FREQS:
            run = C.run_dir(freq, band)
            runs.append({"frequency": freq, "band": C.BAND_LABEL[band], "sampling_period": freq,
                         "native_tod_bin_minutes": 5, "run_id": run.name, "model_seed": 42, "train_sampling_seed": 42,
                         "checkpoint_sha256": C.sha256_file(run / "best_checkpoint.pt"), "run_dir": run.as_posix()})
    by_date, stratum = [], []
    for band, freq, split, seed, path in shards:
        meta = C.read_json(path.with_suffix(".json"))
        if meta.get("status") != "complete" or meta.get("code_version") != C.CODE_VERSION:
            continue
        reconcile.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "seed": seed,
                          "windows": meta["windows"], "roads": meta["roads"], "stored_inflow_mae": meta["stored_inflow_mae"],
                          "cpu_native_mae": meta["mae"][C.condition_key("O", "Native5")],
                          "reconcile_abs_gap": meta["reconcile_abs_gap"], "reconcile_ok": meta["reconcile_ok"],
                          "native_hook_max_abs": meta["checks"]["native_hook_max_abs"],
                          "lambda0_forward_max_abs": meta["checks"]["lambda0_forward_max_abs"],
                          "lambda1_forward_max_abs": meta["checks"]["lambda1_forward_max_abs"],
                          "saved_pred_max_abs": meta["checks"]["saved_pred_max_abs"],
                          "checkpoint_sha256": meta["checkpoint_sha256"], "seconds": meta["seconds"],
                          "affinity_count": meta["affinity_count"]})
        natives = {cal: meta["mae"][C.condition_key(cal, "Native5")] for cal in ("O", "H")}
        names = {"O": C.O_REPORT, "H": C.H_FORWARD}
        for cal, items in names.items():
            for name in items:
                source = C.ALIAS.get(name, name)
                key = C.condition_key(cal, source)
                mae = meta["mae"][key]
                delta, rel = _pair(mae, natives[cal])
                paired.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "seed": seed,
                               "calendar": cal, "condition": name, "mae": mae, "native_mae": natives[cal],
                               "delta": delta, "relative": rel, "windows": meta["windows"],
                               "cells": meta["windows"] * meta["roads"], "roads": meta["roads"]})
                for state, value in zip(C.STATE_NAMES, meta["state_mae"][key]):
                    states.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "seed": seed,
                                   "calendar": cal, "condition": name, "state": state, "mae": value})
        z = np.load(path.with_suffix(".npz"))
        dates = meta["dates"]
        roads = meta["roads"]
        slot = z["meta_slot"]
        for cal, items in (("O", ("Native5", "Block30", "Block60", "Interp60", "Block120")),
                           ("H", C.H_FORWARD)):
            for name in items:
                key = C.condition_key(cal, name)
                native = C.condition_key(cal, "Native5")
                for index, date in enumerate(dates):
                    mask = z["meta_date"] == index
                    cells = int(mask.sum()) * roads
                    mae = float(z[f"{key}__abs"][mask].sum() / cells)
                    base = float(z[f"{native}__abs"][mask].sum() / cells)
                    by_date.append({"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "seed": seed,
                                    "date": date, "weekday": C.WEEKDAY_NAMES[C.weekday_of(date)],
                                    "calendar": cal, "condition": name, "mae": mae, "native_mae": base,
                                    "delta": mae - base, "windows": int(mask.sum()), "cells": cells})
        _strata(z, meta, band, freq, split, seed, stratum)
        z.close()
    C.write_csv(TABLES / "runs.csv", runs)
    C.write_csv(TABLES / "replay_reconcile.csv", reconcile)
    C.write_csv(TABLES / "paired_by_seed.csv", paired)
    C.write_csv(TABLES / "state_by_seed.csv", states)
    C.write_csv(TABLES / "paired_by_date.csv", by_date)
    C.write_csv(TABLES / "stratum.csv", stratum)
    _summaries(pd.DataFrame(paired), pd.DataFrame(by_date), pd.DataFrame(stratum))
    print(f"[analyze] shards={len(reconcile)}", flush=True)


def _strata(z, meta, band, freq, split, seed, rows):
    roads = meta["roads"]
    slot = z["meta_slot"]
    period = np.array([C.period_of(int(s)) for s in slot])
    pairs = (("Block60", "Native5"), ("Interp60", "Block60"))
    groups = {
        "daytype": np.where(z["meta_rest"] == 1, "rest", "work"),
        "phase": np.array([f"slot_{int(p):02d}" for p in z["meta_phase"]]),
        "period": period,
        "history_crosses_hour": np.where(z["meta_cross"] == 1, "cross", "inside"),
        "target_near_hour": np.where(z["meta_near"] == 1, "near", "middle"),
    }
    for cal in ("O", "H"):
        for cond, ref in pairs:
            if cond not in C.H_FORWARD and cal == "H":
                continue
            if cond not in ("Native5", "Block60", "Interp60", "Block30", "Block120") and cal == "H":
                continue
            left = C.condition_key(cal, cond)
            right = C.condition_key(cal, ref)
            total_cells = len(slot) * roads
            total_delta = (z[f"{left}__abs"].sum() - z[f"{right}__abs"].sum()) / total_cells
            for kind, labels in groups.items():
                for label in sorted(set(labels)):
                    mask = labels == label
                    cells = int(mask.sum()) * roads
                    if cells == 0:
                        continue
                    mae_l = float(z[f"{left}__abs"][mask].sum() / cells)
                    mae_r = float(z[f"{right}__abs"][mask].sum() / cells)
                    bias_l = float(z[f"{left}__sig"][mask].sum() / cells)
                    bias_r = float(z[f"{right}__sig"][mask].sum() / cells)
                    delta = mae_l - mae_r
                    rows.append(_stratum_row(freq, band, split, seed, cal, cond, ref, kind, label, cells, total_cells,
                                             mae_l, mae_r, delta, bias_l - bias_r, (cells / total_cells) * delta, total_delta))
            for k in range(10):
                cells = len(slot) * int((z["deciles"] == k).sum())
                mae_l = float(z[f"{left}__dabs"][:, k].sum() / cells)
                mae_r = float(z[f"{right}__dabs"][:, k].sum() / cells)
                bias_l = float(z[f"{left}__dsig"][:, k].sum() / cells)
                bias_r = float(z[f"{right}__dsig"][:, k].sum() / cells)
                delta = mae_l - mae_r
                rows.append(_stratum_row(freq, band, split, seed, cal, cond, ref, "decile", str(k), cells, total_cells,
                                         mae_l, mae_r, delta, bias_l - bias_r, (cells / total_cells) * delta, total_delta))
            for label, abs_name, sig_name, n_name in (("zero", "zabs", "zsig", "zn"), ("positive", "pabs", "psig", "pn")):
                cells = float(z[f"{left}__{n_name}"].sum())
                if cells == 0:
                    continue
                mae_l = float(z[f"{left}__{abs_name}"].sum() / cells)
                mae_r = float(z[f"{right}__{abs_name}"].sum() / cells)
                bias_l = float(z[f"{left}__{sig_name}"].sum() / cells)
                bias_r = float(z[f"{right}__{sig_name}"].sum() / cells)
                delta = mae_l - mae_r
                rows.append(_stratum_row(freq, band, split, seed, cal, cond, ref, "observed_inflow", label, cells,
                                         total_cells, mae_l, mae_r, delta, bias_l - bias_r, (cells / total_cells) * delta, total_delta))


def _stratum_row(freq, band, split, seed, cal, cond, ref, kind, label, cells, total, mae_l, mae_r, delta, bias_change, contribution, total_delta):
    return {"frequency": freq, "band": C.BAND_LABEL[band], "split": split, "seed": seed, "calendar": cal,
            "condition": cond, "reference": ref, "stratum": kind, "level": label, "cells": cells,
            "mae": mae_l, "mae_reference": mae_r, "delta": delta, "bias_change": bias_change,
            "contribution": contribution, "total_delta": total_delta}


def _mean(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    value = [c for c in df.columns if c not in keys + ["seed"]]
    out = df.groupby(keys, dropna=False)[value].mean().reset_index()
    counts = df.groupby(keys, dropna=False)["seed"].nunique().rename("seeds")
    return out.merge(counts, on=keys)


def _summaries(paired: pd.DataFrame, by_date: pd.DataFrame, stratum: pd.DataFrame) -> None:
    if paired.empty:
        return
    summary = _mean(paired, ["frequency", "band", "split", "calendar", "condition"])
    C.write_csv(TABLES / "paired_summary.csv", summary.to_dict("records"))
    main_names = ["Native5", "Block30", "Block60", "Interp60"]
    main = summary[summary.condition.isin(main_names)]
    C.write_csv(TABLES / "hourly_main.csv", main.to_dict("records"))
    inter = []
    for keys, g in paired.groupby(["frequency", "band", "split", "seed"]):
        def delta(cal, cond):
            row = g[(g.calendar == cal) & (g.condition == cond)]
            return float(row["delta"].iloc[0])
        inter.append({"frequency": keys[0], "band": keys[1], "split": keys[2], "seed": keys[3],
                      "O_block60": delta("O", "Block60"), "H_block60": delta("H", "Block60"),
                      "interaction": delta("H", "Block60") - delta("O", "Block60")})
    C.write_csv(TABLES / "interaction_by_seed.csv", inter)
    inter_df = pd.DataFrame(inter)
    C.write_csv(TABLES / "interaction.csv", _mean(inter_df, ["frequency", "band", "split"]).to_dict("records"))
    if not by_date.empty:
        C.write_csv(TABLES / "by_date.csv", _mean(by_date, ["frequency", "band", "split", "date", "weekday", "calendar", "condition"]).to_dict("records"))
        kept = by_date[(by_date.frequency == "day") & (by_date.split == "test") & (by_date.date != "2023_04_26")]
        day = by_date[(by_date.frequency == "day") & (by_date.condition == "Block60")]
        C.write_csv(TABLES / "day_block60_by_date.csv", _mean(day, ["band", "split", "date", "weekday", "calendar"]).to_dict("records"))
        without = []
        for keys, g in kept[kept.condition == "Block60"].groupby(["frequency", "band", "split", "calendar", "seed"]):
            cells = g["cells"].sum()
            # reconstruct the absolute error from mae * cells, then drop 04-26 by using the already filtered frame
            mae = np.average(g["mae"], weights=g["cells"])
            native = np.average(g["native_mae"], weights=g["cells"])
            without.append({"frequency": keys[0], "band": keys[1], "split": keys[2], "calendar": keys[3], "seed": keys[4],
                            "mae": mae, "native_mae": native, "delta": mae - native, "cells": cells, "dates": g["date"].nunique()})
        if without:
            C.write_csv(TABLES / "without_0426_by_seed.csv", without)
            C.write_csv(TABLES / "without_0426.csv", _mean(pd.DataFrame(without), ["frequency", "band", "split", "calendar"]).to_dict("records"))
    if not stratum.empty:
        C.write_csv(TABLES / "stratum_summary.csv", _mean(stratum, ["frequency", "band", "split", "calendar", "condition", "reference", "stratum", "level"]).to_dict("records"))


if __name__ == "__main__":
    main()
