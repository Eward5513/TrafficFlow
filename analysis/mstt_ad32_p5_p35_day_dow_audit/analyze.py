"""Stage 5: turn the replay shards into the paired tables of the audit.

All numbers are inflow MAE of the conservation-projected prediction in physical units. A window's
cell count is ``1406`` roads. For every statistic the sampling seeds are aggregated like the original
protocol: per-seed first (cells-weighted inside the seed), then the arithmetic mean over the five seeds.
Contributions use the seed's own cell shares, so they add up exactly to the seed's gap before averaging.
"""

from __future__ import annotations

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TABLES = C.OUT / "tables"
REPLAY = C.AUDIT_DATA / "replay"
ROADS = 1406
FAST = ("30min", "1h", "2h")
IVS = ("original", "mean", "zero", "wkwe")
PERIODS = {"morning_peak_07_09": (84, 108), "evening_peak_17_19": (204, 228)}
P_EDGES = [0.0, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40]
SEEDS = C.SAMPLING_SEEDS


def period_of(slot: np.ndarray) -> np.ndarray:
    out = np.full(slot.shape, "off_peak", dtype=object)
    for name, (lo, hi) in PERIODS.items():
        out[(slot >= lo) & (slot < hi)] = name
    return out


def p_bin_label(p: np.ndarray) -> np.ndarray:
    idx = np.clip(np.digitize(p, P_EDGES[1:-1]), 0, len(P_EDGES) - 2)
    return np.array([f"{P_EDGES[i]:.3f}-{P_EDGES[i + 1]:.3f}" for i in idx], dtype=object)


class Store:
    """Lazy access to the replay shards."""

    def __init__(self) -> None:
        self.meta: dict = {}
        for path in sorted(REPLAY.glob("*/*.json")):
            m = C.read_json(path)
            self.meta[(path.parent.name, m["model_band"], m["freq"], m["data_band"], m["split"], m["seed"])] = (path, m)

    def has(self, group, model_band, freq, data_band, split) -> bool:
        return all((group, model_band, freq, data_band, split, s) in self.meta for s in SEEDS)

    def frame(self, group, model_band, freq, data_band, split):
        """DataFrame with one row per (seed, window) and per-iv numpy arrays aligned with it."""
        dates = C.split_dates(freq)[split]
        frames, arrays = [], {}
        for seed in SEEDS:
            path, m = self.meta[(group, model_band, freq, data_band, split, seed)]
            z = np.load(path.with_suffix(".npz"))
            n = len(z["meta_slot"])
            df = pd.DataFrame({"seed": seed, "date_idx": z["meta_date"], "weekday": z["meta_weekday"], "slot": z["meta_slot"],
                               "truth": z["meta_truth"], "obs": z["meta_obs"], "zero_obs": z["meta_zero_obs_flow_roads"],
                               "truth_nz": z["meta_truth_nonzero_roads"]})
            df["date"] = [dates[i] for i in df["date_idx"]]
            df["hour"] = df["slot"] // 12
            df["period"] = period_of(df["slot"].to_numpy())
            df["p_win"] = df["obs"] / df["truth"].where(df["truth"] > 0)
            for iv in m["ivs"]:
                for key in ("abs", "sig", "sh_sig", "sh_abs"):
                    df[f"{iv}__{key}"] = z[f"{iv}__{key}"]
                for key in ("dabs", "dsig", "dsh"):
                    arrays.setdefault(iv, {}).setdefault(key, []).append(z[f"{iv}__{key}"])
            arrays.setdefault("deciles", z["deciles"])
            frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        for iv in list(arrays):
            if iv == "deciles":
                continue
            for key in list(arrays[iv]):
                arrays[iv][key] = np.concatenate(arrays[iv][key])
        weekday_ok = all(C.weekday_of(d) == w for d, w in zip(df["date"], df["weekday"]))
        if not weekday_ok:
            raise RuntimeError("window dates do not match weekdays")
        return df, arrays


def seed_mean(df: pd.DataFrame, by: list[str], cols: list[str], extra=None) -> pd.DataFrame:
    """Per-seed sums -> per-seed cell-weighted metric -> mean over seeds. ``cols`` are per-window sums over roads."""
    g = df.groupby(["seed", *by], observed=True)
    s = g[cols].sum()
    n = g.size().rename("windows")
    s = s.join(n)
    s["cells"] = s["windows"] * ROADS
    for c in cols:
        s[c + "_per_cell"] = s[c] / s["cells"]
    return s


def mean_over_seeds(s: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return s.groupby(by, observed=True).mean()


# ------------------------------------------------------------------------------------------------ reconciliation
def reconcile(store: Store) -> list[dict]:
    rows = []
    for (group, mb, freq, db, split, seed), (path, m) in sorted(store.meta.items()):
        if group != "main":
            continue
        rows.append({"group": group, "model_band": mb, "freq": freq, "split": split, "seed": seed, "windows": m["windows"],
                     "cpu_original_inflow_mae": m["inflow_mae"]["original"], "stored_inflow_mae": m["stored_inflow_mae"],
                     "abs_gap": m["reconcile_abs_gap"], "noop_hook_bitwise_equal": m["checks"]["noop_equal"],
                     "cpu_vs_saved_pred_max_abs_first_batch": m["checks"]["original_vs_saved_max_abs"],
                     "x_recompute_max_abs": m["checks"]["x_recompute_max_abs"], "checkpoint_sha256": m["checkpoint_sha256"],
                     "seconds": round(m["seconds"], 1)})
    return rows


# ------------------------------------------------------------------------------------------------ gap decomposition
def gap_tables(store: Store, split: str, freq: str, iv: str = "original"):
    """Wide-minus-narrow gap of one frequency decomposed by date, period, hour (same windows by construction)."""
    dn, an = store.frame("main", "p5_p15", freq, "p5_p15", split)
    dw, aw = store.frame("main", "p5_p35", freq, "p5_p35", split)
    out = {}
    cols = [f"{iv}__abs", f"{iv}__sig"]
    for by in (["date"], ["period"], ["hour"], ["date", "period"], ["weekday"]):
        sn = seed_mean(dn, by, cols)
        sw = seed_mean(dw, by, cols)
        total_cells = dn.groupby("seed").size() * ROADS
        res = []
        sn = sn.reset_index()
        sw = sw.reset_index()
        merged = sn.merge(sw, on=["seed", *by], suffixes=("_n", "_w"))
        merged["total_cells"] = merged["seed"].map(total_cells)
        merged["share_cells"] = merged["cells_n"] / merged["total_cells"]
        merged["mae_n"] = merged[f"{iv}__abs_per_cell_n"]
        merged["mae_w"] = merged[f"{iv}__abs_per_cell_w"]
        merged["bias_n"] = merged[f"{iv}__sig_per_cell_n"]
        merged["bias_w"] = merged[f"{iv}__sig_per_cell_w"]
        merged["diff"] = merged["mae_w"] - merged["mae_n"]
        merged["contribution"] = merged["share_cells"] * merged["diff"]
        agg = merged.groupby(by, observed=True).agg(
            windows_per_seed=("windows_n", "mean"), cells_per_seed=("cells_n", "mean"), share_cells=("share_cells", "mean"),
            mae_narrow=("mae_n", "mean"), mae_wide=("mae_w", "mean"), bias_narrow=("bias_n", "mean"), bias_wide=("bias_w", "mean"),
            diff=("diff", "mean"), diff_std=("diff", lambda x: x.std(ddof=1)), contribution=("contribution", "mean"),
            abs_error_total_narrow=(f"{iv}__abs_n", "mean"), abs_error_total_wide=(f"{iv}__abs_w", "mean"),
            seeds_positive=("diff", lambda x: int((x > 0).sum()))).reset_index()
        total = agg["contribution"].sum()
        agg["contribution_share_of_total_gap"] = agg["contribution"] / total if total != 0 else np.nan
        agg.insert(0, "split", split)
        agg.insert(0, "frequency", freq)
        out["__".join(by)] = agg
    # decile decomposition (same windows, same roads)
    deciles = an["deciles"]
    rows = []
    for k in range(10):
        n_k = int((deciles == k).sum())
        rec = {"frequency": freq, "split": split, "decile": k, "roads": n_k}
        per_seed = []
        for seed in SEEDS:
            m = dn["seed"].to_numpy() == seed
            win = int(m.sum())
            abs_n = an[iv]["dabs"][m][:, k].sum()
            abs_w = aw[iv]["dabs"][m][:, k].sum()
            sig_n = an[iv]["dsig"][m][:, k].sum()
            sig_w = aw[iv]["dsig"][m][:, k].sum()
            cells = win * n_k
            per_seed.append((cells, abs_n / cells, abs_w / cells, sig_n / cells, sig_w / cells, win * ROADS))
        arr = np.array(per_seed)
        rec.update({"cells_per_seed": arr[0, 0], "mae_narrow": arr[:, 1].mean(), "mae_wide": arr[:, 2].mean(),
                    "bias_narrow": arr[:, 3].mean(), "bias_wide": arr[:, 4].mean(), "diff": (arr[:, 2] - arr[:, 1]).mean(),
                    "contribution": ((arr[:, 0] / arr[:, 5]) * (arr[:, 2] - arr[:, 1])).mean(),
                    "abs_error_total_narrow": float(arr[:, 1].mean() * arr[0, 0]), "abs_error_total_wide": float(arr[:, 2].mean() * arr[0, 0])})
        rows.append(rec)
    dec = pd.DataFrame(rows)
    dec["contribution_share_of_total_gap"] = dec["contribution"] / dec["contribution"].sum()
    out["decile"] = dec
    return out


def date_decile(store: Store, split: str, freq: str, iv: str = "original") -> pd.DataFrame:
    dn, an = store.frame("main", "p5_p15", freq, "p5_p15", split)
    dw, aw = store.frame("main", "p5_p35", freq, "p5_p35", split)
    deciles = an["deciles"]
    rows = []
    for date in sorted(dn["date"].unique()):
        for k in range(10):
            n_k = int((deciles == k).sum())
            vals = []
            for seed in SEEDS:
                m = ((dn["seed"].to_numpy() == seed) & (dn["date"].to_numpy() == date))
                win = int(m.sum())
                cells = win * n_k
                vals.append((an[iv]["dabs"][m][:, k].sum() / cells, aw[iv]["dabs"][m][:, k].sum() / cells, cells,
                             win * ROADS, int((dn["seed"].to_numpy() == seed).sum()) * ROADS))
            a = np.array(vals)
            rows.append({"frequency": freq, "split": split, "date": date, "decile": k, "roads": n_k, "cells_per_seed": a[0, 2],
                         "mae_narrow": a[:, 0].mean(), "mae_wide": a[:, 1].mean(), "diff": (a[:, 1] - a[:, 0]).mean(),
                         "contribution": ((a[:, 2] / a[:, 4]) * (a[:, 1] - a[:, 0])).mean()})
    return pd.DataFrame(rows)


def p_tables(store: Store, split: str, freq: str, iv: str = "original") -> pd.DataFrame:
    rows = []
    for band in C.BANDS:
        df, _ = store.frame("main", band, freq, band, split)
        df = df.copy()
        df["pbin"] = p_bin_label(df["p_win"].fillna(0).to_numpy())
        s = seed_mean(df, ["pbin"], [f"{iv}__abs", f"{iv}__sig"])
        m = mean_over_seeds(s, ["pbin"]).reset_index()
        dates = df.groupby("pbin")["date"].apply(lambda x: " ".join(sorted(set(x)))).reset_index()
        m = m.merge(dates, on="pbin")
        for _, r in m.iterrows():
            rows.append({"frequency": freq, "split": split, "band": C.BAND_LABEL[band], "p_bin_flow_weighted_window": r["pbin"],
                         "windows_per_seed": r["windows"], "cells_per_seed": r["cells"], "mae": r[f"{iv}__abs_per_cell"],
                         "bias": r[f"{iv}__sig_per_cell"], "abs_error_total": r[f"{iv}__abs"], "dates": r["date"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ intervention tables
def iv_by(df: pd.DataFrame, arrays: dict, iv: str, by: list[str]) -> pd.DataFrame:
    """Paired iv-minus-original statistics grouped by ``by`` (all columns in ``df``)."""
    cols = [f"original__abs", f"{iv}__abs", f"original__sig", f"{iv}__sig", f"{iv}__sh_sig", f"{iv}__sh_abs"]
    s = seed_mean(df, by, cols)
    out = pd.DataFrame(index=s.index)
    out["windows"] = s["windows"]
    out["cells"] = s["cells"]
    out["mae_original"] = s["original__abs_per_cell"]
    out["mae_iv"] = s[f"{iv}__abs_per_cell"]
    out["delta"] = out["mae_iv"] - out["mae_original"]
    out["bias_original"] = s["original__sig_per_cell"]
    out["bias_iv"] = s[f"{iv}__sig_per_cell"]
    out["bias_change"] = out["bias_iv"] - out["bias_original"]
    out["mean_pred_shift"] = s[f"{iv}__sh_sig_per_cell"]
    out["mean_abs_pred_shift"] = s[f"{iv}__sh_abs_per_cell"]
    out["abs_error_total_original"] = s["original__abs"]
    out["abs_error_total_iv"] = s[f"{iv}__abs"]
    return out


def iv_tables(store: Store) -> dict[str, list[dict]]:
    summary, by_date, by_period, by_hour, by_p, by_dec, by_class, by_date_period = [], [], [], [], [], [], [], []
    for freq in C.FREQS:
        for band in C.BANDS:
            for split in ("validation", "test"):
                if not store.has("main", band, freq, band, split):
                    continue
                df, arr = store.frame("main", band, freq, band, split)
                df["pbin"] = p_bin_label(df["p_win"].fillna(0).to_numpy())
                df["class"] = np.where(df["weekday"] >= 5, "weekend", "weekday")
                for iv in IVS:
                    if iv == "original":
                        continue
                    # whole-split per-seed paired deltas
                    seed_rows = []
                    for seed in SEEDS:
                        d = df[df["seed"] == seed]
                        cells = len(d) * ROADS
                        e0, e1 = d["original__abs"].sum() / cells, d[f"{iv}__abs"].sum() / cells
                        seed_rows.append((e0, e1, e1 - e0, d["original__sig"].sum() / cells, d[f"{iv}__sig"].sum() / cells,
                                          d[f"{iv}__sh_sig"].sum() / cells, d[f"{iv}__sh_abs"].sum() / cells, cells))
                    a = np.array(seed_rows)
                    summary.append({
                        "band": C.BAND_LABEL[band], "frequency": freq, "split": split, "intervention": iv,
                        "dates": df["date"].nunique(), "seeds": len(SEEDS), "windows_per_seed": int(len(df) // len(SEEDS)),
                        "cells_per_seed": int(a[0, 7]), "coverage": "full (all windows, all roads)",
                        "mae_original": a[:, 0].mean(), "mae_original_std": a[:, 0].std(ddof=1), "mae_iv": a[:, 1].mean(),
                        "mae_iv_std": a[:, 1].std(ddof=1), "delta": a[:, 2].mean(), "delta_std": a[:, 2].std(ddof=1),
                        "delta_min": a[:, 2].min(), "delta_max": a[:, 2].max(), "seeds_improved": int((a[:, 2] < 0).sum()),
                        "bias_original": a[:, 3].mean(), "bias_iv": a[:, 4].mean(), "bias_change": (a[:, 4] - a[:, 3]).mean(),
                        "mean_pred_shift": a[:, 5].mean(), "mean_abs_pred_shift": a[:, 6].mean(),
                        **{f"delta_seed_{s}": a[i, 2] for i, s in enumerate(SEEDS)},
                        "checkpoint_sha256": store.meta[("main", band, freq, band, split, 42)][1]["checkpoint_sha256"]})
                    for name, by, sink in (("date", ["date", "weekday"], by_date), ("period", ["period"], by_period),
                                           ("hour", ["hour"], by_hour), ("pbin", ["pbin"], by_p), ("class", ["class"], by_class),
                                           ("date_period", ["date", "period"], by_date_period)):
                        t = mean_over_seeds(iv_by(df, arr, iv, by), by).reset_index()
                        for _, r in t.iterrows():
                            row = {"band": C.BAND_LABEL[band], "frequency": freq, "split": split, "intervention": iv}
                            row.update({k: r[k] for k in by})
                            row.update({k: r[k] for k in t.columns if k not in by})
                            sink.append(row)
                    # deciles
                    for k in range(10):
                        n_k = int((arr["deciles"] == k).sum())
                        vals = []
                        for seed in SEEDS:
                            m = df["seed"].to_numpy() == seed
                            cells = int(m.sum()) * n_k
                            vals.append(((arr[iv]["dabs"][m][:, k].sum() - arr["original"]["dabs"][m][:, k].sum()) / cells,
                                         arr["original"]["dabs"][m][:, k].sum() / cells, arr[iv]["dsh"][m][:, k].sum() / cells,
                                         cells))
                        v = np.array(vals)
                        by_dec.append({"band": C.BAND_LABEL[band], "frequency": freq, "split": split, "intervention": iv,
                                       "decile": k, "roads": n_k, "cells_per_seed": v[0, 3], "mae_original": v[:, 1].mean(),
                                       "delta": v[:, 0].mean(), "mean_pred_shift": v[:, 2].mean()})
    return {"summary": summary, "by_date": by_date, "by_period": by_period, "by_hour": by_hour, "by_p": by_p, "by_decile": by_dec,
            "by_class": by_class, "by_date_period": by_date_period}


def gap_change_rows(store: Store) -> list[dict]:
    """G_iv = E(wide, iv) - E(narrow, iv) and what each frozen intervention does to it."""
    rows = []
    for split in ("validation", "test"):
        e = {}
        for freq in C.FREQS:
            for band in C.BANDS:
                if not store.has("main", band, freq, band, split):
                    continue
                df, _ = store.frame("main", band, freq, band, split)
                for iv in IVS:
                    per_seed = []
                    for seed in SEEDS:
                        d = df[df["seed"] == seed]
                        per_seed.append(d[f"{iv}__abs"].sum() / (len(d) * ROADS))
                    e[(freq, band, iv)] = np.array(per_seed)
        for iv in IVS:
            for label, freqs in (("day", ("day",)), ("30min", ("30min",)), ("1h", ("1h",)), ("2h", ("2h",)), ("fast_mean(30min,1h,2h)", FAST)):
                if not all((f, b, iv) in e for f in freqs for b in C.BANDS):
                    continue
                en = np.mean([e[(f, "p5_p15", iv)] for f in freqs], axis=0)
                ew = np.mean([e[(f, "p5_p35", iv)] for f in freqs], axis=0)
                en0 = np.mean([e[(f, "p5_p15", "original")] for f in freqs], axis=0)
                ew0 = np.mean([e[(f, "p5_p35", "original")] for f in freqs], axis=0)
                g = ew - en
                g0 = ew0 - en0
                rows.append({"split": split, "intervention": iv, "scope": label, "E_narrow": en.mean(), "E_wide": ew.mean(),
                             "delta_narrow": (en - en0).mean(), "delta_wide": (ew - ew0).mean(), "G": g.mean(), "G_std": g.std(ddof=1),
                             "G_original": g0.mean(), "G_original_minus_G": (g0 - g).mean(), "G_original_minus_G_std": (g0 - g).std(ddof=1),
                             "remaining_share_of_G_original": (g.mean() / g0.mean()) if g0.mean() != 0 else None,
                             "seeds_gap_narrowed": int(((g0 - g) > 0).sum()) if g0.mean() > 0 else int(((g0 - g) < 0).sum())})
            # day minus fast within each band
            if all((f, b, iv) in e for f in C.FREQS for b in C.BANDS):
                d_band = {}
                for band in C.BANDS:
                    d_band[band] = e[("day", band, iv)] - np.mean([e[(f, band, iv)] for f in FAST], axis=0)
                d0 = {band: e[("day", band, "original")] - np.mean([e[(f, band, "original")] for f in FAST], axis=0) for band in C.BANDS}
                diff = d_band["p5_p35"] - d_band["p5_p15"]
                diff0 = d0["p5_p35"] - d0["p5_p15"]
                rows.append({"split": split, "intervention": iv, "scope": "day_minus_fast: wide - narrow", "E_narrow": d_band["p5_p15"].mean(),
                             "E_wide": d_band["p5_p35"].mean(), "delta_narrow": (d_band["p5_p15"] - d0["p5_p15"]).mean(),
                             "delta_wide": (d_band["p5_p35"] - d0["p5_p35"]).mean(), "G": diff.mean(), "G_std": diff.std(ddof=1),
                             "G_original": diff0.mean(), "G_original_minus_G": (diff0 - diff).mean(),
                             "G_original_minus_G_std": (diff0 - diff).std(ddof=1),
                             "remaining_share_of_G_original": diff.mean() / diff0.mean() if diff0.mean() else None})
    return rows


# ------------------------------------------------------------------------------------------------ day specificity by date
def curve_of(store: Store, split: str):
    """Network total full inflow per slot for the dates of a split (from the shard meta, seed 42, narrow data)."""
    df, _ = store.frame("main", "p5_p15", "day", "p5_p15", split)
    d = df[df["seed"] == 42]
    return {date: g.set_index("slot")["truth"].sort_index() for date, g in d.groupby("date")}


def date_specificity(store: Store, iv_table: dict) -> list[dict]:
    train = np.load(TABLES / "full_flow_curves.npz", allow_pickle=True)
    train_dates = list(train["dates"])
    train_curves = {d: pd.Series(c, index=np.arange(288)).dropna() for d, c in zip(train_dates, train["curves"])}
    sched = {b: {s["date"]: s["p"] for s in C.read_json(C.DATASETS / C.dataset_id("day", b) / "penetration_schedule.json")["segments"]}
             for b in C.BANDS}
    train_only = [d for d in train_dates if d in C.split_dates()["train"]]
    rows = []
    for split in ("validation", "test"):
        curves = curve_of(store, split)
        by_date = pd.DataFrame([r for r in iv_table["by_date"] if r["split"] == split and r["intervention"] in ("mean", "zero", "wkwe")])
        for date, curve in curves.items():
            wd = C.weekday_of(date)
            same = [d for d in train_only if C.weekday_of(d) == wd]
            ref = np.mean([train_curves[d].reindex(curve.index).to_numpy() for d in same], axis=0)
            row = {"split": split, "date": date, "weekday": C.WEEKDAY_NAMES[wd], "train_same_weekday_dates": " ".join(same),
                   "curve_wape_vs_train_same_weekday_mean": float(np.abs(curve.to_numpy() - ref).sum() / curve.sum()),
                   "daily_full_inflow_total": float(curve.sum()), "train_same_weekday_mean_total": float(ref.sum()),
                   "level_ratio_vs_train_same_weekday": float(curve.sum() / ref.sum())}
            for band in C.BANDS:
                tp = [sched[band][d] for d in same]
                row[f"p_{band}"] = sched[band][date]
                row[f"train_same_weekday_p_mean_{band}"] = float(np.mean(tp))
                row[f"p_deviation_{band}"] = sched[band][date] - float(np.mean(tp))
                for iv in ("mean", "zero", "wkwe"):
                    sel = by_date[(by_date["band"] == C.BAND_LABEL[band]) & (by_date["frequency"] == "day") &
                                  (by_date["intervention"] == iv) & (by_date["date"] == date)]
                    fast = by_date[(by_date["band"] == C.BAND_LABEL[band]) & (by_date["frequency"].isin(FAST)) &
                                   (by_date["intervention"] == iv) & (by_date["date"] == date)]
                    if len(sel):
                        row[f"delta_{iv}_day_{band}"] = float(sel["delta"].iloc[0])
                        row[f"shift_{iv}_day_{band}"] = float(sel["mean_pred_shift"].iloc[0])
                        row[f"mae_original_day_{band}"] = float(sel["mae_original"].iloc[0])
                    if len(fast) == 3:
                        row[f"delta_{iv}_fast_mean_{band}"] = float(fast["delta"].mean())
                        row[f"shift_{iv}_fast_mean_{band}"] = float(fast["mean_pred_shift"].mean())
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ substitution / cross
def substitution(store: Store) -> tuple[list[dict], list[dict]]:
    rows, by_period = [], []
    for band in C.BANDS:
        for split in ("validation", "test"):
            if not store.has("sub", band, "day", band, split):
                continue
            df, arr = store.frame("sub", band, "day", band, split)
            for date in sorted(df["date"].unique()):
                wd = C.weekday_of(date)
                for a in range(7):
                    iv = f"sub{a}"
                    for scope, mask in (("all", np.ones(len(df), bool)),
                                        *[(name, (df["period"] == name).to_numpy()) for name in (*PERIODS, "off_peak")]):
                        vals = []
                        for seed in SEEDS:
                            m = (df["seed"].to_numpy() == seed) & (df["date"].to_numpy() == date) & mask
                            cells = int(m.sum()) * ROADS
                            if cells == 0:
                                continue
                            vals.append((df.loc[m, "original__abs"].sum() / cells, df.loc[m, f"{iv}__abs"].sum() / cells,
                                         df.loc[m, f"{iv}__sh_sig"].sum() / cells, df.loc[m, f"{iv}__sh_abs"].sum() / cells,
                                         df.loc[m, "truth"].sum() / cells, cells, df.loc[m, f"{iv}__sig"].sum() / cells))
                        if not vals:
                            continue
                        v = np.array(vals)
                        rec = {"band": C.BAND_LABEL[band], "split": split, "date": date, "true_weekday": C.WEEKDAY_NAMES[wd],
                               "substitute_weekday": C.WEEKDAY_NAMES[a], "scope": scope, "cells_per_seed": v[0, 5],
                               "mae_original": v[:, 0].mean(), "mae_substitute": v[:, 1].mean(), "delta": (v[:, 1] - v[:, 0]).mean(),
                               "mean_pred_shift": v[:, 2].mean(), "mean_abs_pred_shift": v[:, 3].mean(),
                               "mean_true_inflow": v[:, 4].mean(), "shift_relative_to_mean_true": v[:, 2].mean() / v[:, 4].mean() if v[:, 4].mean() else None,
                               "bias_substitute": v[:, 6].mean(), "is_true_weekday": a == wd}
                        (rows if scope == "all" else by_period).append(rec)
    return rows, by_period


def cross_tables(store: Store):
    rows, by_date = [], []
    for split in ("validation", "test"):
        for mb in C.BANDS:
            for db in C.BANDS:
                group, key = ("main", None) if mb == db else ("cross", None)
                if not store.has(group, mb, "day", db, split):
                    continue
                df, _ = store.frame(group, mb, "day", db, split)
                ivs = sorted({c.split("__")[0] for c in df.columns if c.endswith("__abs")})
                for iv in ivs:
                    vals = [df[df["seed"] == s][f"{iv}__abs"].sum() / (int((df["seed"] == s).sum()) * ROADS) for s in SEEDS]
                    bias = [df[df["seed"] == s][f"{iv}__sig"].sum() / (int((df["seed"] == s).sum()) * ROADS) for s in SEEDS]
                    rows.append({"split": split, "model_band": C.BAND_LABEL[mb], "observation_band": C.BAND_LABEL[db], "intervention": iv,
                                 "mae_mean": np.mean(vals), "mae_std": np.std(vals, ddof=1), "bias": np.mean(bias),
                                 "cells_per_seed": int((df["seed"] == 42).sum()) * ROADS,
                                 **{f"seed_{s}": vals[i] for i, s in enumerate(SEEDS)}})
                    if iv == "original":
                        s = seed_mean(df, ["date"], [f"{iv}__abs", f"{iv}__sig"])
                        m = mean_over_seeds(s, ["date"]).reset_index()
                        for _, r in m.iterrows():
                            by_date.append({"split": split, "model_band": C.BAND_LABEL[mb], "observation_band": C.BAND_LABEL[db],
                                            "date": r["date"], "weekday": C.WEEKDAY_NAMES[C.weekday_of(r["date"])],
                                            "mae": r[f"{iv}__abs_per_cell"], "bias": r[f"{iv}__sig_per_cell"], "cells_per_seed": r["cells"]})
    return rows, by_date


def historical_reconcile(summary: list[dict]) -> list[dict]:
    hist = {r["intervention"]: r for r in C.read_csv(TABLES / "historical_dow_5_15.csv")}
    rows = []
    mapping = {"zero": "dow_zero", "mean": "dow_mean", "wkwe": "dow_centroid"}
    for iv, old in mapping.items():
        for freq in C.FREQS:
            new = [r for r in summary if r["band"] == "5%-15%" and r["frequency"] == freq and r["split"] == "validation" and r["intervention"] == iv]
            if not new:
                continue
            rows.append({"frequency": freq, "intervention_new": iv, "intervention_old": old,
                         "old_delta": float(hist[old][f"{freq}_delta"]), "new_delta": new[0]["delta"],
                         "abs_diff": abs(float(hist[old][f"{freq}_delta"]) - new[0]["delta"])})
        sel = [r for r in rows if r["intervention_new"] == iv]
        if len(sel) == 4:
            rows.append({"frequency": "four_frequency_mean", "intervention_new": iv, "intervention_old": old,
                         "old_delta": float(np.mean([r["old_delta"] for r in sel])), "new_delta": float(np.mean([r["new_delta"] for r in sel])),
                         "abs_diff": abs(float(np.mean([r["old_delta"] for r in sel])) - float(np.mean([r["new_delta"] for r in sel])))})
    return rows


def common_p_support(store: Store, lo: float = 0.075, hi: float = 0.15) -> list[dict]:
    """MAE restricted to windows whose flow-weighted observed ratio lies in the p range both bands cover."""
    rows = []
    for split in ("validation", "test"):
        for freq in C.FREQS:
            for band in C.BANDS:
                if not store.has("main", band, freq, band, split):
                    continue
                df, _ = store.frame("main", band, freq, band, split)
                p = df["p_win"].fillna(0).to_numpy()
                m_all = (p >= lo) & (p < hi)
                vals, cov, wins = [], [], []
                for seed in SEEDS:
                    ms = df["seed"].to_numpy() == seed
                    sel = ms & m_all
                    n = int(sel.sum())
                    cov.append(n / int(ms.sum()))
                    wins.append(n)
                    vals.append((df.loc[sel, "original__abs"].sum() / (n * ROADS) if n else np.nan,
                                 df.loc[sel, "original__sig"].sum() / (n * ROADS) if n else np.nan))
                v = np.array(vals)
                rows.append({"split": split, "frequency": freq, "band": C.BAND_LABEL[band], "p_range": f"[{lo},{hi})",
                             "windows_per_seed_in_range": float(np.mean(wins)), "window_coverage_of_split": float(np.mean(cov)),
                             "dates_with_windows_in_range": " ".join(sorted(df.loc[m_all, "date"].unique())),
                             "mae": np.nanmean(v[:, 0]), "mae_std": np.nanstd(v[:, 0], ddof=1), "bias": np.nanmean(v[:, 1]),
                             "note": "different dates per band: not a paired comparison"})
    return rows


def gap_leave_one_date_out(gap_by_date: pd.DataFrame) -> list[dict]:
    rows = []
    for (freq, split), g in gap_by_date.groupby(["frequency", "split"]):
        total = g["contribution"].sum()
        for _, r in g.iterrows():
            rest = (total - r["contribution"]) / (1 - r["share_cells"])
            rows.append({"frequency": freq, "split": split, "left_out_date": r["date"], "dates_remaining": len(g) - 1,
                         "gap_all_dates": total, "gap_without_date": rest, "left_out_contribution": r["contribution"],
                         "left_out_share_of_gap": r["contribution"] / total if total else np.nan})
    return rows


def write_df(path, df: pd.DataFrame) -> None:
    C.write_csv(path, df.to_dict("records"))


def main() -> None:
    store = Store()
    TABLES.mkdir(exist_ok=True)
    C.write_csv(TABLES / "replay_reconcile.csv", reconcile(store))
    # gap decomposition for every frequency (day is the target; the fast ones are controls)
    for name in ("date", "period", "hour", "date__period", "weekday", "decile"):
        frames = []
        for split in ("validation", "test"):
            for freq in C.FREQS:
                if store.has("main", "p5_p15", freq, "p5_p15", split) and store.has("main", "p5_p35", freq, "p5_p35", split):
                    frames.append(gap_tables(store, split, freq)[name])
        if frames:
            write_df(TABLES / f"gap_by_{name}.csv", pd.concat(frames, ignore_index=True))
    if (TABLES / "gap_by_date.csv").exists():
        C.write_csv(TABLES / "gap_leave_one_date_out.csv", gap_leave_one_date_out(pd.read_csv(TABLES / "gap_by_date.csv")))
    C.write_csv(TABLES / "common_p_support.csv", common_p_support(store))
    dd = [date_decile(store, s, f) for s in ("validation", "test") for f in C.FREQS
          if store.has("main", "p5_p15", f, "p5_p15", s) and store.has("main", "p5_p35", f, "p5_p35", s)]
    if dd:
        write_df(TABLES / "gap_by_date__decile.csv", pd.concat(dd, ignore_index=True))
    pt = [p_tables(store, s, f) for s in ("validation", "test") for f in C.FREQS if store.has("main", "p5_p15", f, "p5_p15", s)]
    if pt:
        write_df(TABLES / "error_by_actual_p.csv", pd.concat(pt, ignore_index=True))
    # interventions
    tabs = iv_tables(store)
    for name, rows in tabs.items():
        C.write_csv(TABLES / f"dow_{name}.csv", rows)
    C.write_csv(TABLES / "dow_gap_changes.csv", gap_change_rows(store))
    C.write_csv(TABLES / "dow_day_specificity_by_date.csv", date_specificity(store, tabs))
    sub, sub_period = substitution(store)
    C.write_csv(TABLES / "dow_substitution.csv", sub)
    C.write_csv(TABLES / "dow_substitution_by_period.csv", sub_period)
    cross, cross_date = cross_tables(store)
    C.write_csv(TABLES / "cross_replay.csv", cross)
    C.write_csv(TABLES / "cross_replay_by_date.csv", cross_date)
    C.write_csv(TABLES / "historical_dow_reconcile.csv", historical_reconcile(tabs["summary"]))
    print("[analyze] done", flush=True)


if __name__ == "__main__":
    main()
