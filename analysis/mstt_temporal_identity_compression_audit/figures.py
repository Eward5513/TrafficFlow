"""Eighteen figures drawn only from the audit CSVs (which come from stored static results and replay ledger entries)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from analysis.mstt_temporal_identity_compression_audit.common import FREQUENCIES, OUT

FIG = OUT / "figures"
FREQ_COLOR = {"30min": "#1f77b4", "1h": "#ff7f0e", "2h": "#2ca02c", "day": "#d62728"}
METHOD_ORDER = ["PCA", "Fourier-LowFreq", "Fourier-TopEnergy", "Fourier-Daily", "Fourier-DailyWeekly", "Fourier-DayType", "DCT", "B-Spline",
                "Haar DWT", "PLA", "PAA", "K-means", "Random classes", "Flow-quantile classes", "Fourier+PCA", "Fourier-first reduced rank", "B-Spline+PCA"]
cmap = plt.get_cmap("tab20")
METHOD_COLOR = {m: cmap(i % 20) for i, m in enumerate(METHOD_ORDER)}
GROUP_TITLE = {"A": "Adaptive32 TOD table [288x8]", "B": "FFN64 week TID table [2016x16]", "C": "FFN96 week TID table [2016x16]"}


def _csv(name: str) -> pd.DataFrame:
    path = OUT / name
    return pd.read_csv(path) if path.is_file() and path.stat().st_size > 5 else pd.DataFrame()


def _save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    return name


def _groups(df: pd.DataFrame) -> list[str]:
    return sorted(df["group"].dropna().unique()) if not df.empty else []


def fig01_pca_cumulative() -> str | None:
    df = _csv("identity_spectrum.csv")
    df = df[df["table"] == "trained"] if not df.empty else df
    if df.empty:
        return None
    groups = _groups(df)
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 4), squeeze=False)
    for ax, group in zip(axes[0], groups):
        for _, row in df[df["group"] == group].iterrows():
            values = json.loads(row["cumulative_explained"])
            ax.plot(range(1, len(values) + 1), values, marker="o", ms=3, color=FREQ_COLOR[row["frequency"]], label=row["frequency"])
        ax.axhline(0.95, color="gray", ls=":", lw=0.8)
        ax.set(title=GROUP_TITLE.get(group, group), xlabel="principal components", ylabel="cumulative centred variance", ylim=(0, 1.02))
        ax.legend(title="frequency")
    return _save(fig, "fig01_pca_cumulative_variance.png")


def fig02_effective_rank() -> str | None:
    df = _csv("identity_spectrum.csv")
    df = df[df["table"].isin(["trained", "init"])] if not df.empty else df
    if df.empty:
        return None
    metrics = ["entropy_effective_rank_var", "entropy_effective_rank_sv", "participation_ratio", "dims_95"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.8))
    labels = [f"{r.group}\n{r.frequency}" for r in df[df["table"] == "trained"].itertuples()]
    for ax, metric in zip(axes, metrics):
        trained = df[df["table"] == "trained"][metric].to_numpy()
        ax.bar(range(len(trained)), trained, color="#4c78a8", label="trained")
        init = df[df["table"] == "init"]
        if not init.empty:
            for i, r in enumerate(df[df["table"] == "trained"].itertuples()):
                match = init[(init["model_key"] == r.model_key)]
                if not match.empty:
                    ax.plot([i - 0.4, i + 0.4], [match.iloc[0][metric]] * 2, color="k", lw=1.5, label="init" if i == 0 else None)
        ax.set_xticks(range(len(labels)), labels, fontsize=7)
        ax.set_title(metric, fontsize=9)
    axes[0].legend(fontsize=7)
    return _save(fig, "fig02_effective_rank_trained_vs_init.png")


def fig03_continuity() -> str | None:
    df = _csv("temporal_continuity.csv")
    if df.empty:
        return None
    df = df[df["category"].astype(str).str.startswith("lag")]
    if df.empty:
        return None
    groups = _groups(df)
    fig, axes = plt.subplots(1, len(groups), figsize=(5.4 * len(groups), 4), squeeze=False)
    for ax, group in zip(axes[0], groups):
        sub = df[(df["group"] == group) & (df["table"] == "trained") & (df["category"] == "lag_circular")]
        for frequency in FREQUENCIES:
            part = sub[sub["frequency"] == frequency].sort_values("lag")
            if part.empty:
                continue
            ax.plot(part["lag"], part["ratio_to_shuffled"], marker="o", ms=3, color=FREQ_COLOR[frequency], label=frequency)
        ax.axhline(1.0, color="gray", ls=":")
        ax.set(xscale="log", title=GROUP_TITLE.get(group, group), xlabel="lag (5-minute slots)", ylabel="mean distance / shuffled control")
        ax.legend(title="frequency")
    return _save(fig, "fig03_continuity_vs_shuffled.png")


def fig04_spectrum() -> str | None:
    df = _csv("temporal_spectrum.csv")
    if df.empty:
        return None
    df = df[(df["table"] == "trained") & df["k"].notna() & (df["k"] > 0)]
    groups = _groups(df)
    fig, axes = plt.subplots(1, len(groups), figsize=(5.4 * len(groups), 4), squeeze=False)
    for ax, group in zip(axes[0], groups):
        for frequency in FREQUENCIES:
            part = df[(df["group"] == group) & (df["frequency"] == frequency)].sort_values("k")
            if part.empty:
                continue
            ax.plot(part["k"], part["cumulative_centered_energy"], color=FREQ_COLOR[frequency], label=frequency)
        ax.set(xscale="log", title=GROUP_TITLE.get(group, group), xlabel="harmonic k (cycles per period)", ylabel="cumulative centred energy", ylim=(0, 1.02))
        ax.legend(title="frequency")
    return _save(fig, "fig04_cumulative_spectral_energy.png")


def fig05_tid_anova() -> str | None:
    df = _csv("temporal_anova.csv")
    if df.empty:
        return None
    df = df[df["component"].isin(["mu", "A_time_of_day", "B_day_of_week", "C_interaction"])] if "component" in df else df
    df = df[df["kind"] == "tid"]
    if df.empty:
        return None
    pivot = df.pivot_table(index="model_key", columns="component", values="share_of_total")
    fig, ax = plt.subplots(figsize=(6, 4))
    bottom = np.zeros(len(pivot))
    for component in pivot.columns:
        ax.bar(range(len(pivot)), pivot[component], bottom=bottom, label=component)
        bottom += pivot[component].to_numpy()
    ax.set_xticks(range(len(pivot)), pivot.index, rotation=30, fontsize=8)
    ax.set(ylabel="share of total table energy", title="TID decomposition mu + A(time of day) + B(day of week) + C(interaction)")
    ax.legend(fontsize=7)
    return _save(fig, "fig05_tid_two_way_decomposition.png")


def fig06_static_vs_budget() -> str | None:
    df = _csv("compression_static_metrics.csv")
    if df.empty:
        return None
    df = df[(df["role"] == "compression") & (df["frequency"] == "30min")]
    groups = _groups(df)
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.4), squeeze=False)
    for ax, group in zip(axes[0], groups):
        sub = df[df["group"] == group]
        for method in METHOD_ORDER:
            part = sub[sub["method_group"] == method].sort_values("budget_float32_eq")
            if part.empty:
                continue
            ax.plot(part["budget_float32_eq"], part["centered_rel_frobenius"], marker=".", ms=4, lw=0.8, color=METHOD_COLOR[method], label=method)
        ax.set(xscale="log", yscale="log", title=f"{GROUP_TITLE.get(group, group)} - 30min (static)", xlabel="storage budget (float32 equivalents)",
               ylabel="centred relative Frobenius error", ylim=(0.005, 1.6))
    axes[0][-1].legend(fontsize=6, ncol=2)
    return _save(fig, "fig06_static_error_vs_budget.png")


def fig07_replay_vs_budget() -> str | None:
    df = _csv("frozen_replay_full_validation.csv")
    if df.empty:
        return None
    df = df[(df["seed"].astype(str) == "mean") & (df["role"] == "compression")]
    if df.empty:
        return None
    groups = _groups(df)
    fig, axes = plt.subplots(len(groups), 4, figsize=(18, 4 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        for c, frequency in enumerate(FREQUENCIES):
            ax = axes[r][c]
            sub = df[(df["group"] == group) & (df["frequency"] == frequency)]
            for method in METHOD_ORDER:
                part = sub[sub["method_group"] == method].sort_values("budget_float32_eq")
                if part.empty:
                    continue
                ax.plot(part["budget_float32_eq"], part["delta_inflow_mae_rel"] * 100, marker="o", ms=3, lw=0.7, color=METHOD_COLOR[method], label=method)
            ax.axhline(0, color="k", lw=0.6)
            ax.set(xscale="log", title=f"{group} {frequency}", xlabel="budget (float32 eq.)", ylabel="validation Inflow MAE change (%)")
            ax.set_yscale("symlog", linthresh=1)
    axes[0][0].legend(fontsize=5, ncol=2)
    return _save(fig, "fig07_frozen_replay_error_vs_budget.png")


def fig08_static_vs_replay() -> str | None:
    full = _csv("frozen_replay_full_validation.csv")
    static = _csv("compression_static_metrics.csv")
    if full.empty or static.empty:
        return None
    full = full[(full["seed"].astype(str) == "mean") & (full["role"] == "compression")]
    merged = full.merge(static[["model_key", "cid", "centered_rel_frobenius", "history_weighted_centered_rel_frobenius", "diff1_rel_error"]], on=["model_key", "cid"])
    if merged.empty:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, column in zip(axes, ["centered_rel_frobenius", "history_weighted_centered_rel_frobenius", "diff1_rel_error"]):
        for group, marker in zip(_groups(merged), "os^"):
            part = merged[merged["group"] == group]
            ax.scatter(part[column], part["delta_inflow_mae_rel"] * 100, s=9, alpha=0.55, marker=marker, label=GROUP_TITLE.get(group, group))
            ok = part[[column, "delta_inflow_mae_rel"]].dropna()
            if len(ok) > 4:
                rho = scipy_stats.spearmanr(ok[column], ok["delta_inflow_mae_rel"])[0]
                ax.text(0.03, 0.93 - 0.07 * "ABC".index(group), f"{group}: Spearman {rho:.2f}", transform=ax.transAxes, fontsize=8)
        ax.set(xscale="log", yscale="symlog", xlabel=column, ylabel="replay Inflow MAE change (%)")
        ax.axhline(0, color="k", lw=0.5)
    axes[0].legend(fontsize=7, loc="lower right")
    return _save(fig, "fig08_static_error_vs_replay_error.png")


def fig09_pareto() -> str | None:
    df = _csv("pareto_frontier.csv")
    if df.empty:
        return None
    df = df[df["scope"] == "group_mean"]
    groups = _groups(df)
    if not groups:
        return None
    fig, axes = plt.subplots(1, len(groups), figsize=(6.4 * len(groups), 4.8), squeeze=False)
    for ax, group in zip(axes[0], groups):
        sub = df[df["group"] == group]
        ax.scatter(sub["budget_float32_eq"], sub["delta_inflow_mae_rel"] * 100, s=7, color="#bbbbbb")
        for method in METHOD_ORDER:
            part = sub[(sub["method_group"] == method)]
            if part.empty:
                continue
            ax.scatter(part["budget_float32_eq"], part["delta_inflow_mae_rel"] * 100, s=9, color=METHOD_COLOR[method], label=method)
        front = sub[sub["on_global_front"]].sort_values("budget_float32_eq")
        ax.step(front["budget_float32_eq"], front["delta_inflow_mae_rel"] * 100, where="post", color="k", lw=1.4, label="global Pareto front")
        ax.set(xscale="log", yscale="symlog", title=f"{GROUP_TITLE.get(group, group)}: mean over frequencies", xlabel="budget (float32 eq.)",
               ylabel="validation Inflow MAE change (%)")
        ax.axhline(0, color="k", lw=0.5)
    axes[0][0].legend(fontsize=5, ncol=2)
    return _save(fig, "fig09_pareto_fronts.png")


def fig10_controls() -> str | None:
    df = _csv("cross_frequency_comparison.csv")
    if df.empty:
        return None
    df = df[df["comparison_kind"] == "control"]
    if df.empty:
        return None
    items = list(dict.fromkeys(df["item"]))
    groups = _groups(df)
    fig, axes = plt.subplots(1, len(groups), figsize=(6.2 * len(groups), 4.2), squeeze=False)
    width = 0.8 / 4
    for ax, group in zip(axes[0], groups):
        for j, frequency in enumerate(FREQUENCIES):
            part = df[(df["group"] == group) & (df["frequency"] == frequency)].set_index("item")
            ax.bar(np.arange(len(items)) + j * width, [part["delta_inflow_mae_rel"].get(i, np.nan) * 100 for i in items], width, color=FREQ_COLOR[frequency], label=frequency)
        ax.set_xticks(np.arange(len(items)) + 1.5 * width, items, rotation=30, ha="right", fontsize=7)
        ax.set(title=GROUP_TITLE.get(group, group), ylabel="validation Inflow MAE change (%)")
        ax.set_yscale("symlog", linthresh=1)
        ax.legend(fontsize=7)
    return _save(fig, "fig10_mandatory_controls.png")


def fig11_thresholds() -> str | None:
    df = _csv("compression_thresholds.csv")
    if df.empty:
        return None
    df = df[(df["scope"] == "group_mean") & (df["threshold_kind"] == "rel")]
    groups = _groups(df)
    if not groups:
        return None
    fig, axes = plt.subplots(1, len(groups), figsize=(6.4 * len(groups), 4.6), squeeze=False)
    for ax, group in zip(axes[0], groups):
        sub = df[df["group"] == group]
        for method in ["all methods"] + METHOD_ORDER:
            part = sub[sub["method_group"] == method].sort_values("threshold")
            if part.empty or part["min_budget_float32_eq"].isna().all():
                continue
            ax.plot(part["threshold"] * 100, part["min_budget_float32_eq"], marker="o", ms=4, lw=2.2 if method == "all methods" else 0.9,
                    color="k" if method == "all methods" else METHOD_COLOR[method], label=method)
        ax.set(xscale="log", yscale="log", title=f"{GROUP_TITLE.get(group, group)}: smallest measured budget", xlabel="allowed relative MAE increase (%)",
               ylabel="budget (float32 eq.)")
    axes[0][0].legend(fontsize=5, ncol=2)
    return _save(fig, "fig11_minimum_budget_vs_tolerance.png")


def fig12_cross_frequency() -> str | None:
    df = _csv("cross_frequency_comparison.csv")
    if df.empty:
        return None
    df = df[(df["comparison_kind"] == "best_at_nominal_budget") & (df["item"].isin(["PCA", "Fourier-LowFreq", "B-Spline", "K-means", "Fourier-DayType", "Fourier-DailyWeekly", "Fourier-Daily"]))]
    groups = _groups(df)
    if not groups:
        return None
    fig, axes = plt.subplots(len(groups), 3, figsize=(15, 3.9 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        for c, nominal in enumerate([64, 256, 1024]):
            ax = axes[r][c]
            sub = df[(df["group"] == group) & (df["nominal_budget"] == nominal)]
            for i, item in enumerate(sorted(sub["item"].unique())):
                part = sub[sub["item"] == item].set_index("frequency")
                ax.plot(range(4), [part["delta_inflow_mae_rel"].get(f, np.nan) * 100 for f in FREQUENCIES], marker="o", label=item)
            ax.set_xticks(range(4), FREQUENCIES)
            ax.set(title=f"{group} nominal budget ~{nominal}", ylabel="Inflow MAE change (%)")
            ax.axhline(0, color="k", lw=0.5)
    axes[0][0].legend(fontsize=6)
    return _save(fig, "fig12_cross_frequency_at_nominal_budgets.png")


def fig13_band() -> str | None:
    df = _csv("frequency_band_intervention.csv")
    if df.empty:
        return None
    groups = _groups(df)
    fig, axes = plt.subplots(len(groups), 2, figsize=(13, 3.9 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        for c, mode in enumerate(["remove", "keep_only"]):
            ax = axes[r][c]
            sub = df[(df["group"] == group) & (df["mode"] == mode)]
            bands = list(dict.fromkeys(json.loads(t)["band"] for t in sub["target"]))
            for j, frequency in enumerate(FREQUENCIES):
                part = sub[sub["frequency"] == frequency]
                values = {json.loads(t)["band"]: v for t, v in zip(part["target"], part["delta_inflow_mae_rel"])}
                ax.bar(np.arange(len(bands)) + j * 0.2, [values.get(b, np.nan) * 100 for b in bands], 0.2, color=FREQ_COLOR[frequency], label=frequency)
            ax.set_xticks(np.arange(len(bands)) + 0.3, bands, rotation=25, ha="right", fontsize=8)
            ax.set_yscale("symlog", linthresh=1)
            ax.set(title=f"{GROUP_TITLE.get(group, group)} - {mode.replace('_', ' ')} band", ylabel="Inflow MAE change (%)")
            ax.legend(fontsize=7)
    return _save(fig, "fig13_frequency_band_interventions.png")


def fig14_component() -> str | None:
    df = _csv("temporal_component_intervention.csv")
    if df.empty:
        return None
    df = df.copy()
    df["label"] = df["cid"]
    groups = _groups(df)
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 4.2 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        ax = axes[r][0]
        sub = df[df["group"] == group]
        labels = list(dict.fromkeys(sub["label"]))
        for j, frequency in enumerate(FREQUENCIES):
            part = sub[sub["frequency"] == frequency].set_index("label")
            ax.bar(np.arange(len(labels)) + j * 0.2, [part["delta_inflow_mae_rel"].get(l, np.nan) * 100 for l in labels], 0.2, color=FREQ_COLOR[frequency], label=frequency)
        ax.set_xticks(np.arange(len(labels)) + 0.3, labels, rotation=60, ha="right", fontsize=6)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title=f"{GROUP_TITLE.get(group, group)}: component / principal-component interventions", ylabel="Inflow MAE change (%)")
        ax.legend(fontsize=7)
    return _save(fig, "fig14_component_and_pc_interventions.png")


def _scenario_picks(df: pd.DataFrame) -> list[str]:
    cids = ["pca|r=4", "kmeans_centroid|K=4", "zero"]
    return [c for c in cids if c in set(df["cid"])]


def fig15_scenario_time() -> str | None:
    df = _csv("scenario_comparison.csv")
    if df.empty:
        return None
    df = df[df["scenario_kind"].isin(["window_period", "window_daytype", "window_trend", "window_support"]) & df["cid"].isin(["pca|r=4", "kmeans_centroid|K=4", "global_mean", "zero"])]
    groups = _groups(df)
    if not groups:
        return None
    fig, axes = plt.subplots(len(groups), 1, figsize=(12, 4.4 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        ax = axes[r][0]
        sub = df[(df["group"] == group) & (df["frequency"] == "30min")]
        names = list(dict.fromkeys(sub["scenario"]))
        cids = list(dict.fromkeys(sub["cid"]))
        for j, cid in enumerate(cids):
            part = sub[sub["cid"] == cid].set_index("scenario")
            ax.bar(np.arange(len(names)) + j * 0.2, [part["delta_mae_rel"].get(n, np.nan) * 100 for n in names], 0.2, label=cid)
        ax.set_xticks(np.arange(len(names)) + 0.3, names, rotation=30, ha="right", fontsize=8)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title=f"{GROUP_TITLE.get(group, group)} (30min): window-group MAE change vs Original", ylabel="MAE change (%)")
        ax.legend(fontsize=7)
    return _save(fig, "fig15_scenarios_time_daytype_trend.png")


def fig16_scenario_roads() -> str | None:
    df = _csv("scenario_comparison.csv")
    if df.empty:
        return None
    df = df[df["scenario_kind"].isin(["road_tier", "observation_count", "history_deviation", "truth_magnitude"]) & df["cid"].isin(["pca|r=4", "kmeans_centroid|K=4", "global_mean"])]
    groups = _groups(df)
    if not groups:
        return None
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 4.4 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        ax = axes[r][0]
        sub = df[(df["group"] == group) & (df["frequency"] == "30min")]
        names = list(dict.fromkeys(sub["scenario"]))
        for j, cid in enumerate(list(dict.fromkeys(sub["cid"]))):
            part = sub[sub["cid"] == cid].set_index("scenario")
            ax.bar(np.arange(len(names)) + j * 0.25, [part["delta_mae_rel"].get(n, np.nan) * 100 for n in names], 0.25, label=cid)
        ax.set_xticks(np.arange(len(names)) + 0.25, names, rotation=40, ha="right", fontsize=7)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title=f"{GROUP_TITLE.get(group, group)} (30min): road tiers, observation counts, history deviation", ylabel="MAE change (%)")
        ax.legend(fontsize=7)
    return _save(fig, "fig16_scenarios_road_tiers_observation_history.png")


def fig17_oversmoothing() -> str | None:
    df = _csv("frozen_replay_full_validation.csv")
    if df.empty:
        return None
    df = df[(df["seed"].astype(str) == "mean") & (df["role"] == "compression")]
    if df.empty:
        return None
    groups = _groups(df)
    fig, axes = plt.subplots(len(groups), 2, figsize=(12, 4.2 * len(groups)), squeeze=False)
    for r, group in enumerate(groups):
        for c, column in enumerate(["pred_std_over_truth_std", "network_peak_ratio"]):
            ax = axes[r][c]
            sub = df[df["group"] == group]
            for method in METHOD_ORDER:
                part = sub[sub["method_group"] == method]
                if part.empty:
                    continue
                ax.scatter(part["budget_float32_eq"], part[column], s=8, color=METHOD_COLOR[method], label=method)
            ax.set(xscale="log", title=f"{GROUP_TITLE.get(group, group)}", xlabel="budget (float32 eq.)", ylabel=column)
            ax.axhline(1.0, color="k", lw=0.5)
    axes[0][0].legend(fontsize=5, ncol=2)
    return _save(fig, "fig17_over_smoothing_and_peak_retention.png")


def fig18_tod_vs_tid() -> str | None:
    df = _csv("frozen_replay_full_validation.csv")
    if df.empty:
        return None
    df = df[(df["seed"].astype(str) == "mean") & (df["role"] == "compression")]
    if df.empty or df["kind"].nunique() < 2:
        return None
    df = df.copy()
    df["budget_fraction"] = df["budget_float32_eq"] / df["kind"].map({"tod": 288 * 8, "tid": 2016 * 16})
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))
    for ax, frequency in zip(axes, FREQUENCIES):
        sub = df[df["frequency"] == frequency]
        for kind, color in (("tod", "#1f77b4"), ("tid", "#d62728")):
            part = sub[sub["kind"] == kind]
            ax.scatter(part["budget_fraction"], part["delta_inflow_mae_rel"] * 100, s=8, alpha=0.6, color=color, label="Adaptive32 TOD" if kind == "tod" else "FFN64 TID")
        ax.set(xscale="log", yscale="symlog", title=frequency, xlabel="budget / full table size", ylabel="Inflow MAE change (%)")
        ax.axhline(0, color="k", lw=0.5)
        ax.legend(fontsize=7)
    return _save(fig, "fig18_tod_vs_tid_normalised_budget.png")


FIGURES: list[Callable[[], str | None]] = [
    fig01_pca_cumulative, fig02_effective_rank, fig03_continuity, fig04_spectrum, fig05_tid_anova, fig06_static_vs_budget,
    fig07_replay_vs_budget, fig08_static_vs_replay, fig09_pareto, fig10_controls, fig11_thresholds, fig12_cross_frequency, fig13_band,
    fig14_component, fig15_scenario_time, fig16_scenario_roads, fig17_oversmoothing, fig18_tod_vs_tid,
]


def draw_all() -> dict[str, str]:
    status = {}
    for function in FIGURES:
        try:
            name = function()
            status[function.__name__] = name or "skipped: insufficient replay results"
        except Exception as error:  # noqa: BLE001
            plt.close("all")
            status[function.__name__] = f"failed: {type(error).__name__}: {error}"
    return status
