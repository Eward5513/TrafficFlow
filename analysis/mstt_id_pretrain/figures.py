"""Figures for the FFN96 identity audit. Each function writes one PNG and returns its name."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

FREQ = ("30min", "1h", "2h", "day")
COLORS = {"30min": "#1f77b4", "1h": "#ff7f0e", "2h": "#2ca02c", "day": "#d62728"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110, bbox_inches="tight")
    _plt().close(figure)
    return path.name


def training_curves(rows: list[dict], out: Path) -> list[str]:
    plt = _plt()
    names = []
    for axis in ("week", "road"):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
        for freq in FREQ:
            for ffn, style in ((96, "-"), (64, "--")):
                part = sorted([r for r in rows if r["axis"] == axis and r["frequency"] == freq and r["ffn_hidden_dim"] == ffn], key=lambda r: r["epoch_no"])
                if not part:
                    continue
                epochs = [r["epoch_no"] for r in part]
                label = f"{freq} FFN{ffn}"
                axes[0].plot(epochs, [r["val_inflow_mae"] for r in part], style, color=COLORS[freq], label=label)
                axes[1].plot(epochs, [r["train_inflow_mae_online"] for r in part], style, color=COLORS[freq], label=label)
                axes[2].plot(epochs, [r["val_mae"] for r in part], style, color=COLORS[freq], label=label)
        axes[0].set_title(f"{axis}: validation inflow MAE")
        axes[1].set_title(f"{axis}: train inflow MAE (online)")
        axes[2].set_title(f"{axis}: validation all-channel MAE")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.set_ylim(top=None)
        axes[0].set_ylim(2.4, 4.0)
        axes[1].set_ylim(2.4, 4.0)
        axes[0].legend(fontsize=7)
        names.append(_save(fig, out / f"training_curves_{axis}.png"))
    return names


def spectra(rows: list[dict], out: Path) -> str:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, axis in zip(axes, ("week", "road")):
        for freq in FREQ:
            for ffn, style in ((96, "-"), (64, "--")):
                part = [r for r in rows if r["axis"] == axis and r["frequency"] == freq and r["ffn_hidden_dim"] == ffn and r["table"] == "best_by_inflow"]
                if part:
                    cum = [part[0][f"cumulative_explained_{i}"] for i in range(1, 17)]
                    ax.plot(range(1, 17), cum, style, color=COLORS[freq], label=f"{freq} FFN{ffn}")
        ax.set_title(f"{axis}: cumulative explained variance (best_by_inflow table)")
        ax.set_xlabel("principal component")
        ax.axhline(0.95, color="gray", lw=0.5)
        ax.legend(fontsize=7)
    return _save(fig, out / "identity_spectrum.png")


def k_sweep(rows: list[dict], out: Path) -> str:
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    for row_index, axis in enumerate(("week", "road")):
        for col, (key, title) in enumerate((("mean_silhouette", "silhouette"), ("mean_davies_bouldin", "Davies-Bouldin"), ("mean_calinski_harabasz", "Calinski-Harabasz"))):
            ax = axes[row_index][col]
            for freq in FREQ:
                for ffn, style in ((96, "-o"), (64, "--x")):
                    part = sorted([r for r in rows if r["axis"] == axis and r["frequency"] == freq and r["ffn_hidden_dim"] == ffn and r.get(key) not in (None, "")], key=lambda r: int(r["k"]))
                    if part:
                        ax.plot([int(r["k"]) for r in part], [float(r[key]) for r in part], style, color=COLORS[freq], label=f"{freq} FFN{ffn}", ms=4)
            ax.set_xscale("log", base=2)
            ax.set_title(f"{axis}: {title}")
            ax.set_xlabel("K")
    axes[0][0].legend(fontsize=6)
    return _save(fig, out / "cluster_k_sweep.png")


def compression(rows: list[dict], baselines: dict[tuple, dict], out: Path) -> list[str]:
    plt = _plt()
    names = []
    for axis in ("week", "road"):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4), constrained_layout=True, sharey=False)
        for ax, freq in zip(axes, FREQ):
            for ffn, style in ((96, "-"), (64, ":")):
                part = sorted([r for r in rows if r["axis"] == axis and r["frequency"] == freq and r["ffn_hidden_dim"] == ffn], key=lambda r: int(r["k"]))
                if not part:
                    continue
                ks = [int(r["k"]) for r in part]
                ax.plot(ks, [100 * float(r["relative_delta"]) for r in part], style + "o", color="C0", label=f"representative FFN{ffn}", ms=4)
                ax.plot(ks, [100 * float(r["centroid_delta_mae"]) / float(r["original_val_inflow_mae"]) for r in part], style + "s", color="C1", label=f"centroid FFN{ffn}", ms=3)
                rnd = [(int(r["k"]), 100 * float(r["random_group_delta_mean"]) / float(r["original_val_inflow_mae"])) for r in part if r.get("random_group_delta_mean") not in (None, "")]
                if rnd:
                    ax.plot([a for a, _ in rnd], [b for _, b in rnd], style + "^", color="C2", label=f"random group FFN{ffn}", ms=3)
                base = baselines.get((axis, freq, ffn))
                if base and ffn == 96:
                    ax.axhline(100 * base["shuffle"] / base["original"] - 100, color="red", lw=0.8, ls="--", label="shuffle")
            for level in (1, 2, 5):
                ax.axhline(level, color="gray", lw=0.4)
            ax.set_xscale("log", base=2)
            ax.set_title(f"{axis} {freq}")
            ax.set_xlabel("K")
            ax.set_ylabel("validation inflow MAE increase (%)")
            ax.set_ylim(-1, None)
        axes[0].legend(fontsize=6)
        names.append(_save(fig, out / f"compression_curve_{axis}.png"))
    return names


def week_structure(freq: str, ffn: int, table: np.ndarray, stats: dict, labels: dict[int, np.ndarray], out: Path) -> list[str]:
    plt = _plt()
    names = []
    centered = table - table.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ vt[:2].T
    flow = stats["network_mean_inflow"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2), constrained_layout=True)
    sc = axes[0].scatter(pcs[:, 0], pcs[:, 1], c=flow, s=4, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="train network mean inflow")
    axes[0].set_title(f"{freq} FFN{ffn}: PCA colored by flow")
    sc = axes[1].scatter(pcs[:, 0], pcs[:, 1], c=stats["tod"], s=4, cmap="twilight")
    fig.colorbar(sc, ax=axes[1], label="time of day slot")
    axes[1].set_title("PCA colored by time of day")
    for ax, k in zip(axes[2:], (2, 4)):
        ax.scatter(pcs[:, 0], pcs[:, 1], c=labels[k], s=4, cmap="tab10")
        ax.set_title(f"PCA colored by K={k} class")
    names.append(_save(fig, out / f"week_pca_{freq}_ffn{ffn}.png"))
    fig, axes = plt.subplots(len((2, 4, 8)), 1, figsize=(14, 7), constrained_layout=True)
    for ax, k in zip(axes, (2, 4, 8)):
        image = ax.imshow(labels[k].reshape(7, 288), aspect="auto", interpolation="nearest", cmap="tab10", vmin=0, vmax=9)
        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(range(0, 288, 24), [f"{h * 2:02d}h" for h in range(12)])
        ax.set_title(f"{freq} FFN{ffn}: week-slot class, K={k}")
    names.append(_save(fig, out / f"week_heatmap_{freq}_ffn{ffn}.png"))
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    curve = flow.reshape(7, 288)
    for ax, k in zip(axes, (2, 4)):
        for dow in range(7):
            ax.plot(np.arange(288) / 12, curve[dow], color="lightgray", lw=0.6)
        colors = plt.get_cmap("tab10")
        for label in range(k):
            mask = labels[k] == label
            ax.scatter((np.arange(2016) % 288)[mask] / 12, flow[mask], s=3, color=colors(label), label=f"class {label}")
        ax.set_xlabel("hour of day")
        ax.set_ylabel("train network mean inflow")
        ax.set_title(f"K={k}: classes over the weekly flow curves (each weekday overlaid)")
        ax.legend(fontsize=7, markerscale=3)
    names.append(_save(fig, out / f"week_class_flow_{freq}_ffn{ffn}.png"))
    return names


def road_structure(freq: str, table: np.ndarray, scalars: dict, features: dict, labels: dict[int, np.ndarray], out: Path) -> list[str]:
    plt = _plt()
    names = []
    centered = table - table.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ vt[:2].T
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    sc = axes[0].scatter(pcs[:, 0], pcs[:, 1], c=np.log1p(scalars["inflow_mean"]), s=5, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="log1p train mean inflow")
    axes[0].set_title(f"{freq}: NID PCA colored by flow scale")
    axes[1].scatter(pcs[:, 0], pcs[:, 1], c=labels[4], s=5, cmap="tab10")
    axes[1].set_title("colored by K=4 class")
    axes[2].scatter(pcs[:, 0], pcs[:, 1], c=labels[8], s=5, cmap="tab10")
    axes[2].set_title("colored by K=8 class")
    names.append(_save(fig, out / f"road_pca_{freq}.png"))
    normalized = features["normalized_288"]
    mean = scalars["inflow_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    for label in range(8):
        members = np.flatnonzero((labels[8] == label) & (mean > 0))
        if members.size:
            axes[0].plot(np.arange(288) / 12, normalized[members].mean(axis=0), color=colors(label), label=f"class {label} (n={int((labels[8] == label).sum())})")
    axes[0].set_title(f"{freq}: K=8 class mean normalized daily curve (non-zero roads)")
    axes[0].set_xlabel("hour of day")
    axes[0].legend(fontsize=6)
    for label in range(8):
        axes[1].scatter(np.full((labels[8] == label).sum(), label) + np.random.default_rng(label).normal(0, 0.08, (labels[8] == label).sum()), np.log1p(mean[labels[8] == label]), s=4, color=colors(label))
    axes[1].set_title("log1p mean inflow by K=8 class")
    names.append(_save(fig, out / f"road_class_shape_{freq}.png"))
    return names


def evolution(rows: list[dict], out: Path) -> list[str]:
    plt = _plt()
    names = []
    for axis in ("week", "road"):
        fig, axes = plt.subplots(1, 4, figsize=(20, 4), constrained_layout=True)
        for freq in FREQ:
            for ffn, style in ((96, "-o"), (64, "--x")):
                part = sorted([r for r in rows if r["axis"] == axis and r["frequency"] == freq and r["ffn_hidden_dim"] == ffn and str(r["table"]).startswith(("epoch_", "init"))], key=lambda r: r["epoch_no"])
                if not part:
                    continue
                epochs = [r["epoch_no"] for r in part]
                label = f"{freq} FFN{ffn}"
                axes[0].plot(epochs, [r["entropy_effective_rank"] for r in part], style, color=COLORS[freq], label=label, ms=3)
                axes[1].plot([r["epoch_no"] for r in part if r.get("silhouette_k2") not in (None, "")], [r["silhouette_k2"] for r in part if r.get("silhouette_k2") not in (None, "")], style, color=COLORS[freq], ms=3)
                axes[2].plot([r["epoch_no"] for r in part if r.get("ari_vs_final_k2") not in (None, "")], [r["ari_vs_final_k2"] for r in part if r.get("ari_vs_final_k2") not in (None, "")], style, color=COLORS[freq], ms=3)
                key = "blocked_r2_network_inflow" if axis == "week" else "cv_r2_log_inflow_mean"
                axes[3].plot([r["epoch_no"] for r in part if r.get(key) not in (None, "")], [r[key] for r in part if r.get(key) not in (None, "")], style, color=COLORS[freq], ms=3)
        axes[0].set_title(f"{axis}: entropy effective rank")
        axes[1].set_title("silhouette at K=2")
        axes[2].set_title("ARI of K=2 labels vs final table")
        axes[3].set_title("decoding R2 of flow scale" if axis == "road" else "blocked R2 of network inflow")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.set_xscale("symlog", linthresh=10)
        axes[0].legend(fontsize=6)
        names.append(_save(fig, out / f"identity_evolution_{axis}.png"))
    return names


def cross_frequency(rows: list[dict], out: Path) -> list[str]:
    plt = _plt()
    names = []
    for axis in ("week", "road"):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for ax, k in zip(axes, (2, 4, 8)):
            matrix = np.full((4, 4), np.nan)
            for r in rows:
                if r["axis"] == axis and r["ffn_hidden_dim"] == 96 and int(r["k"]) == k:
                    i, j = FREQ.index(r["frequency_a"]), FREQ.index(r["frequency_b"])
                    matrix[i, j] = matrix[j, i] = float(r["ari"])
            np.fill_diagonal(matrix, 1.0)
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(4), FREQ)
            ax.set_yticks(range(4), FREQ)
            for i in range(4):
                for j in range(4):
                    if np.isfinite(matrix[i, j]):
                        ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
            ax.set_title(f"{axis} FFN96: ARI at K={k}")
        names.append(_save(fig, out / f"cross_frequency_ari_{axis}.png"))
    return names


def probe_bars(rows: list[dict], out: Path) -> list[str]:
    plt = _plt()
    names = []
    time_rows = [r for r in rows if r.get("scope") == "all_slots" and r.get("probe") == "ridge_trained_table" and r["ffn_hidden_dim"] == 96]
    targets = [name for name in dict.fromkeys(r["target"] for r in time_rows)]
    if time_rows:
        fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
        width = 0.2
        for index, freq in enumerate(FREQ):
            values = []
            for target in targets:
                match = [r for r in time_rows if r["frequency"] == freq and r["target"] == target]
                values.append(match[0]["r2"] if match else np.nan)
            ax.bar(np.arange(len(targets)) + index * width, values, width, color=COLORS[freq], label=freq)
        ax.set_xticks(np.arange(len(targets)) + 1.5 * width, targets, rotation=35, ha="right")
        ax.set_ylabel("blocked-CV R2")
        ax.set_title("TID FFN96: what a ridge probe decodes from the 16-d week table")
        ax.legend()
        names.append(_save(fig, out / "time_probe_r2.png"))
    return names
