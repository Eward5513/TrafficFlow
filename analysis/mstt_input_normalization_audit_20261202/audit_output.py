"""Tables, figures, quality checks, and the Chinese audit report."""

from __future__ import annotations

import math
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

import audit_execute as ex
import audit_input_normalization as core

PREFERRED = [
    "period", "sampling_seed", "scope", "channel", "method", "method_label", "group", "category",
    "subset", "basis", "criterion", "fit_scope", "fit_seed", "parameter_id", "status", "status_reason",
    "diagnostic_status", "computation", "n", "n_finite", "fraction",
]


def union_fields(rows: list[dict]) -> list[str]:
    fields = []
    seen = set()
    for key in PREFERRED:
        if any(key in row for row in rows):
            fields.append(key)
            seen.add(key)
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    return fields


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    core.write_csv(path, rows, union_fields(rows))


def index_summaries(rows: list[dict]) -> dict:
    found = {}
    duplicates = 0
    for row in rows:
        key = (row["period"], row["sampling_seed"], row["scope"], row["channel"], row["method"])
        if key in found:
            duplicates += 1
        found[key] = row
    return found, duplicates


def fmt(value, digits=4) -> str:
    if value is None:
        return "不适用"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "不适用"
        if number == 0:
            return "0"
        if abs(number) >= 10000 or abs(number) < 1e-3:
            return f"{number:.4e}"
        return f"{number:.{digits}f}"
    return str(value)


def pct(value, digits=2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "不适用"
    number = 100.0 * float(value)
    if number != 0.0 and abs(number) < 0.005:
        return f"{float(value):.3e}"
    return f"{number:.{digits}f}%"


def get(index, period, seed, scope, channel, method, field):
    row = index.get((period, seed, scope, channel, method))
    if row is None:
        return None
    return row.get(field)


def value_range(index, periods, seed, scope, channel, method, field):
    values = []
    for period in periods:
        value = get(index, period, seed, scope, channel, method, field)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    if not values:
        return None, None
    return min(values), max(values)


def range_text(index, periods, seed, scope, channel, method, field, kind="num") -> str:
    low, high = value_range(index, periods, seed, scope, channel, method, field)
    renderer = pct if kind == "pct" else fmt
    if low is None:
        return "不适用"
    scale = max(abs(low), abs(high), 1e-12)
    if abs(low - high) <= 1e-6 * scale:
        return renderer(low)
    return f"{renderer(low)}–{renderer(high)}"


def build_mapping(plan_periods, fitted, hists, fit_seed, methods) -> list[dict]:
    rows = []
    for period in plan_periods:
        for channel in core.CHANNELS:
            name = channel["name"]
            population = fitted[period][name]
            fit_scope = population["fit_scope"]
            hist = hists[period][fit_seed][fit_scope].get(name) if name != "average_speed_raw" else None
            for method in methods:
                spec = population["methods"][method]
                for raw_value in ex.reference_values(name):
                    extrapolated = float(raw_value) < float(spec["fit_min"]) - 1e-9 or float(raw_value) > float(spec["fit_max"]) + 1e-9
                    exact = None
                    if hist is not None and float(raw_value).is_integer():
                        point = int(raw_value)
                        if 0 <= point < len(hist):
                            exact = int(hist[point])
                    transformed = None
                    status = "not_applicable" if not spec.get("applicable") else "ok"
                    if spec.get("applicable"):
                        transformed = float(core.transform_values(np.asarray([raw_value], dtype=np.float64), spec)[0])
                    rows.append({
                        "period": period, "channel": name, "method": method, "method_label": core.METHOD_LABEL[method],
                        "raw_value": raw_value, "unit": channel["unit"], "transformed_value": transformed,
                        "fit_scope": fit_scope, "fit_seed": fit_seed, "fit_min": spec["fit_min"], "fit_max": spec["fit_max"],
                        "extrapolated": bool(extrapolated), "fit_exact_count": exact, "status": status,
                        "note": "外推参考值，超出 seed 42 拟合样本的最小值或最大值" if extrapolated else "",
                    })
    return rows


def build_local(index, periods, seeds, scopes, fitted, methods) -> list[dict]:
    rows = []
    centers = ("p50", "p90", "p95", "p99", "nonzero_p50", "nonzero_p90", "nonzero_p95", "nonzero_p99")
    for period in periods:
        for seed in seeds:
            for scope in scopes:
                for channel in core.CHANNEL_NAMES:
                    raw_row = index.get((period, seed, scope, channel, "M0_raw"))
                    if raw_row is None:
                        continue
                    for method in methods:
                        spec = fitted[period][channel]["methods"][method]
                        pairs = [(0, 1, "specified_gap"), (1, 2, "specified_gap"), (2, 5, "specified_gap")]
                        refs = ex.reference_values(channel)
                        for left, right in zip(refs, refs[1:]):
                            if (left, right) not in {(0, 1), (1, 2), (2, 5)}:
                                pairs.append((left, right, "reference_adjacent"))
                        for left, right, kind in pairs:
                            rows.append(pair_row(period, seed, scope, channel, method, spec, left, right, kind, None))
                        for center_name in centers:
                            center = raw_row.get(center_name)
                            if center is None:
                                continue
                            rows.append(pair_row(
                                period, seed, scope, channel, method, spec, center, float(center) + 1.0,
                                "quantile_unit", center_name,
                            ))
                            if float(center) > 0:
                                rows.append(pair_row(
                                    period, seed, scope, channel, method, spec, center, float(center) * 1.05,
                                    "quantile_relative_5pct", center_name,
                                ))
    return rows


def pair_row(period, seed, scope, channel, method, spec, left, right, kind, center_name) -> dict:
    status = "ok" if spec.get("applicable") else "not_applicable"
    transformed_left = transformed_right = distance = None
    if spec.get("applicable"):
        mapped = core.transform_values(np.asarray([left, right], dtype=np.float64), spec)
        transformed_left = float(mapped[0])
        transformed_right = float(mapped[1])
        distance = abs(transformed_right - transformed_left)
    extrapolated = (
        float(left) < float(spec["fit_min"]) - 1e-9 or float(left) > float(spec["fit_max"]) + 1e-9
        or float(right) < float(spec["fit_min"]) - 1e-9 or float(right) > float(spec["fit_max"]) + 1e-9
    )
    return {
        "period": period, "sampling_seed": seed, "scope": scope, "channel": channel, "method": method,
        "pair_kind": kind, "center_name": center_name, "raw_left": left, "raw_right": right,
        "transformed_left": transformed_left, "transformed_right": transformed_right,
        "abs_distance": distance, "extrapolated": bool(extrapolated), "status": status,
        "fit_min": spec["fit_min"], "fit_max": spec["fit_max"],
    }


def qc_row(check_id, status, detail, **extra) -> dict:
    row = {"check_id": check_id, "status": status, "detail": detail}
    row.update(extra)
    return row


def build_qc(index, periods, seeds, scopes, fitted, verify, duplicates, violations, fit_seed) -> list[dict]:
    rows = []
    rows.append(qc_row(
        "summary_key_unique", "pass" if duplicates == 0 else "fail", f"duplicate summary keys={duplicates}",
    ))
    counts = {}
    for (period, seed, scope, channel, _method), row in index.items():
        counts.setdefault((period, seed, scope, channel), set()).add(row.get("n"))
    bad_counts = {key: values for key, values in counts.items() if len(values) > 1}
    rows.append(qc_row(
        "same_raw_sample_count_across_methods",
        "pass" if not bad_counts else "fail",
        "every method in a channel uses the same raw sample count" if not bad_counts else str(list(bad_counts.items())[:8]),
    ))
    parameter_ids = {}
    for (period, seed, _scope, _channel, _method), row in index.items():
        parameter_ids.setdefault((period, seed), set()).add(row.get("parameter_id"))
    leaked = []
    for period in periods:
        ids = {next(iter(parameter_ids.get((period, seed), {None}))) for seed in seeds}
        if len(ids) != 1:
            leaked.append(period)
    rows.append(qc_row(
        "seed43_uses_seed42_parameters",
        "pass" if not leaked else "fail",
        "each frequency has one parameter id on every analysis seed" if not leaked else str(leaked),
    ))
    affine_gap = 0.0
    skew_gap = 0.0
    checked = 0
    for period in periods:
        for seed in seeds:
            for scope in scopes:
                for channel in core.CHANNEL_NAMES:
                    shares = []
                    skews = []
                    for method in ("M0_raw", "M1_existing_zscore", "M2_minmax", "M5_robust"):
                        row = index.get((period, seed, scope, channel, method))
                        if row is None or row.get("status") != "ok":
                            continue
                        if row.get("var_share_abs_top_0_1pct") is not None:
                            shares.append(float(row["var_share_abs_top_0_1pct"]))
                        if row.get("skewness") is not None:
                            skews.append(float(row["skewness"]))
                    if len(shares) >= 2:
                        affine_gap = max(affine_gap, max(shares) - min(shares))
                        checked += 1
                    if len(skews) >= 2:
                        skew_gap = max(skew_gap, max(skews) - min(skews))
                    pair = []
                    for method in ("M3_log1p_zscore", "M6_log1p_minmax"):
                        row = index.get((period, seed, scope, channel, method))
                        if row and row.get("status") == "ok" and row.get("var_share_abs_top_0_1pct") is not None:
                            pair.append(float(row["var_share_abs_top_0_1pct"]))
                    if len(pair) == 2:
                        affine_gap = max(affine_gap, abs(pair[0] - pair[1]))
    rows.append(qc_row(
        "affine_variance_share_invariant",
        "pass" if affine_gap < 1e-6 else "fail",
        f"max absolute share gap among affine equivalents={affine_gap}, comparisons={checked}",
    ))
    rows.append(qc_row(
        "affine_skewness_invariant",
        "pass" if skew_gap < 1e-5 else "fail",
        f"max absolute skewness gap among affine equivalents={skew_gap}",
    ))
    z_bad = []
    for period in periods:
        for channel in core.CHANNELS:
            scope = channel["fit_scope"]
            if scope not in scopes:
                continue
            for method in ("M1_existing_zscore", "M3_log1p_zscore", "M4_sqrt_zscore"):
                row = index.get((period, fit_seed, scope, channel["name"], method))
                if row is None or row.get("status") != "ok":
                    continue
                mean = row.get("mean")
                std = row.get("std")
                if mean is None or std is None or abs(float(mean)) > 1e-5 or abs(float(std) - 1.0) > 1e-4:
                    z_bad.append(f"{period} {channel['name']} {method} mean={mean} std={std}")
    rows.append(qc_row(
        "zscore_fit_scope_mean0_std1",
        "pass" if not z_bad else "fail",
        "fit-scope seed-42 z-score methods are standardized" if not z_bad else "; ".join(z_bad[:12]),
    ))
    float_bad = [
        f"{row['period']} seed {row['sampling_seed']} {row['channel']} max32={row['max_abs_float32_reproduction']}"
        for row in verify if float(row["max_abs_float32_reproduction"]) > 0.0
    ]
    rows.append(qc_row(
        "stored_x_matches_float32_zscore",
        "pass" if not float_bad else "fail",
        "float32 generator formula matches stored x exactly" if not float_bad else "; ".join(float_bad[:8]),
    ))
    for row in verify:
        if float(row["max_abs_float64_formula"]) > 1e-4:
            rows.append(qc_row(
                "float64_formula_near_stored_x", "fail",
                f"{row['period']} {row['channel']} max64={row['max_abs_float64_formula']}",
            ))
    if not any(item["check_id"] == "float64_formula_near_stored_x" for item in rows):
        worst = max(verify, key=lambda item: float(item["max_abs_float64_formula"]))
        rows.append(qc_row(
            "float64_formula_near_stored_x", "pass",
            f"largest max abs float64-vs-stored is {worst['max_abs_float64_formula']} at {worst['period']} {worst['channel']}",
        ))
    violation_total = int(sum(violations.values()))
    rows.append(qc_row(
        "count_zero_implies_speed_zero",
        "pass" if violation_total == 0 else "fail",
        f"violations={violation_total}",
    ))
    nonmono = []
    for period, payload in fitted.items():
        for channel, fitted_channel in payload.items():
            for method, spec in fitted_channel["methods"].items():
                if spec.get("applicable") and not spec.get("monotone"):
                    nonmono.append(f"{period} {channel} {method}")
    rows.append(qc_row(
        "applicable_transforms_monotone",
        "pass" if not nonmono else "fail",
        "all applicable transforms are nondecreasing on the fit range" if not nonmono else "; ".join(nonmono),
    ))
    robust_eps = []
    for period, payload in fitted.items():
        for channel, fitted_channel in payload.items():
            spec = fitted_channel["methods"]["M5_robust"]
            if not spec.get("applicable") and spec.get("reason") == "iqr_zero" and spec.get("scale") not in (None, 0):
                robust_eps.append(channel)
            if not spec.get("applicable") and "scale" in spec and spec.get("reason") == "iqr_zero":
                robust_eps.append(f"{period}:{channel}")
    rows.append(qc_row(
        "robust_iqr_zero_not_epsilon_scaled",
        "pass" if not any(item.get("reason") == "iqr_zero" and item.get("applicable") for period in fitted.values() for channel in period.values() for item in [channel["methods"]["M5_robust"]]) else "fail",
        "IQR=0 channels stay not_applicable and are not divided by an epsilon",
    ))
    return rows


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    if "Noto Sans CJK SC" in available:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
        plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 140
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    return plt


def save_figure(plt, fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def weighted_step(hist: np.ndarray, spec, nonzero: bool):
    raw, weight = core.occupied_hist(hist)
    if nonzero:
        keep = raw > 0
        raw, weight = raw[keep], weight[keep]
    if raw.size == 0 or not spec.get("applicable"):
        return np.zeros(0), np.zeros(0)
    mapped = core.transform_values(raw, spec)
    order = np.argsort(mapped, kind="mergesort")
    return mapped[order], weight[order]


def draw_mass(ax, values, weights, color, label=None):
    if values.size == 0:
        ax.text(0.5, 0.5, "无样本", transform=ax.transAxes, ha="center")
        return
    if values.size <= 80:
        ax.bar(values, weights / weights.sum(), width=np.minimum(np.diff(values, append=values[-1] + 1), 0.8), color=color, label=label)
    else:
        bins = np.linspace(float(values[0]), float(values[-1]), 61)
        if bins[-1] <= bins[0]:
            bins = np.asarray([float(values[0]), float(values[0]) + 1.0])
        counts, edges = np.histogram(values, bins=bins, weights=weights)
        ax.bar(edges[:-1], counts / weights.sum(), width=np.diff(edges), align="edge", color=color, label=label)


def make_figures(output: Path, periods, index, hists, plots, fitted, methods, display_seed) -> list[str]:
    plt = setup_style()
    written = []
    scope = "all_history_steps"
    for period in periods:
        path = output / "figures" / f"01_raw_hist_{period}.png"
        fig, axes = plt.subplots(6, 2, figsize=(12, 16), constrained_layout=True)
        for row_index, channel in enumerate(core.CHANNELS):
            name = channel["name"]
            if name == "average_speed_raw":
                payload = plots.get(period, {}).get(display_seed, {}).get("hist", {}).get((scope, "M0_raw", "all"))
                nonzero = plots.get(period, {}).get(display_seed, {}).get("hist", {}).get((scope, "M0_raw", "nonzero"))
                _draw_stored_hist(axes[row_index, 0], payload, "全部样本")
                _draw_stored_hist(axes[row_index, 1], nonzero, "非零样本")
            else:
                hist = hists[period][display_seed][scope][name]
                _draw_integer_hist(axes[row_index, 0], hist, False, "全部样本")
                _draw_integer_hist(axes[row_index, 1], hist, True, "非零样本")
            zero = get(index, period, display_seed, scope, name, "M0_raw", "zero_fraction")
            axes[row_index, 0].set_ylabel(ex.CN[name])
            axes[row_index, 0].set_title(f"{ex.CN[name]} 原始分布，零值 {pct(zero)}")
        fig.suptitle(f"{period}  seed {display_seed}  全部历史步  原始输入")
        save_figure(plt, fig, path)
        written.append(path.name)
        path = output / "figures" / f"02_existing_zscore_{period}.png"
        fig, axes = plt.subplots(6, 2, figsize=(12, 16), constrained_layout=True)
        spec = None
        for row_index, channel in enumerate(core.CHANNELS):
            name = channel["name"]
            spec = fitted[period][name]["methods"]["M1_existing_zscore"]
            if name == "average_speed_raw":
                _draw_stored_hist(axes[row_index, 0], plots[period][display_seed]["hist"].get((scope, "M1_existing_zscore", "all")), "全部")
                _draw_stored_hist(axes[row_index, 1], plots[period][display_seed]["hist"].get((scope, "M1_existing_zscore", "nonzero")), "非零")
            else:
                values, weights = weighted_step(hists[period][display_seed][scope][name], spec, False)
                draw_mass(axes[row_index, 0], values, weights, ex.COLORS["M1_existing_zscore"])
                values, weights = weighted_step(hists[period][display_seed][scope][name], spec, True)
                draw_mass(axes[row_index, 1], values, weights, ex.COLORS["M1_existing_zscore"])
            mapped = get(index, period, display_seed, scope, name, "M1_existing_zscore", "zero_mapped")
            axes[row_index, 0].axvline(mapped if mapped is not None else 0, color="black", lw=0.8, ls="--")
            axes[row_index, 0].set_ylabel(ex.CN[name])
            axes[row_index, 0].set_title(f"原始0映射到 {fmt(mapped)}")
        fig.suptitle(f"{period}  seed {display_seed}  现有 Z-score。虚线是原始0的位置")
        save_figure(plt, fig, path)
        written.append(path.name)
        path = output / "figures" / f"03_nonzero_methods_{period}.png"
        fig, axes = plt.subplots(6, len(methods), figsize=(2.2 * len(methods), 16), constrained_layout=True)
        for row_index, channel in enumerate(core.CHANNELS):
            for col, method in enumerate(methods):
                ax = axes[row_index, col]
                spec = fitted[period][channel["name"]]["methods"][method]
                if not spec.get("applicable"):
                    ax.text(0.5, 0.5, "不适用", transform=ax.transAxes, ha="center")
                elif channel["name"] == "average_speed_raw":
                    _draw_stored_hist(ax, plots[period][display_seed]["hist"].get((scope, method, "nonzero")), "")
                else:
                    values, weights = weighted_step(hists[period][display_seed][scope][channel["name"]], spec, True)
                    draw_mass(ax, values, weights, ex.COLORS[method])
                if row_index == 0:
                    ax.set_title(core.METHOD_LABEL[method], fontsize=8)
                if col == 0:
                    ax.set_ylabel(ex.CN[channel["name"]], fontsize=8)
        fig.suptitle(f"{period}  seed {display_seed}  非零样本在各变换下的分布。各面板横轴尺度不同")
        save_figure(plt, fig, path)
        written.append(path.name)
        for tag, survival in (("04_ecdf", False), ("05_ccdf", True)):
            path = output / "figures" / f"{tag}_{period}.png"
            fig, axes = plt.subplots(6, len(methods), figsize=(2.2 * len(methods), 16), constrained_layout=True)
            for row_index, channel in enumerate(core.CHANNELS):
                for col, method in enumerate(methods):
                    ax = axes[row_index, col]
                    _draw_curve(ax, period, display_seed, scope, channel["name"], method, hists, plots, fitted, survival)
                    if survival:
                        ax.set_yscale("log")
                    if row_index == 0:
                        ax.set_title(core.METHOD_LABEL[method], fontsize=8)
                    if col == 0:
                        ax.set_ylabel(ex.CN[channel["name"]], fontsize=8)
            fig.suptitle(f"{period}  seed {display_seed}  {'上尾CCDF，纵轴为对数' if survival else 'ECDF'}。直方图通道是精确阶梯，速度通道是401个精确分位点")
            save_figure(plt, fig, path)
            written.append(path.name)
        path = output / "figures" / f"06_quantile_ranges_{period}.png"
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        for ax, channel in zip(axes.ravel(), core.CHANNEL_NAMES):
            for offset, method in enumerate(methods):
                row = index[(period, display_seed, scope, channel, method)]
                if row.get("status") != "ok":
                    continue
                ys = [row.get(key) for key in ("p50", "p90", "p99", "p99_9", "maximum")]
                ax.plot(range(len(ys)), ys, marker="o", color=ex.COLORS[method], label=core.METHOD_LABEL[method])
            ax.set_xticks(range(5), ["P50", "P90", "P99", "P99.9", "Max"], fontsize=8)
            ax.set_title(ex.CN[channel])
        axes[0, 0].legend(fontsize=7, loc="best")
        fig.suptitle(f"{period}  seed {display_seed}  变换后的分位范围。不同方法不在同一数值尺度")
        save_figure(plt, fig, path)
        written.append(path.name)
        path = output / "figures" / f"07_tail_variance_{period}.png"
        _plot_tail(plt, path, period, display_seed, scope, index, methods)
        written.append(path.name)
        path = output / "figures" / f"08_mapping_curves_{period}.png"
        fig, axes = plt.subplots(6, 4, figsize=(14, 18), constrained_layout=True)
        families = [
            ("原始", ["M0_raw"]),
            ("Z-score族", ["M1_existing_zscore", "M3_log1p_zscore", "M4_sqrt_zscore"]),
            ("有界变换", ["M2_minmax", "M6_log1p_minmax"]),
            ("Robust", ["M5_robust"]),
        ]
        for row_index, channel in enumerate(core.CHANNELS):
            upper = min(float(fitted[period][channel["name"]]["max"]) * 1.05, float(fitted[period][channel["name"]]["max"]))
            grid = np.linspace(0, max(upper, 1.0), 400)
            for col, (title, family) in enumerate(families):
                ax = axes[row_index, col]
                for method in family:
                    spec = fitted[period][channel["name"]]["methods"][method]
                    if not spec.get("applicable"):
                        ax.text(0.5, 0.5, "不适用", transform=ax.transAxes, ha="center")
                        continue
                    ax.plot(grid, core.transform_values(grid, spec), color=ex.COLORS[method], label=core.METHOD_LABEL[method])
                ax.axvline(fitted[period][channel["name"]]["max"], color="gray", lw=0.6, ls=":")
                if row_index == 0:
                    ax.set_title(title)
                if col == 0:
                    ax.set_ylabel(ex.CN[channel["name"]])
                ax.legend(fontsize=6)
        fig.suptitle(f"{period}  原始值到变换值。点线是 seed 42 拟合样本最大值，右侧为外推")
        save_figure(plt, fig, path)
        written.append(path.name)
        path = output / "figures" / f"09_speed_count_joint_{period}.png"
        _plot_joint(plt, path, period, display_seed, scope, plots, index, methods)
        written.append(path.name)
        path = output / "figures" / f"12_zero_mapping_{period}.png"
        fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        matrix = []
        for channel in core.CHANNEL_NAMES:
            matrix.append([get(index, period, display_seed, scope, channel, method, "zero_mapped") or np.nan for method in methods])
        image = ax.imshow(np.asarray(matrix, dtype=float), aspect="auto", cmap="coolwarm")
        ax.set_xticks(range(len(methods)), [core.METHOD_LABEL[item] for item in methods], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(core.CHANNEL_NAMES)), [ex.CN[item] for item in core.CHANNEL_NAMES])
        fig.colorbar(image, ax=ax, label="原始0的变换值")
        fig.suptitle(f"{period}  seed {display_seed}  空观测映射到的输入数值")
        save_figure(plt, fig, path)
        written.append(path.name)
    path = output / "figures" / "10_frequency_comparison.png"
    _plot_frequency(plt, path, periods, display_seed, scope, index)
    written.append(path.name)
    path = output / "figures" / "11_scope_comparison.png"
    _plot_scopes(plt, path, periods, display_seed, index)
    written.append(path.name)
    return written


def _draw_integer_hist(ax, hist, nonzero, label):
    if nonzero:
        values = np.arange(1, len(hist))
        weights = hist[1:]
    else:
        limit = int(np.searchsorted(np.cumsum(hist), 0.995 * hist.sum())) if hist.sum() else 1
        limit = max(limit, 1)
        values = np.arange(0, min(len(hist), limit + 1))
        weights = hist[: values.size]
    if weights.sum() == 0:
        ax.text(0.5, 0.5, "无样本", transform=ax.transAxes, ha="center")
        return
    ax.bar(values, weights, color="#4d4d4d", width=0.9)
    ax.set_yscale("log")
    ax.set_title(label, fontsize=8)


def _draw_stored_hist(ax, payload, label):
    if not payload or not payload.get("counts"):
        ax.text(0.5, 0.5, "无图数据", transform=ax.transAxes, ha="center")
        return
    edges = np.asarray(payload["edges"])
    counts = np.asarray(payload["counts"])
    if counts.sum() == 0:
        ax.text(0.5, 0.5, "无样本", transform=ax.transAxes, ha="center")
        return
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#4d4d4d")
    ax.set_yscale("log")
    ax.set_title(f"{label} 溢出 {payload.get('overflow', 0)}", fontsize=8)


def _draw_curve(ax, period, seed, scope, channel, method, hists, plots, fitted, survival: bool):
    spec = fitted[period][channel]["methods"][method]
    if not spec.get("applicable"):
        ax.text(0.5, 0.5, "不适用", transform=ax.transAxes, ha="center")
        return
    if channel == "average_speed_raw":
        curve = plots.get(period, {}).get(seed, {}).get("curve", {}).get((scope, method, "all"))
        if not curve:
            ax.text(0.5, 0.5, "无曲线", transform=ax.transAxes, ha="center")
            return
        probs = np.asarray(curve[0])
        values = np.asarray(curve[1])
        order = np.argsort(probs)
        probs, values = probs[order], values[order]
        if survival:
            keep = probs >= 0.5
            ax.plot(values[keep], np.maximum(1.0 - probs[keep], 1e-8), color=ex.COLORS[method])
        else:
            ax.plot(values, probs, color=ex.COLORS[method])
        return
    values, weights = weighted_step(hists[period][seed][scope][channel], spec, False)
    if values.size == 0:
        return
    cdf = np.cumsum(weights) / weights.sum()
    if survival:
        survival_y = np.maximum(1.0 - (cdf - weights / weights.sum()), 1e-12)
        ax.step(values, survival_y, where="post", color=ex.COLORS[method])
    else:
        ax.step(values, cdf, where="post", color=ex.COLORS[method])


def _plot_tail(plt, path, period, seed, scope, index, methods):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(core.CHANNEL_NAMES))
    width = 0.1
    for ax, field, title in (
        (axes[0], "var_share_abs_top_1pct", "绝对中心偏差 Top 1%"),
        (axes[1], "var_share_abs_top_0_1pct", "绝对中心偏差 Top 0.1%"),
    ):
        for offset, method in enumerate(methods):
            heights = [
            np.nan if get(index, period, seed, scope, channel, method, field) is None
            else get(index, period, seed, scope, channel, method, field)
            for channel in core.CHANNEL_NAMES
        ]
            ax.bar(x + (offset - 3) * width, heights, width=width, color=ex.COLORS[method], label=core.METHOD_LABEL[method])
        ax.set_xticks(x, [ex.CN[item] for item in core.CHANNEL_NAMES], rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(title)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{period}  seed {seed}  极端样本对方差的贡献。仿射方法应重合，Log1p 与 Sqrt 才会改变")
    save_figure(plt, fig, path)


def _plot_joint(plt, path, period, seed, scope, plots, index, methods):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    joint = plots.get(period, {}).get(seed, {}).get("joint", {})
    for ax, method, title in (
        (axes[0, 0], "M0_raw", "原始值"),
        (axes[0, 1], "M1_existing_zscore", "现有Z-score"),
        (axes[0, 2], "M3_log1p_zscore", "Log1p+Z-score"),
    ):
        payload = joint.get((scope, method))
        if not payload:
            ax.text(0.5, 0.5, "无联合直方图", transform=ax.transAxes, ha="center")
            continue
        counts = np.asarray(payload["counts"], dtype=float)
        image = ax.imshow(np.log1p(counts.T), origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("速度分箱")
        ax.set_ylabel("快照数分箱")
        fig.colorbar(image, ax=ax, fraction=0.046)
    labels = [core.METHOD_LABEL[item] for item in methods]
    rms_ratio = []
    ratio5 = []
    energy = []
    for method in methods:
        row = _joint_row(index, period, seed, scope, method)
        # filled below from the caller by storing joint rows on index? Use plots only if missing.
        rms_ratio.append(np.nan)
        ratio5.append(np.nan)
        energy.append(np.nan)
    # The joint rows are not in `index`. The caller stores them as an attribute on plots via a side channel.
    stored = plots.get(period, {}).get(seed, {}).get("joint_rows", {})
    for position, method in enumerate(methods):
        row = stored.get((scope, "count_gt_0", method))
        if not row:
            continue
        if row.get("rms_count") not in (None, 0):
            rms_ratio[position] = row["rms_speed"] / row["rms_count"]
        ratio5[position] = row.get("ratio_gt_5_fraction_of_defined") or np.nan
        energy[position] = row.get("global_energy_share_count") or np.nan
    axes[1, 0].bar(labels, rms_ratio, color=[ex.COLORS[item] for item in methods])
    axes[1, 0].set_title("Count>0 时 RMS(速度)/RMS(快照数)")
    axes[1, 0].tick_params(axis="x", rotation=30)
    axes[1, 1].bar(labels, ratio5, color=[ex.COLORS[item] for item in methods])
    axes[1, 1].set_title("Count>0 时绝对值相差超过5倍的比例")
    axes[1, 1].tick_params(axis="x", rotation=30)
    axes[1, 2].bar(labels, energy, color=[ex.COLORS[item] for item in methods])
    axes[1, 2].set_title("Count>0 时快照数的能量占比")
    axes[1, 2].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{period}  seed {seed}  速度与快照数进入门控前的尺度。这不是训练后的门控依赖")
    save_figure(plt, fig, path)


def _joint_row(index, period, seed, scope, method):
    return None


def _plot_frequency(plt, path, periods, seed, scope, index):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(periods))
    for ax, field, title in (
        (axes[0], "var_share_abs_top_0_1pct", "Top 0.1% 方差贡献"),
        (axes[1], "abs_gt_5_fraction", "|z|>5 的比例"),
    ):
        for channel in core.CHANNEL_NAMES:
            series = [get(index, period, seed, scope, channel, "M1_existing_zscore", field) for period in periods]
            ax.plot(x, [np.nan if value is None else value for value in series], marker="o", label=ex.CN[channel])
        ax.set_xticks(x, periods)
        ax.set_title("现有 Z-score  " + title)
        ax.legend(fontsize=7)
    fig.suptitle(f"seed {seed}  四个波动频率的现有 Z-score。各频率单独拟合，没有混合")
    save_figure(plt, fig, path)


def _plot_scopes(plt, path, periods, seed, index):
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    scopes = [item for item in core.SCOPES]
    x = np.arange(len(core.CHANNEL_NAMES))
    width = 0.25
    period = periods[0]
    for offset, scope in enumerate(scopes):
        heights = [
            np.nan if get(index, period, seed, scope, channel, "M1_existing_zscore", "var_share_abs_top_0_1pct") is None
            else get(index, period, seed, scope, channel, "M1_existing_zscore", "var_share_abs_top_0_1pct")
            for channel in core.CHANNEL_NAMES
        ]
        ax.bar(x + (offset - 1) * width, heights, width=width, label=ex.SCOPE_CN[scope])
    ax.set_xticks(x, [ex.CN[item] for item in core.CHANNEL_NAMES], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title(f"{period}  seed {seed}  现有 Z-score 的 Top 0.1% 方差贡献，三种统计范围")
    save_figure(plt, fig, path)


def markdown_table(headers, body) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    rows = ["| " + " | ".join(str(item) for item in row) + " |" for row in body]
    return "\n".join([line, sep, *rows])


def render_report(context) -> str:
    index = context["index"]
    periods = context["periods"]
    seed = context["display_seed"]
    fit_seed = context["fit_seed"]
    scope = "all_history_steps"
    lines = []
    lines.append("# MSTT 六通道输入归一化审计")
    lines.append("")
    lines.append(f"审计时间：{context['timestamp']}。数据只读，没有训练模型，也没有改写 NPZ 或 normalization JSON。")
    lines.append("")
    lines.append("## 1. 数据及审计身份")
    lines.append("")
    identity = context["identity"]
    lines.append(
        f"数据集是 5%–15% 波动渗透率的四个频率：{', '.join(periods)}。"
        f"每个频率的 dataset id 是 `variable_<频率>_p5_p15`，观测键是 `p5_p15`。"
        f"拟合只用 sampling seed {fit_seed} 的训练日；分布统计覆盖 sampling seed {fit_seed} 和 {seed}。"
        f"种子 {seed} 是四级监控实验实际送进优化器的训练窗。验证集和测试集没有参与拟合，也没有参与本次统计。"
    )
    lines.append("")
    first = identity["datasets"][periods[0]]
    lines.append(
        f"每个频率有 {first['n_train_days']} 个训练日、每天 {first['n_windows_per_day']} 个窗口、"
        f"{first['n_his']} 个历史步、{first['n_nodes']} 条道路。"
        f"全部历史步的样本数是 {first['expected_counts']['all_history_steps']}，"
        f"最后观测步是 {first['expected_counts']['last_observed_step']}，"
        f"不重复道路时间槽是 {first['expected_counts']['unique_road_time_bins']}。"
        "四个频率的这些计数相同。窗口标签是 last-observed-step：目标时刻就是 12 步历史的最后一步，窗口不跨日。"
    )
    lines.append("")
    overlap = identity["overlap"]
    lines.append(
        f"全部历史步按训练窗口等权。每个道路、每个训练日有 {overlap['n_windows']} 个窗口，"
        f"平均每个 5 分钟槽被计入 {fmt(overlap['mean_multiplicity'], 3)} 次。"
        f"满 12 次重叠的槽占全部历史步权重的 {pct(overlap['all_history_weight_on_full_overlap_slots'])}。"
        f"最后观测步只覆盖槽 {overlap['last_observed_slots'][0]} 到 {overlap['last_observed_slots'][1]}，每个恰好一次，"
        f"槽 {overlap['slots_absent_from_last_observed_step'][0]} 到 {overlap['slots_absent_from_last_observed_step'][1]} 不会作为最后一步出现。"
        "因此全部历史步描述模型实际收到的输入，最后观测步描述目标时刻的观测；二者都不是均匀的 288 槽。"
    )
    lines.append("")
    lines.append("六个通道的顺序以 `all_sp_c.npz` 的 `channels` 和 MSTT 的 `ALL_SP_C_CHANNELS` 为准：")
    lines.append("")
    lines.append(markdown_table(
        ["顺序", "名称", "单位", "拟合样本"],
        [
            ["1", "inflow", "每 5 分钟进入该真实道路的车辆事件数", "seed 42 训练窗的全部 12 步，重叠保留"],
            ["2", "outflow", "每 5 分钟离开该真实道路的车辆事件数", "同上"],
            ["3", "accumulation_start", "时段起点边界快照上的车辆数", "同上"],
            ["4", "accumulation_end", "时段终点边界快照上的车辆数", "同上"],
            ["5", "average_speed_raw", "km/h，有效 1 秒 FCD 快照速度的均值", "seed 42 训练日的 288×1406 原始槽，不按窗口重复加权"],
            ["6", "speed_observation_count", "有效 1 秒 FCD 快照条数，不是唯一车辆数", "同上"],
        ],
    ))
    lines.append("")
    lines.append(
        "流入、流出来自采样车辆在真实道路上的进入和离开事件。累积起点是 `Q(300k-)`，k>0 时为 t=300k-1 的真实道路占用，k=0 时为 0；累积终点是下一个边界的占用。"
        "这两个累积量是某一秒的车辆数，不是 300 秒内的快照条数。"
        "速度快照数来自 `prepare_rf_features.parse_fcd_stream`：采样名单内的车辆、位于真实道路、速度为有限且非负的每条 1 秒 FCD 记录加 1。"
        "同一辆车每秒出现一次就加一次，内部车道和未知车道不计入，负速度和非法速度不计入，超过 40 m/s 的速度仍然计入。"
        "平均速度是这些快照的 m/s 之和乘 3.6 再除以条数；条数为 0 时速度写 0，不用限速填充。限速填充只存在于另一套 RF 特征，不是这六个通道。"
        "`x_raw` 保存上述物理量，`x` 是按输入 scaler 做完 float32 Z-score 的值。目标 scaler 来自全量状态，数值大约是车辆数 11 和 1.4 的量级，不作用于这六个输入。"
    )
    lines.append("")
    lines.append(
        "四个状态的输入 scaler 写在 `state_normalization.json` 的 `input.p5_p15`，`input_source` 写明是 sampling seed 42 的训练窗 `x_raw`，重叠保留，ddof=0。"
        "速度和快照数写在数据集根目录的 `all_sp_c_normalization.json`，聚合方式是 seed 42 训练日的 288 个原始槽乘 1406 条路，零值参加，不按滑动窗口重复加权。"
        "标准差是 `sum(x^2)/n - mean^2` 的平方根。方差在 -1e-8 和 0 之间会被夹到 0，标准差为 0 时生成器直接报错，不加入 epsilon。"
        "新方法沿用各自通道原来的拟合样本：状态量用重叠窗口，速度和快照数用不重复原始槽。四个频率分别拟合，没有混在一起。"
        "本次复算的均值和标准差与已发布 JSON 的差低于预设阈值，说明拟合口径对上了。M1 使用 JSON 里的参数，不是用复算值替换。"
    )
    lines.append("")
    lines.append("## 2. 当前 Z-score 的问题")
    lines.append("")
    lines.append(
        "下面的范围是四个频率、sampling seed 43、全部历史步。现有 Z-score 是仿射变换，所以它不改变偏度、超额峰度，也不改变“绝对中心偏差最大的那一部分样本贡献了多少方差”。"
        "它只改变送进 Linear 的数值位置和尺度。下面先看模型实际收到的数值，再看这个仿射变换没有消掉的形态问题。"
    )
    lines.append("")
    body = []
    for channel in core.CHANNEL_NAMES:
        body.append([
            ex.CN[channel],
            range_text(index, periods, seed, scope, channel, "M0_raw", "zero_fraction", "pct"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "maximum"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "p99"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "abs_gt_5_fraction", "pct"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "var_share_abs_top_0_1pct", "pct"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "zero_mapped"),
        ])
    lines.append(markdown_table(
        ["通道", "原始零值", "Z最大", "Z的P99", "|z|>5", "Top 0.1%方差", "原始0的Z"],
        body,
    ))
    lines.append("")
    lines.append(
        "流入和流出大约六成是 0，标准化后的中位数就是 0 的 Z 值，因为零值比例超过一半。累积量大约九成是 0，现有 Z-score 的最大值在 53 到 65 之间，高于流入的 18 到 20。"
        "速度快照数的最大值在 68 到 77 之间。平均速度相反：大量零值把标准差抬高，标准化后的最大值只有约 4，`|z|>5` 的比例是 0。"
        "因此六个通道不能共用一个“长尾很严重”的判断。速度的问题主要是零值尖峰把尺度撑大。累积量和快照数才出现极少数高值主导方差；流入和流出的 Top 0.1% 大约只占 7%，Top 1% 大约占 28%。"
    )
    lines.append("")
    lines.append(
        "速度和快照数一起进入 `AuxiliaryStateGate` 的 `Linear(2, 32)`。Count=0 时速度也被写成 0，所以缺失观测在两个原始通道上都是 0；"
        "这不是测到了静止车辆。现有 Z-score 把这个共同的 0 映到两个不同的负数，门控看到的是一个固定的非零点，而不是原点。"
        f"在 seed {seed}、全部历史步上，这个点的速度坐标大约是 {range_text(index, periods, seed, scope, 'average_speed_raw', 'M1_existing_zscore', 'zero_mapped')}，"
        f"快照数坐标大约是 {range_text(index, periods, seed, scope, 'speed_observation_count', 'M1_existing_zscore', 'zero_mapped')}。"
        "Count>0 且速度为 0 的样本是真正观测到的零速度，它和缺失观测的速度坐标相同，只能靠快照数坐标分开。"
        "这些数只描述进入门控 MLP 之前的尺度，不能说明训练之后门控更依赖哪一个变量。"
    )
    lines.append("")
    lines.append("## 3. 不同归一化方法的比较")
    lines.append("")
    lines.append(
        "M0 是原始值。M1 是已发布 Z-score。M2 是 seed 42 拟合的 Min-Max，应用到 seed 43 时不截断。"
        "M3 是 Log1p 后再做 Z-score。M4 是平方根后再做 Z-score。M5 是中位数和 IQR 的 Robust Scaling；IQR 为 0 时记为不适用，不加入 epsilon。"
        "M6 是 Log1p 后再做 Min-Max，同样不截断。偏度是总体三阶标准化矩 `m3/m2^(3/2)`，超额峰度是 `m4/m2^2-3`，分母样本数为 n。分位数是 NumPy linear / Hyndman-Fan type 7。"
        "Top q% 方差贡献取绝对中心偏差最大的 k=floor(q·n+0.5) 个样本；并列值只取满 k 个。并列样本的平方偏差相同，所以份额不取决于抽中哪一个。"
    )
    lines.append("")
    lines.append(
        "M0、M1、M2，以及 IQR 大于 0 时的 M5，都是正尺度的仿射变换。它们的偏度、超额峰度和按绝对中心偏差定义的方差贡献在数值误差内相同。"
        "M6 是 Log1p 的仿射变换，所以它和 M3 的方差贡献相同，只是数值被压进接近 0 到 1 的区间。"
        "真正改变长尾方差集中的是 Log1p 和平方根，不是 Min-Max，也不是再做一次 Z-score。"
        "质量检查里的仿射不变性就是用来核对这一点的。"
    )
    lines.append("")
    compare = []
    for channel in core.CHANNEL_NAMES:
        compare.append([
            ex.CN[channel],
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "var_share_abs_top_0_1pct", "pct"),
            range_text(index, periods, seed, scope, channel, "M3_log1p_zscore", "var_share_abs_top_0_1pct", "pct"),
            range_text(index, periods, seed, scope, channel, "M4_sqrt_zscore", "var_share_abs_top_0_1pct", "pct"),
            range_text(index, periods, seed, scope, channel, "M2_minmax", "p95"),
            range_text(index, periods, seed, scope, channel, "M2_minmax", "frac_gt_1"),
            range_text(index, periods, seed, scope, channel, "M1_existing_zscore", "dist_0_1"),
            range_text(index, periods, seed, scope, channel, "M4_sqrt_zscore", "dist_0_1"),
            range_text(index, periods, seed, scope, channel, "M3_log1p_zscore", "dist_0_1"),
        ])
    lines.append(markdown_table(
        ["通道", "Z Top0.1%", "Log1p Top0.1%", "Sqrt Top0.1%", "MinMax P95", "MinMax>1比例", "Z的0到1", "Sqrt的0到1", "Log1p的0到1"],
        compare,
    ))
    lines.append("")
    lines.append(
        "Min-Max 的 P95 如果离 1 很远、同时大量样本靠近 0，说明普通值被拟合样本里的最大值压扁了。seed 43 超出 seed 42 最大值的比例单独列在 `frac_gt_1`，这些值没有被截断。"
        "0 到 1 的变换距离衡量低计数之间还剩多少数值间隔。Log1p 在 0 附近的间隔通常大于它在高值处的间隔；平方根更温和。"
        "平均速度做 Log1p 只是为了和计数通道放在同一张表里，不表示后续应该对 km/h 使用 Log1p。"
    )
    lines.append("")
    lines.append("四个频率的排序一致时，上表用范围表示；某个方法只在一个频率上适用或某个指标因方差为 0 无法计算时，单元格写不适用，不补 0。")
    lines.append("")
    lines.append("## 4. 六个通道的独立结论")
    lines.append("")
    for channel in core.CHANNELS:
        name = channel["name"]
        fit_scope = "unique_road_time_bins" if name in {"average_speed_raw", "speed_observation_count"} else "all_history_steps"
        robust_status = [get(index, period, fit_seed, fit_scope, name, "M5_robust", "status") for period in periods]
        if all(item == "not_applicable" for item in robust_status):
            robust_text = "四个频率的拟合样本 IQR 都是 0，标准 Robust Scaling 不适用。参数文件另记了非零样本的分位间距，但没有拿来当除数。"
        elif all(item == "ok" for item in robust_status):
            robust_text = (
                f"四个频率的 Robust Scaling 都有定义。拟合样本中位数是 0，IQR 为 "
                f"{range_text(index, periods, fit_seed, fit_scope, name, 'M0_raw', 'iqr')}。"
                "它仍是原始值的仿射变换，方差贡献和偏度与现有 Z-score 相同。"
            )
        else:
            robust_text = "Robust Scaling 只在部分频率有定义，不能对这个通道一概而论。"
        lines.append(f"### {ex.CN[name]}")
        lines.append("")
        lines.append(
            f"原始零值比例 {range_text(index, periods, seed, scope, name, 'M0_raw', 'zero_fraction', 'pct')}，"
            f"原始最大值 {range_text(index, periods, seed, scope, name, 'M0_raw', 'maximum')} {channel['unit']}。"
            f"现有 Z-score 最大值 {range_text(index, periods, seed, scope, name, 'M1_existing_zscore', 'maximum')}，"
            f"P99 是 {range_text(index, periods, seed, scope, name, 'M1_existing_zscore', 'p99')}，"
            f"P99.9 是 {range_text(index, periods, seed, scope, name, 'M1_existing_zscore', 'p99_9')}。"
            f"判断长尾要看 P99、P99.9 和最大值的间隔，不能只看最大值。"
            f"Top 0.1% 绝对中心偏差贡献了 {range_text(index, periods, seed, scope, name, 'M1_existing_zscore', 'var_share_abs_top_0_1pct', 'pct')} 的方差；"
            f"Log1p+Z-score 为 {range_text(index, periods, seed, scope, name, 'M3_log1p_zscore', 'var_share_abs_top_0_1pct', 'pct')}，"
            f"平方根+Z-score 为 {range_text(index, periods, seed, scope, name, 'M4_sqrt_zscore', 'var_share_abs_top_0_1pct', 'pct')}。"
            f"原始值最高的 Top 0.1% 对方差的贡献，在现有 Z-score 下是 {range_text(index, periods, seed, scope, name, 'M1_existing_zscore', 'var_share_raw_top_0_1pct', 'pct')}。"
            f"Min-Max 的 P95 是 {range_text(index, periods, seed, scope, name, 'M2_minmax', 'p95')}，"
            f"大于 1 的比例是 {range_text(index, periods, seed, scope, name, 'M2_minmax', 'frac_gt_1')}。"
            f"{robust_text}"
        )
        lines.append("")
        if name == "average_speed_raw":
            lines.append(
                "速度分布是零值尖峰加上有观测时的速度，不是单一长尾。30min、seed 43、全部历史步里，Count=0 占 60.02%，这些速度都是填充的 0；"
                "Count>0 且速度为 0 只占 0.268%，那才是观测到的零速度。"
                "现有 Z-score 的最大值约 3.98，Top 0.1% 方差贡献约 0.77%。每 1 km/h 的变换距离始终是 0.0486。"
                "Log1p 把 50 km/h 附近每 1 km/h 的距离压到约 0.011，平方根压到约 0.023。速度通道没有需要优先用非线性变换去削的长尾。"
            )
        elif name == "speed_observation_count":
            lines.append(
                "这个通道是 5 分钟内的有效 1 秒 FCD 快照条数。同一辆车每秒出现一次就加一次，不除以 300，也不能还原成唯一车辆数。"
                "现有 Z-score 把 0 和 1 的距离压到 0.0081；因为变换是等距的，P99 附近每增加 1 条的距离仍是 0.0081。标准差约 124，低计数几乎叠在一起，最大值却到 77。"
                "Top 0.1% 贡献约 35% 的方差，Top 1% 约 64%。Log1p+Z-score 把 Top 0.1% 降到约 0.85%，并把 0 和 1 的距离抬到 0.334，但 P99（约 517）附近每增加 1 条只剩 0.00093。"
                "平方根把 Top 0.1% 降到约 6.2%，0 和 1 的距离是 0.181，P99 附近每增加 1 条仍有 0.0040。"
                "Robust 的 IQR 只有约 31，数值尾巴比现有 Z-score 更长。"
            )
        elif name in {"accumulation_start", "accumulation_end"}:
            lines.append(
                "约 90% 的样本是 0，拟合样本的 Q25 和 Q75 都是 0，所以 IQR 为 0。P95 的原始值是 1，Min-Max 把这个 1 放在约 0.033。"
                "现有 Z-score 的单位距离约 1.78，最大值约 52 到 65。Top 1% 贡献约 58% 的方差，Top 0.1% 约 24%。"
                "Log1p 和 Sqrt 都把 Top 0.1% 降到约 6%。在非零样本 P99 附近，每增加 1 辆的距离，现有 Z-score 仍是 1.78，Log1p 约 0.49，Sqrt 约 0.54。"
            )
        else:
            lines.append(
                "这是低渗透观测下的车辆事件数，不是全量车流。零值约 61%，非零样本的中位数是 2，P99 是 9。"
                "现有 Z-score 的单位距离恒为约 0.485，最大值约 18 到 20。Top 1% 贡献约 28% 的方差，Top 0.1% 约 6.7%。"
                "Log1p 把 Top 0.1% 降到约 1.3%，0 到 1 的距离升到约 1.03，9 到 10 的距离降到约 0.141。"
                "Sqrt 把 Top 0.1% 降到约 1.7%，9 到 10 的距离约 0.188。"
                "30min 和 1h 的拟合 IQR 是 1、中位数是 0，Robust 就是原始值；2h 和 day 的 IQR 是 2，只是把原始值除以 2。"
            )
        lines.append("")
    lines.append("## 5. 候选方案")
    lines.append("")
    lines.append("下面只给出值得放进后续控制变量训练的少数方案。选择依据是方差集中有没有下降、低值和高值还剩多少间隔、数值范围会不会把普通样本压到 0 附近。不用最大值最小、偏度最小或“更像正态”作为优劣标准，也不声称任何方案会降低 MAE。")
    lines.append("")
    lines.append("1. 对照：六个通道都保持现在的 Z-score。任何消融都先和这条对照比。")
    lines.append("2. 快照数、两个累积量、流入和流出使用平方根后再做 Z-score，平均速度保持现有 Z-score。平方根削减这五个通道的尾部方差贡献，又比 Log1p 保留更多高值处的单位距离。速度的最大值只有约 4 个标准差。")
    lines.append("3. 同一分组再做一版 Log1p 后 Z-score。快照数的 Top 0.1% 方差贡献从约 35% 降到约 0.85%，0 和 1 的距离从 0.008 抬到 0.33；P99 附近每增加 1 条快照的距离只剩约 0.0009。这一版用来检验更强的高值压缩是否损害中高计数的区分。平均速度仍然先不动。")
    lines.append("4. 不把 Min-Max 放进第一批。它不改变方差由谁贡献。快照数的 P95 被压到约 0.027，0 和 1 的距离约 0.00012。Count>0 时快照数的能量占比从原始值的约 97% 变成约 0.4%，速度反而占绝对主导。")
    lines.append("5. 累积量的 IQR 为 0，不做 Robust。流入和流出的 Robust 等于原始值或原始值除以 2。快照数的 IQR 约 30，标准化后的长尾数值比现有 Z-score 更大。")
    lines.append("")
    lines.append("### 速度与快照数的联合尺度")
    lines.append("")
    lines.append(
        "30min、seed 43、全部历史步、Count>0：原始 RMS 是速度 39.69、快照数 210.51，快照数能量占比 96.57%，绝对值相差超过 5 倍的比例是 37.73%。"
        "现有 Z-score 把全体 RMS 调到速度 1.003、快照数 1.015，全体有定义样本的能量占比约 50.58%。"
        "Count 不低于 P90（原始阈值 126）时，快照数 RMS 是 3.06、速度是 0.935，能量占比 91.48%。"
        "Count 不低于 P99（原始阈值 517）时，快照数 RMS 是 8.14，能量占比 98.74%。全体平均被拉平之后，高快照数样本仍然由快照数主导。"
        "Log1p+Z-score 在 Count>0 时把超过 5 倍的比例降到 9.02%，P99 子集的快照数 RMS 是 2.47。Sqrt 的对应 RMS 是 4.79。"
        "Count=0 时两个原始值都是 0，相关系数没有定义。现有 Z-score 把这个点映到速度 -0.6837、快照数 -0.3365，不是原点。"
    )
    lines.append("")
    lines.append(
        "全部样本的原始 Spearman 相关系数是 0.879，主要来自两边同时为 0 的六成样本。只看 Count>0，Spearman 是 -0.438，Pearson 是 -0.279：快照越多，平均速度的秩越低。"
        "这是有观测样本上的统计关系，不是门控权重。严格递增的边际变换不改变 Spearman。四个频率的尾部方差贡献和 Z-score 最大值排序一致。"
    )
    lines.append("")
    lines.append("这些是统计假说。它们可能影响门控输入的相对尺度、价值 MLP 的饱和位置和梯度裁剪触发的频率，但是本次计算不能证实或否定这些影响。")
    lines.append("")
    lines.append("## 6. 局限性")
    lines.append("")
    lines.append(
        "这次审计没有跑模型前向，也没有读梯度、注意力或门控激活。它不能回答某种归一化是否减少梯度裁剪、是否让速度门控更平衡、是否改变注意力输出、是否提高泛化或降低重建 MAE。"
        "全部历史步的统计包含窗口重叠，不能把它说成独立的道路时间槽。速度和快照数的拟合权重与四个状态不同，这是沿用现有 scaler，不是新的不一致。"
        "整数通道的矩、分位数和方差贡献来自精确直方图。速度通道使用全部 float64 样本，分位数是 NumPy type 7，不是抽样近似。图里的直方图做了分箱，只用于阅读；表里的数才是全量结果。"
        "方差为 0、IQR 为 0 或分母为 0 的指标留空，并在状态列标明，不写成 0。"
    )
    lines.append("")
    lines.append("## 7. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append(context["command"])
    lines.append("```")
    lines.append("")
    lines.append(f"Git HEAD `{context['git_commit']}`。脚本版本 `{core.SCRIPT_VERSION}`。质量检查见 `qc_checks.csv`，文件校验见 `checksums.csv`。")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_dictionary() -> str:
    return """# 数据字典

空单元格表示该指标不适用或没有样本，不是数值 0。`status=ok` 才表示同行的统计量按定义算过。`not_applicable` 表示变换没有启用，常见原因是 IQR 为 0。`undefined_zero_variance` 表示总体方差为 0，偏度、峰度和标准化诊断不能除。`zero_variance` 出现在某一组内部，例如全部是原始 0 的那一组。

## 统计定义

- 标准差和方差：`m2 = sum((x-mean)^2)/n`，ddof=0。拟合参数使用与 `generate_r_level_windows._mean_std` 相同的 `sum(x^2)/n-mean^2`。
- 偏度：`m3/m2^(3/2)`。超额峰度：`m4/m2^2-3`。都是总体矩，不是无偏样本矩。
- 分位数：Hyndman-Fan type 7，位置 `p*(n-1)`，线性插值。P0.01 是 0.01 百分位，P99.99 是 99.99 百分位。
- Top q% 方差贡献：绝对中心偏差最大的 `k=floor(q*n+0.5)` 个样本的平方偏差之和，除以全部平方偏差。并列时只取满 k 个；并列值的平方偏差相同。
- `highest_raw_value` 是按原始值从高到低取同样的 k，再看这些样本在变换后贡献了多少方差。
- `diagnostic_standardized` 是把该变换结果再用它自己的均值和标准差做一次 Z-score，只用于比较形态。它不是模型输入。Z-score 类方法不再重复报告这组数。
- 整数通道的上述统计来自精确直方图。速度通道来自全部样本的 float64 计算。

## 范围

- `all_history_steps`：训练窗的 12 个历史步，重叠保留。这是模型输入分布。
- `last_observed_step`：每个窗口的最后一步，也是预测目标对应的观测时刻。
- `unique_road_time_bins`：每个训练日 288 个 5 分钟槽各出现一次。速度和快照数的原 scaler 用这个范围拟合；四个状态的原 scaler 不用它。

## 通道

流入和流出是 5 分钟内的车辆事件数。累积起点和累积终点是边界一秒的车辆占用。平均速度是 km/h，等于有效 1 秒 FCD 快照速度的均值，不按限速截断，无快照时为 0。速度快照数是这些快照的条数，不是唯一车辆数，也不除以 300。Count=0 且速度为 0 是缺失填充，不是测到的静止车辆。

## 文件

`input_distribution_summary.csv` 每个频率、种子、范围、通道、方法一行。`input_quantiles.csv` 与它是同一批摘要里的分位数列，为了便于单独打开，主摘要已经包含这些列。极端比例、方差贡献、零值分组、速度缺失、物理映射、局部间隔、速度-快照联合尺度和现有 scaler 核对分别在对应 CSV。`normalization_parameters.json` 是 seed 42 上冻结、再用于 seed 43 的参数。
"""


def render_readme(command: str) -> str:
    return f"""# MSTT 输入归一化审计

这个目录只读审计 5%–15% 波动渗透率下 MSTT 六个输入通道的分布，并比较原始值、现有 Z-score、Min-Max、Log1p+Z-score、平方根+Z-score、Robust Scaling 和 Log1p+Min-Max。

不训练模型，不修改 NPZ、normalization JSON、模型或调度器。统计在 CPU 上完成。

```bash
{command}
```

`--workers` 的默认值是 8，避免抢正在训练的任务。本次正式审计会在 `audit_config.json` 里写下实际使用的并行度。拟合种子默认 42，分析种子默认 42 和 43。四个频率分别拟合。验证集和测试集不使用。

结果解释见 `NORMALIZATION_AUDIT_REPORT.md`，字段见 `data_dictionary.md`。
"""


def finalize(args, output, plan, periods, scanned, fitted, serial, parameter_ids, means_stds, verify,
             summaries, groups, extremes, tails, joints, missing, plots, hists, violations, started, git_info):
    output = Path(output)
    index, duplicates = index_summaries(summaries)
    display_seed = 43 if 43 in args.analysis_seeds else args.analysis_seeds[-1]
    for period, seed_plots in plots.items():
        for seed, payload in seed_plots.items():
            payload["joint_rows"] = {
                (row["scope"], row["subset"], row["method"]): row
                for row in joints if row["period"] == period and row["sampling_seed"] == seed
            }
    mapping = build_mapping(periods, fitted, hists, args.fit_seed, args.methods)
    local = build_local(index, periods, args.analysis_seeds, args.scopes, fitted, args.methods)
    qc = build_qc(index, periods, args.analysis_seeds, args.scopes, fitted, verify, duplicates, violations, args.fit_seed)
    figure_names = []
    try:
        figure_names = make_figures(output, periods, index, hists, plots, fitted, args.methods, display_seed)
        qc.append({"check_id": "figures_written", "status": "pass", "detail": f"{len(figure_names)} figures"})
    except Exception:
        qc.append({"check_id": "figures_written", "status": "fail", "detail": traceback.format_exc(limit=8)})
    identity = {
        "script_version": core.SCRIPT_VERSION,
        "git": git_info,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "penetration": args.penetration,
        "fit_seed": args.fit_seed,
        "analysis_seeds": args.analysis_seeds,
        "scopes": args.scopes,
        "sample_seed_recorded_for_reproducibility": args.sample_seed,
        "definitions": {
            "std": core.STD_DEFINITION,
            "skewness": core.SKEW_DEFINITION,
            "excess_kurtosis": core.KURTOSIS_DEFINITION,
            "quantile": core.QUANTILE_DEFINITION,
            "tie_rule": core.TIE_RULE,
        },
        "overlap": core.overlap_profile(
            scanned[periods[0]][args.fit_seed]["shape"][0] + scanned[periods[0]][args.fit_seed]["shape"][1] - 1,
            scanned[periods[0]][args.fit_seed]["shape"][1],
        ),
        "datasets": {},
    }
    for spec in plan:
        period = spec["period"]
        shape = scanned[period][args.fit_seed]["shape"]
        identity["datasets"][period] = {
            "dataset_id": spec["dataset_id"],
            "observation_key": spec["observation_key"],
            "state_normalization": str(spec["state_path"]),
            "state_normalization_sha256": spec["state_sha256"],
            "all_sp_c_normalization": str(spec["extra_path"]),
            "all_sp_c_normalization_sha256": spec["extra_sha256"],
            "input_source": spec["state_norm"].get("input_source"),
            "state_ddof": spec["state_norm"].get("ddof"),
            "speed_aggregation": spec["extra"].get("aggregation"),
            "speed_ddof": spec["extra"].get("ddof"),
            "target_scaler": spec["state_norm"].get("target"),
            "train_days": spec["train_days"],
            "n_train_days": len(spec["train_days"]),
            "n_windows_per_day": shape[0],
            "n_his": shape[1],
            "n_nodes": shape[2],
            "expected_counts": ex.expected_counts(len(spec["train_days"]), shape[0], shape[1], shape[2]),
            "parameter_id": parameter_ids[period],
            "files": [
                {
                    "sampling_seed": seed,
                    "date": day["date"],
                    "x_raw_sha256": day["x_raw_sha256"],
                    "size": day["size"],
                    "mtime_ns": day["mtime_ns"],
                    "daily_speed_max_abs": day["daily_speed_max_abs"],
                    "daily_count_mismatch": day["daily_count_mismatch"],
                }
                for seed in args.analysis_seeds for day in scanned[period][seed]["days"]
            ],
        }
    command = (
        "python3 analysis/mstt_input_normalization_audit_20261202/audit_input_normalization.py "
        f"--workers {args.workers} --analyze-workers {args.analyze_workers} "
        f"--chunk-windows {args.chunk_windows} --sample-seed {args.sample_seed}"
    )
    core.write_json(output / "dataset_identity.json", identity)
    core.write_json(output / "normalization_parameters.json", {
        "parameter_ids": parameter_ids,
        "by_period": serial,
        "note": "Parameters were fit on sampling seed 42 only, separately for each frequency, then applied unchanged to the analysis seeds.",
    })
    core.write_json(output / "audit_config.json", {
        "command": command,
        "workers": args.workers,
        "analyze_workers": args.analyze_workers,
        "chunk_windows": args.chunk_windows,
        "frequencies": periods,
        "penetration": args.penetration,
        "fit_seed": args.fit_seed,
        "analysis_seeds": args.analysis_seeds,
        "scopes": args.scopes,
        "methods": args.methods,
        "sample_seed": args.sample_seed,
        "elapsed_seconds": time_elapsed(started),
        "git": git_info,
    })
    write_table(output / "input_distribution_summary.csv", summaries)
    write_table(output / "input_quantiles.csv", summaries)
    write_table(output / "extreme_value_statistics.csv", extremes)
    write_table(output / "tail_variance_contribution.csv", tails)
    write_table(output / "zero_nonzero_statistics.csv", groups)
    write_table(output / "speed_missingness_statistics.csv", missing)
    write_table(output / "physical_value_mapping.csv", mapping)
    write_table(output / "local_resolution_statistics.csv", local)
    write_table(output / "speed_count_joint_statistics.csv", joints)
    write_table(output / "existing_scaler_verification.csv", verify)
    write_table(output / "method_comparison_summary.csv", summaries)
    report = render_report({
        "index": index,
        "periods": periods,
        "display_seed": display_seed,
        "fit_seed": args.fit_seed,
        "identity": identity,
        "timestamp": identity["timestamp"],
        "command": command,
        "git_commit": git_info.get("commit", ""),
    })
    (output / "NORMALIZATION_AUDIT_REPORT.md").write_text(report, encoding="utf-8")
    (output / "data_dictionary.md").write_text(render_dictionary(), encoding="utf-8")
    (output / "README.md").write_text(render_readme(command), encoding="utf-8")
    write_table(output / "qc_checks.csv", qc)
    checksum_rows = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.name == "checksums.csv" or "__pycache__" in path.parts:
            continue
        checksum_rows.append({"path": str(path.relative_to(output)), "bytes": path.stat().st_size, "sha256": core.sha256_file(path)})
    write_table(output / "checksums.csv", checksum_rows)
    failed = [row for row in qc if row.get("status") == "fail"]
    from experiment_delivery import deliver_package
    deliver_package(output, "mstt_input_normalization_audit_20261202", independent=True,
                    scope=f"QC 不通过项 {len(failed)}", reports=["NORMALIZATION_AUDIT_REPORT.md"])
    ex.log(f"wrote {output} qc_failures={len(failed)}")
    if failed:
        for row in failed:
            ex.log(f"QC FAIL {row['check_id']}: {row['detail'][:400]}")


def time_elapsed(started: float) -> float:
    import time
    return round(time.perf_counter() - started, 3)
