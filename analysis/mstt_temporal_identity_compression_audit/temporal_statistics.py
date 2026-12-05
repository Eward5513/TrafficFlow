"""Stage 1A: raw structure of one identity table.

Rank definitions are kept apart. ``entropy_effective_rank_var`` is exp(H) of the normalised
eigenvalues (squared singular values) and is the definition behind the earlier 3.785 TOD8 and
6.08 TID16 figures; ``entropy_effective_rank_sv`` is the Roy-Vetterli form on singular values;
``participation_ratio`` is (sum lambda)^2 / sum lambda^2.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from analysis.mstt_temporal_identity_compression_audit.common import SLOT_MINUTES
from analysis.mstt_temporal_identity_compression_audit.fourier import band_masks, spectrum

DAY = 288
SHUFFLE_SEEDS = tuple(range(10))
TOD_LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 144, 288)
TID_LAGS = (1, 2, 3, 6, 12, 24, 48, 72, 144, 288, 576, 864, 1440, 1728)


def rank_report(table: np.ndarray) -> dict[str, Any]:
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    eigen = singular ** 2 / max(values.shape[0] - 1, 1)
    total = float(eigen.sum())
    share = eigen / total if total > 0 else np.zeros_like(eigen)
    positive = share[share > 0]
    erank_var = float(np.exp(-(positive * np.log(positive)).sum())) if positive.size else 0.0
    sv_share = singular / singular.sum() if singular.sum() > 0 else np.zeros_like(singular)
    sv_pos = sv_share[sv_share > 0]
    erank_sv = float(np.exp(-(sv_pos * np.log(sv_pos)).sum())) if sv_pos.size else 0.0
    participation = float(total ** 2 / np.square(eigen).sum()) if total > 0 else 0.0
    cumulative = np.cumsum(share)

    def dims(level: float) -> int:
        return int(np.searchsorted(cumulative, level - 1e-12) + 1) if total > 0 else 0

    return {
        "singular_values": singular.tolist(), "cumulative_explained": cumulative.tolist(),
        "entropy_effective_rank_var": erank_var, "entropy_effective_rank_sv": erank_sv,
        "participation_ratio": participation, "dims_90": dims(0.90), "dims_95": dims(0.95), "dims_99": dims(0.99),
        "total_variance": total,
    }


def _dimension_correlations(table: np.ndarray):
    values = np.asarray(table, dtype=np.float64)
    pearson = np.corrcoef(values, rowvar=False)
    spearman = scipy_stats.spearmanr(values, axis=0).statistic
    return np.asarray(pearson), np.asarray(spearman)


def _off_diagonal(matrix: np.ndarray) -> np.ndarray:
    return matrix[~np.eye(matrix.shape[0], dtype=bool)]


def _distance(table: np.ndarray, lag: int, circular: bool) -> tuple[float, int]:
    if circular:
        d = np.linalg.norm(np.roll(table, -lag, axis=0) - table, axis=1)
    else:
        if lag >= table.shape[0]:
            return float("nan"), 0
        d = np.linalg.norm(table[lag:] - table[:-lag], axis=1)
    return float(d.mean()), int(d.size)


def _autocorrelation(table: np.ndarray, max_lag: int) -> np.ndarray:
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    transform = np.fft.rfft(centered, axis=0)
    power = (np.abs(transform) ** 2).sum(axis=1)
    acf = np.fft.irfft(power, n=values.shape[0])
    return acf[:max_lag + 1] / acf[0]


def identity_row(model_key: str, label: str, table: np.ndarray, kind: str) -> dict[str, Any]:
    """One row per (model, table state) with the statistics of section 6.1 plus spectral shares."""
    values = np.asarray(table, dtype=np.float64)
    length, dim = values.shape
    ranks = rank_report(values)
    pearson, spearman = _dimension_correlations(values)
    transform, energy = spectrum(values)
    centered_energy = spectrum(values - values.mean(axis=0, keepdims=True))[1]
    total = float(energy.sum())
    cen_total = float(centered_energy.sum())
    masks = band_masks(kind, length)
    base_day = 7 if kind == "tid" else 1
    row: dict[str, Any] = {
        "model_key": model_key, "table": label, "rows": length, "dims": dim,
        "param_count": int(values.size), "frobenius_norm": float(np.linalg.norm(values)),
        "mean_row_norm": float(np.linalg.norm(values, axis=1).mean()),
        "dim_mean": values.mean(axis=0), "dim_var": values.var(axis=0, ddof=0), "dim_std": values.std(axis=0, ddof=0),
        "dim_std_min": float(values.std(axis=0).min()), "dim_std_max": float(values.std(axis=0).max()),
        "mean_abs_pearson": float(np.abs(_off_diagonal(pearson)).mean()), "max_abs_pearson": float(np.abs(_off_diagonal(pearson)).max()),
        "mean_abs_spearman": float(np.abs(_off_diagonal(spearman)).mean()), "max_abs_spearman": float(np.abs(_off_diagonal(spearman)).max()),
        "dc_energy_share_uncentered": float(energy[0] / total) if total > 0 else float("nan"),
        "centered_total_energy": cen_total,
    }
    row.update({key: ranks[key] for key in (
        "singular_values", "cumulative_explained", "entropy_effective_rank_var", "entropy_effective_rank_sv",
        "participation_ratio", "dims_90", "dims_95", "dims_99")})
    for name, mask in masks.items():
        row[f"centered_energy_share_{name}"] = float(centered_energy[mask].sum() / cen_total) if cen_total > 0 else float("nan")
    # Periods, using the table's own length: cycles per table -> minutes and hours.
    cycles = {"day_fundamental": base_day, "12h": 2 * base_day, "8h": 3 * base_day, "6h": 4 * base_day}
    for name, k in cycles.items():
        row[f"centered_energy_share_{name}"] = float(centered_energy[k] / cen_total) if cen_total > 0 and k < centered_energy.size else float("nan")
        row[f"period_minutes_{name}"] = float(length * SLOT_MINUTES / k)
    if kind == "tid":
        row["centered_energy_share_week_fundamental"] = float(centered_energy[1] / cen_total) if cen_total > 0 else float("nan")
    ordered = np.argsort(centered_energy[1:])[::-1][:5] + 1
    row["top_periods"] = [{"k": int(k), "period_hours": float(length * SLOT_MINUTES / 60.0 / k),
                           "centered_energy_share": float(centered_energy[k] / cen_total)} for k in ordered]
    cumulative_spectral = np.cumsum(centered_energy[1:]) / cen_total if cen_total > 0 else np.zeros(1)
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k <= cumulative_spectral.size:
            row[f"cumulative_centered_spectral_energy_k{k}"] = float(cumulative_spectral[k - 1])
    adjacent = np.linalg.norm(np.diff(values, axis=0), axis=1).mean()
    shuffled = []
    for seed in SHUFFLE_SEEDS:
        permuted = values[np.random.default_rng(seed).permutation(length)]
        shuffled.append(np.linalg.norm(np.diff(permuted, axis=0), axis=1).mean())
    row["adjacent_distance"] = float(adjacent)
    row["adjacent_distance_shuffled_mean"] = float(np.mean(shuffled))
    row["adjacent_over_shuffled"] = float(adjacent / np.mean(shuffled))
    return row, pearson, spearman


def continuity_rows(model_key: str, label: str, table: np.ndarray, kind: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Distance-versus-lag, categorical distances, difference energies, autocorrelation, and the pairwise distance map."""
    values = np.asarray(table, dtype=np.float64)
    length, dim = values.shape
    shuffles = [values[np.random.default_rng(seed).permutation(length)] for seed in SHUFFLE_SEEDS]
    lags = TOD_LAGS if kind == "tod" else TID_LAGS
    rows: list[dict[str, Any]] = []
    base = {"model_key": model_key, "table": label}

    def add(category: str, metric: str, value: float, **extra: Any) -> None:
        rows.append({**base, "category": category, "metric": metric, "value": value, **extra})

    for lag in lags:
        for circular in (False, True):
            if lag >= length:
                continue
            real, count = _distance(values, lag, circular)
            controls = [_distance(s, lag, circular)[0] for s in shuffles]
            add("lag_circular" if circular else "lag_linear", "mean_distance", real, lag=lag, pairs=count,
                shuffled_mean=float(np.mean(controls)), shuffled_std=float(np.std(controls)),
                ratio_to_shuffled=real / float(np.mean(controls)))
    step = np.linalg.norm(np.diff(values, axis=0), axis=1)
    controls_step = [np.linalg.norm(np.diff(s, axis=0), axis=1).mean() for s in shuffles]
    if kind == "tid":
        boundary = np.arange(1, 7) * DAY - 1
        inside = np.setdiff1d(np.arange(length - 1), boundary)
        add("same_day_adjacent", "mean_distance", float(step[inside].mean()), lag=1, pairs=int(inside.size),
            shuffled_mean=float(np.mean(controls_step)), ratio_to_shuffled=float(step[inside].mean() / np.mean(controls_step)))
        add("cross_midnight", "mean_distance", float(step[boundary].mean()), lag=1, pairs=int(boundary.size),
            shuffled_mean=float(np.mean(controls_step)), ratio_to_shuffled=float(step[boundary].mean() / np.mean(controls_step)))
        wrap = float(np.linalg.norm(values[0] - values[-1]))
        add("week_end_to_next_week_start", "mean_distance", wrap, lag=1, pairs=1,
            shuffled_mean=float(np.mean(controls_step)), ratio_to_shuffled=wrap / float(np.mean(controls_step)))
        cube = values.reshape(7, DAY, dim)
        groups = {"weekday_weekday": [], "weekday_weekend": [], "weekend_weekend": []}
        for a in range(7):
            for b in range(a + 1, 7):
                distance = float(np.linalg.norm(cube[a] - cube[b], axis=1).mean())
                key = ("weekday" if a < 5 else "weekend") + "_" + ("weekday" if b < 5 else "weekend")
                groups[key if key in groups else "weekday_weekend"].append(distance)
        random_pair = float(np.mean([np.linalg.norm(values[rng.integers(0, length, 2000)] - values[rng.integers(0, length, 2000)], axis=1).mean()
                                     for rng in [np.random.default_rng(0)]]))
        for name, items in groups.items():
            add(f"same_tod_{name}", "mean_distance", float(np.mean(items)), pairs=len(items), shuffled_mean=random_pair,
                ratio_to_shuffled=float(np.mean(items)) / random_pair)
    else:
        add("same_day_adjacent", "mean_distance", float(step.mean()), lag=1, pairs=int(step.size),
            shuffled_mean=float(np.mean(controls_step)), ratio_to_shuffled=float(step.mean() / np.mean(controls_step)))
        wrap = float(np.linalg.norm(values[0] - values[-1]))
        add("cross_midnight", "mean_distance", wrap, lag=1, pairs=1, shuffled_mean=float(np.mean(controls_step)),
            ratio_to_shuffled=wrap / float(np.mean(controls_step)))
    centered = values - values.mean(axis=0, keepdims=True)
    total_energy = float(np.sum(centered ** 2) / length)
    for order in (1, 2):
        difference = np.diff(values, n=order, axis=0)
        energy = float(np.mean(np.sum(difference ** 2, axis=1)))
        controls = [float(np.mean(np.sum(np.diff(s, n=order, axis=0) ** 2, axis=1))) for s in shuffles]
        add(f"diff{order}_energy", "mean_squared_norm", energy, shuffled_mean=float(np.mean(controls)),
            ratio_to_shuffled=energy / float(np.mean(controls)), relative_to_variance=energy / total_energy)
    acf = _autocorrelation(values, length // 2)
    for lag in sorted({0, *lags, length // 2} & set(range(length // 2 + 1))):
        add("autocorrelation_circular", "acf", float(acf[lag]), lag=int(lag))
    gram = values @ values.T
    squares = np.diag(gram)
    distance_map = np.sqrt(np.maximum(squares[:, None] + squares[None, :] - 2 * gram, 0.0)).astype(np.float32)
    return rows, distance_map


def anova_rows(model_key: str, table: np.ndarray, kind: str) -> list[dict[str, Any]]:
    """TID: E[d,t] = mu + A[t] + B[d] + C[d,t] with double-centered C; plus the weekday/weekend split."""
    values = np.asarray(table, dtype=np.float64)
    if kind != "tid":
        return [{"model_key": model_key, "component": "not_applicable",
                 "note": "TOD table has no weekday axis; day-structure decomposition applies to TID only"}]
    cube = values.reshape(7, DAY, -1)
    dim = cube.shape[2]
    mu = cube.mean(axis=(0, 1))
    a = cube.mean(axis=0) - mu
    b = cube.mean(axis=1) - mu
    c = cube - mu - a[None] - b[:, None]
    margin_c = max(float(np.abs(c.mean(axis=0)).max()), float(np.abs(c.mean(axis=1)).max()))
    total = float(np.sum(cube ** 2))
    energy = {"mu": 7 * DAY * float(np.sum(mu ** 2)), "A": 7 * float(np.sum(a ** 2)), "B": DAY * float(np.sum(b ** 2)), "C": float(np.sum(c ** 2))}
    centered_total = energy["A"] + energy["B"] + energy["C"]

    weekday_curve = cube[:5].mean(axis=0) - mu
    weekend_curve = cube[5:].mean(axis=0) - mu
    group_curve = np.concatenate([np.tile(weekday_curve, (5, 1, 1)), np.tile(weekend_curve, (2, 1, 1))], axis=0)
    residual = cube - mu - group_curve
    shared_day = (5 * weekday_curve + 2 * weekend_curve) / 7  # equals a up to numerical error
    group_offset = np.concatenate([np.tile(weekday_curve - shared_day, (5, 1, 1)), np.tile(weekend_curve - shared_day, (2, 1, 1))], axis=0)
    within = residual
    b_wd, b_we = b[:5], b[5:]
    b_between = np.concatenate([np.tile(b_wd.mean(axis=0), (5, 1)), np.tile(b_we.mean(axis=0), (2, 1))], axis=0)
    b_within = b - b_between
    pieces: dict[str, tuple[np.ndarray, float]] = {
        "mu": (np.tile(mu, (7 * DAY, 1)), energy["mu"]),
        "A_time_of_day": (np.tile(a, (7, 1)), energy["A"]),
        "B_day_of_week": (np.repeat(b, DAY, axis=0), energy["B"]),
        "C_interaction": (c.reshape(7 * DAY, dim), energy["C"]),
        "group_shared_day": (np.tile(a, (7, 1)), energy["A"]),
        "group_weekend_offset_curve": (group_offset.reshape(7 * DAY, dim), float(np.sum(group_offset ** 2))),
        "group_residual_day_specific": (within.reshape(7 * DAY, dim), float(np.sum(residual ** 2))),
        "B_between_weekday_weekend": (np.repeat(b_between, DAY, axis=0), DAY * float(np.sum(b_between ** 2))),
        "B_within_group": (np.repeat(b_within, DAY, axis=0), DAY * float(np.sum(b_within ** 2))),
    }
    rows = []
    for name, (expanded, component_energy) in pieces.items():
        centered = expanded - expanded.mean(axis=0, keepdims=True)
        energy_spectrum = spectrum(expanded)[1]
        spec_total = float(energy_spectrum.sum())
        masks = band_masks(kind, expanded.shape[0])
        row: dict[str, Any] = {
            "model_key": model_key, "component": name, "energy": component_energy,
            "share_of_total": component_energy / total,
            "share_of_centered_ABC": component_energy / centered_total if name not in ("mu",) else float("nan"),
            "double_centering_margin_max": margin_c if name.startswith("C") else float("nan"),
        }
        if float(np.sum(centered ** 2)) > 0:
            ranks = rank_report(expanded)
            row.update({"entropy_effective_rank_var": ranks["entropy_effective_rank_var"], "participation_ratio": ranks["participation_ratio"],
                        "dims_90": ranks["dims_90"], "dims_99": ranks["dims_99"]})
            step = np.linalg.norm(np.diff(expanded, axis=0), axis=1).mean()
            controls = [np.linalg.norm(np.diff(expanded[np.random.default_rng(s).permutation(expanded.shape[0])], axis=0), axis=1).mean() for s in SHUFFLE_SEEDS]
            row["adjacent_over_shuffled"] = float(step / np.mean(controls)) if np.mean(controls) > 0 else float("nan")
            u, s, vt = np.linalg.svd(centered, full_matrices=False)
            for r in (1, 2, 4):
                approx = (u[:, :r] * s[:r]) @ vt[:r]
                row[f"pca_rank{r}_rel_error"] = float(np.linalg.norm(centered - approx) / np.linalg.norm(centered))
        if spec_total > 0:
            for band, mask in masks.items():
                row[f"spectrum_share_{band}"] = float(energy_spectrum[mask].sum() / spec_total)
        rows.append(row)
    rows.append({
        "model_key": model_key, "component": "check_orthogonal_sum", "energy": sum(energy.values()), "share_of_total": sum(energy.values()) / total,
        "note": "mu + A + B + C energies add to the total sum of squares because C is double-centered",
    })
    group_energy = (5 * float(np.sum(weekday_curve ** 2)) + 2 * float(np.sum(weekend_curve ** 2)))
    rows.append({
        "model_key": model_key, "component": "group_check", "energy": energy["mu"] + group_energy + float(np.sum(residual ** 2)),
        "share_of_total": (energy["mu"] + group_energy + float(np.sum(residual ** 2))) / total,
        "note": "mu + weekday/weekend curves + residual add to the total",
    })
    return rows


def spectrum_rows(model_key: str, label: str, table: np.ndarray, kind: str) -> list[dict[str, Any]]:
    values = np.asarray(table, dtype=np.float64)
    length = values.shape[0]
    transform, energy = spectrum(values)
    centered_energy = spectrum(values - values.mean(axis=0, keepdims=True))[1]
    total, cen_total = float(energy.sum()), float(centered_energy.sum())
    cumulative = np.cumsum(centered_energy[1:]) / cen_total
    per_dim = np.abs(transform) ** 2
    rows = []
    for k in range(length // 2 + 1):
        period_minutes = float("inf") if k == 0 else length * SLOT_MINUTES / k
        note = ""
        if kind == "tid":
            if k == 1:
                note = "week fundamental"
            elif k % 7 == 0:
                note = f"day harmonic {k // 7}"
            elif k < 7:
                note = "week-scale low"
        elif k >= 1:
            note = "day fundamental" if k == 1 else f"day harmonic {k}"
        rows.append({
            "model_key": model_key, "table": label, "k": k, "period_minutes": None if k == 0 else period_minutes,
            "period_hours": None if k == 0 else period_minutes / 60.0, "energy": float(energy[k]),
            "energy_share_total": float(energy[k] / total), "centered_energy_share": 0.0 if k == 0 else float(centered_energy[k] / cen_total),
            "cumulative_centered_energy": 0.0 if k == 0 else float(cumulative[k - 1]), "note": note,
            "dominant_dim": int(np.argmax(per_dim[k])),
        })
    return rows
