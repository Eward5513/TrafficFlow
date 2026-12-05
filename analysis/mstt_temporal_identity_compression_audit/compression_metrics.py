"""Static reconstruction metrics for one candidate table against the original identity table.

Everything is computed in float64. Centered and uncentered errors are both reported so a large
table mean cannot hide lost temporal variation, and the temporal-change metrics (differences,
adjacent distance, period energy, day boundaries, weekday/weekend contrast) are separate from the
raw vector error.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.fourier import band_masks, spectrum

DAY = 288


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    numerator = float(np.linalg.norm(a.T @ b, "fro") ** 2)
    denominator = float(np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro"))
    return numerator / denominator if denominator > 0 else float("nan")


def boundary_pairs(kind: str, length: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(within-table day boundaries, table wrap). TOD has only its own wrap, 23:55 -> 00:00."""
    if kind == "tid":
        days = [(DAY * d - 1, DAY * d) for d in range(1, 7)]
        return days, [(length - 1, 0)]
    return [(length - 1, 0)], []


def _band_energy(table: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    _, energy = spectrum(table)
    return {name: float(energy[mask].sum()) for name, mask in masks.items()}


def static_metrics(original: np.ndarray, recon: np.ndarray, kind: str, support: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    e = np.asarray(original, dtype=np.float64)
    r = np.asarray(recon, dtype=np.float64)
    if r.shape != e.shape:
        raise RuntimeError(f"reconstruction shape {r.shape} != {e.shape}")
    if not np.isfinite(r).all():
        raise RuntimeError("non-finite reconstruction")
    length, dim = e.shape
    diff = r - e
    ec = e - e.mean(axis=0, keepdims=True)
    rc = r - r.mean(axis=0, keepdims=True)
    fe, fc = float(np.linalg.norm(e)), float(np.linalg.norm(ec))
    row: dict[str, Any] = {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "rel_frobenius": float(np.linalg.norm(diff) / fe) if fe > 0 else float("nan"),
        "centered_rel_frobenius": float(np.linalg.norm(rc - ec) / fc) if fc > 0 else float("nan"),
        "explained_variance_centered": float(1.0 - np.sum((rc - ec) ** 2) / np.sum(ec ** 2)) if fc > 0 else float("nan"),
        "linear_cka": linear_cka(e, r),
    }
    dot = np.sum(e * r, axis=1)
    norms = np.linalg.norm(e, axis=1) * np.linalg.norm(r, axis=1)
    cosine = np.divide(dot, norms, out=np.full(length, np.nan), where=norms > 0)
    row["row_cosine_mean"] = float(np.nanmean(cosine)) if np.isfinite(cosine).any() else float("nan")
    row["row_cosine_p05"] = float(np.nanquantile(cosine, 0.05)) if np.isfinite(cosine).any() else float("nan")
    slot_error = np.linalg.norm(diff, axis=1)
    row.update({"slot_error_mean": float(slot_error.mean()), "slot_error_p95": float(np.quantile(slot_error, 0.95)),
                "slot_error_max": float(slot_error.max()), "slot_error_argmax": int(slot_error.argmax())})
    dim_rmse = np.sqrt(np.mean(diff ** 2, axis=0))
    row.update({"dim_rmse_min": float(dim_rmse.min()), "dim_rmse_mean": float(dim_rmse.mean()), "dim_rmse_max": float(dim_rmse.max())})
    d1e, d1r = np.diff(e, axis=0), np.diff(r, axis=0)
    d2e, d2r = np.diff(e, n=2, axis=0), np.diff(r, n=2, axis=0)
    row["diff1_rel_error"] = float(np.linalg.norm(d1r - d1e) / np.linalg.norm(d1e))
    row["diff2_rel_error"] = float(np.linalg.norm(d2r - d2e) / np.linalg.norm(d2e))
    step_e = np.linalg.norm(d1e, axis=1)
    step_r = np.linalg.norm(d1r, axis=1)
    row["adjacent_distance_retention"] = float(step_r.mean() / step_e.mean())
    day_boundaries, wrap = boundary_pairs(kind, length)
    for name, pairs in (("midnight", day_boundaries), ("week_wrap", wrap)):
        if not pairs:
            continue
        step_o = np.stack([e[b] - e[a] for a, b in pairs])
        step_c = np.stack([r[b] - r[a] for a, b in pairs])
        row[f"{name}_change_rel_error"] = float(np.linalg.norm(step_c - step_o) / max(np.linalg.norm(step_o), 1e-12))
        row[f"{name}_change_retention"] = float(np.linalg.norm(step_c, axis=1).mean() / max(np.linalg.norm(step_o, axis=1).mean(), 1e-12))
    masks = band_masks(kind, length)
    original_band = _band_energy(e, masks)
    recon_band = _band_energy(r, masks)
    for name in masks:
        row[f"band_retention_{name}"] = recon_band[name] / original_band[name] if original_band[name] > 0 else float("nan")
    if kind == "tid":
        cube_e = e.reshape(7, DAY, dim)
        cube_r = r.reshape(7, DAY, dim)
        delta_e = cube_e[:5].mean(axis=0) - cube_e[5:].mean(axis=0)
        delta_r = cube_r[:5].mean(axis=0) - cube_r[5:].mean(axis=0)
        norm = float(np.linalg.norm(delta_e))
        row["weekday_weekend_diff_rel_error"] = float(np.linalg.norm(delta_r - delta_e) / norm) if norm > 0 else float("nan")
        row["weekday_weekend_diff_retention"] = float(np.linalg.norm(delta_r) / norm) if norm > 0 else float("nan")
    if support is not None:
        for name in ("history", "target"):
            weight = np.asarray(support[name], dtype=np.float64)
            weight = weight / weight.sum() if weight.sum() > 0 else np.full(length, 1.0 / length)
            numerator = float(np.sum(weight * np.sum(diff ** 2, axis=1)))
            denominator = float(np.sum(weight * np.sum(e ** 2, axis=1)))
            weighted_mean = weight @ e
            centered_den = float(np.sum(weight * np.sum((e - weighted_mean) ** 2, axis=1)))
            weighted_mean_r = weight @ r
            centered_num = float(np.sum(weight * np.sum(((r - weighted_mean_r) - (e - weighted_mean)) ** 2, axis=1)))
            row[f"{name}_weighted_rel_frobenius"] = float(np.sqrt(numerator / denominator)) if denominator > 0 else float("nan")
            row[f"{name}_weighted_centered_rel_frobenius"] = float(np.sqrt(centered_num / centered_den)) if centered_den > 0 else float("nan")
        low = np.asarray(support["low_support"], dtype=bool)
        total = float(np.sum(diff ** 2))
        row["low_support_rows"] = int(low.sum())
        row["low_support_row_share"] = float(low.mean())
        row["low_support_error_share"] = float(np.sum(diff[low] ** 2) / total) if total > 0 else float("nan")
    return row
