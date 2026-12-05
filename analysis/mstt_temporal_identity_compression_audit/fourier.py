"""Fourier, DCT, and day-structure candidates, plus the band masks used by the frequency interventions.

Fourier-LowFreq, Fourier-TopEnergy, Fourier-Daily, Fourier-DailyWeekly and Fourier-DayType
are all least-squares fits onto fixed real Fourier columns (``basis.fourier_basis``). A full
FFT mask gives the same table; ``fft_mask_reconstruct`` is used by the QC and by the
band interventions. Frequency choices never look at validation or test results.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.candidate_core import (
    Candidate,
    linear_candidate,
    table_only,
)

TOD_LOWFREQ_K = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
TID_LOWFREQ_K = (1, 2, 4, 7, 14, 21, 28, 42, 56, 84, 112)
TOPENERGY_K = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
PERDIM_TOPENERGY_K = (2, 4, 8, 16, 32)
DAILY_H = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
DAILYWEEKLY_DAY = (2, 4, 8, 12, 16)
DAILYWEEKLY_WEEK = (1, 2, 3)
DAYTYPE_H = (2, 4, 8, 12, 16, 24)
DAYTYPE_DELTA_H = (1, 2, 4)
DCT_M = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128)


def spectrum(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Complex rFFT along time and the per-frequency energy summed over dimensions.

    Energy follows Parseval, so ``energy.sum() == ||table||_F^2``: DC and Nyquist count once,
    every other frequency counts both its positive and conjugate partner.
    """
    values = np.asarray(table, dtype=np.float64)
    length = values.shape[0]
    transform = np.fft.rfft(values, axis=0)
    weight = np.full(transform.shape[0], 2.0)
    weight[0] = 1.0
    if length % 2 == 0:
        weight[-1] = 1.0
    energy = (weight[:, None] * np.abs(transform) ** 2 / length).sum(axis=1)
    return transform, energy


def fft_mask_reconstruct(table: np.ndarray, keep: np.ndarray | list[int]) -> np.ndarray:
    """Zero every rFFT bin not in ``keep`` and invert with the real inverse transform."""
    values = np.asarray(table, dtype=np.float64)
    transform = np.fft.rfft(values, axis=0)
    mask = np.zeros(transform.shape[0], dtype=bool)
    mask[np.asarray(sorted(set(int(k) for k in keep)), dtype=np.int64)] = True
    transform = transform * mask[:, None]
    return np.fft.irfft(transform, n=values.shape[0], axis=0)


def full_fft_roundtrip_error(table: np.ndarray) -> float:
    values = np.asarray(table, dtype=np.float64)
    back = np.fft.irfft(np.fft.rfft(values, axis=0), n=values.shape[0], axis=0)
    return float(np.abs(back - values).max())


def _fourier_spec(length: int, freqs) -> dict:
    return {"type": "fourier", "length": int(length), "freqs": [int(k) for k in sorted(set(freqs))]}


def lowfreq_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    grid = TOD_LOWFREQ_K if kind == "tod" else TID_LOWFREQ_K
    out = []
    for k in grid:
        if 2 * k > length:
            continue
        spec = _fourier_spec(length, range(0, k + 1))
        out.append(linear_candidate(f"fourier_lowfreq|K={k}", "fourier_lowfreq", "Fourier-LowFreq", {"K": k}, table, spec))
    return out


def topenergy_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    transform, _ = spectrum(table - table.mean(axis=0, keepdims=True))
    # Aggregate centred energy over dimensions; DC is always kept so it is not a candidate here.
    weight = np.full(transform.shape[0], 2.0)
    if length % 2 == 0:
        weight[-1] = 1.0
    shared = weight * (np.abs(transform) ** 2).sum(axis=1)
    shared[0] = -1.0
    order = np.lexsort((np.arange(shared.size), -shared))
    out = []
    for k in TOPENERGY_K:
        chosen = sorted(int(i) for i in order[:k] if i > 0)
        spec = _fourier_spec(length, [0] + chosen)
        out.append(linear_candidate(
            f"fourier_topenergy|K={k}", "fourier_topenergy", "Fourier-TopEnergy", {"K": k, "selection": "shared across dimensions"},
            table, spec, n_index=len(chosen), index_bytes=2 * len(chosen),
            overhead="K frequency indices (int16) shared by all dimensions",
            extra_meta={"frequencies": chosen},
        ))
    full_transform = np.fft.rfft(np.asarray(table, dtype=np.float64), axis=0)
    centred = np.fft.rfft(np.asarray(table, dtype=np.float64) - np.asarray(table, dtype=np.float64).mean(axis=0, keepdims=True), axis=0)
    for k in PERDIM_TOPENERGY_K:
        keep_index = np.zeros((table.shape[1], k + 1), dtype=np.int32)
        values = np.zeros((table.shape[1], k + 1, 2), dtype=np.float32)
        coefficient_floats = 0
        for dim in range(table.shape[1]):
            energy = np.abs(centred[:, dim]) ** 2 * weight
            energy[0] = -1.0
            ranking = np.lexsort((np.arange(energy.size), -energy))
            chosen = sorted(int(i) for i in ranking[:k] if i > 0)
            keep = [0] + chosen
            keep_index[dim] = keep
            values[dim, :, 0] = full_transform[keep, dim].real.astype(np.float32)
            values[dim, :, 1] = full_transform[keep, dim].imag.astype(np.float32)
            coefficient_floats += int(sum(1 if (i == 0 or 2 * i == length) else 2 for i in keep))
        recon = rebuild_fft_perdim(keep_index, values, length)
        candidate = table_only(
            f"fourier_topenergy_perdim|K={k}", "fourier_topenergy_perdim", "Fourier-TopEnergy (per-dim diagnostic)",
            {"K": k, "selection": "own frequencies per dimension"}, recon, role="compression",
            n_float=coefficient_floats, deployable=True,
            overhead="K frequency indices per dimension (int16) are counted in index_bytes",
            meta={"independent_coefficients": coefficient_floats},
        )
        candidate.n_index = int(keep_index.shape[0] * k)
        candidate.index_bytes = 2 * candidate.n_index
        candidate.recipe = {"kind": "fft_perdim", "length": length}
        candidate.coef = {"keep_index": keep_index, "values": values}
        out.append(candidate)
    return out


def rebuild_fft_perdim(keep_index: np.ndarray, values: np.ndarray, length: int) -> np.ndarray:
    """Per-dimension masked inverse rFFT from stored (index, re, im) triples. This is the evaluated table."""
    out = np.zeros((length, keep_index.shape[0]), dtype=np.float64)
    for dim in range(keep_index.shape[0]):
        transform = np.zeros(length // 2 + 1, dtype=np.complex128)
        transform[keep_index[dim]] = values[dim, :, 0].astype(np.float64) + 1j * values[dim, :, 1].astype(np.float64)
        out[:, dim] = np.fft.irfft(transform, n=length)
    return out.astype(np.float32)


def daily_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    """TID only: day cycle and its harmonics, every weekday sharing one curve."""
    if kind != "tid":
        return []
    length = table.shape[0]
    out = []
    for h in DAILY_H:
        freqs = [7 * j for j in range(0, h + 1)]
        if 2 * max(freqs) > length:
            continue
        out.append(linear_candidate(
            f"fourier_daily|H={h}", "fourier_daily", "Fourier-Daily", {"H": h}, table, _fourier_spec(length, freqs),
            extra_meta={"frequencies": freqs},
        ))
    return out


def dailyweekly_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    if kind != "tid":
        return []
    length = table.shape[0]
    out = []
    for h in DAILYWEEKLY_DAY:
        for w in DAILYWEEKLY_WEEK:
            freqs = sorted({0} | {7 * j for j in range(1, h + 1)} | set(range(1, w + 1)))
            out.append(linear_candidate(
                f"fourier_dailyweekly|H={h}|W={w}", "fourier_dailyweekly", "Fourier-DailyWeekly", {"H": h, "W": w},
                table, _fourier_spec(length, freqs), extra_meta={"frequencies": freqs},
            ))
    return out


DAYTYPE_NAMES = {
    "shared": "A: one day curve for all days",
    "offsets": "B: shared day curve + per-weekday constant offsets",
    "split": "C: weekday curve and weekend curve",
    "delta": "D: shared curve + weekend-only low-order curve",
    "perday": "E: independent day curve per weekday",
}


def daytype_candidates(kind: str, table: np.ndarray, in_day: str = "fourier") -> list[Candidate]:
    if kind != "tid":
        return []
    out = []
    family = "fourier_daytype" if in_day == "fourier" else "bspline_daytype"
    label = "Fourier-DayType" if in_day == "fourier" else "B-Spline-DayType"
    grid = DAYTYPE_H if in_day == "fourier" else (8, 12, 16, 24, 32, 48, 64)
    for order in grid:
        for scheme in ("shared", "offsets", "split", "perday"):
            spec = {"type": "daytype", "length": int(table.shape[0]), "scheme": scheme, "kind": in_day, "order": int(order)}
            out.append(linear_candidate(
                f"{family}|{scheme}|H={order}", f"{family}_{scheme}", f"{label} {scheme}", {"scheme": scheme, "order": order},
                table, spec, extra_meta={"scheme_note": DAYTYPE_NAMES[scheme]},
            ))
        if in_day == "fourier":
            for residual in DAYTYPE_DELTA_H:
                spec = {"type": "daytype", "length": int(table.shape[0]), "scheme": "delta", "kind": in_day,
                        "order": int(order), "residual_order": int(residual)}
                out.append(linear_candidate(
                    f"{family}|delta|H={order}|Hr={residual}", f"{family}_delta", f"{label} delta",
                    {"scheme": "delta", "order": order, "residual_order": residual}, table, spec,
                    extra_meta={"scheme_note": DAYTYPE_NAMES["delta"]},
                ))
    return out


def dct_candidates(kind: str, table: np.ndarray) -> list[Candidate]:
    length = table.shape[0]
    out = []
    for m in DCT_M:
        if m > length:
            continue
        spec = {"type": "dct", "length": int(length), "count": int(m)}
        out.append(linear_candidate(f"dct|M={m}", "dct", "DCT", {"M": m}, table, spec))
    return out


# ----------------------------------------------------------------------------- bands for the frequency interventions

def band_masks(kind: str, length: int) -> dict[str, np.ndarray]:
    """Disjoint rFFT-bin groups whose union is every bin.

    TID (week spectrum, k=1 is one cycle per week, k=7 is one per day): constant; week-scale
    low k=1..6; day fundamental k=7; day harmonics k=14..112 in steps of 7; non-day side bins in
    8..112 (weekday-specific shape); high residual k>112.
    TOD (day spectrum): constant; k=1; k=2..4; k=5..16; k>=17 high residual.
    """
    bins = np.arange(length // 2 + 1)
    out: dict[str, np.ndarray] = {}
    if kind == "tid":
        out["dc"] = bins == 0
        out["week_low"] = (bins >= 1) & (bins <= 6)
        out["day_fundamental"] = bins == 7
        out["day_harmonics"] = (bins >= 14) & (bins <= 112) & (bins % 7 == 0)
        out["day_sidebands"] = (bins >= 8) & (bins <= 112) & (bins % 7 != 0)
        out["high_residual"] = bins > 112
    else:
        out["dc"] = bins == 0
        out["day_fundamental"] = bins == 1
        out["low_harmonics"] = (bins >= 2) & (bins <= 4)
        out["mid_harmonics"] = (bins >= 5) & (bins <= 16)
        out["high_residual"] = bins >= 17
    covered = np.zeros(bins.shape, dtype=bool)
    for mask in out.values():
        if (covered & mask).any():
            raise RuntimeError("frequency bands overlap")
        covered |= mask
    if not covered.all():
        raise RuntimeError("frequency bands do not cover every bin")
    return out


def band_interventions(kind: str, table: np.ndarray) -> list[Candidate]:
    """Remove each band, or keep only that band, from the original table. Out-of-distribution probes."""
    length = table.shape[0]
    masks = band_masks(kind, length)
    out = []
    all_bins = np.arange(length // 2 + 1)
    for name, mask in masks.items():
        for mode in ("remove", "keep_only"):
            keep = all_bins[~mask] if mode == "remove" else all_bins[mask]
            recon = fft_mask_reconstruct(table, keep).astype(np.float32)
            out.append(table_only(
                f"band|{mode}|{name}", "band_intervention", f"band {mode} {name}", {"band": name, "mode": mode}, recon,
                role="intervention", n_float=None, overhead="out-of-distribution probe, not a compression scheme",
                meta={"band_bins": int(mask.sum())},
            ))
    return out
