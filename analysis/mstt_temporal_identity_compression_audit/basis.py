"""Deterministic time bases and the one exact-rebuild rule shared by every linear candidate.

Every fixed-basis candidate is ``E_hat = mu + Phi C W``: ``Phi`` is rebuilt from a small JSON
spec, ``C`` and ``W`` and ``mu`` are the stored float32 arrays. The evaluated table is always
computed from the *stored float32* coefficients, so the saved coefficients reproduce it exactly.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DAY = 288


# ----------------------------------------------------------------------------- Fourier

def fourier_basis(length: int, freqs: list[int] | np.ndarray) -> np.ndarray:
    """Real Fourier columns for integer cycle counts over ``length`` samples. 0 is the constant.

    ``0 < k < length/2``: cos and sin. ``k == length/2``: only cos(pi t), the single real
    Nyquist column. Duplicates are removed; the result is ordered by frequency.
    """
    t = np.arange(length, dtype=np.float64)
    columns = []
    for k in sorted({int(f) for f in freqs}):
        if k < 0 or 2 * k > length:
            raise ValueError(f"frequency {k} is outside 0..{length // 2}")
        if k == 0:
            columns.append(np.ones(length))
        elif 2 * k == length:
            columns.append(np.cos(np.pi * t))
        else:
            angle = 2.0 * np.pi * k * t / length
            columns.append(np.cos(angle))
            columns.append(np.sin(angle))
    return np.stack(columns, axis=1)


def tid_ladder(count: int) -> list[int]:
    """``count`` positive week-spectrum frequencies for a TID table, nested in ``count``.

    Alternates the next unused day harmonic (7, 14, 21, ...) and the next unused low week
    frequency (1, 2, 3, ...). Nothing here reads data, and the day cycle enters at count 1.
    """
    picks: list[int] = []
    used: set[int] = set()
    day, week = 7, 1
    turn = 0
    while len(picks) < count:
        if turn % 2 == 0:
            while day in used:
                day += 7
            picks.append(day)
            used.add(day)
        else:
            while week in used:
                week += 1
            picks.append(week)
            used.add(week)
        turn += 1
    return sorted(picks)


def ladder_freqs(kind: str, count: int) -> list[int]:
    if kind == "tod":
        return list(range(1, int(count) + 1))
    return tid_ladder(int(count))


# ----------------------------------------------------------------------------- DCT

def dct_basis(length: int, count: int) -> np.ndarray:
    """First ``count`` orthonormal DCT-II basis vectors (the rows of the ``norm='ortho'`` DCT)."""
    t = np.arange(length, dtype=np.float64)
    columns = []
    for m in range(int(count)):
        scale = np.sqrt(1.0 / length) if m == 0 else np.sqrt(2.0 / length)
        columns.append(scale * np.cos(np.pi * (t + 0.5) * m / length))
    return np.stack(columns, axis=1)


# ----------------------------------------------------------------------------- periodic splines

def _cubic_bspline(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    out = np.zeros_like(a)
    inner = a < 1.0
    outer = (a >= 1.0) & (a < 2.0)
    out[inner] = 2.0 / 3.0 - a[inner] ** 2 + a[inner] ** 3 / 2.0
    out[outer] = (2.0 - a[outer]) ** 3 / 6.0
    return out


def periodic_bspline_basis(length: int, count: int) -> np.ndarray:
    """Periodic uniform cubic B-spline with ``count`` control points and fixed knots.

    The cyclic wrap makes the curve and its first two derivatives continuous across the
    period boundary, not just the two end samples. Needs ``count >= 4``.
    """
    if count < 4:
        raise ValueError("a periodic cubic B-spline needs at least 4 control points")
    u = np.arange(length, dtype=np.float64) * count / length
    columns = []
    for j in range(count):
        distance = (u - j + count / 2.0) % count - count / 2.0
        columns.append(_cubic_bspline(distance))
    return np.stack(columns, axis=1)


def periodic_hat_basis(length: int, count: int) -> np.ndarray:
    """Periodic piecewise-linear (degree-1 B-spline) basis on ``count`` uniform nodes."""
    if count < 2:
        raise ValueError("piecewise linear basis needs at least 2 nodes")
    u = np.arange(length, dtype=np.float64) * count / length
    columns = []
    for j in range(count):
        distance = (u - j + count / 2.0) % count - count / 2.0
        columns.append(np.maximum(0.0, 1.0 - np.abs(distance)))
    return np.stack(columns, axis=1)


def paa_basis(length: int, count: int) -> np.ndarray:
    """Equal-size contiguous segments (the time-ordered uniform split). Boundaries are implicit."""
    edges = np.linspace(0, length, int(count) + 1).round().astype(np.int64)
    out = np.zeros((length, int(count)))
    for j in range(int(count)):
        out[edges[j]:edges[j + 1], j] = 1.0
    return out


# ----------------------------------------------------------------------------- day-structured designs (TID)

def day_basis(kind: str, order: int, length: int = DAY) -> np.ndarray:
    """In-day basis for the 288-slot period: ``fourier`` with ``order`` harmonics or ``bspline`` with ``order`` knots."""
    if kind == "fourier":
        return fourier_basis(length, list(range(0, int(order) + 1)))
    if kind == "bspline":
        return periodic_bspline_basis(length, int(order))
    if kind == "pla":
        return periodic_hat_basis(length, int(order))
    raise ValueError(kind)


def _weekday_flags() -> tuple[np.ndarray, np.ndarray]:
    day_of_row = np.repeat(np.arange(7), DAY)
    weekend = (day_of_row >= 5).astype(np.float64)
    return 1.0 - weekend, weekend


def _tile(psi: np.ndarray) -> np.ndarray:
    return np.tile(psi, (7, 1))


def _dow_indicators() -> np.ndarray:
    out = np.zeros((7 * DAY, 7))
    for day in range(7):
        out[day * DAY:(day + 1) * DAY, day] = 1.0
    return out


def daytype_design(scheme: str, kind: str, order: int, residual_order: int = 0) -> np.ndarray:
    """Weekly design for the day-structure schemes. All use the same in-day basis size.

    shared: one curve for every day. offsets: shared curve + one constant per weekday.
    split: weekday curve and weekend curve. delta: shared curve + a weekend-only extra curve of
    ``residual_order`` harmonics. perday: one curve per weekday.
    """
    psi = day_basis(kind, order)
    weekday, weekend = _weekday_flags()
    if scheme == "shared":
        return _tile(psi)
    if scheme == "offsets":
        return np.concatenate([_tile(psi), _dow_indicators()], axis=1)
    if scheme == "split":
        full = _tile(psi)
        return np.concatenate([full * weekday[:, None], full * weekend[:, None]], axis=1)
    if scheme == "delta":
        residual = _tile(day_basis("fourier", residual_order))
        return np.concatenate([_tile(psi), residual * weekend[:, None]], axis=1)
    if scheme == "perday":
        full = _tile(psi)
        blocks = []
        for day in range(7):
            mask = np.zeros(7 * DAY)
            mask[day * DAY:(day + 1) * DAY] = 1.0
            blocks.append(full * mask[:, None])
        return np.concatenate(blocks, axis=1)
    raise ValueError(scheme)


# ----------------------------------------------------------------------------- spec dispatch and exact rebuild

def make_basis(spec: dict[str, Any]) -> np.ndarray:
    """Rebuild ``Phi`` from a JSON-safe spec. Same function runs at fit time and at reproduction time."""
    name = spec["type"]
    length = int(spec["length"])
    if name == "fourier":
        return fourier_basis(length, spec["freqs"])
    if name == "dct":
        return dct_basis(length, int(spec["count"]))
    if name == "bspline":
        return periodic_bspline_basis(length, int(spec["count"]))
    if name == "pla":
        return periodic_hat_basis(length, int(spec["count"]))
    if name == "paa":
        return paa_basis(length, int(spec["count"]))
    if name == "daytype":
        return daytype_design(spec["scheme"], spec["kind"], int(spec["order"]), int(spec.get("residual_order", 0)))
    raise ValueError(f"unknown basis {name}")


def fit_least_squares(phi: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Minimum-norm least squares. Returns coefficients, numerical rank, condition number of the rank part."""
    solution, _residual, rank, singular = np.linalg.lstsq(phi, np.asarray(target, dtype=np.float64), rcond=None)
    cond = float(singular[0] / singular[max(int(rank) - 1, 0)]) if singular.size and singular[0] > 0 else float("inf")
    return solution, int(rank), cond


def rebuild_linear(spec: dict[str, Any], coef: np.ndarray, factor: np.ndarray | None = None,
                   mean: np.ndarray | None = None) -> np.ndarray:
    """``mean + Phi coef factor`` from float32 arrays. This is the evaluated table."""
    phi = make_basis(spec)
    out = phi @ np.asarray(coef, dtype=np.float64)
    if factor is not None:
        out = out @ np.asarray(factor, dtype=np.float64)
    if mean is not None:
        out = out + np.asarray(mean, dtype=np.float64).reshape(1, -1)
    return out.astype(np.float32)
