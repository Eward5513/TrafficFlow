"""Label-free four-state reconstruction in physical units. Last axes are road, state."""
from __future__ import annotations

import numpy as np


def residual(z):
    return (z[..., 3] - z[..., 2]) - (z[..., 0] - z[..., 1])


def close(left, right, name, tolerance=1e-10):
    error = float(np.max(np.abs(left - right)))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{name} maximum error {error} exceeds {tolerance}")
    return error


def mix(general, specialist, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("expert weight outside [0, 1]")
    return general + alpha * (specialist - general)


def increments(prior, observed, base, params):
    a, b = params["lambda"], params["b"]
    if not (0 <= a <= 1 and 0 <= b <= 8*a and 0 <= params["p"] <= 1):
        raise ValueError("invalid calibration triangle or observation fraction")
    if not a:
        return np.zeros_like(base)
    innovation = observed - params["p"] * prior
    if not 0 <= params["K"] <= 8:
        raise ValueError("gain outside [0, 8]")
    delta = a * (prior + params["K"] * innovation - base)
    close(delta, a * (prior - base) + b * innovation, "affine correction")
    return delta



def reconstruct(states, observed, classes, params):
    """The four endpoint of main cdb796f3. No other variants."""
    high = np.asarray(classes) >= 2
    t, h, l, r = (np.asarray(states[k], dtype=np.float64) for k in "THLR")
    x = np.asarray(observed, dtype=np.float64)
    for value in (t, h, l, r, x):
        if value.shape != (len(t), len(high), 4) or not np.isfinite(value).all():
            raise ValueError("unaligned states")
    expert = np.where(high[:, None], h, l)
    alpha = np.where(high, params["alpha_H"], params["alpha_L"])
    base = t + alpha[:, None] * (expert - t)
    for mask, role in ((high, "H"), (~high, "L")):
        close(base[:, mask], mix(t[:, mask], expert[:, mask], params["alpha_" + role]), role)
    delta = increments(r[..., :2], x[..., :2], base[..., :2], params)
    shift = delta.mean(-1, keepdims=True)
    q = base.copy()
    q[..., :2] += shift
    close(q[..., :2] - base[..., :2], shift, "synchronous update")
    close(q[..., 2:], base[..., 2:], "stocks")
    close(residual(q), residual(base), "conservation")
    close(residual(base), 0., "projection", 1e-3)
    return dict(four_P=base, four_delta=delta, four=q)
