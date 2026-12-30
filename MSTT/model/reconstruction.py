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


def reconstruct(states, observed, classes, params, variants):
    """One P for the four arms. The two split-prior arms also share U."""
    high = np.asarray(classes) >= 2
    if (high.shape != (1406,) or high.sum() != 703 or tuple(variants) != ("A","B","C","D")
            or set(states) != {"T", "H", "L", "R", "RH", "RL"}):
        raise ValueError("invalid road partition or role panel")
    values = {k: np.asarray(v, dtype=np.float64) for k,v in states.items()}
    t = values["T"]
    x = np.asarray(observed, dtype=np.float64)
    for name, value in {**values, "X": x}.items():
        if value.shape != (len(t), 1406, 4) or not np.isfinite(value).all():
            raise ValueError(f"{name} alignment")
        if name != "X":
            close(residual(value), 0., name, 1e-3)
    expert = np.where(high[:, None], values["H"], values["L"])
    alpha = np.where(high, params["alpha_H"], params["alpha_L"])
    base = t + alpha[:, None] * (expert - t)
    for role, mask in (("H", high), ("L", ~high)):
        close(base[:,mask], mix(t[:,mask], values[role][:,mask], params["alpha_"+role]), "P")
    close(residual(base), 0., "projection", 1e-3)
    split = np.where(high[:, None], values["RH"], values["RL"])
    result = dict(P=base, U=split)
    for arm in variants:
        prior = values["R"] if arm in ("A","B") else split
        scopes = (("all", slice(None)),) if arm in ("A","C") else (("H", high), ("L", ~high))
        delta = np.empty_like(base[...,:2])
        for name, mask in scopes:
            pair = params["pairs"][arm][name]
            delta[:, mask] = increments(prior[:,mask,:2], x[:,mask,:2], base[:,mask,:2],
                                        {**pair, "p":params["p"]})
        shift = delta.mean(-1, keepdims=True)
        q = base.copy()
        q[..., :2] += shift
        close(q[..., :2] - base[..., :2], shift, "synchronous update")
        close(q[..., 2:], base[..., 2:], "stocks", 0.)
        close(residual(q), residual(base), "conservation")
        result[arm+"_delta"] = delta
        result[arm+"_shift"] = shift
        result[arm] = q
    return result
