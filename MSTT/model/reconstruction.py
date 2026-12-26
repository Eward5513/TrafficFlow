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
    """Return requested endpoints and replayable stages. No rounding or clipping."""
    high = np.asarray(classes) >= 2
    t = np.asarray(states["T"], dtype=np.float64)
    if (t.ndim != 3 or t.shape[1:] != (len(high), 4) or not len(t)
            or set(states) != (set("THLR") if any(v.startswith("four") for v in variants) else set("THR"))):
        raise ValueError("bad role panel or final state axes")
    values = {k: np.asarray(v, dtype=np.float64) for k, v in states.items()}
    x = np.asarray(observed, dtype=np.float64)
    for name, value in {**values, "X": x}.items():
        if value.shape != t.shape or not np.isfinite(value).all():
            raise ValueError(f"{name} is not an aligned physical four-state tensor")
        if name != "X":
            close(residual(value), 0., name, 1e-3)
    r = values["R"][..., :2]
    result = {}
    for variant in variants:
        prefix = variant.split("_")[0]
        if prefix not in ("three", "four") or variant not in (prefix, prefix + "_r2"):
            raise ValueError(variant)
        if prefix + "_P" not in result:
            expert = np.where(high[None, :, None], values["H"], values.get("L", t))
            alpha = np.where(high, params["alpha_H"], params["alpha_L"] if prefix == "four" else 0.)
            base = t + alpha[None, :, None] * (expert - t)
            for mask, role in ((high, "H"), (~high, "L")):
                weight = params["alpha_" + role] if role == "H" or prefix == "four" else 0.
                close(base[:, mask], mix(t[:, mask], values.get(role, t)[:, mask], weight), "expert mask")
            close(mix(t, expert, 0.), t, "zero alpha")
            delta = increments(r, x[..., :2], base[..., :2], params)
            shift = delta.mean(-1, keepdims=True)
            q = base.copy()
            q[..., :2] += shift
            close(q[..., :2] - base[..., :2], shift, "synchronous update")
            close(q[..., 0]-q[..., 1], base[..., 0]-base[..., 1], "net flow")
            close(q[..., 2:], base[..., 2:], "stocks")
            close(residual(q), residual(base), "conservation")
            close(residual(base), 0., "projection", 1e-3)
            close(increments(r, x[..., :2], base[..., :2], {**params, "lambda": 0., "b": 0.}), 0., "zero lambda")
            single = base.copy()
            single[..., :2] += delta[..., :1]
            result.update({prefix+"_P": base, prefix+"_delta": delta, prefix+"_single": single, prefix+"_Q": q})
        q = result[prefix+"_Q"]
        output = q
        if variant.endswith("_r2"):
            output = q.copy()
            trigger = (~high) & (x[..., 0] == 0)
            retention = np.asarray([*params["retention"], 1., 1.])[classes]
            output[..., 0] *= np.where(trigger, retention, 1.)
            if not (np.array_equal(output[~trigger], q[~trigger]) and np.array_equal(output[..., 1:], q[..., 1:])):
                raise ValueError("R2 modified another state or road")
        result[variant] = output
        if not np.array_equal(output[:, high], result[variants[0]][:, high]):
            raise ValueError("high half differs between paired variants")
    return result
