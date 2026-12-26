"""FP64 validation-only absolute error fits. Inputs are ordered day blocks."""
from __future__ import annotations

import numpy as np

from experiment_archive import require

GAP = 1e-9


def direct(u, d, *, allow_empty=False):
    u, d = (np.asarray(v, dtype=np.float64).ravel() for v in (u, d))
    require((u.size or allow_empty) and u.shape == d.shape and np.isfinite(u).all()
            and np.isfinite(d).all(), "invalid LAD panel")
    vote = d != 0
    x = u[vote] / d[vote]
    require(np.isfinite(x).all(), "non-finite LAD ratios")
    order = np.argsort(x, kind="stable")
    weights = np.abs(d[vote])[order]
    mass = weights.cumsum()
    left, right, total = 0., 1., 0.
    if len(mass):
        total = float(mass[-1])
        require(np.isfinite(total) and total > 0, "invalid LAD weight")
        i, j = (int(mass.searchsorted(total / 2, side=side)) for side in ("left", "right"))
        left, right = map(float, np.clip(x[order[[i, j]]], 0., 1.))
        # Verify the subgradient signs with separate pairwise reductions.
        slack = np.abs(d[u == left*d]).sum() + 1e-10 * max(total, 1.)
        # At a breakpoint reconstructed by division the multiplication can round.
        at = x == left
        signed = np.sign(x[~at] - left) * np.abs(d[vote][~at])
        slack = max(slack, np.abs(d[vote][at]).sum() + 1e-10 * max(total, 1.))
        require((left == 1 or signed.sum() <= slack) and (left == 0 or signed.sum() >= -slack),
                "median certificate")
    def objective(weight):
        return float(np.abs(u-weight*d).mean()) if u.size else None
    loss = objective(left)
    checks = [objective(v) for v in (0., .5, 1.)]
    if u.size:
        require(np.isfinite(loss) and abs(loss-objective(right)) <= 1e-10 and loss <= min(checks)+1e-10,
                "LAD objective replay")
    unique = left == right if u.size else None
    return dict(weight=left, interval=[left, right], objective=loss, endpoints_0_half_1=checks,
                count=len(u), votes=len(x), zero_direction=len(u)-len(x), mass=total,
                has_information=bool(len(x)), unique=unique, identifiable=bool(unique),
                tie="lower weighted median, no votes -> 0")


def triangle(t, r, x, y, p):
    """Each cut removes only points with lower bound above the feasible incumbent."""
    u, v, offset = r-t, x-p*r, t-y
    polygon = np.array([[0., 0.], [1., 0.], [1., 8.]])
    vertices = [(float(np.abs(offset+a*u+b*v).mean()), float(a), float(b)) for a, b in polygon]
    best = min(vertices)
    trace = []
    lower = 0.
    for step in range(320):
        q = polygon[0] if not step else polygon.mean(axis=0)
        a = float(np.clip(q[0], 0., 1.))
        b = float(np.clip(q[1], 0., 8*a))
        q = np.array([a, b])
        error = offset + a*u + b*v
        sign = np.sign(error)
        loss = float(np.abs(error).mean())
        grad = np.array([(sign*u).mean(), (sign*v).mean()])
        require(np.isfinite(grad).all() and np.isfinite(loss), "non-finite supporting plane")
        best = min(best, (loss, a, b))
        bounds = loss + (polygon-q) @ grad
        # The discarded complement had loss >= an earlier (no smaller) upper bound.
        margin = 1e-13 * max(1., loss, float(np.abs(grad).sum()))
        lower = max(lower, min(best[0], float(bounds.min())-margin))
        gap = best[0] - lower
        trace.append([a, b, loss, *grad.tolist(), lower, best[0], gap])
        require(gap >= 0., "inconsistent lower bound")
        if gap <= GAP:
            break
        distance = bounds - best[0] - margin
        keep = []
        for i, end in enumerate(polygon):
            start = polygon[i-1]
            left, right = distance[i-1], distance[i]
            if (left <= 0) != (right <= 0):
                keep.append(start + (end-start) * (left/(left-right)))
            if right <= 0:
                keep.append(end)
        require(keep, "empty clipped triangle")
        polygon = np.array(keep)
    else:
        raise ValueError(f"uncertified (lambda, lambda*K) gap {gap}")
    loss, a, b = best
    if not v.any():
        b = 0.
    gain = b/a if a else None
    corrected = t + a*(r + (gain or 0.)*(x-p*r) - t)
    replay = float(np.abs(corrected-y).mean())
    require(0 <= b <= 8*a <= 8 and abs(replay-loss) <= 1e-10 and loss <= min(vertices)[0]+1e-12,
            "infeasible correction or objective mismatch")
    # A small objective gap certifies value, not uniqueness. If U=0, all a in
    # [b/8,1] produce the same loss at this b, and for interior b give different gains.
    zero_u, zero_v = not u.any(), not v.any()
    collinear = zero_u or zero_v
    if not collinear:
        pivot = int(np.abs(v).argmax())
        collinear = bool(np.allclose(u, v*(u.flat[pivot]/v.flat[pivot]), rtol=1e-12, atol=0.))
    free_gain = zero_u and 0 < b < 8
    gain_unique = False if not a or zero_v or free_gain else None
    return dict(a=a, b=b, K=gain, K_identifiable=gain_unique, K_unique=gain_unique,
                has_information=not (zero_u and zero_v), zero_prior_difference=zero_u,
                zero_innovation=zero_v, collinear_directions=collinear,
                equivalent_lambda_interval=[b/8, 1.] if zero_u else None,
                uniqueness_note="null means undetermined; direction check alone cannot certify uniqueness",
                boundary=[a == 0, a == 1, b == 0, b == 8*a], vertices=vertices,
                lower=lower, upper=loss, replay=replay, gap=gap, converged=True,
                tie="lexicographic (loss,a,b) among vertices and evaluated feasible points",
                columns=["a","b","loss","da","db","lower","upper","gap"], trace=trace)


def parameters(proof, train, variants, points):
    """Derive the sealed parameters from the solver certificate, also after a partial seal."""
    require(proof["training"] == train and proof["validation_points"] == points, "fit coverage")
    sy, sx = train["SY"], train["SX"]
    c = (sy-sx)/sy
    result = dict(c=c, p=1.-c)
    for role in ("HL" if any(v.startswith("four") for v in variants) else "H"):
        line = proof[role]
        left, right = line["interval"]
        require(0 <= left <= right <= 1 and line["weight"] == left and line["count"]*2 == points,
                f"invalid {role} fit certificate")
        result["alpha_"+role] = left
    ref = proof["reference"]
    a, b = ref["a"], ref["b"]
    require(ref["converged"] and 0 <= ref["gap"] == ref["upper"]-ref["lower"] <= GAP
            and 0 <= b <= 8*a <= 8 and ref["K"] == (b/a if a else None), "invalid reference fit")
    result.update({"lambda":a, "b":b, "K":ref["K"]})
    if any(v.endswith("_r2") for v in variants):
        result["retention"] = [1.-proof[f"gamma_C{i}"]["weight"] for i in (0,1)]
        require(all(0 <= v <= 1 for v in result["retention"]), "invalid retention")
    return result


def fit(validation, groups, train, variants):
    """Consume only inflow from aligned validation records, never a dataset handle."""
    roles = "THLR" if any(v.startswith("four") for v in variants) else "THR"
    columns = {k: [] for k in roles + "XY"}
    for block in validation:
        require(block["split"] == "validation", "non-validation fit input")
        for key, chunks in columns.items():
            chunks.append(block[key][..., 0].astype(np.float64))
    data = {k: np.concatenate(v) for k, v in columns.items()}
    t, r, x, y = (data[k] for k in "TRXY")
    require(len(t) and t.shape[1:] == (len(groups),) and
            all(v.shape == t.shape and np.isfinite(v).all() for v in data.values()), "calibration axes")
    sy, sx = train["SY"], train["SX"]
    require(0 <= sx <= sy and sy > 0 and train["points"] > 0, "training totals")
    p = 1.-(sy-sx)/sy
    proof = dict(training=train, validation_points=t.size)
    for role, mask in (("H", groups >= 2), ("L", groups < 2)):
        if role in data:
            proof[role] = direct(y[:, mask]-t[:, mask], data[role][:, mask]-t[:, mask])
    solution = triangle(t, r, x, y, p)
    proof["reference"] = solution
    if any(v.endswith("_r2") for v in variants):
        bk = t + solution["a"]*(r+(solution["K"] or 0.)*(x-p*r)-t)
        for group in (0, 1):
            trigger = (groups == group) & (x == 0)
            proof["gamma_C"+str(group)] = direct((y-bk)[trigger], -bk[trigger], allow_empty=True)
    return parameters(proof, train, variants, t.size), proof
