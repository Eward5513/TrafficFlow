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


SCOPES = {"A": ("all",), "B": ("H", "L"), "C": ("all",), "D": ("H", "L")}


def parameters(proof, train):
    require(proof["training"] == train and proof["validation_points"] == 7789240, "fit coverage")
    sy, sx = train["SY"], train["SX"]
    require(0 <= sx <= sy and sy > 0 and train["points"] == 5540*1406, "training totals")
    c = (sy-sx)/sy
    result = dict(c=c, p=1.-c, pairs={})
    for role in ("H", "L"):
        line = proof[role]
        left, right = line["interval"]
        require(0 <= left <= right <= 1 and line["weight"] == left and line["count"] == 3894620, role)
        result["alpha_"+role] = left
    for arm, scopes in SCOPES.items():
        pairs = result["pairs"][arm] = {}
        for name in scopes:
            ref = proof["solves"][arm][name]
            a, b = ref["a"], ref["b"]
            require(ref["count"]*len(scopes) == 7789240 and ref["converged"]
                    and 0 <= ref["gap"] == ref["upper"]-ref["lower"] <= GAP
                    and 0 <= b <= 8*a <= 8 and ref["K"] == (b/a if a else None)
                    and len(ref["vertices"]) == 3 and abs(ref["replay"]-ref["upper"]) <= 1e-10,
                    (arm,name,"invalid fit certificate"))
            pairs[name] = {"lambda":a, "b":b, "K":ref["K"]}
    return result


def fit(validation, groups, train):
    """All four validation dates for each e, always fitting to T, in parent order."""
    columns = {k: [] for k in ("T","H","L","R","RH","RL","X","Y")}
    for block in validation:
        require(block["split"] == "validation", "non-validation fit input")
        for key, chunks in columns.items():
            chunks.append(block[key][...,0].astype(np.float64))
    data = {k: np.concatenate(v) for k,v in columns.items()}
    t, r, x, y = (data[k] for k in ("T","R","X","Y"))
    require(all(v.shape == (5540,1406) and np.isfinite(v).all() for v in data.values()), "calibration axes")
    p = 1.-(train["SY"]-train["SX"])/train["SY"]
    proof = dict(training=train, validation_points=t.size, solves={}, domain="0 <= b <= 8a <= 8")
    masks = {"H":groups >= 2, "L":groups < 2, "all":slice(None)}
    for role in ("H","L"):
        mask = masks[role]
        proof[role] = direct(y[:, mask]-t[:, mask], data[role][:, mask]-t[:, mask])
    split = np.where(masks["H"], data["RH"], data["RL"])
    for arm, scopes in SCOPES.items():
        prior = r if arm in ("A", "B") else split
        records = proof["solves"][arm] = {}
        for scope in scopes:
            mask = masks[scope]
            result = triangle(t[:,mask], prior[:,mask], x[:,mask], y[:,mask], p)
            records[scope] = dict(result, count=int(t[:,mask].size))
            print("triangle",arm,scope,result["a"],result["K"],result["gap"],flush=True)
    return parameters(proof, train), proof
