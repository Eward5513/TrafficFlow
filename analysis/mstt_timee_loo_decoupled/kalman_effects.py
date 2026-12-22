"""Float64 inflow contrasts for the frozen TimeE correction and LOO predictions."""
import numpy as np

from .compact_io import DAYS, N, need, seeds
from .compact_points import total

# Supplied rows of freq_joint_K_lambda, plus the published direct S2 blend.
PARAMETERS_SHA256 = "64c3343ebcb4b483825463179d79b63298844d7bb853828144a56a88a3010737"
PARAMETERS = {
    "30min": (.8986327061587618, 1.1762520804581167, .34451066455788254, .554193317),
    "1h": (.9016594126294363, 1.2598025094836502, .29143914195688164, .505045552),
    "2h": (.8948006004164774, 1.1476689835470615, .30226624626380155, .598718508),
    "day": (.8960281779906866, 1.471213426542229, .401821862123703, .558688108),
}
ARMS = ("S1", "S2")
# Each tuple names the expert output and the source of alpha.
BLENDS = dict(B1=("S1", "S1"), B2=("S2", "S2"), transfer=("S2", "old"),
              B1_at2=("S1", "S2"), B2_at1=("S2", "S1"), static_at2=("schedule", "S2"))
CONTRASTS = dict(direct=("E", "direct"), correction=("E", "B"),
                 **{k: ("B", k) for k in BLENDS},
                 routing=("B1", "B2"), routing_at2=("B1_at2", "B2"),
                 routing_at1=("B1", "B2_at1"), dynamic=("static_at2", "B2"))
SIGNS = ("help", "tie", "harm")
CLASSES = ("C0", "C1", "C2", "C3", "C3_Xge5")
DIRECTIONS = ("under", "under_cross", "exact", "over", "over_cross")


def baseline(f, block):
    c, k, lam, _ = PARAMETERS[f]
    prior = block["A"]
    h = prior + k*(block["X"] - (1-c)*prior)
    block["H"] = h
    block["B"] = (1-lam)*block["T"] + lam*h


def fit(f, blocks, arm):
    """One stable ordering also sorts every leave-day-out subsequence."""
    lam = PARAMETERS[f][2]
    days = DAYS["validation"]
    b = np.concatenate([a["B"].ravel() for a in blocks])
    y = np.concatenate([a["Y"].ravel() for a in blocks])
    d = np.concatenate([((1-lam)*(a[arm]-a["T"])).ravel() for a in blocks])
    per_day = N*len(seeds("validation"))
    need(len(b) == per_day*len(days), (f, arm))
    keep = np.flatnonzero(d != 0)
    ratios = (y[keep]-b[keep])/d[keep]
    order = np.argsort(ratios, kind="stable")
    values = ratios[order]
    weights = np.abs(d[keep[order]])
    day_ids = keep[order]//per_day

    def median(excluded=None):
        w, v = weights, values
        if excluded is not None:
            mask = day_ids != excluded
            w, v = weights[mask], values[mask]
        if not len(w):
            return 0.
        cs = np.cumsum(w, dtype=np.float64)
        j = np.searchsorted(cs, cs[-1]/2, side="left")
        return float(np.clip(v[j], 0, 1))

    alpha = median()
    endpoints = [abs(b+t*d-y).mean() for t in (0., 1.)]
    score = abs(b+alpha*d-y).mean()
    need(score <= min(endpoints)+1e-12, (f, arm, endpoints, score))
    held_out = {}
    for i, day in enumerate(days):
        sl = slice(i*per_day, (i+1)*per_day)
        t = median(i)
        daily = abs(b[sl]-y[sl]).mean()
        mae = abs(b[sl]+t*d[sl]-y[sl]).mean()
        held_out[day] = dict(alpha=t, baseline=daily, mae=mae, gain=daily-mae)
    return dict(alpha=alpha, effective=(1-lam)*alpha, used=len(keep), weight=total(weights),
                endpoints=endpoints, mae=score, held_out=held_out)


def partitions(code, size, gain, **extra):
    """Sufficient statistics including empty cells. Weights are accumulated as float64."""
    idx = code.ravel()
    fields = dict(benefit=np.maximum(gain, 0.), harm=np.maximum(-gain, 0.), gain=gain, **extra)
    sums = {k: np.bincount(idx, weights=v.ravel(), minlength=size) for k, v in fields.items()}
    sums["n"] = np.bincount(idx, minlength=size)
    need(len(sums["n"]) == size and sums["n"].sum() == gain.size, "partition count")
    need(abs(total(sums["gain"])-total(gain)) <= 1e-10*max(1, gain.size), "partition gain")
    need(abs(sums["benefit"]-sums["harm"]-sums["gain"]).max() <= 1e-10*max(1, gain.size),
         "signed partition")
    return [{k: v[i] for k, v in sums.items()} for i in range(size)]


def sign_code(g):
    return 1-np.sign(g).astype(np.int8)


def diagnose(block, cls, q, net):
    y, e, b = block["Y"], block["T"], block["B"]
    before, after = y-b, y-b-q
    kalman = abs(y-e)-abs(before)
    g0 = abs(y-e)-abs(y-e-q)
    g1 = abs(before)-abs(after)
    need(abs(g1-net).max() < 1e-10, "residual vs prediction gain")
    # Cap recovery and erosion at the error introduced or removed by B.
    cross = partitions(
        sign_code(kalman)*3+sign_code(g1), 9, g1,
        kalman=kalman, g0=g0, interaction=g1-g0,
        erased=np.minimum(np.maximum(kalman, 0.), np.maximum(-g1, 0.)),
        recovered=np.minimum(np.maximum(-kalman, 0.), np.maximum(g1, 0.)),
        beyond_E=(abs(after) > abs(y-e)), better_E=(abs(after) < abs(y-e)))
    need(abs(sum(r["interaction"] for r in cross)-total(g1-g0)) < N*1e-10, "interaction")
    # Positive residual = underprediction. Crossing includes helpful and harmful moves.
    direction = np.where(before > 0, (after < 0).astype(int),
                         np.where(before < 0, 3+(after > 0), 2))
    code = cls[None, :]*5 + direction
    fields = dict(B=abs(before), final=abs(after), bias_B=-before, bias_final=-after,
                  under_final=(after > 0), over_final=(after < 0),
                  worse=(g1 < 0), better=(g1 > 0))
    by_class = partitions(code, 20, g1, **fields)
    mask = (cls == 3) & (block["X"] >= 5)
    by_class.extend(partitions(direction[mask], 5, g1[mask], **{k: v[mask] for k, v in fields.items()}))
    return cross, by_class


def evaluate(f, block, params, cls):
    _, _, lam, old = PARAMETERS[f]
    e, b, h, y = (block[k] for k in ("T", "B", "H", "Y"))
    alphas = {arm: params[arm]["alpha"] for arm in ARMS}
    alphas["old"] = old
    pred = dict(E=e, B=b, A=block["A"], S1=block["S1"], S2=block["S2"], replay=block["replay"],
                direct=e+old*(block["S2"]-e), replay_direct=block["replay"]+old*(block["S2"]-block["replay"]))
    qc, stats, q = {}, {}, {}
    for arm in (*ARMS, "schedule"):
        d = (1-lam)*(block[arm]-e)
        qc[arm+"_zero"] = abs(b+0.*d-b).max()
        qc[arm+"_one"] = abs(b+d-((1-lam)*block[arm]+lam*h)).max()
        for model, (choice, source) in BLENDS.items():
            if choice == arm:
                t = alphas[source]
                q[model] = t*d
                pred[model] = b+q[model]
                check = (1-lam)*((1-t)*e+t*block[arm])+lam*h
                qc[model+"_formula"] = abs(pred[model]-check).max()
    need(all(v <= (0 if k.endswith("_zero") else 1e-10) for k, v in qc.items()), (f, qc))
    err = {k: abs(p-y) for k, p in pred.items()}
    masses = {k: total(v) for k, v in err.items()}
    need(np.isfinite(list(masses.values())).all(), f)
    for arm in ARMS:
        key = "B"+arm[-1]
        stats[arm] = diagnose(block, cls, q[key], err["B"]-err[key])
    roads = {}
    for name in ("B1", "B2", "routing", "routing_at2", "dynamic"):
        left, right = CONTRASTS[name]
        g = err[left]-err[right]
        roads[name] = np.stack((g.sum(0), np.maximum(g, 0.).sum(0), np.maximum(-g, 0.).sum(0)))
        need(abs(roads[name][0].sum()-(masses[left]-masses[right])) <= N*1e-10, name)
    return masses, stats, roads, qc
