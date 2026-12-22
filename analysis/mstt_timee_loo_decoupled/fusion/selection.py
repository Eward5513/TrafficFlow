"""Prespecified comparison pool and validation-only selection rule."""
import numpy as np

from ..compact_io import DAYS, FREQ, N, need
from ..kalman_effects import PARAMETERS
from .fit import MAIN, EXPLORE, OUTER, JOINT, TIE, TOL, TARGETS
from .inputs import EL, VALID
from .score import AXES

DISCRETE = dict(A1=81, A2=81, A3=81, G2=6, G3=4, L1=4, J1=4, J3=81, J4=81)
INNER = dict(A3=4, A4=8, L3=2, D1=1, D2=1)
DF = dict(zip(JOINT, [2, 4, 4, 8, 12]), C3=2, V1=3, V2=2, V3=3,
          biasa=1, biash=2, biasc=4, meanR0=5, meanR1=5)


def pool(t):
    if t == "S":
        return MAIN
    return [*MAIN, *(k+s for k in OUTER for s in ("h", "c")), "R0pool", "R1pool", *JOINT,
            "C3", "V1", "V2", *(["V3"] if t == "B" else []), "biasa", "biash", "biasc", "meanR0", "meanR1"]


def plan(code, source):
    return dict(code=code, source=source, axes=AXES, days=DAYS, kalman=PARAMETERS, eligible=EL.tolist(),
                split="validation only, 4 synchronized date holds, every layer refitted, then full",
                goals={t: pool(t) for t in TARGETS}, exploratory=EXPLORE,
                dimensions=dict(discrete=DISCRETE, inner=INNER, outer=DF,
                                other="single global or shared pool, h=2, c=4, pure=0, V3 includes fallback"),
                controls=["G_01 through G_23 and four triples", "L_20 L_21 L_30 L_31",
                          "X=02/13 and Z=03/12 L1-L3", "del{0,1}{0..3} refit and lock",
                          "@0 all main, @1 R0 R1 R4 A4 D1-D4", "E beta and R1 on B", "old anchors after freeze",
                          "all four other draws, mean errors at alpha2", "single, interval with/without origin"],
                joint="S, E+a(S-E), B+(1-lambda)a(S-E), no clipping. X<5 C3, sign of R0-E, sign product with H-E",
                summaries="reference minus current, sums per draw then equal seed and frequency, natural days",
                diagnostics="quartiles of abs(R0-E), range and max S2 weight per fold; truth high >=30; tiny <1e-6",
                solver="lower weighted median clipped, exact zeros excluded, offsets unconstrained lower median. "
                       "Convex Kelley tangents, certify LP mixture at vertices",
                tolerance=dict(gap=TOL, rank=TIE, closure=1e-9, point=2e-4, seed=2e-5, mass=1e-6, projection=1e-3),
                tie="first lexicographic local support, median tie lower global id; ranking within tolerance: "
                    "mean calls, retained per frequency, no online router, df, ID",
                fallback="parent global, then 0; inner 1/2 or first legal; V2 zero no step, V3 zero global; "
                         "deleted zero mass equal remaining; zero joint alpha weights unidentified",
                retention="R0 R1 R4, leaders by network size and by max calls, formal and exploratory winners. "
                          "Precision frontier separate from cost, interference checks are diagnostic only.")


def costs(key, target, f, params, cls):
    m = params["methods"][target][key]
    i = m["i"]
    use = np.ones((4, 3), bool)
    if i in params["weights"]:
        use = np.asarray(params["weights"][i]) > 0
    if i == "offset":
        use[:] = False
    if i == "R2":
        use = np.asarray(params["R2"]) > 0
    if i != "offset" and m["mode"] in ("half", "class", "all"):
        use[np.repeat(np.asarray(m["a"]), 4//len(m["a"])) == 0] = False
    online = i in ("R1", "D3", "D4") or (i in ("D1", "D2") and params["shrink"][i]["t"] > 0)
    hist = i in ("R2", "R3", "R4") or (i == "D2" and params["shrink"][i]["t"] < 1)
    calls = use.sum(1)[cls]
    outer = 0 if target == "S" else DF.get(key, len(m["a"]))
    return dict(retain=np.unique(EL[use]).tolist(), calls=np.bincount(calls, minlength=4).tolist(),
                mean=calls.mean(), maximum=int(calls.max()), router=online, training_router=hist or online,
                timeE=(target != "S"), second=(target != "S" and bool(calls.max())), discrete=DISCRETE.get(key, 1),
                inner=INNER.get(i, 0), outer=outer, shared=key.endswith("pool"))


def order(rows, keys):
    left, result = set(keys), []
    while left:
        low = min(rows[k]["oof"] for k in left)
        tier = sorted((k for k in left if rows[k]["oof"] <= low+TIE),
                      key=lambda k: (*rows[k]["cost"], k))
        result.extend(tier)
        left.difference_update(tier)
    return result


def decide(fits, val, cls):
    out = {}
    for target in TARGETS:
        rows = {}
        for k in pool(target):
            token = target+"/"+k
            costs_by_f = [costs(k, target, f, fits[f]["full"], cls) for f in FREQ]
            cost = [np.mean([v["mean"] for v in costs_by_f]), np.mean([len(v["retain"]) for v in costs_by_f]),
                    max(v["router"] for v in costs_by_f),
                    sum(v["inner"]+v["outer"]/(4 if v["shared"] else 1) for v in costs_by_f)]
            rows[k] = dict(cost=cost, resources=costs_by_f,
                           **{s: np.mean([val[s][f][token]["mae"] for f in FREQ]) for s in ("oof", "full")})
        ranking = order(rows, rows)
        formal = [k for k in ranking if k not in EXPLORE]
        budget = {}
        for label in ("retain", "calls"):
            for k in formal:
                limit = max(len(v["retain"]) if label == "retain" else v["maximum"] for v in rows[k]["resources"])
                budget.setdefault(label+str(limit), k)
        frontier = []
        for k in formal:
            a = np.array([rows[k]["oof"], *rows[k]["cost"]])
            if not any((b <= a).all() and (b < a).any() for b in
                       (np.array([rows[j]["oof"], *rows[j]["cost"]]) for j in formal)):
                frontier.append(k)
        out[target] = dict(rows=rows, ranking=ranking, formal=formal, budgets=budget, frontier=frontier,
                           keep=sorted({"R0", "R1", "R4", formal[0], ranking[0], *budget.values()}))
    return out


def scores(folder, side):
    n = N*(5 if side == "test" else 4)
    result = {}
    for f in FREQ:
        draws = []
        for seed in range(42, 47):
            with np.load(folder/f"{side}_{f}_{seed}.npz") as z:
                names = ["/".join(k) for k in z["keys"]]
                s = z["sums"]
                need(len(set(names)) == len(names) and len(s)*N == n, f)
                draws.append({k: row[:4]/n for k, row in zip(names, s.sum(0), strict=True)})
        result[f] = {k: dict(zip(("mae", "base", "vs0", "vs1"),
                                 np.mean([r[k] for r in draws], axis=0), strict=True)) for k in names}
    return result
