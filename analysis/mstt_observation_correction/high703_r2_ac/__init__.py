"""One locked, CPU-only replay of the complete High703 + R2 method."""
from ..dual_kalman_fusion import (BATCH as BARE, BRANCH, DATES, FREQ, JOBS, NAME,
                                   N, SEEDS, STATES, TOL)

BATCH = "timee_high703_r2_dual_kalman_ac_cpu2_v1"
BASE = "df6a320097e846c53047f9990075b83d441af485"
ROUTING = "07ce97aa1860ba97f843e32c8014999723dd2daf"
REVIEW = "review_c710c15ffaaa8fef984461ff"
PARENTS = {
    "as": ("as_fusion4", "20261224T110102_f7bf55c6", "20261224T110102Z_f7bf55c60a",
           ("sources", "direct", "seal", "score", "review")),
    "flow": ("flow_specialists12", "20261224T024435_ce84f4cc", "20261223T184435Z_23fb0dc55f",
             ("seal", "score", "review")),
    "coop": ("high703_coop", "20261224T152913_ac8068a0", "20261224T152913Z_58c2c9f522",
             ("seal", "score", "review")),
}
TRAIN = [f"2023_04_{i:02}" for i in range(1,22) if i != 9]
POLICIES = ("EQ", "FIX")
STAGES = ("P", *(s+k for k in ("old","A","C") for s in "QRZ"))
ARMS = [w+"."+s+k for w in POLICIES for s in "RZ" for k in "AC"]
FIELDS = (*STATES, "four", "net", "common")
LAYERS = dict(half=["低半","高半"], cls=["C0","C1","C2","C3"], trigger=["未触发","触发"],
              changed=["都未改","仅C改","仅A改","都改"], observed=["均零","仅出","仅入","均正"],
              truth=["0","1–4","5–19","≥20"], sign=["负","零","正"],
              spread=["0","(0,.01]","(.01,.1]","(.1,1]",">1"],
              trade=["其余","入好出坏"], only_out=["其余","仅见出且入好出坏"])
SOURCE_TOL = dict(prediction=2e-4, metric=2e-5, conservation=1e-3, identity=1e-10, tie=1e-10)
PROTOCOL = dict(dtype="float64", fields=FIELDS, stages=STAGES, arms=ARMS, strata=LAYERS,
    days=DATES, train=TRAIN, seeds=SEEDS, slots=[11,287], roads=1406, identity=TOL, tie=TOL,
    native_threshold=1e-4, original_as=SOURCE_TOL, flows=[.5,.5], weights=[".5","full.aH"],
    order="AS E + high*w*(S-E), lambda*(H+K*(X-(1-c)*H)-P), old I / A I / C mean, R2 I once, X4 incremental",
    metrics="MAE MSE frequency RMSE signed bias linear pooled P95 P99, residual, continuity, lifts and costs",
    averaging="draws within day, days within frequency, frequencies equal, A-C positive improves",
    cases="first frequency, sampling seed, date, slot, road index, max I gain/loss and stock compensation AE cost")
