"""CPU2 paired Low703 replay. The inherited package disables CUDA and nested threading."""
from ..high703_r2_ac import (BATCH as PARENT, BRANCH, DATES, FREQ, JOBS, N, NAME,
                             POLICIES, SEEDS, SOURCE_TOL, STATES, TRAIN)

BASE = "459be95cbca1c634f7b901bb22964d5988dc0f7a"
ROUTING = "86dc4f42e003049bb62f5c47bcf952b0647bc4e5"
REVIEW = "review_d40208b716a8d3b40f85df98"
SIGNATURE = "5b448cf3f8132979faf80b607f7eb13ab6ffd328ea53029c1bc408c255ece3ce"
FLOW = "20261224T024435_ce84f4cc"
BATCH = "timee_high703_low703_dual_kalman_cpu2_v1"
TOL = 1e-10
STAGES = ("P", "QA", "QC", "RA", "RC", "ZA", "ZC")
ARMS = [w+"."+n+".ZC" for w in POLICIES for n in ("2", "3")]
LAYERS = {
    "half": ["低半", "高半"], "class": ["C0", "C1"],
    "zero": ["R2 未触发", "R2 触发"], "floor": ["均未抬升", "仅三抬升", "仅二抬升", "均抬升"],
    "truth": ["真零", "漏观有量", "观测正"],
    "cross": [c+" · "+t for c in ("C0", "C1") for t in ("真零", "漏观有量", "观测正")],
}
PROTOCOL = dict(parent=SIGNATURE, routing=ROUTING, flow=FLOW, train=TRAIN, dates=DATES,
    sampling=SEEDS, model_seed=42, schedule_seed=42, train_sampling=42, slots=[11,287],
    states=STATES, dtype="float64", stages=STAGES, arms=ARMS, tol=TOL, replay=SOURCE_TOL,
    layers=LAYERS, low="cls<2, EQ=0.5 or Flow12 fits[f].I.L.full.t on all four final states",
    high="parent EQ or FIX on S, both arms", prior="H + K*(X-(1-c)*H), first two channels",
    steps="P, sync lambda*(prior-P) I or mean I/O, R2 zero observed low I only, X4 lift",
    attribution="QC difference: I term first, then O term. Floor flags from matching R (C for P).",
    score="MAE2-MAE3, draws within day, days within frequency, frequencies equal",
    ties="abs <= 1e-10, retain strict counts. First frequency/seed/date/slot/road on tied extrema.")
