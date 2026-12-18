"""Predeclared information sets, parent graph and immutable historical references."""
from pathlib import Path

from data_root import code_root
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function import design as old
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import KEYS, SIDES
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    NAME, SEEDS, digest, read, require, sha)
from analysis.mstt_auto_functional_routing.oracle_learnability.temporal.design import methods

HERE = Path(__file__).resolve().parent
BATCH = "timee_afr_conditional_tendency_cpu2"
ANCHOR = "be4bd3331d1eef934acdbeab49515cd4529e7a94"
STACK = "bbe31f7750e1498fa79d55a9b532d0e3"
STAGES = ("prepare", "lock", "score", "cross")
EPS = 1e-12


def tasks(stage):
    if stage == "score":
        order = ("test", "validation", "train")
        return [(key, order[(i+j) % 3]) for j in range(3) for i, key in enumerate(KEYS)]
    return [(key, "") for key in KEYS]


def task_id(stage, key, split=""):
    return "/".join(filter(None, (stage, key, split)))


def dependencies(stage, key):
    result = {s: task_id(s, key) for s in STAGES[:min(2, STAGES.index(stage))]}
    if stage == "cross":
        result.update({s: task_id("score", key, s) for s in SIDES})
    return result


EXPECTED = {task_id(s, k, t) for s in STAGES for k, t in tasks(s)}

DIRECTIONS = ("hi", "id")
CLOCK = ("road_p", "road_D", "tod", "hour", "sin_tod", "cos_tod", "rest", "morning", "evening")
PRE = (*CLOCK, *old.OBS)
FEATURES = dict(CLOCK=CLOCK, PRE=PRE, POST=(*PRE, "a", "b", "order", "mid", "width"))
TREE = dict(max_iter=40, learning_rate=.1, max_leaf_nodes=15, max_depth=4,
            min_samples_leaf=500, l2_regularization=1., max_bins=128,
            random_state=42, early_stopping=False)
CATEGORICAL = ("rest", "morning", "evening", "available")
WIDTHS = dict(road=1406, hour=24, rest=2, period=4, observed=3, order=3,
              valid_fraction=5, flow_trend=5, count=5, speed=6, flow_sd=5,
              mid=5, width=5, score=10)
CONTINUOUS = ("valid_fraction", "flow_trend", "count", "speed", "flow_sd", "mid", "width")
# Parent followed by appended components. The radix is invariant across folds.
LAYERS = dict(G=(), R=("G", "road"), T=("G", "hour", "rest"), RH=("R", "hour"),
              RT=("RH", "rest"), RO=("R", "observed"), RTO=("RT", "observed"),
              RP=("R", "period"), RPT=("RP", "rest"), RPTO=("RPT", "observed"),
              valid=("RPT", "valid_fraction"), trend=("RPT", "flow_trend"),
              count=("RPT", "count"), speed=("RPT", "speed"), volatility=("RPT", "flow_sd"),
              ORDER=("G", "order"), CAND=("ORDER", "mid", "width"),
              RTO_ORDER=("RTO", "order"), W=("RTO_ORDER", "width"), M=("RTO_ORDER", "mid"),
              FULL=("M", "width"), RT_ORDER=("RT", "order"))
FOLD_LAYERS = "G R RH RT RTO RP RPT RPTO ORDER CAND RTO_ORDER RT_ORDER".split()
MAIN = "G R RT RTO RPT RPTO ORDER CAND RTO_ORDER FULL CLOCK PRE POST".split()
ALIGN = dict(RTO="RT", RPTO="RPT", CLOCK="RT", PRE="CLOCK", POST="PRE")
OPTIONS = ((20, 50), (50, 200))
PLAN = dict(protocol="afr_conditional_tendency_v2", tasks=sorted(EXPECTED), zero_tolerance=EPS,
            rank="validation LODO within held date only, sum concordance and pairs",
            controls="destination vote, daytype mean rotations then target-weighted",
            replication="train support >=20, >=2 days, common children centered separately",
            activation="strict BS/LL, full vote/cost MAE, direct and named ancestors",
            calibration="paired raw-cal and same fold RT", batch=BATCH, branch=old.BRANCH,
            v5=[old.BASE, old.SOURCE, old.GEN], stage2=[ANCHOR, STACK],
            scores={k: [*methods(k), "router"] for k in KEYS}, directions=DIRECTIONS,
            model_seed=42, schedule_seed=42, train_seed=42, evaluation_seeds=SEEDS,
            train_sample_per_day=25000, support_shrink=OPTIONS, min_days=2, widths=WIDTHS,
            tree=TREE, categorical=CATEGORICAL, features=FEATURES, layers=LAYERS, main=MAIN,
            lodo=FOLD_LAYERS, alignment=ALIGN, bins=CONTINUOUS, pava="physical + 1 Jeffreys per occupied bin",
            adjust="preserve sigmoid probability, nextafter(.5,1) only for positive margin rounded to .5",
            probe_losses=["log_loss", "squared_error"], road_encoding="omit training date, shrink 50 to root",
            legacy="raw p1, hard argmax, strict task, production and strict inflow",
            case="highest paired train support", score_example="T-MAE", main_action="PRE id cost",
            action_review="both splits positive PRE and hour plus date checks, positive omit min vs both, top share < .5",
            scores_control=["G", "R", "RT", "RT_ORDER (hi)"], masks=["strict", "non_near"],
            sign="D=loss0-loss1 or low-high, positive selects 1 or high",
            ties="direct losses, strict excludes exact, vote/cost ties and equal candidates HL to fixed",
            missing="missing speed separate, finite values, unseen or thin -> parent",
            comparisons="G/R/RT and parent, FULL vs RTO_ORDER, PRE vs CLOCK, POST vs PRE",
            defaults=["fixed", "ROAD-COST"], bootstrap="all synchronized date draws, .025/.975",
            folds="train to all, validation leave-day-out and validation to test",
            selection="none", thresholds=[.3, .4, .5, .6, .7], gap=[.75, .90, .99])


def stack():
    return code_root()/"analysis"/NAME/"report/gpu4/timee_afr_expert_feature_regression_stage2_gpu4"/STACK


def inventory():
    v5 = old.inventory()
    plan = read(old.review()/"plan.json")
    require(plan["model_seed"] == plan["schedule_seed"] == plan["train_seed"] == 42
            and plan["scoring_seeds"] == list(SEEDS), "v5 seeds")
    files = {}
    for name in ("artifact_manifest.json", "QC.json", "paired_by_seed.csv"):
        path = stack()/name
        require(old.git("hash-object", str(path)) == old.git("rev-parse", f"{ANCHOR}:{path.relative_to(code_root())}"), path)
        files[name] = sha(path)
    qc = read(stack()/"QC.json")
    require(qc["generation"] == STACK and qc["passed"] and qc["verified"] == 8, "stage2 review")
    return dict(v5=v5, stack=files, plan=digest(PLAN))


def folds(source):
    days = {s: sorted({b["date"] for b in source["layout"] if b["split"] == s})
            for s in ("train", "validation", "test")}
    v = days["validation"]
    result = {"train": dict(fit=days["train"], score=v+days["test"]),
              "refit": dict(fit=v, score=days["test"])}
    for date in v:
        result[date] = dict(fit=[d for d in v if d != date], score=[date])
    require(len(result) == 6 and all(not set(r["fit"]).intersection(r["score"]) for r in result.values()), days)
    return result
