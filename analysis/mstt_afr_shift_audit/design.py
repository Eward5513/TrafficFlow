"""Immutable design. Names here also drive coverage checks and reporting."""
from pathlib import Path

from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function import design as old
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    FREQ, SEEDS, VAL, TEST, CHANNELS, N, W, SIZE, require)

HERE = Path(__file__).resolve().parent
BATCH = "timee_afr_shift_cpu2"
BASE = "537d90388a5cd41a94215cf7b78d8716659db0e6"
LOO = HERE.parent/"mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2"
GEOMETRY = (HERE.parent/"mstt_auto_functional_routing/report/cpu2/timee_afr_conditional_tendency_cpu2"
            /"6e36dd6ae4f9424dbe2f1e9d5e1773c4/geometry.csv")
RUNS = dict(zip(FREQ, ("20261208T170949_d053eed0_e", "20261208T170949_cb11c8bc_e",
                       "20261208T170949_925ad5a3_e", "20261208T170949_c53c3cc0_e"), strict=True))
EXPERIMENT = "state_aux_gate_tod8_jointhour8_projected_all"
TRAIN = [f"2023_04_{i:02}" for i in range(1, 22) if i != 9]
DATES = dict(train=TRAIN, validation=VAL, test=TEST)
FOLDS = {day: dict(fit=[d for d in VAL if d != day], score=[day], method="val_lodo") for day in VAL}
FOLDS.update(refit=dict(fit=VAL, score=TEST, method="val_refit"),
             train=dict(fit=TRAIN, score=VAL+TEST, method="train_fit"))
MID_ROADS = "MID_ROADS"
GROUPS = ("L", MID_ROADS, "H")
SOURCES = {"H": ["H"], "HM": ["H", MID_ROADS], "HL": ["H", "L"], "HML": list(GROUPS),
           "onlyM": [MID_ROADS], "onlyL": ["L"], "pooled": ["ALL"], "groups": list(GROUPS)}
TARGET = {k: "ALL" if k in ("groups", "pooled") else "H" for k in SOURCES}
BASIC = ("B0", "B1")
EXTRA = {"M": ["M", "Mh", "Ma"], "W": ["D", "Dh", "Dd", "Dr", "Da"],
         "MW": ["M", "Mh", "Ma", "D", "Dh", "Dd", "Dr", "Da", "Dma"],
         "Mraw": ["M"], "Wraw": ["D"], "Mhist": ["Mh"], "Whist": ["Dh"],
         "MWhist": ["Mh", "Dh"], "MhW": ["Mh", "D", "Dh", "Dd", "Dr", "Da"],
         "MWh": ["M", "Mh", "Ma", "Dh"], "Ma": ["Ma"], "Wa": ["Da"],
         "MWraw": ["M", "D"], "M_Da": ["M", "Mh", "Ma", "Dma"]}
LEVELS = (*BASIC, *EXTRA)
CLOCK = ("sin", "cos", "hour", "rest")
BASE_COLUMNS = ("decile", "mean", "hour_mean", "b")
SWAP = {s: SEEDS[i-1] for i, s in enumerate(SEEDS)}
CURRENT = (*old.OBS, "relative", "numerator", "denominator", "zero_support")
STEP = tuple(f"{k}{i}" for i in range(12) for k in ("sum", "speed", "missing", "zeros"))
TREE = dict(max_iter=40, learning_rate=.1, max_depth=4, max_leaf_nodes=15, min_samples_leaf=500,
            l2_regularization=1., max_bins=128, early_stopping=False, random_state=42)
SMALL = dict(TREE, max_depth=3, max_leaf_nodes=7, min_samples_leaf=50, max_bins=255)
FAMILIES = ("sqrt", "history", "current", "endpoints")
LAM = (.25, 1.)
Q = .6744897501960817
CONTRASTS = (("HM", "H"), ("HM", "HL"), ("B1", "B0"), ("M", "B1"), ("W", "B1"),
             ("MW", "M"), ("MW", "B1"), ("MW", "MWh"), ("W", "Whist"), ("M", "Mhist"),
             ("MW", "MWraw"), ("M_Da", "M"), ("current", "sqrt"), ("current", "history"),
             ("endpoints", "current"), ("groups", "pooled"))
TABLES = """replay_qc pairing_qc availability summary paired_effects by_date_seed by_decile drop_day
direction donor_controls action_cost candidate_comparison physical_qc risk reliability_bins equal_budget
width_strata seed_pairs date_pairs resources q4_coverage""".split()


def strategies(arm):
    for src in SOURCES:
        for level in LEVELS:
            full = src in ("HM", "HML", "groups")
            # The common square-root model is fitted once and reused for C and E.
            if (level in BASIC) == (arm == "T") and (full or level in (*BASIC, "M", "W", "MW")):
                for probe in ("ridge", "tree"):
                    if probe == "tree" and level not in (*BASIC, "M", "W", "MW"):
                        continue
                    for scale in LAM:
                        yield src, level, probe, "sqrt", scale, 3
                        if src == "HM" and level in ("M", "W", "MW"):
                            yield src, level+"@H", probe, "sqrt", scale, 3
        if arm != "T" and src in ("HML", "groups"):
            for level in ("B1", "MW"):
                for scale in LAM:
                    for family in FAMILIES:
                        for count in (3, 4):
                            if family != "sqrt" or count == 4:
                                yield src, level, "ridge", family, scale, count


def probes(arm):
    for level in BASIC if arm == "T" else EXTRA:
        yield level, "event"
        if level in ("B1", "M", "MW"):
            yield level, "mean"
            yield level, "median"
        if level in ("B1", "MW"):
            yield level, "direct"


def removed(days):
    result = [[d] for d in days]
    if list(days) == TEST:
        result += [TEST[:2], TEST[2:]]
    return result


PLAN = dict(protocol="afr_shift_v2", batch=BATCH, implementation_parent=BASE, v5=[old.BASE, old.GEN],
            objects=[a+"_"+f for a in "TCE" for f in FREQ], runs=RUNS, experiment=EXPERIMENT,
            dates=DATES, folds=FOLDS, seeds=SEEDS, training_seed=42, model_seed=42, schedule_seed=42,
            axes=["freq", "split", "seed", "date", "slot", "road_id", "arm"], channels=CHANNELS,
            slots=[11, 287], rows=SIZE, group_counts=[421, 563, 422], sources=SOURCES, targets=TARGET,
            columns=dict(clock=CLOCK, base=BASE_COLUMNS, current=CURRENT, sequence=STEP, experts=EXTRA,
                         conditional=(*BASE_COLUMNS, *CLOCK, *CURRENT),
                         summaries=["mean", "p25", "p50", "p75", "p90"], differences="pairwise relative"),
            swap_seed=SWAP,
            controls=["10 halves 42:51", "previous", "swap_seed", "same type other date", "constant",
                      "forced obs>.10*b", "MID_ROADS,L,D1-7 to H", "H to MID_ROADS", "D1-9 to D10",
                      "BFS 176 exclude closed neighborhood", "wrong day M,W,MW", "frozen sqrt transfer"],
            strategies={a: list(strategies(a)) for a in "TCE"}, probes={a: list(probes(a)) for a in "TCE"},
            action_order=["keep", "low", "high", "mid"], scales=LAM, q=Q, families=FAMILIES,
            objective="first argmax predicted mean G (keep=0)", ridge=.01, tree=TREE, window_tree=SMALL,
            losses=dict(event="log_loss", mean="squared_error", median="absolute_error", direct="absolute_error"),
            sample="lowest BLAKE2b64 big endian 42|date|slot|road_id", cap=25000, draw_weight="1/S",
            priors=dict(k=50, days=2, points=20, hierarchy="global/group/road/hour/rest"),
            event=5, reliability=10, budgets=[.1, .25, "Q4"], tolerance=[.5, 1.], reference=.1,
            edges="train nonzero D quartiles, fold b deciles, LODO matched training b only, right closed", obs=[0, 2],
            post=["raw", "lower", "conservation"], contrasts=CONTRASTS, tables=TABLES,
            extra_contrasts=["B1-keep", "MW-keep", "MW-MW@H", "M-M@H", "W-W@H", "D-b", "Da-b",
                             "MW.mean-M.mean", "MW.median-M.median"],
            calibration_edges=[.5, 1, 2, 3, 5], high_influence="remove top 5 H contributors after scoring",
            dropping={s: removed(d) for s, d in DATES.items() if s != "train"},
            macro="draws/date, dates/config, equal frequencies within arm, then equal arms. T once",
            stable="positive validation and test, >=3 favorable test frequencies, positive all single deletions",
            accuracy=dict(fp64=1e-8, fp32_loss=1e-5, loo=2e-5, projection=2e-4))


def check(ok, *info):
    require(ok, info)
