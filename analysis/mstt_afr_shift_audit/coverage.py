"""Enumerate planned scoring cells independently of the observed result tables."""
import numpy as np
import pandas as pd

from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read
from .design import DATES, FREQ, PLAN, SEEDS, SIZE, TARGET, W, check, probes, strategies

CONFIG = ["arm", "freq"]
FACTORS = ["split", "fit", "kind", "target", "source", "level", "probe", "family", "scale",
           "count", "post", "metric"]
BLOCK = ["freq", "split", "date", "seed"]
AXES = CONFIG+FACTORS+["date", "seed"]
MODEL = ["arm", *FACTORS[2:]]


def require_rows(frame, bad, label, keys=AXES):
    if bad.any():
        check(False, label, int(bad.sum()), frame.loc[bad, keys].head(5).to_dict("records"))


def schedule(out):
    sources = read(out/"source_manifest.json")
    available = pd.read_csv(out/"availability.csv", keep_default_na=False, dtype={"seed": str})
    available = available[available.split != "train"]
    planned = pd.DataFrame([
        dict(freq=f, split=side, date=d, seed=str(s), fit=fit,
             missing_train=fit == "train_fit" and not sources[f]["train"])
        for f in FREQ for side, main in (("validation", "val_lodo"), ("test", "val_refit"))
        for fit in (main, "train_fit") for d in DATES[side] for s in SEEDS])
    result = planned.merge(available[BLOCK+["projection_missing", "status"]], on=BLOCK, how="outer",
                           validate="many_to_one", indicator=True)
    require_rows(result, (result._merge != "both") | (result.status != "paired"), "availability", BLOCK)
    return result.drop(columns=["_merge", "status"])


def templates(arm):
    specs = list(strategies(arm))
    if arm != "T":
        specs.extend(s for s in strategies("T") if s[0] in ("HML", "groups") and s[1:3] == ("B1", "ridge"))
    for src, level, probe, family, scale, count in specs:
        for kind in (("visible", "transfer") if family != "sqrt" else ("visible",)):
            for post in PLAN["post"]:
                yield (arm, kind, TARGET[src], src, level, probe, family, str(scale), str(count), post, "gain")
    for level, task in probes(arm):
        if task == "direct":
            for post in PLAN["post"]:
                yield (arm, "direct", "ALL", "groups", level, "tree", "continuous", "1.0", "0", post, "gain")
        else:
            yield (arm, "visible", "ALL", "groups", level, "tree", "-", "-", "-", "-", task)
    if arm == "T":
        return
    scores = ["b", "obs", "q", "Dh", "D", "absM", "Da", "Dma"]
    for owner in ("T", arm):
        scores.extend(level if task == "event" else level+"."+task
                      for level, task in probes(owner) if task != "direct")
    for score in scores:
        for budget in ("10%", "25%", "Q4"):
            yield (arm, "ranking", "ALL", "groups", score, "-", "-", "-", "-", "-", "cover"+budget)


def planned_models():
    return pd.DataFrame([row for arm in "TCE" for row in templates(arm)], columns=MODEL)


def complete(out, observed):
    models = planned_models()
    plan = schedule(out).merge(models, how="cross")
    plan["missing_projection"] = (plan.post == "conservation") & (plan.projection_missing != "")
    require_rows(observed, observed.duplicated(AXES), "duplicate result")
    rows = plan.merge(observed, on=AXES, how="outer", indicator=True, validate="one_to_one")
    require_rows(rows, rows._merge == "right_only", "unplanned result")
    absent = rows.missing_train | rows.missing_projection
    require_rows(rows, (rows._merge == "left_only") != absent, "required cell missing or unavailable cell scored")
    expected = np.where(rows.target == "H", 422*W, SIZE)
    require_rows(rows, ~absent & (rows.n != expected), "physical denominator", AXES+["n"])
    rows["n"] = expected
    rows["zero_denominator"] = ~absent & rows.effect.isna()
    require_rows(rows, rows.zero_denominator & (rows.kind != "ranking"), "missing estimate")
    require_rows(rows, rows.effect.notna() & ~np.isfinite(rows.effect), "nonfinite estimate")
    return rows.drop(columns=["_merge", "projection_missing"])


REASONS = ["missing_train", "missing_projection", "zero_denominator"]
LABELS = ["train_timee_unavailable", "projection_missing", "zero_denominator"]


def reasons(rows):
    reason = pd.Series("", index=rows.index, dtype=object)
    for flag, label in zip(REASONS, LABELS, strict=True):
        reason = reason + np.where(rows[flag], label+"|", "")
    return reason.str.rstrip("|")


def q4(out, budgets):
    """Raw D and b share one physical budget. Never pool fitted validation scores."""
    sched = schedule(out)
    keys = ["arm", "freq", "split", "fit", "scope", "date", "seed"]
    daily = sched[BLOCK+["fit", "missing_train"]].assign(scope="daily")
    side = daily.assign(scope="side", date="-", seed="-").drop_duplicates()
    plan = pd.concat([daily, side], ignore_index=True).merge(pd.DataFrame({"arm": list("CE")}), how="cross")
    subset = budgets[(budgets.budget == "Q4") & budgets.scope.isin(["daily", "side"])].copy()
    subset["seed"] = subset.seed.astype("Int64").astype("string").fillna("-")
    subset["date"] = subset.date.fillna("-")
    for score in ("D", "b"):
        values = subset[subset.score == score][keys+["selected", "cover", "n"]]
        plan = plan.merge(values.rename(columns={k: score+"_"+k for k in ("selected", "cover", "n")}),
                          on=keys, how="outer", indicator=True, validate="one_to_one")
        require_rows(plan, (plan._merge == "right_only") | ((plan._merge == "left_only") != plan.missing_train),
                     "Q4 "+score, keys)
        plan = plan.drop(columns="_merge")
    n = np.where(plan.scope == "side", plan.split.map({s: len(d)*len(SEEDS) for s, d in DATES.items()}), 1)*SIZE
    require_rows(plan, ~plan.missing_train & ((plan.D_selected != plan.b_selected) |
                 (plan.D_n != n) | (plan.b_n != n)), "Q4 budget mismatch", keys)
    totals = plan[plan.scope == "daily"].groupby(keys[:4]).D_selected.sum(min_count=1)
    whole = plan[plan.scope == "side"].set_index(keys[:4]).D_selected
    check(totals.sort_index().equals(whole.sort_index()), "Q4 daily/side counts", totals, whole)
    plan["effect"] = 100*(plan.D_cover-plan.b_cover)
    plan["reason"] = np.select([plan.missing_train, plan.effect.isna()], [LABELS[0], LABELS[2]], default="")
    dims = ["split", "fit", "scope"]
    parts = []
    for arm in ("C", "E", "CE"):
        group = plan[plan.arm.isin(list(arm))].groupby(dims, as_index=False)
        rows = group.agg(effect=("effect", "mean"), cells=("effect", "size"), support=("effect", "count"),
                         D_selected=("D_selected", "sum"), b_selected=("b_selected", "sum"),
                         reason=("reason", lambda x: "|".join(sorted(set(x)-{""}))))
        rows.loc[rows.support != rows.cells, ["effect", "D_selected", "b_selected"]] = np.nan
        parts.append(rows.assign(arm=arm, aggregation="macro"))
    macro = pd.concat(parts, ignore_index=True)
    macro["fraction"] = macro.support/macro.cells
    pd.concat([plan.assign(aggregation="cell"), macro], ignore_index=True).assign(
        unit="percentage_points").to_csv(out/"q4_coverage.csv", index=False)
    return macro
