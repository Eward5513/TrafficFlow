"""Check complete matrices before sealing a shard. NA by design still requires a row."""
import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import require
from .design import ALIGN, DIRECTIONS, FOLD_LAYERS, LAYERS, MAIN, PLAN


def matrix(rows, fields, expected):
    keys = [tuple(row[k] for k in fields) for row in rows]
    found = set(keys)
    require(len(keys) == len(found) and found == expected,
            (fields, len(keys), len(found), list(expected-found)[:3], list(found-expected)[:3]))


def policies(method, direction):
    if method.startswith("raw."):
        return ("original",) if direction == "id" else ()
    return ("vote",) if method.startswith(("map.", "cal.")) else ("vote", "cost")


def score(p, tables):
    methods = PLAN["scores"][p.key]
    primary, active = set(), set()
    train = p.split == "train"
    for side in DIRECTIONS:
        for fit in (["train", "sensitivity50"] if train else ["train", "sensitivity50", "lodo"]):
            layers = FOLD_LAYERS if fit == "lodo" else LAYERS
            for layer in ("RTO", "RPTO", "RTO_ORDER", "FULL"):
                if layer in layers:
                    active.add((side, fit, layer, LAYERS[layer][0]))
                    if layer == "FULL":
                        active.add((side, fit, layer, "RTO_ORDER"))
            if fit != "sensitivity50":
                primary.update((side, fit, layer) for layer in MAIN if fit == "train" or layer in layers)
        for m in methods:
            primary.add((side, "train", "raw."+m))
            if not train:
                primary.add((side, "lodo", "cal."+m))
                for parent in ["G", "R", "RT"]+(["RT_ORDER"] if side == "hi" else []):
                    active.add((side, "lodo", parent+"."+m, parent))
                    if parent.startswith("RT"):
                        primary.add((side, "lodo", parent+"."+m))
    dims = ("direction", "fit", "method")
    strict = int(p.strict.sum())
    prob = [r for r in tables["probability_metrics"] if r["direction"] in DIRECTIONS]
    require(all(r["n"] == strict for r in prob), "strict denominator")
    matrix([r for r in tables["non_near"] if r["scope"] == "pooled"], dims, primary)
    for name in ("activation", "activation_gain"):
        rows = [r for r in tables[name] if r["scope"] == "pooled"]
        expected = {(*key, k) for key in active for k in ("p", "d")}
        fields = (*dims, "baseline", "kind")
        if name == "activation_gain":
            fields = (*fields, "metric")
            expected = {(*key, m) for key in expected
                        for m in (["BS", "LL", "MAE"] if key[-1] == "p" else ["MAE"])}
        matrix(rows, fields, expected)
        for r in rows:
            require(r["n"] == (strict if r.get("metric") in ("BS", "LL") else p.n), "activation n")
    decisions = [r for r in tables["decision_cost"] if r["scope"] == "pooled"]
    require(all(r["n"] == p.n for r in decisions), "full action coverage")
    actions = [r for r in decisions if r["policy"] in ("vote", "cost", "original")]
    matrix(actions, (*dims, "policy", "baseline"),
           {(r["direction"], r["fit"], r["method"], policy, baseline)
            for r in prob for baseline in PLAN["defaults"]
            for policy in policies(r["method"], r["direction"])})
    by_method = {(r["direction"], r["fit"], r["method"]): r for r in prob}
    effect = {(r["direction"], r["fit"], r["method"], r["baseline"], r["metric"]): r
              for r in tables["probability_gain"] if r["scope"] == "pooled"}
    for row in tables["activation_gain"]:
        if row["scope"] != "pooled" or row["metric"] == "MAE":
            continue
        k = tuple(row[field] for field in dims)
        ref = effect[(*k, row["baseline"], row["metric"])]
        require(row["n"] == ref["n"] and np.isclose(row["numerator"], ref["numerator"],
                atol=1e-8, rtol=1e-8), "full vs activated accounting")
    for row in tables.get("calibration_gain", []):
        if row["date"]:
            continue
        d, m = row["direction"], row["method"]
        field = row["metric"].lower()+"_sum"
        for fit, name, column in (("train", "raw."+m[4:], "raw_sum"),
                                  ("lodo", m, "calibrated_sum"), ("lodo", "RT", "rt_sum")):
            reference = by_method[d, fit, name]
            require(row["n"] == reference["n"] and np.isclose(row[column], reference[field],
                    atol=1e-8, rtol=1e-8), "calibration loss denominator")
    files = {r["file"] for r in tables["replay_qc"]}
    require(files == {"conditional", "classifier_metrics", "metrics_by_day_seed"} |
            (set() if train else {"paired_by_seed"}), "277/266 replay")
    if train:
        return
    for scope in ("road", "cross_date"):
        matrix([r for r in tables["within_road"] if r["scope"] == scope], dims, primary)
    aligned = {key for key in primary if key[-1] in ALIGN or key[-1].startswith("raw.")}
    for axis, group in (("date", "all"), ("hour", "01-23")):
        matrix([r for r in tables["alignment_controls"] if r["axis"] == axis and r["group"] == group],
               dims, aligned)
    for name in ("within_road", "alignment_controls"):
        for row in tables[name]:
            restricted = p.split == "validation" and row["fit"] == "lodo"
            prohibited = restricted and (row.get("scope") in ("pair", "cross_date") or row.get("axis") == "date")
            require(restricted == (row["comparison_scope"] == "within_holdout") and
                    prohibited == (row.get("reason") == "cross_fold_not_comparable"), "fold scope")
            if prohibited:
                require(all(row.get(k) is None for k in ("first", "second", "pairs", "weighted",
                                                         "auc", "bs_loss", "shifts")), "forbidden comparison")
    dates = ["", *p.dates.tolist()]
    matrix(tables["calibration_gain"], ("direction", "method", "date", "metric"),
           {(d, "cal."+m, date, metric) for d in DIRECTIONS for m in methods
            for date in dates for metric in ("BS", "LL")})
    require(all(r["n"] == strict for r in tables["calibration_gain"] if not r["date"]), "calibration n")


def cross(tables):
    matrix(tables["cross_split"], ("layer", "direction", "comparison"),
           {(layer, side, comparison) for layer in LAYERS if layer != "G" for side in DIRECTIONS
            for comparison in ("within_parent", "relative_to_train_parent")})
    matrix(tables["matched_summary"], ("side", "direction", "scope", "weighting"),
           {(split, d, scope, mode) for split in ("train", "validation", "test") for d in DIRECTIONS
            for scope in (["side"] if split == "train" else ["side", "common"])
            for mode in ("equal", "min_train")})
