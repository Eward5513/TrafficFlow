"""Offline linear probes on identity tables (CPU, read-only).

Time probes use contiguous 6-hour blocks of the week for the split, so a held-out block never
neighbours its own training slots at the 5-minute scale. Road probes reuse the NID deep audit's
shared five-fold road split and Ridge(alpha=1). Truth statistics come from the train split only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

BLOCK_SLOTS = 72  # 6 hours
TIME_FOLDS = 7
ALPHA = 1.0
TIME_TARGETS = (
    ("network_mean_inflow", "flow_level", False),
    ("network_inflow_std_across_roads", "flow_level", False),
    ("network_inflow_std_across_dates", "flow_level", False),
    ("day_quantile", "flow_level", False),
    ("growth_per_slot", "flow_trend", False),
    ("rising", "flow_trend", True),
    ("morning_peak", "peak_period", True),
    ("evening_peak", "peak_period", True),
    ("weekend", "weekday_weekend", True),
    ("tod_sin", "time_position", False),
    ("tod_cos", "time_position", False),
    ("dow_mon_to_sun", "time_position", False),
)


def time_target_matrix(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tod = stats["tod"].astype(np.float64)
    angle = 2 * np.pi * tod / 288.0
    out = {name: np.asarray(stats[name], dtype=np.float64) for name, _group, _binary in TIME_TARGETS if name in stats}
    out["tod_sin"] = np.sin(angle)
    out["tod_cos"] = np.cos(angle)
    out["dow_mon_to_sun"] = stats["dow"].astype(np.float64)
    return out


def _groups(rows: np.ndarray) -> np.ndarray:
    return (rows // BLOCK_SLOTS).astype(np.int64)


def blocked_predict(features: np.ndarray, target: np.ndarray, rows: np.ndarray, *, alpha: float = ALPHA, class_labels: np.ndarray | None = None) -> np.ndarray:
    """Out-of-block predictions for `rows`. With `class_labels` the predictor is the class mean of the training fold."""
    x = np.asarray(features, dtype=np.float64)[rows]
    y = np.asarray(target, dtype=np.float64)[rows]
    groups = _groups(rows)
    splits = min(TIME_FOLDS, int(np.unique(groups).size))
    pred = np.full(y.shape, np.nan)
    if splits < 2:
        return pred
    for train, test in GroupKFold(n_splits=splits).split(x, y, groups):
        if class_labels is not None:
            labels = class_labels[rows]
            fallback = float(y[train].mean())
            means = {int(c): float(y[train][labels[train] == c].mean()) for c in np.unique(labels[train])}
            pred[test] = [means.get(int(c), fallback) for c in labels[test]]
            continue
        scaler = StandardScaler().fit(x[train])
        model = Ridge(alpha=alpha).fit(scaler.transform(x[train]), y[train])
        pred[test] = model.predict(scaler.transform(x[test]))
    return pred


def _score(y: np.ndarray, pred: np.ndarray, binary: bool) -> dict[str, float]:
    good = np.isfinite(y) & np.isfinite(pred)
    if good.sum() < 10 or float(np.std(y[good])) == 0.0:
        return {"n": int(good.sum()), "r2": float("nan"), "pearson": float("nan"), "auc": float("nan")}
    out = {
        "n": int(good.sum()),
        "r2": float(r2_score(y[good], pred[good])),
        "pearson": float(np.corrcoef(y[good], pred[good])[0, 1]),
        "auc": float("nan"),
    }
    if binary and np.unique(y[good]).size == 2:
        out["auc"] = float(roc_auc_score(y[good], pred[good]))
    return out


def time_probe_rows(table: np.ndarray, init: np.ndarray, stats: dict[str, np.ndarray], labels_by_k: dict[int, np.ndarray], tag: dict[str, Any]) -> list[dict[str, Any]]:
    targets = time_target_matrix(stats)
    binary = {name: flag for name, _g, flag in TIME_TARGETS}
    family = {name: group for name, group, _f in TIME_TARGETS}
    everything = np.arange(table.shape[0])
    rows: list[dict[str, Any]] = []
    flow = targets["network_mean_inflow"]
    high_by_k2 = None
    if 2 in labels_by_k:
        means = [float(np.nanmean(flow[labels_by_k[2] == c])) for c in range(2)]
        high_by_k2 = int(np.argmax(means))
    scopes = {"all_slots": everything}
    if high_by_k2 is not None:
        scopes["high_flow_class_k2"] = np.flatnonzero(labels_by_k[2] == high_by_k2)
        scopes["low_flow_class_k2"] = np.flatnonzero(labels_by_k[2] != high_by_k2)
    for scope, scope_rows in scopes.items():
        for name, y in targets.items():
            finite = scope_rows[np.isfinite(y[scope_rows])]
            if finite.size < 40:
                continue
            for probe, features, labels in (
                ("ridge_trained_table", table, None),
                ("ridge_init_table", init, None),
                *[(f"class_mean_k{k}", table, labels_by_k[k]) for k in sorted(labels_by_k) if k >= 2 and scope == "all_slots"],
            ):
                pred = blocked_predict(features, y, finite, class_labels=labels)
                score = _score(y[finite], pred, binary.get(name, False))
                rows.append({**tag, "scope": scope, "probe": probe, "target": name, "family": family.get(name, ""), **score})
    return rows


def continuum_stats(table: np.ndarray, labels2: np.ndarray | None, stats: dict[str, np.ndarray] | None) -> dict[str, float | None]:
    """Evidence for continuous versus separated structure in the learned rows."""
    values = np.asarray(table, dtype=np.float64)
    centered = values - values.mean(axis=0)
    _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = centered @ vt[0]
    out: dict[str, float | None] = {}
    if labels2 is not None and np.unique(labels2).size == 2:
        c0 = values[labels2 == 0].mean(axis=0)
        c1 = values[labels2 == 1].mean(axis=0)
        axis = c1 - c0
        norm = float(np.linalg.norm(axis))
        proj = centered @ (axis / max(norm, 1e-12))
        n = proj.size
        skew = float(((proj - proj.mean()) ** 3).mean() / max(proj.std() ** 3, 1e-12))
        kurt = float(((proj - proj.mean()) ** 4).mean() / max(proj.std() ** 4, 1e-12)) - 3.0
        coefficient = (skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        left, right = proj[labels2 == 0], proj[labels2 == 1]
        ashman = float(np.sqrt(2) * abs(left.mean() - right.mean()) / np.sqrt(left.var() + right.var()))
        d0 = np.linalg.norm(values - c0, axis=1)
        d1 = np.linalg.norm(values - c1, axis=1)
        margin = np.abs(d0 - d1) / np.maximum(d0 + d1, 1e-12)
        out.update({
            "k2_bimodality_coefficient": float(coefficient),
            "k2_ashman_d": ashman,
            "k2_boundary_fraction_margin_lt_0p1": float(np.mean(margin < 0.1)),
            "k2_centroid_distance": norm,
        })
    if stats is not None and "network_mean_inflow" in stats and values.shape[0] == 2016:
        flow = np.asarray(stats["network_mean_inflow"], dtype=np.float64)
        good = np.isfinite(flow)
        rank_a = np.argsort(np.argsort(pc1[good]))
        rank_b = np.argsort(np.argsort(flow[good]))
        out["pc1_spearman_with_network_inflow"] = float(abs(np.corrcoef(rank_a, rank_b)[0, 1]))
        generator = np.random.default_rng(0)
        shuffled = values[generator.permutation(values.shape[0])]

        def adjacent(matrix):
            return float(np.mean(np.concatenate([np.linalg.norm(matrix[d * 288 + 1:(d + 1) * 288] - matrix[d * 288:(d + 1) * 288 - 1], axis=1) for d in range(7)])))

        out["adjacent_slot_distance"] = adjacent(values)
        out["adjacent_slot_distance_shuffled"] = adjacent(shuffled)
        out["adjacent_over_shuffled"] = out["adjacent_slot_distance"] / out["adjacent_slot_distance_shuffled"]
        same_tod = []
        for tod in range(288):
            block = values[tod::288]
            same_tod.append(np.mean([np.linalg.norm(block[i] - block[j]) for i in range(7) for j in range(i + 1, 7)]))
        out["same_tod_across_dow_distance"] = float(np.mean(same_tod))
        out["same_tod_over_shuffled_pair"] = float(np.mean(same_tod)) / float(np.mean(np.linalg.norm(values[:-1] - shuffled[:-1], axis=1)))
    out["pc1_explained"] = float(singular[0] ** 2 / np.sum(singular ** 2))
    return out


# ---------------------------------------------------------------- road probes

def road_probe_rows(table: np.ndarray, init: np.ndarray, features: dict[str, np.ndarray], scalars: dict[str, np.ndarray], tag: dict[str, Any]) -> list[dict[str, Any]]:
    from analysis.mstt_nid_deep_audit import cv_probes

    n = table.shape[0]
    folds = cv_probes.fold_indices(n)
    mean = scalars["inflow_mean"]
    scale = np.log1p(mean)
    design = np.column_stack([scale, scale ** 2])
    rows: list[dict[str, Any]] = []
    positive = np.flatnonzero(mean > 0)
    pos_folds = cv_probes.fold_indices(positive.size)
    unavailable = {
        "road_coordinates": "unavailable: r_nodes.csv has junction ids, not coordinates",
        "edge_type": "unavailable: edge_type is empty for every road",
    }
    for name, reason in unavailable.items():
        rows.append({**tag, "target": name, "family": "physical", "transform": "none", "probe": "unavailable", "note": reason})

    def add(target_name, family, y, source_rows=None):
        idx = np.arange(n) if source_rows is None else source_rows
        use_folds = folds if source_rows is None else pos_folds
        y = np.asarray(y, dtype=np.float64)
        finite = np.isfinite(y)
        if not finite.all():
            raise RuntimeError(f"{target_name} has non-finite values")
        for transform in ("raw", "flow_residual", "table_residual"):
            for probe, feats in (("ridge_trained_table", table), ("ridge_init_table", init)):
                x = feats[idx]
                target = y
                if transform == "flow_residual":
                    target = y - _ols_fit(design[idx], y)
                elif transform == "table_residual":
                    x = x - _ols_fit_multi(design[idx], x)
                scores, _pred = cv_probes.regress(x, target, use_folds, kind="ridge")
                rows.append({**tag, "target": target_name, "family": family, "transform": transform, "probe": probe, "n": int(idx.size), **{k: scores[k] for k in ("r2", "pearson", "spearman", "mae")}})

    for name in (
        "inflow_mean", "inflow_std", "inflow_median", "inflow_p90", "zero_inflow_fraction", "inflow_cv",
        "weekend_weekday_ratio", "am_pm_ratio", "peak_to_mean", "peak_slot",
    ):
        values = scalars[name]
        if name in {"inflow_cv", "weekend_weekday_ratio", "am_pm_ratio", "peak_to_mean", "peak_slot"}:
            add(name, "flow_shape", values[positive], positive)
        else:
            add(name, "flow_scale", values)
    for name in ("length", "num_lanes", "speed_mps", "in_degree", "out_degree", "upstream_mean_inflow", "downstream_mean_inflow"):
        add(name, "physical_or_topology", scalars[name])
    # daily curve shape: multi-output ridge on the mean-normalized 24-hour curve and its top PCs
    normalized = np.asarray(features["normalized_24"], dtype=np.float64)[positive]
    for transform in ("raw", "flow_residual", "table_residual"):
        for probe, feats in (("ridge_trained_table", table), ("ridge_init_table", init)):
            x = feats[positive]
            target = normalized
            if transform == "flow_residual":
                target = normalized - _ols_fit_multi(design[positive], normalized)
            elif transform == "table_residual":
                x = x - _ols_fit_multi(design[positive], x)
            scores = cv_probes.regress_multi(x, target, pos_folds)
            rows.append({**tag, "target": "normalized_daily_curve_24", "family": "flow_shape", "transform": transform, "probe": probe, "n": int(positive.size), "r2": scores["r2"], "note": "mean per-hour R2 of the 24 normalized hourly means"})
    curve = np.asarray(features["normalized_288"], dtype=np.float64)[positive]
    centered = curve - curve.mean(axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    for component in range(3):
        add(f"normalized_curve_pc{component + 1}", "flow_shape", centered @ vt[component], positive)
    # classification: scale classes and a shape-only partition
    from sklearn.cluster import KMeans

    shape_labels = np.full(n, -1)
    shape_labels[positive] = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(centered)
    for label_name, labels, label_rows in (
        ("flow_class4", features["road_class_id"].astype(np.int64), np.arange(n)),
        ("flow_decile10", features["flow_decile"].astype(np.int64), np.arange(n)),
        ("shape_cluster4_nonzero_roads", shape_labels[positive], positive),
    ):
        use_folds = folds if label_rows.size == n else pos_folds
        for probe, feats in (("logistic_trained_table", table), ("logistic_init_table", init)):
            scores, _p, _pr = cv_probes.classify(feats[label_rows], labels, use_folds, kind="logistic")
            chance = float(np.max(np.bincount(labels)) / labels.size)
            rows.append({**tag, "target": label_name, "family": "classification", "transform": "raw", "probe": probe, "n": int(label_rows.size),
                         "balanced_accuracy": scores["balanced_accuracy"], "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"],
                         "majority_accuracy": chance, "chance_balanced_accuracy": 1.0 / np.unique(labels).size})
    return rows


def _ols_fit(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(design.shape[0]), design])
    coefficient, *_rest = np.linalg.lstsq(x, y, rcond=None)
    return x @ coefficient


def _ols_fit_multi(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.column_stack([np.ones(design.shape[0]), design])
    coefficient, *_rest = np.linalg.lstsq(x, y, rcond=None)
    return x @ coefficient
