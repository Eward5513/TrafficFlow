"""Static TOD, DOW, and Adaptive-interaction audit.

Each checkpoint is one spawned worker. A failed checkpoint writes ``error.json``
and does not delete fragments that already finished. Clustering, scalers, and
PCA see only the training side of each probe fold.
"""

from __future__ import annotations

import traceback
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    r2_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from analysis.mstt_adaptive_embedding_deep_audit.decomposition import decomposition_report
from analysis.mstt_nid_deep_audit.cv_probes import classify, fold_indices, regress
from analysis.mstt_spatiotemporal_representation_audit.calendar_features import (
    block_folds,
    build_calendar,
    phase_labels,
    road_targets,
    sincos_time,
    tod_targets,
)
from analysis.mstt_spatiotemporal_representation_audit.common import (
    CLUSTER_SEEDS,
    OTHER_ROAD_K,
    OTHER_ROAD_REPS,
    OUT,
    PRIMARY_ROAD_REPS,
    ROAD_K,
    TOD_K,
    cache_dir,
    checkpoint_files,
    clock_time,
    ensure_cpu_environment,
    fragment_dir,
    inventory,
    is_primary,
    json_ready,
    load_tables,
    model_key,
    read_csv,
    write_csv,
    write_json,
)
from analysis.mstt_spatiotemporal_representation_audit.spectrum import (
    center_columns,
    distance_correlation,
    knn_jaccard,
    linear_cka,
    local_reconstruction,
    orthogonal_procrustes,
    relative_reconstruction,
    self_check as spectrum_self_check,
    standardize_columns,
    svd_metrics,
)

WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
LAGS = ((1, 5), (2, 10), (3, 15), (6, 30), (12, 60), (24, 120), (72, 360), (144, 720))
TUCKER_RANKS = ((2, 8, 4), (4, 16, 8), (6, 32, 16), (8, 64, 16), (12, 128, 32))
PCA_RANKS = (1, 2, 4, 6, 8, 12, 16)
ROAD_PROBE_TARGETS = (
    "inflow_mean",
    "inflow_std",
    "inflow_cv",
    "zero_inflow_fraction",
    "am_pm_ratio",
    "peak_to_mean",
    "weekend_weekday_ratio",
    "autocorr_1slot",
    "autocorr_1h",
    "autocorr_3h",
    "change_speed",
    "upstream_profile_corr",
    "length",
    "num_lanes",
    "in_degree",
    "out_degree",
)


def self_check() -> None:
    spectrum_self_check()
    folds = block_folds()
    covered = np.concatenate([test for _train, test in folds])
    if sorted(int(item) for item in covered) != list(range(288)):
        raise RuntimeError("block folds do not cover 288 TOD slots")
    banned = set(int(item) for item in folds[0][1])
    for slot in range(-6, 6):
        banned.add(slot % 288)
    if set(int(item) for item in folds[0][0]) & banned:
        raise RuntimeError("purged TOD slots leaked into the training block")
    table = np.random.default_rng(0).normal(size=(12, 8, 4))
    report = decomposition_report(table)
    if float(report["max_abs_reconstruction"]) > 1e-8:
        raise RuntimeError("ANOVA reconstruction is not exact")
    tensor = np.zeros((2, 3, 4))
    tensor[0, 0, 0] = 1.0
    tensor[1, 0, 0] = 1.0
    gram = np.einsum("tnd,snd->nts", tensor, tensor)
    if gram.shape != (3, 2, 2) or abs(float(gram[0, 0, 1]) - 1.0) > 1e-8:
        raise RuntimeError("interaction Gram layout is not [road, tau, tau]")


def _scores(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    if truth.size < 2 or float(np.std(truth)) == 0.0 or not np.isfinite(pred).all():
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "pearson": float("nan"), "spearman": float("nan")}
    return {
        "mae": float(np.mean(np.abs(truth - pred))),
        "rmse": float(np.sqrt(np.mean(np.square(truth - pred)))),
        "r2": float(r2_score(truth, pred)),
        "pearson": float(np.corrcoef(truth, pred)[0, 1]),
        "spearman": float(np.corrcoef(np.argsort(np.argsort(truth)), np.argsort(np.argsort(pred)))[0, 1]),
    }


def _project_out(matrix: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    values = center_columns(matrix)
    direction = np.asarray(covariate, dtype=np.float64).reshape(-1)
    direction = direction - direction.mean()
    denom = float(np.dot(direction, direction))
    if denom <= 0.0:
        return values
    coefficient = (direction @ values) / denom
    return values - np.outer(direction, coefficient)


def _l2_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _nanmean(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).any():
        return float("nan")
    return float(np.nanmean(array))


def _nanstd(values: list[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(finite.std())


def _eta(labels: np.ndarray, values: np.ndarray) -> float:
    target = np.asarray(values, dtype=np.float64).reshape(-1)
    mean = float(target.mean())
    total = float(np.sum(np.square(target - mean)))
    if total <= 0.0:
        return float("nan")
    between = 0.0
    for label in np.unique(labels):
        mask = labels == label
        between += float(mask.sum()) * (float(target[mask].mean()) - mean) ** 2
    return between / total


def _cluster_once(matrix: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=int(k), n_init=10, random_state=int(seed)).fit_predict(matrix)


def _safe_silhouette(matrix: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    counts = np.bincount(labels)
    if counts.size < 2 or int(counts.min()) < 2:
        return float("nan"), float("nan"), float("nan")
    return (
        float(silhouette_score(matrix, labels)),
        float(davies_bouldin_score(matrix, labels)),
        float(calinski_harabasz_score(matrix, labels)),
    )


def _intervals(labels: np.ndarray) -> list[tuple[int, int, int]]:
    parts = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            parts.append((int(labels[start]), start, index - 1))
            start = index
    return parts


def _spectrum_rows(base: dict[str, Any], name: str, matrix: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    ranks = tuple(rank for rank in PCA_RANKS if rank <= matrix.shape[1])
    variants = {
        "raw": np.asarray(matrix, dtype=np.float64),
        "centered": center_columns(matrix),
        "column_standardized": standardize_columns(matrix),
    }
    for transform, values in variants.items():
        metrics = svd_metrics(values)
        metrics.update(relative_reconstruction(matrix, ranks))
        corr = np.corrcoef(values.T)
        if corr.ndim == 2 and corr.shape[0] > 1:
            off = corr[~np.eye(corr.shape[0], dtype=bool)]
            max_corr = float(np.nanmax(np.abs(off)))
        else:
            max_corr = float("nan")
        rows.append({
            **base,
            "table": name,
            "transform": transform,
            "max_abs_column_correlation": max_corr,
            "mean_row_norm": float(np.linalg.norm(values, axis=1).mean()),
            "std_row_norm": float(np.linalg.norm(values, axis=1).std()),
            **metrics,
        })
    return rows


def _temporal_row(base: dict[str, Any], tod: np.ndarray) -> dict[str, Any]:
    values = np.asarray(tod, dtype=np.float64)
    difference = values - np.roll(values, 1, axis=0)
    adjacent = np.linalg.norm(difference, axis=1)
    norms = np.linalg.norm(values, axis=1)
    rolled = np.roll(values, 1, axis=0)
    cosine_distance = 1.0 - np.sum(values * rolled, axis=1) / np.maximum(norms * np.roll(norms, 1), 1e-12)
    centered = center_columns(values)
    _left, singular, right = np.linalg.svd(centered, full_matrices=False)
    component = centered @ right[0]
    spectrum = np.abs(np.fft.rfft(component)) ** 2
    spectrum[0] = 0.0
    peak = int(np.argmax(spectrum)) if spectrum.sum() else 0
    power = float(spectrum.sum()) or 1.0
    linear_jump = np.linalg.norm(np.diff(values, axis=0), axis=1)
    threshold = float(np.quantile(linear_jump, 0.90))
    later_slot = np.arange(1, values.shape[0])
    large = linear_jump >= threshold
    peak_hours = {6, 7, 8, 9, 16, 17, 18, 19}
    large_peak = np.mean([int((slot // 12) in peak_hours) for slot in later_slot[large]]) if large.any() else float("nan")
    rng = np.random.default_rng(42)
    shuffled = []
    real_linear = float(linear_jump.mean())
    for _ in range(20):
        order = rng.permutation(values.shape[0])
        shuffled.append(float(np.linalg.norm(np.diff(values[order], axis=0), axis=1).mean()))
    local4 = local_reconstruction(values, min(4, values.shape[1]))
    row = {
        **base,
        "adjacent_euclidean_mean": float(adjacent.mean()),
        "adjacent_cosine_distance_mean": float(cosine_distance.mean()),
        "midnight_wrap_euclidean": float(adjacent[0]),
        "open_chain_euclidean_mean": real_linear,
        "shuffle_adjacent_euclidean_mean": float(np.mean(shuffled)),
        "smoothness_ratio_vs_shuffle": real_linear / float(np.mean(shuffled)),
        "pca1_period_steps": float(values.shape[0] / peak) if peak else float("nan"),
        "pca1_period_minutes": float(values.shape[0] * 5 / peak) if peak else float("nan"),
        "pca1_power_fraction_24h": float(spectrum[1] / power) if spectrum.size > 1 else float("nan"),
        "pca1_power_fraction_12h": float(spectrum[2] / power) if spectrum.size > 2 else float("nan"),
        "large_jump_fraction_in_peak_hours": float(large_peak),
        "peak_hour_base_rate": 8.0 / 24.0,
        "max_jump_later_slot": int(later_slot[int(np.argmax(linear_jump))]),
        "max_jump_clock": clock_time(int(later_slot[int(np.argmax(linear_jump))])),
        "pca4_local_error_mean": float(local4.mean()),
        "pca4_local_error_max_slot": int(np.argmax(local4)),
        "pca1_effective_rank_context": float(singular.size),
    }
    for lag, minutes in LAGS:
        shifted = np.roll(values, -lag, axis=0)
        row[f"lag_{minutes}min_euclidean"] = float(np.linalg.norm(values - shifted, axis=1).mean())
        row[f"lag_{minutes}min_cosine"] = float(
            np.mean(np.sum(values * shifted, axis=1) / np.maximum(norms * np.linalg.norm(shifted, axis=1), 1e-12))
        )
    return row


def _fit_blocks(
    blocks: list[np.ndarray],
    ranks: list[int | None],
    target: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    kind: str,
) -> np.ndarray:
    prediction = np.full(target.shape[0], np.nan)
    for train, test in folds:
        pieces_train = []
        pieces_test = []
        for block, rank in zip(blocks, ranks):
            scaler = StandardScaler()
            trained = scaler.fit_transform(block[train])
            held = scaler.transform(block[test])
            if rank is not None:
                width = min(int(rank), trained.shape[0] - 1, trained.shape[1])
                if width >= 1:
                    pca = PCA(n_components=width, random_state=42)
                    trained = pca.fit_transform(trained)
                    held = pca.transform(held)
            pieces_train.append(trained)
            pieces_test.append(held)
        x_train = np.concatenate(pieces_train, axis=1)
        x_test = np.concatenate(pieces_test, axis=1)
        if kind == "ridge":
            model = Ridge(alpha=1.0)
            model.fit(x_train, target[train])
            prediction[test] = model.predict(x_test)
        else:
            labels = target[train]
            if np.unique(labels).size < 2:
                prediction[test] = float(labels[0])
                continue
            model = LogisticRegression(max_iter=250)
            model.fit(x_train, labels.astype(np.int64))
            prediction[test] = model.predict(x_test).astype(np.float64)
    return prediction


def _tod_probes(base: dict[str, Any], tod: np.ndarray, targets: dict[str, np.ndarray], phase: np.ndarray) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    permutation = rng.permutation(tod.shape[0])
    features = {
        "tod": tod,
        "random_embedding": rng.normal(size=tod.shape),
        "shuffled_tod": tod[permutation],
        "sincos8": sincos_time(tod.shape[0], 4),
    }
    folds = {"random5": fold_indices(tod.shape[0]), "block5_purge30min": block_folds(tod.shape[0], 5, 6)}
    rows = []
    for feature_name, matrix in features.items():
        for cv_name, split in folds.items():
            for target_name, target in targets.items():
                scores, _pred = regress(matrix, target, split, kind="ridge")
                rows.append({
                    **base,
                    "feature_set": feature_name,
                    "cv": cv_name,
                    "target": target_name,
                    "task": "regression",
                    "label_source": "full_train_labels",
                    **scores,
                })
            if feature_name == "tod":
                for target_name in ("net_inflow", "delta_inflow", "trend_30min"):
                    scores, _pred = regress(matrix, targets[target_name], split, kind="ols")
                    rows.append({
                        **base,
                        "feature_set": "tod_ols",
                        "cv": cv_name,
                        "target": target_name,
                        "task": "regression",
                        "label_source": "full_train_labels",
                        **scores,
                    })
                mean_scores, _pred = regress(matrix, targets["net_inflow"], split, kind="mean")
                rows.append({
                    **base,
                    "feature_set": "train_mean",
                    "cv": cv_name,
                    "target": "net_inflow",
                    "task": "regression",
                    "label_source": "full_train_labels",
                    **mean_scores,
                })
            class_scores, _pred, _proba = classify(matrix, phase, split, kind="logistic")
            rows.append({
                **base,
                "feature_set": feature_name,
                "cv": cv_name,
                "target": "phase_tertile",
                "task": "classification",
                "label_source": "full_train_delta_tertile",
                "r2": float("nan"),
                "mae": float("nan"),
                "rmse": float("nan"),
                "pearson": float("nan"),
                "spearman": float("nan"),
                "accuracy": class_scores["accuracy"],
                "balanced_accuracy": class_scores["balanced_accuracy"],
                "macro_f1": class_scores["macro_f1"],
            })
    return rows


def _tod_clusters(
    base: dict[str, Any],
    tod: np.ndarray,
    targets: dict[str, np.ndarray],
    *,
    keep_assignments: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    raw = np.asarray(tod, dtype=np.float64)
    representations = {
        "raw": raw,
        "centered": center_columns(raw),
        "l2": _l2_rows(raw),
        "inflow_residual": _project_out(raw, targets["net_inflow"]),
        "random_covariate_residual": _project_out(raw, np.random.default_rng(42).normal(size=raw.shape[0])),
    }
    metrics = []
    assignments = []
    intervals = []
    saved = {}
    for name, matrix in representations.items():
        for k in TOD_K:
            runs = [_cluster_once(matrix, k, seed) for seed in CLUSTER_SEEDS]
            reference = runs[0]
            silhouettes = []
            dbis = []
            chis = []
            for labels in runs:
                silhouette, dbi, chi = _safe_silhouette(matrix, labels)
                silhouettes.append(silhouette)
                dbis.append(dbi)
                chis.append(chi)
            pairwise = [adjusted_rand_score(reference, other) for other in runs[1:]]
            nmis = [normalized_mutual_info_score(reference, other) for other in runs[1:]]
            runs_per_cluster = []
            interval_rows = _intervals(reference)
            for label in np.unique(reference):
                runs_per_cluster.append(sum(item[0] == int(label) for item in interval_rows))
            hier = AgglomerativeClustering(n_clusters=int(k), linkage="ward").fit_predict(matrix)
            metrics.append({
                **base,
                "representation": name,
                "k": int(k),
                "seed_count": len(CLUSTER_SEEDS),
                "silhouette_mean": _nanmean(silhouettes),
                "silhouette_std": _nanstd(silhouettes),
                "davies_bouldin": _nanmean(dbis),
                "calinski_harabasz": _nanmean(chis),
                "ari_across_seeds": float(np.mean(pairwise)),
                "nmi_across_seeds": float(np.mean(nmis)),
                "adjacent_agreement": float(np.mean(reference[:-1] == reference[1:])),
                "linear_switches": int(np.sum(reference[:-1] != reference[1:])),
                "circular_switches": int(np.sum(reference[:-1] != reference[1:])) + int(reference[-1] != reference[0]),
                "size_min": int(np.bincount(reference).min()),
                "size_max": int(np.bincount(reference).max()),
                "mean_cluster_runs": float(np.mean(runs_per_cluster)),
                "max_cluster_runs": int(np.max(runs_per_cluster)),
                "eta_net_inflow": _eta(reference, targets["net_inflow"]),
                "eta_delta_inflow": _eta(reference, targets["delta_inflow"]),
                "eta_abs_delta": _eta(reference, targets["abs_delta_inflow"]),
                "eta_trend_30min": _eta(reference, targets["trend_30min"]),
                "hierarchical_ari": float(adjusted_rand_score(reference, hier)),
                "selection": "fixed_k_not_test_error",
            })
            if keep_assignments or int(k) == 4:
                for slot, label in enumerate(reference):
                    assignments.append({
                        **base,
                        "representation": name,
                        "k": int(k),
                        "tod_index": int(slot),
                        "clock_time": clock_time(slot),
                        "cluster_id": int(label),
                    })
            if keep_assignments or int(k) == 4:
                for label, start, stop in interval_rows:
                    intervals.append({
                        **base,
                        "representation": name,
                        "k": int(k),
                        "cluster_id": label,
                        "start_slot": start,
                        "end_slot": stop,
                        "start_clock": clock_time(start),
                        "end_clock": clock_time(stop),
                        "length": stop - start + 1,
                    })
            if name == "raw" and int(k) == 4:
                saved["label_tod_raw_k4"] = reference.astype(np.int16)
            if name == "inflow_residual" and int(k) == 4:
                saved["label_tod_residual_k4"] = reference.astype(np.int16)
    return metrics, assignments, intervals, saved


def _dow_rows(base: dict[str, Any], dow: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    values = np.asarray(dow, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    unit = values / np.maximum(norms, 1e-12)
    cosine = unit @ unit.T
    euclidean = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
    pairs = []
    for left in range(7):
        for right in range(7):
            pairs.append({
                **base,
                "weekday_i": left,
                "weekday_j": right,
                "weekday_i_name": WEEKDAY_NAMES[left],
                "weekday_j_name": WEEKDAY_NAMES[right],
                "encoding": "Monday=0",
                "cosine": float(cosine[left, right]),
                "euclidean": float(euclidean[left, right]),
                "norm_i": float(norms[left, 0]),
            })

    def mean_upper(indices: list[int], matrix: np.ndarray) -> float:
        chosen = [matrix[a, b] for a, b in combinations(indices, 2)]
        return float(np.mean(chosen)) if chosen else float("nan")

    separations = []
    for weekend in combinations(range(7), 2):
        weekday = [item for item in range(7) if item not in weekend]
        distance = float(np.linalg.norm(values[list(weekend)].mean(axis=0) - values[weekday].mean(axis=0)))
        separations.append((weekend, distance))
    true = next(distance for weekend, distance in separations if weekend == (5, 6))
    rank = 1 + sum(distance > true + 1e-12 for _weekend, distance in separations)
    friday_others = [0, 1, 2, 3]
    monday_others = [1, 2, 3, 4]
    hier = AgglomerativeClustering(n_clusters=2, linkage="average").fit_predict(values)
    summary = {
        **base,
        "encoding": "Monday=0",
        "within_weekday_cosine": mean_upper([0, 1, 2, 3, 4], cosine),
        "within_weekend_cosine": float(cosine[5, 6]),
        "within_weekday_euclidean": mean_upper([0, 1, 2, 3, 4], euclidean),
        "within_weekend_euclidean": float(euclidean[5, 6]),
        "weekend_centroid_euclidean": true,
        "weekend_rank_among_21_pairs": int(rank),
        "pair_count": 21,
        "friday_excess_euclidean": float(np.mean([euclidean[4, item] for item in friday_others]) - mean_upper(friday_others, euclidean)),
        "monday_excess_euclidean": float(np.mean([euclidean[0, item] for item in monday_others]) - mean_upper(monday_others, euclidean)),
        "hier_k2_labels": ",".join(str(int(item)) for item in hier),
        "weekend_same_hier_cluster": bool(hier[5] == hier[6]),
        "weekday_same_hier_cluster": bool(len(set(int(item) for item in hier[:5])) == 1),
    }
    return pairs, summary


def _mode_unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def _mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    moved = np.moveaxis(tensor, mode, 0)
    flat = moved.reshape(moved.shape[0], -1)
    product = matrix @ flat
    restored = product.reshape((matrix.shape[0],) + moved.shape[1:])
    return np.moveaxis(restored, 0, mode)


def _tucker(tensor: np.ndarray, ranks: tuple[int, int, int]) -> tuple[float, int, tuple[int, int, int]]:
    factors = []
    used = []
    for mode, rank in enumerate(ranks):
        _u, _s, _vt = np.linalg.svd(_mode_unfold(tensor, mode), full_matrices=False)
        width = min(int(rank), _u.shape[1])
        factors.append(_u[:, :width])
        used.append(width)
    core = tensor
    for mode, factor in enumerate(factors):
        core = _mode_product(core, factor.T, mode)
    recon = core
    for mode, factor in enumerate(factors):
        recon = _mode_product(recon, factor, mode)
    denom = float(np.linalg.norm(tensor))
    relative = float(np.linalg.norm(recon - tensor) / denom) if denom else 0.0
    parameter_count = int(np.prod(used) + sum(factor.size for factor in factors))
    return relative, parameter_count, (used[0], used[1], used[2])


def _upper(matrix: np.ndarray) -> np.ndarray:
    index = np.triu_indices(matrix.shape[1])
    return matrix[:, index[0], index[1]]


def _interaction_features(parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    interaction = np.asarray(parts["C"], dtype=np.float64)
    flat = interaction.transpose(1, 0, 2).reshape(interaction.shape[1], -1)
    energy = np.sum(np.square(interaction), axis=2).T
    gram = np.einsum("tnd,snd->nts", interaction, interaction)
    norms = np.linalg.norm(interaction, axis=2)
    unit = interaction / np.maximum(norms[:, :, None], 1e-12)
    cosine = np.einsum("tnd,snd->nts", unit, unit)
    return {
        "A": np.asarray(parts["A"], dtype=np.float64),
        "C_flat": flat,
        "C_norm": _l2_rows(flat),
        "C_time_energy": energy,
        "C_time_gram": _upper(gram),
        "C_time_cosine": _upper(cosine),
        "interaction": interaction,
    }


def _anova_row(base: dict[str, Any], table: np.ndarray, inflow: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    report = decomposition_report(table)
    broadcast = report["broadcast"]
    names = ("G", "A", "B", "C")
    cross = []
    for left, right in combinations(names, 2):
        cross.append(abs(float(np.sum(broadcast[left] * broadcast[right]))))
    parts = report["parts"]
    steps = table.shape[0]
    a_energy = steps * np.sum(np.square(parts["A"]), axis=1)
    c_energy = np.sum(np.square(parts["C"]), axis=(0, 2))
    share = c_energy / np.maximum(a_energy + c_energy, 1e-12)
    tau_energy = np.sum(np.square(parts["C"]), axis=(1, 2))
    dim_energy = np.sum(np.square(parts["C"]), axis=(0, 1))
    total_c = float(dim_energy.sum()) or 1.0
    row = {
        **base,
        "source": "recomputed",
        "shape_t": int(table.shape[0]),
        "shape_n": int(table.shape[1]),
        "shape_d": int(table.shape[2]),
        "max_abs_reconstruction": float(report["max_abs_reconstruction"]),
        "energy_total": float(report["energy_total"]),
        "energy_centered": float(report["energy_centered"]),
        "max_abs_cross_energy": float(max(cross)),
        "max_abs_A_mean": float(np.max(np.abs(parts["A"].mean(axis=0)))),
        "max_abs_B_mean": float(np.max(np.abs(parts["B"].mean(axis=0)))),
        "max_abs_C_time_mean": float(np.max(np.abs(parts["C"].mean(axis=0)))),
        "max_abs_C_road_mean": float(np.max(np.abs(parts["C"].mean(axis=1)))),
        "road_C_share_mean": float(share.mean()),
        "road_C_share_p10": float(np.quantile(share, 0.10)),
        "road_C_share_p90": float(np.quantile(share, 0.90)),
        "pearson_C_energy_inflow": float(np.corrcoef(c_energy, inflow)[0, 1]),
        "pearson_A_energy_inflow": float(np.corrcoef(a_energy, inflow)[0, 1]),
        "tau_energy_share": ",".join(f"{float(item / total_c):.6f}" for item in tau_energy),
        "dim_energy_top": int(np.argmax(dim_energy)),
        "dim_energy_top_share": float(np.max(dim_energy) / total_c),
    }
    for name in names:
        row[f"{name}_energy"] = float(report["part_energy"][name])
        row[f"{name}_share_of_total"] = float(report["part_energy"][name]) / float(report["energy_total"])
        centered = float(report["energy_centered"])
        row[f"{name}_share_of_centered"] = 0.0 if name == "G" or centered == 0.0 else float(report["part_energy"][name]) / centered
    features = _interaction_features(parts)
    return row, features


def _interaction_spectrum(base: dict[str, Any], interaction: np.ndarray, flat: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    full_parameters = int(np.prod(interaction.shape))
    for mode, axis_name in enumerate(("time", "road", "hidden")):
        metrics = svd_metrics(center_columns(_mode_unfold(interaction, mode)))
        rows.append({**base, "method": f"mode_{axis_name}", "rank_spec": "", "relative_frobenius_error": "", **metrics, "parameter_count": "", "full_parameters": full_parameters})
    for rank in (1, 2, 4, 8, 16, 32, 64):
        if rank > flat.shape[1]:
            continue
        error = relative_reconstruction(flat, (rank,))
        rows.append({
            **base,
            "method": "pca_flat",
            "rank_spec": str(rank),
            "relative_frobenius_error": error[f"recon_rel_{rank}"],
            "explained": error[f"explained_{rank}"],
            "parameter_count": int(flat.shape[0] * rank + rank * flat.shape[1]),
            "full_parameters": int(flat.size),
        })
    for ranks in TUCKER_RANKS:
        relative, params, used = _tucker(interaction, ranks)
        rows.append({
            **base,
            "method": "tucker_hosvd",
            "rank_spec": "x".join(str(item) for item in used),
            "relative_frobenius_error": relative,
            "parameter_count": params,
            "full_parameters": full_parameters,
            "parameter_fraction": params / full_parameters,
        })
    return rows


def _road_probe_rows(base: dict[str, Any], bundles: list[tuple[str, list[np.ndarray], list[int | None]]], targets: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    folds = fold_indices(next(iter(bundles))[1][0].shape[0])
    rows = []
    for name, blocks, ranks in bundles:
        for target_name in ROAD_PROBE_TARGETS:
            prediction = _fit_blocks(blocks, ranks, targets[target_name], folds, kind="ridge")
            rows.append({
                **base,
                "feature_set": name,
                "target": target_name,
                "task": "regression",
                "label_source": "full_train_labels",
                "cv": "road_random5",
                **_scores(targets[target_name], prediction),
            })
        classify_names = {
            "nid", "nid_pca16", "A", "A_pca16", "C_pca16",
            "nid_pca16+A_pca16", "nid_pca16+C_pca16", "A_pca16+C_pca16",
            "nid_pca16+A_pca16+C_pca16",
        }
        if name not in classify_names:
            continue
        for target_name, source in (("road_class_id", "train_inflow_decile4"), ("flow_decile", "train_inflow_decile")):
            prediction = _fit_blocks(blocks, ranks, targets[target_name].astype(np.float64), folds, kind="logistic")
            known = np.isfinite(prediction)
            predicted = np.rint(prediction[known]).astype(np.int64)
            truth = targets[target_name][known].astype(np.int64)
            rows.append({
                **base,
                "feature_set": name,
                "target": target_name,
                "task": "classification",
                "label_source": source,
                "cv": "road_random5",
                "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
                "macro_f1": float(f1_score(truth, predicted, average="macro")),
                "accuracy": float(np.mean(truth == predicted)),
            })
        if name in {"nid", "A_pca16", "C_pca16", "nid_pca16+A_pca16+C_pca16"}:
            column_scores = []
            for column in range(targets["normalized_24"].shape[1]):
                prediction = _fit_blocks(blocks, ranks, targets["normalized_24"][:, column], folds, kind="ridge")
                column_scores.append(_scores(targets["normalized_24"][:, column], prediction)["r2"])
            rows.append({
                **base,
                "feature_set": name,
                "target": "normalized_24",
                "task": "regression_mean_column_r2",
                "label_source": "full_train_labels",
                "cv": "road_random5",
                "r2": float(np.nanmean(column_scores)),
            })
    return rows


def _bundles(nid: np.ndarray, features: dict[str, np.ndarray] | None) -> list[tuple[str, list[np.ndarray], list[int | None]]]:
    bundles = [("nid", [nid], [None]), ("nid_pca16", [nid], [16])]
    if features is None:
        return bundles
    a_matrix = features["A"]
    c_matrix = features["C_flat"]
    pieces = {
        "A": (a_matrix, None),
        "A_pca16": (a_matrix, 16),
        "C": (c_matrix, None),
        "C_pca16": (c_matrix, 16),
    }
    bundles.extend((name, [matrix], [rank]) for name, (matrix, rank) in pieces.items())
    bundles.extend([
        ("nid+A", [nid, a_matrix], [None, None]),
        ("nid_pca16+A_pca16", [nid, a_matrix], [16, 16]),
        ("nid+C", [nid, c_matrix], [None, None]),
        ("nid_pca16+C_pca16", [nid, c_matrix], [16, 16]),
        ("A+C", [a_matrix, c_matrix], [None, None]),
        ("A_pca16+C_pca16", [a_matrix, c_matrix], [16, 16]),
        ("nid+A+C", [nid, a_matrix, c_matrix], [None, None, None]),
        ("nid_pca16+A_pca16+C_pca16", [nid, a_matrix, c_matrix], [16, 16, 16]),
    ])
    return bundles


def _road_clusters(
    base: dict[str, Any],
    matrices: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    *,
    primary: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    representations = PRIMARY_ROAD_REPS if primary else OTHER_ROAD_REPS
    ks = ROAD_K if primary else OTHER_ROAD_K
    metrics = []
    assignments = []
    saved = {}
    labels_at = {}
    for name in representations:
        if name not in matrices:
            continue
        matrix = np.asarray(matrices[name], dtype=np.float64)
        for k in ks:
            runs = [_cluster_once(matrix, k, seed) for seed in CLUSTER_SEEDS]
            reference = runs[0]
            silhouettes, dbis, chis = [], [], []
            for labels in runs:
                silhouette, dbi, chi = _safe_silhouette(matrix, labels)
                silhouettes.append(silhouette)
                dbis.append(dbi)
                chis.append(chi)
            pairwise = [adjusted_rand_score(reference, other) for other in runs[1:]]
            metrics.append({
                **base,
                "representation": name,
                "k": int(k),
                "silhouette_mean": _nanmean(silhouettes),
                "davies_bouldin": _nanmean(dbis),
                "calinski_harabasz": _nanmean(chis),
                "ari_across_seeds": float(np.mean(pairwise)),
                "size_min": int(np.bincount(reference).min()),
                "size_max": int(np.bincount(reference).max()),
                "eta_inflow_mean": _eta(reference, targets["inflow_mean"]),
                "eta_inflow_std": _eta(reference, targets["inflow_std"]),
                "eta_am_pm_ratio": _eta(reference, targets["am_pm_ratio"]),
                "eta_change_speed": _eta(reference, targets["change_speed"]),
                "eta_autocorr_1h": _eta(reference, targets["autocorr_1h"]),
                "ari_vs_road_class": float(adjusted_rand_score(targets["road_class_id"], reference)),
                "nmi_vs_road_class": float(normalized_mutual_info_score(targets["road_class_id"].astype(int), reference)),
                "ari_vs_flow_decile": float(adjusted_rand_score(targets["flow_decile"], reference)),
                "selection": "fixed_k_not_test_error",
            })
            labels_at[(name, int(k))] = reference
            if primary or int(k) == 4:
                for road, label in enumerate(reference):
                    assignments.append({**base, "representation": name, "k": int(k), "road_index": int(road), "cluster_id": int(label)})
            if int(k) == 4 and name in {"nid", "A", "C_flat"}:
                saved[f"label_{name}_k4"] = reference.astype(np.int16)
    agreements = []
    compared = [name for name in ("nid", "A", "C_flat", "C_norm", "C_time_energy", "C_time_gram") if any(key[0] == name for key in labels_at)]
    for k in sorted({key[1] for key in labels_at}):
        for left, right in combinations(compared, 2):
            if (left, k) not in labels_at or (right, k) not in labels_at:
                continue
            agreements.append({
                **base,
                "scope": "within_model",
                "k": k,
                "left": left,
                "right": right,
                "ari": float(adjusted_rand_score(labels_at[(left, k)], labels_at[(right, k)])),
                "nmi": float(normalized_mutual_info_score(labels_at[(left, k)], labels_at[(right, k)])),
            })
        if ("nid", k) in labels_at and ("C_flat", k) in labels_at and primary:
            agreements.append({
                **base,
                "scope": "within_model_knn",
                "k": k,
                "left": "nid",
                "right": "C_flat",
                "knn10_jaccard": knn_jaccard(matrices["nid"], matrices["C_flat"], 10),
            })
    return metrics, assignments, agreements, saved


def _write_fragment(dest: Path, tables: dict[str, list[dict[str, Any]] | dict[str, Any]], arrays: dict[str, np.ndarray]) -> None:
    for name, rows in tables.items():
        if isinstance(rows, list):
            if rows:
                write_csv(dest / f"{name}.csv", rows)
        else:
            write_json(dest / f"{name}.json", json_ready(rows))
    compact = {key: np.asarray(value) for key, value in arrays.items()}
    np.savez_compressed(dest / "arrays.npz", **compact)


def analyze_checkpoint(spec: dict[str, Any]) -> dict[str, str]:
    key = spec["key"]
    dest = fragment_dir(key)
    if (dest / "done.json").is_file() and not spec.get("force"):
        return {"key": key, "status": "skipped"}
    row = spec["row"]
    kind = spec["kind"]
    tables = load_tables(Path(spec["path"]))
    after = tables["sha256"]
    tod = tables["tod"]
    dow = tables["dow"]
    nid = tables["nid"]
    if tod is None or dow is None or nid is None:
        raise RuntimeError("checkpoint is missing TOD, DOW, or NID")
    if tod.shape[0] != 288 or dow.shape[0] != 7 or nid.shape[0] != 1406:
        raise RuntimeError(f"unexpected shapes tod={tod.shape} dow={dow.shape} nid={nid.shape}")
    base = {
        "group": row.get("group"),
        "role": row.get("role"),
        "frequency": row.get("frequency"),
        "penetration": row.get("penetration"),
        "experiment_id": row.get("experiment_id"),
        "run_id": row.get("run_id"),
        "checkpoint_kind": kind,
        "epoch": tables["epoch"],
        "sha256": after,
    }
    primary = is_primary(row, kind)
    calendar = build_calendar()
    targets = tod_targets(calendar)
    roads = road_targets()
    phase = phase_labels(calendar)
    import time
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    started = time.perf_counter()
    spectrum = []
    spectrum.extend(_spectrum_rows(base, "tod", tod))
    spectrum.extend(_spectrum_rows(base, "dow", dow))
    spectrum.extend(_spectrum_rows(base, "nid", nid))
    temporal = [_temporal_row(base, tod)]
    probes = _tod_probes(base, tod, targets, phase)
    cluster_metrics, assignments, intervals, saved = _tod_clusters(base, tod, targets, keep_assignments=primary)
    dow_pairs, dow_summary = _dow_rows(base, dow)
    arrays: dict[str, np.ndarray] = {
        "tod": tod.astype(np.float32),
        "dow": dow.astype(np.float32),
        "nid": nid.astype(np.float32),
        **saved,
    }
    anova_rows: list[dict[str, Any]] = []
    interaction_rows: list[dict[str, Any]] = []
    road_probe: list[dict[str, Any]] = []
    road_metrics: list[dict[str, Any]] = []
    road_assignments: list[dict[str, Any]] = []
    agreements: list[dict[str, Any]] = []
    features = None
    adaptive = tables["adaptive"]
    if adaptive is not None:
        if adaptive.ndim != 3 or adaptive.shape[1] != nid.shape[0]:
            raise RuntimeError(f"adaptive shape {adaptive.shape} does not match {nid.shape[0]} roads")
        anova, features = _anova_row(base, adaptive, roads["inflow_mean"])
        anova_rows.append(anova)
        interaction_rows.extend(_interaction_spectrum(base, features["interaction"], features["C_flat"]))
        arrays["A"] = features["A"].astype(np.float32)
        arrays["C_flat"] = features["C_flat"].astype(np.float32)
        matrices = {"nid": nid, **{name: features[name] for name in PRIMARY_ROAD_REPS if name in features}}
    else:
        matrices = {"nid": nid}
    road_probe.extend(_road_probe_rows(base, _bundles(nid, features), roads))
    metrics, assigned, agreement, label_arrays = _road_clusters(base, matrices, roads, primary=primary)
    road_metrics.extend(metrics)
    road_assignments.extend(assigned)
    agreements.extend(agreement)
    arrays.update(label_arrays)
    print(f"  analyzed {row.get('group')} {row.get('frequency')} in {time.perf_counter() - started:.1f}s", flush=True)
    second = load_tables(Path(spec["path"]))["sha256"]
    if second != after:
        raise RuntimeError("checkpoint hash changed during the static audit")
    payload = {
        "spectrum": spectrum,
        "temporal": temporal,
        "tod_probe": probes,
        "tod_cluster_metrics": cluster_metrics,
        "tod_assignments": assignments,
        "tod_intervals": intervals,
        "dow_pairs": dow_pairs,
        "anova": anova_rows,
        "interaction_spectrum": interaction_rows,
        "interaction_probe": road_probe,
        "road_cluster_metrics": road_metrics,
        "road_assignments": road_assignments,
        "agreement": agreements,
    }
    _write_fragment(dest, {**payload, "dow_summary": dow_summary, "identity": {**base, "primary": primary, "adaptive": adaptive is not None}}, arrays)
    write_json(dest / "done.json", json_ready({**base, "status": "completed", "primary": primary}))
    return {"key": key, "status": "completed"}


def worker_entry(spec: dict[str, Any]) -> dict[str, str]:
    ensure_cpu_environment()
    try:
        print(
            f"static {spec['row'].get('group')} {spec['row'].get('frequency')} {spec['row'].get('penetration')} {spec['kind']}",
            flush=True,
        )
        return analyze_checkpoint(spec)
    except Exception as exc:
        dest = fragment_dir(spec["key"])
        write_json(dest / "error.json", {"key": spec["key"], "error": repr(exc), "traceback": traceback.format_exc()})
        return {"key": spec["key"], "status": "error", "error": repr(exc)}


def _fragment_root() -> Path:
    path = cache_dir() / "static_fragments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fragments() -> list[Path]:
    return sorted(path for path in _fragment_root().iterdir() if path.is_dir() and (path / "done.json").is_file())


def _concat(name: str, dest: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in _fragments():
        rows.extend(read_csv(path / name))
    write_csv(dest, rows)
    return rows


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    if value is None or value == "":
        return float("nan")
    return float(value)


def _calendar_traffic_rows() -> list[dict[str, Any]]:
    calendar = build_calendar()
    rows = []
    for index, name in enumerate(WEEKDAY_NAMES):
        rows.append({
            "record": "train_traffic",
            "weekday_index": index,
            "weekday_name": name,
            "encoding": "Monday=0",
            "n_days": int(calendar["weekday_day_count"][index]),
            "inflow": float(calendar["dow_inflow"][index]),
            "outflow": float(calendar["dow_outflow"][index]),
            "accumulation_start": float(calendar["dow_accumulation_start"][index]),
            "accumulation_end": float(calendar["dow_accumulation_end"][index]),
            "peak_inflow": float(calendar["dow_peak_inflow"][index]),
            "peak_slot": int(calendar["dow_peak_slot"][index]),
            "peak_clock": clock_time(int(calendar["dow_peak_slot"][index])),
            "peak_offpeak_ratio": float(calendar["dow_peak_offpeak"][index]),
        })
    return rows


def _cross_rows() -> list[dict[str, Any]]:
    loaded = []
    for path in _fragments():
        identity = json_ready({})
        import json
        identity = json.loads((path / "identity.json").read_text(encoding="utf-8"))
        with np.load(path / "arrays.npz") as payload:
            item = {"identity": identity, "path": path}
            for key in payload.files:
                item[key] = payload[key]
            loaded.append(item)
    primary = [item for item in loaded if item["identity"].get("primary") is True and item["identity"].get("checkpoint_kind") == "best_by_inflow"]
    rows = []
    for left in loaded:
        same = [item for item in primary if item["identity"]["frequency"] == left["identity"]["frequency"]]
        if not same:
            continue
        reference = same[0]
        if left["path"] == reference["path"]:
            continue
        rows.append(_pair_row(left, reference, "against_primary_same_frequency"))
    for left, right in combinations(primary, 2):
        rows.append(_pair_row(left, right, "primary_frequency_pair"))
    return rows


def _pair_row(left: dict[str, Any], right: dict[str, Any], scope: str) -> dict[str, Any]:
    row = {
        "scope": scope,
        "left_group": left["identity"]["group"],
        "left_frequency": left["identity"]["frequency"],
        "left_penetration": left["identity"]["penetration"],
        "left_role": left["identity"]["role"],
        "right_group": right["identity"]["group"],
        "right_frequency": right["identity"]["frequency"],
        "right_penetration": right["identity"]["penetration"],
        "right_role": right["identity"]["role"],
        "tod_cka": linear_cka(left["tod"], right["tod"]),
        "tod_distance_corr": distance_correlation(left["tod"], right["tod"]),
        "dow_distance_corr": distance_correlation(left["dow"], right["dow"]),
        "nid_cka": linear_cka(left["nid"], right["nid"]),
    }
    if left["tod"].shape == right["tod"].shape:
        row.update({f"tod_{key}": value for key, value in orthogonal_procrustes(left["tod"], right["tod"]).items()})
        row["tod_knn10_jaccard"] = knn_jaccard(left["tod"], right["tod"], 10)
    if "label_tod_raw_k4" in left and "label_tod_raw_k4" in right:
        row["tod_k4_ari"] = float(adjusted_rand_score(left["label_tod_raw_k4"], right["label_tod_raw_k4"]))
        row["tod_residual_k4_ari"] = float(adjusted_rand_score(left["label_tod_residual_k4"], right["label_tod_residual_k4"]))
    if "label_nid_k4" in left and "label_nid_k4" in right:
        row["nid_k4_ari"] = float(adjusted_rand_score(left["label_nid_k4"], right["label_nid_k4"]))
    if "C_flat" in left and "C_flat" in right and len(left["C_flat"]) and len(right["C_flat"]):
        row["C_cka"] = linear_cka(left["C_flat"], right["C_flat"])
        row["A_cka"] = linear_cka(left["A"], right["A"])
        if "label_C_flat_k4" in left and "label_C_flat_k4" in right:
            row["C_k4_ari"] = float(adjusted_rand_score(left["label_C_flat_k4"], right["label_C_flat_k4"]))
    return row


def _figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    primaries = []
    import json
    for path in _fragments():
        identity = json.loads((path / "identity.json").read_text(encoding="utf-8"))
        if identity.get("primary") is True:
            with np.load(path / "arrays.npz") as payload:
                primaries.append((identity, {key: payload[key] for key in ("tod", "dow", "label_tod_raw_k4") if key in payload.files}))
    primaries.sort(key=lambda item: ("30min", "1h", "2h", "day").index(item[0]["frequency"]))
    if not primaries:
        return
    frequency, payload = primaries[0][0]["frequency"], primaries[0][1]
    tod = np.asarray(payload["tod"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 4))
    image = ax.imshow(tod.T, aspect="auto", interpolation="nearest", cmap="coolwarm")
    ax.set_title(f"TOD weights, {frequency}")
    ax.set_xlabel("TOD slot")
    ax.set_ylabel("dimension")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figure_dir / f"tod_heatmap_{frequency}.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    hours = np.arange(288) / 12.0
    for dim in range(tod.shape[1]):
        ax.plot(hours, tod[:, dim], linewidth=1.0)
    ax.set_title(f"TOD dimensions across the day, {frequency}")
    ax.set_xlabel("hour")
    fig.tight_layout()
    fig.savefig(figure_dir / f"tod_dimensions_{frequency}.png", dpi=120)
    plt.close(fig)
    centered = center_columns(tod)
    _u, _s, right = np.linalg.svd(centered, full_matrices=False)
    scores = centered @ right[:4].T
    fig, ax = plt.subplots(figsize=(8, 4))
    for index in range(scores.shape[1]):
        ax.plot(hours, scores[:, index], label=f"PC{index + 1}")
    ax.legend(frameon=False)
    ax.set_title(f"Centered TOD principal components, {frequency}")
    ax.set_xlabel("hour")
    fig.tight_layout()
    fig.savefig(figure_dir / f"tod_pca_time_{frequency}.png", dpi=120)
    plt.close(fig)
    distance = np.linalg.norm(tod[:, None, :] - tod[None, :, :], axis=-1)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(distance, cmap="viridis")
    ax.set_title(f"TOD Euclidean distance, {frequency}")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figure_dir / f"tod_distance_{frequency}.png", dpi=120)
    plt.close(fig)
    if "label_tod_raw_k4" in payload:
        labels = payload["label_tod_raw_k4"]
        fig, ax = plt.subplots(figsize=(8, 2.4))
        ax.imshow(labels.reshape(1, -1), aspect="auto", interpolation="nearest", cmap="tab10")
        ax.set_yticks([])
        ax.set_title(f"TOD K=4 raw clusters, {frequency}")
        ax.set_xlabel("TOD slot")
        fig.tight_layout()
        fig.savefig(figure_dir / f"tod_k4_ribbon_{frequency}.png", dpi=120)
        plt.close(fig)
    metrics = read_csv(OUT / "tod_clustering_metrics.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ("raw", "inflow_residual"):
        chosen = [row for row in metrics if row["frequency"] == frequency and row["representation"] == name and row["group"] == "D" and row["role"] == "primary"]
        chosen.sort(key=lambda row: int(row["k"]))
        ax.plot([int(row["k"]) for row in chosen], [_float(row, "silhouette_mean") for row in chosen], marker="o", label=name)
    ax.set_xlabel("K")
    ax.set_ylabel("silhouette")
    ax.legend(frameon=False)
    ax.set_title(f"TOD silhouette, {frequency}")
    fig.tight_layout()
    fig.savefig(figure_dir / f"tod_silhouette_{frequency}.png", dpi=120)
    plt.close(fig)
    dow = np.asarray(payload["dow"], dtype=np.float64)
    unit = dow / np.maximum(np.linalg.norm(dow, axis=1, keepdims=True), 1e-12)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(unit @ unit.T, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(7), [name[:2] for name in WEEKDAY_NAMES])
    ax.set_yticks(range(7), [name[:2] for name in WEEKDAY_NAMES])
    ax.set_title(f"DOW cosine, {frequency}")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(figure_dir / f"dow_cosine_{frequency}.png", dpi=120)
    plt.close(fig)
    anova = [row for row in read_csv(OUT / "adaptive_anova.csv") if row.get("role") == "primary" and row.get("source", "recomputed") in {"", "recomputed"}]
    if anova:
        fig, ax = plt.subplots(figsize=(6, 4))
        order = ["30min", "1h", "2h", "day"]
        anova.sort(key=lambda row: order.index(row["frequency"]))
        index = np.arange(len(anova))
        bottom = np.zeros(len(anova))
        for name, color in (("G", "#B279A2"), ("A", "#4C78A8"), ("B", "#F58518"), ("C", "#54A24B")):
            share = np.asarray([_float(row, f"{name}_share_of_total") for row in anova])
            ax.bar(index, share, bottom=bottom, label=name, color=color)
            bottom = bottom + share
        ax.set_xticks(index, [row["frequency"] for row in anova])
        ax.legend(frameon=False, ncol=4)
        ax.set_title("Adaptive32 share of full-table energy")
        fig.tight_layout()
        fig.savefig(figure_dir / "adaptive32_anova_shares.png", dpi=120)
        plt.close(fig)
    agreement = [row for row in read_csv(OUT / "cross_representation_cluster_agreement.csv") if row.get("role") == "primary" and row.get("left") == "nid" and row.get("right") == "C_flat" and row.get("scope") == "within_model"]
    if agreement:
        fig, ax = plt.subplots(figsize=(6, 4))
        for frequency in ("30min", "1h", "2h", "day"):
            chosen = [row for row in agreement if row["frequency"] == frequency]
            chosen.sort(key=lambda row: int(row["k"]))
            ax.plot([int(row["k"]) for row in chosen], [_float(row, "ari") for row in chosen], marker="o", label=frequency)
        ax.set_xlabel("K")
        ax.set_ylabel("ARI")
        ax.legend(frameon=False)
        ax.set_title("NID clusters vs C clusters")
        fig.tight_layout()
        fig.savefig(figure_dir / "nid_vs_c_cluster_ari.png", dpi=120)
        plt.close(fig)


def _previous_adaptive64() -> list[dict[str, Any]]:
    from experiment_archive import evidence
    path = evidence("analysis/mstt_adaptive_embedding_deep_audit/adaptive_energy_decomposition.csv")
    rows = read_csv(path)
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        bucket = grouped.setdefault(row["period"], {"frequency": row["period"], "source": "previous_published_adaptive64", "group": "reference64", "role": "published"})
        bucket[row["statistic"]] = row["value"]
    return list(grouped.values())


def aggregate_static() -> None:
    mapping = {
        "spectrum.csv": "embedding_spectrum.csv",
        "temporal.csv": "tod_temporal_structure.csv",
        "tod_probe.csv": "tod_probe_results.csv",
        "tod_cluster_metrics.csv": "tod_clustering_metrics.csv",
        "tod_assignments.csv": "tod_cluster_assignments.csv",
        "tod_intervals.csv": "tod_cluster_intervals.csv",
        "dow_pairs.csv": "dow_similarity.csv",
        "anova.csv": "adaptive_anova.csv",
        "interaction_spectrum.csv": "adaptive_interaction_spectrum.csv",
        "interaction_probe.csv": "adaptive_interaction_probes.csv",
        "road_cluster_metrics.csv": "adaptive_interaction_clustering.csv",
        "road_assignments.csv": "adaptive_interaction_assignments.csv",
        "agreement.csv": "cross_representation_cluster_agreement.csv",
    }
    for source, dest in mapping.items():
        _concat(source, OUT / dest)
    summaries = []
    import json
    for path in _fragments():
        summaries.append(json.loads((path / "dow_summary.json").read_text(encoding="utf-8")))
    summaries.extend(_calendar_traffic_rows())
    write_csv(OUT / "dow_semantic_analysis.csv", summaries)
    anova = read_csv(OUT / "adaptive_anova.csv")
    anova.extend(_previous_adaptive64())
    write_csv(OUT / "adaptive_anova.csv", anova)
    cross = _cross_rows()
    write_csv(OUT / "cross_model_stability.csv", cross)
    _capacity_table()
    _figures()


def _capacity_table() -> None:
    spectrum = read_csv(OUT / "embedding_spectrum.csv")
    temporal = read_csv(OUT / "tod_temporal_structure.csv")
    probes = read_csv(OUT / "tod_probe_results.csv")
    clusters = read_csv(OUT / "tod_clustering_metrics.csv")
    dow = read_csv(OUT / "dow_semantic_analysis.csv")
    anova = read_csv(OUT / "adaptive_anova.csv")
    interaction = read_csv(OUT / "adaptive_interaction_spectrum.csv")
    road_clusters = read_csv(OUT / "adaptive_interaction_clustering.csv")
    keys = []
    for row in temporal:
        key = (row["group"], row["role"], row["frequency"], row["penetration"], row["checkpoint_kind"], row["experiment_id"])
        if key not in keys:
            keys.append(key)
    rows = []
    for key in keys:
        group, role, frequency, penetration, kind, experiment = key

        def match(table: list[dict[str, str]]) -> list[dict[str, str]]:
            return [
                row for row in table
                if row.get("group") == group and row.get("frequency") == frequency and row.get("penetration") == penetration
                and row.get("checkpoint_kind") == kind and row.get("experiment_id") == experiment
            ]

        spec = next((row for row in spectrum if row.get("table") == "tod" and row.get("transform") == "centered" and row in match(spectrum)), {})
        time_row = match(temporal)[0]
        probe = next((row for row in match(probes) if row.get("feature_set") == "tod" and row.get("cv") == "block5_purge30min" and row.get("target") == "net_inflow"), {})
        delta = next((row for row in match(probes) if row.get("feature_set") == "tod" and row.get("cv") == "block5_purge30min" and row.get("target") == "delta_inflow"), {})
        cluster = next((row for row in match(clusters) if row.get("representation") == "raw" and row.get("k") == "4"), {})
        dow_row = next((row for row in match(dow) if row.get("weekend_rank_among_21_pairs")), {})
        anova_row = next((row for row in match(anova) if row.get("source", "recomputed") in {"", "recomputed"}), {})
        mode = next((row for row in match(interaction) if row.get("method") == "mode_road"), {})
        road = next((row for row in match(road_clusters) if row.get("representation") == "C_flat" and row.get("k") == "4"), {})
        nid = next((row for row in match(road_clusters) if row.get("representation") == "nid" and row.get("k") == "4"), {})
        rows.append({
            "group": group,
            "role": role,
            "frequency": frequency,
            "penetration": penetration,
            "checkpoint_kind": kind,
            "experiment_id": experiment,
            "tod_centered_effective_rank": spec.get("effective_rank", ""),
            "tod_dim90": spec.get("dim_90", ""),
            "tod_smoothness_ratio": time_row.get("smoothness_ratio_vs_shuffle", ""),
            "tod_block_r2_inflow": probe.get("r2", ""),
            "tod_block_r2_delta": delta.get("r2", ""),
            "tod_k4_adjacent_agreement": cluster.get("adjacent_agreement", ""),
            "tod_k4_eta_inflow": cluster.get("eta_net_inflow", ""),
            "tod_k4_eta_delta": cluster.get("eta_delta_inflow", ""),
            "dow_weekend_rank": dow_row.get("weekend_rank_among_21_pairs", ""),
            "anova_C_share_centered": anova_row.get("C_share_of_centered", ""),
            "anova_A_share_centered": anova_row.get("A_share_of_centered", ""),
            "C_road_mode_effective_rank": mode.get("effective_rank", ""),
            "C_k4_ari_vs_class": road.get("ari_vs_road_class", ""),
            "nid_k4_ari_vs_class": nid.get("ari_vs_road_class", ""),
        })
    write_csv(OUT / "embedding_capacity_comparison.csv", rows)


def run_static(*, force: bool = False, workers: int = 12) -> list[dict[str, str]]:
    self_check()
    build_calendar()
    road_targets()
    if force:
        for path in _fragment_root().iterdir():
            if path.is_dir():
                done = path / "done.json"
                if done.is_file():
                    done.unlink()
    specs = []
    inventory_rows = []
    for row in inventory():
        inventory_rows.append(row)
        if row.get("status") != "completed" or not row.get("directory"):
            continue
        for kind, path in checkpoint_files(row):
            specs.append({
                "key": model_key(row, kind),
                "kind": kind,
                "path": str(path),
                "force": force,
                "row": {
                    "group": row.get("group"),
                    "role": row.get("role"),
                    "frequency": row.get("frequency"),
                    "penetration": row.get("penetration"),
                    "experiment_id": row.get("experiment_id"),
                    "run_id": row.get("run_id"),
                    "directory": row.get("directory"),
                    "status": row.get("status"),
                },
            })
    write_csv(OUT / "run_status.csv", inventory_rows)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        results = list(pool.map(worker_entry, specs))
    aggregate_static()
    statuses = []
    for result in results:
        statuses.append({"stage": "static", "frequency": "", "checkpoint": result.get("key", ""), "intervention_id": "", **result})
    for stage in ("hidden", "attention", "intervention", "path_intervention", "scenario"):
        statuses.append({"stage": stage, "frequency": "", "checkpoint": "", "intervention_id": "", "status": "not_started"})
    write_csv(OUT / "task_status.csv", statuses)
    return results
