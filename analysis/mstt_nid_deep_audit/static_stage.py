"""Static NID and Adaptive representation audit. No model forward and no GPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, normalized_mutual_info_score, silhouette_score

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_adaptive_embedding_deep_audit.decomposition import linear_cka, two_factor
from analysis.mstt_nid_deep_audit.common import (
    OUT,
    checkpoint_files,
    finite_count,
    inventory,
    load_embeddings,
    sha256_file,
    write_csv,
)
from analysis.mstt_nid_deep_audit.cv_probes import classify, fold_indices, regress, regress_multi
from analysis.mstt_nid_deep_audit.features import UNAVAILABLE, build_features, scalar_targets

RANKS = (1, 2, 4, 6, 8, 10, 12, 14, 16)
CLUSTER_K = (2, 3, 4, 5, 6, 8, 10, 12, 16)
CORE_TARGETS = (
    "inflow_mean",
    "inflow_std",
    "inflow_cv",
    "peak_to_mean",
    "am_pm_ratio",
    "weekend_weekday_ratio",
    "length",
    "num_lanes",
    "in_degree",
    "out_degree",
    "downstream_mean_inflow",
)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    chosen = np.asarray(values, dtype=np.float64).ravel()
    points = np.quantile(chosen, [0.0, 0.1, 0.5, 0.9, 1.0])
    return {
        "min": float(points[0]),
        "p10": float(points[1]),
        "p50": float(points[2]),
        "p90": float(points[3]),
        "max": float(points[4]),
        "mean": float(chosen.mean()),
    }


def _pair_geometry(matrix: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    values = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    unit = values / np.maximum(norms, 1e-12)
    gram = unit @ unit.T
    square = np.sum(np.square(values), axis=1)
    distance = np.sqrt(np.maximum(square[:, None] + square[None, :] - 2.0 * (values @ values.T), 0.0))
    index = np.triu_indices(values.shape[0], 1)
    return _quantiles(gram[index]), _quantiles(distance[index])


def _spectrum(matrix: np.ndarray) -> dict[str, np.ndarray | float]:
    _u, singular, _vt = np.linalg.svd(matrix, full_matrices=False)
    energy = np.square(singular)
    total = float(energy.sum())
    share = energy / total if total else energy
    safe = np.maximum(share, 1e-300)
    return {
        "singular_values": singular,
        "share": share,
        "cumulative": np.cumsum(share),
        "effective_rank": float(np.exp(-np.sum(share * np.log(safe)))) if total else 0.0,
        "stable_rank": float(total / np.square(singular[0])) if singular.size and singular[0] else 0.0,
        "participation_ratio": float(np.square(energy.sum()) / np.square(energy).sum()) if total else 0.0,
        "condition_number": float(singular[0] / singular[-1]) if singular.size and singular[-1] else float("inf"),
    }


def _threshold(cumulative: np.ndarray, level: float) -> int:
    hit = np.nonzero(cumulative >= level - 1e-12)[0]
    return int(hit[0] + 1) if hit.size else int(cumulative.size)


def _identity(row: dict, kind: str, path: Path, arrays: dict[str, np.ndarray]) -> dict:
    return {
        "group": row["group"],
        "role": row["role"],
        "frequency": row["frequency"],
        "penetration": row["penetration"],
        "experiment_id": row["experiment_id"],
        "run_id": row["run_id"],
        "checkpoint": kind,
        "epoch": int(arrays["epoch"][0]),
        "checkpoint_sha256": sha256_file(path),
    }


def _adaptive_views(table: np.ndarray) -> dict[str, np.ndarray]:
    parts = two_factor(table)
    return {
        "adaptive_time_mean": table.mean(axis=0),
        "adaptive_road_main": parts["A"],
        "adaptive_interaction": parts["C"].transpose(1, 0, 2).reshape(table.shape[1], -1),
        "adaptive_position_0": table[0],
        "adaptive_position_6": table[table.shape[0] // 2],
        "adaptive_position_11": table[-1],
    }


def _knn_overlap(left: np.ndarray, right: np.ndarray, k: int = 10) -> float:
    def neighbors(matrix: np.ndarray) -> np.ndarray:
        unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        gram = unit @ unit.T
        np.fill_diagonal(gram, -np.inf)
        return np.argpartition(-gram, k, axis=1)[:, :k]

    a = neighbors(left)
    b = neighbors(right)
    overlaps = [len(set(a[i]).intersection(b[i])) / k for i in range(a.shape[0])]
    return float(np.mean(overlaps))


def _cca(left: np.ndarray, right: np.ndarray, rank: int = 8) -> list[float]:
    x = left - left.mean(axis=0)
    y = right - right.mean(axis=0)
    width = min(rank, x.shape[1], y.shape[1], x.shape[0] - 1)
    x = PCA(n_components=width, random_state=42).fit_transform(x)
    y = PCA(n_components=width, random_state=42).fit_transform(y)
    x = x / np.maximum(x.std(axis=0, keepdims=True), 1e-12)
    y = y / np.maximum(y.std(axis=0, keepdims=True), 1e-12)
    _u, singular, _vt = np.linalg.svd((x.T @ y) / (x.shape[0] - 1), full_matrices=False)
    return [float(value) for value in singular]


def _procrustes(left: np.ndarray, right: np.ndarray) -> float:
    x = left - left.mean(axis=0)
    y = right - right.mean(axis=0)
    u, _s, vt = np.linalg.svd(y.T @ x, full_matrices=False)
    aligned = y @ (u @ vt)
    denom = float(np.linalg.norm(x) * np.linalg.norm(aligned))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(x * aligned) / denom)


def _residualize(features: np.ndarray, controls: np.ndarray, folds) -> np.ndarray:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    residual = np.empty_like(features, dtype=np.float64)
    for train, test in folds:
        scaler = StandardScaler().fit(controls[train])
        x_train = scaler.transform(controls[train])
        x_test = scaler.transform(controls[test])
        for column in range(features.shape[1]):
            model = Ridge(alpha=1.0).fit(x_train, features[train, column])
            residual[test, column] = features[test, column] - model.predict(x_test)
    return residual


def run_static() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = build_features()
    targets = scalar_targets(features)
    folds = fold_indices(int(features["road_class_id"].shape[0]))
    rows = [row for row in inventory() if row.get("status") == "completed" and row.get("directory")]
    loaded = []
    parameter_rows = []
    dimension_rows = []
    singular_rows = []
    rank_rows = []
    reconstruction_rows = []
    semantic_rows = []
    for row in rows:
        for kind, path in checkpoint_files(row):
            before = sha256_file(path)
            arrays = load_embeddings(path)
            after = sha256_file(path)
            if before != after:
                raise RuntimeError(f"checkpoint bytes changed while reading {path}")
            if "nid" not in arrays:
                continue
            identity = _identity(row, kind, path, arrays)
            identity["checkpoint_sha256_after_read"] = after
            nid = arrays["nid"]
            if nid.shape != (1406, int(row.get("node_embedding_dim") or nid.shape[1])):
                identity["shape_note"] = f"unexpected nid shape {nid.shape}"
            cosine, euclid = _pair_geometry(nid)
            parameter_rows.append({
                **identity,
                "nid_shape": "x".join(str(item) for item in nid.shape),
                "nid_parameters": int(nid.size),
                "nid_mean": float(nid.mean()),
                "nid_std": float(nid.std()),
                "nid_rms": float(np.sqrt(np.mean(np.square(nid)))),
                "nid_nonfinite": finite_count(nid),
                "adaptive_shape": "" if "adaptive" not in arrays else "x".join(str(item) for item in arrays["adaptive"].shape),
                "adaptive_parameters": 0 if "adaptive" not in arrays else int(arrays["adaptive"].size),
                "adaptive_nonfinite": 0 if "adaptive" not in arrays else finite_count(arrays["adaptive"]),
                **{f"cosine_{key}": value for key, value in cosine.items()},
                **{f"euclidean_{key}": value for key, value in euclid.items()},
                "road_l2_mean": float(np.linalg.norm(nid, axis=1).mean()),
                "road_l2_std": float(np.linalg.norm(nid, axis=1).std()),
            })
            for dim in range(nid.shape[1]):
                column = nid[:, dim]
                dimension_rows.append({
                    **identity,
                    "dimension": dim,
                    "min": float(column.min()),
                    "max": float(column.max()),
                    "mean": float(column.mean()),
                    "std": float(column.std()),
                })
            centered = nid - nid.mean(axis=0)
            standardized = centered / np.maximum(centered.std(axis=0, keepdims=True), 1e-12)
            for name, matrix in (("raw_svd", nid), ("centered_pca", centered), ("column_standardized", standardized)):
                spectrum = _spectrum(matrix)
                rank_rows.append({
                    **identity,
                    "matrix": name,
                    "effective_rank": spectrum["effective_rank"],
                    "effective_rank_definition": "exp(entropy of squared-singular-value shares)",
                    "stable_rank": spectrum["stable_rank"],
                    "stable_rank_definition": "frobenius_squared / spectral_squared",
                    "participation_ratio": spectrum["participation_ratio"],
                    "participation_ratio_definition": "(sum lambda)^2 / sum lambda^2, lambda=singular_value^2",
                    "condition_number": spectrum["condition_number"],
                    **{f"dimensions_for_{level}": _threshold(spectrum["cumulative"], level) for level in (0.8, 0.9, 0.95, 0.99)},
                })
                for index, value in enumerate(spectrum["singular_values"], start=1):
                    singular_rows.append({
                        **identity,
                        "matrix": name,
                        "component": index,
                        "singular_value": float(value),
                        "variance_share": float(spectrum["share"][index - 1]),
                        "cumulative_share": float(spectrum["cumulative"][index - 1]),
                    })
            mean = nid.mean(axis=0)
            _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
            scores = _u * singular
            for k in RANKS:
                recon = scores[:, :k] @ vt[:k] + mean
                error = recon - nid
                per_road = np.linalg.norm(error, axis=1) / np.maximum(np.linalg.norm(nid, axis=1), 1e-12)
                reconstruction_rows.append({
                    **identity,
                    "components": k,
                    "relative_frobenius": float(np.linalg.norm(error) / max(np.linalg.norm(nid), 1e-12)),
                    "mean_road_cosine": float(np.mean(np.sum(recon * nid, axis=1) / np.maximum(np.linalg.norm(recon, axis=1) * np.linalg.norm(nid, axis=1), 1e-12))),
                    "mean_relative_l2": float(per_road.mean()),
                    **{
                        f"class_{class_id}_relative_l2": float(per_road[features["road_class_id"] == class_id].mean())
                        for class_id in range(4)
                    },
                })
            for component in range(min(8, scores.shape[1])):
                for name in CORE_TARGETS:
                    target = targets[name]
                    semantic_rows.append({
                        **identity,
                        "component": component + 1,
                        "variance_share": float(np.square(singular[component]) / np.square(singular).sum()),
                        "target": name,
                        "pearson": float(np.corrcoef(scores[:, component], target)[0, 1]),
                        "spearman": float(np.corrcoef(np.argsort(np.argsort(scores[:, component])), np.argsort(np.argsort(target)))[0, 1]),
                        "sign_note": "PCA sign is arbitrary; compare absolute correlation across models",
                    })
            loaded.append({**identity, "nid": nid, "adaptive": arrays.get("adaptive"), "directory": row["directory"]})
    write_csv(OUT / "nid_parameter_summary.csv", parameter_rows)
    write_csv(OUT / "nid_dimension_statistics.csv", dimension_rows)
    write_csv(OUT / "nid_singular_value_spectrum.csv", singular_rows)
    write_csv(OUT / "nid_effective_rank.csv", rank_rows)
    write_csv(OUT / "nid_pca_reconstruction.csv", reconstruction_rows)
    write_csv(OUT / "nid_component_semantics.csv", semantic_rows)

    regression_rows = []
    classification_rows = []
    confusion_rows = []
    dimension_probe_rows = []
    joint_rows = []
    marginal_rows = []
    residual_rows = []
    similarity_rows = []
    cca_rows = []
    reconstruction_cross = []
    cluster_summary = []
    cluster_assign = []
    cluster_profiles = []
    cluster_stability = []
    primary = [item for item in loaded if item["role"] == "primary" and item["checkpoint"] == "best_by_inflow"]
    attribute_controls = np.column_stack([targets["length"], targets["num_lanes"], targets["in_degree"], targets["out_degree"]])
    flow_controls = np.column_stack([targets["inflow_mean"], targets["inflow_std"]])
    rng = np.random.default_rng(42)
    for item in loaded:
        views = {"nid": item["nid"]}
        if item["adaptive"] is not None:
            views.update(_adaptive_views(item["adaptive"]))
        full = item["role"] == "primary" and item["checkpoint"] == "best_by_inflow"
        target_names = list(targets) if full else list(CORE_TARGETS)
        kinds = ("ridge", "ols", "mean") if full else ("ridge",)
        if full:
            views["nid_shuffled_0"] = item["nid"][rng.permutation(item["nid"].shape[0])]
            views["random_gaussian"] = rng.normal(size=item["nid"].shape)
            views["attributes"] = attribute_controls
            views["flow_statistics"] = flow_controls
        for name, matrix in views.items():
            if name != "nid" and not full and name not in {"adaptive_time_mean", "adaptive_road_main"}:
                continue
            for target_name in target_names:
                for kind in kinds:
                    if kind != "ridge" and name not in {"nid", "adaptive_road_main", "attributes", "flow_statistics", "random_gaussian"}:
                        continue
                    scores, _pred = regress(matrix, targets[target_name], folds, kind=kind)
                    regression_rows.append({**_public(item), "representation": name, "target": target_name, "probe": kind, **scores})
            if full and name == "nid":
                for target_name in ("inflow_mean", "length", "num_lanes", "in_degree"):
                    scores, _pred = regress(matrix, targets[target_name], folds, kind="mlp")
                    regression_rows.append({**_public(item), "representation": name, "target": target_name, "probe": "mlp", **scores})
            if name in {"nid", "adaptive_time_mean", "adaptive_road_main", "flow_statistics", "random_gaussian", "attributes"} or (
                full and name in {"nid_shuffled_0", "adaptive_interaction"}
            ):
                combined = None
                if full and name == "nid" and "adaptive_road_main" in views:
                    combined = np.concatenate([views["nid"], views["adaptive_road_main"]], axis=1)
                for label_name, labels in (("road_class_4", features["road_class_id"]), ("flow_decile", features["flow_decile"] - 1)):
                    matrices = [(name, matrix)]
                    if combined is not None:
                        matrices.append(("nid_plus_adaptive_road_main", combined))
                    for rep_name, rep in matrices:
                        for kind in ("logistic", "majority") if rep_name == "nid" or rep_name.startswith("nid_plus") else ("logistic",):
                            scores, pred, _proba = classify(rep, labels, folds, kind=kind)
                            classification_rows.append({**_public(item), "representation": rep_name, "label": label_name, "probe": kind, **scores})
                            if kind == "logistic" and rep_name in {"nid", "flow_statistics"} and label_name == "road_class_4":
                                for truth in range(4):
                                    for guess in range(4):
                                        confusion_rows.append({
                                            **_public(item),
                                            "representation": rep_name,
                                            "label": label_name,
                                            "true_class": truth,
                                            "predicted_class": guess,
                                            "count": int(np.sum((labels == truth) & (pred == guess))),
                                        })
        if full:
            for rank in (1, 2, 4, 6, 8, 12, 16):
                class_scores, _pred, _proba = classify(item["nid"], features["road_class_id"], folds, kind="logistic", rank=rank)
                mean_scores, _mean_pred = regress(item["nid"], targets["inflow_mean"], folds, kind="ridge", rank=rank)
                dimension_probe_rows.append({**_public(item), "rank": rank, "class_balanced_accuracy": class_scores["balanced_accuracy"], "class_macro_f1": class_scores["macro_f1"], "inflow_mean_r2": mean_scores["r2"]})
            residual = _residualize(item["nid"], flow_controls, folds)
            for target_name in ("length", "num_lanes", "in_degree", "out_degree", "am_pm_ratio", "weekend_weekday_ratio", "peak_to_mean"):
                scores, _pred = regress(residual, targets[target_name], folds, kind="ridge")
                residual_rows.append({**_public(item), "target": target_name, "control": "inflow_mean_and_std", **scores})
            profile_scores = regress_multi(item["nid"], features["normalized_24"], folds)
            raw_profile = regress_multi(item["nid"], features["hourly_mean"], folds)
            residual_profile = regress_multi(residual, features["normalized_24"], folds)
            regression_rows.append({**_public(item), "representation": "nid", "target": "hourly_inflow_mean_curve", "probe": "ridge_per_hour", **raw_profile})
            regression_rows.append({**_public(item), "representation": "nid", "target": "normalized_hourly_curve", "probe": "ridge_per_hour", **profile_scores})
            residual_rows.append({**_public(item), "target": "normalized_hourly_curve", "control": "inflow_mean_and_std", **residual_profile})
            if item["adaptive"] is not None:
                adaptive = _adaptive_views(item["adaptive"])["adaptive_road_main"]
                for rank, label in ((None, "nid16"), (8, "nid8"), (4, "nid4")):
                    for target_name in ("inflow_mean", "inflow_std", "length", "num_lanes", "in_degree", "am_pm_ratio"):
                        alone, alone_pred = regress(item["nid"], targets[target_name], folds, kind="ridge", rank=rank)
                        other, other_pred = regress(adaptive, targets[target_name], folds, kind="ridge")
                        both = _concat_scores(item["nid"], adaptive, targets[target_name], folds, rank)
                        joint_rows.append({**_public(item), "nid": label, "target": target_name, "nid_r2": alone["r2"], "adaptive_r2": other["r2"], "joint_r2": both["r2"], "delta_nid_r2": both["r2"] - other["r2"], "delta_adaptive_r2": both["r2"] - alone["r2"]})
                        if label == "nid16" and target_name == "inflow_mean":
                            marginal_rows.extend(_bootstrap_r2(item, alone_pred, other_pred, both["prediction"], targets[target_name]))
                similarity_rows.append(_similarity_row(item, item["nid"], adaptive, "nid", "adaptive_road_main"))
                cca_rows.extend({**_public(item), "left": "nid", "right": "adaptive_road_main", "component": index + 1, "canonical_correlation": value, "method": "pca8_whitened_cross_covariance"} for index, value in enumerate(_cca(item["nid"], adaptive)))
                reconstruction_cross.append({**_public(item), "source": "nid", "target": "adaptive_road_main", **regress_multi(item["nid"], adaptive, folds)})
                reconstruction_cross.append({**_public(item), "source": "adaptive_road_main", "target": "nid", **regress_multi(adaptive, item["nid"], folds)})
            _cluster_block(item, item["nid"], features, "nid", cluster_summary, cluster_assign, cluster_profiles, cluster_stability)
    for left in primary:
        for right in loaded:
            if left is right or right["checkpoint"] != "best_by_inflow":
                continue
            if right["role"] not in {"primary", "capacity", "penetration", "expert"}:
                continue
            if right["role"] == "capacity" and right["frequency"] != left["frequency"]:
                continue
            if right["role"] in {"penetration", "expert", "primary"} and right["frequency"] != left["frequency"] and not (right["role"] == "primary"):
                pass
            if right["frequency"] != left["frequency"] and right["role"] != "primary":
                continue
            similarity_rows.append(_similarity_row(left, left["nid"], right["nid"], f"{left['group']}:{left['frequency']}:nid", f"{right['group']}:{right['frequency']}:{right['penetration']}:nid"))
    _figures(primary, features, singular_rows, dimension_probe_rows, similarity_rows)
    _monitor(primary)
    write_csv(OUT / "regression_probe_results.csv", regression_rows)
    write_csv(OUT / "classification_probe_results.csv", classification_rows)
    write_csv(OUT / "classification_confusion_matrix.csv", confusion_rows)
    write_csv(OUT / "dimension_probe_results.csv", dimension_probe_rows)
    write_csv(OUT / "joint_probe_results.csv", joint_rows)
    write_csv(OUT / "marginal_information_contribution.csv", marginal_rows)
    write_csv(OUT / "residual_representation_probes.csv", residual_rows)
    write_csv(OUT / "nid_adaptive_similarity.csv", similarity_rows)
    write_csv(OUT / "nid_adaptive_cca.csv", cca_rows)
    write_csv(OUT / "cross_representation_reconstruction.csv", reconstruction_cross)
    write_csv(OUT / "cross_model_nid_similarity.csv", [row for row in similarity_rows if row.get("right", "").endswith(":nid") or ":nid" in str(row.get("right", ""))])
    write_csv(OUT / "clustering_summary.csv", cluster_summary)
    write_csv(OUT / "cluster_assignments.csv", cluster_assign)
    write_csv(OUT / "cluster_daily_profiles.csv", cluster_profiles)
    write_csv(OUT / "cluster_stability.csv", cluster_stability)
    write_csv(OUT / "unavailable_attributes.csv", [{"attribute": key, "status": "unavailable", "reason": value} for key, value in UNAVAILABLE.items()])
    _capacity(loaded, rank_rows, regression_rows, classification_rows, similarity_rows)
    print(f"static audit wrote {OUT} checkpoints={len(loaded)} primary={len(primary)}")


def _public(item: dict) -> dict:
    return {key: item[key] for key in ("group", "role", "frequency", "penetration", "experiment_id", "run_id", "checkpoint", "epoch")}


def _concat_scores(nid, adaptive, target, folds, rank):
    pred = np.full(target.shape, np.nan)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    for train, test in folds:
        scaler_n = StandardScaler().fit(nid[train])
        left_train = scaler_n.transform(nid[train])
        left_test = scaler_n.transform(nid[test])
        if rank is not None:
            width = min(int(rank), left_train.shape[0] - 1, left_train.shape[1])
            pca = PCA(n_components=width, random_state=42).fit(left_train)
            left_train = pca.transform(left_train)
            left_test = pca.transform(left_test)
        scaler_a = StandardScaler().fit(adaptive[train])
        block_train = np.concatenate([left_train, scaler_a.transform(adaptive[train])], axis=1)
        block_test = np.concatenate([left_test, scaler_a.transform(adaptive[test])], axis=1)
        model = Ridge(alpha=1.0).fit(block_train, target[train])
        pred[test] = model.predict(block_test)
    from analysis.mstt_nid_deep_audit.cv_probes import _scores

    scores = _scores(target, pred)
    scores["prediction"] = pred
    return scores


def _bootstrap_r2(item, nid_pred, adaptive_pred, joint_pred, truth) -> list[dict]:
    rng = np.random.default_rng(42)
    rows = []
    n = truth.shape[0]
    draws = {name: [] for name in ("nid", "adaptive", "joint")}
    sources = {"nid": nid_pred, "adaptive": adaptive_pred, "joint": joint_pred}
    for _ in range(200):
        index = rng.integers(0, n, n)
        for name, pred in sources.items():
            draws[name].append(_r2(truth[index], pred[index]))
    for name, values in draws.items():
        array = np.asarray(values)
        rows.append({**_public(item), "score": name, "r2_mean": float(array.mean()), "r2_p05": float(np.quantile(array, 0.05)), "r2_p95": float(np.quantile(array, 0.95))})
    return rows


def _r2(truth, pred) -> float:
    center = truth - truth.mean()
    denom = float(np.square(center).sum())
    if denom == 0.0:
        return float("nan")
    return float(1.0 - np.square(truth - pred).sum() / denom)


def _similarity_row(item, left, right, left_name, right_name) -> dict:
    shuffled = right[np.random.default_rng(42).permutation(right.shape[0])]
    return {
        **_public(item),
        "left": left_name,
        "right": right_name,
        "linear_cka": linear_cka(left, right),
        "shuffled_linear_cka": linear_cka(left, shuffled),
        "procrustes_cosine": _procrustes(left, right),
        "knn10_overlap": _knn_overlap(left, right),
        "mean_cca": float(np.mean(_cca(left, right))),
    }


def _cluster_block(item, matrix, features, name, summary, assign, profiles, stability) -> None:
    labels_true = features["road_class_id"]
    deciles = features["flow_decile"]
    for k in CLUSTER_K:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(matrix)
        sizes = np.bincount(labels)
        silhouette = float("nan")
        if int(sizes.min()) > 1:
            silhouette = float(silhouette_score(matrix, labels))
        summary.append({
            **_public(item),
            "representation": name,
            "algorithm": "kmeans",
            "k": k,
            "silhouette": silhouette,
            "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
            "ari_class4": float(adjusted_rand_score(labels_true, labels)),
            "nmi_class4": float(normalized_mutual_info_score(labels_true, labels)),
            "ari_decile": float(adjusted_rand_score(deciles, labels)),
            "nmi_decile": float(normalized_mutual_info_score(deciles, labels)),
            "min_size": int(np.bincount(labels).min()),
            "max_size": int(np.bincount(labels).max()),
        })
        if k in {4, 8, 10}:
            for road, label in enumerate(labels):
                assign.append({**_public(item), "representation": name, "algorithm": "kmeans", "k": k, "road_index": road, "cluster": int(label)})
        if k == 4:
            for cluster in range(4):
                mask = labels == cluster
                profile = features["hourly_mean"][mask].mean(axis=0)
                for hour, value in enumerate(profile):
                    profiles.append({**_public(item), "cluster": cluster, "hour": hour, "mean_inflow": float(value), "roads": int(mask.sum()), "mean_train_inflow": float(features["mean"][mask, 0].mean())})
            agreements = []
            reference = labels
            for seed in range(5):
                other = KMeans(n_clusters=4, n_init=10, random_state=seed).fit_predict(matrix)
                agreements.append(float(adjusted_rand_score(reference, other)))
            stability.append({**_public(item), "algorithm": "kmeans", "k": 4, "mean_ari_across_seeds": float(np.mean(agreements))})
    if name == "nid":
        hier = AgglomerativeClustering(n_clusters=4).fit_predict(matrix)
        summary.append({
            **_public(item),
            "representation": name,
            "algorithm": "agglomerative",
            "k": 4,
            "silhouette": float(silhouette_score(matrix, hier)),
            "davies_bouldin": float(davies_bouldin_score(matrix, hier)),
            "calinski_harabasz": float(calinski_harabasz_score(matrix, hier)),
            "ari_class4": float(adjusted_rand_score(labels_true, hier)),
            "nmi_class4": float(normalized_mutual_info_score(labels_true, hier)),
            "ari_decile": float(adjusted_rand_score(deciles, hier)),
            "nmi_decile": float(normalized_mutual_info_score(deciles, hier)),
            "min_size": int(np.bincount(hier).min()),
            "max_size": int(np.bincount(hier).max()),
        })


def _figures(primary, features, singular_rows, dimension_rows, similarity_rows) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    if not primary:
        return
    plt.figure(figsize=(7, 4))
    for item in primary:
        chosen = [row for row in singular_rows if row["run_id"] == item["run_id"] and row["checkpoint"] == item["checkpoint"] and row["matrix"] == "centered_pca"]
        plt.plot([row["component"] for row in chosen], [row["variance_share"] for row in chosen], marker="o", label=item["frequency"])
    plt.xlabel("component")
    plt.ylabel("variance share")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "singular_value_spectrum.png", dpi=120)
    plt.close()
    plt.figure(figsize=(7, 4))
    for item in primary:
        chosen = [row for row in singular_rows if row["run_id"] == item["run_id"] and row["matrix"] == "centered_pca"]
        plt.plot([row["component"] for row in chosen], [row["cumulative_share"] for row in chosen], marker="o", label=item["frequency"])
    plt.xlabel("component")
    plt.ylabel("cumulative variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "pca_cumulative_variance.png", dpi=120)
    plt.close()
    focus = primary[0]
    corr = np.corrcoef(focus["nid"], rowvar=False)
    plt.figure(figsize=(5, 4))
    plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar()
    plt.title(f"NID dimension correlation {focus['frequency']}")
    plt.tight_layout()
    plt.savefig(figure_dir / "nid_dimension_correlation.png", dpi=120)
    plt.close()
    xy = PCA(n_components=2, random_state=42).fit_transform(focus["nid"])
    plt.figure(figsize=(6, 5))
    plt.scatter(xy[:, 0], xy[:, 1], c=features["mean"][:, 0], s=8, cmap="viridis")
    plt.colorbar(label="train inflow mean")
    plt.tight_layout()
    plt.savefig(figure_dir / "pca_colored_by_inflow.png", dpi=120)
    plt.close()
    embedding = TSNE(n_components=2, random_state=42, perplexity=30, init="pca").fit_transform(focus["nid"])
    plt.figure(figsize=(6, 5))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=features["road_class_id"], s=8, cmap="tab10")
    plt.tight_layout()
    plt.savefig(figure_dir / "tsne_colored_by_class.png", dpi=120)
    plt.close()
    if dimension_rows:
        plt.figure(figsize=(7, 4))
        for item in primary:
            chosen = [row for row in dimension_rows if row["run_id"] == item["run_id"]]
            plt.plot([row["rank"] for row in chosen], [row["class_balanced_accuracy"] for row in chosen], marker="o", label=item["frequency"])
        plt.xlabel("PCA rank inside the training fold")
        plt.ylabel("four-class balanced accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(figure_dir / "rank_versus_classification.png", dpi=120)
        plt.close()
    own = [row for row in similarity_rows if row.get("right") == "adaptive_road_main"]
    if own:
        plt.figure(figsize=(8, 4))
        plt.bar([f"{row['group']}-{row['frequency']}" for row in own], [float(row["linear_cka"]) for row in own])
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("linear CKA")
        plt.tight_layout()
        plt.savefig(figure_dir / "nid_adaptive_cka.png", dpi=120)
        plt.close()


def _monitor(primary) -> None:
    import csv as csvlib

    rows = []
    for item in primary:
        path = Path(item["directory"]) / "monitoring" / "update_modules.csv"
        if not path.is_file():
            continue
        buckets = {"early": [], "middle": [], "late": []}
        with path.open(encoding="utf-8", newline="") as handle:
            for record in csvlib.DictReader(handle):
                if record.get("module") != "embedding.node_embedding":
                    continue
                epoch = int(record["epoch_index"])
                phase = "early" if epoch < 20 else "late" if epoch >= 80 else "middle"
                buckets[phase].append(record)
        adaptive_path = path
        for phase, records in buckets.items():
            if not records:
                continue
            def mean_field(name: str) -> float:
                return float(np.mean([float(record[name]) for record in records]))

            rows.append({
                **_public(item),
                "phase": phase,
                "steps": len(records),
                "grad_norm_raw": mean_field("grad_norm_raw"),
                "grad_norm_used": mean_field("grad_norm_used"),
                "update_norm": mean_field("update_norm"),
                "relative_update": mean_field("relative_update"),
                "weight_norm_before": mean_field("weight_norm_before"),
                "source": adaptive_path.as_posix(),
            })
    write_csv(OUT / "nid_parameter_update_summary.csv", rows)


def _capacity(loaded, rank_rows, regression_rows, classification_rows, similarity_rows) -> None:
    from analysis.mstt_nid_deep_audit.common import read_json

    rows = []
    for item in loaded:
        if item["checkpoint"] != "best_by_inflow":
            continue
        metrics = read_json(Path(item["directory"]) / "test_sampling_metrics.json") or {}
        rank = next((row for row in rank_rows if row["run_id"] == item["run_id"] and row["checkpoint"] == "best_by_inflow" and row["matrix"] == "centered_pca" and row["frequency"] == item["frequency"] and row["group"] == item["group"]), {})
        probe = next((row for row in regression_rows if row["run_id"] == item["run_id"] and row["group"] == item["group"] and row["representation"] == "nid" and row["target"] == "inflow_mean" and row["probe"] == "ridge"), {})
        classes = next((row for row in classification_rows if row["run_id"] == item["run_id"] and row["group"] == item["group"] and row["representation"] == "nid" and row["label"] == "road_class_4" and row["probe"] == "logistic"), {})
        similar = next((row for row in similarity_rows if row["run_id"] == item["run_id"] and row["group"] == item["group"] and row.get("right") == "adaptive_road_main"), {})
        rows.append({
            **_public(item),
            "centered_effective_rank": rank.get("effective_rank", ""),
            "dimensions_for_0.9": rank.get("dimensions_for_0.9", ""),
            "inflow_mean_r2": probe.get("r2", ""),
            "class4_balanced_accuracy": classes.get("balanced_accuracy", ""),
            "cka_adaptive_road_main": similar.get("linear_cka", ""),
            "test_inflow_mae": (metrics.get("mean") or {}).get("inflow_mae", ""),
            "comparison_note": "groups differ in d_model and data band; this is not a single-factor causal contrast",
        })
    write_csv(OUT / "capacity_comparison.csv", rows)


if __name__ == "__main__":
    from analysis.mstt_nid_deep_audit.common import ensure_cpu_environment

    ensure_cpu_environment()
    run_static()
