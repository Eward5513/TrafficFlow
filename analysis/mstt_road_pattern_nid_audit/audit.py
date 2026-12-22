#!/usr/bin/env python3
"""CPU-only audit of Xuancheng26 road-flow patterns and MSTT node embeddings.

Reads shared full-day labels and finished checkpoints. Does not train MSTT,
does not write into datasets or result run directories, and does not use a GPU.
Large arrays stay under the data-disk cache. CSV summaries are written here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

CODE = Path("/home/tzhang174/TrafficFlow")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

DATA = Path("/data5/tzhang174/TrafficFlow/xuancheng26")
SHARED = DATA / "training_data_3s/shared"
SEQ = SHARED / "sequence_targets_12step"
RESULTS = DATA / "training_results_3s/datasets"
CACHE = DATA / "training_results_3s/operations/mstt_road_pattern_nid_audit"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_road_pattern_nid_audit")
FIG = OUT / "figures"

CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
KS = (2, 3, 4, 5, 6, 8, 10, 12, 16)
SEEDS = (0, 1, 2, 3, 4)
PRIMARY = "state_aux_gate_d128_projected_all"
PERIODS = ("30min", "1h", "2h", "day")
PRIMARY_RUNS = {
    "30min": "20261117T144759_1e0955e2",
    "1h": "20261117T144759_4361df93",
    "2h": "20261117T144759_12c97223",
    "day": "20261117T144759_c9a19f09",
}
SUPPLEMENT = (
    ("p10_p20", "state_aux_gate_d128_projected_all", None),
    ("p5_p15", "state_aux_gate_d128_projected_all_train_sampling43_zscore_clip50_monitor", None),
)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fields:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _fmt(row.get(key)) for key in fields})


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return str(number)
        return format(number, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head() -> str:
    return subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip()


def load_split():
    manifest = json.loads((SHARED / "split_manifest.json").read_text(encoding="utf-8"))
    return manifest


def load_edges():
    rows = list(csv.DictReader((SHARED / "node_mapping.csv").open(encoding="utf-8")))
    rows.sort(key=lambda row: int(row["node_index"]))
    return [row["edge_id"] for row in rows]


def load_full(split: str, days: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cubes = []
    weekdays = []
    edge_ref = None
    channels = None
    for day in days:
        path = SEQ / split / f"{day}.npz"
        with np.load(path) as payload:
            cube = np.asarray(payload["full_raw"], dtype=np.float64)
            edges = [str(item) for item in payload["edge_ids"].tolist()]
            names = [str(item) for item in payload["channels"].tolist()]
            weekday = int(payload["day_index"])
        if cube.shape != (288, 1406, 4):
            raise RuntimeError(f"{path} shape {cube.shape}")
        if channels is None:
            channels = names
            edge_ref = edges
        elif names != channels or edges != edge_ref:
            raise RuntimeError(f"{path} channels or edge order differ")
        if not np.isfinite(cube).all():
            raise RuntimeError(f"{path} has non-finite values")
        cubes.append(cube)
        weekdays.append(weekday)
    return np.stack(cubes, axis=0), np.asarray(weekdays, dtype=np.int64), edge_ref


def quantiles(values: np.ndarray) -> dict[str, float]:
    qs = np.quantile(values, [0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    return {"p25": float(qs[0]), "median": float(qs[1]), "p75": float(qs[2]), "p90": float(qs[3]), "p95": float(qs[4]), "p99": float(qs[5])}


def road_feature_table(train: np.ndarray, weekdays: np.ndarray, edges: list[str]) -> list[dict]:
    weekend = weekdays >= 5
    rows = []
    for channel, name in enumerate(CHANNELS):
        values = train[:, :, :, channel]
        flat = values.reshape(-1, values.shape[-1])
        mean = flat.mean(axis=0)
        std = flat.std(axis=0, ddof=1)
        q = {key: np.quantile(flat, prob, axis=0) for key, prob in (("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))}
        zero = np.mean(flat == 0.0, axis=0)
        nonzero = np.divide(flat.sum(axis=0), np.maximum((flat != 0).sum(axis=0), 1))
        wd = values[~weekend].reshape(-1, values.shape[-1]).mean(axis=0) if np.any(~weekend) else np.full(mean.shape, np.nan)
        we = values[weekend].reshape(-1, values.shape[-1]).mean(axis=0) if np.any(weekend) else np.full(mean.shape, np.nan)
        for road in range(mean.shape[0]):
            cv = float(std[road] / mean[road]) if mean[road] > 1e-6 else None
            rows.append({
                "node_index": road,
                "edge_id": edges[road],
                "channel": name,
                "mean": float(mean[road]),
                "std": float(std[road]),
                "min": float(flat[:, road].min()),
                "max": float(flat[:, road].max()),
                **{key: float(q[key][road]) for key in q},
                "iqr": float(q["p75"][road] - q["p25"][road]),
                "zero_ratio": float(zero[road]),
                "nonzero_mean": float(nonzero[road]),
                "cv": cv,
                "cv_defined": cv is not None,
                "weekday_mean": float(wd[road]),
                "weekend_mean": float(we[road]),
                "weekend_minus_weekday": float(we[road] - wd[road]),
                "n_slots": int(flat.shape[0]),
                "n_days": int(values.shape[0]),
            })
    return rows


def inflow_matrix(rows: list[dict]) -> dict[str, np.ndarray]:
    selected = [row for row in rows if row["channel"] == "inflow"]
    selected.sort(key=lambda row: int(row["node_index"]))
    return {key: np.asarray([row[key] if row[key] != "" else np.nan for row in selected], dtype=np.float64) for key in ("mean", "std", "zero_ratio", "p95", "weekday_mean", "weekend_mean")}


def concentration_rows(mean: np.ndarray, total: np.ndarray) -> list[dict]:
    order = np.argsort(-total)
    sorted_total = total[order]
    cumulative = np.cumsum(sorted_total)
    grand = float(total.sum())
    rows = []
    for fraction in (0.01, 0.05, 0.10, 0.20, 0.40, 0.50):
        count = max(1, int(round(fraction * len(total))))
        rows.append({
            "fraction_of_roads": fraction,
            "road_count": count,
            "flow_share": float(cumulative[count - 1] / grand) if grand else None,
            "mean_of_selected_road_means": float(mean[order[:count]].mean()),
        })
    return rows


def decile_rows(mean: np.ndarray, std: np.ndarray, total: np.ndarray) -> tuple[np.ndarray, list[dict], list[dict]]:
    order = np.argsort(mean, kind="mergesort")
    groups = np.array_split(order, 10)
    labels = np.empty(len(mean), dtype=np.int64)
    rows = []
    boundaries = []
    for index, members in enumerate(groups):
        labels[members] = index
        rows.append({
            "decile": index,
            "road_count": int(len(members)),
            "mean_min": float(mean[members].min()),
            "mean_max": float(mean[members].max()),
            "mean_of_means": float(mean[members].mean()),
            "mean_std": float(std[members].mean()),
            "flow_share": float(total[members].sum() / total.sum()),
        })
        boundaries.append({"decile": index, "upper_mean": float(mean[members].max()), "repeated_with_previous": index > 0 and float(mean[members].max()) == float(mean[groups[index - 1]].max()) and float(mean[members].min()) == float(mean[groups[index - 1]].min())})
    return labels, rows, boundaries


def profiles(cube: np.ndarray) -> dict[str, np.ndarray]:
    # cube [D,T,N,C]
    return {
        "mean": cube.mean(axis=0),
        "median": np.median(cube, axis=0),
        "std": cube.std(axis=0, ddof=1),
        "p25": np.quantile(cube, 0.25, axis=0),
        "p75": np.quantile(cube, 0.75, axis=0),
        "zero_ratio": np.mean(cube == 0.0, axis=0),
        "n_days": np.full(cube.shape[1:], cube.shape[0], dtype=np.int64),
    }


def safe_shape(curve: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """curve [T,N]. Returns normalized [T,N] and valid mask [N]."""
    mean = curve.mean(axis=0)
    std = curve.std(axis=0, ddof=0)
    if mode == "divmean":
        valid = mean > 0.05
        scale = np.where(valid, mean, 1.0)
        shaped = curve / scale
    else:
        valid = std > 1e-3
        scale = np.where(valid, std, 1.0)
        center = np.where(valid, mean, 0.0)
        shaped = (curve - center) / scale
    shaped[:, ~valid] = 0.0
    return shaped, valid


def cluster_family(features: np.ndarray, mask: np.ndarray | None = None) -> tuple[list[dict], dict[int, np.ndarray]]:
    rows = []
    labels = {}
    data = features if mask is None else features[mask]
    if len(data) < 30:
        return rows, labels
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    for k in KS:
        seed_labels = []
        scores = []
        for seed in SEEDS:
            model = KMeans(n_clusters=k, n_init=10, random_state=seed)
            pred = model.fit_predict(scaled)
            seed_labels.append(pred)
            if len(set(pred)) < 2:
                scores.append((np.nan, np.nan, np.nan))
                continue
            scores.append((
                float(silhouette_score(scaled, pred)),
                float(davies_bouldin_score(scaled, pred)),
                float(calinski_harabasz_score(scaled, pred)),
            ))
        stacked = np.stack(seed_labels)
        pair = []
        for left in range(len(SEEDS)):
            for right in range(left + 1, len(SEEDS)):
                pair.append(float(adjusted_rand_score(stacked[left], stacked[right])))
        counts = np.bincount(seed_labels[0], minlength=k)
        sil = np.nanmean([item[0] for item in scores])
        rows.append({
            "k": k,
            "silhouette_mean": None if not np.isfinite(sil) else float(sil),
            "davies_bouldin_mean": float(np.nanmean([item[1] for item in scores])),
            "calinski_harabasz_mean": float(np.nanmean([item[2] for item in scores])),
            "seed_ari_mean": float(np.mean(pair)) if pair else None,
            "min_cluster_count": int(counts.min()),
            "max_cluster_count": int(counts.max()),
            "n_roads": int(len(data)),
        })
        labels[k] = seed_labels[0]
    return rows, labels


def choose_k(rows: list[dict]) -> int | None:
    eligible = [row for row in rows if row["silhouette_mean"] is not None and row["min_cluster_count"] >= 20]
    if not eligible:
        eligible = [row for row in rows if row["silhouette_mean"] is not None]
    if not eligible:
        return None
    best = max(row["silhouette_mean"] for row in eligible)
    near = [row for row in eligible if row["silhouette_mean"] >= best - 0.02]
    near.sort(key=lambda row: (-(row["seed_ari_mean"] or -1), row["k"]))
    return int(near[0]["k"])


def expand_labels(labels: np.ndarray, mask: np.ndarray | None, n: int) -> np.ndarray:
    if mask is None:
        return labels.astype(np.int64)
    full = np.full(n, -1, dtype=np.int64)
    full[mask] = labels
    return full


def upper_corr(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    idx = np.triu_indices(left.shape[0], k=1)
    a = left[idx]
    b = right[idx]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(a, b)[0, 1])
    spearman = float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    return pearson, spearman


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    unit = vectors / norm
    return unit @ unit.T


def difference_matrix(values: np.ndarray) -> np.ndarray:
    return -np.abs(values[:, None] - values[None, :])


def effective_rank(values: np.ndarray) -> float:
    singular = np.linalg.svd(values, compute_uv=False)
    total = singular.sum()
    if total <= 0:
        return 0.0
    prob = singular / total
    entropy = -np.sum(prob * np.log(prob + 1e-30))
    return float(np.exp(entropy))


def neighbor_metrics(space: np.ndarray, reference: np.ndarray, cluster: np.ndarray, means: np.ndarray, curves: np.ndarray) -> list[dict]:
    space_sim = cosine_matrix(space)
    ref_sim = cosine_matrix(reference)
    np.fill_diagonal(space_sim, -np.inf)
    np.fill_diagonal(ref_sim, -np.inf)
    rows = []
    n = len(space)
    for k in (5, 10, 20):
        pred = np.argpartition(-space_sim, k, axis=1)[:, :k]
        truth = np.argpartition(-ref_sim, k, axis=1)[:, :k]
        overlap = []
        same = []
        mean_gap = []
        curve_gap = []
        random_same = []
        rng = np.random.default_rng(k)
        for road in range(n):
            pred_set = set(pred[road].tolist())
            truth_set = set(truth[road].tolist())
            overlap.append(len(pred_set & truth_set) / k)
            same.append(np.mean(cluster[list(pred_set)] == cluster[road]) if cluster[road] >= 0 else np.nan)
            mean_gap.append(np.mean(np.abs(means[list(pred_set)] - means[road])))
            selected = curves[:, [road, *pred[road].tolist()]].T
            curve_gap.append(1.0 - float(np.mean(cosine_matrix(selected)[0, 1:])))
            draw = rng.choice(n - 1, size=k, replace=False)
            draw = np.where(draw >= road, draw + 1, draw)
            random_same.append(np.mean(cluster[draw] == cluster[road]) if cluster[road] >= 0 else np.nan)
        rows.append({
            "k": k,
            "topk_overlap": float(np.nanmean(overlap)),
            "same_cluster_fraction": float(np.nanmean(same)),
            "random_same_cluster_fraction": float(np.nanmean(random_same)),
            "neighbor_mean_abs_flow_gap": float(np.nanmean(mean_gap)),
            "neighbor_curve_cosine_distance": float(np.nanmean(curve_gap)),
        })
    return rows


def load_checkpoint_embeddings(path: Path) -> dict[str, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    nid = state["embedding.node_embedding.weight"].detach().float().numpy()
    tod = state["embedding.tod_embedding.weight"].detach().float().numpy()
    dow = state["embedding.dow_embedding.weight"].detach().float().numpy()
    adaptive = state["adaptive.adaptive_embedding"].detach().float().numpy()
    return {
        "nid": nid,
        "tod": tod,
        "dow": dow,
        "adaptive": adaptive,
        "epoch": int(payload.get("epoch", -1)),
        "selection_rule": str(payload.get("selection_rule") or "legacy_best_checkpoint"),
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    numerator = np.linalg.norm(xty, ord="fro") ** 2
    denominator = np.linalg.norm(xtx, ord="fro") * np.linalg.norm(yty, ord="fro")
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def ridge_alpha(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    alphas = np.logspace(-3, 3, 7)
    fold = KFold(n_splits=3, shuffle=True, random_state=seed)
    best_alpha, best_score = alphas[0], np.inf
    for alpha in alphas:
        losses = []
        for train_index, valid_index in fold.split(x):
            model = Ridge(alpha=float(alpha))
            model.fit(x[train_index], y[train_index])
            pred = model.predict(x[valid_index])
            losses.append(np.mean((pred - y[valid_index]) ** 2))
        score = float(np.mean(losses))
        if score < best_score:
            best_alpha, best_score = float(alpha), score
    return best_alpha


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    var = float(np.var(y_true))
    r2 = float("nan") if var == 0 else float(1.0 - np.mean(error ** 2) / var)
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        spearman = float("nan")
    else:
        spearman = float(np.corrcoef(np.argsort(np.argsort(y_true)), np.argsort(np.argsort(y_pred)))[0, 1])
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": spearman}


def profile_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    # [n, 288]
    mae = float(np.mean(np.abs(y_pred - y_true)))
    cos = []
    corr = []
    peak = []
    for row_true, row_pred in zip(y_true, y_pred):
        denom = np.linalg.norm(row_true) * np.linalg.norm(row_pred)
        cos.append(float(np.dot(row_true, row_pred) / denom) if denom else np.nan)
        if np.std(row_true) == 0 or np.std(row_pred) == 0:
            corr.append(np.nan)
        else:
            corr.append(float(np.corrcoef(row_true, row_pred)[0, 1]))
        peak.append(abs(int(np.argmax(row_true)) - int(np.argmax(row_pred))) / 12.0)
    return {"curve_mae": mae, "curve_cosine": float(np.nanmean(cos)), "curve_corr": float(np.nanmean(corr)), "peak_hour_abs_error": float(np.nanmean(peak))}


def fit_predict_regression(x_train, y_train, x_test, kind: str, seed: int):
    if kind == "ridge":
        alpha = ridge_alpha(x_train, y_train, seed)
        model = Ridge(alpha=alpha)
        model.fit(x_train, y_train)
        return model.predict(x_test)
    model = MLPRegressor(hidden_layer_sizes=(32,), activation="relu", early_stopping=True, validation_fraction=0.2, max_iter=80, random_state=seed)
    model.fit(x_train, y_train)
    return model.predict(x_test)


def fit_predict_class(x_train, y_train, x_test, kind: str, seed: int):
    if kind == "logistic":
        model = LogisticRegression(max_iter=300)
        model.fit(x_train, y_train)
        return model.predict(x_test)
    model = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", early_stopping=True, validation_fraction=0.2, max_iter=80, random_state=seed)
    model.fit(x_train, y_train)
    return model.predict(x_test)


def run_dir(period: str, experiment: str, run_id: str, rate: str = "p5_p15") -> Path:
    from data_root import resolve_training
    return resolve_training(RESULTS / f"variable_{period}_p5_p15".replace("p5_p15", rate) / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all" / rate / experiment / "seed_42" / run_id)


def discover_run(period: str, experiment: str, rate: str) -> str | None:
    if experiment == PRIMARY and rate == "p5_p15":
        return PRIMARY_RUNS[period]
    root = RESULTS / f"variable_{period}_{rate}" / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all" / rate / experiment / "seed_42"
    if not root.is_dir():
        return None
    candidates = [path for path in root.iterdir() if (path / "best_checkpoint.pt").is_file() and (path / "test_sampling_metrics.json").is_file()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda path: path.name)[-1].name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest_split = load_split()
    edges = load_edges()
    train_days = list(manifest_split["training_days"])
    val_days = list(manifest_split["validation_days"])
    test_days = list(manifest_split["test_days"])
    train, train_wd, seq_edges = load_full("train", train_days)
    val, val_wd, _ = load_full("validation", val_days)
    test, test_wd, _ = load_full("test", test_days)
    if seq_edges != edges:
        raise RuntimeError("sequence edge_ids do not match shared node_mapping.csv")
    qc = []
    qc.append({"check": "node_count", "status": "pass" if len(edges) == 1406 else "fail", "detail": len(edges)})
    qc.append({"check": "channels", "status": "pass", "detail": list(CHANNELS)})
    qc.append({"check": "train_shape", "status": "pass" if train.shape == (20, 288, 1406, 4) else "fail", "detail": list(train.shape)})
    qc.append({"check": "finite_train", "status": "pass" if np.isfinite(train).all() else "fail", "detail": ""})

    rows = road_feature_table(train, train_wd, edges)
    write_csv(OUT / "road_statistics.csv", rows)
    inflow = np.asarray([row["mean"] for row in rows if row["channel"] == "inflow"])
    inflow_std = np.asarray([row["std"] for row in rows if row["channel"] == "inflow"])
    inflow_zero = np.asarray([row["zero_ratio"] for row in rows if row["channel"] == "inflow"])
    total = train[:, :, :, 0].sum(axis=(0, 1))
    conc = concentration_rows(inflow, total)
    for row in conc:
        row["channel"] = "inflow"
    write_csv(OUT / "road_flow_concentration.csv", conc)
    deciles, decile_table, boundaries = decile_rows(inflow, inflow_std, total)
    write_csv(OUT / "road_flow_deciles.csv", decile_table + [{"decile": item["decile"], "road_count": "", "mean_min": "", "mean_max": item["upper_mean"], "mean_of_means": "", "mean_std": "", "flow_share": "", "note": "boundary_repeated" if item["repeated_with_previous"] else "boundary"} for item in boundaries])

    prof = profiles(train)
    np.save(CACHE / "train_inflow_mean_tod.npy", prof["mean"][:, :, 0])
    np.save(CACHE / "train_inflow_std_tod.npy", prof["std"][:, :, 0])
    weekend = train_wd >= 5
    weekday_profile = train[~weekend, :, :, 0].mean(axis=0)
    weekend_profile = train[weekend, :, :, 0].mean(axis=0) if np.any(weekend) else np.zeros_like(weekday_profile)
    shape_div, valid_div = safe_shape(prof["mean"][:, :, 0], "divmean")
    shape_z, valid_z = safe_shape(prof["mean"][:, :, 0], "zscore")
    scale = np.column_stack([
        inflow, inflow_std, np.asarray([row["median"] for row in rows if row["channel"] == "inflow"]),
        np.asarray([row["p95"] for row in rows if row["channel"] == "inflow"]), inflow_zero,
        np.asarray([row["weekday_mean"] for row in rows if row["channel"] == "inflow"]),
        np.asarray([row["weekend_mean"] for row in rows if row["channel"] == "inflow"]),
    ])
    families = {
        "scale": (StandardScaler().fit_transform(scale), None),
        "shape_divmean": (shape_div.T[valid_div], valid_div),
        "shape_zscore": (shape_z.T[valid_z], valid_z),
        "combined": (np.column_stack([StandardScaler().fit_transform(scale), shape_div.T, (~valid_div).astype(np.float64)]), None),
    }
    metric_rows = []
    chosen = {}
    assignment = {"node_index": np.arange(1406), "edge_id": edges}
    for name, (features, mask) in families.items():
        summary, label_map = cluster_family(features)
        for row in summary:
            row["family"] = name
            metric_rows.append(row)
        k = choose_k(summary)
        chosen[name] = k
        if k is None:
            continue
        full = expand_labels(label_map[k], mask, 1406)
        assignment[name] = full
    write_csv(OUT / "road_clustering_metrics.csv", metric_rows)
    assign_rows = []
    for road in range(1406):
        assign_rows.append({
            "node_index": road,
            "edge_id": edges[road],
            "flow_decile": int(deciles[road]),
            "scale_cluster": int(assignment.get("scale", np.full(1406, -1))[road]),
            "shape_divmean_cluster": int(assignment.get("shape_divmean", np.full(1406, -1))[road]),
            "shape_zscore_cluster": int(assignment.get("shape_zscore", np.full(1406, -1))[road]),
            "combined_cluster": int(assignment.get("combined", np.full(1406, -1))[road]),
            "shape_divmean_valid": bool(valid_div[road]),
            "shape_zscore_valid": bool(valid_z[road]),
        })
    write_csv(OUT / "road_cluster_assignments.csv", assign_rows)

    profile_rows = []
    for family in ("scale", "shape_divmean", "combined"):
        labels = assignment.get(family)
        if labels is None:
            continue
        for label in sorted(set(labels.tolist())):
            members = np.where(labels == label)[0]
            curve = prof["mean"][:, members, 0].mean(axis=1) if len(members) else np.zeros(288)
            norm = curve / curve.mean() if curve.mean() > 1e-8 else np.zeros(288)
            profile_rows.append({
                "family": family,
                "cluster": int(label),
                "road_count": int(len(members)),
                "mean_inflow": float(inflow[members].mean()) if len(members) else None,
                "mean_std": float(inflow_std[members].mean()) if len(members) else None,
                "mean_zero_ratio": float(inflow_zero[members].mean()) if len(members) else None,
                "curve_mean": "|".join(format(float(item), ".6g") for item in curve),
                "curve_normalized": "|".join(format(float(item), ".6g") for item in norm),
            })
    write_csv(OUT / "road_cluster_profiles.csv", profile_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for row in profile_rows:
        if row["family"] != "shape_divmean":
            continue
        axes[0].plot([float(item) for item in row["curve_mean"].split("|")], label=f"c{row['cluster']} n={row['road_count']}")
        axes[1].plot([float(item) for item in row["curve_normalized"].split("|")], label=f"c{row['cluster']}")
    axes[0].set_title("shape clusters, raw inflow")
    axes[1].set_title("shape clusters, mean-normalized")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "road_cluster_profiles.png", dpi=120)
    plt.close(fig)
    order = np.argsort(-inflow)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    axes[0].hist(inflow, bins=40)
    axes[0].set_title("road mean inflow")
    axes[1].plot(np.sort(inflow)[::-1])
    axes[1].set_title("roads ranked by mean inflow")
    share = np.cumsum(total[order]) / total.sum()
    axes[2].plot(np.arange(1, 1407) / 1406, share)
    axes[2].set_title("cumulative inflow share")
    fig.tight_layout()
    fig.savefig(FIG / "road_flow_distribution.png", dpi=120)
    plt.close(fig)

    # Stability on train halves and val/test, using the chosen K from the full training set.
    stability = []
    weekday_ids = np.where(train_wd < 5)[0]
    weekend_ids = np.where(train_wd >= 5)[0]
    half_a = np.concatenate([weekday_ids[: len(weekday_ids) // 2], weekend_ids[: len(weekend_ids) // 2]])
    half_b = np.concatenate([weekday_ids[len(weekday_ids) // 2 :], weekend_ids[len(weekend_ids) // 2 :]])
    def road_mean(index):
        return train[index, :, :, 0].mean(axis=(0, 1))
    def road_curve(index):
        return train[index, :, :, 0].mean(axis=0)
    mean_a, mean_b = road_mean(half_a), road_mean(half_b)
    curve_a, curve_b = road_curve(half_a), road_curve(half_b)
    stability.append({
        "comparison": "train_half_a_vs_b",
        "pearson_mean": float(np.corrcoef(mean_a, mean_b)[0, 1]),
        "spearman_mean": float(np.corrcoef(np.argsort(np.argsort(mean_a)), np.argsort(np.argsort(mean_b)))[0, 1]),
        "mean_curve_cosine": float(np.mean([np.dot(curve_a[:, i], curve_b[:, i]) / (np.linalg.norm(curve_a[:, i]) * np.linalg.norm(curve_b[:, i]) + 1e-12) for i in range(1406)])),
    })
    for family in ("scale", "shape_divmean", "combined"):
        k = chosen.get(family)
        if not k:
            continue
        if family == "scale":
            feat_a = StandardScaler().fit_transform(np.column_stack([mean_a, curve_a.std(axis=0)]))
            feat_b = StandardScaler().fit_transform(np.column_stack([mean_b, curve_b.std(axis=0)]))
        elif family == "shape_divmean":
            feat_a, mask_a = safe_shape(curve_a, "divmean")
            feat_b, mask_b = safe_shape(curve_b, "divmean")
            common = mask_a & mask_b & valid_div
            feat_a = feat_a.T[common]
            feat_b = feat_b.T[common]
        else:
            feat_a = np.column_stack([mean_a, curve_a.T])
            feat_b = np.column_stack([mean_b, curve_b.T])
            common = np.ones(1406, dtype=bool)
        lab_a = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(feat_a))
        lab_b = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(feat_b))
        stability.append({
            "comparison": f"train_half_cluster_{family}",
            "k": k,
            "adjusted_rand": float(adjusted_rand_score(lab_a, lab_b)),
            "nmi": float(normalized_mutual_info_score(lab_a, lab_b)),
            "n_roads": int(len(lab_a)),
        })
    for split_name, cube in (("validation", val), ("test", test)):
        other_mean = cube[:, :, :, 0].mean(axis=(0, 1))
        other_curve = cube[:, :, :, 0].mean(axis=0)
        train_curve = prof["mean"][:, :, 0]
        cos = [float(np.dot(train_curve[:, i], other_curve[:, i]) / (np.linalg.norm(train_curve[:, i]) * np.linalg.norm(other_curve[:, i]) + 1e-12)) for i in range(1406)]
        stability.append({
            "comparison": f"train_vs_{split_name}",
            "pearson_mean": float(np.corrcoef(inflow, other_mean)[0, 1]),
            "spearman_mean": float(np.corrcoef(np.argsort(np.argsort(inflow)), np.argsort(np.argsort(other_mean)))[0, 1]),
            "mean_curve_cosine": float(np.mean(cos)),
        })
    write_csv(OUT / "road_pattern_stability.csv", stability)

    # Embeddings and probes use the primary 30min checkpoint as the detailed case,
    # then repeat geometry/neighbor/CKA for the other finished standard runs.
    runs = []
    for period, run_id in PRIMARY_RUNS.items():
        runs.append({"period": period, "rate": "p5_p15", "experiment": PRIMARY, "run_id": run_id, "role": "legacy_inflow_best"})
    for rate, experiment, _ in SUPPLEMENT:
        for period in PERIODS:
            run_id = discover_run(period, experiment, rate)
            if run_id:
                runs.append({"period": period, "rate": rate, "experiment": experiment, "run_id": run_id, "role": "legacy_inflow_best"})
    qc.append({"check": "dual_checkpoint", "status": "missing", "detail": "finished standard runs have best_checkpoint.pt only; loss-selected weights were not saved"})
    qc.append({"check": "p5_p35", "status": "missing", "detail": "no completed all_sp_c MSTT checkpoint under a p5_p35 dataset"})

    embedding_rows = []
    similarity_rows = []
    neighbor_rows = []
    cluster_rows = []
    stored = {}
    curve = prof["mean"][:, :, 0]
    for spec in runs:
        path = RESULTS / f"variable_{spec['period']}_{spec['rate']}" / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all" / spec["rate"] / spec["experiment"] / "seed_42" / spec["run_id"] / "best_checkpoint.pt"
        if not path.is_file():
            qc.append({"check": "checkpoint", "status": "missing", "detail": str(path)})
            continue
        emb = load_checkpoint_embeddings(path)
        nid = emb["nid"]
        adaptive = emb["adaptive"]
        if nid.shape[0] != 1406 or adaptive.shape[1] != 1406:
            raise RuntimeError(f"{path} embedding rows {nid.shape} {adaptive.shape}")
        key = f"{spec['rate']}|{spec['experiment']}|{spec['period']}"
        vectors = {
            "nid": nid,
            "adaptive_mean": adaptive.mean(axis=0),
            "adaptive_last": adaptive[-1],
            "adaptive_flat": adaptive.transpose(1, 0, 2).reshape(1406, -1),
            "nid_adaptive_mean": np.concatenate([nid, adaptive.mean(axis=0)], axis=1),
        }
        stored[key] = vectors
        singular = np.linalg.svd(nid, compute_uv=False)
        pca = PCA().fit(nid)
        embedding_rows.append({
            "experiment": spec["experiment"], "rate": spec["rate"], "period": spec["period"], "run_id": spec["run_id"],
            "checkpoint_sha256": sha256_file(path), "epoch_index": emb["epoch"], "selection_rule": emb["selection_rule"],
            "nid_shape": "x".join(str(item) for item in nid.shape),
            "tod_shape": "x".join(str(item) for item in emb["tod"].shape),
            "dow_shape": "x".join(str(item) for item in emb["dow"].shape),
            "adaptive_shape": "x".join(str(item) for item in adaptive.shape),
            "adaptive_axis": "relative_input_window_not_absolute_tod",
            "nid_dim_mean": float(nid.mean()), "nid_dim_std": float(nid.std()),
            "nid_l2_mean": float(np.linalg.norm(nid, axis=1).mean()),
            "nid_effective_rank": effective_rank(nid),
            "nid_pca_top2_variance": float(pca.explained_variance_ratio_[:2].sum()),
            "nid_top_singular": float(singular[0]),
        })
        stat_mats = {
            "mean_inflow": difference_matrix(inflow),
            "stat_scale": cosine_matrix(StandardScaler().fit_transform(scale)),
            "raw_curve": cosine_matrix(curve.T),
            "shape_curve": cosine_matrix(shape_div.T),
        }
        for vector_name, matrix in vectors.items():
            sim = cosine_matrix(matrix)
            for stat_name, stat in stat_mats.items():
                pearson, spearman = upper_corr(sim, stat)
                similarity_rows.append({"run": key, "representation": vector_name, "statistic": stat_name, "pearson": pearson, "spearman": spearman})
            if vector_name in {"nid", "adaptive_mean", "nid_adaptive_mean"} and spec["experiment"] == PRIMARY and spec["rate"] == "p5_p15" and spec["period"] == "30min":
                for row in neighbor_metrics(matrix, shape_div.T, assignment["shape_divmean"], inflow, curve):
                    row.update({"run": key, "representation": vector_name, "reference": "shape_divmean"})
                    neighbor_rows.append(row)
                for family in ("scale", "shape_divmean", "combined"):
                    labels = assignment[family]
                    usable = labels >= 0
                    for normalized in (False, True):
                        data = matrix[usable]
                        if normalized:
                            data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-12)
                        pred = KMeans(n_clusters=chosen[family], n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(data))
                        cluster_rows.append({
                            "run": key, "representation": vector_name, "normalized": normalized, "family": family, "k": chosen[family],
                            "adjusted_rand": float(adjusted_rand_score(labels[usable], pred)),
                            "nmi": float(normalized_mutual_info_score(labels[usable], pred)),
                        })
    write_csv(OUT / "embedding_summary.csv", embedding_rows)
    write_csv(OUT / "embedding_similarity_metrics.csv", similarity_rows)
    write_csv(OUT / "embedding_neighbor_metrics.csv", neighbor_rows)
    write_csv(OUT / "embedding_cluster_metrics.csv", cluster_rows)

    primary_key = f"p5_p15|{PRIMARY}|30min"
    primary = stored[primary_key]
    # PCA figure for the primary NID.
    coords = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(primary["nid"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sc = axes[0].scatter(coords[:, 0], coords[:, 1], c=np.log1p(inflow), s=6, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="log1p mean inflow")
    axes[1].scatter(coords[:, 0], coords[:, 1], c=assignment["shape_divmean"], s=6, cmap="tab10")
    axes[0].set_title("NID PCA by inflow")
    axes[1].set_title("NID PCA by shape cluster")
    fig.tight_layout()
    fig.savefig(FIG / "nid_pca_30min.png", dpi=120)
    plt.close(fig)

    # Probes on the primary 30min checkpoint.
    representations = {
        "constant": np.ones((1406, 1)),
        "nid": primary["nid"],
        "adaptive_mean": primary["adaptive_mean"],
        "nid_adaptive_mean": primary["nid_adaptive_mean"],
    }
    rng = np.random.default_rng(0)
    for seed in range(5):
        representations[f"random_{seed}"] = rng.normal(size=primary["nid"].shape)
        representations[f"shuffled_nid_{seed}"] = primary["nid"][rng.permutation(1406)]
    pca_reps = {}
    targets = {
        "mean_inflow": inflow,
        "std_inflow": inflow_std,
        "p95_inflow": np.asarray([row["p95"] for row in rows if row["channel"] == "inflow"]),
        "zero_ratio": inflow_zero,
        "weekday_mean": np.asarray([row["weekday_mean"] for row in rows if row["channel"] == "inflow"]),
        "weekend_mean": np.asarray([row["weekend_mean"] for row in rows if row["channel"] == "inflow"]),
    }
    reg_rows = []
    control_rows = []
    profile_rows_out = []
    outer = KFold(n_splits=5, shuffle=True, random_state=0)
    core_reps = ["constant", "nid", "adaptive_mean", "nid_adaptive_mean", "random_0", "shuffled_nid_0"]
    for rep_name in core_reps:
        x = representations[rep_name]
        for target_name, target in targets.items():
            for scale_name, y0 in (("raw", target), ("log1p", np.log1p(np.maximum(target, 0.0)))):
                for kind in ("ridge", "mlp"):
                    scores = []
                    for fold, (train_index, test_index) in enumerate(outer.split(x)):
                        scaler_x = StandardScaler().fit(x[train_index])
                        scaler_y = StandardScaler().fit(y0[train_index].reshape(-1, 1))
                        xt = scaler_x.transform(x[train_index])
                        xv = scaler_x.transform(x[test_index])
                        yt = scaler_y.transform(y0[train_index].reshape(-1, 1)).ravel()
                        pred = fit_predict_regression(xt, yt, xv, kind, fold)
                        pred = scaler_y.inverse_transform(pred.reshape(-1, 1)).ravel()
                        scores.append(regression_scores(y0[test_index], pred))
                    summary = {key: float(np.nanmean([item[key] for item in scores])) for key in scores[0]}
                    summary.update({"representation": rep_name, "target": target_name, "scale": scale_name, "model": kind, "mae_std": float(np.nanstd([item["mae"] for item in scores], ddof=1))})
                    reg_rows.append(summary)
                    if rep_name.startswith("random") or rep_name.startswith("shuffled") or rep_name in {"constant", "nid"}:
                        control_rows.append(summary)
        # profile probes
        for profile_name, profile in (("raw_curve", curve.T), ("shape_curve", shape_div.T)):
            for kind in ("ridge", "mlp"):
                fold_scores = []
                for fold, (train_index, test_index) in enumerate(outer.split(x)):
                    scaler_x = StandardScaler().fit(x[train_index])
                    pred = fit_predict_regression(scaler_x.transform(x[train_index]), profile[train_index], scaler_x.transform(x[test_index]), kind, fold)
                    fold_scores.append(profile_scores(profile[test_index], pred))
                summary = {key: float(np.nanmean([item[key] for item in fold_scores])) for key in fold_scores[0]}
                summary.update({"representation": rep_name, "target": profile_name, "model": kind})
                profile_rows_out.append(summary)
    # dimension-matched adaptive PCA inside each fold, one scalar target
    for target_name in ("mean_inflow",):
        y0 = targets[target_name]
        scores = []
        for fold, (train_index, test_index) in enumerate(outer.split(primary["adaptive_mean"])):
            pca = PCA(n_components=16, random_state=0).fit(primary["adaptive_mean"][train_index])
            x_train = pca.transform(primary["adaptive_mean"][train_index])
            x_test = pca.transform(primary["adaptive_mean"][test_index])
            scaler_x = StandardScaler().fit(x_train)
            scaler_y = StandardScaler().fit(y0[train_index].reshape(-1, 1))
            pred = fit_predict_regression(scaler_x.transform(x_train), scaler_y.transform(y0[train_index].reshape(-1, 1)).ravel(), scaler_x.transform(x_test), "ridge", fold)
            pred = scaler_y.inverse_transform(pred.reshape(-1, 1)).ravel()
            scores.append(regression_scores(y0[test_index], pred))
        reg_rows.append({"representation": "adaptive_mean_pca16", "target": target_name, "scale": "raw", "model": "ridge", **{key: float(np.nanmean([item[key] for item in scores])) for key in scores[0]}})
    write_csv(OUT / "embedding_probe_regression.csv", reg_rows)
    write_csv(OUT / "embedding_probe_profile_prediction.csv", profile_rows_out)
    write_csv(OUT / "embedding_probe_random_controls.csv", control_rows)

    class_rows = []
    class_targets = {
        "flow_decile": deciles,
        "scale_cluster": assignment["scale"],
        "shape_cluster": assignment["shape_divmean"],
        "combined_cluster": assignment["combined"],
    }
    for rep_name in ("constant", "nid", "adaptive_mean", "nid_adaptive_mean", "random_0", "shuffled_nid_0"):
        x = representations[rep_name] if rep_name != "constant" else np.ones((1406, 1))
        for target_name, labels in class_targets.items():
            usable = labels >= 0
            xx = x[usable]
            yy = labels[usable]
            if len(set(yy.tolist())) < 2:
                continue
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            for kind in ("logistic", "mlp"):
                acc, bacc, f1s = [], [], []
                for fold, (train_index, test_index) in enumerate(splitter.split(xx, yy)):
                    scaler_x = StandardScaler().fit(xx[train_index])
                    pred = fit_predict_class(scaler_x.transform(xx[train_index]), yy[train_index], scaler_x.transform(xx[test_index]), kind, fold)
                    acc.append(accuracy_score(yy[test_index], pred))
                    bacc.append(balanced_accuracy_score(yy[test_index], pred))
                    f1s.append(f1_score(yy[test_index], pred, average="macro"))
                class_rows.append({
                    "representation": rep_name, "target": target_name, "model": kind,
                    "accuracy": float(np.mean(acc)), "balanced_accuracy": float(np.mean(bacc)), "macro_f1": float(np.mean(f1s)),
                    "accuracy_std": float(np.std(acc, ddof=1)),
                })
    write_csv(OUT / "embedding_probe_classification.csv", class_rows)

    # Error analysis for the four primary frequencies, pooling five test seeds.
    error_quantile = []
    error_cluster = []
    error_tod = []
    error_hour = []
    error_conc = []
    prior_rows = []
    # peak bins from the training network-mean curve
    network = prof["mean"][:, :, 0].mean(axis=1)
    low_thr, high_thr = np.quantile(network, [1 / 3, 2 / 3])
    for period, run_id in PRIMARY_RUNS.items():
        pred_root = RESULTS / f"variable_{period}_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15" / PRIMARY / "seed_42" / run_id / "predictions"
        sums = {name: np.zeros(1406) for name in ("abs", "sq", "signed", "y", "yabs", "count", "under", "over")}
        slot_abs = np.zeros(288)
        slot_y = np.zeros(288)
        slot_n = np.zeros(288)
        hour_abs = np.zeros((10, 24))
        hour_y = np.zeros((10, 24))
        hour_n = np.zeros((10, 24))
        prior_abs = {name: 0.0 for name in ("mean", "median", "tod_mean", "tod_median")}
        prior_y = 0.0
        road_prior_abs = np.zeros(1406)
        road_mstt_abs = np.zeros(1406)
        sample_abs = []
        for seed in (42, 43, 44, 45, 46):
            path = pred_root / f"seed_{seed}" / "test.npz"
            with np.load(path) as payload:
                pred = np.asarray(payload["pred_raw"], dtype=np.float64)[:, 0, :, 0]
                true = np.asarray(payload["y_raw"], dtype=np.float64)[:, 0, :, 0]
                slots = np.asarray(payload["target_slot"], dtype=np.int64)
            err = pred - true
            sums["abs"] += np.abs(err).sum(axis=0)
            sums["sq"] += (err ** 2).sum(axis=0)
            sums["signed"] += err.sum(axis=0)
            sums["y"] += true.sum(axis=0)
            sums["yabs"] += np.abs(true).sum(axis=0)
            sums["count"] += err.shape[0]
            sums["under"] += (pred < true).sum(axis=0)
            sums["over"] += (pred > true).sum(axis=0)
            for row_index, slot in enumerate(slots):
                slot_abs[slot] += np.abs(err[row_index]).sum()
                slot_y[slot] += np.abs(true[row_index]).sum()
                slot_n[slot] += true.shape[1]
                hour = int(slot) // 12
                for decile in range(10):
                    members = deciles == decile
                    hour_abs[decile, hour] += np.abs(err[row_index, members]).sum()
                    hour_y[decile, hour] += np.abs(true[row_index, members]).sum()
                    hour_n[decile, hour] += int(members.sum())
            road_mean = train[:, :, :, 0].mean(axis=(0, 1))
            road_median = np.median(train[:, :, :, 0], axis=(0, 1))
            tod_mean = prof["mean"][slots, :, 0]
            tod_median = prof["median"][slots, :, 0]
            prior_abs["mean"] += np.abs(road_mean - true).sum()
            prior_abs["median"] += np.abs(road_median - true).sum()
            prior_abs["tod_mean"] += np.abs(tod_mean - true).sum()
            prior_abs["tod_median"] += np.abs(tod_median - true).sum()
            prior_y += np.abs(true).sum()
            road_prior_abs += np.abs(tod_median - true).sum(axis=0)
            road_mstt_abs += np.abs(err).sum(axis=0)
            if seed == 42:
                sample_abs.append(np.abs(err).ravel())
        count = sums["count"]
        mae = sums["abs"] / count
        for decile in range(10):
            members = deciles == decile
            yabs = float(sums["yabs"][members].sum())
            error_quantile.append({
                "period": period, "channel": "inflow", "decile": decile, "road_count": int(members.sum()),
                "sample_count": int(count[members].sum()), "true_mean": float(sums["y"][members].sum() / count[members].sum()),
                "mae": float(sums["abs"][members].sum() / count[members].sum()),
                "rmse": float(np.sqrt(sums["sq"][members].sum() / count[members].sum())),
                "wape": None if yabs == 0 else float(sums["abs"][members].sum() / yabs),
                "mean_signed_error": float(sums["signed"][members].sum() / count[members].sum()),
                "underestimate_fraction": float(sums["under"][members].sum() / count[members].sum()),
                "overestimate_fraction": float(sums["over"][members].sum() / count[members].sum()),
                "absolute_error_share": float(sums["abs"][members].sum() / sums["abs"].sum()),
                "flow_share": float(sums["yabs"][members].sum() / sums["yabs"].sum()),
            })
        for family in ("scale", "shape_divmean", "combined"):
            labels = assignment[family]
            for label in sorted(set(labels.tolist())):
                members = labels == label
                yabs = float(sums["yabs"][members].sum())
                error_cluster.append({
                    "period": period, "family": family, "cluster": int(label), "road_count": int(members.sum()),
                    "mae": float(sums["abs"][members].sum() / max(count[members].sum(), 1)),
                    "wape": None if yabs == 0 else float(sums["abs"][members].sum() / yabs),
                    "mean_signed_error": float(sums["signed"][members].sum() / max(count[members].sum(), 1)),
                    "absolute_error_share": float(sums["abs"][members].sum() / sums["abs"].sum()),
                })
        for slot in range(288):
            error_tod.append({
                "period": period, "slot": slot, "hour": slot // 12,
                "regime": "low" if network[slot] <= low_thr else "high" if network[slot] > high_thr else "mid",
                "mae": None if slot_n[slot] == 0 else float(slot_abs[slot] / slot_n[slot]),
                "wape": None if slot_y[slot] == 0 else float(slot_abs[slot] / slot_y[slot]),
                "sample_count": int(slot_n[slot]),
                "absolute_error": float(slot_abs[slot]),
            })
        for decile in range(10):
            for hour in range(24):
                error_hour.append({
                    "period": period, "decile": decile, "hour": hour,
                    "mae": None if hour_n[decile, hour] == 0 else float(hour_abs[decile, hour] / hour_n[decile, hour]),
                    "wape": None if hour_y[decile, hour] == 0 else float(hour_abs[decile, hour] / hour_y[decile, hour]),
                    "absolute_error_share": float(hour_abs[decile, hour] / sums["abs"].sum()),
                    "sample_count": int(hour_n[decile, hour]),
                })
        order_err = np.argsort(-mae)
        cumulative = np.cumsum(mae[order_err])
        for fraction in (0.01, 0.05, 0.10, 0.20, 0.40, 0.50):
            count_roads = max(1, int(round(fraction * 1406)))
            error_conc.append({"period": period, "grain": "road", "fraction": fraction, "error_share": float(cumulative[count_roads - 1] / cumulative[-1])})
        order_slot = np.argsort(-slot_abs)
        cumulative_slot = np.cumsum(slot_abs[order_slot])
        for fraction in (0.01, 0.05, 0.10, 0.20, 0.40, 0.50):
            count_slots = max(1, int(round(fraction * 288)))
            error_conc.append({"period": period, "grain": "network_slot", "fraction": fraction, "error_share": float(cumulative_slot[count_slots - 1] / cumulative_slot[-1])})
        mstt_mae = float(sums["abs"].sum() / count.sum())
        prior_rows.append({
            "period": period,
            "mstt_mae": mstt_mae,
            "prior_mean_mae": float(prior_abs["mean"] / prior_y * (sums["yabs"].sum() / count.sum())),
            "prior_median_mae": float(prior_abs["median"] / count.sum()),
            "prior_tod_mean_mae": float(prior_abs["tod_mean"] / count.sum()),
            "prior_tod_median_mae": float(prior_abs["tod_median"] / count.sum()),
            "road_mae_pearson_vs_tod_median": float(np.corrcoef(road_mstt_abs, road_prior_abs)[0, 1]),
        })
        # The prior MAE above uses sum(abs)/n_samples for median/tod. mean prior used a mistaken scale.
        # Recompute all four the same way: sum(abs) / n_road_time.
        n_obs = float(count.sum())
        prior_rows[-1]["prior_mean_mae"] = float(prior_abs["mean"] / n_obs)
        prior_rows[-1]["prior_median_mae"] = float(prior_abs["median"] / n_obs)
        prior_rows[-1]["prior_tod_mean_mae"] = float(prior_abs["tod_mean"] / n_obs)
        prior_rows[-1]["prior_tod_median_mae"] = float(prior_abs["tod_median"] / n_obs)
    write_csv(OUT / "error_by_road_flow_quantile.csv", error_quantile)
    write_csv(OUT / "error_by_road_cluster.csv", error_cluster)
    write_csv(OUT / "error_by_tod.csv", error_tod)
    write_csv(OUT / "error_by_road_flow_and_hour.csv", error_hour)
    write_csv(OUT / "error_concentration.csv", error_conc)
    write_csv(OUT / "historical_prior_comparison.csv", prior_rows)
    heat = np.zeros((10, 24))
    for row in error_hour:
        if row["period"] == "30min" and row["mae"] is not None:
            heat[int(row["decile"]), int(row["hour"])] = row["mae"]
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(heat, aspect="auto", origin="lower")
    ax.set_xlabel("hour")
    ax.set_ylabel("inflow decile")
    ax.set_title("30min test inflow MAE")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(FIG / "error_decile_hour_30min.png", dpi=120)
    plt.close(fig)

    cross = []
    keys = list(stored)
    for left in range(len(keys)):
        for right in range(left + 1, len(keys)):
            a = stored[keys[left]]["nid"]
            b = stored[keys[right]]["nid"]
            cross.append({
                "left": keys[left], "right": keys[right],
                "linear_cka": linear_cka(a, b),
                "similarity_pearson": upper_corr(cosine_matrix(a), cosine_matrix(b))[0],
                "topk10_overlap": neighbor_metrics(a, b, assignment["shape_divmean"], inflow, curve)[1]["topk_overlap"],
            })
    write_csv(OUT / "embedding_cross_run_consistency.csv", cross)

    headline = {
        "train_days": train_days,
        "validation_days": val_days,
        "test_days": test_days,
        "chosen_k": chosen,
        "concentration": conc,
        "deciles": decile_table,
        "stability": stability,
        "primary_similarity": [row for row in similarity_rows if row["run"] == primary_key and row["representation"] == "nid"],
        "primary_neighbors": [row for row in neighbor_rows if row["representation"] == "nid"],
        "primary_cluster": [row for row in cluster_rows if row["representation"] == "nid"],
        "probe_mean_inflow": [row for row in reg_rows if row["target"] == "mean_inflow" and row["scale"] == "raw"],
        "class_shape": [row for row in class_rows if row["target"] == "shape_cluster"],
        "priors": prior_rows,
        "error_decile_30min": [row for row in error_quantile if row["period"] == "30min"],
        "weekend_train_days": int(np.sum(train_wd >= 5)),
        "weekday_train_days": int(np.sum(train_wd < 5)),
        "shape_valid_roads": int(valid_div.sum()),
        "zero_cv_roads": int(sum(row["cv"] is None for row in rows if row["channel"] == "inflow")),
        "inflow_mean_min": float(inflow.min()),
        "inflow_mean_max": float(inflow.max()),
        "inflow_mean_median": float(np.median(inflow)),
    }
    (OUT / "headline.json").write_text(json.dumps(headline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "code_commit": git_head(),
        "dataset": "xuancheng26 training_data_3s shared sequence_targets_12step",
        "physical_version": "independent_fcd_v1",
        "channels": list(CHANNELS),
        "label_shape": "full_raw [288,1406,4]",
        "window_slots_per_day": 277,
        "node_mapping": str(SHARED / "node_mapping.csv"),
        "split_manifest": str(SHARED / "split_manifest.json"),
        "primary_experiment": PRIMARY,
        "primary_runs": PRIMARY_RUNS,
        "runs": runs,
        "holiday_note": "2023-04-05 is the Qingming public holiday and is a Wednesday in the weekday encoding. Clusters use calendar weekday, not a workday calendar.",
        "dual_checkpoint": "not present on the finished standard runs",
        "cache": str(CACHE),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chosen_k": chosen, "qc": qc, "primary_similarity": headline["primary_similarity"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
