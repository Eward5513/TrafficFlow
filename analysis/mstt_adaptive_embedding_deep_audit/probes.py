"""Road-level probes. Scalers and rank choices are fit inside each training fold."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler


def _regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if truth.size < 2 or float(np.std(truth)) == 0.0:
        r2 = float("nan")
        spearman = float("nan")
    else:
        r2 = float(r2_score(truth, pred))
        spearman = float(np.corrcoef(np.argsort(np.argsort(truth)), np.argsort(np.argsort(pred)))[0, 1])
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(np.sqrt(np.mean(np.square(truth - pred)))),
        "r2": r2,
        "spearman": spearman,
    }


def _fit_ridge(x_train, y_train, x_test, seed: int):
    alphas = np.array([0.1, 1.0, 10.0, 100.0])
    # A three-way split of the training fold chooses the penalty.
    rng = np.random.default_rng(seed)
    order = rng.permutation(x_train.shape[0])
    cut = max(1, int(order.size * 0.8))
    inner, hold = order[:cut], order[cut:]
    if hold.size == 0:
        hold = inner[-1:]
        inner = inner[:-1]
    best_alpha, best_score = alphas[0], -np.inf
    for alpha in alphas:
        model = Ridge(alpha=float(alpha))
        model.fit(x_train[inner], y_train[inner])
        score = r2_score(y_train[hold], model.predict(x_train[hold])) if np.std(y_train[hold]) else -np.inf
        if score > best_score:
            best_alpha, best_score = alpha, score
    model = Ridge(alpha=float(best_alpha))
    model.fit(x_train, y_train)
    return model.predict(x_test), int(1)


def _project(train: np.ndarray, test: np.ndarray, rank: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    width = min(int(rank), train.shape[0] - 1, train.shape[1])
    pca = PCA(n_components=width, random_state=seed)
    return pca.fit_transform(train), pca.transform(test)


def cross_validate_regression(
    features: np.ndarray,
    target: np.ndarray,
    *,
    kind: str,
    seed: int = 0,
    folds: int = 5,
    rank: int | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    index = np.nonzero(valid)[0]
    if index.size < folds * 2:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "spearman": float("nan"), "folds": 0, "converged": False, "n": int(index.size)}
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    pred = np.full(y.shape, np.nan)
    converged = True
    iterations = []
    for fold, (train_pos, test_pos) in enumerate(splitter.split(index)):
        train_index = index[train_pos]
        test_index = index[test_pos]
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_index])
        x_test = scaler.transform(x[test_index])
        if rank is not None:
            x_train, x_test = _project(x_train, x_test, rank, seed + fold)
        if kind == "ridge":
            pred[test_index], n_iter = _fit_ridge(x_train, y[train_index], x_test, seed + fold)
            iterations.append(n_iter)
        elif kind == "constant":
            pred[test_index] = float(y[train_index].mean())
            iterations.append(1)
        elif kind == "mlp":
            model = MLPRegressor(hidden_layer_sizes=(32,), max_iter=80, early_stopping=True, random_state=seed + fold)
            model.fit(x_train, y[train_index])
            pred[test_index] = model.predict(x_test)
            iterations.append(int(model.n_iter_))
            if int(model.n_iter_) >= 80:
                converged = False
        else:
            raise ValueError(kind)
    scores = _regression_scores(y[index], pred[index])
    scores.update(folds=folds, converged=converged, n=int(index.size), max_iterations=int(max(iterations) if iterations else 0))
    return scores


def cross_validate_classification(features: np.ndarray, labels: np.ndarray, *, kind: str, seed: int = 0, folds: int = 5) -> dict[str, float]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    valid = np.isfinite(x).all(axis=1)
    index = np.nonzero(valid)[0]
    classes, counts = np.unique(y[index], return_counts=True)
    if classes.size < 2 or int(counts.min()) < folds:
        return {"balanced_accuracy": float("nan"), "macro_f1": float("nan"), "folds": 0, "converged": False, "n": int(index.size)}
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pred = np.empty(y.shape, dtype=y.dtype)
    converged = True
    for fold, (train_pos, test_pos) in enumerate(splitter.split(index, y[index])):
        train_index = index[train_pos]
        test_index = index[test_pos]
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_index])
        x_test = scaler.transform(x[test_index])
        if kind == "logistic":
            model = LogisticRegression(max_iter=300)
            model.fit(x_train, y[train_index])
            pred[test_index] = model.predict(x_test)
        elif kind == "majority":
            values, freq = np.unique(y[train_index], return_counts=True)
            pred[test_index] = values[int(np.argmax(freq))]
        elif kind == "mlp":
            model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=80, early_stopping=True, random_state=seed + fold)
            model.fit(x_train, y[train_index])
            pred[test_index] = model.predict(x_test)
            if int(model.n_iter_) >= 80:
                converged = False
        else:
            raise ValueError(kind)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y[index], pred[index])),
        "macro_f1": float(f1_score(y[index], pred[index], average="macro")),
        "folds": folds,
        "converged": converged,
        "n": int(index.size),
    }


def out_of_fold_prediction(features: np.ndarray, target: np.ndarray, *, seed: int = 0, folds: int = 5) -> np.ndarray:
    """Predict every row from a model that did not train on that row. Target may have many columns."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    pred = np.zeros_like(y)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_index, test_index in splitter.split(x):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_index])
        x_test = scaler.transform(x[test_index])
        model = Ridge(alpha=1.0)
        model.fit(x_train, y[train_index])
        pred[test_index] = model.predict(x_test)
    return pred
