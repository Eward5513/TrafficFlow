"""One shared five-fold road split for every representation.

Preprocessing is fit on the training fold only. Ridge uses a fixed penalty
of 1. The split is not re-drawn for classification, so a rare class can be
absent from a fold; that fold is recorded instead of being redrawn.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42
FOLDS = 5


def fold_indices(n_rows: int = 1406) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return [(train, test) for train, test in splitter.split(np.arange(n_rows))]


def _scores(truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    if truth.size < 2 or float(np.std(truth)) == 0.0:
        r2 = float("nan")
        pearson = float("nan")
        spearman = float("nan")
    else:
        r2 = float(r2_score(truth, pred))
        pearson = float(np.corrcoef(truth, pred)[0, 1])
        spearman = float(np.corrcoef(np.argsort(np.argsort(truth)), np.argsort(np.argsort(pred)))[0, 1])
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(np.sqrt(np.mean(np.square(truth - pred)))),
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
    }


def _scale(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(test)


def _maybe_pca(train: np.ndarray, test: np.ndarray, rank: int | None) -> tuple[np.ndarray, np.ndarray]:
    if rank is None:
        return train, test
    width = min(int(rank), train.shape[0] - 1, train.shape[1])
    if width < 1:
        return train, test
    pca = PCA(n_components=width, random_state=SEED)
    return pca.fit_transform(train), pca.transform(test)


def regress(
    features: np.ndarray,
    target: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    kind: str,
    rank: int | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    pred = np.full(y.shape, np.nan)
    for train, test in folds:
        x_train, x_test = _scale(x[train], x[test])
        x_train, x_test = _maybe_pca(x_train, x_test, rank)
        if kind == "ridge":
            model = Ridge(alpha=1.0)
            model.fit(x_train, y[train])
            pred[test] = model.predict(x_test)
        elif kind == "ols":
            model = LinearRegression()
            model.fit(x_train, y[train])
            pred[test] = model.predict(x_test)
        elif kind == "mlp":
            model = MLPRegressor(hidden_layer_sizes=(32,), max_iter=80, early_stopping=True, random_state=SEED)
            model.fit(x_train, y[train])
            pred[test] = model.predict(x_test)
        elif kind == "mean":
            pred[test] = float(np.mean(y[train]))
        else:
            raise ValueError(kind)
    return _scores(y, pred), pred


def regress_multi(
    features: np.ndarray,
    target: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    rank: int | None = None,
) -> dict[str, float]:
    """Mean per-column R² of a multi-output ridge. Columns are not pooled into one R²."""
    y = np.asarray(target, dtype=np.float64)
    column_r2 = []
    for column in range(y.shape[1]):
        scores, _pred = regress(features, y[:, column], folds, kind="ridge", rank=rank)
        column_r2.append(scores["r2"])
    values = np.asarray(column_r2, dtype=np.float64)
    return {
        "r2": float(np.nanmean(values)),
        "r2_min": float(np.nanmin(values)),
        "r2_max": float(np.nanmax(values)),
        "columns": int(y.shape[1]),
        "mae": float("nan"),
        "rmse": float("nan"),
        "pearson": float("nan"),
        "spearman": float("nan"),
    }


def classify(
    features: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    kind: str,
    rank: int | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    pred = np.full(y.shape, -1)
    probability = np.full((y.shape[0], int(np.max(y)) + 1), np.nan)
    failed = 0
    for train, test in folds:
        x_train, x_test = _scale(x[train], x[test])
        x_train, x_test = _maybe_pca(x_train, x_test, rank)
        train_labels = y[train]
        if np.unique(train_labels).size < 2:
            failed += 1
            pred[test] = int(train_labels[0])
            continue
        if kind == "logistic":
            model = LogisticRegression(max_iter=400)
            model.fit(x_train, train_labels)
            pred[test] = model.predict(x_test)
            proba = model.predict_proba(x_test)
            for column, label in enumerate(model.classes_):
                probability[test, int(label)] = proba[:, column]
        elif kind == "mlp":
            model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=80, early_stopping=True, random_state=SEED)
            model.fit(x_train, train_labels)
            pred[test] = model.predict(x_test)
        elif kind == "majority":
            values, counts = np.unique(train_labels, return_counts=True)
            pred[test] = values[int(np.argmax(counts))]
        else:
            raise ValueError(kind)
    known = pred >= 0
    scores = {
        "accuracy": float(accuracy_score(y[known], pred[known])),
        "balanced_accuracy": float(balanced_accuracy_score(y[known], pred[known])),
        "macro_f1": float(f1_score(y[known], pred[known], average="macro")),
        "ordinal_mae": float(np.mean(np.abs(pred[known].astype(np.float64) - y[known].astype(np.float64)))),
        "failed_folds": failed,
        "n": int(known.sum()),
    }
    return scores, pred, probability
