"""One raw input. Shared prediction and pooled production-target scoring."""
import numpy as np
import torch
from torch import nn

from ..protocol import SIZE, require
from .store import checked


def network(method):
    if method == "linear96":
        return nn.Linear(96, 2)
    require(method == "mlp96", method)
    return nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 2))


def restore(method, best):
    path = checked(best["file"])
    if method == "hgb96":
        import joblib
        return joblib.load(path)
    model = network(method)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


@torch.inference_mode()
def probabilities(method, model, mean96):
    require(mean96.shape[1:] == (96,) and mean96.dtype == np.float32, "mean96 schema")
    if method != "hgb96":
        model.eval()
    out = np.empty((len(mean96), 2), dtype=np.float64)
    for start in range(0, len(out), 65536):
        sl = slice(start, start+65536)
        if method == "hgb96":
            require(sorted(model.classes_.tolist()) == [0, 1], "binary classes")
            out[sl] = model.predict_proba(mean96[sl])[:, np.argsort(model.classes_)]
        else:
            out[sl] = torch.softmax(model(torch.from_numpy(mean96[sl])).double(), dim=1).numpy()
    require(np.isfinite(out).all() and (out >= 0).all() and np.allclose(out.sum(1), 1.), "invalid probability")
    return out


def classification(matrix, ce_sum):
    n = int(matrix.sum())
    counts = matrix.sum(1)
    recall = [float(matrix[i, i]/counts[i]) if counts[i] else None for i in (0, 1)]
    return dict(support=n, support0=int(counts[0]), support1=int(counts[1]),
                accuracy=float(matrix.trace()/n) if n else None,
                balanced_accuracy=sum(recall)/2 if None not in recall else None,
                recall0=recall[0], recall1=recall[1], ce=ce_sum/n if n and ce_sum is not None else None,
                route1=float(matrix[:, 1].sum()/n) if n else None,
                **{f"n{i}{j}": int(matrix[i, j]) for i in (0, 1) for j in (0, 1)})


def ce(prob, y):
    return float(-np.log(np.maximum(prob[np.arange(len(y)), y], np.finfo(float).tiny)).sum())


def score(method, model, data):
    x, y, errors = data
    prob = np.empty((len(x), 2), dtype=float)
    for start in range(0, len(x), SIZE):
        sl = slice(start, start+SIZE)
        prob[sl] = probabilities(method, model, x[sl])
    route = prob.argmax(1)
    matrix = np.bincount(y*2+route, minlength=4).reshape(2, 2)
    results = classification(matrix, ce(prob, y))
    results["inflow_mae"] = float(errors[np.arange(len(y)), route].mean())
    require(all(v is None or np.isfinite(v) for v in results.values()), "nonfinite monitor")
    return results
