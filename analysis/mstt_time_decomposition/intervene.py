"""Frozen replacement of the 16-d time vector on the two selected layouts.

Weights stay fixed. One batch is scored under the native vector and under each
predeclared replacement, then the native vector is restored and checked.
The parsimonious scheme is chosen on validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.mstt_time_decomposition.common import already, done, write_json
from analysis.mstt_time_decomposition.components import decompose, grid_from_state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    if already(ops, "deep", args.group, args.frequency):
        return 0
    selection = json.loads((ops / "audit" / "selection.json").read_text(encoding="utf-8"))
    if args.group not in selection["groups"]:
        raise SystemExit(f"{args.group} was not selected")
    run_dir = _run_dir(ops, args.group, args.frequency)
    from MSTT.data.dataset import build_loader
    from MSTT.trainer import TaskRun, load_checkpoint, predict_with_aux
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    config["window_storage"] = "mapped"
    config["chunked_eval"] = True
    run = TaskRun(config, task=config["task"], rate=config["penetration"], output_root=config["output_root"], splits=("validation",))
    model = run.build_model()
    payload = load_checkpoint(run_dir / "best_checkpoint.pt", map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    layout = str(config.get("time_layout") or "tod_dow")
    vector = grid_from_state(payload["model_state_dict"], layout)
    parts = decompose(vector)
    grids = _grids(vector, parts)
    editor = _Editor(model)
    scores = {name: {"validation": _Box(), "test": _Box()} for name in grids}
    test_sets = run._open_splits(("test",))
    test_loader = build_loader(test_sets["test"], batch_size=int(config["eval_batch_size"]), shuffle=False, seed=int(config["seed"]), num_workers=0)
    loaders = {"validation": run.loaders["validation"], "test": test_loader}
    restore_gap = 0.0
    for split, base in loaders.items():
        for _seed, loader in iter_sampling_loaders(base):
            for batch in loader:
                native = _forward(model, batch, predict_with_aux, run)
                target = batch["y_raw"].to(native.device).float()
                scores.setdefault("model", {"validation": _Box(), "test": _Box()})
                scores["model"][split].add(native, target)
                for name, grid in grids.items():
                    editor.grid = grid
                    pred = _forward(model, batch, predict_with_aux, run)
                    scores[name][split].add(pred, target)
                editor.grid = None
                again = _forward(model, batch, predict_with_aux, run)
                restore_gap = max(restore_gap, float((again - native).abs().max()))
    chosen = _choose(scores)
    body = {
        "group": args.group, "frequency": args.frequency, "layout": layout,
        "restore_max_abs": restore_gap,
        "interaction_max_abs": float(np.max(np.abs(parts["interaction"]))),
        "scores": {name: {split: box.mae() for split, box in table.items()} for name, table in scores.items()},
        "chosen_on_validation": chosen,
        "test_of_chosen": scores[chosen]["test"].mae() if chosen in scores else None,
    }
    write_json(ops / "audit" / "deep" / f"{args.group}_{args.frequency}.json", body)
    done(ops, "deep", args.group, args.frequency, {"chosen": chosen, "restore_max_abs": restore_gap})
    return 0


class _Box:
    def __init__(self) -> None:
        self.abs = 0.0
        self.count = 0

    def add(self, pred, target) -> None:
        error = (pred - target).abs()
        self.abs += float(error.sum())
        self.count += int(error.numel())

    def mae(self) -> float:
        return self.abs / self.count


class _Editor:
    def __init__(self, model) -> None:
        self.grid = None
        self.original = model._embed_shared

        def wrapped(*args, **kwargs):
            hidden = self.original(*args, **kwargs)
            if self.grid is None:
                return hidden
            tod = kwargs.get("time_of_day", args[1] if len(args) > 1 else None)
            kind = kwargs.get("day_type", None)
            if kind is None:
                kind = kwargs.get("day_of_week", args[2] if len(args) > 2 else None)
            table = self.grid.to(device=hidden.device, dtype=hidden.dtype)
            taken = table[kind.long(), tod.long()]
            hidden = hidden.clone()
            hidden[..., 48:64] = taken[:, :, None, :]
            return hidden

        model._embed_shared = wrapped


def _forward(model, batch, predict, run):
    normalized = predict(model, batch, amp="none", device=run.device)["final_pred"].float()
    return run.criterion.denormalize(normalized)


def _grids(vector, parts):
    base = vector
    out = {"native": base}
    out["remove_day"] = base - parts["day"]
    out["remove_slot"] = base - parts["slot"]
    out["remove_interaction"] = base - parts["interaction"]
    for scale in (0.0, 0.5, 1.0):
        out[f"within_{scale:g}"] = parts["mean"] + parts["day"] + parts["hour"] + scale * parts["within"] + parts["interaction"]
        out[f"interaction_{scale:g}"] = parts["mean"] + parts["day"] + parts["slot"] * 0 + parts["slot"] + (scale - 1.0) * parts["interaction"]
    centered = base - parts["mean"]
    flat = centered.reshape(-1, centered.shape[-1])
    _u, values, vt = np.linalg.svd(flat, full_matrices=False)
    for rank in (2, 4, 8):
        recon = (_u[:, :rank] * values[:rank]) @ vt[:rank]
        full = (recon.reshape(base.shape) + parts["mean"])
        out[f"pca_{rank}"] = full
    for keep in (1, 2, 4, 8):
        out[f"fourier_{keep}"] = _fourier(base, keep)
    distinct = np.unique(np.round(flat, 6), axis=0)
    for k in (2, 4, 8, 16):
        if distinct.shape[0] < k:
            continue
        out[f"kmeans_{k}"] = _kmeans(base, parts["mean"], k)
    return {name: torch.tensor(np.asarray(value), dtype=torch.float32) for name, value in out.items()}


def _fourier(vector, keep: int) -> np.ndarray:
    spectrum = np.fft.rfft(vector, axis=1)
    spectrum[:, keep + 1:] = 0
    return np.fft.irfft(spectrum, n=vector.shape[1], axis=1)


def _kmeans(vector, mean, k: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    flat = (vector - mean).reshape(-1, vector.shape[-1])
    model = KMeans(n_clusters=k, n_init=4, random_state=42)
    label = model.fit_predict(flat)
    centers = model.cluster_centers_
    replaced = centers[label].reshape(vector.shape) + mean
    return replaced


def _choose(scores: dict) -> str:
    candidates = []
    for name, table in scores.items():
        if name in {"native", "model"}:
            continue
        cost = _cost(name)
        candidates.append((table["validation"].mae(), cost, name))
    candidates.sort()
    return candidates[0][2]


def _cost(name: str) -> int:
    if name.startswith("pca_"):
        return int(name.split("_")[1]) * 16
    if name.startswith("fourier_"):
        return (int(name.split("_")[1]) * 2 + 1) * 16
    if name.startswith("kmeans_"):
        return int(name.split("_")[1]) * 16
    return 0


def _run_dir(ops: Path, group: str, frequency: str) -> Path:
    state = json.loads((ops / "state.json").read_text(encoding="utf-8"))
    for job in state["jobs"]:
        if job["group"] == group and job["frequency"] == frequency and job.get("run_dir"):
            return Path(job["run_dir"])
    raise SystemExit(f"no run directory for {group}|{frequency}")


if __name__ == "__main__":
    raise SystemExit(main())
