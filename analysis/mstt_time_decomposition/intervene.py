"""Frozen replacement of the 16-d time vector on the two selected layouts.

Replay moves each batch once, scores under inference mode, and restores the
embedding hook afterwards. Native and lambda=1 are reconciliation checks.
The simplest compression is chosen by validation inflow MAE only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.mstt_time_decomposition.common import done, read_json, write_json
from analysis.mstt_time_decomposition.components import decompose

FORMULA_VERSION = "time-decomp-v2"
RECONCILE_ATOL = 1e-6
COMPRESSION_PREFIXES = ("pca_", "fourier_", "kmeans_")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    ops = Path(args.ops)
    marker = ops / "audit" / "markers" / f"deep_{args.group}_{args.frequency}.json"
    if marker.is_file():
        previous = read_json(marker)
        if previous.get("status") == "completed" and previous.get("formula_version") == FORMULA_VERSION:
            return 0
    selection = json.loads((ops / "audit" / "selection.json").read_text(encoding="utf-8"))
    if args.group not in selection["groups"]:
        raise SystemExit(f"{args.group} was not selected")
    run_dir = _run_dir(ops, args.group, args.frequency, args.run_dir)
    from MSTT.data.dataset import build_loader
    from MSTT.trainer import TaskRun, load_checkpoint, move_batch, predict_with_aux
    from data_root import bind_runtime_config
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    bind_runtime_config(config)
    config["window_storage"] = "mapped"
    config["chunked_eval"] = True
    run = TaskRun(config, task=config["task"], rate=config["penetration"], output_root=config["output_root"], splits=("validation",))
    model = run.build_model()
    payload = load_checkpoint(run_dir / "best_checkpoint.pt", map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    layout = str(config.get("time_layout") or "tod_dow")
    vector = _vector(payload["model_state_dict"], layout)
    parts = decompose(vector)
    check_decomposition(vector, parts)
    grids = _grids(vector, parts, hour_native=layout in {"hour_daytype", "joint_hour"})
    editor = _Editor(model)
    scores: dict = {}
    restore_gap = 0.0
    try:
        test_sets = run._open_splits(("test",))
        test_loader = build_loader(
            test_sets["test"], batch_size=int(config["eval_batch_size"]), shuffle=False,
            seed=int(config["seed"]), num_workers=0,
        )
        loaders = {"validation": run.loaders["validation"], "test": test_loader}
        with torch.inference_mode():
            for split, base in loaders.items():
                for seed, loader in iter_sampling_loaders(base):
                    for batch in loader:
                        batch = move_batch(batch, run.device)
                        native = _forward(model, batch, predict_with_aux, run)
                        target = batch["y_raw"]
                        _add(scores, "model", split, seed, native, target)
                        editor.grid = grids["native"]
                        replaced = _forward(model, batch, predict_with_aux, run)
                        editor.grid = None
                        restored = _forward(model, batch, predict_with_aux, run)
                        restore_gap = max(
                            restore_gap,
                            float((replaced - native).abs().max()),
                            float((restored - native).abs().max()),
                        )
                        if restore_gap > RECONCILE_ATOL:
                            raise RuntimeError(f"native reconcile gap {restore_gap} exceeds {RECONCILE_ATOL}")
                        for name, grid in grids.items():
                            if name == "native":
                                _add(scores, name, split, seed, replaced, target)
                                continue
                            editor.grid = grid
                            pred = _forward(model, batch, predict_with_aux, run)
                            _add(scores, name, split, seed, pred, target)
                        editor.grid = None
    finally:
        editor.close()
    if restore_gap > RECONCILE_ATOL:
        raise RuntimeError("refusing to mark a deep audit whose native outputs do not match")
    chosen = select_compression(
        {name: _seed_inflow(table["validation"]) for name, table in scores.items()},
        {name: _cost(name) for name in scores},
    )
    body = {
        "group": args.group, "frequency": args.frequency, "layout": layout,
        "formula_version": FORMULA_VERSION,
        "restore_max_abs": restore_gap,
        "scores": _export(scores),
        "chosen_on_validation": chosen,
        "test_of_chosen": _mean_inflow(scores[chosen]["test"]) if chosen in scores else None,
        "test_channels": _mean_channels(scores[chosen]["test"]) if chosen in scores else None,
    }
    commit_deep(ops, args.group, args.frequency, body)
    return 0


def commit_deep(ops: Path, group: str, frequency: str, body: dict) -> None:
    if body.get("formula_version") != FORMULA_VERSION:
        raise SystemExit(f"deep {group} {frequency} formula is not {FORMULA_VERSION}")
    if "restore_max_abs" not in body or "chosen_on_validation" not in body:
        raise SystemExit(f"deep {group} {frequency} is incomplete")
    write_json(Path(ops) / "audit" / "deep" / f"{group}_{frequency}.json", body)
    done(ops, "deep", group, frequency, {
        "chosen": body.get("chosen_on_validation"),
        "restore_max_abs": body.get("restore_max_abs"),
        "formula_version": FORMULA_VERSION,
    })


class _Channels:
    def __init__(self) -> None:
        self.abs = None
        self.count = 0

    def add(self, pred, target) -> None:
        error = np.abs(np.asarray(pred.detach().cpu() if hasattr(pred, "detach") else pred) - np.asarray(
            target.detach().cpu() if hasattr(target, "detach") else target
        ))
        flat = error.reshape(-1, error.shape[-1])
        summed = flat.sum(axis=0)
        self.abs = summed if self.abs is None else self.abs + summed
        self.count += int(flat.shape[0])

    def mae(self) -> np.ndarray:
        return self.abs / self.count

    def inflow(self) -> float:
        return float(self.mae()[0])


def _add(scores, name, split, seed, pred, target) -> None:
    slot = scores.setdefault(name, {}).setdefault(split, {})
    box = slot.setdefault(int(seed), _Channels())
    box.add(pred, target)


def _seed_inflow(boxes: dict) -> dict[int, float]:
    return {seed: box.inflow() for seed, box in boxes.items()}


def _mean_inflow(boxes: dict) -> float:
    values = [box.inflow() for box in boxes.values()]
    return float(np.mean(values))


def _mean_channels(boxes: dict) -> list[float]:
    stacked = np.stack([box.mae() for box in boxes.values()])
    return [float(value) for value in stacked.mean(axis=0)]


def _export(scores: dict) -> dict:
    exported = {}
    for name, splits in scores.items():
        exported[name] = {}
        for split, boxes in splits.items():
            exported[name][split] = {
                "inflow_mae": _mean_inflow(boxes),
                "channels": _mean_channels(boxes),
                "seeds": {str(seed): box.inflow() for seed, box in boxes.items()},
            }
    return exported


def select_compression(validation_inflow: dict[str, dict[int, float]], costs: dict[str, int]) -> str:
    """Smallest mean validation inflow, then smaller representation cost, then name."""
    rows = []
    for name, per_seed in validation_inflow.items():
        if not name.startswith(COMPRESSION_PREFIXES):
            continue
        rows.append((float(np.mean(list(per_seed.values()))), int(costs.get(name, 0)), name))
    if not rows:
        raise RuntimeError("no compression candidate")
    rows.sort()
    return rows[0][2]


def check_decomposition(vector: np.ndarray, parts: dict) -> None:
    rebuilt = parts["mean"] + parts["day"] + parts["slot"] + parts["interaction"]
    if float(np.max(np.abs(rebuilt - vector))) > RECONCILE_ATOL:
        raise RuntimeError("V is not M+P+T+R")
    removed = vector - parts["interaction"]
    for scale, expected in (
        (1.0, vector),
        (0.0, removed),
        (0.5, 0.5 * (vector + removed)),
    ):
        got = scale_interaction(vector, parts["interaction"], scale)
        if float(np.max(np.abs(got - expected))) > RECONCILE_ATOL:
            raise RuntimeError(f"interaction scale {scale} does not match")


def scale_interaction(vector: np.ndarray, interaction: np.ndarray, scale: float) -> np.ndarray:
    return vector + (float(scale) - 1.0) * interaction


class _Editor:
    def __init__(self, model) -> None:
        self.grid = None
        self.model = model
        self.original = model._embed_shared

        def wrapped(*args, **kwargs):
            hidden = self.original(*args, **kwargs)
            if self.grid is None:
                return hidden
            tod = kwargs.get("time_of_day", args[1] if len(args) > 1 else None)
            kind = kwargs.get("day_type")
            if kind is None:
                kind = kwargs.get("day_of_week", args[2] if len(args) > 2 else None)
            table = self.grid.to(device=hidden.device, dtype=hidden.dtype)
            taken = table[kind.long(), tod.long()]
            hidden = hidden.clone()
            hidden[..., 48:64] = taken[:, :, None, :]
            return hidden

        model._embed_shared = wrapped

    def close(self) -> None:
        self.model._embed_shared = self.original
        self.grid = None


def _forward(model, batch, predict, run):
    normalized = predict(model, batch, amp="none", device=run.device)["final_pred"].float()
    return run.criterion.denormalize(normalized)


def _vector(state, layout: str) -> np.ndarray:
    from analysis.mstt_time_decomposition.components import grid_from_state

    return grid_from_state(state, layout)


def _grids(vector, parts, *, hour_native: bool) -> dict[str, torch.Tensor]:
    out = {
        "native": vector,
        "remove_day": vector - parts["day"],
        "remove_slot": vector - parts["slot"],
        "remove_interaction": vector - parts["interaction"],
    }
    for scale in (0.0, 0.5, 1.0):
        out[f"within_{scale:g}"] = parts["mean"] + parts["day"] + parts["hour"] + scale * parts["within"] + parts["interaction"]
        out[f"interaction_{scale:g}"] = scale_interaction(vector, parts["interaction"], scale)
    centered = vector - parts["mean"]
    flat = centered.reshape(-1, centered.shape[-1])
    left, values, right = np.linalg.svd(flat, full_matrices=False)
    for rank in (2, 4, 8):
        if values.shape[0] < rank:
            continue
        recon = (left[:, :rank] * values[:rank]) @ right[:rank]
        out[f"pca_{rank}"] = recon.reshape(vector.shape) + parts["mean"]
    for keep in (1, 2, 4, 8):
        out[f"fourier_{keep}"] = _fourier_grid(vector, keep, hour_native=hour_native)
    distinct = np.unique(np.round(flat, 6), axis=0)
    for clusters in (2, 4, 8, 16):
        if distinct.shape[0] < clusters:
            continue
        out[f"kmeans_{clusters}"] = _kmeans(vector, parts["mean"], clusters)
    return {name: torch.tensor(np.asarray(value), dtype=torch.float32) for name, value in out.items()}


def _fourier_grid(vector: np.ndarray, keep: int, *, hour_native: bool) -> np.ndarray:
    if hour_native:
        hours = vector.reshape(vector.shape[0], 24, vector.shape[1] // 24, vector.shape[-1]).mean(axis=2)
        spectrum = np.fft.rfft(hours, axis=1)
        spectrum[:, keep + 1:] = 0
        filtered = np.fft.irfft(spectrum, n=24, axis=1)
        return np.repeat(filtered, vector.shape[1] // 24, axis=1)
    spectrum = np.fft.rfft(vector, axis=1)
    spectrum[:, keep + 1:] = 0
    return np.fft.irfft(spectrum, n=vector.shape[1], axis=1)


def _kmeans(vector, mean, clusters: int) -> np.ndarray:
    from sklearn.cluster import KMeans

    flat = (vector - mean).reshape(-1, vector.shape[-1])
    model = KMeans(n_clusters=clusters, n_init=4, random_state=42)
    labels = model.fit_predict(flat)
    return model.cluster_centers_[labels].reshape(vector.shape) + mean


def _cost(name: str) -> int:
    if name.startswith("pca_"):
        return int(name.split("_")[1]) * 16
    if name.startswith("fourier_"):
        return (int(name.split("_")[1]) * 2 + 1) * 16
    if name.startswith("kmeans_"):
        return int(name.split("_")[1]) * 16
    return 0


def _run_dir(ops: Path, group: str, frequency: str, explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not (path / "resolved_config.json").is_file():
            raise SystemExit(f"run directory has no resolved_config.json: {path}")
        return path
    state = json.loads((ops / "state.json").read_text(encoding="utf-8"))
    for job in state["jobs"]:
        if job["group"] == group and job["frequency"] == frequency and job.get("run_dir"):
            return Path(job["run_dir"])
    raise SystemExit(f"no run directory for {group}|{frequency}")


if __name__ == "__main__":
    raise SystemExit(main())
