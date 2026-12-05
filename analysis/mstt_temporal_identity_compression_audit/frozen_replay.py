"""Stage 2: frozen CPU replay of the real MSTT checkpoint with one identity table temporarily replaced.

One process owns one model: the checkpoint is opened once with ``analysis.mstt_id_pretrain.intervene._open``
(device forced to ``cpu``), the original table is replaced for the duration of a single scored pass, and
the parameters are restored and hashed afterwards. TID tables go through the existing
``embedding.override_identity`` context. The TOD table has no override hook, so its ``nn.Embedding``
weight is copied in and copied back inside ``try/finally``; the full parameter hash is checked at the end of
every job. Nothing is trained, no optimizer exists, nothing is written into a run directory.

Each finished pass is one atomic JSON file named by the task identity (model checkpoint, original table,
reconstructed table, split, sampling seed, window selection), so identical tables are scored once and
a restart skips completed work.
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_identity_compression_audit.common import (
    RECONCILE_ATOL,
    VALIDATION_SEEDS,
    array_sha256,
    atomic_json,
    file_sha256,
    force_cpu_environment,
    read_json,
    sub,
    text_sha256,
)

REPLAY_VERSION = 2
SCREEN_PER_DAY = 48
SCREEN_DESCRIPTOR = f"screen|per_day={SCREEN_PER_DAY}|rule=evenly_spaced_window_positions_in_day|version=1"
PERIODS = {"am_peak": (84, 108), "midday": (108, 204), "pm_peak": (204, 228)}  # 07-09, 09-17, 17-19 by target slot
TIERS = [f"D{i + 1}" for i in range(10)] + ["low30", "high30", "top10", "all"]
QUANTILES = (0.5, 0.9, 0.99, 0.999)


def window_descriptor(window: str) -> str:
    return "all" if window == "all" else SCREEN_DESCRIPTOR


def task_identity(model: dict[str, Any], table_sha: str, split: str, seed: int, window: str) -> str:
    return text_sha256(REPLAY_VERSION, model["run_id"], model["checkpoint_sha256"], model["table_sha256"], table_sha, split, int(seed),
                       window_descriptor(window))[:24]


def replay_dir(model_key: str) -> Path:
    return sub("replay", model_key)


def result_path(model_key: str, identity: str) -> Path:
    return replay_dir(model_key) / f"{identity}.json"


def model_identity(model_key: str) -> dict[str, Any]:
    """Checkpoint and original-table identity recorded by the static stage."""
    stats = read_json(sub("static", model_key) / "stats.json")
    if stats is None:
        raise RuntimeError(f"{model_key}: static stats missing")
    discovery = read_json(sub("state") / "models.json", {})
    spec = next(item for item in discovery["models"] if item["model_key"] == model_key)
    return {"model_key": model_key, "run_id": spec["run_id"], "checkpoint_sha256": stats["checkpoint_sha256"],
            "table_sha256": stats["table_sha256"], "run_dir": spec["run_dir"], "kind": spec["kind"],
            "frequency": spec["frequency"]}


def _round(value: float) -> float:
    return float(f"{float(value):.8g}")


class Replayer:
    """One loaded model plus the reusable evaluation context. Single-threaded use per process."""

    def __init__(self, spec: dict[str, Any]) -> None:
        import torch

        if torch.cuda.is_available():
            raise RuntimeError("CUDA is visible inside the CPU-only replay worker")
        from analysis.mstt_id_pretrain.intervene import _file_sha256, _open, _parameter_sha256
        from analysis.mstt_nid_deep_audit.features import build_features

        self.torch = torch
        self.spec = spec
        self.kind = spec["kind"]
        self.run_dir = Path(spec["run_dir"])
        self.checkpoint_path = self.run_dir / "best_checkpoint.pt"
        self.checkpoint_before = _file_sha256(self.checkpoint_path)
        self.run, self.model = _open(self.run_dir, "cpu")
        self.run.device = torch.device("cpu")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()
        self._parameter_sha256 = _parameter_sha256
        self._file_sha256 = _file_sha256
        self.parameter_before = _parameter_sha256(self.model)
        self.original_table = self._table_parameter().detach().cpu().numpy().astype(np.float32).copy()
        self.original_table_sha = array_sha256(self.original_table)
        self.datasets: dict[tuple[str, int], Any] = {}
        features = build_features()
        node_ids = [str(item) for item in self.run.graph_info["node_ids"]]
        if [str(item) for item in np.asarray(features["road_ids"]).tolist()] != node_ids:
            raise RuntimeError("road order of the feature file differs from the run's node mapping")
        self.decile = np.asarray(features["flow_decile"], dtype=np.int64)
        self.profile = np.asarray(features["profile_288"], dtype=np.float64)
        self.road_std = np.maximum(np.asarray(features["std"], dtype=np.float64)[:, 0], 1e-6)
        support = np.load(sub("static", spec["model_key"]) / "support.npz")
        self.low_support = np.asarray(support["low_support"], dtype=bool)
        tier = np.zeros((self.decile.size, len(TIERS)))
        for index in range(10):
            tier[self.decile == index, index] = 1.0
        tier[self.decile <= 2, 10] = 1.0
        tier[self.decile >= 7, 11] = 1.0
        tier[self.decile == 9, 12] = 1.0
        tier[:, 13] = 1.0
        self.tier_matrix = tier

    # ------------------------------------------------------------------ table access and installation
    def _table_parameter(self):
        if self.kind == "tid":
            return self.model.embedding.identity_parameter()
        return self.model.embedding.tod_embedding.weight

    @contextmanager
    def installed(self, table: np.ndarray | None):
        torch = self.torch
        if table is None:
            yield
            return
        values = torch.from_numpy(np.ascontiguousarray(table, dtype=np.float32))
        if self.kind == "tid":
            with self.model.embedding.override_identity(values):
                yield
            return
        weight = self._table_parameter()
        backup = weight.detach().clone()
        with torch.no_grad():
            if tuple(values.shape) != tuple(weight.shape):
                raise RuntimeError(f"table {tuple(values.shape)} != parameter {tuple(weight.shape)}")
            weight.copy_(values)
        try:
            yield
        finally:
            with torch.no_grad():
                weight.copy_(backup)

    # ------------------------------------------------------------------ data
    def dataset(self, split: str, seed: int):
        key = (split, int(seed))
        if key in self.datasets:
            return self.datasets[key]
        from data_root import sampling_root_from_window, sampling_window_root
        from reimplementation.common.data.state_windows import AlignedStateWindowDataset

        base_key = (split, 42)
        if base_key not in self.datasets:
            if split in self.run.datasets:
                base = self.run.datasets[split]
            else:
                base = self.run._open_splits((split,))[split]
            self.datasets[base_key] = base
        base = self.datasets[base_key]
        if int(seed) == 42:
            return base
        path = sampling_window_root(sampling_root_from_window(base.data_root), int(seed))
        dataset = AlignedStateWindowDataset(
            path, base.rate, base.split, input_type=base.input_type, target_type=base.target_type,
            n_his=base.x.shape[1], num_nodes=base.x.shape[2], output_steps=base.y.shape[1], expected_count=len(base),
        )
        for name in ("y", "y_raw", "day_index", "window_start_slot", "target_slot"):
            if not np.array_equal(getattr(dataset, name), getattr(base, name)):
                raise RuntimeError(f"sampling seed {seed} differs from seed 42 in {name}")
        # Keep at most the seed currently in use plus the base: drop other seeds before holding a new one.
        for other in [k for k in self.datasets if k[1] != 42 and k != key]:
            del self.datasets[other]
        self.datasets[key] = dataset
        return dataset

    def screen_indices(self, split: str) -> np.ndarray:
        """Evenly spaced windows inside every day: same indices for every candidate, seed and model of this dataset."""
        base = self.dataset(split, 42)
        slots = np.asarray(base.target_slot).reshape(-1)
        boundaries = np.flatnonzero(np.diff(slots) < 0) + 1
        starts = np.concatenate([[0], boundaries])
        stops = np.concatenate([boundaries, [slots.size]])
        picked = []
        for start, stop in zip(starts, stops):
            positions = np.unique(np.round(np.linspace(start, stop - 1, SCREEN_PER_DAY)).astype(np.int64))
            picked.append(positions)
        return np.concatenate(picked)

    # ------------------------------------------------------------------ scoring
    def score(self, split: str, seed: int, window: str, table: np.ndarray | None) -> dict[str, Any]:
        from torch.utils.data import DataLoader, Subset

        from analysis.mstt_adaptive_embedding_deep_audit.evaluate_intervention import _metrics
        from MSTT.trainer import predict_with_aux
        from MSTT.utils.conservation_evaluation import collect_conservation_predictions
        from reimplementation.common.data.r_only_npz_dataset import _collate_batch

        torch = self.torch
        dataset = self.dataset(split, seed)
        indices = None if window == "all" else self.screen_indices(split)
        source = dataset if indices is None else Subset(dataset, indices.tolist())
        loader = DataLoader(source, batch_size=int(self.run.config["eval_batch_size"]), shuffle=False, num_workers=0,
                            collate_fn=_collate_batch)
        device = self.run.device

        def predict(batch):
            return predict_with_aux(self.model, batch, amp="none", device=device)

        with self.installed(table), torch.no_grad():
            self.model.eval()
            packed, diagnostics = collect_conservation_predictions(loader, predict, criterion=self.run.criterion, device=device)
        pred_full = np.asarray(packed["pred_raw"])
        true_full = np.asarray(packed["y_raw"])
        metrics = _metrics(pred_full, true_full, np.asarray(self.run.std_y), diagnostics)
        groups = self._groups(packed, dataset)
        return {"metrics": metrics, "groups": groups, "window_count": int(pred_full.shape[0]),
                "window_indices_sha256": None if indices is None else text_sha256(indices.tolist())}

    def _trend_labels(self, truth_inflow: np.ndarray, slots: np.ndarray) -> np.ndarray:
        """Rising / falling / stable from the network truth curve (post-hoc, truth only)."""
        net = truth_inflow.sum(axis=1)
        boundaries = np.flatnonzero(np.diff(slots.reshape(-1)) < 0) + 1
        starts = np.concatenate([[0], boundaries])
        stops = np.concatenate([boundaries, [slots.size]])
        label = np.zeros(slots.size, dtype=np.int8)
        for start, stop in zip(starts, stops):
            block = net[start:stop]
            scale = max(float(block.mean()), 1e-9)
            index = np.arange(block.size)
            ahead = block[np.minimum(index + 3, block.size - 1)]
            behind = block[np.maximum(index - 3, 0)]
            change = (ahead - behind) / scale
            label[start:stop] = np.where(change > 0.10, 1, np.where(change < -0.10, -1, 0))
        return label

    def _groups(self, packed: dict[str, np.ndarray], dataset) -> dict[str, Any]:
        pred = np.asarray(packed["pred_raw"])
        truth_all = np.asarray(packed["y_raw"])
        if pred.ndim == 4 and pred.shape[1] == 1:
            pred, truth_all = pred[:, 0], truth_all[:, 0]
        inflow_pred = pred[..., 0].astype(np.float64)
        inflow_true = truth_all[..., 0].astype(np.float64)
        error = inflow_pred - inflow_true
        index = np.asarray(packed["sample_index"]).reshape(-1).astype(np.int64)
        slots = np.asarray(packed["target_slot"]).reshape(-1).astype(np.int64)
        weekday = np.remainder(np.asarray(packed["day_index"]).reshape(-1).astype(np.int64), 7)
        counts = np.asarray(dataset.x_raw[index, -1, :, 5], dtype=np.float64)
        # window-level groups
        window_groups: dict[str, np.ndarray] = {"all": np.ones(slots.size, dtype=bool)}
        for hour in range(24):
            window_groups[f"hour_{hour:02d}"] = (slots // 12) == hour
        for name, (low, high) in PERIODS.items():
            window_groups[name] = (slots >= low) & (slots < high)
        window_groups["night"] = (slots >= 228) | (slots < 84)
        window_groups["weekday"] = weekday < 5
        window_groups["weekend"] = weekday >= 5
        trend = self._trend_labels(inflow_true, slots)
        window_groups["trend_rising"] = trend == 1
        window_groups["trend_falling"] = trend == -1
        window_groups["trend_stable"] = trend == 0
        row_index = slots if self.kind == "tod" else weekday * 288 + slots
        low = self.low_support[row_index]
        window_groups["support_low"] = low
        window_groups["support_ok"] = ~low
        names = list(window_groups)
        mask = np.stack([window_groups[n] for n in names]).astype(np.float64)  # [G, N]
        stacks = {"abs": np.abs(error), "signed": error, "truth": inflow_true, "pred": inflow_pred}
        stacks_sq = {"sq": error ** 2, "truth_sq": inflow_true ** 2, "pred_sq": inflow_pred ** 2}
        out: dict[str, Any] = {"window_groups": names, "tiers": TIERS}
        n_roads = self.tier_matrix.sum(axis=0)
        window_counts = mask.sum(axis=1)
        out["n"] = [[_round(window_counts[g] * n_roads[t]) for t in range(len(TIERS))] for g in range(len(names))]
        for key, array in stacks.items():
            per_window_tier = array @ self.tier_matrix  # [N, T]
            out[key] = np.vectorize(_round)(mask @ per_window_tier).tolist()
        for key, array in stacks_sq.items():
            per_window_tier = array @ self.tier_matrix
            out[key] = np.vectorize(_round)(mask @ per_window_tier).tolist()
        # window x road groups
        expected = self.profile[:, slots].T
        z = (inflow_true - expected) / self.road_std[None, :]
        road_masks = {
            "obs_0": counts == 0, "obs_1_4": (counts >= 1) & (counts <= 4), "obs_5plus": counts >= 5,
            "hist_below": z < -0.5, "hist_near": np.abs(z) <= 0.5, "hist_above": z > 0.5,
            "truth_0": inflow_true == 0, "truth_1_4": (inflow_true >= 1) & (inflow_true <= 4),
            "truth_5_19": (inflow_true >= 5) & (inflow_true <= 19), "truth_20plus": inflow_true >= 20,
        }
        cross = {}
        for name, selected in road_masks.items():
            count = int(selected.sum())
            cross[name] = {
                "n": count, "abs": _round(np.abs(error)[selected].sum()), "signed": _round(error[selected].sum()),
                "truth": _round(inflow_true[selected].sum()), "pred": _round(inflow_pred[selected].sum()),
                "truth_sq": _round((inflow_true[selected] ** 2).sum()), "pred_sq": _round((inflow_pred[selected] ** 2).sum()),
            }
        out["cross"] = cross
        out["distribution"] = {
            "pred_quantiles": {str(q): _round(np.quantile(inflow_pred, q)) for q in QUANTILES},
            "truth_quantiles": {str(q): _round(np.quantile(inflow_true, q)) for q in QUANTILES},
            "pred_mean": _round(inflow_pred.mean()), "truth_mean": _round(inflow_true.mean()),
            "pred_std": _round(inflow_pred.std()), "truth_std": _round(inflow_true.std()),
            "under_fraction": _round((error < 0).mean()), "negative_prediction_fraction": _round((inflow_pred < 0).mean()),
        }
        net_pred, net_true = inflow_pred.sum(axis=1), inflow_true.sum(axis=1)
        boundaries = np.flatnonzero(np.diff(slots) < 0) + 1
        starts = np.concatenate([[0], boundaries])
        stops = np.concatenate([boundaries, [slots.size]])
        ratios = [float(net_pred[a:b].max() / max(net_true[a:b].max(), 1e-9)) for a, b in zip(starts, stops)]
        out["network_peak_ratio"] = _round(float(np.mean(ratios)))
        return out

    # ------------------------------------------------------------------ integrity
    def integrity(self) -> dict[str, Any]:
        after = self._parameter_sha256(self.model)
        checkpoint_after = self._file_sha256(self.checkpoint_path)
        table_after = array_sha256(self._table_parameter().detach().cpu().numpy())
        return {
            "parameters_restored": after == self.parameter_before, "checkpoint_unchanged": checkpoint_after == self.checkpoint_before,
            "table_restored": table_after == self.original_table_sha, "parameter_sha256": after, "checkpoint_sha256": checkpoint_after,
        }

    def stored_reference(self, split: str, seed: int) -> float | None:
        name = "validation_sampling_metrics.json" if split == "validation" else "test_sampling_metrics.json"
        payload = read_json(self.run_dir / name)
        try:
            return float(payload["per_seed"][str(seed)]["inflow_mae"])
        except (KeyError, TypeError):
            return None


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    from analysis.mstt_temporal_identity_compression_audit.static_stage import load_candidate_table, load_library

    model_key = job["model_key"]
    model = model_identity(model_key)
    library = {row["cid"]: row for row in load_library(model_key)["candidates"]}
    replayer = Replayer({**model, "model_key": model_key})
    if replayer.original_table_sha != model["table_sha256"]:
        raise RuntimeError("loaded original table differs from the static stage's table")
    split, seed, window = job["split"], int(job["seed"]), job["window"]
    cache: dict[str, Any] = {}
    done, skipped, failures = 0, 0, []
    for cid in job["candidates"]:
        row = library[cid]
        identity = task_identity(model, row["table_sha256"], split, seed, window)
        path = result_path(model_key, identity)
        if path.is_file():
            skipped += 1
            continue
        start = time.time()
        try:
            is_original = row["table_sha256"] == model["table_sha256"]
            table = None if is_original else load_candidate_table(model_key, row, cache)
            result = replayer.score(split, seed, window, table)
        except Exception as error:  # noqa: BLE001
            failures.append({"cid": cid, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
            continue
        payload = {
            "version": REPLAY_VERSION, "identity": identity, "model_key": model_key, "run_id": model["run_id"],
            "checkpoint_sha256": model["checkpoint_sha256"], "original_table_sha256": model["table_sha256"],
            "table_sha256": row["table_sha256"], "first_cid": cid, "split": split, "seed": seed, "window": window,
            "window_descriptor": window_descriptor(window), "device": "cpu", "cuda_available": False,
            "threads": int(replayer.torch.get_num_threads()), "pid": os.getpid(), "seconds": time.time() - start,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, **result,
        }
        if is_original and window == "all":
            reference = replayer.stored_reference(split, seed)
            gap = None if reference is None else abs(float(result["metrics"]["inflow_mae"]) - reference)
            payload["reconcile"] = {"stored_inflow_mae": reference, "replay_inflow_mae": result["metrics"]["inflow_mae"],
                                    "abs_gap": gap, "tolerance": RECONCILE_ATOL, "ok": gap is not None and gap <= RECONCILE_ATOL}
        integrity = replayer.integrity()
        payload["integrity_after_pass"] = integrity
        if not (integrity["parameters_restored"] and integrity["table_restored"] and integrity["checkpoint_unchanged"]):
            failures.append({"cid": cid, "error": f"integrity broken after pass: {integrity}"})
            break
        atomic_json(path, payload)
        done += 1
    integrity = replayer.integrity()
    return {"model_key": model_key, "split": split, "seed": seed, "window": window, "done": done, "skipped": skipped,
            "failures": failures, "integrity": integrity, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU-only frozen replay worker.")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    force_cpu_environment(args.threads)
    job = read_json(args.job)
    outcome = run_job(job)
    atomic_json(args.job.with_suffix(".outcome.json"), outcome)
    print(f"[replay] {outcome['model_key']} {outcome['split']} seed={outcome['seed']} {outcome['window']} done={outcome['done']} "
          f"skipped={outcome['skipped']} failures={len(outcome['failures'])} rss={outcome['peak_rss_mb']:.0f}MB", flush=True)
    for failure in outcome["failures"]:
        print(failure.get("traceback") or failure["error"], file=sys.stderr, flush=True)
    return 1 if outcome["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
