"""Frozen scoring of one finished staged checkpoint with one or both identity tables replaced.

Reuses the single-axis intervention scorer (`analysis.mstt_id_pretrain.intervene`) for the loader loop, so
the metrics, bucket definitions, and reconciliation tolerance are identical to the earlier audits. Only the
table override differs: here each override names its table (`road` or `week`) and nothing is trained.
"""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from analysis.mstt_id_pretrain import intervene as base
from analysis.mstt_staged_nid_tid_d80_ffn160.common import RECONCILE_ATOL

HOURS = [f"{hour:02d}" for hour in range(24)]
DECILES = [str(item) for item in range(10)]
OBSERVATION = ["zero_observation", "positive_observation"]
BUCKET_FAMILIES = (("hour", HOURS), ("train_flow_decile", DECILES), ("last_slice_observation", OBSERVATION))
PEAK_HOURS = {"morning_peak_07_09": (7, 8, 9), "evening_peak_17_19": (17, 18, 19)}


def open_run(run_dir: Path, device: str):
    run, model = base._open(Path(run_dir), device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return run, model


def parameter_sha256(model) -> str:
    return base._parameter_sha256(model)


def deciles(run_dir: Path) -> np.ndarray:
    """Equal-count rank deciles of the per-road train-window mean target inflow (`road/support_counts.npz`)."""
    path = Path(run_dir) / "monitoring/identity/road/support_counts.npz"
    mean = np.load(path)["road_target_inflow_mean"]
    order = np.argsort(mean, kind="mergesort")
    ranks = np.empty(mean.shape[0], dtype=np.float64)
    ranks[order] = np.arange(mean.shape[0])
    return np.minimum((ranks * 10 / mean.shape[0]).astype(np.int64), 9)


def score_split(run, model, split: str, overrides: Mapping[str, np.ndarray] | None, decile: np.ndarray) -> dict:
    """``overrides`` maps a table name to the replacement table; ``None`` or empty scores the checkpoint itself."""
    from MSTT.data.dataset import build_loader
    from MSTT.trainer import move_batch, predict_with_aux
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    if split not in run.loaders:
        datasets = run._open_splits((split,))
        run.datasets[split] = datasets[split]
        run.loaders[split] = build_loader(
            datasets[split], batch_size=int(run.config["eval_batch_size"]), shuffle=False,
            seed=run.seed, num_workers=int(run.config["num_workers"]),
        )
    per_seed = {}
    with contextlib.ExitStack() as stack:
        for which, table in (overrides or {}).items():
            tensor = torch.from_numpy(np.ascontiguousarray(np.asarray(table, dtype=np.float32)))
            stack.enter_context(model.embedding.override_identity(tensor, which))
        stack.enter_context(torch.no_grad())
        model.eval()
        for seed, loader in iter_sampling_loaders(run.loaders[split]):
            per_seed[int(seed)] = base._score_loader(run, model, loader, decile, move_batch, predict_with_aux)
    keys = [key for key in per_seed[42] if key != "buckets"]
    mean = {key: float(np.mean([per_seed[seed][key] for seed in per_seed])) for key in keys}
    return {
        "per_seed": {str(seed): {key: value for key, value in row.items() if key != "buckets"} for seed, row in per_seed.items()},
        "mean": mean,
        "buckets": {str(seed): row["buckets"] for seed, row in per_seed.items()},
    }


def reconcile(scored: dict, stored: dict) -> dict:
    report = base._reconcile(scored, stored)
    report["tolerance"] = RECONCILE_ATOL
    report["within_tolerance"] = bool(report["max_abs_inflow_mae"] <= RECONCILE_ATOL)
    return report


def bucket_rows(condition: str, baseline: dict, scored: dict) -> list[dict]:
    """Paired per-bucket rows for one condition against the same checkpoint's original, summed over the five seeds.

    Counts are pooled across sampling seeds, so ``n`` is the number of (sample, road) predictions and the
    Δ columns are pooled-mean differences on exactly the same predictions.
    """
    rows = []
    for family, labels in BUCKET_FAMILIES:
        key = {"train_flow_decile": "decile", "last_slice_observation": "observation"}.get(family, family)
        for index, label in enumerate(labels):
            def pooled(payload):
                n = signed = absolute = 0.0
                for seed_buckets in payload["buckets"].values():
                    bucket = seed_buckets[key][index]
                    n += bucket["n"]
                    signed += bucket["signed"]
                    absolute += bucket["abs"]
                return n, signed, absolute

            n0, s0, a0 = pooled(baseline)
            n1, s1, a1 = pooled(scored)
            if n0 != n1:
                raise RuntimeError(f"{condition}/{family}/{label}: paired counts differ ({n0} vs {n1})")
            rows.append({
                "condition": condition, "family": family, "bin": label, "n": int(n0),
                "original_inflow_mae": a0 / n0 if n0 else None, "condition_inflow_mae": a1 / n1 if n1 else None,
                "delta_inflow_mae": (a1 - a0) / n0 if n0 else None,
                "original_signed_bias": s0 / n0 if n0 else None, "condition_signed_bias": s1 / n1 if n1 else None,
                "delta_signed_bias": (s1 - s0) / n0 if n0 else None,
            })
    for name, hours in PEAK_HOURS.items():
        n0 = s0 = a0 = n1 = s1 = a1 = 0.0
        for seed in baseline["buckets"]:
            for hour in hours:
                first, second = baseline["buckets"][seed]["hour"][hour], scored["buckets"][seed]["hour"][hour]
                n0 += first["n"]; s0 += first["signed"]; a0 += first["abs"]
                n1 += second["n"]; s1 += second["signed"]; a1 += second["abs"]
        rows.append({
            "condition": condition, "family": "peak", "bin": name, "n": int(n0),
            "original_inflow_mae": a0 / n0 if n0 else None, "condition_inflow_mae": a1 / n1 if n1 else None,
            "delta_inflow_mae": (a1 - a0) / n0 if n0 else None,
            "original_signed_bias": s0 / n0 if n0 else None, "condition_signed_bias": s1 / n1 if n1 else None,
            "delta_signed_bias": (s1 - s0) / n0 if n0 else None,
        })
    return rows


def table_hash(table: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(table, dtype=np.float32))
    return hashlib.sha256(values.tobytes()).hexdigest()
