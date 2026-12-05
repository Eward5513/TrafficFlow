"""Frozen scoring of the finished joint checkpoint with NID and/or TOW replaced (CPU, eval only).

``override_identities(road=..., week=...)`` swaps either table for the length of one block and never writes a
parameter. Scoring walks the same five sampling-seed loaders as training; ``subset='screen'`` keeps one fixed
window per ``277 / 48`` slot step of every day of sampling seed 42 (48 windows per day) for screening. Extras
beyond the base scorer: per-weekday buckets, the share of negative predictions, and the conservation residual.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from analysis.mstt_id_joint_audit.common import RECONCILE_ATOL, STATES
from analysis.mstt_id_pretrain import intervene as base

SCREEN_WINDOWS_PER_DAY = 48
WINDOWS_PER_DAY = 277
FIRST_TARGET_SLOT = 11
HOURS = [f"{hour:02d}" for hour in range(24)]
DECILES = [str(item) for item in range(10)]
OBSERVATION = ["zero_observation", "positive_observation"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PEAK_HOURS = {"morning_peak_07_09": (7, 8, 9), "evening_peak_17_19": (17, 18, 19)}


def open_run(run_dir: Path, device: str = "cpu"):
    run, model = base._open(Path(run_dir), device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return run, model


def parameter_sha256(model) -> str:
    return base._parameter_sha256(model)


def deciles(run_dir: Path) -> np.ndarray:
    for path in (Path(run_dir) / "monitoring/identity/road/support_counts.npz", Path(run_dir) / "monitoring/identity/support_counts.npz"):
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"no road support counts under {run_dir}")
    mean = np.load(path)["road_target_inflow_mean"]
    order = np.argsort(mean, kind="mergesort")
    ranks = np.empty(mean.shape[0], dtype=np.float64)
    ranks[order] = np.arange(mean.shape[0])
    return np.minimum((ranks * 10 / mean.shape[0]).astype(np.int64), 9)


def _screen_mask(target_slot: np.ndarray) -> np.ndarray:
    index = target_slot.astype(np.int64) - FIRST_TARGET_SLOT
    previous = index - 1
    keep = (index * SCREEN_WINDOWS_PER_DAY // WINDOWS_PER_DAY) != (previous * SCREEN_WINDOWS_PER_DAY // WINDOWS_PER_DAY)
    return keep | (index == 0)


def _blank() -> dict[str, float]:
    return {"n": 0, "signed": 0.0, "abs": 0.0}


def _add(bucket: dict[str, float], error: np.ndarray) -> None:
    values = np.asarray(error, dtype=np.float64).reshape(-1)
    if values.size:
        bucket["n"] += int(values.size)
        bucket["signed"] += float(values.sum())
        bucket["abs"] += float(np.abs(values).sum())


def _score_loader(run, model, loader, decile: np.ndarray, subset: str | None) -> dict:
    from MSTT.trainer import move_batch, predict_with_aux

    absolute, square, signed, true_abs = (np.zeros(4) for _ in range(4))
    negative = np.zeros(4)
    conservation_abs = 0.0
    conservation_max = 0.0
    count = 0
    buckets = {"hour": [_blank() for _ in range(24)], "decile": [_blank() for _ in range(10)],
               "observation": [_blank(), _blank()], "weekday": [_blank() for _ in range(7)]}
    for batch in loader:
        if subset == "screen":
            keep = _screen_mask(batch["target_slot"].numpy())
            if not keep.any():
                continue
            if not keep.all():
                index = torch.from_numpy(np.flatnonzero(keep))
                batch = {key: value[index] if torch.is_tensor(value) and value.shape[:1] == keep.shape else value
                         for key, value in batch.items()}
        batch = move_batch(batch, run.device)
        outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
        physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()[:, 0]
        truth = batch["y_raw"].detach().float().cpu().numpy()[:, 0]
        error = physical - truth
        absolute += np.abs(error).sum(axis=(0, 1))
        square += np.square(error).sum(axis=(0, 1))
        signed += error.sum(axis=(0, 1))
        true_abs += np.abs(truth).sum(axis=(0, 1))
        negative += (physical < 0).sum(axis=(0, 1))
        residual = np.abs(physical[..., 3] - physical[..., 2] - physical[..., 0] + physical[..., 1])
        conservation_abs += float(residual.sum())
        conservation_max = max(conservation_max, float(residual.max()))
        count += int(error.shape[0] * error.shape[1])
        inflow_error = error[..., 0]
        slots = batch["target_slot"].detach().cpu().numpy().astype(np.int64)
        hours = slots // 12
        weekdays = batch["day_index"].detach().cpu().numpy().astype(np.int64) % 7
        observed = batch["x_raw"][:, -1, :, 5].detach().cpu().numpy() > 0
        for hour in np.unique(hours):
            _add(buckets["hour"][int(hour)], inflow_error[hours == hour])
        for weekday in np.unique(weekdays):
            _add(buckets["weekday"][int(weekday)], inflow_error[weekdays == weekday])
        for bin_id in range(10):
            mask = decile == bin_id
            if bool(mask.any()):
                _add(buckets["decile"][bin_id], inflow_error[:, mask])
        _add(buckets["observation"][1], inflow_error[observed])
        _add(buckets["observation"][0], inflow_error[~observed])
    total_count = count * 4
    metrics = {"sample_pairs": int(count), "mae": float(absolute.sum() / total_count),
               "rmse": float(np.sqrt(square.sum() / total_count)),
               "wape": float(absolute.sum() / true_abs.sum() * 100.0) if true_abs.sum() else float("nan"),
               "conservation_abs_residual_mean": conservation_abs / max(count, 1), "conservation_abs_residual_max": conservation_max}
    for index, name in enumerate(STATES):
        metrics[f"{name}_mae"] = float(absolute[index] / count)
        metrics[f"{name}_rmse"] = float(np.sqrt(square[index] / count))
        metrics[f"{name}_wape"] = float(absolute[index] / true_abs[index] * 100.0) if true_abs[index] else float("nan")
        metrics[f"{name}_signed_bias"] = float(signed[index] / count)
        metrics[f"{name}_negative_fraction"] = float(negative[index] / count)
    metrics["buckets"] = buckets
    return metrics


def score_split(run, model, split: str, overrides: Mapping[str, np.ndarray] | None, decile: np.ndarray,
                *, subset: str | None = None, context=None) -> dict:
    """``overrides`` maps ``'road'`` / ``'week'`` to a replacement table; none scores the checkpoint itself.

    ``context(model, tables)`` replaces the default joint override for checkpoints of another embedding layout."""
    from MSTT.data.dataset import build_loader
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    if split not in run.loaders:
        datasets = run._open_splits((split,))
        run.datasets[split] = datasets[split]
        run.loaders[split] = build_loader(
            datasets[split], batch_size=int(run.config["eval_batch_size"]), shuffle=False,
            seed=run.seed, num_workers=int(run.config["num_workers"]),
        )
    tables = {name: torch.from_numpy(np.ascontiguousarray(np.asarray(table, dtype=np.float32))).to(run.device)
              for name, table in (overrides or {}).items()}
    per_seed = {}
    scope = (context(model, tables) if context is not None
             else model.embedding.override_identities(road=tables.get("road"), week=tables.get("week")))
    with scope, torch.no_grad():
        model.eval()
        for seed, loader in iter_sampling_loaders(run.loaders[split]):
            if subset == "screen" and int(seed) != 42:
                continue
            per_seed[int(seed)] = _score_loader(run, model, loader, decile, subset)
    keys = [key for key in per_seed[42] if key != "buckets"]
    mean = {key: float(np.mean([per_seed[seed][key] for seed in per_seed])) for key in keys}
    return {
        "per_seed": {str(seed): {key: value for key, value in row.items() if key != "buckets"} for seed, row in per_seed.items()},
        "mean": mean,
        "buckets": {str(seed): row["buckets"] for seed, row in per_seed.items()},
        "subset": subset or "full",
    }


def reconcile(scored: dict, stored: dict) -> dict:
    report = base._reconcile(scored, stored)
    report["tolerance"] = RECONCILE_ATOL
    report["within_tolerance"] = bool(report["max_abs_inflow_mae"] <= RECONCILE_ATOL)
    return report


def pooled(payload: dict, family: str, index: int) -> tuple[float, float, float]:
    n = signed = absolute = 0.0
    for seed_buckets in payload["buckets"].values():
        bucket = seed_buckets[family][index]
        n += bucket["n"]
        signed += bucket["signed"]
        absolute += bucket["abs"]
    return n, signed, absolute


def bucket_rows(condition: str, baseline: dict, scored: dict) -> list[dict]:
    """Paired per-bucket rows against the same checkpoint's original, pooled over the scored seeds."""
    rows = []
    families = (("hour", HOURS), ("decile", DECILES), ("observation", OBSERVATION), ("weekday", WEEKDAYS))
    for family, labels in families:
        for index, label in enumerate(labels):
            n0, s0, a0 = pooled(baseline, family, index)
            n1, s1, a1 = pooled(scored, family, index)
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
        for hour in hours:
            first, second = pooled(baseline, "hour", hour), pooled(scored, "hour", hour)
            n0 += first[0]; s0 += first[1]; a0 += first[2]
            n1 += second[0]; s1 += second[1]; a1 += second[2]
        rows.append({
            "condition": condition, "family": "peak", "bin": name, "n": int(n0),
            "original_inflow_mae": a0 / n0 if n0 else None, "condition_inflow_mae": a1 / n1 if n1 else None,
            "delta_inflow_mae": (a1 - a0) / n0 if n0 else None,
            "original_signed_bias": s0 / n0 if n0 else None, "condition_signed_bias": s1 / n1 if n1 else None,
            "delta_signed_bias": (s1 - s0) / n0 if n0 else None,
        })
    return rows


@contextlib.contextmanager
def unchanged(model, run_dir: Path):
    """Parameters and the checkpoint file must be identical after a scoring session."""
    from analysis.mstt_id_joint_audit.common import file_sha256

    before, file_before = parameter_sha256(model), file_sha256(Path(run_dir) / "best_checkpoint.pt")
    yield
    if parameter_sha256(model) != before or file_sha256(Path(run_dir) / "best_checkpoint.pt") != file_before:
        raise SystemExit("scoring changed the checkpoint parameters or file")
