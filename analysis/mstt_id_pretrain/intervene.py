"""Frozen identity interventions on one finished pretraining checkpoint.

The checkpoint file and its parameters are only read. Overrides replace the
16-d lookup for the forward and are not written back.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

CONDITIONS = ("original", "zero", "shuffle", "representative", "random_group")
SHUFFLE_SEED = 42
RANDOM_GROUP_SEED = 43
RECONCILE_ATOL = 1e-3


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen identity replacements.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cluster-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    cluster_dir = Path(args.cluster_dir).resolve()
    output_dir = Path(args.output_dir)
    if _already_done(output_dir, run_dir):
        print(f"[id-intervene] complete {output_dir}", flush=True)
        return
    checkpoint_hash = _file_sha256(run_dir / "best_checkpoint.pt")
    run, model = _open(run_dir, args.device)
    parameter_hash = _parameter_sha256(model)
    table = model.embedding.identity_parameter().detach().cpu().numpy().astype(np.float32)
    labels, representatives = _load_cluster(cluster_dir, table)
    overrides = _build_overrides(table, labels, representatives)
    decile = _deciles(run_dir)
    validation = {}
    for name in CONDITIONS:
        validation[name] = _score_split(run, model, "validation", overrides[name], decile)
    stored = json.loads((run_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
    reconciliation = _reconcile(validation["original"], stored)
    if reconciliation["max_abs_inflow_mae"] > RECONCILE_ATOL:
        _emit(output_dir, run_dir, validation, None, reconciliation, checkpoint_hash, parameter_hash, failed=True)
        raise SystemExit(
            f"original validation inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}"
        )
    test = {
        "original": _score_split(run, model, "test", None, decile),
        "representative": _score_split(run, model, "test", overrides["representative"], decile),
    }
    after_parameters = _parameter_sha256(model)
    after_checkpoint = _file_sha256(run_dir / "best_checkpoint.pt")
    if after_parameters != parameter_hash or after_checkpoint != checkpoint_hash:
        raise SystemExit("intervention changed the checkpoint parameters or file")
    _emit(output_dir, run_dir, validation, test, reconciliation, checkpoint_hash, parameter_hash, failed=False)
    print(
        f"[id-intervene] validation original inflow={validation['original']['mean']['inflow_mae']:.5f} "
        f"shuffle_delta={validation['shuffle']['mean']['inflow_mae'] - validation['original']['mean']['inflow_mae']:.5f} "
        f"representative_delta={validation['representative']['mean']['inflow_mae'] - validation['original']['mean']['inflow_mae']:.5f}",
        flush=True,
    )


def _already_done(output_dir: Path, run_dir: Path) -> bool:
    path = output_dir / "manifest.json"
    if not path.is_file() or not (output_dir / "validation_metrics.csv").is_file():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return manifest.get("status") == "complete" and manifest.get("checkpoint_sha256") == _file_sha256(run_dir / "best_checkpoint.pt")


def _open(run_dir: Path, device: str):
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches, assert_statistics_checkpoint
    from data_root import parse_canonical_run
    from reimplementation.common.utils.checkpoint import load_checkpoint

    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    config["device"] = device
    identity = parse_canonical_run(run_dir)
    config.update({key: value for key, value in identity.items() if value})
    output_root = Path(saved.get("output_root") or identity.get("results_root") or "")
    if not output_root.as_posix():
        raise SystemExit(f"{run_dir} has no output root")
    run = TaskRun(config, task=saved["task"], rate=saved["penetration"], output_root=output_root, splits=("validation",))
    run.run_dir = run_dir
    checkpoint = load_checkpoint(run_dir / "best_checkpoint.pt", map_location=run.device)
    assert_conservation_checkpoint(checkpoint, config, normalization_sha256=run.package["state_normalization_sha256"])
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    assert_statistics_checkpoint(checkpoint, run)
    model = run.build_model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return run, model


def _load_cluster(cluster_dir: Path, table: np.ndarray):
    embedding = np.load(cluster_dir / "embedding.npy")
    if embedding.shape != table.shape or not np.array_equal(embedding, table):
        raise SystemExit("cluster embedding.npy is not the checkpoint identity table")
    labels = np.load(cluster_dir / "assignments.npy").astype(np.int64)
    representatives = np.load(cluster_dir / "representatives.npy").astype(np.float32)
    if labels.shape != (table.shape[0],) or representatives.ndim != 2 or representatives.shape[1] != table.shape[1]:
        raise SystemExit("cluster assignment or representative shape is wrong")
    return labels, representatives


def _build_overrides(table: np.ndarray, labels: np.ndarray, representatives: np.ndarray) -> dict[str, np.ndarray | None]:
    generator = np.random.default_rng(SHUFFLE_SEED)
    permutation = generator.permutation(table.shape[0])
    shuffled = table[permutation]
    replaced = table.copy()
    for label in range(int(representatives.shape[0])):
        members = np.flatnonzero(labels == label)
        if members.size == 0 or not np.any(np.all(table[members] == representatives[label], axis=1)):
            raise SystemExit(f"class {label} representative is not one of its members")
        replaced[members] = representatives[label]
    random_labels = _random_partition(labels, RANDOM_GROUP_SEED)
    random_table = _compress_by_centroid(table, random_labels)
    return {
        "original": None,
        "zero": np.zeros_like(table),
        "shuffle": shuffled,
        "representative": replaced,
        "random_group": random_table,
        "shuffle_permutation": permutation,
        "random_labels": random_labels,
    }


def _random_partition(labels: np.ndarray, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    sizes = np.bincount(labels)
    order = generator.permutation(labels.shape[0])
    assigned = np.empty(labels.shape[0], dtype=np.int64)
    start = 0
    for label, size in enumerate(sizes):
        assigned[order[start:start + int(size)]] = label
        start += int(size)
    return assigned


def _compress_by_centroid(table: np.ndarray, labels: np.ndarray) -> np.ndarray:
    values = table.astype(np.float64)
    output = table.copy()
    for label in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == label)
        center = values[members].mean(axis=0)
        distance = np.linalg.norm(values[members] - center, axis=1)
        best = float(distance.min())
        row = int(members[np.flatnonzero(np.abs(distance - best) <= 1e-12)].min())
        output[members] = table[row]
    return output


def _deciles(run_dir: Path) -> np.ndarray:
    mean = np.load(run_dir / "monitoring/identity/support_counts.npz")["road_target_inflow_mean"]
    order = np.argsort(mean, kind="mergesort")
    ranks = np.empty(mean.shape[0], dtype=np.float64)
    ranks[order] = np.arange(mean.shape[0])
    return np.minimum((ranks * 10 / mean.shape[0]).astype(np.int64), 9)


def _score_split(run, model, split: str, override, decile: np.ndarray) -> dict:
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
    context = model.embedding.override_identity(None if override is None else torch.from_numpy(np.asarray(override, dtype=np.float32)))
    with context, torch.no_grad():
        model.eval()
        for seed, loader in iter_sampling_loaders(run.loaders[split]):
            per_seed[int(seed)] = _score_loader(run, model, loader, decile, move_batch, predict_with_aux)
    mean = {}
    keys = [key for key in per_seed[42] if key != "buckets"]
    for key in keys:
        mean[key] = float(np.mean([per_seed[seed][key] for seed in per_seed]))
    return {"per_seed": {str(seed): {key: value for key, value in row.items() if key != "buckets"} for seed, row in per_seed.items()}, "mean": mean, "buckets": {str(seed): row["buckets"] for seed, row in per_seed.items()}}


def _score_loader(run, model, loader, decile, move_batch, predict_with_aux) -> dict:
    names = ["inflow", "outflow", "accumulation_start", "accumulation_end"]
    absolute = np.zeros(4, dtype=np.float64)
    square = np.zeros(4, dtype=np.float64)
    signed = np.zeros(4, dtype=np.float64)
    true_abs = np.zeros(4, dtype=np.float64)
    count = 0
    buckets = {
        "hour": [_blank() for _ in range(24)],
        "decile": [_blank() for _ in range(10)],
        "observation": [_blank(), _blank()],
    }
    for batch in loader:
        batch = move_batch(batch, run.device)
        outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
        physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()
        truth = batch["y_raw"].detach().float().cpu().numpy()
        physical = physical[:, 0]
        truth = truth[:, 0]
        error = physical - truth
        absolute += np.abs(error).sum(axis=(0, 1))
        square += np.square(error).sum(axis=(0, 1))
        signed += error.sum(axis=(0, 1))
        true_abs += np.abs(truth).sum(axis=(0, 1))
        count += int(error.shape[0] * error.shape[1])
        inflow_error = error[..., 0]
        hours = batch["target_slot"].detach().cpu().numpy().astype(np.int64) // 12
        observed = batch["x_raw"][:, -1, :, 5].detach().cpu().numpy() > 0
        for hour in range(24):
            selected = hours == hour
            if bool(selected.any()):
                _add(buckets["hour"][hour], inflow_error[selected])
        for bin_id in range(10):
            mask = decile == bin_id
            if bool(mask.any()):
                _add(buckets["decile"][bin_id], inflow_error[:, mask])
        _add(buckets["observation"][1], inflow_error[observed])
        _add(buckets["observation"][0], inflow_error[~observed])
    metrics = {"sample_pairs": int(count)}
    total_abs = float(absolute.sum())
    total_sq = float(square.sum())
    total_true = float(true_abs.sum())
    total_count = count * 4
    metrics["mae"] = total_abs / total_count
    metrics["rmse"] = float(np.sqrt(total_sq / total_count))
    metrics["wape"] = float(total_abs / total_true * 100.0) if total_true else float("nan")
    for index, name in enumerate(names):
        metrics[f"{name}_mae"] = float(absolute[index] / count)
        metrics[f"{name}_rmse"] = float(np.sqrt(square[index] / count))
        metrics[f"{name}_wape"] = float(absolute[index] / true_abs[index] * 100.0) if true_abs[index] else float("nan")
        metrics[f"{name}_signed_bias"] = float(signed[index] / count)
    metrics["buckets"] = buckets
    return metrics


def _blank() -> dict[str, float]:
    return {"n": 0, "signed": 0.0, "abs": 0.0}


def _add(bucket: dict[str, float], error: np.ndarray) -> None:
    values = np.asarray(error, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return
    bucket["n"] += int(values.size)
    bucket["signed"] += float(values.sum())
    bucket["abs"] += float(np.abs(values).sum())


def _reconcile(scored: dict, stored: dict) -> dict:
    gaps = []
    for seed, row in stored["per_seed"].items():
        got = float(scored["per_seed"][str(seed)]["inflow_mae"])
        gaps.append(abs(got - float(row["inflow_mae"])))
    return {"max_abs_inflow_mae": float(max(gaps) if gaps else 0.0), "seeds": list(stored["per_seed"])}


def _emit(output_dir, run_dir, validation, test, reconciliation, checkpoint_hash, parameter_hash, *, failed: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["split", "condition", "seed", "mae", "rmse", "wape", "inflow_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "delta_inflow_mae"]
    with (output_dir / "validation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        base = {seed: float(validation["original"]["per_seed"][seed]["inflow_mae"]) for seed in validation["original"]["per_seed"]}
        for condition, payload in validation.items():
            for seed, row in payload["per_seed"].items():
                writer.writerow(_metric_row("validation", condition, seed, row, base[seed]))
            writer.writerow(_metric_row("validation", condition, "mean", payload["mean"], float(validation["original"]["mean"]["inflow_mae"])))
    with (output_dir / "validation_buckets.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", "seed", "family", "bin", "n", "signed_bias", "inflow_mae"])
        writer.writeheader()
        for condition, payload in validation.items():
            for seed, buckets in payload["buckets"].items():
                _write_buckets(writer, condition, seed, buckets)
    if test is not None:
        with (output_dir / "test_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            base = {seed: float(test["original"]["per_seed"][seed]["inflow_mae"]) for seed in test["original"]["per_seed"]}
            for condition, payload in test.items():
                for seed, row in payload["per_seed"].items():
                    writer.writerow(_metric_row("test", condition, seed, row, base[seed]))
                writer.writerow(_metric_row("test", condition, "mean", payload["mean"], float(test["original"]["mean"]["inflow_mae"])))
    manifest = {
        "status": "failed_reconciliation" if failed else "complete",
        "run_dir": run_dir.as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "parameter_sha256": parameter_hash,
        "checkpoint_unchanged": True,
        "reconciliation": reconciliation,
        "delta_definition": "condition inflow MAE minus original inflow MAE; positive means worse",
        "shuffle_seed": SHUFFLE_SEED,
        "random_group_seed": RANDOM_GROUP_SEED,
        "observation_definition": "last-step speed_observation_count > 0",
        "decile_definition": "equal-count rank deciles of train-window mean target inflow; ties keep dataset order",
        "conditions": list(CONDITIONS),
    }
    temporary = output_dir / f".manifest.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output_dir / "manifest.json")


def _metric_row(split, condition, seed, row, baseline: float) -> dict:
    return {
        "split": split,
        "condition": condition,
        "seed": seed,
        "mae": row["mae"],
        "rmse": row["rmse"],
        "wape": row["wape"],
        "inflow_mae": row["inflow_mae"],
        "inflow_rmse": row["inflow_rmse"],
        "inflow_wape": row["inflow_wape"],
        "inflow_signed_bias": row["inflow_signed_bias"],
        "outflow_mae": row["outflow_mae"],
        "accumulation_start_mae": row["accumulation_start_mae"],
        "accumulation_end_mae": row["accumulation_end_mae"],
        "delta_inflow_mae": float(row["inflow_mae"]) - baseline,
    }


def _write_buckets(writer, condition: str, seed: str, buckets: dict) -> None:
    names = {
        "hour": [f"{hour:02d}" for hour in range(24)],
        "decile": [str(item) for item in range(10)],
        "observation": ["zero_observation", "positive_observation"],
    }
    for family, labels in names.items():
        for index, label in enumerate(labels):
            bucket = buckets[family][index]
            count = int(bucket["n"])
            writer.writerow({
                "condition": condition,
                "seed": seed,
                "family": family,
                "bin": label,
                "n": count,
                "signed_bias": None if count == 0 else bucket["signed"] / count,
                "inflow_mae": None if count == 0 else bucket["abs"] / count,
            })


def _parameter_sha256(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        array = np.ascontiguousarray(parameter.detach().cpu().numpy())
        digest.update(name.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
