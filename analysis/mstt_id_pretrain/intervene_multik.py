"""Frozen multi-K identity replacement on one finished pretraining checkpoint.

Loads `best_checkpoint.pt` once, freezes the model in eval mode, and swaps only the 16-d lookup
through `embedding.override_identity`. Nothing is trained or written back. The model parameter
hash and the checkpoint file hash are compared before and after.

Validation scores every condition on the five evaluation sampling seeds. Test scores only the
original table, the pre-fixed geometric-optimum K, and the K values that the validation curve
selects at the 1%, 2%, and 5% tolerances. Test never chooses a K.
"""

from __future__ import annotations

import os as _os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_name, "4")

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from analysis.mstt_id_pretrain import intervene as base
from analysis.mstt_id_pretrain import multik

SHUFFLE_SEEDS = (101, 102, 103)
RANDOM_GROUP_SEEDS = (201, 202, 203)
TOLERANCES = (0.01, 0.02, 0.05)
METRIC_FIELDS = (
    "mae", "rmse", "wape", "inflow_mae", "inflow_rmse", "inflow_wape", "inflow_signed_bias",
    "outflow_mae", "accumulation_start_mae", "accumulation_end_mae",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-K frozen identity replacement.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cluster-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    cluster_dir = Path(args.cluster_dir).resolve()
    output_dir = Path(args.output_dir)
    checkpoint_hash = multik.file_sha256(run_dir / "best_checkpoint.pt")
    done = multik.read_json(output_dir / "manifest.json")
    if done.get("status") == "complete" and done.get("checkpoint_sha256") == checkpoint_hash and done.get("multik"):
        print(f"[id-intervene-multik] complete {output_dir}", flush=True)
        return
    cluster_manifest = multik.read_json(cluster_dir / "manifest.json")
    if not cluster_manifest.get("frozen") or cluster_manifest.get("checkpoint_sha256") != checkpoint_hash:
        raise SystemExit("cluster directory is not frozen for this checkpoint hash")
    output_dir.mkdir(parents=True, exist_ok=True)
    run, model = base._open(run_dir, args.device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    parameter_hash = base._parameter_sha256(model)
    table = model.embedding.identity_parameter().detach().cpu().numpy().astype(np.float32)
    saved_table = np.load(cluster_dir / "embedding.npy")
    if saved_table.shape != table.shape or not np.array_equal(saved_table, table):
        raise SystemExit("cluster embedding.npy is not the checkpoint identity table")
    ks = [int(item) for item in cluster_manifest["delivered_k"]]
    partitions = {k: _load_k(cluster_dir / f"k_{k}", table) for k in ks}
    decile = base._deciles(run_dir)
    conditions = _conditions(table, partitions)
    ledger = output_dir / "validation_conditions.jsonl"
    scored = _read_ledger(ledger, checkpoint_hash)
    started = time.time()
    for index, (name, meta, override) in enumerate(conditions):
        if name in scored:
            continue
        result = base._score_split(run, model, "validation", override, decile)
        scored[name] = {"name": name, **meta, "per_seed": result["per_seed"], "mean": result["mean"], "buckets": result["buckets"]}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"checkpoint_sha256": checkpoint_hash, **scored[name]}, ensure_ascii=False) + "\n")
        print(
            f"[id-intervene-multik] {index + 1}/{len(conditions)} {name} "
            f"inflow={result['mean']['inflow_mae']:.5f} elapsed={time.time() - started:.0f}s",
            flush=True,
        )
    stored = json.loads((run_dir / "validation_sampling_metrics.json").read_text(encoding="utf-8"))
    reconciliation = base._reconcile(scored["original"], stored)
    if reconciliation["max_abs_inflow_mae"] > base.RECONCILE_ATOL:
        multik.atomic_json(output_dir / "manifest.json", {
            "status": "failed_reconciliation", "multik": True, "checkpoint_sha256": checkpoint_hash,
            "reconciliation": reconciliation,
        })
        raise SystemExit(f"original validation inflow MAE differs from the saved run by {reconciliation['max_abs_inflow_mae']}")
    curve = _compression_curve(table, partitions, scored)
    selection = _tolerance_selection(curve)
    geometric_k = int(cluster_manifest["geometric_optimum"]["k"])
    test_ks = sorted({geometric_k, *[item["k"] for item in selection.values() if item["k"] is not None]})
    test = {"original": base._score_split(run, model, "test", None, decile)}
    for k in test_ks:
        test[f"representative_k{k}"] = base._score_split(run, model, "test", _override_for(table, partitions, k, "representative"), decile)
    after_parameters = base._parameter_sha256(model)
    after_checkpoint = multik.file_sha256(run_dir / "best_checkpoint.pt")
    after_table = model.embedding.identity_parameter().detach().cpu().numpy().astype(np.float32)
    if after_parameters != parameter_hash or after_checkpoint != checkpoint_hash or not np.array_equal(after_table, table):
        raise SystemExit("intervention changed the checkpoint parameters or file")
    _emit(output_dir, run_dir, scored, test, curve, selection, geometric_k, test_ks, reconciliation,
          checkpoint_hash, parameter_hash, partitions, table, decile)
    base_val = scored["original"]["mean"]["inflow_mae"]
    print(
        f"[id-intervene-multik] done original_val_inflow={base_val:.5f} geometric_k={geometric_k} test_ks={test_ks}",
        flush=True,
    )


def _load_k(directory: Path, table: np.ndarray) -> dict:
    labels = np.load(directory / "assignments.npy").astype(np.int64)
    representatives = np.load(directory / "representatives.npy").astype(np.float32)
    centroids = np.load(directory / "centroids.npy").astype(np.float32)
    if labels.shape != (table.shape[0],) or representatives.shape[1] != table.shape[1]:
        raise SystemExit(f"{directory} assignment or representative shape is wrong")
    return {"labels": labels, "representatives": representatives, "centroids": centroids}


def _override_for(table, partitions, k, kind, seed=None):
    part = partitions[k]
    if kind == "representative":
        return multik.representative_table(table, part["labels"], part["representatives"])
    if kind == "centroid":
        return multik.centroid_table(table, part["labels"])
    if kind == "random_group":
        labels = multik.random_partition(part["labels"], int(seed))
        reps = multik.representative_by_rule(table, labels)
        return multik.representative_table(table, labels, reps)
    raise ValueError(kind)


def _conditions(table, partitions):
    items = [
        ("original", {"family": "original", "k": None, "seed": None}, None),
        ("zero", {"family": "zero", "k": None, "seed": None}, np.zeros_like(table)),
    ]
    for seed in SHUFFLE_SEEDS:
        permutation = np.random.default_rng(seed).permutation(table.shape[0])
        items.append((f"shuffle_s{seed}", {"family": "shuffle", "k": None, "seed": seed}, table[permutation]))
    # K=1: the single real vector nearest the global mean is the global representative.
    items.append(("global_representative", {"family": "global_representative", "k": 1, "seed": None},
                  _override_for(table, partitions, 1, "representative")))
    for k in sorted(partitions):
        if k > 1:
            items.append((f"representative_k{k}", {"family": "representative", "k": k, "seed": None},
                          _override_for(table, partitions, k, "representative")))
        items.append((f"centroid_k{k}", {"family": "centroid", "k": k, "seed": None},
                      _override_for(table, partitions, k, "centroid")))
        if k > 1:
            for seed in RANDOM_GROUP_SEEDS:
                items.append((f"random_group_k{k}_s{seed}", {"family": "random_group", "k": k, "seed": seed},
                              _override_for(table, partitions, k, "random_group", seed)))
    return items


def _read_ledger(path: Path, checkpoint_hash: str) -> dict:
    scored = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("checkpoint_sha256") == checkpoint_hash:
                scored[row["name"]] = row
    return scored


def _val(scored, name):
    return float(scored[name]["mean"]["inflow_mae"])


def _compression_curve(table, partitions, scored) -> list[dict]:
    original = _val(scored, "original")
    rows = []
    previous = None
    for k in sorted(partitions):
        representative = _val(scored, "global_representative" if k == 1 else f"representative_k{k}")
        centroid = _val(scored, f"centroid_k{k}")
        random_values = [_val(scored, f"random_group_k{k}_s{seed}") for seed in RANDOM_GROUP_SEEDS] if k > 1 else []
        random_mean = float(np.mean(random_values)) if random_values else None
        sizes = np.bincount(partitions[k]["labels"], minlength=k)
        delta = representative - original
        row = {
            "k": k,
            "original_val_inflow_mae": original,
            "representative_val_inflow_mae": representative,
            "delta_mae": delta,
            "relative_delta": delta / original,
            "centroid_val_inflow_mae": centroid,
            "centroid_delta_mae": centroid - original,
            "random_group_val_inflow_mae_mean": random_mean,
            "random_group_val_inflow_mae_std": float(np.std(random_values, ddof=1)) if len(random_values) > 1 else None,
            "random_group_delta_mean": None if random_mean is None else random_mean - original,
            "improvement_over_random": None if random_mean is None else random_mean - representative,
            "representative_parameters": int(k * table.shape[1]),
            "original_parameters": int(table.shape[0] * table.shape[1]),
            "parameter_compression_ratio": float(k * table.shape[1] / (table.shape[0] * table.shape[1])),
            "min_class_size": int(sizes.min()),
            "max_class_size": int(sizes.max()),
            "class_sizes": " ".join(str(int(item)) for item in sizes),
            "marginal_gain_vs_previous_k": None if previous is None else previous[1] - delta,
            "previous_k": None if previous is None else previous[0],
            "marginal_gain_per_added_class": None if previous is None else (previous[1] - delta) / (k - previous[0]),
        }
        rows.append(row)
        previous = (k, delta)
    return rows


def _tolerance_selection(curve: list[dict]) -> dict:
    out = {}
    for tolerance in TOLERANCES:
        hit = next((row["k"] for row in curve if row["relative_delta"] <= tolerance), None)
        out[f"{int(round(tolerance * 100))}pct"] = {
            "tolerance": tolerance,
            "k": hit,
            "note": None if hit is not None else "not reached within the scanned K grid; no extrapolation",
        }
    return out


def _emit(output_dir, run_dir, scored, test, curve, selection, geometric_k, test_ks, reconciliation,
          checkpoint_hash, parameter_hash, partitions, table, decile) -> None:
    original_val = scored["original"]
    rows = []
    for name, entry in scored.items():
        for seed, metrics in entry["per_seed"].items():
            rows.append(_row("validation", name, entry, seed, metrics, original_val["per_seed"][seed]["inflow_mae"]))
        rows.append(_row("validation", name, entry, "mean", entry["mean"], original_val["mean"]["inflow_mae"]))
    multik.write_csv(output_dir / "validation_metrics.csv", rows)
    test_rows = []
    for name, payload in test.items():
        meta = {"family": "original" if name == "original" else "representative", "k": None if name == "original" else int(name.split("k")[-1]), "seed": None}
        for seed, metrics in payload["per_seed"].items():
            test_rows.append(_row("test", name, meta, seed, metrics, test["original"]["per_seed"][seed]["inflow_mae"]))
        test_rows.append(_row("test", name, meta, "mean", payload["mean"], test["original"]["mean"]["inflow_mae"]))
        values = [float(payload["per_seed"][seed]["inflow_mae"]) for seed in payload["per_seed"]]
        test_rows.append({**_row("test", name, meta, "std", {key: None for key in METRIC_FIELDS}, 0.0),
                          "inflow_mae": float(np.std(values, ddof=1)), "delta_inflow_mae": None})
    multik.write_csv(output_dir / "test_metrics.csv", test_rows)
    multik.write_csv(output_dir / "compression_k_sweep.csv", curve)
    bucket_rows = []
    for name, entry in scored.items():
        if not (name in {"original", "zero", "global_representative"} or name.startswith("representative_k")):
            continue
        for seed, buckets in entry["buckets"].items():
            for family, labels in (
                ("hour", [f"{hour:02d}" for hour in range(24)]),
                ("decile", [str(item) for item in range(10)]),
                ("observation", ["zero_observation", "positive_observation"]),
            ):
                for index, label in enumerate(labels):
                    bucket = buckets[family][index]
                    count = int(bucket["n"])
                    bucket_rows.append({
                        "condition": name, "seed": seed, "family": family, "bin": label, "n": count,
                        "signed_bias": None if count == 0 else bucket["signed"] / count,
                        "inflow_mae": None if count == 0 else bucket["abs"] / count,
                    })
    multik.write_csv(output_dir / "validation_buckets.csv", bucket_rows)
    base_summary = _baseline_summary(scored)
    multik.atomic_json(output_dir / "manifest.json", {
        "status": "complete",
        "multik": True,
        "run_dir": Path(run_dir).as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "parameter_sha256": parameter_hash,
        "checkpoint_unchanged": True,
        "parameters_unchanged": True,
        "identity_table_restored": True,
        "reconciliation": reconciliation,
        "geometric_k": geometric_k,
        "test_k": test_ks,
        "tolerance_selection": selection,
        "baselines": base_summary,
        "shuffle_seeds": list(SHUFFLE_SEEDS),
        "random_group_seeds": list(RANDOM_GROUP_SEEDS),
        "delta_definition": "condition inflow MAE minus original inflow MAE; positive means worse",
        "random_group_rule": "same class count and sizes, members reassigned at random, real nearest-to-mean member as representative",
        "centroid_note": "centroid replacement is a diagnostic control, not the formal representative scheme",
        "test_policy": "test scores only original, the pre-fixed geometric K, and the validation-selected tolerance Ks",
        "conditions": sorted(scored),
    })


def _baseline_summary(scored) -> dict:
    def mean_std(prefix):
        values = [_val(scored, f"{prefix}_s{seed}") for seed in SHUFFLE_SEEDS]
        return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}

    return {
        "original": _val(scored, "original"),
        "zero": _val(scored, "zero"),
        "shuffle": mean_std("shuffle"),
        "global_representative": _val(scored, "global_representative"),
    }


def _row(split, name, meta, seed, metrics, baseline) -> dict:
    row = {"split": split, "condition": name, "family": meta.get("family"), "k": meta.get("k"), "random_seed": meta.get("seed"), "seed": seed}
    for key in METRIC_FIELDS:
        row[key] = metrics.get(key)
    row["delta_inflow_mae"] = None if metrics.get("inflow_mae") is None else float(metrics["inflow_mae"]) - float(baseline)
    return row


if __name__ == "__main__":
    main()
