"""Flatten per-frequency intervention JSONL into the audit CSV tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
CODE = scratch("mstt_adaptive_embedding_deep_audit")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
CACHE = scratch("mstt_adaptive_embedding_deep_audit") / "cache"
PERIODS = ("30min", "1h", "2h", "day")


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in fields})


def cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "nan" if not np.isfinite(value) else format(value, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    return value


def load_records() -> list[dict]:
    records = []
    for path in sorted(CACHE.glob("*_test_core.jsonl")) + sorted(CACHE.glob("*_validation_screen.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def mean_metrics(record: dict) -> dict:
    seeds = record["seeds"]
    keys = [key for key, value in seeds[0]["metrics"].items() if isinstance(value, (int, float))]
    out = {}
    for key in keys:
        out[key] = float(np.mean([row["metrics"][key] for row in seeds]))
    out["seed_count"] = len(seeds)
    return out


def main() -> None:
    records = load_records()
    if not records:
        raise SystemExit("no intervention jsonl found")
    baseline = {}
    for record in records:
        if record["name"] == "identity":
            baseline[(record["period"], record["split"])] = mean_metrics(record)
    flat = []
    by_seed = []
    groups = []
    for record in records:
        summary = mean_metrics(record)
        base = baseline[(record["period"], record["split"])]
        row = {
            "period": record["period"],
            "split": record["split"],
            "name": record["name"],
            "family": record["family"],
            "seed_count": summary["seed_count"],
        }
        for key, value in summary.items():
            if key == "seed_count":
                continue
            row[key] = value
            if key in base and key.endswith("_mae"):
                row[f"delta_{key}"] = value - base[key]
                row[f"relative_{key}"] = (value - base[key]) / base[key] if base[key] else float("nan")
        flat.append(row)
        for seed_row in record["seeds"]:
            by_seed.append(
                {
                    "period": record["period"],
                    "split": record["split"],
                    "name": record["name"],
                    "family": record["family"],
                    "sampling_seed": seed_row["sampling_seed"],
                    **seed_row["metrics"],
                }
            )
            for group in seed_row["groups"]:
                groups.append(
                    {
                        "period": record["period"],
                        "split": record["split"],
                        "name": record["name"],
                        "sampling_seed": seed_row["sampling_seed"],
                        **group,
                    }
                )
    test_rows = [row for row in flat if row["split"] == "test"]
    write_csv(CODE / "component_ablation_results.csv", [row for row in test_rows if row["family"] in {"identity", "ablation", "anova"}])
    write_csv(CODE / "component_scaling_results.csv", [row for row in flat if row["family"] == "scaling"])
    write_csv(CODE / "temporal_permutation_results.csv", [row for row in test_rows if row["family"] == "time_permutation"])
    write_csv(CODE / "road_permutation_results.csv", [row for row in test_rows if row["family"] == "road_permutation"])
    write_csv(CODE / "local_road_intervention_results.csv", [row for row in flat if row["family"] == "local"])
    write_csv(CODE / "low_rank_reconstruction_results.csv", [row for row in test_rows if row["family"] == "low_rank"])
    write_csv(CODE / "statistical_replacement_results.csv", [row for row in test_rows if row["family"] == "statistics"])
    write_csv(CODE / "identity_reproduction.csv", [row for row in test_rows if row["family"] == "identity"])
    write_csv(CODE / "intervention_by_sampling_seed.csv", [row for row in by_seed if row["split"] == "test"])
    for kind, filename in (
        ("flow_decile", "intervention_by_flow_group.csv"),
        ("hour", "intervention_by_tod.csv"),
        ("observation_count", "intervention_by_observation_sparsity.csv"),
        ("historical_deviation", "intervention_by_historical_deviation.csv"),
        ("true_inflow", "intervention_by_true_inflow.csv"),
    ):
        chosen = [row for row in groups if row["group_kind"] == kind and row["split"] == "test" and row["name"] in {"identity", "zero", "static_S", "residual_R", "remove_A", "remove_C", "G_A", "road_global_perm_seed_0", "road_within_decile_seed_0"}]
        # Equal-weight mean across seeds of the summed absolute error.
        pooled = {}
        for row in chosen:
            key = (row["period"], row["name"], row["group_label"])
            pooled.setdefault(key, []).append(row)
        reduced = []
        for (period, name, label), items in pooled.items():
            reduced.append(
                {
                    "period": period,
                    "name": name,
                    "group_kind": kind,
                    "group_label": label,
                    "seed_count": len(items),
                    "road_slot_count": float(np.mean([item["road_slot_count"] for item in items])),
                    "sum_abs_inflow": float(np.mean([item["sum_abs_inflow"] for item in items])),
                    "sum_signed_inflow": float(np.mean([item["sum_signed_inflow"] for item in items])),
                    "sum_truth": float(np.mean([item["sum_truth"] for item in items])),
                }
            )
        write_csv(CODE / filename, reduced)
    write_csv(CODE / "all_intervention_results.csv", flat)
    print(f"aggregated {len(records)} records")


if __name__ == "__main__":
    main()
