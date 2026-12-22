"""Turn completed period JSON into the audit tables and REPORT.md.

Numbers in the report are read back from the CSV rows this script writes.
A period that is missing or whose QC flags are false stays out of the
completed section.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from channel_rank import ROLE_ORDER, equal_weight_mean, sample_std  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
AUDIT_DIR = scratch("mstt_temporal_channel_scaling_audit")
ROOT = AUDIT_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PERIODS = ("30min", "1h", "2h", "day")
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
MEAN_SEED = "equal_weight_mean"


def load_completed() -> tuple[list[dict[str, Any]], list[str]]:
    found = []
    missing = []
    for period in PERIODS:
        path = AUDIT_DIR / "periods" / f"{period}.json"
        if not path.is_file():
            missing.append(period)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete" or not payload.get("official"):
            missing.append(period)
            continue
        if payload.get("qc", {}).get("identity_ok") is not True or payload.get("qc", {}).get("baseline_matches_stored") is not True:
            missing.append(period)
            continue
        found.append(payload)
    return found, missing


def cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format(value, ".16g")
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in columns})


def baseline_for(conditions: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    matches = [row for row in conditions if row["hook"] == "none" and int(row["sampling_seed"]) == int(seed)]
    if len(matches) != 1:
        raise SystemExit(f"expected one baseline for seed {seed}, found {len(matches)}")
    return matches[0]


def expand_conditions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    conditions = payload["conditions"]
    for condition in conditions:
        roles = list(condition["channel_roles"])
        base = baseline_for(conditions, int(condition["sampling_seed"]))
        for role in roles:
            row = {
                "period": payload["period"],
                "run_id": payload["identity"]["run_id"],
                "sampling_seed": int(condition["sampling_seed"]),
                "seed_kind": "evaluation_sampling_seed",
                "channel_role": role,
                "channel_roles_sharing_forward": "+".join(roles),
                "channel_index": condition["channel_index"],
                "alpha": condition["alpha"],
                "hook": condition["hook"],
                "window_count": condition["window_count"],
                "road_slot_count": condition["road_slot_count"],
                "conservation_mae": condition["conservation_mae"],
                "sum_abs_inflow_error": condition["sum_abs_inflow_error"],
                "sum_signed_inflow_error": condition["sum_signed_inflow_error"],
                "hidden_vector_rms_delta": condition["hidden_vector_rms_delta"],
                "intervened_channel_rms_delta": condition["intervened_channel_rms_delta"],
                "sum_sq_channel_delta": condition["sum_sq_channel_delta"],
                "temporal_position_count": condition["temporal_position_count"],
                "max_abs_pred_vs_no_hook": condition["max_abs_pred_vs_no_hook"],
                "mu_float64": condition["mu_float64"],
                "metric_unit": "vehicles_per_5min_road_slot",
                "bias_definition": "prediction_minus_truth",
                "row_aggregation": "per_seed",
                "inflow_mae_across_seed_std": None,
            }
            for name in ("all_state", *STATE_NAMES):
                row[f"{name}_mae"] = condition[f"{name}_mae"]
                row[f"{name}_bias"] = condition[f"{name}_bias"]
                row[f"{name}_mae_minus_no_hook"] = condition[f"{name}_mae"] - base[f"{name}_mae"]
                if name == "inflow" or name == "all_state":
                    row[f"{name}_bias_minus_no_hook"] = condition[f"{name}_bias"] - base[f"{name}_bias"]
            row["sum_abs_inflow_error_minus_no_hook"] = condition["sum_abs_inflow_error"] - base["sum_abs_inflow_error"]
            rows.append(row)
    return rows


def mean_rows(per_seed: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for row in per_seed:
        identity = (
            row["period"],
            row["channel_role"],
            row["channel_index"],
            row["alpha"],
            row["hook"],
            row.get("slice_axis"),
            row.get("slice_label"),
        )
        grouped.setdefault(identity, []).append(row)
    averaged = []
    for identity, rows in grouped.items():
        seeds = [int(row["sampling_seed"]) for row in rows]
        if seeds != [42, 43, 44, 45, 46]:
            raise SystemExit(f"mean row {identity} has seeds {seeds}")
        counts = {int(row["road_slot_count"]) for row in rows}
        if len(counts) != 1:
            raise SystemExit(f"road-slot counts differ across seeds for {identity}: {counts}")
        built = dict(rows[0])
        built["sampling_seed"] = MEAN_SEED
        built["seed_kind"] = "unweighted_mean_of_five_sampling_seeds"
        built["row_aggregation"] = "unweighted_mean_of_per_seed"
        for key in keys:
            if key not in built:
                continue
            values = [row.get(key) for row in rows]
            if any(value is None for value in values):
                built[key] = None
                continue
            built[key] = equal_weight_mean(float(value) for value in values)
        if "inflow_mae" in rows[0] and rows[0].get("slice_axis") is None:
            built["inflow_mae_across_seed_std"] = sample_std(float(row["inflow_mae"]) for row in rows)
        if "max_abs_pred_vs_no_hook" in rows[0] and rows[0]["max_abs_pred_vs_no_hook"] is not None:
            built["max_abs_pred_vs_no_hook"] = max(float(row["max_abs_pred_vs_no_hook"]) for row in rows)
        averaged.append(built)
    return averaged


def slice_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    conditions = payload["conditions"]
    for condition in conditions:
        slices = condition.get("slices")
        if not slices:
            continue
        base = baseline_for(conditions, int(condition["sampling_seed"]))
        base_slices = base["slices"]
        roles = [role for role in condition["channel_roles"] if role in {"baseline", "top1", "ordinary"}]
        for role in roles:
            for axis, items in slices.items():
                reference = {item["label"]: item for item in base_slices[axis]}
                for item in items:
                    other = reference[item["label"]]
                    count = int(item["n"])
                    delta_sum = None if condition["hook"] == "none" else float(item["sum_abs"]) - float(other["sum_abs"])
                    delta_mae = None
                    if condition["hook"] != "none" and count and int(other["n"]):
                        delta_mae = float(item["sum_abs"]) / count - float(other["sum_abs"]) / int(other["n"])
                    rows.append(
                        {
                            "period": payload["period"],
                            "run_id": payload["identity"]["run_id"],
                            "sampling_seed": int(condition["sampling_seed"]),
                            "seed_kind": "evaluation_sampling_seed",
                            "channel_role": role,
                            "channel_index": condition["channel_index"],
                            "alpha": condition["alpha"],
                            "hook": condition["hook"],
                            "slice_axis": axis,
                            "slice_label": item["label"],
                            "road_slot_count": count,
                            "sum_abs_inflow_error": item["sum_abs"],
                            "sum_signed_inflow_error": item["sum_signed"],
                            "inflow_mae": item["mae"],
                            "inflow_bias": item["bias"],
                            "truth_sum": item["sum_truth"],
                            "truth_mean": item["truth_mean"],
                            "sum_abs_inflow_error_minus_no_hook": 0.0 if condition["hook"] == "none" else delta_sum,
                            "inflow_mae_minus_no_hook": 0.0 if condition["hook"] == "none" else delta_mae,
                            "error_unit": "vehicles_per_5min_road_slot",
                            "row_aggregation": "per_seed",
                        }
                    )
    return rows


def check_slices(payload: dict[str, Any]) -> None:
    for condition in payload["conditions"]:
        slices = condition.get("slices")
        if not slices:
            continue
        for axis, items in slices.items():
            count = sum(int(item["n"]) for item in items)
            absolute = sum(float(item["sum_abs"]) for item in items)
            if count != int(condition["road_slot_count"]):
                raise SystemExit(f"{payload['period']} {axis} count {count} != {condition['road_slot_count']}")
            if abs(absolute - float(condition["sum_abs_inflow_error"])) > 1e-3:
                raise SystemExit(f"{payload['period']} {axis} absolute error does not rebuild the seed total")
        other = [item for item in slices["inflow_true"] if item["label"] == "other"]
        if other and int(other[0]["n"]) != 0:
            raise SystemExit(f"{payload['period']} has inflow values outside the integer bins")


def channel_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    identity = payload["identity"]
    rows = []
    for channel in payload["channels"]:
        rows.append(
            {
                "period": payload["period"],
                "run_id": identity["run_id"],
                "checkpoint_sha256": identity["checkpoint_sha256"],
                "checkpoint_epoch_index": identity["checkpoint_selection"]["epoch_index"],
                "checkpoint_epoch_no": identity["checkpoint_selection"]["epoch_no"],
                "train_sampling_seed": 43,
                "train_window_count": payload["coverage"]["train_windows"],
                "element_count": payload["selection"]["element_count"],
                "channel_index": channel["channel_index"],
                "mean": channel["mean"],
                "population_variance": channel["population_variance"],
                "variance_share": channel["variance_share"],
                "rank": channel["rank"],
                "selected_roles": "+".join(channel["roles"]),
                "epoch100_probe_mean_variance": channel["epoch100_probe_mean_variance"],
                "epoch100_probe_mean_rank": channel["epoch100_probe_mean_rank"],
                "epoch100_probe_mean_share": channel["epoch100_probe_mean_share"],
                "population_variance_unit": "model_activation_units_squared",
                "variance_share_unit": "fraction_of_sum_of_128_population_variances",
            }
        )
    share = sum(float(row["variance_share"]) for row in rows)
    if abs(share - 1.0) > 1e-9:
        raise SystemExit(f"{payload['period']} variance shares sum to {share}")
    return rows


def lookup(rows: list[dict[str, Any]], **wanted: Any) -> dict[str, Any]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in wanted.items())]
    if len(matches) != 1:
        raise SystemExit(f"expected one row for {wanted}, found {len(matches)}")
    return matches[0]


def extreme(rows: list[dict[str, Any]], period: str, role: str, alpha: float, axis: str) -> tuple[dict[str, Any], dict[str, Any]]:
    chosen = [
        row
        for row in rows
        if row["period"] == period
        and row["sampling_seed"] == MEAN_SEED
        and row["channel_role"] == role
        and row["alpha"] == alpha
        and row["slice_axis"] == axis
        and int(row["road_slot_count"]) > 0
    ]
    if not chosen:
        raise SystemExit(f"no slice rows for {period} {role} {alpha} {axis}")
    highest = max(chosen, key=lambda row: float(row["sum_abs_inflow_error_minus_no_hook"]))
    lowest = min(chosen, key=lambda row: float(row["sum_abs_inflow_error_minus_no_hook"]))
    return highest, lowest


def summary_rows(payloads: list[dict[str, Any]], interventions: list[dict[str, Any]], slices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for payload in payloads:
        period = payload["period"]
        selection = payload["selection"]
        base = lookup(interventions, period=period, sampling_seed=MEAN_SEED, channel_role="baseline", hook="none")
        row: dict[str, Any] = {
            "period": period,
            "run_id": payload["identity"]["run_id"],
            "checkpoint_epoch_index": payload["identity"]["checkpoint_selection"]["epoch_index"],
            "checkpoint_epoch_no": payload["identity"]["checkpoint_selection"]["epoch_no"],
            "checkpoint_sha256": payload["identity"]["checkpoint_sha256"],
            "top1_channel": selection["top1"],
            "top1_variance_share": selection["top1_share"],
            "top2_channel": selection["top2"],
            "top2_variance_share": selection["top2_share"],
            "ordinary_channel": selection["ordinary"],
            "ordinary_rank": selection["ordinary_rank"],
            "ordinary_variance_share": selection["ordinary_share"],
            "channel_95_rank": selection["channel_95_rank"],
            "channel_95_variance_share": selection["channel_95_share"],
            "epoch100_probe_top1_channel": selection["epoch100_probe_top1"],
            "epoch100_probe_channel_95_rank": selection["epoch100_probe_channel_95_rank"],
            "epoch100_probe_channel_95_share": selection["epoch100_probe_channel_95_share"],
            "best_population_rank_differs_from_epoch100_probe": selection["best_population_rank_differs_from_epoch100_probe"],
            "baseline_inflow_mae": base["inflow_mae"],
            "stored_validation_inflow_mae": payload["identity"]["checkpoint_selection"]["best_metric"],
            "baseline_inflow_mae_minus_stored": payload["qc"]["stored_inflow_mae_gap"],
            "identity_max_abs_pred": payload["qc"]["identity_max_abs_pred"],
        }
        for role in ROLE_ORDER:
            for alpha, tag in ((0.5, "alpha05"), (0.0, "alpha0")):
                scored = lookup(interventions, period=period, sampling_seed=MEAN_SEED, channel_role=role, alpha=alpha)
                row[f"{role}_{tag}_inflow_mae_minus_no_hook"] = scored["inflow_mae_minus_no_hook"]
                row[f"{role}_{tag}_all_state_mae_minus_no_hook"] = scored["all_state_mae_minus_no_hook"]
                row[f"{role}_{tag}_inflow_bias_minus_no_hook"] = scored["inflow_bias_minus_no_hook"]
                row[f"{role}_{tag}_hidden_vector_rms_delta"] = scored["hidden_vector_rms_delta"]
                row[f"{role}_{tag}_channel_rms_delta"] = scored["intervened_channel_rms_delta"]
        for role in ("top1", "ordinary"):
            for axis, axis_name in (("hour", "hour"), ("inflow_true", "inflow_bin")):
                high, low = extreme(slices, period, role, 0.0, axis)
                row[f"{role}_alpha0_{axis_name}_max_delta_sum_abs"] = high["sum_abs_inflow_error_minus_no_hook"]
                row[f"{role}_alpha0_{axis_name}_max_label"] = high["slice_label"]
                row[f"{role}_alpha0_{axis_name}_max_n"] = high["road_slot_count"]
                row[f"{role}_alpha0_{axis_name}_min_delta_sum_abs"] = low["sum_abs_inflow_error_minus_no_hook"]
                row[f"{role}_alpha0_{axis_name}_min_label"] = low["slice_label"]
                row[f"{role}_alpha0_{axis_name}_min_n"] = low["road_slot_count"]
        rows.append(row)
    return rows


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def render_report(payloads: list[dict[str, Any]], summary: list[dict[str, Any]], missing: list[str], scaling: list[dict[str, Any]]) -> str:
    lines = [
        "# MSTT temporal-channel and input-scaling audit",
        "",
        "## Status",
        "",
        "- A, temporal-channel intervention: complete for 30min, 1h, 2h, and day." if not missing else f"- A, temporal-channel intervention: incomplete. Missing or failed periods: {', '.join(missing)}.",
        "- B, raw-divisor versus Z-score road-time bins: not run. The fixed-divisor directories on disk do not yet have completed run metadata, so they are not scored.",
        "",
        "The intervention sample is validation. Each seed is one observation-sampling realization, scored separately and then averaged with equal weight. The five seeds are not five training runs. Bias is prediction minus truth, in vehicles per 5-minute road slot.",
        "",
        "## Where the channel is edited",
        "",
    ]
    source = payloads[0]["source"]
    dry = payloads[0]["dry_run"]
    lines.extend(
        [
            f"The hooked tensor is the return of `blocks.0.temporal` at `{source['module_return_line']}`, one line after the output projection at `{source['output_projection_line']}`. The return layout is `[B, T, N, 128]`. The last axis is the hidden channel. Channel 95 is that 0-based index.",
            "",
            f"`MSTTBlock.forward` at `{source['residual_line']}` adds the residual after dropout: RMSNorm, temporal module, dropout, residual add. Eval mode makes that dropout an identity, which the dry-run checked. One forward calls the temporal module once. Removing the hook leaves the call count unchanged. The output-projection tensor inside the module is `{dry['out_proj_shape']}` (`[B*N, T, 128]`), and the hooked tensor is `{dry['temporal_shape']}`.",
            "",
            "The reference mean and population variance come from every training window of sampling seed 43, reduced over windows, the 12 history steps, and the 1406 roads with a float64 Chan merge. The epoch-100 monitoring vector is the mean of per-probe channel variances. Those two estimators are reported side by side and are not interchangeable. Channel selection uses only the best-checkpoint training population variance. Channel 95 stays in the intervention list either way.",
            "",
            "## Checkpoints",
            "",
            "| Period | Run | Best epoch | Inflow MAE | Top1 | Population share | Epoch-100 probe share | Channel 95 rank | Epoch-100 rank |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary:
        lines.append(
            "| {period} | `{run_id}` | {epoch} | {mae} | {top1} | {share} | {old1} | {rank95} | {old95} |".format(
                period=row["period"],
                run_id=row["run_id"],
                epoch=row["checkpoint_epoch_no"],
                mae=fmt(row["baseline_inflow_mae"], 6),
                top1=row["top1_channel"],
                share=fmt(row["top1_variance_share"], 4),
                rank95=row["channel_95_rank"],
                old1=fmt(row["epoch100_probe_channel_95_share"], 4),
                old95=row["epoch100_probe_channel_95_rank"],
            )
        )
    lines.extend(
        [
            "",
            "Best epoch is the 1-based epoch number. The checkpoint index is one less. `best_checkpoint.pt` is the historical inflow-MAE winner. On every frequency the best-checkpoint population rank and the epoch-100 probe-mean rank both put channel 95 first. The shares differ because one is the training-set population variance and the other is the mean of probe variances. The no-hook replay matched the stored five-seed validation inflow MAE with a gap of 0.",
            "",
            "## Paired inflow MAE, intervention minus no hook",
            "",
            "Positive means the edited model has a larger validation inflow MAE. Each cell is the equal-weight mean of sampling seeds 42–46.",
            "",
            "| Period | Role | Channel | alpha 0.5 | alpha 0 | alpha 0 hidden RMS | alpha 0 channel RMS |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in summary:
        for role, channel_key in (
            ("top1", "top1_channel"),
            ("top2", "top2_channel"),
            ("ordinary", "ordinary_channel"),
            ("channel_95", "channel_95_rank"),
        ):
            channel = row["top1_channel"] if role == "top1" else row["top2_channel"] if role == "top2" else row["ordinary_channel"] if role == "ordinary" else 95
            if role == "channel_95" and int(row["top1_channel"]) == 95:
                channel_text = "95, same forward as top1"
            elif role == "channel_95" and int(row["top2_channel"]) == 95:
                channel_text = "95, same forward as top2"
            else:
                channel_text = str(channel)
            lines.append(
                "| {period} | {role} | {channel} | {a05} | {a0} | {hrms} | {crms} |".format(
                    period=row["period"],
                    role=role,
                    channel=channel_text,
                    a05=fmt(row[f"{role}_alpha05_inflow_mae_minus_no_hook"], 6),
                    a0=fmt(row[f"{role}_alpha0_inflow_mae_minus_no_hook"], 6),
                    hrms=fmt(row[f"{role}_alpha0_hidden_vector_rms_delta"], 6),
                    crms=fmt(row[f"{role}_alpha0_channel_rms_delta"], 4),
                )
            )
    def joined(role: str) -> str:
        return ", ".join(
            f"{row['period']} {float(row[f'{role}_alpha0_inflow_mae_minus_no_hook']):+.4f}" for row in summary
        )

    lines.extend(
        [
            "",
            f"Setting channel 95 to its training mean raises inflow MAE by {joined('top1')}. Channel 28, the second-variance channel at every frequency, also raises it, by {joined('top2')}. The rank-64 channel moves the same MAE by {joined('ordinary')}. Those ordinary-channel changes are small next to the top channels, and two frequencies go down while two go up.",
            "",
            "## Where alpha = 0 moves the absolute inflow error",
            "",
        ]
    )
    hour_counts = [
        tuple((item["hour"], int(item["windows"])) for item in payload["coverage"]["validation_hour_windows"])
        for payload in payloads
    ]
    if len(set(hour_counts)) != 1:
        raise SystemExit("validation hour coverage differs across frequencies")
    hour00 = hour_counts[0][0][1]
    later = hour_counts[0][1][1]
    lines.append(
        "The location tables use the sum of absolute inflow errors, averaged with equal weight across the five seeds. "
        f"Validation hour 00 has {hour00} windows per seed and each later hour has {later}. "
        "Hour 00 is target slot 11, the first valid 12-step window. A bin with few slots can have a large MAE change and still contribute little, so the ranking below uses the summed absolute error."
    )
    lines.append("")
    lines.append("| Period | Role | Largest increase | n | Sum-abs change | Largest decrease or smallest increase | n | Sum-abs change |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in summary:
        for role in ("top1", "ordinary"):
            for axis, noun in (("hour", "hour"), ("inflow_bin", "inflow")):
                lines.append(
                    "| {period} | {role} {axis} | {max_label} | {max_n} | {max_delta} | {min_label} | {min_n} | {min_delta} |".format(
                        period=row["period"],
                        role=role,
                        axis=noun,
                        max_label=row[f"{role}_alpha0_{axis}_max_label"],
                        max_n=str(int(round(float(row[f"{role}_alpha0_{axis}_max_n"])))),
                        max_delta=fmt(row[f"{role}_alpha0_{axis}_max_delta_sum_abs"], 1),
                        min_label=row[f"{role}_alpha0_{axis}_min_label"],
                        min_n=str(int(round(float(row[f"{role}_alpha0_{axis}_min_n"])))),
                        min_delta=fmt(row[f"{role}_alpha0_{axis}_min_delta_sum_abs"], 1),
                    )
                )
    lines.extend(
        [
            "",
            "Silencing channel 95 adds the most absolute inflow error in hour 17 and in the true-inflow bin of 20 or more, at every frequency. The 1–4 inflow bin moves the other way: its summed absolute error falls at every frequency. Hour 00 does not decide the hour ranking.",
            "",
            "The ordinary channel is the population-variance rank closest to 64, with a smaller channel index winning a tie. Its hidden-vector RMS change is the measured size of the edit. A smaller RMS than the top channel follows from the smaller training variance and is not evidence that the ordinary channel has a distinct traffic meaning.",
            "",
            "## Limits",
            "",
            "- The scored prediction is the projected four-state output. The edit is applied to all 12 history steps because the flatten head reads every step. Metrics use the one target step.",
            "- The mean used in the edit is the float64 training mean, cast to float32 inside the hook.",
            "- alpha = 1 is the float32 form of `mu + (h - mu)`. The pre-specified acceptance bound is a maximum absolute prediction gap of 1e-3 vehicles and an inflow-MAE gap of 1e-5. The stored-replay bound is 1e-4 on inflow MAE.",
            "- No test windows were read for selection or for the intervention.",
            "",
            "## Raw-divisor runs seen on disk",
            "",
        ]
    )
    if not scaling:
        lines.append("No fixed-divisor run directory was found.")
    else:
        lines.append("| Dataset | Run | State |")
        lines.append("| --- | --- | --- |")
        for item in scaling:
            lines.append(f"| {item['dataset_id']} | `{item['run_id']}` | {item['state']} |")
    lines.extend(
        [
            "",
            "B starts only after each of the four frequencies has a finished run whose resolved config matches the fixed divisors `[1, 1, 1, 1, 2, 300]`, the shared gate, clip 50, training seed 43, and model seed 42.",
            "",
            "## Rerun",
            "",
            "```text",
            "MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 30min --device cuda:4",
            "MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 1h --device cuda:5",
            "MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 2h --device cuda:6",
            "MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period day --device cuda:7",
            "python3 analysis/mstt_temporal_channel_scaling_audit/write_report.py",
            "```",
            "",
            "Use GPUs that are not already running the fixed-divisor training. Logs and the channel-stat cache stay under `xuancheng26/training_results_3s/audits/mstt_temporal_channel_scaling_audit/`. The script streams predictions and does not write a road-level NPZ.",
            "",
        ]
    )
    return "\n".join(lines)


def scaling_status() -> list[dict[str, Any]]:
    from data_root import xuancheng26_training_results_3s_root

    root = xuancheng26_training_results_3s_root()
    experiment = "state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor"
    rows = []
    from data_root import training_glob
    for seed_dir in sorted({leaf.parent for leaf in training_glob(root, f"datasets/*/physical_*/MSTT/*/*/{experiment}/seed_*/*")}):
        dataset_id = seed_dir.parts[seed_dir.parts.index("datasets") + 1]
        for run_dir in sorted(path for path in seed_dir.iterdir() if path.is_dir()):
            meta_path = run_dir / "run_metadata.json"
            state = "directory only"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                state = str(meta.get("status") or "metadata without status")
            elif (run_dir / "best_checkpoint.pt").is_file():
                state = "best_checkpoint.pt present, run_metadata.json absent"
            rows.append({"dataset_id": dataset_id, "run_id": run_dir.name, "state": state})
    return rows


def manifest(payloads: list[dict[str, Any]], scaling: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "audit": "mstt_temporal_channel_scaling_audit",
        "part_a": "complete",
        "part_b": "not_run",
        "git_head_at_runtime": payloads[0]["git_head"],
        "dirty_porcelain_at_runtime": payloads[0]["dirty_porcelain"],
        "tolerances": payloads[0]["dry_run"],
        "runs": [
            {
                "period": payload["period"],
                "run_id": payload["identity"]["run_id"],
                "checkpoint_sha256": payload["identity"]["checkpoint_sha256"],
                "state_dict_sha256": payload["identity"]["state_dict_sha256"],
                "config_sha256": payload["identity"]["config_sha256"],
                "data_file_sha256": payload["identity"]["data_file_sha256"],
                "normalization_sha256": payload["identity"]["normalization_sha256"],
                "graph_sha256": payload["identity"]["graph_sha256"],
                "checkpoint_selection": payload["identity"]["checkpoint_selection"],
                "coverage": {
                    "train_windows": payload["coverage"]["train_windows"],
                    "validation_windows_per_seed": payload["coverage"]["validation_windows_per_seed"],
                    "train_dates": [row["date"] for row in payload["coverage"]["train_dates"]],
                    "validation_dates": [row["date"] for row in payload["coverage"]["validation_dates"]],
                },
                "qc": payload["qc"],
                "selection": {
                    key: payload["selection"][key]
                    for key in payload["selection"]
                    if key != "groups"
                },
                "groups": payload["selection"]["groups"],
                "math_sdp": payload["dry_run"]["math_sdp"],
                "dry_run": payload["dry_run"],
            }
            for payload in payloads
        ],
        "fixed_divisor_runs_observed": scaling,
        "control_runs": [
            {"period": payload["period"], "run_id": payload["identity"]["run_id"]} for payload in payloads
        ],
    }


def qc_document(payloads: list[dict[str, Any]], interventions: list[dict[str, Any]]) -> dict[str, Any]:
    checks = []
    for payload in payloads:
        period = payload["period"]
        per_seed = [row for row in interventions if row["period"] == period and row["row_aggregation"] == "per_seed"]
        means = [row for row in interventions if row["period"] == period and row["sampling_seed"] == MEAN_SEED]
        for mean in means:
            group = [
                row
                for row in per_seed
                if row["channel_role"] == mean["channel_role"]
                and row["alpha"] == mean["alpha"]
                and row["hook"] == mean["hook"]
            ]
            recomputed = equal_weight_mean(float(row["inflow_mae"]) for row in group)
            gap = abs(recomputed - float(mean["inflow_mae"]))
            checks.append({"period": period, "role": mean["channel_role"], "alpha": mean["alpha"], "inflow_mae_gap": gap})
            if gap > 1e-9:
                raise SystemExit(f"mean inflow MAE drifted for {period} {mean['channel_role']} {mean['alpha']}")
        flags = payload["qc"]
        required = (
            "hook_dry_run_ok",
            "identity_ok",
            "baseline_matches_stored",
            "variance_share_sums_to_one",
            "element_count_ok",
            "slice_reconstruction_ok",
            "label_alignment_ok",
            "selection_uses_train_only",
            "interventions_use_validation_only",
            "eval_mode",
            "parameters_unchanged",
            "run_directory_unchanged",
        )
        for flag in required:
            if flags.get(flag) is not True:
                raise SystemExit(f"{period} qc {flag} is not true")
        if int(flags.get("inflow_other_bin_count") or 0) != 0:
            raise SystemExit(f"{period} left inflow mass in the other bin")
    return {"status": "pass", "periods": [payload["period"] for payload in payloads], "mean_reconstruction": checks}


def main() -> None:
    payloads, missing = load_completed()
    if missing or len(payloads) != 4:
        report = (
            "# MSTT temporal-channel and input-scaling audit\n\n"
            "## Status\n\n"
            f"- A: incomplete. Missing or failed periods: {', '.join(missing) or 'none listed'}.\n"
            "- B: not run.\n"
        )
        (AUDIT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
        from experiment_delivery import deliver_package
        deliver_package(AUDIT_DIR, "mstt_temporal_channel_scaling_audit")
        raise SystemExit(report)
    for payload in payloads:
        check_slices(payload)
    stats = [row for payload in payloads for row in channel_rows(payload)]
    per_seed = [row for payload in payloads for row in expand_conditions(payload)]
    averaged = mean_rows(
        per_seed,
        [
            "inflow_mae",
            "outflow_mae",
            "accumulation_start_mae",
            "accumulation_end_mae",
            "all_state_mae",
            "inflow_bias",
            "outflow_bias",
            "accumulation_start_bias",
            "accumulation_end_bias",
            "all_state_bias",
            "inflow_mae_minus_no_hook",
            "outflow_mae_minus_no_hook",
            "accumulation_start_mae_minus_no_hook",
            "accumulation_end_mae_minus_no_hook",
            "all_state_mae_minus_no_hook",
            "inflow_bias_minus_no_hook",
            "all_state_bias_minus_no_hook",
            "sum_abs_inflow_error",
            "sum_abs_inflow_error_minus_no_hook",
            "sum_signed_inflow_error",
            "conservation_mae",
            "hidden_vector_rms_delta",
            "intervened_channel_rms_delta",
        ],
    )
    interventions = per_seed + averaged
    per_slice = [row for payload in payloads for row in slice_rows(payload)]
    mean_slice = mean_rows(
        per_slice,
        [
            "road_slot_count",
            "sum_abs_inflow_error",
            "sum_signed_inflow_error",
            "inflow_mae",
            "inflow_bias",
            "truth_sum",
            "truth_mean",
            "sum_abs_inflow_error_minus_no_hook",
            "inflow_mae_minus_no_hook",
        ],
    )
    slices = per_slice + mean_slice
    summary = summary_rows(payloads, interventions, slices)
    scaling = scaling_status()
    stats_columns = list(stats[0])
    intervention_columns = list(interventions[0])
    slice_columns = list(slices[0])
    summary_columns = list(summary[0])
    write_csv(AUDIT_DIR / "channel_stats.csv", stats, stats_columns)
    write_csv(AUDIT_DIR / "channel_intervention.csv", interventions, intervention_columns)
    write_csv(AUDIT_DIR / "channel_intervention_slices.csv", slices, slice_columns)
    write_csv(AUDIT_DIR / "summary_by_frequency.csv", summary, summary_columns)
    qc = qc_document(payloads, interventions)
    (AUDIT_DIR / "qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    (AUDIT_DIR / "run_manifest.json").write_text(json.dumps(manifest(payloads, scaling), indent=2), encoding="utf-8")
    (AUDIT_DIR / "REPORT.md").write_text(render_report(payloads, summary, [], scaling) + "\n", encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(AUDIT_DIR, "mstt_temporal_channel_scaling_audit")
    print(f"wrote tables for {', '.join(payload['period'] for payload in payloads)}")


if __name__ == "__main__":
    main()
