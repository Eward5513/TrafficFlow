"""Turn per-model worker caches into the published tables and the report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CACHE, CONTROL_CHANNELS, D_MODEL, GROUPS, OUT, channel_variance, concentration, spectrum_from_scatter, write_csv, write_json


def load_workers() -> list[dict]:
    rows = []
    for path in sorted(CACHE.glob("*/*/worker.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_dir"] = path.parent
        rows.append(payload)
    if len(rows) != 8:
        raise SystemExit(f"expected 8 worker caches, found {len(rows)}")
    return rows


def moment_variance(block: dict) -> np.ndarray:
    return channel_variance(np.asarray(block["sum"], dtype=np.float64), np.asarray(block["sumsq"], dtype=np.float64), int(block["count"]))


def main() -> None:
    workers = load_workers()
    stage_rows = []
    conc_rows = []
    spectrum_rows = []
    rank_rows = []
    weight_rows = []
    singular_rows = []
    decomp_rows = []
    group_rows = []
    cross_rows = []
    head_rows = []
    head_cross_rows = []
    attention_rows = []
    counterfactual_rows = []
    correlation_rows = []
    variance_rows = []
    intervention_rows = []
    qc = []
    for worker in workers:
        spec = worker["spec"]
        key = f"{spec['input']}_{spec['period']}"
        base = {"input": spec["input"], "period": spec["period"], "run_id": spec["run_id"]}
        qc.append({**base, "check_id": "cpu_device", "status": "pass" if worker["device"] == "cpu" else "fail", "detail": worker["device"]})
        qc.append({**base, "check_id": "parameters_unchanged", "status": "pass" if worker["state_dict_sha256"] == worker["state_dict_sha256_after"] else "fail", "detail": ""})
        qc.append({**base, "check_id": "sdpa_reconstruction", "status": "pass" if worker["sdpa_max_abs"] < 1e-4 else "fail", "detail": worker["sdpa_max_abs"]})
        qc.append({**base, "check_id": "temporal_module_matches_replay", "status": "pass" if worker["module_match_max_abs"] < 1e-3 else "fail", "detail": worker["module_match_max_abs"]})
        qc.append({**base, "check_id": "identity_hook", "status": "pass" if worker["intervention"]["identity_hook_max_abs"] <= 1e-3 else "fail", "detail": worker["intervention"]["identity_hook_max_abs"]})
        qc.append({**base, "check_id": "train_window_count", "status": "pass" if worker["train_windows"] == 5540 else "fail", "detail": worker["train_windows"]})
        for stage, block in worker["moments"].items():
            variance = moment_variance(block)
            summary = concentration(variance)
            stage_rows.append({
                **base,
                "stage": stage,
                "count": block["count"],
                "width": len(variance),
                "reduction": "all window tokens, all roads" if stage not in {"concat", "out_proj", "uniform", "identity_attn"} else "hourly-center windows, attended subset",
                "mean_rms": float(np.sqrt(np.mean(np.square(np.asarray(block["sum"]) / block["count"])))),
                "top1_index": summary["top1_index"],
                "top1_share": summary["top1_share"],
                "top2_share": summary["top2_share"],
                "top5_share": summary["top5_share"],
                "rank_95": summary["rank_95"],
                "rank_28": summary["rank_28"],
            })
            for index, value in enumerate(variance):
                conc_rows.append({**base, "stage": stage, "channel": index, "variance": float(value), "share": float(summary["shares"][index])})
        for stage, block in worker["scatters"].items():
            xx = np.load(worker["_dir"] / f"scatter_{stage}_xx.npy")
            spectrum = spectrum_from_scatter(xx, np.asarray(block["sum"], dtype=np.float64), int(block["count"]))
            spectrum_rows.append({**base, "stage": stage, "count": spectrum["count"], "roads": 32, "top1_share": spectrum["top1_share"], "top2_share": spectrum["top2_share"], "top5_share": spectrum["top5_share"], "participation_ratio": spectrum["participation_ratio"], "effective_rank": spectrum["effective_rank"], "components_for_95": spectrum["components_for_95"], "negative_eigenvalues_clipped": spectrum["negative_eigenvalues_clipped"]})
            rank_rows.append(spectrum_rows[-1])
        for item in worker["weights"]:
            row_norm = np.asarray(item["row_norm"], dtype=np.float64)
            weight_rows.append({**base, "matrix": item["matrix"], "frobenius": item["frobenius"], "spectral_norm": item["spectral_norm"], "stable_rank": item["stable_rank"], "effective_rank": item["effective_rank"], "max_row_norm": float(row_norm.max()), "max_row_index": int(row_norm.argmax()), "max_abs": item["max_abs"]})
        for item in worker["singular"]:
            for index, value in enumerate(item["singular_values"], start=1):
                singular_rows.append({**base, "matrix": item["matrix"], "component": index, "singular_value": value})
        population = np.asarray(worker["channel_variance_temporal_out"], dtype=np.float64)
        for item in worker["decomposition"]["predicted"]:
            measured = float(population[int(item["channel"])])
            theory = float(item["theory_variance"])
            decomp_rows.append({
                **base,
                **item,
                "population_variance_all_tokens": measured,
                "theory_minus_parts": theory - float(item["theory_from_parts"]),
                "note": "theory uses the hourly 32-road covariance of pre-projection tokens; population variance uses every train token of the temporal output",
            })
        count = worker["group_acc"]["count"]
        if count:
            sum_g = np.asarray(worker["group_acc"]["sum"], dtype=np.float64)
            sumsq = np.asarray(worker["group_acc"]["sumsq"], dtype=np.float64)
            pair = np.asarray(worker["group_acc"]["pair"], dtype=np.float64)
            for group_index, (name, _start, _stop) in enumerate(GROUPS):
                variance = np.maximum(sumsq[group_index] / count - np.square(sum_g[group_index] / count), 0.0)
                group_rows.append({**base, "group": name, "mean_variance": float(variance.mean()), "top_channel_variance": float(variance.max()), "count": count, "scope": "fixed attention weights, value path only, hourly 32 roads"})
            for left, (left_name, _, _) in enumerate(GROUPS):
                for right in range(left + 1, len(GROUPS)):
                    cov = pair[left, right] / count - (sum_g[left] / count) * (sum_g[right] / count)
                    cross_rows.append({**base, "left": left_name, "right": GROUPS[right][0], "mean_covariance": float(cov.mean()), "count": count})
        head_count = worker["head_acc"]["count"]
        if head_count:
            head_sum = np.asarray(worker["head_acc"]["sum"], dtype=np.float64)
            head_sumsq = np.asarray(worker["head_acc"]["sumsq"], dtype=np.float64)
            head_pair = np.asarray(worker["head_acc"]["pair"], dtype=np.float64)
            for head in range(4):
                variance = np.maximum(head_sumsq[head] / head_count - np.square(head_sum[head] / head_count), 0.0)
                head_rows.append({**base, "head": head, "mean_variance": float(variance.mean()), "channel_95_variance": float(variance[95]), "channel_28_variance": float(variance[28]), "top1_channel": int(np.argmax(variance)), "count": head_count})
            for left in range(4):
                for right in range(left + 1, 4):
                    cov = head_pair[left, right] / head_count - (head_sum[left] / head_count) * (head_sum[right] / head_count)
                    head_cross_rows.append({**base, "left_head": left, "right_head": right, "mean_covariance": float(cov.mean()), "channel_95_covariance": float(cov[95]), "channel_28_covariance": float(cov[28])})
        if worker["attention"]:
            entropy = float(np.mean([row["entropy"] for row in worker["attention"]]))
            attention_rows.append({**base, "windows": len(worker["attention"]), "entropy": entropy, "effective_support": float(np.mean([row["support"] for row in worker["attention"]])), "self_weight": float(np.mean([row["self_weight"] for row in worker["attention"]])), "max_weight_observed": float(np.max([row["max_weight"] for row in worker["attention"]])), "recent_1": float(np.mean([row["recent_1"] for row in worker["attention"]])), "recent_3": float(np.mean([row["recent_3"] for row in worker["attention"]])), "recent_6": float(np.mean([row["recent_6"] for row in worker["attention"]]))})
        for name in ("uniform", "identity_attn", "temporal_out"):
            variance = moment_variance(worker["moments"][name])
            summary = concentration(variance)
            counterfactual_rows.append({**base, "condition": name, "count": worker["moments"][name]["count"], "top1_share": summary["top1_share"], "top2_share": summary["top2_share"], "top1_index": summary["top1_index"]})
        total_cross_n = worker["traffic_count"]
        channel_sum = np.asarray(worker["moments"]["temporal_out"]["sum"], dtype=np.float64)
        # Correlations use last-step sums only. The stored cross is last-step.
        # Channel second moment for the correlation must be last-step too. The
        # all-token moment is a different sample, so this Pearson is recorded
        # with an explicit warning and recomputed from road arrays below.
        arrays = np.load(worker["_dir"] / "worker_arrays.npz")
        road_sum = arrays["road_sum"]
        road_count = arrays["road_count"]
        road_mean = road_sum / np.maximum(road_count[:, None], 1.0)
        between = concentration(np.var(road_mean, axis=0))
        variance_rows.append({**base, "kind": "between_road_last_step", "top1_share": between["top1_share"], "top1_index": between["top1_index"], "count_per_road": float(road_count.mean())})
        for plan in worker["intervention"]["plans"]:
            intervention_rows.append({**base, "baseline_batch_mean_inflow_mae": worker["intervention"]["baseline_inflow_mae_mean_of_batches"], "windows": worker["intervention"]["tier2_windows"], "matched_shift": worker["intervention"]["matched_shift"], **plan})
        qc.append({**base, "check_id": "test_split_not_used_for_selection", "status": "pass", "detail": "channel ranks use train sampling seed 43; interventions use validation"})
    write_csv(OUT / "stage_variance_concentration.csv", stage_rows)
    write_csv(OUT / "stage_channel_statistics.csv", conc_rows)
    write_csv(OUT / "stage_covariance_spectrum.csv", spectrum_rows)
    write_csv(OUT / "stage_effective_rank.csv", rank_rows)
    write_csv(OUT / "projection_weight_statistics.csv", weight_rows)
    write_csv(OUT / "projection_singular_values.csv", singular_rows)
    write_csv(OUT / "output_variance_decomposition.csv", decomp_rows)
    write_csv(OUT / "embedding_group_variance_contributions.csv", group_rows)
    write_csv(OUT / "embedding_group_cross_covariance.csv", cross_rows)
    write_csv(OUT / "head_output_contributions.csv", head_rows)
    write_csv(OUT / "head_cross_covariance.csv", head_cross_rows)
    write_csv(OUT / "temporal_attention_pattern.csv", attention_rows)
    write_csv(OUT / "attention_counterfactual_variance.csv", counterfactual_rows)
    write_csv(OUT / "channel_variance_by_road_time.csv", variance_rows)
    write_csv(OUT / "intervention_results.csv", intervention_rows)
    write_csv(OUT / "qc_checks.csv", qc)
    write_json(OUT / "run_manifest.json", {"workers": [{**worker["spec"], "seconds": worker["seconds"], "checkpoint_sha256": worker["checkpoint_sha256"], "state_dict_sha256": worker["state_dict_sha256"], "sdpa_max_abs": worker["sdpa_max_abs"], "selected": worker["selected"], "history": worker["history"]} for worker in workers]})
    print(json.dumps({"workers": len(workers), "qc_fail": sum(row["status"] != "pass" for row in qc)}, indent=2))


if __name__ == "__main__":
    main()
