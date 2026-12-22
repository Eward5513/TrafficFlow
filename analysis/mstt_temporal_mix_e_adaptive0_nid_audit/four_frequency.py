"""Read-only historical comparison and evidence for choosing a shared embedding."""

from .common import audited_file
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .common import (
    DEFAULT_FREQUENCIES, FOCUS_CANDIDATES, FREQUENCIES, N_NODES, array_sha256,
    assert_partition, file_sha256, read_csv, read_json, write_csv,
)
from .consensus import _hungarian
from .semantics import diurnal_curve_rows


def _curves(rows):
    result = defaultdict(list)
    for row in rows:
        key = row["preprocess"], row["k"], row["day_type"], row["class_id"]
        result[key].append(row)
    return result


def _shape_comparison(left, right):
    if not left or not right:
        return {"shape_status": "missing_train_curves"}
    raw_a = np.asarray([row["raw_mean"] for row in left], dtype=float)
    raw_b = np.asarray([row["raw_mean"] for row in right], dtype=float)
    if not np.isfinite(raw_a).all() or not np.isfinite(raw_b).all():
        return {"shape_status": "missing_day_type"}
    x, y = float(raw_a.mean()), float(raw_b.mean())
    result = {
        "left_inflow_mean": x, "right_inflow_mean": y,
        "left_zero_mean": x == 0, "right_zero_mean": y == 0,
        "relative_mean_gap": abs(x - y) / max(x, y) if max(x, y) > 0 else None,
    }
    if x <= 0 or y <= 0:
        return {**result, "shape_status": "zero_mean"}
    a, b = raw_a / x, raw_b / y
    result["shape_rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {**result, "shape_status": "constant_curve"}
    return {
        **result, "shape_status": "ready", "shape_pearson": float(np.corrcoef(a, b)[0, 1]),
        "shape_spearman": float(spearmanr(a, b).statistic),
    }


def _historical_labels(history: Path, key, roads) -> np.ndarray:
    preprocess, k = key
    source = Path("candidates") / preprocess / f"k_{k}"
    item = read_json(audited_file(history, source/"manifest.json"), {})
    if (
        item.get("scope") != "two_frequency_provisional" or item.get("frequencies") != list(DEFAULT_FREQUENCIES)
        or item.get("status") != "published" or item.get("node_order_sha256") != roads["road_ids_sha256"]
        or item.get("preprocess") != preprocess or item.get("k") != k
    ):
        raise ValueError("historical candidate missing or its scope/node order differs")
    csv = audited_file(history, source/"road_class_mapping.csv")
    npy = audited_file(history, source/"road_class_ids.npy")
    if file_sha256(csv) != item.get("mapping_sha256") or file_sha256(npy) != item.get("ids_sha256"):
        raise ValueError("historical candidate file hashes differ")
    labels = np.load(npy, allow_pickle=False)
    assert_partition(labels, k)
    rows = read_csv(csv)
    if (
        labels.dtype != np.dtype("int64") or array_sha256(labels) != item.get("ids_array_sha256")
        or [int(row["node_index"]) for row in rows] != list(range(N_NODES))
        or [row["road_id"] for row in rows] != roads["road_ids"]
        or [int(row["class_id"]) for row in rows] != labels.tolist()
    ):
        raise ValueError("historical candidate CSV/NPY or node identities differ")
    return labels


def _history_comparison(history, roads, train, partitions, curves):
    root = read_json(audited_file(history, "manifest.json"), {})
    compatible = (
        root.get("scope") == "two_frequency_provisional"
        and root.get("frequencies") == list(DEFAULT_FREQUENCIES)
        and root.get("node_order_sha256") == roads["road_ids_sha256"]
    )
    summaries, members, contingencies = [], [], []
    for key, current in partitions.items():
        preprocess, k = key
        base = {"preprocess": preprocess, "k": k}
        try:
            if not compatible:
                raise ValueError("historical report is absent or its node order/scope differs")
            old = _historical_labels(history, key, roads)
        except (OSError, ValueError, KeyError) as exc:
            summaries.append({**base, "status": "unavailable", "reason": str(exc)})
            continue
        aligned, mapping = _hungarian(old, current)
        changes = int(np.count_nonzero(aligned != current))
        summaries.append({
            **base, "status": "ready", "ari": adjusted_rand_score(old, current),
            "nmi": normalized_mutual_info_score(old, current),
            "changed_roads": changes, "changed_fraction": changes / N_NODES,
        })
        table = np.zeros((k, k), dtype=np.int64)
        np.add.at(table, (old, current), 1)
        historical = _curves(diurnal_curve_rows(train, old, preprocess=preprocess, k=k, label_source="historical")) if train else {}
        for before in range(k):
            after = mapping[str(before)]
            for other in range(k):
                contingencies.append({
                    **base, "two_frequency_class": before, "four_frequency_class": other,
                    "count": int(table[before, other]), "hungarian_match": other == after,
                })
            kept = int(table[before, after])
            before_size, after_size = int(table[before].sum()), int(table[:, after].sum())
            for day_type in ("work", "rest"):
                members.append({
                    **base, "two_frequency_class": before, "four_frequency_class": after,
                    "two_frequency_size": before_size, "four_frequency_size": after_size,
                    "retained": kept, "entered": after_size - kept, "left": before_size - kept,
                    "day_type": day_type,
                    **_shape_comparison(
                        historical.get((*key, day_type, before)), curves.get((*key, day_type, after)),
                    ),
                })
    return summaries, members, contingencies, compatible


def write_evidence(report, history, roads, train, partitions, consensus, recommendation, agreement, profiles, diurnal_rows, errors):
    curves = _curves(diurnal_rows)
    profile = {(row["preprocess"], row["k"], row["class_id"]): row for row in profiles}
    comparisons = []
    curve_groups = sorted({key[:3] for key in curves})
    for preprocess, k, day_type in curve_groups:
        for left, right in combinations(range(k), 2):
            row = _shape_comparison(curves.get((preprocess, k, day_type, left)), curves.get((preprocess, k, day_type, right)))
            a = profile.get((preprocess, k, left), {})
            b = profile.get((preprocess, k, right), {})
            left_m, left_e = a.get(f"{day_type}_morning"), a.get(f"{day_type}_evening")
            right_m, right_e = b.get(f"{day_type}_morning"), b.get(f"{day_type}_evening")
            same_scale_opposed = None
            if row["shape_status"] == "ready" and None not in (left_m, left_e, right_m, right_e):
                same_scale_opposed = row["relative_mean_gap"] <= 0.2 and (left_m - left_e) * (right_m - right_e) < 0
            comparisons.append({
                "preprocess": preprocess, "k": k, "day_type": day_type,
                "left_class": left, "right_class": right,
                "left_morning_evening_ratio": a.get(f"{day_type}_morning_evening_ratio"),
                "right_morning_evening_ratio": b.get(f"{day_type}_morning_evening_ratio"),
                "opposite_peak_periods_within_20pct_mean": same_scale_opposed,
                **row,
            })
    history_rows, history_members, contingency, compatible = _history_comparison(history, roads, train, partitions, curves)
    historic = {(row["preprocess"], row["k"]): row for row in history_rows}
    manifests = {(row["preprocess"], row["k"]): row for row in consensus if row["status"] == "published"}
    expected_pairs = set(combinations(FREQUENCIES, 2))
    diagnostics = defaultdict(dict)
    pair_order = {freq: index for index, freq in enumerate(FREQUENCIES)}
    for row in agreement:
        if row["family"] != "cross_frequency" or row["left_source"] != "adaptive0":
            continue
        key = row["preprocess"], row["k"]
        pair = tuple(sorted((row["left_frequency"], row["right_frequency"]), key=pair_order.get))
        diagnostics[key][pair] = row
    error_keys = defaultdict(set)
    for row in errors:
        if row.get("status") == "ready" and row.get("seed") == "pooled":
            error_keys[(row["preprocess"], row["k"])].add(row["frequency"])
    shape_keys = defaultdict(list)
    for row in comparisons:
        shape_keys[(row["preprocess"], row["k"])].append(row)

    complete = 0
    evidence = []
    for item in recommendation["candidates"]:
        key = item["preprocess"], item["k"]
        pairs = diagnostics[key]
        if set(pairs) == expected_pairs:
            complete += 1
        ordered = sorted(pairs, key=lambda pair: (pairs[pair]["ari"], pair))
        worst = pairs[ordered[0]] if ordered else {}
        day = [value["ari"] for pair, value in pairs.items() if "day" in pair]
        others = [value["ari"] for pair, value in pairs.items() if "day" not in pair]
        shape = shape_keys[key]
        comparable_peaks = [row["opposite_peak_periods_within_20pct_mean"] for row in shape
                            if row["opposite_peak_periods_within_20pct_mean"] is not None]
        hits = sum(comparable_peaks) if comparable_peaks else None
        scores = [row["shape_pearson"] for row in shape if row.get("shape_pearson") is not None]
        known_curves = [curve for (p, count, _, _), curve in curves.items()
                        if (p, count) == key and all(row["raw_mean"] is not None for row in curve)]
        m = manifests.get(key, {})
        support = []
        if item["support"]:
            support.append("passes the original cross-frequency and draw support thresholds")
        if hits:
            support.append(f"{hits} same-scale class/day-type pairs have opposite morning/evening ordering")
        cautions = [reason for reason in item["against"] if not reason.startswith("train-inflow quantile")]
        if item["flow_quantile_ari"] is not None and item["flow_quantile_ari"] >= 0.5:
            cautions.append("flow quantile overlap limits evidence for structure beyond volume")
        if worst and worst["ari"] < 0.5:
            cautions.append("at least one frequency pair has ARI < 0.5")
        evidence.append({
            "preprocess": key[0], "k": key[1], "focus": key in FOCUS_CANDIDATES,
            "pairs": len(pairs), "cross_frequency_ari": item["cross_frequency_ari"],
            "worst_pair": "–".join(ordered[0]) if ordered else None, "worst_ari": worst.get("ari"),
            "mean_pairwise_nmi": float(np.mean([row["nmi"] for row in pairs.values()])) if pairs else None,
            "worst_nmi": min((row["nmi"] for row in pairs.values()), default=None),
            "mean_ari_with_day": float(np.mean(day)) if day else None,
            "mean_ari_without_day": float(np.mean(others)) if others else None,
            "mean_draw_ari": item["mean_draw_ari"], "mean_road_stability": m.get("mean_stability"),
            "class_sizes": m.get("class_sizes"), "min_class_fraction": item["min_class_fraction"],
            **{name: m.get(name) for name in (
                "stability_lt_half_count", "stability_eq_half_count", "stability_le_half_count",
                "stability_all_draws_count", "representatives_match_consensus_count",
            )},
            "historical_changed_fraction": historic.get(key, {}).get("changed_fraction"),
            "min_shape_pearson": min(scores, default=None), "opposite_peak_similar_scale_pairs": hits,
            "zero_mean_class_day_types": sum(all(row["raw_mean"] == 0 for row in curve)
                                            for curve in known_curves) if known_curves else None,
            "flow_quantile_ari": item["flow_quantile_ari"],
            "pooled_paired_validation_frequencies": sorted(error_keys[key]),
            "legacy_screen_pass": item["screen_pass"], "legacy_screened_rank": item["rank"],
            "support": support, "cautions": cautions,
        })
    ranked = sorted(
        (row for row in evidence if row["legacy_screened_rank"] is not None),
        key=lambda row: row["legacy_screened_rank"],
    )
    recommendation["legacy_screened_priority"] = [
        {"preprocess": row["preprocess"], "k": row["k"]} for row in ranked[:4]
    ]
    recommendation["legacy_screened_rule"] = (
        "First four candidates in the original screened ranking. Worst-frequency, shape, road and "
        "validation evidence in shared_embedding_candidates.csv is descriptive. "
        "Quantile overlap limits interpretation beyond flow volume. Stage2 selection is explicit."
    )
    tables = report / "tables"
    for name, rows in (
        ("shared_embedding_candidates", evidence), ("class_shape_pairs", comparisons),
        ("two_vs_four_summary", history_rows), ("two_vs_four_class_changes", history_members),
        ("two_vs_four_contingency", contingency),
    ):
        write_csv(tables / f"{name}.csv", rows)
    return {
        "complete_frequency_pairs": complete,
        "two_frequency_comparison": {
            "path": str(history.resolve()), "node_order_compatible": compatible,
            "manifest_sha256": file_sha256(audited_file(history, "manifest.json")) if compatible else None,
            "candidates_compared": sum(row["status"] == "ready" for row in history_rows),
            "shape_input": "verified current train dates and official day types" if train else "unavailable",
        },
    }
