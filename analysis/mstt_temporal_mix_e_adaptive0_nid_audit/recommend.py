"""Provisional K rule. Test metrics are not an input.

A candidate can fail the small-class screen and still be published as a map.
``selected`` is null when the top maps disagree or the evidence conflicts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import PREPROCESSES, json_ready


RULE = (
    "Rank Adaptive0 candidates that pass the screens by cross-frequency representative ARI, "
    "then mean draw ARI, then lower Davies-Bouldin, then larger minimum class fraction, then smaller K, "
    "then raw before row-L2. Screens: every requested frequency has 20 nonempty draws, "
    "minimum class fraction at least the configured threshold, and mean draw ARI at least 0.5. "
    "Support is cross-frequency ARI >= 0.5 and mean draw ARI >= 0.7. "
    "Against is flow-quantile ARI >= 0.5 or cross-frequency ARI < 0.3 or a class below the size threshold. "
    "Support together with against is a conflict, and selected stays null. "
    "If the best two screened candidates differ in K or preprocess and their cross-frequency ARI differs by "
    "less than 0.05, selected stays null. Test labels are not read."
)


def build_recommendation(
    *,
    summaries: list[dict[str, Any]],
    agreement: list[dict[str, Any]],
    consensus: list[dict[str, Any]],
    quantile_ari: dict[tuple[str, int], float | None],
    frequencies: list[str],
    scope: str,
    min_class_fraction: float,
    missing_sources: list[str],
) -> dict[str, Any]:
    by_candidate: dict[tuple[str, int], dict[str, Any]] = {}
    for summary in summaries:
        if summary.get("source") != "adaptive0" or summary.get("status") != "complete":
            continue
        key = (str(summary["preprocess"]), int(summary["k"]))
        bucket = by_candidate.setdefault(key, {"frequencies": {}})
        draws = [draw for draw in summary.get("draws") or [] if draw.get("status") == "ok"]
        bucket["frequencies"][summary["frequency"]] = {
            "mean_draw_ari": summary.get("mean_pairwise_ari"),
            "silhouette": _mean(draws, "silhouette"),
            "davies_bouldin": _mean(draws, "davies_bouldin"),
            "calinski_harabasz": _mean(draws, "calinski_harabasz"),
            "min_fraction": summary.get("draws") and _winner_fraction(summary),
            "usable_draws": summary.get("usable_draws"),
            "expected_draws": summary.get("expected_draws"),
        }
    rows = []
    for preprocess, k in ((item, k) for item in PREPROCESSES for k in range(2, 17)):
        bucket = by_candidate.get((preprocess, k), {"frequencies": {}})
        present = [bucket["frequencies"].get(frequency) for frequency in frequencies]
        complete = all(item is not None and item["usable_draws"] == item["expected_draws"] for item in present)
        published = next((item for item in consensus if item.get("preprocess") == preprocess and int(item.get("k") or -1) == k and item.get("status") == "published"), None)
        min_fraction = None
        if published is not None:
            sizes = published.get("class_sizes") or []
            min_fraction = min(sizes) / float(published.get("n_nodes") or 1) if sizes else None
        elif complete:
            min_fraction = min(float(item["min_fraction"]) for item in present if item and item.get("min_fraction") is not None)
        cross = _cross_ari(agreement, preprocess, k, frequencies)
        draw_ari = _mean_present(present, "mean_draw_ari") if complete else None
        silhouette = _mean_present(present, "silhouette") if complete else None
        davies = _mean_present(present, "davies_bouldin") if complete else None
        calinski = _mean_present(present, "calinski_harabasz") if complete else None
        flow_ari = quantile_ari.get((preprocess, k))
        small = min_fraction is not None and min_fraction < float(min_class_fraction)
        screen = bool(complete and published is not None and not small and draw_ari is not None and draw_ari >= 0.5 and cross is not None)
        support = bool(screen and cross is not None and cross >= 0.5 and draw_ari is not None and draw_ari >= 0.7)
        against = []
        if flow_ari is not None and flow_ari >= 0.5:
            against.append("train-inflow quantile partition has ARI >= 0.5")
        if cross is not None and cross < 0.3:
            against.append("cross-frequency ARI < 0.3")
        if small:
            against.append("a class is below the size screen")
        if not complete or published is None:
            against.append("draws or the consensus map are incomplete")
        rows.append({
            "preprocess": preprocess,
            "k": k,
            "complete": complete,
            "published": published is not None,
            "path": None if published is None else f"candidates/{preprocess}/k_{k}/road_class_mapping.csv",
            "cross_frequency_ari": cross,
            "mean_draw_ari": draw_ari,
            "mean_silhouette": silhouette,
            "mean_davies_bouldin": davies,
            "mean_calinski_harabasz": calinski,
            "min_class_fraction": min_fraction,
            "flow_quantile_ari": flow_ari,
            "screen_pass": screen,
            "support": support,
            "against": against,
            "conflict": bool(support and against),
        })
    _mark_pareto(rows)
    screened = [row for row in rows if row["screen_pass"]]
    screened.sort(key=_rank_key, reverse=True)
    selected = None
    if screened:
        top = screened[0]
        second = screened[1] if len(screened) > 1 else None
        close = (
            second is not None
            and (top["preprocess"] != second["preprocess"] or top["k"] != second["k"])
            and top["cross_frequency_ari"] is not None
            and second["cross_frequency_ari"] is not None
            and abs(float(top["cross_frequency_ari"]) - float(second["cross_frequency_ari"])) < 0.05
        )
        if top["conflict"] or close or not top["support"]:
            selected = None
        else:
            selected = {"preprocess": top["preprocess"], "k": top["k"], "path": top["path"]}
    for row in rows:
        row["selected"] = bool(selected and row["preprocess"] == selected["preprocess"] and row["k"] == selected["k"])
        row["rank"] = None
    for index, row in enumerate(screened, start=1):
        row["rank"] = index
    gpu = []
    pool = screened or sorted([row for row in rows if row["published"]], key=_rank_key, reverse=True)
    for row in pool:
        if len(gpu) == 3:
            break
        gpu.append({
            "preprocess": row["preprocess"], "k": row["k"], "path": row["path"],
            "screen_pass": row["screen_pass"], "selected": row["selected"],
        })
    return {
        "scope": scope,
        "selected": selected,
        "alternatives": [
            {"preprocess": row["preprocess"], "k": row["k"], "path": row["path"]}
            for row in screened
            if selected is None or (row["preprocess"], row["k"]) != (selected["preprocess"], selected["k"])
        ][:3],
        "rule": RULE,
        "min_class_fraction": min_class_fraction,
        "support": [f"{row['preprocess']} K={row['k']}" for row in rows if row["support"] and not row["against"]],
        "against": [f"{row['preprocess']} K={row['k']}: {'; '.join(row['against'])}" for row in rows if row["against"]],
        "missing_sources": missing_sources,
        "frequencies": list(frequencies),
        "frequency_weight": "equal; a two-frequency map is not an extra model in a later four-frequency consensus",
        "test_used_for_selection": False,
        "gpu_candidates": gpu,
        "candidates": rows,
        "pareto": [f"{row['preprocess']} K={row['k']}" for row in rows if row.get("pareto")],
    }


def _winner_fraction(summary: dict[str, Any]) -> float | None:
    winner = summary.get("winner_seed")
    for draw in summary.get("draws") or []:
        if draw.get("seed") == winner and draw.get("status") == "ok":
            return draw.get("min_fraction")
    return None


def _mean(draws: list[dict[str, Any]], key: str) -> float | None:
    values = [float(draw[key]) for draw in draws if draw.get(key) is not None]
    if not values:
        return None
    return float(np.mean(values))


def _mean_present(items: list[dict[str, Any] | None], key: str) -> float | None:
    values = [float(item[key]) for item in items if item is not None and item.get(key) is not None]
    if len(values) != len(items) or not values:
        return None
    return float(np.mean(values))


def _cross_ari(agreement: list[dict[str, Any]], preprocess: str, k: int, frequencies: list[str]) -> float | None:
    scores = []
    for row in agreement:
        if row.get("family") != "cross_frequency" or row.get("preprocess") != preprocess or int(row.get("k") or -1) != k:
            continue
        if row.get("left_source") != "adaptive0" or row.get("right_source") != "adaptive0":
            continue
        pair = {row.get("left_frequency"), row.get("right_frequency")}
        if not pair <= set(frequencies):
            continue
        if row.get("ari") is None:
            continue
        scores.append(float(row["ari"]))
    expected_pairs = len(frequencies) * (len(frequencies) - 1) / 2
    if expected_pairs <= 0 or len(scores) != expected_pairs:
        return None
    return float(np.mean(scores))


def _rank_key(row: dict[str, Any]) -> tuple:
    return (
        float(row["cross_frequency_ari"] or -1),
        float(row["mean_draw_ari"] or -1),
        -float(row["mean_davies_bouldin"] if row["mean_davies_bouldin"] is not None else 1e9),
        float(row["min_class_fraction"] or -1),
        -int(row["k"]),
        1 if row["preprocess"] == "raw" else 0,
    )


def _mark_pareto(rows: list[dict[str, Any]]) -> None:
    usable = [row for row in rows if row["complete"] and row["cross_frequency_ari"] is not None]
    for row in rows:
        row["pareto"] = False
    for row in usable:
        dominated = False
        for other in usable:
            if other is row:
                continue
            better_or_equal = (
                float(other["cross_frequency_ari"]) >= float(row["cross_frequency_ari"])
                and float(other["mean_draw_ari"] or -1) >= float(row["mean_draw_ari"] or -1)
                and float(other["mean_silhouette"] or -1) >= float(row["mean_silhouette"] or -1)
                and float(other["min_class_fraction"] or -1) >= float(row["min_class_fraction"] or -1)
                and float(other["mean_davies_bouldin"] if other["mean_davies_bouldin"] is not None else 1e9)
                <= float(row["mean_davies_bouldin"] if row["mean_davies_bouldin"] is not None else 1e9)
            )
            strictly = (
                float(other["cross_frequency_ari"]) > float(row["cross_frequency_ari"])
                or float(other["mean_draw_ari"] or -1) > float(row["mean_draw_ari"] or -1)
                or float(other["mean_silhouette"] or -1) > float(row["mean_silhouette"] or -1)
                or float(other["min_class_fraction"] or -1) > float(row["min_class_fraction"] or -1)
                or float(other["mean_davies_bouldin"] if other["mean_davies_bouldin"] is not None else 1e9)
                < float(row["mean_davies_bouldin"] if row["mean_davies_bouldin"] is not None else 1e9)
            )
            if better_or_equal and strictly:
                dominated = True
                break
        row["pareto"] = not dominated


def dumpable(payload: dict[str, Any]) -> dict[str, Any]:
    return json_ready(payload)


def candidate_table(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in payload["candidates"]:
        rows.append({
            "preprocess": row["preprocess"],
            "k": row["k"],
            "cross_frequency_ari": row["cross_frequency_ari"],
            "mean_draw_ari": row["mean_draw_ari"],
            "mean_silhouette": row["mean_silhouette"],
            "mean_davies_bouldin": row["mean_davies_bouldin"],
            "mean_calinski_harabasz": row["mean_calinski_harabasz"],
            "min_class_fraction": row["min_class_fraction"],
            "flow_quantile_ari": row["flow_quantile_ari"],
            "screen_pass": int(bool(row["screen_pass"])),
            "pareto": int(bool(row["pareto"])),
            "conflict": int(bool(row["conflict"])),
            "selected": int(bool(row["selected"])),
            "rank": row["rank"],
            "path": row["path"] or "",
            "against": "; ".join(row["against"]),
        })
    return rows


def read_recommendation(path: Path) -> dict[str, Any]:
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import read_json

    payload = read_json(path, {})
    return payload if isinstance(payload, dict) else {}
