"""Candidate selection for the full replay, Pareto fronts, and minimum-budget thresholds.

Selection uses only the validation screening replay (seed 42, fixed window subset) and the storage budget.
Static Frobenius error never removes a method. The test split is never read here.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

NOMINAL_BUDGETS = (64, 128, 256, 512, 1024, 2048, 4096)
REL_TOLERANCES = (0.005, 0.01, 0.02, 0.05, 0.10)
ABS_TOLERANCES = (0.01, 0.02, 0.05, 0.10)
DISCRETE_FAMILIES = ("kmeans_rep", "kmeans_centroid", "random_group", "flow_quantile", "paa")

_GROUP_PREFIX = (
    ("kmeans_rep", "K-means"), ("kmeans_centroid", "K-means"), ("random_group", "Random classes"), ("flow_quantile", "Flow-quantile classes"),
    ("paa", "PAA"), ("pla", "PLA"), ("pca", "PCA"), ("fourier_lowfreq", "Fourier-LowFreq"),
    ("fourier_topenergy", "Fourier-TopEnergy"), ("fourier_dailyweekly", "Fourier-DailyWeekly"), ("fourier_daily", "Fourier-Daily"),
    ("fourier_daytype", "Fourier-DayType"), ("dct", "DCT"), ("bspline_pca", "B-Spline+PCA"), ("bspline_daily", "B-Spline"),
    ("bspline_daytype", "B-Spline"), ("bspline", "B-Spline"), ("haar", "Haar DWT"), ("fourier_pca", "Fourier+PCA"),
    ("fourier_first_rr", "Fourier-first reduced rank"), ("ssa", "SSA"),
)


def method_group(family: str) -> str:
    for prefix, label in _GROUP_PREFIX:
        if family == prefix or family.startswith(prefix + "_") or family.startswith(prefix):
            # Order matters: longer prefixes appear before their stems in _GROUP_PREFIX.
            return label
    return family


def pareto_mask(budget: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Non-dominated points when minimising both. Equal points are all kept."""
    order = np.lexsort((error, budget))
    keep = np.zeros(budget.size, dtype=bool)
    best = math.inf
    for index in order:
        if not math.isfinite(error[index]) or not math.isfinite(budget[index]):
            continue
        if error[index] <= best + 1e-15:
            keep[index] = True
            best = min(best, error[index])
    return keep


def thin(items: list[str], limit: int) -> list[str]:
    if len(items) <= limit:
        return items
    positions = np.unique(np.round(np.linspace(0, len(items) - 1, limit)).astype(int))
    return [items[i] for i in positions]


def select_full(rows: list[dict[str, Any]], delta_abs: dict[str, float], delta_rel: dict[str, float], *, max_candidates: int = 90) -> list[dict[str, Any]]:
    """Ordered selection for the five-seed validation replay.

    ``rows``: library rows (any role). ``delta_abs`` / ``delta_rel``: screening inflow-MAE change
    (mean over the models of the group) by cid. Returns ``[{"cid", "reason"}]`` in priority order.
    """
    pool = [r for r in rows if r["role"] in ("compression", "diagnostic") and r["cid"] in delta_abs and math.isfinite(delta_abs[r["cid"]])]
    chosen: dict[str, str] = {}

    def take(cid: str, reason: str) -> None:
        if cid not in chosen:
            chosen[cid] = reason

    deployable = [r for r in pool if r["deployable"] and r["n_float"] is not None]
    budget = {r["cid"]: float(r["storage_bytes"]) / 4.0 for r in deployable}  # float32-equivalents, indices bit-packed
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in deployable:
        by_method.setdefault(method_group(row["family"]), []).append(row)
    # 1. global Pareto front on budget vs screening error
    cids = [r["cid"] for r in deployable]
    mask = pareto_mask(np.array([budget[c] for c in cids]), np.array([delta_abs[c] for c in cids]))
    front = [c for c, keep in zip(cids, mask) if keep]
    for cid in thin(sorted(front, key=lambda c: budget[c]), 24):
        take(cid, "global Pareto (screening)")
    # 2. method extremes and best-per-nominal-budget
    for method, items in sorted(by_method.items()):
        ordered = sorted(items, key=lambda r: budget[r["cid"]])
        take(ordered[0]["cid"], f"{method}: lowest budget")
        take(ordered[-1]["cid"], f"{method}: highest budget")
        for nominal in NOMINAL_BUDGETS:
            near = [r for r in ordered if nominal / 1.7 <= budget[r["cid"]] <= nominal * 1.7]
            if near:
                best = min(near, key=lambda r: (delta_abs[r["cid"]], budget[r["cid"]]))
                take(best["cid"], f"{method}: nominal budget {nominal}")
        # per-method Pareto, thinned
        sub_cids = [r["cid"] for r in ordered]
        sub_mask = pareto_mask(np.array([budget[c] for c in sub_cids]), np.array([delta_abs[c] for c in sub_cids]))
        for cid in thin([c for c, keep in zip(sub_cids, sub_mask) if keep], 4):
            take(cid, f"{method}: Pareto within method")
    # 3. tolerance neighbours: smallest budget meeting each threshold, plus the adjacent members of its family
    by_family: dict[str, list[dict[str, Any]]] = {}
    for row in deployable:
        by_family.setdefault(row["family"], []).append(row)
    thresholds = [("rel", t) for t in REL_TOLERANCES] + [("abs", t) for t in ABS_TOLERANCES]
    for kind, level in thresholds:
        source = delta_rel if kind == "rel" else delta_abs
        meeting = [r for r in deployable if source[r["cid"]] <= level]
        if not meeting:
            continue
        best = min(meeting, key=lambda r: (budget[r["cid"]], delta_abs[r["cid"]]))
        take(best["cid"], f"smallest budget within {kind} {level}")
        family = sorted(by_family[best["family"]], key=lambda r: (budget[r["cid"]], r["cid"]))
        position = [r["cid"] for r in family].index(best["cid"])
        for neighbour in (position - 1, position + 1):
            if 0 <= neighbour < len(family):
                take(family[neighbour]["cid"], f"neighbour of tolerance {kind} {level}")
    # 4. discrete-class comparison grid
    for row in deployable:
        family, sig = row["family"], row["sig"]
        k = sig.get("K")
        if family in ("kmeans_rep", "kmeans_centroid") and k in (2, 4, 8, 16, 32, 64):
            take(row["cid"], "discrete control grid")
        elif family in ("random_group", "flow_quantile", "paa") and k in (4, 16, 64):
            take(row["cid"], "discrete control grid")
    # 5. diagnostic SSA anchors
    for row in pool:
        if row["family"].startswith("ssa") and row["sig"].get("window") in (48, 144) and row["sig"].get("rank") in (4, 8):
            take(row["cid"], "SSA diagnostic anchor")
    ordered = [{"cid": cid, "reason": reason} for cid, reason in chosen.items()]
    if len(ordered) > max_candidates:
        keep_first = [item for item in ordered if item["reason"].startswith(("global Pareto", "smallest budget", "neighbour", "discrete control", "SSA"))]
        rest = [item for item in ordered if item not in keep_first]
        ordered = (keep_first + rest)[:max_candidates]
    return ordered


def minimal_budget(points: Iterable[tuple[float, float, float, str]], kind: str, level: float) -> dict[str, Any] | None:
    """Smallest actual budget whose change meets the threshold. ``points``: (budget, delta_abs, delta_rel, cid).

    No extrapolation: ``None`` when no measured candidate meets it.
    """
    index = 2 if kind == "rel" else 1
    meeting = [p for p in points if math.isfinite(p[index]) and p[index] <= level]
    if not meeting:
        return None
    best = min(meeting, key=lambda p: (p[0], p[index]))
    return {"budget": best[0], "delta_abs": best[1], "delta_rel": best[2], "cid": best[3]}
