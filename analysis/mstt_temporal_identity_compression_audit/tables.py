"""Builds the audit CSVs from the static library and the replay ledger. Everything here is read-only on the ledger."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from analysis.mstt_temporal_identity_compression_audit import ledger, pareto
from analysis.mstt_temporal_identity_compression_audit.common import OUT, VALIDATION_SEEDS, read_json, sub, write_csv
from analysis.mstt_temporal_identity_compression_audit.frozen_replay import model_identity, replay_dir
from analysis.mstt_temporal_identity_compression_audit.planner import is_control_full, selection_path, test_selection_path

METRIC_KEYS = (
    "inflow_mae", "inflow_rmse", "inflow_bias", "inflow_wape", "outflow_mae", "outflow_rmse", "accumulation_start_mae",
    "accumulation_end_mae", "all_state_mae", "conservation_mae", "negative_prediction_fraction", "inflow_under_fraction",
)
BAND_FAMILIES = ("band_intervention",)
COMPONENT_FAMILIES = ("component_intervention", "pca_intervention")
MODEL_COLUMNS = ("model_key", "group", "kind", "frequency")
SEED_LABEL_MEAN = "mean"


def _f(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


class Context:
    """All models in one place: identity, library, selection, and a light scan of every pass on disk."""

    def __init__(self) -> None:
        self.models = [m for m in read_json(sub("state") / "models.json", {"models": []})["models"] if m["status"] == "ready"]
        self.ident: dict[str, dict[str, Any]] = {}
        self.lib: dict[str, dict[str, dict[str, Any]]] = {}
        self.recs: dict[str, dict[tuple[str, str, int, str], dict[str, Any]]] = {}
        self.sel: dict[str, dict[str, str]] = {}
        self.test_sel: dict[str, dict[str, str]] = {}
        for spec in list(self.models):
            key = spec["model_key"]
            try:
                self.ident[key] = model_identity(key)
                self.lib[key] = ledger.library(key)
            except Exception:  # noqa: BLE001
                self.models.remove(spec)
                continue
            self.recs[key] = self._scan(key)
        for spec in self.models:
            group = spec["group"]
            if group not in self.sel:
                payload = read_json(selection_path(group))
                self.sel[group] = {} if payload is None else {i["cid"]: i["reason"] for i in payload["selected"]}
            payload = read_json(test_selection_path(spec["model_key"]))
            self.test_sel[spec["model_key"]] = {} if payload is None else {i["cid"]: i["reason"] for i in payload["candidates"]}

    @staticmethod
    def _scan(model_key: str) -> dict[tuple[str, str, int, str], dict[str, Any]]:
        out: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for path in sorted(replay_dir(model_key).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = (payload["table_sha256"], payload["split"], int(payload["seed"]), payload["window"])
            light = {k: payload.get(k) for k in ("metrics", "seconds", "peak_rss_mb", "threads", "device", "window_count", "reconcile",
                                                  "integrity_after_pass", "window_descriptor", "first_cid")}
            light["distribution"] = payload["groups"]["distribution"]
            light["network_peak_ratio"] = payload["groups"]["network_peak_ratio"]
            light["path"] = str(path)
            out[key] = light
        return out

    # ------------------------------------------------------------------ access
    def spec(self, key: str) -> dict[str, Any]:
        return next(m for m in self.models if m["model_key"] == key)

    def head(self, key: str) -> dict[str, Any]:
        spec = self.spec(key)
        return {"model_key": key, "group": spec["group"], "kind": spec["kind"], "frequency": spec["frequency"]}

    def rec(self, key: str, cid: str, split: str, seed: int, window: str) -> dict[str, Any] | None:
        return self.recs[key].get((self.lib[key][cid]["table_sha256"], split, int(seed), window))

    def original(self, key: str, split: str, seed: int, window: str) -> dict[str, Any] | None:
        return self.recs[key].get((self.ident[key]["table_sha256"], split, int(seed), window))

    def seeds_present(self, key: str, cid: str, split: str, window: str = "all") -> list[int]:
        return [s for s in VALIDATION_SEEDS if self.rec(key, cid, split, s, window) is not None
                and self.original(key, split, s, window) is not None]

    def mean_delta(self, key: str, cid: str, split: str = "validation", window: str = "all", require_all: bool = True,
                   metric: str = "inflow_mae") -> tuple[float, float, float, int]:
        """(mean metric, mean delta, mean relative delta, seeds) averaged over sampling seeds present for candidate and original."""
        seeds = self.seeds_present(key, cid, split, window)
        if not seeds or (require_all and len(seeds) != len(VALIDATION_SEEDS)):
            return (float("nan"),) * 3 + (len(seeds),)
        value = np.mean([self.rec(key, cid, split, s, window)["metrics"][metric] for s in seeds])
        base = np.mean([self.original(key, split, s, window)["metrics"][metric] for s in seeds])
        return float(value), float(value - base), float((value - base) / base), len(seeds)

    def label(self, key: str, cid: str) -> dict[str, Any]:
        row = self.lib[key][cid]
        return {**self.head(key), "cid": cid, "family": row["family"], "method_group": pareto.method_group(row["family"]) if row["role"] != "control" else "control",
                "sig": row["sig"], "role": row["role"], "deployable": row["deployable"],
                "budget_float32_eq": None if row["n_float"] is None else row["storage_bytes"] / 4.0, "storage_bytes": row["storage_bytes"],
                "effective_params": row["effective_params"]}


def _metric_columns(record: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    return {f"{prefix}{k}": record["metrics"].get(k) for k in METRIC_KEYS}


# ---------------------------------------------------------------------------------------------------- static
def static_tables(ctx: Context) -> dict[str, int]:
    identity, continuity, spectrum, anova, static_metrics, budget = [], [], [], [], [], []
    for spec in ctx.models:
        key = spec["model_key"]
        stats = read_json(sub("static", key) / "stats.json")
        head = ctx.head(key)
        for row in stats["identity"]:
            identity.append({**head, **{k: v for k, v in row.items() if k != "model_key"}})
        for row in stats["continuity"]:
            continuity.append({**head, **{k: v for k, v in row.items() if k != "model_key"}})
        for row in stats["spectrum"]:
            spectrum.append({**head, **{k: v for k, v in row.items() if k != "model_key"}})
        for row in stats["anova"]:
            anova.append({**head, **{k: v for k, v in row.items() if k != "model_key"}})
        for cid, row in ctx.lib[key].items():
            label = ctx.label(key, cid)
            static_metrics.append({**label, "reproduction_max_abs_error": row.get("reproduction_max_abs_error"), **row["metrics"]})
            budget.append({**{k: label[k] for k in ("model_key", "group", "kind", "frequency", "cid", "family", "method_group", "sig", "role", "deployable")},
                           "n_float": row["n_float"], "n_index": row["n_index"], "index_bytes": row["index_bytes"], "storage_bytes": row["storage_bytes"],
                           "effective_params": row["effective_params"], "budget_float32_eq": label["budget_float32_eq"],
                           "table_params": ctx.ident[key].get("table_params") or (spec_table_params(spec)),
                           "storage_ratio_vs_original": None if row["n_float"] is None else row["storage_bytes"] / ctx.lib[key]["original"]["storage_bytes"],
                           "overhead": row["overhead"]})
    write_csv(OUT / "identity_spectrum.csv", identity)
    write_csv(OUT / "temporal_continuity.csv", continuity)
    write_csv(OUT / "temporal_spectrum.csv", spectrum)
    write_csv(OUT / "temporal_anova.csv", anova)
    write_csv(OUT / "compression_static_metrics.csv", static_metrics)
    write_csv(OUT / "compression_storage_budget.csv", budget)
    return {"identity_spectrum": len(identity), "temporal_continuity": len(continuity), "temporal_spectrum": len(spectrum),
            "temporal_anova": len(anova), "compression_static_metrics": len(static_metrics), "compression_storage_budget": len(budget)}


def spec_table_params(spec: dict[str, Any]) -> int:
    return 288 * 8 if spec["kind"] == "tod" else 2016 * 16


# ---------------------------------------------------------------------------------------------------- replay tables
def screening_table(ctx: Context) -> int:
    rows = []
    for spec in ctx.models:
        key = spec["model_key"]
        base = ctx.original(key, "validation", 42, "screen")
        if base is None:
            continue
        selected = ctx.sel.get(spec["group"], {})
        for cid, lib_row in ctx.lib[key].items():
            record = ctx.rec(key, cid, "validation", 42, "screen")
            if record is None:
                continue
            diff = record["metrics"]["inflow_mae"] - base["metrics"]["inflow_mae"]
            rows.append({**ctx.label(key, cid), "split": "validation", "seed": 42, "window": "screen", "window_descriptor": record["window_descriptor"],
                         "windows": record["window_count"], **_metric_columns(record), "original_inflow_mae_same_windows": base["metrics"]["inflow_mae"],
                         "delta_inflow_mae": diff, "delta_inflow_mae_rel": diff / base["metrics"]["inflow_mae"],
                         "selected_for_full_validation": cid in selected, "selection_reason": selected.get(cid, "")})
    write_csv(OUT / "frozen_replay_screening.csv", rows)
    return len(rows)


def full_table(ctx: Context, split: str, name: str, only: dict[str, dict[str, str]] | None = None) -> int:
    rows = []
    for spec in ctx.models:
        key = spec["model_key"]
        selected = ctx.sel.get(spec["group"], {})
        for cid, lib_row in ctx.lib[key].items():
            if lib_row["role"] == "intervention":
                continue
            if only is not None and cid not in only.get(key, {}):
                continue
            per_seed = []
            for seed in VALIDATION_SEEDS:
                record, base = ctx.rec(key, cid, split, seed, "all"), ctx.original(key, split, seed, "all")
                if record is None or base is None:
                    continue
                diff = record["metrics"]["inflow_mae"] - base["metrics"]["inflow_mae"]
                tier = "mandatory_control" if is_control_full(cid) or lib_row["role"] == "control" else ("selected" if cid in selected else "other")
                row = {**ctx.label(key, cid), "tier": tier, "selection_reason": selected.get(cid, ""), "split": split, "seed": seed,
                       "windows": record["window_count"], **_metric_columns(record), "original_inflow_mae_same_seed": base["metrics"]["inflow_mae"],
                       "delta_inflow_mae": diff, "delta_inflow_mae_rel": diff / base["metrics"]["inflow_mae"],
                       "delta_outflow_mae": record["metrics"]["outflow_mae"] - base["metrics"]["outflow_mae"],
                       "delta_all_state_mae": record["metrics"]["all_state_mae"] - base["metrics"]["all_state_mae"],
                       "delta_accumulation_start_mae": record["metrics"]["accumulation_start_mae"] - base["metrics"]["accumulation_start_mae"],
                       "delta_accumulation_end_mae": record["metrics"]["accumulation_end_mae"] - base["metrics"]["accumulation_end_mae"],
                       "pred_std_over_truth_std": record["distribution"]["pred_std"] / record["distribution"]["truth_std"],
                       "network_peak_ratio": record["network_peak_ratio"]}
                rows.append(row)
                per_seed.append(row)
            if len(per_seed) == len(VALIDATION_SEEDS):
                mean = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0] if isinstance(per_seed[0][k], float) and k not in ("budget_float32_eq", "storage_bytes", "effective_params")}
                deltas = [r["delta_inflow_mae"] for r in per_seed]
                rows.append({**{k: v for k, v in per_seed[0].items() if k not in mean}, **mean, "seed": SEED_LABEL_MEAN, "windows": per_seed[0]["windows"],
                             "delta_inflow_mae_seed_std": float(np.std(deltas, ddof=1)), "delta_inflow_mae_seed_min": float(min(deltas)),
                             "delta_inflow_mae_seed_max": float(max(deltas)),
                             "delta_inflow_mae_rel": mean["delta_inflow_mae"] / mean["original_inflow_mae_same_seed"]})
    write_csv(OUT / name, rows)
    return len(rows)


def intervention_table(ctx: Context, families: tuple[str, ...], name: str) -> int:
    rows = []
    for spec in ctx.models:
        key = spec["model_key"]
        for cid, lib_row in ctx.lib[key].items():
            if lib_row["family"] not in families:
                continue
            seeds = ctx.seeds_present(key, cid, "validation")
            if not seeds:
                continue
            value, diff, rel, count = ctx.mean_delta(key, cid, require_all=False)
            seed_rows = [ctx.rec(key, cid, "validation", s, "all") for s in seeds]
            row = {**ctx.label(key, cid), "mode": lib_row["sig"].get("mode"), "target": json.dumps({k: v for k, v in lib_row["sig"].items() if k != "mode"}),
                   "sampling_seeds": json.dumps(seeds), "seed_count": count, "static_rel_frobenius": lib_row["metrics"]["rel_frobenius"],
                   "static_centered_rel_frobenius": lib_row["metrics"]["centered_rel_frobenius"],
                   "original_inflow_mae": float(np.mean([ctx.original(key, "validation", s, "all")["metrics"]["inflow_mae"] for s in seeds])),
                   "delta_inflow_mae": diff, "delta_inflow_mae_rel": rel}
            for k in METRIC_KEYS:
                row[k] = float(np.mean([r["metrics"][k] for r in seed_rows]))
            row["delta_outflow_mae"] = row["outflow_mae"] - float(np.mean([ctx.original(key, "validation", s, "all")["metrics"]["outflow_mae"] for s in seeds]))
            row["delta_all_state_mae"] = row["all_state_mae"] - float(np.mean([ctx.original(key, "validation", s, "all")["metrics"]["all_state_mae"] for s in seeds]))
            row["complete_five_seeds"] = count == len(VALIDATION_SEEDS)
            rows.append(row)
    write_csv(OUT / name, rows, fields=None if rows else ["status"])
    return len(rows)


# ---------------------------------------------------------------------------------------------------- scenarios
def _pool(paths: list[str]) -> dict[str, Any]:
    pooled: dict[str, Any] = {}
    for path in paths:
        groups = json.loads(Path(path).read_text(encoding="utf-8"))["groups"]
        if not pooled:
            pooled = {k: np.array(groups[k], dtype=np.float64) for k in ("n", "abs", "signed", "truth", "pred", "sq", "truth_sq", "pred_sq")}
            pooled["window_groups"], pooled["tiers"] = groups["window_groups"], groups["tiers"]
            pooled["cross"] = {name: {k: float(v) for k, v in d.items()} for name, d in groups["cross"].items()}
            pooled["dist"] = [groups["distribution"]]
            pooled["peak"] = [groups["network_peak_ratio"]]
        else:
            for k in ("n", "abs", "signed", "truth", "pred", "sq", "truth_sq", "pred_sq"):
                pooled[k] += np.array(groups[k], dtype=np.float64)
            for name, d in groups["cross"].items():
                for k, v in d.items():
                    pooled["cross"][name][k] += float(v)
            pooled["dist"].append(groups["distribution"])
            pooled["peak"].append(groups["network_peak_ratio"])
    return pooled


def _scenario_stats(n: float, abs_sum: float, signed: float, truth: float, pred: float, sq: float, truth_sq: float, pred_sq: float) -> dict[str, float]:
    if n <= 0:
        return {"n": 0, "mae": float("nan"), "bias": float("nan"), "rmse": float("nan"), "truth_mean": float("nan"), "pred_mean": float("nan"),
                "pred_std_over_truth_std": float("nan")}
    t_var = max(truth_sq / n - (truth / n) ** 2, 0.0)
    p_var = max(pred_sq / n - (pred / n) ** 2, 0.0)
    return {"n": n, "mae": abs_sum / n, "bias": signed / n, "rmse": math.sqrt(sq / n), "truth_mean": truth / n, "pred_mean": pred / n,
            "pred_std_over_truth_std": math.sqrt(p_var) / math.sqrt(t_var) if t_var > 0 else float("nan")}


def scenario_rows_for(pooled: dict[str, Any]) -> list[tuple[str, str, dict[str, float]]]:
    out = []
    all_index = pooled["tiers"].index("all")
    for g, name in enumerate(pooled["window_groups"]):
        stats = _scenario_stats(*(pooled[k][g, all_index] for k in ("n", "abs", "signed", "truth", "pred", "sq", "truth_sq", "pred_sq")))
        kind = "window_" + ("hour" if name.startswith("hour_") else "period" if name in ("am_peak", "midday", "pm_peak", "night") else
                           "daytype" if name in ("weekday", "weekend") else "trend" if name.startswith("trend_") else
                           "support" if name.startswith("support_") else "all")
        out.append((kind, name, stats))
    group_all = pooled["window_groups"].index("all")
    for t, name in enumerate(pooled["tiers"]):
        if name == "all":
            continue
        stats = _scenario_stats(*(pooled[k][group_all, t] for k in ("n", "abs", "signed", "truth", "pred", "sq", "truth_sq", "pred_sq")))
        out.append(("road_tier", name, stats))
    kind_of = {"obs_": "observation_count", "hist": "history_deviation", "truth": "truth_magnitude"}
    for name, d in pooled["cross"].items():
        stats = _scenario_stats(d["n"], d["abs"], d["signed"], d["truth"], d["pred"], float("nan"), d["truth_sq"], d["pred_sq"])
        kind = next(v for k, v in kind_of.items() if name.startswith(k))
        out.append((kind, name, stats))
    return out


def scenario_table(ctx: Context) -> int:
    rows = []
    for spec in ctx.models:
        key = spec["model_key"]
        selected = ctx.sel.get(spec["group"], {})
        base_paths = [ctx.original(key, "validation", s, "all") for s in VALIDATION_SEEDS]
        if any(r is None for r in base_paths):
            continue
        base = {(k, n): s for k, n, s in scenario_rows_for(_pool([r["path"] for r in base_paths]))}
        for cid, lib_row in ctx.lib[key].items():
            if lib_row["role"] == "intervention":
                continue
            if not (cid in selected or is_control_full(cid) or lib_row["role"] == "control"):
                continue
            records = [ctx.rec(key, cid, "validation", s, "all") for s in VALIDATION_SEEDS]
            if any(r is None for r in records):
                continue
            pooled = _pool([r["path"] for r in records])
            label = ctx.label(key, cid)
            for kind, name, stats in scenario_rows_for(pooled):
                reference = base[(kind, name)]
                rows.append({**{k: label[k] for k in ("model_key", "group", "kind", "frequency", "cid", "family", "method_group", "budget_float32_eq")},
                             "scenario_kind": kind, "scenario": name, "window_seeds": len(VALIDATION_SEEDS), **stats,
                             "original_mae": reference["mae"], "delta_mae": stats["mae"] - reference["mae"],
                             "delta_mae_rel": (stats["mae"] - reference["mae"]) / reference["mae"] if reference["mae"] else float("nan"),
                             "original_bias": reference["bias"], "original_pred_std_over_truth_std": reference["pred_std_over_truth_std"]})
            peaks = float(np.mean(pooled["peak"]))
            base_peak = float(np.mean(_pool([r["path"] for r in base_paths])["peak"]))
            rows.append({**{k: label[k] for k in ("model_key", "group", "kind", "frequency", "cid", "family", "method_group", "budget_float32_eq")},
                         "scenario_kind": "network_peak", "scenario": "peak_ratio_pred_over_truth", "window_seeds": len(VALIDATION_SEEDS), "mae": peaks,
                         "original_mae": base_peak, "delta_mae": peaks - base_peak})
    write_csv(OUT / "scenario_comparison.csv", rows)
    return len(rows)


# ---------------------------------------------------------------------------------------------------- budget analysis
def validation_points(ctx: Context, key: str) -> list[dict[str, Any]]:
    """Deployable compression candidates with a complete five-seed validation replay."""
    points = []
    for cid, row in ctx.lib[key].items():
        if row["role"] != "compression" or not row["deployable"]:
            continue
        value, diff, rel, seeds = ctx.mean_delta(key, cid)
        if seeds != len(VALIDATION_SEEDS):
            continue
        points.append({**ctx.label(key, cid), "mae": value, "delta": diff, "delta_rel": rel})
    return points


def pareto_table(ctx: Context) -> tuple[int, dict[str, list[dict[str, Any]]]]:
    rows = []
    cache: dict[str, list[dict[str, Any]]] = {}
    group_points: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for spec in ctx.models:
        key = spec["model_key"]
        points = validation_points(ctx, key)
        cache[key] = points
        if not points:
            continue
        budget = np.array([p["budget_float32_eq"] for p in points])
        error = np.array([p["delta"] for p in points])
        global_mask = pareto.pareto_mask(budget, error)
        by_method: dict[str, list[int]] = defaultdict(list)
        for i, p in enumerate(points):
            by_method[p["method_group"]].append(i)
        method_mask = np.zeros(len(points), dtype=bool)
        for method, idx in by_method.items():
            sub_mask = pareto.pareto_mask(budget[idx], error[idx])
            for i, keep in zip(idx, sub_mask):
                method_mask[i] = keep
        for i, p in enumerate(points):
            rows.append({**{k: p[k] for k in ("model_key", "group", "kind", "frequency", "cid", "family", "method_group", "sig")},
                         "scope": "model", "budget_float32_eq": p["budget_float32_eq"], "storage_bytes": p["storage_bytes"], "validation_inflow_mae": p["mae"],
                         "delta_inflow_mae": p["delta"], "delta_inflow_mae_rel": p["delta_rel"], "on_global_front": bool(global_mask[i]),
                         "on_method_front": bool(method_mask[i]), "seeds": len(VALIDATION_SEEDS)})
            group_points[(spec["group"], p["cid"])].append(p)
    # group-level: candidates replayed on every model of the group; mean change over the four frequencies
    for group in sorted({g for g, _ in group_points}):
        size = len([m for m in ctx.models if m["group"] == group])
        items = [(cid, pts) for (g, cid), pts in group_points.items() if g == group and len(pts) == size]
        if not items:
            continue
        budget = np.array([np.mean([p["budget_float32_eq"] for p in pts]) for _, pts in items])
        error = np.array([np.mean([p["delta"] for p in pts]) for _, pts in items])
        rel = np.array([np.mean([p["delta_rel"] for p in pts]) for _, pts in items])
        mask = pareto.pareto_mask(budget, error)
        for i, (cid, pts) in enumerate(items):
            rows.append({"model_key": f"{group}_all_frequencies", "group": group, "kind": pts[0]["kind"], "frequency": "mean_over_frequencies", "cid": cid,
                         "family": pts[0]["family"], "method_group": pts[0]["method_group"], "sig": pts[0]["sig"], "scope": "group_mean",
                         "budget_float32_eq": float(budget[i]), "storage_bytes": float(budget[i] * 4), "delta_inflow_mae": float(error[i]),
                         "delta_inflow_mae_rel": float(rel[i]), "on_global_front": bool(mask[i]), "seeds": len(VALIDATION_SEEDS)})
    write_csv(OUT / "pareto_frontier.csv", rows)
    return len(rows), cache


def thresholds_table(ctx: Context, cache: dict[str, list[dict[str, Any]]]) -> int:
    rows = []
    thresholds = [("rel", t) for t in pareto.REL_TOLERANCES] + [("abs", t) for t in pareto.ABS_TOLERANCES]

    def emit(name: str, spec_row: dict[str, Any], points: list[dict[str, Any]], scope: str) -> None:
        methods = ["__all__"] + sorted({p["method_group"] for p in points})
        for method in methods:
            subset = [p for p in points if method == "__all__" or p["method_group"] == method]
            tuples = [(p["budget_float32_eq"], p["delta"], p["delta_rel"], p["cid"]) for p in subset]
            for kind, level in thresholds:
                best = pareto.minimal_budget(tuples, kind, level)
                rows.append({**spec_row, "scope": scope, "method_group": "all methods" if method == "__all__" else method, "threshold_kind": kind,
                             "threshold": level, "measured_candidates": len(subset), "min_budget_float32_eq": None if best is None else best["budget"],
                             "min_budget_cid": None if best is None else best["cid"], "delta_inflow_mae": None if best is None else best["delta_abs"],
                             "delta_inflow_mae_rel": None if best is None else best["delta_rel"],
                             "budget_over_original": None if best is None else best["budget"] / (spec_table_params({"kind": spec_row["kind"]})),
                             "status": "met" if best is not None else "not met by any measured candidate (no extrapolation)"})

    for spec in ctx.models:
        points = cache.get(spec["model_key"], [])
        if points:
            emit(spec["model_key"], {**ctx.head(spec["model_key"])}, points, "model")
    for group in sorted({m["group"] for m in ctx.models}):
        members = [m["model_key"] for m in ctx.models if m["group"] == group]
        by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for key in members:
            for p in cache.get(key, []):
                by_cid[p["cid"]].append(p)
        merged = []
        for cid, pts in by_cid.items():
            if len(pts) == len(members):
                merged.append({**pts[0], "budget_float32_eq": float(np.mean([p["budget_float32_eq"] for p in pts])),
                               "delta": float(np.mean([p["delta"] for p in pts])), "delta_rel": float(np.mean([p["delta_rel"] for p in pts]))})
        if merged:
            emit(f"{group}_all_frequencies", {"model_key": f"{group}_all_frequencies", "group": group, "kind": merged[0]["kind"], "frequency": "mean_over_frequencies"},
                 merged, "group_mean")
    write_csv(OUT / "compression_thresholds.csv", rows)
    return len(rows)


def cross_frequency_table(ctx: Context, cache: dict[str, list[dict[str, Any]]]) -> int:
    rows = []
    for spec in ctx.models:
        key = spec["model_key"]
        head = ctx.head(key)
        stats = read_json(sub("static", key) / "stats.json")
        trained = next(r for r in stats["identity"] if r["table"] == "trained")
        for name in ("entropy_effective_rank_var", "entropy_effective_rank_sv", "participation_ratio", "dims_90", "dims_95", "dims_99",
                     "adjacent_over_shuffled", "centered_energy_share_day_fundamental"):
            rows.append({**head, "comparison_kind": "structure", "item": name, "value": trained.get(name)})
        original = [ctx.original(key, "validation", s, "all") for s in VALIDATION_SEEDS]
        if all(original):
            rows.append({**head, "comparison_kind": "original_model", "item": "validation_inflow_mae_5seed_mean",
                         "value": float(np.mean([r["metrics"]["inflow_mae"] for r in original]))})
        for cid in ("zero", "global_mean", "pca|r=4", "kmeans_centroid|K=4", "kmeans_rep|K=4", "kmeans_rep|K=2"):
            if cid in ctx.lib[key]:
                value, diff, rel, seeds = ctx.mean_delta(key, cid)
                if seeds == len(VALIDATION_SEEDS):
                    rows.append({**head, "comparison_kind": "control", "item": cid, "value": value, "delta_inflow_mae": diff, "delta_inflow_mae_rel": rel})
        shuffles = [c for c in ctx.lib[key] if c.startswith("shuffle|")]
        vals = [ctx.mean_delta(key, c) for c in shuffles]
        vals = [v for v in vals if v[3] == len(VALIDATION_SEEDS)]
        if vals:
            rows.append({**head, "comparison_kind": "control", "item": f"shuffle (mean of {len(vals)} permutations)", "value": float(np.mean([v[0] for v in vals])),
                         "delta_inflow_mae": float(np.mean([v[1] for v in vals])), "delta_inflow_mae_rel": float(np.mean([v[2] for v in vals]))})
        points = cache.get(key, [])
        for method in sorted({p["method_group"] for p in points}):
            for nominal in pareto.NOMINAL_BUDGETS:
                near = [p for p in points if p["method_group"] == method and nominal / 1.7 <= p["budget_float32_eq"] <= nominal * 1.7]
                if near:
                    best = min(near, key=lambda p: p["delta"])
                    rows.append({**head, "comparison_kind": "best_at_nominal_budget", "item": method, "nominal_budget": nominal, "cid": best["cid"],
                                 "budget_float32_eq": best["budget_float32_eq"], "value": best["mae"], "delta_inflow_mae": best["delta"],
                                 "delta_inflow_mae_rel": best["delta_rel"]})
    write_csv(OUT / "cross_frequency_comparison.csv", rows)
    return len(rows)


def ffn_comparison_table(ctx: Context, cache: dict[str, list[dict[str, Any]]]) -> int:
    rows = []
    b = {m["frequency"]: m["model_key"] for m in ctx.models if m["group"] == "B"}
    c = {m["frequency"]: m["model_key"] for m in ctx.models if m["group"] == "C"}
    all_models = read_json(sub("state") / "models.json", {"models": []})["models"]
    for frequency in ("30min", "1h", "2h", "day"):
        if frequency not in c or frequency not in b:
            reason = next((m.get("reason", "") for m in all_models if m["group"] == "C" and m["frequency"] == frequency), "not discovered")
            rows.append({"frequency": frequency, "status": "pending", "reason": reason,
                         "note": "FFN96 is not a closed, reconciled run yet; rerun `run_audit run --watch` / `analyze` after training completes"})
            continue
        key_b, key_c = b[frequency], c[frequency]
        orig_b = np.mean([ctx.original(key_b, "validation", s, "all")["metrics"]["inflow_mae"] for s in VALIDATION_SEEDS if ctx.original(key_b, "validation", s, "all")])
        orig_c = np.mean([ctx.original(key_c, "validation", s, "all")["metrics"]["inflow_mae"] for s in VALIDATION_SEEDS if ctx.original(key_c, "validation", s, "all")])
        rows.append({"frequency": frequency, "status": "ok", "comparison_kind": "original", "item": "validation_inflow_mae", "ffn64": orig_b, "ffn96": orig_c})
        by_b = {p["cid"]: p for p in cache.get(key_b, [])}
        by_c = {p["cid"]: p for p in cache.get(key_c, [])}
        for cid in sorted(set(by_b) & set(by_c)):
            rows.append({"frequency": frequency, "status": "ok", "comparison_kind": "candidate", "item": cid, "method_group": by_b[cid]["method_group"],
                         "budget_float32_eq": by_b[cid]["budget_float32_eq"], "ffn64_delta": by_b[cid]["delta"], "ffn96_delta": by_c[cid]["delta"],
                         "ffn64_delta_rel": by_b[cid]["delta_rel"], "ffn96_delta_rel": by_c[cid]["delta_rel"]})
    write_csv(OUT / "ffn64_ffn96_comparison.csv", rows)
    return len(rows)
