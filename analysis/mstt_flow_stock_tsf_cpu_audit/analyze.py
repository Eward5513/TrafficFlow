"""Turn gradient and error shards into the light tables the report reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.mstt_flow_stock_tsf_cpu_audit import common as C


def _num(values):
    data = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not data:
        return {"n": 0, "p10": None, "p50": None, "p90": None}
    arr = np.asarray(data, dtype=np.float64)
    return {"n": int(arr.size), "p10": float(np.percentile(arr, 10)),
            "p50": float(np.percentile(arr, 50)), "p90": float(np.percentile(arr, 90))}


def _union(stats, groups):
    gram = sum(np.asarray(stats["gram"][name], dtype=np.float64) for name in groups)
    cross = sum(np.asarray(stats["gc_dot"][name], dtype=np.float64) for name in groups)
    sq = sum(float(stats["gc_sq"][name]) for name in groups)
    return gram, cross, sq


def _geo_source(stats, group):
    if group == "tsf":
        return _union(stats, C.TSF_GROUPS)
    if group == "shared":
        present = [name for name in C.SHARED_GROUPS if name in stats["gram"]]
        return _union(stats, present)
    return np.asarray(stats["gram"][group]), np.asarray(stats["gc_dot"][group]), float(stats["gc_sq"][group])


def grad_rows(payload):
    rows = []
    batches = []
    base = {"freq": payload["freq"], "band": payload["band"], "split": payload["split"],
            "seed": payload["seed"], "checkpoint": payload["checkpoint"]}
    groups = list(C.DECISION_GROUPS) + ["w_out"]
    for window in payload["windows"]:
        for group in groups:
            if group not in window["gram"] and group not in ("tsf", "shared"):
                continue
            geo = C.geometry(*_geo_source(window, group))
            rows.append({**base, "date": window["date"], "slot_name": window["slot_name"],
                         "target_slot": window["target_slot"], "group": group,
                         "g_norm": window["g_norm"], **{key: geo[key] for key in geo}})
    for batch in payload.get("minibatch") or []:
        for group in groups:
            if group not in batch["gram"] and group not in ("tsf", "shared"):
                continue
            geo = C.geometry(*_geo_source(batch, group))
            batches.append({**base, "slot_name": batch["slot_name"], "n_dates": batch["n_dates"],
                            "group": group, **{key: geo[key] for key in geo}})
    return rows, batches


def summarize(rows, keys):
    out = []
    buckets = {}
    for row in rows:
        buckets.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    for ident, group_rows in buckets.items():
        cos = _num(row["flow_stock_cos"] for row in group_rows)
        ratio = _num(row["flow_stock_norm_ratio_left_over_right"] for row in group_rows)
        dots = [row["flow_stock_dot"] for row in group_rows]
        valid = [row for row in group_rows if row["flow_stock_valid_right"] in (True, "True", "true", "1")]
        # JSON booleans stay Python bools.
        if not valid:
            valid = [row for row in group_rows if str(row["flow_stock_valid_right"]).lower() == "true"]
        r_values = [row["flow_stock_R_right"] for row in valid]
        finite = [value for value in r_values if value is not None]
        def frac(pred):
            return (sum(1 for value in finite if pred(value)) / len(finite)) if finite else None
        dates = {row["date"] for row in group_rows if row.get("date")}
        out.append({
            **{key: value for key, value in zip(keys, ident)},
            "windows": len(group_rows), "dates": len(dates) if dates else "",
            "cos_p10": cos["p10"], "cos_p50": cos["p50"], "cos_p90": cos["p90"],
            "norm_ratio_p50": ratio["p50"],
            "frac_dot_negative": sum(1 for value in dots if value is not None and value < 0) / len(dots),
            "valid_R": len(finite),
            "frac_R_negative": frac(lambda value: value < 0),
            "frac_R_between_0_and_1": frac(lambda value: 0 <= value < 1),
            "frac_R_above_1": frac(lambda value: value >= 1),
            "cos_IO_p50": _num(row["cos_IO"] for row in group_rows)["p50"],
            "cos_N0N1_p50": _num(row["cos_N0N1"] for row in group_rows)["p50"],
            "from_flow_p50": _num(row["flow_stock_from_left"] for row in valid)["p50"],
            "from_C_p50": _num(row["flow_stock_from_C"] for row in valid)["p50"],
        })
    return out


def error_tables():
    stock = []
    edits = []
    strata = []
    reconcile = []
    for path in sorted((C.AUDIT_DATA / "errors").glob("*.json")):
        payload = C.read_json(path)
        base = {"freq": payload["freq"], "band": payload["band"], "split": payload["split"], "seed": payload["seed"]}
        reconcile.append({**base, "inflow_mae": payload["inflow_mae"], "stored_inflow_mae": payload["stored_inflow_mae"],
                          "reconcile_abs_gap": payload["reconcile_abs_gap"], "reconcile_ok": payload["reconcile_ok"],
                          "alpha0_max_abs": payload["alpha0_max_abs"], "label_conservation_max_abs": payload["label_conservation_max_abs"],
                          "fixed_identity_max_abs": payload["fixed_identity_max_abs"], "windows": payload["windows"]})
        final = payload["final"]
        raw = payload["raw"]
        common = _weighted(payload["by_date"], "raw_common_mae")
        net = _weighted(payload["by_date"], "raw_net_mae")
        corr = _num(row.get("raw_e0_e1_corr") for row in payload["by_date"])
        stock.append({**base, "cells": payload["cells"],
                      "final_inflow_mae": final["inflow_mae"], "final_outflow_mae": final["outflow_mae"],
                      "final_n0_mae": final["accumulation_start_mae"], "final_n1_mae": final["accumulation_end_mae"],
                      "final_n0_bias": final["accumulation_start_bias"], "final_n1_bias": final["accumulation_end_bias"],
                      "final_n0_wape": final["accumulation_start_wape"], "final_n1_wape": final["accumulation_end_wape"],
                      "final_n0_true_zero": final["accumulation_start_true_zero_fraction"],
                      "final_n0_positive_mae": final["accumulation_start_positive_mae"],
                      "final_n0_under_rate": final["accumulation_start_under_rate"],
                      "final_n1_under_rate": final["accumulation_end_under_rate"],
                      "raw_n0_mae": raw["accumulation_start_mae"], "raw_n1_mae": raw["accumulation_end_mae"],
                      "raw_common_mae": common, "raw_net_mae": net, "raw_e0_e1_corr_p50": corr["p50"],
                      "template_n0_mae": None if not payload.get("template_mae") else payload["template_mae"][2],
                      "template_n1_mae": None if not payload.get("template_mae") else payload["template_mae"][3],
                      "wi_inflow": None if not payload.get("wi_mean") else payload["wi_mean"][0]})
        for row in payload["interventions"]:
            edits.append({**base, **row})
        for row in payload["strata"]:
            if row["stratum"] in ("period", "decile") or row["level"] == "zero":
                strata.append({**base, "stratum": row["stratum"], "level": row["level"],
                               "n": row["n"], "inflow_mae": row["inflow_mae"],
                               "n0_mae": row["accumulation_start_mae"], "n1_mae": row["accumulation_end_mae"]})
    return stock, edits, strata, reconcile


def _weighted(rows, key):
    num = den = 0.0
    for row in rows:
        if row.get(key) in (None, ""):
            continue
        num += float(row[key]) * int(row["n"])
        den += int(row["n"])
    return num / den if den else None


def mean_seeds(rows, keys, value_keys):
    buckets = {}
    for row in rows:
        buckets.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    out = []
    for ident, group in buckets.items():
        item = {key: value for key, value in zip(keys, ident)}
        item["seeds"] = len({row.get("seed") for row in group})
        for key in value_keys:
            stats = _num(row.get(key) for row in group)
            item[key] = stats["p50"] if stats["n"] else None
            item[f"{key}_mean"] = (sum(float(row[key]) for row in group if row.get(key) not in (None, "")) / stats["n"]) if stats["n"] else None
        out.append(item)
    return out


def main() -> None:
    window_rows = []
    batch_rows = []
    probes = []
    identity = []
    for path in sorted((C.AUDIT_DATA / "grad").glob("*.json")):
        payload = C.read_json(path)
        rows, batches = grad_rows(payload)
        window_rows.extend(rows)
        batch_rows.extend(batches)
        identity.append({
            "freq": payload["freq"], "band": payload["band"], "split": payload["split"], "seed": payload["seed"],
            "checkpoint": payload["checkpoint"], "windows": payload["windows_n"],
            "scalar_gap_max": payload["scalar_gap_max"], "grad_sum_max_abs": payload["grad_sum_max_abs"],
            "ok": payload["ok"], "epoch_index": payload.get("epoch_index"),
            "consistency_weight": payload["loss"]["consistency_weight"],
            "raw_weight": payload["loss"]["raw_weight"],
            "windows_above_clip": payload["windows_with_microbatch_norm_above_clip"],
            "dual_tsf_extra_parameters": payload["dual_tsf_extra_parameters"],
            "split_ffn_extra_parameters": payload["split_ffn_extra_parameters"],
            "history_probe_gap": None if not payload.get("history_probe") else payload["history_probe"].get("cosine_max_abs_gap"),
        })
        if payload.get("history_probe"):
            probe = payload["history_probe"]
            probes.append({"freq": payload["freq"], "band": payload["band"], "ok": probe.get("ok"),
                           "probe_id": probe.get("probe_id"), "cosine_max_abs_gap": probe.get("cosine_max_abs_gap"),
                           "date": probe.get("date"), "target_slot": probe.get("target_slot")})
    primary = [row for row in window_rows if row["seed"] == 42 and row["checkpoint"] == "best_checkpoint.pt"]
    summary = summarize(primary, ("band", "freq", "split", "group"))
    by_date = [row for row in primary if row["band"] == "p5_p15" and row["group"] in C.DECISION_GROUPS
               and row["split"] == "train"]
    # Keep the date table to the flow/stock fields only.
    date_keep = ("band", "freq", "split", "seed", "date", "slot_name", "group",
                 "flow_stock_dot", "flow_stock_cos", "flow_stock_norm_ratio_left_over_right",
                 "flow_stock_R_right", "flow_stock_from_left", "cos_IO", "cos_N0N1", "g_norm")
    batch_summary = summarize(
        [{**row, "date": row["slot_name"]} for row in batch_rows if row["seed"] == 42 and row["checkpoint"] == "best_checkpoint.pt"],
        ("band", "freq", "split", "group", "date"),
    )
    for row in batch_summary:
        row["slot_name"] = row.pop("date")
    stock, edits, strata, reconcile = error_tables()
    focus = [row for row in edits if row["edit"] in (
        "alpha_both_a0_fixed", "alpha_both_a1_fixed", "alpha_both_a1_recompute",
        "alpha_n0_a1_fixed", "alpha_n1_a1_fixed", "common_both_a1_fixed", "net_both_a1_fixed",
        "alpha_both_a0.5_fixed")]
    # keys use a0 not a0.0 because of :g format. 0.5 is a0.5. Check edit_key: alpha 0.0 -> a0, 0.5 -> a0.5, 1.0 -> a1.
    edit_mean = mean_seeds(focus, ("band", "freq", "split", "edit"), ("delta_inflow_mae", "delta_outflow_mae", "better_fraction", "worse_fraction"))
    tables = C.OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    C.write_csv(tables / "grad_summary.csv", summary)
    C.write_csv(tables / "grad_by_date.csv", [{key: row.get(key, "") for key in date_keep} for row in by_date])
    C.write_csv(tables / "grad_minibatch.csv", batch_summary)
    C.write_csv(tables / "grad_identity.csv", identity)
    C.write_csv(tables / "history_recompute.csv", probes)
    C.write_csv(tables / "stock_error.csv", stock)
    C.write_csv(tables / "intervention.csv", edit_mean)
    C.write_csv(tables / "intervention_by_seed.csv", focus)
    C.write_csv(tables / "stock_strata.csv", [row for row in strata if row["seed"] == 42])
    C.write_csv(tables / "replay_reconcile.csv", reconcile)
    print(f"[analyze] windows={len(window_rows)} summary={len(summary)} errors={len(stock)}", flush=True)


if __name__ == "__main__":
    main()
