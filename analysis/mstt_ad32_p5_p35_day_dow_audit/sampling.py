"""Stage 3: how the penetration was generated, the realised p of every split x date x seed, and weekday support.

Reads only the dataset manifests, the penetration schedules, the stage-vehicle audit, the sampled vehicle id
lists and the window ``all.npz`` files. Outputs (``tables/``):
``generator_facts.json``       entity, clock, schedule seed, nesting, cross-segment trips (from code + manifests)
``nesting_check.csv``          is the 5%-15% vehicle set a subset of the 5%-35% set (per freq x date x seed)
``schedule_segments.csv``      target p of every schedule segment and the realised vehicle ratio per sampling seed
``actual_p_by_date_seed.csv``  split x date x seed: DOW, target p (day) or segment table summary, vehicle p,
                               flow-weighted observed ratio sum(obs_inflow)/sum(full_inflow), zero-observation rate
``actual_p_by_hour.csv``       the same by clock hour
``weekday_support.csv``        per weekday: train dates, p, support of validation/test dates
``weekday_confounding.csv``    permutation test: how much of the date-to-date p variation lines up with weekday
``loo_weekday_baseline.csv``   leave-one-train-date-out descriptive baselines for p and for the network inflow curve
``full_flow_curves.npz``       network total full inflow per date x slot (for the LOO baseline)
"""

from __future__ import annotations

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

import numpy as np  # noqa: E402

TABLES = C.OUT / "tables"
BAND_P = {"p5_p15": (0.05, 0.15), "p5_p35": (0.05, 0.35)}


def schedule(freq: str, band: str) -> dict:
    return C.read_json(C.DATASETS / C.dataset_id(freq, band) / "penetration_schedule.json")


def audit_rows(freq: str, band: str) -> dict:
    t = C.read_json(C.DATASETS / C.dataset_id(freq, band) / "audit/stage_vehicles.json")
    return {r["date"]: r for r in t["rows"]}


def vehicle_ids(freq: str, band: str, seed: int, date: str) -> set:
    path = C.DATASETS / C.dataset_id(freq, band) / f"sampling_seeds/seed_{seed}/sampled_vehicle/{band}/{date}.csv"
    with path.open(encoding="utf-8") as f:
        next(f)
        return {line.strip() for line in f if line.strip()}


def split_of() -> dict:
    s = C.split_dates()
    return {d: name for name, ds in s.items() for d in ds}


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    splits = split_of()
    all_dates = sorted(splits)
    # ---- generator facts and segment table --------------------------------------------------------------------
    seg_rows, facts = [], {}
    sched = {}
    for freq in C.FREQS:
        for band in C.BANDS:
            sc = schedule(freq, band)
            sched[(freq, band)] = sc
            rows_audit = audit_rows(freq, band)
            by_seed = {}
            for date, row in rows_audit.items():
                for g in row["groups"]:
                    if g["dataset_id"] == C.dataset_id(freq, band):
                        by_seed[(date, g["sampling_seed"])] = g
            for seg in sc["segments"]:
                row = {"dataset_id": C.dataset_id(freq, band), "frequency": freq, "band": C.BAND_LABEL[band], "date": seg["date"],
                       "split": splits.get(seg["date"]), "weekday": C.WEEKDAY_NAMES[C.weekday_of(seg["date"])],
                       "segment_index": seg["segment_index"], "start_s": seg["start_s"], "end_s": seg["end_s"],
                       "u": seg["u"], "target_p": seg["p"]}
                for seed in C.SAMPLING_SEEDS:
                    g = by_seed.get((seg["date"], seed))
                    s_ = g["segments"][seg["segment_index"]] if g else None
                    row[f"eligible_seed{seed}"] = s_["eligible_count"] if s_ else None
                    row[f"selected_seed{seed}"] = s_["selected_count"] if s_ else None
                    row[f"realized_seed{seed}"] = s_["realized_ratio"] if s_ else None
                seg_rows.append(row)
        facts[freq] = {"segment_seconds": sc["segment_seconds"], "mode": sc["mode"], "schedule_seed": sc["schedule_seed"],
                       "algorithm_version": sc["algorithm_version"],
                       "u_identical_across_bands": all(
                           abs(a["u"] - b["u"]) < 1e-15 for a, b in zip(sched[(freq, "p5_p15")]["segments"], sched[(freq, "p5_p35")]["segments"])),
                       "p_mapping": sc["p_mapping"]}
    C.write_csv(TABLES / "schedule_segments.csv", seg_rows)

    # ---- nesting of the sampled vehicle sets ------------------------------------------------------------------
    nest = []
    for freq in C.FREQS:
        for date in all_dates:
            for seed in C.SAMPLING_SEEDS:
                if splits[date] == "train" and seed != 42:
                    continue
                a, b = vehicle_ids(freq, "p5_p15", seed, date), vehicle_ids(freq, "p5_p35", seed, date)
                nest.append({"frequency": freq, "split": splits[date], "date": date, "sampling_seed": seed, "narrow_vehicles": len(a),
                             "wide_vehicles": len(b), "narrow_subset_of_wide": a <= b, "overlap": len(a & b),
                             "wide_extra": len(b - a), "narrow_only": len(a - b)})
    C.write_csv(TABLES / "nesting_check.csv", nest)
    summary_nest = {}
    for freq in C.FREQS:
        rows = [r for r in nest if r["frequency"] == freq]
        summary_nest[freq] = {"checked": len(rows), "subset_all": all(r["narrow_subset_of_wide"] for r in rows),
                              "narrow_only_total": sum(r["narrow_only"] for r in rows)}
    facts["nesting"] = summary_nest
    facts["entity_and_clock"] = (
        "Vehicles (eligible = tripinfo rows with a real departure in [0, 86400) s) are the sampled entities. A vehicle is kept or "
        "dropped once, by the schedule segment that contains its departure time (SUMO clock, seconds from 00:00, left-closed). "
        "Within a segment the kept vehicles are the prefix floor(n_eligible * p) of the date's seeded permutation "
        "(daily_seed(date, sampling_seed)). schedule_seed (42) fixes only the draws u = stable_unit(algorithm, schedule_seed, mode, date, segment); "
        "p = p_min + (p_max - p_min) * u, and u does not depend on p_min or p_max, so a date/segment has the same u in 5%-15% and 5%-35%. "
        "The five sampling seeds change only which vehicles fall in the prefix, never the schedule; hence one independent schedule per date. "
        "A kept vehicle is observed along its whole trip, so a trip that starts in one segment and ends in another carries its departure "
        "segment's p into the later edge-time bins (effective lag = trip duration). In day mode there is a single segment per date."
    )
    facts["day_mode_relation"] = "p_wide = 0.05 + 0.30 u and p_narrow = 0.05 + 0.10 u for the same date, so p_wide - 0.05 = 3 (p_narrow - 0.05)."
    C.write_json(TABLES / "generator_facts.json", facts)

    # ---- realised p from the window files ---------------------------------------------------------------------
    date_rows, hour_rows = [], []
    curves = {}
    for freq in C.FREQS:
        for band in C.BANDS:
            sc = sched[(freq, band)]
            seg_by_date = {}
            for seg in sc["segments"]:
                seg_by_date.setdefault(seg["date"], []).append(seg)
            audit = audit_rows(freq, band)
            for date in all_dates:
                split = splits[date]
                seeds = (42,) if split == "train" else C.SAMPLING_SEEDS
                segs = seg_by_date[date]
                for seed in seeds:
                    path = C.window_root(freq, band, seed) / band / split / date / "all.npz"
                    with np.load(path) as z:
                        truth = np.asarray(z["y_raw"], dtype=np.float64)[:, 0, :, 0]
                        obs = np.asarray(z["x_raw"][:, -1, :, 0], dtype=np.float64)
                        slot = np.asarray(z["target_slot"], dtype=np.int64)
                    hour = slot // 12
                    nz = truth > 0
                    g = next(x for x in audit[date]["groups"] if x["dataset_id"] == C.dataset_id(freq, band) and x["sampling_seed"] == seed)
                    elig = sum(s["eligible_count"] for s in g["segments"])
                    selected = sum(s["selected_count"] for s in g["segments"])
                    target = [s["p"] for s in segs]
                    date_rows.append({
                        "dataset_id": C.dataset_id(freq, band), "frequency": freq, "band": C.BAND_LABEL[band], "split": split,
                        "date": date, "weekday": C.WEEKDAY_NAMES[C.weekday_of(date)], "sampling_seed": seed,
                        "segments": len(segs), "target_p_mean_over_segments": float(np.mean(target)),
                        "target_p_min": float(np.min(target)), "target_p_max": float(np.max(target)),
                        "target_p_day_mode": segs[0]["p"] if len(segs) == 1 else None,
                        "eligible_vehicles": elig, "selected_vehicles": selected, "vehicle_p_realised": selected / elig,
                        "flow_weighted_observed_ratio": float(obs.sum() / truth.sum()) if truth.sum() > 0 else None,
                        "full_inflow_sum": float(truth.sum()), "observed_inflow_sum": float(obs.sum()),
                        "windows": int(truth.shape[0]), "cells_true_positive": int(nz.sum()),
                        "zero_observation_rate_of_flowing_cells": float(((truth > 0) & (obs <= 0)).sum() / max(int(nz.sum()), 1)),
                        "cells_obs_positive_true_zero": int(((truth <= 0) & (obs > 0)).sum()),
                    })
                    for h in range(24):
                        m = hour == h
                        if not m.any():
                            continue
                        t_h, o_h = truth[m], obs[m]
                        tp = [s["p"] for s in segs if s["start_s"] <= h * 3600 + 1800 < s["end_s"]]
                        hour_rows.append({
                            "dataset_id": C.dataset_id(freq, band), "frequency": freq, "band": C.BAND_LABEL[band], "split": split,
                            "date": date, "sampling_seed": seed, "hour": h, "windows": int(m.sum()),
                            "target_p_at_half_hour": tp[0] if tp else None,
                            "flow_weighted_observed_ratio": float(o_h.sum() / t_h.sum()) if t_h.sum() > 0 else None,
                            "full_inflow_sum": float(t_h.sum()), "observed_inflow_sum": float(o_h.sum()),
                            "zero_observation_rate": float(((t_h > 0) & (o_h <= 0)).sum() / max(int((t_h > 0).sum()), 1))})
                    if seed == 42 and band == "p5_p15" and freq == "day":
                        curve = np.full(288, np.nan)
                        curve[slot] = truth.sum(1)
                        curves[date] = curve
    C.write_csv(TABLES / "actual_p_by_date_seed.csv", date_rows)
    C.write_csv(TABLES / "actual_p_by_hour.csv", hour_rows)
    np.savez(TABLES / "full_flow_curves.npz", dates=np.array(sorted(curves)), curves=np.stack([curves[d] for d in sorted(curves)]))

    # ---- weekday support (day mode: one p per date) ------------------------------------------------------------
    day_p = {band: {s["date"]: s["p"] for s in sched[("day", band)]["segments"]} for band in C.BANDS}
    u = {s["date"]: s["u"] for s in sched[("day", "p5_p15")]["segments"]}
    support = []
    train = [d for d in all_dates if splits[d] == "train"]
    for wd in range(7):
        t_dates = [d for d in train if C.weekday_of(d) == wd]
        for split in ("train", "validation", "test"):
            for d in [x for x in all_dates if splits[x] == split and C.weekday_of(x) == wd]:
                row = {"weekday": C.WEEKDAY_NAMES[wd], "split": split, "date": d, "train_dates_of_weekday": " ".join(t_dates),
                       "n_train_dates_of_weekday": len(t_dates), "u": u[d]}
                for band in C.BANDS:
                    tp = [day_p[band][x] for x in t_dates]
                    row[f"p_{band}"] = day_p[band][d]
                    row[f"train_p_min_{band}"] = min(tp)
                    row[f"train_p_max_{band}"] = max(tp)
                    row[f"train_p_mean_{band}"] = float(np.mean(tp))
                    row[f"inside_weekday_train_range_{band}"] = (min(tp) <= day_p[band][d] <= max(tp)) if split != "train" else None
                    allp = [day_p[band][x] for x in train]
                    row[f"inside_all_train_range_{band}"] = min(allp) <= day_p[band][d] <= max(allp)
                support.append(row)
    C.write_csv(TABLES / "weekday_support.csv", support)

    # ---- permutation test on weekday vs p over the 20 train dates ---------------------------------------------
    rng = np.random.default_rng(20261206)
    conf = []
    wd_train = np.array([C.weekday_of(d) for d in train])
    for band in C.BANDS:
        p = np.array([day_p[band][d] for d in train])
        total = ((p - p.mean()) ** 2).sum()

        def between(labels):
            return sum(((labels == k).sum() * (p[labels == k].mean() - p.mean()) ** 2) for k in range(7) if (labels == k).any())

        obs_b = between(wd_train)
        null = np.array([between(rng.permutation(wd_train)) for _ in range(20000)])
        wk = np.array([w >= 5 for w in wd_train])
        obs_w = between(wk.astype(int))
        null_w = np.array([between(rng.permutation(wk.astype(int))) for _ in range(20000)])
        conf.append({"band": C.BAND_LABEL[band], "train_dates": len(train), "p_mean": float(p.mean()), "p_std": float(p.std(ddof=1)),
                     "between_weekday_share_of_p_variance": float(obs_b / total),
                     "null_mean_share": float(null.mean() / total), "permutation_p_value": float((null >= obs_b).mean()),
                     "weekend_minus_weekday_mean_p": float(p[wk].mean() - p[~wk].mean()),
                     "weekend_share_of_p_variance": float(obs_w / total), "weekend_perm_p_value": float((null_w >= obs_w).mean()),
                     "weekday_mean_p": " ".join(f"{C.WEEKDAY_NAMES[k]}:{p[wd_train == k].mean():.4f}" for k in range(7)),
                     "max_minus_min_weekday_mean_p": float(max(p[wd_train == k].mean() for k in range(7)) - min(p[wd_train == k].mean() for k in range(7)))})
    C.write_csv(TABLES / "weekday_confounding.csv", conf)

    # ---- leave-one-train-date-out descriptive baselines --------------------------------------------------------
    dates_c = [d for d in sorted(curves) if splits[d] == "train"]
    mat = np.stack([curves[d] for d in dates_c])  # [20, 288]
    valid = ~np.isnan(mat[0])
    mat = mat[:, valid]
    loo = []
    for i, d in enumerate(dates_c):
        wd = C.weekday_of(d)
        others = [j for j in range(len(dates_c)) if j != i]
        same = [j for j in others if C.weekday_of(dates_c[j]) == wd]
        cls = [j for j in others if (C.weekday_of(dates_c[j]) >= 5) == (wd >= 5)]
        true = mat[i]
        row = {"date": d, "weekday": C.WEEKDAY_NAMES[wd], "n_same_weekday_others": len(same), "n_same_class_others": len(cls),
               "daily_full_inflow_total": float(true.sum()), "peak_slot": int(np.flatnonzero(valid)[int(np.argmax(true))]),
               "morning_peak_share_07_09": float(mat[i, [k for k, s in enumerate(np.flatnonzero(valid)) if 84 <= s < 108]].sum() / true.sum()),
               "evening_peak_share_17_19": float(mat[i, [k for k, s in enumerate(np.flatnonzero(valid)) if 204 <= s < 228]].sum() / true.sum())}
        for name, idx in (("all_days", others), ("same_weekday", same), ("weekday_vs_weekend", cls)):
            pred = mat[idx].mean(0)
            row[f"curve_wape_{name}"] = float(np.abs(pred - true).sum() / true.sum())
            row[f"curve_total_ratio_{name}"] = float(pred.sum() / true.sum())
        for band in C.BANDS:
            for name, idx in (("all_days", others), ("same_weekday", same), ("weekday_vs_weekend", cls)):
                row[f"p_pred_{name}_{band}"] = float(np.mean([day_p[band][dates_c[j]] for j in idx]))
            row[f"p_true_{band}"] = day_p[band][d]
        loo.append(row)
    summary = {"date": "ALL (mean)", "weekday": ""}
    for key in loo[0]:
        if key.startswith("curve_wape"):
            summary[key] = float(np.mean([r[key] for r in loo]))
    for band in C.BANDS:
        for name in ("all_days", "same_weekday", "weekday_vs_weekend"):
            summary[f"p_abs_err_{name}_{band}"] = float(np.mean([abs(r[f"p_pred_{name}_{band}"] - r[f"p_true_{band}"]) for r in loo]))
    loo.append(summary)
    C.write_csv(TABLES / "loo_weekday_baseline.csv", loo)
    print("[sampling] done", flush=True)


if __name__ == "__main__":
    main()
