"""Do the 5-minute shape and the hourly mean repeat across dates, in the full label and in the partial input?

Full labels are checked across seeds, bands and frequencies and then counted once. Partial series stay separate.
An hour with fewer than 12 observed target slots is reported with its coverage and is never zero-filled.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_ad32_p5_p35_day_dow_audit import replay as OLD
from analysis.mstt_tod_hourly_cpu_audit import common as C

ROADS = 1406


def _file(freq, band, seed, split, date):
    return C.window_root(freq, band, seed) / band / split / date / "all.npz"


def _targets(freq, band, seed, split, date):
    with np.load(_file(freq, band, seed, split, date)) as z:
        slot = np.asarray(z["target_slot"], dtype=np.int64)
        full = np.asarray(z["y_raw"][:, 0, :, 0], dtype=np.float64)
        part = np.asarray(z["x_raw"][:, -1, :, 0], dtype=np.float64)
    return slot, full, part


def _grid(slot, values):
    """One row per slot. Duplicate target slots are averaged. Missing slots stay NaN."""
    out = np.full((288, values.shape[1]), np.nan)
    count = np.zeros(288)
    for s, row in zip(slot, values):
        if np.isnan(out[s, 0]):
            out[s] = row
            count[s] = 1
        else:
            out[s] += row
            count[s] += 1
    dup = count > 1
    out[dup] /= count[dup, None]
    return out, int(dup.sum())


def _rest_map():
    dates = {split: C.split_dates()[split] for split in ("train", "validation", "test")}
    rest = {}
    for split, rows in dates.items():
        for date in rows:
            rest[date] = C.calendar_row(date, split)["arranged_rest"]
    return dates, rest


def _load_full(freq, band, seed):
    dates, rest = _rest_map()
    grids, dups = {}, 0
    for split, rows in dates.items():
        for date in rows:
            slot, full, _part = _targets(freq, band, seed, split, date)
            grids[date], extra = _grid(slot, full)
            dups += extra
    return grids, dups, dates, rest


def _compare(reference, freq, band, seed):
    dates, _rest = _rest_map()
    worst = 0.0
    for split, rows in dates.items():
        for date in rows:
            slot, full, _part = _targets(freq, band, seed, split, date)
            other, _dup = _grid(slot, full)
            diff = np.nanmax(np.abs(other - reference[date]))
            worst = max(worst, float(diff))
    return worst


def _templates(grids, dates, rest):
    """Equal weight per training date. Returns slot mean [2,288,N], hour mean [2,24,N], slot counts [2,288]."""
    n = grids[dates[0]].shape[1]
    slot_sum = np.zeros((2, 288, n))
    slot_n = np.zeros((2, 288))
    for date in dates:
        label = rest[date]
        grid = grids[date]
        present = ~np.isnan(grid[:, 0])
        slot_sum[label, present] += grid[present]
        slot_n[label, present] += 1
    slot_mean = np.full_like(slot_sum, np.nan)
    ok = slot_n > 0
    slot_mean[ok] = slot_sum[ok] / slot_n[ok, None]
    hour = np.full((2, 24, n), np.nan)
    hour_slots = np.zeros((2, 24))
    for h in range(24):
        sl = slice(h * 12, h * 12 + 12)
        for label in (0, 1):
            mask = slot_n[label, sl] > 0
            hour_slots[label, h] = int(mask.sum())
            if mask.any():
                hour[label, h] = np.nanmean(slot_mean[label, sl][mask], axis=0)
    return slot_sum, slot_n, hour, hour_slots


def _predict(grid, label, slot_sum, slot_n, hour, hour_slots, drop=None):
    """Slot-mean and hour-mean predictions. ``drop`` removes one date already included in the sums."""
    n = grid.shape[1]
    slot_pred = np.full_like(grid, np.nan)
    hour_pred = np.full_like(grid, np.nan)
    for s in range(288):
        if np.isnan(grid[s, 0]):
            continue
        count = slot_n[label, s]
        total = slot_sum[label, s]
        if drop is not None and not np.isnan(drop[s, 0]):
            count -= 1
            total = total - drop[s]
        if count > 0:
            slot_pred[s] = total / count
        h = s // 12
        members = [t for t in range(h * 12, h * 12 + 12) if slot_n[label, t] - (0 if drop is None or np.isnan(drop[t, 0]) else 1) > 0]
        if members:
            acc = np.zeros(n)
            for t in members:
                c = slot_n[label, t] - (0 if drop is None or np.isnan(drop[t, 0]) else 1)
                acc += (slot_sum[label, t] - (0 if drop is None or np.isnan(drop[t, 0]) else drop[t])) / c
            hour_pred[s] = acc / len(members)
    return slot_pred, hour_pred


def _mae_rows(grid, slot_pred, hour_pred, deciles, date, split, protocol, daytype):
    present = ~np.isnan(grid[:, 0]) & ~np.isnan(slot_pred[:, 0]) & ~np.isnan(hour_pred[:, 0])
    rows = []
    if not present.any():
        return rows
    err_s = np.abs(slot_pred[present] - grid[present])
    err_h = np.abs(hour_pred[present] - grid[present])
    slots = np.flatnonzero(present)

    def pack(name, mask_slots, mask_roads):
        if mask_slots.sum() == 0 or mask_roads.sum() == 0:
            return None
        es = err_s[mask_slots][:, mask_roads]
        eh = err_h[mask_slots][:, mask_roads]
        cells = int(es.size)
        return {"split": split, "protocol": protocol, "date": date, "daytype": daytype, "stratum": name,
                "mae_slot": float(es.mean()), "mae_hour": float(eh.mean()),
                "delta_hour_minus_slot": float(eh.mean() - es.mean()), "cells": cells,
                "slots": int(mask_slots.sum()), "roads": int(mask_roads.sum())}

    all_roads = np.ones(grid.shape[1], dtype=bool)
    all_slots = np.ones(present.sum(), dtype=bool)
    rows.append(pack("all", all_slots, all_roads))
    for name, lo, hi in C.PERIODS:
        rows.append(pack(name, (slots >= lo) & (slots < hi), all_roads))
    rows.append(pack("off_peak", ~(((slots >= 84) & (slots < 108)) | ((slots >= 204) & (slots < 228))), all_roads))
    for k in range(10):
        rows.append(pack(f"decile_{k}", all_slots, deciles == k))
    return [r for r in rows if r]


def _residual(grid):
    out = np.full_like(grid, np.nan)
    coverage = np.zeros(24, dtype=int)
    for h in range(24):
        sl = slice(h * 12, h * 12 + 12)
        present = ~np.isnan(grid[sl, 0])
        coverage[h] = int(present.sum())
        if present.sum() < 2:
            continue
        center = np.nanmean(grid[sl][present], axis=0)
        block = grid[sl].copy()
        block[present] = block[present] - center
        out[sl] = block
    return out, coverage


def _corr_roads(a, b):
    """Correlation over the slot axis. ``a`` and ``b`` are [slots, roads] with NaN where undefined."""
    mask = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    if mask.sum() < 2:
        return np.full(a.shape[1], np.nan)
    x = a[mask] - np.nanmean(a[mask], axis=0)
    y = b[mask] - np.nanmean(b[mask], axis=0)
    dx = np.sqrt((x * x).sum(0))
    dy = np.sqrt((y * y).sum(0))
    valid = (dx > 0) & (dy > 0)
    corr = np.full(a.shape[1], np.nan)
    corr[valid] = (x[:, valid] * y[:, valid]).sum(0) / (dx[valid] * dy[valid])
    return corr


def _mixed_hours(freq, band):
    sched = C.read_json(C.DATASETS / C.dataset_id(freq, band) / "penetration_schedule.json")
    groups = {}
    for seg in sched["segments"]:
        for hour in range(seg["start_s"] // 3600, (seg["end_s"] - 1) // 3600 + 1):
            groups.setdefault((seg["date"], int(hour)), []).append(seg["p"])
    return {key: len({round(float(v), 6) for v in values}) > 1 for key, values in groups.items()}


def main() -> None:
    C.OUT.joinpath("tables").mkdir(parents=True, exist_ok=True)
    deciles, _mean = OLD.road_deciles("day", "p5_p15")
    grids, dups, dates, rest = _load_full("day", "p5_p15", 42)
    checks = [{"reference": "day p5_p15 seed 42", "duplicate_target_slots": dups,
               "compare": "day p5_p35 seed 42", "max_abs": _compare(grids, "day", "p5_p35", 42)},
              {"reference": "day p5_p15 seed 42", "duplicate_target_slots": dups,
               "compare": "day p5_p15 seed 46", "max_abs": _compare(grids, "day", "p5_p15", 46)},
              {"reference": "day p5_p15 seed 42", "duplicate_target_slots": dups,
               "compare": "30min p5_p15 seed 42", "max_abs": _compare(grids, "30min", "p5_p15", 42)}]
    C.write_csv(C.OUT / "tables" / "data_label_check.csv", checks)
    train = dates["train"]
    slot_sum, slot_n, _hour, _hour_slots = _templates(grids, train, rest)
    coverage = []
    for label, name in ((0, "work"), (1, "rest")):
        for h in range(24):
            sl = slice(h * 12, h * 12 + 12)
            coverage.append({"daytype": name, "hour": h, "train_slots_with_support": int((slot_n[label, sl] > 0).sum()),
                             "min_dates": int(slot_n[label, sl].min()) if (slot_n[label, sl] > 0).any() else 0,
                             "max_dates": int(slot_n[label, sl].max())})
    C.write_csv(C.OUT / "tables" / "data_hour_coverage.csv", coverage)
    template_rows, loo_rows = [], []
    for split, rows in dates.items():
        for date in rows:
            label = rest[date]
            drop = grids[date] if split == "train" else None
            if split == "train" and drop is not None and int((slot_n[label] > 1).sum()) == 0:
                continue
            slot_pred, hour_pred = _predict(grids[date], label, slot_sum, slot_n, None, None, drop=drop)
            protocol = "leave_one_train_date" if split == "train" else "frozen_train_template"
            daytype = "rest" if label else "work"
            part = _mae_rows(grids[date], slot_pred, hour_pred, deciles, date, split, protocol, daytype)
            template_rows.extend(part)
            overall = next(r for r in part if r["stratum"] == "all")
            loo_rows.append({"split": split, "date": date, "daytype": daytype, "protocol": protocol,
                             "delta_hour_minus_slot": overall["delta_hour_minus_slot"], "mae_slot": overall["mae_slot"],
                             "mae_hour": overall["mae_hour"], "cells": overall["cells"]})
    C.write_csv(C.OUT / "tables" / "data_template_mae.csv", template_rows)
    C.write_csv(C.OUT / "tables" / "data_template_by_date.csv", loo_rows)

    # Full residual: train template of the same day type versus each held-out date, per hour with >= 2 slots.
    resid = {}
    cover = {}
    for date, grid in grids.items():
        resid[date], cover[date] = _residual(grid)
    full_rows = []
    for split, rows in dates.items():
        for date in rows:
            label = rest[date]
            pool = [d for d in train if rest[d] == label and d != date]
            if len(pool) < 1:
                continue
            stacked = np.stack([resid[d] for d in pool])
            template = np.nanmean(stacked, axis=0)
            corrs = []
            amp_t, amp_d, hours = [], [], 0
            for h in range(24):
                if cover[date][h] < 2:
                    continue
                sl = slice(h * 12, h * 12 + 12)
                corr = _corr_roads(template[sl], resid[date][sl])
                corrs.append(corr)
                hours += 1
                amp_t.append(np.nanmean(np.abs(template[sl])))
                amp_d.append(np.nanmean(np.abs(resid[date][sl])))
            if not corrs:
                continue
            corr = np.nanmean(np.stack(corrs), axis=0)
            valid = ~np.isnan(corr)
            full_rows.append({"split": split, "date": date, "daytype": "rest" if label else "work",
                              "train_dates_in_template": len(pool), "hours": hours,
                              "mean_corr": float(np.nanmean(corr)), "median_corr": float(np.nanmedian(corr)),
                              "valid_roads": int(valid.sum()), "roads": int(corr.size),
                              "amp_template": float(np.nanmean(amp_t)), "amp_date": float(np.nanmean(amp_d))})
    C.write_csv(C.OUT / "tables" / "data_full_residual.csv", full_rows)

    partial_rows = []
    for freq in C.FREQS:
        for band in C.BANDS:
            mixed = _mixed_hours(freq, band)
            for split, rows in dates.items():
                bucket = {"single": [], "mixed": []}
                zero_num = zero_den = 0
                std_sum = std_cells = 0.0
                for date in rows:
                    obs_grids, res_grids = [], []
                    for seed in C.SAMPLING_SEEDS:
                        slot, _full, part = _targets(freq, band, seed, split, date)
                        grid, _dup = _grid(slot, part)
                        obs_grids.append(grid)
                        res_grids.append(_residual(grid)[0])
                    obs = np.stack(obs_grids)
                    res = np.stack(res_grids)
                    present = ~np.isnan(obs[0, :, 0])
                    zero_num += int(np.sum(obs[:, present] == 0))
                    zero_den += int(obs[:, present].size)
                    spread = np.nanstd(res[:, present], axis=0, ddof=1)
                    std_sum += float(np.nansum(spread))
                    std_cells += int(np.sum(~np.isnan(spread)))
                    for h in range(24):
                        if cover[date][h] < 2:
                            continue
                        sl = slice(h * 12, h * 12 + 12)
                        kind = "mixed" if mixed.get((date, h), False) else "single"
                        corr = np.nanmean(np.stack([_corr_roads(res_grids[s][sl], resid[date][sl]) for s in range(5)]), axis=0)
                        valid = ~np.isnan(corr)
                        if not valid.any():
                            continue
                        bucket[kind].append((float(np.nanmean(corr)), float(valid.mean()),
                                             float(np.nanmean(np.abs(resid[date][sl]))),
                                             float(np.nanmean(np.abs(np.nanmean(res[:, sl], axis=0))))))
                for kind, items in bucket.items():
                    partial_rows.append({
                        "frequency": freq, "band": C.BAND_LABEL[band], "split": split, "within_hour_p": kind,
                        "hours": len(items),
                        "mean_corr": float(np.mean([i[0] for i in items])) if items else None,
                        "valid_road_frac": float(np.mean([i[1] for i in items])) if items else None,
                        "amp_full": float(np.mean([i[2] for i in items])) if items else None,
                        "amp_partial": float(np.mean([i[3] for i in items])) if items else None,
                        "zero_rate": float(zero_num / zero_den) if zero_den else None,
                        "mean_partial_std_across_seeds": float(std_sum / std_cells) if std_cells else None,
                    })
    C.write_csv(C.OUT / "tables" / "data_partial_residual.csv", partial_rows)
    C.write_json(C.AUDIT_DATA / "profile_done.json", {"status": "complete", "code_version": C.CODE_VERSION})
    print("[profile] done", flush=True)


if __name__ == "__main__":
    main()
