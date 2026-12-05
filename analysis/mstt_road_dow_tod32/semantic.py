"""Which traffic regularities line up with the learned week-slot table (training-day labels only for fitting).

All statistics use the selected table E and the random initial table E0 as the null. Labels: the full-network inflow
of the training dates (``T[d, t, r]`` = mean over the independent training dates of weekday ``d`` at slot ``t``;
slots 0-10 of a day are never a target). Held-out checks use whole roads (five folds over roads) and, for new dates,
the four validation days. Support per cell is the number of independent dates (2-3 per weekday here).

Tests
  A  same-road adjacent 5-minute embedding distance versus a random same-road slot of the same weekday, with a lag curve.
  B  weekday-pair embedding distance versus weekday-pair flow-curve difference (Spearman over the 21 pairs) with an
     exact-style permutation null over weekday labels.
  C  within-road ridge probe  E - road mean  ->  normalised flow residual, road-held-out R2 against a calendar-only
     baseline, and the same probe on the validation days (new dates).
  D  weekday-versus-weekend flow difference per road versus the matching embedding difference, road-held-out R2.
"""

from __future__ import annotations

import argparse

import numpy as np

from analysis.mstt_road_dow_tod32 import common as C

NULL_PERMS = 2000
SEED = 20261206
RIDGE = 1.0
FIRST_TARGET_SLOT = 11
WEEKEND = (5, 6)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb) + 1e-30))


def adjacency(e, generator):
    """Mean adjacent-slot distance over the mean distance to a random slot of the same weekday and road."""
    import torch

    grid = C.grid(e)
    diff = (grid[:, 1:] - grid[:, :-1]).norm(dim=-1)  # [7, 287, N]
    adjacent = float(diff.mean())
    lags = {}
    for lag in (1, 2, 3, 6, 12, 36, 72, 144):
        lags[str(lag)] = float((grid[:, lag:] - grid[:, :-lag]).norm(dim=-1).mean())
    random_slot = torch.as_tensor(generator.integers(0, C.TOD, size=C.TOD), dtype=torch.long)
    shifted = grid[:, random_slot]
    random_distance = float((grid - shifted).norm(dim=-1).mean())
    return {"adjacent": adjacent, "random_slot": random_distance, "ratio": adjacent / random_distance, "lags": lags,
            "profile_by_tod": diff.mean(dim=(0, 2)).numpy()}


def weekday_distance(e, support_mask):
    import torch

    grid = C.grid(e)[:, FIRST_TARGET_SLOT:]
    matrix = np.zeros((7, 7))
    for i in range(7):
        for j in range(i + 1, 7):
            matrix[i, j] = matrix[j, i] = float((grid[i] - grid[j]).norm(dim=-1).mean())
    return matrix


def flow_difference(mean, count):
    road_mean = np.nanmean(mean[:, FIRST_TARGET_SLOT:], axis=(0, 1)) + 1.0
    matrix = np.zeros((7, 7))
    for i in range(7):
        for j in range(i + 1, 7):
            valid = (count[i] > 0) & (count[j] > 0)
            valid[:FIRST_TARGET_SLOT] = False
            if valid.any():
                matrix[i, j] = matrix[j, i] = float(np.nanmean(np.abs(mean[i][valid] - mean[j][valid]) / road_mean))
    return matrix


def pair_values(matrix):
    return np.array([matrix[i, j] for i in range(7) for j in range(i + 1, 7)])


def weekday_test(e, e0, flow, generator):
    target = pair_values(flow)
    out = {}
    for name, table in (("best", e), ("init", e0)):
        matrix = weekday_distance(table, None)
        observed = spearman(pair_values(matrix), target)
        null = []
        for _ in range(NULL_PERMS):
            perm = generator.permutation(7)
            null.append(spearman(pair_values(matrix[np.ix_(perm, perm)]), target))
        null = np.asarray(null)
        out[name] = {
            "spearman": observed, "null_mean": float(null.mean()), "null_p95": float(np.quantile(null, 0.95)),
            "p_value_one_sided": float((np.sum(null >= observed) + 1) / (NULL_PERMS + 1)),
            "distance_matrix": matrix.tolist(),
        }
    out["flow_difference_matrix"] = flow.tolist()
    return out


def ridge_fit(x, y, weight=RIDGE):
    xtx = x.T @ x + weight * np.eye(x.shape[1])
    return np.linalg.solve(xtx, x.T @ y)


def r2(y, pred):
    return float(1.0 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30))


def within_road_cells(e, mean, count):
    """Features E - road mean and normalised flow residual for every supported (d, t, r) cell."""
    grid = C.grid(e).numpy().astype(np.float64)
    centered = grid - grid.mean(axis=(0, 1), keepdims=True)
    road_mean = np.nanmean(mean[:, FIRST_TARGET_SLOT:], axis=(0, 1)) + 1.0
    flow = mean / road_mean[None, None] - 1.0
    flow = flow - np.nanmean(flow[:, FIRST_TARGET_SLOT:], axis=(0, 1), keepdims=True)
    valid = (count > 0)
    valid[:, :FIRST_TARGET_SLOT] = False
    return centered, flow, valid, road_mean


def road_folds(generator, folds=5):
    order = generator.permutation(C.ROADS)
    return [np.sort(order[i::folds]) for i in range(folds)]


def probe(e, mean, count, val_mean, val_count, generator):
    centered, flow, valid, _road_mean = within_road_cells(e, mean, count)
    vcentered, vflow, vvalid, _ = within_road_cells(e, val_mean, val_count)
    # validation residuals are expressed against the validation road mean, not against anything from training
    folds = road_folds(generator)
    result = {"folds": []}
    pooled = {"y": [], "p": [], "cal": [], "vy": [], "vp": [], "vcal": []}
    for held in folds:
        train = np.setdiff1d(np.arange(C.ROADS), held)
        mask_t = valid[:, :, None] & np.isin(np.arange(C.ROADS), train)[None, None]
        x = centered[mask_t]
        y = flow[mask_t]
        beta = ridge_fit(x, y)
        cal = np.where(valid, np.nanmean(np.where(mask_t, flow, np.nan), axis=2), np.nan)  # calendar main effect from train roads
        hold_mask = valid[:, :, None] & np.isin(np.arange(C.ROADS), held)[None, None]
        pooled["y"].append(flow[hold_mask])
        pooled["p"].append(centered[hold_mask] @ beta)
        pooled["cal"].append(np.broadcast_to(cal[:, :, None], flow.shape)[hold_mask])
        vhold = vvalid[:, :, None] & np.isin(np.arange(C.ROADS), held)[None, None]
        pooled["vy"].append(vflow[vhold])
        pooled["vp"].append(vcentered[vhold] @ beta)
        pooled["vcal"].append(np.broadcast_to(np.where(np.isnan(cal), 0.0, cal)[:, :, None], vflow.shape)[vhold])
    y, p, cal = (np.concatenate(pooled[k]) for k in ("y", "p", "cal"))
    vy, vp, vcal = (np.concatenate(pooled[k]) for k in ("vy", "vp", "vcal"))
    cal = np.nan_to_num(cal)
    result.update({
        "heldout_roads_r2_probe": r2(y, p), "heldout_roads_r2_calendar_only": r2(y, cal),
        "heldout_roads_corr_probe": float(np.corrcoef(y, p)[0, 1]),
        "new_dates_r2_probe": r2(vy, vp), "new_dates_r2_calendar_only": r2(vy, vcal),
        "new_dates_corr_probe": float(np.corrcoef(vy, vp)[0, 1]),
        "cells_train_eval": int(y.size), "cells_new_dates_eval": int(vy.size),
    })
    return result


def weekend_probe(e, mean, count, val_mean, val_count, generator):
    def stat(table_mean, table_count):
        wd = [d for d in range(5) if (table_count[d] > 0).any()]
        we = [d for d in WEEKEND if (table_count[d] > 0).any()]
        if not wd or not we:
            return None
        road_mean = np.nanmean(table_mean[:, FIRST_TARGET_SLOT:], axis=(0, 1)) + 1.0
        sl = slice(FIRST_TARGET_SLOT, C.TOD)
        diff = np.nanmean(table_mean[wd][:, sl], axis=(0, 1)) - np.nanmean(table_mean[we][:, sl], axis=(0, 1))
        return diff / road_mean

    y = stat(mean, count)
    vy = stat(val_mean, val_count)
    grid = C.grid(e).numpy().astype(np.float64)
    feature = grid[:5, FIRST_TARGET_SLOT:].mean(axis=(0, 1)) - grid[5:, FIRST_TARGET_SLOT:].mean(axis=(0, 1))  # [N, 32]
    folds = road_folds(generator)
    preds = np.zeros(C.ROADS)
    for held in folds:
        train = np.setdiff1d(np.arange(C.ROADS), held)
        beta = ridge_fit(feature[train], y[train])
        preds[held] = feature[held] @ beta
    out = {"heldout_roads_r2": r2(y, preds), "heldout_roads_corr": float(np.corrcoef(y, preds)[0, 1])}
    if vy is not None:
        out["new_dates_r2_same_predictions"] = r2(vy, preds)
        out["new_dates_corr_same_predictions"] = float(np.corrcoef(vy, preds)[0, 1])
        out["new_dates_note"] = "validation Sat/Sun against Mon/Tue; training weekday/weekend gap used for fitting"
    return out


def curves(freq, e, e0, mean, count, out, ids):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    road_mean = np.nanmean(mean[:, FIRST_TARGET_SLOT:], axis=(0, 1))
    order = np.argsort(road_mean)
    positive = order[road_mean[order] > 0]
    picks = {"high": positive[int(0.95 * (len(positive) - 1))], "mid": positive[int(0.50 * (len(positive) - 1))],
             "low": positive[int(0.10 * (len(positive) - 1))]}
    grid = C.grid(e).numpy()
    figure, axes = plt.subplots(3, 3, figsize=(16, 9))
    manifest = {}
    for row, (name, road) in enumerate(picks.items()):
        centered = grid[:, :, road] - grid[:, :, road].reshape(-1, 32).mean(axis=0)
        u, s, vt = np.linalg.svd(centered.reshape(-1, 32), full_matrices=False)
        pc = (centered.reshape(-1, 32) @ vt[0]).reshape(7, C.TOD)
        axes[row, 0].imshow(np.where(count[:, :, None][..., 0] > 0, mean[:, :, road], np.nan), aspect="auto", cmap="viridis")
        axes[row, 0].set_title(f"{name}: edge {ids[road]} train mean inflow (dates/cell {int(count[:, FIRST_TARGET_SLOT:].min())}-{int(count.max())})", fontsize=8)
        axes[row, 1].imshow(pc, aspect="auto", cmap="coolwarm")
        axes[row, 1].set_title("embedding PC1 (within road)", fontsize=8)
        for d in range(7):
            axes[row, 2].plot(pc[d], lw=0.8, label=str(d))
        axes[row, 2].set_title("PC1 by weekday (0=Mon)", fontsize=8)
        manifest[name] = {"road_index": int(road), "edge_id": ids[road], "train_mean_inflow": float(road_mean[road]),
                          "dates_per_weekday": {str(d): int(count[d, FIRST_TARGET_SLOT]) for d in range(7)},
                          "pc1_explained": float(s[0] ** 2 / (s ** 2).sum())}
    figure.suptitle(f"{freq}: selected week-slot table, road examples", fontsize=10)
    figure.tight_layout()
    figure.savefig(out / "road_examples.png", dpi=110)
    plt.close(figure)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    C.torch_threads()
    out = C.Path(args.out_root) / "semantic" / args.frequency
    out.mkdir(parents=True, exist_ok=True)
    run = C.new_run(args.frequency)
    e, epoch = C.load_table(run)
    e0 = C.load_init(run)
    generator = np.random.default_rng(SEED)
    dates, weekday, inflow = C.split_truth(args.frequency, "train")
    mean, count = C.weekday_means(weekday, inflow)
    vdates, vweekday, vinflow = C.split_truth(args.frequency, "validation")
    vmean, vcount = C.weekday_means(vweekday, vinflow)
    flow = flow_difference(mean, count)
    result = {"frequency": args.frequency, "checkpoint_epoch_index": epoch, "train_dates": dates,
              "validation_dates": vdates, "null_perms": NULL_PERMS, "seed": SEED}
    result["adjacent_slots"] = {}
    for name, table in (("best", e), ("init", e0)):
        item = adjacency(table, np.random.default_rng(SEED))
        profile = item.pop("profile_by_tod")
        result["adjacent_slots"][name] = item
        if name == "best":
            np.save(out / "adjacent_profile_by_tod.npy", profile)
    result["weekday_pair_test"] = weekday_test(e, e0, flow, generator)
    result["within_road_probe"] = {
        "best": probe(e, mean, count, vmean, vcount, np.random.default_rng(SEED)),
        "init": probe(e0, mean, count, vmean, vcount, np.random.default_rng(SEED)),
    }
    result["weekend_probe"] = {
        "best": weekend_probe(e, mean, count, vmean, vcount, np.random.default_rng(SEED)),
        "init": weekend_probe(e0, mean, count, vmean, vcount, np.random.default_rng(SEED)),
    }
    ids = C.edge_ids()
    result["road_examples"] = curves(args.frequency, e, e0, mean, count, out, ids)
    support = dict(np.load(run / "monitoring/road_dow_tod/support_counts.npz"))
    result["support"] = {
        "independent_dates_per_weekday": {str(d): int((weekday == d).sum()) for d in range(7)},
        "independent_dates_per_weekday_validation": {str(d): int((vweekday == d).sum()) for d in range(7)},
        "test_weekdays_not_in_validation": [d for d in range(7) if (vweekday == d).sum() == 0],
    }
    grid = C.grid(e).numpy()
    road_norm = np.linalg.norm(grid - grid.mean(axis=(0, 1), keepdims=True), axis=-1).mean(axis=(0, 1))
    np.savez(out / "signature.npz", road_within_norm=road_norm.astype(np.float32),
             weekday_distance=np.asarray(result["weekday_pair_test"]["best"]["distance_matrix"]),
             adjacent_profile=np.load(out / "adjacent_profile_by_tod.npy"))
    rows = []
    for d in range(7):
        for h in range(24):
            sl = slice(d * 288 + h * 12, d * 288 + (h + 1) * 12)
            rows.append(f"{args.frequency},{d},{h},{support['history_hits'][sl].mean():.3f},{support['history_dates'][sl].mean():.3f},"
                        f"{support['target_dates'][sl].mean():.3f},{support['nonzero_inflow_share_by_slot'][sl].mean():.5f}")
    (out / "support_by_weekday_hour.csv").write_text(
        "frequency,dow,hour,history_hits_per_slot,history_dates_per_slot,target_dates_per_slot,nonzero_inflow_share\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    C.write_json(out / "semantic.json", result)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, run_dir=run.as_posix())
    best = result["within_road_probe"]["best"]
    print(f"[semantic] {args.frequency} adj_ratio={result['adjacent_slots']['best']['ratio']:.3f} "
          f"weekday_rho={result['weekday_pair_test']['best']['spearman']:.3f} probe_r2={best['heldout_roads_r2_probe']:.4f} "
          f"calendar_r2={best['heldout_roads_r2_calendar_only']:.4f}", flush=True)


if __name__ == "__main__":
    main()
