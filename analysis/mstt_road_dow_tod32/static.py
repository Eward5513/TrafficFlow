"""Static geometry of the learned week-slot table: three-way vector ANOVA, spectra, block statistics.

Grid axes are (day of week d, time of day t, road r) with an equal weight per cell. The table ``X`` has shape
``[7, 288, N, 32]``. For every width coordinate:

    mu   = mean over all cells
    a_r  = mean_{d,t} X - mu                         road main effect
    b_d  = mean_{t,r} X - mu                         day-of-week main effect
    c_t  = mean_{d,r} X - mu                         time-of-day main effect
    ab   = mean_t X - mu - a - b                     road x day-of-week
    ac   = mean_d X - mu - a - c                     road x time-of-day
    bc   = mean_r X - mu - b - c                     day-of-week x time-of-day
    r3   = X - (mu + a + b + c + ab + ac + bc)       pure third order remainder

The seven centered terms are orthogonal on the full grid, so their summed squared norms equal ``sum ||X - mu||^2``;
the report states the closing gap. Run on the initial table E0, the selected table E and the displacement E - E0.
"""

from __future__ import annotations

import argparse
import csv
import math

import numpy as np

from analysis.mstt_road_dow_tod32 import common as C

TERMS = ("road", "dow", "tod", "road_dow", "road_tod", "dow_tod", "third_order")


def anova(x):
    """Return the low-order components (float64 torch) and per-term energies for ``x`` [7, 288, N, 32]."""
    import torch

    x = x.double()
    d, t, n, w = x.shape
    mu = x.mean(dim=(0, 1, 2))
    a = x.mean(dim=(0, 1)) - mu
    b = x.mean(dim=(1, 2)) - mu
    c = x.mean(dim=(0, 2)) - mu
    ab = x.mean(dim=1) - mu - a[None] - b[:, None]
    ac = x.mean(dim=0) - mu - a[None] - c[:, None]
    bc = x.mean(dim=2) - mu - b[:, None] - c[None]
    low = (mu + a[None, None] + b[:, None, None] + c[None, :, None] + ab[:, None] + ac[None] + bc[:, :, None])
    third = x - low
    cells = d * t * n
    energy = {
        "road": d * t * float(a.pow(2).sum()),
        "dow": t * n * float(b.pow(2).sum()),
        "tod": d * n * float(c.pow(2).sum()),
        "road_dow": t * float(ab.pow(2).sum()),
        "road_tod": d * float(ac.pow(2).sum()),
        "dow_tod": n * float(bc.pow(2).sum()),
        "third_order": float(third.pow(2).sum()),
    }
    total_centered = float((x - mu).pow(2).sum())
    parts = {"mu": mu, "road": a, "dow": b, "tod": c, "road_dow": ab, "road_tod": ac, "dow_tod": bc}
    return parts, third, energy, total_centered, {
        "cells": cells, "mu_energy": cells * float(mu.pow(2).sum()),
        "uncentered": float(x.pow(2).sum()),
    }


def term_covariances(parts, third):
    """32 x 32 covariance (per cell, equal weight) of each centered term."""
    import torch

    def cov(array, flat_axes):
        flat = array.reshape(-1, array.shape[-1]).double()
        return (flat.T @ flat) / flat.shape[0]

    result = {name: cov(parts[name], None) for name in ("road", "dow", "tod", "road_dow", "road_tod", "dow_tod")}
    flat = third.reshape(-1, third.shape[-1])
    gram = torch.zeros(flat.shape[1], flat.shape[1], dtype=torch.float64)
    for start in range(0, flat.shape[0], 1 << 20):
        block = flat[start:start + (1 << 20)]
        gram += block.T @ block
    result["third_order"] = gram / flat.shape[0]
    return result


def spectrum(matrix) -> dict:
    values = np.clip(np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64))[::-1], 0.0, None)
    total = float(values.sum())
    if total <= 0:
        return {"total_variance": 0.0, "effective_rank": 0.0, "eigenvalues": values.tolist()}
    share = values / total
    entropy = -float((share[share > 0] * np.log(share[share > 0])).sum())
    cumulative = np.cumsum(share)
    return {
        "total_variance": total, "effective_rank": math.exp(entropy),
        "top1_share": float(share[0]), "dims_for_90pct": int(np.searchsorted(cumulative, 0.90) + 1),
        "dims_for_95pct": int(np.searchsorted(cumulative, 0.95) + 1), "eigenvalues": values.tolist(),
    }


def summarize(name: str, table):
    parts, third, energy, total, extra = anova(C.grid(table))
    covs = term_covariances(parts, third)
    full = sum(covs.values())
    low = sum(covs[key] for key in covs if key != "third_order")
    gap = abs(sum(energy.values()) - total) / max(total, 1e-30)
    payload = {
        "table": name,
        "centered_energy_total": total,
        "energy": energy,
        "energy_share": {key: value / total for key, value in energy.items()},
        "orthogonal_energy_closing_relative_gap": gap,
        "grand_mean_energy": extra["mu_energy"],
        "uncentered_energy": extra["uncentered"],
        "uncentered_reconciliation_relative_gap": abs(extra["uncentered"] - extra["mu_energy"] - total) / max(extra["uncentered"], 1e-30),
        "reconstruction_max_abs_error": float(
            (C.grid(table).double() - (third + (parts["mu"] + parts["road"][None, None] + parts["dow"][:, None, None]
             + parts["tod"][None, :, None] + parts["road_dow"][:, None] + parts["road_tod"][None] + parts["dow_tod"][:, :, None]))).abs().max()
        ),
        "spectrum_full_centered": spectrum(full),
        "spectrum_low_order": spectrum(low),
        "spectrum_third_order": spectrum(covs["third_order"]),
        "spectrum_by_term": {key: spectrum(value) for key, value in covs.items()},
        "element_rms": float(table.double().pow(2).mean().sqrt()),
    }
    return payload, parts


def block_rows(freq: str, e0, e, support) -> list[dict]:
    """Norm, displacement ratio, outlier cells and support by weekday and hour block."""
    import torch

    delta = e - e0
    n0 = e0.pow(2).sum(-1).sqrt()  # [2016, N]
    n1 = e.pow(2).sum(-1).sqrt()
    nd = delta.pow(2).sum(-1).sqrt()
    hist = torch.as_tensor(support["history_hits"]).double()
    dates = torch.as_tensor(support["history_dates"]).double()
    median = float(nd.median())
    mad = float((nd - median).abs().median()) + 1e-12
    outlier = nd > median + 6 * 1.4826 * mad
    rows = []
    for d in range(7):
        for h in range(24):
            sl = slice(d * 288 + h * 12, d * 288 + (h + 1) * 12)
            rows.append({
                "frequency": freq, "dow": d, "hour": h,
                "init_row_norm_mean": float(n0[sl].mean()), "best_row_norm_mean": float(n1[sl].mean()),
                "displacement_row_norm_mean": float(nd[sl].mean()),
                "displacement_over_init": float(nd[sl].mean() / n0[sl].mean()),
                "outlier_cell_fraction": float(outlier[sl].double().mean()),
                "history_hits_per_slot_mean": float(hist[sl].mean()),
                "independent_dates_per_slot_mean": float(dates[sl].mean()),
                "slots_without_train_history": int((hist[sl] == 0).sum()),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    C.torch_threads()
    out = C.Path(args.out_root) / "static" / args.frequency
    out.mkdir(parents=True, exist_ok=True)
    run = C.new_run(args.frequency)
    e, epoch = C.load_table(run)
    e0 = C.load_init(run)
    support = dict(np.load(run / "monitoring/road_dow_tod/support_counts.npz"))
    results = {}
    for name, table in (("init", e0), ("best", e), ("displacement", e - e0)):
        payload, parts = summarize(name, table)
        results[name] = payload
        if name == "best":
            np.savez(out / "components_best.npz", **{k: v.float().numpy() for k, v in parts.items()})
    results["best_epoch_index"] = epoch
    results["checkpoint_sha256"] = C.sha256_file(run / "best_checkpoint.pt")
    results["displacement_over_init_norm"] = float((e - e0).norm() / e0.norm())
    results["parameter_count"] = int(e.numel())
    C.write_json(out / "anova.json", results)
    rows = block_rows(args.frequency, e0, e, support)
    with (out / "block_stats.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, checkpoint_sha256=results["checkpoint_sha256"],
                   run_dir=run.as_posix())
    print(f"[static] {args.frequency} energy_share_best=" + str({k: round(v, 4) for k, v in results['best']['energy_share'].items()}), flush=True)


if __name__ == "__main__":
    main()
