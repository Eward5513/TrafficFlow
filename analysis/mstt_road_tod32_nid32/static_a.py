"""Static decomposition of the Group A RoadTOD32 table (CPU only, no data windows except train inflow for road quantiles).

E[s, n, :] is decomposed with the equal-weight two-way ANOVA
  M = mean_{s,n} E,  R[n] = mean_s E - M,  T[s] = mean_n E - M,  I[n, s] = E - M - R[n] - T[s]
for E0 (initial table), E (validation-inflow-best checkpoint) and E - E0. Energies are squared Frobenius norms:
  total      = ||X||^2 = S N ||M||^2 + S ||R||^2 + N ||T||^2 + ||I||^2     (cross terms vanish exactly)
  centered   = total - S N ||M||^2, and the road / slot / interaction shares are taken over the centered energy.
Effective rank is exp(-sum p_i log p_i) with p_i = sigma_i^2 / sum sigma^2 of the stated matrix; rank90 is the smallest
number of singular values holding 90% of the energy. Curve smoothness: for road n the mean L2 distance between the rows of
slots s and s+1 (s = 0..286, no wrap) is compared with the same quantity after fixed-seed slot shuffles (P = 100 shuffles).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from analysis.mstt_road_tod32_nid32 import common as C

SHUFFLES = 100
SHUFFLE_SEED = 42
QUANTILES = (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98)


def anova(x):
    x = x.double()
    mean = x.mean(dim=(0, 1))
    road = x.mean(dim=0) - mean
    slot = x.mean(dim=1) - mean
    inter = x - mean - road[None] - slot[:, None]
    return mean, road, slot, inter


def energies(x, mean, road, slot, inter) -> dict:
    s, n = x.shape[0], x.shape[1]
    total = float(x.double().pow(2).sum())
    parts = {"mean": s * n * float(mean.pow(2).sum()), "road": s * float(road.pow(2).sum()),
             "slot": n * float(slot.pow(2).sum()), "interaction": float(inter.pow(2).sum())}
    centered = parts["road"] + parts["slot"] + parts["interaction"]
    reconstructed = mean + road[None] + slot[:, None] + inter
    return {
        "total_energy": total, "energy": parts,
        "share_of_total": {key: value / total if total else float("nan") for key, value in parts.items()},
        "centered_energy": centered,
        "share_of_centered": {key: parts[key] / centered if centered else float("nan") for key in ("road", "slot", "interaction")},
        "reconstruction_max_abs_error": float((reconstructed - x.double()).abs().max()),
        "reconstruction_relative_frobenius": float((reconstructed - x.double()).norm() / max(float(x.double().norm()), 1e-30)),
        "rms": float((total / x.numel()) ** 0.5),
    }


def spectrum(matrix, top=(1, 2, 4, 8, 16, 32)) -> dict:
    import torch

    values = torch.linalg.svdvals(matrix.float()).double()
    energy = values.pow(2)
    total = float(energy.sum())
    if total <= 0:
        return {"effective_rank": 0.0, "rank90": 0, "rank99": 0, "top_shares": {}, "shape": list(matrix.shape)}
    p = energy / total
    cumulative = torch.cumsum(p, 0)
    return {
        "shape": list(matrix.shape), "effective_rank": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())),
        "rank90": int((cumulative < 0.90).sum() + 1), "rank99": int((cumulative < 0.99).sum() + 1),
        "top_shares": {str(k): float(cumulative[min(k, len(p)) - 1]) for k in top},
        "singular_values_head": values[:32].tolist(),
    }


def spectra(x, road, slot, inter) -> dict:
    s, n, w = x.shape
    centered = x.double() - x.double().mean(dim=(0, 1))
    return {
        "road_curve_matrix[N, S*W] (centered)": spectrum(centered.permute(1, 0, 2).reshape(n, s * w)),
        "slot_matrix[S, N*W] (centered)": spectrum(centered.reshape(s, n * w)),
        "road_component R [N, W]": spectrum(road),
        "slot_component T [S, W]": spectrum(slot),
        "interaction[N, S*W]": spectrum(inter.permute(1, 0, 2).reshape(n, s * w)),
        "interaction[S, N*W]": spectrum(inter.reshape(s, n * w)),
    }


def adjacent_distance(curves):
    """Mean adjacent-slot L2 distance of every road curve [N, S, W]."""
    return (curves[:, 1:] - curves[:, :-1]).norm(dim=-1).mean(dim=1)


def smoothness(x, roads: np.ndarray) -> dict:
    """Observed adjacent distance of each road versus fixed-seed slot shuffles (one table X [S, N, W])."""
    import torch

    curves = x.double().permute(1, 0, 2).contiguous()  # [N, S, W]
    observed = adjacent_distance(curves)
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = torch.zeros(curves.shape[0], SHUFFLES, dtype=torch.float64)
    for index in range(SHUFFLES):
        perm = torch.as_tensor(rng.permutation(curves.shape[1]))
        shuffled[:, index] = adjacent_distance(curves[:, perm])
    mean_shuffled = shuffled.mean(dim=1)
    ratio = observed / mean_shuffled.clamp_min(1e-30)
    # p: fraction of shuffles whose distance is not larger than the observed one (small = smoother than chance)
    p_smooth = (shuffled <= observed[:, None]).double().mean(dim=1)
    out = {"observed_mean": observed, "shuffled_mean": mean_shuffled, "ratio": ratio, "p_smooth": p_smooth}
    return {key: value.numpy() for key, value in out.items()}


def smooth_summary(result: dict, tercile: np.ndarray, quantile_roads: dict[str, int], node_ids: list[str]) -> dict:
    ratio = result["ratio"]
    summary = {
        "all_roads": {"median_ratio": float(np.median(ratio)), "mean_ratio": float(ratio.mean()),
                      "share_roads_ratio_below_0.9": float((ratio < 0.9).mean()),
                      "median_observed": float(np.median(result["observed_mean"])),
                      "median_shuffled": float(np.median(result["shuffled_mean"])),
                      "median_p_smooth": float(np.median(result["p_smooth"]))},
        "by_flow_tercile": {},
        "selected_roads": {},
    }
    for index, name in enumerate(("low", "mid", "high")):
        mask = tercile == index
        summary["by_flow_tercile"][name] = {
            "roads": int(mask.sum()), "median_ratio": float(np.median(ratio[mask])),
            "median_observed": float(np.median(result["observed_mean"][mask])),
            "median_shuffled": float(np.median(result["shuffled_mean"][mask]))}
    for label, road in quantile_roads.items():
        summary["selected_roads"][label] = {
            "node_index": int(road), "edge_id": node_ids[road], "observed": float(result["observed_mean"][road]),
            "shuffled_mean": float(result["shuffled_mean"][road]), "ratio": float(ratio[road]),
            "p_smooth": float(result["p_smooth"][road])}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    C.torch_threads()
    import torch

    started = time.time()
    run_dir = C.group_run(args.frequency, "A")
    e, epoch = C.load_table(run_dir, "A")
    e0, init_source = C.load_init(run_dir, "A")
    if tuple(e.shape) != (C.SLOTS, C.ROADS, C.WIDTH) or e0.shape != e.shape:
        raise SystemExit(f"unexpected table shape {tuple(e.shape)} / {tuple(e0.shape)}")
    delta = e - e0
    mean_inflow, share = C.road_train_stats(args.frequency)
    tercile = C.rank_buckets(mean_inflow, 3)
    order = np.argsort(mean_inflow, kind="mergesort")
    quantile_roads = {f"q{int(q * 100):02d}": int(order[int(round(q * (C.ROADS - 1)))]) for q in QUANTILES}
    ids = C.node_ids()
    payload: dict = {
        "frequency": args.frequency, "run_dir": run_dir.as_posix(), "best_epoch_no": epoch + 1 if epoch >= 0 else None,
        "checkpoint_sha256": C.sha256_file(C.checkpoint_path(run_dir)), "init_source": init_source,
        "table_sha256": {"E": C.array_sha256(e.numpy()), "E0": C.array_sha256(e0.numpy())},
        "definition": __doc__, "quantile_roads": {k: {"node_index": v, "edge_id": ids[v], "train_mean_inflow": float(mean_inflow[v])}
                                                  for k, v in quantile_roads.items()},
        "tables": {},
    }
    arrays: dict[str, np.ndarray] = {}
    for name, table in (("E0", e0), ("E", e), ("E_minus_E0", delta)):
        mean, road, slot, inter = anova(table)
        block = {"energies": energies(table, mean, road, slot, inter), "spectra": spectra(table, road, slot, inter),
                 "road_component_row_norm": {"mean": float(road.norm(dim=1).mean()), "median": float(road.norm(dim=1).median()),
                                             "max": float(road.norm(dim=1).max())},
                 "slot_component_row_norm": {"mean": float(slot.norm(dim=1).mean()), "max": float(slot.norm(dim=1).max())},
                 "mean_component_norm": float(mean.norm())}
        smooth = smoothness(table, np.arange(C.ROADS))
        block["adjacent_slot_distance"] = smooth_summary(smooth, tercile, quantile_roads, ids)
        # the interaction curve alone: a smooth road-specific time profile survives here, a road-independent one does not
        smooth_i = smoothness(inter.float(), np.arange(C.ROADS))
        block["interaction_adjacent_slot_distance"] = smooth_summary(smooth_i, tercile, quantile_roads, ids)
        payload["tables"][name] = block
        arrays[f"{name}.M"], arrays[f"{name}.R"], arrays[f"{name}.T"] = (item.float().numpy() for item in (mean, road, slot))
        arrays[f"{name}.smooth_ratio"] = smooth["ratio"]
        arrays[f"{name}.smooth_observed"] = smooth["observed_mean"]
        arrays[f"{name}.smooth_shuffled"] = smooth["shuffled_mean"]
        arrays[f"{name}.smooth_p"] = smooth["p_smooth"]
        if name != "E0":
            arrays[f"{name}.I"] = inter.float().numpy()
        print(f"[static-a] {args.frequency} {name}: interaction share of centered energy "
              f"{block['energies']['share_of_centered']['interaction']:.4f}", flush=True)
    de, ee = payload["tables"]["E_minus_E0"]["energies"], payload["tables"]["E"]["energies"]
    payload["relative_displacement_norm"] = float(delta.norm() / e0.norm())
    payload["road_flow_tercile"] = tercile.tolist()
    payload["train_mean_inflow"] = mean_inflow.tolist()
    out = Path(args.out_root) / "static_a" / args.frequency
    C.write_npz(out / "components.npz", **arrays)
    C.write_json(out / "anova.json", payload)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, seconds=time.time() - started,
                   checkpoint_sha256=payload["checkpoint_sha256"])
    print(f"[static-a] done {args.frequency} seconds={time.time() - started:.0f}", flush=True)


if __name__ == "__main__":
    main()
