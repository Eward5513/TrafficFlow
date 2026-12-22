"""Static look at the Group B independent NID32 table (CPU), plus the NID16 comparability check .

``spectra`` mode (per frequency): E0 / E / E - E0, all ``[1406, 32]``. Rows are centered by the column mean before the SVD.
  top-k share = sum of the first k squared singular values / sum of all (k = 8, 16, 24),
  effective rank = exp(-sum p_i log p_i), p_i = sigma_i^2 / sum sigma^2,   rank90 = smallest k with share >= 0.90.
Row norms are L2 norms of the raw rows; displacement rows are E - E0. Spearman correlations use the de-duplicated
train-date mean target inflow per road (one label per date and slot).

``compare`` mode (per frequency): can the gain of a wider NID be read from a finished run? Every finished MSTT run of
the same frequency whose road table is 16 wide is diffed against B over all scalar resolved-config fields (paths, ids and
timestamps ignored). A run is an *exact* NID16 control only when the diff is limited to the NID intervention itself
(``node_embedding_dim`` 16 vs 32 and the 32 zero tail replaced by equal padding). Otherwise the contrast is confounded and
the wider-NID effect is reported as not identified; no extra run is trained for it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from analysis.mstt_road_tod32_nid32 import common as C

TOP = (8, 16, 24)
IGNORED = ("path", "dir", "root", "time", "hash", "sha", "command", "device", "git", "run_id", "experiment_id", "stamp",
           "seconds", "version", "uuid", "pid", "host", "resume", "output")
ALLOWED_DIFF = {"node_embedding_dim", "fixed_zero_tail_dim", "embedding_dim", "identity_init_seed"}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denominator) if denominator else float("nan")


def percentiles(values: np.ndarray) -> dict:
    return {"mean": float(values.mean()), "p10": float(np.percentile(values, 10)), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "p99": float(np.percentile(values, 99)), "max": float(values.max())}


def svd_block(x: np.ndarray) -> tuple[dict, np.ndarray]:
    x = x.astype(np.float64)
    centered = x - x.mean(axis=0, keepdims=True)
    values = np.linalg.svd(centered, compute_uv=False)
    energy = values ** 2
    total = float(energy.sum())
    block = {"column_mean_norm": float(np.linalg.norm(x.mean(axis=0))), "centered_energy": total,
             "total_energy": float((x ** 2).sum()), "raw_row_norm": percentiles(np.linalg.norm(x, axis=1))}
    if total > 0:
        p = energy / total
        cumulative = np.cumsum(p)
        block.update({"effective_rank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())),
                      "rank90": int((cumulative < 0.90).sum() + 1), "rank99": int((cumulative < 0.99).sum() + 1),
                      "top_share": {str(k): float(cumulative[k - 1]) for k in TOP},
                      "rank16_residual_energy_share": float(1.0 - cumulative[15])})
    return block, values


def spectra(args) -> None:
    started = time.time()
    run_dir = C.group_run(args.frequency, "B")
    e, epoch = C.load_table(run_dir, "B")
    e0, source = C.load_init(run_dir, "B")
    if tuple(e.shape) != (C.ROADS, 32) or e0.shape != e.shape:
        raise SystemExit(f"unexpected NID32 table shape {tuple(e.shape)}")
    delta = (e - e0).numpy()
    e, e0 = e.numpy(), e0.numpy()
    mean_inflow, share = C.road_train_stats(args.frequency)
    tercile = C.rank_buckets(mean_inflow, 3)
    payload = {"frequency": args.frequency, "run_dir": run_dir.as_posix(), "best_epoch_no": epoch + 1 if epoch >= 0 else None,
               "checkpoint_sha256": C.sha256_file(C.checkpoint_path(run_dir)), "init_source": source,
               "table_sha256": {"E": C.array_sha256(e), "E0": C.array_sha256(e0)}, "definition": __doc__, "tables": {}}
    arrays = {}
    for name, table in (("E0", e0), ("E", e), ("E_minus_E0", delta)):
        block, values = svd_block(table)
        arrays[f"{name}.singular_values"] = values
        norms = np.linalg.norm(table, axis=1)
        arrays[f"{name}.row_norm"] = norms
        block["spearman_row_norm_vs_train_inflow"] = spearman(norms, mean_inflow)
        block["row_norm_by_flow_tercile"] = {label: float(norms[tercile == index].mean())
                                             for index, label in enumerate(("low", "mid", "high"))}
        payload["tables"][name] = block
    row_move = np.linalg.norm(delta, axis=1)
    payload["displacement"] = {
        "relative_to_init_norm": float(np.linalg.norm(delta) / np.linalg.norm(e0)),
        "row_norm": percentiles(row_move),
        "row_norm_relative_to_init_row": percentiles(row_move / np.maximum(np.linalg.norm(e0, axis=1), 1e-30)),
        "column_mean_shift_norm": float(np.linalg.norm(delta.mean(axis=0))),
        "column_mean_shift_energy_share": float(delta.shape[0] * (delta.mean(axis=0) ** 2).sum() / (delta ** 2).sum()),
        "by_flow_tercile": {label: percentiles(row_move[tercile == index]) | {"roads": int((tercile == index).sum())}
                            for index, label in enumerate(("low", "mid", "high"))},
        "spearman_vs_train_inflow": spearman(row_move, mean_inflow),
        "spearman_vs_train_nonzero_share": spearman(row_move, share),
        "all_rows_moved": bool((row_move > 0).all()),
        "histogram_edges": np.linspace(0, float(row_move.max()), 21).tolist(),
        "histogram_counts": np.histogram(row_move, bins=20, range=(0, float(row_move.max())))[0].tolist(),
    }
    out = Path(args.out_root) / "static_b" / args.frequency
    arrays["train_mean_inflow"] = mean_inflow
    arrays["flow_tercile"] = tercile
    C.write_npz(out / "spectra.npz", **arrays)
    C.write_json(out / "spectra.json", payload)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, seconds=time.time() - started,
                   checkpoint_sha256=payload["checkpoint_sha256"])
    print(f"[static-b] done {args.frequency} E effective_rank={payload['tables']['E']['effective_rank']:.2f} "
          f"top16={payload['tables']['E']['top_share']['16']:.4f}", flush=True)


# ------------------------------------------------------------------ comparability
def scalar_fields(config: dict) -> dict:
    return {key: value for key, value in config.items()
            if isinstance(value, (str, int, float, bool)) or value is None
            if not any(token in key.lower() for token in IGNORED)}


from data_root import training_glob


def candidate_runs(freq: str) -> list[Path]:
    from MSTT.trainer import run_is_complete

    root = C.RESULTS / C.DATASET[freq]
    found = []
    for path in training_glob(root, "physical_*/MSTT/in_all_sp_c__out_all/p5_p15/*/seed_42/*"):
        if not path.is_dir() or "_smoke" in path.parts or path.parent.parent.name == C.B_EXP:
            continue
        if not (path / "resolved_config.json").is_file():
            continue
        try:
            config = json.loads((path / "resolved_config.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if int(config.get("node_embedding_dim") or 0) == 16 and bool(config.get("use_node_embedding", True)) and run_is_complete(path):
            found.append(path)
    return sorted(found)


def compare(args) -> None:
    started = time.time()
    freq = args.frequency
    b_run = C.group_run(freq, "B")
    b_config = scalar_fields(json.loads((b_run / "resolved_config.json").read_text(encoding="utf-8")))
    candidates = []
    for run in candidate_runs(freq):
        config = scalar_fields(json.loads((run / "resolved_config.json").read_text(encoding="utf-8")))
        keys = sorted(set(b_config) | set(config))
        diff = {key: [b_config.get(key), config.get(key)] for key in keys if b_config.get(key) != config.get(key)}
        metrics = C.read_json(run / "test_sampling_metrics.json").get("mean", {})
        candidates.append({"experiment_id": run.parent.parent.name, "run_dir": run.as_posix(), "run_id": run.name,
                           "differing_fields": diff, "difference_count": len(diff),
                           "outside_nid_intervention": sorted(set(diff) - ALLOWED_DIFF),
                           "test_inflow_mae": metrics.get("inflow_mae"), "test_mae": metrics.get("mae")})
    candidates.sort(key=lambda row: (len(row["outside_nid_intervention"]), row["difference_count"], row["experiment_id"]))
    exact = [row for row in candidates if not row["outside_nid_intervention"]]
    result = {
        "frequency": freq, "B_run": b_run.as_posix(), "exact_nid16_control": exact[0] if exact else None,
        "match_status": "exact" if exact else "not available",
        "closest": candidates[:3], "candidates_checked": len(candidates),
        "confounds_of_closest": candidates[0]["outside_nid_intervention"] if candidates else None,
        "interpretation": ("matched control found" if exact else
                           "no finished NID16 run differs from B only in the NID width; the independent gain of a wider "
                           "NID is not identified (no extra run was trained)"),
        "definition": __doc__,
    }
    C.write_json(Path(args.out_root) / "static_b" / freq / "nid16_comparability.json", result)
    C.write_marker(args.out_root, args.key, frequency=freq, seconds=time.time() - started)
    print(f"[static-b] comparability {freq}: {result['match_status']} (checked {len(candidates)} candidates)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("spectra", "compare"))
    parser.add_argument("--frequency")
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    if not args.frequency:
        raise SystemExit("--frequency is required")
    C.torch_threads()
    if args.mode == "spectra":
        spectra(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
