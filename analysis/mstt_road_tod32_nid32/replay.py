"""Frozen replay of a finished checkpoint with one identity table replaced. One work item = one sampling seed of one split.

The shard unit is (frequency, group, split, sampling seed); inside it the windows are summed per natural day, so the
merge in ``report.py`` checks that every day of every seed is present once, that all variants share one denominator, and
recomputes MAE/RMSE/WAPE from sums of absolute error, squared error, label magnitude and sample counts. A failed shard is
rerun on its own; a finished shard is never overwritten (its marker is the key).

Groups and variants (every replay keeps Value32, NID16/TOD16 or NID32, the zero tail, the projection and the data)
  A   table ``adaptive.adaptive_embedding`` [288, N, 32], E = M + R[n] + T[s] + I[n, s] (equal-weight two-way ANOVA)
        original, no_interaction (M+R+T), perm_interaction (M+R+T plus I with whole road curves reassigned by a
        fixed-seed derangement), zero.                                   test: original, no_interaction
  B   table ``embedding.node_embedding.weight`` [N, 32] (Value32 and the constant zero tail untouched)
        original, col_mean (every road row = column mean), row_perm (fixed-seed derangement of road rows),
        rank16 (column mean + top-16 principal components of the centered rows).    test: original, rank16
  D, RDT   reference models, ``original`` only (same scoring code, same buckets, same per-road sums).
The test split is replayed only for the variants fixed in advance above. The checkpoint is the one selected by the mean
validation inflow MAE (``best_checkpoint.pt``). Positive deltas in the report mean worse than the original table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from analysis.mstt_road_tod32_nid32 import common as C

VARIANTS = {
    "A": {"validation": ("original", "no_interaction", "perm_interaction", "zero"), "test": ("original", "no_interaction")},
    "B": {"validation": ("original", "col_mean", "row_perm", "rank16"), "test": ("original", "rank16")},
    "D": {"validation": ("original",), "test": ("original",)},
    "RDT": {"validation": ("original",), "test": ("original",)},
}
PERM_SEED = {"A": 20261206, "B": 20261207}
RANK = 16
RECONCILE_ATOL = 1e-3
BUCKET_LABELS = C.BUCKETS


def derangement(size: int, seed: int) -> np.ndarray:
    """Fixed-seed permutation without a fixed point."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(size)
    for _ in range(100):
        fixed = np.flatnonzero(perm == np.arange(size))
        if fixed.size == 0:
            return perm
        if fixed.size == 1:
            other = (int(fixed[0]) + 1) % size
            perm[[fixed[0], other]] = perm[[other, fixed[0]]]
        else:
            perm[fixed] = perm[np.roll(fixed, 1)]
    raise SystemExit("could not build a derangement")


# ------------------------------------------------------------------ variants
def decompose_a(e):
    """Equal-weight two-way ANOVA of E [S, N, W] (float64): grand mean, road, slot, interaction."""
    x = e.double()
    mean = x.mean(dim=(0, 1))
    road = x.mean(dim=0) - mean
    slot = x.mean(dim=1) - mean
    inter = x - mean - road[None] - slot[:, None]
    return mean, road, slot, inter


def build_variant(group: str, name: str, e):
    import torch

    info: dict = {"variant": name}
    if group == "A":
        mean, road, slot, inter = decompose_a(e)
        main = mean + road[None] + slot[:, None]
        if name == "original":
            table = e.double()
        elif name == "no_interaction":
            table = main
        elif name == "perm_interaction":
            perm = derangement(e.shape[1], PERM_SEED["A"])
            table = main + inter[:, torch.as_tensor(perm)]
            info.update({"seed": PERM_SEED["A"], "fixed_points": 0, "rule": "road n receives the whole slot curve of road perm[n]"})
        elif name == "zero":
            table = torch.zeros_like(e, dtype=torch.float64)
        else:
            raise ValueError(name)
        total = float((e.double() - mean).pow(2).sum())
        info["centered_energy_share"] = {
            "road": float(e.shape[0] * road.pow(2).sum()) / total, "slot": float(e.shape[1] * slot.pow(2).sum()) / total,
            "interaction": float(inter.pow(2).sum()) / total,
        }
        info["reconstruction_max_abs_error"] = float((mean + road[None] + slot[:, None] + inter - e.double()).abs().max())
    else:
        x = e.double()
        mean = x.mean(dim=0, keepdim=True)
        if name == "original":
            table = x
        elif name == "col_mean":
            table = mean.expand_as(x)
        elif name == "row_perm":
            perm = derangement(e.shape[0], PERM_SEED["B"])
            table = x[torch.as_tensor(perm)]
            info.update({"seed": PERM_SEED["B"], "fixed_points": 0})
        elif name == "rank16":
            u, s, vh = torch.linalg.svd(x - mean, full_matrices=False)
            table = mean + (u[:, :RANK] * s[:RANK]) @ vh[:RANK]
            energy = s.pow(2)
            info.update({"rank": RANK, "kept_energy_share": float(energy[:RANK].sum() / energy.sum()),
                         "kept_singular_values": s[:RANK].tolist()})
        else:
            raise ValueError(name)
    table = table.float().contiguous()
    info["table_rms"] = float(table.pow(2).mean().sqrt())
    info["relative_displacement_from_original"] = float((table - e).norm() / max(float(e.norm()), 1e-30))
    info["table_sha256"] = C.array_sha256(table.numpy())
    return table, info


def table_parameter(model, group: str):
    if group == "A":
        return model.adaptive.adaptive_embedding
    if group == "B":
        return model.embedding.node_embedding.weight
    return None  # D and RDT are scored as published, nothing is replaced


def parameter_hash_without_table(model, group: str) -> str:
    skip = C.TABLE_KEY.get(group)
    digest = hashlib.sha256()
    for key, parameter in model.named_parameters():
        if key == skip:
            continue
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(parameter.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------ model and data
def open_run(run_dir: Path, device: str, split: str):
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import (TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches,
                              assert_statistics_checkpoint)
    from data_root import parse_canonical_run
    from reimplementation.common.utils.checkpoint import load_checkpoint

    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    config["device"] = device
    identity = parse_canonical_run(run_dir)
    config.update({key: value for key, value in identity.items() if value})
    output_root = Path(saved.get("output_root") or identity.get("results_root") or "")
    if not output_root.as_posix():
        raise SystemExit(f"{run_dir} has no output root")
    run = TaskRun(config, task=saved["task"], rate=saved["penetration"], output_root=output_root, splits=(split,))
    run.run_dir = run_dir
    checkpoint = load_checkpoint(run_dir / "best_checkpoint.pt", map_location=run.device)
    assert_conservation_checkpoint(checkpoint, config, normalization_sha256=run.package["state_normalization_sha256"])
    assert_model_checkpoint_matches(checkpoint, run.model_config.to_dict())
    assert_statistics_checkpoint(checkpoint, run)
    model = run.build_model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return run, model, checkpoint


def seed_loader(run, split: str, seed: int):
    """The loader of one published sampling seed (same checks as ``iter_sampling_loaders``, without visiting the others)."""
    from data_root import SAMPLING_SEEDS, sampling_root_from_window, sampling_window_root
    from reimplementation.common.data.r_only_npz_dataset import build_dataloader
    from reimplementation.common.data.state_windows import AlignedStateWindowDataset
    from reimplementation.common.utils.hashing import sha256_file

    loader = run.loaders[split]
    base = loader.dataset
    if int(seed) not in SAMPLING_SEEDS:
        raise SystemExit(f"{seed} is not a published sampling seed")
    root = sampling_root_from_window(base.data_root)
    path = sampling_window_root(root, int(seed))
    if path.absolute() == Path(base.data_root).absolute():
        return loader
    if hasattr(base, "reopen"):
        dataset = base.reopen(path)
    else:
        dataset = AlignedStateWindowDataset(
            path, base.rate, base.split, input_type=base.input_type, target_type=base.target_type,
            n_his=base.x.shape[1], num_nodes=base.x.shape[2], output_steps=base.y.shape[1], expected_count=len(base),
        )
    for key in ("y", "y_raw", "day_index", "window_start_slot", "target_slot"):
        if not np.array_equal(getattr(dataset, key), getattr(base, key)):
            raise SystemExit(f"sampling seed {seed} has different labels or window indices: {key}")
    for name in ("split_manifest.json", "state_normalization.json", "node_mapping.csv"):
        if (Path(base.data_root) / name).exists() and sha256_file(path / name) != sha256_file(Path(base.data_root) / name):
            raise SystemExit(f"sampling metadata mismatch: {seed}/{name}")
    return build_dataloader(dataset, batch_size=loader.batch_size, shuffle=False, num_workers=loader.num_workers, seed=42)


def window_dates(dataset) -> np.ndarray:
    """Natural-day index of every window (windows are stored day after day with increasing start slots)."""
    start = np.asarray(dataset.window_start_slot, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(start[1:] <= start[:-1])]).astype(np.int64)


# ------------------------------------------------------------------ scoring
def score(run, model, loader, road_bucket: np.ndarray, n_dates: int) -> tuple[dict, dict]:
    import torch

    from MSTT.trainer import move_batch, predict_with_aux

    dates = window_dates(loader.dataset)
    if int(dates.max()) + 1 != n_dates:
        raise SystemExit(f"loader has {int(dates.max()) + 1} natural days, the split manifest {n_dates}")
    roads = C.ROADS
    per_date = {key: np.zeros((n_dates, 4)) for key in ("abs", "sq", "signed", "truth_abs")}
    per_date["n"] = np.zeros(n_dates)
    per_date["windows"] = np.zeros(n_dates)
    bucket_sums = {name: np.zeros((len(labels), 5)) for name, labels in BUCKET_LABELS.items()}  # n, abs, sq, signed, truth_abs
    road_abs, road_signed, road_sq, road_truth = (np.zeros(roads) for _ in range(4))
    windows = 0
    offset = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, run.device)
            outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
            physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()[:, 0]
            truth = batch["y_raw"].detach().float().cpu().numpy()[:, 0]
            error = (physical - truth).astype(np.float64)
            size = int(error.shape[0])
            ids = dates[offset:offset + size]
            offset += size
            windows += size
            np.add.at(per_date["abs"], ids, np.abs(error).sum(axis=1))
            np.add.at(per_date["sq"], ids, np.square(error).sum(axis=1))
            np.add.at(per_date["signed"], ids, error.sum(axis=1))
            np.add.at(per_date["truth_abs"], ids, np.abs(truth.astype(np.float64)).sum(axis=1))
            np.add.at(per_date["n"], ids, error.shape[1])
            np.add.at(per_date["windows"], ids, 1)
            inflow = error[..., 0]
            truth_in = np.abs(truth[..., 0].astype(np.float64))
            road_abs += np.abs(inflow).sum(axis=0)
            road_signed += inflow.sum(axis=0)
            road_sq += np.square(inflow).sum(axis=0)
            road_truth += truth_in.sum(axis=0)
            slot = batch["target_slot"].detach().cpu().numpy().astype(np.int64)
            current = batch["x_raw"][:, -1, :, 0].detach().cpu().numpy() > 0

            def add(name: str, index: int, values, truths) -> None:
                if values.size:
                    bucket_sums[name][index] += (values.size, np.abs(values).sum(), np.square(values).sum(), values.sum(),
                                                 truths.sum())

            for index in range(3):
                mask = road_bucket == index
                add("road_flow_tercile", index, inflow[:, mask], truth_in[:, mask])
            periods = np.asarray([C.period_of_slot(int(item)) for item in slot])
            for index in range(3):
                rows = periods == index
                add("period", index, inflow[rows], truth_in[rows])
            peak = periods < 2
            add("peak", 0, inflow[peak], truth_in[peak])
            add("peak", 1, inflow[~peak], truth_in[~peak])
            add("current_inflow_observed", 0, inflow[~current], truth_in[~current])
            add("current_inflow_observed", 1, inflow[current], truth_in[current])
            if batch["x_raw"].shape[-1] > 5:
                speed = batch["x_raw"][:, -1, :, 5].detach().cpu().numpy() > 0
                add("current_speed_observed", 0, inflow[~speed], truth_in[~speed])
                add("current_speed_observed", 1, inflow[speed], truth_in[speed])
    result = {
        "windows": int(windows),
        "per_date": {key: value.tolist() for key, value in per_date.items()},
        "buckets": {name: {"labels": list(BUCKET_LABELS[name]), "columns": ["n", "abs", "sq", "signed", "truth_abs"],
                           "sums": value.tolist()} for name, value in bucket_sums.items()},
    }
    return result, {"road_abs": road_abs, "road_signed": road_signed, "road_sq": road_sq, "road_truth_abs": road_truth,
                    "windows": np.asarray([windows])}


def seed_metrics(result: dict) -> dict:
    """MAE/RMSE/WAPE/bias per state from the per-day sums of one shard."""
    pd = result["per_date"]
    n = float(np.sum(pd["n"]))
    out = {"sample_pairs": n, "windows": result["windows"]}
    absolute, square, signed, truth = (np.asarray(pd[key]).sum(axis=0) for key in ("abs", "sq", "signed", "truth_abs"))
    out["mae"] = float(absolute.sum() / (n * 4))
    out["rmse"] = float(np.sqrt(square.sum() / (n * 4)))
    out["wape"] = float(absolute.sum() / truth.sum() * 100.0) if truth.sum() else float("nan")
    for index, name in enumerate(C.STATE_NAMES):
        out[f"{name}_mae"] = float(absolute[index] / n)
        out[f"{name}_rmse"] = float(np.sqrt(square[index] / n))
        out[f"{name}_wape"] = float(absolute[index] / truth[index] * 100.0) if truth[index] else float("nan")
        out[f"{name}_signed_bias"] = float(signed[index] / n)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--group", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    C.torch_threads()
    import torch

    started = time.time()
    run_dir = C.group_run(args.frequency, args.group)
    checkpoint_file = run_dir / "best_checkpoint.pt"
    checkpoint_hash = C.sha256_file(checkpoint_file)
    out = Path(args.out_root) / "replay" / args.group / args.frequency / args.split / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    run, model, checkpoint = open_run(run_dir, args.device, args.split)
    parameter = table_parameter(model, args.group)
    original = None if parameter is None else checkpoint["model_state_dict"][C.TABLE_KEY[args.group]].detach().float().cpu().contiguous()
    if parameter is not None and not torch.equal(parameter.detach().cpu(), original):
        raise SystemExit("model table does not equal the checkpoint table")
    tail_max = torch.zeros((), device=run.device)
    if args.group == "B":
        def hook(_module, inputs):
            nonlocal tail_max
            tail_max = torch.maximum(tail_max, inputs[0][..., 64:96].detach().abs().max())

        model.blocks[0].register_forward_pre_hook(hook)
    dates = C.split_dates(args.frequency)[args.split]
    mean_inflow, _share = C.road_train_stats(args.frequency)
    road_bucket = C.rank_buckets(mean_inflow, 3)
    loader = seed_loader(run, args.split, args.seed)
    before = parameter_hash_without_table(model, args.group)
    stored_name = "validation_sampling_metrics.json" if args.split == "validation" else "test_sampling_metrics.json"
    stored = C.read_json(run_dir / stored_name)
    variants = VARIANTS[args.group][args.split]
    payload: dict = {
        "status": "complete", "frequency": args.frequency, "group": args.group, "split": args.split, "seed": args.seed,
        "checkpoint_sha256": checkpoint_hash, "run_dir": run_dir.as_posix(), "run_id": run_dir.name,
        "dates": dates, "weekdays": [C.weekday_of(item) for item in dates], "variants": {},
        "road_bucket_definition": "equal-count rank terciles of train-date mean target inflow (one label per date and slot)",
        "road_bucket_counts": [int((road_bucket == index).sum()) for index in range(3)],
        "period_definition": {"morning_peak_07_09": "target slot 84-107", "evening_peak_17_19": "target slot 204-227",
                              "off_peak": "other slots", "peak": "either peak"},
        "observation_definition": {"current_inflow_observed": "raw inflow > 0 at the last history step of the road",
                                   "current_speed_observed": "speed observation count > 0 at the last history step (six-channel input)"},
    }
    per_road: dict[str, np.ndarray] = {}
    for name in variants:
        table, info = build_variant(args.group, name, original) if original is not None else (None, {"variant": name})
        if parameter is not None:
            parameter.data.copy_(table.to(run.device))
        result, roads = score(run, model, loader, road_bucket, len(dates))
        metrics = seed_metrics(result)
        reconcile = None
        if name == "original" and stored:
            row = stored.get("per_seed", {}).get(str(args.seed))
            if row is not None:
                gaps = {state: abs(metrics[f"{state}_mae"] - float(row[f"{state}_mae"])) for state in C.STATE_NAMES}
                gap = max(gaps.values())
                reconcile = {"saved_inflow_mae": float(row["inflow_mae"]), "replay_inflow_mae": metrics["inflow_mae"],
                             "abs_gap_by_state": gaps, "abs_gap": gap, "tolerance": RECONCILE_ATOL}
                if gap > RECONCILE_ATOL:
                    C.write_json(out / "failed_reconciliation.json", {"status": "failed_reconciliation", **reconcile})
                    raise SystemExit(f"original replay differs from the saved metrics by {gap}")
        payload["variants"][name] = {"info": info, "metrics": metrics, "result": result, "reconcile": reconcile}
        for key, value in roads.items():
            per_road[f"{name}.{key}"] = value
        print(f"[replay] {args.group} {args.frequency} {args.split} seed={args.seed} {name} "
              f"inflow_mae={metrics['inflow_mae']:.5f}", flush=True)
    if parameter is not None:
        parameter.data.copy_(original.to(run.device))
    after = parameter_hash_without_table(model, args.group)
    if before != after or C.sha256_file(checkpoint_file) != checkpoint_hash:
        raise SystemExit("replay changed the checkpoint or the shared parameters")
    if args.group == "B":
        payload["zero_segment_max_abs_over_all_forwards"] = float(tail_max)
        if float(tail_max) != 0.0:
            raise SystemExit(f"NID32 zero segment is not zero during replay: {float(tail_max)}")
    payload["seconds"] = time.time() - started
    C.write_npz(out / "per_road.npz", **per_road)
    C.write_json(out / "shard.json", payload)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, group=args.group, split=args.split, seed=args.seed,
                   checkpoint_sha256=checkpoint_hash)
    print(f"[replay] done {args.group} {args.frequency} {args.split} seed={args.seed} seconds={time.time() - started:.0f}", flush=True)


if __name__ == "__main__":
    main()
