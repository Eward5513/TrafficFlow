"""Frozen replay: replace the last 32 channels' week-slot table and score the unchanged model.

One work item = one variant on one split of one frequency's ``best_checkpoint.pt``. The model is reloaded exactly as
saved (eval mode, strict load, same data, same projection); only ``adaptive.adaptive_embedding`` is overwritten, one full
table on the device at a time. Nothing is trained or written back; the checkpoint hash and the model parameters
(except the replaced table) are checked before and after.

Variants (E is the learned ``[7, 288, N, 32]`` table; mu/a/b/c/ab/ac/bc come from ``static.py``)
  original              E
  zero                  0
  main_effects          mu + a + b + c
  low2                  mu + a + b + c + ab + ac + bc            (pure third order removed)
  shuffle_third_road    low2 + r3 with the road assignment of r3 permuted (seed 1001)
  perm_dow_within_road  low2 + r3 with, per road, its seven weekday curves cyclically shifted by a per-road k in 1..6 (seed 1002)
  fold_dow / fold_tod / fold_road   mean over that single axis, broadcast back
The delta in the report is intervention minus original, so positive is worse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from analysis.mstt_road_dow_tod32 import common as C

VARIANTS = ("original", "zero", "main_effects", "low2", "shuffle_third_road", "perm_dow_within_road",
            "fold_dow", "fold_tod", "fold_road")
NEEDS_STATIC = {"main_effects", "low2", "shuffle_third_road", "perm_dow_within_road"}
TEST_VARIANTS = ("original", "low2", "zero")
SHUFFLE_SEED, DOW_SEED = 1001, 1002
RECONCILE_ATOL = 1e-3
PERIODS = {"morning_peak_07_09": (84, 108), "evening_peak_17_19": (204, 228)}
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def components(freq: str, out_root):
    import torch

    payload = np.load(C.Path(out_root) / "static" / freq / "components_best.npz")
    return {key: torch.from_numpy(payload[key]) for key in payload.files}


def low_order(parts, order: int):
    mu, a, b, c = parts["mu"], parts["road"], parts["dow"], parts["tod"]
    low = mu + a[None, None] + b[:, None, None] + c[None, :, None]
    if order >= 2:
        low = low + parts["road_dow"][:, None] + parts["road_tod"][None] + parts["dow_tod"][:, :, None]
    return low


def build_variant(name: str, e, parts):
    """Return ``(replacement [2016, N, 32] float32, info)``."""
    import torch

    grid = C.grid(e)
    info: dict = {"variant": name}
    if name == "original":
        table = grid.clone()
    elif name == "zero":
        table = torch.zeros_like(grid)
    elif name == "main_effects":
        table = low_order(parts, 1).expand_as(grid).clone()
    elif name == "low2":
        table = low_order(parts, 2).expand_as(grid).clone()
    elif name in {"shuffle_third_road", "perm_dow_within_road"}:
        low = low_order(parts, 2)
        r3 = grid - low
        if name == "shuffle_third_road":
            perm = np.random.default_rng(SHUFFLE_SEED).permutation(C.ROADS)
            moved = r3[:, :, torch.as_tensor(perm)]
            info["seed"] = SHUFFLE_SEED
            info["fixed_points"] = int((perm == np.arange(C.ROADS)).sum())
        else:
            shift = np.random.default_rng(DOW_SEED).integers(1, 7, size=C.ROADS)
            moved = torch.empty_like(r3)
            for k in range(1, 7):
                roads = torch.as_tensor(np.flatnonzero(shift == k))
                if roads.numel() == 0:
                    continue
                for d in range(7):
                    moved[d][:, roads] = r3[(d + k) % 7][:, roads]
            info["seed"] = DOW_SEED
            info["shift_counts"] = {str(k): int((shift == k).sum()) for k in range(1, 7)}
            info["tod_order_kept"] = "each weekday curve keeps its 288-slot order"
        table = low + moved
        info["third_order_rms_original"] = float(r3.pow(2).mean().sqrt())
        info["third_order_rms_after"] = float(moved.pow(2).mean().sqrt())
        info["perturbation_relative_norm"] = float((moved - r3).norm() / max(float(r3.norm()), 1e-30))
    elif name == "fold_dow":
        table = grid.mean(dim=0, keepdim=True).expand_as(grid).clone()
    elif name == "fold_tod":
        table = grid.mean(dim=1, keepdim=True).expand_as(grid).clone()
    elif name == "fold_road":
        table = grid.mean(dim=2, keepdim=True).expand_as(grid).clone()
    else:
        raise ValueError(name)
    table = table.reshape(e.shape).contiguous().float()
    info["channel_rms"] = float(table.pow(2).mean().sqrt())
    info["relative_displacement_from_original"] = float((table - e).norm() / max(float(e.norm()), 1e-30))
    return table, info


def parameter_hash_without_table(model) -> str:
    digest = hashlib.sha256()
    for key, parameter in model.named_parameters():
        if key == C.TABLE_KEY:
            continue
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(parameter.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def open_run(run_dir, device: str):
    from analysis.mstt_id_pretrain import intervene as base

    run, model = base._open(run_dir, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return run, model


def ensure_split(run, split: str):
    from MSTT.data.dataset import build_loader

    if split not in run.loaders:
        datasets = run._open_splits((split,))
        run.datasets[split] = datasets[split]
        run.loaders[split] = build_loader(
            datasets[split], batch_size=int(run.config["eval_batch_size"]), shuffle=False,
            seed=run.seed, num_workers=int(run.config["num_workers"]),
        )


def window_dates(dataset) -> np.ndarray:
    start = np.asarray(dataset.window_start_slot, dtype=np.int64)
    ident = np.concatenate([[0], np.cumsum(start[1:] <= start[:-1])])
    return ident.astype(np.int64)


def score(run, model, split: str, decile: np.ndarray) -> dict:
    import torch

    from MSTT.trainer import move_batch, predict_with_aux
    from reimplementation.common.data.sampling_seeds import iter_sampling_loaders

    ensure_split(run, split)
    result: dict = {"per_seed": {}, "per_date": {}, "buckets": {}}
    per_road: dict[str, np.ndarray] = {}
    for seed, loader in iter_sampling_loaders(run.loaders[split]):
        dates = window_dates(loader.dataset)
        n_dates = int(dates.max()) + 1
        absolute = np.zeros(4)
        square = np.zeros(4)
        signed = np.zeros(4)
        truth_abs = np.zeros(4)
        count = 0
        road_abs = np.zeros(C.ROADS)
        road_signed = np.zeros(C.ROADS)
        date_abs = np.zeros(n_dates)
        date_signed = np.zeros(n_dates)
        date_n = np.zeros(n_dates)
        buckets = {"decile": np.zeros((10, 3)), "period": np.zeros((3, 3)), "observation": np.zeros((2, 3)),
                   "hour": np.zeros((24, 3))}
        offset = 0
        with torch.no_grad():
            for batch in loader:
                batch = move_batch(batch, run.device)
                outputs = predict_with_aux(model, batch, amp=str(run.config.get("amp") or "none"), device=run.device)
                physical = run.criterion.denormalize(outputs["final_pred"]).detach().float().cpu().numpy()[:, 0]
                truth = batch["y_raw"].detach().float().cpu().numpy()[:, 0]
                error = physical - truth
                size = int(error.shape[0])
                absolute += np.abs(error).sum(axis=(0, 1))
                square += np.square(error).sum(axis=(0, 1))
                signed += error.sum(axis=(0, 1))
                truth_abs += np.abs(truth).sum(axis=(0, 1))
                count += size * int(error.shape[1])
                inflow = error[..., 0].astype(np.float64)
                road_abs += np.abs(inflow).sum(axis=0)
                road_signed += inflow.sum(axis=0)
                ids = dates[offset:offset + size]
                offset += size
                np.add.at(date_abs, ids, np.abs(inflow).sum(axis=1))
                np.add.at(date_signed, ids, inflow.sum(axis=1))
                np.add.at(date_n, ids, inflow.shape[1])
                slot = batch["target_slot"].detach().cpu().numpy().astype(np.int64)
                observed = batch["x_raw"][:, -1, :, 5].detach().cpu().numpy() > 0
                for row in range(size):
                    values = inflow[row]
                    hour = int(slot[row]) // 12
                    buckets["hour"][hour] += (values.size, np.abs(values).sum(), values.sum())
                    period = 2
                    for index, (low, high) in enumerate(PERIODS.values()):
                        if low <= int(slot[row]) < high:
                            period = index
                    buckets["period"][period] += (values.size, np.abs(values).sum(), values.sum())
                for bin_id in range(10):
                    mask = decile == bin_id
                    values = inflow[:, mask]
                    buckets["decile"][bin_id] += (values.size, np.abs(values).sum(), values.sum())
                for flag in (0, 1):
                    values = inflow[observed == bool(flag)]
                    buckets["observation"][flag] += (values.size, np.abs(values).sum(), values.sum())
        total_abs, total_sq, total_true = float(absolute.sum()), float(square.sum()), float(truth_abs.sum())
        metrics = {"windows": int(offset), "sample_pairs": int(count), "mae": total_abs / (count * 4),
                   "rmse": float(np.sqrt(total_sq / (count * 4))),
                   "wape": total_abs / total_true * 100.0 if total_true else float("nan")}
        for index, name in enumerate(STATE_NAMES):
            metrics[f"{name}_mae"] = float(absolute[index] / count)
            metrics[f"{name}_rmse"] = float(np.sqrt(square[index] / count))
            metrics[f"{name}_wape"] = float(absolute[index] / truth_abs[index] * 100.0) if truth_abs[index] else float("nan")
            metrics[f"{name}_signed_bias"] = float(signed[index] / count)
        result["per_seed"][str(seed)] = metrics
        result["per_date"][str(seed)] = {"abs_sum": date_abs.tolist(), "signed_sum": date_signed.tolist(), "n": date_n.tolist()}
        result["buckets"][str(seed)] = {key: value.tolist() for key, value in buckets.items()}
        per_road[f"abs_{seed}"] = road_abs
        per_road[f"signed_{seed}"] = road_signed
        per_road[f"windows_{seed}"] = np.asarray([offset])
    keys = [key for key in result["per_seed"]["42"]]
    result["mean"] = {key: float(np.mean([result["per_seed"][s][key] for s in result["per_seed"]])) for key in keys}
    return result, per_road


def decile_of_roads(run_dir) -> np.ndarray:
    mean = np.load(C.Path(run_dir) / "monitoring/road_dow_tod/support_counts.npz")["road_target_inflow_mean"]
    order = np.argsort(mean, kind="mergesort")
    ranks = np.empty(mean.shape[0])
    ranks[order] = np.arange(mean.shape[0])
    return np.minimum((ranks * 10 / mean.shape[0]).astype(np.int64), 9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    C.torch_threads()
    import torch

    run_dir = C.new_run(args.frequency)
    checkpoint = run_dir / "best_checkpoint.pt"
    checkpoint_hash = C.sha256_file(checkpoint)
    out = C.Path(args.out_root) / "replay" / args.frequency / args.split
    out.mkdir(parents=True, exist_ok=True)
    run, model = open_run(run_dir, args.device)
    original, _epoch = C.load_table(run_dir)
    parts = components(args.frequency, args.out_root) if args.variant in NEEDS_STATIC else None
    table, info = build_variant(args.variant, original, parts)
    before = parameter_hash_without_table(model)
    saved = model.adaptive.adaptive_embedding.detach().cpu()
    if not torch.equal(saved, original):
        raise SystemExit("model table does not equal the checkpoint table")
    model.adaptive.adaptive_embedding.data.copy_(table.to(run.device))
    started = time.time()
    decile = decile_of_roads(run_dir)
    result, per_road = score(run, model, args.split, decile)
    stored_name = "validation_sampling_metrics.json" if args.split == "validation" else "test_sampling_metrics.json"
    stored = C.read_json(run_dir / stored_name)
    reconcile = None
    if args.variant == "original" and stored:
        gaps = [abs(result["per_seed"][s]["inflow_mae"] - float(row["inflow_mae"])) for s, row in stored["per_seed"].items()]
        reconcile = {"max_abs_inflow_mae_gap": max(gaps), "tolerance": RECONCILE_ATOL}
        if max(gaps) > RECONCILE_ATOL:
            C.write_json(out / f"{args.variant}.json", {"status": "failed_reconciliation", "reconcile": reconcile})
            raise SystemExit(f"original replay differs from the saved metrics by {max(gaps)}")
    model.adaptive.adaptive_embedding.data.copy_(original.to(run.device))
    after = parameter_hash_without_table(model)
    if before != after or C.sha256_file(checkpoint) != checkpoint_hash:
        raise SystemExit("replay changed the checkpoint or the shared parameters")
    payload = {
        "status": "complete", "frequency": args.frequency, "split": args.split, "variant": args.variant,
        "checkpoint_sha256": checkpoint_hash, "run_dir": run_dir.as_posix(), "info": info, "reconcile": reconcile,
        "seconds": time.time() - started, "result": result, "decile_definition": "equal-count rank deciles of train mean target inflow",
        "period_definition": {"morning_peak_07_09": "target slot 84-107", "evening_peak_17_19": "target slot 204-227", "off_peak": "other slots"},
        "observation_definition": "last-step speed_observation_count > 0",
    }
    np.savez(out / f"{args.variant}.road.npz", **per_road)
    C.write_json(out / f"{args.variant}.json", payload)
    C.write_marker(args.out_root, args.key, frequency=args.frequency, variant=args.variant, split=args.split,
                   checkpoint_sha256=checkpoint_hash)
    print(f"[replay] {args.frequency} {args.split} {args.variant} inflow_mae={result['mean']['inflow_mae']:.5f} "
          f"seconds={time.time() - started:.0f}", flush=True)


if __name__ == "__main__":
    main()
