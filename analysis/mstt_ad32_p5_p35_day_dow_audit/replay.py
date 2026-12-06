"""CPU frozen replay of one Adaptive32 checkpoint with interventions on the DOW lookup output.

One work item = (model band, frequency, data band, split, sampling seed, window stride/offset,
intervention list). The checkpoint (``best_checkpoint.pt``, best five-seed mean validation inflow MAE)
is loaded exactly as saved (eval mode, ``strict=True``, ``map_location="cpu"``, ``torch.inference_mode``).
Interventions are forward hooks on ``embedding.dow_embedding``: they replace the 8-d lookup output and
nothing else, so the same batch, the same 12 real observation steps, NID, TOD, the relative-position
Adaptive table, the gate, the projection, the scaler and the road order are shared by every variant.
The DOW index is also the only calendar input of this model (the Adaptive table is gathered by relative
position; ``day_of_week`` is not read there).

Interventions (``weights`` = the saved ``Embedding(7, 8)`` rows, ``n_d`` = number of independent TRAIN dates
per weekday):
  original      no hook (reference)
  noop          identity hook, must equal ``original`` bit for bit
  zero          lookup output = 0
  mean          every weekday -> sum_d n_d w_d / sum_d n_d
  wkwe          Mon-Fri -> n-weighted mean of rows 0..4, Sat/Sun -> n-weighted mean of rows 5, 6
  sub<a>        the lookup index is replaced by weekday a (all 12 history steps of the same day)

Per window it stores inflow errors (projected, physical units) so every table can be re-cut by date, TOD,
road-flow decile and actual penetration without storing full predictions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

DECILES = 10
SUB_PREFIX = "sub"


def torch_setup():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if C._os.environ.get("CUDA_VISIBLE_DEVICES") != "":  # do not call torch.cuda: it starts a CUDA helper thread
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty in a CPU-only audit")
    return torch


def train_weekday_counts() -> list[int]:
    dates = C.split_dates()["train"]
    counts = [0] * 7
    for d in dates:
        counts[C.weekday_of(d)] += 1
    return counts


def open_model(freq: str, band: str):
    """Return ``(run, model, run_dir)`` on CPU with the best_by_inflow checkpoint."""
    import torch

    from analysis.mstt_id_pretrain.intervene import _open

    run_dir = C.run_dir(freq, band)
    run, model = _open(run_dir, "cpu")
    if run.device.type != "cpu":
        raise SystemExit(f"device is {run.device}")
    if run.input_normalization.mode != "zscore":
        raise SystemExit(f"unexpected input normalization {run.input_normalization.mode}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return run, model, run_dir


def road_deciles(freq: str, band: str):
    """Equal-count rank deciles of the train-split mean target inflow (full label, 20 train dates)."""
    import numpy as np

    root = C.window_root(freq, band) / band / "train"
    total, count = None, 0
    for date in C.split_dates()["train"]:
        with np.load(root / date / "all.npz") as z:
            y = np.asarray(z["y_raw"], dtype=np.float64)[:, 0, :, 0]
        total = y.sum(axis=0) if total is None else total + y.sum(axis=0)
        count += y.shape[0]
    mean = total / count
    order = np.argsort(mean, kind="mergesort")
    rank = np.empty(mean.shape[0], dtype=np.int64)
    rank[order] = np.arange(mean.shape[0])
    return np.minimum(rank * DECILES // mean.shape[0], DECILES - 1), mean


def open_dataset(run, freq: str, data_band: str, split: str, seed: int):
    """Window dataset of ``data_band`` for ``split`` and sampling seed (same loader class as training)."""
    from reimplementation.common.data.state_windows import AlignedStateWindowDataset

    manifest = C.read_json(C.window_root(freq, data_band, seed) / "split_manifest.json")
    count = int(manifest["actual_sample_counts"][split])
    base = run.datasets.get(split)
    return AlignedStateWindowDataset(
        C.window_root(freq, data_band, seed), data_band, split,
        input_type=run.task.input_type, target_type=run.task.target_type,
        n_his=run.n_his, num_nodes=run.num_nodes,
        output_steps=int(base.y.shape[1]) if base is not None else 1, expected_count=count,
    )


def own_input_scaler(run, model_band: str):
    """(mean, std) of the model's own training scaler for the six input channels."""
    from MSTT.data.dataset import input_scaler

    mean, std = input_scaler(run.data_root, model_band, run.task)
    return mean.astype("float64"), std.astype("float64")


def window_dates(dataset):
    import numpy as np

    start = np.asarray(dataset.window_start_slot, dtype=np.int64)
    return np.concatenate([[0], np.cumsum(start[1:] <= start[:-1])]).astype(np.int64)


def make_hook(kind: str, table, counts: list[int]):
    """Forward hook for ``dow_embedding``; ``table`` is the saved [7, 8] float tensor."""
    import torch

    n = torch.tensor(counts, dtype=torch.float64)
    if kind == "noop":
        return lambda module, inputs, output: output.clone()
    if kind == "zero":
        return lambda module, inputs, output: torch.zeros_like(output)
    if kind == "mean":
        vec = ((table.double() * n[:, None]).sum(0) / n.sum()).float()
        return lambda module, inputs, output: vec.expand_as(output).clone()
    if kind == "wkwe":
        wk = ((table[:5].double() * n[:5, None]).sum(0) / n[:5].sum()).float()
        we = ((table[5:].double() * n[5:, None]).sum(0) / n[5:].sum()).float()
        rows = torch.stack([wk] * 5 + [we] * 2)

        def hook(module, inputs, output):
            return rows[inputs[0]]

        return hook
    if kind.startswith(SUB_PREFIX):
        a = int(kind[len(SUB_PREFIX):])

        def hook(module, inputs, output):
            return table[a].expand_as(output).clone()

        return hook
    raise ValueError(kind)


def intervention_table(model, kind: str, counts: list[int]):
    """Description of the replaced rows for the record (7 x 8)."""
    import torch

    table = model.embedding.dow_embedding.weight.detach().clone()
    hook = make_hook(kind, table, counts)
    idx = torch.arange(7)[:, None].expand(7, 1)
    out = model.embedding.dow_embedding(idx)
    if kind == "original":
        return table
    return hook(model.embedding.dow_embedding, (idx,), out)[:, 0, :]


def score_shard(args) -> dict:
    torch = torch_setup()
    import numpy as np

    from MSTT.data.dataset import time_features
    from MSTT.trainer import move_batch

    started = time.time()
    run, model, run_dir = open_model(args.freq, args.model_band)
    checkpoint_hash = C.sha256_file(run_dir / "best_checkpoint.pt")
    counts = train_weekday_counts()
    dow = model.embedding.dow_embedding
    table = dow.weight.detach().clone()
    deciles, _mean = road_deciles(args.freq, args.model_band)
    onehot = np.zeros((deciles.shape[0], DECILES), dtype=np.float64)
    onehot[np.arange(deciles.shape[0]), deciles] = 1.0
    dataset = open_dataset(run, args.freq, args.data_band, args.split, args.seed)
    dates = window_dates(dataset)
    all_idx = np.arange(len(dataset))
    if args.stride > 1:
        slots = np.asarray(dataset.target_slot, dtype=np.int64)
        all_idx = all_idx[(slots % args.stride) == args.offset]
    if args.limit:
        all_idx = all_idx[:args.limit]
    cross = args.data_band != args.model_band
    mean, std = own_input_scaler(run, args.model_band)
    mean_t = torch.tensor(mean, dtype=torch.float32)
    std_t = torch.tensor(std, dtype=torch.float32)
    kinds = args.ivs.split(",")
    if "original" not in kinds:
        kinds = ["original"] + kinds
    param_hash_before = _param_hash(model)
    n_win = len(all_idx)
    store = {k: {"abs": np.zeros(n_win), "sig": np.zeros(n_win),
                 "dabs": np.zeros((n_win, DECILES)), "dsig": np.zeros((n_win, DECILES)),
                 "sh_sig": np.zeros(n_win), "sh_abs": np.zeros(n_win), "dsh": np.zeros((n_win, DECILES))}
             for k in kinds}
    meta = {"truth": np.zeros(n_win), "obs": np.zeros(n_win), "weekday": np.zeros(n_win, dtype=np.int64),
            "slot": np.zeros(n_win, dtype=np.int64), "date": np.zeros(n_win, dtype=np.int64),
            "obs_nonzero_roads": np.zeros(n_win), "truth_nonzero_roads": np.zeros(n_win),
            "zero_obs_flow_roads": np.zeros(n_win)}
    checks: dict = {"noop_equal": None, "original_vs_saved_max_abs": None, "x_recompute_max_abs": None}
    saved_pred = _saved_predictions(run_dir, args.split, args.seed) if not cross and args.stride == 1 else None
    from torch.utils.data import default_collate

    loop_started = time.time()
    with torch.inference_mode():
        for lo in range(0, n_win, args.batch_size):
            ids = all_idx[lo:lo + args.batch_size]
            batch = default_collate([dataset[int(i)] for i in ids])
            batch = move_batch(batch, run.device)
            x_recomputed = ((batch["x_raw"].float() - mean_t) / std_t)
            if lo == 0:
                checks["x_recompute_max_abs"] = float((x_recomputed - batch["x"]).abs().max())
            if cross:
                batch["x"] = x_recomputed
            tod, weekday = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
            true = batch["y_raw"][:, 0, :, 0].double().numpy()
            sl = slice(lo, lo + len(ids))
            meta["truth"][sl] = true.sum(1)
            obs_last = batch["x_raw"][:, -1, :, 0].double().numpy()
            meta["obs"][sl] = obs_last.sum(1)
            meta["weekday"][sl] = weekday[:, 0].numpy()
            meta["slot"][sl] = batch["target_slot"].reshape(-1).numpy()
            meta["date"][sl] = dates[ids]
            meta["obs_nonzero_roads"][sl] = (obs_last > 0).sum(1)
            meta["truth_nonzero_roads"][sl] = (true > 0).sum(1)
            meta["zero_obs_flow_roads"][sl] = ((true > 0) & (obs_last <= 0)).sum(1)
            preds: dict = {}
            for kind in kinds:
                handle = None
                if kind != "original":
                    handle = dow.register_forward_hook(make_hook(kind, table, counts))
                out = model.forward_with_aux(batch["x"], tod, weekday, observed_raw=batch.get("x_raw"))["final_pred"]
                if handle is not None:
                    handle.remove()
                physical = run.criterion.denormalize(out.float().unsqueeze(1))[:, 0, :, 0].double().numpy()
                preds[kind] = physical
            if lo == 0:
                handle = dow.register_forward_hook(make_hook("noop", table, counts))
                again = model.forward_with_aux(batch["x"], tod, weekday, observed_raw=batch.get("x_raw"))["final_pred"]
                handle.remove()
                again = run.criterion.denormalize(again.float().unsqueeze(1))[:, 0, :, 0].double().numpy()
                checks["noop_equal"] = bool(np.array_equal(again, preds["original"]))
            if lo == 0 and saved_pred is not None:
                ref = saved_pred[ids][:, 0, :, 0].astype(np.float64)
                checks["original_vs_saved_max_abs"] = float(np.abs(preds["original"] - ref).max())
            for kind in kinds:
                err = preds[kind] - true
                st = store[kind]
                st["abs"][sl] = np.abs(err).sum(1)
                st["sig"][sl] = err.sum(1)
                st["dabs"][sl] = np.abs(err) @ onehot
                st["dsig"][sl] = err @ onehot
                shift = preds[kind] - preds["original"]
                st["sh_sig"][sl] = shift.sum(1)
                st["sh_abs"][sl] = np.abs(shift).sum(1)
                st["dsh"][sl] = shift @ onehot
    if _param_hash(model) != param_hash_before or C.sha256_file(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the model parameters or the checkpoint file")
    roads = int(deciles.shape[0])
    summary = {k: float(store[k]["abs"].sum() / (n_win * roads)) for k in kinds}
    stored_inflow = None
    if not cross and args.stride == 1 and not args.limit:
        name = "validation_sampling_metrics.json" if args.split == "validation" else "test_sampling_metrics.json"
        stored_inflow = C.read_json(run_dir / name)["per_seed"][str(args.seed)]["inflow_mae"]
    result = {
        "model_band": args.model_band, "data_band": args.data_band, "freq": args.freq, "split": args.split,
        "seed": args.seed, "stride": args.stride, "offset": args.offset, "windows": int(n_win), "roads": roads,
        "ivs": kinds, "checkpoint_sha256": checkpoint_hash, "run_dir": run_dir.as_posix(),
        "inflow_mae": summary, "stored_inflow_mae": stored_inflow,
        "reconcile_abs_gap": None if stored_inflow is None else abs(summary["original"] - stored_inflow),
        "checks": checks, "seconds": time.time() - started, "setup_seconds": loop_started - started,
        "loop_seconds": time.time() - loop_started, "threads": C.thread_snapshot(),
        "train_weekday_counts": counts, "cross": cross,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"meta_{k}": v for k, v in meta.items()}
    for kind in kinds:
        for key, value in store[kind].items():
            arrays[f"{kind}__{key}"] = value
    arrays["deciles"] = deciles
    arrays["window_index"] = all_idx
    np.savez(out.with_suffix(".npz"), **arrays)
    C.write_json(out.with_suffix(".json"), result)
    return result


def _param_hash(model) -> str:
    import hashlib

    import numpy as np

    digest = hashlib.sha256()
    for key, p in model.named_parameters():
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def _saved_predictions(run_dir: Path, split: str, seed: int):
    import numpy as np

    path = run_dir / "predictions" / f"seed_{seed}" / f"{split}.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return np.asarray(z["y_pred_raw"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", required=True, choices=C.FREQS)
    parser.add_argument("--model-band", required=True, choices=C.BANDS)
    parser.add_argument("--data-band", default=None, choices=C.BANDS)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ivs", default="original,mean,zero,wkwe")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="smoke tests only")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    args.data_band = args.data_band or args.model_band
    result = score_shard(args)
    print(f"[replay] {args.model_band}/{args.freq} data={args.data_band} {args.split} seed={args.seed} "
          f"windows={result['windows']} mae={result['inflow_mae']} sec={result['seconds']:.0f} "
          f"setup={result['setup_seconds']:.0f}s loop={result['loop_seconds']:.0f}s gap={result['reconcile_abs_gap']} threads={result['threads']}", flush=True)


if __name__ == "__main__":
    main()
