"""One Adaptive32 checkpoint, one split, one sampling seed: every TOD intervention on the shared batches.

The only modified tensors are the TOD lookup (per history step, so 08:55 and 09:00 stay in their own hours)
and, for calendar H, the DOW lookup (official work/rest centroid of the training dates). Native5 with calendar
O is the unmodified forward and is reconciled to the published per-seed inflow MAE.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from analysis.mstt_tod_hourly_cpu_audit import common as C
from analysis.mstt_ad32_p5_p35_day_dow_audit import replay as OLD

DECILES = C.DECILES


def torch_setup():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if __import__("os").environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    return torch


def tod_hook(table):
    def hook(module, inputs, output):
        idx = inputs[0].long()
        if int(idx.min()) < 0 or int(idx.max()) >= table.shape[0]:
            raise RuntimeError(f"TOD index outside 0..{table.shape[0] - 1}")
        return table[idx]

    return hook


def dow_hook(chosen):
    """``chosen`` is [batch, dim] for this batch's windows, broadcast over the 12 history steps."""

    def hook(module, inputs, output):
        if inputs[0].shape[0] != chosen.shape[0] or inputs[0].dim() != 2:
            raise RuntimeError(f"DOW index shape {tuple(inputs[0].shape)} != batch {chosen.shape[0]}")
        if int(inputs[0].min()) < 0 or int(inputs[0].max()) > 6:
            raise RuntimeError("DOW index outside 0..6")
        return chosen[:, None, :].expand_as(output).clone()

    return hook


def score(args) -> dict:
    torch = torch_setup()
    import numpy as np

    from MSTT.data.dataset import time_features
    from MSTT.trainer import move_batch
    from torch.utils.data import default_collate

    started = time.time()
    run, model, run_dir = OLD.open_model(args.freq, args.model_band)
    checkpoint_hash = C.sha256_file(run_dir / "best_checkpoint.pt")
    param_hash = OLD._param_hash(model)
    tod_module = model.embedding.tod_embedding
    dow_module = model.embedding.dow_embedding
    if tod_module is None or dow_module is None:
        raise SystemExit("Adaptive32 checkpoint has no TOD or DOW table")
    weight = tod_module.weight.detach()
    tables, table_checks = C.build_tod_tables(weight.float().cpu().numpy())
    table_t = {name: torch.tensor(arr) for name, arr in tables.items()}
    dow_rows = dow_module.weight.detach().float().cpu().numpy()
    train = C.split_dates()["train"]
    rest_of = {d: C.calendar_row(d, "train")["arranged_rest"] for d in train}
    cent, cent_n = C.centroids(dow_rows, train, rest_of)
    if cent[0] is None or cent[1] is None:
        raise SystemExit(f"H centroid missing a class: {cent_n}")
    cent_t = torch.tensor(np.stack([cent[0], cent[1]]).astype(np.float32))
    deciles, _mean = OLD.road_deciles(args.freq, args.model_band)
    onehot = np.zeros((deciles.shape[0], DECILES), dtype=np.float64)
    onehot[np.arange(deciles.shape[0]), deciles] = 1.0
    dataset = OLD.open_dataset(run, args.freq, args.model_band, args.split, args.seed)
    dates = C.split_dates(args.freq, args.model_band)[args.split]
    date_index = OLD.window_dates(dataset)
    if int(date_index.max()) + 1 != len(dates):
        raise SystemExit(f"window day count {int(date_index.max()) + 1} != manifest {len(dates)}")
    rows = [C.calendar_row(d, args.split) for d in dates]
    if not np.array_equal(np.asarray(dataset.day_index, dtype=np.int64), np.asarray([r["dow"] for r in rows])[date_index]):
        raise SystemExit("dataset day_index does not match the manifest weekday")
    arranged = np.asarray([r["arranged_rest"] for r in rows], dtype=np.int64)
    n = len(dataset)
    slots = np.asarray(dataset.target_slot, dtype=np.int64)
    starts = np.asarray(dataset.window_start_slot, dtype=np.int64)
    if not np.array_equal(slots, starts + 11):
        raise SystemExit("target slot is not the 12th history step")
    o_names = list(C.O_FORWARD)
    h_names = list(C.H_FORWARD)
    keys = [C.condition_key("O", name) for name in o_names] + [C.condition_key("H", name) for name in h_names]
    store = {k: {"abs": np.zeros(n), "sig": np.zeros(n), "st": np.zeros((n, 4)),
                 "zabs": np.zeros(n), "zsig": np.zeros(n), "zn": np.zeros(n),
                 "pabs": np.zeros(n), "psig": np.zeros(n), "pn": np.zeros(n),
                 "dabs": np.zeros((n, DECILES)), "dsig": np.zeros((n, DECILES))}
             for k in keys}
    meta = {"slot": slots, "date": date_index, "rest": arranged[date_index],
            "phase": slots % 12, "cross": ((slots - 11) // 12 != slots // 12).astype(np.int64),
            "near": np.isin(slots % 12, (0, 11)).astype(np.int64)}
    example = _examples(starts, slots, tables["Block60"])
    checks = {"table": table_checks, "example": example, "native_hook_max_abs": None,
              "lambda0_forward_max_abs": None, "lambda1_forward_max_abs": None,
              "saved_pred_max_abs": None, "hooks_cleared": True}
    saved = OLD._saved_predictions(run_dir, args.split, args.seed)
    affinity = sorted(__import__("os").sched_getaffinity(0))

    def forwards(batch, ids, tod, weekday):
        out = {}
        labels = arranged[date_index[ids]]
        chosen = cent_t[torch.tensor(labels, dtype=torch.long)]
        plans = [(C.condition_key("O", name), table_t[name], False) for name in o_names]
        plans += [(C.condition_key("H", name), table_t[name], True) for name in h_names]
        for key, table, use_h in plans:
            handles = [tod_module.register_forward_hook(tod_hook(table))]
            if use_h:
                handles.append(dow_module.register_forward_hook(dow_hook(chosen)))
            try:
                pred = model.forward_with_aux(batch["x"], tod, weekday, observed_raw=batch.get("x_raw"))["final_pred"]
            finally:
                for handle in handles:
                    handle.remove()
            if tod_module._forward_hooks or dow_module._forward_hooks:
                checks["hooks_cleared"] = False
            out[key] = pred
        return out

    with torch.inference_mode():
        first = default_collate([dataset[i] for i in range(min(args.batch_size, n))])
        first = move_batch(first, run.device)
        tod0, wk0 = time_features(first, model.config.input_window, steps_per_day=model.config.steps_per_day)
        bare = model.forward_with_aux(first["x"], tod0, wk0, observed_raw=first.get("x_raw"))["final_pred"]
        hooked = forwards(first, np.arange(first["x"].shape[0]), tod0, wk0)
        native = hooked[C.condition_key("O", "Native5")]
        checks["native_hook_max_abs"] = float((native - bare).abs().max())
        lam1 = model.forward_with_aux  # keep a name for the endpoint check below
        end = _endpoint_forward(model, tod_module, first, tod0, wk0, table_t, torch)
        checks["lambda0_forward_max_abs"] = end["lambda0"]
        checks["lambda1_forward_max_abs"] = end["lambda1"]
        if saved is not None:
            ref = torch.tensor(saved[:first["x"].shape[0], 0].astype(np.float32))
            den = run.criterion.denormalize(bare.float().unsqueeze(1))[:, 0]
            checks["saved_pred_max_abs"] = float((den.cpu() - ref).abs().max())
        del lam1
        if checks["native_hook_max_abs"] > 0 or checks["lambda0_forward_max_abs"] > 0 or checks["lambda1_forward_max_abs"] > 0:
            raise SystemExit(f"identity check failed before the full pass: {checks}")
        for lo in range(0, n, args.batch_size):
            ids = np.arange(lo, min(lo + args.batch_size, n))
            batch = move_batch(default_collate([dataset[int(i)] for i in ids]), run.device)
            tod, weekday = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
            preds = forwards(batch, ids, tod, weekday)
            true = batch["y_raw"][:, 0].double().numpy()
            obs = batch["x_raw"][:, -1, :, 0].double().numpy()
            zero = obs <= 0
            for key, pred in preds.items():
                physical = run.criterion.denormalize(pred.float().unsqueeze(1))[:, 0].double().numpy()
                if physical.shape != true.shape:
                    raise SystemExit(f"prediction {physical.shape} != target {true.shape}")
                err = physical - true
                inflow = err[:, :, 0]
                st = store[key]
                st["abs"][ids] = np.abs(inflow).sum(1)
                st["sig"][ids] = inflow.sum(1)
                st["st"][ids] = np.abs(err[:, :, :4]).sum(1)
                st["zabs"][ids] = (np.abs(inflow) * zero).sum(1)
                st["zsig"][ids] = (inflow * zero).sum(1)
                st["zn"][ids] = zero.sum(1)
                st["pabs"][ids] = (np.abs(inflow) * ~zero).sum(1)
                st["psig"][ids] = (inflow * ~zero).sum(1)
                st["pn"][ids] = (~zero).sum(1)
                st["dabs"][ids] = np.abs(inflow) @ onehot
                st["dsig"][ids] = inflow @ onehot
    if OLD._param_hash(model) != param_hash or C.sha256_file(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the parameters or the checkpoint file")
    roads = int(deciles.shape[0])
    mae = {k: float(store[k]["abs"].sum() / (n * roads)) for k in keys}
    stored = C.read_json(run_dir / ("validation_sampling_metrics.json" if args.split == "validation" else "test_sampling_metrics.json"))
    stored_mae = float(stored["per_seed"][str(args.seed)]["inflow_mae"])
    gap = abs(mae[C.condition_key("O", "Native5")] - stored_mae)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"meta_{k}": v for k, v in meta.items()}
    arrays["deciles"] = deciles
    for key, value in store.items():
        for name, arr in value.items():
            arrays[f"{key}__{name}"] = arr
    np.savez(out.with_suffix(".npz"), **arrays)
    result = {
        "status": "complete", "code_version": C.CODE_VERSION, "freq": args.freq, "band": args.model_band,
        "split": args.split, "seed": args.seed, "windows": n, "roads": roads, "dates": dates,
        "conditions": keys, "mae": mae, "state_mae": {k: (store[k]["st"].sum(0) / (n * roads)).tolist() for k in keys},
        "stored_inflow_mae": stored_mae, "reconcile_abs_gap": gap, "reconcile_ok": gap <= C.RECONCILE_MAE,
        "checks": checks, "centroid_counts_H": cent_n, "checkpoint_sha256": checkpoint_hash,
        "run_dir": run_dir.as_posix(), "tod_shape": list(weight.shape), "dow_shape": list(dow_rows.shape),
        "seconds": time.time() - started, "threads": C.thread_snapshot(),
        "affinity_count": len(affinity), "affinity_first": affinity[0], "affinity_last": affinity[-1],
    }
    C.write_json(out.with_suffix(".json"), result)
    if gap > C.RECONCILE_MAE:
        raise SystemExit(f"reconcile gap {gap} > {C.RECONCILE_MAE}")
    return result


def _endpoint_forward(model, tod_module, batch, tod, weekday, table_t, torch):
    """One batch: Residual60(0) equals Block60 and Residual60(1) equals Native5."""
    import numpy as np

    weight = table_t["Native5"].double()
    block = table_t["Block60"].double()
    lam0 = block
    lam1 = block + (weight - block)
    out = {}
    bare = {}
    with torch.inference_mode():
        for name, table in (("lambda0", lam0.float()), ("lambda1", lam1.float()),
                            ("block", table_t["Block60"]), ("native", table_t["Native5"])):
            handle = tod_module.register_forward_hook(tod_hook(table))
            try:
                pred = model.forward_with_aux(batch["x"], tod, weekday, observed_raw=batch.get("x_raw"))["final_pred"]
            finally:
                handle.remove()
            (bare if name in ("block", "native") else out).__setitem__(name, pred)
    return {
        "lambda0": float((out["lambda0"] - bare["block"]).abs().max()),
        "lambda1": float((out["lambda1"] - bare["native"]).abs().max()),
    }


def _examples(starts, slots, block):
    import numpy as np

    def pack(index):
        start = int(starts[index])
        hist = [start + t for t in range(12)]
        hours = [s // 12 for s in hist]
        rows = block[hist]
        return {"window": int(index), "start": C.clock(start), "target": C.clock(int(slots[index])),
                "history": [C.clock(s) for s in hist], "hours": hours,
                "block60_constant_within_hour": bool(all(np.allclose(rows[i], block[hours[i] * 12]) for i in range(12))),
                "block60_hours_differ": bool(not np.allclose(block[hours[0] * 12], block[hours[-1] * 12]))}

    cross = np.flatnonzero((slots - 11) // 12 != slots // 12)
    inside = np.flatnonzero((slots - 11) // 12 == slots // 12)
    return {"cross_hour": pack(int(cross[0])), "inside_hour": pack(int(inside[0]))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", required=True, choices=C.FREQS)
    parser.add_argument("--model-band", required=True, choices=C.BANDS)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    result = score(parser.parse_args())
    print(f"[replay] {result['band']}/{result['freq']} {result['split']} seed={result['seed']} "
          f"mae={result['mae'][C.condition_key('O', 'Native5')]:.4f} gap={result['reconcile_abs_gap']:.3e} "
          f"sec={result['seconds']:.0f}", flush=True)


if __name__ == "__main__":
    main()
