"""Frozen replay of the two calendar conditions R and H on one Adaptive32 checkpoint (CPU, one sampling seed).

Same contract as the previous audit's replay: eval mode, ``strict=True``, ``inference_mode``, one forward hook on
``embedding.dow_embedding`` removed in ``finally``, and a parameter hash checked before and after. The hook receives the
real date of every window (windows never cross midnight in this data; the check below enforces it) and picks the vector
per window, so a Sunday that is a makeup workday and a Sunday that is a holiday get different vectors.

  R  the two centroids of the plain weekend grouping, chosen by the official arrangement
  H  the two centroids recomputed from the official arrangement, chosen by the official arrangement

O (the seven DOW rows) and W (the plain weekend centroids) are already in the previous audit's shards and are not
recomputed; this shard only stores what is new. Only windows whose arrangement label differs from the plain weekend
label are forwarded for R, because the two conditions are identical on every other window; the report copies W there.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from analysis.mstt_ad32_p5_p35_day_dow_audit import replay as OLD
from analysis.mstt_workday_holiday_cpu_audit import common as C

DECILES = 10


def relabel_dates(split: str) -> list[str]:
    return [row["date"] for row in (C.calendar_row(d, split) for d in C.split_dates()[split]) if row["relabelled"]]


def score(args) -> dict:
    torch = OLD.torch_setup()
    import numpy as np

    from MSTT.data.dataset import time_features
    from MSTT.trainer import move_batch

    started = time.time()
    run, model, run_dir = OLD.open_model(args.freq, args.model_band)
    checkpoint_hash = C.sha256_file(run_dir / "best_checkpoint.pt")
    dow = model.embedding.dow_embedding
    table = dow.weight.detach().float().cpu().numpy()
    deciles, _mean = OLD.road_deciles(args.freq, args.model_band)
    onehot = np.zeros((deciles.shape[0], DECILES))
    onehot[np.arange(deciles.shape[0]), deciles] = 1.0
    dataset = OLD.open_dataset(run, args.freq, args.model_band, args.split, args.seed)
    date_index = OLD.window_dates(dataset)
    dates = C.split_dates()[args.split]
    if int(date_index.max()) + 1 != len(dates):
        raise SystemExit(f"window day count {int(date_index.max()) + 1} != manifest {len(dates)}")
    rows = [C.calendar_row(d, args.split) for d in dates]
    plain = np.asarray([r["plain_weekend"] for r in rows])
    arranged = np.asarray([r["arranged_rest"] for r in rows])
    dow_of = np.asarray([r["dow"] for r in rows])
    weekday = np.asarray(dataset.day_index, dtype=np.int64)
    if not np.array_equal(weekday, dow_of[date_index]):
        raise SystemExit("dataset day_index does not match the calendar weekday of the manifest date")
    relabelled = plain != arranged
    changed_windows = int(relabelled[date_index].sum())
    train = C.split_dates()["train"]
    rest_of = {d: C.calendar_row(d, "train")["arranged_rest"] for d in train}
    plain_of = {d: C.calendar_row(d, "train")["plain_weekend"] for d in train}
    cent_w, counts_w = C.centroids(table, train, plain_of)
    cent_h, counts_h = C.centroids(table, train, rest_of)
    vectors = {"R": (cent_w[0], cent_w[1]), "H": (cent_h[0], cent_h[1])}
    identical = {name: bool(np.allclose(work, rest)) for name, (work, rest) in vectors.items()}
    needed = [name for name in ("R", "H") if not identical[name]]
    param_hash = OLD._param_hash(model)
    all_idx = np.arange(len(dataset))
    target = {"R": np.flatnonzero(relabelled[date_index]), "H": all_idx}
    store = {name: {"abs": np.zeros(len(dataset)), "sig": np.zeros(len(dataset)),
                    "dabs": np.zeros((len(dataset), DECILES)), "dsig": np.zeros((len(dataset), DECILES)),
                    "sh_sig": np.zeros(len(dataset)), "sh_abs": np.zeros(len(dataset)),
                    "dsh": np.zeros((len(dataset), DECILES)), "pred_sum": np.zeros(len(dataset))}
             for name in ("R", "H")}
    from torch.utils.data import default_collate

    def hook_for(name: str, index: np.ndarray):
        choice = arranged[date_index[index]]
        chosen = np.stack([vectors[name][int(c)] for c in choice]).astype(np.float32)
        tensor = torch.tensor(chosen)

        def hook(module, inputs, output):
            if tuple(inputs[0].shape) != (len(index), model.config.input_window):
                raise RuntimeError(f"dow index shape {tuple(inputs[0].shape)} is not one date per window")
            if int(inputs[0].min()) < 0 or int(inputs[0].max()) > 6:
                raise RuntimeError("dow index outside 0..6")
            return tensor[:, None, :].expand_as(output).clone()

        return hook

    with torch.inference_mode():
        for name in needed:
            idx = target[name]
            for lo in range(0, len(idx), args.batch_size):
                ids = idx[lo:lo + args.batch_size]
                batch = move_batch(default_collate([dataset[int(i)] for i in ids]), run.device)
                tod, wk = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
                handle = dow.register_forward_hook(hook_for(name, ids))
                try:
                    out = model.forward_with_aux(batch["x"], tod, wk, observed_raw=batch.get("x_raw"))["final_pred"]
                finally:
                    handle.remove()
                physical = run.criterion.denormalize(out.float().unsqueeze(1))[:, 0, :, 0].double().numpy()
                true = batch["y_raw"][:, 0, :, 0].double().numpy()
                err = physical - true
                st = store[name]
                st["abs"][ids] = np.abs(err).sum(1)
                st["sig"][ids] = err.sum(1)
                st["dabs"][ids] = np.abs(err) @ onehot
                st["dsig"][ids] = err @ onehot
                st["pred_sum"][ids] = physical.sum(1)
    if OLD._param_hash(model) != param_hash or C.sha256_file(run_dir / "best_checkpoint.pt") != checkpoint_hash:
        raise SystemExit("replay changed the model parameters or the checkpoint file")
    roads = int(deciles.shape[0])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"date_index": date_index, "plain_weekend": plain, "arranged_rest": arranged, "deciles": deciles,
              "window_index": all_idx}
    for name in ("R", "H"):
        for key, value in store[name].items():
            arrays[f"{name}__{key}"] = value
    np.savez(out.with_suffix(".npz"), **arrays)
    result = {
        "status": "complete", "code_version": C.CODE_VERSION, "model_band": args.model_band, "freq": args.freq,
        "split": args.split, "seed": args.seed, "windows": int(len(dataset)), "roads": roads,
        "changed_windows": changed_windows, "relabelled_dates": relabel_dates(args.split),
        "conditions_forwarded": needed, "identical_vectors": identical,
        "centroid_counts_W": counts_w, "centroid_counts_H": counts_h,
        "centroid_distance_W": float(np.linalg.norm(cent_w[0] - cent_w[1])),
        "centroid_distance_H": float(np.linalg.norm(cent_h[0] - cent_h[1])),
        "centroid_shift_work": float(np.linalg.norm(cent_h[0] - cent_w[0])),
        "centroid_shift_rest": float(np.linalg.norm(cent_h[1] - cent_w[1])),
        "checkpoint_sha256": checkpoint_hash, "run_dir": run_dir.as_posix(),
        "seconds": time.time() - started, "threads": C.thread_snapshot(),
    }
    C.write_json(out.with_suffix(".json"), result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", required=True, choices=C.FREQS)
    parser.add_argument("--model-band", required=True, choices=C.BANDS)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", required=True)
    result = score(parser.parse_args())
    print(f"[replay] {result['model_band']}/{result['freq']} {result['split']} seed={result['seed']} "
          f"forwarded={result['conditions_forwarded']} changed_windows={result['changed_windows']} "
          f"sec={result['seconds']:.0f} threads={result['threads']}", flush=True)


if __name__ == "__main__":
    main()
