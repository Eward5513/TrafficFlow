"""Same-day TimeE inputs and two seed-dependent last-slot labels, in vehicles."""
from pathlib import Path

import numpy as np
import torch

from data_root import SAMPLING_SEEDS, sampling_window_root
from MSTT.config import ALL_SP_C_CHANNELS
from MSTT.data.dataset import build_loader, input_scaler
from MSTT.prediction_archive import capture_path, write_arrays, write_identity
from MSTT.time_calendar import load_calendar
from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics

N, W = 1406, 277
SLOTS = np.arange(11, 288)
UNITS = "vehicles/5min"


def check(ok, detail):
    if not ok:
        raise ValueError(f"history scalar: {detail}")


def counts(raw, full):
    x, y = raw[:, -1, :, 0], full[:, 0, :, 0]
    check(x.shape == y.shape == (W, N) and np.isfinite(y).all()
          and np.all((0 <= x) & (x <= y)) and np.array_equal(x, np.rint(x))
          and np.array_equal(y, np.rint(y)), "inflow counts")
    u = y - x
    check(np.array_equal(x + u, y), "X+U")
    return x.copy(), u


def fit(root, rate, days):
    """Both population scalers use each (training day, target slot, road) once."""
    moments = np.zeros((2, 2))
    for date in days:
        folder = root / rate / "train" / date
        with np.load(folder / "all_sp_c.npz") as a, np.load(folder / "all.npz") as b:
            check(all(np.array_equal(d["target_slot"].reshape(-1), SLOTS) for d in (a, b)), date)
            for row, v in zip(moments, counts(a["x_raw"], b["y_raw"]), strict=True):
                row += [v.sum(dtype=float), np.square(v, dtype=float).sum()]
    n = len(days) * W * N
    stats = {}
    for key, (mean, second) in zip(("observed_inflow", "unobserved_inflow"), moments/n, strict=True):
        std = np.sqrt(second - mean**2)
        check(std > 0, key)
        stats[key] = dict(target_type=key, mean=float(mean), std=float(std), ddof=0, count=n,
                          split="train", sampling_seed=42, units=UNITS, slots=[11, 287],
                          label="X" if key == "observed_inflow" else "Y-X")
    return stats


def compact(array, date):
    check(array.shape == (W, 12, N, 6) and array.dtype == np.float32
          and np.array_equal(array[1:, :-1], array[:-1, 1:]), (date, "overlapping slots"))
    day = np.concatenate((array[0, :11], array[:, -1]))
    check(np.isfinite(day).all(), date)
    return day


class Windows(torch.utils.data.Dataset):
    """Keep 288 unique slots/day in memory and slice the original 12-slot inputs."""
    def __init__(self, run, split, seed=42):
        self.split, self.seed = split, seed
        self.data_root = sampling_window_root(run.config["sampling_root"], seed)
        days = run.package["days"][split]
        self.dates = np.repeat(days, W)
        self.target_slot = np.tile(SLOTS, len(days))
        self.window_start_slot = self.target_slot - 11
        self.day_index = np.empty(len(self), dtype=np.int64)
        self.inputs = []
        self.full = np.empty((len(self), N), dtype=np.float32)
        self.observed = np.empty_like(self.full)
        self.others = {}
        calendar = load_calendar()
        mx, sx = input_scaler(self.data_root, run.rate, run.task)
        scale = run.config["scalar_target"]
        for i, date in enumerate(days):
            folder = self.data_root / run.rate / split / date
            sl = slice(i*W, (i+1)*W)
            dow = int(calendar[date]["dow"])
            self.day_index[sl] = dow
            with np.load(folder / "all_sp_c.npz") as a, np.load(folder / "all.npz") as b:
                for data in (a, b):
                    check(np.array_equal(data["target_slot"].reshape(-1), SLOTS)
                          and np.array_equal(data["window_start_slot"].reshape(-1), SLOTS-11)
                          and np.all(data["day_index"].reshape(W) == dow), folder)
                check(tuple(a["channels"].tolist()) == ALL_SP_C_CHANNELS, folder)
                z = compact(a["x"], date)
                raw = a["x_raw"]
                physical = compact(raw, date)
                truth = b["y_raw"]
                self.observed[sl], _ = counts(raw, truth)
                self.full[sl] = truth[:, 0, :, 0]
                del raw
            check(np.max(np.abs(z*sx+mx-physical)) < 1e-3, (folder, "input scaler"))
            self.inputs.append((torch.from_numpy(z), torch.from_numpy(physical)))
        target = self.observed if scale["label"] == "X" else self.full - self.observed
        self.y_raw = target[:, None, :, None]
        self.y = (self.y_raw-np.float32(scale["mean"]))/np.float32(scale["std"])
        check(len(self) == run.package["sample_counts"][split], split)
        if split == "train":
            check(seed == 42 and scale["count"] == target.size and np.allclose(
                [target.mean(dtype=float), target.std(dtype=float)], [scale["mean"], scale["std"]],
                rtol=1e-12, atol=1e-12), scale)

    def __len__(self):
        return len(self.dates)

    def __getitem__(self, i):
        day, start = divmod(i, W)
        z, raw = self.inputs[day]
        return dict(x=z[start:start+12], x_raw=raw[start:start+12],
                    y=torch.from_numpy(self.y[i]), y_raw=torch.from_numpy(self.y_raw[i]),
                    day_index=torch.tensor(self.day_index[i]), window_start_slot=torch.tensor(start),
                    target_slot=torch.tensor(start+11), sample_index=torch.tensor(i))


def evaluate(run, split, one):
    """The common sampler assumes identical targets. Here only Y and keys are shared."""
    from MSTT.time_calendar import attach

    loader = run.loaders[split]
    base = loader.dataset
    predictions = {}
    for seed in SAMPLING_SEEDS:
        if seed == base.seed:
            single = loader
        else:
            if seed not in base.others:
                other = attach(Windows(run, split, seed), split)
                for field in ("dates", "target_slot", "window_start_slot", "day_index", "day_type", "full"):
                    check(np.array_equal(getattr(other, field), getattr(base, field)), (split, seed, field))
                base.others[seed] = build_loader(other, batch_size=loader.batch_size, shuffle=False, seed=42)
            single = base.others[seed]
        predictions[str(seed)] = one(single)
    summary = aggregate_sampling_metrics({s: p["metrics"] for s, p in predictions.items()})
    metrics = {**predictions["42"]["metrics"], **summary["mean"]}
    return dict(metrics=metrics, sampling_metrics=summary, sampling_predictions=predictions)


def capture(run, loader, split, packed):
    d = loader.dataset
    for field in ("day_index", "target_slot", "window_start_slot", "y_raw"):
        check(np.array_equal(packed[field], getattr(d, field)), field)
    check(np.array_equal(packed["sample_index"], np.arange(len(d))), split)
    path = capture_path(run.capture_root or run.run_dir/"_capture", run.capture_role, run.capture_sha, split, d.seed)
    identity = dict(run_id=run.config["run_id"], checkpoint_sha256=run.capture_sha,
                    checkpoint_role=run.capture_role, seed=d.seed, split=split, sample_count=len(d),
                    dataset_id=run.config["dataset_id"], target_type=run.task.target_type, units=UNITS)
    write_arrays(path, dict(packed, dates=d.dates, day_type=d.day_type, nodes=np.asarray(run.graph_info["node_ids"])))
    write_identity(path, identity)
    return dict(identity, prediction_file=str(path))


def record_update(run, model, before, step):
    from reimplementation.common.utils.atomic_io import atomic_write_json

    rows = {}
    for name, p in model.named_parameters():
        check(p.requires_grad and p.grad is not None, name)
        rows[name] = dict(postclip_grad=float(p.grad.norm()), update=float((p.detach()-before[name]).norm()),
                          elements=p.numel())
        check(np.isfinite(list(rows[name].values())).all(), name)
    atomic_write_json(Path(run.run_dir)/f"scalar_step_{step}.json", rows)
