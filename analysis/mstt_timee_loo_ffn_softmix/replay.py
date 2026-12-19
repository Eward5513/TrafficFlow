"""One leased GPU process per frequency and reference, panel or split/seed job."""
from pathlib import Path
import os
import sys
import time
from zipfile import BadZipFile

from MSTT.utils.threads import apply_thread_cap
apply_thread_cap()

import numpy as np
import torch

from data_root import parse_canonical_run, sampling_window_root
from MSTT import run_contract
from MSTT.time_calendar import _day_index
from MSTT.trainer import TaskRun, assert_road_class_checkpoint, assert_run_dir_matches
from .common import PROTOCOL, SEEDS, arrays, locate, read, require, table, write
from .routing import Candidates, Reassembly, reference_weights


def batch(ds, idx, device):
    return {key: torch.as_tensor(np.array(getattr(ds, key)[idx]), device=device)
            for key in ("x", "x_raw", "y_raw", "day_index", "target_slot", "window_start_slot", "day_type")}


def dates(run, split, ds):
    return np.asarray(run.package["days"][split])[_day_index(ds.window_start_slot)]


def chunks(ds):
    for i in range(0, len(ds), 32):
        yield np.arange(i, min(len(ds), i+32))


def archive(root, split, seed, ds):
    path = root / "predictions" / f"seed_{seed}/{split}.npz"
    with np.load(path, allow_pickle=False) as data:
        require(np.array_equal(data["sample_index"].reshape(-1), np.arange(len(ds))), path)
        for k in ("window_start_slot", "target_slot", "day_index"):
            require(np.array_equal(data[k].reshape(-1), getattr(ds, k)), (path, k))
        require(np.array_equal(data["y_raw"], ds.y_raw), f"truth mismatch {path}")
        return {k: data[k][:, 0] for k in ("pred_raw", "raw_pred_physical") if k in data}


@torch.no_grad()
def reference(run, model, order, dest):
    ds = run.datasets["train"]
    weights = torch.cat([reference_weights(model, batch(ds, idx, run.device), order).cpu()
                         for idx in chunks(ds)]).numpy()
    road = weights.mean(0, dtype=np.float64)
    classes = np.stack([road[run.road_class_ids == c].mean(0) for c in range(4)])
    codes = ds.day_type*24 + ds.target_slot//12
    counts = np.bincount(codes, minlength=48)
    schedule = np.stack([weights[codes == i].mean(0, dtype=np.float64) if count else road
                         for i, count in enumerate(counts)])
    np.savez_compressed(dest, road=road, classes=classes, schedule=schedule, counts=counts)
    return weights


def flush_day(stem, parts):
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stem, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    parts.clear()


@torch.no_grad()
def evaluate(run, model, order, root, out, scratch, role, split, seed, train_weights):
    key = f"{role}/{split}/{seed}"
    ds = run.datasets[split]
    if seed != 42:
        ds = ds.reopen(sampling_window_root(Path(run.config["sampling_root"]), seed))
        for attr in ("target_slot", "day_index", "window_start_slot", "y_raw"):
            require(np.array_equal(getattr(ds, attr), getattr(run.datasets[split], attr)), (key, attr))
    days = dates(run, split, ds)
    truth = ds.y_raw[:, 0]
    saved = archive(root, split, seed, ds) if split != "train" else {}
    baseline = read(out / "baseline.json")
    e_path = baseline["path"]
    other, e_issue = None, baseline["reason"] if saved and role == "main" else None
    if saved and role == "main" and e_path:
        try:
            for name in (f"{split}_sampling_metrics.json", f"predictions/seed_{seed}/{split}.npz"):
                require(run_contract.sha256_file(Path(e_path)/name) == baseline["sha256"][e_path][name], name)
            candidate = archive(Path(e_path), split, seed, ds)["pred_raw"]
            metrics = read(Path(e_path) / f"{split}_sampling_metrics.json")
            require(candidate.shape == truth.shape and np.isfinite(candidate).all()
                    and metrics["sampling_seeds"] == SEEDS and
                    abs(np.mean([metrics["per_seed"][str(s)]["inflow_mae"] for s in SEEDS])
                        - metrics["mean"]["inflow_mae"]) <= PROTOCOL["metric_atol"] and
                    abs(np.abs(candidate[..., 0]-truth[..., 0]).mean(dtype=np.float64)
                        - metrics["per_seed"][str(seed)]["inflow_mae"]) < PROTOCOL["metric_atol"], "E metric")
            other = candidate[..., 0]
        except (OSError, ValueError, KeyError, IndexError, TypeError, EOFError, BadZipFile) as exc:
            e_issue = str(exc)
    refs = arrays(out / f"{role}_reference.npz")
    codes = ds.day_type*24 + ds.target_slot//12
    const = {k: torch.as_tensor(v, device=run.device, dtype=torch.float32) for k, v in
             (("road", refs["road"]), ("class", refs["classes"][run.road_class_ids]),
              ("schedule", refs["schedule"]))}
    diffs = {k: 0. for k in saved}
    identity = Reassembly(f"{out.name}/{key}")
    sums, parts, max_error, residual = np.zeros(4), [], 0., 0.
    for idx in chunks(ds):
        b = batch(ds, idx, run.device)
        c = Candidates(run, model, b, order, role == "main", context=(identity.name, idx.tolist()))
        identity.observe(c, idx)
        max_error = max(max_error, float(c.error))
        for k, tensor in zip(("pred_raw", "raw_pred_physical"), c.original):
            if k in saved:
                diff = float(np.max(np.abs(tensor.cpu().numpy() - saved[k][idx])))
                require(diff <= PROTOCOL["prediction_atol"], f"{key} {k} max diff {diff}, check order/scaler")
                diffs[k] = max(diffs[k], diff)
        if train_weights is not None:
            require(np.allclose(c.w.cpu().numpy(), train_weights[idx], rtol=0, atol=1e-6), "train reference")
        ref = dict(const, schedule=const["schedule"][codes[idx]])
        result = dict(w=c.w, y=c.truth, obs=b["x_raw"][:, -1, :, [0, 5]])
        for name, (final, raw) in c.schemes(ref):
            result[name] = torch.stack((final, raw), -2)
        if role == "main" and split != "test":
            result.update(c.sensitivity())
        block = {k: t.cpu().numpy() for k, t in result.items()}
        require(all(np.isfinite(a).all() for a in block.values()), f"nonfinite {key}")
        final, raw = block["learned"][:, :, 0], block["learned"][:, :, 1]
        residual = max(residual, float(abs(final[..., 0]-final[..., 1]+final[..., 2]-final[..., 3]).max()))
        ae, re = abs(final-truth[idx]), abs(raw-truth[idx])
        sums += [ae[..., 0].sum(dtype='d'), ae.sum(dtype='d')/4, re[..., 0].sum(dtype='d'),
                 (ae.sum(dtype='d')+.5*re.sum(dtype='d'))/4]
        block.update(sample=idx, slot=ds.target_slot[idx], rest=ds.day_type[idx], dow=ds.day_index[idx])
        if other is not None:
            block["E"] = other[idx]
        for day in dict.fromkeys(days[idx]):
            mask = days[idx] == day
            parts.append({k: v[mask] for k, v in block.items()})
            last = idx[mask][-1]
            if last+1 == len(ds) or days[last+1] != day:
                flush_day(scratch / key / f"{day}.npz", parts)
    names = ["inflow_mae", "mae", "raw_inflow_mae", "objective_loss"]
    require(residual <= PROTOCOL["conservation_atol"], (key, residual))
    metrics = dict(zip(names, sums/(len(ds)*1406)))
    errors = {}
    if saved:
        formal = read(root / f"{split}_sampling_metrics.json")
        require(formal["sampling_seeds"] == SEEDS, key)
        errors = {k: abs(v-formal["per_seed"][str(seed)][k]) for k, v in metrics.items()}
        require(max(errors.values()) <= PROTOCOL["metric_atol"], (key, errors))
    write(out / key / "replay.json", dict(windows=len(ds), points=len(ds)*1406, dates=list(dict.fromkeys(days)),
          prediction_max=diffs, truth_exact=bool(saved), forbidden_max=0, normalization_max=max_error,
          reassembly=identity.result(len(ds)),
          conservation_max=residual, metrics=metrics, difference=errors, E_issue=e_issue, E=other is not None,
          fallback_windows=int((refs["counts"][codes] == 0).sum())))
    if seed == 42 and role == "main":
        table(out / f"{split}_windows.csv", (dict(sample_index=i, date=d, target_slot=ds.target_slot[i],
              window_start_slot=ds.window_start_slot[i], weekday=ds.day_index[i], arranged_rest=ds.day_type[i])
              for i, d in enumerate(days)))


def run_job(state, freq, split, seed):
    start = time.monotonic()
    directory, out, scratch = locate(state, freq)
    if split == "test":
        require((out.parent / "frozen.json").is_file(), "validation has not been frozen")
    cfg = read(directory / "resolved_config.json")
    cfg.update(device="cuda:0")
    run = TaskRun(cfg, task="AllSpC2All", rate="p5_p15", output_root=Path(parse_canonical_run(directory)["results_root"]),
                  splits=("train", "validation") if split == "panel" else (split,))
    require(run.run_dir == directory and run.device.type == "cuda", directory)
    meta = read(directory / "run_metadata.json")
    for k in ("state_normalization_sha256", "split_manifest_sha256", "sample_counts"):
        require(run.package[k] == meta[k], f"{directory} changed {k}")
    if split == "train":
        from MSTT.data.dataset import train_data_sha256
        require(train_data_sha256(run.data_root, run.rate, run.task, run.package["days"]["train"])
                == meta["data_file_sha256"], f"{directory} changed training inputs")
    assert_run_dir_matches(directory, run.config, run.task)
    for name in run.datasets:
        if name != "test" or name in cfg["day_type_sha256"]:
            require(cfg["day_type_sha256"][name] == run.config["day_type_sha256"][name], name)
    require(cfg["calendar_sha256"] == run.config["calendar_sha256"], "calendar changed")
    net = arrays(out / "network.npz")
    require(np.array_equal(net["cls"], run.road_class_ids) and
            net["road_id"].tolist() == run.graph_info["node_ids"], directory)
    order = torch.as_tensor(net["eligible"], device=run.device)
    model = run.build_model().eval()
    winners = {}
    for role, filename in (("main", run_contract.BEST), ("loss", run_contract.LOSS)):
        path = directory / filename
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert_road_class_checkpoint(payload, run)
        epoch = payload["epoch"]+1
        winners[role] = dict(epoch=epoch, sha256=run_contract.sha256_file(path))
        snap = torch.load(directory / f"monitoring/softmix_v2/snapshots/epoch_{epoch:03d}.pt",
                          map_location="cpu", weights_only=True)
        require(snap.keys() == payload["model_state_dict"].keys() and
                all(torch.equal(t, payload["model_state_dict"][k]) for k, t in snap.items()), path)
        if split == "panel" or (role == "loss" and epoch == winners["main"]["epoch"]):
            continue
        model.load_state_dict(payload["model_state_dict"], strict=True)
        train_weights = None
        if split == "train":
            train_weights = reference(run, model, order, out / f"{role}_reference.npz")
            if role == "loss":
                continue
        root = directory if role == "main" else directory / "by_loss"
        evaluate(run, model, order, root, out, scratch, role, split, seed, train_weights)
    if split == "train":
        write(out / "winners.json", winners)
    if split == "panel":
        from .panel import panel
        panel(run, model, order, directory, out, net, winners["main"]["epoch"], batch, dates)
    seconds = time.monotonic()-start
    write(out / f"resources/{split}_{seed}.json", dict(seconds=seconds, gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_bytes=torch.cuda.max_memory_allocated(), threads=torch.get_num_threads(),
          windows_per_second=(sum(len(ds) for ds in run.datasets.values())/seconds if split != "panel" else None),
          dataset_windows={k: len(v) for k, v in run.datasets.items()}))


if __name__ == "__main__":
    run_job(read(Path(sys.argv[1])), sys.argv[2], sys.argv[3], int(sys.argv[4]))
