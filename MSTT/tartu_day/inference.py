"""Strict best-weight inference. No optimizer, fit, monitor, or non-test loader."""
from types import SimpleNamespace

import numpy as np

from dataset.city_training.windows import scales, normalize
from dataset.city_training.contract import info
from experiment_archive import identifier, read, record, require, sha
import experiment_index as idx
from MSTT.city_reconstruction import inputs
from MSTT.city_reconstruction.protocol import package
from .protocol import (DAYS, SEEDS, N, DS, KEY, MODELS, official, run_path, scratch, schedule, truth)


def evidence(seed):
    result = []
    key = sha(schedule())
    for day in DAYS:
        (item,) = [v for v in read(official("observations") / day / "units.json") if v["seed"] == seed]
        require(item["date"] == day and item["schedule_sha256"] == key
                and item["calendar"] == inputs.city_meta("tartu")["calendar"][day], day)
        result.append(item)
    return result


def marker(model, seed):
    return scratch() / "predictions" / sha(schedule()) / model / f"{seed}.json"


def pending(model):
    return [s for s in SEEDS if not marker(model, s).exists()]


class TestWindows(inputs.Windows):
    """Share the original sample layout, keeping the supplement outside the training cache."""
    def __init__(self, job, seed):
        import torch
        self.days, self.seed = DAYS, seed
        self.arrays, self.evidence = [], evidence(seed)
        sx, sy, fit = scales(package("tartu"), DS, KEY)
        require(fit == read(schedule())["fit"], "fit fingerprint")
        for day, item in zip(DAYS, self.evidence, strict=True):
            path = official("observations") / day / f"seed_{seed}.npz"
            require(info(path) == item["file"] and sha(truth(day)) == item["truth_sha256"], path)
            with np.load(path) as f, np.load(truth(day)) as t:
                require(f["date"] == day and f["seed"] == seed and f["schedule_sha256"] == item["schedule_sha256"]
                        and f["vehicle_sha256"] == item["vehicle_sha256"] and f["edge_ids"].tolist() ==
                        t["edge_ids"].tolist() == inputs.city_meta("tartu")["ids"]
                        and np.array_equal(f["window_start_slot"], np.arange(277))
                        and np.array_equal(f["target_slot"], np.arange(11, 288)), path)
                x, raw, y = f["x"], f["x_raw"], t["full_raw"][11:]
            require(inputs.digest(x) == item["x_day"] and inputs.digest(raw) == item["raw_day"]
                    and inputs.digest(y) == item["y_day"] and np.array_equal(normalize(raw, sx), x), path)
            values = dict(x=x, x_raw=raw, y=normalize(y, sy), y_raw=y)
            self.arrays.append({name: torch.from_numpy(np.ascontiguousarray(
                value[..., :len(job["input_channels" if name.startswith("x") else "target_channels"])]))
                for name, value in values.items()})


def load(model, src, folder):
    import torch
    from MSTT.city_reconstruction import models as native
    from reimplementation.common.utils.checkpoint import load_checkpoint
    root = run_path(model)
    require(sha(root / "resolved_config.json") == src["config"] and sha(root / "selection.json") == src["selection"]
            and sha(root / "best_checkpoint.pt") == src["main"]["sha256"], root)
    job = read(root / "resolved_config.json")
    task = native.task_spec(job["task"])
    t = package("tartu")
    meta = inputs.city_meta("tartu")
    _, sy, fit = scales(t, DS, KEY)
    mean, std = (v[:task.out_channels] for v in sy)
    run = SimpleNamespace(model_name=model, timee=model == "MSTT", stae=model == "staeformer", config=job,
        num_nodes=N, ids=meta["ids"], task=task, device=torch.device("cuda:0"), run_dir=folder,
        channel_names=job["target_channels"])
    require(job["precision"] == "fp32" and not job["allow_tf32"]
            and (job["eval_batch_size"], job["eval_microbatch"]) ==
            [(32, 8), (6, 6), (64, 64)][MODELS.index(model)], model)
    if run.timee:
        graph, g = native.load_r_graph(t/"graph/r_graph.npz", r_nodes_path=t/"graph/r_nodes.csv",
            window_node_mapping=t/"shared/node_mapping.csv", expected_nodes=N, direction=job["spatial_direction"])
        require(g["node_ids"] == run.ids and g["graph_sha256"] == meta["graph_sha256"], "graph")
        net = native.trainer.MSTT(native.trainer.model_config(job, task), graph, target_mean=mean, target_std=std)
        net.blocks[0].checkpoint_residuals = job["checkpoint_residuals"]
        net.blocks[0].temporal.pack_sequence_pairs = N * job["batch_size"] > 65535
        require(task.in_channels == 6 and task.out_channels == 4 and len(net.embedding.value_mlps) == 4
                and net.embedding.auxiliary_gate is not None and net.io_gate is None and not net.routed
                and not net.projection.joint_obs_lower_bound and job["time_layout"] == "tod_jointhour"
                and job["conservation_mode"] == "projected" and job["spatial_attention"] == "global", model)
        run.criterion = native.trainer.RawScaleLoss(mean, std, kind=job["loss"]).to(run.device)
    else:
        require(task.in_channels == task.out_channels == 1, model)
        net = (native.stae if run.stae else native.stid).build_model(job)
        if run.stae:
            for layer in net.attn_layers_s:
                require(layer.attn.head_dim == 38 and not layer.attn.mask, model)
                layer.attn.efficient_global = True
            run.criterion = native.HuberRawLoss(mean, std, job["huber_delta"])
        else:
            require(net.time_series_emb_layer.in_channels == 36, model)
            run.criterion = native.MAERawLoss(mean, std)
    saved = load_checkpoint(root / "best_checkpoint.pt", map_location="cpu")
    require(saved["epoch"] == src["main"]["epoch"] and saved["best_metric"] == src["main"]["value"]
            and saved["config"] == job and saved["code_version"] == src["peak"]["code"]
            and saved["data_file_sha256"] == job["package_sha256"] and saved["seed"] == 42
            and saved["graph_sha256"] == (meta["graph_sha256"] if run.timee else "")
            and saved["normalization_sha256"] == fit["target_scaler_sha256"]
            and saved["model_parameter_count"] == sum(p.numel() for p in net.parameters()), root)
    net.load_state_dict(saved["model_state_dict"], strict=True)
    run.model = net.requires_grad_(False).eval().to(run.device)
    require(all(v.dtype == torch.float32 and not v.requires_grad for v in net.parameters()), model)
    return run


def predict(model, src, folder, guard, confirm_resident):
    import torch
    from MSTT.city_reconstruction.training import score
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    require(str(torch.__version__) == src["peak"]["torch"] and torch.version.cuda == src["peak"]["cuda"]
            and not torch.is_autocast_enabled() and not torch.backends.cuda.matmul.allow_tf32, model)
    torch.cuda.reset_peak_memory_stats()
    guard()
    run = load(model, src, folder)
    confirm_resident()
    guard()
    record(folder / "loaded.json", dict(model=model, strict=True, checkpoint=src["main"], precision="fp32",
           amp=False, tf32=False, test_only=True, time=idx.timestamp(), code=idx.head()))
    class Loader(torch.utils.data.DataLoader):
        def __iter__(self):
            for i, batch in enumerate(super().__iter__()):
                guard()
                if i % 10 == 0 or i+1 == len(self):
                    print(idx.timestamp(), model, self.dataset.seed, "forward", i+1, len(self), flush=True)
                yield batch
    for seed in pending(model):
        data = TestWindows(run.config, seed)
        loader = Loader(data, batch_size=run.config["eval_batch_size"], shuffle=False, drop_last=False, num_workers=0)
        with torch.no_grad():
            metrics = score(run, loader, "test", seed, src["main"])
        path = folder / f"predictions/seed_{seed}/test.npz"
        require(metrics["points"] == N*554 and metrics["tail"] == 554 % loader.batch_size and
                not marker(model, seed).exists(), path)
        record(marker(model, seed), dict(model=model, seed=seed, native=metrics, file=info(path),
               path=str(path.relative_to(scratch())), input_sha256=identifier(data.evidence),
               schedule_sha256=sha(schedule()), checkpoint=src["main"], code=idx.head(),
               peak_mib=torch.cuda.max_memory_allocated()/2**20, reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        print(idx.timestamp(), model, seed, "completed", metrics["inflow_mae"], flush=True)
    torch.cuda.synchronize()
