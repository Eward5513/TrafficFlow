"""Two independent reloads, full-road captures and day shards. Only the opened worker can finish."""
import os
from pathlib import Path
import time

import numpy as np
import torch

import data_root as dr
import experiment_index as index
import task_runtime as rt
from MSTT import run_contract as contract
from MSTT.frozen.evaluation import check, pack
from MSTT.frozen.protocol import teacher
from MSTT.frozen.windows import inputs, slices, windows
from MSTT.monitoring import RunMonitor
from MSTT.train import mstt_locations, resolve_output_root
from MSTT.trainer import (TaskRun, _save_split, assert_model_checkpoint_matches, load_checkpoint,
                          train_task, write_checkpoint_comparison)
from .protocol import (BEST, COUNTS, DAYS, RATE, SEEDS, TASK, digest, heartbeat, opening, read, record,
                       replay, require, settings, sha, stable, update, work)
from .training import PROBES, check_checkpoint, verify_history


def locations(state, job):
    cfg = settings(state, job)
    paths = mstt_locations(cfg, TASK, RATE, resolve_output_root(cfg))
    require(paths["temp_run"] == work(job) and str(paths["result_rel"]) == job["result_rel"]
            and not paths["official_run"].exists() and not paths["smoke"], paths)
    cfg["official_output_root"] = str(paths["official_base"].relative_to(dr.output_root()))
    cfg["output_root"] = cfg["official_output_root"]
    return cfg, paths["write_base"]


def fit(state, job):
    cfg, base = locations(state, job)
    if not (work(job)/"selection.json").exists():
        train_task(cfg, task=TASK, rate=RATE, output_root=base)
    selection = winners(work(job), job)
    epochs = selection["epochs"]
    update(state, job["key"], f"100 轮训练完成，高半主副轮 {epochs['I']+1}/{epochs['J']+1}，尚未开放测试")
    evaluate(state, job, "validation")


def winners(root, job):
    saved = read(root/"selection.json")
    rows = contract.history_rows(root)
    require(saved["job"] == job and verify_history(rows) == saved["epochs"]
            and contract.training_evidence(root, rows, 100, job["run_id"])[0], job)
    for field, name in (("last", "last_checkpoint.pt"), ("history", "training_history.json"),
                        ("initial", "initialization.json"), ("config", "resolved_config.json"),
                        ("monitor", "fit_monitor.json")):
        require(sha(root/name) == saved[field], name)
    cfg = read(root/"resolved_config.json")
    for role, name in {**BEST, "last": "last_checkpoint.pt"}.items():
        ck = load_checkpoint(root/name, map_location="cpu")
        check_checkpoint(ck, cfg)
        if role != "last":
            require(sha(root/name) == saved["winners"][role] and ck["epoch"] == saved["epochs"][role], name)
        else:
            require(ck["epoch"] == 99 and ck["history"] == rows and ck["rng_state"]["cuda"]
                    and ck["scheduler_state_dict"] and ck["optimizer_state_dict"]["state"], name)
    require(all(r["initialization"] == saved["initial"] for r in rows), "initialization")
    for epoch in PROBES:
        probe = read(root/f"monitoring/high703/epoch_{epoch:03}.json")
        require(probe["epoch"] == epoch and probe["train"] and probe["n"] == 16*703*4
                and max(probe["delta"]) < 2e-5 and probe["pre_clip"] > 0
                and set(probe["outputs"]) == {"final_pred", "raw_pred"}
                and all(z["low_max"] == 0 < z["high_max"] for z in probe["outputs"].values())
                and set(probe["parameters"]) == set(cfg["high703"]["parent_shapes"]), epoch)
    return saved


def forward(model, args):
    x, tod, dow, rest = args
    output = model.forward_with_aux(x, tod, dow, day_type=rest)
    proj = model.projection
    states = [output[k].float()*proj.target_std+proj.target_mean for k in ("final_pred", "raw_pred")]
    return torch.stack(states, -2), output["correction_weights"]


def benchmark(e, f, args, high):
    def both():
        a, b = forward(e, args)[0][..., 0, :], forward(f, args)[0][..., 0, :]
        a[:, high] += .5*(b[:, high]-a[:, high])
        return a
    result = {}
    for label, call in (("E", lambda: forward(e, args)[0][..., 0, :]), ("E+F", both)):
        for _ in range(5):
            call()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        times = []
        for _ in range(20):
            tick = time.perf_counter()
            call()
            torch.cuda.synchronize()
            times.append((time.perf_counter()-tick)*1000)
        result[label] = dict(ms=times, median=float(np.median(times)), peak=torch.cuda.max_memory_allocated(),
                             additional=torch.cuda.max_memory_allocated()-start)
    return dict(timings=result, uuid=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(),
                warmup=5, trials=20, batch=32, precision="FP32", input="validation seed 42 first batch",
                scope="device inputs, full forward and physical pair, E+F includes high EQ, excludes prior and I/O")


def capture(run, job, split, selected, *, validate=check_checkpoint):
    nets = {}
    same = selected["epochs"]["I"] == selected["epochs"]["J"]
    run.capture_predictions = True
    run.capture_root = rt.task_cache_dir(job["run_id"])/"capture"
    for role, name in BEST.items():
        ck = load_checkpoint(run.run_dir/name, map_location="cpu")
        validate(ck, run.config)
        assert_model_checkpoint_matches(ck, run.model_config.to_dict())
        net = run.build_model()
        net.load_state_dict(ck["model_state_dict"], strict=True)
        net.eval().requires_grad_(False)
        nets[role] = net
        if role == "J" and same:
            require(all(torch.equal(v, nets["I"].state_dict()[k]) for k, v in net.state_dict().items()), name)
            _save_split(run, split, metrics, payload, False, output_dir=run.run_dir/"by_loss", seed_archives=False)
            continue
        run.capture_sha = selected["winners"][role]
        run.capture_role = "inflow" if role == "I" else "by_loss"
        metrics, payload = run.evaluate(net, split)
        require(metrics["sample_count"] == COUNTS[split] and metrics["effective_count"] == COUNTS[split]*run.high_index.numel(), role)
        _save_split(run, split, metrics, payload, True, output_dir=run.run_dir if role == "I" else run.run_dir/"by_loss")
    return nets


def archived(root, identity, role, d, split, seed):
    path = root/"predictions"/f"seed_{seed}"/(split+".npz")
    require(read(path.with_suffix(".identity.json")) ==
            dict(run_id=identity["run"], checkpoint_sha256=identity["checkpoint"], checkpoint_role=role,
                 split=split, seed=seed, sample_count=len(d)), path)
    with np.load(path) as a:
        require(len(a.files) == len(set(a.files)) and np.array_equal(a["y_raw"], d.y_raw), path)
        for k in ("sample_index", "day_index", "target_slot", "window_start_slot"):
            require(np.array_equal(a[k], np.arange(len(d)) if k == "sample_index" else getattr(d, k)), (path, k))
        return np.stack([a[k][:, 0] for k in ("pred_raw", "raw_pred_physical")], -2), a["correction_weights"][:, 0]


def paired(run, state, job, split, seed, nets, selected):
    identity = state["inputs"][job["freq"]]
    d = windows(run.config, identity, split, seed)
    high = run.high_index.cpu().numpy()
    x, y = d.x_raw[:, -1, :, 0], d.y_raw[:, 0]
    require(np.isfinite(y).all() and np.all((x >= 0) & (x <= y[..., 0])) and np.equal(x, np.floor(x)).all(), "X")
    qc, data, files, stats = {}, {}, {}, {}
    for label, net in nets.items():
        if label == "J" and selected["epochs"]["I"] == selected["epochs"]["J"]:
            stats[label] = stats["I"]
            continue
        baseline = label == "E"
        root = Path(identity["file"]).parent if baseline else run.run_dir
        if label == "J":
            root = root/"by_loss"
        tag = identity if baseline else dict(run=job["run_id"], checkpoint=selected["winners"][label])
        predfile = root/"predictions"/f"seed_{seed}"/(split+".npz")
        repeated = [forward(net, inputs(d, sl)) for sl in slices(len(d), 32)]
        replayed, weights = (torch.cat(values).cpu().numpy() for values in zip(*repeated))
        del repeated
        if baseline and not predfile.exists():
            pair, coef = replayed, weights
            qc["E_source"] = "strict checkpoint replay"
        else:
            pair, coef = archived(root, tag, "by_loss" if label == "J" else "inflow", d, split, seed)
            qc[label+"_pair"] = check(replayed-pair)
            qc[label+"_weights"] = check(weights-coef)
            if baseline:
                qc["E_source"] = sha(predfile)
            else:
                files[str(predfile.relative_to(run.run_dir))] = sha(predfile)
        require(pair.shape == (len(d), 1406, 2, 4) and coef.shape == (len(d), 1406, 4)
                and np.isfinite(pair).all() and np.isfinite(coef).all() and coef.min() >= 0, label)
        qc[label+"_mass"] = check(coef.sum(-1, dtype=float)-1, 1e-6)
        v = pair[..., 0, :].astype(float)
        qc[label+"_conservation"] = check(v[..., 3]-v[..., 2]-v[..., 0]+v[..., 1], 1e-3)
        err = np.abs(pair.astype(float)-y[..., None, :])
        mae = (err if baseline else err[:, high]).mean((0, 1))
        values = np.array([mae[0, 0], mae[0].mean()+.5*mae[1].mean()])
        stats[label] = values.tolist()
        ref = read(root/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
        qc[label+"_metrics"] = check(values-[ref["inflow_mae"], ref["objective_loss"]], 2e-5)
        if not baseline and split == "validation":
            r = contract.history_rows(run.run_dir)[selected["epochs"][label]]
            prefix = f"validation_seed_{seed}_"
            qc[label+"_selection"] = check(values-[r[prefix+"inflow_mae"], r[prefix+"objective_loss"]], 2e-5)
        if label != "J":
            key = "E" if baseline else job.get("arm", "F")
            data[key], data[key+"c"] = pair, coef
    points = {}
    for i, day in enumerate(DAYS[split]):
        sl = slice(i*277, (i+1)*277)
        rel = f"{split}/{seed}/{day}.npz"
        points[rel] = pack(replay(job, split)/rel, dict(x=x[sl], y=y[sl], slot=d.target_slot[sl], rest=d.day_type[sl],
            dow=d.day_index[sl], day=day, seed=seed, sample=np.arange(len(d))[sl], dataset=job["dataset_id"],
            split=split, run=job["run_id"], **{k: v[sl] for k, v in data.items()}))
    return dict(seed=seed, windows=len(d), qc=qc, values=stats, files=files, points=points)


def finish(run, job, model, selection, token, elapsed, *, code_env="HIGH703_CODE"):
    root = run.run_dir
    history = contract.history_rows(root)
    val, test, packed = [], [], []
    for folder in (root, root/"by_loss"):
        val.append(read(folder/"validation_metrics.json"))
        test.append(read(folder/"test_metrics.json"))
        packed.append(dict(sampling_metrics=read(folder/"test_sampling_metrics.json")))
    write_checkpoint_comparison(root, history=history, inflow_applicable=True,
        inflow_validation=val[0], loss_validation=val[1], inflow_test=test[0], loss_test=test[1],
        inflow_test_packed=packed[0], loss_test_packed=packed[1],
        same_epoch=selection["epochs"]["I"] == selection["epochs"]["J"])
    meta = read(root/"run_metadata.json")
    sealed = read(root/"fit_monitor.json")
    if not contract.monitoring_ok(root, run.config, job["run_id"])[0]:
        monitor = RunMonitor(run, model, train_data_sha256=meta["data_file_sha256"])
        try:
            monitor.prepare(snapshot_init=False, rewrite_manifest=False)
            monitor.finish_stack(model, sealed)
        finally:
            monitor.close()
    meta.update(checkpoint_selection=run.config["checkpoint_selection"],
                secondary_selection=run.config["secondary_selection"], metric_scope=run.config["metric_scope"],
                opening=token, test_code=os.environ[code_env], final_seconds=elapsed,
                selection=selection, scoring_peak_bytes=torch.cuda.max_memory_allocated())
    record(root/"run_metadata.json", meta)
    cfg = read(root/"resolved_config.json")
    status = contract.final_status(root, config=cfg, meta=meta, rows=history, epochs=100, run_id=job["run_id"],
                                   include_acceptance=False)
    require(not status["missing"], status)
    status["counts"] = COUNTS
    contract.accept_run(root, config=cfg, rows=history, status=status)
    require(contract.assess_run(root, run_id=job["run_id"], epochs=100)["phase"] == "complete", root)


@torch.no_grad()
def evaluate(state, job, split):
    start = time.perf_counter()
    key, root, audit = job["key"], work(job), replay(job, split)
    selected = winners(root, job)
    require(split in ("validation", "test"), split)
    token = opening(state, job) if split == "test" else None
    cfg, base = locations(state, job)
    # The sealed level-4 best-checkpoint probes index the original train windows.
    # Only the post-opening worker needs them. The test loader stays behind test_guard.
    splits = ("train", "validation") if split == "test" else ("validation",)
    run = TaskRun(cfg, task=TASK, rate=RATE, output_root=base, splits=splits)
    require(run.run_dir == root and cfg["high703"] == read(root/"resolved_config.json")["high703"], root)
    identity = state["inputs"][job["freq"]]
    e = teacher(cfg, run.graph, run.mean_y, run.std_y, identity).to(run.device)
    if split == "test":
        parent = Path(identity["file"]).parent
        verdict = contract.assess_run(parent, run_id=identity["run"], epochs=100)
        require(verdict["phase"] == "complete" or (verdict["phase"] == "finish" and
                set(verdict["missing"]) <= {"archives_root"}), verdict)
    nets = capture(run, job, split, selected)
    if split == "validation":
        t = run.high_table
        pack(audit/"network.npz", dict(road_id=t["road_ids"], cls=t["road_class_id"], decile=t["flow_decile"],
                                     train_mean=t["train_mean_inflow"], high=t["road_class_id"] >= 2))
        if not (audit/"cost.json").exists():
            record(audit/"cost.json", benchmark(e, nets["I"], inputs(run.datasets[split], slice(0, 32)), run.high_index))
    rows = []
    for seed in SEEDS:
        heartbeat(key, stage=split, seed=seed)
        rows.append(paired(run, state, job, split, seed, dict(E=e, **nets), selected))
    stats = {}
    for k in ("E", "I", "J"):
        v = np.asarray([r["values"][k] for r in rows])
        stats[k] = dict(mean=v.mean(0).tolist(), std=v.std(0, ddof=1).tolist())
    elapsed = time.perf_counter()-start
    if split == "test":
        with torch.enable_grad():
            finish(run, job, nets["I"].requires_grad_(True), selected, token, elapsed)
    record(audit/(split+".json"), dict(job=job, seeds=SEEDS, rows=rows, stats=stats, missing=0,
            selection=selected, opening=token, seconds=elapsed, utc=index.timestamp(), code=os.environ["HIGH703_CODE"]))
    update(state, key, f"{split} 主副重载与逐点回放通过，{5*COUNTS[split]} 窗", stage=split)
