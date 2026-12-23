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
from MSTT.frozen.evaluation import pack
from MSTT.high703.evaluation import capture, finish, paired
from MSTT.frozen.protocol import teacher
from MSTT.train import mstt_locations, resolve_output_root
from MSTT.trainer import TaskRun, load_checkpoint, train_task
from .protocol import (BEST, COUNTS, RATE, SEEDS, TASK, digest, heartbeat, opening, read, record,
                       replay, require, settings, sha, update, work)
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
    update(state, job["key"], f"100 轮训练完成，责任组主副轮 {epochs['I']+1}/{epochs['J']+1}，尚未开放测试")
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
        probe = read(root/f"monitoring/flow12/epoch_{epoch:03}.json")
        require(probe["epoch"] == epoch and probe["train"] and probe["n"] == 16*job["roads"]*4
                and max(probe["delta"]) < 2e-5 and probe["pre_clip"] > 0
                and set(probe["outputs"]) == {"final_pred", "raw_pred"}
                and all(z["outside_max"] == 0 < z["inside_max"] for z in probe["outputs"].values())
                and set(probe["parameters"]) == set(cfg["flow_specialist"]["parent_shapes"]), epoch)
        path = root/f"monitoring/flow12/grad_{epoch:03}.npz"
        require(sha(path) == probe["gradients"], path)
        mask = np.zeros(1406, dtype=bool)
        mask[read(root/"initialization.json")["supervised"]] = True
        with np.load(path) as gradients:
            for k in ("final_pred","raw_pred"):
                v = gradients[k]
                require(v.shape == (16,1,1406,4) and np.isfinite(v).all() and mask.sum() == job["roads"]
                        and not np.any(v[...,~mask,:]) and np.any(v[...,mask,:]), k)
    for r in rows:
        with np.load(root/f"monitoring/flow12/order_{r['epoch']+1:03}.npz") as d:
            require(r["roads"] == job["roads"] and r["order_sha"] == digest(d["sample"])
                    and np.array_equal(np.sort(d["sample"]), np.arange(5540)), "sample order")
    init = read(root/"initialization.json")
    require(init["from_scratch"] == job["from_scratch"] and cfg["learning_rate"] == job["lr"]
            and digest(np.asarray(init["supervised"], dtype=np.int64)) == cfg["flow_specialist"]["index_sha"], job)
    if not job["from_scratch"]:
        require(init["epoch_zero"] == sha(root/"epoch_zero.json") and
                read(root/"epoch_zero.json")["parent"] == job["parent"], job)
    return saved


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
    require(run.run_dir == root and cfg["flow_specialist"] == read(root/"resolved_config.json")["flow_specialist"], root)
    identity = state["inputs"][job["freq"]]
    e = teacher(cfg, run.graph, run.mean_y, run.std_y, identity).to(run.device)
    for name, meta in identity["parent_predictions"].items():
        if Path(name).stem == split:
            path = Path(identity["file"]).parent/name
            require(path.stat().st_size==meta["bytes"] and sha(path)==meta["sha256"], path)
    if split == "test":
        parent = Path(identity["file"]).parent
        verdict = contract.assess_run(parent, run_id=identity["run"], epochs=100)
        require(verdict["phase"] == "complete" or (verdict["phase"] == "finish" and
                set(verdict["missing"]) <= {"archives_root"}), verdict)
    nets = capture(run, job, split, selected, validate=check_checkpoint)
    if split == "validation":
        t = run.high_table
        pack(audit/"network.npz", dict(road_id=t["road_ids"], cls=t["road_class_id"], decile=t["flow_decile"],
                                     train_mean=t["train_mean_inflow"], high=t["road_class_id"] >= 2))
    require(sha(Path(identity["file"])) == identity["checkpoint"], "read-only E")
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
            finish(run, job, nets["I"].requires_grad_(True), selected, token, elapsed, code_env="FLOW12_CODE")
    record(audit/(split+".json"), dict(job=job, seeds=SEEDS, rows=rows, stats=stats, missing=0,
            selection=selected, opening=token, seconds=elapsed, utc=index.timestamp(), code=os.environ["FLOW12_CODE"]))
    update(state, key, f"{split} 主副重载与逐点回放通过，{5*COUNTS[split]} 窗", stage=split)
