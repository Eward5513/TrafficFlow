"""CPU-only recomputation from the sealed point predictions and immediate delivery."""
import json
from pathlib import Path
import shutil

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from .inputs import city_meta, digest, rows, day_unit, verified
from .protocol import (BATCH, DATES, EXPECTED, FREQ, GEN, KEY, MODELS, MODULE, N, PHYSICAL, SEEDS,
                       WINDOWS, audit_rel, final, group, package, scratch, work)


def scores(pred,true):
    require(pred.shape == true.shape and np.isfinite(pred).all() and np.isfinite(true).all(),"nonfinite or shape")
    total = np.zeros(pred.shape[-1],np.float64)
    sq = denom = 0.
    points = 0
    for start in range(0,len(pred),32):
        x,y = pred[start:start+32].astype(np.float64),true[start:start+32].astype(np.float64)
        diff = x-y
        total += np.abs(diff).sum((0,1,2))
        sq += np.square(diff[...,0]).sum()
        denom += np.abs(y[...,0]).sum()
        points += y[...,0].size
    mae = total/points
    return dict(inflow_mae=float(mae[0]),mae=float(mae.mean()),channel_mae=mae.tolist(),
                inflow_rmse=float(np.sqrt(sq/points)),inflow_wape=float(100*total[0]/denom) if denom else None,
                points=points,zeros=int((true[...,0]==0).sum()),negative=int((pred[...,0]<0).sum()))


def check_scores(job,d,split,seed,main):
    city,n = job["city"],job["num_nodes"]
    evidence = read(d/"inputs"/f"{split}_{seed}.json")
    days = DATES[city][split]
    rows = len(days)*WINDOWS
    path = d/"predictions"/f"seed_{seed}"/(split+".npz")
    with np.load(path,allow_pickle=False) as f:
        for k in ("city","revision","dataset_id","observation_key","run_id","task","model_name"):
            require(f[k] == job[k],(k,path))
        require(f["split"] == split and f["sampling_seed"] == seed and f["epoch"] == main["epoch"]
                and f["checkpoint_sha256"] == main["sha256"] and f["input_sha256"] == identifier(evidence)
                and f["edge_ids"].tolist() == city_meta(city)["ids"] and f["channels"].tolist() == job["target_channels"]
                and np.array_equal(f["date"],np.repeat(days,WINDOWS)) and np.array_equal(f["sample_index"],np.arange(rows))
                and np.array_equal(f["date_index"],np.arange(rows)//WINDOWS)
                and np.array_equal(f["target_slot"],np.arange(rows)%WINDOWS+11)
                and np.array_equal(f["window_start_slot"],np.arange(rows)%WINDOWS),path)
        pred,y = f["pred_raw"],f["y_raw"]
        require(pred.shape == (rows,1,n,len(job["target_channels"])), path)
        daily = {}
        for i,day in enumerate(days):
            sl = slice(i*WINDOWS,(i+1)*WINDOWS)
            clock = city_meta(city)["calendar"][day]
            require((f["day_index"][sl] == clock["day_index"]).all() and (f["day_type"][sl] == clock["day_type"]).all()
                    and digest(y[sl,...,:1]) == evidence[i]["target_digest"] and evidence[i]["date"] == day,day)
            if job["model_name"] == "MSTT":
                with np.load(day_unit(job,split,seed,day)[0]) as cube:
                    require(np.array_equal(cube["y_raw"],y[sl,0]),path)
            daily[day] = scores(pred[sl],y[sl])
        result = scores(pred,y)
        if job["model_name"] == "MSTT":
            residual = np.abs(pred[...,3]-pred[...,2]-pred[...,0]+pred[...,1])
            pos = np.unravel_index(residual.argmax(),residual.shape)
            result.update(residual=float(residual.max()),residual_index=list(map(int,pos)))
            require(result["residual"] < 1e-3, path)
            result["objective_loss"] = result["mae"]+.5*scores(f["raw_pred_physical"],y)["mae"]
    metrics = read(d/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    gaps = {k:abs(result[k]-metrics[k]) for k in ("mae","inflow_mae","inflow_rmse","inflow_wape") if result[k] is not None}
    for i,k in enumerate(job["target_channels"]):
        gaps[k+"_mae"] = abs(result["channel_mae"][i]-metrics[k+"_mae"])
    if "objective_loss" in result:
        gaps["objective_loss"] = abs(result["objective_loss"]-metrics["objective_loss"])
    zeros = "zero_target_count" if len(job["target_channels"]) == 1 else "inflow_zero_target_count"
    require(max(gaps.values()) < 1e-8 and result["points"] == metrics["points"] == rows*n
            and result["zeros"] == metrics[zeros], path)
    return dict(**result,split=split,seed=seed,by_day=daily,native_gap=gaps,prediction_sha256=sha(path),
                source=identifier(evidence),target=digest(y[...,:1]))


def validate(job,d):
    require(read(d/"resolved_config.json") == job and read(d/"gpu_completed.json")["run_id"] == job["run_id"], d)
    history = read(d/"training_history.json")
    seal = read(d/"selection.json")["seal"]
    require(seal["history"] == sha(d/"training_history.json") and seal["config"] == sha(d/"resolved_config.json")
            and seal["last"] == sha(d/"last_checkpoint.pt") and seal["run_id"] == job["run_id"]
            and seal["selection"] == "inflow_mae" and seal["epochs"] == len(history),d)
    model = job["model_name"]
    steps,tail = EXPECTED[job["city"]][MODELS.index(model)]
    require(len(history) <= job["epochs"] and len(history) == read(d/"gpu_completed.json")["epochs"], "epoch count")
    for i,row in enumerate(history):
        r = row["validation"]["per_seed"]
        require(list(map(int,r)) == list(SEEDS) and all(v["points"] == len(job["dates"]["validation"])*WINDOWS*
                job["num_nodes"] for v in r.values()) and row["epoch"] == i and row["train_batches"] == steps
                and row["optimizer_steps"] == steps*(i+1) and row["tail"] == tail and row["train_samples"] ==
                len(job["dates"]["train"])*WINDOWS and row["selection_value"] == row["val_inflow_mae"] ==
                np.mean([v["inflow_mae"] for v in r.values()]) and row["val_objective_loss"] ==
                np.mean([v["objective_loss"] for v in r.values()]), ("history",i))
    choices = {"best_checkpoint.pt":"selection_value"}
    if model == "MSTT":
        choices["best_by_loss_checkpoint.pt"] = "val_objective_loss"
        health = [json.loads(v) for v in (d/"monitoring/health.jsonl").read_text().splitlines()]
        summary = read(d/"monitoring/summary.json")
        require(summary["status"] == "completed" and summary["monitor_level"] == 4 and summary["associations_written"]
                and summary["health_epochs"] == list(range(len(history)))
                and summary["mechanism_epoch_indexes"] == [0,4,19,49,99]
                and summary["module_epochs"] == [0,*range(4,100,5)] and all(summary["outputs"].values())
                and len(health) == len(history) and all(r["optimizer_updates"] == steps and
                    r["grad_norm_finite_count"] == steps and r["val_seed_count"] == 5 and not r["optimizer_steps_skipped"]
                    for r in health),("monitor",summary))
    for k,field in choices.items():
        choice = seal["choices"][k]
        selected = min(history,key=lambda r:r[field])
        require(choice["epoch"] == selected["epoch"] and choice["value"] == selected[field]
                and sha(d/k) == choice["sha256"], k)
    main = seal["choices"]["best_checkpoint.pt"]
    if model == "staeformer":
        best = 0
        for i,row in enumerate(history):
            if row["selection_value"] < history[best]["selection_value"]:
                best = i
            require(i-best < 20 or (i-best == 20 and i+1 == len(history)), "stopping")
        require(len(history)==300 or len(history)==best+21,"patience")
    else:
        require(len(history)==100,"epochs")
    reload = read(d/"validation_reload.json")
    gate = read(d/"test_open.json")
    require(reload["strict"] and reload["passed"] and reload["main"] == main and
            reload["selection_sha256"] == sha(d/"selection.json") and gate["validation"] == sha(d/"validation_reload.json")
            and read(d/"selection.json")["frozen"] <= reload["time"] <= gate["opened"],"selection order")
    results = [check_scores(job,d,split,s,main) for split in ("validation","test") for s in SEEDS]
    gaps = {f"{r['split']}/{r['seed']}/{k}":v for r in results for k,v in r["native_gap"].items()}
    reload_gaps = {f"{s}/{k}":v for s,values in reload["gaps"].items() for k,v in values.items()}
    for name in ("first_batch","tail_batch"):
        proof = read(d/(name+".json"))
        require(proof["gradient_l2"] > 0 and proof["max_update"] > 0 and
                proof["input_checked"] == (tail if name=="tail_batch" else job["batch_size"]),name)
    require(max(reload_gaps.values()) < 1e-6 and len(results)==10,"reload")
    return dict(job=job["number"],run_id=job["run_id"],epochs=len(history),choices=seal["choices"],main=main,
                inputs={p.stem:identifier(read(p)) for p in (d/"inputs").glob("*.json")},
                peak=read(d/"gpu_completed.json"),scores=results,max_metric_gap=max(gaps.values()),
                max_metric_at=max(gaps,key=gaps.get),max_reload_gap=max(reload_gaps.values()),
                max_reload_at=max(reload_gaps,key=reload_gaps.get),tolerance=dict(metric=1e-8,reload=1e-6,projection=1e-3),
                checks=dict(identity_mismatch=0,nonfinite=0,missing=0,duplicate=0,foreign_weights=0))


def done(job):
    return scratch()/"receipts"/(job["number"]+".json")


def contract(d):
    rt.metadata_complete(d)
    from MSTT.trainer import run_is_complete
    meta = read(d/"run_metadata.json")
    require(run_is_complete(d) and meta["batch"] == BATCH and meta["qc"] == sha(d/"qc.json")
            and read(d/"qc.json")["run_id"] == meta["run_id"],d)


def publish(job):
    d = work(job)
    if not final(job).exists():
        qc = validate(job,d)
        record(d/"qc.json",qc)
        attempts = scratch()/"attempts"/job["number"]
        for prior in attempts.glob("*/before_first_checkpoint/initialization.json"):
            require(read(prior) == read(d/"initialization.json"), "initialization changed on retry")
        shutil.copytree(attempts,d/"execution",dirs_exist_ok=True)
        commits = list(dict.fromkeys([r["code"] for r in read(d/"training_history.json")]+[qc["peak"]["code"]]))
        record(d/"run_metadata.json",dict(status="completed",batch=BATCH,run_id=job["run_id"],epochs=qc["epochs"],
                result_rel=job["result_rel"],execution_commits=commits,qc=sha(d/"qc.json"),
                checkpoint_format=2 if job["model_name"]=="MSTT" else 1))
        contract(d)
    path = rt.publish_result(job["run_id"],job["result_rel"],contract=contract,cleanup=False)
    status = rt.read_publish_status(job["run_id"])
    training = status["training_archive"]
    require(status["phase"] == "published" and status["experiment_index"] == "written"
            and path == final(job) == ar.verify(training), job["run_id"])
    single = scratch()/"audit"/job["number"]
    single.mkdir(parents=True,exist_ok=True)
    for name in ("qc.json","selection.json","validation_reload.json","first_batch.json","tail_batch.json"):
        shutil.copyfile(path/name,single/name)
    identity = dict(city=job["city"],revision=job["revision"],physical_definition_version=PHYSICAL,
                    batch=BATCH,generation=GEN,runs=[training],module="current_slot_qc")
    receipt = ar.archive(single,audit_rel(job["city"],job),identity)
    ar.verify(receipt)
    item = delivery.training_event(job["result_rel"])
    item["audit_receipt"] = receipt
    item["scope"] = f"训练、严格回载、两划分各 5 采样与逐点复算通过 · {GEN}"
    for release in sorted((path/"execution").glob("*/release.json")):
        attempt = read(release)
        if attempt["exit_code"] and attempt["actual"]:
            item["scope"] += f" · 已恢复，原失败 {attempt['code']} 见 execution/{attempt['token']}"
    idx.update(item)
    record(done(job),dict(training=training,audit=receipt,job=job["number"],time=idx.timestamp()))
