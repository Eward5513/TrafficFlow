"""CPU-only recomputation from the sealed point predictions and immediate delivery."""
import json
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from .inputs import city_meta, digest, day_unit, read_arrays, scaling
from .protocol import (BATCH, DATES, EXPECTED, GEN, MODELS, SEEDS, WIDE,
                       windows, audit_rel, final, scratch, work)


def scores(pred,true):
    require(pred.shape == true.shape and np.isfinite(pred).all() and np.isfinite(true).all(),"nonfinite or shape")
    total = np.zeros(pred.shape[-1],np.float64)
    sq = denom = signed = 0.
    points = 0
    for start in range(0,len(pred),32):
        x,y = pred[start:start+32].astype(np.float64),true[start:start+32].astype(np.float64)
        diff = x-y
        total += np.abs(diff).sum((0,1,2))
        sq += np.square(diff[...,0]).sum()
        signed += diff[...,0].sum()
        denom += np.abs(y[...,0]).sum()
        points += y[...,0].size
    mae = total/points
    return dict(inflow_mae=float(mae[0]),mae=float(mae.mean()),channel_mae=mae.tolist(),
                bias=float(signed/points),volume_bias=float(100*signed/denom) if denom else None,
                truth=float(denom),absolute=float(total[0]),signed=float(signed),
                inflow_rmse=float(np.sqrt(sq/points)),inflow_wape=float(100*total[0]/denom) if denom else None,
                points=points,zeros=int((true[...,0]==0).sum()),negative=int((pred[...,0]<0).sum()))


def check_scores(job,d,split,seed,main):
    city,n = job["city"],job["num_nodes"]
    evidence = read(d/"inputs"/f"{split}_{seed}.json")
    days = DATES[city][split]
    w = windows(city)
    rows = len(days)*w
    path = d/"predictions"/f"seed_{seed}"/(split+".npz")
    with np.load(path,allow_pickle=False) as f:
        for k in ("city","revision","dataset_id","observation_key","run_id","task","model_name"):
            require(f[k] == job[k],(k,path))
        require(f["split"] == split and f["sampling_seed"] == seed and f["epoch"] == main["epoch"]
                and f["checkpoint_sha256"] == main["sha256"] and f["input_sha256"] == identifier(evidence)
                and f["edge_ids"].tolist() == city_meta(city)["ids"] and f["channels"].tolist() == job["target_channels"]
                and np.array_equal(f["date"],np.repeat(days,w)) and np.array_equal(f["sample_index"],np.arange(rows))
                and np.array_equal(f["date_index"],np.arange(rows)//w)
                and np.array_equal(f["target_slot"],np.arange(rows)%w+11)
                and np.array_equal(f["window_start_slot"],np.arange(rows)%w),path)
        pred,y = f["pred_raw"],f["y_raw"]
        require(pred.shape == (rows,1,n,len(job["target_channels"])), path)
        extra = {}
        if WIDE:
            schedule = job["test_schedule_sha256" if split=="test" else "schedule_sha256"]
            require(len(evidence) == len(days) and f["schedule_sha256"] == schedule and
                    f["source_package"] == job["package_sha256"] and f["scalers_sha256"] == identifier(job["hashes"])
                    and f["prediction_type"] == ("final_pred" if job["model_name"]=="MSTT" else "inflow"),path)
            norm, yn = f["y_pred_normalized"],f["y"]
            require(norm.shape == pred.shape == yn.shape == y.shape, path)
            mu,sd = (v[:pred.shape[-1]].astype(np.float32) for v in scaling(job)[1])
            inverse = np.abs(norm*sd+mu-pred)
            require(np.isfinite(inverse).all() and np.all(inverse <= 2e-5+2e-6*np.abs(pred)),path)
            extra.update(inverse=float(inverse.max()),inverse_at=list(map(int,np.unravel_index(inverse.argmax(),pred.shape))),
                         schedule=schedule,vehicles=[r["vehicle_sha256"] for r in evidence])
            if job["model_name"] == "MSTT":
                require(np.isfinite(f["correction_weights"]).all(),path)
            else:
                require(not {"correction_weights","raw_pred_physical"}.intersection(f.files),path)
        daily = {}
        for i,day in enumerate(days):
            sl = slice(i*w,(i+1)*w)
            clock = city_meta(city)["calendar"][day]
            require((f["day_index"][sl] == clock["day_index"]).all() and (f["day_type"][sl] == clock["day_type"]).all()
                    and digest(y[sl,...,:1]) == evidence[i]["target_digest"] and evidence[i]["date"] == day,day)
            if WIDE:
                grid,meta = read_arrays(job,split,seed,day)
                require(meta == evidence[i] and meta["schedule_sha256"] == schedule and
                        np.array_equal(grid["y_raw"][...,:pred.shape[-1]],y[sl,0]) and
                        np.array_equal(grid["y"][...,:pred.shape[-1]],yn[sl,0]), (path,day))
            elif job["model_name"] == "MSTT":
                with np.load(day_unit(job,split,seed,day)[0]) as cube:
                    require(np.array_equal(cube["y_raw"],y[sl,0]),path)
            daily[day] = scores(pred[sl],y[sl])
        result = scores(pred,y)
        if job["model_name"] == "MSTT":
            residual = np.abs(pred[...,3].astype(np.float64)-pred[...,2]-pred[...,0]+pred[...,1])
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
    require(max(gaps.values()) < (1e-9 if city=="shrp2" else 1e-8) and result["points"] == metrics["points"] == rows*n
            and metrics["sample_count"] == rows and metrics["tail"] == (rows%job["eval_batch_size"] or job["eval_batch_size"])
            and result["zeros"] == metrics[zeros], path)
    return dict(**result,**extra,split=split,seed=seed,by_day=daily,native_gap=gaps,prediction_sha256=sha(path),
                source=identifier(evidence),target=digest(y[...,:1]))


def check_checkpoints(job,d,history,seal):
    """Read the epoch transaction on CPU, including the best snapshots used for export."""
    import torch
    from reimplementation.common.utils.checkpoint import load_checkpoint
    last = load_checkpoint(d/"last_checkpoint.pt",map_location="cpu")
    choices = seal["choices"]
    primary = choices["best_checkpoint.pt"]
    identity = read(d/"input_identity.json")
    params = read(d/"initialization.json")
    require(last["history"]==history and last["epoch"]==len(history)-1 and
            last["wait"]==last["epoch"]-primary["epoch"] and last["best_metric"]==primary["value"] and
            set(last["best"])==set(choices) and all(last["rng"][k] is not None for k in
            ("python","numpy","torch","loader","cuda")) and len(last["rng"]["cuda"])==1, d)
    for name in ("last_checkpoint.pt",*choices):
        state = last if name=="last_checkpoint.pt" else load_checkpoint(d/name,map_location="cpu")
        epoch = state["epoch"]
        optimizer = state["optimizer_state_dict"]["state"]
        require(state["config"]==job and state["penetration_rate"]==job["observation_key"] and
                state["data_file_sha256"]==job["package_sha256"] and state["seed"]==42 and
                state["normalization_sha256"]==identity["target_scaler_sha256"] and
                state["model_parameter_count"]==params["count"] and state["scheduler_state_dict"] and
                (job["model_name"]!="MSTT" or state["graph_sha256"]==identity["graph_sha256"]) and
                {int(v["step"]) for v in optimizer.values() if "step" in v}=={history[epoch]["optimizer_steps"]} and
                all(torch.isfinite(state["model_state_dict"][p]).all() for p in params["params"]),name)
        if name in choices:
            saved = last["best"][name]
            weights = state["model_state_dict"]
            require(saved["epoch"]==epoch==choices[name]["epoch"] and saved["best_metric"]==
                    state["best_metric"]==choices[name]["value"] and weights.keys()==saved["model_state_dict"].keys()
                    and all(torch.equal(v,saved["model_state_dict"][k]) for k,v in weights.items()),name)


def validate(job,d):
    require(read(d/"resolved_config.json") == job and read(d/"gpu_completed.json")["run_id"] == job["run_id"], d)
    history = read(d/"training_history.json")
    seal = read(d/"selection.json")["seal"]
    require(seal["history"] == sha(d/"training_history.json") and seal["config"] == sha(d/"resolved_config.json")
            and seal["last"] == sha(d/"last_checkpoint.pt") and seal["run_id"] == job["run_id"]
            and seal["selection"] == "inflow_mae" and seal["epochs"] == len(history),d)
    model = job["model_name"]
    w = windows(job["city"])
    evaluation = len(job["dates"]["validation"])*w
    eval_tail = evaluation % job["eval_batch_size"] or job["eval_batch_size"]
    steps,tail = EXPECTED[job["city"]][MODELS.index(model)]
    require(len(history) <= job["epochs"] and len(history) == read(d/"gpu_completed.json")["epochs"], "epoch count")
    for i,row in enumerate(history):
        r = row["validation"]["per_seed"]
        require(list(map(int,r)) == list(SEEDS) and all(v["points"] == evaluation*job["num_nodes"] and
                v["tail"] == eval_tail for v in r.values()) and row["epoch"] == i and row["train_batches"] == steps
                and row["optimizer_steps"] == steps*(i+1) and row["tail"] == tail and row["train_samples"] ==
                len(job["dates"]["train"])*w and row["selection_value"] == row["val_inflow_mae"] ==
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
    training = read(d/"inputs/train_42.json")
    if WIDE:
        check_checkpoints(job,d,history,seal)
        gpu = read(d/"gpu_completed.json")
        require(not gpu["matmul_tf32"] and not gpu["cudnn_tf32"] and job["precision"]=="fp32"
                and gate["schedule_sha256"] == job["test_schedule_sha256"] and
                identifier(read(d/"initialization.json")["params"]) == job["reference"]["initialization"]
                and read(d/"checkpoint_comparison.json") == dict(status="complete",choices=seal["choices"],
                                                                 test_checkpoint="best_checkpoint.pt"), d)
        require(training == [read_arrays(job,"train",42,day)[1] for day in job["dates"]["train"]], d)
        require({p.stem for p in (d/"inputs").glob("*.json")} ==
                {"train_42",*(f"{r['split']}_{r['seed']}" for r in results)} and
                {str(p.relative_to(d/"predictions")) for p in (d/"predictions").rglob("*.npz")} ==
                {f"seed_{r['seed']}/{r['split']}.npz" for r in results}, d)
        for split in ("validation","test"):
            metrics = read(d/(split+"_sampling_metrics.json"))
            require(metrics["sampling_seeds"] == list(SEEDS) == list(map(int,metrics["per_seed"]))
                    and metrics["std_ddof"]==1,split)
        past = history[main["epoch"]]["validation"]["per_seed"]
        current = read(d/"validation_sampling_metrics.json")["per_seed"]
        require(reload["gaps"] == {s:{k:abs(row[k]-current[s][k]) for k in ("inflow_mae","mae","objective_loss")}
                                   for s,row in past.items()},d)
    gaps = {f"{r['split']}/{r['seed']}/{k}":v for r in results for k,v in r["native_gap"].items()}
    reload_gaps = {f"{s}/{k}":v for s,values in reload["gaps"].items() for k,v in values.items()}
    for name in ("first_batch","tail_batch"):
        proof = read(d/(name+".json"))
        if WIDE:
            size = proof["input_checked"]
            require(proof["shapes"]["x"] == proof["shapes"]["x_raw"] ==
                    [size,12,job["num_nodes"],len(job["input_channels"])] and proof["prediction"] ==
                    proof["shapes"]["y"] == proof["shapes"]["y_raw"] == [size,1,job["num_nodes"],len(job["target_channels"])]
                    and np.isclose(proof["loss"],proof["recomputed"],rtol=2e-6,atol=2e-6)
                    and (proof["residual_replay"]["bitwise_equal"] if model=="MSTT" else proof["integer_indices"]),name)
        require(proof["gradient_l2"] > 0 and proof["max_update"] > 0 and
                proof["input_checked"] == (tail if name=="tail_batch" else job["batch_size"]),name)
    require(max(reload_gaps.values()) < 1e-6 and len(results)==10,"reload")
    return dict(job=job["number"],run_id=job["run_id"],epochs=len(history),choices=seal["choices"],main=main,
                steps=steps,total_updates=steps*len(history),train_tail=tail,eval_tail=eval_tail,
                stop="patience" if len(history)<job["epochs"] else "budget",
                validation=[history[main["epoch"]]["validation"]["per_seed"][str(s)]["inflow_mae"] for s in SEEDS],
                inputs={p.stem:identifier(read(p)) for p in (d/"inputs").glob("*.json")},
                peak=read(d/"gpu_completed.json"),scores=results,max_metric_gap=max(gaps.values()),
                max_metric_at=max(gaps,key=gaps.get),max_reload_gap=max(reload_gaps.values()),
                max_reload_at=max(reload_gaps,key=reload_gaps.get),
                tolerance=dict(metric=1e-9 if job["city"]=="shrp2" else 1e-8,reload=1e-6,projection=1e-3),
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
        if WIDE:
            rt._relocate_json_paths(d,job["run_id"])
            files = ar.snapshot(d)
            files.pop("training_manifest.json",None)
            record(d/"training_manifest.json",dict(run_id=job["run_id"],files=files))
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
    module = "last_slot_validation" if job["city"]=="shrp2" else "current_slot_qc"
    identity = dict(city=job["city"],revision=job["revision"],physical_definition_version=job["physical_definition_version"],
                    batch=BATCH,generation=GEN,runs=[training],module=module)
    if WIDE:
        manifest = read(path/"training_manifest.json")
        files = read(dr.output_root()/training["receipt"])["files"]
        require(manifest["run_id"]==job["run_id"] and
                manifest["files"]=={k:v for k,v in files.items() if k!="training_manifest.json"},path)
        require(list(dr.training_glob(path.parents[3],path.parents[2].name+"/seed_42/"+job["run_id"])) == [path]
                and validate(job,path) == read(path/"qc.json"),path)
        for name in ("test_open.json","resolved_config.json","input_identity.json","checkpoint_comparison.json",
                     "validation_sampling_metrics.json","test_sampling_metrics.json","run_metadata.json"):
            shutil.copyfile(path/name,single/name)
        shutil.copytree(path/"inputs",single/"inputs",dirs_exist_ok=True)
        if not (single/"source.json").exists():
            record(single/"source.json",dict(code=idx.head(),time=idx.timestamp(),point_files=job["result_rel"]+"/predictions",
                   training=training,test_schedule=job["test_schedule_sha256"],standard=job["schedule_sha256"]))
        identity.update(code=read(single/"source.json")["code"],test_schedule=job["test_schedule_sha256"])
    receipt = ar.archive(single,audit_rel(job["city"],job),identity)
    ar.verify(receipt)
    item = delivery.training_event(job["result_rel"])
    item["audit_receipt"] = receipt
    if WIDE:
        item.update(audit=module,generation=GEN,audit_code=identity["code"],audit_time=read(single/"source.json")["time"])
    item["scope"] = f"训练、严格回载、两划分各 5 采样与逐点复算通过 · {GEN}"
    if WIDE:
        item["scope"] += f" · {module} {item['audit_code']} {item['audit_time']}"
    for release in sorted((path/"execution").glob("*/release.json")):
        attempt = read(release)
        if attempt["exit_code"] and attempt["actual"]:
            reason = "退让" if attempt["exit_code"]==75 else "原失败"
            item["scope"] += f" · 已恢复，{reason} {attempt['code']} 见 execution/{attempt['token']}"
    idx.update(item)
    record(done(job),dict(training=training,audit=receipt,job=job["number"],time=idx.timestamp()))
