"""One epoch transaction includes selection, patience, optimizer, RNG and shuffle state."""
from copy import deepcopy
import os
import time

import numpy as np
import torch

from experiment_archive import identifier, read, record, require, sha
from experiment_index import timestamp
from MSTT import trainer, afr_runtime
from MSTT.model.conservation import conservation_residual
from reimplementation.common.metrics.traffic_metrics import traffic_metrics
from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics
from reimplementation.common.utils.atomic_io import atomic_write_npz
from reimplementation.common.utils.checkpoint import load_checkpoint, save_checkpoint
from .models import baseline, build, draw, parts, train_epoch
from .protocol import KEY, SEEDS, WIDE, work

MAIN = "best_checkpoint.pt"
LOSS = "best_by_loss_checkpoint.pt"


@torch.no_grad()
def score(run,loader,split,seed,selected):
    run.model.eval()
    job = run.config
    n,c = run.num_nodes,run.task.out_channels
    sums = torch.zeros(c+1,device=run.device,dtype=torch.float64)
    residual = torch.zeros((),device=run.device)
    output = {}
    seen = 0
    data = loader.dataset
    width = data.width
    for batch in loader:
        length = len(batch["x"])
        indexes = torch.arange(seen,seen+length)
        require(torch.equal(indexes,batch["sample_index"]) and torch.equal(indexes//width,batch["date_index"])
                and torch.equal(indexes%width+11,batch["target_slot"]), (split,seed,seen))
        seen += length
        for b in parts(batch,job["eval_microbatch"]):
            if run.timee:
                aux = trainer.predict_with_aux(run.model,b,amp="none",device=run.device)
                pred = aux["final_pred"]
                raw = run.criterion.denormalize(aux["raw_pred"])
            else:
                pred = baseline(run,b)
            physical = run.criterion.denormalize(pred)
            y = b["y_raw"]
            require(physical.shape == y.shape == b["y"].shape == (len(pred),1,n,c), "prediction axes")
            sums[:c] += (physical.double()-y).abs().sum((0,1,2))
            if run.timee:
                sums[-1] += (raw.double()-y).abs().sum()
                residual = torch.maximum(residual,conservation_residual(physical).abs().max())
            elif run.stae:
                sums[-1] += torch.nn.functional.huber_loss(physical.double(),y.double(),delta=1.,reduction="sum")
            if selected:
                arrays = dict(pred_raw=physical,y_pred_normalized=pred,**{k:b[k] for k in (
                    "y_raw","y","sample_index","date_index","day_index","day_type","window_start_slot","target_slot")})
                if run.timee:
                    arrays.update(raw_pred_physical=raw,correction_weights=aux["correction_weights"])
                for key,value in arrays.items():
                    output.setdefault(key,[]).append(value.cpu().numpy())
    require(seen == len(data.days)*width and bool(sums.isfinite().all()) and float(residual) < 1e-3,
            (split,seed,seen,float(residual)))
    means = sums.cpu().numpy()/(seen*n)
    metrics = {k+"_mae":float(means[i]) for i,k in enumerate(run.channel_names)}
    metrics.update(mae=float(means[:c].mean()),sample_count=seen,points=seen*n,tail=length)
    objective = metrics["mae"]
    if run.timee:
        metrics.update(pre_projection_mae=float(means[-1]/c),residual_max=float(residual))
        objective += .5*metrics["pre_projection_mae"]
    elif run.stae:
        objective = float(means[-1])
    metrics.update(objective_loss=objective)
    if selected:
        arrays = {k:np.concatenate(v) for k,v in output.items()}
        native = traffic_metrics(arrays["pred_raw"], arrays["y_raw"],clip_negative=False)
        if c == 1:
            native.update({"inflow_"+k:native[k] for k in ("mae","rmse","wape")})
        for key in ["mae"]+[k+"_mae" for k in run.channel_names]:
            require(abs(native[key]-metrics[key]) < 1e-9,(key,native[key],metrics[key]))
        metrics.update(native)
        path = run.run_dir/"predictions"/f"seed_{seed}"/(split+".npz")
        if WIDE:
            arrays.update(schedule_sha256=job["test_schedule_sha256" if split=="test" else "schedule_sha256"],
                          source_package=job["package_sha256"], scalers_sha256=identifier(job["hashes"]),
                          prediction_type="final_pred" if run.timee else "inflow")
        atomic_write_npz(path, **arrays, edge_ids=run.ids,channels=run.channel_names,
                         date=np.asarray(data.days)[arrays["date_index"]], split=split,sampling_seed=seed,
                         checkpoint_sha256=selected["sha256"], epoch=selected["epoch"], input_sha256=identifier(data.evidence),
                         **{k:job[k] for k in ("city","revision","dataset_id","observation_key","run_id","task","model_name")})
    return metrics


def evaluate(run,split,epoch,selected=None):
    scores = {}
    for seed in SEEDS:
        loader = run.validation[seed] if split == "validation" else draw(run,split,seed)
        result = score(run,loader,split,seed,selected)
        scores[str(seed)] = result
        run.phase(("final_" if selected else "")+split,epoch+1,seed=seed,inflow_mae=result["inflow_mae"])
    report = aggregate_sampling_metrics(scores)
    if selected:
        record(run.run_dir/(split+"_sampling_metrics.json"),report)
    return report


def state(run,epoch,metric):
    cfg = run.config
    return dict(model_state_dict=run.model.state_dict(),optimizer_state_dict=run.optimizer.state_dict(),
                scheduler_state_dict=run.scheduler.state_dict(),epoch=epoch,best_metric=metric,config=cfg,
                penetration_rate=KEY,seed=42,model_parameter_count=run.count,
                graph_sha256=run.graph_info["graph_sha256"] if run.timee else "",
                normalization_sha256=run.hashes["target_scaler_sha256"],data_file_sha256=cfg["package_sha256"],
                code_version=run.code)


def fit(run):
    job,d = run.config,run.run_dir
    last = d/"last_checkpoint.pt"
    history,best,wait = [],{},0
    fields = {MAIN:"selection_value"}
    if run.timee:
        fields[LOSS] = "val_objective_loss"
    if last.exists():
        saved = load_checkpoint(last)
        require(saved["config"] == job and saved["epoch"]+1 == len(saved["history"])
                and saved["normalization_sha256"] == run.hashes["target_scaler_sha256"], "resume conflict")
        history,best,wait = saved["history"],saved["best"],saved["wait"]
        run.model.load_state_dict(saved["model_state_dict"],strict=True)
        run.optimizer.load_state_dict(saved["optimizer_state_dict"])
        run.scheduler.load_state_dict(saved["scheduler_state_dict"])
        require(wait == len(history)-1-best[MAIN]["epoch"] and all(
            best[k]["epoch"] == min(history,key=lambda r:r[field])["epoch"] for k,field in fields.items()), "patience")
    if run.monitor:
        run.monitor.prepare(snapshot_init=not history)
        if history:
            run.monitor.truncate(len(history)-1)
        else:
            trainer._write_adaptive_initial_spectrum(run.model,d/"adaptive_initial_spectrum.json")
    if history:
        trainer._restore_rng(saved["rng"],run.train)
        del saved
        run.phase("resumed",len(history),wait=wait)
    for epoch in range(len(history),job["epochs"]):
        if run.stae and wait >= job["early_stop"]:
            break
        if WIDE:
            run.phase("train_start",epoch+1)
        row = train_epoch(run,epoch)
        start = time.monotonic()
        if WIDE:
            run.phase("validation_start",epoch+1)
        result = evaluate(run,"validation",epoch)
        mean = result["mean"]
        row.update(epoch=epoch,epoch_no=epoch+1,selection_value=mean["inflow_mae"],val_mae=mean["mae"],
                   val_objective_loss=mean["objective_loss"],validation=result,validation_seconds=time.monotonic()-start,
                   code=run.code,time=timestamp(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   **{"val_"+k+"_mae":mean[k+"_mae"] for k in run.channel_names})
        history.append(row)
        for key,field in fields.items():
            if key not in best or row[field] < best[key]["best_metric"]:
                best[key] = deepcopy(state(run,epoch,row[field]))
        wait = epoch-best[MAIN]["epoch"]
        if WIDE:
            run.phase("checkpoint",epoch+1)
        if run.monitor:
            run.monitor.on_epoch_end(epoch,row,train_seconds=row["train_seconds"],val_seconds=row["validation_seconds"],
                                     train_samples=row["train_samples"],validation_seeds=result["per_seed"])
            afr_runtime.flush()
        saved = state(run,epoch,best[MAIN]["best_metric"])
        saved.update(rng=trainer._rng_state(run.train),history=history,best=best,wait=wait)
        save_checkpoint(last,saved)
        del saved
        record(d/"training_history.json",history)
        run.phase("epoch",epoch+1,best=best[MAIN]["epoch"]+1,mae=mean["inflow_mae"],
                  seconds=row["train_seconds"]+row["validation_seconds"],wait=wait)
    require(len(history) == job["epochs"] or run.stae and wait == job["early_stop"], "incomplete budget")
    record(d/"training_history.json",history)
    choices = {}
    seal_path = d/"selection.json"
    for key,field in fields.items():
        winner = min(history,key=lambda r:r[field])
        require(best[key]["epoch"] == winner["epoch"] and best[key]["best_metric"] == winner[field], key)
        if not seal_path.exists():
            save_checkpoint(d/key,best[key])
        choices[key] = dict(epoch=winner["epoch"],epoch_no=winner["epoch_no"],field=field,value=winner[field],sha256=sha(d/key))
    seal = dict(run_id=job["run_id"],history=sha(d/"training_history.json"),config=sha(d/"resolved_config.json"),
                last=sha(last),choices=choices,epochs=len(history),selection=job["selection"])
    if seal_path.exists():
        require(read(seal_path)["seal"] == seal, "selection changed")
    else:
        record(seal_path,dict(seal=seal,frozen=timestamp(),code=run.code))
    return history,choices


def execute(job,phase,code):
    d = work(job)
    target = d/"resolved_config.json"
    if target.exists():
        require(read(target) == job,"incompatible run")
    else:
        record(target,job)
    os.environ["MSTT_OBS_SCRATCH"] = str(d)
    trainer.seed_everything(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    run = build(job,phase,code)
    try:
        history,choices = fit(run)
        main = choices[MAIN]
        epoch = main["epoch"]
        phase("reload",epoch+1)
        payload = load_checkpoint(d/MAIN)
        require(payload["config"] == job and payload["epoch"] == epoch and payload["best_metric"] == main["value"]
                and sha(d/MAIN) == main["sha256"], "foreign weights")
        run.model.load_state_dict(payload["model_state_dict"],strict=True)
        del payload
        if run.monitor:
            run.monitor.on_best(run.model)
        val = evaluate(run,"validation",epoch,main)
        past = history[epoch]["validation"]["per_seed"]
        gaps = {s:{k:abs(row[k]-val["per_seed"][s][k]) for k in ("inflow_mae","mae","objective_loss")}
                for s,row in past.items()}
        require(max(max(v.values()) for v in gaps.values()) < 1e-6,gaps)
        record(d/"validation_reload.json",dict(strict=True,passed=True,time=timestamp(),gaps=gaps,tolerance=1e-6,
                                               selection_sha256=sha(d/"selection.json"),main=main))
        gate = dict(opened=timestamp(),validation=sha(d/"validation_reload.json"))
        if WIDE:
            gate.update(schedule_sha256=job["test_schedule_sha256"])
            phase("test",epoch+1)
        record(d/"test_open.json",gate)
        evaluate(run,"test",epoch,main)
        if WIDE:
            phase("finish",epoch+1)
        if run.monitor:
            phase("monitor",epoch+1)
            run.monitor.on_predictions_ready(run.model)
            run.monitor.finish()
            afr_runtime.flush()
        record(d/"checkpoint_comparison.json",dict(status="complete",choices=choices,test_checkpoint=MAIN))
        record(d/"gpu_completed.json",dict(code=code,epochs=len(history),run_id=job["run_id"],time=timestamp(),
               peak_mib=max(torch.cuda.max_memory_allocated()/2**20,max(r["peak_mib"] for r in history)),
               reserved_mib=torch.cuda.max_memory_reserved()/2**20,torch=str(torch.__version__),cuda=torch.version.cuda,
               matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32))
        phase("complete",epoch+1)
    except BaseException as exc:
        if run.monitor:
            run.monitor.fail(exc)
        raise
    finally:
        if run.monitor:
            run.monitor.close()
