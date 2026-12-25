"""Resolve original E and both winners. A same-epoch pair shares one physical prediction."""
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
import experiment_delivery as delivery
from MSTT.flow_stock_protocol import (CONFIG, NAME, OUT, RATE, ROOT, SEEDS, TASK, index_training,
                                      product, read, require)
from MSTT.model.functional_routing import digest
from MSTT.run_contract import history_rows
from MSTT.trainer import (TaskRun, assert_model_checkpoint_matches, assert_conservation_checkpoint,
                          train_data_sha256)

ROLES = ("inflow", "by_loss")
SPLITS = ("validation", "test")
FIELDS = ("raw_pred_physical", "correction_weights", "pred_raw")


def historical(batch, key):
    job = batch["reuse"][key]
    f = job["frequency"]
    old = ROOT/"analysis"/NAME/"report/gpu4/timee_obs_correction_gpu4_v1"
    manifest = ar.evidence(old/"manifest.json")
    sha = ar.sha(manifest)
    require(sha == read(CONFIG/"observation_correction/local_calibration_144.json")["observation_manifest"],old)
    files = read(manifest)

    def bound(name):
        path = ar.evidence(old/name)
        require(files[name] == [path.stat().st_size,ar.sha(path)],path)
        return read(path)

    previous, qc = bound("batch.json"), bound("QC.json")
    require(previous["batch"] == qc["batch"] == old.name and not qc["blockers"] and f in qc["audited"],f)
    for k in ("edges","days","split_manifest_sha256","state_normalization_sha256","schedule","scales"):
        require(previous["data"][f][k] == batch["data"][f][k],k)
    origin = previous["controls"][f]
    source = bound(f+"/weights.json")["E"]
    rel = job["relative_path"]
    require(origin["relative_path"] == rel and origin["run_id"] == source["run_id"] == job["run_id"],key)
    marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
    lines = (ROOT/"analysis/EXPERIMENT_INDEX.md").read_text().splitlines()
    require(any("timee_projection_aux_ab_gpu4_v1" in line and rel in line and str(marker) in line
                and source["sha256"] in line for line in lines),rel)
    obj = dict(path=rel, receipt=str(marker), sha256=ar.sha(OUT/marker))
    root = ar.verify(obj)
    receipt = read(OUT/marker)
    obj.update(files=len(receipt["files"]),bytes=sum(r["bytes"] for r in receipt["files"].values()))
    require(receipt["identity"] == delivery.training_info(root) and
            ar.sha(root/"best_checkpoint.pt") == source["sha256"],rel)
    run = task(job,"cpu",("validation",))
    lock = freeze(run, job, batch["data"][f], obj)
    require(lock["inflow"]["epoch"] == source["epoch"],f)
    index_training(job, f"只读 TimeE · 主辅轮次 {source['epoch']+1}/{lock['by_loss']['epoch']+1} · {source['sha256']}",obj)
    return dict(archive=obj,manifest=sha,lock=lock)


def task(job, device, splits):
    return TaskRun(dict(job["config"],device=device), task=TASK, rate=RATE,
                   output_root=Path(job["config"]["output_root"]), splits=splits)


def freeze(run, job, data, archive=None):
    root = OUT/job["relative_path"]
    cfg = read(root/"resolved_config.json")
    meta = read(root/"run_metadata.json")
    require(cfg["task"] == TASK and cfg["penetration"] == RATE and cfg["calendar_sha256"] == data["calendar_sha256"]
            and meta["state_normalization_sha256"] == data["state_normalization_sha256"]
            and meta["split_manifest_sha256"] == data["split_manifest_sha256"]
            and list(run.graph_info["node_ids"]) == data["edges"], root)
    for k in ("run_id","experiment_id","dataset_id","physical_definition_version","time_layout","schedule_sha256",
              "model_seed","train_sampling_seed","evaluation_sampling_seeds","loss","channel_balance","amp",
              "allow_tf32","monitor_enabled","batch_size","eval_batch_size","learning_rate","weight_decay",
              "lr_scheduler","lr_warmup_epochs","lr_warmup_init","lr_min","clip_grad_norm","window_storage",
              "epochs","projection_supervision","projection_raw_loss_weight","projection_consistency_weight",
              "input_normalization_mode","chunked_eval","early_stop_patience","flow_stock"):
        require(cfg.get(k)==job["config"].get(k),(k,root,cfg.get(k),job["config"].get(k)))
    rows = history_rows(root)
    require([r["epoch"] for r in rows]==list(range(100)) and all(r["train_batches"]==347 for r in rows),root)
    train_sha = train_data_sha256(run.data_root, RATE, run.task, data["days"]["train"])
    record = dict(path=job["relative_path"],archive=archive or product("archive",job["key"])["archive"],
                  parameters=meta["parameter_count"], train_sha=train_sha,
                  seconds=sum(r["epoch_total_seconds"] for r in rows),
                  train_seconds=sum(r["epoch_train_seconds"] for r in rows),
                  peak=max(r["peak_gpu_memory_allocated_mb"] for r in rows),
                  epoch_seconds=[r["epoch_total_seconds"] for r in rows],
                  wall=meta["total_experiment_wall_time_sec"])
    for role, metric, filename in zip(ROLES, ("selection_value","val_objective_loss"),
                                      ("best_checkpoint.pt","best_by_loss_checkpoint.pt")):
        row = min(rows,key=lambda r:r[metric])
        record[role] = dict(epoch=row["epoch"],value=row[metric],file=filename,sha=ar.sha(root/filename))
        model = load(run,record,role)
        record[role]["weights"] = digest(model.named_parameters())
        record["trainable"] = sum(v.numel() for v in model.parameters() if v.requires_grad)
        require(record["parameters"]==sum(v.numel() for v in model.parameters()),root)
    record["same"] = record["inflow"]["epoch"]==record["by_loss"]["epoch"]
    if record["same"]:
        require(record["inflow"]["weights"]==record["by_loss"]["weights"], root)
    if job["arm"]!="E0":
        init = read(root/"initial.json")
        summary = read(root/"monitoring/summary.json")
        require(summary["health_epochs"]==list(range(100)) and summary["mechanism_epoch_indexes"]==[0,9,29,59,89,99]
                and summary["associations_written"] and not read(root/"first_backward.json")["missing"],root)
        n = 1152 if job["arm"]=="D" else 1406
        require(init["elements"]==4*n and init["excluded_nonzero"]==[0,0] and init["trainable"]==record["trainable"]
                and all(r["supervised_elements"]==5540*n*4 and r["tail_elements"]==4*n*4 for r in rows),root)
        for r in rows:
            key = "active_inflow_mae" if n==1152 else "inflow_mae"
            require(abs(np.mean([r[f"validation_seed_{s}_{key}"] for s in SEEDS])-r["selection_value"])<1e-10
                    and abs(np.mean([r[f"validation_seed_{s}_objective_loss"] for s in SEEDS])
                            -r["val_objective_loss"])<1e-10,r["epoch"])
        record.update(init=init, order=ar.identifier([r["sample_order_sha256"] for r in rows]),
                      monitor=summary, first_rng=rows[0]["rng_start_sha256"])
    return record


def load(run, lock, role):
    info = lock[role]
    src = OUT/lock["path"]/info["file"]
    require(ar.sha(src)==info["sha"],src)
    ck = torch.load(src,map_location="cpu",weights_only=False)
    require(ck["config"]["run_id"]==run.config["run_id"] and ck["data_file_sha256"]==lock["train_sha"]
            and ck["graph_sha256"]==run.graph_info["graph_sha256"] and ck["epoch"]==info["epoch"]
            and ck["selection_rule"]==("best_by_inflow" if role=="inflow" else "best_by_loss")
            and abs(ck["selection_metric_value"]-info["value"]) < 1e-8,src)
    assert_conservation_checkpoint(ck,run.config,normalization_sha256=run.package["state_normalization_sha256"])
    assert_model_checkpoint_matches(ck,run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(ck["model_state_dict"],strict=True)
    for name,value in (("target_mean",run.mean_y),("target_std",run.std_y)):
        require(np.array_equal(getattr(model.projection,name).cpu().numpy(), np.asarray(value,dtype="f4")),name)
    return model.eval()


def locate(lock, role, split, seed, n):
    source = "inflow" if lock["same"] else role
    root = OUT/lock["path"]
    path = (root if source=="inflow" else root/"by_loss")/"predictions"/f"seed_{seed}"/(split+".npz")
    if not path.exists():
        return None
    side = read(path.with_suffix(".identity.json"))
    require(side["checkpoint_role"]==source and side["run_id"]==root.name and
            side["checkpoint_sha256"]==lock[source]["sha"] and side["seed"]==seed and
            side["split"]==split and side["sample_count"]==n,path)
    with np.load(path) as z:
        return path if set(FIELDS)<=set(z.files) else None


def arrays(path,d):
    with np.load(path) as z:
        for key in ("day_index","target_slot","window_start_slot"):
            require(np.array_equal(z[key].reshape(-1),getattr(d,key)),(key,path))
        require(np.array_equal(z["sample_index"].reshape(-1),np.arange(len(d)))
                and np.array_equal(z["y_raw"],d.y_raw),path)
        if "day_type" in z:
            require(np.array_equal(z["day_type"].reshape(-1),d.day_type),path)
        return tuple(z[k][:,0] for k in FIELDS)
