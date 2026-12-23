"""Freeze primary choices, bind historical read-only controls and verify actual updates."""
import time

import numpy as np
import torch

import experiment_archive as ar
import experiment_delivery as delivery
from MSTT.count_monitor import PROBES
from MSTT.model.functional_routing import digest
from MSTT.projection_aux_protocol import (BASE, CONFIG, DOCS, OUT, RATE, ROOT, SEEDS, TASK, group, index_training,
                                           joint, product, read, require, seal, write)
from MSTT.run_contract import history_rows
from MSTT.trainer import TaskRun, train_data_sha256
from ..counts.replay import load


def historical(job, data):
    f, arm = job["frequency"], job["arm"]
    old = DOCS.parent/"timee_obs_correction_gpu4_v1"
    manifest = ar.evidence(old/"manifest.json")
    sha = ar.sha(manifest)
    require(sha == read(CONFIG/"observation_correction/local_calibration_144.json")["observation_manifest"], old)
    files = read(manifest)

    def bound(name):
        path = ar.evidence(old/name)
        require(files[name] == [path.stat().st_size, ar.sha(path)], path)
        return read(path)

    previous, qc = bound("batch.json"), bound("QC.json")
    require(previous["batch"] == qc["batch"] == old.name and not qc["blockers"] and f in qc["audited"], f)
    for k in ("edges","days","split_manifest_sha256","state_normalization_sha256","schedule","scales"):
        require(previous["data"][f][k] == data[k], k)
    origin = previous["controls"][f] if arm == "E0" else previous["jobs"]["A_"+f]
    source = bound(f+"/weights.json")["E" if arm == "E0" else "A"]
    rel = job["relative_path"]
    require(origin["relative_path"] == rel and origin["run_id"] == source["run_id"] == job["run_id"], arm)
    marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
    lines = (ROOT/"analysis/EXPERIMENT_INDEX.md").read_text().splitlines()
    require(any(rel in line and str(marker) in line and source["sha256"] in line for line in lines), rel)
    obj = dict(path=rel, receipt=str(marker), sha256=ar.sha(OUT/marker))
    root = ar.verify(obj)
    receipt = read(OUT/marker)
    obj.update(files=len(receipt["files"]), bytes=sum(r["bytes"] for r in receipt["files"].values()))
    require(receipt["identity"] == delivery.training_info(root) and ar.sha(root/"best_checkpoint.pt") == source["sha256"],rel)
    isolation = None
    if arm == "H":
        panels = bound(f+"/isolation.json")
        require(origin["config"]["observation_mode"] == "prior" and len(panels) == 20 and
                {(p["date"],p["seed"]) for p in panels} == {(d,s) for d in data["days"]["validation"] for s in SEEDS},f)
        maxima = []
        for p in panels:
            checks = [v for v in p["checks"] if v["field"].startswith("A.x")]
            require(checks and all(v["changed"] > 0 and v["maximum"] <= 1e-6 for v in checks), p["date"])
            maxima.extend(v["maximum"] for v in checks)
        isolation = dict(sha=ar.identifier(panels), panels=len(panels), checks=len(maxima), max_change=max(maxima))
    index_training(job, f"只读复用 {arm} · 第 {source['epoch']+1} 轮 · {source['sha256']}", obj)
    return dict(sha=source["sha256"], epoch=source["epoch"], archive=obj, isolation=isolation, manifest=sha)


def training_evidence(root, rows, cfg):
    from MSTT.projection_aux_truth import MANIFEST
    path = root/"projection_aux"
    init, first = read(path/"init.json"), read(path/"first.json")
    require(init["physical_manifest"] == MANIFEST and init["signature"] == cfg["projection_aux"]
            and sum(init["mlp"].values()) == 3364
            and init["initialization"] == first["initial"] and init["unique"] and init["optimizer_fresh"],root)
    probes = [read(path/f"probe_{i:03d}.json") for i in PROBES]
    for i,p in zip(PROBES,probes):
        require(p["step"] == 0 and p["epoch"] == i and p["optimizer_step"] == i*347 and p["mlp"] == init["mlp"]
                and p["no_grad_writes"] and p["rng_parameters_steps_unchanged"]
                and sum(g["elements"] for g in p["isolation"].values()) == 699464-3364
                and not any(g["maximum"] for g in p["isolation"].values()), (root,i))
        for diff in [p["backward"],p["clipped"],p["combined"],p["delta"],*p["increments"].values()]:
            require(diff["l2"] <= 5e-5*max(1.,diff["reference"]),diff)
    epochs, stats = [], []
    for i,row in enumerate(rows):
        e = read(path/f"epoch_{i:03d}.json")
        draws = [row[f"validation_seed_{s}_inflow_mae"] for s in SEEDS]
        require(abs(sum(draws)/5-row["selection_value"]) < 1e-10,i)
        require(row["optimizer_steps"] == e["cumulative"] == 347*(i+1) and row["train_samples"] == 5540
                and e["updates"] == 347 and e["epoch"] == i and not e["skipped"] and not e["nonfinite"]
                and e["points"] == e["original_targets_checked"] == 5540*1406 and e["true_residual_nonzero"] == 14
                and e["valid"] == row["aux_valid"],i)
        with np.load(path/f"steps_{i:03d}.npz") as s:
            require(s["valid"].shape == (347,) and s["valid"].sum() == e["valid"],i)
            stats.append(np.stack([s[k] for k in ("mlp_main","mlp_aux","dot","update","global_combined")]))
        epochs.append(e)
    main,aux,dot,updates,norms = np.concatenate(stats,axis=1)
    both = (main>0) & (aux>0)
    ratios = aux[main>0]/main[main>0]
    return dict(init=init, first=first, probes=probes, epochs=[epochs[i] for i in PROBES],
                order=ar.identifier([r["sample_order_sha256"] for r in rows]), steps=len(norms),
                valid=sum(e["valid"] for e in epochs), empty=sum(e["empty"] for e in epochs),
                ratio=np.quantile(ratios,[.05,.5,.95]).tolist() if len(ratios) else None,
                cosine=float(np.mean(dot[both]/(main[both]*aux[both]))) if both.any() else None,
                conflicts=int((dot[both]<0).sum()), defined=int(both.sum()), update_mean=float(updates.mean()),
                clipped=sum(e["clipped"] for e in epochs), above_five=int((norms>5).sum()), maximum=float(norms.max()))


def run(batch, f, req):
    jobs, data = group(batch,f), batch["data"][f]
    task = TaskRun(dict(jobs["E0"]["config"],device="cpu"),task=TASK,rate=RATE,output_root=BASE,splits=())
    require(list(task.graph_info["node_ids"]) == data["edges"],f)
    train_sha = train_data_sha256(task.data_root,RATE,task.task,data["days"]["train"])
    models = {}
    for a,job in jobs.items():
        new = a in ("A","B")
        pin = product("archive",job["key"]) if new else historical(job,data)
        root = ar.verify(pin["archive"])
        require(root == OUT/job["relative_path"], root)
        cfg, meta = read(root/"resolved_config.json"), read(root/"run_metadata.json")
        for k in ("run_id","experiment_id","dataset_id","physical_definition_version","time_layout",
                  "train_sampling_seed","model_seed","evaluation_sampling_seeds","input_normalization_mode",
                  "epochs","amp","allow_tf32","input_window","projection_supervision","schedule_sha256",
                  "batch_size","eval_batch_size","loss","projection_raw_loss_weight","projection_consistency_weight",
                  "learning_rate","weight_decay","lr_scheduler","lr_warmup_epochs","clip_grad_norm","projection_aux"):
            require(cfg.get(k) == job["config"].get(k), (root,k))
        require(cfg.get("projection_weights","dynamic") == "dynamic" and cfg.get("count_projection","E") == "E"
                and not cfg.get("joint_obs_lower_bound") and cfg["calendar_sha256"] == data["calendar_sha256"]
                and cfg["task"] == TASK and cfg["penetration"] == RATE and meta["status"] == "completed"
                and meta["parameter_count"] == 699464 and meta["split_manifest_sha256"] == data["split_manifest_sha256"]
                and meta["state_normalization_sha256"] == data["state_normalization_sha256"], root)
        rows = history_rows(root)
        require([r["epoch"] for r in rows] == list(range(100)),root)
        for r in rows:
            require(r["train_batches"] == 347 and r["selection_value"] == r["val_inflow_mae"]
                    and abs(r["train_total_loss"]-r["train_supervised_mae"]-.5*r["train_raw_mae"]) < 2e-6
                    and abs(r["val_objective_loss"]-r["val_objective_final"]-.5*r["val_objective_raw"]) < 2e-6,(a,r["epoch"]))
        best = min(rows,key=lambda r:r["selection_value"])
        loss = min(rows,key=lambda r:r["val_objective_loss"])
        require(meta["best_epoch"] == best["epoch"] == pin.get("epoch",best["epoch"]) and
                abs(best["selection_value"]-read(root/"validation_sampling_metrics.json")["mean"]["inflow_mae"])<1e-5,a)
        last, secondary = root/"last_checkpoint.pt", root/"best_by_loss_checkpoint.pt"
        entry = models[a] = dict(path=job["relative_path"],sha=pin["sha"],archive=pin["archive"],
                                 epoch=best["epoch"],val=best["selection_value"],loss_epoch=loss["epoch"],
                                 loss_sha=ar.sha(secondary),last=ar.sha(last) if last.is_file() and a!="H" else None,
                                 isolation=pin.get("isolation"),manifest=pin.get("manifest"),
                                 tail_val=rows[-1]["val_inflow_mae"] if last.is_file() and a!="H" else None,
                                 seconds=sum(r["epoch_total_seconds"] for r in rows),
                                 peak=max(r["peak_gpu_memory_allocated_mb"] for r in rows))
        model = load(task,job,entry,train_sha,False)
        entry["state"] = digest(model.state_dict().items())
        other = torch.load(secondary, map_location="cpu",weights_only=False)
        require(other["epoch"] == loss["epoch"] and other["config"]["run_id"] == root.name,secondary)
        model.load_state_dict(other["model_state_dict"],strict=True)
        if new:
            entry["training"] = training_evidence(root,rows,cfg)
            ck = torch.load(last,map_location="cpu",weights_only=False)
            require(ck["epoch"] == 99 and ck["history"] == rows and ck["rng_state"] and ck["scheduler_state_dict"]
                    and set(int(s["step"]) for s in ck["optimizer_state_dict"]["state"].values()) == {34700},root)
    for k in ("first","order"):
        require(models["A"]["training"][k] == models["B"]["training"][k], (f,k))
    path = joint(req)
    result = dict(models=models,frequency=f,train_sha=train_sha,request=req,data=ar.identifier(data),time=time.time())
    write(path/"models.json",result)
    result["archive"] = seal(path,jobs.values(),f"{f} 主副轮次、100 轮更新、梯度隔离与 E0/H 来源通过")
    return result
