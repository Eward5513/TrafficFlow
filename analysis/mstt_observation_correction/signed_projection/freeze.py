"""Freeze primary choices, bind historical read-only controls and verify actual updates."""
import time

import numpy as np
import torch

import experiment_archive as ar
import experiment_delivery as delivery
from MSTT.count_monitor import PROBES
from MSTT.model.functional_routing import digest
from MSTT.signed_projection_protocol import (BASE, CONFIG, NAME, NEW, RATE, ROOT, SEEDS, TASK, group, index_training,
                                           joint, product, read, require, seal, write)
from MSTT.run_contract import history_rows
from MSTT.trainer import TaskRun, train_data_sha256
from MSTT.trainer import assert_model_checkpoint_matches, assert_conservation_checkpoint, model_config


def load(run, job, lock, data_sha, tail):
    root = ar.cpu_root()/job["relative_path"]
    src = root/("last_checkpoint.pt" if tail else "best_checkpoint.pt")
    require(ar.sha(src) == lock["last" if tail else "sha"], src)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    require(ck["config"]["run_id"] == root.name and ck["data_file_sha256"] == data_sha
            and ck["graph_sha256"] == run.graph_info["graph_sha256"]
            and ck["epoch"] == (99 if tail else lock["epoch"]) and
            (tail or ck["selection_rule"] == "best_by_inflow"), src)
    cfg = job["config"]
    assert_conservation_checkpoint(ck, cfg, normalization_sha256=run.package["state_normalization_sha256"])
    run.model_config = model_config(cfg, run.task)
    assert_model_checkpoint_matches(ck, run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    for name, value in (("target_mean",run.mean_y),("target_std",run.std_y)):
        require(np.array_equal(getattr(model.projection,name).cpu().numpy(), np.asarray(value, dtype="f4")), name)
    return model.eval().requires_grad_(False)


def historical(job, data):
    f, arm = job["frequency"], job["arm"]
    old = ROOT/"analysis"/NAME/"report/gpu4/timee_obs_correction_gpu4_v1"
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
    require(any("timee_projection_aux_ab_gpu4_v1" in line and rel in line and str(marker) in line and source["sha256"] in line for line in lines), rel)
    obj = dict(path=rel, receipt=str(marker), sha256=ar.sha(ar.cpu_root()/marker))
    root = ar.verify(obj)
    receipt = read(ar.cpu_root()/marker)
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


def distribution(x):
    if not len(x):
        return dict(n=0,mean=None,q=[None]*5)
    return dict(n=len(x),mean=float(x.mean()),q=np.quantile(x,[0,.05,.50,.95,1]).tolist())


def gradient_stats(d, sel):
    x = {k:v[sel] for k,v in d.items()}
    n = len(x["step"])
    stats = {k:distribution(v) for k,v in x.items() if k not in ("step","valid","batch")}
    stats.update(n=n,clipped=int((x["clip"]<1).sum()),zero_pre=int((x["mlp_pre"]==0).sum()),
                 zero_main=int((x["mlp_main"]==0).sum()),over5=int((x["global_combined"]>5).sum()))
    if "mlp_aux" not in x:
        return stats
    a,b,u = x["mlp_pre"],x["mlp_main"],x["mlp_aux"]
    defined = (b>0)&(u>0)
    cosine = x["dot"][defined]/(b[defined]*u[defined])
    stats.update(cosine=distribution(cosine), conflicts=int((cosine<0).sum()),
                 conflict_rate=float((cosine<0).mean()) if len(cosine) else None, zero_aux=int((u==0).sum()))
    for name,den in (("ratio_pre",a),("ratio_main",b)):
        ratio = u[den>0]/den[den>0]
        stats[name] = dict(**distribution(ratio),over=[float((ratio>v).mean()) if len(ratio) else None
                                                   for v in (1,10,20)])
    both = (a>0)&(b>0)
    require(np.allclose(u[both]/a[both],u[both]/b[both]*x["clip"][both],rtol=2e-6,atol=1e-9),
            "post/pre ratios")
    return stats


def training_evidence(root, rows, cfg, path, arm):
    from MSTT.projection_aux_truth import MANIFEST
    folder = root/"signed_projection"
    init, first = read(folder/"init.json"), read(folder/"first.json")
    protocol = cfg["signed_projection"]
    require(init["physical_manifest"]==MANIFEST and init["signature"]==protocol
            and sum(init["mlp"].values())==3364 and init["parameters"]==699464
            and init["initialization"]==first["initial"] and init["unique"] and init["optimizer_fresh"],root)
    probes = [read(folder/f"probe_{i:03d}.json") for i in PROBES]
    for i,p in zip(PROBES,probes):
        require(p["step"]==0 and p["epoch"]==i and p["optimizer_step"]==347*i and p["mlp"]==init["mlp"]
                and p["no_grad_writes"] and p["rng_parameters_steps_unchanged"] and p["denominator"]==16*1406*4
                and p["mode"]==protocol["direction"] and ("derivatives" in p)==(arm!="A")
                and (p["aux"] is None)==(arm=="A")
                and sum(g["elements"] for g in p["isolation"].values())==699464-3364
                and not any(g["maximum"] for g in p["isolation"].values()),(root,i))
        diffs = [p["backward"],p["clipped"],p["combined"],p["delta"],*p["increments"].values()]
        if arm!="A":
            diffs.extend(p["derivatives"][k] for k in ("weight","logits"))
        require(all(d["l2"]<=5e-5*max(1.,d["reference"]) for d in diffs),p)
    epochs, blocks = [], []
    for i,row in enumerate(rows):
        e = read(folder/f"epoch_{i:03d}.json")
        draws = [row[f"validation_seed_{s}_inflow_mae"] for s in SEEDS]
        require(abs(sum(draws)/5-row["selection_value"])<1e-10 and row["train_samples"]==5540
                and row["optimizer_steps"]==e["cumulative"]==347*(i+1) and e["updates"]==347 and e["epoch"]==i
                and e["true_residual_nonzero"]==14 and e["points"]==5540*1406 and e["mode"]==protocol["direction"],i)
        with np.load(folder/f"steps_{i:03d}.npz") as z:
            d = dict(z)
        require(all(v.shape==(347,) and np.isfinite(v).all() for v in d.values())
                and np.array_equal(d["step"],347*i+np.arange(1,348)) and np.array_equal(d["batch"],[16]*346+[4])
                and np.array_equal(d["valid"],d["batch"]*1406) and ("mlp_aux" in d)==(arm!="A")
                and not any(d[k].any() for k in ("skipped","nonfinite","sum_over","replay_over","post_over"))
                and np.allclose(d["main"],d["projected_mae"]+.5*d["raw_mae"],rtol=2e-7)
                and np.allclose(d["clip"],np.minimum(1.,5/(d["global_pre"]+1e-6)))
                and np.allclose(d["mlp_pre"]*d["clip"],d["mlp_main"],rtol=2e-6,atol=1e-10),i)
        e.update(all=gradient_stats(d,slice(None)), clipped=gradient_stats(d,d["clip"]<1),
                 unclipped=gradient_stats(d,d["clip"]==1))
        epochs.append(e)
        blocks.append(d)
    write(path/f"gradients_{arm}.json",epochs)
    full = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    require(np.array_equal(full["step"],np.arange(1,34701)),root)
    cohorts = dict(all=slice(None),clipped=full["clip"]<1,unclipped=full["clip"]==1,
                   early=slice(0,3470),middle=slice(3470,31230),late=slice(31230,None))
    return dict(init=init,first=first,probes=probes,steps=len(full["step"]),
                stats={k:gradient_stats(full,sel) for k,sel in cohorts.items()},
                order=ar.identifier([r["sample_order_sha256"] for r in rows]),
                stream=ar.identifier([[r["rng_start_sha256"],r["rng_end_sha256"]] for r in rows]))


def run(batch, f, req):
    jobs, data = group(batch,f), batch["data"][f]
    task = TaskRun(dict(jobs["E0"]["config"],device="cpu"),task=TASK,rate=RATE,output_root=BASE,splits=())
    require(list(task.graph_info["node_ids"]) == data["edges"],f)
    train_sha = train_data_sha256(task.data_root,RATE,task.task,data["days"]["train"])
    models = {}
    path = joint(req)
    for a,job in jobs.items():
        new = a in NEW
        pin = product("archive" if new else "reuse",job["key"])
        root = ar.verify(pin["archive"])
        require(root == ar.cpu_root()/job["relative_path"], root)
        cfg, meta = read(root/"resolved_config.json"), read(root/"run_metadata.json")
        for k in ("run_id","experiment_id","dataset_id","physical_definition_version","time_layout",
                  "train_sampling_seed","model_seed","evaluation_sampling_seeds","input_normalization_mode",
                  "epochs","amp","allow_tf32","input_window","projection_supervision","schedule_sha256",
                  "batch_size","eval_batch_size","loss","projection_raw_loss_weight","projection_consistency_weight",
                  "learning_rate","weight_decay","lr_scheduler","lr_warmup_epochs","clip_grad_norm","projection_aux","signed_projection"):
            require(cfg.get(k) == job["config"].get(k), (root,k))
        require(cfg.get("projection_weights","dynamic") == ("signed" if new else "dynamic") and cfg.get("count_projection","E") == "E"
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
        assert_conservation_checkpoint(other,job["config"],normalization_sha256=task.package["state_normalization_sha256"])
        assert_model_checkpoint_matches(other,task.model_config.to_dict())
        require(other["data_file_sha256"]==train_sha and other["graph_sha256"]==task.graph_info["graph_sha256"],a)
        model.load_state_dict(other["model_state_dict"],strict=True)
        if new:
            entry["training"] = training_evidence(root,rows,cfg,path,a)
            require(entry["training"]["init"]["train_sha256"]==train_sha,a)
            ck = torch.load(last,map_location="cpu",weights_only=False)
            require(ck["epoch"] == 99 and ck["history"] == rows and ck["rng_state"] and ck["scheduler_state_dict"]
                    and set(int(s["step"]) for s in ck["optimizer_state_dict"]["state"].values()) == {34700},root)
    for k in ("first","order","stream"):
        require(all(models["A"]["training"][k]==models[a]["training"][k] for a in NEW),(f,k))
    result = dict(models=models,frequency=f,train_sha=train_sha,request=req,data=ar.identifier(data),time=time.time())
    write(path/"models.json",result)
    result["archive"] = seal(path,jobs.values(),f"{f} 主副轮次、100 轮更新、梯度隔离与 E0/H 来源通过")
    return result
