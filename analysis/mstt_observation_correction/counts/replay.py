"""Native model seal, aligned physical replay and archival of immutable split shards."""
from pathlib import Path
import time

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
from MSTT.count_protocol import (AUDIT, BASE, BATCH, DOCS, MODE, NAME, OUT, RATE, SEEDS, TASK,
                                 product, read, require, write)
from MSTT.count_monitor import PROBES
from MSTT.model.conservation import project_conservation
from MSTT.model.count_projection import project
from MSTT.run_contract import history_rows
from MSTT.trainer import (TaskRun, assert_model_checkpoint_matches, assert_conservation_checkpoint,
                          model_config, move_batch, predict_with_aux, train_data_sha256)
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from ..audit import validate_dataset

COLS = ("E","N","R0","R+","J2","J4")
DAYS = dict(validation=4, test=5)
SIZE = 277*1406


def jobs(batch, f):
    return {a: (batch["reuse"] if a in "AH" else batch["jobs"])[a+"_"+f] for a in "ABCDH"}


def freeze(batch, f):
    data = batch["data"][f]
    models = {}
    for a, job in jobs(batch, f).items():
        pin = product("reuse" if a in "AH" else "archive", job["key"])
        root = ar.verify(pin["archive"])
        require(root == OUT/job["relative_path"], root)
        cfg = read(root/"resolved_config.json")
        meta = read(root/"run_metadata.json")
        for k in ("run_id","experiment_id","dataset_id","physical_definition_version","time_layout",
                  "train_sampling_seed","model_seed","evaluation_sampling_seeds","input_normalization_mode",
                  "epochs","amp","allow_tf32","input_window","projection_supervision","schedule_sha256",
                  "batch_size","eval_batch_size","loss","projection_raw_loss_weight","projection_consistency_weight"):
            require(cfg[k] == job["config"][k], (k,root))
        require(cfg.get("count_projection","E") == MODE[a] and cfg["calendar_sha256"] == data["calendar_sha256"]
                and cfg["task"] == TASK and cfg["penetration"] == RATE and not cfg.get("joint_obs_lower_bound")
                and meta["split_manifest_sha256"] == data["split_manifest_sha256"]
                and meta["state_normalization_sha256"] == data["state_normalization_sha256"], root)
        rows = history_rows(root)
        require([x["epoch"] for x in rows] == list(range(100)) and all(r["train_batches"] == 347 for r in rows), root)
        best = min(rows, key=lambda x:x["selection_value"])
        loss = min(rows, key=lambda x:x["val_objective_loss"])
        require(ar.sha(root/"best_checkpoint.pt") == pin["sha"] and pin.get("epoch",best["epoch"]) == best["epoch"]
                and abs(best["selection_value"]-read(root/"validation_sampling_metrics.json")["mean"]["inflow_mae"]) < 1e-5, a)
        last = root/"last_checkpoint.pt"
        tail = ar.sha(last) if last.exists() and a != "H" else None
        entry = models[a] = dict(path=job["relative_path"], archive=pin["archive"], sha=pin["sha"],
                                epoch=best["epoch"], val=best["selection_value"], last=tail,
                                loss_epoch=loss["epoch"], loss_sha=ar.sha(root/"best_by_loss_checkpoint.pt"),
                                seconds=sum(x["epoch_total_seconds"] for x in rows),
                                peak=max(x["peak_gpu_memory_allocated_mb"] for x in rows),
                                parameters=meta["parameter_count"], calibration_input=a=="H")
        if a in "BCD":
            evidence = root/"count_evidence"
            probes = [read(evidence/f"probe_{i:03d}.json") for i in PROBES]
            require(tail and all(p["epoch"] == i and p["step"] == 0 and p["denominator"] == 16*1406*4
                                 and p["groups"]["all"]["total"] for p,i in zip(probes, PROBES)), a)
            order = []
            for i in range(100):
                ep = read(evidence/f"epoch_{i:03d}.json")
                require(ep["epoch"] == i and len(ep["train"]["preclip"]) == 347 and
                        ep["train"]["n"] == ep["validation"]["n"] == 20*SIZE, i)
                order.append(ep["train"]["order_sha256"])
            entry.update(probes=probes, initialization=read(evidence/"init.json")["initialization"],
                         shuffle=ar.identifier(order), final_stats=ep)
    for k in ("initialization","shuffle"):
        require(len({models[a][k] for a in "BCD"}) == 1,k)
    require(len({ar.identifier([p["samples"] for p in models[a]["probes"]]) for a in "BCD"}) == 1, f)
    require({r["parameters"] for r in models.values()} == {699464}, f)
    return dict(frequency=f, models=models, timestamp=time.time(), data_digest=ar.identifier(data))


def deliver_part(path, runs, label, reports=()):
    item = delivery.deliver(path, DOCS/path.name, module=NAME, batch=BATCH, generation=path.name,
                            runs=runs, scope=label, reports=reports)
    require(item["index"] == "written" and OUT/item["archive"]["path"] == path, item["key"])
    return item["archive"]


def joint(req, f):
    path = AUDIT/(req["stage"]+"_"+f+"_"+req["attempt"])
    path.mkdir(parents=True, exist_ok=False)
    return path


def load(run, job, lock, data_sha, tail):
    root = OUT/job["relative_path"]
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


def readouts(z,w,mean,std):
    """Every column starts at z,w. Reproduce E's original FP32 scaler convention."""
    e = project_conservation(z, w)
    e = ((e-mean)/std)*std+mean
    n, aux = project(z, w, "N")
    pair = (n, aux["face"])
    j2, c = project(z, w, "J2", continuous=pair)
    j4, d = project(z, w, "J4", continuous=pair)
    nearest = (c["candidates"]*c["nearest"].unsqueeze(-1)).sum(-2)
    return {"E":e, "N":n.float(), "R0":e[..., :1].round(), "R+":nearest.float(),
            "J2":j2.float(), "J4":j4.float()}, {"J2":c, "J4":d}


def reference(root, lock, split, seed, d):
    path = root/"predictions"/f"seed_{seed}"/(split+".npz")
    if not path.is_file():
        return {}
    side = read(path.with_suffix(".identity.json"))
    require(side["checkpoint_role"] == "inflow" and side["run_id"] == root.name and
            side["checkpoint_sha256"] == lock["sha"] and side["seed"] == seed and side["split"] == split
            and side["sample_count"] == len(d), path)
    with np.load(path) as a:
        for key in ("day_index","target_slot","window_start_slot"):
            require(np.array_equal(a[key].reshape(-1), getattr(d,key)), key)
        require(np.array_equal(a["sample_index"].reshape(-1),np.arange(len(d)))
                and np.array_equal(a["y_raw"],d.y_raw), path)
        return {k:a[k][:,0] for k in ("pred_raw","raw_pred_physical","correction_weights") if k in a}


def predict(model, b):
    out = predict_with_aux(model, b, amp="none", device=b["x"].device)
    m = model.projection
    z = out["raw_pred"][:,0]*m.target_std+m.target_mean
    native = (out["final_physical"][:,0] if "final_physical" in out
              else out["final_pred"][:,0]*m.target_std+m.target_mean)
    return z, out["correction_weights"][:,0], native


@torch.inference_mode()
def run(batch, f, split, req):
    group, data = jobs(batch, f), batch["data"][f]
    frozen = product("freeze", f)
    if split == "test":
        require(product("fit", f)["locked"] and product("fit", f)["timestamp"] < req["started"], f)
    shared = joint(req, f)
    write(shared/"freeze.json", frozen)
    write(shared/"data.json", data)
    write(shared/"request.json", req)
    locks = frozen["models"]
    dirs = {}
    for a, item in locks.items():
        experiment = dr.training_candidates(OUT/item["path"])[1].parents[1]
        path = dr.audit_generation_dir(experiment, NAME, BATCH, f"{split}_{a}_{f}_{req['attempt']}")
        path.mkdir(parents=True)
        write(path/"lock.json", dict(item, stage=split, data=frozen["data_digest"], version=req["version"]))
        dirs[a] = path
    task = TaskRun(group["A"]["config"], task=TASK, rate=RATE, output_root=BASE,
                   splits=("train","validation") if split == "validation" else ("test",))
    require(list(task.graph_info["node_ids"]) == data["edges"], "road order")
    data_sha = train_data_sha256(task.data_root, RATE, task.task, data["days"]["train"])
    models = {a+("_100" if tail else ""):load(task, group[a], item, data_sha, tail)
              for a,item in locks.items() for tail in ([False,True] if item["last"] else [False])}
    qc = {}
    if split == "validation":
        d = task.datasets["train"]
        qc["train"] = validate_dataset(d, data, "train")
        y, x = d.y_raw[:,0,:,0], d.x_raw[:,-1,:,0]
        require(y.size == 20*SIZE and np.all((x >= 0) & (x <= y)), f)
        np.savez(shared/"train42.npz", Y=y, X=x, slots=d.target_slot, road_mean=y.mean(0,dtype="f8"))
    for seed, loader in iter_sampling_loaders(task.loaders[split]):
        d = loader.dataset
        qc[str(seed)] = validate_dataset(d, data, split)
        require(qc[str(seed)]["truth"] == qc["42"]["truth"] and len(d) == DAYS[split]*277, seed)
        require(np.array_equal(d.y_raw, np.rint(d.y_raw)) and np.all(d.y_raw>=0), "vehicle units")
        np.savez(shared/f"{seed}.npz", y=d.y_raw[:,0], x=d.x_raw[:,-1], slots=d.target_slot,
                 weekday=d.day_index, rest=d.day_type, index=np.arange(len(d)))
        for key, model in models.items():
            a = key[0]
            root = OUT/locks[a]["path"]
            ref = reference(root,locks[a],split,seed,d) if key == a else {}
            chunks = []
            for b in loader:
                b = move_batch(b,task.device)
                z, w, native = predict(model,b)
                if a == "H" and not chunks and split == "validation":
                    changed = dict(b)
                    for k in ("x","x_raw"):
                        changed[k] = b[k].clone()
                        changed[k][:,-1] = b[k][:,-1].roll(1,0)
                        require(not torch.equal(changed[k], b[k]), k)
                    require(all(torch.equal(t,u) for t,u in zip((z,w,native),predict(model,changed))),
                            "H last-step leakage")
                    qc[str(seed)]["isolation"] = True
                chunks.append(tuple(v.cpu().numpy() for v in (z,w,native)))
            z,w,native = [np.concatenate(parts) for parts in zip(*chunks)]
            require(all(np.isfinite(v).all() for v in (z,w,native)) and np.max(abs(w.sum(-1)-1)) < 1e-6, key)
            maxima = {}
            for field, values in (("pred_raw",native),("raw_pred_physical",z),("correction_weights",w)):
                if field in ref:
                    maxima[field] = float(np.max(abs(values-ref[field])))
                    require(np.allclose(values,ref[field],atol=2e-5,rtol=1e-5), (key, field, maxima))
            require(a in "AH" or key != a or len(ref)==3, key)
            errors = abs(native.astype("f8")-d.y_raw[:,0])
            channel_mae = errors.mean((0,1))
            if key == a:
                metrics = read(root/f"{split}_sampling_metrics.json")["per_seed"][str(seed)]
                for name, value in zip(("inflow_mae","outflow_mae","accumulation_start_mae","accumulation_end_mae","mae"),
                                       [*channel_mae,errors.mean()]):
                    require(abs(metrics[name]-value) < 1e-5,(key,seed,name,value,metrics[name]))
            qc[str(seed)][key] = dict(maxima=maxima, channel_mae=channel_mae.tolist(), replayed_missing=key==a and len(ref)<3)
            np.savez(dirs[a]/f"{key}_{seed}.npz", z=z, w=w, native=native)
            print("replay",f,split,seed,key,channel_mae,flush=True)
    archives = []
    for a,path in dirs.items():
        write(path/"qc.json", {str(s):{k:v for k,v in qc[str(s)].items() if k[0]==a} for s in SEEDS})
        archives.append(deliver_part(path,[locks[a]["path"]],f"{f} {a} {split} 冻结重放，五采样逐点核对"))
    write(shared/"qc.json",qc)
    write(shared/"sources.json",archives)
    archives.append(deliver_part(shared,[m["path"] for m in locks.values()],f"{f} {split} 对齐通过，{SIZE*5*DAYS[split]} 点"))
    return dict(archives=archives, shared=str(shared), dirs=dirs, models=list(models), split=split, frequency=f)


def shard(row, seed, key):
    with np.load(Path(row["dirs"][key[0]])/f"{key}_{seed}.npz") as z:
        return [torch.as_tensor(z[k], device="cuda") for k in ("z","w","native")]


def tensors(path):
    with np.load(path) as d:
        return {k:torch.as_tensor(d[k],device="cuda") for k in d}
