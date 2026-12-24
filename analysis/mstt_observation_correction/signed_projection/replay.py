"""Archive-first replay. Only a missing readout (including last epoch) reserves a GPU."""
from pathlib import Path

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
from MSTT.model.conservation import conservation_residual, project_conservation
from MSTT.projection_aux_truth import training_reference
from MSTT.signed_projection_protocol import (BASE, BATCH, NAME, OUT, NEW, QC, RATE, SEEDS, TASK, group, joint,
                                           product, read, require, seal, write)
from MSTT.trainer import TaskRun, move_batch
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from ..audit import validate_dataset
from ..counts.replay import DAYS, SIZE, predict, reference
from .freeze import load


def pack(root, key, seed):
    return Path(root)/f"{key}_{seed}.npz"


def task_for(jobs, split, device):
    return TaskRun(dict(jobs["E0"]["config"],device=device),task=TASK,rate=RATE,output_root=BASE,
                   splits=("train","validation") if split=="validation" and device=="cpu" else (split,))


def validate_truth(y):
    require(np.isfinite(y).all() and (y>=0).all() and np.array_equal(y,np.rint(y))
            and not np.any(y[...,3]-y[...,2]-y[...,0]+y[...,1]),"physical target")


def sources(batch, f, split, req, frozen):
    jobs, data = group(batch,f), batch["data"][f]
    path = joint(req)
    run = task_for(jobs,split,"cpu")
    require(list(run.graph_info["node_ids"]) == data["edges"],f)
    qc, missing = {}, []
    if split == "validation":
        d = run.datasets["train"]
        qc["train"] = validate_dataset(d,data,"train")
        train_y, weekdays = training_reference(data["days"]["train"])
        require(np.array_equal(train_y, d.y_raw) and np.array_equal(weekdays, d.day_index), f)
        y, x = d.y_raw[:,0,:,0], d.x_raw[:,-1,:,0]
        require(y.shape == x.shape == (20*277,1406) and ((0<=x)&(x<=y)).all(),f)
        write(path/"train42.json",dict(Y=float(y.sum(dtype="f8")),X=float(x.sum(dtype="f8")),
                                       n=int(y.size),seed=42,train_sha=frozen["train_sha"]))
    for seed, loader in iter_sampling_loaders(run.loaders[split]):
        d = loader.dataset
        qc[str(seed)] = validate_dataset(d,data,split)
        require(qc[str(seed)]["truth"] == qc["42"]["truth"] and len(d) == DAYS[split]*277
                and np.array_equal(d.window_start_slot+11,d.target_slot),seed)
        validate_truth(d.y_raw)
        np.savez(path/f"{seed}.npz",y=d.y_raw[:,0],x=d.x_raw[:,-1,:,0],slots=d.target_slot,
                 weekday=d.day_index,rest=d.day_type,index=np.arange(len(d)))
        for a, lock in frozen["models"].items():
            root = ar.cpu_root()/lock["path"]
            ref = reference(root,lock,split,seed,d)
            if len(ref) != 3:
                missing.append([a,seed])
            if lock["last"] and lock["epoch"] != 99:
                missing.append([a+"_100",seed])
            qc[str(seed)][a] = sorted(ref)
    require(set(qc)-{"train"} == set(map(str,SEEDS)),split)
    write(path/"qc.json",qc)
    write(path/"keys.json",dict(frequency=f, split=split, seeds=SEEDS, days=data["days"][split],edges=data["edges"],
                                order="seed, day, target_slot 11..287, edge_id", missing=missing,
                                request=req, frozen=frozen["archive"]))
    return dict(shared=str(ar.cpu_root()/path.relative_to(OUT)), missing=missing, split=split, frequency=f,
                archive=seal(path,jobs.values(),f"{f} {split} 五采样原始物理量、主键和预测身份核对"))


@torch.inference_mode()
def infer(batch, f, split, req, frozen, source):
    if not source["missing"]:
        return dict(missing=[], paths={})
    jobs = group(batch,f)
    run = task_for(jobs,split,"cuda:0")
    paths, models = {}, {}
    for key,seed in source["missing"]:
        if key in models:
            continue
        a = key.split("_")[0]
        models[key] = load(run,jobs[a],frozen["models"][a],frozen["train_sha"],key!=a)
    for seed,loader in iter_sampling_loaders(run.loaders[split]):
        for key,model in models.items():
            if [key,seed] not in source["missing"]:
                continue
            chunks, order = [], []
            for b in loader:
                order.append(b["sample_index"].reshape(-1).numpy())
                chunks.append(tuple(x.cpu().numpy() for x in predict(model,move_batch(b,run.device))))
            require(np.array_equal(np.concatenate(order),np.arange(len(loader.dataset))), (key,seed))
            z,w,native = [np.concatenate(p) for p in zip(*chunks)]
            file = pack(req["folder"],key,seed)
            np.savez(file,z=z,w=w,native=native,index=np.arange(len(z)),slots=loader.dataset.target_slot)
            paths[file.name] = ar.sha(file)
            print("frozen inference",key,split,seed,flush=True)
    return dict(paths=paths,folder=req["folder"],missing=source["missing"])


def checked(z,w,native,y,mean,std,signed,case):
    require(z.shape==w.shape==native.shape==y.shape and all(np.isfinite(x).all() for x in (z,w,native)),case)
    z,w,native = map(torch.from_numpy,(z,w,native))
    require(signed or ((w>=0)&(w<=1)).all(),("softmax range",case))
    replay = ((project_conservation(z,w)-mean)/std)*std+mean
    double = project_conservation(z.double(),w.double())
    r = conservation_residual(z.double())
    weight_sum = w.double().sum(-1)
    theory = r*(1-weight_sum)
    measures = dict(sum=(weight_sum-1).abs(), replay=(replay-native).abs().amax(-1),
                    native=conservation_residual(native.double()).abs(),
                    algebra=(conservation_residual(double)-theory).abs())
    qc = {}
    bad = False
    for k,v in measures.items():
        over = int((v>QC[k+"_atol"]).sum())
        qc[k] = dict(mean=float(v.mean()), p99=float(torch.quantile(v,.99)), maximum=float(v.max()),
                     over=over, index=int(v.argmax()))
        bad |= bool(over)
    if bad:
        write(case.with_suffix(".json"),qc)
        np.savez(case,z=z.numpy(),w=w.numpy(),native=native.numpy(),y=y)
        raise ValueError(("native QC",case,qc))
    err = (native.double()-torch.from_numpy(y)).abs()
    return dict(mae=err.mean((0,1)).tolist(), qc=qc, n=y.shape[0]*1406)


def collect(batch, f, split, req, frozen, source):
    jobs, data = group(batch,f), batch["data"][f]
    inference = product(split+"_infer",f)
    require(inference["missing"] == source["missing"], f)
    shared = ar.verify(source["archive"])
    run = task_for(jobs,split,"cpu")
    mean,std = [torch.as_tensor(v,dtype=torch.float32) for v in data["scales"][2:]]
    paths, qc, archives = {}, {}, []
    for a,job in jobs.items():
        exp = dr.training_candidates(OUT/job["relative_path"])[1].parents[1]
        path = dr.audit_generation_dir(exp,NAME,BATCH,f"{split}_{a}_{f}_{req['attempt']}")
        path.mkdir(parents=True)
        paths[a],qc[a] = str(path),{}
    for seed,loader in iter_sampling_loaders(run.loaders[split]):
        d = loader.dataset
        with np.load(shared/f"{seed}.npz") as keys:
            y = keys["y"]
            require(np.array_equal(keys["x"],d.x_raw[:,-1,:,0])
                    and np.array_equal(keys["weekday"],d.day_index) and np.array_equal(keys["rest"],d.day_type)
                    and np.array_equal(y,d.y_raw[:,0]) and np.array_equal(keys["slots"],d.target_slot)
                    and np.array_equal(keys["index"],np.arange(len(d))), seed)
        for a,lock in frozen["models"].items():
            root = ar.cpu_root()/lock["path"]
            ref = reference(root,lock,split,seed,d)
            keys = [a] + ([a+"_100"] if lock["last"] and lock["epoch"]!=99 else [])
            for key in keys:
                fields = ("raw_pred_physical","correction_weights","pred_raw")
                if [key,seed] in inference["missing"]:
                    file = pack(inference["folder"],key,seed)
                    require(ar.sha(file) == inference["paths"][file.name], file)
                    with np.load(file) as zf:
                        require(np.array_equal(zf["index"],np.arange(len(d))) and np.array_equal(zf["slots"],d.target_slot),file)
                        values = [zf[k] for k in ("z","w","native")]
                    if key == a:
                        for k,v in zip(fields,values):
                            require(k not in ref or np.allclose(ref[k],v,atol=2e-5,rtol=1e-5),(key,k))
                else:
                    values = [ref[k] for k in fields]
                z,w,native = values
                stats = checked(z,w,native,y,mean,std,a in NEW,Path(paths[a])/f"failure_{key}_{seed}.npz")
                if key == a:
                    metrics = read(root/f"{split}_sampling_metrics.json")["per_seed"][str(seed)]
                    for field,value in zip(("inflow_mae","outflow_mae","accumulation_start_mae","accumulation_end_mae","mae"),
                                           [*stats["mae"],np.mean(stats["mae"])]):
                        require(abs(metrics[field]-value) < 1e-5,(a,seed,field,value,metrics[field]))
                stats["source"] = "strict inference" if [key,seed] in inference["missing"] else "primary archive"
                qc[a][f"{key}_{seed}"] = stats
                residual = conservation_residual(torch.from_numpy(z).double()).numpy()
                np.savez(pack(paths[a],key,seed), z=z,w=w,native=native,r=residual)
    for a,path in paths.items():
        require(sum(qc[a][f"{a}_{s}"]["n"] for s in SEEDS) == 5*SIZE*DAYS[split],a)
        write(Path(path)/"qc.json",dict(metrics=qc[a],lock=frozen["models"][a],keys=source["archive"],request=req))
        archives.append(seal(Path(path),[jobs[a]],f"{f} {a} {split} 冻结读出与正式评分核对通过"))
    record = joint(req)
    write(record/"inference.json",dict(request=req,inference=inference,keys=source["archive"],outputs=archives))
    proof = seal(record,jobs.values(),f"{f} {split} 已核对补推记录和六组同键原件")
    return dict(split=split, frequency=f, shared=str(shared),archive=proof,
                dirs={a:str(ar.cpu_root()/obj["path"]) for a,obj in zip(paths,archives)},
                archives=archives, keys=source["archive"])


def run(batch, f, req):
    stage = req["stage"]
    split = stage.split("_")[0]
    frozen = product("freeze",f)
    if split == "test":
        fit = product("fit",f)
        lock = ar.verify(fit["archive"])/"lock.json"
        require(ar.sha(lock) == fit["sha"] and read(lock)["timestamp"] < req["started"]
                and read(lock)["models"] == {a:v["sha"] for a,v in frozen["models"].items()},f)
    if stage.endswith("_sources"):
        return sources(batch,f,split,req,frozen)
    source = product(split+"_sources",f)
    require(source["frequency"] == f and source["split"] == split,f)
    if stage.endswith("_infer"):
        return infer(batch,f,split,req,frozen,source)
    return collect(batch,f,split,req,frozen,source)
