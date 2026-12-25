"""Read-only same-window gradient and timing measurements on the four matched models."""
from collections import defaultdict
import json
import math
import time

import numpy as np
import torch

from MSTT.flow_stock_protocol import (NEW, OUT, RATE, SEEDS, generation, group, product, read, require, write)
from MSTT.model.functional_routing import digest
from MSTT.trainer import _restore_rng, _rng_state, move_batch, predict_with_aux
from MSTT.utils.losses import conservation_objective
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from .sources import FIELDS, ROLES, SPLITS, freeze, load, locate, task


def modules(model):
    sets = defaultdict(list)
    for i,(key,p) in enumerate(model.named_parameters()):
        if key.startswith(("embedding.","adaptive.")):
            sets["embedding"].append(i)
        elif key.startswith("projection."):
            sets["projection"].append(i)
        elif key.startswith(("head.","stock_head.")):
            label = ("stock_" if key.startswith("stock_") else "flow_") if model.parallel_tsf else ""
            sets[label+"head"].append(i)
        else:
            root, branch, module, *_ = key.split(".")
            require(root=="blocks" and branch in ("0","1"),key)
            name = {"temporal":"T","spatial":"S","ffn":"FFN"}[module.removesuffix("_norm")]
            private = model.parallel_tsf and (name=="FFN" or not model.shared_attention)
            label = ("stock_" if branch=="1" else "flow_") if private else ""
            sets[label+name].append(i)
            if not model.shared_attention:
                sets[label+"TSF"].append(i)
    return sets


def geometry(f,n):
    a,b,d = [float(v) for v in (f@f,n@n,f@n)]
    require(all(math.isfinite(x) for x in (a,b,d)),"gradient finite")
    return dict(norm_F=math.sqrt(a),norm_N=math.sqrt(b),dot=d,
                ratio=math.sqrt(a/b) if a and b else None, cos=d/math.sqrt(a*b) if a and b else None,
                negative=int(d<0) if a and b else None,
                R_F=1+d/a if a else None,R_N=1+d/b if b else None)


def window(run, model, groups, b, mask, arm):
    out = predict_with_aux(model,b,amp="none",device=run.device)
    target = b["y_raw"]
    loss,_ = conservation_objective(run.criterion,out,target,run.config)
    terms = {stage:run.criterion.elementwise(out[stage+"_pred"],target) for stage in ("raw","final")}
    params = list(model.parameters())
    def grad(value):
        derivatives = torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for p,g in zip(params,derivatives)]

    def pair(t):
        return [t[..., :2].sum()/t.numel(),t[..., 2:].sum()/t.numel()]

    stages = {}
    for stage,values in terms.items():
        stages[stage] = pair(run.criterion.select(values))
    stages["objective"] = [f+.5*r for f,r in zip(stages["final"],stages["raw"])]
    gap = abs(float(sum(stages["objective"])-loss))
    require(gap < 1e-5, gap)
    if arm=="A":
        # Each subset is divided by the full count. Their sum recovers the complete gradient.
        t = terms["final"]+.5*terms["raw"]
        for part in ("S","Z"):
            stages[part] = [x*(len(mask[part])/1406) for x in pair(t.index_select(-2,mask[part]))]
    if arm=="D":
        for key in ("raw_pred","final_pred"):
            g, = torch.autograd.grad(loss,out[key],retain_graph=True)
            require(not torch.count_nonzero(g.index_select(-2,mask["Z"])),key)
    rows = {}
    vectors = {}
    for stage, pair_loss in stages.items():
        g = [grad(v) for v in pair_loss]
        flat = [torch.cat([p.flatten() for p in task_g]).double() for task_g in g]
        vectors[stage] = flat
        rows[stage] = {}
        for label,indices in groups.items():
            v = [torch.cat([all_g[i].flatten() for i in indices]).double() for all_g in g]
            rows[stage][label] = geometry(*v)
    full = torch.cat([p.flatten() for p in grad(loss)]).double()
    gf,gn = vectors["objective"]
    delta = float((gf+gn-full).abs().max())
    require(torch.allclose(gf+gn,full,atol=2e-5,rtol=2e-4),delta)
    if arm=="A":
        for j in (0,1):
            torch.testing.assert_close(vectors["S"][j]+vectors["Z"][j],vectors["objective"][j],atol=2e-5,rtol=2e-4)
    if arm in ("B","C"):
        for suffix in ("FFN","head"):
            require(rows["raw"]["flow_"+suffix]["norm_N"]==rows["raw"]["stock_"+suffix]["norm_F"]==0,suffix)
    return dict(loss=float(loss.detach()),loss_gap=gap,gradient_gap=delta,stages=rows)


@torch.no_grad()
def benchmark(run, model, data):
    b = move_batch(torch.utils.data.default_collate([data[i] for i in range(32)]),run.device)
    def step():
        return predict_with_aux(model,b,amp="none",device=run.device)
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    timing = []
    for _ in range(15):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        timing.append((time.perf_counter()-start)*1000)
    return dict(batch=32,device=torch.cuda.get_device_name(0),samples_ms=timing,ms=float(np.median(timing)))


@torch.no_grad()
def replay(run, model, loader, out):
    chunks = []
    for batch in loader:
        b = move_batch(batch,run.device)
        z = predict_with_aux(model,b,amp="none",device=run.device)
        chunks.append([v.cpu().numpy() for v in [run.criterion.denormalize(z["raw_pred"]),z["correction_weights"],
                       run.criterion.final_counts(z)]])
    d = loader.dataset
    np.savez(out,**{k:np.concatenate(v) for k,v in zip(FIELDS,zip(*chunks))},sample_index=np.arange(len(d)),
             target_slot=d.target_slot,day_index=d.day_index,window_start_slot=d.window_start_slot,
             y_raw=d.y_raw,day_type=d.day_type)


def run(batch,f,req):
    path = generation(req)
    data = batch["data"][f]
    jobs = group(batch,f)
    mask = {k:torch.tensor(batch["mask"][k],device="cuda:0") for k in ("S","Z")}
    locks = {}
    replays = {}
    for a,job in jobs.items():
        arm = "A" if a=="E0" else a
        r = task(job,"cuda:0",("train","validation","test"))
        lock = product("reuse",job["key"])["lock"] if arm=="A" else freeze(r,job,data)
        locks[arm] = lock
        model = load(r,lock,"inflow")
        groups = modules(model)
        names = list(dict(model.named_parameters()))
        lock["groups"] = {k:[names[i] for i in indices] for k,indices in groups.items()}
        first = r.loaders["train"]
        state = _rng_state(first)
        ds = {s:r.datasets[s] for s in ("train","validation")}
        try:
            lock["timing"] = benchmark(r, model, ds["validation"])
            with (path/(arm+".jsonl")).open("w") as stream:
                for split,d in ds.items():
                    for i,day in enumerate(data["days"][split]):
                        for slot in (36,96,144,216):
                            index = i*277+slot-11
                            b = move_batch(torch.utils.data.default_collate([d[index]]),r.device)
                            require(int(b["target_slot"])==slot and int(b["window_start_slot"])==slot-11
                                    and int(b["day_type"])==int(data["calendar"][day]["arranged_rest"]),day)
                            rec = window(r,model,groups,b,mask,arm)
                            row = dict(arm=arm,split=split,date=day,slot=slot,seed=42,index=index,
                                       day_type=int(b["day_type"]),**rec)
                            stream.write(json.dumps(row,allow_nan=False)+"\n")
                        print("gradient",f,arm,day,flush=True)
            require(digest(model.named_parameters())==lock["inflow"]["weights"]
                    and all(p.grad is None for p in model.parameters()),arm)
        finally:
            _restore_rng(state,first)
        for split in SPLITS:
            for seed,loader in iter_sampling_loaders(r.loaders[split]):
                for role in ROLES[:1] if lock["same"] else ROLES:
                    if locate(lock,role,split,seed,len(loader.dataset)) is None:
                        require(arm=="A","new run must retain both roles")
                        key = f"{role}_{split}_{seed}"
                        replay(r,load(r,lock,role),loader,path/(key+".npz"))
                        replays[key] = lock[role]["sha"]
    for field in ("first_rng","order"):
        require(len({locks[a][field] for a in NEW})==1,field)
    require(len({locks[a]["init"]["reference"] for a in NEW})==1 and
            locks["D"]["init"]["initial"]==locks["D"]["init"]["reference"],"paired initialization")
    write(path/"freeze.json",dict(locks=locks,replays=replays,request=req,mask=batch["mask"]["sha256"]))
    return dict(folder=str(path),replays=replays)
