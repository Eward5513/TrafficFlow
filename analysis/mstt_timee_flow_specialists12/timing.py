"""Same-device, uncached full forward timing of the fixed deployment paths."""
from copy import deepcopy
import os
import time

import numpy as np
import torch

import experiment_archive as ar
from MSTT.flow_specialists.delivery import archive
from MSTT.flow_specialists.protocol import (BEST, FREQ, heartbeat, joint, opening, read, require, sha,
                                           stable, update, work)
from MSTT.frozen.training import reload
from MSTT.frozen.windows import build, windows, inputs
from MSTT.high703.evaluation import forward


def measure(call, params, passes, private):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    ms = []
    for _ in range(20):
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        ms.append((time.perf_counter()-t)*1000)
    median = float(np.median(ms))
    return dict(parameters=params, full=passes, private=private, median=median, p95=float(np.percentile(ms,95)),
                windows_per_second=32000/median, peak=torch.cuda.max_memory_allocated(),
                incremental=torch.cuda.max_memory_allocated()-before, samples=ms)


@torch.no_grad()
def one(state, freeze, f):
    ident = state["inputs"][f]
    legacy = ident["legacy"]
    from MSTT.flow_specialists.protocol import device_started
    old, cfg, table = build(legacy["A"]["job"],ident)
    device_started("deployment models on CUDA")
    args = inputs(windows(cfg,ident,"validation",42),slice(0,32))
    cls = table["road_class_id"]
    methods = state["plan"]["design"][f]["methods"]
    groups = state["plan"]["design"][f]["groups"]
    fits = freeze["fits"][f]["I"]
    def weight(name):
        w = [fits[k]["full"]["t"] if k else 0 for k in methods[name]]
        return torch.tensor(np.asarray(w)[cls],device="cuda",dtype=torch.float32)
    cpu = ar.cpu_root()
    refs = {"S":(cpu/legacy["S"]["job"]["result_rel"],legacy["S"]["sha256"])}
    for key,job in state["jobs"].items():
        if job["freq"]==f:
            refs[job["arm"]] = work(job),freeze["checkpoints"][key]["winners"]["I"]
    e = old.teacher
    output = {}
    for name in ("E","S","L","F","LS","LF")+(("Q4",) if f=="30min" else ()):
        nets = []
        for label in sorted({groups[k][i] for i,k in enumerate(methods[name]) if k}):
            folder,h = refs[label]
            path = folder/BEST["I"]
            require(sha(path)==h,path)
            net = deepcopy(e)
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["model_state_dict"],strict=True)
            idx = np.flatnonzero([bool(k and groups[k][i]==label) for i,k in enumerate(methods[name])])
            nets.append((net.eval(),torch.as_tensor(np.flatnonzero(np.isin(cls,idx)),device="cuda")))
        w = weight(name)
        def run():
            a = forward(e,args)[0]
            for model,roads in nets:
                b = forward(model,args)[0]
                a[:,roads] += w[roads,None,None]*(b[:,roads]-a[:,roads])
            return a
        output[name] = measure(run,699464*(len(nets)+1),len(nets)+1,0)
        nets.clear()
        heartbeat("cost",stage=f,method=name)
    for label in ("ABC" if f=="30min" else "A"):
        j = legacy[label]["job"]
        model = build(j,ident)[0]
        reload(model,cpu/j["result_rel"]/"expert")
        w = weight(label)
        output[label] = measure(lambda:model(*args,fixed=w),sum(p.numel() for p in model.parameters()),1,j["experts"])
    return output


def folder(state):
    return joint(state).with_name(state["generation"]+"_timing")


def benchmark(state):
    token = opening(state)
    freeze = read(joint(state)/"freeze.json")
    data = {f:one(state,freeze,f) for f in FREQ}
    stable(folder(state)/"cost.json",dict(uuid=os.environ["CUDA_VISIBLE_DEVICES"], device=torch.cuda.get_device_name(),
           opening=token, values=data, batch_size=32, warmup=5, repeats=20, fp32=True, split="validation",
           scope="first 32 seed 42, resident weights and device inputs; physical pairs, fixed blend, no I/O or prior"))


def publish(state):
    info = read(folder(state)/"cost.json")
    require(info["opening"]==opening(state) and set(info["values"])==set(FREQ), "timings")
    rec = archive("timing",folder(state),state["timing_rel"],dict(batch=state["batch"],code=state["code"],
                  runs=[j["result_rel"] for j in state["jobs"].values()], opening=info["opening"]))
    update(state,"joint","全方案同卡前向计时已验收",stage="timing",receipt=rec)
