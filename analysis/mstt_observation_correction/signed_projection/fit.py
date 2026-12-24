"""Five FP64 fits per frequency. No test reader in this stage."""
import time

import numpy as np
import torch

import experiment_archive as ar
from MSTT.signed_projection_protocol import read, ARMS, SEEDS, group, joint, product, require, seal, write
from ..counts.calibrate import TOL, solve
from .replay import pack


def run(batch, f, req):
    val = product("validation",f)
    require(val["split"] == "validation" and val["frequency"] == f, f)
    for obj in val["archives"]+[val["keys"]]:
        ar.verify(obj)
    root = ar.verify(val["keys"])
    train = read(root/"train42.json")
    sums = [train["Y"],train["X"]]
    require(train["seed"]==42 and train["n"]==20*277*1406 and sums[0]>0 and 0<=sums[1]<=sums[0]
            and train["train_sha"]==product("freeze",f)["train_sha"],f)
    c = (sums[0]-sums[1])/sums[0]
    values = {k:[] for k in ("y","x","H",*ARMS)}
    for seed in SEEDS:
        with np.load(root/f"{seed}.npz") as z:
            values["y"].append(z["y"][...,0].ravel())
            values["x"].append(z["x"].ravel())
        for a in ("H",*ARMS):
            with np.load(pack(val["dirs"][a],a,seed)) as z:
                values[a].append(z["native"][...,0].ravel())
    v = {k:torch.from_numpy(np.concatenate(blocks)).double() for k,blocks in values.items()}
    require(all(t.shape == (7789240,) for t in v.values()), f)
    innovation = v["x"]-(1-c)*v["H"]
    path = joint(req)
    cells = {}
    for a in ARMS:
        result = solve(v[a],v["H"],innovation,v["y"])
        require(result["gap"] <= TOL,(f,a))
        write(path/f"{a}.json",result)
        result.pop("trace")
        cells[a] = result
        print(f,a,result["objective"],result["gap"],flush=True)
    lock = dict(c=c, train_totals_Y_X=sums, training=ar.sha(root/"train42.json"), frequency=f, request=req,
                models={a:r["sha"] for a,r in product("freeze",f)["models"].items()},
                cells=cells,validation=val, fixed="E0", timestamp=time.time(), tolerance=TOL, dtype="float64")
    write(path/"lock.json",lock)
    return dict(sha=ar.sha(path/"lock.json"),archive=seal(path,group(batch,f).values(),f"{f} 五套验证系数封存"))
