"""Validation-only convex MAE fit over the closed (lambda, lambda*K) triangle."""
from pathlib import Path
import time

import numpy as np
import torch

import experiment_archive as ar
from MSTT.count_protocol import SEEDS, product, require, write
from .replay import COLS, SIZE, joint, readouts, shard, tensors

TOL = 1e-9


def solve(t, h, innovation, y):
    # Intersect with the half-plane necessary for any improving solution.
    # At each query, f(q) + g(q).(x-q) is a global affine lower bound.
    residual, direction = t-y, h-t
    polygon = np.array([[0.,0.],[1.,0.],[1.,8.]])
    best = (float("inf"),0.,0.)
    trace = []
    for step in range(320):
        q = polygon[0] if step == 0 else polygon.mean(0)
        error = residual + q[0]*direction + q[1]*innovation
        sign = error.sign()
        loss, da, db = torch.stack((error.abs().mean(),(direction*sign).mean(),(innovation*sign).mean())).tolist()
        grad = np.array([da,db])
        best = min(best,(loss,*q))
        bounds = loss + (polygon-q)@grad
        gap = max(0., best[0]-bounds.min())
        trace.append([*q,loss,da,db,gap])
        if gap <= TOL:
            break
        # Keep a small outward margin against rounding. Previously removed
        # points have loss at least the incumbent at removal.
        distance = bounds - best[0] - 1e-13
        vertices = []
        for i,v in enumerate(polygon):
            u = polygon[i-1]
            left,right = distance[i-1],distance[i]
            if (left <= 0) != (right <= 0):
                vertices.append(u+(v-u)*(left/(left-right)))
            if right <= 0:
                vertices.append(v)
        require(vertices, "empty optimization domain")
        polygon = np.asarray(vertices)
    else:
        raise RuntimeError(f"validation fit did not converge {gap}")
    loss,a,b = map(float,best)
    a = min(1., max(0.,a))
    b = min(8*a,max(0.,b))
    pred = t + a*(h-t) + b*innovation
    seeds = (pred-y).abs().reshape(5,-1).mean(1).tolist()
    require(abs(sum(seeds)/5-loss)<1e-11 and 0 <= b <= 8*a <= 8, "fit recomputation")
    return dict(alpha=a, beta=b, K=b/a if a else None, lambda_identifies_K=bool(a), objective=loss,
                boundary=[a==0,a==1,b==0,b==8*a], per_seed=seeds, gap=float(gap), iterations=len(trace), trace=trace)


def correct(t, h, innovation, fit):
    return t+fit["alpha"]*(h-t)+fit["beta"]*innovation


@torch.inference_mode()
def fit(batch, f, req):
    source = product("validation",f)
    require(source["split"] == "validation" and source["frequency"] == f, f)
    path = Path(source["shared"])
    with np.load(path/"train42.npz") as d:
        y, x = d["Y"].astype("f8"), d["X"].astype("f8")
        require(y.shape == x.shape == (20*277,1406) and y.sum()>0, f)
        c = float((y-x).sum()/y.sum())
        sums = [float(y.sum()),float(x.sum())]
    data = batch["data"][f]
    mean, std = [torch.tensor(v,device="cuda",dtype=torch.float32) for v in data["scales"][2:]]
    blocks = [tensors(path/f"{s}.npz") for s in SEEDS]
    y = torch.cat([d["y"][...,0].reshape(-1) for d in blocks]).double()
    x = torch.cat([d["x"][...,0].reshape(-1) for d in blocks]).double()
    h = torch.cat([shard(source,s,"H")[2][...,0].reshape(-1) for s in SEEDS]).double()
    require(h.shape == y.shape == x.shape == (20*SIZE,), f)
    innovation = x-(1-c)*h
    folder = joint(req,f)
    results = {}
    for a in "ABCD":
        predictions = {k:[] for k in COLS}
        for s in SEEDS:
            z,w,_ = shard(source,s,a)
            values,aux = readouts(z,w,mean,std)
            for k in COLS:
                predictions[k].append(values[k][...,0].flatten().double())
            del values, aux
        for k in COLS:
            result = solve(torch.cat(predictions[k]),h,innovation,y)
            write(folder/f"{a}_{k}.json",result)
            result.pop("trace")
            results[a+"/"+k] = result
            print(f,a,k,result["objective"],result["gap"],flush=True)
    require(len(results)==24, f)
    lock = dict(c=c, train_totals_Y_X=sums, cells=results, source=source["archives"], timestamp=time.time(),
                fixed="A/E", locked=True, tolerance=TOL, dtype="float64", frequency=f, version=req["version"])
    write(folder/"lock.json",lock)
    return dict(locked=True, timestamp=lock["timestamp"], sha=ar.sha(folder/"lock.json"), path=str(folder))
