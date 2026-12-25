"""Exact frozen arrays and common-key projection arithmetic. All tensors live on CPU."""
from collections import Counter, defaultdict
import time

import numpy as np
import torch
from scipy.optimize import linprog

from MSTT.model.conservation import project_conservation, project_joint_lower_bound, conservation_residual, STATE_ORDER
from MSTT.timee_bounds import DAYS, SEEDS, SPLITS, OUT, REL, require, read, write, sha, windows, differences
from reimplementation.common.utils.atomic_io import atomic_write_npz

N = 277*1406
ARMS = ("E0","M","L")
NATIVE = {"E0":"E","M":"J","L":"J"}


def array(a):
    require(a.shape[1:] == (1,1406,4) and np.isfinite(a).all(), a.shape)
    return a[:,0]


def aligned(path, digest, split, seed, mapped, rid, mse):
    p = path/"predictions"/f"seed_{seed}"/(split+".npz")
    ident = read(p.with_suffix(".identity.json"))
    require(ident["run_id"] == rid and ident["checkpoint_sha256"] == digest and ident["seed"] == seed
            and ident["split"] == split and ident["sample_count"] == len(mapped), p)
    with np.load(p, allow_pickle=False) as f:
        for k in ("target_slot","day_index","sample_index","window_start_slot"):
            expected = np.arange(len(mapped)) if k == "sample_index" else getattr(mapped,k)
            require(np.array_equal(f[k].reshape(-1),expected), (p,k))
        y, z, w, u = (array(f[k]) for k in ("y_raw","raw_pred_physical","correction_weights","pred_raw"))
        require(np.array_equal(mapped.y_raw[:,0],y) and w.min() >= 0 and
                abs(w.sum(-1,dtype="f8")-1).max() < 1e-6, p)
    score = read(path/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    err = u.astype("f8")-y
    raw = z.astype("f8")-y
    unit = np.square if mse else np.abs
    observed = {name+"_mae": float(abs(err[...,i]).mean()) for i,name in enumerate(STATE_ORDER)}
    observed.update(objective_final=float(unit(err).mean()), objective_raw=float(unit(raw).mean()),
                    raw_inflow_mae=float(abs(raw[...,0]).mean()), mae=float(abs(err).mean()))
    observed["objective_loss"] = observed["objective_final"]+.5*observed["objective_raw"]
    gaps = {k:v-score[k] for k,v in observed.items()}
    require(max(map(abs,gaps.values())) < 1e-4 and score["sample_count"] == len(mapped), (p,gaps))
    return z,w,u,gaps


def fit_mae(t,h,x,y,c):
    """Kelley cuts on the full sample. Certify with a convex mixture of global affine minorants."""
    r, d, innovation = t-y, h-t, x-(1-c)*h
    vertices = np.array([[0.,0.],[1.,0.],[1.,8.]])
    cuts, trace = [], []
    best, p = (np.inf,None), vertices[0]
    for _ in range(200):
        e = r+p[0]*d+p[1]*innovation
        f = float(abs(e).mean())
        sign = np.sign(e)
        g = np.array([(sign*d).mean(), (sign*innovation).mean()])
        cuts.append(f+(vertices-p)@g)
        if f < best[0]:
            best = (f,p.copy())
        matrix = np.array(cuts)
        lp = linprog([0,0,0,1], A_ub=np.column_stack([matrix,-np.ones(len(cuts))]),
                     b_ub=np.zeros(len(cuts)), A_eq=[[1,1,1,0]], b_eq=[1],
                     bounds=[(0,None)]*3+[(None,None)], method="highs-ds",
                     options={"primal_feasibility_tolerance":1e-10, "dual_feasibility_tolerance":1e-10})
        require(lp.success,lp.message)
        weights = np.maximum(0.,-lp.ineqlin.marginals)
        lower = float(((weights/weights.sum())@matrix).min())
        trace.append([*p,f,*g,lower])
        gap = best[0]-lower
        if -1e-12 <= gap <= 1e-9:
            a,b = map(float,best[1])
            require(0 <= a <= 1 and 0 <= b <= 8*a, (a,b))
            return dict(alpha=a,beta=b,K=b/a if a else None,objective=best[0],gap=gap,
                        lower=lower,trace=trace, frozen=time.time())
        lambdas = np.maximum(lp.x[:3],0)
        p = (lambdas/lambdas.sum())@vertices
    raise ArithmeticError("validation optimality gap not certified")


def projections(arm, z, w, native, x, y, scaler, qc):
    packed = defaultdict(list)
    mean,std = scaler
    def roundtrip(v):
        return ((v-mean)/std)*std+mean
    loops = Counter()
    for start in range(0,len(x),32):
        r, weight, original, observed, truth = (torch.from_numpy(v[start:start+32]) for v in (z,w,native,x,y))
        eq = roundtrip(project_conservation(r,weight))
        q = torch.full_like(weight,.25)
        def joint(name, weights, bounds):
            trace = {}
            v, info = project_joint_lower_bound(r,weights,bounds,caller=arm+name,trace=trace)
            loops.update({name+"_"+k:i for k,i in info.items() if type(i) is int})
            loops[name+"_calls"] += 1
            v64 = trace["projected64"]
            residual = float(conservation_residual(v64).abs().max())
            gap = float((bounds.clamp_min(0)-v64).clamp_min(0).max())
            loops[name+"_max_residual64"] = max(loops[name+"_max_residual64"],residual)
            loops[name+"_max_gap64"] = max(loops[name+"_max_gap64"],gap)
            require(max(residual,gap) <= (1e-4 if info["recomputed_roads"] else 1e-6)+1e-10, (arm,name,residual,gap))
            packed[name+"_mask"].append(trace["choice"].byte().numpy())
            if name == "QJ":
                feasible = (truth>=bounds.clamp_min(0)).all(-1) & (conservation_residual(truth)==0)
                excess = ((v64-truth).square()-(r.double()-truth).square()).sum(-1)
                loops["QJ_feasible"] += int(feasible.sum())
                loops["QJ_positive64"] += int((feasible & (excess>0)).sum())
                if feasible.any():
                    loops["QJ_max_excess64"] = max(float(excess[feasible].max()),loops["QJ_max_excess64"])
                # A small infeasibility can survive the candidate screen. Preserve every offending coordinate.
                packed["QJ_excess64"].append(excess.numpy())
            return roundtrip(v)
        values = {"E":eq,"J":joint("J",weight,observed)}
        native_key = NATIVE[arm]
        delta = abs(values[native_key]-original)
        loops["native_max_abs"] = max(float(delta.max()),loops["native_max_abs"])
        loops["native_not_equal"] += int((delta!=0).sum())
        require(float(delta.max()) <= 1e-4, (arm, start, float(delta.max())))
        values[native_key] = original
        if arm != "L":
            values.update(N=joint("N",weight,torch.zeros_like(observed)),Q=roundtrip(project_conservation(r,q)),
                          QJ=joint("QJ",q,observed))
        for name,v in values.items():
            packed[name].append(v.numpy())
    qc[arm] = dict(loops)
    return {arm+"_"+k:np.concatenate(v) for k,v in packed.items()}


def replay(root,batch,publication):
    old = {s:OUT/arc["path"] for s,arc in batch["old"].items()}
    e0,hist = (OUT/batch["controls"][name]["path"] for name in ("E0","H"))
    m = OUT/REL
    winners = publication["winners"]
    same = winners["main"]["epoch"] == winners["loss"]["epoch"]
    controls = batch["controls"]
    data = batch["data"]
    write(root/"resolved_diff.json", differences(read(e0/"resolved_config.json"), read(m/"resolved_config.json")))
    scaler = [torch.tensor(a,dtype=torch.float32) for a in data["scales"][-2:]]
    lock = read(old["fit"]/"lock.json")
    totals = data["qc"]["train_42"]
    c = (totals["Y"]-totals["X"])/totals["Y"]
    require(lock["c"] == c and lock["train_totals_Y_X"] == [totals["Y"],totals["X"]], "train c")
    f = read(old["fit"]/"E0.json")
    require(all(f[k] == v for k,v in lock["cells"]["E0"].items()) and f["gap"]<=1e-9, "coefficient mismatch")
    qc = dict(blocks={}, same_epoch=same, totals=totals)
    fit = dict(c=c,F=f,source_time=lock["timestamp"],V={})
    for split in SPLITS:
        if split == "test":
            require(sha(root/"frozen.json") == qc["freeze_sha"],"test began before validation seal")
        calibration = []
        for seed in SEEDS:
            prefix = f"{split}_{seed}"
            mapped = windows(batch["config"],split,seed)
            x, y = mapped.x_raw[:,-1,:,:4], mapped.y_raw[:,0]
            with np.load(old[split+"_sources"]/f"{seed}.npz") as source:
                for name, expected in (("x",x[...,0]),("y",y),("slots",mapped.target_slot),
                                       ("weekday",mapped.day_index),("rest",mapped.day_type),
                                       ("index",np.arange(len(mapped)))):
                    require(np.array_equal(source[name].reshape(expected.shape),expected), (prefix,name))
            arrays = dict(x=x,y=y)
            step = dict(deltas={}, solver={})
            for arm,path,digest in (("E0",e0,controls["E0"]["sha"]),("H",hist,controls["H"]["sha"]),
                                    ("M",m,winners["main"]["sha"]),
                                    ("L",m/"by_loss",winners["loss"]["sha"])):
                if arm=="L" and same:
                    continue
                z,w,u,delta = aligned(path,digest,split,seed,mapped,m.name if arm=="L" else path.name,arm in ("M","L"))
                step["deltas"][arm]=delta
                if arm=="H":
                    arrays["h"]=u[...,0]
                    continue
                arrays[arm+"_R"], arrays[arm+"_w"] = z,w
                arrays.update(projections(arm,z,w,u,x,y,scaler,step["solver"]))
            if split=="validation":
                calibration.append([np.asarray(t,dtype="f8").reshape(-1) for t in
                                    (arrays["E0_E"][...,0],arrays["M_J"][...,0],arrays["h"],x[...,0],y[...,0])])
            for i,date in enumerate(DAYS[split]):
                sl = slice(i*277,(i+1)*277)
                name = f"{prefix}_{date}.npz"
                atomic_write_npz(root/name,split=split,seed=seed,date=date,edges=np.asarray(data["edges"]),
                                 slots=mapped.target_slot[sl],**{k:v[sl] for k,v in arrays.items()})
                qc["blocks"][name] = dict(points=N,sha256=sha(root/name))
                print("frozen",name,flush=True)
            qc[prefix]=step
        if split=="validation":
            columns = [np.concatenate(group) for group in zip(*calibration)]
            for arm,t in zip(("E0","M"),columns[:2]):
                fit["V"][arm] = fit_mae(t,*columns[2:],c)
            require(abs(fit["V"]["E0"]["objective"]-f["objective"]) <= 2e-9, "E0 refit")
            write(root/"frozen.json",fit)
            qc["freeze_sha"] = sha(root/"frozen.json")
    require(len(qc["blocks"])==45, "coverage")
    return qc
