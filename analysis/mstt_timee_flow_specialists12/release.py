"""Independent NumPy readback from verified CPU2 members, using a sorted weighted CDF."""
import os
from pathlib import Path

import numpy as np

import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from MSTT.flow_specialists.delivery import archive, contract, receipt, verified, verify_all
from MSTT.flow_specialists.protocol import (BRANCH, COUNTS, DAYS, FREQ, KEYS, SEEDS, control, read,
                                   require, sha, stable, update)
from MSTT.time_calendar import load_calendar
from .calibration import K, pool
from MSTT.run_timee_flow_specialists12 import validate_dispatch
from .design import FOUR, RULES
from .score import N


def inventory():
    require(index.ref() == BRANCH and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU1 CPU-only review")
    state = read(control()/"state.json")
    targets = {"seal-joint","score-joint","timing-cost","archive_time-cost"} | {
        a+"-"+f for a in ("check","direct") for f in FREQ} | {
        a+"-"+k for k in KEYS for a in ("fit", "validation", "test", "publish")}
    require(state["stage"] == "verified" and state["error"] is None and set(state["jobs"]) == set(KEYS) and
            set(state["completed"]) == targets and len(state["completed"]) == len(targets), targets)
    success = []
    for token, w in state["workers"].items():
        require(w["status"] in ("interrupted", "failed", "done"), token)
        if w["status"] == "done":
            require(w["exit"] in (0, None) and read(control()/"exits"/(token+".json")) ==
                    w["receipt"], token)
            require(w.get("seen") if w["action"] in ("fit","test","timing") else not w["gpu_uuid"], token)
            success.append(w["action"]+"-"+w["key"])
    require(set(success) == targets and len(success) == len(targets), success)
    validate_dispatch(state)
    root = verified("joint", state["joint_rel"])
    sealed = verified("seal", state["seal_rel"])
    manifest = read(root/"manifest.json")
    freeze, token = read(sealed/"freeze.json"), read(sealed/"opening.json")
    require(manifest["jobs"] == state["jobs"] and manifest["runs"] == verify_all(state)
            and manifest["batch"] == state["batch"] and manifest["generation"] == state["generation"]
            and freeze["utc"] < token["utc"] and manifest["seal"] == receipt("seal") and manifest["timing"] == receipt("timing")
            and sha(sealed/"freeze.json") == token["sha256"] == manifest["freeze"]
            and freeze["inputs"] == state["inputs"] and freeze["kalman"] == K and read(root/"qc.json")["passed"],
            "joint archive")
    return state, root, sealed


def medians(records, fits, width):
    # Prediction archives are read seed-first. Build the folds by calendar key,
    # so holding out a date always excludes all five draws from that date.
    days = DAYS["validation"]
    require(set(records) == {(day, seed) for day in days for seed in SEEDS}, "validation block keys")
    r, d = (np.stack([[records[day, seed][field] for seed in SEEDS] for day in days])
            for field in (0, 1))
    require(r.shape == d.shape == (len(days), len(SEEDS), 277, width), "validation block axes")
    answers = {}
    for fold in ["full", *days]:
        dates = [day for day in days if day != fold]
        idx = [days.index(day) for day in dates]
        y, v = r[idx].ravel(), d[idx].ravel()
        mask = v != 0
        t = 0.
        if mask.any():
            cuts = y[mask]/v[mask]
            order = np.argsort(cuts, kind="stable")
            cumulative = np.cumsum(abs(v[mask][order]), dtype=float)
            t = float(np.clip(cuts[order[np.searchsorted(cumulative, cumulative[-1]/2)]], 0, 1))
        row = fits[fold]
        mae = float(abs(y-t*v).mean())
        require(abs(t-row["t"]) <= 1e-10 and abs(mae-row["mae"]) <= 1e-10 and row["dates"] == dates
                and row["zero"] == (~mask).sum() and row["n"] == y.size and row["seeds"] == SEEDS, (fold, t, row))
        answers[fold] = dict(alpha=t, mae=mae, n=y.size, dates=dates, seeds=SEEDS)
        if fold != "full":
            i = days.index(fold)
            held = float(abs(r[i]-t*d[i]).mean())
            held_base = float(abs(r[i]).mean())
            require(row["held_n"] == r[i].size and row["held_day"] == fold and abs(held-row["held"]) < 1e-10
                    and abs(held_base-row["held_base"]) < 1e-10, fold)
            answers[fold].update(held=held, held_base=held_base, held_n=r[i].size)
    return answers


def read_seed(state,f,split,seed,base,freeze,cal):
    inputs = state["inputs"][f]
    paths = {arm:info["job"] for arm,info in inputs["legacy"].items()}
    paths.update({j["arm"]:j for j in state["jobs"].values() if j["freq"]==f})
    points = {}
    for label,job in paths.items():
        train = base/job["result_rel"]
        if label in ("A","B","C"):
            file = train/"expert/predictions/I"/split/f"seed_{seed}.npz"
            with np.load(file) as p:
                require(str(p["checkpoint"])==inputs["legacy"][label]["sha256"] and p["dates"].tolist()==DAYS[split]
                        and int(p["seed"])==seed and str(p["run"])==job["run_id"],file)
                points[label] = p["pair"][...,0,0].astype(float)
            continue
        with np.load(train/f"predictions/seed_{seed}/{split}.npz") as p:
            pred = np.stack([p["pred_raw"][:,0],p["raw_pred_physical"][:,0]],axis=-2)
            target = p["y_raw"][:,0]
            require(np.array_equal(p["sample_index"],np.arange(len(target))) and
                    np.array_equal(p["target_slot"],np.tile(np.arange(11,288),len(DAYS[split]))),label)
        points[label]=pred[...,0,0].astype(float)
        folder = base/job["validation_rel" if split=="validation" else "audit_rel"]
        if label!="S":
            proof = read(folder/(split+".json"))
            require(proof["selection"]==freeze["checkpoints"][job["key"]]
                    and (proof["utc"]<freeze["utc"] if split=="validation" else
                         proof["utc"]>proof["opening"]["utc"]>freeze["utc"]),label)
        for i,day in enumerate(DAYS[split]):
            sl = slice(i*277,(i+1)*277)
            path = folder/split/str(seed)/(day+".npz")
            with np.load(path) as z:
                require(str(z["day"])==day and int(z["seed"])==seed and str(z["run"])==job["run_id"]
                        and str(z["dataset"])==job["dataset_id"] and str(z["split"])==split
                        and np.array_equal(np.arange(sl.start,sl.stop),z["sample"])
                        and np.array_equal(z["slot"],np.arange(11,288))
                        and (z["rest"]==int(cal[day]["arranged_rest"])).all()
                        and (z["dow"]%7==int(cal[day]["dow"])).all()
                        and np.array_equal(z["y"],target[sl])
                        and np.array_equal(z["F" if label=="S" else label],pred[sl]),path)
                for key,arr in (("E",z["E"][...,0,0]),("x",z["x"]),("y",target[sl,...,0])):
                    if key not in points:
                        points[key]=np.empty((len(target),1406))
                    if label=="S":
                        points[key][sl]=arr
                    else:
                        require(np.max(abs(points[key][sl]-arr)) <= (2e-4 if key=="E" else 0),key)
                        if label=="L":
                            points[key][sl]=arr
    return points


def recompute(state,f,root,sealed):
    base = ar.cpu_root()
    freeze = read(sealed/"freeze.json")
    design = freeze["plan"]["design"][f]
    for key,j in state["jobs"].items():
        if j["freq"]!=f:
            continue
        status = rt.read_publish_status(j["run_id"])
        train = base/j["result_rel"]
        require(status["phase"]=="published" and status["training_archive"]==receipt(key+"_training")
                and status["experiment_index"]=="written" and read(train/"selection.json")==freeze["checkpoints"][key],key)
        contract(train,j,read(control()/"manifests"/(j["run_id"]+".json")),read(sealed/"opening.json"))
        path = base/j["validation_rel"]/"network.npz"
        require(sha(path)==freeze["networks"][key],path)
        with np.load(path) as z:
            ids=z["road_id"]
            cls=np.digitize(z["decile"],[4,6,8])
            require(np.array_equal(cls,z["cls"]) and len(set(ids))==1406 and
                    np.array_equal(np.flatnonzero(np.isin(cls,j["groups"])),
                                   read(train/"initialization.json")["supervised"]),key)
    for ref in state["inputs"][f]["legacy"].values():
        for ticket in ref["refs"].values():
            ar.verify(ticket)
    c,k,lam=K[f]
    cal=load_calendar()
    blocks,records,solutions = {},{},{}
    names = sorted(design["methods"])
    worst = 0.
    for split in ("validation","test"):
        prior = sealed if split=="validation" else root
        sides = ("full","oof") if split=="validation" else ("test",)
        saved = {}
        for side in sides:
            with np.load(root/"tables"/f/(side+".npz")) as z:
                require(z["method"].tolist()==names and z["rules"].tolist()==list(RULES)
                        and z["days"].tolist()==DAYS[split] and z["seeds"].tolist()==SEEDS,side)
                saved[side]=z["metrics"][...,0]/N
        for j,seed in enumerate(SEEDS):
            points=read_seed(state,f,split,seed,base,freeze,cal)
            for i,day in enumerate(DAYS[split]):
                sl=slice(i*277,(i+1)*277)
                v={key:arr[sl] for key,arr in points.items()}
                x,y,e=v["x"],v["y"],v["E"]
                with np.load(prior/"prior"/f/split/str(seed)/(day+".npz")) as z:
                    h=(1-k*(1-c))*z["A_hist"]+k*x
                    b=z["B_K"]
                    require(abs(e+lam*(h-e)-b).max()<1e-10 and abs(h-z["H"]).max()<1e-10
                            and np.array_equal(ids,z["road_id"]) and np.all((x>=0)&(x<=y)),day)
                    h=z["H"]
                if split=="validation":
                    records[day,seed]=dict(v,BK=b)
                for side in sides:
                    fold=day if side=="oof" else "full"
                    got=np.empty((len(names),4,9,2))
                    for g in range(4):
                        cut=cls==g
                        cache={}
                        for n,name in enumerate(names):
                            group=design["methods"][name][g]
                            if group not in cache:
                                u=e[:,cut]
                                t=v[design["groups"][group][g]][:,cut] if group else u
                                a,z=[freeze["fits"][f][target][group][fold]["t"] if group else 0.
                                     for target in ("I","K")]
                                if group=="Aold":
                                    a,z=[freeze["references"]["comparison"][f"{f}/{target}/Aold/{fold}"]["t"]
                                         for target in ("I","K")]
                                errors=[]
                                for r,alpha in enumerate((0,1,.5,a,0,1,.5,a,z)):
                                    p=(1-alpha)*u+alpha*t
                                    if r>=4:
                                        p=(1-lam)*p+lam*h[:,cut]
                                    if not group:
                                        require(np.array_equal(p, u if r<4 else b[:,cut]),"pass-through")
                                    errors.append([abs(p-y[:,cut]).sum()/N,abs(np.maximum(p,x[:,cut])-y[:,cut]).sum()/N])
                                cache[group]=errors
                            got[n,g]=cache[group]
                    maximum=float(abs(got-saved[side][i,j]).max())
                    require(maximum<=1e-10,(f,side,day,seed,maximum))
                    worst=max(worst,maximum)
                    whole=got.sum(1)
                    for method,groups in design["methods"].items():
                        index_m=names.index(method)
                        for g,group in enumerate(groups):
                            if group is None:
                                require(np.array_equal(got[index_m,g],got[names.index("E"),g]),method)
                    for pair in design["pairs"]:
                        left,right=[names.index(z) for z in pair.split("-")]
                        diff=got[left]-got[right]
                        require(abs(whole[left]-whole[right]-diff.sum(0)).max()<=1e-10,pair)
                        for same,changed in ((slice(0,2),slice(2,4)),(slice(2,4),slice(0,2))):
                            if design["methods"][names[left]][same]==design["methods"][names[right]][same]:
                                require(np.all(diff[same]==0) and abs(whole[left]-whole[right]-
                                        diff[changed].sum(0)*1406/703*.5).max()<=1e-10,pair)
                    if f=="30min":
                        l,l4,q2,q4=[whole[names.index(n)] for n in FOUR]
                        require(abs((l-q4)-(l-l4)-(l4-q4)).max()<=1e-10
                                and abs((l-q4)-(l-q2)-(q2-q4)).max()<=1e-10,"factorial")
                    blocks[f"{side}/{day}/{seed}"]=dict(maximum=maximum,mae=whole.tolist())
            print("independent",f,split,seed,flush=True)
    for group,endpoints in design["groups"].items():
        indices=[np.flatnonzero(cls==g) for g,name in enumerate(endpoints) if name]
        active=[name for name in endpoints if name]
        idx=np.concatenate(indices)
        for target in ("I","K"):
            pieces={}
            for key,values in records.items():
                t=np.concatenate([values[name][:,sel] for name,sel in zip(active,indices,strict=True)],1)
                step=t-values["E"][:,idx]
                base=values["E" if target=="I" else "BK"][:,idx]
                pieces[key]=(values["y"][:,idx]-base,step if target=="I" else (1-lam)*step)
            solutions[f"{target}/{group}"]=medians(pieces,freeze["fits"][f][target][group],len(idx))
    required={f"{f}/{name}/{fold}" for name,rows in solutions.items() for fold in rows}
    require(required==set(design["coefficients"]) and len(blocks)==65,"readback scope")
    return dict(max_delta=worst,methods=names,paired=blocks,medians=solutions)


def review():
    state, root, sealed = inventory()
    folder = control()/"review"
    rel = str(Path(state["joint_rel"]).with_name(state["generation"]+"_review"))
    info = dict(batch=state["batch"], generation=Path(rel).name, code=index.head(),
                source=receipt("joint"), runs=[v["result_rel"] for v in state["jobs"].values()])
    try:
        if not (folder/"checks.json").exists():
            results = pool(lambda f: recompute(state,f,root,sealed), FREQ)
            total = sum(5*len(out["medians"]) for out in results)
            require(total==360, "coefficient inventory")
            for log in control().glob("review_*.log"):
                if log.stat().st_size:
                    ar.atomic(folder/"logs"/log.name, log.read_bytes())
            stable(folder/"checks.json", dict(passed=True, frequencies=dict(zip(FREQ, results)), test_blocks=100, special_blocks=25, fits=total))
        stable(folder/"state.json", state)
        for log in [*control().glob("controller_*.log"), *control().glob("logs/*.log")]:
            ar.atomic(folder/"logs"/log.name, log.read_bytes())
        rec = archive("acceptance", folder, rel, info)
        update(state, "joint", "CPU2 分片独立回读，360 个验证解、100 块测试和 30min 四格分解通过",
               stage="review", receipt=rec)
    except Exception as exc:
        update(state, "joint", f"复核中断，保留原件 {type(exc).__name__}", failed=True, stage="review")
        raise
