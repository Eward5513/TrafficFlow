"""Validation days and draws are explicit axes. No test values enter this module."""
from pathlib import Path
import subprocess

import numpy as np
import experiment_archive as ar
import experiment_index as index
from MSTT.flow_specialists.delivery import archive, check_replay, receipt, verified
from MSTT.flow_specialists.evaluation import winners
from MSTT.flow_specialists.protocol import (DAYS, FREQ, KEYS, SEEDS, heartbeat, joint, opening, read,
                                           replay, require, sha, stable, update, work)
from MSTT.flow_specialists.sources import receipt as old_receipt
from analysis.mstt_timee_frozen.calibration import solve, pool
from analysis.mstt_timee_high703.calibration import K, align_history
from analysis.mstt_timee_loo_decoupled.fusion import fit
from .design import FOLDS
from .points import days, prior


def kernel(root, tag):
    source = Path(fit.__file__).with_name("kernel.cpp")
    lib = root.parent/(tag+".so")
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-ffp-contract=off",str(source),
                    "-o",str(lib)], check=True)
    fit.library(lib)
    return sha(source)


def history(state, split, root):
    if split=="test":
        opening(state)
    else:
        require(split=="validation" and (joint(state)/"direct.json").is_file(), split)
    return align_history(state,split,root,{f:state["jobs"]["Low703-"+f] for f in FREQ})


def domains(state, f, target):
    root = joint(state)
    with np.load(replay(state["jobs"]["Low703-"+f])/"network.npz") as network:
        cls, road = network["cls"], network["road_id"]
    qc, arrays = {}, {}
    for day, seed, v in days(state, f, "validation", qc):
        i,j = DAYS["validation"].index(day),SEEDS.index(seed)
        data = {k:pair[...,0,0] for k,pair in v.items() if k not in ("x","y")}
        data["y"] = v["y"][...,0]
        if target=="K":
            _, data["BK"] = prior(root,f,"validation",day,seed,cls,road,v["x"],data["E"].astype(float),K[f])
        for k, value in data.items():
            if k not in arrays:
                arrays[k]=np.empty((4,5,277,1406), dtype=float)
            arrays[k][i,j] = value
    require(len(qc)==20, f)
    stable(root/"paired"/(f+".json"),qc)
    return cls, arrays


def solve_domain(cls, data, endpoints, target, f):
    idx = np.flatnonzero([endpoints[i] is not None for i in cls])
    e = data["E"][...,idx]
    b = e if target=="I" else data["BK"][...,idx]
    delta = np.empty_like(e)
    for i, label in enumerate(endpoints):
        if label:
            m = cls[idx]==i
            delta[...,m] = data[label][...,idx[m]]-e[...,m]
    r = (data["y"][...,idx]-b).reshape(4,-1)
    d = delta.reshape(4,-1)
    if target=="K":
        d *= 1-K[f][2]
    rows = {}
    for fold in FOLDS:
        dates = [day for day in DAYS["validation"] if day!=fold]
        ix = [DAYS["validation"].index(day) for day in dates]
        y,v = r[ix].ravel(),d[ix].ravel()
        row = solve(y,v)
        a = row["t"]
        upper = 1-float(fit.line(y-v,-v)["t"]) if row["used"] else 1.
        require(upper>=a-1e-10 and abs(abs(y-upper*v).mean()-row["mae"])<1e-10
                and row["n"]==len(dates)*5*277*len(idx), row)
        curve = [float(abs(y-v*(i/10)).mean()) for i in range(11)]
        require(row["mae"]<=min(curve)+1e-10, row)
        row.update(interval=[a,max(a,upper)], dates=dates, seeds=SEEDS, E=1-a, T=a,
                   curve=curve, equal=curve[5], roads=len(idx), endpoints=endpoints)
        if fold!="full":
            i = DAYS["validation"].index(fold)
            row.update(held_day=fold, held=float(abs(r[i]-a*d[i]).mean()), held_base=float(abs(r[i]).mean()),
                       held_n=r[i].size)
        rows[fold]=row
    return rows


def calibrate(state, f, target):
    cls, arrays = domains(state, f, target)
    result = {}
    for name, endpoints in state["plan"]["design"][f]["groups"].items():
        path = joint(state)/"coefficients"/target/f/(name+".json")
        rows = solve_domain(cls, arrays, endpoints, target, f)
        stable(path,rows)
        result[name]=rows
        heartbeat(f, stage="calibrated", target=target, group=name, alpha=rows["full"]["t"])
    return result


def direct(state, f):
    root = joint(state)
    jobs = [j for j in state["jobs"].values() if j["freq"]==f]
    for j in jobs:
        verified(j["key"]+"_validation", j["validation_rel"])
        check_replay(j,"validation")
    signature = kernel(root,"direct_"+f)
    result = calibrate(state,f,"I")
    stable(root/"direct"/(f+".json"),dict(kernel=signature, fits=result,
           checkpoints={j["key"]:winners(work(j),j) for j in jobs}))
    update(state,"joint",f"{f} 直接验证解与四折留日锁定", stage="seal")


def compare_old(state, results):
    refs, comparison = {}, {}
    for family, name in (("S","seal"),("frozen","joint")):
        ticket = old_receipt(state["plan"],family,name)
        folder = ar.verify(ticket)
        refs[family]=ticket
        require(read(folder/"opening.json")["sha256"]==sha(folder/"freeze.json"), folder)
        old = read(folder/"freeze.json")
        require(old["batch"]==state["plan"]["sources"][family], family)
        for f in FREQ:
            names = ["S"] if family=="S" else ["Aold"]+(["B_0","B_1","C_0","C_1","C_2","C_3"] if f=="30min" else [])
            for k in names:
                for target in ("I","K"):
                    for fold in FOLDS:
                        new = results[f][target][k][fold]
                        if family=="S":
                            value = old["fits"][target]["High703-"+f][fold]
                            require(abs(value["t"]-new["t"])<=1e-10, ("S coefficient",f,fold,target))
                        else:
                            ref = old["fits"][target][k[0]+"-"+f][fold]
                            value = ref["FIX"] if k=="Aold" else ref["GROUP"][int(k[-1])]
                        require(value["n"]==new["n"] and abs(value["mae"]-new["mae"])<=2e-5, (f,k,fold))
                        comparison["/".join((f,target,k,fold))] = dict(t=value["t"],mae=value["mae"],
                            weight_delta=new["t"]-value["t"], metric_delta=new["mae"]-value["mae"])
    return dict(receipts=refs, comparison=comparison)


def curves(root, results):
    """The markers use the exact solution, the line shows the grid."""
    for f, rows in results.items():
        groups = sorted(rows["I"])
        height = 105*len(groups)+42
        marks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="910" height="{height}">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 '<g font-family="sans-serif" font-size="13" fill="#122943">',
                 f'<text x="12" y="20">{f}   Inflow validation MAE   |   Direct (left) and recalibrated (right)   |   expert weight 0 to 1</text>']
        for i, group in enumerate(groups):
            for j, target in enumerate(("I","K")):
                row = rows[target][group]["full"]
                x,y = 18+j*450,50+i*105
                lo = row["mae"]
                span = max(max(row["curve"])-lo,1e-15)
                line = " ".join(f"{x+t*40},{y+70-62*(v-lo)/span:.4f}" for t,v in enumerate(row["curve"]))
                marks.extend([f'<text x="{x}" y="{y}">{group}  a={row["t"]:.8f}  MAE={lo:.8f}</text>',
                              f'<polyline points="{line}" stroke="#007e76" stroke-width="2" fill="none"/>',
                              f'<circle cx="{x+400*row["t"]}" cy="{y+70}" r="4" fill="#b94a14"/>'])
        ar.atomic(root/"curves"/(f+".svg"),("\n".join(marks+["</g></svg>"])).encode())


def seal(state):
    root = joint(state)
    signature = kernel(root,"recal")
    jobs = state["jobs"]
    networks = {k:sha(replay(j)/"network.npz") for k,j in jobs.items()}
    require(len(set(networks.values()))==1, "road identity")
    selections = {}
    for k,j in jobs.items():
        selections[k] = winners(work(j),j)
        orders = [r["order_sha"] for r in read(work(j)/"training_history.json")]
        require(orders==state["inputs"][j["freq"]]["legacy"]["S"]["order"], k)
    results = {}
    for f in FREQ:
        row = read(root/"direct"/(f+".json"))
        require(row["kernel"]==signature and row["checkpoints"]==
                {k:v for k,v in selections.items() if jobs[k]["freq"]==f}, f)
        results[f]={"I":row["fits"]}
    direct_hash = stable(root/"direct.json",results)
    alignment = history(state,"validation",root)
    recal = pool(lambda f:calibrate(state,f,"K"),FREQ)
    for f,rows in zip(FREQ,recal,strict=True):
        results[f]["K"]=rows
        actual = {f"{f}/{t}/{name}/{fold}" for t,groups in results[f].items()
                  for name,values in groups.items() for fold in values}
        require(actual==set(state["plan"]["design"][f]["coefficients"]), f)
    refs = compare_old(state,results)
    curves(root,results)
    binding = dict(batch=state["batch"], jobs=jobs, inputs=state["inputs"], plan=state["plan"],
                   signature=state["signature"], validation={k:sha(replay(j)/"validation.json") for k,j in jobs.items()},
                   validation_receipts={k:receipt(k+"_validation") for k in KEYS}, networks=networks, kernel=signature,
                   checkpoints=selections, direct=direct_hash, fits=results, kalman=K, history=sha(root/"history.json"),
                   alignment=alignment, references=refs, slots=[11,287], dates=DAYS, seeds=SEEDS)
    frozen = root/"freeze.json"
    previous = read(frozen) if frozen.exists() else {}
    h = stable(frozen,dict(**binding,code=previous.get("code",state["code"]),utc=previous.get("utc",index.timestamp())))
    require(sha(frozen)==h and read(frozen)["fits"]==results, "freeze readback")
    path = root/"opening.json"
    stable(path,dict(utc=read(path)["utc"] if path.exists() else index.timestamp(),sha256=h))
    token = opening(state)
    identity = dict(batch=state["batch"], runs=[j["result_rel"] for j in jobs.values()],
                    generation=Path(state["seal_rel"]).name, opening=token, code=read(frozen)["code"])
    rec = archive("seal",root,state["seal_rel"],identity)
    update(state,"joint",f"四频统一封存 {h}，核验后开放测试",receipt=rec,stage="seal")
