"""Stage-level checks, immutable publication, validation replay and the single test barrier."""
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.coop.training import saved
from MSTT.frozen.protocol import COUNTS, DAYS, SEEDS, FREQ, configuration, digest, stable
from MSTT.fusion4.protocol import progress, work
from .protocol import (GROUPS, JOBS, PROBES, archive, before_test, checked, ctl, inputs, job, local,
                       name, note, opened, prior, product, receipt)
from .sources import load
from .training import selected, mix


def verify(root,s,f,g):
    j = job(s,f,g)
    results = {}
    for target in s["plan"]["methods"][g]:
        path = root/target
        sel = results[target] = selected(s,f,g,target)
        init = read(path/"initialization.json")
        rows = read(path/"trajectory.json")
        roles = set("HL") if g in JOBS and (target=="P" or g!="J3") else set()
        active = s["plan"]["active"]["P" if target=="P" else g[1]]
        expected = s["plan"]["neutral"].copy()
        if target=="Q" and g.endswith("3"):
            expected[:2] = results["P"]["coef"][:2]
            require(init["first"]==results["P"],g)
        require(set(init["trainable"])==roles and init["active"]==active and init["job"]==j and
                [r["step"] for r in rows]==PROBES and rows[0]["coef"]==expected and
                sel["step"]==min(rows[6:],key=lambda r:r["val"]["mae"])["step"] and
                sel["fallback"]==min([rows[0],*rows[6:]],key=lambda r:r["val"]["mae"])["step"],path)
        for row in rows:
            step = row["step"]
            ck = saved(path/f"snapshots/step_{step}.pt")
            require(ck["binding"]==init and ck["coef"]==row["coef"] and ck["step"]==step and
                    ck["rows"]==rows[:PROBES.index(step)+1] and
                    set(ck["optim"])==set(ck["scheduler"])==set(ck["models"])==set(ck["rng"])==roles
                    and len(ck["param"])==len(active) and ck["param"].tolist()==[ck["coef"][i] for i in active]
                    and len(ck["steps"])==step%347 and len(row["val"]["draws"])==5,step)
            for opt in (ck["adam"],*ck["optim"].values()):
                require(bool(opt["state"])==bool(step) and all(int(v["step"])==step
                        for v in opt["state"].values()),step)
            for k in roles:
                require(row["states"][k]=={n:digest(v.numpy()) for n,v in ck["models"][k].items()} and
                        digest(ck["rng"][k].numpy())==row["rng"][k] and
                        sha(path/f"predictions/{step}.npz")==row["prediction"],k)
                if step:
                    require(ck["scheduler"][k]["last_epoch"]==(step-1)//347,k)
        for e in range(1,11):
            items = read(path/f"logs/epoch_{e}.json")
            steps = items["steps"]
            require(sorted(items["order"])==list(range(5540)) and
                    digest(np.array(items["order"],dtype=np.int64))==items["digest"]
                    and [v["n"] for v in steps]==[16]*346+[4]
                    and steps[0]["start"]==expected and steps[-1]["end"]==rows[5+e]["coef"]
                    and all(a["end"]==b["start"] for a,b in zip(steps,steps[1:])),e)
            for i,r in enumerate(steps):
                require(all(np.isfinite(r["grad"])) and len(r["grad"])==len(active) and
                        np.clip(r["proposed"],0,s["plan"]["upper"]).tolist()==r["end"] and
                        all(r["end"][j]==init["fixed"][j] for j in range(4) if j not in active)
                        and all(("norm" in r["branches"][k])==(k in roles) for k in "HL"),(e,i))
                for role in roles:
                    b = r["branches"][role]
                    require(0<=b["post"]<=5.0001 and abs(b["post"]-min(5.,b["norm"]))<1e-4,(e,i,role))
                if (e-1)*347+i in (0,346,1388,3123):
                    require("check" in r and r["ids"]==items["order"][16*i:16*(i+1)]
                            and all(r["branches"][k]["probe"]["outside"]==0 for k in "HL"),i)
            expected = steps[-1]["end"]
        for split,h in sel["replay"].items():
            require(sha(path/(split+".npz"))==h,h)
    return results


def publish(s,f,g):
    j = job(s,f,g)
    root = work(j)
    key = name(f,g)+"-training"
    selection = verify(root,s,f,g)
    cfg = configuration(j)
    cfg.update(epochs=10,learning_rate=1e-5 if g in JOBS else .001,schedule_seed=42,plan=s["plan"],
               stages=s["plan"]["methods"][g],expert_update=g in JOBS,scalar_optimizer="Adam",scalar_lr=.001,
               lr_table=inputs(s,f)["lr"] if g in JOBS else [],batch=s["batch"],revision=s["revision"])
    stable(root/"resolved_config.json",cfg)
    stable(root/"selection.json",selection)
    if not (root/"run_metadata.json").exists():
        workers = [w for w in s["workers"].values() if w["key"]==name(f,g) and w["action"] in ("joint","scalar","second")]
        for w in workers:
            path = Path(w["log"])
            ar.atomic(root/"logs"/path.name,path.read_bytes())
        record(root/"workers.json",workers)
        record(root/"run_metadata.json",dict(status="completed",batch=s["batch"],code=s["code"],selection=selection,
               epochs_executed=10*len(selection),epochs_per_stage=10,updates=3470*len(selection),
               best_epoch=selection["Q"]["epoch"],epoch_basis=1,model_seed=42,train_sampling_seed=42,
               schedule_seed=42,evaluation_sampling_seeds=SEEDS,sample_counts=COUNTS,task="AllSpC2All",
               physical_definition_version="independent_fcd_v1",smoke=False,parents=inputs(s,f)["parents"],
               source=receipt(name(f,"reuse")),**j))
    inventory = ar.snapshot(root)
    stable(local(s,f)/"manifests"/(g+".json"),inventory)

    def contract(folder):
        rt.metadata_complete(folder)
        meta = read(folder/"run_metadata.json")
        require(meta["selection"]==selection and all(meta[k]==v for k,v in j.items())
                and meta["source"]==receipt(name(f,"reuse")) and ar.snapshot(folder)==inventory,folder)

    final = rt.publish_result(j["run_id"],j["result_rel"],contract=contract,cleanup=False)
    status = rt.read_publish_status(j["run_id"])
    rec = status["training_archive"]
    require(status["phase"]=="published" and status["experiment_index"]=="written" and
            ar.verify(rec)==final==product(s,key) and read(ar.cpu_root()/rec["receipt"])["files"]==inventory,j)
    stable(ctl()/"receipts"/(key+".json"),rec)
    note(s,key,ticket=rec)


def independent(d,coef,c,experts=None,*,target="Q"):
    ah,al,k,a = coef
    t,r = (d[m][...,0,0].astype(float) for m in "TR")
    h,l = (experts[m].astype(float) if experts else d[m][...,0,0].astype(float) for m in "HL")
    p = np.where(d["cls"]>=2,(1-ah)*t+ah*h,(1-al)*t+al*l)
    if target=="P":
        return p,None
    q = (1-a)*p+a*r+a*k*(d["x"].astype(float)-(1-c)*r)
    return p,q


def validate(s,f,g):
    key = name(f,g)
    folder = local(s,f)/(g+"-validation")
    folder.mkdir(exist_ok=True)
    root = product(s,key+"-training")
    sel = checked(s,key+"-training","selection.json")
    d = load(s,f,"validation")
    c = read(local(s,f)/"reuse/source.json")["ref"]["c"]
    evidence = {}
    for target in s["plan"]["methods"][g]:
        progress(g,phase="trajectory",target=target)
        path = root/target
        saved_rows = read(path/"trajectory.json")
        replay,logs,probes = [],[],[]
        for row in saved_rows:
            step = row["step"]
            experts = None
            if sel[target]["replay"]:
                with np.load(path/f"predictions/{step}.npz") as v:
                    experts = {k:v[k] for k in "HL"}
            elif g=="J3":
                with np.load(root/"P/validation.npz") as v:
                    experts = {k:v[k][...,0,0] for k in "HL"}
            p,q = independent(d,row["coef"],c,experts,target=target)
            e = abs((p if target=="P" else q)-d["y"])
            blocks = e.reshape(5,4,-1).mean(-1)
            diff = max(abs(blocks.mean()-row["val"]["mae"]),
                       abs(blocks.mean(1)-row["val"]["draws"]).max(),
                       abs(e[:,d["cls"]<2].mean()-row["val"]["low"]),
                       abs(e[:,d["cls"]>=2].mean()-row["val"]["high"]))
            require(diff<1e-10,(g,step,diff))
            replay.append(dict(step=step,blocks=blocks.tolist(),delta=diff))
        for epoch in range(1,11):
            log = read(path/f"logs/epoch_{epoch}.json")
            steps = log["steps"]
            logs.append(dict(order=log["digest"],rng=saved_rows[5+epoch].get("rng"),lr=log["lr"],
                             norm={k:float(np.mean([v["branches"][k]["norm"] for v in steps]))
                                   for k in "HL"} if sel[target]["replay"] else {},
                             weak={k:sum(r["branches"][k]["weight"]<.01 for r in steps) for k in "HL"}))
            for i,v in enumerate(steps):
                if "check" in v:
                    probes.append(dict(step=(epoch-1)*347+i+1,check=v["check"],branches=v["branches"]))
        require([v["step"] for v in probes]==[1,347,1389,3124],g)
        evidence[target] = dict(rows=saved_rows,logs=logs,replay=replay,probes=probes)
    record(folder/"evidence.json",evidence)
    archive(s,key+"-validation",folder,dict(training=receipt(key+"-training"),selection=sel,
                                             input_sha=s["inputs"][f],runs=[job(s,f,g)["result_rel"]]))


def select(s,f):
    from analysis.mstt_timee_fjs.solve import solve
    from analysis.mstt_timee_as_fusion4.calibrate import kernel
    folder = local(s,f)/"select"
    folder.mkdir(exist_ok=True)
    d = load(s,f,"train",verify=True)
    val = load(s,f,"validation",verify=True)
    ref = checked(s,name(f,"reuse"),"source.json")["ref"]
    c = ref["c"]
    solution = checked(s,name(f,"solve"),"certified.json")
    scores,params,training,order,rng = {},{},{},[],[]
    old = prior(s,f,"A_training")
    hist = read(old/"training_history.json")
    stats = {}
    for g in GROUPS:
        key = name(f,g)
        training[g] = sel = checked(s,key+"-training","selection.json")
        checks = checked(s,key+"-validation","evidence.json")
        for z in checks.values():
            order.append([r["order"] for r in z["logs"]])
            if z["logs"][0]["rng"]:
                rng.append([r["rng"] for r in z["logs"]])
        params[g] = sel["Q"]["coef"]
        scores[g] = sel["Q"]["mae"]
        if g in JOBS:
            continue
        rows = checks["Q"]["rows"]
        match = {"F1":"S1","F2":"S3","F3":"S2"}[g]
        direct = solution["solutions"]["train"][match]["mae"]
        stats[g] = dict(full={str(r["step"]):r["train_eval"]-direct for r in rows},
                        comparison=match,selected=sel["Q"]["step"])
        require(min(v["train_eval"] for v in rows)>=solution["solutions"]["train"]["S3"]["mae"]-1e-8 and
                scores[g]>=solution["solutions"]["val"]["S3"]["mae"]-1e-8,g)
        if g=="F3":
            kernel(folder)
            p,_ = mix(d,params[g],c)
            result = solve(p,d["R"][...,0,0],d["x"],d["y"],c,certify=True)
            stats[g].update(fixed=result,P={str(r["step"]):r["train_eval"]-solution["solutions"]["train"]["S2"]["P"]
                                            for r in checks["P"]["rows"]},
                            gap={str(r["step"]):r["train_eval"]-result["mae"] for r in rows})
            require(min(stats[g]["gap"].values())>=-1e-10 and min(stats[g]["P"].values())>=-1e-10,g)
    require(all(v==[r["order"] for r in hist] for v in order) and
            all(v==[{k:r["rng"][k] for k in "HL"} for r in hist] for v in rng) and len(rng)==3,f)
    for m in s["plan"]["direct"]:
        method,fit = m.split("_")
        params[m] = solution["solutions"][fit][method]["coef"]
        scores[m] = abs(independent(val,params[m],c)[1]-val["y"]).mean()
        if fit=="val":
            require(abs(scores[m]-solution["solutions"][fit][method]["mae"])<1e-10,m)
    require(min(scores[k] for k in scores if k not in JOBS)>=scores["S3_val"]-1e-8,f)
    record(folder/"parameters.json",dict(freq=f,input_sha=s["inputs"][f],training=training,ref=ref,order=order[0],
           rng=rng[0],scores=scores,params=params,oof=solution["oof"],days=DAYS,seeds=SEEDS,stats=stats))
    archive(s,name(f,"select"),folder,dict(sources={k:receipt(k) for k in before_test()
                                                    if k.startswith(f+"-") and k!=name(f,"select")}))


def seal(s):
    folder = local(s,"seal")
    folder.mkdir(exist_ok=True)
    frozen = {f:checked(s,name(f,"select"),"parameters.json") for f in FREQ}
    names = [*GROUPS,*s["plan"]["direct"]]
    means = {k:float(np.mean([z["scores"][k] for z in frozen.values()])) for k in names}
    rank = sorted(names,key=means.get)
    require(all(z["freq"]==f and z["input_sha"]==s["inputs"][f] and z["days"]==DAYS and
                set(z["params"])==set(names) and z["order"]==frozen["30min"]["order"]
                and z["rng"]==frozen["30min"]["rng"] and
                all(z["training"][g]==checked(s,name(f,g)+"-training","selection.json")
                    for g in GROUPS) for f,z in frozen.items()),"cross-frequency preflight")
    verified = {k:receipt(k) for k in before_test()}
    path = folder/"freeze.json"
    if not path.exists():
        record(path,dict(batch=s["batch"],utc=idx.timestamp(),code=s["code"],branch=idx.ref(),plan=s["plan"],
                         jobs=s["jobs"],inputs=s["inputs"],selected=frozen,verified=verified,means=means,rank=rank,
                         choice=next(m for m in rank if not m.endswith("_val")),
                         gradient=next(m for m in rank if m in GROUPS),val_fit=next(m for m in rank if m.endswith("_val"))))
    require(read(path)["selected"]==frozen and read(path)["verified"]==verified,path)
    if not (folder/"opening.json").exists():
        record(folder/"opening.json",dict(batch=s["batch"],utc=idx.timestamp(),sha256=sha(path),code=s["code"]))
    archive(s,"seal",folder,dict(verified=verified,freeze=sha(path)))
    opened(s)
