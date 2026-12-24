"""Independent validation, publication, test, joint evidence and reviewed narrative receipts."""
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as ed
import experiment_index as idx
import task_runtime as rt
from .protocol import (COUNTS, DAYS, GROUPS, MODULE, PICKS, SEEDS, control, inputs, opened, product,
                       read, receipt, record, require, scratch, sha, stable, work)


def update(s,name,detail=None,*,ticket=None,fail=False,report=None):
    training = name.endswith("_training")
    kind = "training" if training else "audit"
    path = s["paths"][name]
    item = idx.event(kind,path,s["batch"])
    with ar.locked(idx.control()/(item["key"]+".lock")):
        item = idx.event(kind,path,s["batch"])
        g = name.split("_")[0]
        jobs = [s["jobs"][g]] if g in GROUPS else list(s["jobs"].values())
        sources = " + ".join(s["plan"][k][1] for k in "TS")
        item["identity"] = f"GPU4 · Coop5 · {name} · {s['generation']}"
        item["conditions"] = ("variable_30min_p5_p15 · physical_independent_fcd_v1 · MSTT · AllSpC2All · "
                             "in_all_sp_c__out_all · p5_p15 · 模型/抽样/日程 42 · 评估 42–46")
        item["runs"] = " · ".join([j["result_rel"] for j in jobs]+[sources])
        if training:
            item.update(result_rel=path,linked_audit_status=" · ".join(jobs[0][k] for k in ("validation","test")))
        if detail:
            events = item.setdefault("events",[])
            if not events or events[-1]["detail"]!=detail:
                events.append(dict(utc=idx.timestamp(),code=s["code"],detail=detail))
            if fail:
                item["failure"] = detail
        if ticket:
            require(ticket["path"]==path,name)
            item["archive"] = ticket
            item.pop("failure",None)
        history = "。".join(v["utc"]+" "+v["code"][:10]+" "+v["detail"] for v in item.get("events",[]))
        item["scope"] = f"父 {sources}，执行 {s['revision'][:10]}。"+history
        if item.get("archive"):
            a = item["archive"]
            item["scope"] += f"。清单见回执 files，{a['bytes']} 字节，SHA-256 {a['sha256']}"
        return idx.update(item,reports=report,commit=False)


def note(s,w):
    act,k = w["action"],w["key"]
    if act=="check":
        names = [g+"_validation" for g in GROUPS]
    elif act in ("fit","validation","test","publish"):
        names = [k+("_validation" if act in ("fit","validation") else "_test")]
    else:
        names = ["score" if act=="prepare_test" else act]
    for name in names:
        update(s,name,w["token"]+" "+w["status"],fail=w["status"]=="failed")
    if w["status"]=="failed" and k in GROUPS:
        ed.training_failure(s["jobs"][k]["result_rel"],RuntimeError(w["token"]))


def finish(s,name,root,extra):
    dest = product(s,name)
    if not dest.exists():
        meta = dict(batch=s["batch"],generation=dest.name,code=s["code"],revision=s["revision"],
                    input_sha=s["input_sha"],base=s["base"],plan=s["plan"],**extra)
        record(root/"manifest.json",meta)
        dest.parent.mkdir(exist_ok=True,parents=True)
        require(ar.cpu_root()==dr.output_root() and root.stat().st_dev==dest.parent.stat().st_dev,root)
        root.rename(dest)
    meta = read(dest/"manifest.json")
    require(meta["batch"]==s["batch"] and meta["input_sha"]==s["input_sha"] and meta["plan"]==s["plan"],dest)
    rec = ar.archive(dest,s["paths"][name],meta)
    require(ar.verify(rec)==dest,dest)
    stable(control()/"receipts"/(name+".json"),rec)
    update(s,name,"科学核验与 CPU2 原位验收通过",ticket=rec)


def verify_pair(root,job):
    import torch
    import numpy as np
    from .training import saved
    sel = read(root/"selection.json")
    rows = read(root/"training_history.json")
    zero = read(root/"epoch_zero.json")
    require(len(rows)==10 and sel["job"]==job and [r["epoch"] for r in rows]==list(range(1,11))
            and sel["history"]==sha(root/"training_history.json") and sel["config"]==sha(root/"resolved_config.json")
            and sel["zero"]==sha(root/"epoch_zero.json") and sel["initial"]==sha(root/"initialization.json")
            and min([zero,*rows],key=lambda r:r["I"])["epoch"]==sel["fallback"],root)
    cfg = read(root/"resolved_config.json")
    for r in rows:
        e = r["epoch"]
        steps = read(root/f"monitoring/steps_{e}.json")
        require(r["updates"]==347*e and r["lr"]==cfg["lr_table"][e-1] and r["n"]==7789240
                and len(steps)==347 and sum(v["n"] for v in steps)==5540 and steps[-1]["n"]==4
                and abs(np.mean([d["I"] for d in r["draws"]])-r["I"])<1e-10, e)
        if e in (1,5,10):
            proof = read(root/f"monitoring/probe_{e}.json")
            require(proof["epoch"]==e and proof["global_step"]==347*(e-1)+1 and proof["modules"]
                    and proof["lr"]==r["lr"] and proof["loss"]==steps[0],e)
    for role,file in PICKS.items():
        e = sel["epochs"][role]
        require(e==(10 if role=="last" else min(rows,key=lambda r:r[role])["epoch"])
                and sha(root/file)==sel["checkpoints"][role]==sha(root/f"epochs/pair_{e}.pt"),role)
        ck = saved(root/file)
        train = {"S"} if job["key"]=="B" else {"T","S"}
        require(ck["job"]==job and ck["config_sha"]==sel["config"] and ck["epoch"]==e
                and ck["history"]==rows[:e] and ck["global_step"]==347*e and ck["partial"] is None
                and set(ck["models"])==set(ck["branch_rng"])=={"T","S"} and set(ck["optim"])==set(ck["lr"])==train
                and all(v["last_epoch"]==e-1 and v["warmup_prefix"] and v["t_initial"]==5 for v in ck["lr"].values())
                and all(v["state"] and all(int(a["step"])==347*e for a in v["state"].values()) for v in ck["optim"].values())
                and not torch.equal(*ck["branch_rng"].values()),role)
    return sel


def split_archive(s,g,split):
    import numpy as np
    from analysis.mstt_timee_as_fusion4.protocol import pack
    name = g+"_"+split
    j = s["jobs"][g]
    root = work(j)
    stage = scratch(s)/name
    sel = verify_pair(root,j)
    proof = read(root/(split+".json"))
    require(proof["epoch"]==sel["epochs"]["I"] and proof["n"]==COUNTS[split]*5*1406
            and [d["seed"] for d in proof["draws"]]==SEEDS and len(proof["files"])==5,split)
    if not product(s,name).exists():
        for seed in SEEDS:
            rel = f"predictions/{split}/seed_{seed}.npz"
            require(sha(root/rel)==proof["files"][rel],rel)
            with np.load(root/rel) as a:
                require(int(a["seed"])==seed and str(a["run"])==j["run_id"] and a["days"].tolist()==DAYS[split]
                        and str(a["split"])==split and str(a["checkpoint"])==sel["checkpoints"]["I"]
                        and len(set(a["road_id"]))==1406 and np.array_equal(a["sample"],np.arange(COUNTS[split])),rel)
                arrays = {k:a[k] for k in ("T","S","x","y","slot","sample","dow","rest")}
                if seed==42:
                    pack(stage/"network.npz",road_id=a["road_id"],cls=a["cls"])
                for i,day in enumerate(DAYS[split]):
                    sl = slice(i*277,i*277+277)
                    pack(stage/str(seed)/(day+".npz"),**{k:v[sl] for k,v in arrays.items()},seed=seed,day=day,
                         split=split,run=j["run_id"],epoch=proof["epoch"],checkpoint=sel["checkpoints"]["I"])
        record(stage/"metrics.json",proof)
        if split=="validation":
            for p in [root/"epoch_zero.json",root/"training_history.json",*sorted((root/"monitoring").glob("probe_*.json"))]:
                ar.atomic(stage/p.name,p.read_bytes())
        for w in s["workers"].values():
            if w["key"]==g and w["action"]==("fit" if split=="validation" else "test"):
                ar.atomic(stage/"logs"/Path(w["log"]).name,Path(w["log"]).read_bytes())
    extra = dict(selection=sel,job=j,runs=[j["result_rel"]],parents=inputs(s)["parents"],split=split)
    if split=="test":
        extra.update(validation=receipt(g+"_validation"),training=receipt(g+"_training"),seal=receipt("seal"))
    finish(s,name,stage,extra)


def archive_validation(s,g):
    split_archive(s,g,"validation")


def publish(s,g):
    j = s["jobs"][g]
    run,root = j["run_id"],work(j)
    z = opened(s)
    sel = verify_pair(root,j)
    require(sel==z["selected"][g] and read(root/"test.json")["n"]==9736550, g)
    if not (root/"run_metadata.json").exists():
        logs = [w for w in s["workers"].values() if w["gpu_uuid"] and w["key"]==g]
        for w in logs:
            path = Path(w["log"])
            ar.atomic(root/"logs"/path.name,path.read_bytes())
        record(root/"workers.json",logs)
        record(root/"run_metadata.json",dict(status="completed",batch=s["batch"],code=s["code"],selection=sel,
               epochs_executed=10,updates=3470,best_epoch=sel["epochs"]["I"],epoch_basis=1,model_seed=42,
               train_sampling_seed=42,schedule_seed=42,evaluation_sampling_seeds=SEEDS,sample_counts=COUNTS,
               task="AllSpC2All",physical_definition_version="independent_fcd_v1",smoke=False,per_model=699464,
               parents=inputs(s)["parents"],seal=receipt("seal"),validation_receipt=receipt(g+"_validation"),**j))
    rt._relocate_json_paths(root,run)
    inventory = ar.snapshot(root)
    stable(scratch(s)/"manifests"/(run+".json"),inventory)
    def contract(folder):
        rt.metadata_complete(folder)
        metadata = read(folder/"run_metadata.json")
        require(metadata["selection"]==sel and all(metadata[k]==v for k,v in j.items())
                and metadata["validation_receipt"]==receipt(g+"_validation") and ar.snapshot(folder)==inventory,folder)
        for split in ("validation","test"):
            require(all(sha(folder/f)==h for f,h in read(folder/(split+".json"))["files"].items()),split)
    final = rt.publish_result(run,j["result_rel"],contract=contract,cleanup=False)
    status = rt.read_publish_status(run)
    rec = status["training_archive"]
    require(status["phase"]=="published" and status["experiment_index"]=="written" and ar.verify(rec)==final
            and read(dr.output_root()/rec["receipt"])["files"]==inventory,run)
    stable(control()/"receipts"/(g+"_training.json"),rec)
    update(s,g+"_training","发布完成且 CPU2 完整核验",ticket=rec)
    split_archive(s,g,"test")


def archive_joint(s,name,fn):
    require(name in ("seal","score","review"),name)
    stage = scratch(s)/name
    if not product(s,name).exists():
        stage.mkdir(parents=True,exist_ok=True)
        fn(s,stage)
        if name=="review":
            for p in [scratch(s)/"telemetry.jsonl",*sorted((scratch(s)/"logs").glob("*.log"))]:
                ar.atomic(stage/"logs"/p.name,p.read_bytes())
            record(stage/"dispatch.json",s)
    runs = {g:dict(path=j["result_rel"],validation=receipt(g+"_validation")) for g,j in s["jobs"].items()}
    if name!="seal":
        for g in GROUPS:
            runs[g].update(training=receipt(g+"_training"),test=receipt(g+"_test"))
    extra = dict(runs=runs,parents=inputs(s)["parents"],sources=inputs(s)["refs"])
    if name!="seal":
        extra["seal"] = receipt("seal")
    if name=="review":
        extra["score"] = receipt("score")
    finish(s,name,stage,extra)
    if name=="seal":
        opened(s)
    if name=="review":
        for k in s["paths"]:
            require(ar.verify(receipt(k))==product(s,k),k)
        from analysis.mstt_timee_high703_coop.tables import draft
        ar.atomic(scratch(s)/"tables.md",draft(s).encode())


def deliver(s,confirm):
    require(s["status"]=="verified" and s["peak"]<=3 and s["observed"]>0 and not s["pending"]
            and not any(w["status"] in ("dispatch","running") for w in s["workers"].values()),"unfinished")
    from analysis.mstt_timee_high703_coop.tables import draft
    tables = (scratch(s)/"tables.md").read_text()
    require(tables==draft(s),"draft changed")
    text = (scratch(s)/"reviewed.md").read_text().strip()+"\n\n"+tables
    target = f"analysis/{MODULE}/report/{s['batch']}/30min/REPORT.md"
    result = {}
    for name,path in s["paths"].items():
        rec = receipt(name)
        if confirm:
            item = idx.event("training" if name.endswith("_training") else "audit",path,s["batch"])
            item["commit"] = idx.head()
            require(item["reports"]=={target:sha(dr.code_root()/target)} and ed.accepted(item,committed=True),name)
            idx.save(item)
        else:
            require(ar.verify(rec)==product(s,name),name)
            item = update(s,name,ticket=rec,report={target:text.encode()})
        result[name] = dict(key=item["key"],receipt=rec,commit=item["commit"])
    record(control()/("delivery.json" if confirm else "reviewed.json"),result)
    print(target,len(result),idx.head())
