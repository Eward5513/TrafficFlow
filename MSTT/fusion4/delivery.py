"""Independent validation, publication, test, joint evidence and reviewed narrative receipts."""
import hashlib
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as ed
import experiment_index as idx
import task_runtime as rt
from .protocol import (COUNTS, DAYS, GROUPS, MODULE, PICKS, SEEDS, control, inputs, opened, product,
                       read, receipt, receipt_path, record, require, scratch, sha, stable, work)


def update(s,name,detail=None,*,ticket=None,fail=False,report=None):
    training = name.endswith("_training")
    kind = "training" if training else "audit"
    path = s["paths"][name]
    item = idx.event(kind,path,s["batch"])
    with ar.locked(idx.control()/(item["key"]+".lock")):
        item = idx.event(kind,path,s["batch"])
        g = name.split("_")[0]
        jobs = [s["jobs"][g]] if g in s["jobs"] else list(s["jobs"].values())
        joint = "frequencies" in s and "frequency" not in s
        sources = ("、".join(j["run_id"] for j in jobs) if joint else
                   " + ".join(s["plan"]["parents"][k][1] for k in "TRHL"))
        item["identity"] = f"GPU1 · Fusion4 · {name} · {s['generation']}"
        item["conditions"] = ("variable_30min_p5_p15 · physical_independent_fcd_v1 · MSTT · AllSpC2All · "
                             "in_all_sp_c__out_all · p5_p15 · 模型/抽样/日程 42 · 评估 42–46")
        item["runs"] = " · ".join([j["result_rel"] for j in jobs]+[sources])
        if joint:
            item["identity"] = f"GPU1 · Fusion4 A · 联合 {name} · {s['generation']}"
            item["conditions"] = item["conditions"].replace("variable_30min","variable_{1h,2h,day}")
            item["conditions"] += " · timee_fusion4_a_v1 · 30min 只读复用 "+s["plan"]["reuse"]["batch"]
        elif "frequency" in s:
            f = s["frequency"]
            item["identity"] = f"GPU1 · Fusion4 A · {f} · {name} · {s['generation']}"
            item["conditions"] = item["conditions"].replace("variable_30min", "variable_"+f)
            if f=="30min":
                item["identity"] += " · 只读复用 "+s["plan"]["reuse"]["batch"]
            item["conditions"] += " · timee_fusion4_a_v1"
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
    if act in ("check","parent","initial"):
        names = ["initial"]
    elif act in ("fit","publish"):
        names = [k+"_training",k+"_validation"]
    elif act in ("test","terminal"):
        names = [k+"_test" if k!="0" else "origin"]
    else:
        names = ["score" if act=="prepare_test" else act]
    for name in names:
        update(s,name,w["token"]+" "+w["status"],fail=w["status"]=="failed" and not product(s,name).exists())


def finish(s,name,root,extra):
    dest = product(s,name)
    if not dest.exists():
        meta = dict(batch=s["batch"],generation=dest.name,code=s["code"],revision=s["revision"],
                    input_sha=s["input_sha"],base=s["base"],plan=s["plan"],**extra)
        record(root/"manifest.json",meta)
    else:
        root = dest
        meta = read(dest/"manifest.json")
        require(meta["batch"]==s["batch"] and meta["input_sha"]==s["input_sha"] and meta["plan"]==s["plan"],dest)
    rec = ar.archive(root,s["paths"][name],meta)
    require(ar.verify(rec)==dest,dest)
    stable(receipt_path(name,s),rec)
    update(s,name,"科学核验与 CPU2 原位验收通过",ticket=rec)


def verify_joint(root,job):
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
    for r in [zero,*rows]:
        require(len(r['files'])==5 and all(sha(root/p)==h for p,h in r['files'].items()),r['epoch'])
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
                and sha(root/file)==sel["checkpoints"][role]==sha(root/f"epochs/joint_{e}.pt"),role)
        ck = saved(root/file)
        train = set("HL" if job["key"] in "AB" else "TRHL")
        require(ck["job"]==job and ck["config_sha"]==sel["config"] and ck["epoch"]==e
                and ck["history"]==rows[:e] and ck["global_step"]==347*e and ck["partial"] is None
                and set(ck["models"])==set(ck["branch_rng"])==set("TRHL") and set(ck["optim"])==set(ck["lr"])==train
                and all(v["last_epoch"]==e-1 and v["warmup_prefix"] and v["t_initial"]==5 for v in ck["lr"].values())
                and all(v["state"] and all(int(a["step"])==347*e for a in v["state"].values()) for v in ck["optim"].values())
                and len({ar.identifier(v.tolist()) for v in ck["branch_rng"].values()})==4
                and ck["gains"].tolist()==rows[e-1]["gains"] and int(ck["adam"]["state"][0]["step"])==347*e,role)
    return sel


def publish(s,g):
    j = s["jobs"][g]
    run,root = j["run_id"],work(j)
    sel = verify_joint(root,j)
    require(read(root/"validation.json")==read(root/"training_history.json")[sel["epochs"]["I"]-1],g)
    if not (root/"run_metadata.json").exists():
        logs = [w for w in s["workers"].values() if w["action"]=="fit" and w["key"]==g]
        for w in logs:
            path = Path(w["log"])
            ar.atomic(root/"logs"/path.name,path.read_bytes())
        record(root/"workers.json",logs)
        record(root/"run_metadata.json",dict(status="completed",batch=s["batch"],code=s["code"],selection=sel,
               epochs_executed=10,updates=3470,best_epoch=sel["epochs"]["I"],epoch_basis=1,model_seed=42,
               train_sampling_seed=42,schedule_seed=42,evaluation_sampling_seeds=SEEDS,sample_counts=COUNTS,
               task="AllSpC2All",physical_definition_version="independent_fcd_v1",smoke=False,per_model=699464,
               parents=inputs(s)["parents"],initial=receipt("initial",s),terminal_audit=j["test"],**j))
    inventory = ar.snapshot(root)
    stable(scratch(s)/"manifests"/(run+".json"),inventory)

    def contract(folder):
        rt.metadata_complete(folder)
        metadata = read(folder/"run_metadata.json")
        require(metadata["selection"]==sel and all(metadata[k]==v for k,v in j.items())
                and metadata["initial"]==receipt("initial",s) and ar.snapshot(folder)==inventory,folder)

    final = rt.publish_result(run,j["result_rel"],contract=contract,cleanup=False)
    status = rt.read_publish_status(run)
    rec = status["training_archive"]
    require(status["phase"]=="published" and status["experiment_index"]=="written" and ar.verify(rec)==final
            and read(dr.output_root()/rec["receipt"])["files"]==inventory,run)
    stable(receipt_path(g+"_training",s),rec)
    update(s,g+"_training","发布完成且 CPU2 完整核验",ticket=rec)
    stage = scratch(s)/(g+"_validation")
    if not product(s,g+"_validation").exists():
        from analysis.mstt_timee_fusion4.metrics import trajectory
        stage.mkdir(exist_ok=True)
        trajectory(s,g,final,stage)
        for p in [final/"epoch_zero.json",final/"training_history.json",*sorted((final/"monitoring").glob("probe*"))]:
            ar.atomic(stage/p.name,p.read_bytes())
    finish(s,g+"_validation",stage,dict(selection=sel,training=rec,runs=[j["result_rel"]],parents=inputs(s)["parents"]))


def terminal(s,g):
    z = opened(s)
    name = g+"_test" if g!="0" else "origin"
    root = scratch(s)/("test_"+g)
    summary = read(root/"test.json")
    epoch = z["selected"][g]["epochs"]["I"] if g!="0" else 0
    require(summary["epoch"]==epoch and summary["n"]==9736550 and len(summary["files"])==5
            and all(sha(root/p)==h for p,h in summary["files"].items()),g)
    for w in s["workers"].values():
        if w["key"]==g and w["action"]=="test":
            p = Path(w["log"])
            ar.atomic(root/"logs"/p.name,p.read_bytes())
    extra = dict(group=g,epoch=epoch,parents=inputs(s)["parents"],seal=receipt("seal"),
                 runs=[v["path"] for v in inputs(s)["refs"].values()])
    if g!="0":
        extra.update(training=receipt(g+"_training",s),validation=receipt(g+"_validation",s),selection=z["selected"][g])
        extra["runs"].append(s["jobs"][g]["result_rel"])
    finish(s,name,root,extra)


def archive_joint(s,name,fn):
    require(name in ("initial","seal","score","review"),name)
    stage = scratch(s)/name
    if not product(s,name).exists():
        stage.mkdir(parents=True,exist_ok=True)
        fn(s,stage)
        if name in ("initial","review"):
            for p in [scratch(s)/"telemetry.jsonl",*sorted((scratch(s)/"logs").glob("*.log")),
                      *sorted(control().glob("controller_error*.json"))]:
                ar.atomic(stage/"logs"/p.name,p.read_bytes())
            record(stage/"dispatch.json",s)
    runs = {k:dict(path=v["path"],training=v) for k,v in inputs(s)["refs"].items()}
    if name!="initial":
        for g,j in s["jobs"].items():
            runs[g] = dict(path=j["result_rel"],training=receipt(g+"_training"),validation=receipt(g+"_validation"))
            if name!="seal":
                runs[g].update(test=receipt(g+"_test"))
    extra = dict(runs=runs,parents=inputs(s)["parents"],sources=inputs(s)["refs"])
    if name not in ("seal","initial"):
        extra.update(seal=receipt("seal"),origin=receipt("origin"))
    if name=="review":
        extra["score"] = receipt("score")
    finish(s,name,stage,extra)
    if name=="seal":
        opened(s)
    if name=="review":
        for k in s["paths"]:
            require(ar.verify(receipt(k))==product(s,k),k)
        from analysis.mstt_timee_fusion4.tables import draft
        ar.atomic(scratch(s)/"tables.md",draft(s).encode())


def reports(s,tables):
    """Keep the reviewed conclusions, source identities and archive locations together."""
    folder = f"analysis/{MODULE}/report/{s['batch']}/30min"
    main = "REPORT.md"
    sections = [("validation.md","验证逐点汇总"),("comparison_report.md","测试逐点汇总"),
                ("full_report.md","训练轨迹和梯度")]
    offsets = [tables.index("\n## "+title+"\n") for _,title in sections]+[tables.index("\n## 原件与资源\n")]
    require(offsets==sorted(offsets),"unexpected appendix layout")
    reviewed = (scratch(s)/"reviewed.md").read_text().strip()
    links = " · ".join(f"[{title}]({file})" for file,title in sections)
    pages = {main:reviewed+"\n\n"+links+"\n\n"+tables[:offsets[0]].strip()+"\n\n"+tables[offsets[-1]:].strip()}
    for i,(file,title) in enumerate(sections):
        body = tables[offsets[i]:offsets[i+1]].strip().removeprefix("## "+title+"\n").lstrip()
        pages[file] = (f"# TimeE 四分支融合 30min · {title}\n\n"
                       f"批次 `{s['batch']}` · [主报告与原件位置]({main})\n\n"+body)
    # The external register stores sorted keys. Keep index link order stable on reread.
    return {f"{folder}/{k}":(v.rstrip()+"\n").encode() for k,v in sorted(pages.items())}


def deliver(s,confirm):
    require(s["status"]=="verified" and s["peak"]<=4 and s["observed"]>0 and not s["pending"]
            and not any(w["status"] in ("dispatch","running") for w in s["workers"].values()),"unfinished")
    from analysis.mstt_timee_fusion4.tables import draft
    tables = (scratch(s)/"tables.md").read_text()
    require(tables==draft(s),"draft changed")
    pages = reports(s,tables)
    expected = {k:hashlib.sha256(data).hexdigest() for k,data in pages.items()}
    result = {}
    for name,path in s["paths"].items():
        rec = receipt(name)
        if confirm:
            item = idx.event("training" if name.endswith("_training") else "audit",path,s["batch"])
            item["commit"] = idx.head()
            require(item["reports"]==expected and ed.accepted(item,committed=True),name)
            idx.save(item)
        else:
            require(ar.verify(rec)==product(s,name),name)
            item = update(s,name,ticket=rec,report=pages)
        result[name] = dict(key=item["key"],receipt=rec,commit=item["commit"])
    record(control()/("delivery.json" if confirm else "reviewed.json"),result)
    print(sorted(pages),len(result),idx.head())
