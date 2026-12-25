"""New four-frequency plan. Historical cohorts are only sources of pinned evidence."""
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import FREQ, PROJECT, path_for, stable
from MSTT.fusion4 import protocol as legacy

QUEUE = "timee_fjs_gpu1_v1"
ENTRY = "MSTT.run_timee_fjs"
MODULE = "mstt_timee_fjs"
CONFIG = legacy.PLAN.with_name("timee_fjs.json")
GROUPS = ("F1","F2","F3","J1","J2","J3")
JOBS = GROUPS[3:]
FITS = ("train","val","22","23","24","25")
GPU = ("joint","infer")
OLD = ("timee_fusion4_30min_v1","timee_fusion4_a_extension_v1")
PROBES = [0,10,25,50,100,200]+[347*i for i in range(1,11)]


def ctl():
    return rt.scheduler_dir(QUEUE)


def local(s,f):
    return Path(s["scratch"])/f


def name(f,g):
    return f+"-"+g


def job(s,f,g):
    return s["jobs"][name(f,g)]


def inputs(s,f):
    p = local(s,f)/"inputs.json"
    require(sha(p)==s["inputs"][f],p)
    return read(p)


def old(s,f,k):
    return s["old"][f][k]


def prior(s,f,k):
    return dr.output_root()/old(s,f,k)["path"]


def product(s,k):
    return dr.output_root()/s["paths"][k]


def receipt(k):
    return read(ctl()/"receipts"/(k+".json"))


def checked(s,k,member):
    rec = receipt(k)
    p = product(s,k)/member
    marker = ar.cpu_root()/rec["receipt"]
    require(rec["path"]==s["paths"][k] and sha(marker)==rec["sha256"] and
            read(marker)["files"][member]==dict(bytes=p.stat().st_size,sha256=sha(p)),p)
    return read(p)


def opened(s):
    freeze = checked(s,"seal","freeze.json")
    token = checked(s,"seal","opening.json")
    require(token["batch"]==freeze["batch"]==s["batch"] and token["utc"]>freeze["utc"]
            and token["sha256"]==sha(product(s,"seal")/"freeze.json")
            and freeze["plan"]==s["plan"] and freeze["jobs"]==s["jobs"] and freeze["inputs"]==s["inputs"]
            and freeze["verified"]=={k:receipt(k) for k in before_test()}
            and set(freeze["selected"])==set(FREQ),"invalid opening")
    return freeze


def before_test():
    for f in FREQ:
        for k in ("reuse","solve","select"):
            yield name(f,k)
        for g in GROUPS:
            for split in ("training","validation"):
                yield name(f,g)+"-"+split


def design(batch,generation):
    p = read(CONFIG)
    base,ext = read(legacy.PLAN),read(legacy.PLAN.with_name("timee_fusion4_a.json"))
    p["parents"] = dict(ext["parents"],**{"30min":base["parents"]})
    require(list(FREQ)==p["frequencies"] and legacy.SEEDS==p["evaluation"] and
            p["epochs"]==10 and p["windows"]==5540 and p["probe_steps"]==PROBES[:7]
            and p["neutral"]==[.5,.5,1,.5] and p["upper"]==[1,1,8,1] and
            p["active"]=={"1":[2,3],"2":[0,1,2,3],"3":[2,3],"P":[0,1]} and
            p["methods"]=={g:(["P","Q"] if g.endswith("3") else ["Q"]) for g in GROUPS}
            and p["lr"]==base["learning_rate"]==1e-5 and p["scalar_lr"]==base["gain_lr"]==.001
            and p["model_seed"]==p["schedule_seed"]==p["train_sampling_seed"]==42
            and p["batch_size"]==16 and p["eval_batch_size"]==32 and p["tie"]==1e-10
            and p["gap"]==1e-8 and p["physical"]==dr.PHYSICAL_DEFINITION_VERSION=="independent_fcd_v1"
            and p["task"]==legacy.TASK and base["philox_order"]=="TRHL",CONFIG)
    jobs,paths,history = {},{},{}
    joint = ar.RESULTS/"audits"/MODULE/batch/"products/report/all"
    for f,epochs in zip(FREQ,([78,78,41,66],[88,48,27,94],[82,66,79,47],[88,77,77,93])):
        pins = p["parents"][f]
        require([pins[k][2] for k in "TRHL"]==epochs and all(pins[k][0]==base["parents"][k][0]
                for k in "TRHL"),f)
        extension = int(f!="30min")
        directory = rt.control_dir()/OLD[extension]
        state = read(directory/"state.json")
        require(state["status"]=="verified" and state["batch"]==p["batches"][extension],directory)
        history[f] = {}
        for k,digest in p["receipts"][f].items():
            label = f+"_"+k if extension and k!="seal" else k
            r = read(directory/"receipts"/(label+".json"))
            require(r["path"]==state["paths"][label] and r["sha256"]==digest and
                    state["batch"] in r["path"],label)
            history[f][k] = r
        for g in GROUPS:
            ds = dr.variable_dataset_id(f,.05,.15)
            key = name(f,g)
            run = batch+"_fjs_"+g+"_"+f
            exp = "timee_fjs_"+g.lower()+"_v1"
            root = path_for(ds,exp,run)
            require(dr.parse_canonical_run(root)["layout"]=="training",root)
            rel = str(root.relative_to(dr.output_root()))
            jobs[key] = dict(key=g,freq=f,dataset_id=ds,experiment_id=exp,run_id=run,result_rel=rel)
            paths[key+"-training"] = rel
            for split in ("validation","test"):
                leaf = dr.audit_generation_dir(root.parents[2],"fjs_"+split,batch,generation)
                paths[key+"-"+split] = jobs[key][split] = str(leaf.relative_to(dr.output_root()))
    for key in ["seal","summary"]+[name(f,k) for f in FREQ for k in
                                   ("reuse","solve","select","origin","review")]:
        paths[key] = str(joint/(generation+"_"+key))
    require(len(set(paths.values()))==len(paths)==94 and len(jobs)==24,"destinations")
    return p,jobs,paths,history


def graph():
    deps = {}
    for f in FREQ:
        deps["check:"+f] = []
        for g in (*JOBS,*GROUPS[:3]):
            key = name(f,g)
            first = ("joint:" if g in JOBS else "scalar:")+key
            deps[first] = ["check:"+f]
            last = first
            if g.endswith("3"):
                last = "second:"+key
                deps[last] = [first]
            deps["publish:"+key] = [last]
            deps["validate:"+key] = ["publish:"+key]
        for fold in FITS:
            deps["fit:"+name(f,fold)] = ["check:"+f]
        deps["solve:"+f] = ["fit:"+name(f,k) for k in FITS]
        deps["select:"+f] = ["validate:"+name(f,g) for g in GROUPS]+["solve:"+f]
    deps["seal:all"] = ["select:"+f for f in FREQ]
    for f in FREQ:
        deps["prepare:"+f] = ["seal:all"]
        for g in GROUPS:
            key = name(f,g)
            if g in JOBS:
                deps["infer:"+key] = ["prepare:"+f]
            deps["terminal:"+key] = ["infer:"+key] if g in JOBS else ["prepare:"+f]
        deps["review:"+f] = ["terminal:"+name(f,g) for g in GROUPS]
    deps["summary:all"] = ["review:"+f for f in FREQ]
    return deps


def ready(s):
    done = set(s["done"])
    return [k for k,v in graph().items() if k not in done and done.issuperset(v)]


def destination(task):
    action,key = task.split(":")
    f = key.split("-")[0]
    if action in ("summary","seal"):
        return action
    if action in ("check","solve","fit","select","prepare","review"):
        return name(f,dict(check="reuse",fit="solve",prepare="origin").get(action,action))
    return key+"-"+dict(validate="validation",infer="test",terminal="test").get(action,"training")


def note(s,k,event=None,ticket=None,reports=None):
    path = s["paths"][k]
    training = k.endswith("-training")
    kind = "training" if training else "audit"
    with ar.locked(idx.control()/(idx.event(kind,path,s["batch"])["key"]+".lock")):
        item = idx.event(kind,path,s["batch"])
        f = k.split("-")[0]
        key = k.rsplit("-",1)[0]
        runs = [s["jobs"][key]] if key in s["jobs"] else [
            j for j in s["jobs"].values() if f not in FREQ or j["freq"]==f]
        ds = runs[0]["dataset_id"] if f in FREQ else "variable_{30min,1h,2h,day}_p5_p15"
        item.update(identity=f"GPU1 · FJS · {k} · {s['generation']}",
                    conditions=ds+" · physical_independent_fcd_v1 · MSTT · AllSpC2All · in_all_sp_c__out_all"
                    " · p5_p15 · 模型/训练/日程 42 · 评估 42–46",
                    runs="、".join(j["run_id"] for j in runs))
        if k.endswith(("-reuse","-solve","-origin")):
            item["runs"] = "、".join(s["plan"]["parents"][f][r][1] for r in "TRHL")
        if training:
            item.update(result_rel=path,linked_audit_status=" · ".join(runs[0][v] for v in ("validation","test")))
        if event:
            events = item.setdefault("events",{})
            events[event["token"]] = event["ended"]+" "+event["code"][:10]+" "+event["status"]
            if event["status"]=="failed":
                item["failure"] = event["token"]
        if ticket:
            require(ticket["path"]==path,k)
            item.update(archive=ticket)
            item.pop("failure",None)
        item["scope"] = "。".join(k+" "+v for k,v in sorted(item.get("events",{}).items()))
        if item.get("archive"):
            a = item["archive"]
            item["scope"] += f"。CPU2 {a['bytes']} 字节 SHA-256 {a['sha256']}"
        return idx.update(item,reports=reports,commit=False)


def archive(s,k,folder,evidence):
    dest = product(s,k)
    if dest.exists():
        folder = dest
        meta = read(dest/"manifest.json")
        require(meta["batch"]==s["batch"] and meta["key"]==k and meta["plan"]==sha(CONFIG),k)
    else:
        meta = dict(key=k,batch=s["batch"],generation=s["generation"],code=s["code"],plan=sha(CONFIG),
                    revision=s["revision"],base=s["base"],branch=legacy.BRANCH,utc=idx.timestamp(),
                    model_seed=42,sampling=legacy.SEEDS,evidence=evidence)
        record(folder/"manifest.json",meta)
    rec = ar.archive(folder,s["paths"][k],meta)
    require(ar.verify(rec)==dest,k)
    stable(ctl()/"receipts"/(k+".json"),rec)
    note(s,k,ticket=rec)
