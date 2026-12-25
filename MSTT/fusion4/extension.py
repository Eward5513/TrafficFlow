"""One GPU1 queue, independent A runs and a single validation-only opening."""
from pathlib import Path
import hashlib
import math
import os
import sys

import data_root as dr
import experiment_archive as ar
import experiment_delivery as ed
import experiment_index as idx
import task_runtime as rt
from . import delivery
from .protocol import (DAYS, MODULE, PLAN, PROJECT, ROLES, SEEDS, authenticate, control,
                       inputs, path_for, product, read, receipt, record, require, scratch, sealed,
                       sha, stable)

CONFIG = PLAN.with_name("timee_fusion4_a.json")
QUEUE = "timee_fusion4_a_extension_v1"
ENTRY = "MSTT.run_timee_fusion4_a"
FREQ = ("1h","2h","day")
ALL = ("30min",*FREQ)
AUDITS = ("initial","A_validation","calibration","origin","A_test","score","review")
PRE = ("initial","A_training","A_validation","calibration")
JOINT = ("seal","summary")


def design(batch,gen):
    p,base = read(CONFIG),read(PLAN)
    require(p["frequencies"]==list(FREQ) and set(p["parents"])==set(FREQ)
            and p["groups"]=={"A":["F"]} and p["physical"]==base["physical"]
            and p["max_devices"]==base["max_devices"]==4 and p["steps"]==3470
            and p["experiment_id"]=="timee_fusion4_a_v1" and p["seeds"]==SEEDS
            and base["epochs"]==10 and base["learning_rate"]==1e-5 and base["gain_lr"]==.001
            and base["gain_bounds"]==[[0,8],[0,1]] and base["philox_order"]==ROLES
            and p["tie"]==1e-10 and p["reuse"]["epoch"]==1,CONFIG)
    jobs,paths = {},{}
    for f in ALL:
        dataset = dr.variable_dataset_id(f,.05,.15)
        run = (batch if f in FREQ else p["reuse"]["batch"])+"_fusion4_A_"+f
        exp = p["experiment_id"]
        root = path_for(dataset,exp,run)
        if f in FREQ:
            pins = p["parents"][f]
            require(set(pins)==set(ROLES) and all(pins[k][0]==base["parents"][k][0]
                    and pins[k][5]==base["parents"][k][5] for k in ROLES),f)
            j = jobs[f] = dict(key="A",freq=f,dataset_id=dataset,run_id=run,experiment_id=exp,
                               result_rel=str(root.relative_to(dr.output_root())))
            paths[f+"_A_training"] = j["result_rel"]
        for label in AUDITS if f in FREQ else ("reuse",):
            audit = "fusion4_"+label.removeprefix("A_")
            target = dr.audit_generation_dir(root.parents[2],audit,batch,gen)
            paths[f+"_"+label] = str(target.relative_to(dr.output_root()))
            if label in ("A_validation","A_test"):
                j[label[2:]] = paths[f+"_"+label]
    joint = ar.RESULTS/"audits"/MODULE/batch/"products/report/all"
    for k in JOINT:
        paths[k] = str(joint/(gen+"_"+k))
    require(len(paths)==len(set(paths.values()))==len(jobs)*(len(AUDITS)+1)+len(JOINT)+1,"collision")
    return p,jobs,paths


def stages():
    # Each key has its own exclusive lock. The dispatcher alone assigns physical cards.
    for f in FREQ:
        yield "check",f,[]
    for role in ROLES:
        for f in FREQ:
            yield "parent",f+"-"+role,["check:"+f]
    for f in FREQ:
        yield "initial",f,["parent:"+f+"-"+k for k in ROLES]
        yield "fit",f+"-A",["initial:"+f]
        yield "publish",f+"-A",["fit:"+f+"-A"]
        yield "calibrate",f,["publish:"+f+"-A"]
    yield "seal","all",["calibrate:"+f for f in FREQ]
    for f in FREQ:
        yield "prepare_test",f,["seal:all"]
        for g in "0A":
            yield "test",f+"-"+g,["prepare_test:"+f]
            yield "terminal",f+"-"+g,["test:"+f+"-"+g]
        yield "score",f,["terminal:"+f+"-"+g for g in "0A"]
        yield "review",f,["score:"+f]
    yield "reuse","30min",["seal:all"]
    yield "summary","all",["review:"+f for f in FREQ]+["reuse:30min"]


def pending(s):
    done = set(s["done"])
    return [(a,k) for a,k,needs in stages() if a+":"+k not in done and done.issuperset(needs)]


def initialize(s):
    old = read(rt.control_dir()/"timee_fusion4_30min_v1/state.json")
    require(old["batch"]==s["plan"]["reuse"]["batch"] and old["inventory"]==s["inventory"]
            and all(old["locks"][u]==v for u,v in s["locks"].items()),"GPU1 physical lock provenance")
    peaks = []
    for w in old["workers"].values():
        if w["action"] not in ("fit","parent","test") or w["status"]!="done":
            continue
        peak = max(w["driver_peak"],math.ceil(w["receipt"]["details"]["reserved"]/2**20)+1024)
        peaks.append(dict(stage=w["budget"]["stage"],model=w["model"],uuid=w["gpu_uuid"],
                          token=w["token"],peak_mib=peak))
    require(set(v["stage"] for v in peaks)>={"two","parent","test"},"missing peak observations")
    s.update(frequencies=list(FREQ),entry=ENTRY,previous_peaks=peaks,lr={},input_sha={},
             graph={a+":"+k:needs for a,k,needs in stages()})
    for f in ALL:
        (scratch(s)/f).mkdir()


def reconcile(s):
    require(s["entry"]==ENTRY and s["frequencies"]==list(FREQ)
            and (s["plan"],s["jobs"],s["paths"])==design(s["batch"],s["generation"])
            and s["graph"]=={a+":"+k:needs for a,k,needs in stages()},"incompatible plan")
    done = set(s["done"])
    require(len(done)==len(s["done"]) and done<=set(s["graph"])
            and all(done.issuperset(s["graph"][k]) for k in done),"incomplete dependency")
    for task in done:
        w, = [w for w in s["workers"].values() if w["action"]+":"+w["key"]==task and w["status"]=="done"]
        require(read(control()/"exits"/(w["token"]+".json"))==w["receipt"] and w["exit"]==0,task)
    for f in s["input_sha"]:
        require(sha(scratch(s)/f/"inputs.json")==s["input_sha"][f],f)
    if product(s,"seal").exists():
        require(all("calibrate:"+f in done for f in FREQ),"test already sealed")


def history_paths(plan):
    b,gen = plan["reuse"]["batch"],plan["reuse"]["generation"]
    root = path_for("variable_30min_p5_p15",plan["experiment_id"],b+"_fusion4_A_30min")
    joint = ar.RESULTS/"audits"/MODULE/b/"products/report/all"
    paths = {key:str(joint/(gen+"_"+key)) for key in ("initial","seal","origin","score","review")}
    paths["A_training"] = str(root.relative_to(dr.output_root()))
    for split in ("validation","test"):
        leaf = dr.audit_generation_dir(root.parents[2],"fusion4_"+split,b,gen)
        paths["A_"+split] = str(leaf.relative_to(dr.output_root()))
    return paths


def view(s,f):
    """Private data, workers and receipts for a single frequency. Keep only the opening shared."""
    require(f in ALL,f)
    paths = {k[len(f)+1:]:p for k,p in s["paths"].items() if k.startswith(f+"_")}
    paths["seal"] = s["paths"]["seal"]
    base = read(PLAN)
    if f=="30min":
        old = history_paths(s["plan"])
        job = dict(key="A",freq=f,run_id=Path(old["A_training"]).name,experiment_id=s["plan"]["experiment_id"],
                   dataset_id=base["dataset_id"],result_rel=old["A_training"],validation=old["A_validation"],
                   test=old["A_test"])
        pins = base["parents"]
    else:
        job = s["jobs"][f]
        pins = s["plan"]["parents"][f]
    plan = {k:base[k] for k in ("physical_definition_version","task","observation_key","model_seed",
            "base_eval_detached","philox_order","learning_rate","epochs","gain_lr","gain_bounds","tolerance")}
    plan.update(s["plan"],parents=pins,dataset_id=job["dataset_id"])
    cohort = {k:s[k] for k in ("batch","generation","plan","input_sha","jobs","paths","base","revision")}
    workers = {k:dict(w,key=w["key"].split("-")[-1]) for k,w in s["workers"].items()
               if w["key"].split("-")[0]==f}
    return dict(s,frequency=f,cohort=cohort,plan=plan,jobs={"A":job},paths=paths,
                workers=workers,scratch=str(scratch(s)/f),input_sha=s["input_sha"].get(f),lr=s["lr"].get(f))


def barrier(s):
    """The seal and opening are authenticated against the archived files on every test path."""
    cohort = s["cohort"]
    z = sealed(s,"seal","freeze.json")
    token = sealed(s,"seal","opening.json")
    require(token["sha256"]==sha(product(s,"seal")/"freeze.json") and token["utc"]>z["utc"]
            and token["batch"]==s["batch"] and z["cohort"]==cohort
            and set(z["frozen"])==set(FREQ) and all(z["verified"][f][k]==receipt(f+"_"+k)
            for f in FREQ for k in PRE),"unverified cohort opening")
    f = s["frequency"]
    if f=="30min":
        return z
    local = z["frozen"][f]
    require(local["batch"]==s["batch"] and local["input_sha"]==s["input_sha"]
            and local["job"]==s["jobs"]["A"] and local["plan"]==s["plan"]
            and set(local["fits"])==set("03A") and set(local["selected"])=={"A"}
            and local==sealed(s,"calibration","parameters.json"),f)
    return local


def note(s,w):
    f,_,g = w["key"].partition("-")
    a = w["action"]
    if f=="all":
        stage,names = s,[a]
    else:
        stage = view(s,f)
        if a in ("check","parent","initial"):
            names = ["initial"]
        elif a in ("fit","publish"):
            names = ["A_training","A_validation"]
        elif a in ("test","terminal"):
            names = ["origin" if g=="0" else "A_test"]
        else:
            names = [{"prepare_test":"score","calibrate":"calibration"}.get(a,a)]
    for name in names:
        delivery.update(stage,name,w["token"]+" "+w["status"],fail=w["status"]=="failed"
                        and not product(stage,name).exists())


def save_stage(s,name,fn):
    folder = scratch(s)/name
    if not product(s,name).exists():
        folder.mkdir(exist_ok=True)
        completed = folder/"science.json"
        if not completed.exists():
            info = fn(s,folder)
            record(completed,dict(code=s["code"],utc=idx.timestamp(),evidence=info))
        info = read(completed)["evidence"]
        if name=="summary":
            for p in (scratch(s)/"telemetry.jsonl",*sorted((scratch(s)/"logs").glob("*.log")),
                      *sorted(control().glob("controller_error*.json")), *sorted(control().glob("evacuate/*"))):
                ar.atomic(folder/"logs"/p.name,p.read_bytes())
            record(folder/"dispatch.json",s)
        if "frequency" in s:
            info.update(frequency=s["frequency"],job=s["jobs"]["A"])
            if s["frequency"] in FREQ:
                info.update(sources=inputs(s)["refs"],parents=inputs(s)["parents"])
    else:
        info = {}
    delivery.finish(s,name,folder,info)


def invoke(s,w):
    f,_,k = w["key"].partition("-")
    a = w["action"]
    if f=="all":
        from analysis.mstt_timee_fusion4 import continuation
        require(a in JOINT,a)
        save_stage(s,a,getattr(continuation,a))
        if a=="seal":
            for freq in FREQ:
                barrier(view(s,freq))
        return
    local = view(s,f)
    if a in ("parent","fit","test"):
        from .training import execute
        require(f in FREQ and k in {"parent":list(ROLES),"fit":["A"],"test":["0","A"]}[a],(a,f,k))
        return execute(local,dict(w,key=k))
    if a=="check":
        authenticate(local)
    elif a=="publish":
        delivery.publish(local,k)
    elif a=="terminal":
        delivery.terminal(local,k)
    else:
        from analysis.mstt_timee_fusion4 import continuation
        if a=="prepare_test":
            continuation.prepare_test(local)
        else:
            name = "calibration" if a=="calibrate" else a
            save_stage(local,name,getattr(continuation,name))


def deliver(s,confirm,review_sha256=None):
    from analysis.mstt_timee_fusion4.continuation_tables import reports
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and ar.cpu_root()==dr.output_root(),"CPU-only delivery")
    reconcile(s)
    require(s["status"]=="verified" and not pending(s) and not s["pending"]
            and set(s["done"])==set(s["graph"]) and 0<s["observed"]<=s["peak"]<=4
            and s["first_exit"] and all(w["status"] not in ("dispatch","running") for w in s["workers"].values()),
            "incomplete graph")
    for f in FREQ:
        barrier(view(s,f))
    review = None
    if review_sha256 is not None:
        data = sys.stdin.buffer.read(4_000_000)
        require(hashlib.sha256(data).hexdigest()==review_sha256,"review digest mismatch")
        review = idx.report_bytes(data)
        require(s["batch"] in review,"review belongs to a different batch")
        print("review",s["batch"],len(data),review_sha256,flush=True)
    pages = reports(s,review)
    expected = {k:hashlib.sha256(data).hexdigest() for k,data in pages.items()}
    result = {}
    for name,path in s["paths"].items():
        rec = receipt(name)
        require(rec["path"]==path and s["batch"] in path,name)
        f,_,key = name.partition("_")
        stage = view(s,f) if f in ALL else s
        if confirm:
            item = idx.event("training" if name.endswith("_training") else "audit",path,s["batch"])
            item["commit"] = idx.head()
            require(item["reports"]==expected and item["archive"]==rec and ed.accepted(item,committed=True),name)
            idx.save(item)
        else:
            require(ar.verify(rec)==product(s,name),name)
            item = delivery.update(stage,key or name,ticket=rec,report=pages)
        details = read(ar.cpu_root()/rec["receipt"])
        require(len(details["files"])==rec["files"] and
                sum(v["bytes"] for v in details["files"].values())==rec["bytes"],name)
        result[name] = dict(key=item["key"],receipt=rec,commit=item["commit"])
        print(name,rec["files"],rec["bytes"],rec["sha256"],flush=True)
    record(control()/("delivery.json" if confirm else "reviewed.json"),result)
    print(sorted(pages),len(result),idx.head())
