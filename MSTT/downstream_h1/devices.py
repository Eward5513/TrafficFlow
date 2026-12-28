"""Full UUID reservations use the existing GPU4 admission and retreat policy."""
import json
import math
import time

import data_root as dr
from experiment_archive import read, require, sha
from MSTT.four_forecast import devices as policy
from MSTT.h1_same_window import FREQ, KEY, PHYSICAL, dataset
from MSTT.reconstruction.protocol import check_fields
from .plan import control, work

GPU = {"train","open","finish"}


def history(bj):
    result = []
    for x in bj.json("dispatch.json")["exits"]:
        if x["stage"] in GPU and x["exit"]==0 and x["ran"]:
            result.append(dict(x["peak"],family="MSTT",width=4,train=16,evaluation=32,precision="fp32",
                               evidence=x["attempt"],source="Q"))
    # An older four-traffic-channel STID has the identical forward, Adam and validation shapes.
    for f in FREQ:
        parent = dr.experiment_dir(dr.xuancheng26_training_results_3s_root(),dataset(f),PHYSICAL,"stid",
                                   "all","all",KEY,"variable_p5_p15_train42_eval5")
        for path in sorted(parent.glob("seed_42/*/archive_complete.json")):
            meta,config = path.parent/"run_metadata.json",path.parent/"resolved_config.json"
            check_fields(read(path),dict(model="stid",dataset_id=dataset(f),run_id=path.parent.name,
                         input_type="all",target_type="all",observation_key=KEY),path)
            cfg = read(config)
            check_fields(cfg, dict(model_name="stid",batch_size=64,input_dim=6,output_dim=4,num_nodes=1406,
                         num_layer=3,embed_dim=32,input_type="all",target_type="all",optimizer="Adam"),path)
            m = read(meta)
            check_fields(m,dict(status="completed",model="stid",parameter_count=156356,epochs_executed=100),path)
            require(0<m["peak_gpu_memory_allocated_mb"]<=m["peak_gpu_memory_reserved_mb"],meta)
            result.append(dict(family="stid",width=4,train=64,evaluation=64,precision="fp32",stage="train",
                               model=m["gpu_name"],reserved=m["peak_gpu_memory_reserved_mb"],driver_self=0,
                               evidence=str(meta.relative_to(dr.output_root())),metadata=sha(meta),
                               config=sha(config),source="O4"))
    return result


def log(plan,**entry):
    with (work(plan["batch"])/"admission.jsonl").open("a",encoding="utf-8") as out:
        out.write(json.dumps(dict(time=time.time(),**entry))+"\n")


def signature(job):
    return dict(family=job["model"],width=job["width"],train=job["batch_size"],
                evaluation=job["eval_batch_size"],precision="fp32")


def budget(plan,job,stage,model,peaks):
    sig = signature(job)
    # Q/O4 have identical STID operations and tensor shapes. O6 requires its own evidence.
    evidence = [p for p in peaks if p["model"]==model and all(p[k]==v for k,v in sig.items())]
    if job["model"]=="MSTT":
        same = [p for p in evidence if p["stage"]==stage]
    else:
        # A complete train epoch includes a full, same-batch no-grad validation panel.
        same = [p for p in evidence if stage==p["stage"] or stage!="train" and p["stage"]=="train"]
    observed = max([0]+[p["driver_self"] for p in same])
    overhead = max([1536]+[p["driver_self"]-p["reserved"] for p in same])
    reserved = max([0]+[p["reserved"] for p in same])
    floor = {"MSTT":12800 if stage=="train" else 10240, "stid":5120 if job["width"]==6 else 4096,
             "staeformer":12800 if stage=="train" else 10240}[job["model"]]
    peak = max(floor,math.ceil(max(observed,reserved+overhead)*1.25)+768)
    if not same and job["model"]=="staeformer":
        peak = 21504
    return dict(peak=peak,calibrated=bool(same),comparable=len(same),driver=observed,reserved=reserved,
                overhead=overhead,signature=sig,phase=stage,source=job["source"],
                references=[p["evidence"] for p in same])


def scan(plan,todo,cards,only=None,prior=None):
    samples = []
    for _ in range(4 if only else 6):
        if samples:
            time.sleep(.65 if only else 1)
        samples.append(policy.sample(only))
    peaks = plan["peaks"]+[read(p) for p in sorted((control(plan["batch"])/"peaks").glob("*.json"))]
    choices = []
    for uid in ([only] if only else plan["devices"]):
        if not only and uid in cards:
            continue
        series = [s[uid] for s in samples]
        require(all(r["index"]==plan["devices"][uid] for r in series),uid)
        answers = {}
        for key,stage in todo.items():
            job = plan["jobs"][key]
            group = (job["model"],job["source"],stage)
            if group in answers:
                continue
            estimate = budget(plan,job,stage,series[-1]["model"],peaks)
            d = policy.decision(plan,stage,series,prior,estimate=estimate)
            answers[group] = dict(key=key,**d)
            if d["ok"]:
                # Empty cards first. Prioritize unknown memory shapes, then large allocations.
                priority = (d["shared"],d["calibrated"] if not d["shared"] else False,
                            -d["peak"],stage=="train",round(d["utilization"]/3),-d["free"])
                choices.append((priority,key,uid,d))
        log(plan,uuid=uid,locked=bool(only),samples=series,decisions=list(answers.values()))
    return sorted(choices,key=lambda x:x[0])
