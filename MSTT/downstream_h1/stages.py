"""Idempotent stage decisions. No GPU worker fits or scores a fusion."""
import time

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
from experiment_archive import identifier, read, require, sha
import task_runtime as rt
from MSTT import run_timee_forecast as native
from MSTT.data import base_h1 as base, four_h1 as q
from MSTT.four_forecast import stages as four
from MSTT.h1_same_window import FREQ
from MSTT.reconstruction.protocol import immutable
from . import baselines, data
from .plan import configuration, control, event, flag, work


def kind(job):
    return "Q" if job["source"]=="Q" else "O"


def gate(job,cfg):
    root = native.temp(job)
    if job["model"]=="MSTT":
        q.verify_selection(root,cfg,read(root/"forecast_selection.json"),opened=True)
        return read(root/"paired_opening.json")
    return baselines.opening(root,cfg)


def phase(plan,job):
    key = job["key"]
    if flag(plan,key,"audit").exists():
        return None
    if flag(plan,key,"published").exists():
        return "audit"
    if rt.official_result(job["result_rel"]).exists():
        return "publish"
    src = job["frequency"]+"_"+kind(job)
    if not flag(plan,src+"_validation","data").exists():
        return None
    root = native.temp(job)
    expert = job["model"]=="MSTT"
    if not (root/("forecast_selection.json" if expert else "selection.json")).exists():
        return "train"
    if not (root/"paired_opening.json").exists():
        return "open"
    if not flag(plan,src+"_test","data").exists():
        return None
    if not (root/"test_access.json").exists():
        return "access"
    if (root/"run_metadata.json").exists() and read(root/"run_metadata.json").get("status")=="completed":
        return "publish"
    return "finish"


def todo(plan):
    tasks = {}
    for f in FREQ:
        for k in ("Q","O"):
            name = f+"_"+k
            if not flag(plan,name+"_validation","data").exists():
                tasks[name+"_data"] = "prepare"
            elif not flag(plan,name+"_test","data").exists() and eligible(plan,f,k):
                tasks[name+"_data"] = "test_data"
    for key,job in plan["jobs"].items():
        stage = phase(plan,job)
        if stage:
            tasks[key] = stage
    for f in FREQ:
        if all(flag(plan,f+"_"+r,"audit").exists() for r in "HL"):
            if not flag(plan,f,"sealed").exists():
                tasks[f] = "seal"
            elif not flag(plan,f,"fused").exists():
                tasks[f] = "fusion"
            elif not flag(plan,f,"paired").exists() and all(
                    flag(plan,k,"audit").exists() for k,j in plan["jobs"].items() if j["frequency"]==f):
                tasks[f] = "pair"
    return tasks


def eligible(plan,f,k):
    return [j for j in plan["jobs"].values() if j["frequency"]==f and kind(j)==k
            and (native.temp(j)/"paired_opening.json").is_file()]


def prepare(plan,key,stage):
    f,k,_ = key.split("_")
    case = plan["cases"][f]
    if stage=="prepare":
        if k=="Q":
            archive = ar.verify(case["base_receipt"])
            require(read(archive/"manifest.json")==base.manifest(case["base"]),f)
            require(all(read(archive/"qc.json")[a]==0 for a in ("missing","invalid","duplicate","label_max")),f)
        for split in ("train","validation"):
            if not flag(plan,f+"_"+k+"_"+split,"data").exists():
                data.prepare(plan,f,split,k)
        event(plan,stage,key,"训练与验证逐日核验完成",case["base_receipt"])
    else:
        job = eligible(plan,f,k)[0]
        proof = gate(job,read(native.temp(job)/"resolved_config.json"))
        require(proof["time"]<=time.time(),proof)
        data.prepare(plan,f,"test",k,dict(proof,frequency=f,source=k))
        event(plan,stage,key,"首个消费者验证回放通过后开放本频对应来源，仅准许各自通过回放的模型读取",
              case["test"] if k=="Q" else case["base_receipt"])


def contract(root):
    rt.metadata_complete(root)
    cfg = read(root/"resolved_config.json")
    lock,_ = baselines.selection(root,cfg)
    gate_record = baselines.opening(root,cfg)
    meta = read(root/"run_metadata.json")
    require(meta["config"]==cfg and meta["selection"]==lock and meta["opening"]==gate_record,root)
    for split in ("validation","test"):
        panel = read(root/(split+"_sampling_metrics.json"))["per_seed"]
        for s in base.SEEDS:
            path = root/"predictions"/f"seed_{s}"/(split+".npz")
            proof = read(path.with_suffix(".identity.json"))
            require(proof["metrics"]==panel[str(s)] and proof["prediction_sha256"]==sha(path),path)


def publish(plan,job):
    root = native.temp(job)
    final = rt.official_result(job["result_rel"])
    logs = work(plan["batch"])/"logs"
    if not final.exists():
        exits = read(control(plan["batch"])/"dispatch.json")["exits"]
        for x in exits:
            if x["key"]==job["key"] and x["stage"] in ("train","open","finish","access"):
                state = work(plan["batch"])/"attempts"/x["attempt"]
                for path in sorted(state.glob("*.json")):
                    ar.atomic(root/"execution"/x["attempt"]/path.name,path.read_bytes())
    if job["model"]=="MSTT":
        receipt = native.publish(plan,job,logs=logs)
    elif not final.exists():
        contract(root)
        for path in logs.glob(job["key"]+"_*.log"):
            if not path.name.startswith(job["key"]+"_publish_"):
                ar.atomic(root/"process_logs"/path.name,path.read_bytes())
        rt.publish_result(job["run_id"],job["result_rel"],contract=contract,cleanup=False)
        receipt = rt.read_publish_status(job["run_id"])["training_archive"]
    else:
        contract(final)
        receipt = delivery.register_training(final,plan["batch"])["archive"]
    require(ar.verify(receipt)==final,final)
    event(plan,"published",job["key"],"新训完成，正式发布及 CPU2 原位验收通过",receipt)
    immutable(flag(plan,job["key"],"published"),receipt)


def execute(plan,key,stage):
    require(todo(plan).get(key)==stage,(key,stage))
    if stage in ("prepare","test_data"):
        return prepare(plan,key,stage)
    if stage in ("seal","fusion","pair"):
        from .comparison import seal, fuse, pair
        return {"seal":seal,"fusion":fuse,"pair":pair}[stage](plan,key)
    job = plan["jobs"][key]
    if stage=="publish":
        return publish(plan,job)
    if stage=="audit":
        from .audit import single
        return single(plan,job)
    cfg = configuration(plan,job)
    require(identifier(cfg)==plan["configs"][key],key)
    root = native.temp(job)
    rt.begin_task(job["run_id"])
    if stage=="train":
        delivery.remember_run(job["result_rel"])
    if stage=="access":
        proof = gate(job,read(root/"resolved_config.json"))
        evidence = data.evidence(plan,job["frequency"],"test",kind(job))
        if job["model"]=="MSTT":
            consumer = cfg["forecast_data"]["consumer"]
            immutable(root/"paired_test.json",dict(consumer_opening=sha(root/"paired_opening.json"),
                      producer_opening=consumer["opening"],release=consumer["test"]))
        record = dict(run_id=job["run_id"],opening=sha(root/"paired_opening.json"),data=identifier(evidence))
        require(proof["time"]<=time.time(),key)
        immutable(root/"test_access.json",dict(record,at=time.time()))
        return
    if stage=="finish":
        proof = gate(job,read(root/"resolved_config.json"))
        require(read(root/"test_access.json")["opening"]==sha(root/"paired_opening.json"),proof)
    if job["model"]!="MSTT":
        immutable(root/"owner.json",dict(plan=identifier(plan),job=job))
        return baselines.run(root,plan,job,cfg,stage)
    if stage=="train":
        four.train(plan,job,cfg=cfg)
    elif stage=="open":
        four.replay(plan,job,cfg=cfg)
    elif stage=="finish":
        from MSTT import trainer
        require(native.phase(plan,job) in ("finish","finish_cpu"),key)
        trainer.finalize_run(root,device="cuda:0")
        require(native.phase(plan,job)=="publish",key)
    else:
        raise ValueError(stage)
