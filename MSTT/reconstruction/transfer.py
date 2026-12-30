"""One independent weights-ready snapshot per native prior and receipt-linked joint stages."""

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from . import roles
from .protocol import BATCH, MODULE, OLD, control, immutable, product, snapshot, snapshot_root


def report_path(plan):
    return f'analysis/{MODULE}/report/{BATCH}/{plan["generation"]}/REPORT.md'


def register(plan, key, scope, *, receipt=None, runs=None, report=None, failure=None):
    item = idx.event("audit", [MODULE,plan["generation"],key], BATCH)
    item.update(identity=f'{MODULE} / {plan["generation"]} / {key}', code=plan["code"], time=idx.timestamp(),
                conditions="independent_fcd_v1 · MSTT in_all_sp_c__out_all · p5_p15 · 30min/1h/2h/day · m42 s42 schedule42 fit42 e42–46",
                scope=scope, runs=runs or "16 冻结 + 8 新训 · 详见 validation/plan.json")
    if receipt:
        item["archive"] = receipt
    if failure:
        item["failure"] = failure
    else:
        item.pop("failure",None)
    idx.update(item, reports={report_path(plan):report} if report else None)


def initial_state(src,root):
    initial = read(root/"initialization.json")
    require(initial["parameters"] == read(src/"initialization.json")["parameters"]
            and read(src/"optimizer.json") == read(root/"optimizer.json"), "initial parameters or optimizer")
    with np.load(src/"time_tables_init.npz",allow_pickle=False) as left, np.load(
            root/"time_tables_init.npz",allow_pickle=False) as right:
        require(left.files == right.files and left.files and all(np.array_equal(left[k],right[k]) for k in left.files),
                "initial time tables")
    return initial


def alignment(case, role, root):
    """Only initialization and training rows from the same-frequency R."""
    src = dr.output_root()/case["jobs"]["R"]["result_rel"]
    pairs = {}
    for name in ("initialization.json","optimizer.json","time_tables_init.npz","training_history.json"):
        pairs[name] = [sha(f/name) for f in (src,root)]
    initial = initial_state(src,root)
    a,b = (read(f/"training_history.json") for f in (src, root))
    fields = ("epoch","train_batches","order_sha256","learning_rate")
    require(len(a)==len(b)==100 and all(x[k] == y[k] for x,y in zip(a,b) for k in fields),
            f'{case["key"]} {role} training order or schedule')
    require(read(root/"first_batch.json")["indices"] == initial["supervised"]
            and read(root/"gate_first_step.json")["samples"] == read(root/"first_batch.json")["samples"],
            "first batch evidence")
    return dict(reference=case["jobs"]["R"]["run_id"], members=pairs, parameters=identifier(initial["parameters"]),
                schedule=[{k:row[k] for k in fields} for row in b])


def freeze(plan, case, role, logs):
    job = case["jobs"][role]
    src = roles.work(job)
    require(read(src/"run_metadata.json")["status"]=="weights_ready" and not (src/"test_metrics.json").exists(),src)
    info = read(product(plan,"validation")/case["key"]/"data.json")
    require(read(src/"owner.json") == dict(plan=identifier(plan), job=job), src)
    for log in logs:
        dest = src/"worker_logs"/(log.parent.name+".log")
        if not dest.exists():
            ar.atomic(dest,log.read_bytes())
        require(sha(dest) == sha(log), dest)
    immutable(src/"alignment.json",alignment(case,role,src))
    identity = dict(batch=BATCH, generation=plan["generation"], plan=identifier(plan), code=plan["code"],
                    job=job, stage="weights_ready", case=case["key"], fit_id=info["fit_id"])
    path = snapshot(plan,job)
    receipt = ar.archive(src,path.relative_to(ar.cpu_root()),identity)
    require(ar.verify(receipt)==path, path)
    proof, _ = roles.qualify(case,info,role,plan=plan)
    require(read(path/"alignment.json")==alignment(case,role,path), path)
    body = dict(receipt=receipt, identity=identity, provenance=proof, selection=sha(path/"selection.json"))
    immutable(snapshot_root(plan)/"receipts"/job["run_id"]/"accepted.json",body)
    immutable(control()/"ready"/(job["run_id"]+".json"),body)
    register(plan,job["run_id"],"100 轮 · 主副权重、末轮、初始化及顺序已回读", receipt=receipt, runs=job["result_rel"])


def accepted(plan,case,role):
    job = case["jobs"][role]
    proof = read(control()/"ready"/(job["run_id"]+".json"))
    require(proof == read(snapshot_root(plan)/"receipts"/job["run_id"]/"accepted.json")
            and proof["identity"]["plan"] == identifier(plan) and proof["identity"]["job"] == job, role)
    folder = ar.verify(proof["receipt"])
    require(folder == snapshot(plan,job) and sha(folder/"selection.json") == proof["selection"], folder)
    return folder


def published(plan,case,role):
    return control()/"published"/f'finish_{case["key"]}_{role}.json'


def publish(plan,case,role):
    info = read(product(plan,"validation")/case["key"]/"data.json")
    receipt = roles.finish(plan,case,info,role,publish=True)
    job = case["jobs"][role]
    require(ar.verify(receipt)==rt.official_result(job["result_rel"]),job)
    immutable(published(plan,case,role),receipt)


def connections(plan, stage):
    runs = {}
    for case in plan["cases"].values():
        for role,job in case["jobs"].items():
            if role in OLD:
                ref = job["origin"]["archive"]
            elif stage in ("validation","seal"):
                ref = read(control()/"ready"/(job["run_id"]+".json"))["receipt"]
            else:
                ref = read(published(plan,case,role))
            runs[job["result_rel"]] = dict(**job, receipt=ref)
    require(len(runs)==24,stage)
    return runs


def archive(plan, stage):
    folder = product(plan,stage)
    identity = dict(batch=BATCH, generation=folder.name, module=MODULE, plan=identifier(plan),
                    code=plan["code"], runs=connections(plan,stage), dependencies=plan["dependencies"])
    receipt = ar.archive(folder,folder.relative_to(ar.cpu_root()),identity)
    require(ar.verify(receipt)==folder,folder)
    immutable(control()/(stage+"_archive.json"),receipt)
    register(plan,stage,"完整原件及 SHA-256 已回读 · "+receipt["sha256"],receipt=receipt)
    return receipt
