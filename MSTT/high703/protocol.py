"""One complete TimeE per frequency. Identities are fixed before model initialization."""
import json
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import (BASE, BEST, BRANCH, COUNTS, DAYS, FREQ, PROJECT, RATE, SEEDS, TASK,
                                  configuration, digest, inspect, path_for, stable)

PLAN = PROJECT/"MSTT/configs/timee_high703.json"
QUEUE = "timee_high703_full_v1"
MODULE = "mstt_timee_high703"
KEYS = tuple("High703-"+f for f in FREQ)


def control():
    return dr.tmp_root()/"trafficflow/control"/QUEUE


def plan():
    spec = read(PLAN)
    controls = read(PLAN.parent/spec["identity_config"])
    require(spec["queue"] == spec["experiment_id"] == QUEUE and spec["max_devices"] == 4
            and spec["tasks"] == list(KEYS) and spec["task"] == TASK and spec["observation_key"] == RATE
            and spec["model_seed"] == spec["train_sampling_seed"] == spec["schedule_seed"] == 42
            and spec["evaluation_sampling_seeds"] == SEEDS and spec["supervision"] == "road_inflow_decile4_v1:C2+C3"
            and PLAN.parent/spec["parent_config"] == BASE and set(controls["parents"]) == set(FREQ), PLAN)
    return dict(spec, parents=controls["parents"], parent=controls["parent"])


def jobs(batch, generation, spec):
    matrix = {}
    for key, f in zip(KEYS, FREQ, strict=True):
        ds = dr.variable_dataset_id(f, .05, .15)
        run = f"{batch}_high703_{f}"
        root = path_for(ds, spec["experiment_id"], run)
        audit = dr.audit_generation_dir(root.parents[2], "high703_replay", batch, generation)
        val = dr.audit_generation_dir(root.parents[2], "high703_validation", batch, generation)
        matrix[key] = dict(key=key, freq=f, experiment_id=QUEUE, dataset_id=ds, run_id=run,
                           result_rel=str(root.relative_to(dr.output_root())),
                           validation_rel=str(val.relative_to(dr.output_root())), audit_rel=str(audit.relative_to(dr.output_root())))
    require(len({j["result_rel"] for j in matrix.values()}) == 4, matrix)
    return matrix


def settings(state, job):
    cfg = configuration(job)
    identity = state["inputs"][job["freq"]]
    cfg["output_root"] = str(dr.xuancheng26_model_results_3s_dir("MSTT"))
    cfg["high703"] = dict(job=job, revision=state["revision"], plan=state["signature"]["plan"],
                          base=state["signature"]["base"], input_digest=ar.identifier(identity),
                          mask=identity["high_mask"], parent_shapes=identity["parameters"],
                          classes=identity["sources"]["classes"], train=identity["train_sha256"],
                          graph=identity["sources"]["graph"], calendar=identity["sources"]["calendar"],
                          scope=state["plan"]["supervision"])
    return cfg


def opening(state, job=None):
    root = joint(state)
    freeze, token = read(root/"freeze.json"), read(root/"opening.json")
    require(token["sha256"] == sha(root/"freeze.json") and token["utc"] > freeze["utc"]
            and freeze["batch"] == state["batch"] and freeze["plan"] == state["plan"]
            and freeze["inputs"] == state["inputs"] and set(freeze["checkpoints"]) == set(KEYS)
            and all(set(freeze["fits"][t]) == set(KEYS) for t in ("I", "K")), "test access denied")
    if job:
        key = job["key"]
        require(freeze["checkpoints"][key] == read(work(job)/"selection.json")
                and freeze["validation"][key] == sha(replay(job)/"validation.json")
                and freeze["networks"][key] == sha(replay(job)/"network.npz"), key)
    return token


def test_guard(cfg):
    state = read(control()/"state.json")
    job = cfg["high703"]["job"]
    require(job == state["jobs"][job["key"]] and cfg["high703"] == settings(state, job)["high703"],
            "test configuration")
    return opening(state, job)


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def replay(job, split="validation"):
    return rt.task_dir("replay_"+job["run_id"]) / split


def scores(state):
    return joint(state).with_name(state["generation"]+"_scores")


def joint(state):
    return rt.task_dir("joint_"+state["batch"]) / state["generation"]


def heartbeat(key, **details):
    row = dict(time=index.timestamp(), pid=os.getpid(), key=key, **details)
    record(control()/"progress"/(key+".json"), row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def update(state, key, detail, *, failed=False, receipt=None, reports=None, stage=None):
    """Store cumulative stage history independently of the standard publish receipt."""
    job = state["jobs"].get(key)
    batch = state["batch"]
    name = job["audit_rel"] if job else state["joint_rel"]
    if stage == "validation":
        name = job["validation_rel"]
    elif stage == "seal":
        name = state["seal_rel"]
    elif stage == "review":
        name = receipt["path"] if receipt else str(Path(name).with_name(state["generation"]+"_review"))
    item = index.event("audit", name, batch)
    with ar.locked(index.control() / (item["key"]+".lock")):
        item = index.event("audit", name, batch)
        item.update(identity=f"{key} · {name}", conditions="p5_p15 · physical_independent_fcd_v1 · MSTT "
                    "AllSpC2All · in_all_sp_c__out_all · 模型/训练抽样/日程各42 · 评估42–46",
                    runs=(job["result_rel"]+" · 对照 E "+state["plan"]["parents"][job["freq"]][0] if job
                          else "High703 × 30min/1h/2h/day，四项来源与历史修正见联合清单"))
        line = f"{index.timestamp()} {index.head()[:10]} {detail}"
        events = item.setdefault("events", [])
        if not events or events[-1].split(" ", 2)[-1] != detail:
            events.append(line)
        item["time"] = index.timestamp()
        item["scope"] = f"基线 {state['base']}，启动 {state['started']}。"+ "。".join(events)
        if failed:
            item["failure"] = detail
        else:
            item.pop("failure", None)
        if receipt:
            item["archive"] = receipt
        if item.get("archive"):
            item["scope"] += receipt_text(item["archive"])
        index.update(item, reports=reports, commit=False)


def receipt_text(receipt):
    return f"。{receipt['bytes']} 字节，清单见回执 files，回执 SHA-256 {receipt['sha256']}"
