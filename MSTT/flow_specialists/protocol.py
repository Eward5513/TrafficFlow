"""Immutable identities and one opening receipt for all twelve native TimeE runs."""
import json
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as index
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import (BASE, BEST, BRANCH, COUNTS, DAYS, FREQ, PROJECT, RATE, SEEDS, TASK,
                                  configuration, digest, path_for, stable)
from MSTT.high703.protocol import joint, receipt_text, replay, scores, work

PLAN = PROJECT/"MSTT/configs/timee_flow_specialists12.json"
QUEUE = "timee_flow_specialists12_v1"
MODULE = "mstt_timee_flow_specialists12"
COUNTS_G = (421, 282, 281, 422)
ARMS = {
    "L": ("Low703", "timee_low703_full_v1", [0, 1]),
    "F": ("High703-FT", "timee_high703_ft_v1", [2, 3]),
    **{f"Q{i}": (f"Expert4-C{i}", f"timee_expert4_c{i}_full_v1", [i]) for i in range(4)},
}
KEYS = tuple(name+"-"+f for name, _, groups in ARMS.values() for f in (FREQ if len(groups)==2 else FREQ[:1]))


def reserved(cfg):
    return bool(cfg.get("flow_specialist")) or cfg.get("experiment_id") in {v[1] for v in ARMS.values()}


def control():
    return dr.tmp_root()/"trafficflow/control"/QUEUE


def plan():
    from analysis.mstt_timee_flow_specialists12.design import design
    spec = read(PLAN)
    controls = read(PLAN.parent/spec["identity_config"])
    require(spec["queue"] == QUEUE and spec["initial_devices"] == 4 and spec["tasks"] == list(KEYS)
            and spec["task"] == TASK and spec["observation_key"] == RATE
            and spec["model_seed"] == spec["train_sampling_seed"] == spec["schedule_seed"] == 42
            and spec["evaluation_sampling_seeds"] == SEEDS and PLAN.parent/spec["parent_config"] == BASE
            and set(controls["parents"]) == set(FREQ) and read(BASE)["learning_rate"] == .001, PLAN)
    return dict(spec, parents=controls["parents"], parent=controls["parent"], design={f: design(f) for f in FREQ})


def jobs(batch, generation, spec):
    matrix = {}
    for key in KEYS:
        name, f = key.rsplit("-", 1)
        arm, (_, experiment, groups) = next((k, v) for k, v in ARMS.items() if v[0] == name)
        ds = dr.variable_dataset_id(f, .05, .15)
        run = f"{batch}_{arm}_{f}"
        root = path_for(ds, experiment, run)

        def stage(label):
            folder = dr.audit_generation_dir(root.parents[2], "flow12_"+label, batch, generation)
            return str(folder.relative_to(dr.output_root()))

        matrix[key] = dict(key=key, freq=f, arm=arm, experiment_id=experiment, dataset_id=ds, run_id=run,
                           groups=groups, roads=sum(COUNTS_G[i] for i in groups), from_scratch=arm != "F",
                           parent=spec["parents"][f] if arm == "F" else None, lr=.0001 if arm == "F" else .001,
                           result_rel=str(root.relative_to(dr.output_root())),
                           validation_rel=stage("validation"), audit_rel=stage("replay"))
    require(len({j["result_rel"] for j in matrix.values()}) == len(matrix) == 12
            and sum(j["from_scratch"] for j in matrix.values()) == 8, "job identities")
    return matrix


def settings(state, job):
    cfg = configuration(job)
    ident = state["inputs"][job["freq"]]
    cfg["output_root"] = str(dr.xuancheng26_model_results_3s_dir("MSTT"))
    cfg["learning_rate"] = job["lr"]
    cfg["flow_specialist"] = dict(job=job, revision=state["revision"], plan=state["signature"]["plan"],
        base=state["signature"]["base"], input_digest=ar.identifier(ident), **ident["masks"][job["arm"]],
        parent_shapes=ident["parameters"], classes=ident["sources"]["classes"], train=ident["train_sha256"],
        graph=ident["sources"]["graph"], calendar=ident["sources"]["calendar"],
        scope=state["plan"]["supervision"]+":"+"+".join("C"+str(i) for i in job["groups"]))
    return cfg


def opening(state, job=None):
    root = joint(state)
    freeze, token = read(root/"freeze.json"), read(root/"opening.json")
    require(token["sha256"] == sha(root/"freeze.json") and token["utc"] > freeze["utc"]
            and freeze["batch"] == state["batch"] and freeze["plan"] == state["plan"]
            and freeze["inputs"] == state["inputs"] and set(freeze["checkpoints"]) == set(KEYS)
            and freeze["jobs"] == state["jobs"] and freeze["signature"] == state["signature"]
            and set(freeze["fits"]) == set(FREQ)
            and all(set(freeze["fits"][f][t]) == set(state["plan"]["design"][f]["groups"])
                    and all(set(rows) == {"full", *DAYS["validation"]} for rows in freeze["fits"][f][t].values())
                    for f in FREQ for t in ("I", "K")), "test access denied")
    if job:
        key = job["key"]
        require(freeze["checkpoints"][key] == read(work(job)/"selection.json")
                and freeze["validation"][key] == sha(replay(job)/"validation.json")
                and freeze["networks"][key] == sha(replay(job)/"network.npz"), key)
    return token


def test_guard(cfg):
    state = read(control()/"state.json")
    job = cfg["flow_specialist"]["job"]
    require(job == state["jobs"][job["key"]] and cfg["flow_specialist"] == settings(state, job)["flow_specialist"]
            and "seal-joint" in state["completed"], "test configuration")
    return opening(state, job)


def device_started(stage):
    """Record real CUDA allocation by this worker, never a visibility probe."""
    import torch
    token = os.environ["FLOW12_TOKEN"]
    path = control()/"device"/(token+".json")
    if path.exists():
        return
    state = read(control()/"state.json")
    w = state["workers"][token]
    memory = torch.cuda.memory_allocated()
    require(memory>0 and os.getpid()==w["pid"] and os.environ["CUDA_VISIBLE_DEVICES"]==w["gpu_uuid"],token)
    record(path,dict(pid=w["pid"], ticks=w["ticks"], uuid=w["gpu_uuid"], stage=stage, bytes=memory,
                     batch=state["batch"], time=index.timestamp(), lock=w["lock"]))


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
    elif stage == "timing":
        name = state["timing_rel"]
    elif stage == "seal":
        name = state["seal_rel"]
    elif stage == "review":
        name = receipt["path"] if receipt else str(Path(name).with_name(state["generation"]+"_review"))
    item = index.event("audit", name, batch)
    with ar.locked(index.control() / (item["key"]+".lock")):
        item = index.event("audit", name, batch)
        item.update(identity=f"GPU1 · {key} · {name}", conditions="p5_p15 · physical_independent_fcd_v1 · MSTT "
                    "AllSpC2All · in_all_sp_c__out_all · 模型/训练抽样/日程各42 · 评估42–46",
                    runs=(job["result_rel"]+" · 对照 E "+state["plan"]["parents"][job["freq"]][0] if job
                          else "L/F 四频及 Q0–Q3 仅 30min。旧 S、冻结 A/B/C 及历史来源见联合清单"))
        if job:
            origin = "从头" if job["from_scratch"] else f"全参数微调自 {job['parent'][0]} {job['parent'][2]}"
            mask = state["inputs"].get(job["freq"], {}).get("masks", {}).get(job["arm"], {})
            item["conditions"] += f" · C{job['groups']} {job['roads']} 路 {mask.get('mask','')} · {origin}"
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
