"""Training publication, split receipts and immutable multi-frequency generations."""
from pathlib import Path

import experiment_archive as ar
import task_runtime as rt
from MSTT.run_contract import assess_run
from .protocol import (COUNTS, DAYS, KEYS, SEEDS, control, joint, opening, read, replay, require,
                       scores, sha, stable, update, work)


def receipt(name):
    return read(control()/"receipts"/(name+".json"))


def verified(name, rel):
    ticket = receipt(name)
    require(ticket["path"] == str(rel), name)
    folder = ar.verify(ticket)
    files = read(ar.cpu_root()/ticket["receipt"])["files"]
    require(len(files) == ticket["files"] and sum(v["bytes"] for v in files.values()) == ticket["bytes"], name)
    return folder


def archive(name, source, rel, identity):
    stable(source/"manifest.json", identity)
    ticket = ar.archive(source, rel, identity)
    stable(control()/"receipts"/(name+".json"), ticket)
    verified(name, rel)
    return ticket


def check_replay(job, split):
    folder = replay(job, split)
    proof = read(folder/(split+".json"))
    require(proof["job"] == job and proof["seeds"] == SEEDS and len(proof["rows"]) == 5
            and proof["selection"] == read(work(job)/"selection.json") and not proof["missing"], split)
    for seed, row in zip(SEEDS, proof["rows"], strict=True):
        require(set(row["points"]) == {f"{split}/{seed}/{d}.npz" for d in DAYS[split]}
                and row["windows"] == COUNTS[split] and row["seed"] == seed and row["files"], seed)
        for directory, files in ((work(job), row["files"]), (folder, row["points"])):
            for name, h in files.items():
                require(sha(directory/name) == h, name)
    return proof


def archive_validation(state, job):
    key = job["key"]
    proof = check_replay(job, "validation")
    audit = replay(job)
    require((audit/"network.npz").is_file(), key)
    info = dict(job=job, batch=state["batch"], generation=state["generation"], runs=[job["result_rel"]],
                source=state["inputs"][job["freq"]], selection=proof["selection"], code=proof["code"])
    ticket = archive(key+"_validation", audit, job["validation_rel"], info)
    update(state, key, "验证分片已归档", stage="validation", receipt=ticket)


def contract(directory, job, inventory, token):
    from .evaluation import winners
    rt.metadata_complete(directory)
    meta = read(directory/"run_metadata.json")
    require(meta["selection"] == winners(directory, job) and meta["sample_counts"] == COUNTS
            and meta["opening"] == token and meta["epochs_executed"] == 100
            and meta["effective_selection_metric"] == "I_G" and meta["flow_specialist"]["job"] == job, directory)
    verdict = assess_run(directory, run_id=job["run_id"], epochs=100)
    require(verdict["phase"] == "complete" and ar.snapshot(directory) == inventory, verdict)


def publish(state, job):
    key, run = job["key"], job["run_id"]
    require(ar.cpu_root() == ar.dr.output_root(), "CPU2 canonical NFS mount required")
    token = opening(state, job)
    proof = check_replay(job, "test")
    require(proof["opening"] == token, key)
    check_replay(job, "validation")
    source, audit = work(job), replay(job, "test")
    logs = [w for w in state["workers"].values() if w["key"] == key and w["gpu_uuid"]]
    for w in logs:
        p = Path(w["log"])
        ar.atomic(source/"logs"/p.name, p.read_bytes())
    stable(source/"workers.json", logs)
    # Apply the same canonical path substitution before freezing the inventory.
    rt._relocate_json_paths(source, run)
    inventory = ar.snapshot(source)
    stable(control()/"manifests"/(run+".json"), inventory)
    final = rt.publish_result(run, job["result_rel"], contract=lambda d: contract(d, job, inventory, token),
                              cleanup=False)
    ticket = rt.read_publish_status(run)
    require(ticket["phase"] == "published" and ticket["experiment_index"] == "written", ticket)
    training = ticket["training_archive"]
    stable(control()/"receipts"/(key+"_training.json"), training)
    require(verified(key+"_training", job["result_rel"]) == final and ar.snapshot(final) == inventory, run)
    update(state, key, "训练发布与 CPU2 原位核验通过")
    info = dict(job=job, training=training, model_seed=42, batch=state["batch"], generation=state["generation"],
                validation=receipt(key+"_validation"), seal=receipt("seal"), opening=token,
                checkpoints=proof["selection"], code=proof["code"], runs=[job["result_rel"]])
    rec = archive(key+"_replay", audit, job["audit_rel"], info)
    update(state, key, "测试回放与来源核验通过，见 manifest.json", receipt=rec)


def verify_all(state):
    rows = {}
    for key, job in state["jobs"].items():
        rows[key] = {}
        for k, field in (("training", "result_rel"), ("validation", "validation_rel"), ("replay", "audit_rel")):
            name = key+"_"+k
            folder = verified(name, job[field])
            if k == "training":
                require(read(folder/"run_metadata.json")["run_id"] == job["run_id"]
                        and read(ar.cpu_root()/receipt(name)["receipt"])["files"] ==
                        read(control()/"manifests"/(job["run_id"]+".json")), key)
            else:
                info = read(folder/"manifest.json")
                require(info["job"] == job and info["batch"] == state["batch"]
                        and info["generation"] == state["generation"], key)
                if k == "replay":
                    require(info["training"] == rows[key]["training"] and info["validation"] == rows[key]["validation"]
                            and info["seal"] == receipt("seal"), key)
            rows[key][k] = receipt(name)
    verified("timing", state["timing_rel"])
    verified("seal", state["seal_rel"])
    return rows


def archive_joint(state):
    root = scores(state)
    qc = read(root/"qc.json")
    require(qc["passed"] and qc["freeze"] == sha(joint(state)/"freeze.json") == opening(state)["sha256"]
            and qc["jobs"] == len(KEYS) and qc["test_blocks"] == 100 and qc["special_blocks"] == 25, qc)
    identity = dict(batch=state["batch"], generation=state["generation"], runs=verify_all(state),
                    timing=receipt("timing"), seal=receipt("seal"), freeze=qc["freeze"], base=state["base"], code=state["code"], jobs=state["jobs"])
    rec = archive("joint", root, state["joint_rel"], identity)
    update(state, "joint", "联合评分和 CPU2 验收通过，训练与分片回执见 manifest.json", receipt=rec)
