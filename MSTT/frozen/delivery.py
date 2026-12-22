"""Independent publication, in-place CPU2 verification and replay receipts."""
from pathlib import Path

import experiment_archive as ar
import task_runtime as rt
from .protocol import (BEST, COUNTS, DAYS, SEEDS, control, joint, read, replay, require,
                       sha, stable, update, work)


def contract(directory, job, inventory):
    rt.metadata_complete(directory)
    meta = read(directory/"run_metadata.json")
    require(all(meta[k] == v for k, v in job.items()) and meta["sample_counts"] == COUNTS
            and read(directory/"checkpoint_comparison.json")["status"] == "complete", directory)
    for stage in ("expert", "gate"):
        base = directory/stage
        info = read(base/"accepted.json")
        require(meta["stages"][stage] == info and info["identity"]["job"] == job
                and info["frozen"] == info["frozen_after"] and info["last"] == sha(base/"last_checkpoint.pt")
                and info["history"] == sha(base/"training_history.json"), stage)
        curve = read(base/"training_history.json")
        require([r["epoch"] for r in curve] == list(range(1, 101)) and
                all((base/f"monitoring/epoch_{i:03}.npy").is_file() for i in range(1, 101)), stage)
        for k, name in BEST.items():
            chosen = info["winners"][k]
            require(sha(base/name) == chosen["sha256"] and
                    chosen["epoch"] == min(curve, key=lambda r: r[k])["epoch"], name)
    require(meta["stages"]["gate"]["identity"]["dependency"]["sha256"] ==
            meta["stages"]["expert"]["winners"]["I"]["sha256"], job["key"])
    require(ar.snapshot(directory) == inventory, directory)


def check_replay(job):
    audit = replay(job)
    for split in ("validation", "test"):
        proof = read(audit/f"{split}.json")
        require(proof["job"] == job and proof["seeds"] == SEEDS and len(proof["rows"]) == 5
                and not proof["missing"], split)
        for seed, row in zip(SEEDS, proof["rows"]):
            require(set(row["points"]) == {f"{split}/{seed}/{day}.npz" for day in DAYS[split]}
                    and row["windows"] == COUNTS[split] and len(row["files"]) >= 2, seed)
            for folder, names in ((work(job), row["files"]), (audit, row["points"])):
                for name, h in names.items():
                    require(sha(folder/name) == h, name)
    require((audit/"network.npz").is_file() and (audit/"cost.json").is_file(), audit)


def publish(state, job):
    key, run = job["key"], job["run_id"]
    require(ar.cpu_root() == ar.dr.output_root(), "GPU1 canonical NFS mount required")
    source, audit = work(job), replay(job)
    check_replay(job)
    logs = [w for w in state["workers"].values() if w["key"] == key and w["gpu_uuid"]]
    for w in logs:
        p = Path(w["log"])
        ar.atomic(source/"logs"/p.name, p.read_bytes())
    stable(source/"workers.json", logs)
    inventory = ar.snapshot(source)
    stable(control()/"manifests"/(run+".json"), inventory)
    final = rt.publish_result(run, job["result_rel"], contract=lambda d: contract(d, job, inventory),
                              cleanup=False)
    ticket = rt.read_publish_status(run)
    require(ticket["phase"] == "published" and ticket["experiment_index"] == "written", ticket)
    training = ticket["training_archive"]
    require(ar.verify(training) == final and ar.snapshot(final) == inventory, run)
    stable(control()/"receipts"/(key+"_training.json"), training)
    update(state, key, "训练发布与 CPU2 原位核验通过")
    info = dict(job=job, training=training, model_seed=42, batch=state["batch"], generation=state["generation"],
                checkpoints=read(source/"run_metadata.json")["stages"], opening=read(joint(state)/"opening.json"),
                stages=["expert", "gate"], runs=[job["result_rel"]], source=state["inputs"][job["freq"]])
    stable(audit/"manifest.json", info)
    receipt = ar.archive(audit, job["audit_rel"], info)
    require(ar.verify(receipt) == ar.cpu_root()/job["audit_rel"], key)
    stable(control()/"receipts"/(key+"_replay.json"), receipt)
    update(state, key, "独立回放归档通过，分片及来源见 manifest.json", receipt=receipt)


def verify_all(state):
    rows = {}
    for key, job in state["jobs"].items():
        rows[key] = {}
        for k, field in (("training", "result_rel"), ("replay", "audit_rel")):
            receipt = read(control()/"receipts"/f"{key}_{k}.json")
            require(receipt["path"] == job[field], key)
            folder = ar.verify(receipt)
            files = read(ar.cpu_root()/receipt["receipt"])["files"]
            require(len(files) == receipt["files"] and sum(x["bytes"] for x in files.values()) == receipt["bytes"], key)
            if k == "training":
                require(read(folder/"run_metadata.json")["run_id"] == job["run_id"]
                        and files == read(control()/"manifests"/(job["run_id"]+".json")), key)
            else:
                require(read(folder/"manifest.json")["training"] == rows[key]["training"], key)
            rows[key][k] = receipt
    return rows


def archive_joint(state):
    j = joint(state)
    sources = verify_all(state)
    qc = read(j/"qc.json")
    require(qc["passed"] and qc["freeze"] == sha(j/"freeze.json") == read(j/"opening.json")["sha256"]
            and qc["jobs"] == 12, qc)
    identity = dict(batch=state["batch"], generation=state["generation"], runs=sources,
                    freeze=qc["freeze"], base=state["base"], code=state["code"], jobs=state["jobs"])
    stable(j/"manifest.json", identity)
    receipt = ar.archive(j, state["joint_rel"], identity)
    require(ar.verify(receipt) == ar.cpu_root()/state["joint_rel"], receipt)
    stable(control()/"receipts/joint.json", receipt)
    update(state, "joint", "计算及逐件归档通过，来源和训练回执见 manifest.json", receipt=receipt)
