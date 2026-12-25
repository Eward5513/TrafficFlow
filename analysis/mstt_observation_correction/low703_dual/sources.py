"""Verify the two archived branches without importing any routing code or training entry."""
import copy
import hashlib
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from experiment_delivery import training_info
from MSTT.config import task_spec
from ..high703_r2_ac import sources as ac
from ..high703_r2_ac.sources import old, parent
from . import (BASE, DATES, FLOW, FREQ, JOBS, NAME, N, PARENT, PROTOCOL, REVIEW,
               ROUTING, SEEDS, SIGNATURE, TOL, TRAIN)


def prepare():
    delivery = dr.tmp_root()/"trafficflow/tasks"/PARENT/"delivery.json"
    previous = read(delivery)
    folder = old.verify(previous["archive"])
    acc = read(folder/"acceptance.json")
    index = idx.blob_at(BASE, idx.INDEX).decode()
    require(previous["commit"] == BASE and previous["index_verified"] and previous["scientific"]
            and previous["archived"] and acc["scientific"] and acc["archived"]
            and folder == dr.output_root()/ar.RESULTS/"audits"/NAME/PARENT/"products/report/all"/REVIEW
            and acc["review_generation"] == REVIEW and acc["signature"] == SIGNATURE
            and previous["matrix"] == acc["matrix"] and acc["checked_days"] == 180
            and acc["matrix"]["outputs"] == 1440 and len(previous["reports"]) == 5, folder)
    for name, h in previous["reports"].items():
        doc = folder/name.split("/"+REVIEW+"/")[1]
        require(name[9:] in index and sha(doc) == h == sha(dr.code_root()/name)
                and idx.blob_at(BASE, name) == doc.read_bytes(), name)
    for ref in [previous["archive"], acc["input"], acc["opening"],
                *(r for k in ("points","summaries") for s in DATES for r in acc[k][s].values())]:
        require(all(ref[k] in index for k in ("path","receipt","sha256")), ref)
    root = old.verify(acc["input"])
    plan, freeze = read(root/"inputs.json"), read(root/"freeze.json")
    require(identifier(plan) == freeze["signature"] == SIGNATURE and freeze["locks"] == plan["locks"]
            and freeze["inputs"] == sha(root/"inputs.json") and read(old.verify(acc["opening"])/"opening.json") ==
            dict(input=acc["input"], validation=acc["summaries"]["validation"],
                 points=acc["points"]["validation"], checked=80, outputs=640), root)
    for name, h in acc["review_code"].items():
        path = Path(ac.__file__).parent/name if "/" not in name and name in (
            "README.md","__init__.py","report.py","readback.py","science.py","sources.py",
            "reduce.py","controller.py") else dr.code_root()/name
        require(sha(path) == h, path)
    require(len(plan["days"]) == 4 and all(plan["days"][f][f"{s}/{seed}/{DATES[s][j]}"]["key"] ==
            [f,s,seed,DATES[s][j]] for f,s,seed,j in JOBS), "input matrix")
    plan["ac"] = dict(acceptance=sha(folder/"acceptance.json"), delivery=sha(delivery),
        review=previous["archive"], implementation=acc["head"], report_head=acc["review_head"], commit=BASE,
        **{k:acc[k] for k in ("input","opening","points","summaries")})
    plan["protocol"] = PROTOCOL
    plan["routing_commit"] = ROUTING
    return plan


def parent_object(plan, split, f):
    prior = plan["ac"]
    ref = prior["points"][split][f]
    path = old.verify(ref)
    proof = read(path/"proof.json")
    days = [[f,split,seed,date] for seed in SEEDS for date in DATES[split]]
    require(proof["input"] == prior["input"] and proof["frequency"] == f and proof["split"] == split
            and proof["opening"] == (prior["opening"] if split == "test" else None)
            and [v["key"] for v in proof["days"]] == days, path)
    files = read(dr.output_root()/ref["receipt"])["files"]
    result = {}
    for item in proof["days"]:
        _,s,seed,date = item["key"]
        rel = f"{s}/{seed}/{date}"
        done = read(path/rel/"done.json")
        require(item["points"] == N and item["outputs"] == 8 and item["day"] == files[rel+"/done.json"]["sha256"]
                and done["signature"] == proof["signature"] == item["signature"]
                and done["key"] == item["key"] and done["source"] == plan["days"][f][rel]["done"]
                and all(files[rel+"/"+k] == v for k,v in done["files"].items()), rel)
        result[rel] = dict(day=item["day"], inputs=item["inputs"], files=done["files"])
    summary = old.verify(prior["summaries"][split][f])
    require(read(summary/"parents.json") == {f:ref}, summary)
    return result


def source_job(plan, job):
    f,role = job
    if f == "route":
        return old.verify(plan["routes"][role]).name
    if role in DATES:
        return parent_object(plan,role,f)
    if role == "days":
        days,proof = parent.inventory(plan,f)
        require(days == plan["days"][f] and proof == plan["proof"][f], f)
        return proof
    info = plan["frequencies"][f]
    if role == "keys":
        return [old.verify(info["split"][s]["keys"]).name for s in DATES]
    if role == "S":
        return ac.specialist(info)
    if role == "L":
        return low_training(plan,f)
    return parent.training(f,role,info)


def low_training(plan, f):
    info = plan["frequencies"][f]
    flow = ac.seal_check(plan,"flow")
    key = "Low703-"+f
    job, sel = flow["jobs"][key], flow["checkpoints"][key]
    ref = ac.ticket(job["result_rel"])
    path = old.verify(ref)
    cfg, init, history, meta, accepted = [read(path/(k+".json")) for k in
        ("resolved_config","initialization","training_history","run_metadata","archive_acceptance")]
    epoch = sel["epochs"]["I"]
    require(job["arm"] == "L" and job["freq"] == f and job["from_scratch"] and job["parent"] is None
            and job["groups"] == [0,1] and job["roads"] == 703 and job["experiment_id"] == "timee_low703_full_v1"
            and job["run_id"] == info["anchor"] == FLOW+"_L_"+f and job["dataset_id"] == info["dataset"]
            and init["from_scratch"] and init["supervised"] == np.flatnonzero(np.array(info["cls"])<2).tolist()
            and training_info(path) == read(dr.output_root()/ref["receipt"])["identity"], job)
    require(sel == read(path/"selection.json") == meta["selection"] and sel["job"] == cfg["flow_specialist"]["job"] == job
            and sel["initial"] == sha(path/"initialization.json") and sel["config"] == sha(path/"resolved_config.json")
            and sel["history"] == sha(path/"training_history.json") and [r["epoch"] for r in history] == list(range(100))
            and min(history,key=lambda r:r["selection_value"])["epoch"] == meta["best_epoch"] == epoch
            and epoch+1 == (66,94,47,93)[FREQ.index(f)] and meta["selection_prediction"] == "final"
            and meta["did_not_use_test_for_selection"] and meta["status"] == "completed" and accepted["status"] == "ok"
            and sel["winners"]["I"] == sha(path/"best_checkpoint.pt") == accepted["checkpoint_sha256"]
            and cfg["schedule_sha256"] == info["schedule"] and meta["schedule_seed"] == 42
            and cfg["task"] == "AllSpC2All" and cfg["target_mode"] == "last-observed-step" and cfg["input_window"] == 12
            and cfg["model_seed"] == cfg["train_sampling_seed"] == 42 and cfg["evaluation_sampling_seeds"] == SEEDS
            and cfg["physical_definition_version"] == "independent_fcd_v1" and cfg["dataset_id"] == info["dataset"], path)
    index = idx.blob_at(ROUTING,idx.INDEX).decode()
    inventory = read(dr.output_root()/ref["receipt"])["files"]
    for ticket in (ref, info["replays"]["anchor_validation"], info["replays"]["anchor_replay"]):
        require(any(ticket["receipt"] in line and ticket["path"] in line and FLOW in line
                    for line in index.splitlines()), ticket)
    for s in DATES:
        validation = s=="validation"
        replay = info["replays"]["anchor_validation" if validation else "anchor_replay"]
        p = dr.output_root()/replay["path"]
        rec = read(p/(s+".json"))
        require(replay["path"] == job["validation_rel" if validation else "audit_rel"] and
                rec["job"] == job and rec["selection"] == sel and not rec["missing"] and
                sorted(r["seed"] for r in rec["rows"]) == SEEDS and
                all(inventory[k]["sha256"] == v for r in rec["rows"] for k,v in r["files"].items()), p)
        if validation:
            require(replay == flow["validation_receipts"][key] and sha(p/"validation.json") == flow["validation"][key]
                    and sha(p/"network.npz") == flow["networks"][key], p)
        else:
            require(rec["opening"] == meta["opening"] == read(ac.root(plan,"flow_seal")/"opening.json"), p)
    return dict(run=job["run_id"],experiment=job["experiment_id"],epoch=epoch,
                sha=sel["winners"]["I"],path=ref["path"],archive=ref,code=sel["code"])


def authenticate(plan, checks):
    # Rebuild the original locks and training-only class table before adding a fourth source.
    original = copy.deepcopy(plan)
    ac.authenticate(original)
    for k in ("locks","calendar","frequencies","aligned"):
        require(original[k] == plan[k], k)
    index = idx.blob_at(ROUTING,idx.INDEX).decode()
    paths = ["analysis/mstt_timee_flow_specialists12/report/"+FLOW+"/REPORT.md",
             "analysis/mstt_timee_fusion4/report/20261225T221530_adcf33d9/30min/comparison_report.md"]
    plan["references"] = {}
    for file in paths:
        blob = idx.blob_at(ROUTING,file)
        require(blob and file[9:] in index,file)
        plan["references"][file] = hashlib.sha256(blob).hexdigest()
    proofs = {}
    for stage in ("seal","score","review"):
        ref = plan["routes"]["flow_"+stage]
        p = ac.root(plan,"flow_"+stage)
        proofs[stage] = read(p/"manifest.json")
        require(proofs[stage] == read(dr.output_root()/ref["receipt"])["identity"]
                and ref["path"] in index and ref["receipt"] in index, ref)
    flow = ac.seal_check(plan,"flow")
    review = ac.root(plan,"flow_review")
    proof = read(review/"checks.json")
    qc = read(ac.root(plan,"flow_score")/"qc.json")
    require(read(review/"state.json")["stage"] == "verified" and proof["passed"] and qc["passed"]
            and proof["test_blocks"] == qc["test_blocks"] == 100 and flow["batch"] == FLOW
            and proofs["review"]["source"] == plan["routes"]["flow_score"]
            and proofs["score"]["seal"] == plan["routes"]["flow_seal"]
            and proofs["score"]["freeze"] == qc["freeze"] == proofs["seal"]["opening"]["sha256"]
            and flow["dates"] == dict(train=TRAIN,**DATES) and flow["seeds"] == SEEDS, FLOW)
    task = task_spec("AllSpC2All")
    require(task.baseline_leaf == "in_all_sp_c__out_all" and task.output_channels ==
            ("inflow","outflow","accumulation_start","accumulation_end"), task)
    plan["parents"] = {}
    for f in FREQ:
        info = plan["frequencies"][f]
        require(info["edges"] == plan["frequencies"]["30min"]["edges"] and
                len(set(info["edges"])) == 1406 and all(isinstance(k,str) for k in info["edges"])
                and info["schedule_seed"] == 42 and info["dataset"] == f"variable_{f}_p5_p15", f)
        lock = plan["locks"][f]
        fit = flow["fits"][f]["I"]["L"]["full"]
        require(fit["T"] == fit["t"] and 0 <= fit["t"] <= 1 and fit["E"] == 1-fit["t"] and
                fit["endpoints"] == ["L","L",None,None] and fit["roads"] == 703 and
                fit["n"] == 10*N and fit["dates"] == DATES["validation"] and fit["seeds"] == SEEDS
                and abs(proof["frequencies"][f]["medians"]["I/L"]["full"]["alpha"]-fit["t"]) <= TOL
                and flow["fits"][f]["I"]["S"]["full"]["t"] == lock["FIX"] and lock["EQ"] == .5
                and lock["beta"][0] == 0 and [lock[k] for k in ("c","K","lam")] == flow["kalman"][f], f)
        lock.update(low_fixed=fit["t"], validation_low=dict(EQ=fit["equal"], FIX=fit["mae"]))
        info["models"]["L"] = checks[f,"L"]
        for pin in info["models"].values():
            p = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(),task.input_type,task.target_type,
                "p5_p15",42,dataset_id=info["dataset"],physical_version="independent_fcd_v1",model_name="MSTT",
                experiment_id=pin["experiment"],run_id=pin["run"],result_rel=pin["path"])
            require(p == dr.output_root()/pin["archive"]["path"] and dr.parse_canonical_run(p)["run_id"] == pin["run"]
                    and [c for c in dr.training_candidates(p) if c.is_dir()] == [p], p)
        plan["parents"][f] = {k:v for s in DATES for k,v in checks[f,s].items()}
        require(len(plan["parents"][f]) == 45, f)
    for s in DATES:
        folder = old.verify(plan["ac"]["summaries"][s]["all"])
        require(read(folder/"parents.json") == plan["ac"]["points"][s],folder)
