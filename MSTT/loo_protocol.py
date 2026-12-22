"""Pin the four parent files before dispatch. Never discover a winner by mtime."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data_root import output_root, new_run_id, sampling_window_root
from MSTT import run_contract as contract
from MSTT.config import task_spec, validate_config
from MSTT.data.dataset import train_data_sha256
from MSTT.loo_contract import COUNTS, DAYS
from MSTT.loo_training import frozen_digest
from MSTT.run_timee_loo_ffn_softmix import (PROJECT, CONFIG, TASK, RATE, FREQUENCIES, preflight,
                                            require, read, EXPERIMENT)
from MSTT.time_calendar import load_calendar
from MSTT.train import mstt_locations, resolve_output_root
from MSTT.trainer import check_softmix_files
from analysis.mstt_timee_loo_ffn_softmix.common import E_NAME, SEEDS
from analysis.mstt_timee_loo_ffn_softmix.delivery import TARGET, destination, inventory

PLAN = CONFIG.with_name("timee_loo_decoupled.json")
EVIDENCE = PROJECT / "analysis/mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2"
from experiment_archive import evidence as old_evidence
from data_root import parse_canonical_run, training_candidates
MATRIX = [(r,f) for r in ("S1","R","S2") for f in FREQUENCIES]


def paths(rel):
    rel = Path(rel)
    require(not rel.is_absolute() and ".." not in rel.parts, rel)
    found = []
    for root in dict.fromkeys([output_root(), TARGET]):
        path = root/rel
        if root == TARGET:
            destination(path)
        if path.exists():
            require(path.resolve() == path and path.stat().st_dev == root.stat().st_dev, path)
            found.append(path)
    require(found, f"missing canonical result {rel}")
    if len(found) > 1:
        require(inventory(found[0]) == inventory(found[1]), f"conflicting mirrors {found}")
    return found[0]


def parent(path, rel, epoch, sha):
    require(path.name == Path(rel).name and path in (output_root()/rel, TARGET/rel)
            and contract.sha256_file(path/contract.BEST) == sha, path)
    data = torch.load(path/contract.BEST, weights_only=False, map_location="cpu")
    cfg = data["config"]
    require(data["epoch"]+1 == epoch and cfg["run_id"] == path.name
            and cfg["experiment_id"] == parse_canonical_run(path)["experiment_id"], path)
    return dict(run_id=path.name, epoch=epoch, sha256=sha, result_rel=str(rel),
                cpu2=path == TARGET/rel, experiment_id=cfg["experiment_id"],
                frozen=frozen_digest(data["model_state_dict"]))


def timee(joint, freq, rel, name):
    try:
        evidence = read(old_evidence(EVIDENCE/freq/"baseline.json"))
        require(evidence == read(old_evidence(EVIDENCE/"manifest.json"))["identities"][freq]["baseline"], freq)
        old = evidence["path"]
        require(Path(old).name == name and not evidence["reason"], evidence)
        rel = training_candidates(Path(rel))[1].parents[2]/E_NAME/"seed_42"/name
        previous = Path(old)
        require(parse_canonical_run(previous) and any(previous.parts[-len(c.parts):] == c.parts
                for c in training_candidates(rel)), "old control identity mismatch")
        rel = next(c for c in training_candidates(rel) if previous.parts[-len(c.parts):] == c.parts)
        root = paths(rel)
        for filename, sha in evidence["sha256"][old].items():
            require(contract.sha256_file(root/filename) == sha, root/filename)
        require(contract.assess_run(root, run_id=name, epochs=100)["phase"] == "complete", root)
        for filename, keys in [
            ("resolved_config.json", "physical_definition_version penetration calendar_sha256 day_type_sha256 "
             "time_layout normalization_sha256 input_normalization_mode input_normalization_sha256 "
             "schedule_sha256 loss projection_raw_loss_weight target_mode conservation_mode projection_supervision "
             "input_window num_nodes"),
            ("run_metadata.json", "data_file_sha256 state_normalization_sha256 split_manifest_sha256 "
             "sample_counts effective_selection_metric selection_prediction")]:
            ref, other = read(joint/filename), read(root/filename)
            require(other["experiment_id"] == E_NAME and other["run_id"] == name, root)
            for key in keys.split()+["dataset_id","task","train_sampling_seed","model_seed","evaluation_sampling_seeds"]:
                require(ref[key] == other[key], (root,key))
        require(ref["graph"]["graph_sha256"] == other["graph"]["graph_sha256"], root)
        return dict(path=str(root), sha256=evidence["sha256"][old], reason=None)
    except Exception as exc:
        return dict(path=None, reason=f"{name} comparison unavailable: {exc!r}")


def inspect_frequency(freq, plan):
    name, epoch, loss_epoch, other, sha = plan["legacy"][freq]
    manifest = read(old_evidence(EVIDENCE/"manifest.json"))
    require(manifest["experiment"]["sha256"] == contract.sha256_file(CONFIG), CONFIG)
    recorded, = [r for r in manifest["runs"] if r["run_id"] == name]
    cfg, spec = preflight(f"variable_{freq}_{RATE}", name)
    require(all(spec[k] == recorded[k] for k in ("dataset","run_id","sources","result_rel")), recorded)
    root = paths(recorded["result_rel"])
    winners = read(old_evidence(EVIDENCE/freq/"winners.json"))
    require(winners == manifest["identities"][freq]["winners"]
            and winners["main"] == dict(epoch=epoch,sha256=sha)
            and winners["loss"]["epoch"] == loss_epoch
            and winners["loss"]["sha256"] == contract.sha256_file(root/contract.LOSS), root)
    ident = spec["sources"]["classes"]
    require([ident[k] for k in ("train_dates","validation_dates_excluded","test_dates_excluded")]
            == list(DAYS.values()), "wrong split")
    require(contract.assess_run(root, run_id=name, epochs=100)["phase"] == "complete", root)
    check_softmix_files(root, cfg, (contract.BEST,contract.LOSS))
    saved, meta = read(root/"resolved_config.json"), read(root/"run_metadata.json")
    for key, value in {**read(CONFIG), **manifest["identities"][freq]["training"]}.items():
        require(saved.get(key) == value, (root,key,saved.get(key),value))
    calendar = load_calendar()
    for split in ("train","validation"):
        labels = np.repeat([int(calendar[day]["arranged_rest"]) for day in DAYS[split]],277).astype(np.int64)
        require(saved["day_type_sha256"][split] == hashlib.sha256(labels.tobytes()).hexdigest(), split)
    task = task_spec(TASK)
    train_sha = train_data_sha256(Path(cfg["data_root"]), RATE, task, DAYS["train"])
    require(meta["data_file_sha256"] == train_sha and meta["sample_counts"] == COUNTS
            and meta["graph"]["graph_sha256"] == spec["sources"]["graph"]
            and meta["split_manifest_sha256"] == spec["sources"]["split_manifest.json"]
            and meta["state_normalization_sha256"] == cfg["normalization_sha256"]
            and meta["run_id"] == name and meta["experiment_id"] == EXPERIMENT, root)
    for seed in SEEDS:
        base = sampling_window_root(Path(cfg["sampling_root"]),seed)
        from reimplementation.common.data.state_windows import all_sp_c_normalization_file
        require(contract.sha256_file(all_sp_c_normalization_file(base)) == spec["sources"]["input_scaler"], base)
    # preserved_rng in the legacy model can initialize every visible CUDA device.
    # Isolate the CPU load so preflight cannot reserve a GPU before UUID admission.
    subprocess.run([sys.executable,"-m","MSTT.loo_protocol",freq],
                   cwd=PROJECT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
    joint = parent(root, recorded["result_rel"], epoch, sha)
    baseline = timee(root, freq, recorded["result_rel"], other)
    return cfg, dict(joint=joint, winners=winners, baseline=baseline, train_sha256=train_sha,
                     sources=spec["sources"], mapped_bytes=spec["mapped_bytes"])


def strict_parent(freq):
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    name,_,_,_,sha = read(PLAN)["legacy"][freq]
    cfg,spec = preflight(f"variable_{freq}_{RATE}",name)
    root = paths(spec["result_rel"])
    require(not os.environ["CUDA_VISIBLE_DEVICES"] and contract.sha256_file(root/contract.BEST)==sha,root)
    task = task_spec(TASK)
    train_sha = train_data_sha256(Path(cfg["data_root"]), RATE, task, DAYS["train"])
    from MSTT.data.dataset import target_scaler
    from MSTT.data.graph import load_r_graph
    from MSTT.data.road_flow_classes import resolve_softmix_classes
    from MSTT.model.mstt import MSTT
    from MSTT.trainer import model_config
    graph, _ = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                            window_node_mapping=Path(cfg["data_root"])/"node_mapping.csv",
                            expected_nodes=1406, direction=cfg["spatial_direction"])
    mean, std = target_scaler(Path(cfg["data_root"]), task)
    model = MSTT(model_config(cfg,task),graph,target_mean=mean,target_std=std,
                 road_class_ids=resolve_softmix_classes(cfg)["road_class_id"])
    payload = torch.load(root/contract.BEST, map_location="cpu", weights_only=False)
    require(payload["data_file_sha256"]==train_sha and payload["graph_sha256"]==spec["sources"]["graph"]
            and all(torch.equal(payload["model_state_dict"]["projection."+k],torch.as_tensor(v,dtype=torch.float32))
                    for k,v in (("target_mean",mean),("target_std",std))),root)
    model.load_state_dict(payload["model_state_dict"],strict=True)


def configuration(state, job, base=None):
    freq, role = job["frequency"], job["role"]
    spec = job["spec"]
    if base is None:
        base, current = preflight(spec["dataset"], spec["run_id"])
        require(current["sources"] == spec["sources"], "inputs changed during queue")
    cfg = dict(base, **read(PLAN)["roles"][role])
    if spec.get("result_rel"):
        cfg["result_rel"] = spec["result_rel"]
    cfg.update(run_id=spec["run_id"], softmix_record_version=3, loo_role=role, loo_identity=job["identity"])
    validate_config(cfg)
    return cfg


def matrix(state, starting):
    plan = read(PLAN)
    require(plan["base"]==CONFIG.name and set(plan["roles"])=={"S1","S2","R"}
            and set(plan["legacy"])==set(FREQUENCIES),PLAN)
    bases, identities = {}, {}
    for f in FREQUENCIES:
        bases[f], identities[f] = inspect_frequency(f, plan)
    if starting:
        state.update(inputs=identities, jobs=[])
    else:
        for f,source in identities.items():
            pinned = state["inputs"][f]["baseline"]
            if source["baseline"] != pinned:
                state.setdefault("baseline_issues",{})[f] = (
                    source["baseline"]["reason"] or "TimeE source changed since startup")
                source["baseline"] = pinned
        require(state["inputs"] == identities and len(state["jobs"]) == len(MATRIX), "parent or inputs changed")
    for i, (role, f) in enumerate(MATRIX):
        base, source = bases[f], identities[f]
        dataset = base["dataset_id"]
        old = None if starting else state["jobs"][i]
        run_id = new_run_id(f"MSTT_{role}", dataset) if starting else old["spec"]["run_id"]
        identity = dict(role=role, frequency=f, run_id=run_id, dataset=dataset, code=state["revision"],
                        sources=source["sources"], train_sha256=source["train_sha256"],
                        parent=source["joint"] if role == "R" else None, schema=3,
                        selection="I_S1" if role == "S1" else "val_inflow_mae",
                        fusion=dict(S1="independent", S2="post_projection", R="pre_projection")[role],
                        config_sha256=state["signature"]["plan"], epochs=100, **plan["roles"][role])
        if old and role == "S2":
            identity["parent"] = old["identity"]["parent"]
            first = state["jobs"][MATRIX.index(("S1",f))]
            if identity["parent"] is not None or state["stage"]!="training":
                require(identity["parent"]==first["winner"] and first["status"]=="published",old["key"])
        job = dict(key=f"{role}-{f}", role=role, frequency=f, identity=identity,
                   spec=dict(dataset=dataset, run_id=run_id, sources=source["sources"],
                             mapped_bytes=source["mapped_bytes"]))
        cfg = configuration(state, job, base)
        if not starting:
            cfg["result_rel"] = old["spec"]["result_rel"]
        places = mstt_locations(cfg, TASK, RATE, resolve_output_root(cfg))
        job["spec"].update({k:str(places[k]) for k in ("result_rel","temp_run","official_run")})
        require(destination(TARGET/places["result_rel"]) == state["mount"], places)
        if starting:
            require(not any(Path(places[k]).exists() for k in ("temp_run","official_run")), run_id)
            state["jobs"].append(dict(job, status="pending", attempt=0, cpu2_backup="pending"))
        else:
            require(all(old[k] == v for k,v in job.items()), job["key"])
    require(len({j["spec"]["run_id"] for j in state["jobs"]}) == 12, "run ID collision")
    return bases


if __name__=="__main__":
    strict_parent(sys.argv[1])
