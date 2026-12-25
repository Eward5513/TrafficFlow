"""Input manifests, read-only E provenance, and standard training/publication transitions."""
import os
from pathlib import Path
import shutil

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from MSTT.config import load_config, validate_config
from MSTT.data.road_flow_classes import flow_deciles
from MSTT.rep_config import nid_config, check_profile
from MSTT.run_contract import assess_run, _torch_load
from MSTT.run_temporal_mix_e_stage2 import input_preflight
from MSTT.time_calendar import CALENDAR
from MSTT.train import main, _mstt_contract
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import mapping_roads
from analysis.mstt_temporal_mix_e_stage2_audit.prepare import prepare as prepare_windows
from analysis.mstt_temporal_mix_e_stage2_audit.sources import input_files
from task_runtime import publish_result, read_publish_status, working_result
from . import (ARMS, BATCH, CHECKPOINTS, CODE, DATA, MAIN, OLD, ROLES, SEEDS, SPEC,
               check, csv_table, digest, read, rows, sha, write)


def prior(name):
    return ar.historical(OLD, OLD/name)


def window_inputs(study, out):
    f = study.freq
    split = read(study.input/DATA/"shared/split_manifest.json")
    check([len(split[k]) for k in ("train", "validation", "test")] == [20, 4, 5], "official split")
    calendar = study.root/"input/calendar.csv"
    calendar.parent.mkdir(exist_ok=True)
    tmp = calendar.with_suffix("."+f)
    shutil.copyfile(CALENDAR, tmp)
    tmp.replace(calendar)
    ds = read(study.window(f, 42).parents[3]/"dataset_manifest.json")
    check(ds["physical_definition_version"] == "independent_fcd_v1" and ds["sampling_seeds"] == list(SEEDS)
          and ds["fit_sampling_seed"] == 42 and ds["observation_keys"] == ["p5_p15"], ds)
    write(out/"dataset.json", ds)
    inputs = {str(rel): sha(study.input/rel) for rel in input_files(study.input, f)}
    write(out/"inputs.json", inputs)
    pre = input_preflight(f)
    details = prepare_windows(study, f, out)
    for field, value in pre["identity"].items():
        if field in details["identity"]:
            check(details["identity"][field] == value, field)
    return ds, inputs, details


def prepare_inputs(study, out):
    f = study.freq
    ds, inputs, details = window_inputs(study, out)
    old = Path("tables/details")/f/"data/prepare"
    evidence = {}
    for name in ("inputs.json", "data.json", "windows.csv", "test_windows.csv", "index.csv", "permutations.json"):
        try:
            previous = prior(old/name)
        except dr.PathLayoutError as exc:
            if "missing or ambiguous evidence" not in str(exc):
                raise
            evidence[name] = dict(reconstructed=True, reason=str(exc))
            continue
        if name == "inputs.json":
            check(read(previous) == inputs, "input hashes changed")
        elif name == "data.json":
            check(read(previous)["identity"] == details["identity"], "data identity changed")
        else:
            check(sha(previous) == sha(out/name), name)
        evidence[name] = dict(location=str(previous.relative_to(ar.cpu_root())), sha256=sha(previous))
    data = study.data("train", 42)
    means = data.y_raw[:, 0, :, 0].mean(0, dtype=np.float64)
    check(means.shape == (1406,) and np.isfinite(means).all(), "training target means")
    ids = mapping_roads(study.window(f, 42)/"node_mapping.csv")
    order = np.argsort(-means, kind="stable")
    rank = np.argsort(order)
    band = np.searchsorted([422, 750, 1078], rank, side="right")
    decile = flow_deciles(means)
    level = np.where(means == 0, "zero", np.where(decile <= 3, "low", np.where(decile >= 8, "high", "mid")))
    try:
        mapping = read(prior("mappings.json"))[f+"/C0"]["slots"]
        match = (set(np.flatnonzero(band == 0)) == set(np.flatnonzero(np.asarray(mapping) < 422)) and
                 {tuple(np.flatnonzero(band == i)) for i in range(1, 4)} ==
                 {tuple(np.flatnonzero(np.asarray(mapping) == i)) for i in range(422, 425)})
        evidence["C0"] = dict(match=match, sha256=digest(mapping))
    except (dr.PathLayoutError, KeyError) as exc:
        evidence["C0"] = dict(match=None, reason=str(exc))
    csv_table(out/"roads.csv", [dict(node=i, road_id=ids[i], mean=means[i], rank=rank[i]+1,
              ties=int((means == means[i]).sum()), decile=decile[i], level=level[i], band=band[i]) for i in order])
    permutation = read(out/"permutations.json")["permute_nid_42"]["index"]
    check(sorted(permutation) == list(range(1406)), "permutation")
    evidence["permutation"] = dict(fixed=int((np.asarray(permutation) == np.arange(1406)).sum()), index=permutation)
    write(out/"history_check.json", evidence)
    write(out/"groups.json", dict(roads=ids, decile=decile, level=level, band=band, means=means))
    return dict(schedule_seed=ds["schedule_seed"], c0=evidence["C0"], input_hash=digest(inputs),
                data=digest(details["identity"]), probe_hashes=details["files"])


def prepare(study, out):
    result = prepare_inputs(study, out)
    for a in ARMS:
        config = nid_config(study.freq, a)
        file = out/(a+".json")
        write(file, config)
        validate_config(load_config(file))
    return result


def job_for(study):
    return study.state["runs"][study.freq+"/"+study.arm].copy()


def source_info(study, out):
    job = job_for(study)
    path = study.run(job["key"])
    check(dr.resolve_training(path, job["relative"]) == path == path.resolve(), path)
    raw = read(path/"resolved_config.json")
    meta = read(path/"run_metadata.json")
    for field, expected in dict(run_id=job["run_id"], experiment_id=job["experiment_id"], task="AllSpC2All",
            dataset_id=job["dataset_id"], model_seed=42, train_sampling_seed=42, penetration="p5_p15",
            evaluation_sampling_seeds=list(SEEDS)).items():
        check(raw[field] == meta[field] == expected, field)
    check(meta["effective_selection_metric"] == "val_inflow_mae" and meta["epochs_executed"] == 100
          and raw["physical_definition_version"] == "independent_fcd_v1", "selection or data version")
    if study.arm != "E":
        check_profile(raw)
        job["representation"] = raw["representation"]
        check(raw["model_config"]["representation"] == job["representation"], "model configuration")
    reference = read(CODE/SPEC["reference"])
    diff = {k: [v, raw.get(k)] for k, v in reference.items() if raw.get(k) != v}
    check(set(diff) <= {"output_root", "device", "experiment_id", "save_validation_predictions"}, diff)
    compare = read(path/"checkpoint_comparison.json")
    job.update(config_sha256=sha(path/"resolved_config.json"), chunked=True, same_epoch=compare["same_epoch"],
               checkpoints={r: sha(path/CHECKPOINTS[r]) for r in ROLES})
    payloads = [_torch_load(path/CHECKPOINTS[r]) for r in ROLES]
    for p in payloads:
        check(p["config"]["model_config"] == raw["model_config"] and p["config"]["run_id"] == path.name,
              "checkpoint layout")
        for k in ("dataset_id", "experiment_id", "model_seed", "evaluation_sampling_seeds", "train_sampling_seed",
                  "calendar_sha256", "schedule_sha256", "save_validation_predictions", "representation"):
            check(p["config"].get(k) == raw.get(k), k)
    check((payloads[0]["epoch"] == payloads[1]["epoch"]) == job["same_epoch"], "role epochs")
    if job["same_epoch"]:
        left, right = [p["model_state_dict"] for p in payloads]
        check(left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left), "role weights")
    write(out/"config_diff.json", dict(reference=diff, representation=raw.get("representation"),
                                      mode=raw["adaptive_embedding_index_mode"], metadata=meta["effective_selection_metric"]))
    return job


def history(study, out):
    f = study.freq
    old = Path("tables/details")/f/"e/history"
    pinned = read(prior(old/"source.json"))
    inventory = read(prior(old/"inventory.json"))
    check(digest(inventory) == pinned["inventory_sha256"], "E inventory")
    job = source_info(study, out)
    for field in ("run_id", "relative", "config_sha256", "checkpoints", "same_epoch", "experiment_id"):
        check(job[field] == pinned[field], field)
    path = study.run(job["key"])
    present = {k: v["sha256"] for k, v in ar.snapshot(path).items()}
    missing = sorted(inventory.keys()-present.keys())
    check(all("predictions/" in k and "/validation." in k for k in missing), missing)
    check(all(present.get(k) == v for k, v in inventory.items() if k not in missing), "changed E files")
    job.update(anchor=pinned["anchor"], missing_validation=missing, inventory_sha256=digest(present))
    write(out/"inventory.json", present)
    write(out/"source.json", job)
    item = idx.event("audit", [BATCH, f, "historical"], BATCH)
    item.update(identity=f+" / E / "+job["run_id"], runs=job["relative"], conditions=job["dataset_id"],
                scope="历史 E 只读复用，双权重与历史清单已复核")
    idx.update(item)
    return dict(run=job["run_id"], missing_validation=missing, reuse=True, checksums=job["checkpoints"])


def train(study, out):
    from MSTT.trainer import finalize_run
    job = job_for(study)
    rel, run = Path(job["relative"]), job["run_id"]
    cfg = study.prep(study.freq)/(study.arm+".json")
    check(read(cfg) == nid_config(study.freq, study.arm), "frozen config")
    official = dr.output_root()/rel
    target = official if official.exists() else working_result(run, rel)
    verdict = assess_run(target, run_id=run, epochs=100)
    phase = verdict["phase"]
    check(not official.exists() or phase == "complete", verdict)
    argv = ["--config", str(cfg), "--task", "AllSpC2All", "--penetration", "p5_p15",
            "--run-id", run, "--result-rel", str(rel), "--defer-publish"]
    if phase == "resume":
        argv.extend(["--resume", str(target/"last_checkpoint.pt")])
    write(out/("start-"+os.environ["NIDGEN_TOKEN"]+".json"), dict(argv=argv, verdict=verdict, config=read(cfg)))
    if phase == "finish":
        finalize_run(target, device="cuda:0" if verdict["needs_model"] else "cpu")
    elif phase != "complete":
        check(phase in ("absent", "fresh", "resume") and "representation" not in verdict["missing"], verdict)
        main(argv)
    _mstt_contract(target)
    raw = read(target/"resolved_config.json")
    check_profile(raw)
    check(raw["run_id"] == run and raw["result_rel"] == str(rel), rel)
    item = delivery.training_event(rel, BATCH)
    if not item.get("archive"):
        item.update(scope="100 轮训练与双角色评价已验收，待发布", conditions=job["dataset_id"]+" "+study.arm)
        item.pop("failure", None)
        idx.update(item)
    return dict(training=True, evaluation=True, phase=phase, run_id=run,
                epochs=read(target/"run_metadata.json")["epochs_executed"])


def publish(study, out):
    job = job_for(study)
    rel, run = Path(job["relative"]), job["run_id"]
    official = dr.output_root()/rel
    if official.exists() and not working_result(run, rel).exists():
        _mstt_contract(official)
        delivery.register_training(official, BATCH)
    else:
        check(publish_result(run, rel, contract=_mstt_contract) == official, rel)
    publication = read_publish_status(run)
    check(publication["phase"] == "published" and publication["result_rel"] == str(rel), publication)
    record = delivery.training_event(rel, BATCH)
    check(delivery.accepted(record) and record["archive"]["path"] == str(rel), "CPU2 training acceptance")
    write(out/"publication.json", publication)
    write(out/"training_receipt.json", record)
    job = source_info(study, out)
    job.update(training_key=record["key"], training_receipt=record["archive"])
    write(out/"source.json", job)
    return dict(published=True, verified=True, key=record["key"], receipt=record["archive"])
