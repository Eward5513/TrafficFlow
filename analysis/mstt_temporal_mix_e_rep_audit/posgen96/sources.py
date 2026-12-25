"""Pin input, layout, historical evidence and training identities before downstream use."""
import os
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from MSTT.config import STATE_CHANNELS, load_config, validate_config
from MSTT.model.representation import slot_check
from MSTT.rep_config import position_config, check_profile
from MSTT.run_contract import assess_run
from MSTT.train import main, _mstt_contract
from task_runtime import publish_result, read_publish_status, working_result

from ..nidgen96.sources import job_for, prepare_inputs, prior, source_info
from . import ARMS, CODE, SPEC, STATES, check, csv_table, digest, read, rows, sha, write


def mapping(bands, threshold):
    single = np.flatnonzero(bands < threshold)
    groups = sorted(tuple(np.flatnonzero(bands == b)) for b in range(threshold, 4))
    ids = np.full(1406, -1, dtype=int)
    ids[single] = np.arange(len(single))
    for j, members in enumerate(groups, len(single)):
        ids[list(members)] = j
    slot_check(ids.tolist(), len(single))
    return ids.tolist()


def prepare(study, out):
    check(tuple(STATE_CHANNELS) == STATES and STATES[0] == "inflow", "target channel")
    summary = prepare_inputs(study, out)
    groups = read(out/"groups.json")
    bands = np.asarray(groups["band"])
    check(len(set(groups["roads"])) == 1406 and np.bincount(bands).tolist() == [422, 328, 328, 328],
          "road partition")
    maps = {a: mapping(bands, i) for i,a in enumerate(("C0", "C750", "C1078"), 1)}
    old = read(prior("mappings.json"))[study.freq+"/C0"]["slots"]
    check(summary["c0"]["match"] and maps["C0"] == old, "historical C0 membership and canonical order")
    road_rows = sorted(rows(out/"roads.csv"), key=lambda r: int(r["node"]))
    for i, row in enumerate(road_rows):
        check(int(row["node"]) == i and row["road_id"] == groups["roads"][i], "node alignment")
        row.update({a: ids[i] for a, ids in maps.items()})
    csv_table(out/"slots.csv", road_rows)
    write(out/"slot_ids.json", dict(maps=maps, hashes={a: digest(m) for a,m in maps.items()},
                                    input_hash=summary["input_hash"], order="node_index"))
    starts = study.data("train", 42).window_start_slot
    counts = np.stack([np.bincount(starts+r, minlength=288) for r in range(12)])
    check(counts.shape == (12, 288) and np.all(counts.sum(1) == 5540), "training calendar")
    write(out/"calendar_hits.json", dict(count=counts, weights=counts/counts.sum(1, keepdims=True)))
    for a in ARMS:
        file = out/(a+".json")
        write(file, position_config(study.freq, a, maps.get(a)))
        validate_config(load_config(file))
    return dict(summary, mapping_sha256=sha(out/"slot_ids.json"))


def previous_receipts():
    root = ar.cpu_root()
    marker = ar.REGISTRY/"objects"/SPEC["nidgen_receipt"]/"verified.json"
    doc = read(root/marker)
    check(str(marker) in (CODE/idx.INDEX).read_text() and doc["identity"]["batch"] == "mstt-rep-nidgen96-gpu1-v1",
          "NIDGen96 final generation")
    folder = ar.verify(dict(path=doc["path"], receipt=str(marker), sha256=sha(root/marker)))
    return read(folder/"QC.json")["receipts"]


def history(study, out):
    job = source_info(study, out)
    f, a, key = study.freq, study.arm, job["key"]
    path = study.run(key)
    check(SPEC["sources"][f][a] == path.name, key)
    job["revision"] = read(path/"monitoring/manifest.json")["git_revision"]
    if a == "C0":
        base = Path("tables/details")/f/"C0/archive"
        receipt = prior(base/"receipt.json")
        pinned = read(prior(base/"source.json"))
        check(sha(receipt) == pinned["inventory_sha256"], "C0 historical receipt")
        doc = read(receipt)
        check(doc["status"] == "archived_on_cpu2" and doc["relative_path"] == job["relative"], key)
        check(job["representation"]["slots"] == read(study.prep(f)/"slot_ids.json")["maps"]["C0"], key)
        files = doc["files_sha256"]
    else:
        catalog = previous_receipts()
        ref = catalog[key+"/archive"]
        folder = ar.verify(ref)
        check(ref["receipt"] in (CODE/idx.INDEX).read_text(), "unindexed reuse")
        job["prior_lookup"] = {name: sha(folder/"lookup"/name) for name in
                               ("index.csv", "windows.csv", "test_windows.csv", "groups.json")}
        pinned = read(folder/("history" if a == "E" else "publish")/"source.json")
        job["previous"] = ref
        if a == "E":
            job["anchor"] = pinned["anchor"]
            files = read(folder/"history/inventory.json")
            check(digest(files) == pinned["inventory_sha256"], key)
        else:
            ref = catalog[key+"/publish"]
            check(ar.verify(ref) == path, "NIDGen96 training receipt")
            files = {k:v["sha256"] for k,v in read(ar.cpu_root()/ref["receipt"])["files"].items()}
    for k in ("run_id", "experiment_id", "relative", "checkpoints", "same_epoch", "config_sha256"):
        check(pinned[k] == job[k], (key, k))
    actual = {k:v["sha256"] for k,v in ar.snapshot(path).items()}
    missing = sorted(files.keys()-actual.keys())
    check(all(k.endswith("last_checkpoint.pt") or "predictions/" in k for k in missing), missing)
    check(all(files[k] == actual[k] for k in files.keys() & actual.keys()), key)
    job.update(missing=missing, inventory_sha256=digest(actual))
    write(out/"inventory.json", actual)
    write(out/"source.json", job)
    return dict(run=path.name, reuse=True, revision=job["revision"], missing=missing, checksums=job["checkpoints"])


def train(study, out):
    from MSTT.trainer import finalize_run
    job = job_for(study)
    rel, run = Path(job["relative"]), job["run_id"]
    cfg = study.prep(study.freq)/(study.arm+".json")
    maps = read(cfg.parent/"slot_ids.json")["maps"]
    check(read(cfg) == position_config(study.freq, study.arm, maps.get(study.arm)), "frozen config")
    official = dr.output_root()/rel
    target = official if official.exists() else working_result(run, rel)
    verdict = assess_run(target, run_id=run, epochs=100)
    phase = verdict["phase"]
    check(not official.exists() or phase == "complete", verdict)
    argv = ["--config", str(cfg), "--task", "AllSpC2All", "--penetration", "p5_p15",
            "--run-id", run, "--result-rel", str(rel), "--defer-publish"]
    if phase == "resume":
        argv.extend(["--resume", str(target/"last_checkpoint.pt")])
    write(out/("start-"+os.environ["POSGEN_TOKEN"]+".json"), dict(argv=argv, verdict=verdict, config=read(cfg)))
    if phase == "finish":
        finalize_run(target, device="cuda:0" if verdict["needs_model"] else "cpu")
    elif phase != "complete":
        check(phase in ("absent", "fresh", "resume") and "representation" not in verdict["missing"], verdict)
        main(argv)
    _mstt_contract(target)
    raw = read(target/"resolved_config.json")
    check_profile(raw)
    check(raw["run_id"] == run and raw["result_rel"] == str(rel), rel)
    check(raw["representation"] == read(cfg)["representation"], "published mapping")
    item = delivery.training_event(rel, study.name)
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
        delivery.register_training(official, study.name)
    else:
        check(publish_result(run, rel, contract=_mstt_contract) == official, rel)
    publication = read_publish_status(run)
    check(publication["phase"] == "published" and publication["result_rel"] == str(rel), publication)
    record = delivery.training_event(rel, study.name)
    check(delivery.accepted(record) and record["archive"]["path"] == str(rel), "CPU2 training acceptance")
    write(out/"publication.json", publication)
    write(out/"training_receipt.json", record)
    job = source_info(study, out)
    job.update(training_key=record["key"], training_receipt=record["archive"])
    write(out/"source.json", job)
    return dict(published=True, verified=True, key=record["key"], receipt=record["archive"])
