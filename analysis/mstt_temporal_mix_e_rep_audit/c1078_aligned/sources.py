"""Verify both historical chains in place. Only the old rank manifest gates optimization."""
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from MSTT.config import STATE_CHANNELS, load_config, validate_config
from MSTT.rep_config import position_config
from MSTT.rep_evidence import ROOT
from MSTT.train import _mstt_contract
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import mapping_roads
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    STATES, SEEDS, SPLITS, csv_table, rows, sha, write,
)
from ..nidgen96.sources import source_info, window_inputs
from ..posgen96 import sources as pos
from . import ALIGNED, BATCH, CODE, LEGACY, REPORT, ROLES, SPEC, UNITS, check, digest, read


def prepare(study, out):
    check(tuple(STATE_CHANNELS) == STATES and STATES[0] == "inflow", "target order")
    ds, inputs, details = window_inputs(study, out)
    check(ds["schedule_seed"] == 42 and ds["dataset_id"] == study.job(ALIGNED)["dataset_id"], ds)
    data = study.data("train", 42)
    check(len(data) == 5540 and data.y_raw.shape == (5540, 1, 1406, 4), "training target windows")
    means = data.y_raw[:, 0, :, 0].mean(0, dtype=np.float64)
    check(np.isfinite(means).all(), "invalid training mean")
    ranks = np.argsort(np.argsort(-means, kind="stable")) + 1
    bands = np.searchsorted([422, 750, 1078], ranks)
    check(np.bincount(bands).tolist() == [422, 328, 328, 328], "rank bands")
    roads = mapping_roads(study.window(study.freq, 42)/"node_mapping.csv")
    slots = pos.mapping(bands, 3)
    csv_table(out/"roads.csv", [dict(node=i, road_id=r, mean=means[i], rank=ranks[i], band=bands[i], slot=slots[i])
                                for i,r in enumerate(roads)])
    write(out/"groups.json", dict(roads=roads, band=bands, means=means, rank=ranks))
    write(out/"slot_ids.json", dict(maps={ALIGNED: slots}, mapping_sha256=digest(slots), input_hash=digest(inputs)))
    file = out/(ALIGNED+".json")
    write(file, position_config(study.freq, ALIGNED, slots))
    validate_config(load_config(file))
    return dict(schedule_seed=42, inputs=digest(inputs), identity=digest(details["identity"]),
                mapping=digest(slots), zero=int((means == 0).sum()))


def history(study, out):
    old = SPEC["previous"]
    root = ar.cpu_root()
    marker = ar.REGISTRY/"objects"/old["receipt"]/"verified.json"
    original = read(root/marker)
    joint = dict(receipt=str(marker), sha256=sha(root/marker), path=original["path"])
    index = (CODE/idx.INDEX).read_text(encoding="utf-8")
    report = (REPORT.parent/old["batch"]/"REPORT.md").read_text(encoding="utf-8")
    check(original["identity"]["batch"] == old["batch"] and Path(joint["path"]).name == old["generation"]
          and all(str(marker) in text and joint["path"] in text for text in (index, report)), "old joint receipt")
    previous = read(ar.verify(joint)/"QC.json")["receipts"]
    job = source_info(study, out)
    key = job["key"]
    path = study.run(key)
    t = original["identity"]["runs"][job["relative"]]
    train_ref = dict(path=job["relative"], receipt=t["receipt"], sha256=t["sha256"])
    check(ar.verify(train_ref) == path and path.name == SPEC["sources"][study.freq][study.arm], key)
    prior = previous[key+"/archive"]
    prefix = "|"+study.freq+"|"+study.arm+"|"+path.name+"|"
    line, = [s for s in report.splitlines() if s.startswith(prefix)]
    check(prior["receipt"] in index and Path(prior["receipt"]).parent.name in line
          and Path(prior["path"]).name in line and prior["path"] in index, key)
    if study.arm == LEGACY:
        check(Path(t["receipt"]).parent.name in line and t["receipt"] in index and
              all(previous[key+"/publish"][k] == v for k,v in train_ref.items()), "C1078 training receipt")
        _mstt_contract(path)
    folder = ar.verify(prior)
    qc = read(folder/"QC.json")
    check(qc["passed"] and qc["units"] == UNITS and qc["layout"].startswith("[final,raw]"), "old scoring QC")
    pinned = qc["source"]
    for k in ("run_id", "experiment_id", "relative", "checkpoints", "same_epoch", "config_sha256"):
        check(job[k] == pinned[k], (key, k))
    if study.arm == LEGACY:
        check(pinned["representation"] == job["representation"], "old layout")
    else:
        job["anchor"] = pinned["anchor"]
    units = read(folder/"replay/units.json")
    check(len(units) == UNITS and {(u["role"],u["split"],u["seed"]) for u in units}
          == {(r,s,n) for r in ROLES for s in SPLITS for n in SEEDS}, key)
    for u in units:
        check(u["run_id"] == path.name and u["order"] == ["final", "raw"] and u["states"] == list(STATES)
              and u["checkpoint"] == job["checkpoints"][u["role"]], "old prediction identity")
    revision = read(path/"monitoring/manifest.json")["git_revision"]
    job.update(revision=revision, previous=prior, training_receipt=train_ref, joint=joint)
    write(out/"source.json", job)
    return dict(previous=prior, reuse=True, run=path.name, revision=revision, units=UNITS)


def check_lookup(study, job):
    prep = study.prep(study.freq)
    old = dr.output_root()/job["previous"]["path"]/"lookup"
    check(read(prep/"data.json")["identity"] == read(old/"data.json")["identity"], "dataset identity")
    for name in ("index.csv", "inputs.json", "windows.csv", "test_windows.csv"):
        check(sha(prep/name) == sha(old/name), name)
    groups = read(prep/"groups.json")
    historical = read(old/"groups.json")
    check(all(historical[k] == groups[k] for k in ("roads", "band", "means")), "road means and IDs")
    slots = read(prep/"slot_ids.json")["maps"][ALIGNED]
    prior = read(old/"slot_ids.json")
    check(prior["maps"][LEGACY] == slots and prior["hashes"][LEGACY] == digest(slots), "slot map")
    for i, (a, b) in enumerate(zip(rows(prep/"roads.csv"), rows(old/"slots.csv"), strict=True)):
        check(int(a["node"]) == i and all(a[k] == b[k] for k in ("node","road_id","mean","rank","band"))
              and a["slot"] == b[LEGACY], ("road lookup", i))
    return dict(indices=sha(old/"index.csv"), groups=sha(old/"groups.json"), mapping=digest(slots),
                slot_file=sha(old/"slots.csv"), inputs=sha(old/"inputs.json"))


def config_changes(previous, new):
    def flatten(record, prefix=""):
        for key, value in record.items():
            path = prefix+key
            if isinstance(value, dict):
                yield from flatten(value, path+".")
            else:
                yield path, value
    left, right = dict(flatten(previous)), dict(flatten(new))
    changes = {k: [left.get(k), right.get(k)] for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
    allowed = {"run_id", "result_rel", "experiment_id"}
    allowed.update(p+"representation."+field for p in ("", "model_config.")
                   for field in ("arm", "version", "protocol", "initialization"))
    allowed.update(p+"embedding.adaptive.initialization."+field for p in ("", "architecture.")
                   for field in ("protocol", "full_sha256"))
    check(set(changes) <= allowed, {k:changes[k] for k in changes.keys()-allowed})
    return changes


def train(study, out):
    check(study.arm == ALIGNED and study.name == BATCH, "unauthorized training")
    previous = study.historical(LEGACY)
    lookup = check_lookup(study, previous)
    old = study.run(previous["key"])
    cfg = read(study.prep(study.freq)/(ALIGNED+".json"))
    check(cfg["representation"]["slots"] == previous["representation"]["slots"], "independent mapping")
    raw = read(old/"resolved_config.json")
    for k, v in cfg.items():
        if k not in {"output_root", "representation", "experiment_id"}:
            check(raw[k] == v, ("training field", k))
    os.environ["MSTT_ALIGNMENT_REFERENCE"] = str(study.part("history", LEGACY)/"source.json")
    write(out/"historical_alignment.json", dict(lookup=lookup, source=previous,
          old_initial=sha(old/ROOT/"initial.pt"), old_identity=sha(old/ROOT/"identity.json")))
    gpu = subprocess.check_output(["nvidia-smi", "--id="+os.environ["CUDA_VISIBLE_DEVICES"],
             "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True).strip()
    write(out/"device.json", dict(gpu=gpu, pytorch=torch.__version__, cuda=torch.version.cuda,
          cudnn=torch.backends.cudnn.version(), flash=torch.backends.cuda.flash_sdp_enabled(),
          efficient=torch.backends.cuda.mem_efficient_sdp_enabled(), math=torch.backends.cuda.math_sdp_enabled(),
          deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    return pos.train(study, out)


def publish(study, out):
    result = pos.publish(study, out)
    current = study.run(study.freq+"/"+ALIGNED)
    old = study.run(study.freq+"/"+LEGACY)
    changes = config_changes(read(old/"resolved_config.json"), read(current/"resolved_config.json"))
    write(out/"resolved_changes.json", changes)
    return result
