"""Freeze the actual official inputs, archive and publication independently of evaluation."""
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from data_root import output_root
from task_runtime import publish_result, read_publish_status, working_result
from MSTT import class_time_data as ct
from MSTT.config import load_config, validate_config
from MSTT.rep_config import training_config
from MSTT.run_contract import FINISHED, _torch_load, assess_run, history_rows, training_evidence
from MSTT.run_temporal_mix_e_stage2 import input_preflight
from MSTT.train import _mstt_contract
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CHECKPOINTS, MAIN, LOSS, check, digest, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.prepare import prepare
from analysis.mstt_temporal_mix_e_stage2_audit.sources import input_files, inspect_run
from analysis.mstt_temporal_mix_e_stage2_single_frequency.archive import inventory
from ..resources import mount
from . import C, REFS, SPEC, OLD

require = ct.require


def prepare_data(study, out):
    f = study.freq
    transfer = study.prior.report/"transfer_manifest.json"
    require(sha(transfer), study.settings["identity"]["transfer"], "transfer")
    expected = {name: item["sha256"] for item in read(transfer)["files"].values() for name in item["destinations"]}
    verified = {}
    for rel in input_files(study.input, f):
        src = study.input/rel
        real = src.resolve(strict=True)
        check(real.is_relative_to(study.input) and real.stat().st_dev == study.input.stat().st_dev, src)
        value = expected[str(Path("input/TrafficFlow")/rel)]
        require(sha(real), value, rel)
        verified[str(rel)] = value
    write(out/"inputs.json", verified)
    from MSTT.time_calendar import CALENDAR
    require(sha(CALENDAR), expected["input/calendar.csv"], "calendar")
    calendar = study.root/"input/calendar.csv"
    calendar.parent.mkdir(exist_ok=True)
    tmp = calendar.with_suffix("."+f)
    shutil.copyfile(CALENDAR, tmp)
    tmp.replace(calendar)
    env = input_preflight(f)
    info = prepare(study, f, out)
    data = study.data()
    mean = data.y_raw[:, 0, :, 0].mean(0, dtype=np.float64)
    check(np.isfinite(mean).all() and mean.shape == (1406,), "target means")
    dates = defaultdict(lambda: defaultdict(list))
    hits = np.zeros((12, 48), dtype=int)
    active = defaultdict(set)
    for r in rows(out/"index.csv"):
        if r["split"] != "train":
            continue
        require(int(r["sampling_seed"]), 42, "training sample")
        row = {k: int(r[k]) for k in ("day_type", "sample_index", "target_slot", "window_start_slot")}
        q = json.loads(r["q"])
        hits[np.arange(12), q] += 1
        for i, hour in enumerate(q):
            active[i, hour].add(r["date"])
        period = int(np.searchsorted(SPEC["period_edges"][1:], row["target_slot"]//12, side="right"))
        row.update(q=q, date=r["date"], period=period,
                   hash=digest([42, f, r["date"], row["sample_index"], row["window_start_slot"]]))
        dates[row["day_type"]][row["date"]].append(row)
    probes = {"A": [], "B": []}
    missing, calendar_split = [], {}
    for day, group in sorted(dates.items()):
        for i, date in enumerate(sorted(group)):
            side = "AB"[i % 2]
            calendar_split[date] = side
            for period in range(4):
                pool = [r for r in group[date] if r["period"] == period]
                if pool:
                    probes[side].append(min(pool, key=lambda x: (x["hash"], x["sample_index"])))
                else:
                    missing.append(dict(date=date, side=side, day_type=day, period=period))
    screen = {}
    for r in sorted(probes["A"], key=lambda x: x["hash"]):
        screen.setdefault((r["day_type"], r["period"]), r)
    check(set(calendar_split) == set(data.manifest["days"]) and all(probes.values()), "dates")
    with np.load(study.cache/"traffic.npz") as src:
        # The old daily statistic covers all 288 slots. Compare on the actual last-step support.
        from collections import Counter
        support = Counter((int(r["day_type"]), int(r["target_slot"])) for group in dates.values()
                          for windows in group.values() for r in windows)
        curves = src["curves"]
        for (typ, slot), count in support.items():
            require(count, len(dates[typ]), "date alignment of target slot")
        matched = sum(curves[t, s]*n for (t, s), n in support.items())/len(data)
        check(np.allclose(matched, mean, rtol=1e-6, atol=1e-6), "training target inflow alignment")
        write(out/"means.json", dict(official_targets=mean, archive_matched=matched, all_slots=src["mean"]))
    require(int(hits.sum()), 12*len(data), "history support")
    write(out/"training.json", dict(mean=mean, hits=hits, distinct_dates=[
        [len(active[r, q]) for q in range(48)] for r in range(12)],
        screen=list(screen.values()), dates=calendar_split, missing=missing, **probes,
        hashes={k: digest(v) for k, v in probes.items()}, identity=env["identity"]))
    return dict(identity=info["identity"], windows={k: len(v) for k, v in probes.items()})


def package(study, out):
    f = study.freq
    job = study.sources[f+"/stage2_96"]
    leaf = job["package_key"]
    require(leaf, SPEC["sources"][f][3], "package")
    anchor = study.sources[f+"/adaptive0"]["anchor"]
    dest = study.packages/leaf

    def validate(path):
        manifest, _, _, value = ct.load_package(path, frequency=f, preprocess=job["preprocess"], k=job["k"],
                                               manifest_sha=job["package_sha256"])
        require(manifest["source_audit_manifest_sha256"], job["audit_anchor_sha256"], "audit anchor")
        for field in ("run_id", "checkpoint_sha256", "nid_sha256", "epoch"):
            require(manifest["source"][field], anchor[field], field)
        require(anchor["run_id"], SPEC["sources"][f][2], "Adaptive0")
        for field, expected in study.training()["identity"].items():
            require(manifest[field], expected, field)
        return value

    for folder in (dest, study.run(job["key"])/ct.SNAPSHOT, study.input/ct.INPUT_REL/leaf, OLD/"classification"/leaf):
        from analysis.mstt_temporal_mix_e_stage2_audit.common import label_package
        folder = label_package(folder)
        if folder.is_dir():
            ct.install_package(folder, dest, validate)
            ct.install_package(dest, out/"classification", validate)
            return dict(package=leaf, manifest=validate(dest), from_path=str(folder))
    raise ValueError(f"unavailable package {leaf}")


def compare_roles(path, job):
    same = read(path/"checkpoint_comparison.json")["same_epoch"]
    if same:
        a, b = [_torch_load(path/CHECKPOINTS[r]) for r in (MAIN, LOSS)]
        require(a["epoch"], b["epoch"], "winner epochs")
        left, right = a["model_state_dict"], b["model_state_dict"]
        check(set(left) == set(right) and all(torch.equal(x, right[k]) for k, x in left.items()), "weights differ")
    job["same_epoch"] = same


def history(study, arm, out):
    f = study.freq
    key = f+"/"+arm
    job = study.sources[key]
    require(job["run_id"], SPEC["sources"][f][REFS.index(arm)], key)
    require(read(OLD/"manifest.json")["sources"][key], job, "old source binding")
    path = study.run(key)
    from data_root import resolve_training
    require(path.resolve(), resolve_training(ct.canonical_parent(study.source, job)/job["run_id"], path), "canonical source")
    files = read(OLD/"history"/(key+".json"))
    require(digest(files), job["inventory_sha256"], "old mapping digest")
    require(inventory(path), files, "CPU2 historical files")
    for receipt_name, expected in job.get("receipts", {}).items():
        parts = Path(receipt_name).parts
        if "stage2_transfer" in parts:
            receipt = study.source.joinpath(*parts[parts.index("stage2_transfer"):])
            require(sha(receipt), expected, "prior CPU2 receipt")
            require(read(receipt)["files_sha256"], files, "prior archive contents")
    job["roles"] = [MAIN, LOSS]
    entry = inspect_run(path, job, job.get("anchor"))
    require(entry["contract"]["phase"], "complete", "history")
    require(entry["checkpoints"], job["checkpoints"], "historical checkpoints")
    require(entry["config_sha256"], job["config_sha256"], "historical config")
    if arm == "stage2_96":
        require(read(path/"resolved_config.json").get("class_time_parent"), None, "historical unfrozen D96")
    if arm == "e":
        job["feature"] = MAIN
        if "last_checkpoint.pt" in files:
            payload = _torch_load(path/"last_checkpoint.pt")
            require((payload["epoch"], payload["config"]["run_id"]), (99, job["run_id"]), "E last")
            require(payload["data_file_sha256"], read(study.prep(f)/"data.json")["identity"]["data_file_sha256"], key)
            job["feature"] = "last"
        job["feature_dependency"] = "validation selected" if job["feature"] == MAIN else "fixed epoch 100"
    compare_roles(path, job)
    from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
    for role in (MAIN, LOSS):
        restore(study, key, role, "cpu")
    write(out/"inventory.json", files)
    write(out/"source.json", job)
    return dict(source=key, digest=digest(files))


def bind(study, arm, out):
    from .grouping import decide
    f = study.freq
    old = study.sources[f+"/stage2_96"]
    slots, package_info = None, None
    if arm in C:
        slots = decide(study, arm, out)
    if arm in ("ST", "Full"):
        package_info = (read(study.packages/old["package_key"]/"manifest.json"), old["package_sha256"])
    cfg = training_config(f, arm, slots, package_info)
    write(out/"config.json", cfg)
    validate_config(load_config(out/"config.json"))
    comparable = {k: v for k, v in cfg.items() if k != "experiment_id"}
    comparable["representation"] = {k: v for k, v in cfg["representation"].items() if k != "arm"}
    structure = digest(comparable)
    owner = arm
    if arm in C:
        for prior in C[:C.index(arm)]:
            earlier = read(study.part(prior, "bind")/"binding.json")
            if earlier["structure"] == structure and earlier["slots"] == slots:
                owner = earlier["owner"]
                break
    run_id = study.settings["runs"][f+"/"+owner]
    from data_root import training_candidates
    run = training_candidates(ct.canonical_parent(output_root(), cfg)/run_id)[0]
    relative = str(run.relative_to(output_root())) if owner == arm else earlier.get("result_rel")
    binding = dict(key=f+"/"+arm, owner=owner, slots=slots, run_id=run_id, structure=structure, result_rel=relative,
                   config_sha256=sha(out/"config.json"), input_identity=study.training()["identity"],
                   reason="identical canonical slots, initialization and training" if owner != arm else "fresh")
    write(out/"binding.json", binding)
    return dict(owner=owner, run_id=run_id, structure=structure)


def locations(study, arm):
    folder = study.part(arm, "bind")
    binding = read(folder/"binding.json")
    require(binding["owner"], arm, "no alias execution")
    config = folder/"config.json"
    require(sha(config), binding["config_sha256"], "frozen configuration")
    cfg = read(config)
    run_id = binding["run_id"]
    from data_root import resolve_training, training_candidates
    proposed = ct.canonical_parent(output_root(), cfg)/run_id
    locked = binding.get("result_rel")
    if locked is None:
        found = [p for p in training_candidates(proposed) if p.exists() or
                 working_result(run_id, p.relative_to(output_root())).exists()]
        check(len(found) <= 1, "ambiguous Share96 result")
        locked = found[0] if found else proposed
    official = resolve_training(proposed, locked)
    require(official.resolve(), official, "canonical path")
    relative = official.relative_to(output_root())
    return config, cfg, run_id, relative, working_result(run_id, relative), official


def validate_run(path, cfg, run_id):
    disk = read(path/"resolved_config.json")
    require(disk["run_id"], run_id, "run id")
    for key in ("dataset_id", "experiment_id", "representation", "evaluation_sampling_seeds", "model_seed",
                "train_sampling_seed", "class_time_config_sha256", "save_validation_predictions"):
        require(disk.get(key), cfg.get(key), key)
    require(disk["model_config"]["representation"], cfg["representation"], "checkpoint layout")
    _mstt_contract(path)


def committed(path, run_id):
    rows = history_rows(path)
    if len(rows) != 100 or not (path/FINISHED).is_file():
        return None
    end = read(path/FINISHED)
    if (end.get("status") != "training_finished" or end.get("run_id") != run_id or
            end.get("committed_epoch") != 99 or end.get("epochs_required") != 100 or end.get("history_epochs") != 100 or
            end.get("early_stopped") or not training_evidence(path, rows, 100, run_id)[0]):
        return None
    return dict(end=end, history_sha256=sha(path/"training_history.json"), marker_sha256=sha(path/FINISHED))


def train(study, arm, out):
    from MSTT.train import main
    from MSTT.trainer import finalize_run
    config, cfg, run_id, rel, temp, official = locations(study, arm)
    path = official if official.exists() else temp
    verdict = assess_run(path, run_id=run_id, epochs=100)
    phase = verdict["phase"]
    if not official.exists() and phase != "complete":
        if phase == "finish":
            finalize_run(path, device="cuda:0" if verdict["needs_model"] else "cpu")
        else:
            check(phase in ("absent", "fresh", "resume"), verdict)
            check("representation" not in verdict["missing"], verdict["missing"])
            args = ["--config", str(config), "--task", ct.TASK, "--penetration", ct.RATE,
                    "--run-id", run_id, "--result-rel", str(rel), "--defer-publish"]
            if phase == "resume":
                args.extend(["--resume", str(temp/"last_checkpoint.pt")])
            main(args)
    validate_run(path, cfg, run_id)
    training = committed(path, run_id)
    check(training, "missing 100-epoch training marker")
    write(out/"training.json", training)
    write(out/"evaluation.json", dict(run_id=run_id, seeds=cfg["evaluation_sampling_seeds"],
          comparison=read(path/"checkpoint_comparison.json"),
          checkpoints={role: sha(path/file) for role, file in CHECKPOINTS.items()}))
    return dict(run_id=run_id, training="complete", evaluation="complete", recovery=phase,
                last_epoch=training["end"]["committed_epoch"], epochs=100)


def publish(study, arm, out):
    _, cfg, run_id, rel, temp, official = locations(study, arm)
    validate_run(official if official.exists() else temp, cfg, run_id)
    os.environ["TRAFFICFLOW_BATCH_ID"] = study.name
    path = publish_result(run_id, rel, contract=_mstt_contract)
    require(path, official, "official result")
    receipt = read_publish_status(run_id)
    require((receipt["phase"], receipt["result_rel"], receipt["cleanup"]), ("published", str(rel), "done"), "publish")
    write(out/"publication.json", receipt)
    return dict(run_id=run_id, publication="published", relative=str(rel))


def archive(study, arm, out):
    _, cfg, run_id, rel, _, src = locations(study, arm)
    validate_run(src, cfg, run_id)
    files = inventory(src)
    dest = study.source/rel
    require(dest.resolve(), dest, "CPU2 path")
    from experiment_archive import verify as verify_run
    from experiment_delivery import register_training
    item = register_training(src, batch=study.name)
    require(verify_run(item["archive"]), dest, "CPU2 archived identity")
    require(mount(dest)["device"], mount(study.source, canonical=True)["device"], "CPU2 storage")
    require(inventory(dest), files, "complete archive")
    f = study.freq
    key = f+"/"+arm
    job = dict(key=key, source_id=key, frequency=f, kind=arm, dataset_id=cfg["dataset_id"],
               experiment_id=cfg["experiment_id"], run_id=run_id, relative=str(rel), bound=True,
               d_model=96, share96=True, gpu_audit=True, roles=[MAIN, LOSS], package_key=None,
               representation=cfg["representation"])
    if cfg["use_class_time_embedding"]:
        old = study.sources[f+"/stage2_96"]
        job.update({k: old[k] for k in ("package_key", "package_sha256", "audit_anchor_sha256", "k", "preprocess")})
    job.update(inspect_run(dest, job, None) if job["package_key"] else inspect_new(dest, job))
    require(job["contract"]["phase"], "complete", key)
    compare_roles(dest, job)
    receipt = out/"receipt.json"
    write(receipt, dict(status="archived_on_cpu2", key=key, run_id=run_id, relative_path=str(rel), files_sha256=files))
    job["inventory_sha256"] = sha(receipt)
    write(out/"source.json", job)
    return dict(run_id=run_id, archived_on_cpu2=True, receipt_sha256=sha(receipt),
                bytes=sum((dest/name).stat().st_size for name in files))


def inspect_new(path, job):
    meta = read(path/"run_metadata.json")
    for k in ("experiment_id", "dataset_id", "run_id"):
        require(meta[k], job[k], k)
    require(meta["effective_selection_metric"], "val_inflow_mae", "checkpoint selection")
    return dict(config_sha256=sha(path/"resolved_config.json"), chunked=True,
                checkpoints={r: sha(path/name) for r, name in CHECKPOINTS.items()}, contract=assess_run(path))
