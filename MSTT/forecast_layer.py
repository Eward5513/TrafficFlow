"""Frozen identities and read-only input acceptance for the first H1 fusion layer."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from MSTT import run_timee_forecast as native
from MSTT.config import task_spec
from MSTT.data import base_h1 as h1, road_flow_classes as roads
from MSTT.reconstruction.data import groups
from MSTT.reconstruction.protocol import TASK, check_fields, immutable, relative

MODULE = "mstt_h1_layer1"
SOURCE = "timeeh1_20261226T1616_55ff3d21a"
SOURCE_CODE = "55ff3d21a354e907eba3996218cd07fed730409c"
SOURCE_COMMIT = "bb67cbb793e91b78432cb431d42bb5ad78f1547a"
VERSION = "v1_" + SOURCE
PINS = {
    "30min": (57, "fecda1c6911216413889348cc9e178bac26dc0c31e88b45341f388be4792bde0"),
    "1h": (78, "e8daa5dc9f6a0926c3d23bc17e770e6880049c49a3af5bfc78a9c2a2262af3ad"),
    "2h": (87, "58b5818c9001072b33a205a9f82755920b24975de0e2d3c7811d6d3ce5039281"),
    "day": (92, "8efd01aadf733ff126e4cb461e66eba74526c855e7ce22e773b6c9746ba3caa2"),
}
# Let both bands enter the first cohort. Jobs never depend on another model.
DATASETS = [f"variable_{f}_{k}" for f in h1.FREQUENCIES for k in h1.KEYS]


def control(batch):
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


def work(batch):
    return rt.task_dir("layer1_"+batch)


def destination(plan):
    return dr.code_root()/"analysis"/MODULE/"report"/plan["batch"]/plan["generation"]


def location(batch):
    fields = native.location(batch)
    fields.update(version=VERSION, source_batch=SOURCE, source_code=SOURCE_CODE)
    require(batch != SOURCE and os.access(ar.cpu_root(), os.W_OK) and work(batch).is_relative_to(ar.cpu_root()),
            "distinct GPU4 batch and writable CPU2 scratch required")
    require(task_spec(TASK).baseline_leaf == "in_all_sp_c__out_all", TASK)
    return fields


def indexed_receipt(index, relative_path):
    rel = str(relative_path)
    path = ar.REGISTRY/"objects"/identifier(rel)/"verified.json"
    rows = [line for line in index.splitlines() if line.startswith("| "+SOURCE+" · ")
            and "已核验 "+rel+"（" in line and str(path) in line and SOURCE_CODE in line]
    require(len(rows) == 1, f"missing or ambiguous release entry {rel}")
    marker = ar.safe(ar.cpu_root(), path)
    details = read(marker)
    require(details["path"] == rel, marker)
    files = details["files"]
    return dict(path=rel, receipt=str(path), sha256=sha(marker), files=len(files),
                bytes=sum(v["bytes"] for v in files.values()))


def read_receipt(receipt):
    marker = ar.safe(ar.cpu_root(), receipt["receipt"])
    require(sha(marker) == receipt["sha256"], marker)
    body = read(marker)
    require(body["path"] == receipt["path"], marker)
    return body


def make_plan(batch, fields):
    idx.git("merge-base", "--is-ancestor", SOURCE_COMMIT, idx.head())
    index = idx.blob_at(SOURCE_COMMIT, idx.INDEX).decode()
    prior = indexed_receipt(index, ar.RESULTS/"audits"/native.MODULE/SOURCE/"products/report/all/v1")
    references = read_receipt(prior)["identity"]["runs"]
    cases, jobs, ordered, reused = {}, {}, [], {}
    for dataset in DATASETS:
        _, freq, key = dataset.split("_", 2)
        case = dict(dataset_id=dataset, frequency=freq, observation_key=key, model_seed=42)
        experiment = dr.experiment_dir(ar.RESULTS, dataset, dr.PHYSICAL_DEFINITION_VERSION,
                                       "MSTT", "all_sp_c", "all", key, h1.EXPERIMENT)
        old = indexed_receipt(index, dr.audit_generation_dir(experiment, "base_h1_data", SOURCE, "v1"))
        binding = read_receipt(old)["identity"]
        check_fields(binding, dict(version=VERSION, dataset_id=dataset), old["path"])
        require(binding["manifest"]["path"] == dataset+"/ready.json", dataset)
        roles = {}
        for role in ("H", "L", "T"):
            name = f"{key}_{freq}_{role}"
            train = role != "T" or key == "p5_p35"
            run = rt.validate_task_id(batch+"_"+name if train else SOURCE+"_"+freq)
            experiment_id = h1.EXPERIMENTS[role]
            rel = relative(case, experiment_id, run, "training")
            check_fields(dr.parse_canonical_run(rel), dict(dataset_id=dataset, observation_key=key,
                         experiment_id=experiment_id, model_seed="42", layout="training", run_id=run,
                         physical_definition_version=dr.PHYSICAL_DEFINITION_VERSION, model_name="MSTT",
                         input_type="all_sp_c", target_type="all"), rel)
            if train:
                require(not rt.official_result(rel).exists() and not rt.task_dir(run).exists()
                        and not rt.read_publish_status(run), f"run collision {run}")
                ordered.append(name)
            else:
                receipt = indexed_receipt(index, rel)
                check_fields(references[rel], {k: receipt[k] for k in ("receipt", "sha256")}, rel)
                reused[name] = receipt
            roles[role] = name
            jobs[name] = dict(**case, key=name, role=role, experiment_id=experiment_id,
                              train=train, run_id=run, result_rel=rel)
        cases[dataset] = dict(**case, data_receipt=old, binding=binding, roles=roles)
    require(len(cases) == 8 and len(ordered) == 20 and len(reused) == 4 and len(jobs) == 24
            and len({j["run_id"] for j in jobs.values()}) == len({j["result_rel"] for j in jobs.values()}) == 24,
            "H1 matrix")
    table = roads.load_road_classes(roads.default_class_path())
    edges = table["road_ids"]
    stats, _ = groups(cases[DATASETS[0]], h1.DAYS["train"], edges, 288)
    require(stats["definition"] == roads.DEFINITION and stats["npz_sha256"] == table["sha256"]
            and np.array_equal(roads.flow_deciles(stats["means"]), table["flow_decile"]), "training classes")
    masks = {r: h1.supervision(r, edges, stats["values"], stats["npz_sha256"]) for r in "THL"}
    require(sorted(masks["H"]["indices"] + masks["L"]["indices"]) == masks["T"]["indices"], "halves")
    group_sha = immutable(work(batch)/"groups.json", dict(edges=edges, stats=stats, masks=masks))
    plan = dict(**fields, generation="v1", code=idx.head(), created=idx.timestamp(), task=TASK,
                cases=cases, jobs=jobs, queue=ordered, reused=reused, source_index=SOURCE_COMMIT,
                pins=PINS, group_sha=group_sha, masks=masks, model_seed=42, identity_init_seed=42,
                train_sampling_seed=42, schedule_seed=42, fit_sampling_seed=42, eval_seeds=h1.SEEDS,
                physical=dr.PHYSICAL_DEFINITION_VERSION, resume=f"python -u -m MSTT.run_h1_layer --batch {batch}")
    plan["configs"] = {name: identifier(native.configuration(plan, job, binding=cases[job["dataset_id"]]["binding"]))
                       for name, job in jobs.items()}
    return plan


def plan_for(batch, create=False):
    fields = location(batch)
    base = control(batch)
    path = base/"plan.json"
    if create and not path.exists():
        require(not (base/"identity.json").exists(), "missing persisted plan")
        immutable(path, make_plan(batch, fields))
    plan = read(path)
    check_fields(plan, fields, path)
    immutable(base/"identity.json", dict(plan=identifier(plan)))
    require(sha(work(batch)/"groups.json") == plan["group_sha"], "changed groups")
    if create:
        # Prior training and retained scratch each reached 5.3 GiB. Include concurrent publication,
        # audit staging and delivery of full FP64 panels, with a separate free-space reserve.
        largest = max(v["bytes"] for v in plan["reused"].values())
        budget = 20*2*largest + 8*largest + (32 << 30)
        free = shutil.disk_usage(work(batch)).free
        ar.record(base/"space.json", dict(largest_source=largest, peak_bytes=budget, available=free, at=idx.timestamp()))
        require(free > budget + (16 << 30), "insufficient verified CPU2 space")
    return plan


def config_for(plan, job):
    cfg = native.configuration(plan, job, binding=plan["cases"][job["dataset_id"]]["binding"])
    require(identifier(cfg) == plan["configs"][job["key"]], "resolved H1 config changed")
    return cfg


def event(plan, stage, key, *, receipt=None, scope="", error=None):
    item = idx.event("h1_"+stage, key, plan["batch"])
    job = plan["jobs"].get(key)
    dataset = job["dataset_id"] if job else key
    case = plan["cases"].get(dataset, {})
    role = job["role"] if job else "THL"
    item.update(identity=f"{MODULE} / {plan['generation']} · {key} · {stage}", time=idx.timestamp(),
                conditions=f"{dataset} · {case.get('observation_key', '')} · {case.get('frequency', '')} · "
                f"{plan['physical']} · AllSpC2All · {VERSION} · model/init/train/fit/schedule=42 · eval=42–46",
                runs=job["result_rel"] if job else " · ".join(h1.EXPERIMENTS.values()),
                scope=f"{role} · {scope}")
    if error is not None:
        item["failure"] = delivery.public(str(error))[:240]
    else:
        item.pop("failure", None)
        if receipt:
            item["archive"] = receipt
    idx.update(item)


def accept_data(plan, dataset):
    """Reuse only published objects. package() is the read-only source descriptor."""
    from dataset.xuancheng26.model_prep.prepare_base_h1 import package
    batch = plan["batch"]
    case = plan["cases"][dataset]
    binding = case["binding"]
    archive = ar.verify(case["data_receipt"])
    qc = read(archive/"qc.json")
    check_fields(qc, dict(binding=binding, combinations=145, windows=40020, duplicate=0, invalid=0,
                          missing=0, label_max=0, x_normalization_max=0, y_normalization_max=0), dataset)
    info = h1.manifest(binding)
    require(read(archive/"manifest.json") == info, dataset)
    descriptor, _ = package(dataset)
    check_fields(info, dict(**descriptor, code=SOURCE_CODE, batch=SOURCE), dataset)
    groups_info = read(work(batch)/"groups.json")
    require(info["edges"] == groups_info["edges"] and info["by_seed"] == qc["counts"]
            == {str(s): h1.COUNTS for s in h1.SEEDS}, dataset)
    source = dr.xuancheng26_training_3s_root()
    base = h1.root(VERSION)
    for date, target in info["targets"].items():
        path = h1.checked_path(source, target["source"])
        with np.load(path, allow_pickle=False) as z, np.load(h1.checked_path(base, target["file"])) as labels:
            require(z["edge_ids"].tolist() == info["edges"]
                    and np.array_equal(z["full_raw"][12:, None], labels["y_raw"]), date)
    for row in info["rows"]:
        check_fields(row, dict(metadata=identifier(info["metadata"]), calendar=info["calendar_sha"],
                     count=276, first=12, last=287, delta=[1], missing=0, duplicate=0, invalid=0,
                     label_max=0, x_normalization_max=0, y_normalization_max=0), dataset)
        require(read(ar.safe(base, row["index"]["path"]).with_suffix(".json")) == row, row["index"])
        for name in ("identity", "daily", "vehicle", "reference"):
            h1.checked_path(source, row[name])
    # Each reopen also hashes the six-channel input, index and published H1 targets.
    probes = h1.probe_windows(info)
    require(len(probes) == 145 and len({(p["split"], p["seed"], p["date"]) for p in probes}) == 145, dataset)
    folder = work(batch)/"inputs"/dataset
    immutable(folder/"loader.json", probes)
    immutable(folder/"acceptance.json", dict(plan=identifier(plan), original=case["data_receipt"], qc=qc,
              targets=identifier(info["targets"]), edges=identifier(info["edges"]), groups=plan["group_sha"],
              checksums=info["metadata"], days=h1.DAYS, calendar=info["calendar_sha"], scaler=info["scaler_sha"]))
    target = dr.audit_generation_dir(Path(case["data_receipt"]["path"]).parents[3],
                                     MODULE+"_data", batch, plan["generation"])
    receipt = ar.archive(folder, target, dict(batch=batch, plan=identifier(plan), binding=binding))
    ar.verify(receipt)
    event(plan, "data", dataset, receipt=receipt, scope="复用发布数据，145 组逐日来源、索引、标签及五采样重开通过")
    return dict(receipt=receipt, binding=binding, targets=identifier(info["targets"]))


def gate(plan, dataset):
    batch = plan["batch"]
    entry = read(control(batch)/"accepted"/(dataset+".json"))
    check_fields(entry, dict(plan=identifier(plan), binding=plan["cases"][dataset]["binding"]), dataset)
    marker = read_receipt(entry["receipt"])
    require(marker["identity"]["plan"] == identifier(plan), dataset)
    h1.manifest(entry["binding"])
    return entry
