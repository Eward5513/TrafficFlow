"""The closed 12-run protocol. Historical identities are read-only."""
import csv
import hashlib
import json
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.run_contract import assess_run
from MSTT.run_observation_correction import (CONFIG, FREQ, OUT, RATE, ROOT, SEEDS, TASK,
                                              configuration, read, require, sources, write)

SPEC = read(CONFIG/"observation_correction/counts.json")
BATCH = SPEC["batch"]
NAME = "mstt_observation_correction"
BASE = OUT/ar.RESULTS
BRANCH = "exp/mstt-observation-correction"
OPS = BASE/"operations"/NAME/BATCH
DOCS = ROOT/"analysis"/NAME/"report/gpu4"/BATCH
AUDIT = BASE/"audits"/NAME/BATCH/"products/report/all"
SCRATCH = OUT/".trafficflow-scratch"
PACKAGE = ROOT/"analysis"/NAME/"counts"
MODE = dict(A="E", B="N", C="J2", D="J4", H="E")
OLD = DOCS.parent/"timee_obs_correction_gpu4_v1"


def versions():
    files = sources()["training"]
    for name in ("MSTT/count_monitor.py", "MSTT/configs/observation_correction/counts.json"):
        files[name] = ar.sha(ROOT/name)
    return dict(training=ar.identifier(files), files=files,
                audit={p.stem: ar.sha(p) for p in sorted(PACKAGE.glob("*.py"))},
                controller=ar.sha(ROOT/"MSTT/run_count_projection.py"), protocol=ar.sha(Path(__file__)))


def configuration_for(f, arm):
    from MSTT.config import validate_config
    cfg = configuration(f, "A" if arm == "H" else "E")
    if arm in "BCD":
        cfg.update(SPEC[arm], run_id=f"{BATCH}_{arm}_{f}", reference_config_path=SPEC["parent"])
    validate_config(cfg)
    require(cfg["count_projection"] == MODE[arm] and not cfg["joint_obs_lower_bound"], arm)
    return cfg


def input_data(f, cfg):
    from MSTT.config import task_spec
    from MSTT.data.dataset import validate_state_package, input_scaler, target_scaler
    from MSTT.time_calendar import calendar_sha256, load_calendar
    root = Path(cfg["data_root"])
    data = validate_state_package(root, num_nodes=1406, n_his=12)
    ds = Path(cfg["sampling_root"]).parent
    m, sched = [read(ds/name) for name in ("dataset_manifest.json", "penetration_schedule.json")]
    shared = ds.parent.parent/"shared"
    definition = read(shared/"physical_definition.json")
    # GPU4's prepared input mirror omits release audit metadata.
    original = ar.safe(ar.cpu_root(), ds.relative_to(dr.data_root()))
    for file in ("dataset_manifest.json", "all_sp_c_ready.json", "all_sp_c_normalization.json",
                 "penetration_schedule.json", "shared/state_normalization.json"):
        require(ar.sha(original/file) == ar.sha(ds/file), (f,file))
    release = read(original/"audit/release.json")

    def canonical(obj):
        return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    require(m["dataset_id"] == sched["dataset_id"] == cfg["dataset_id"] == f"variable_{f}_p5_p15"
            and m["sampling_seeds"] == SEEDS and m["observation_keys"] == [RATE]
            and m["schedule_seed"] == sched["schedule_seed"] == 42 and m["dataset_status"] == "ready"
            and m["definition_sha256"] == canonical(definition)
            and m["physical_definition_version"] == cfg["physical_definition_version"] == "independent_fcd_v1"
            and m["schedule_sha256"] == sched["schedule_sha256"] == cfg["schedule_sha256"]
            == canonical({k:v for k,v in sched.items() if k != "schedule_sha256"})
            and read(ds/"all_sp_c_ready.json")["status"] == "ready" and release["dataset_id"] == cfg["dataset_id"]
            and not release["failures"] and release["counts"]["window_npz"] == 725, ds)
    with (root/"node_mapping.csv").open() as stream:
        edges = [r["edge_id"] for r in csv.DictReader(stream)]
    require(len(set(edges)) == len(edges) == 1406 and all(edges), "node order")
    days = data["days"]
    require(days == {s: [f"2023_04_{i:02d}" for i in group if i != 9] for s, group in zip(
        ("train","validation","test"), (range(1,22),range(22,26),range(26,31)))}, days)
    calendar = load_calendar()
    files = {}
    for seed in SEEDS:
        base = dr.sampling_window_root(cfg["sampling_root"], seed)
        for name in ("split_manifest.json", "node_mapping.csv", "state_normalization.json"):
            require(ar.sha(base/name) == ar.sha(root/name), name)
        for split, dates in days.items():
            if split == "train" and seed != 42:
                continue
            for day in dates:
                for name in ("all_sp_c.npz","all.npz"):
                    path = base/RATE/split/day/name
                    info = path.stat()
                    files[str(path)] = [info.st_size, info.st_mtime_ns]
    scales = [v.tolist() for v in (*input_scaler(root, RATE, task_spec(TASK)), *target_scaler(root,task_spec(TASK)))]
    require(list(map(len, scales)) == [6,6,4,4], f)
    return dict(**data, edges=edges, scales=scales, files=files, schedule_seed=42, calendar=calendar, release=release,
                calendar_sha256=calendar_sha256(), schedule=ar.sha(ds/"penetration_schedule.json"),
                manifest=ar.sha(ds/"dataset_manifest.json"), auxiliary=ar.sha(ds/"all_sp_c_normalization.json"),
                target=ar.sha(shared/"target_normalization.json"), physical=ar.sha(shared/"physical_definition.json"))


def plan():
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory
    require(tuple(SPEC["frequencies"]) == FREQ and SPEC["parent"] ==
            "MSTT/configs/"+read(CONFIG/"observation_correction/matrix.json")["parent"], SPEC)
    jobs, reuse, data = {}, {}, {}
    for f in FREQ:
        parent = configuration_for(f, "A")
        data[f] = input_data(f, parent)
        require(data[f]["edges"] == data[FREQ[0]]["edges"], f)
        for arm in "ABCDH":
            cfg = configuration_for(f, arm)
            key = f"{arm}_{f}"
            path = run_directory(resolve_output_root(cfg), RATE, TASK, 42, cfg)
            if arm in "AH":
                path = dr.resolve_training(path)
            rel = str(path.relative_to(OUT))
            info = dr.parse_canonical_run(rel)
            require(info["run_id"] == cfg["run_id"] and info["model_seed"] == "42"
                    and info["experiment_id"] == cfg["experiment_id"] and info["input_type"] == "all_sp_c"
                    and info["target_type"] == "all" and info["dataset_id"] == cfg["dataset_id"], rel)
            job = dict(key=key, arm=arm, frequency=f, relative_path=rel, run_id=path.name, config=cfg)
            if arm in "AH":
                reuse[key] = job
            else:
                require(info["layout"] == "training" and cfg["epochs"] == 100 and
                        {k for k in cfg if cfg[k] != parent.get(k)} <=
                        {"reference_config_path","count_projection","run_id","experiment_id"}, key)
                jobs[key] = job
    require(set(jobs) == {a+"_"+f for f in FREQ for a in "BCD"} and
            len({j["run_id"] for j in jobs.values()}) == len({j["relative_path"] for j in jobs.values()}) == 12
            and len({j["config"]["experiment_id"] for j in jobs.values()}) == 3, "training matrix")
    return json.loads(json.dumps(dict(batch=BATCH, branch=BRANCH, jobs=jobs, reuse=reuse, data=data,
                            code=str(ROOT), output=str(OUT), scratch=str(runtime.tasks_root()),
                            locks=str(runtime.gpu_lock_dir())), default=str))


def verify_history(batch, key):
    job = batch["reuse"][key]
    f, arm = job["frequency"], job["arm"]
    manifest_path = ar.evidence(OLD/"manifest.json")
    require(ar.sha(manifest_path) == read(CONFIG/"observation_correction/local_calibration_144.json")[
        "observation_manifest"], "historical manifest")
    manifest = read(manifest_path)

    def bound(name):
        path = ar.evidence(OLD/name)
        require(manifest[name] == [path.stat().st_size, ar.sha(path)], path)
        return read(path)

    old, qc = bound("batch.json"), bound("QC.json")
    require(old["batch"] == OLD.name == qc["batch"] and not qc["blockers"] and f in qc["audited"], f)
    origin = old["controls"][f] if arm == "A" else old["jobs"]["A_"+f]
    source = bound(f+"/weights.json")["E" if arm == "A" else "A"]
    path = OUT/job["relative_path"]
    sha = ar.sha(path/"best_checkpoint.pt")
    require(origin["relative_path"] == job["relative_path"] and origin["run_id"] == source["run_id"] == path.name
            and sha == source["sha256"] and (arm == "H" or sha == origin["sha256"]), key)
    data = batch["data"][f]
    for k in ("edges","days","split_manifest_sha256","state_normalization_sha256","schedule","scales"):
        require(old["data"][f][k] == data[k], k)
    isolation = bound(f+"/isolation.json") if arm == "H" else None
    if arm == "H":
        require(isolation and origin["config"]["observation_mode"] == "prior", key)
    item = delivery.training_event(job["relative_path"], BATCH)
    item.update(scope=f"只读复用 {key} · {sha}", conditions=delivery.conditions(delivery.training_info(path)))
    item["archive"] = ar.archive(path, job["relative_path"], delivery.training_info(path))
    idx.update(item)
    return dict(archive=item["archive"], sha=sha, epoch=source["epoch"], manifest=ar.sha(manifest_path),
                isolation=ar.identifier(isolation) if isolation else None, index=item["key"])


def train(job, folder):
    from MSTT.train import mstt_locations, resolve_output_root, _mstt_contract
    from MSTT.trainer import train_task, finalize_run
    cfg = dict(job["config"], result_rel=job["relative_path"])
    rid = job["run_id"]
    places = mstt_locations(cfg, TASK, RATE, resolve_output_root(cfg))
    require(places["official_run"] == OUT/job["relative_path"], rid)
    dest, temp = places["official_run"], places["temp_run"]
    delivery.remember_run(job["relative_path"])
    if dest.exists():
        _mstt_contract(dest)
        return dict(published=True, path=str(dest))
    runtime.begin_task(rid)
    verdict = assess_run(temp, run_id=rid, epochs=100)
    print(verdict, flush=True)
    if verdict["phase"] == "blocked" and not (temp/"last_checkpoint.pt").exists() and not (
            temp/"training_finished.json").exists() and not (temp/"training_history.json").exists():
        require(read(temp/"resolved_config.json")["run_id"] == rid, rid)
        temp.rename(folder/"uncommitted_epoch_zero")
        verdict = assess_run(temp, run_id=rid, epochs=100)
    require(verdict["phase"] != "blocked", verdict)
    if verdict["phase"] == "finish":
        finalize_run(temp, device="cuda:0")
    elif verdict["phase"] != "complete":
        cfg["official_output_root"] = str(places["official_base"].relative_to(OUT))
        train_task(cfg, task=TASK, rate=RATE, output_root=places["write_base"])
    _mstt_contract(temp)
    require((temp/"last_checkpoint.pt").is_file(), rid)
    return dict(recovery=verdict, path=str(temp), sha=ar.sha(temp/"best_checkpoint.pt"))


def publish(job, batch=BATCH):
    from MSTT.train import _mstt_contract
    rel, rid = job["relative_path"], job["run_id"]
    dest = OUT/rel
    if not dest.exists():
        runtime.publish_result(rid, Path(rel), contract=_mstt_contract, cleanup=False)
    _mstt_contract(dest)
    item = delivery.training_event(rel, batch)
    if not item.get("archive") or item["index"] != "written":
        item = delivery.register_training(dest, batch)
    ar.verify(item["archive"])
    scratch = runtime.task_dir(rid)/rel
    if scratch.exists():
        require(ar.snapshot(scratch) == read(OUT/item["archive"]["receipt"])["files"], rid)
    return dict(archive=item["archive"], index=item["key"], sha=ar.sha(dest/"best_checkpoint.pt"))


def receipt(stage, key):
    return OPS/"receipts"/stage/(key+".json")


def product(stage, key):
    row = read(receipt(stage, key))
    path = Path(row["folder"])/"result.json"
    require(ar.sha(path) == row["sha256"] and row["batch"] == BATCH, path)
    return read(path)
