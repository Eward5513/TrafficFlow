"""GPU3-only direct H1 batch. Repeat the same command to recover the durable plan."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import uuid

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, record, require, sha
import task_runtime as rt
from . import h1_audit as audit
from . import h1_data as h1
from .h1_data import MODULE, fields, pin

ENTRY = "reimplementation.staeformer.run_forecast_h1"
BRANCH = "exp/mstt-baseline"
RETRY = 75


def control(batch):
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


def lease(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(path.resolve() == path, path)
    file = path.open("a")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        return None
    require(os.path.samestat(os.fstat(file.fileno()), path.stat()), path)
    return file


def scan():
    def smi(query):
        result = subprocess.check_output(["nvidia-smi", "--query-"+query, "--format=csv,noheader,nounits"],
                                         timeout=30, text=True)
        return [[field.strip() for field in line.split(",")] for line in result.splitlines() if line.strip()]

    occupied = {r[0] for r in smi("compute-apps=gpu_uuid")}
    devices = {}
    for index, physical, free, used, utilization, driver in smi(
            "gpu=index,uuid,memory.free,memory.used,utilization.gpu,driver_version"):
        require(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", physical), physical)
        devices[physical] = dict(index=index, uuid=physical, driver=driver, free=int(free), used=int(used),
                                 utilization=int(utilization), idle=physical not in occupied and int(used) < 512
                                 and int(utilization) < 5 and int(free) >= 23000)
    require(len(devices) == 2 and {d["index"] for d in devices.values()} == {"0", "1"}, "GPU3 devices")
    return devices


def location(batch, version):
    host = socket.gethostname().split(".")[0].lower()
    require(host == "gpu3" and idx.ref() == BRANCH and rt.private_batch() is None, (host, idx.ref()))
    cpu = ar.cpu_root()
    require(cpu == dr.output_root() == dr.data_root() and h1.base(version).stat().st_dev == cpu.stat().st_dev
            and os.access(cpu/ar.RESULTS, os.W_OK) and os.access(h1.base(version), os.R_OK), "mount or access")
    gpu = scan()
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed is not None:
        require(all(d["index"] in allowed.split(",") or uid in allowed.split(",") for uid, d in gpu.items()),
                "GPU authorization")
    locks = {}
    for uid, dev in gpu.items():
        path = rt.gpu_lock_dir()/(uid+".lock")
        old = dr.tmp_root().parent/"trafficflow/control/gpu_uuid_locks"/path.name
        if old.is_file():
            require(path.samefile(old), "conflicting UUID lock paths")
        require(path.is_file() and os.access(path, os.W_OK), path)
        locks[uid] = dict(index=dev["index"], path=str(path), device=path.stat().st_dev, inode=path.stat().st_ino)
    return dict(host=host, branch=idx.ref(), batch=batch, version=version, roots=dr.runtime_roots(),
                cpu_root=str(cpu), export=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"], locks=locks,
                python=sys.executable, config_sha256=sha(dr.xuancheng26_model_config("staeformer")))


def configuration(plan, info, binding, receipt):
    ds, key, freq = info["dataset_id"], info["observation_key"], info["frequency"]
    run_id = rt.validate_task_id(f"{plan['batch']}_{freq}_{key}")
    experiment = dr.experiment_dir(ar.RESULTS, ds, info["version"], "staeformer", "all_sp_c", "all", key,
                                   h1.EXPERIMENT)
    rel = experiment/"training/seed_42"/run_id
    final = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), "all_sp_c", "all", key, 42,
            physical_version=info["version"], dataset_id=ds, model_name="staeformer",
            experiment_id=h1.EXPERIMENT, run_id=run_id, result_rel=rel)
    require(final == rt.official_result(rel), rel)
    fields(dr.parse_canonical_run(rel), dict(dataset_id=ds, observation_key=key, model_name="staeformer",
           layout="training", physical_definition_version=info["version"], model_seed="42", run_id=run_id,
           input_type="all_sp_c", target_type="all", experiment_id=h1.EXPERIMENT), rel)
    require(not final.exists() and not rt.task_dir(run_id).exists() and not rt.read_publish_status(run_id)
            and not (ar.cpu_root()/ar.REGISTRY/"objects"/identifier(str(rel))/"verified.json").exists(), rel)
    path = dr.xuancheng26_model_config("staeformer")
    cfg = read(path)
    fields(cfg, dict(model_name="staeformer", in_steps=12, n_his=12, out_steps=1, steps_per_day=288,
           num_nodes=1406, seed=42, model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=h1.SEEDS,
           loss="huber_raw", huber_delta=1., optimizer="Adam", learning_rate=0.001, weight_decay=0.0005,
           adam_eps=1e-8, lr_scheduler="MultiStepLR", lr_milestones=[15, 30, 50], lr_gamma=0.1,
           clip_grad=None, clip_grad_norm=False, clip_negative_predictions=False, batch_size=6, epochs=300,
           early_stop=20, num_workers=0, device="cuda", input_embedding_dim=24, tod_embedding_dim=24,
           dow_embedding_dim=24, day_of_week_source="original_pems_npz_sequential_index_mod_7",
           spatial_embedding_dim=0, adaptive_embedding_dim=80, feed_forward_dim=256, num_heads=4, num_layers=3,
           dropout=0.1, use_mixed_proj=True, attention_mask=False), path)
    for k in ("task_zh", "adaptations"):
        cfg.pop(k, None)
    source = dr.xuancheng26_training_3s_root()
    sampling = dr.resolve_xuancheng_dataset(dataset_id=ds)["sampling_root"]
    window = dr.sampling_window_root(sampling, 42)
    cfg.update(h1.MODE, task="AllSpC2All", task_code="ASC2A", experiment_id=h1.EXPERIMENT,
               dataset_id=ds, frequency=freq, observation_key=key, rates=[key], physical_definition_version=info["version"],
               schedule_seed=42, fit_sampling_seed=42, schedule_sha256=info["schedule_sha"],
               input_type="all_sp_c", target_type="all", input_dim=8, output_dim=4, input_channels=6,
               output_channels=4, output_steps=1, checkpoint_selection=h1.PRIMARY, checkpoint_monitor=h1.PRIMARY,
               early_stop_monitor=h1.NATIVE, forecast_data=binding, release_receipt=receipt,
               producer_batch=info["batch"], producer_code=info["code"], sample_counts=h1.COUNTS,
               source_sample_counts=info["counts"], input_scaler=info["input_scaler"], target_scaler=info["target_scaler"],
               normalization_sha256=identifier([info["normalization_sha"], info["extra_sha"], info["target_sha"]]),
               calendar_sha256=info["calendar_sha"], config_source=str(path), config_sha256=plan["config_sha256"],
               code=plan["code"], batch_id=plan["batch"], run_id=run_id, result_rel=str(rel),
               data_root=str(window), sampling_root=str(sampling), output_root=str(dr.output_root()),
               r_nodes=str(source/"graph/r_nodes.csv"), node_mapping=str(source/"shared/node_mapping.csv"),
               normalization=str(window/"state_normalization.json"), state_normalization=str(window/"state_normalization.json"),
               extra_normalization=str(dr.all_sp_c_normalization_path(source, ds)),
               target_normalization=str(source/"shared/target_normalization.json"),
               split_manifest=str(source/"shared/split_manifest.json"), dataset_metadata=str(window/"state_window_manifest.json"),
               data_validation=str(window/"validation_summary.json"))
    return cfg


def plan_for(batch, version):
    here = location(batch, version)
    root = control(batch)
    path = root/"plan.json"
    if not path.exists():
        plan = dict(**here, code=idx.head(), created=idx.timestamp(), jobs=[], command=sys.argv)
        common = None
        for ds in h1.DATASETS:
            info, binding, receipt = h1.release(version, ds)
            stamp = {k: info[k] for k in ("batch", "code", "targets", "edges", "target_scaler", "calendar_sha")}
            common = common or stamp
            require(common == stamp, f"inconsistent release: {ds}")
            plan["producer"] = info["batch"]
            plan["jobs"].append(configuration(plan, info, binding, receipt))
        plan["config_digests"] = [identifier(c) for c in plan["jobs"]]
        pin(path, plan)
    plan = read(path)
    fields(plan, here, path)
    pin(root/"plan_digest.json", dict(sha256=sha(path)))
    require([c["dataset_id"] for c in plan["jobs"]] == h1.DATASETS
            and all(len({c[k] for c in plan["jobs"]}) == 8 for k in ("run_id", "result_rel"))
            and plan["config_digests"] == [identifier(c) for c in plan["jobs"]], path)
    idx.git("merge-base", "--is-ancestor", plan["code"], idx.head())
    for cfg in plan["jobs"]:
        delivery.remember_run(cfg["result_rel"])
    return plan


def temp(cfg):
    return rt.working_result(cfg["run_id"], cfg["result_rel"])


def stage(root, cfg):
    folder = root/cfg["dataset_id"]
    if (folder/"audit.json").is_file():
        return "done"
    if (folder/"training.json").is_file():
        return "audit"
    if (temp(cfg)/"evaluation_complete.json").is_file() or rt.official_result(cfg["result_rel"]).is_dir():
        return "publish"
    return "fit" if (temp(cfg)/"preflight.json").is_file() else "verify"


def check_lease(fd, path):
    require(os.path.samestat(os.fstat(fd), path.stat()), path)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def worker(batch, attempt):
    root = control(batch)
    path = ar.safe(root/"attempts", rt.validate_task_id(attempt))
    launch = read(path/"launch.json")
    plan = read(root/"plan.json")
    require(sha(root/"plan.json") == read(root/"plan_digest.json")["sha256"]
            and idx.ref() == plan["branch"] and dr.runtime_roots() == plan["roots"]
            and ar.cpu_root() == dr.output_root() and socket.gethostname().split(".")[0].lower() == plan["host"]
            and launch["code"] == idx.head() and os.environ["TRAFFICFLOW_BATCH_ID"] == batch, launch)
    ds, phase = launch["dataset"], launch["stage"]
    folder = root/ds
    check_lease(launch["job_fd"], folder/"job.lock")
    cfg = next(c for c in plan["jobs"] if c["dataset_id"] == ds)
    require(phase == stage(root, cfg) and launch["config"] == identifier(cfg)
            and os.environ["TRAFFICFLOW_RESULT_REL"] == cfg["result_rel"], ds)
    run = temp(cfg)
    rt.begin_task(cfg["run_id"])
    print(idx.timestamp(), "start", os.getpid(), launch, flush=True)
    if phase == "verify":
        pin(run/"resolved_config.json", cfg)
        pin(run/"baseline_config.json", read(Path(cfg["config_source"])))
        pin(run/"provenance.json", dict(plan=identifier(plan), branch=plan["branch"], roots=plan["roots"],
            code=launch["code"], python=sys.executable, batch=batch, release=cfg["release_receipt"]))
        h1.preflight(cfg, run)
    elif phase == "fit":
        uid = os.environ["CUDA_VISIBLE_DEVICES"]
        lock = rt.gpu_lock_dir()/(uid+".lock")
        require(uid == launch["uuid"] and str(lock) == plan["locks"][uid]["path"], launch)
        check_lease(launch["gpu_fd"], lock)
        require(read(run/"resolved_config.json") == cfg and read(run/"preflight.json")["config"] == identifier(cfg), ds)
        device = scan()[uid]
        require(device["index"] == plan["locks"][uid]["index"], uid)
        if not device["idle"]:
            return RETRY
        device.update(lock=str(lock), pid=os.getpid(), visible=uid, logical=0, task_id=cfg["run_id"])
        record(path/"binding.json", device)
        from .h1_engine import execute
        execute(cfg, run, device)
    elif phase == "publish":
        receipt = audit.publish(cfg, run, root)
        pin(folder/"training.json", receipt)
    elif phase == "audit":
        receipt = audit.audit(cfg, read(folder/"training.json"))
        pin(folder/"audit.json", receipt)
    else:
        raise ValueError(phase)
    print(idx.timestamp(), "complete", ds, phase, flush=True)
    return 0


def launch(plan, cfg, phase, uid=None):
    root, ds = control(plan["batch"]), cfg["dataset_id"]
    job = lease(root/ds/"job.lock")
    if job is None:
        return None
    gpu = None
    try:
        if uid:
            expected = plan["locks"][uid]
            path = rt.gpu_lock_dir()/(uid+".lock")
            require(str(path) == expected["path"] and path.stat().st_ino == expected["inode"]
                    and path.stat().st_dev == expected["device"], path)
            gpu = lease(path)
            if not gpu:
                return None
            device = scan()[uid]
            require(device["index"] == expected["index"], uid)
            if not device["idle"]:
                return None
            fields(read(temp(cfg)/"preflight.json"), dict(config=identifier(cfg), status="passed"), ds)
        if stage(root, cfg) != phase:
            return None
        token = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
        folder = root/"attempts"/token
        env = rt.runtime_env(task_id=cfg["run_id"])
        env.update(CUDA_VISIBLE_DEVICES=uid or "", TRAFFICFLOW_RESULT_REL=cfg["result_rel"], PYTHONHASHSEED="42",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        command = [sys.executable, "-u", "-m", ENTRY, "--batch", plan["batch"], "--worker", token]
        info = dict(attempt=token, stage=phase, dataset=ds, task=cfg["run_id"], config=identifier(cfg),
                    job_fd=job.fileno(), gpu_fd=gpu.fileno() if gpu else None, uuid=uid, code=idx.head(),
                    start=idx.timestamp(), command=command, log=str(folder/"worker.log"))
        record(folder/"launch.json", info)
        handles = (job.fileno(), gpu.fileno()) if gpu else (job.fileno(),)
        with (folder/"worker.log").open("xb") as stream:
            process = subprocess.Popen(command, env=env, pass_fds=handles, cwd=dr.code_root(),
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        info["pid"] = process.pid
        record(folder/"pid.json", dict(pid=process.pid))
        print(idx.timestamp(), "launched", info, flush=True)
        return process, info
    finally:
        job.close()
        if gpu:
            gpu.close()


def controller(plan):
    root = control(plan["batch"])
    active, failures, retry_after = {}, {}, {}
    monitor_time = 0
    jobs = {c["dataset_id"]: c for c in plan["jobs"]}
    while True:
        for ds, (proc, info) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[ds]
            folder = root/"attempts"/info["attempt"]
            record(folder/"exit.json", dict(exit=code, time=idx.timestamp()))
            print(idx.timestamp(), "exit", ds, info["stage"], code, flush=True)
            if code not in (0, RETRY):
                last = (folder/"worker.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1:]
                error = f"{info['stage']} exit {code} {' '.join(last)}"
                audit.update_index(jobs[ds], f"保留 {info['stage']} 进度和日志", failure=error)
                key = (ds, info["stage"], info["code"])
                failures[key] = failures.get(key, 0)+1
                retry_after[ds] = time.time()+60
            elif code == 0:
                if info["stage"] == "verify":
                    audit.update_index(jobs[ds], "145 个采样日已核验，等待正式训练")
                if info["stage"] == "fit":
                    audit.update_index(jobs[ds], "训练和十份终评已完成，待正式发布")
        phases = {ds: stage(root, c) for ds, c in jobs.items()}
        if not active and all(p == "done" for p in phases.values()):
            break
        now, revision = time.time(), idx.head()
        devices = scan()
        require(set(devices) == set(plan["locks"]) and ar.cpu_root() == dr.output_root(), "resource drift")
        if now-monitor_time >= 20:
            monitor_time = now
            free = shutil.disk_usage(dr.tmp_root()).free
            snapshot = dict(at=idx.timestamp(), devices=devices, tmp_free=free, cpu2_free=shutil.disk_usage(ar.cpu_root()).free)
            for proc, info in active.values():
                if info["uuid"]:
                    log = Path(info["log"])
                    with (log.parent/"monitor.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(dict(snapshot, pid=proc.pid, log_mtime=log.stat().st_mtime))+"\n")
        for ds, phase in phases.items():
            if ds in active or phase == "done" or now < retry_after.get(ds, 0):
                continue
            if failures.get((ds, phase, revision), 0) >= 2:
                continue
            if phase == "verify" and sum(i["stage"] == phase for _, i in active.values()) >= 2:
                continue
            if phase == "fit":
                taken = {i["uuid"] for _, i in active.values() if i["uuid"]}
                for uid, device in devices.items():
                    if uid in taken or not device["idle"]:
                        continue
                    child = launch(plan, jobs[ds], phase, uid)
                    if child:
                        active[ds] = child
                        break
            else:
                child = launch(plan, jobs[ds], phase)
                if child:
                    active[ds] = child
        record(root/"status.json", dict(pid=os.getpid(), heartbeat=idx.timestamp(), phases=phases, resources=snapshot,
               active={ds: i for ds, (_, i) in active.items()}, failures={str(k): v for k, v in failures.items()}))
        time.sleep(5)
    try:
        result = audit.finish(plan, root)
        record(root/"complete.json", result)
        record(root/"status.json", dict(heartbeat=idx.timestamp(), phases=phases, active={}, result=result))
        print(idx.timestamp(), "verified", result, flush=True)
    except Exception as exc:
        delivery.audit_failure(MODULE, exc, batch=plan["batch"], key="summary")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--version")
    parser.add_argument("--worker")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    if args.worker:
        return worker(batch, args.worker)
    require(args.version and batch.startswith("staeh1_") and idx.ref() == BRANCH, batch)
    require(not any(os.environ.get(k) for k in ("TRAFFICFLOW_RESULT_REL", "TRAFFICFLOW_AUDIT_SOURCES",
                                               "MSTT_RECONSTRUCTION_WORK")), "conflicting task environment")
    os.environ["TRAFFICFLOW_BATCH_ID"] = batch
    root = control(batch)
    root.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [sys.executable, "-u", "-m", ENTRY, "--batch", batch, "--version", args.version]
        with (root/"controller.log").open("ab") as stream:
            proc = subprocess.Popen(command, env=rt.runtime_env(), cwd=dr.code_root(), start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        print(proc.pid, root)
        return 0
    lock = lease(root/"controller.lock")
    require(lock is not None, "controller already running")
    with lock:
        record(root/"controller.json", dict(pid=os.getpid(), command=sys.argv, time=idx.timestamp(), code=idx.head()))
        try:
            plan = plan_for(batch, args.version)
            controller(plan)
        except Exception:
            record(root/f"error_{time.time_ns()}.json", dict(time=idx.timestamp(), error=traceback.format_exc()))
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
