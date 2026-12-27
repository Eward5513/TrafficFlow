"""GPU4 direct TimeE H1 campaign. A dataset is never a training job by itself."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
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
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from MSTT.config import load_config, overlay_args, task_spec, validate_config
from MSTT.data import base_h1 as h1
from MSTT.reconstruction.protocol import PARENT, TASK, check_fields, immutable, relative
from MSTT.reconstruction.scheduler import _smi, available, heartbeat, lease, process

MODULE = "mstt_timee_forecast"


def control(batch):
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


def work(batch):
    return rt.task_dir("timee_"+batch)


def location(batch):
    host = socket.gethostname().split(".")[0].lower()
    cpu = ar.cpu_root()
    require(host == "gpu4" and cpu == dr.output_root() == dr.data_root(), "GPU4 must use mounted CPU2 data and results")
    require(work(batch).is_relative_to(cpu) and dr.xuancheng26_training_3s_root().stat().st_dev == cpu.stat().st_dev,
            "wrong scratch or input mount")
    require(idx.ref() == "exp/mstt-forecast" and dr.code_root() == Path(__file__).resolve().parents[1], "worktree")
    return dict(batch=batch, version="v1_"+batch, host=host, branch=idx.ref(), roots=dr.runtime_roots(),
                lock_dir=str(rt.gpu_lock_dir()), mount=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],
                parent=sha(PARENT), protocol=h1.MODE)


def plan_for(batch, create=False):
    current = location(batch)
    path = control(batch)/"plan.json"
    if create and not path.exists():
        jobs = {}
        for freq in h1.FREQUENCIES:
            dataset = f"variable_{freq}_p5_p15"
            run = rt.validate_task_id(f"{batch}_{freq}")
            case = dict(dataset_id=dataset, model_seed=42, observation_key=h1.KEYS[0])
            rel = relative(case, h1.EXPERIMENT, run, "training")
            require(not rt.official_result(rel).exists() and not rt.task_dir(run).exists(), rel)
            jobs[freq] = dict(**case, frequency=freq, run_id=run, result_rel=rel)
        immutable(path, dict(**current, code=idx.head(), created=idx.timestamp(), task=TASK,
                             experiment=h1.EXPERIMENT, jobs=jobs, datasets=h1.DATASETS,
                             fit_sampling_seed=42, train_sampling_seed=42, schedule_seed=42, evaluation_seeds=h1.SEEDS))
    plan = read(path)
    check_fields(plan, current, path)
    immutable(control(batch)/"identity.json", dict(plan=identifier(plan)))
    require(set(plan["jobs"]) == set(h1.FREQUENCIES), plan["jobs"])
    return plan


def progress(batch, **fields):
    record(control(batch)/"progress.json", {**fields, "at": idx.timestamp()})


def data_index(plan, dataset, receipt=None, failure=None):
    item = idx.event("data", dataset, plan["batch"])
    key = dataset.split("_", 2)[-1]
    path = h1.root(plan["version"])/dataset
    item.update(identity=str(path.relative_to(dr.data_root())), conditions=(
        f"independent_fcd_v1 · {dataset} · {key} · AllSpC2All · base_h1 · schedule/fit=42 · sampling=42–46"),
        runs=("单模型 "+h1.EXPERIMENT if key == h1.KEYS[0] else "仅备数，未安排训练"),
        scope="三划分逐日验收及挂载回读" if receipt else "备数未完成", time=idx.timestamp())
    if receipt:
        item.update(archive=receipt)
        item.pop("failure", None)
    if failure:
        item["failure"] = delivery.public(str(failure))[:240]
    idx.update(item)


def verify_data(plan, bindings):
    batch = plan["batch"]
    require(set(bindings) == set(h1.DATASETS), "incomplete H1 release")
    results, common = {}, None
    for dataset in h1.DATASETS:
        info = h1.manifest(bindings[dataset])
        require(info["batch"] == batch and info["dataset_id"] == dataset, dataset)
        common = common or info["targets"]
        require(common == info["targets"], "full labels differ")
        base = h1.root(plan["version"])
        counts = {}
        for row in info["rows"]:
            day = h1.read_day(base, info, row)
            s, seed = row["split"], str(row["seed"])
            panel = counts.setdefault(seed, {})
            panel[s] = panel.get(s, 0)+len(day["target_slot"])
        require(counts == info["by_seed"] and all(v == h1.COUNTS for v in counts.values()), dataset)
        qc = dict(dataset=dataset, binding=bindings[dataset], counts=counts, combinations=len(info["rows"]),
                  windows=sum(sum(v.values()) for v in counts.values()), **{
                      k: max(r[k] for r in info["rows"]) for k in
                      ("label_max", "x_normalization_max", "y_normalization_max", "invalid", "duplicate", "missing")})
        require(all(r["delta"] == [1] and (r["first"], r["last"]) == (12, 287) for r in info["rows"]), dataset)
        print("readback", qc, flush=True)
        source = work(batch)/"data_qc"/dataset
        immutable(source/"manifest.json", info)
        immutable(source/"qc.json", qc)
        if dataset in {j["dataset_id"] for j in plan["jobs"].values()}:
            immutable(source/"loader.json", h1.probe_windows(info))
        experiment = dr.experiment_dir(ar.RESULTS, dataset, info["version"], "MSTT", "all_sp_c", "all",
                                       info["observation_key"], h1.EXPERIMENT)
        target = dr.audit_generation_dir(experiment, "base_h1_data", batch, "v1")
        receipt = ar.archive(source, target, bindings[dataset])
        ar.verify(receipt)
        data_index(plan, dataset, receipt=receipt)
        results[dataset] = dict(qc, receipt=receipt)
        progress(batch, stage="readback", verified=list(results))
    total = {k: sum(v[k] for v in results.values()) for k in ("combinations", "windows")}
    require(total == dict(combinations=1160, windows=320160), total)
    return dict(plan=identifier(plan), datasets=results, **total)


def prepare(plan):
    from dataset.xuancheng26.model_prep.prepare_base_h1 import prepare as build
    batch = plan["batch"]
    def update(dataset, days):
        progress(batch, stage="prepare", dataset=dataset, days=days)
    bindings = build(plan, update)
    verified = verify_data(plan, bindings)
    immutable(work(batch)/"verified.json", verified)
    print("verified", verified["combinations"], verified["windows"], flush=True)


def gate(plan):
    batch = plan["batch"]
    path = work(batch)/"verified.json"
    require(sha(path) == read(control(batch)/"ready.json")["sha256"], path)
    ready = read(path)
    require(ready["plan"] == identifier(plan) and set(ready["datasets"]) == set(h1.DATASETS), "stale data gate")
    return ready["datasets"]


def configuration(plan, job, *, binding=None):
    if binding is None:
        binding = gate(plan)[job["dataset_id"]]["binding"]
    info = h1.manifest(binding)
    check_fields(info, {k: job[k] for k in ("dataset_id", "frequency", "observation_key")}, "H1 view")
    experiment = job.get("experiment_id", h1.EXPERIMENT)
    parent = load_config(PARENT)
    cfg = overlay_args(dict(parent), argparse.Namespace(**h1.MODE, dataset_id=job["dataset_id"],
                       experiment_id=experiment, reference_config_path=str(PARENT.relative_to(dr.code_root()))))
    cfg.update(run_id=job["run_id"], result_rel=job["result_rel"], forecast_data=binding,
               batch_id=plan["batch"], schedule_seed=42, fit_sampling_seed=42, forecast_code=plan["code"])
    if "role" in job:
        require(experiment == h1.EXPERIMENTS[job["role"]], experiment)
        if job["train"]:
            cfg["forecast_supervision"] = plan["masks"][job["role"]]
        else:
            cfg.update(batch_id=plan["source_batch"], forecast_code=plan["source_code"])
    validate_config(cfg)
    check_fields(cfg, {k: v for k, v in parent.items() if k not in
                 {"dataset_id", "sampling_root", "data_root", "experiment_id", "reference_config_path", *h1.MODE}}, PARENT)
    check_fields(cfg, dict(**h1.MODE, model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=h1.SEEDS,
                 observation_keys=[job["observation_key"]], observation_mode="full", identity_init_seed=42,
                 adaptive_embedding_index_mode="relative_position", monitor_level=4, joint_obs_lower_bound=False,
                 road_class_routing_enabled=False), "effective TimeE config")
    require("reconstruction" not in cfg and task_spec(TASK).baseline_leaf == "in_all_sp_c__out_all", TASK)
    return cfg


def temp(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def phase(plan, job):
    from MSTT.run_contract import assess_run
    official = rt.official_result(job["result_rel"])
    path = official if official.exists() else temp(job)
    if path.exists():
        check_fields(read(path/"forecast_owner.json"), dict(plan=identifier(plan), job=job), path)
    verdict = assess_run(path, run_id=job["run_id"], epochs=100)
    stage = verdict["phase"]
    if official.exists():
        require(stage == "complete", verdict)
    if stage == "blocked" and not any((path/name).exists() for name in
                                       ("last_checkpoint.pt", "training_history.json", "best_checkpoint.pt",
                                        "best_by_loss_checkpoint.pt", "training_finished.json")):
        stage = "fresh"
    require(stage != "blocked", verdict)
    if stage == "complete":
        return "publish"
    if stage == "finish":
        return "finish" if verdict["needs_model"] else "finish_cpu"
    return "train"


def native(plan, job, stage, *, cfg=None):
    from MSTT.trainer import train_task, finalize_run
    from MSTT.train import mstt_locations, resolve_output_root
    cfg = configuration(plan, job) if cfg is None else cfg
    tag = job["observation_key"]
    places = mstt_locations(cfg, TASK, tag, resolve_output_root(cfg))
    require(places["temp_run"] == temp(job) and not places["official_run"].exists()
            and str(places["result_rel"]) == job["result_rel"], job)
    delivery.remember_run(job["result_rel"])
    rt.begin_task(job["run_id"])
    immutable(temp(job)/"forecast_owner.json", dict(plan=identifier(plan), job=job))
    if stage == "train":
        cfg["output_root"] = cfg["official_output_root"] = str(places["official_base"].relative_to(dr.output_root()))
        train_task(cfg, task=TASK, rate=tag, output_root=places["write_base"])
    else:
        saved = read(temp(job)/"resolved_config.json")
        check_fields(saved, {k: cfg[k] for k in ("run_id", "forecast_data", "batch_id", "result_rel",
                                                 "dataset_id", "experiment_id", "observation_keys", *h1.MODE)}, job)
        require(saved.get("forecast_supervision") == cfg.get("forecast_supervision"), "finish mask changed")
        finalize_run(temp(job), device="cpu" if stage == "finish_cpu" else "cuda:0")


def publish(plan, job, *, logs=None):
    from MSTT.train import _mstt_contract
    batch, rel = plan["batch"], job["result_rel"]
    final = rt.official_result(rel)
    if not final.exists():
        _mstt_contract(temp(job))
        logs = logs or work(batch)/"logs"
        key = job.get("key", job["frequency"])
        for path in sorted(logs.glob(key+"_*.log")):
            if not path.name.startswith(key+"_publish_"):
                ar.atomic(temp(job)/"process_logs"/path.name, path.read_bytes())
        rt.publish_result(job["run_id"], rel, contract=_mstt_contract, cleanup=False)
        receipt = rt.read_publish_status(job["run_id"])["training_archive"]
    else:
        _mstt_contract(final)
        receipt = delivery.register_training(final, batch)["archive"]
    require(ar.verify(receipt) == final, rel)
    if "role" not in job:
        immutable(control(batch)/"published"/(job["frequency"]+".json"), receipt)
    print("published and verified", receipt, flush=True)
    return receipt


def worker(plan, attempt):
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    batch = plan["batch"]
    path = control(batch)/"attempts"/attempt
    detail = read(path/"launch.json")
    stage, freq = detail["stage"], detail["frequency"]
    try:
        with heartbeat(path/"heartbeat.json", dict(attempt=attempt, stage=stage)):
            require(detail["code"] == idx.head() and detail["plan"] == identifier(plan), "worker code/plan")
            if stage == "prepare":
                prepare(plan)
            else:
                job = plan["jobs"][freq]
                if stage == "publish":
                    publish(plan, job)
                else:
                    if stage != "finish_cpu":
                        physical = detail["uuid"]
                        lock = rt.gpu_lock_dir()/(physical+".lock")
                        require(os.path.samestat(os.fstat(int(os.environ["MSTT_LEASE"])), lock.stat())
                                and os.environ["CUDA_VISIBLE_DEVICES"] == physical, lock)
                        import torch
                        require(torch.cuda.device_count() == 1, "one physical GPU per run")
                        torch.cuda.set_device(0)
                        torch.empty(1, device="cuda:0")
                        pairs = _smi("compute-apps=gpu_uuid,pid")
                        require([physical, str(os.getpid())] in pairs, (physical, os.getpid(), pairs))
                        print("physical GPU lock", lock, "pid", os.getpid(), flush=True)
                    native(plan, job, stage)
    except BaseException as exc:
        if freq:
            delivery.training_failure(plan["jobs"][freq]["result_rel"], exc)
        record(path/"failure.json", dict(at=idx.timestamp(), error=repr(exc), traceback=traceback.format_exc()))
        raise


def launch(plan, controller, stage, freq="", physical="", index="", lock=None):
    batch = plan["batch"]
    attempt = uuid.uuid4().hex
    folder = control(batch)/"attempts"/attempt
    log = work(batch)/"logs"/f"{freq or 'data'}_{stage}_{attempt}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = rt.runtime_env(task_id="timee_"+batch)
    env.update(CUDA_VISIBLE_DEVICES=physical, MSTT_GPU_INDEX=index, MSTT_NUM_THREADS="4",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    fds = [controller.fileno()]
    if lock is not None:
        fds.append(lock.fileno())
        env["MSTT_LEASE"] = str(lock.fileno())
    cmd = [sys.executable, "-u", "-m", "MSTT.run_timee_forecast", "--batch", batch, "--worker", attempt]
    item = dict(attempt=attempt, frequency=freq, stage=stage, uuid=physical, index=index, started=idx.timestamp(),
                plan=identifier(plan), code=idx.head(), log=log.name, command=cmd,
                lock=str(rt.gpu_lock_dir()/(physical+".lock")) if physical else None)
    record(folder/"launch.json", item)
    with log.open("xb") as stream:
        proc = subprocess.Popen(cmd, cwd=dr.code_root(), env=env, pass_fds=tuple(fds),
                                stdout=stream, stderr=subprocess.STDOUT)
    record(folder/"pid.json", process(proc.pid))
    print("started", stage, freq, proc.pid, physical, log, flush=True)
    return proc, item


def complete(plan, child):
    proc, item = child
    code = proc.wait()
    folder = control(plan["batch"])/"attempts"/item["attempt"]
    record(folder/"exit.json", dict(exit=code, ended=idx.timestamp()))
    print("exit", item["stage"], item["frequency"], code, item["log"], flush=True)
    return code


def devices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else set(visible.split(","))
    candidates = [card for index, card in _smi("gpu=index,uuid")
                  if allowed is None or card in allowed or index in allowed]
    require(candidates and len(set(candidates)) == len(candidates), "no authorized physical GPU identities")
    return available({"config": {"resources": {"gpu_free_mib": 0}}}, candidates)


def dispatch(plan, controller):
    batch = plan["batch"]
    pending = {f: phase(plan, plan["jobs"][f]) for f in h1.FREQUENCIES}
    active, failed, done = {}, {}, []
    while pending or active:
        for f, child in list(active.items()):
            if child[0].poll() is None:
                continue
            del active[f]
            if complete(plan, child):
                failed[f] = child[1]["log"]
            elif child[1]["stage"] == "publish":
                done.append(f)
            else:
                pending[f] = "publish"
        for f, stage in list(pending.items()):
            if stage in ("publish", "finish_cpu"):
                active[f] = launch(plan, controller, stage, f)
                del pending[f]
        if pending:
            for card, gpu in devices().items():
                if not pending:
                    break
                if not gpu["idle"]:
                    continue
                require(str(rt.gpu_lock_dir()) == plan["lock_dir"], "shared GPU lock directory changed")
                lock = lease(rt.gpu_lock_dir()/(card+".lock"))
                if lock is None:
                    continue
                with lock:
                    f = next(iter(pending))
                    stage, job = pending[f], plan["jobs"][f]
                    require(f not in active and phase(plan, job) == stage, "reservation no longer ready")
                    gate(plan)
                    current = devices()[card]
                    if not current["idle"] or current["index"] != gpu["index"]:
                        continue
                    active[f] = launch(plan, controller, stage, f, card, current["index"], lock)
                    del pending[f]
        progress(batch, stage="dispatch", pending=pending, failed=failed, published=done,
                 active={f: dict(pid=c[0].pid, **c[1]) for f, c in active.items()})
        if pending or active:
            time.sleep(5)
    require(not failed and set(done) == set(h1.FREQUENCIES), f"worker failures: {failed}")


def run(batch):
    controller = lease(control(batch)/"controller.lock")
    require(controller is not None, "an existing controller or worker still holds the batch")
    with controller:
        plan = plan_for(batch, create=True)
        launch_id = uuid.uuid4().hex
        details = dict(host=plan["host"], code=idx.head(), command=sys.argv, started=idx.timestamp())
        record(control(batch)/"controllers"/(launch_id+".json"), details)
        with heartbeat(control(batch)/"controller.json", details):
            if not (control(batch)/"ready.json").exists():
                child = launch(plan, controller, "prepare")
                if complete(plan, child):
                    failure = control(batch)/"attempts"/child[1]["attempt"]/"failure.json"
                    error = read(failure)["error"] if failure.exists() else child[1]["log"]
                    for d in h1.DATASETS:
                        if not (work(batch)/"data_qc"/d/"qc.json").exists():
                            data_index(plan, d, failure=error)
                    raise RuntimeError(error)
                immutable(control(batch)/"ready.json", dict(sha256=sha(work(batch)/"verified.json")))
            gate(plan)
            dispatch(plan, controller)
            progress(batch, stage="accuracy")
            from MSTT.forecast_report import deliver
            try:
                receipt = deliver(plan, control(batch), work(batch), gate(plan))
            except Exception as exc:
                delivery.audit_failure(MODULE, exc, batch=batch)
                raise
            record(control(batch)/"complete.json", receipt)
            progress(batch, stage="complete", receipt=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--worker")
    args = parser.parse_args()
    batch = rt.validate_task_id(args.batch)
    os.environ["TRAFFICFLOW_BATCH_ID"] = batch
    # Only this process tree reads the verified remote data tree. Local control and GPU locks stay put.
    os.environ[dr.ENV_DATA_ROOT] = str(ar.cpu_root())
    location(batch)
    rt.begin_task("timee_"+batch)
    if args.worker:
        worker(plan_for(batch), rt.validate_task_id(args.worker))
    else:
        try:
            run(batch)
        except BaseException as exc:
            record(control(batch)/"failures"/(uuid.uuid4().hex+".json"),
                   dict(code=idx.head(), time=idx.timestamp(), error=repr(exc), traceback=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
