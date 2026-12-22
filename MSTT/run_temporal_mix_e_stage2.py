"""Prepare and schedule the twenty independent ST24 + PE8 trainings."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from data_root import code_root, data_root, new_run_id, output_root, resolve_role_path, tmp_root
from task_runtime import gpu_lock_dir, runtime_env, scheduler_dir, validate_task_id


OPS = "mstt_temporal_mix_e_stage2_single_frequency"
MODULE = "MSTT.run_temporal_mix_e_stage2"
ACTIVE = {"launching", "running"}
GIB = 1024 ** 3
GPU_PROBE_LIMIT = 6
WORKER_TOKEN = "MSTT_STAGE2_WORKER_TOKEN"
THREAD_VARIABLES = ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def file_digest(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def available_root(path, *, reserve):
    path = path.resolve()
    parent = next((item for item in (path, *path.parents) if item.is_dir()))
    if os.statvfs(parent).f_flag & os.ST_RDONLY or not os.access(parent, os.W_OK):
        raise ValueError(f"{path} requires a writable local filesystem; nearest directory {parent} is read only")
    if shutil.disk_usage(parent).free < reserve:
        raise OSError(f"{path} needs at least {reserve // GIB} GiB available")


def input_preflight(frequency):
    from MSTT.class_time_data import N_NODES, DATASETS, EVAL_SEEDS, RATE, dataset_identity, require
    from MSTT.config import task_spec
    from MSTT.data.dataset import input_scaler, target_scaler, validate_state_package
    from MSTT.data.graph import load_r_graph
    from MSTT.time_calendar import load_calendar
    from data_root import resolve_xuancheng_dataset, sampling_window_root

    spec = resolve_xuancheng_dataset(dataset_id=DATASETS[frequency])
    graph = resolve_role_path("xuancheng26/training_data_3s/graph/r_graph.npz", role="input", parameter="r_graph")
    nodes = graph.with_name("r_nodes.csv")
    calendar = load_calendar()
    first = None
    for seed in EVAL_SEEDS:
        windows = sampling_window_root(spec["sampling_root"], seed)
        package = validate_state_package(windows, num_nodes=N_NODES, n_his=12)
        if first is None:
            first = package
        for field in ("sample_counts", "state_normalization_sha256", "split_manifest_sha256"):
            require(package[field], first[field], f"{frequency} seed {seed} {field}")
        require(file_digest(Path(package["node_mapping"])), file_digest(Path(first["node_mapping"])),
                f"{frequency} seed {seed} node order file")
        selected_task = task_spec("AllSpC2All")
        input_scaler(windows, RATE, selected_task)
        target_scaler(windows, selected_task)
        for split, days in package["days"].items():
            if split == "train" and seed != 42:
                continue
            for day in days:
                if int(calendar[day]["arranged_rest"]) not in (0, 1):
                    raise ValueError(f"{frequency}/{split}/{day}: invalid arranged_rest")
                for name in ("all_sp_c.npz", "all.npz"):
                    path = windows / RATE / split / day / name
                    if not path.is_file() or path.stat().st_size == 0:
                        raise FileNotFoundError(path)
    train_windows = sampling_window_root(spec["sampling_root"], 42)
    _graph, graph_info = load_r_graph(graph, r_nodes_path=nodes, window_node_mapping=Path(first["node_mapping"]),
                                      expected_nodes=N_NODES, direction="bidirectional")
    identity = dataset_identity(frequency, graph, nodes, train_windows, graph_info)
    return {"identity": identity, "sampling_root": spec["sampling_root"]}


def bind_job(job, record, environment, ops):
    from MSTT.class_time_data import (
        CONFIG_PATH, INPUT_REL, binding_fields, config_identity, expected_values, is_binding_field, load_package, require,
    )
    from MSTT.config import load_config, validate_config
    from MSTT.train import resolve_output_root

    relative = INPUT_REL / job.get("package_key", job["key"]) / "manifest.json"
    from MSTT.class_time_data import FROZEN, package_root
    manifest, _, _, sha = load_package(package_root() / relative.parent.relative_to(INPUT_REL), frequency=job["frequency"],
                                       preprocess=job["preprocess"], k=job["k"], manifest_sha=record["manifest_sha256"])
    for field, value in environment["identity"].items():
        require(manifest[field], value, f"{job['key']} {field}")
    parent = None
    if "policy" in job:
        from MSTT.frozen_base import load_parent
        require(job["policy"], FROZEN, "transfer policy")
        parent, _ = load_parent(manifest)
    expected = expected_values(job["frequency"], job["preprocess"], job["k"], job.get("d_model", 96), parent=parent)
    require(expected["experiment_id"], job["experiment_id"], "registered experiment")
    config = {key: val for key, val in expected.items()
              if key != "forecast_horizon" and not is_binding_field(key)}
    config.update(binding_fields(manifest, sha))
    config.update(
        class_time_manifest_path=relative.as_posix(), reference_config_path=CONFIG_PATH,
        output_root="xuancheng26/training_results_3s/MSTT", device="cuda:0",
        sampling_root=environment["sampling_root"].resolve().relative_to(data_root()).as_posix(),
    )
    config["class_time_config_sha256"] = config_identity({**config, "forecast_horizon": 0})
    path = ops / "configs" / job["key"] / f"{config['class_time_config_sha256']}.json"
    if path.exists():
        require(read(path), config, f"{path} immutable config")
    else:
        write(path, config)
    resolved = load_config(path)
    validate_config(resolved)
    # A prepare-only invocation may run with the historical read-only output root.
    resolve_output_root(resolved)
    details = {}
    if resolved["d_model"] == 80:
        from MSTT.class_time_data import PHYSICAL, RATE, TASK
        from MSTT.class_time_runtime import d80_parameters
        from MSTT.trainer import TaskRun

        cpu = dict(resolved, device="cpu", run_id=job["run_id"], physical_definition_version=PHYSICAL)
        run = TaskRun(cpu, task=TASK, rate=RATE, output_root=ops, splits=())
        details["model"] = d80_parameters(run.config, run.build_model())
    return {
        **details,
        "config": str(path), "config_file_sha256": file_digest(path),
        "config_sha256": config["class_time_config_sha256"], "manifest_sha256": sha,
        "label_sha256": manifest["ids_sha256"], "label_array_sha256": manifest["ids_array_sha256"],
        "source": manifest["source"], "identity": environment["identity"],
        **({"class_time_parent": parent} if parent else {}),
    }


def require_run(job, directory):
    from MSTT.class_time_data import PHYSICAL, RATE, TASK, require, validate_binding_config

    config = read(directory / "resolved_config.json")
    if not isinstance(config, dict):
        raise ValueError(f"{directory}: missing resolved configuration")
    validate_binding_config(config, portable=True)
    plan = job["binding"]
    require(config.get("class_time_parent"), plan.get("class_time_parent"), "parent binding")
    expected = {key: job[key] for key in ("dataset_id", "experiment_id", "model_seed", "train_sampling_seed")}
    expected.update({
        "task": TASK, "penetration": RATE, "physical_definition_version": PHYSICAL, "run_id": directory.name,
        "class_time_frequency": job["frequency"], "class_time_preprocess": job["preprocess"],
        "class_time_class_count": job["k"], "class_time_config_sha256": plan["config_sha256"],
        "class_time_manifest_sha256": plan["manifest_sha256"], "class_time_ids_sha256": plan["label_sha256"],
        "class_time_ids_array_sha256": plan["label_array_sha256"],
        "class_time_source_run_id": plan["source"]["run_id"],
        "class_time_source_checkpoint_sha256": plan["source"]["checkpoint_sha256"],
        "class_time_source_nid_sha256": plan["source"]["nid_sha256"],
        "calendar_sha256": plan["identity"]["calendar_sha256"], "schedule_sha256": plan["identity"]["schedule_sha256"],
    })
    for field, value in expected.items():
        require(config.get(field), value, f"{directory} {field}")
    return config


def canonical_result(job, root, run_id=None):
    from MSTT.class_time_data import canonical_parent
    from MSTT.run_contract import assess_run

    from data_root import resolve_training, training_candidates
    parent = canonical_parent(root, job)
    if run_id:
        path = resolve_training(parent / validate_task_id(run_id), job.get("result_rel"))
        if not path.exists():
            return None
        require_run(job, path)
        verdict = assess_run(path, run_id=run_id, epochs=100)
        if verdict["phase"] != "complete":
            raise ValueError(f"official run {path} has phase {verdict['phase']}: {verdict['reason']}")
        return path
    matches = []
    for candidate in training_candidates(parent/"probe"):
        for path in sorted(candidate.parent.glob("*")):
            if not path.is_dir() or path.name.startswith("."):
                continue
            try:
                require_run(job, path)
            except (ValueError, TypeError, KeyError, OSError):
                continue
            if assess_run(path, run_id=path.name, epochs=100)["phase"] == "complete":
                matches.append(path)
    if len(matches) > 1:
        raise ValueError(f"multiple complete runs for {job['key']}: {[path.name for path in matches]}; pass --adopt KEY=RUN_ID")
    return matches[0] if matches else None


def locations(job):
    from MSTT.class_time_data import PHYSICAL, RATE, TASK
    from MSTT.config import load_config
    from MSTT.train import mstt_locations, resolve_output_root
    from reimplementation.common.data.sampling_seeds import configure_sampling

    config = configure_sampling(load_config(Path(job["binding"]["config"])), model_name="MSTT")
    config.update(run_id=job["run_id"], physical_definition_version=PHYSICAL)
    if job.get("result_rel"):
        config["result_rel"] = job["result_rel"]
    places = mstt_locations(config, TASK, RATE, resolve_output_root(config))
    job["result_rel"] = str(places["result_rel"])
    return places


def plan_action(job):
    from MSTT.class_time_runtime import assert_checkpoint
    from MSTT.class_time_data import RATE, TASK, verify_binding
    from MSTT.run_contract import _torch_load, assess_run

    places = locations(job)
    path = Path(places["temp_run"])
    verdict = assess_run(path, run_id=job["run_id"], epochs=100)
    phase = verdict["phase"]
    fixed_run = job.get("d_model") in (80, 112) or "policy" in job
    if fixed_run and phase in ("absent", "fresh") and (
        job.get("checkpoint") or job.get("phase") in ("finish", "finalize", "resume", "publish")
    ):
        raise ValueError("committed training progress disappeared, refusing to restart from scratch")
    if (path / "resolved_config.json").is_file():
        disk = require_run(job, path)
        manifest, labels, _ = verify_binding(disk, TASK, RATE)
        if phase == "resume":
            assert_checkpoint(_torch_load(path / "last_checkpoint.pt"), disk, labels, manifest)
    job["epoch"] = verdict.get("last_epoch")
    job["checkpoint"] = verdict.get("checkpoint_id")
    if phase == "blocked":
        # A worker which died before committing weights can start a fresh run ID.
        weights = ("last_checkpoint.pt", "best_checkpoint.pt", "best_by_loss_checkpoint.pt", "training_finished.json")
        if not fixed_run and not any((path / name).exists() for name in weights):
            job.setdefault("abandoned_run_ids", []).append(job["run_id"])
            job["run_id"] = new_run_id("MSTT", job["dataset_id"])
            job.pop("result_rel", None)
            return "fresh", Path(locations(job)["temp_run"])
        raise ValueError(verdict["reason"])
    if phase in {"finish", "complete"}:
        return ("finish" if verdict.get("needs_model") else "publish"), path
    if phase == "resume":
        return ("finalize" if verdict["next_epoch"] == 100 else "resume"), path
    return "fresh", path


def selectors(card_list, whitelist):
    tokens = os.environ.get("CUDA_VISIBLE_DEVICES")
    filters = [] if tokens is None else [tokens]
    if whitelist is not None:
        filters.append(whitelist)
    seen = set(card_list)
    for value in filters:
        selected = set()
        for token in filter(None, (piece.strip() for piece in value.split(","))):
            if token == "-1":
                break
            matches = {index for index, card in card_list.items()
                       if str(index) == token or (token.startswith("GPU-") and card["uuid"].startswith(token))}
            if len(matches) != 1:
                raise ValueError(f"GPU selector {token!r} resolves to {sorted(matches)}")
            selected.update(matches)
        seen &= selected
    return sorted(seen)


def has_gpu_room(card):
    from MSTT.queue_logic import gpu_has_room

    used = int(card["memory_used"].split()[0])
    total = int(card["memory_total"].split()[0])
    return not card["pids"] and gpu_has_room(total - used)


def attempt_path(ops, job, suffix):
    return ops / "logs" / job["key"] / job["run_id"] / f"attempt_{job['attempt']:04d}.{suffix}"


def live_worker(ops, job):
    from MSTT.run_time_decomposition import start_ticks

    if not job.get("run_id") or not job.get("attempt"):
        return None
    receipt = read(attempt_path(ops, job, "worker.json"), {})
    pid = receipt.get("pid")
    ticks = receipt.get("start_ticks")
    if not pid or ticks is None or ticks != start_ticks(pid):
        return None
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return None
    if receipt.get("token") != job["token"] or receipt.get("run_id") != job["run_id"] or receipt.get("gpu") != job["gpu_uuid"]:
        return None
    expected = [[os.fsencode(part) for part in cmd] for cmd in (job["worker_command"], job["launch_command"])]
    if argv not in expected or os.fsencode(f"{WORKER_TOKEN}={job['token']}") not in env:
        return None
    if os.fsencode(f"CUDA_VISIBLE_DEVICES={job['gpu_uuid'] or ''}") not in env or ticks != start_ticks(pid):
        return None
    return pid


def worker(recipe_path):
    """Write a durable PID receipt before exec; retain both inherited flocks."""
    from MSTT.run_time_decomposition import start_ticks

    recipe = read(recipe_path)
    if os.environ[WORKER_TOKEN] != recipe["token"]:
        raise ValueError("Stage 2 worker token differs from the scheduler recipe")
    if file_digest(Path(recipe["config"])) != recipe["config_file_sha256"]:
        raise ValueError("Stage 2 runtime config changed between plan and launch")
    receipt = {"pid": os.getpid(), "start_ticks": start_ticks(os.getpid()), "run_id": recipe["run_id"],
               "gpu": recipe["gpu_uuid"], "token": recipe["token"]}
    write(recipe_path.with_suffix(".worker.json"), receipt)
    command = recipe["worker_command"]
    os.execvpe(command[0], command, os.environ)


def launch(ops, jobs, job, action, path, job_handle, gpu_handle, card, threads, *, module=MODULE, controller=None):
    from MSTT.class_time_data import RATE, TASK
    from MSTT.queue_logic import open_attempt

    open_attempt(job)
    recipe = attempt_path(ops, job, "json")
    log = attempt_path(ops, job, "log")
    gpu, uuid_value = card if card else (None, None)
    if action in {"finish", "publish"}:
        cmd = [sys.executable, "-m", "MSTT.finish_run", "--run-dir", str(path), "--device", "cuda:0" if card else "cpu"]
    else:
        cmd = [sys.executable, "-m", "MSTT.train", "--config", job["binding"]["config"],
               "--task", TASK, "--penetration", RATE, "--run-id", job["run_id"], "--result-rel", job["result_rel"]]
        if action in {"resume", "finalize"}:
            cmd.extend(("--resume", str(path / "last_checkpoint.pt")))
    wrapper = [sys.executable, "-m", module, "--worker", str(recipe)]
    job.update(token=uuid.uuid4().hex, pid=None, gpu=gpu, gpu_uuid=uuid_value, log=str(log), phase=action,
               temp_run=str(path), worker_command=cmd, launch_command=wrapper)
    write(recipe, {**job, "config": job["binding"]["config"], "config_file_sha256": job["binding"]["config_file_sha256"]})
    save_state(ops, jobs)
    env = runtime_env(task_id=job["run_id"])
    env.setdefault("TRAFFICFLOW_BATCH_ID", OPS)
    env.update(dict.fromkeys(THREAD_VARIABLES, str(threads)))
    env.update({WORKER_TOKEN: job["token"], "CUDA_VISIBLE_DEVICES": uuid_value or "", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    inherit = [handle.fileno() for handle in (job_handle, gpu_handle, controller) if handle is not None]
    with log.open("a", encoding="utf-8") as stdout:
        child = subprocess.Popen(wrapper, cwd=code_root(), env=env, stdout=stdout,
                                 stderr=subprocess.STDOUT, pass_fds=inherit, start_new_session=True)
    job.update(pid=child.pid, status="running")
    save_state(ops, jobs)
    return child


def failure(job, reason, *, code=None):
    from MSTT.queue_logic import MAX_ATTEMPTS

    job["failure_count"] = job.get("failure_count", 0) + 1
    job.update(status="failed" if job["failure_count"] >= MAX_ATTEMPTS else "queued",
               reason=reason, exit_code=code, pid=None)
    job.setdefault("failures", []).append({"attempt": job["attempt"], "run_id": job["run_id"], "stage": job["phase"],
                                           "reason": reason, "checkpoint": job.get("checkpoint"), "log": job.get("log"),
                                           "exit_code": code})


def save_state(ops, jobs, **extra):
    write(ops / "state.json", {"jobs": jobs})
    view = []
    for job in jobs:
        row = {key: val for key, val in job.items() if key not in ("token", "worker_command", "launch_command")}
        if job["status"] in ACTIVE and job.get("temp_run"):
            history = read(Path(job["temp_run"]) / "training_history.json", [])
            if history:
                row["epoch"] = history[-1]["epoch"]
                if row["epoch"] == 99:
                    row["phase"] = "final_evaluation_or_publish"
        view.append(row)
    write(ops / "status.json", {"jobs": view, **extra})


def reap(ops, job, processes):
    current = processes.get(job["key"])
    if current is not None and current.poll() is None:
        return
    try:
        handle = lock(ops / "job_locks" / f"{job['key']}.lock")
    except BlockingIOError:
        job["pid"] = live_worker(ops, job)
        job["status"] = "running" if job["pid"] is not None else "launching"
        job["reason"] = "adopted worker" if job["pid"] else "waiting for inherited worker lock and receipt"
        return
    with handle:
        processes.pop(job["key"], None)
        code = current.returncode if current else None
        try:
            published = canonical_result(job, output_root(), job["run_id"])
            if published:
                from experiment_delivery import register_training
                register_training(published, batch=os.environ.get("TRAFFICFLOW_BATCH_ID", OPS))
                job.update(status="completed", reason="canonical run accepted", official_run=str(published), pid=None, exit_code=code)
                return
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            job.update(status="blocked", reason=str(exc), pid=None, exit_code=code)
            return
        except OSError as exc:
            failure(job, f"published result could not be read: {exc}", code=code)
            return
        details = read(Path(job["temp_run"]) / "run_metadata.json", {})
        reason = details.get("reason") or "worker exited before canonical publication"
        failure(job, reason, code=code)


def resource_room(jobs, threads, maximum):
    from MSTT.queue_logic import tightest_remaining, unrealized_reserve
    from MSTT.run_time_decomposition import MAPPED_RESERVE, cgroup_ancestors, mem_available, rss_bytes

    active = [job for job in jobs if job["status"] in ACTIVE]
    host, constraint = tightest_remaining(mem_available(), cgroup_ancestors())
    reserved = sum(unrealized_reserve(job["status"], MAPPED_RESERVE, rss_bytes(job.get("pid") or 0)) for job in active)
    cpus = len(os.sched_getaffinity(0))
    cpu_slots = min(cpus, max(threads, int(cpus - os.getloadavg()[0]) + len(active) * threads)) // threads
    free_slots = min(maximum, cpu_slots) - len(active)
    return free_slots > 0 and host - reserved >= MAPPED_RESERVE + 4 * GIB, {
        "cpu_affinity": cpus, "active_workers": len(active), "max_active": maximum,
        "ram_remaining": host, "ram_reserved": reserved, "memory_constraint": constraint,
    }


def dispatch(args, ops, jobs, stopping, *, select_cards=None, module=MODULE, controller=None):
    from MSTT.run_temporal_mix_e_adaptive0 import query_gpus
    from MSTT.queue_logic import gpu_has_room

    processes = {}
    probe_failures = 0
    limit_payload = {}
    selected_jobs = set(args.job or [job["key"] for job in jobs])
    dual = getattr(args, "dual", False)
    if dual:
        from analysis.mstt_temporal_mix_e_rep_audit.resources import admission
        from analysis.mstt_temporal_mix_e_rep_audit.sources import archive_one

    def usable(card):
        if dual:
            return has_gpu_room(card) and int(card["memory_used"].split()[0]) < 1024
        return not card["pids"] if select_cards else has_gpu_room(card)

    while True:
        for job in jobs:
            if job["status"] in ACTIVE:
                reap(ops, job, processes)
                if dual and job["status"] == "completed":
                    archive_one(ops, job)
                elif dual and job["status"] in ACTIVE:
                    files = [Path(job["log"]), Path(job["temp_run"]) / "training_history.json"]
                    latest = max((p.stat().st_mtime for p in files if p.exists()), default=0)
                    job["heartbeat"] = dict(last_write=latest, stale=time.time()-latest > 3600)
        paused = stopping[0] or (ops / "STOP").exists()
        pending = [job for job in jobs if job["status"] == "queued" and job["key"] in selected_jobs]
        active = any(job["status"] in ACTIVE for job in jobs)
        if not active and (not pending or paused or probe_failures >= GPU_PROBE_LIMIT):
            save_state(ops, jobs, paused=paused, gpu_probe_failures=probe_failures, resources=limit_payload)
            return
        if paused or not pending:
            save_state(ops, jobs, paused=paused, resources=limit_payload)
            time.sleep(args.poll_seconds)
            continue
        try:
            caps = read(ops / "max_active.json", {})
            maximum = args.max_active if select_cards else caps.get("max_active", args.max_active)
            if type(maximum) is not int or maximum < 1:
                raise ValueError("max_active.json requires a positive integer max_active")
            control_reason = None
        except (ValueError, AttributeError) as exc:
            maximum, control_reason = args.max_active, str(exc)
        cards = allowed = None
        probe_error = None
        resource_wait = None
        for job in pending:
            if stopping[0] or (ops / "STOP").exists():
                break
            room, limit_payload = resource_room(jobs, args.train_threads, maximum)
            if dual:
                running = limit_payload["active_workers"]
                room &= running < admission(ops, "train", args.train_threads, running, maximum)
            if not room:
                resource_wait = "waiting for CPU/RAM capacity"
                break
            with ExitStack() as locks:
                try:
                    job_handle = locks.enter_context(lock(ops / "job_locks" / f"{job['key']}.lock"))
                except BlockingIOError:
                    job["reason"] = "waiting for this job's inherited process lock"
                    continue
                try:
                    if job["run_id"] is None:
                        job["run_id"] = new_run_id("MSTT", job["dataset_id"])
                    action, path = plan_action(job)
                except (ValueError, RuntimeError, TypeError, KeyError, AttributeError) as exc:
                    job.update(status="blocked", reason=str(exc))
                    continue
                except OSError as exc:
                    job.update(phase="preflight")
                    failure(job, str(exc))
                    continue
                card = gpu_handle = None
                if action != "publish":
                    try:
                        if cards is None and probe_error is None:
                            cards = query_gpus(timeout=15)
                            allowed = (select_cards or selectors)(cards, args.gpus)
                        if probe_error is not None:
                            continue
                        if not allowed:
                            raise ValueError("CUDA_VISIBLE_DEVICES and --gpus leave no allowed GPU")
                        if (dual or not select_cards) and not any(gpu_has_room(int(cards[index]["memory_total"].split()[0])) for index in allowed):
                            raise ValueError("no allowed GPU has the total memory required for one E-width worker")
                        for index in allowed:
                            first = cards[index]
                            if not usable(first):
                                continue
                            try:
                                gpu_handle = lock(gpu_lock_dir() / f"{first['uuid']}.lock")
                            except BlockingIOError:
                                continue
                            with ExitStack() as candidate:
                                candidate.enter_context(gpu_handle)
                                latest = query_gpus(timeout=15).get(index)
                                if latest is None or latest["uuid"] != first["uuid"] or not usable(latest):
                                    continue
                                locks.enter_context(candidate.pop_all())
                                card = (index, first["uuid"])
                                break
                    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                        probe_error = str(exc)
                        continue
                    if card is None:
                        job["reason"] = "waiting for an allowed empty GPU and its UUID lock"
                        continue
                try:
                    if stopping[0] or (ops / "STOP").exists():
                        break
                    processes[job["key"]] = launch(ops, jobs, job, action, path, job_handle, gpu_handle, card,
                                                   args.train_threads, module=module, controller=controller)
                    job["reason"] = "worker started"
                except OSError as exc:
                    failure(job, f"worker launch failed: {exc}")
                # Only close the parent's descriptor copies. LOCK_UN would unlock the child.
        probe_failures = probe_failures + 1 if probe_error else 0
        if probe_failures >= GPU_PROBE_LIMIT:
            for job in jobs:
                if job["status"] == "queued" and job["key"] in selected_jobs:
                    job.update(status="blocked", reason=f"GPU probe failed {probe_failures} consecutive times: {probe_error}")
        save_state(ops, jobs, gpu_probe_failures=probe_failures, gpu_probe_error=probe_error,
                   resources=limit_payload, resource_wait=resource_wait, control_warning=control_reason)
        time.sleep(args.poll_seconds)


def prepare_plan(args, ops, state):
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.single_frequency_stage2 import prepare_from_args

    try:
        records = prepare_from_args(args)
    except Exception as exc:
        records = {job["key"]: {"status": "blocked", "reason": str(exc)} for job in state}
    environments = {}
    for job in state:
        record = records[job["key"]]
        if job["status"] in ACTIVE:
            continue
        try:
            if record["status"] != "ready":
                raise ValueError(record["reason"])
            frequency = job["frequency"]
            if frequency not in environments:
                try:
                    environments[frequency] = input_preflight(frequency)
                except Exception as exc:
                    environments[frequency] = str(exc)
            environment = environments[frequency]
            if isinstance(environment, str):
                raise ValueError(environment)
            binding = bind_job(job, record, environment, ops)
            if job.get("binding") and job["binding"] != binding:
                raise ValueError(f"{job['key']}: immutable job binding changed; preserve the original run and plan")
            job["binding"] = binding
            job["ready"] = True
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            job.update(status="blocked", reason=str(exc), ready=False)
            continue
        if job["status"] == "completed" or (job.get("failure_count", 0) and job["status"] in {"blocked", "failed"}):
            continue
        job.update(status="queued", reason="class package and data verified")
    write(ops / "plan.json", {"jobs": [{key: job.get(key) for key in (
        "key", "frequency", "preprocess", "k", "dataset_id", "experiment_id", "model_seed", "train_sampling_seed", "binding",
    )} for job in state]})
    save_state(ops, state)


def parser():
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.single_frequency_stage2 import add_prepare_arguments

    arg = argparse.ArgumentParser(description=__doc__)
    add_prepare_arguments(arg, required=False)
    arg.add_argument("--status", action="store_true")
    arg.add_argument("--prepare-only", action="store_true")
    arg.add_argument("--gpus", help="comma-separated physical indices or UUIDs")
    arg.add_argument("--max-active", type=int, default=1024)
    arg.add_argument("--train-threads", type=int, default=4)
    arg.add_argument("--poll-seconds", type=float, default=15)
    arg.add_argument("--retry-failed", action="store_true")
    arg.add_argument("--job", action="append", metavar="FREQUENCY/PREPROCESS/k_K")
    arg.add_argument("--adopt", action="append", default=[], metavar="KEY=RUN_ID")
    return arg


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    if len(args_list) == 2 and args_list[0] == "--worker":
        worker(Path(args_list[1]))
        return 1
    args = parser().parse_args(args_list)
    ops = scheduler_dir(OPS)
    if args.status:
        status = read(ops / "status.json")
        if status is None:
            from MSTT.class_time_data import jobs as matrix

            status = {"jobs": [{**job, "status": "missing"} for job in matrix()]}
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0
    if min(args.poll_seconds, args.max_active, args.train_threads, args.operator_threads, args.prepare_workers) <= 0:
        raise SystemExit("poll interval, max active and train threads must be positive")
    args.train_threads = min(args.train_threads, len(os.sched_getaffinity(0)))
    os.environ.update(dict.fromkeys(THREAD_VARIABLES, str(min(args.operator_threads, len(os.sched_getaffinity(0))))))
    from MSTT.class_time_data import jobs as matrix
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import report_root
    from MSTT.class_time_data import AUDIT_ID

    args.audit_report = args.audit_report or report_root(AUDIT_ID)
    if args.source_archive_root is None or args.audit_cache is None:
        raise SystemExit("pass --source-archive-root and --audit-cache with the verified audit locations")
    specs = matrix()
    keys = {job["key"] for job in specs}
    if set(args.job or []) - keys:
        raise SystemExit(f"unknown job keys: {sorted(set(args.job) - keys)}")
    adopt = dict(value.split("=", 1) for value in args.adopt)
    if set(adopt) - keys:
        raise SystemExit(f"unknown adoption keys: {sorted(set(adopt) - keys)}")
    try:
        supervisor = lock(ops / "scheduler.lock")
    except BlockingIOError:
        raise SystemExit(f"another Stage 2 scheduler owns {ops}")
    with supervisor:
        old = {job["key"]: job for job in read(ops / "state.json", {"jobs": []})["jobs"]}
        state = [{**old.get(spec["key"], {"status": "queued", "run_id": None}), **spec} for spec in specs]
        prepare_plan(args, ops, state)
        if args.prepare_only:
            return 0 if all(job.get("ready") or job["status"] in ACTIVE for job in state) else 1
        try:
            remaining = sum(job["status"] != "completed" for job in state)
            available_root(output_root(), reserve=max(4, remaining * 6) * GIB)
            available_root(tmp_root(), reserve=24 * GIB)
        except (OSError, ValueError) as exc:
            for job in state:
                if job["status"] == "queued":
                    job.update(status="blocked", reason=str(exc))
            save_state(ops, state)
            print(exc, file=sys.stderr)
            return 1
        for job in state:
            if job["status"] in ACTIVE or not job.get("ready"):
                continue
            try:
                requested = adopt.get(job["key"])
                if requested and job.get("run_id") not in (None, requested):
                    raise ValueError("explicit adoption conflicts with the persisted run ID")
                path = canonical_result(job, output_root(), requested or job.get("run_id"))
                if requested and path is None:
                    raise ValueError(f"explicitly adopted run is absent: {requested}")
                if path is not None:
                    from experiment_delivery import register_training
                    register_training(path, batch=os.environ.get("TRAFFICFLOW_BATCH_ID", OPS))
                    job.update(run_id=path.name, result_rel=str(path.relative_to(output_root())), status="completed", official_run=str(path), reason="canonical run accepted")
                elif job["status"] == "completed":
                    job.update(status="blocked", reason="previously accepted canonical run is absent")
                elif args.retry_failed and job["status"] in {"failed", "blocked"} and job["key"] in (args.job or keys):
                    job.update(status="queued", failure_count=0, reason="operator requested retry")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                job.update(status="blocked", reason=str(exc))
        save_state(ops, state)
        stopping = [False]

        def stop_dispatch(_signum, _frame):
            stopping[0] = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop_dispatch)
        dispatch(args, ops, state, stopping)
        for job in state:
            if job["status"] != "completed":
                print(f"{job['key']} {job['status']} {job.get('reason', '')}", file=sys.stderr)
        finished = sum(job["status"] == "completed" for job in state)
        print(f"canonical Stage 2 completion {finished}/20", flush=True)
        return 0 if finished == 20 else 1


if __name__ == "__main__":
    raise SystemExit(main())
