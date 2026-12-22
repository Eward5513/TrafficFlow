"""Foreground queue for the four Temporal Mix E leave-one-class-out runs only."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_root import (
    PHYSICAL_DEFINITION_VERSION, SAMPLING_SEEDS, assert_not_code_root_output, code_root,
    new_run_id, output_root, runtime_roots, sampling_window_root, tmp_root,
)
from task_runtime import runtime_env, scheduler_dir, validate_task_id
from MSTT import queue_logic
from MSTT.run_time_decomposition import (
    GpuLease, cgroup_ancestors, cmdline, cpu_sample, mem_available, now, pressure_full,
    query_gpus, rss_bytes, start_ticks, write_json,
)
from MSTT.utils.threads import MAX_THREADS, THREAD_ENV_KEYS, apply_thread_cap

EXPERIMENT = "timee_road4_loo_ffn_softmix_v1"
CONFIG = PROJECT / "MSTT/configs/road_class_experts/timee_loo_ffn_softmix.json"
FREQUENCIES = ("30min", "1h", "2h", "day")
TASK = "AllSpC2All"
RATE = "p5_p15"
GIB = 1024 ** 3
# Admission estimates, not measurements. Budget for three retained FFN/head paths.
GPU_MIB = 14 * 1024
HOST_BYTES = 16 * GIB
RESULT_BYTES = 11 * GIB  # includes v2 snapshots, batch reductions and manifest


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preflight(dataset, run_id, result_rel=None):
    from MSTT.config import load_config, overlay_args, task_spec, validate_config
    from MSTT.data.dataset import input_scaler, target_scaler, validate_state_package
    from MSTT.data.graph import load_r_graph
    from MSTT.data.road_flow_classes import default_class_path, resolve_softmix_classes
    from MSTT.run_contract import sha256_file
    from MSTT.time_calendar import calendar_sha256, load_calendar
    from MSTT.train import mstt_locations, resolve_output_root
    from reimplementation.common.data.state_windows import all_sp_c_normalization_file

    config = overlay_args(load_config(CONFIG), argparse.Namespace(dataset_id=dataset))
    config["run_id"] = validate_task_id(run_id)
    if result_rel:
        config["result_rel"] = result_rel
    require(config["experiment_id"] == EXPERIMENT and config["road_class_ffn_fusion"] == "loo_softmax_v1"
            and config["physical_definition_version"] == PHYSICAL_DEFINITION_VERSION
            and RATE in config["observation_keys"] and config.get("schedule_sha256")
            and config["epochs"] == 100 and config["train_sampling_seed"] == config["model_seed"] == 42
            and config["softmix_record_version"] == 2 and config["batch_size"] == 16
            and config["eval_batch_size"] == 32 and tuple(config["evaluation_sampling_seeds"]) == SAMPLING_SEEDS
            and config["monitor_enabled"] and config["chunked_eval"] and config["window_storage"] == "mapped",
            f"wrong training protocol or missing schedule for {dataset}")
    try:
        table = resolve_softmix_classes(config)
    except Exception as exc:
        raise RuntimeError(
            f"verify {default_class_path()} and its manifest, shared/inflow_statistics/"
            "daily_hourly_inflow_stats_v1.npz and manifest, shared split and r_graph.npz. "
            "Generation requires separate authorization (python -m MSTT.data.inflow_statistics, "
            "then python -m MSTT.data.road_flow_classes)."
        ) from exc
    validate_config(config)
    places = mstt_locations(config, TASK, RATE, resolve_output_root(config))
    require(not places["smoke"], "smoke settings are forbidden")
    task = task_spec(TASK)
    calendar = load_calendar()
    base = Path(config["data_root"])
    package = validate_state_package(base, num_nodes=1406, n_his=12)
    _, graph = load_r_graph(Path(config["graph_path"]), r_nodes_path=Path(config["r_nodes"]),
                            window_node_mapping=Path(package["node_mapping"]), expected_nodes=1406,
                            direction=config["spatial_direction"])
    require(table["road_ids"] == graph["node_ids"], f"{dataset} graph order changed")
    days = package["days"]
    identity = config["road_class_identity"]
    require(days["train"] == identity["train_dates"] and all(
        sorted(days[s]) == identity[s + "_dates_excluded"] for s in ("validation", "test")
    ), f"{dataset} window split differs from the class source")
    input_scaler(base, RATE, task)
    target_scaler(base, task)
    hashes = {name: sha256_file(base / name) for name in
              ("node_mapping.csv", "state_normalization.json", "split_manifest.json")}
    samples = 0
    for seed in SAMPLING_SEEDS:
        root = sampling_window_root(Path(config["sampling_root"]), seed)
        for name, digest in hashes.items():
            require(sha256_file(root / name) == digest, f"metadata mismatch at {root / name}")
        for split in (("train", "validation", "test") if seed == 42 else ("validation", "test")):
            samples += package["sample_counts"][split]
            for day in days[split]:
                require(int(calendar[day]["arranged_rest"]) in (0, 1), f"invalid calendar {day}")
                for kind in (task.input_type, task.target_type):
                    path = root / RATE / split / day / f"{kind}.npz"
                    require(path.is_file() and path.stat().st_size > 0, f"missing window {path}")
    sources = dict(**hashes, graph=graph["graph_sha256"], calendar=calendar_sha256(),
                   input_scaler=sha256_file(all_sp_c_normalization_file(base)),
                   schedule=config["schedule_sha256"], classes=identity)
    return config, dict(dataset=dataset, run_id=run_id, sources=sources,
                        mapped_bytes=samples * 1406 * (12 * 6 + 4) * 2 * 4,
                        **{k: str(places[k]) for k in ("temp_run", "official_run", "result_rel")})


def visible_uuids():
    """Resolve even numeric CUDA masks in driver order without creating training contexts."""
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    status = driver.cuInit(0)
    if status == 100:  # CUDA_ERROR_NO_DEVICE
        return set()
    require(status == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0,
            f"CUDA device enumeration failed (cuInit={status})")
    result = set()
    for i in range(count.value):
        device = ctypes.c_int()
        value = ctypes.create_string_buffer(16)
        require(driver.cuDeviceGet(ctypes.byref(device), i) == 0
                and driver.cuDeviceGetUuid(value, device) == 0, "cannot resolve CUDA visibility")
        result.add("GPU-" + str(uuid.UUID(bytes=value.raw)))
    return result


def idle(card, visible):
    return (card["uuid"] in visible and not card["pids"]
            and card["compute_mode"].lower() in {"default", "exclusive_process"}
            and card["util"] is not None and card["util"] <= 5
            and card["memory_used"] is not None and card["memory_used"] < 1024
            and card["memory_free"] is not None
            and queue_logic.gpu_has_room(card["memory_free"], job_mib=GPU_MIB))


def lease_card(visible):
    candidates = [(index, card) for index, card in sorted(query_gpus(check_compute_mode=True).items())
                  if idle(card, visible)] if visible else []
    for index, card in candidates:
        lease = GpuLease(card["uuid"])
        if not lease.acquire(dict(queue=EXPERIMENT, pid=os.getpid(), time=now())):
            continue
        try:
            fresh = query_gpus(check_compute_mode=True).get(index)
            if fresh and fresh["uuid"] == card["uuid"] and idle(fresh, visible):
                return lease, len(candidates)
        except BaseException:
            lease.release()
            raise
        lease.release()
    return None, 0


def resources(active):
    affinity = sorted(os.sched_getaffinity(0))
    quota = len(affinity)
    root = Path("/sys/fs/cgroup")
    node = root / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    while node.is_relative_to(root):
        if (node / "cpu.max").is_file():
            limit, period = (node / "cpu.max").read_text().split()
            if limit != "max":
                quota = min(quota, max(1, int(limit) // int(period)))
        node = node.parent
    used = {cpu for job in active for cpu in job["cpus"]}
    sample = cpu_sample([os.getpid(), *(j["pid"] for j in active)])
    idle_cores = int(sample["ncpu"] - sample["host_busy"] + sample["own_busy"])
    room = max(0, min(quota, idle_cores) - len(used))
    available, constraint = queue_logic.tightest_remaining(mem_available(), cgroup_ancestors())
    reserved = sum(queue_logic.unrealized_reserve("running", HOST_BYTES, rss_bytes(j["pid"])) for j in active)
    pressure = pressure_full()
    return dict(cpus=[c for c in affinity if c not in used][:room], quota=quota,
                memory_constraint=constraint, headroom=available - reserved - max(4 * GIB, available // 10),
                pressure=pressure, tmp_free=shutil.disk_usage(tmp_root()).free,
                output_free=shutil.disk_usage(output_root()).free)


def admission(job, active, resource):
    from MSTT.data.mapped_windows import DISK_MARGIN

    if not resource["cpus"]:
        return "waiting for CPU"
    if resource["pressure"] > 20 or not queue_logic.admit(resource["headroom"], HOST_BYTES):
        return "waiting for memory"
    output = RESULT_BYTES * (1 + len(active))
    scratch = sum(j["spec"]["mapped_bytes"] + RESULT_BYTES for j in [*active, job] if j["needs_gpu"])
    if scratch:
        scratch += DISK_MARGIN
    if output_root().stat().st_dev == tmp_root().stat().st_dev:
        scratch += output
    if resource["tmp_free"] < scratch or resource["output_free"] < output:
        return "waiting for scratch or output space"
    return None


def assess(job, config):
    """Only trust stopped workers. An existing directory never authorizes a fresh fit."""
    from MSTT import run_contract as contract
    from MSTT.trainer import check_softmix_files

    spec = job["spec"]
    temp, final = Path(spec["temp_run"]), Path(spec["official_run"])
    verdicts = {key: contract.assess_run(path, run_id=spec["run_id"], epochs=100)
                for key, path in (("temp", temp), ("official", final))}
    job["evidence"] = verdicts
    require(not (temp.exists() and final.exists()), f"both result trees exist, inspect {temp} and {final}")
    if not temp.exists() and not final.exists():
        require(job["attempt"] == 0, f"missing results after previous dispatch of {spec['run_id']}")
        return "fresh", True
    published = final.exists()
    path = final if published else temp
    verdict = verdicts["official" if published else "temp"]
    phase = verdict["phase"]
    require(phase in {"complete", "finish", "resume"}, f"{path}: {verdict}")
    require(not published or phase != "resume", f"cannot train into published tree {path}")
    require(job["status"] != "published" or (published and phase == "complete"),
            f"previously accepted result changed: {path}")
    saved = read(path / "resolved_config.json")
    require(saved["task"] == TASK and saved["penetration"] == RATE
            and saved["calendar_sha256"] == spec["sources"]["calendar"]
            and saved["result_write_mode"] == "staging", f"wrong run or calendar at {path}")
    names = [contract.BEST, contract.LOSS]
    if phase == "resume":
        require(0 < verdict["next_epoch"] <= 100 and verdict["last_epoch"] < 100, "invalid last epoch")
        names = [contract.LAST]
        for winner, pending in zip((contract.BEST, contract.LOSS), contract.PENDING):
            require((path / winner).is_file() or (path / pending).is_file(), f"missing winner {winner}")
            names.extend(name for name in (winner, pending) if (path / name).is_file())
    check_softmix_files(path, config, names)
    if phase == "complete":
        return ("published" if published else "publish"), False
    if phase == "finish":
        return "finish", verdict["needs_model"]
    return "resume", True  # next_epoch == 100 runs only the formal end of train_task


def argv_for(job):
    spec = job["spec"]
    device = "cuda:0" if job["needs_gpu"] else "cpu"
    if job["action"] in ("publish", "finish"):
        path = spec["official_run"] if Path(spec["official_run"]).exists() else spec["temp_run"]
        return [sys.executable, "-u", "MSTT/finish_run.py", "--run-dir", path, "--device", device]
    argv = [sys.executable, "-u", "MSTT/train.py", "--config", str(CONFIG), "--task", TASK,
            "--dataset-id", spec["dataset"], "--penetration", RATE, "--train-sampling-seed", "42",
            "--model-seed", "42", "--experiment-id", EXPERIMENT, "--run-id", spec["run_id"], "--result-rel", spec["result_rel"],
            "--road-class-sha256", spec["sources"]["classes"]["npz_sha256"],
            "--monitor-enabled", "true", "--device", device]
    if job["action"] == "resume":
        argv.extend(["--resume", str(Path(spec["temp_run"]) / "last_checkpoint.pt")])
    return argv


def live(job):
    pid = job["pid"]
    if not Path(f"/proc/{pid}").exists():
        return False
    ticks = start_ticks(pid)
    command = cmdline(pid)
    if not command and not Path(f"/proc/{pid}").exists():
        return False
    require(ticks is not None and ticks == job["ticks"] and command.strip() == " ".join(job["argv"]),
            f"ambiguous worker identity for pid {pid}, run {job['spec']['run_id']}")
    return True


def launch(job, cpus, lease, state, path):
    from MSTT.run_contract import sha256_file

    spec = job["spec"]
    require(sha256_file(CONFIG) == state["signature"]["sha256"], "configuration changed while waiting")
    _, current = preflight(spec["dataset"], spec["run_id"])
    require(current == spec, f"changed sources or paths for {spec['dataset']}")
    gpu = lease.uuid if lease else ""
    env = runtime_env()
    env.update(CUDA_VISIBLE_DEVICES=gpu, MSTT_NUM_THREADS=str(len(cpus)))
    for name in THREAD_ENV_KEYS:
        env[name] = str(len(cpus))
    argv = argv_for(job)
    log = path.parent / "logs" / f"{job['frequency']}_{job['spec']['run_id']}.log"
    log.parent.mkdir(exist_ok=True)
    queue_logic.open_attempt(job)
    job.update(argv=argv, gpu_uuid=gpu, cpus=cpus, log=str(log), started=now(), pid=None, ticks=None,
               error=None, exit_code=None, ended=None)
    write_json(path, state)
    # The worker inherits the flock, so controller death cannot open its card to another queue.
    with log.open("a", encoding="utf-8") as handle:
        print(now(), job, file=handle, flush=True)
        child = subprocess.Popen(
            ["taskset", "--cpu-list", ",".join(map(str, cpus)), *argv], cwd=code_root(), env=env,
            stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(lease.handle.fileno(),) if lease else (),
        )
    job.update(status="running", pid=child.pid, ticks=start_ticks(child.pid), wait=None)
    write_json(path, state)
    return child


def reconcile(job, config, *, exited=False):
    try:
        action, gpu = assess(job, config)
        job.update(action=action, needs_gpu=gpu)
        if action == "published":
            job.update(status="published", published_at=job.get("published_at") or now(), wait=None)
        elif exited:
            job.update(status="blocked", error=f"worker exit {job['exit_code']}, inspect {job['log']} before resume")
        else:
            job.update(status="queued", wait=None)
    except Exception as exc:
        job.update(status="blocked", error=repr(exc))


def supervise(path, state, configs):
    jobs = state["jobs"]
    children = {}
    visible = None
    for job in jobs:
        if job["status"] == "running" and live(job):
            continue
        reconcile(job, configs[job["frequency"]])
    while True:
        for job in jobs:
            freq = job["frequency"]
            if job["status"] != "running":
                continue
            child = children.get(freq)
            if child is not None:
                if child.poll() is None:
                    continue
                del children[freq]
            elif live(job):
                continue
            job.update(exit_code=child.returncode if child else None, ended=now())
            reconcile(job, configs[freq], exited=True)
        active = [j for j in jobs if j["status"] == "running"]
        pending = [j for j in jobs if j["status"] == "queued"]
        state["updated"] = now()
        write_json(path, state)
        if not active and not pending:
            return 1 if any(j["status"] == "blocked" for j in jobs) else 0
        for i, job in enumerate(pending):
            gate = state["resources"] = resources(active)
            job["wait"] = admission(job, active, gate)
            if job["wait"]:
                continue
            lease = None
            slots = len(pending) - i
            if job["needs_gpu"]:
                if not visible:
                    visible = visible_uuids()
                    state["visible_uuids"] = sorted(visible)
                lease, cards = lease_card(visible - {j["gpu_uuid"] for j in active})
                if lease is None:
                    job["wait"] = "waiting for idle visible GPU, free memory and UUID lock"
                    continue
                slots = min(slots, cards + sum(not j["needs_gpu"] for j in pending[i:]))
            try:
                threads = min(MAX_THREADS, max(1, len(gate["cpus"]) // slots))
                children[job["frequency"]] = launch(job, gate["cpus"][:threads], lease, state, path)
                active.append(job)
            finally:
                if lease:
                    lease.handle.close()
        write_json(path, state)
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "resume", "resume-audit", "resume-delivery"))
    args = parser.parse_args()
    if args.action == "status":
        path = tmp_root() / "trafficflow" / "control" / EXPERIMENT / "state.json"
        print(json.dumps(read(path), indent=2, ensure_ascii=False))
        return 0
    require(code_root() == PROJECT == Path.cwd().resolve(), "start from the configured checkout")
    require(os.getenv("MSTT_AFR_DIRECT") != "1", "unset MSTT_AFR_DIRECT")
    require(shutil.which("taskset"), "taskset is required for worker affinity")
    for directory in (tmp_root(), output_root()):
        assert_not_code_root_output(directory, what="softmix runtime")
        require(directory.is_dir() and os.access(directory, os.W_OK | os.X_OK), f"check storage {directory}")
    ops = scheduler_dir(EXPERIMENT)
    path = ops / "state.json"
    with (ops / "controller.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ["MSTT_NUM_THREADS"] = "1"
        apply_thread_cap()
        from MSTT.run_contract import sha256_file

        signature = dict(experiment=EXPERIMENT, roots=runtime_roots(), config=str(CONFIG),
                         sha256=sha256_file(CONFIG), python=sys.executable)
        controller = dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), started=now())
        if args.action == "resume-delivery":
            from analysis.mstt_timee_loo_ffn_softmix.pipeline import deliver

            state = read(path)
            require(state["signature"] == signature and state["stage"] == "audit_commit"
                    and [j["frequency"] for j in state["jobs"]] == list(FREQUENCIES)
                    and all(j["status"] == "published" for j in state["jobs"]), "wrong delivery state")
            state.update(controller=controller)
            try:
                deliver(state, path, resume=True)
            except BaseException as exc:
                state.update(error=repr(exc), updated=now())
                write_json(path, state)
                raise
            return 0
        starting = args.action == "start"
        resume_audit = args.action == "resume-audit"
        if starting:
            require(not path.exists() and not (ops / "logs").exists(), "queue exists, use resume")
            state = dict(signature=signature, jobs=[])
        else:
            state = read(path)
            if resume_audit:
                require(state.get("stage") == "validation_statistics" and state.get("error")
                        and not state.get("audit_workers") and all(j["status"] == "published" for j in state["jobs"]),
                        "resume-audit requires failed validation day statistics after publication")
            else:
                require(state.get("stage", "training") == "training", "resume applies only to the original training queue")
            require(state["signature"] == signature and [j["frequency"] for j in state["jobs"]] == list(FREQUENCIES),
                    "state/config, roots, interpreter or task matrix changed")
            for job in state["jobs"]:
                require(job["status"] in {"queued", "running", "blocked", "published"}
                        and isinstance(job["attempt"], int) and job["attempt"] >= 0,
                        f"uncertain dispatch, inspect original processes: {job}")
                if job["status"] == "running":
                    require(isinstance(job.get("pid"), int) and job["pid"] > 0
                            and isinstance(job.get("ticks"), int) and isinstance(job.get("argv"), list)
                            and any(job["spec"]["run_id"] in arg for arg in job["argv"]),
                            f"invalid worker record for {job['frequency']}")
                    live(job)
        configs = {}
        for i, freq in enumerate(FREQUENCIES):
            dataset = f"variable_{freq}_{RATE}"
            run_id = new_run_id("MSTT", dataset) if starting else state["jobs"][i]["spec"]["run_id"]
            locked = None if starting else state["jobs"][i]["spec"]["result_rel"]
            config, spec = preflight(dataset, run_id, locked)
            configs[freq] = config
            if starting:
                require(not any(Path(spec[k]).exists() for k in ("temp_run", "official_run")), "run ID collision")
                state["jobs"].append(dict(frequency=freq, spec=spec, status="queued", attempt=0,
                                          cpu2_backup="pending_verification"))
            else:
                require(spec == state["jobs"][i]["spec"], f"source or path mismatch for {freq}")
        require(len({j["spec"]["run_id"] for j in state["jobs"]}) == 4, "duplicate run ID")
        require(len({c["road_class_sha256"] for c in configs.values()}) == 1, "road table changed during preflight")
        state.update(controller=controller)
        from analysis.mstt_timee_loo_ffn_softmix.pipeline import prepare, postprocess

        net = prepare(state, configs, resume_audit=resume_audit)
        write_json(path, state)
        try:
            if not resume_audit and supervise(path, state, configs):
                raise RuntimeError(f"training blocked, inspect {path}")
            postprocess(state, path, net, resume_audit=resume_audit)
        except BaseException as exc:
            state.update(error=repr(exc), updated=now())
            write_json(path, state)
            from experiment_delivery import audit_failure
            audit_failure("mstt_timee_loo_ffn_softmix", exc, batch=Path(state["audit"]).name)
            print(f"{state['stage']} failed, inspect {path} and {state['audit']}", file=sys.stderr)
            raise
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
