"""Queue the 24 adaptive-capacity runs on idle physical GPUs.

A GPU is idle only when nvidia-smi lists no compute process. This scheduler
does not signal any process it did not start. One new run uses one card.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root, new_run_id, output_root  # noqa: E402
from task_runtime import LazyPath, scheduler_dir  # noqa: E402
from MSTT.adaptive_capacity import CONFIG_DIR, GROUPS, build_jobs, config_sha256  # noqa: E402

POLL_SECONDS = 15
MAX_ATTEMPTS = 2
OPS = LazyPath(lambda: scheduler_dir("mstt_adaptive_capacity_heterogeneity"))
PYTHON = sys.executable
AUDIT = PROJECT_ROOT / "analysis" / "mstt_adaptive_capacity_heterogeneity_audit" / "run_audit.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule the 24 MSTT adaptive-capacity runs.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--max-concurrent", type=int, default=None)
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    return parser.parse_args()


def query_gpus() -> dict[int, dict]:
    """Physical index, UUID, and compute PIDs. A failed query raises."""
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    cards: dict[int, dict] = {}
    uuid_to_index: dict[str, int] = {}
    for line in listed.stdout.splitlines():
        if not line.strip():
            continue
        index_text, uuid, used, total = [part.strip() for part in line.split(",")]
        index = int(index_text)
        uuid_to_index[uuid] = index
        cards[index] = {"index": index, "uuid": uuid, "memory_used": used, "memory_total": total, "pids": set()}
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid_text, used = [part.strip() for part in line.split(",")]
        if uuid not in uuid_to_index:
            raise RuntimeError(f"compute process on unknown GPU {uuid}")
        cards[uuid_to_index[uuid]]["pids"].add(int(pid_text))
    if not cards:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return cards


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def descendant_of(pid: int, root: int) -> bool:
    current = int(pid)
    seen: set[int] = set()
    while current > 0 and current not in seen:
        if current == int(root):
            return True
        seen.add(current)
        status = Path(f"/proc/{current}/status")
        if not status.is_file():
            return False
        parent = 0
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PPid:"):
                parent = int(line.split()[1])
                break
        current = parent
    return False


def foreign_pids(pids: set[int], root_pid: int) -> set[int]:
    return {int(pid) for pid in pids if not descendant_of(int(pid), int(root_pid))}


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def log_line(text: str) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    line = f"[{stamp}] {text}"
    print(line, flush=True)
    with (OPS / "scheduler.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def empty_job(spec: dict) -> dict:
    config_path = CONFIG_DIR / spec["config_name"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "job_key": spec["job_key"],
        "group": spec["group"],
        "experiment_id": spec["experiment_id"],
        "dataset_id": spec["dataset_id"],
        "frequency": spec["frequency"],
        "config": config_path.as_posix(),
        "config_sha256": config_sha256(config),
        "model_seed": 42,
        "train_sampling_seed": 42,
        "run_id": new_run_id("MSTT", spec["dataset_id"]),
        "status": "pending",
        "gpu": None,
        "gpu_uuid": None,
        "pid": None,
        "attempt": 0,
        "resume": False,
        "start_time": None,
        "end_time": None,
        "exit_code": None,
        "run_directory": None,
        "latest_epoch": None,
        "failure_reason": None,
        "completion_validation": None,
    }


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs]}
    state = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in state.get("jobs", [])}
    jobs = []
    for spec in specs:
        jobs.append(known.get(spec["job_key"]) or empty_job(spec))
    state["jobs"] = jobs
    state["gpus"] = allowed
    return state


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26" / "training_results_3s" / "datasets" / job["dataset_id"]
    matches = [
        path
        for path in training_glob(root, f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def completion(job: dict) -> tuple[bool, str]:
    from MSTT.trainer import run_is_complete

    directory = locate_run(job)
    if directory is None:
        return False, "official run directory is missing"
    job["run_directory"] = directory.as_posix()
    history = directory / "training_history.json"
    if history.is_file():
        rows = json.loads(history.read_text(encoding="utf-8"))
        if rows:
            job["latest_epoch"] = int(rows[-1].get("epoch", -1)) + 1
    if not run_is_complete(directory):
        return False, "run directory is not a finished format-2 result"
    comparison = json.loads((directory / "checkpoint_comparison.json").read_text(encoding="utf-8"))
    if comparison.get("status") != "complete":
        return False, "checkpoint comparison is incomplete"
    return True, "checkpoint_comparison status=complete"


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job['group']}_{job['frequency']}_{job['attempt'] + 1}.log"
    command = [
        PYTHON,
        str(PROJECT_ROOT / "MSTT" / "train.py"),
        "--config",
        job["config"],
        "--task",
        "AllSpC2All",
        "--penetration",
        "p5_p15",
        "--dataset-id",
        job["dataset_id"],
        "--train-sampling-seed",
        "42",
        "--experiment-id",
        job["experiment_id"],
        "--monitor-enabled",
        "true",
        "--run-id",
        job["run_id"],
        "--device",
        "cuda:0",
    ]
    if job.get("resume"):
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file():
            raise RuntimeError(f"{job['job_key']} was marked resume but has no last_checkpoint.pt")
        command.extend(["--resume", str(checkpoint)])
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "4"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    job["_handle"] = handle
    job["log"] = log_path.as_posix()
    return process


def stop_own_process(pid: int) -> None:
    try:
        os.kill(int(pid), signal.SIGTERM)
    except OSError:
        return
    deadline = time.time() + 10
    while time.time() < deadline and pid_alive(pid):
        time.sleep(0.2)
    if pid_alive(pid):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except OSError:
            return


def log_has_oom(path: str | None) -> bool:
    if not path or not Path(path).is_file():
        return False
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return "CUDA out of memory" in text or "OutOfMemoryError" in text


def adopt(state: dict, running: dict[str, subprocess.Popen]) -> None:
    for job in state["jobs"]:
        if job["status"] != "running":
            continue
        if pid_alive(job.get("pid")):
            log_line(f"adopt {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
            continue
        mark_finished(job, job.get("exit_code"))


def mark_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["pid"] = None
    job["gpu"] = None
    done, reason = completion(job)
    if exit_code in (0, None) and done:
        job["status"] = "completed"
        job["completion_validation"] = reason
        job["failure_reason"] = None
        log_line(f"completed {job['job_key']} {job['run_directory']}")
        refresh_audit()
        return
    if log_has_oom(job.get("log")):
        reason = f"CUDA out of memory; {reason}"
    job["failure_reason"] = job.get("failure_reason") or reason
    job["completion_validation"] = reason
    if int(job["attempt"]) < MAX_ATTEMPTS:
        job["status"] = "retry_pending"
    elif log_has_oom(job.get("log")):
        job["status"] = "blocked"
    else:
        job["status"] = "failed"
    log_line(f"{job['status']} {job['job_key']} exit={exit_code} {job['failure_reason']}")


def reap_adopted(state: dict, running: dict[str, subprocess.Popen]) -> None:
    for job in state["jobs"]:
        if job["status"] != "running" or job["job_key"] in running:
            continue
        if pid_alive(job.get("pid")):
            continue
        mark_finished(job, job.get("exit_code"))


def reconcile(state: dict, running: dict[str, subprocess.Popen], cards: dict[int, dict]) -> None:
    for job in list(state["jobs"]):
        process = running.get(job["job_key"])
        if process is None or job["status"] != "running":
            continue
        gpu = job.get("gpu")
        if gpu is None or gpu not in cards:
            continue
        others = foreign_pids(set(cards[gpu]["pids"]), int(process.pid))
        if others and process.poll() is None:
            log_line(f"external pids {sorted(others)} appeared on gpu {gpu}; stopping own pid {process.pid}")
            stop_own_process(int(process.pid))
            job["failure_reason"] = f"external compute pid {sorted(others)} appeared; own process was stopped"
    for key, process in list(running.items()):
        code = process.poll()
        if code is None:
            continue
        job = next(item for item in state["jobs"] if item["job_key"] == key)
        handle = job.pop("_handle", None)
        if handle is not None:
            handle.close()
        mark_finished(job, int(code))
        del running[key]


def prepare_retry(job: dict) -> None:
    directory = locate_run(job)
    checkpoint = None if directory is None else directory / "last_checkpoint.pt"
    if checkpoint is not None and checkpoint.is_file():
        job["resume"] = True
        job["run_directory"] = directory.as_posix()
    else:
        job["resume"] = False
        job["run_id"] = new_run_id("MSTT", job["dataset_id"])
        job["run_directory"] = None
    job["status"] = "pending"
    job["exit_code"] = None


def refresh_audit() -> None:
    if not AUDIT.is_file():
        return
    subprocess.run([PYTHON, str(AUDIT), "--incremental"], cwd=str(PROJECT_ROOT), check=False)


def finalize_audit() -> None:
    if not AUDIT.is_file():
        log_line("audit script is missing; results stay on the data disk")
        return
    log_line("starting final audit")
    completed = subprocess.run([PYTHON, str(AUDIT), "--finalize"], cwd=str(PROJECT_ROOT))
    log_line(f"final audit exit={completed.returncode}")


def main() -> int:
    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_path = OPS / "scheduler.lock"
    lock_handle = lock_path.open("a", encoding="utf-8")
    import fcntl

    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another adaptive-capacity scheduler holds the lock", file=sys.stderr)
        return 1
    state = load_state(allowed)
    manifest = {
        "jobs": build_jobs(),
        "groups": {key: {"experiment_id": value["experiment_id"], "d_model": value["d_model"], "adaptive_dim": value["adaptive_dim"]} for key, value in GROUPS.items()},
        "poll_seconds": int(args.poll_seconds),
        "max_attempts": MAX_ATTEMPTS,
        "gpus": allowed,
        "reference_experiment": "state_aux_gate_d128_projected_all",
    }
    atomic_write(OPS / "manifest.json", manifest)
    running: dict[str, subprocess.Popen] = {}
    adopt(state, running)
    atomic_write(OPS / "state.json", {key: value for key, value in state.items() if key != "_handles"})
    log_line(f"scheduler pid={os.getpid()} gpus={allowed}")
    while True:
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        reap_adopted(state, running)
        reconcile(state, running, cards)
        for job in state["jobs"]:
            if job["status"] == "retry_pending" and not pid_alive(job.get("pid")):
                prepare_retry(job)
                log_line(f"retry {job['job_key']} attempt {int(job['attempt']) + 1} resume={job['resume']} run_id={job['run_id']}")
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(job["gpu"]) for job in state["jobs"] if job["status"] == "running" and job.get("gpu") is not None)
        capacity = len(allowed) if args.max_concurrent is None else int(args.max_concurrent)
        active = sum(1 for job in state["jobs"] if job["status"] == "running")
        for job in state["jobs"]:
            if active >= capacity or job["status"] != "pending":
                continue
            free = [index for index in allowed if index in cards and index not in occupied]
            if not free:
                break
            gpu = free[0]
            # Recheck immediately before the process starts.
            try:
                fresh = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                log_line(f"nvidia-smi failed before launch; skipping ({exc})")
                break
            if fresh[gpu]["pids"]:
                occupied.add(gpu)
                continue
            process = launch(job, gpu)
            time.sleep(2)
            try:
                confirm = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError):
                confirm = fresh
            others = foreign_pids(set(confirm.get(gpu, {}).get("pids", set())), int(process.pid))
            if others:
                stop_own_process(int(process.pid))
                job["failure_reason"] = f"gpu {gpu} was occupied by {sorted(others)} at launch"
                job["status"] = "retry_pending"
                job["attempt"] = int(job["attempt"]) + 1
                log_line(job["failure_reason"])
                continue
            job["status"] = "running"
            job["attempt"] = int(job["attempt"]) + 1
            job["gpu"] = gpu
            job["gpu_uuid"] = cards.get(gpu, fresh.get(gpu, {})).get("uuid")
            job["pid"] = int(process.pid)
            job["start_time"] = job["start_time"] or time.strftime("%Y-%m-%dT%H:%M:%S")
            job["end_time"] = None
            job["exit_code"] = None
            running[job["job_key"]] = process
            occupied.add(gpu)
            active += 1
            log_line(f"started {job['job_key']} gpu={gpu} pid={process.pid} run_id={job['run_id']}")
        public = []
        for job in state["jobs"]:
            public.append({key: value for key, value in job.items() if key != "_handle"})
        atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        pending = [job for job in state["jobs"] if job["status"] in {"pending", "running", "retry_pending"}]
        if not pending:
            finalize_audit()
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
