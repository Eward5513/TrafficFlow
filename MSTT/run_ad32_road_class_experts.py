"""Poll for a free GPU and train the 16 Adaptive32 road-class expert runs.

This scheduler does not signal, rewrite, or stop any other queue. It launches
a job only when every live foreign queue has nothing left to place and the
chosen GPU has no compute process. One process per physical GPU.
"""

from __future__ import annotations

import argparse
import hashlib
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
from task_runtime import LazyPath, control_dir, scheduler_dir  # noqa: E402

OPS_NAME = "mstt_ad32_roadclass4_experts"
OPS = LazyPath(lambda: scheduler_dir(OPS_NAME))
OPS_ROOT = LazyPath(control_dir)
PYTHON = sys.executable
CONFIG_DIR = PROJECT_ROOT / "MSTT/configs/road_class_experts"
AUDIT = PROJECT_ROOT / "analysis/mstt_ad32_roadclass4_expert_audit/audit_queue.py"
GROUPS = (
    ("E1", "ad32_roadclass4_expert_ffn", CONFIG_DIR / "expert_ffn.json"),
    ("E2", "ad32_roadclass4_expert_head", CONFIG_DIR / "expert_head.json"),
    ("E3", "ad32_roadclass4_expert_ffn_head", CONFIG_DIR / "expert_ffn_head.json"),
    ("E4", "ad32_roadclass4_expert_value_ffn_head", CONFIG_DIR / "expert_value_ffn_head.json"),
)
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
STRUCTURE_ERRORS = (
    "RoadClassRoutingError",
    "road class",
    "expert parameters missing",
    "expert parameter storage",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_jobs() -> list[dict]:
    jobs = []
    for frequency, dataset_id in DATASETS:
        for group, experiment_id, config in GROUPS:
            jobs.append(
                {
                    "job_key": f"{experiment_id}|{dataset_id}|42|42",
                    "group": group,
                    "frequency": frequency,
                    "dataset_id": dataset_id,
                    "experiment_id": experiment_id,
                    "config": config.as_posix(),
                    "config_sha256": sha256_file(config),
                    "model_seed": 42,
                    "train_sampling_seed": 42,
                    "penetration": "p5_p15",
                }
            )
    if len(jobs) != 16 or len({job["job_key"] for job in jobs}) != 16:
        raise RuntimeError("the road-class queue must contain 16 distinct jobs")
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule 16 Adaptive32 road-class expert runs.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=15)
    return parser.parse_args()


def query_gpus() -> dict[int, dict]:
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    cards: dict[int, dict] = {}
    by_uuid = {}
    for line in listed.stdout.splitlines():
        if not line.strip():
            continue
        index_text, uuid, used, total = [part.strip() for part in line.split(",")]
        index = int(index_text)
        by_uuid[uuid] = index
        cards[index] = {"uuid": uuid, "memory_used": used, "memory_total": total, "pids": set()}
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid_text = [part.strip() for part in line.split(",")]
        cards[by_uuid[uuid]]["pids"].add(int(pid_text))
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


def log_line(text: str) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {text}"
    print(line, flush=True)
    with (OPS / "scheduler.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def max_concurrent(allowed: list[int]) -> int:
    payload = read_json(OPS / "max_concurrent.json")
    value = payload.get("max_concurrent", len(allowed))
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = len(allowed)
    return max(0, min(parsed, len(allowed)))


def foreign_hold() -> str | None:
    """Wait while a live scheduler still has a job of its own to launch."""
    waiting = []
    if not OPS_ROOT.is_dir():
        return None
    for state_path in sorted(OPS_ROOT.glob("*/state.json")):
        if state_path.parent == OPS:
            continue
        pid_path = state_path.parent / "scheduler.pid"
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip()) if pid_path.is_file() else 0
        except ValueError:
            pid = 0
        if not pid_alive(pid):
            continue
        payload = read_json(state_path)
        for job in payload.get("jobs") or []:
            if job.get("status") in {"pending", "retry_pending", "waiting_for_gpu"}:
                waiting.append(f"{state_path.parent.name}:{job.get('job_key') or job.get('frequency')}:{job.get('status')}")
    if waiting:
        return "foreign queues still have jobs to launch: " + ", ".join(waiting[:8])
    return None


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update(
        {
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
            "failure_reason": None,
            "command": None,
        }
    )
    return job


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs]}
    state = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in state.get("jobs", [])}
    state["jobs"] = [known.get(spec["job_key"]) or empty_job(spec) for spec in specs]
    state["gpus"] = allowed
    return state


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def completion(job: dict) -> tuple[bool, str]:
    from MSTT.trainer import run_is_complete

    directory = locate_run(job)
    if directory is None:
        return False, "official run directory is missing"
    job["run_directory"] = directory.as_posix()
    if not run_is_complete(directory):
        return False, "run directory is not a finished format-2 result"
    return True, "checkpoint_comparison status=complete"


def structure_failure(log_path: str | None) -> str | None:
    if not log_path or not Path(log_path).is_file():
        return None
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")[-8000:]
    for marker in STRUCTURE_ERRORS:
        if marker in text:
            return marker
    return None


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job['group']}_{job['frequency']}_{job['attempt'] + 1}.log"
    command = [
        PYTHON, str(PROJECT_ROOT / "MSTT/train.py"),
        "--config", job["config"],
        "--task", "AllSpC2All",
        "--penetration", "p5_p15",
        "--dataset-id", job["dataset_id"],
        "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"],
        "--monitor-enabled", "true",
        "--run-id", job["run_id"],
        "--device", "cuda:0",
    ]
    if job.get("resume"):
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file():
            raise RuntimeError(f"{job['job_key']} was marked resume without last_checkpoint.pt")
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
        command, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    job["log"] = log_path.as_posix()
    job["command"] = command
    job["_handle"] = handle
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


def append_failure(job: dict) -> None:
    path = OPS / "failed_attempts.jsonl"
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "job_key": job.get("job_key"),
        "attempt": job.get("attempt"),
        "run_id": job.get("run_id"),
        "gpu_uuid": job.get("gpu_uuid"),
        "exit_code": job.get("exit_code"),
        "failure_reason": job.get("failure_reason"),
        "run_directory": job.get("run_directory"),
        "log": job.get("log"),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def mark_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["pid"] = None
    job["gpu"] = None
    structural = structure_failure(job.get("log"))
    done, reason = completion(job)
    if exit_code in (0, None) and done and structural is None:
        job["status"] = "completed"
        job["failure_reason"] = None
        log_line(f"completed {job['job_key']}")
        return
    job["failure_reason"] = structural or reason
    if structural is not None or int(job["attempt"]) >= 2:
        job["status"] = "failed"
    else:
        job["status"] = "retry_pending"
    append_failure(job)
    log_line(f"{job['status']} {job['job_key']} exit={exit_code} {job['failure_reason']}")


def maybe_audit() -> None:
    if not AUDIT.is_file():
        log_line(f"audit script missing: {AUDIT}")
        return
    pid_path = OPS / "audit.pid"
    if pid_path.is_file():
        try:
            if pid_alive(int(pid_path.read_text(encoding="utf-8").strip())):
                return
        except ValueError:
            pass
    log_path = OPS / "logs" / "audit.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
    process = subprocess.Popen(
        [PYTHON, str(AUDIT)], cwd=str(PROJECT_ROOT), stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    pid_path.write_text(str(process.pid), encoding="utf-8")
    log_line(f"started audit pid={process.pid}")


def write_status(state: dict, hold: str | None, concurrent: int) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append(
            {
                "group": job["group"],
                "frequency": job["frequency"],
                "dataset_id": job["dataset_id"],
                "experiment_id": job["experiment_id"],
                "status": job["status"],
                "gpu": job.get("gpu"),
                "pid": job.get("pid"),
                "attempt": job.get("attempt"),
                "run_id": job["run_id"],
                "run_directory": job.get("run_directory"),
                "failure_reason": job.get("failure_reason"),
                "held_for_foreign_queues": hold,
            }
        )
    atomic_write(
        OPS / "status.json",
        {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "max_concurrent": concurrent, "jobs": rows},
    )


def force_stop(state: dict, running: dict[str, subprocess.Popen]) -> None:
    for job in state["jobs"]:
        if job["status"] != "running" or not job.get("pid"):
            continue
        stop_own_process(int(job["pid"]))
        job["status"] = "stopped"
        job["failure_reason"] = "STOP_FORCE"
        job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        job["pid"] = None
        job["gpu"] = None
        append_failure(job)
        log_line(f"stopped {job['job_key']}")
    running.clear()


def main() -> int:
    import fcntl

    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    if not (OPS / "max_concurrent.json").is_file():
        atomic_write(OPS / "max_concurrent.json", {"max_concurrent": len(allowed)})
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another road-class expert scheduler holds the lock", file=sys.stderr)
        return 1
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {"jobs": build_jobs(), "gpus": allowed, "exclusive_gpu": True})
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    running: dict[str, subprocess.Popen] = {}
    for job in state["jobs"]:
        if job["status"] == "running" and not pid_alive(job.get("pid")):
            mark_finished(job, job.get("exit_code"))
        elif job["status"] == "running":
            log_line(f"adopt {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
    log_line(f"scheduler pid={os.getpid()} jobs=16 gpus={allowed}")
    last_hold = None
    last_stop = False
    while True:
        if (OPS / "STOP_FORCE").is_file():
            log_line("STOP_FORCE present; terminating this queue's running jobs")
            force_stop(state, running)
            public = [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]
            atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            write_status({"jobs": public}, None, 0)
            return 0
        hold = foreign_hold()
        if hold != last_hold:
            log_line(hold or "foreign queues will not launch more jobs")
            last_hold = hold
        concurrent = max_concurrent(allowed)
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        finished_one = False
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
            finished_one = True
        if finished_one:
            maybe_audit()
        for job in state["jobs"]:
            if job["status"] == "retry_pending":
                directory = locate_run(job)
                checkpoint = None if directory is None else directory / "last_checkpoint.pt"
                job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
                if not job["resume"]:
                    job["run_id"] = new_run_id("MSTT", job["dataset_id"])
                job["status"] = "pending"
            elif job["status"] == "stopped":
                job["status"] = "pending"
        stop_new = (OPS / "STOP").is_file()
        if stop_new and not last_stop:
            log_line("STOP file present; not launching new jobs")
        last_stop = stop_new
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(job["gpu"]) for job in state["jobs"] if job["status"] == "running" and job.get("gpu") is not None)
        active = sum(job["status"] == "running" for job in state["jobs"])
        if hold is None and not stop_new:
            for job in state["jobs"]:
                if job["status"] == "waiting_for_gpu":
                    job["status"] = "pending"
            for job in state["jobs"]:
                if job["status"] != "pending":
                    continue
                if active >= concurrent:
                    job["status"] = "waiting_for_gpu"
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    for waiting in state["jobs"]:
                        if waiting["status"] == "pending":
                            waiting["status"] = "waiting_for_gpu"
                    log_line(f"no free GPU among {allowed}; polling")
                    break
                gpu = free[0]
                try:
                    fresh = query_gpus()
                except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                    log_line(f"nvidia-smi failed before launch ({exc})")
                    break
                if fresh[gpu]["pids"] or foreign_hold() is not None:
                    occupied.add(gpu)
                    continue
                process = launch(job, gpu)
                time.sleep(2)
                try:
                    confirm = query_gpus()
                except (OSError, subprocess.CalledProcessError, RuntimeError):
                    confirm = fresh
                foreign = {pid for pid in confirm.get(gpu, {}).get("pids", set()) if not descendant_of(int(pid), int(process.pid))}
                if foreign or foreign_hold() is not None:
                    stop_own_process(int(process.pid))
                    job["status"] = "retry_pending"
                    job["failure_reason"] = f"withdrew from gpu {gpu}; foreign pids {sorted(foreign)}"
                    log_line(job["failure_reason"])
                    continue
                job["status"] = "running"
                job["attempt"] = int(job["attempt"]) + 1
                job["gpu"] = gpu
                job["gpu_uuid"] = fresh[gpu]["uuid"]
                job["pid"] = int(process.pid)
                job["start_time"] = job["start_time"] or time.strftime("%Y-%m-%dT%H:%M:%S")
                running[job["job_key"]] = process
                occupied.add(gpu)
                active += 1
                log_line(f"started {job['job_key']} gpu={gpu} pid={process.pid} run_id={job['run_id']}")
        else:
            for job in state["jobs"]:
                if job["status"] == "pending":
                    job["status"] = "waiting_for_gpu"
        public = [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]
        atomic_write(
            OPS / "state.json",
            {
                "gpus": allowed,
                "jobs": public,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "held_for_foreign_queues": hold,
                "max_concurrent": concurrent,
            },
        )
        write_status({"jobs": public}, hold, concurrent)
        if not any(job["status"] in {"pending", "running", "retry_pending", "waiting_for_gpu"} for job in state["jobs"]):
            log_line("queue drained")
            maybe_audit()
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
