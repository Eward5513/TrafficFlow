"""Run Adaptive32 D on the four p5_p35 frequencies after the IO-gate queue.

This scheduler does not signal or rewrite the IO-gate queue. It launches a
job only when that queue has nothing left to place and the GPU has no
compute process.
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

from data_root import data_root, new_run_id  # noqa: E402

OPS = data_root() / "xuancheng26" / "training_results_3s" / "operations" / "mstt_ad32_p5_p35"
AB_STATE = (
    data_root()
    / "xuancheng26" / "training_results_3s" / "operations"
    / "mstt_ad32_io_gate_joint_projection" / "state.json"
)
PYTHON = os.environ.get("TRAFFICFLOW_PYTHON", sys.executable)
CONFIG = PROJECT_ROOT / "MSTT/configs/adaptive_capacity_heterogeneity/adaptive32.json"
EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
DATASETS = (
    ("30min", "variable_30min_p5_p35"),
    ("1h", "variable_1h_p5_p35"),
    ("2h", "variable_2h_p5_p35"),
    ("day", "variable_day_p5_p35"),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_jobs() -> list[dict]:
    digest = sha256_file(CONFIG)
    jobs = []
    for frequency, dataset_id in DATASETS:
        jobs.append(
            {
                "job_key": f"{EXPERIMENT}|{dataset_id}|42|42",
                "frequency": frequency,
                "dataset_id": dataset_id,
                "experiment_id": EXPERIMENT,
                "config": CONFIG.as_posix(),
                "config_sha256": digest,
                "model_seed": 42,
                "train_sampling_seed": 42,
                "penetration": "p5_p35",
            }
        )
    if len(jobs) != 4 or len({job["job_key"] for job in jobs}) != 4:
        raise RuntimeError("the p5_p35 queue must contain 4 distinct jobs")
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule Adaptive32 D on p5_p35 after the IO-gate queue.")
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


def ab_not_ready() -> str | None:
    """None when the IO-gate queue will not place another job."""
    if not AB_STATE.is_file():
        return "IO-gate state.json is missing"
    try:
        payload = json.loads(AB_STATE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return f"IO-gate state.json is unreadable ({exc})"
    waiting = [
        f"{job.get('group')}_{job.get('frequency')}:{job.get('status')}"
        for job in payload.get("jobs", [])
        if job.get("status") in {"pending", "retry_pending"}
    ]
    if waiting:
        return "IO-gate queue still has jobs to launch: " + ", ".join(waiting)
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


def locate_run(job: dict) -> Path | None:
    root = data_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in root.glob(f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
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


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"D_{job['frequency']}_{job['attempt'] + 1}.log"
    command = [
        PYTHON, str(PROJECT_ROOT / "MSTT/train.py"),
        "--config", job["config"],
        "--task", "AllSpC2All",
        "--penetration", "p5_p35",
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


def mark_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["pid"] = None
    job["gpu"] = None
    done, reason = completion(job)
    if exit_code in (0, None) and done:
        job["status"] = "completed"
        job["failure_reason"] = None
        log_line(f"completed {job['job_key']}")
        return
    job["failure_reason"] = reason
    job["status"] = "retry_pending" if int(job["attempt"]) < 2 else "failed"
    log_line(f"{job['status']} {job['job_key']} exit={exit_code} {reason}")


def write_status(state: dict, hold: str | None) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append(
            {
                "frequency": job["frequency"],
                "dataset_id": job["dataset_id"],
                "experiment_id": job["experiment_id"],
                "status": job["status"],
                "gpu": job.get("gpu"),
                "pid": job.get("pid"),
                "run_id": job["run_id"],
                "run_directory": job.get("run_directory"),
                "failure_reason": job.get("failure_reason"),
                "held_for_io_gate": hold,
            }
        )
    atomic_write(OPS / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobs": rows})


def main() -> int:
    import fcntl

    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another p5_p35 scheduler holds the lock", file=sys.stderr)
        return 1
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {"jobs": build_jobs(), "gpus": allowed, "waits_for": AB_STATE.as_posix()})
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    running: dict[str, subprocess.Popen] = {}
    for job in state["jobs"]:
        if job["status"] == "running" and not pid_alive(job.get("pid")):
            mark_finished(job, job.get("exit_code"))
        elif job["status"] == "running":
            log_line(f"adopt {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
    log_line(f"scheduler pid={os.getpid()} gpus={allowed} waiting_for_io_gate=true")
    last_hold = None
    while True:
        if (OPS / "STOP").is_file():
            log_line("STOP file present; not launching new jobs")
            time.sleep(int(args.poll_seconds))
            continue
        hold = ab_not_ready()
        if hold != last_hold:
            log_line(hold or "IO-gate queue will not launch more jobs")
            last_hold = hold
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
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
        for job in state["jobs"]:
            if job["status"] == "retry_pending":
                directory = locate_run(job)
                checkpoint = None if directory is None else directory / "last_checkpoint.pt"
                job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
                if not job["resume"]:
                    job["run_id"] = new_run_id("MSTT", job["dataset_id"])
                job["status"] = "pending"
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(job["gpu"]) for job in state["jobs"] if job["status"] == "running" and job.get("gpu") is not None)
        active = sum(job["status"] == "running" for job in state["jobs"])
        if hold is None:
            for job in state["jobs"]:
                if job["status"] != "pending":
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    log_line(f"no free GPU among {allowed}; waiting on p5_p35 jobs")
                    break
                gpu = free[0]
                try:
                    fresh = query_gpus()
                except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                    log_line(f"nvidia-smi failed before launch ({exc})")
                    break
                if fresh[gpu]["pids"] or ab_not_ready() is not None:
                    occupied.add(gpu)
                    continue
                process = launch(job, gpu)
                time.sleep(2)
                try:
                    confirm = query_gpus()
                except (OSError, subprocess.CalledProcessError, RuntimeError):
                    confirm = fresh
                foreign = {pid for pid in confirm.get(gpu, {}).get("pids", set()) if not descendant_of(int(pid), int(process.pid))}
                if foreign:
                    stop_own_process(int(process.pid))
                    job["attempt"] = int(job["attempt"]) + 1
                    job["status"] = "retry_pending"
                    job["failure_reason"] = f"gpu {gpu} occupied by {sorted(foreign)}"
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
        public = [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]
        atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "held_for_io_gate": hold})
        write_status({"jobs": public}, hold)
        if not any(job["status"] in {"pending", "running", "retry_pending"} for job in state["jobs"]):
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
